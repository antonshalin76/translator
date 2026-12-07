"""Zero-CUDA incoming synchronized monitor worker displaying delayed X11 window, region, or V4L2 feed."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import re
import signal
import subprocess
import threading
import time

import cv2
import numpy as np

from ipc_client import VideoIpcClient
from timing import FrameRingBuffer, SlewedDelayClock

WINDOW_TITLE = "Translator Monitor"


@dataclass(frozen=True, slots=True)
class MonitorSourceSpec:
    """Parsed incoming video source specification."""

    kind: str  # "x11", "region", or "v4l2"
    window_id: str | None = None
    region: tuple[int, int, int, int] | None = None
    device: str | None = None


def parse_monitor_source(raw: str | None) -> MonitorSourceSpec:
    if not raw or not isinstance(raw, str):
        raise ValueError("empty monitor source")
    text = raw.strip()
    if text.startswith("x11:"):
        wid = text[4:].strip()
        if not re.fullmatch(r"0x[0-9a-fA-F]+", wid):
            raise ValueError(f"invalid X11 window id: {text}")
        return MonitorSourceSpec(kind="x11", window_id=wid)
    if text.startswith("region:"):
        parts = text[7:].split(",")
        if len(parts) != 4:
            raise ValueError(f"invalid region spec: {text}")
        x, y, w, h = (int(p.strip()) for p in parts)
        if w <= 0 or h <= 0:
            raise ValueError(f"non-positive region dimensions: {text}")
        return MonitorSourceSpec(kind="region", region=(x, y, w, h))
    if text.startswith("v4l2:"):
        dev = text[5:].strip()
        if not re.fullmatch(r"/dev/video[0-9A-Za-z_-]+", dev):
            raise ValueError(f"invalid V4L2 device path: {text}")
        return MonitorSourceSpec(kind="v4l2", device=dev)
    raise ValueError(f"unsupported monitor source: {text}")


def parse_xwininfo_geometry(output: str) -> tuple[int, int, int, int] | None:
    x = y = width = height = None
    try:
        for line in output.splitlines():
            trimmed = line.strip()
            if trimmed.startswith("Absolute upper-left X:"):
                x = int(trimmed.split(":", 1)[1].strip())
            elif trimmed.startswith("Absolute upper-left Y:"):
                y = int(trimmed.split(":", 1)[1].strip())
            elif trimmed.startswith("Width:"):
                width = int(trimmed.split(":", 1)[1].strip())
            elif trimmed.startswith("Height:"):
                height = int(trimmed.split(":", 1)[1].strip())
    except ValueError:
        return None
    if None in (x, y, width, height) or width <= 0 or height <= 0:
        return None
    return int(x), int(y), int(width), int(height)


def query_x11_window_geometry(window_id: str) -> tuple[int, int, int, int] | None:
    try:
        res = subprocess.run(
            ["xwininfo", "-id", window_id],
            text=True,
            capture_output=True,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return parse_xwininfo_geometry(res.stdout)


def is_valid_auto_window_meta(meta_stdout: str) -> bool:
    if WINDOW_TITLE in meta_stdout:
        return False
    if "_NET_WM_WINDOW_TYPE_DESKTOP" in meta_stdout or "_NET_WM_WINDOW_TYPE_DOCK" in meta_stdout:
        return False
    return True


def clip_capture_region(
    region: tuple[int, int, int, int],
    bounds: dict[str, int],
) -> dict[str, int] | None:
    x, y, w, h = region
    b_left = int(bounds.get("left", 0))
    b_top = int(bounds.get("top", 0))
    b_right = b_left + int(bounds.get("width", 0))
    b_bottom = b_top + int(bounds.get("height", 0))

    left = max(b_left, int(x))
    top = max(b_top, int(y))
    right = min(b_right, int(x) + int(w))
    bottom = min(b_bottom, int(y) + int(h))
    clipped_w = right - left
    clipped_h = bottom - top
    if clipped_w < 32 or clipped_h < 32:
        return None
    return {"left": left, "top": top, "width": clipped_w, "height": clipped_h}


def _auto_detect_default_source() -> str:
    display = os.environ.get("DISPLAY")
    if display:
        try:
            root_res = subprocess.run(
                ["xprop", "-root", "_NET_CLIENT_LIST"],
                text=True,
                capture_output=True,
                timeout=1.5,
                check=False,
            )
            if root_res.returncode == 0 and "#" in root_res.stdout:
                wids = [w.strip() for w in root_res.stdout.split("#", 1)[1].split(",") if w.strip().startswith("0x")]
                for wid in reversed(wids):
                    geom = query_x11_window_geometry(wid)
                    if geom and geom[2] >= 240 and geom[3] >= 180:
                        meta = subprocess.run(
                            ["xprop", "-id", wid, "_NET_WM_NAME", "_NET_WM_WINDOW_TYPE"],
                            text=True,
                            capture_output=True,
                            timeout=1.0,
                            check=False,
                        )
                        if meta.returncode == 0 and is_valid_auto_window_meta(meta.stdout):
                            return f"x11:{wid}"
        except (OSError, subprocess.SubprocessError):
            pass
    return "region:0,0,1280,720"


class MonitorPipeline:
    """Applies smooth slew-limited adaptive delay over incoming monitor frames."""

    def __init__(
        self,
        frame_buffer: FrameRingBuffer,
        delay_clock: SlewedDelayClock,
    ) -> None:
        self.frame_buffer = frame_buffer
        self.delay_clock = delay_clock

    def sample_delayed(
        self,
        now_ns: int,
        dt_s: float,
        target_delay_ms: float,
    ) -> tuple[np.ndarray | None, float]:
        self.delay_clock.set_target_ms(target_delay_ms)
        delay_ms = self.delay_clock.step(dt_s)
        target_pts_ns = max(0, int(now_ns - delay_ms * 1_000_000.0))
        sampled = self.frame_buffer.sample_at(target_pts_ns)
        self.frame_buffer.prune_older_than(target_pts_ns - 1_000_000_000)
        return (None if sampled is None else sampled[1]), delay_ms


def _draw_sync_pill(frame: np.ndarray, delay_ms: float, label: str) -> np.ndarray:
    canvas = frame.copy()
    text = f"Sync: {delay_ms:.0f} ms | {label}"
    cv2.rectangle(canvas, (10, 10), (min(canvas.shape[1] - 10, 420), 42), (20, 24, 30), -1)
    cv2.putText(canvas, text, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 240, 255), 1, cv2.LINE_AA)
    return canvas


def _open_monitor_v4l2(device: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def run_worker(socket_path: str, token_file: str) -> int:
    stop_event = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())

    ipc = VideoIpcClient(socket_path=socket_path, token_path=token_file, pcm_buffer=None)
    ipc.start()

    cap_thread: threading.Thread | None = None
    v4l2_error = threading.Event()
    capture_failed = threading.Event()
    errored = False
    user_closed = False
    window_created = False

    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not ipc.state().monitor_enabled and not stop_event.is_set():
            time.sleep(0.02)
        if stop_event.is_set():
            return 0

        frame_buffer = FrameRingBuffer(max_frames=240)
        pipeline = MonitorPipeline(
            frame_buffer=frame_buffer,
            delay_clock=SlewedDelayClock(max_slew_ms_per_sec=250.0, max_delay_ms=6000.0, initial_ms=1200.0),
        )

        def capture_loop() -> None:
            sct = None
            v4l2_cap: cv2.VideoCapture | None = None
            active_raw: str | None = None
            cached_auto_source: str | None = None
            last_auto_probe = 0.0
            last_v4l2_retry = 0.0
            spec: MonitorSourceSpec | None = None
            cached_geom: tuple[int, int, int, int] | None = None
            last_geom_check = 0.0

            try:
                import mss

                sct = mss.mss()
                while not stop_event.is_set():
                    loop_t0 = time.monotonic()
                    explicit = ipc.state().monitor_source
                    if explicit:
                        raw = explicit
                        cached_auto_source = None
                    else:
                        if cached_auto_source is None or (loop_t0 - last_auto_probe) >= 1.0 and spec is not None and spec.kind == "x11" and cached_geom is None:
                            cached_auto_source = _auto_detect_default_source()
                            last_auto_probe = loop_t0
                        raw = cached_auto_source

                    if raw != active_raw:
                        active_raw = raw
                        frame_buffer.clear()
                        if v4l2_cap is not None:
                            v4l2_cap.release()
                            v4l2_cap = None
                        try:
                            spec = parse_monitor_source(raw)
                        except ValueError:
                            spec = parse_monitor_source("region:0,0,1280,720")
                        if spec.kind == "v4l2" and spec.device is not None:
                            v4l2_cap = _open_monitor_v4l2(spec.device)
                            last_v4l2_retry = loop_t0
                            if v4l2_cap.isOpened():
                                v4l2_error.clear()
                            else:
                                v4l2_error.set()
                                ipc.send_telemetry(
                                    worker="monitor",
                                    state="error",
                                    error_code="monitor_v4l2_open_failed",
                                )
                        else:
                            v4l2_error.clear()
                        cached_geom = None
                        last_geom_check = 0.0

                    assert spec is not None
                    frame_bgr: np.ndarray | None = None
                    if spec.kind == "v4l2" and v4l2_cap is not None:
                        if not v4l2_cap.isOpened():
                            now_m = time.monotonic()
                            if spec.device is not None and (now_m - last_v4l2_retry) >= 1.0:
                                last_v4l2_retry = now_m
                                v4l2_cap.release()
                                v4l2_cap = _open_monitor_v4l2(spec.device)
                                if v4l2_cap.isOpened():
                                    v4l2_error.clear()
                            time.sleep(0.05)
                            continue
                        ok, cap_frame = v4l2_cap.read()
                        if ok and cap_frame is not None:
                            frame_bgr = cap_frame
                    else:
                        if spec.kind == "x11" and spec.window_id is not None:
                            now_m = time.monotonic()
                            if cached_geom is None or (now_m - last_geom_check) >= 0.5:
                                geom = query_x11_window_geometry(spec.window_id)
                                cached_geom = geom
                                last_geom_check = now_m
                                if geom is None and not explicit:
                                    cached_auto_source = None
                            region = cached_geom
                        else:
                            region = spec.region

                        if region is not None:
                            bounds = sct.monitors[0]
                            mon = clip_capture_region(region, bounds)
                            if mon is not None:
                                try:
                                    raw_bgra = np.asarray(sct.grab(mon), dtype=np.uint8)
                                    frame_bgr = raw_bgra[:, :, :3].copy()
                                except Exception:
                                    frame_bgr = None

                    if frame_bgr is not None:
                        frame_buffer.push(time.monotonic_ns(), frame_bgr)
                    elapsed = time.monotonic() - loop_t0
                    sleep_s = (1.0 / 30.0) - elapsed
                    if sleep_s > 0:
                        time.sleep(sleep_s)
            except Exception:
                capture_failed.set()
                ipc.send_telemetry(worker="monitor", state="error", error_code="monitor_capture_failed")
            finally:
                if v4l2_cap is not None:
                    v4l2_cap.release()
                if sct is not None:
                    sct.close()

        cap_thread = threading.Thread(target=capture_loop, name="monitor-capture", daemon=True)
        cap_thread.start()

        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        window_created = True
        cv2.resizeWindow(WINDOW_TITLE, 960, 540)
        last_tick_ns = time.monotonic_ns()
        last_tel_at = 0.0

        while not stop_event.is_set():
            if capture_failed.is_set() or not cap_thread.is_alive():
                errored = True
                if not capture_failed.is_set():
                    ipc.send_telemetry(worker="monitor", state="error", error_code="monitor_capture_failed")
                return 1
            cur_state = ipc.state()
            now_ns = time.monotonic_ns()
            dt_s = max(1e-3, (now_ns - last_tick_ns) / 1e9)
            last_tick_ns = now_ns

            target_ms = float(cur_state.speaker_delay_ms or 1800)
            frame, active_delay_ms = pipeline.sample_delayed(
                now_ns=now_ns, dt_s=dt_s, target_delay_ms=target_ms
            )
            if frame is not None:
                shown = _draw_sync_pill(frame, active_delay_ms, cur_state.monitor_source or "auto")
                cv2.imshow(WINDOW_TITLE, shown)
            key = cv2.waitKey(16) & 0xFF
            if not stop_event.is_set() and (
                key == 27 or cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1
            ):
                user_closed = True
                break

            now_m = time.monotonic()
            if (now_m - last_tel_at) >= 1.0:
                last_tel_at = now_m
                if v4l2_error.is_set():
                    ipc.send_telemetry(
                        worker="monitor",
                        state="error",
                        error_code="monitor_v4l2_open_failed",
                    )
                else:
                    ipc.send_telemetry(worker="monitor", state="running")
    except Exception:
        errored = True
        ipc.send_telemetry(worker="monitor", state="error", error_code="monitor_window_failed")
        return 1
    finally:
        stop_event.set()
        if cap_thread is not None:
            cap_thread.join(timeout=1.5)
        if window_created:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if user_closed and not errored and not v4l2_error.is_set() and not capture_failed.is_set():
            ipc.send_telemetry(worker="monitor", state="stopped")
        ipc.stop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Translator incoming synchronized call monitor")
    parser.add_argument("--socket", required=True, help="Path to authenticated video.sock")
    parser.add_argument("--token-file", required=True, help="Path to daemon control.token")
    args = parser.parse_args()
    return run_worker(socket_path=args.socket, token_file=args.token_file)


if __name__ == "__main__":
    raise SystemExit(main())
