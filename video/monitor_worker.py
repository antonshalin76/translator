"""Zero-CUDA incoming synchronized monitor worker displaying delayed X11 window, crop, region, or V4L2 feed."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import re
import signal
import threading
import time

import cv2
import numpy as np

from ipc_client import VideoIpcClient
from timing import FrameRingBuffer, SlewedDelayClock
from x11grab import (
    X11GrabStream,
    auto_detect_source,
    build_x11grab_command,
    clip_capture_region,
    clip_crop_to_window,
    fit_output_size,
    query_root_size,
    query_window,
)

WINDOW_TITLE = "Translator Monitor"
_PLACEHOLDER_NO_SOURCE = "No video source - select a window in Translator"


@dataclass(frozen=True, slots=True)
class MonitorSourceSpec:
    """Parsed incoming video source specification."""

    kind: str  # "x11", "region", or "v4l2"
    window_id: str | None = None
    crop: tuple[int, int, int, int] | None = None
    region: tuple[int, int, int, int] | None = None
    device: str | None = None


def parse_monitor_source(raw: str | None) -> MonitorSourceSpec:
    if not raw or not isinstance(raw, str):
        raise ValueError("empty monitor source")
    text = raw.strip()
    if text.startswith("x11:"):
        spec_body = text[4:].strip()
        if "@" in spec_body:
            wid, crop_text = spec_body.split("@", 1)
            wid = wid.strip()
            parts = crop_text.split(",")
            if len(parts) != 4:
                raise ValueError(f"invalid X11 crop spec: {text}")
            cx, cy, cw, ch = (int(p.strip()) for p in parts)
            if cx < 0 or cy < 0 or cw <= 0 or ch <= 0:
                raise ValueError(f"invalid X11 crop bounds: {text}")
            crop: tuple[int, int, int, int] | None = (cx, cy, cw, ch)
        else:
            wid = spec_body
            crop = None
        if not re.fullmatch(r"0x[0-9a-fA-F]+", wid):
            raise ValueError(f"invalid X11 window id: {text}")
        return MonitorSourceSpec(kind="x11", window_id=wid, crop=crop)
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


def _build_placeholder_frame(message: str, delay_ms: float, label: str) -> np.ndarray:
    canvas = np.full((540, 960, 3), (18, 22, 28), dtype=np.uint8)
    safe_msg = message.encode("ascii", errors="replace").decode("ascii")[:80]
    cv2.putText(
        canvas,
        safe_msg,
        (48, 280),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (215, 225, 238),
        2,
        cv2.LINE_AA,
    )
    return _draw_sync_pill(canvas, delay_ms, label)


def _should_show_placeholder(
    message: str | None,
    last_frame_at: float,
    now_m: float,
    active_delay_ms: float,
    has_frame: bool,
) -> bool:
    if not isinstance(message, str):
        return False
    grace_s = (max(0.0, active_delay_ms) / 1000.0 + 1.0) if has_frame else 1.0
    return (now_m - last_frame_at) > grace_s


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

    status_lock = threading.Lock()
    placeholder_state: dict[str, object] = {
        "message": _PLACEHOLDER_NO_SOURCE,
        "last_frame_at": time.monotonic(),
    }

    def set_status(message: str | None = None, got_frame: bool = False) -> None:
        with status_lock:
            if got_frame:
                placeholder_state["last_frame_at"] = time.monotonic()
            placeholder_state["message"] = message

    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not ipc.state().monitor_enabled and not stop_event.is_set():
            time.sleep(0.02)
        if stop_event.is_set():
            return 0
        if not ipc.state().monitor_enabled:
            return 1

        frame_buffer = FrameRingBuffer(max_frames=240)
        pipeline = MonitorPipeline(
            frame_buffer=frame_buffer,
            delay_clock=SlewedDelayClock(max_slew_ms_per_sec=250.0, max_delay_ms=6000.0, initial_ms=1200.0),
        )

        def capture_loop() -> None:
            stream = X11GrabStream()
            v4l2_cap: cv2.VideoCapture | None = None
            active_raw: str | None = None
            cached_auto_source: str | None = None
            last_auto_probe = 0.0
            spec: MonitorSourceSpec | None = None
            cached_win = None
            last_win_check = 0.0
            root_size: tuple[int, int] | None = None
            active_stream_key: tuple[object, ...] | None = None
            last_stream_retry = 0.0
            last_v4l2_retry = 0.0

            def reset_streams() -> None:
                nonlocal active_stream_key, last_stream_retry
                stream.stop()
                active_stream_key = None
                last_stream_retry = 0.0
                if v4l2_cap is not None:
                    v4l2_cap.release()

            try:
                while not stop_event.is_set():
                    loop_t0 = time.monotonic()
                    explicit = ipc.state().monitor_source
                    if explicit:
                        raw: str | None = explicit
                        cached_auto_source = None
                        last_auto_probe = 0.0
                    else:
                        if cached_auto_source is None and (last_auto_probe == 0.0 or (loop_t0 - last_auto_probe) >= 2.0):
                            cached_auto_source = auto_detect_source()
                            last_auto_probe = loop_t0
                        raw = cached_auto_source

                    if raw != active_raw:
                        active_raw = raw
                        frame_buffer.clear()
                        reset_streams()
                        v4l2_cap = None
                        v4l2_error.clear()
                        cached_win = None
                        last_win_check = 0.0
                        if raw is None:
                            spec = None
                        else:
                            try:
                                spec = parse_monitor_source(raw)
                            except ValueError:
                                spec = None
                            if spec is not None and spec.kind == "v4l2" and spec.device is not None:
                                v4l2_cap = _open_monitor_v4l2(spec.device)
                                last_v4l2_retry = loop_t0
                                if not v4l2_cap.isOpened():
                                    v4l2_error.set()
                                    ipc.send_telemetry(
                                        worker="monitor",
                                        state="error",
                                        error_code="monitor_v4l2_open_failed",
                                    )

                    if raw is None:
                        set_status(_PLACEHOLDER_NO_SOURCE)
                        time.sleep(0.05)
                        continue
                    if spec is None:
                        set_status(f"Source unavailable: {raw}")
                        time.sleep(0.05)
                        continue

                    if spec.kind == "v4l2" and v4l2_cap is not None:
                        if not v4l2_cap.isOpened():
                            if spec.device is not None and (loop_t0 - last_v4l2_retry) >= 1.0:
                                last_v4l2_retry = loop_t0
                                v4l2_cap.release()
                                v4l2_cap = _open_monitor_v4l2(spec.device)
                                if v4l2_cap.isOpened():
                                    v4l2_error.clear()
                            set_status(f"Source unavailable: {raw}")
                            time.sleep(0.05)
                            continue
                        ok, cap_frame = v4l2_cap.read()
                        if ok and cap_frame is not None:
                            frame_buffer.push(time.monotonic_ns(), cap_frame)
                            set_status(None, got_frame=True)
                        else:
                            set_status(f"Source unavailable: {raw}")
                        elapsed = time.monotonic() - loop_t0
                        sleep_s = (1.0 / 30.0) - elapsed
                        if sleep_s > 0:
                            time.sleep(sleep_s)
                        continue

                    display = os.environ.get("DISPLAY")
                    if not display:
                        stream.stop()
                        active_stream_key = None
                        set_status(f"Source unavailable: {raw}")
                        time.sleep(0.05)
                        continue

                    window_id: str | None = None
                    if spec.kind == "x11" and spec.window_id is not None:
                        if last_win_check == 0.0 or (loop_t0 - last_win_check) >= 0.5:
                            cached_win = query_window(spec.window_id)
                            last_win_check = loop_t0
                        if cached_win is None or not cached_win.viewable:
                            stream.stop()
                            active_stream_key = None
                            if not explicit:
                                cached_auto_source = None
                            set_status(f"Source unavailable: {raw}")
                            time.sleep(0.05)
                            continue
                        if spec.crop is not None:
                            grab_rect = clip_crop_to_window(spec.crop, cached_win.width, cached_win.height)
                            if grab_rect is None:
                                stream.stop()
                                active_stream_key = None
                                set_status(f"Source unavailable: {raw}")
                                time.sleep(0.05)
                                continue
                        else:
                            grab_rect = (0, 0, cached_win.width, cached_win.height)
                        window_id = spec.window_id
                    elif spec.kind == "region" and spec.region is not None:
                        if root_size is None:
                            root_size = query_root_size()
                        if root_size is None:
                            stream.stop()
                            active_stream_key = None
                            set_status(f"Source unavailable: {raw}")
                            time.sleep(0.05)
                            continue
                        clipped = clip_capture_region(
                            spec.region,
                            {"left": 0, "top": 0, "width": root_size[0], "height": root_size[1]},
                        )
                        if clipped is None:
                            stream.stop()
                            active_stream_key = None
                            set_status(f"Source unavailable: {raw}")
                            time.sleep(0.05)
                            continue
                        grab_rect = (clipped["left"], clipped["top"], clipped["width"], clipped["height"])
                    else:
                        set_status(f"Source unavailable: {raw}")
                        time.sleep(0.05)
                        continue

                    gx, gy, gw, gh = grab_rect
                    out_w, out_h = fit_output_size(gw, gh, max_w=1280, max_h=720)
                    stream_key = (window_id, gx, gy, gw, gh, out_w, out_h)

                    if stream_key != active_stream_key or (
                        not stream.is_running() and (loop_t0 - last_stream_retry) >= 1.0
                    ):
                        cmd = build_x11grab_command(
                            display,
                            window_id=window_id,
                            x=gx,
                            y=gy,
                            w=gw,
                            h=gh,
                            out_w=out_w,
                            out_h=out_h,
                            fps=30,
                        )
                        try:
                            stream.start(cmd, out_w, out_h)
                        except FileNotFoundError:
                            capture_failed.set()
                            ipc.send_telemetry(worker="monitor", state="error", error_code="monitor_capture_failed")
                            return
                        except OSError:
                            active_stream_key = stream_key
                            last_stream_retry = loop_t0
                            set_status(f"Source unavailable: {raw}")
                            time.sleep(0.05)
                            continue
                        active_stream_key = stream_key
                        last_stream_retry = loop_t0

                    if not stream.is_running():
                        set_status(f"Source unavailable: {raw}")
                        time.sleep(0.05)
                        continue

                    frame_bgr = stream.read_frame()
                    if frame_bgr is None:
                        stream.stop()
                        last_stream_retry = time.monotonic()
                        set_status(f"Source unavailable: {raw}")
                        time.sleep(0.05)
                        continue

                    frame_buffer.push(time.monotonic_ns(), frame_bgr)
                    set_status(None, got_frame=True)
            except Exception:
                capture_failed.set()
                ipc.send_telemetry(worker="monitor", state="error", error_code="monitor_capture_failed")
            finally:
                stream.stop()
                if v4l2_cap is not None:
                    v4l2_cap.release()

        cap_thread = threading.Thread(target=capture_loop, name="monitor-capture", daemon=True)
        cap_thread.start()

        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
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
            label = cur_state.monitor_source or "auto"
            with status_lock:
                msg = placeholder_state["message"]
                last_frame_at = float(placeholder_state["last_frame_at"])
            if _should_show_placeholder(
                msg if isinstance(msg, str) else None,
                last_frame_at,
                time.monotonic(),
                active_delay_ms,
                has_frame=frame is not None,
            ):
                shown = _build_placeholder_frame(str(msg), active_delay_ms, label)
                cv2.imshow(WINDOW_TITLE, shown)
            elif frame is not None:
                shown = _draw_sync_pill(frame, active_delay_ms, label)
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
