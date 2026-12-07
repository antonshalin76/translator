"""Outgoing virtual camera worker (/dev/video0 -> pose FIFO -> MuseTalk 1.5 -> /dev/video42)."""

from __future__ import annotations

import argparse
from collections import deque
import signal
import threading
import time
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np

from face_tracker import DEFAULT_LANDMARKER_PATH, LandmarkFaceTracker
from ipc_client import VideoIpcClient
from timing import FrameRingBuffer, PcmTimelineBuffer, SlewedDelayClock

if TYPE_CHECKING:
    from muse_engine import MuseTalkEngine


def _default_engine_factory() -> "MuseTalkEngine":
    from muse_engine import DEFAULT_MODELS_DIR, MuseTalkEngine

    return MuseTalkEngine(models_dir=DEFAULT_MODELS_DIR, device="cuda", fps=30)

DEFAULT_PROFILES: tuple[tuple[int, int, int], ...] = (
    (1280, 720, 30),
    (1280, 720, 25),
    (1280, 720, 20),
    (960, 540, 20),
)


class AdaptiveProfileController:
    """Steps FPS and resolution down on GPU overload and restores cleanly with hysteresis."""

    def __init__(
        self,
        profiles: tuple[tuple[int, int, int], ...] = DEFAULT_PROFILES,
        over_budget_windows: int = 3,
        recover_windows: int = 8,
    ) -> None:
        self.profiles = profiles
        self.over_budget_windows = max(1, int(over_budget_windows))
        self.recover_windows = max(1, int(recover_windows))
        self._idx = 0
        self._over_streak = 0
        self._under_streak = 0

    def current(self) -> tuple[int, int, int]:
        return self.profiles[self._idx]

    def budget_ms(self) -> float:
        return 1000.0 / float(self.profiles[self._idx][2])

    def reset(self) -> None:
        self._idx = 0
        self._over_streak = 0
        self._under_streak = 0

    def observe_p95_ms(self, p95_ms: float) -> tuple[int, int, int]:
        budget = self.budget_ms()
        if p95_ms > budget * 1.05:
            self._over_streak += 1
            self._under_streak = 0
            if self._over_streak >= self.over_budget_windows and self._idx + 1 < len(self.profiles):
                self._idx += 1
                self._over_streak = 0
        elif p95_ms < budget * 0.70 and self._idx > 0:
            self._under_streak += 1
            self._over_streak = 0
            if self._under_streak >= self.recover_windows:
                self._idx -= 1
                self._under_streak = 0
        else:
            self._over_streak = 0
            self._under_streak = 0
        return self.profiles[self._idx]


class SynthPacer:
    """Phase-preserving deadline accumulator for adaptive FPS synthesis inside a 30 Hz loop."""

    def __init__(self, native_fps: int = 30, lead_tolerance_ns: int = 2_000_000) -> None:
        self.native_fps = max(1, int(native_fps))
        self.lead_tolerance_ns = max(0, int(lead_tolerance_ns))
        self._active_fps: int | None = None
        self._next_due_ns: int = 0

    def reset(self) -> None:
        self._active_fps = None
        self._next_due_ns = 0

    def should_synthesize(self, now_ns: int, target_fps: int) -> bool:
        fps = max(1, int(target_fps))
        if fps >= self.native_fps:
            self._active_fps = fps
            self._next_due_ns = 0
            return True
        interval_ns = round(1_000_000_000 / fps)
        if self._active_fps != fps or self._next_due_ns == 0:
            self._active_fps = fps
            self._next_due_ns = now_ns + interval_ns
            return True
        if now_ns + self.lead_tolerance_ns < self._next_due_ns:
            return False
        self._next_due_ns += interval_ns
        if self._next_due_ns + interval_ns < now_ns:
            self._next_due_ns = now_ns + interval_ns
        return True


class CameraPipeline:
    """Coordinates slewed pose delay, lazy face tracking, and lazy MuseTalk GPU synthesis."""

    def __init__(
        self,
        frame_buffer: FrameRingBuffer,
        pcm_buffer: PcmTimelineBuffer,
        delay_clock: SlewedDelayClock,
        face_tracker: LandmarkFaceTracker | None = None,
        engine_factory: Callable[[], MuseTalkEngine] | None = None,
        tracker_factory: Callable[[], LandmarkFaceTracker] | None = None,
    ) -> None:
        self.frame_buffer = frame_buffer
        self.pcm_buffer = pcm_buffer
        self.delay_clock = delay_clock
        self.face_tracker = face_tracker
        self._tracker_factory = tracker_factory or (
            lambda: LandmarkFaceTracker(model_path=DEFAULT_LANDMARKER_PATH, detect_every=3)
        )
        self._engine_factory = engine_factory or _default_engine_factory
        self._engine: MuseTalkEngine | None = None
        self._was_lipsync = False

    def reset_reference(self) -> None:
        if self._engine is not None and hasattr(self._engine, "reset_reference"):
            self._engine.reset_reference()
        if self.face_tracker is not None and hasattr(self.face_tracker, "reset"):
            self.face_tracker.reset()

    def render_frame(
        self,
        now_ns: int,
        dt_s: float,
        lipsync_enabled: bool,
        target_delay_ms: float,
        render_size: tuple[int, int] | None = None,
        active_fps: int = 30,
    ) -> np.ndarray | None:
        if not lipsync_enabled:
            if self._was_lipsync:
                self.reset_reference()
                self._was_lipsync = False
            self.delay_clock.reset(0.0)
            sampled = self.frame_buffer.sample_at(now_ns)
            self.frame_buffer.prune_older_than(now_ns - 6_000_000_000)
            return None if sampled is None else sampled[1]

        self._was_lipsync = True

        self.delay_clock.set_target_ms(target_delay_ms)
        delay_ms = self.delay_clock.step(dt_s)
        target_pts_ns = max(0, int(now_ns - delay_ms * 1_000_000.0))
        sampled = self.frame_buffer.sample_at(target_pts_ns)
        self.frame_buffer.prune_older_than(target_pts_ns - 500_000_000)
        if sampled is None:
            return None

        if self.face_tracker is None:
            self.face_tracker = self._tracker_factory()
        if self._engine is None:
            self._engine = self._engine_factory()
        if hasattr(self._engine, "set_fps"):
            self._engine.set_fps(active_fps)

        pose_frame = sampled[1]
        if render_size is not None and (
            pose_frame.shape[1] != render_size[0] or pose_frame.shape[0] != render_size[1]
        ):
            pose_frame = cv2.resize(pose_frame, render_size, interpolation=cv2.INTER_AREA)

        tracked = self.face_tracker.track(pose_frame)
        if not tracked.active or tracked.box is None or tracked.mask is None:
            return pose_frame

        audio_16k, is_speech, _ = self.pcm_buffer.window_at(now_ns, left_ms=400.0, right_ms=200.0)
        x1, y1, x2, y2 = tracked.box
        roi = pose_frame[y1:y2, x1:x2]
        out_roi = self._engine.process_roi(
            roi, mask=tracked.mask, audio_16k=audio_16k, is_speech=is_speech, dt_s=dt_s
        )
        if out_roi is roi:
            return pose_frame
        composed = pose_frame.copy()
        composed[y1:y2, x1:x2] = out_roi
        return composed


def _open_v4l2_capture(device: str) -> cv2.VideoCapture:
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

    pcm_buffer = PcmTimelineBuffer()
    frame_buffer = FrameRingBuffer(max_frames=240)
    ipc = VideoIpcClient(socket_path=socket_path, token_path=token_file, pcm_buffer=pcm_buffer)
    ipc.start()

    cap_thread: threading.Thread | None = None
    cap_ready = threading.Event()
    cap_init_failed = threading.Event()
    capture_error = threading.Event()
    capture_failed = threading.Event()
    reset_ref_event = threading.Event()

    try:
        # Wait briefly for initial CTRL_JSON before opening devices
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not ipc.state().camera_enabled and not stop_event.is_set():
            time.sleep(0.02)
        if stop_event.is_set():
            return 0
        if not ipc.state().camera_enabled:
            return 1

        import pyvirtualcam

        initial_camera_dev = ipc.state().camera_device

        def capture_loop() -> None:
            cap: cv2.VideoCapture | None = None
            active_camera_dev = initial_camera_dev
            last_retry_at = 0.0
            try:
                cap = _open_v4l2_capture(active_camera_dev)
                if not cap.isOpened():
                    cap_init_failed.set()
                    capture_error.set()
                    ipc.send_telemetry(
                        worker="camera",
                        state="error",
                        active_fps=0,
                        error_code="camera_open_failed",
                    )
                    return
                cap_ready.set()

                while not stop_event.is_set():
                    desired_dev = ipc.state().camera_device
                    if desired_dev != active_camera_dev:
                        cap.release()
                        frame_buffer.clear()
                        reset_ref_event.set()
                        cap = _open_v4l2_capture(desired_dev)
                        active_camera_dev = desired_dev
                        last_retry_at = time.monotonic()
                        if cap.isOpened():
                            capture_error.clear()
                        else:
                            capture_error.set()
                            ipc.send_telemetry(
                                worker="camera",
                                state="error",
                                active_fps=0,
                                error_code="camera_open_failed",
                            )
                    if not cap.isOpened():
                        now_m = time.monotonic()
                        if (now_m - last_retry_at) >= 1.0:
                            last_retry_at = now_m
                            cap.release()
                            cap = _open_v4l2_capture(active_camera_dev)
                            if cap.isOpened():
                                capture_error.clear()
                        time.sleep(0.05)
                        continue
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        frame_buffer.push(time.monotonic_ns(), frame)
                    else:
                        time.sleep(0.01)
            except Exception:
                capture_failed.set()
                ipc.send_telemetry(
                    worker="camera",
                    state="error",
                    active_fps=0,
                    error_code="camera_capture_failed",
                )
            finally:
                cap_ready.set()
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        cap_thread = threading.Thread(target=capture_loop, name="camera-capture", daemon=True)
        cap_thread.start()
        if not cap_ready.wait(timeout=4.0):
            ipc.send_telemetry(
                worker="camera",
                state="error",
                active_fps=0,
                error_code="camera_open_failed",
            )
            return 1
        if cap_init_failed.is_set() or capture_failed.is_set():
            return 1

        pipeline = CameraPipeline(
            frame_buffer=frame_buffer,
            pcm_buffer=pcm_buffer,
            delay_clock=SlewedDelayClock(max_slew_ms_per_sec=250.0, max_delay_ms=6000.0),
            tracker_factory=lambda: LandmarkFaceTracker(
                model_path=DEFAULT_LANDMARKER_PATH, detect_every=3
            ),
            engine_factory=_default_engine_factory,
        )
        profile_ctrl = AdaptiveProfileController()
        pacer = SynthPacer(native_fps=30)
        latencies_ms: deque[float] = deque(maxlen=30)

        vcam_dev = ipc.state().virtual_camera_device
        with pyvirtualcam.Camera(
            width=1280,
            height=720,
            fps=30,
            fmt=pyvirtualcam.PixelFormat.BGR,
            device=vcam_dev,
        ) as cam:
            last_tel_at = 0.0
            last_tick_ns = time.monotonic_ns()
            last_synth_ns = 0
            last_synth_frame: np.ndarray | None = None
            lipsync_failed = False
            while not stop_event.is_set():
                if capture_failed.is_set() or not cap_thread.is_alive():
                    if not capture_failed.is_set():
                        ipc.send_telemetry(
                            worker="camera",
                            state="error",
                            active_fps=0,
                            error_code="camera_capture_failed",
                        )
                    return 1
                cur_state = ipc.state()
                if reset_ref_event.is_set():
                    reset_ref_event.clear()
                    pipeline.reset_reference()
                    pacer.reset()
                    last_synth_frame = None
                    last_synth_ns = 0

                now_ns = time.monotonic_ns()
                dt_s = max(1e-3, (now_ns - last_tick_ns) / 1e9)
                last_tick_ns = now_ns

                if not cur_state.lipsync_enabled:
                    if lipsync_failed:
                        lipsync_failed = False
                        last_tel_at = 0.0
                    profile_ctrl.reset()
                    pacer.reset()
                    latencies_ms.clear()
                    last_synth_frame = None
                    last_synth_ns = 0
                    width, height, fps = (1280, 720, 30)
                    out_frame = pipeline.render_frame(
                        now_ns=now_ns,
                        dt_s=dt_s,
                        lipsync_enabled=False,
                        target_delay_ms=0.0,
                    )
                elif lipsync_failed:
                    width, height, fps = (1280, 720, 30)
                    out_frame = pipeline.render_frame(
                        now_ns=now_ns,
                        dt_s=dt_s,
                        lipsync_enabled=False,
                        target_delay_ms=0.0,
                    )
                else:
                    width, height, fps = profile_ctrl.current()
                    if last_synth_frame is None or pacer.should_synthesize(now_ns, fps):
                        t0 = time.perf_counter()
                        target_delay = float(cur_state.microphone_delay_ms or 1800)
                        synth_dt = dt_s if last_synth_ns == 0 else max(1e-3, (now_ns - last_synth_ns) / 1e9)
                        try:
                            rendered = pipeline.render_frame(
                                now_ns=now_ns,
                                dt_s=synth_dt,
                                lipsync_enabled=True,
                                target_delay_ms=target_delay,
                                render_size=(width, height),
                                active_fps=fps,
                            )
                        except Exception:
                            lipsync_failed = True
                            profile_ctrl.reset()
                            pacer.reset()
                            latencies_ms.clear()
                            last_synth_frame = None
                            last_synth_ns = 0
                            width, height, fps = (1280, 720, 30)
                            out_frame = pipeline.render_frame(
                                now_ns=now_ns,
                                dt_s=dt_s,
                                lipsync_enabled=False,
                                target_delay_ms=0.0,
                            )
                            if not capture_error.is_set():
                                ipc.send_telemetry(
                                    worker="camera",
                                    state="running",
                                    active_fps=30,
                                    active_resolution="1280x720",
                                    error_code="lipsync_failed",
                                )
                                last_tel_at = time.monotonic()
                        else:
                            if rendered is not None:
                                last_synth_ns = now_ns
                                last_synth_frame = rendered
                                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                                if len(latencies_ms) == 30:
                                    p95 = float(np.percentile(list(latencies_ms), 95))
                                    profile_ctrl.observe_p95_ms(p95)
                                    latencies_ms.clear()
                            out_frame = last_synth_frame
                    else:
                        out_frame = last_synth_frame

                if out_frame is not None:
                    if out_frame.shape[1] != 1280 or out_frame.shape[0] != 720:
                        send_frame = cv2.resize(out_frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
                    else:
                        send_frame = out_frame
                    cam.send(send_frame)

                now_mono = time.monotonic()
                if (now_mono - last_tel_at) >= 1.0:
                    last_tel_at = now_mono
                    if capture_error.is_set():
                        ipc.send_telemetry(
                            worker="camera",
                            state="error",
                            active_fps=0,
                            error_code="camera_open_failed",
                        )
                    elif lipsync_failed:
                        ipc.send_telemetry(
                            worker="camera",
                            state="running",
                            active_fps=30,
                            active_resolution="1280x720",
                            error_code="lipsync_failed",
                        )
                    else:
                        ipc.send_telemetry(
                            worker="camera",
                            state="running",
                            active_fps=fps,
                            active_resolution=f"{width}x{height}",
                        )
                if out_frame is not None:
                    cam.sleep_until_next_frame()
                else:
                    time.sleep(0.01)
    except Exception:
        ipc.send_telemetry(worker="camera", state="error", active_fps=0, error_code="virtual_camera_failed")
        return 1
    finally:
        stop_event.set()
        if cap_thread is not None:
            cap_thread.join(timeout=1.5)
        ipc.stop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Translator outgoing camera + lip-sync worker")
    parser.add_argument("--socket", required=True, help="Path to authenticated video.sock")
    parser.add_argument("--token-file", required=True, help="Path to daemon control.token")
    args = parser.parse_args()
    return run_worker(socket_path=args.socket, token_file=args.token_file)


if __name__ == "__main__":
    raise SystemExit(main())
