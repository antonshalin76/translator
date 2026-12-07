"""Outgoing virtual camera worker (/dev/video0 -> pose FIFO -> MuseTalk 1.5 -> /dev/video42)."""

from __future__ import annotations

import argparse
from collections import deque
import signal
import threading
import time
from typing import Callable

import cv2
import numpy as np

from face_tracker import DEFAULT_LANDMARKER_PATH, LandmarkFaceTracker
from ipc_client import VideoIpcClient
from muse_engine import DEFAULT_MODELS_DIR, MuseTalkEngine, configure_video_cache_env
from timing import FrameRingBuffer, PcmTimelineBuffer, SlewedDelayClock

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


class CameraPipeline:
    """Coordinates slewed pose delay, face tracking, and lazy MuseTalk GPU synthesis."""

    def __init__(
        self,
        frame_buffer: FrameRingBuffer,
        pcm_buffer: PcmTimelineBuffer,
        delay_clock: SlewedDelayClock,
        face_tracker: LandmarkFaceTracker,
        engine_factory: Callable[[], MuseTalkEngine],
    ) -> None:
        self.frame_buffer = frame_buffer
        self.pcm_buffer = pcm_buffer
        self.delay_clock = delay_clock
        self.face_tracker = face_tracker
        self._engine_factory = engine_factory
        self._engine: MuseTalkEngine | None = None

    def render_frame(
        self,
        now_ns: int,
        dt_s: float,
        lipsync_enabled: bool,
        target_delay_ms: float,
    ) -> np.ndarray | None:
        if not lipsync_enabled:
            self.delay_clock.reset(0.0)
            sampled = self.frame_buffer.sample_at(now_ns)
            self.frame_buffer.prune_older_than(now_ns - 6_000_000_000)
            return None if sampled is None else sampled[1]

        self.delay_clock.set_target_ms(target_delay_ms)
        delay_ms = self.delay_clock.step(dt_s)
        target_pts_ns = max(0, int(now_ns - delay_ms * 1_000_000.0))
        sampled = self.frame_buffer.sample_at(target_pts_ns)
        self.frame_buffer.prune_older_than(target_pts_ns - 500_000_000)
        if sampled is None:
            return None

        if self._engine is None:
            self._engine = self._engine_factory()

        pose_frame = sampled[1]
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
    import pyvirtualcam

    configure_video_cache_env()
    stop_event = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())

    pcm_buffer = PcmTimelineBuffer()
    frame_buffer = FrameRingBuffer(max_frames=240)
    ipc = VideoIpcClient(socket_path=socket_path, token_path=token_file, pcm_buffer=pcm_buffer)
    ipc.start()

    # Wait briefly for initial CTRL_JSON before opening devices
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not ipc.state().camera_enabled and not stop_event.is_set():
        time.sleep(0.02)

    state = ipc.state()
    cap = _open_v4l2_capture(state.camera_device)
    if not cap.isOpened():
        ipc.send_telemetry(worker="camera", state="error", active_fps=0, error_code="camera_open_failed")
        ipc.stop()
        return 1

    active_camera_dev = state.camera_device

    def capture_loop() -> None:
        nonlocal cap, active_camera_dev
        while not stop_event.is_set():
            desired_dev = ipc.state().camera_device
            if desired_dev != active_camera_dev:
                cap.release()
                cap = _open_v4l2_capture(desired_dev)
                active_camera_dev = desired_dev
            ok, frame = cap.read()
            if ok and frame is not None:
                frame_buffer.push(time.monotonic_ns(), frame)
            else:
                time.sleep(0.01)

    cap_thread = threading.Thread(target=capture_loop, name="camera-capture", daemon=True)
    cap_thread.start()

    pipeline = CameraPipeline(
        frame_buffer=frame_buffer,
        pcm_buffer=pcm_buffer,
        delay_clock=SlewedDelayClock(max_slew_ms_per_sec=250.0, max_delay_ms=6000.0),
        face_tracker=LandmarkFaceTracker(model_path=DEFAULT_LANDMARKER_PATH, detect_every=3),
        engine_factory=lambda: MuseTalkEngine(models_dir=DEFAULT_MODELS_DIR, device="cuda", fps=30),
    )
    profile_ctrl = AdaptiveProfileController()
    latencies_ms: deque[float] = deque(maxlen=30)

    try:
        vcam_dev = state.virtual_camera_device
        with pyvirtualcam.Camera(
            width=1280,
            height=720,
            fps=30,
            fmt=pyvirtualcam.PixelFormat.BGR,
            device=vcam_dev,
        ) as cam:
            last_tel_at = 0.0
            last_tick_ns = time.monotonic_ns()
            while not stop_event.is_set():
                cur_state = ipc.state()
                width, height, fps = profile_ctrl.current()
                now_ns = time.monotonic_ns()
                dt_s = max(1e-3, (now_ns - last_tick_ns) / 1e9)
                last_tick_ns = now_ns

                t0 = time.perf_counter()
                target_delay = (
                    float(cur_state.microphone_delay_ms or 1800) if cur_state.lipsync_enabled else 0.0
                )
                out_frame = pipeline.render_frame(
                    now_ns=now_ns,
                    dt_s=dt_s,
                    lipsync_enabled=cur_state.lipsync_enabled,
                    target_delay_ms=target_delay,
                )
                if out_frame is not None:
                    if out_frame.shape[1] != width or out_frame.shape[0] != height:
                        send_frame = cv2.resize(out_frame, (width, height), interpolation=cv2.INTER_AREA)
                    else:
                        send_frame = out_frame
                    if send_frame.shape[1] != 1280 or send_frame.shape[0] != 720:
                        send_frame = cv2.resize(send_frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
                    cam.send(send_frame)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    if cur_state.lipsync_enabled and len(latencies_ms) == 30:
                        p95 = float(np.percentile(list(latencies_ms), 95))
                        profile_ctrl.observe_p95_ms(p95)
                        latencies_ms.clear()

                now_mono = time.monotonic()
                if (now_mono - last_tel_at) >= 1.0:
                    last_tel_at = now_mono
                    ipc.send_telemetry(
                        worker="camera",
                        state="running",
                        active_fps=fps,
                        active_resolution=f"{width}x{height}",
                    )
                cam.sleep_until_next_frame()
    except Exception:
        ipc.send_telemetry(worker="camera", state="error", active_fps=0, error_code="virtual_camera_failed")
        return 1
    finally:
        stop_event.set()
        cap_thread.join(timeout=1.5)
        cap.release()
        ipc.send_telemetry(worker="camera", state="stopped", active_fps=0)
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
