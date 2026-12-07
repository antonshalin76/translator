from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

VIDEO_DIR = Path(__file__).resolve().parents[1]
if str(VIDEO_DIR) not in sys.path:
    sys.path.insert(0, str(VIDEO_DIR))


class VideoIpcClientTests(unittest.TestCase):
    def test_uds_handshake_receives_ctrl_and_pcm_and_sends_telemetry(self) -> None:
        from ipc_client import VideoIpcClient
        from timing import PcmTimelineBuffer

        received_telemetry: list[dict] = []

        with tempfile.TemporaryDirectory() as tmp:
            sock_path = Path(tmp) / "video.sock"
            token_path = Path(tmp) / "control.token"
            token_path.write_text("secret-token-value\n")

            ready_ev = threading.Event()

            def server_fn() -> None:
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                srv.bind(str(sock_path))
                srv.listen(1)
                ready_ev.set()
                conn, _ = srv.accept()
                with conn:
                    auth_line = b""
                    while not auth_line.endswith(b"\n"):
                        chunk = conn.recv(1)
                        if not chunk:
                            break
                        auth_line += chunk
                    assert auth_line == b"AUTH secret-token-value\n", auth_line
                    conn.sendall(b"OK\n")

                    ctrl_payload = json.dumps(
                        {
                            "camera_enabled": True,
                            "lipsync_enabled": True,
                            "camera_device": "/dev/video0",
                            "virtual_camera_device": "/dev/video42",
                            "microphone_delay_ms": 1750,
                        }
                    ).encode("utf-8")
                    conn.sendall(struct.pack("<IB", 1 + len(ctrl_payload), 2) + ctrl_payload)

                    tone_i16 = (np.ones(480, dtype=np.int16) * 4000).tobytes()
                    pcm_hdr = struct.pack("<QII", 5_000_000_000, 24000, 1750)
                    conn.sendall(
                        struct.pack("<IB", 1 + len(pcm_hdr) + len(tone_i16), 1) + pcm_hdr + tone_i16
                    )

                    hdr = conn.recv(5)
                    t_len, t_type = struct.unpack("<IB", hdr)
                    assert t_type == 3
                    tel = json.loads(conn.recv(t_len - 1).decode("utf-8"))
                    received_telemetry.append(tel)
                srv.close()

            srv_thread = threading.Thread(target=server_fn, daemon=True)
            srv_thread.start()
            ready_ev.wait(timeout=2.0)

            pcm_buf = PcmTimelineBuffer()
            client = VideoIpcClient(socket_path=sock_path, token_path=token_path, pcm_buffer=pcm_buf)
            client.start()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                snap = client.state()
                _, is_speech, _ = pcm_buf.window_at(5_000_000_000)
                if snap.lipsync_enabled and is_speech:
                    break
                time.sleep(0.01)

            snap = client.state()
            self.assertTrue(snap.camera_enabled)
            self.assertTrue(snap.lipsync_enabled)
            self.assertEqual(snap.microphone_delay_ms, 1750)
            _, is_speech, rms = pcm_buf.window_at(5_000_000_000)
            self.assertTrue(is_speech)
            self.assertGreater(rms, 0.015)

            client.send_telemetry(worker="camera", state="running", active_fps=30, active_resolution="1280x720")
            srv_thread.join(timeout=2.0)
            client.stop()

        self.assertEqual(len(received_telemetry), 1)
        self.assertEqual(received_telemetry[0]["state"], "running")
        self.assertEqual(received_telemetry[0]["active_fps"], 30)


class AdaptiveProfileAndPipelineTests(unittest.TestCase):
    def test_adaptive_profile_steps_down_and_recovers_with_hysteresis(self) -> None:
        from camera_worker import AdaptiveProfileController

        ctrl = AdaptiveProfileController(over_budget_windows=2, recover_windows=3)
        self.assertEqual(ctrl.current(), (1280, 720, 30))

        # Sustained p95 > 33.3 ms triggers step-downs
        for _ in range(2):
            ctrl.observe_p95_ms(38.0)
        self.assertEqual(ctrl.current(), (1280, 720, 25))

        for _ in range(2):
            ctrl.observe_p95_ms(45.0)
        self.assertEqual(ctrl.current(), (1280, 720, 20))

        for _ in range(2):
            ctrl.observe_p95_ms(55.0)
        self.assertEqual(ctrl.current(), (960, 540, 20))

        # Sustained headroom (<70% budget) steps back up gradually
        for _ in range(3):
            ctrl.observe_p95_ms(12.0)
        self.assertEqual(ctrl.current(), (1280, 720, 20))

        ctrl.reset()
        self.assertEqual(ctrl.current(), (1280, 720, 30))

    def test_camera_pipeline_passthrough_skips_delay_and_gpu_while_lipsync_uses_delayed_pose(self) -> None:
        from camera_worker import CameraPipeline
        from face_tracker import FaceObservation, LandmarkFaceTracker
        from muse_engine import MuseTalkEngine
        from timing import FrameRingBuffer, PcmTimelineBuffer, SlewedDelayClock

        synth_calls = 0
        tracker_built = 0

        def fake_synth(roi: np.ndarray, _audio: np.ndarray) -> np.ndarray:
            nonlocal synth_calls
            synth_calls += 1
            return np.full_like(roi, 240)

        def build_tracker() -> LandmarkFaceTracker:
            nonlocal tracker_built
            tracker_built += 1
            return LandmarkFaceTracker(
                detector=lambda f: [
                    FaceObservation(
                        box=(f.shape[1] * 0.2, f.shape[0] * 0.2, f.shape[1] * 0.8, f.shape[0] * 0.8),
                        yaw_deg=0.0,
                        confidence=0.99,
                    )
                ]
            )

        engine = MuseTalkEngine(synthesizer=fake_synth, fade_in_s=0.02, fade_out_s=0.1)
        frames = FrameRingBuffer(max_frames=32)
        pcm = PcmTimelineBuffer()
        delay_clock = SlewedDelayClock(max_slew_ms_per_sec=10_000.0)

        pipeline = CameraPipeline(
            frame_buffer=frames,
            pcm_buffer=pcm,
            delay_clock=delay_clock,
            tracker_factory=build_tracker,
            engine_factory=lambda: engine,
        )

        # Push older frame (value=30) at t=1.0s and newer frame (value=90) at t=2.0s
        f_old = np.full((64, 64, 3), 30, dtype=np.uint8)
        f_new = np.full((64, 64, 3), 90, dtype=np.uint8)
        frames.push(1_000_000_000, f_old)
        frames.push(2_000_000_000, f_new)

        # Lip-sync OFF -> raw latest frame (90), 0 ms delay, zero tracker/GPU construction
        out_off = pipeline.render_frame(
            now_ns=2_000_000_000, dt_s=0.04, lipsync_enabled=False, target_delay_ms=1000.0
        )
        self.assertIsNotNone(out_off)
        self.assertEqual(int(out_off[0, 0, 0]), 90)
        self.assertEqual(synth_calls, 0)
        self.assertEqual(tracker_built, 0)

        # Push translated speech PCM around delayed playout timestamp (~1.0s -> 2.0s)
        tone = 0.3 * np.sin(2.0 * np.pi * 220.0 * (np.arange(24000, dtype=np.float32) / 24000.0))
        pcm.push_chunk(tone.astype(np.float32), playout_end_ns=2_500_000_000)

        # Lip-sync ON with 1000 ms pose delay & scaled render_size -> scales before inference
        out_on = pipeline.render_frame(
            now_ns=2_000_000_000,
            dt_s=0.2,
            lipsync_enabled=True,
            target_delay_ms=1000.0,
            render_size=(48, 48),
            active_fps=20,
        )
        self.assertIsNotNone(out_on)
        self.assertEqual(out_on.shape[:2], (48, 48))
        self.assertEqual(synth_calls, 1)
        self.assertEqual(tracker_built, 1)
        self.assertEqual(int(out_on[0, 0, 0]), 30)
        self.assertGreater(int(out_on[27, 24, 0]), 200)

        # Turning lip-sync OFF resets reference latent and alpha on transition.
        out_back = pipeline.render_frame(
            now_ns=2_100_000_000, dt_s=0.04, lipsync_enabled=False, target_delay_ms=1000.0
        )
        self.assertEqual(int(out_back[0, 0, 0]), 90)
        self.assertEqual(engine._speech_alpha, 0.0)

    def test_synth_pacer_preserves_target_fps_on_30hz_loop(self) -> None:
        from camera_worker import SynthPacer

        pacer = SynthPacer(native_fps=30)
        ticks_ns = [round(i * (1_000_000_000 / 30.0)) for i in range(30)]
        self.assertEqual(sum(1 for t in ticks_ns if pacer.should_synthesize(t, 30)), 30)
        pacer.reset()
        self.assertEqual(sum(1 for t in ticks_ns if pacer.should_synthesize(t, 25)), 25)
        pacer.reset()
        self.assertEqual(sum(1 for t in ticks_ns if pacer.should_synthesize(t, 20)), 20)

    def test_camera_worker_import_does_not_load_torch_or_muse_engine(self) -> None:
        probe = (
            "import sys\n"
            f"sys.path.insert(0, {str(VIDEO_DIR)!r})\n"
            "import camera_worker\n"
            "assert 'torch' not in sys.modules, 'torch must remain lazy until lip-sync'\n"
            "assert 'muse_engine' not in sys.modules, 'muse_engine must remain lazy until lip-sync'\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr or res.stdout)


if __name__ == "__main__":
    unittest.main()
