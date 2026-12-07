from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

VIDEO_DIR = Path(__file__).resolve().parents[1]
if str(VIDEO_DIR) not in sys.path:
    sys.path.insert(0, str(VIDEO_DIR))


class SlewedDelayClockTests(unittest.TestCase):
    def test_slews_gradually_without_jumping_and_clamps_bounds(self) -> None:
        from timing import SlewedDelayClock

        clock = SlewedDelayClock(max_slew_ms_per_sec=200.0, max_delay_ms=5000.0)
        self.assertEqual(clock.current_ms, 0.0)

        clock.set_target_ms(2000.0)
        # Over 0.5 s at 200 ms/s, delay may increase by at most 100 ms.
        d1 = clock.step(dt_s=0.5)
        self.assertAlmostEqual(d1, 100.0, places=3)

        # Clamping upper bound
        clock.set_target_ms(9999.0)
        d2 = clock.step(dt_s=60.0)
        self.assertEqual(d2, 5000.0)

        # Decreasing back down is also slew-limited
        clock.set_target_ms(0.0)
        d3 = clock.step(dt_s=1.0)
        self.assertAlmostEqual(d3, 4800.0, places=3)


class FrameRingBufferTests(unittest.TestCase):
    def test_returns_delayed_frame_and_prunes_stale_entries(self) -> None:
        from timing import FrameRingBuffer

        buf = FrameRingBuffer(max_frames=10)
        for i in range(6):
            frame = np.full((8, 8, 3), i, dtype=np.uint8)
            buf.push(pts_ns=i * 100_000_000, frame=frame)  # 0ms .. 500ms

        sampled = buf.sample_at(target_pts_ns=250_000_000)
        self.assertIsNotNone(sampled)
        pts, frame = sampled
        self.assertEqual(pts, 200_000_000)
        self.assertEqual(int(frame[0, 0, 0]), 2)

        # Prune frames strictly older than cutoff while keeping latest <= cutoff
        buf.prune_older_than(cutoff_pts_ns=200_000_000)
        self.assertEqual(len(buf), 4)


class PcmTimelineBufferTests(unittest.TestCase):
    def test_aligns_24khz_pcm_chunks_to_16khz_window_and_detects_silence(self) -> None:
        from timing import PcmTimelineBuffer

        buf = PcmTimelineBuffer(sample_rate_in=24000, sample_rate_out=16000, max_duration_s=10.0)
        # Push 1.0 s of 440 Hz tone ending at t = 2.0 s
        t = np.arange(24000, dtype=np.float32) / 24000.0
        tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        buf.push_chunk(pcm_24k=tone, playout_end_ns=2_000_000_000)

        # Sample 600 ms window centered around 1.5 s (200 ms left, 400 ms right)
        window, is_speech, rms = buf.window_at(pts_ns=1_500_000_000, left_ms=200.0, right_ms=400.0)
        self.assertEqual(window.shape, (9600,))
        self.assertTrue(is_speech)
        self.assertGreater(rms, 0.05)

        # Sample well outside chunk (silence)
        silent_win, is_speech_silent, rms_silent = buf.window_at(
            pts_ns=8_000_000_000, left_ms=200.0, right_ms=400.0
        )
        self.assertEqual(silent_win.shape, (9600,))
        self.assertFalse(is_speech_silent)
        self.assertLess(rms_silent, 1e-4)

    def test_concurrent_push_and_window_at_are_thread_safe(self) -> None:
        from timing import PcmTimelineBuffer

        buf = PcmTimelineBuffer(sample_rate_in=24000, sample_rate_out=16000, max_duration_s=1.0)
        errors: list[BaseException] = []
        chunk = np.full(480, 1200, dtype=np.int16)

        def writer() -> None:
            try:
                for i in range(120):
                    buf.push_chunk(chunk, playout_end_ns=1_000_000_000 + i * 20_000_000)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def reader() -> None:
            try:
                for i in range(120):
                    buf.window_at(1_000_000_000 + i * 20_000_000)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        tw = threading.Thread(target=writer)
        tr = threading.Thread(target=reader)
        tw.start()
        tr.start()
        tw.join(timeout=5.0)
        tr.join(timeout=5.0)
        self.assertEqual(errors, [])


class FaceTrackerTests(unittest.TestCase):
    def test_ema_box_smoothing_feathered_jaw_mask_and_multiface_guard(self) -> None:
        from face_tracker import LandmarkFaceTracker, FaceObservation, build_feathered_jaw_mask

        mask = build_feathered_jaw_mask(height=256, width=256)
        self.assertEqual(mask.shape, (256, 256))
        self.assertEqual(mask.dtype, np.float32)
        # Top forehead corner must be 0; lower mouth center must be ~1.0; boundary must be smooth (not binary)
        self.assertLess(float(mask[10, 10]), 0.01)
        self.assertGreater(float(mask[175, 128]), 0.95)
        intermediate = mask[(mask > 0.1) & (mask < 0.9)]
        self.assertGreater(intermediate.size, 50)

        # Inject deterministic synthetic detections via custom detector callable
        observations = [
            [FaceObservation(box=(100.0, 100.0, 300.0, 300.0), yaw_deg=5.0, confidence=0.95)],
            [FaceObservation(box=(120.0, 100.0, 320.0, 300.0), yaw_deg=6.0, confidence=0.95)],
            [
                FaceObservation(box=(120.0, 100.0, 320.0, 300.0), yaw_deg=5.0, confidence=0.95),
                FaceObservation(box=(400.0, 100.0, 550.0, 250.0), yaw_deg=2.0, confidence=0.90),
            ],
            [FaceObservation(box=(120.0, 100.0, 320.0, 300.0), yaw_deg=55.0, confidence=0.95)],
        ]
        idx = {"i": 0}

        def fake_detector(_frame: np.ndarray) -> list[FaceObservation]:
            out = observations[idx["i"]]
            idx["i"] += 1
            return out

        tracker = LandmarkFaceTracker(detector=fake_detector, ema_alpha=0.5, max_yaw_deg=35.0)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        r1 = tracker.track(dummy_frame)
        self.assertTrue(r1.active)
        self.assertEqual(r1.box, (100, 100, 300, 300))

        # Second frame moves box by +20 px -> EMA(0.5) moves by +10 px -> x1=110
        r2 = tracker.track(dummy_frame)
        self.assertTrue(r2.active)
        self.assertEqual(r2.box[0], 110)

        # Multi-face -> bypass passthrough
        r3 = tracker.track(dummy_frame)
        self.assertFalse(r3.active)

        # Extreme yaw -> bypass passthrough
        r4 = tracker.track(dummy_frame)
        self.assertFalse(r4.active)

        # Jaw mask LRU cache is bounded (<= 32)
        build_feathered_jaw_mask.cache_clear()
        for size in range(40, 80):
            _ = build_feathered_jaw_mask(size, size)
        self.assertLessEqual(build_feathered_jaw_mask.cache_info().currsize, 32)

        # Resolution change resets cached detections and EMA immediately even with detect_every=3
        detect_calls = 0

        def scaled_detector(frame: np.ndarray) -> list[FaceObservation]:
            nonlocal detect_calls
            detect_calls += 1
            h, w = frame.shape[:2]
            return [FaceObservation(box=(0.1 * w, 0.1 * h, 0.5 * w, 0.5 * h), yaw_deg=0.0, confidence=0.95)]

        res_tracker = LandmarkFaceTracker(detector=scaled_detector, ema_alpha=0.5, detect_every=3)
        hd = np.zeros((720, 1280, 3), dtype=np.uint8)
        sd = np.zeros((540, 960, 3), dtype=np.uint8)
        r_hd = res_tracker.track(hd)
        self.assertEqual(r_hd.box, (128, 72, 640, 360))
        r_sd = res_tracker.track(sd)
        self.assertEqual(detect_calls, 2)
        self.assertEqual(r_sd.box, (96, 54, 480, 270))


class MuseEngineCoreTests(unittest.TestCase):
    def test_cache_dir_uses_xdg_state_home_for_systemd_hardening(self) -> None:
        from muse_engine import configure_video_cache_env

        with tempfile.TemporaryDirectory() as tmp:
            env: dict[str, str] = {"XDG_STATE_HOME": tmp}
            cache_dir = configure_video_cache_env(env)
            expected = Path(tmp) / "translator" / "video-cache"
            self.assertEqual(cache_dir, expected)
            self.assertTrue(expected.is_dir())
            self.assertTrue(env["TORCHINDUCTOR_CACHE_DIR"].startswith(str(expected)))
            self.assertTrue(env["TRITON_CACHE_DIR"].startswith(str(expected)))
            self.assertTrue(env["XDG_CACHE_HOME"].startswith(str(expected)))

    def test_silence_gating_crossfades_without_calling_diffusion_when_faded_out(self) -> None:
        from muse_engine import MuseTalkEngine

        synth_calls = 0

        def fake_synthesize(roi_bgr: np.ndarray, audio_16k: np.ndarray) -> np.ndarray:
            nonlocal synth_calls
            synth_calls += 1
            return np.full_like(roi_bgr, 200)

        engine = MuseTalkEngine(synthesizer=fake_synthesize, fade_in_s=0.1, fade_out_s=0.2)
        self.assertTrue(hasattr(engine, "set_fps"))
        roi = np.full((64, 64, 3), 50, dtype=np.uint8)
        mask = np.ones((64, 64), dtype=np.float32)
        audio = np.zeros(9600, dtype=np.float32)

        # Initial silence -> zero diffusion calls, returns input untouched
        out_idle = engine.process_roi(roi, mask=mask, audio_16k=audio, is_speech=False, dt_s=0.04)
        self.assertEqual(synth_calls, 0)
        self.assertTrue(np.array_equal(out_idle, roi))

        # Active speech -> ramps up alpha and synthesizes
        out_speech = engine.process_roi(roi, mask=mask, audio_16k=audio, is_speech=True, dt_s=0.1)
        self.assertEqual(synth_calls, 1)
        self.assertEqual(int(out_speech[32, 32, 0]), 200)

        # Transition to silence -> smoothly decays before stopping GPU synthesis
        out_fade = engine.process_roi(roi, mask=mask, audio_16k=audio, is_speech=False, dt_s=0.1)
        self.assertEqual(synth_calls, 2)
        self.assertGreater(int(out_fade[32, 32, 0]), 50)
        self.assertLess(int(out_fade[32, 32, 0]), 200)

        out_off = engine.process_roi(roi, mask=mask, audio_16k=audio, is_speech=False, dt_s=0.2)
        self.assertEqual(synth_calls, 2)
        self.assertTrue(np.array_equal(out_off, roi))

        _ = engine.process_roi(roi, mask=mask, audio_16k=audio, is_speech=True, dt_s=0.1)
        self.assertGreater(engine._speech_alpha, 0.0)
        engine.reset_reference()
        self.assertEqual(engine._speech_alpha, 0.0)

    def test_gpu_log_mel_30s_matches_whisper_feature_extractor(self) -> None:
        import torch
        from transformers import WhisperFeatureExtractor
        from muse_engine import extract_whisper_mel_torch

        rng = np.random.default_rng(11)
        audio = rng.uniform(-0.5, 0.5, size=9600).astype(np.float32)

        fe = WhisperFeatureExtractor(feature_size=80, sampling_rate=16000)
        ref_30s = fe(audio, sampling_rate=16000, return_tensors="np")["input_features"][0]

        got_30s = extract_whisper_mel_torch(torch.from_numpy(audio)).cpu().numpy()
        self.assertEqual(got_30s.shape, (80, 3000))

        max_abs_diff = float(np.max(np.abs(ref_30s - got_30s)))
        cos = float(
            np.dot(ref_30s.ravel(), got_30s.ravel())
            / (np.linalg.norm(ref_30s) * np.linalg.norm(got_30s) + 1e-8)
        )
        self.assertLess(max_abs_diff, 1e-4)
        self.assertGreater(cos, 0.9999)


if __name__ == "__main__":
    unittest.main()
