"""RTX 4080 benchmark for the locked TAESD + compiled UNet/VAE + 30s Whisper pipeline."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch

VIDEO_DIR = Path(__file__).resolve().parent
if str(VIDEO_DIR) not in sys.path:
    sys.path.insert(0, str(VIDEO_DIR))

from face_tracker import DEFAULT_LANDMARKER_PATH, LandmarkFaceTracker, MediaPipeFaceDetector
from muse_engine import DEFAULT_MODELS_DIR, MuseTalkEngine, configure_video_cache_env, extract_whisper_mel_torch
from timing import PcmTimelineBuffer

REPORT_PATH = Path("/tmp/translator-video-stage1-benchmark.json")


def _synthesize_speech_like_24k(duration_s: float = 2.0) -> np.ndarray:
    n = int(round(duration_s * 24000))
    t = np.arange(n, dtype=np.float32) / 24000.0
    f0 = 135.0 + 25.0 * np.sin(2.0 * math.pi * 2.5 * t)
    carrier = (
        0.50 * np.sin(2.0 * math.pi * f0 * t)
        + 0.30 * np.sin(2.0 * math.pi * 2.0 * f0 * t)
        + 0.15 * np.sin(2.0 * math.pi * 3.0 * f0 * t)
    )
    envelope = 0.35 + 0.30 * np.sin(2.0 * math.pi * 4.0 * t)
    return (carrier * envelope).astype(np.float32)


def probe_camera_mjpg(device_index: int = 0, duration_s: float = 2.0) -> tuple[dict[str, Any], np.ndarray | None]:
    ctrl_out = ""
    try:
        res = subprocess.run(
            ["v4l2-ctl", "-d", f"/dev/video{device_index}", "--get-ctrl", "exposure_dynamic_framerate"],
            text=True,
            capture_output=True,
            timeout=2.0,
            check=False,
        )
        ctrl_out = res.stdout.strip() or res.stderr.strip()
    except OSError:
        ctrl_out = "unavailable"

    cap = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
    if not cap.isOpened():
        return {"opened": False, "device": f"/dev/video{device_index}", "exposure_ctrl": ctrl_out}, None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    for _ in range(5):
        cap.read()

    sampled_frames: list[np.ndarray] = []
    frames = 0
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) < duration_s:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frames += 1
        if frames % 10 == 1:
            sampled_frames.append(frame.copy())
    elapsed = max(1e-6, time.perf_counter() - t0)

    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
    info = {
        "opened": True,
        "device": f"/dev/video{device_index}",
        "fourcc": fourcc_str,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "reported_fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 2),
        "captured_frames": frames,
        "elapsed_s": round(elapsed, 3),
        "captured_fps": round(frames / elapsed, 2),
        "exposure_dynamic_framerate": ctrl_out,
    }
    cap.release()

    detector = MediaPipeFaceDetector(DEFAULT_LANDMARKER_PATH)
    for candidate in sampled_frames:
        if len(detector(candidate)) == 1:
            info["detected_single_face_live"] = True
            return info, candidate
    info["detected_single_face_live"] = False
    return info, (sampled_frames[-1] if sampled_frames else None)


def benchmark_whisper_30s(models_dir: Path, prompt_start: int = 16) -> dict[str, Any]:
    from transformers import WhisperFeatureExtractor, WhisperModel

    whisper_dir = str(models_dir / "whisper")
    fe = WhisperFeatureExtractor.from_pretrained(whisper_dir, local_files_only=True)
    encoder = (
        WhisperModel.from_pretrained(whisper_dir, local_files_only=True, torch_dtype=torch.float16)
        .encoder.eval()
        .to("cuda")
    )
    buf = PcmTimelineBuffer()
    buf.push_chunk(_synthesize_speech_like_24k(1.0), playout_end_ns=1_000_000_000)
    audio_600ms, _, _ = buf.window_at(pts_ns=600_000_000)

    with torch.inference_mode():
        mel_ref = fe(audio_600ms, sampling_rate=16000, return_tensors="pt").input_features.to(
            device="cuda", dtype=torch.float16
        )
        wav_t = torch.from_numpy(audio_600ms).to(device="cuda", dtype=torch.float32)
        mel_gpu = extract_whisper_mel_torch(wav_t).unsqueeze(0).to(dtype=torch.float16)
        states_ref = encoder(mel_ref, output_hidden_states=True).hidden_states
        states_gpu = encoder(mel_gpu, output_hidden_states=True).hidden_states
        p_ref = torch.stack([s[:, prompt_start : prompt_start + 10] for s in states_ref], dim=2).flatten(1, 2)
        p_gpu = torch.stack([s[:, prompt_start : prompt_start + 10] for s in states_gpu], dim=2).flatten(1, 2)
        cos = float(torch.nn.functional.cosine_similarity(p_ref.float().reshape(1, -1), p_gpu.float().reshape(1, -1)).item())

        for _ in range(5):
            encoder(extract_whisper_mel_torch(wav_t).unsqueeze(0).to(dtype=torch.float16), output_hidden_states=True)
        torch.cuda.synchronize()
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            encoder(extract_whisper_mel_torch(wav_t).unsqueeze(0).to(dtype=torch.float16), output_hidden_states=True)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)

    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    return {"prompt_cosine_vs_hf_30s": round(cos, 6), "whisper_30s_gpu_mel_p50_ms": round(float(np.percentile(times, 50)), 3)}


def benchmark_mode(
    mode_name: str,
    compile_mode: str,
    is_speech: bool,
    frame_bgr: np.ndarray,
    models_dir: Path,
    num_frames: int = 150,
    detect_every: int = 3,
) -> dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_init0 = time.perf_counter()
    engine = MuseTalkEngine(models_dir=models_dir, device="cuda", fps=30, compile_mode=compile_mode)
    tracker = LandmarkFaceTracker(detect_every=detect_every, ema_alpha=0.35)
    buf = PcmTimelineBuffer()
    pcm = _synthesize_speech_like_24k(1.0) if is_speech else np.zeros(24000, dtype=np.float32)
    buf.push_chunk(pcm, playout_end_ns=1_000_000_000)
    audio_16k, speech_flag, _ = buf.window_at(pts_ns=600_000_000)

    for _ in range(10 if compile_mode != "eager" else 4):
        tracked = tracker.track(frame_bgr)
        if tracked.active and tracked.box is not None and tracked.mask is not None:
            x1, y1, x2, y2 = tracked.box
            engine.process_roi(frame_bgr[y1:y2, x1:x2], mask=tracked.mask, audio_16k=audio_16k, is_speech=speech_flag, dt_s=0.033)
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t_init0

    detect_ms, gen_ms = [], []
    for _ in range(num_frames):
        t0 = time.perf_counter()
        tracked = tracker.track(frame_bgr)
        detect_ms.append((time.perf_counter() - t0) * 1000.0)
        if tracked.active and tracked.box is not None and tracked.mask is not None:
            x1, y1, x2, y2 = tracked.box
            tg0 = time.perf_counter()
            engine.process_roi(frame_bgr[y1:y2, x1:x2], mask=tracked.mask, audio_16k=audio_16k, is_speech=speech_flag, dt_s=0.033)
            torch.cuda.synchronize()
            gen_ms.append((time.perf_counter() - tg0) * 1000.0)
        else:
            gen_ms.append(0.0)

    peak_mib = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
    mean_gen = float(np.mean(gen_ms))
    mean_det = float(np.mean(detect_ms))
    del engine, tracker
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "mode": mode_name,
        "compile_mode": compile_mode,
        "is_speech": speech_flag,
        "warmup_and_compile_s": round(warmup_s, 2),
        "face_detect_p95_ms": round(float(np.percentile(detect_ms, 95)), 2),
        "generated_p50_ms": round(float(np.percentile(gen_ms, 50)), 2),
        "generated_p95_ms": round(float(np.percentile(gen_ms, 95)), 2),
        "gpu_fps": round(1000.0 / max(1e-3, mean_gen), 2),
        "inline_total_fps": round(1000.0 / max(1e-3, mean_gen + mean_det), 2),
        "torch_peak_reserved_mib": round(peak_mib, 1),
    }


def main() -> int:
    cache_dir = configure_video_cache_env()
    cam_probe, live_frame = probe_camera_mjpg(device_index=0)
    if live_frame is None or not cam_probe.get("detected_single_face_live"):
        print(json.dumps({"camera_probe": cam_probe, "note": "Pass --image PATH for offline face benchmark"}, indent=2))
        return 0
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cache_dir": str(cache_dir),
        "camera_probe": cam_probe,
        "whisper_30s_parity": benchmark_whisper_30s(DEFAULT_MODELS_DIR),
        "engine_modes": [
            benchmark_mode("silent_passthrough", "eager", False, live_frame, DEFAULT_MODELS_DIR),
            benchmark_mode("taesd_eager", "eager", True, live_frame, DEFAULT_MODELS_DIR),
            benchmark_mode("taesd_compile", "unet_vae", True, live_frame, DEFAULT_MODELS_DIR),
        ],
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
