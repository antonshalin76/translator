"""GPU-accelerated MuseTalk 1.5 lip-sync engine (TAESD + compiled UNet/VAE + cached ref + 30s Whisper)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Callable, MutableMapping

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_MODELS_DIR = Path.home() / ".local/share/translator/musetalk"
WHISPER_MAX_SAMPLES = 480_000  # 30 s @ 16 kHz
_MEL_FILTER_CACHE: dict[tuple[str, str], torch.Tensor] = {}
_HANN_WINDOW_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def configure_video_cache_env(env: MutableMapping[str, str] | None = None) -> Path:
    """Points Inductor/Triton/XDG caches under $XDG_STATE_HOME/translator/video-cache."""
    target_env = os.environ if env is None else env
    state_home = Path(target_env.get("XDG_STATE_HOME") or (Path.home() / ".local/state"))
    cache_root = state_home / "translator" / "video-cache"
    inductor_dir = cache_root / "torchinductor"
    triton_dir = cache_root / "triton"
    xdg_cache_dir = cache_root / "xdg-cache"
    for directory in (cache_root, inductor_dir, triton_dir, xdg_cache_dir):
        directory.mkdir(parents=True, exist_ok=True)
    target_env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_dir))
    target_env.setdefault("TRITON_CACHE_DIR", str(triton_dir))
    target_env.setdefault("XDG_CACHE_HOME", str(xdg_cache_dir))
    return cache_root


def _get_whisper_mel_assets(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), str(dtype))
    mel_filters = _MEL_FILTER_CACHE.get(key)
    window = _HANN_WINDOW_CACHE.get(key)
    if mel_filters is None or window is None:
        from transformers.audio_utils import mel_filter_bank

        bank = mel_filter_bank(
            num_frequency_bins=201,
            num_mel_filters=80,
            min_frequency=0.0,
            max_frequency=8000.0,
            sampling_rate=16000,
            norm="slaney",
            mel_scale="slaney",
        )
        mel_filters = torch.from_numpy(bank).to(device=device, dtype=torch.float32)
        window = torch.hann_window(400, device=device, dtype=torch.float32)
        _MEL_FILTER_CACHE[key] = mel_filters
        _HANN_WINDOW_CACHE[key] = window
    return mel_filters, window


def extract_whisper_mel_torch(audio_16k: torch.Tensor) -> torch.Tensor:
    """Computes full 30s Whisper 80-bin log-mel spectrogram matching WhisperFeatureExtractor."""
    waveform = audio_16k.to(dtype=torch.float32).reshape(-1)
    if waveform.numel() >= WHISPER_MAX_SAMPLES:
        waveform = waveform[:WHISPER_MAX_SAMPLES]
    else:
        waveform = F.pad(waveform, (0, WHISPER_MAX_SAMPLES - waveform.numel()))

    mel_filters, window = _get_whisper_mel_assets(waveform.device, waveform.dtype)
    stft = torch.stft(
        waveform,
        n_fft=400,
        hop_length=160,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    magnitudes = stft[..., :-1].abs().square()
    mel_spec = mel_filters.T @ magnitudes
    log_spec = torch.log10(torch.clamp(mel_spec, min=1e-10))
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return (log_spec + 4.0) / 4.0


class MuseTalkEngine:
    """Synthesizes MuseTalk 1.5 lip movement with TAESD, cached ref latent, and 30s Whisper."""

    def __init__(
        self,
        models_dir: Path | str = DEFAULT_MODELS_DIR,
        device: str = "cuda",
        fps: int = 30,
        compile_mode: str = "unet_vae",
        ref_refresh_interval_s: float = 2.0,
        fade_in_s: float = 0.08,
        fade_out_s: float = 0.16,
        synthesizer: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.models_dir = Path(models_dir).expanduser()
        self.device = device
        self.fps = max(1, int(fps))
        self.compile_mode = compile_mode
        self.ref_refresh_interval_s = max(0.1, float(ref_refresh_interval_s))
        self.fade_in_s = max(1e-3, float(fade_in_s))
        self.fade_out_s = max(1e-3, float(fade_out_s))
        self._speech_alpha = 0.0
        self._custom_synthesizer = synthesizer
        self._ref_face_latent: torch.Tensor | None = None
        self._ref_updated_at: float = 0.0

        if self._custom_synthesizer is not None:
            return
        if self.compile_mode not in ("eager", "unet_vae"):
            raise ValueError(f"unsupported compile_mode: {self.compile_mode}")

        configure_video_cache_env()
        from accelerate import init_empty_weights
        from diffusers import AutoencoderTiny, UNet2DConditionModel
        from transformers import WhisperModel

        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("MuseTalkEngine requires CUDA when using live model weights")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.prompt_start = max(0, 20 - 2 * math.ceil(50 / self.fps))

        unet_dir = self.models_dir / "musetalkV15"
        taesd_dir = self.models_dir / "taesd"
        whisper_dir = self.models_dir / "whisper"
        for req in (
            unet_dir / "musetalk.json",
            unet_dir / "unet.pth",
            taesd_dir / "config.json",
            whisper_dir / "config.json",
        ):
            if not req.is_file():
                raise FileNotFoundError(f"missing MuseTalk asset: {req}")

        config = UNet2DConditionModel.load_config(unet_dir / "musetalk.json", local_files_only=True)
        with init_empty_weights():
            unet = UNet2DConditionModel.from_config(config)
        weights = torch.load(unet_dir / "unet.pth", map_location="cpu", weights_only=True, mmap=True)
        unet.load_state_dict(weights, assign=True)
        del weights
        self.unet = unet.eval().to(device=self.device, dtype=self.dtype)
        self.unet.to(memory_format=torch.channels_last)

        self.vae = (
            AutoencoderTiny.from_pretrained(str(taesd_dir), local_files_only=True, torch_dtype=self.dtype)
            .eval()
            .to(self.device)
        )
        self.encoder = (
            WhisperModel.from_pretrained(
                str(whisper_dir), local_files_only=True, torch_dtype=self.dtype
            )
            .encoder.eval()
            .to(self.device)
        )
        self.timestep = torch.tensor([0], device=self.device)

        width = self.encoder.config.d_model
        phase = torch.arange(50)[:, None] * torch.exp(
            torch.arange(0, width, 2) * (-math.log(10000.0) / width)
        )
        self.pe = torch.stack((phase.sin(), phase.cos()), dim=-1).reshape(1, 50, width).to(
            device=self.device, dtype=self.dtype
        )

        self._run_masked_encode = self._encode_taesd
        self._run_unet_decode = self._forward_unet_decode
        if self.compile_mode == "unet_vae":
            self._run_masked_encode = torch.compile(
                self._encode_taesd, mode="reduce-overhead", fullgraph=False
            )
            self._run_unet_decode = torch.compile(
                self._forward_unet_decode, mode="reduce-overhead", fullgraph=False
            )

    def reset_reference(self) -> None:
        self._ref_face_latent = None
        self._ref_updated_at = 0.0

    def _encode_taesd(self, x_nchw: torch.Tensor) -> torch.Tensor:
        return self.vae.encoder(x_nchw)

    def _forward_unet_decode(
        self, masked_latent: torch.Tensor, ref_latent: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        latent = torch.cat((masked_latent, ref_latent), dim=1).to(memory_format=torch.channels_last)
        pred = self.unet(latent, self.timestep, encoder_hidden_states=cond, return_dict=False)[0]
        return self.vae.decoder(pred.contiguous())

    def synthesize_roi(self, roi_bgr: np.ndarray, audio_16k: np.ndarray) -> np.ndarray:
        """Runs MuseTalk 1.5 synthesis on a cropped BGR face ROI and 9600-sample 16 kHz audio."""
        if self._custom_synthesizer is not None:
            return self._custom_synthesizer(roi_bgr, audio_16k)

        orig_h, orig_w = roi_bgr.shape[:2]
        with torch.inference_mode():
            if self.compile_mode != "eager":
                torch.compiler.cudagraph_mark_step_begin()

            wav_t = torch.as_tensor(audio_16k, device=self.device, dtype=torch.float32)
            mel = extract_whisper_mel_torch(wav_t).unsqueeze(0).to(dtype=self.dtype)
            states = self.encoder(mel, output_hidden_states=True).hidden_states
            start = self.prompt_start
            cond = torch.stack([s[:, start : start + 10] for s in states], dim=2).flatten(1, 2) + self.pe

            bgr_t = (
                torch.from_numpy(roi_bgr)
                .to(device=self.device, dtype=torch.float32)
                .permute(2, 0, 1)
                .unsqueeze(0)
            )
            rgb_t = bgr_t[:, [2, 1, 0], :, :]
            face = F.interpolate(rgb_t, size=(256, 256), mode="bilinear", align_corners=False, antialias=True)
            face = face.to(dtype=self.dtype).div(127.5).sub(1.0).contiguous()

            now = time.monotonic()
            if self._ref_face_latent is None or (now - self._ref_updated_at) >= self.ref_refresh_interval_s:
                self._ref_face_latent = self._encode_taesd(face).detach()
                self._ref_updated_at = now

            masked = face.clone()
            masked[:, :, 128:, :] = -1.0
            masked_latent = self._run_masked_encode(masked)
            if self.compile_mode != "eager":
                masked_latent = masked_latent.clone()
            decoded = self._run_unet_decode(masked_latent, self._ref_face_latent, cond)
            if self.compile_mode != "eager":
                decoded = decoded.clone()

            out_rgb = F.interpolate(
                decoded.float(),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0]
            return (
                out_rgb[[2, 1, 0], :, :]
                .add(1.0)
                .mul(127.5)
                .round()
                .clamp(0.0, 255.0)
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

    def _advance_alpha(self, is_speech: bool, dt_s: float) -> float:
        dt = max(0.0, float(dt_s))
        if is_speech:
            self._speech_alpha = min(1.0, self._speech_alpha + dt / self.fade_in_s)
        else:
            self._speech_alpha = max(0.0, self._speech_alpha - dt / self.fade_out_s)
        return self._speech_alpha

    def process_roi(
        self,
        roi_bgr: np.ndarray,
        mask: np.ndarray,
        audio_16k: np.ndarray,
        is_speech: bool,
        dt_s: float,
    ) -> np.ndarray:
        """Cross-fades generated ROI with original ROI and skips GPU synthesis during silence."""
        alpha = self._advance_alpha(is_speech=is_speech, dt_s=dt_s)
        if alpha <= 0.0:
            return roi_bgr

        synthesized = self.synthesize_roi(roi_bgr, audio_16k)
        blend = (mask.astype(np.float32, copy=False) * alpha)[..., None]
        blended = (
            roi_bgr.astype(np.float32) * (1.0 - blend)
            + synthesized.astype(np.float32) * blend
        )
        return np.clip(np.rint(blended), 0, 255).astype(np.uint8)
