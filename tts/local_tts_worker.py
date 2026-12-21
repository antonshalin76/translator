"""Isolated local voice-clone TTS worker (Qwen3-TTS 1.7B GPU and Pocket TTS 4.0.1 CUDA/CPU).

Protocol:
  - stdin:  NDJSON commands:
      {"op": "init", "ref_wav": "...", "ref_text": ""}
      {"op": "synthesize", "id": 1, "text": "...", "language": "en", "ref_wav": "...", "ref_text": ""}
      {"op": "shutdown"}
  - stdout: binary frames: <B kind><I req_id><I payload_len><payload bytes>
      kind=1 (READY):     JSON {"model_id", "sample_rate_hz", "load_ms", "warmup_ms"}
      kind=2 (PCM_CHUNK): raw 24 kHz mono s16le PCM bytes
      kind=3 (DONE):      JSON {"chunks", "ttfa_ms", "total_ms"}
      kind=4 (ERROR):     JSON {"code", "message"}

All library stdout output is redirected to stderr before heavy imports so the
binary frame stream on stdout can never be corrupted.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import stat
import struct
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, BinaryIO, Protocol, TextIO

import numpy as np

FRAME_HEADER = struct.Struct("<BII")
KIND_READY = 1
KIND_PCM_CHUNK = 2
KIND_DONE = 3
KIND_ERROR = 4

TARGET_SAMPLE_RATE_HZ = 24_000
DEFAULT_CHUNK_SIZE = 4
DEFAULT_MAX_NEW_TOKENS = 400
DEFAULT_MAX_SEQ_LEN = 2048
MAX_FRAME_BYTES = 16 * 1024 * 1024

LOCAL_QWEN3_TTS_1_7B_MODEL = "local-qwen3-tts-1.7b"
LOCAL_POCKET_TTS_EN_MODEL = "local-pocket-tts-en"
POCKET_TTS_LANGUAGE = "english"
POCKET_NUM_THREADS = 4
POCKET_OUTPUT_GAIN_F32 = np.float32(10.0 ** (-3.0 / 20.0))
POCKET_CUDA_CONFIRMED_DEVICES: frozenset[str] = frozenset({
    "NVIDIA GeForce RTX 4080 Laptop GPU",
})
_POCKET_GPU_ERROR_MARKERS: tuple[str, ...] = (
    "cuda",
    "cublas",
    "cudnn",
    "cufft",
    "cusolver",
    "cusparse",
    "nvrtc",
    "nccl",
    "nvidia",
    "no kernel image is available",
    "device-side assert",
    "expected all tensors to be on the same device",
    "accelerator",
)

MODEL_ID_TO_HF_REPO: dict[str, str] = {
    LOCAL_QWEN3_TTS_1_7B_MODEL: "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
}

BCP47_TO_QWEN_LANGUAGE: dict[str, str] = {
    "en": "English",
    "ru": "Russian",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "pt-BR": "Portuguese",
    "ja": "Japanese",
    "ko": "Korean",
    "zh-Hans": "Chinese",
}


class StreamingVoiceCloneModel(Protocol):
    def generate_voice_clone_streaming(
        self,
        *,
        text: str,
        language: str,
        ref_audio: str,
        ref_text: str,
        xvec_only: bool,
        chunk_size: int,
        max_new_tokens: int,
    ) -> Iterator[tuple[np.ndarray, int, dict[str, Any]]]: ...


def encode_frame(kind: int, req_id: int, payload: bytes) -> bytes:
    return FRAME_HEADER.pack(kind, req_id, len(payload)) + payload


def write_frame(stream: BinaryIO, kind: int, req_id: int, payload: bytes) -> None:
    stream.write(encode_frame(kind, req_id, payload))
    stream.flush()


def write_json_frame(stream: BinaryIO, kind: int, req_id: int, data: dict[str, Any]) -> None:
    write_frame(stream, kind, req_id, json.dumps(data, separators=(",", ":")).encode("utf-8"))


class UnsupportedLanguageError(ValueError):
    """Raised when a model does not support the requested target language."""


def resolve_qwen_language(language: str) -> str:
    if language in BCP47_TO_QWEN_LANGUAGE:
        return BCP47_TO_QWEN_LANGUAGE[language]
    if language in BCP47_TO_QWEN_LANGUAGE.values():
        return language
    raise UnsupportedLanguageError(f"unsupported_language:{language}")


def resolve_model_language(language: str, *, model_id: str = LOCAL_QWEN3_TTS_1_7B_MODEL) -> str:
    if model_id == LOCAL_POCKET_TTS_EN_MODEL:
        if language != "en":
            raise UnsupportedLanguageError(f"unsupported_language:{language}")
        return POCKET_TTS_LANGUAGE
    return resolve_qwen_language(language)


def float_audio_to_pcm24k_s16le(audio: Any, sample_rate: int) -> bytes:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return b""
    if arr.ndim == 2:
        # Collapse channels to mono regardless of (samples, ch) or (ch, samples).
        if arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0, dtype=np.float32)
        else:
            arr = arr.mean(axis=1, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    if sample_rate <= 0:
        raise ValueError("invalid_sample_rate")
    if sample_rate != TARGET_SAMPLE_RATE_HZ and arr.size > 1:
        target_len = max(1, int(round(arr.size * (TARGET_SAMPLE_RATE_HZ / float(sample_rate)))))
        src_x = np.linspace(0.0, 1.0, num=arr.size, endpoint=False, dtype=np.float64)
        dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False, dtype=np.float64)
        arr = np.interp(dst_x, src_x, arr.astype(np.float64)).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    return pcm.tobytes()


def _is_cuda_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name == "OutOfMemoryError":
        return True
    msg = str(exc).lower()
    return "cuda out of memory" in msg or "out of memory" in msg


def _is_cache_miss_error(exc: BaseException) -> bool:
    hf_cache_miss_types: tuple[type[BaseException], ...] = ()
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError

        hf_cache_miss_types = (LocalEntryNotFoundError,)
    except Exception:
        hf_cache_miss_types = ()

    cur: BaseException | None = exc
    seen: set[int] = set()
    matched_cache_miss = False
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if _is_cuda_oom(cur):
            return False
        if hf_cache_miss_types and isinstance(cur, hf_cache_miss_types):
            matched_cache_miss = True
        elif isinstance(cur, OSError):
            msg = str(cur).lower()
            has_hf_origin = any(
                origin in msg
                for origin in (
                    "huggingface.co",
                    "hf.co",
                    "huggingface_hub",
                    "transformers/installation#offline-mode",
                )
            )
            has_cache_miss_detail = any(
                marker in msg
                for marker in (
                    "cannot find the requested files in the disk cache",
                    "cannot find an appropriate cached snapshot folder",
                    "couldn't find them in the cached files",
                )
            )
            if has_hf_origin and has_cache_miss_detail:
                matched_cache_miss = True
        cur = (
            cur.__cause__
            if cur.__cause__ is not None
            else (None if cur.__suppress_context__ else cur.__context__)
        )
    return matched_cache_miss


def _clear_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _stat_safe_regular_ref_file(
    ref_wav: str,
) -> tuple[str, int, int, int, int, int] | None:
    if not ref_wav:
        return None
    p = Path(ref_wav)
    try:
        parent_stat = p.parent.lstat()
        file_stat = p.lstat()
    except OSError:
        return None
    if not (
        stat.S_ISDIR(parent_stat.st_mode)
        and stat.S_ISREG(file_stat.st_mode)
        and file_stat.st_size > 0
    ):
        return None
    return (
        str(p),
        file_stat.st_dev,
        file_stat.st_ino,
        file_stat.st_size,
        file_stat.st_mtime_ns,
        file_stat.st_ctime_ns,
    )


def _is_safe_regular_ref_file(ref_wav: str) -> bool:
    return _stat_safe_regular_ref_file(ref_wav) is not None


def _pocket_chunk_to_mono_f32(chunk: Any) -> np.ndarray:
    arr = chunk.detach().float().cpu().numpy().reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("non_finite_audio")
    return arr


_CARDINAL = re.compile(r"(?<!\S)(?<![0-9]\s)[1-9][0-9]{0,2}(?=[.!?,;:]?(?:\s|$))(?!\s[0-9])")


def pocket_spoken_text(text: str) -> str:
    from num2words import num2words

    return _CARDINAL.sub(lambda match: num2words(int(match[0]), lang="en"), text)


def _can_use_pocket_cuda(torch_mod: Any) -> bool:
    # Opt in only on measured hardware. PyTorch tests kernel compatibility
    # when we transfer and warm the actual model.
    try:
        return bool(
            sys.platform.startswith("linux")
            and torch_mod.version.cuda
            and not torch_mod.version.hip
            and torch_mod.cuda.is_available()
            and torch_mod.cuda.get_device_name().strip() in POCKET_CUDA_CONFIRMED_DEVICES
        )
    except (RuntimeError, OSError, AssertionError):
        return False


def _is_pocket_gpu_error(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, (torch.AcceleratorError, torch.OutOfMemoryError)):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).lower()
    return any(marker in message for marker in _POCKET_GPU_ERROR_MARKERS)


def _configure_pocket_offline_env(cache_dir: str | None) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    if cache_dir:
        os.environ["HF_HOME"] = cache_dir
        os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
        os.environ.pop("HF_HUB_CACHE", None)


def _validate_pocket_sample_rate(model: Any) -> int:
    sample_rate = int(getattr(model, "sample_rate", 0))
    if sample_rate != TARGET_SAMPLE_RATE_HZ:
        raise RuntimeError(f"unexpected_sample_rate:{sample_rate}")
    return sample_rate


def _load_pocket_ref_prompt(ref_audio: str, sample_rate: int) -> Any:
    from pocket_tts.data.audio import audio_read
    from pocket_tts.data.audio_utils import convert_audio

    samples, rate = audio_read(Path(ref_audio))
    samples = convert_audio(samples, rate, sample_rate, 1)
    peak = float(samples.abs().max())
    if not 0 < peak <= 2:
        raise ValueError("invalid_reference_level")
    # Quiet recordings degrade consonants and numbers. Set the prompt
    # peak to -3 dBFS in memory, leaving the shared Qwen WAV untouched.
    return samples * (float(POCKET_OUTPUT_GAIN_F32) / peak)


class PocketVoiceCloneAdapter:
    """Adapter exposing Kyutai Pocket TTS 4.0.1 through StreamingVoiceCloneModel."""

    model_id = LOCAL_POCKET_TTS_EN_MODEL

    def __init__(
        self,
        model: Any,
        *,
        device: str = "cpu",
        cpu_model_loader: Callable[[], Any] | None = None,
    ) -> None:
        self._sample_rate = _validate_pocket_sample_rate(model)
        self._model = model
        self._device = device
        self._cpu_model_loader = cpu_model_loader
        self._cached_ref_key: tuple[str, int, int, int, int, int] | None = None
        self._cached_state: Any = None

    @property
    def device(self) -> str:
        return self._device

    def _can_fallback_to_cpu(self) -> bool:
        return self._device == "cuda" and self._cpu_model_loader is not None

    def _fallback_to_cpu(self) -> None:
        loader = self._cpu_model_loader
        if loader is None:
            raise RuntimeError("cpu_fallback_unavailable")
        self._cached_state = None
        self._cached_ref_key = None
        self._model = None
        self._device = "cpu"
        self._cpu_model_loader = None
        _clear_cuda_cache()
        cpu_model = loader()
        self._sample_rate = _validate_pocket_sample_rate(cpu_model)
        self._model = cpu_model

    def _get_or_build_state(self, ref_audio: str) -> Any:
        ref_key = _stat_safe_regular_ref_file(ref_audio)
        if ref_key is None:
            raise FileNotFoundError("missing_reference_audio")
        if self._cached_state is None or self._cached_ref_key != ref_key:
            self._cached_state = None
            self._cached_ref_key = None
            prompt = _load_pocket_ref_prompt(ref_audio, self._sample_rate)
            self._cached_state = self._model.get_state_for_audio_prompt(prompt)
            self._cached_ref_key = ref_key
        return self._cached_state

    def _warmup_once(self, ref_audio: str) -> None:
        state = self._get_or_build_state(ref_audio)
        stream = self._model.generate_audio_stream(state, "Hello.")
        try:
            # Exhaust the iterator so Pocket joins both decoder threads before READY.
            total = sum(_pocket_chunk_to_mono_f32(chunk).size for chunk in stream)
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        if total == 0:
            raise ValueError("empty_audio")

    def warmup(self, ref_audio: str | None) -> None:
        if not ref_audio or not _is_safe_regular_ref_file(ref_audio):
            return
        try:
            self._warmup_once(ref_audio)
            return
        except Exception as exc:
            if not self._can_fallback_to_cpu() or not _is_pocket_gpu_error(exc):
                raise
        self._fallback_to_cpu()
        self._warmup_once(ref_audio)

    def _stream_once(
        self, ref_audio: str, spoken_text: str
    ) -> Iterator[tuple[np.ndarray, int, dict[str, Any]]]:
        state = self._get_or_build_state(ref_audio)
        stream = self._model.generate_audio_stream(state, spoken_text)
        try:
            for chunk in stream:
                samples = _pocket_chunk_to_mono_f32(chunk)
                if samples.size == 0:
                    continue
                yield samples * POCKET_OUTPUT_GAIN_F32, self._sample_rate, {}
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

    def generate_voice_clone_streaming(
        self,
        *,
        text: str,
        language: str,
        ref_audio: str,
        ref_text: str,
        xvec_only: bool,
        chunk_size: int,
        max_new_tokens: int,
    ) -> Iterator[tuple[np.ndarray, int, dict[str, Any]]]:
        del ref_text, xvec_only, chunk_size, max_new_tokens
        if language not in ("en", POCKET_TTS_LANGUAGE):
            raise UnsupportedLanguageError("unsupported_language")
        spoken_text = pocket_spoken_text(text)
        emitted_any = False
        try:
            for item in self._stream_once(ref_audio, spoken_text):
                emitted_any = True
                yield item
            return
        except Exception as exc:
            if emitted_any or not self._can_fallback_to_cpu() or not _is_pocket_gpu_error(exc):
                raise
        self._fallback_to_cpu()
        yield from self._stream_once(ref_audio, spoken_text)


def run_worker_loop(
    stdin: TextIO,
    protocol_out: BinaryIO,
    model: StreamingVoiceCloneModel,
    *,
    model_id: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    on_oom: Any = _clear_cuda_cache,
) -> None:
    resolved_model_id = model_id or getattr(model, "model_id", LOCAL_QWEN3_TTS_1_7B_MODEL)
    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except json.JSONDecodeError:
            write_json_frame(
                protocol_out,
                KIND_ERROR,
                0,
                {"code": "invalid_command", "message": "Invalid JSON command"},
            )
            continue
        if not isinstance(cmd, dict):
            write_json_frame(
                protocol_out,
                KIND_ERROR,
                0,
                {"code": "invalid_command", "message": "Command must be a JSON object"},
            )
            continue

        op = cmd.get("op")
        if op == "shutdown":
            return
        if op != "synthesize":
            write_json_frame(
                protocol_out,
                KIND_ERROR,
                int(cmd.get("id") or 0),
                {"code": "unknown_op", "message": f"Unknown op: {op}"},
            )
            continue

        req_id = int(cmd.get("id") or 0)
        text = str(cmd.get("text") or "").strip()
        language = str(cmd.get("language") or "en")
        ref_wav = str(cmd.get("ref_wav") or "")
        ref_text = str(cmd.get("ref_text") or "").strip()
        req_chunk_size = int(cmd.get("chunk_size") or chunk_size)

        if not text:
            write_json_frame(
                protocol_out,
                KIND_DONE,
                req_id,
                {"chunks": 0, "ttfa_ms": 0.0, "total_ms": 0.0},
            )
            continue
        if not _is_safe_regular_ref_file(ref_wav):
            write_json_frame(
                protocol_out,
                KIND_ERROR,
                req_id,
                {"code": "missing_reference_audio", "message": "Reference WAV not found"},
            )
            continue
        try:
            model_lang = resolve_model_language(language, model_id=resolved_model_id)
        except ValueError:
            write_json_frame(
                protocol_out,
                KIND_ERROR,
                req_id,
                {"code": "unsupported_language", "message": "Unsupported target language"},
            )
            continue

        xvec_only = not bool(ref_text)
        t_start = time.perf_counter()
        ttfa_ms: float | None = None
        chunks_emitted = 0
        try:
            for audio_chunk, sr, _timing in model.generate_voice_clone_streaming(
                text=text,
                language=model_lang,
                ref_audio=ref_wav,
                ref_text=ref_text,
                xvec_only=xvec_only,
                chunk_size=max(1, req_chunk_size),
                max_new_tokens=max_new_tokens,
            ):
                pcm = float_audio_to_pcm24k_s16le(audio_chunk, int(sr))
                if not pcm:
                    continue
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                for offset in range(0, len(pcm), MAX_FRAME_BYTES):
                    write_frame(
                        protocol_out,
                        KIND_PCM_CHUNK,
                        req_id,
                        pcm[offset : offset + MAX_FRAME_BYTES],
                    )
                    chunks_emitted += 1
            if chunks_emitted == 0:
                write_json_frame(
                    protocol_out,
                    KIND_ERROR,
                    req_id,
                    {"code": "empty_audio", "message": "Synthesis produced no PCM audio"},
                )
                continue
            total_ms = (time.perf_counter() - t_start) * 1000.0
            write_json_frame(
                protocol_out,
                KIND_DONE,
                req_id,
                {
                    "chunks": chunks_emitted,
                    "ttfa_ms": round(ttfa_ms or total_ms, 2),
                    "total_ms": round(total_ms, 2),
                },
            )
        except UnsupportedLanguageError:
            write_json_frame(
                protocol_out,
                KIND_ERROR,
                req_id,
                {"code": "unsupported_language", "message": "Unsupported target language"},
            )
        except Exception as exc:
            if _is_cuda_oom(exc):
                on_oom()
                write_json_frame(
                    protocol_out,
                    KIND_ERROR,
                    req_id,
                    {"code": "cuda_oom", "message": "CUDA out of memory during synthesis"},
                )
            else:
                write_json_frame(
                    protocol_out,
                    KIND_ERROR,
                    req_id,
                    {"code": "synthesis_failed", "message": type(exc).__name__},
                )


def _isolate_protocol_stdout() -> BinaryIO:
    """Duplicate fd 1 for binary frames and redirect stdout (fd 1) to stderr (fd 2)."""
    sys.stdout.flush()
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return io.BufferedWriter(os.fdopen(protocol_fd, "wb", buffering=0))


def _load_and_warmup_pocket_model(
    *,
    cache_dir: str | None,
    ref_wav: str | None,
) -> tuple[PocketVoiceCloneAdapter, float, float]:
    # Pocket TTS must stay strictly offline and resolve HF_HOME from --cache-dir
    # before lazy imports initialize huggingface_hub constants.
    _configure_pocket_offline_env(cache_dir)

    import torch
    from pocket_tts import TTSModel

    torch.set_num_threads(POCKET_NUM_THREADS)

    def _load_clean_cpu_model() -> Any:
        _configure_pocket_offline_env(cache_dir)
        raw = TTSModel.load_model(language=POCKET_TTS_LANGUAGE)
        if not raw.has_voice_cloning:
            raise RuntimeError("voice_cloning_unavailable")
        return raw

    t0 = time.perf_counter()
    raw_model = _load_clean_cpu_model()
    _validate_pocket_sample_rate(raw_model)
    if _can_use_pocket_cuda(torch):
        gpu_transfer_failed = False
        try:
            adapter = PocketVoiceCloneAdapter(
                raw_model.to("cuda"),
                device="cuda",
                cpu_model_loader=_load_clean_cpu_model,
            )
        except Exception as exc:
            if not _is_pocket_gpu_error(exc):
                raise
            gpu_transfer_failed = True
        del raw_model
        if gpu_transfer_failed:
            _clear_cuda_cache()
            adapter = PocketVoiceCloneAdapter(_load_clean_cpu_model(), device="cpu")
    else:
        adapter = PocketVoiceCloneAdapter(raw_model, device="cpu")
        del raw_model
    load_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    adapter.warmup(ref_wav)
    warmup_ms = (time.perf_counter() - t1) * 1000.0
    return adapter, load_ms, warmup_ms


def _load_and_warmup_model(
    model_id: str,
    cache_dir: str | None,
    ref_wav: str | None,
    ref_text: str,
    chunk_size: int,
) -> tuple[Any, float, float]:
    if model_id == LOCAL_POCKET_TTS_EN_MODEL:
        return _load_and_warmup_pocket_model(
            cache_dir=cache_dir,
            ref_wav=ref_wav,
        )

    hf_repo = MODEL_ID_TO_HF_REPO.get(model_id)
    if hf_repo is None:
        raise ValueError(f"unsupported_model:{model_id}")

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["HF_HOME"] = cache_dir
        os.environ["HUGGINGFACE_HUB_CACHE"] = cache_dir

    import torch
    from faster_qwen3_tts import FasterQwen3TTS

    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")

    t0 = time.perf_counter()
    try:
        model = FasterQwen3TTS.from_pretrained(
            hf_repo,
            device="cuda",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            max_seq_len=DEFAULT_MAX_SEQ_LEN,
            cache_dir=cache_dir,
            local_files_only=True,
        )
    except Exception as exc:
        if not _is_cache_miss_error(exc):
            raise
        model = FasterQwen3TTS.from_pretrained(
            hf_repo,
            device="cuda",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            max_seq_len=DEFAULT_MAX_SEQ_LEN,
            cache_dir=cache_dir,
            local_files_only=False,
        )
    load_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    model.warmup(prefill_len=100)
    # Pre-extract and cache the reference speaker embedding so the very first live
    # utterance runs at warm ~153 ms TTFA instead of cold ~714 ms.
    if ref_wav and _is_safe_regular_ref_file(ref_wav):
        xvec_only = not bool(ref_text.strip())
        for _chunk in model.generate_voice_clone_streaming(
            text="Hello.",
            language="English",
            ref_audio=ref_wav,
            ref_text=ref_text.strip(),
            xvec_only=xvec_only,
            chunk_size=max(1, chunk_size),
            max_new_tokens=8,
        ):
            break
    warmup_ms = (time.perf_counter() - t1) * 1000.0
    return model, load_ms, warmup_ms


def _read_init_command(stdin: TextIO) -> tuple[str | None, str] | None:
    """Read initial private warmup reference configuration from stdin before model warmup."""
    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        cmd = json.loads(line)
        if not isinstance(cmd, dict):
            raise ValueError("invalid_init_command")
        op = cmd.get("op")
        if op == "shutdown":
            return None
        if op != "init":
            raise ValueError("invalid_init_command")
        ref_wav = str(cmd.get("ref_wav") or "").strip() or None
        ref_text = str(cmd.get("ref_text") or "")
        return ref_wav, ref_text
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Translator local voice-clone TTS worker")
    parser.add_argument("--model-id", default=LOCAL_QWEN3_TTS_1_7B_MODEL)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = parser.parse_args(argv)

    protocol_out = _isolate_protocol_stdout()
    try:
        init_cfg = _read_init_command(sys.stdin)
        if init_cfg is None:
            return 0
        ref_wav, ref_text = init_cfg
        model, load_ms, warmup_ms = _load_and_warmup_model(
            model_id=args.model_id,
            cache_dir=args.cache_dir,
            ref_wav=ref_wav,
            ref_text=ref_text,
            chunk_size=args.chunk_size,
        )
    except Exception as exc:
        code = "cuda_oom" if _is_cuda_oom(exc) else "worker_init_failed"
        if code == "cuda_oom":
            _clear_cuda_cache()
        write_json_frame(
            protocol_out,
            KIND_ERROR,
            0,
            {"code": code, "message": str(exc) or type(exc).__name__},
        )
        return 1

    write_json_frame(
        protocol_out,
        KIND_READY,
        0,
        {
            "model_id": args.model_id,
            "sample_rate_hz": TARGET_SAMPLE_RATE_HZ,
            "load_ms": round(load_ms, 2),
            "warmup_ms": round(warmup_ms, 2),
        },
    )
    run_worker_loop(
        sys.stdin,
        protocol_out,
        model,
        model_id=args.model_id,
        chunk_size=args.chunk_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
