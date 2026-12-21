"""Unit tests for the isolated local voice cloning worker protocol and PCM handling."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import local_tts_worker as worker


def _read_all_frames(buf: bytes) -> list[tuple[int, int, bytes]]:
    frames: list[tuple[int, int, bytes]] = []
    offset = 0
    while offset < len(buf):
        kind, req_id, length = worker.FRAME_HEADER.unpack_from(buf, offset)
        offset += worker.FRAME_HEADER.size
        payload = buf[offset : offset + length]
        offset += length
        frames.append((kind, req_id, payload))
    return frames


class FakeModel:
    def __init__(self, *, raise_exc: Exception | None = None, sample_rate: int = 24_000) -> None:
        self.raise_exc = raise_exc
        self.sample_rate = sample_rate
        self.calls: list[dict[str, Any]] = []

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
    ):
        self.calls.append(
            {
                "text": text,
                "language": language,
                "ref_audio": ref_audio,
                "ref_text": ref_text,
                "xvec_only": xvec_only,
                "chunk_size": chunk_size,
                "max_new_tokens": max_new_tokens,
            }
        )
        if self.raise_exc is not None:
            raise self.raise_exc
        yield np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32), self.sample_rate, {}
        yield np.array([-1.0, 0.25], dtype=np.float32), self.sample_rate, {}


def test_float_audio_to_pcm24k_s16le_clips_downmixes_and_resamples() -> None:
    stereo = np.array([[0.5, 0.5], [-0.5, -0.5], [2.0, 2.0]], dtype=np.float32)
    pcm = worker.float_audio_to_pcm24k_s16le(stereo, 24_000)
    samples = np.frombuffer(pcm, dtype="<i2")
    assert list(samples) == [16384, -16384, 32767]

    # 12 kHz -> 24 kHz doubles length.
    pcm_12k = worker.float_audio_to_pcm24k_s16le(np.linspace(0.0, 0.5, 120, dtype=np.float32), 12_000)
    assert len(np.frombuffer(pcm_12k, dtype="<i2")) == 240


def test_worker_loop_streams_pcm_frames_and_sets_xvec_only_by_ref_text(tmp_path: Path) -> None:
    ref = tmp_path / "reference.wav"
    ref.write_bytes(b"RIFF" + b"\x00" * 44)
    model = FakeModel()
    stdin = io.StringIO(
        "\n".join(
            [
                json.dumps(
                    {
                        "op": "synthesize",
                        "id": 7,
                        "text": "Hello world.",
                        "language": "en",
                        "ref_wav": str(ref),
                        "ref_text": "",
                    }
                ),
                json.dumps(
                    {
                        "op": "synthesize",
                        "id": 8,
                        "text": "Привет мир.",
                        "language": "ru",
                        "ref_wav": str(ref),
                        "ref_text": "Transcript text",
                    }
                ),
                json.dumps({"op": "shutdown"}),
            ]
        )
        + "\n"
    )
    out = io.BytesIO()
    worker.run_worker_loop(stdin, out, model)

    frames = _read_all_frames(out.getvalue())
    assert [f[0] for f in frames] == [
        worker.KIND_PCM_CHUNK,
        worker.KIND_PCM_CHUNK,
        worker.KIND_DONE,
        worker.KIND_PCM_CHUNK,
        worker.KIND_PCM_CHUNK,
        worker.KIND_DONE,
    ]
    assert frames[0][1] == 7
    assert frames[2][1] == 7
    assert frames[3][1] == 8
    assert model.calls[0]["language"] == "English"
    assert model.calls[0]["xvec_only"] is True
    assert model.calls[1]["language"] == "Russian"
    assert model.calls[1]["xvec_only"] is False


def test_worker_loop_handles_oom_and_unsupported_language(tmp_path: Path) -> None:
    ref = tmp_path / "reference.wav"
    ref.write_bytes(b"RIFF" + b"\x00" * 44)
    oom_cleared = False

    def _on_oom() -> None:
        nonlocal oom_cleared
        oom_cleared = True

    class FakeOom(RuntimeError):
        pass

    model = FakeModel(raise_exc=FakeOom("CUDA out of memory"))
    stdin = io.StringIO(
        "\n".join(
            [
                json.dumps(
                    {
                        "op": "synthesize",
                        "id": 1,
                        "text": "Czesc.",
                        "language": "pl",
                        "ref_wav": str(ref),
                    }
                ),
                json.dumps(
                    {
                        "op": "synthesize",
                        "id": 2,
                        "text": "Hello.",
                        "language": "en",
                        "ref_wav": str(ref),
                    }
                ),
                json.dumps({"op": "shutdown"}),
            ]
        )
        + "\n"
    )
    out = io.BytesIO()
    worker.run_worker_loop(stdin, out, model, on_oom=_on_oom)

    frames = _read_all_frames(out.getvalue())
    assert len(frames) == 2
    assert frames[0][0] == worker.KIND_ERROR
    assert json.loads(frames[0][2])["code"] == "unsupported_language"
    assert frames[1][0] == worker.KIND_ERROR
    assert json.loads(frames[1][2])["code"] == "cuda_oom"
    assert oom_cleared is True


def test_read_init_command_receives_ref_transcript_via_private_stdin() -> None:
    stdin = io.StringIO(
        json.dumps(
            {
                "op": "init",
                "ref_wav": "/tmp/voice-clone/reference.wav",
                "ref_text": "Private reference transcript",
            }
        )
        + "\n"
    )
    assert worker._read_init_command(stdin) == (
        "/tmp/voice-clone/reference.wav",
        "Private reference transcript",
    )
    assert worker._read_init_command(io.StringIO('{"op":"shutdown"}\n')) is None
    with pytest.raises(ValueError):
        worker._read_init_command(io.StringIO('{"op":"synthesize"}\n'))


def test_worker_loop_emits_error_on_zero_pcm_chunks_and_cache_miss_classifier(
    tmp_path: Path,
) -> None:
    ref = tmp_path / "reference.wav"
    ref.write_bytes(b"RIFF" + b"\x00" * 44)

    class EmptyModel:
        def generate_voice_clone_streaming(self, **_kwargs: Any):
            if False:
                yield np.array([], dtype=np.float32), 24_000, {}

    stdin = io.StringIO(
        json.dumps(
            {
                "op": "synthesize",
                "id": 9,
                "text": "Should not vanish silently.",
                "language": "en",
                "ref_wav": str(ref),
                "ref_text": "",
            }
        )
        + "\n"
        + json.dumps({"op": "shutdown"})
        + "\n"
    )
    out = io.BytesIO()
    worker.run_worker_loop(stdin, out, EmptyModel())
    frames = _read_all_frames(out.getvalue())
    assert len(frames) == 1
    assert frames[0][0] == worker.KIND_ERROR
    assert frames[0][1] == 9
    assert json.loads(frames[0][2])["code"] == "empty_audio"

    # Cache-miss classifier allows retry ONLY for recognized Hugging Face local-cache misses.
    from huggingface_hub.errors import IncompleteSnapshotError, LocalEntryNotFoundError

    class OutOfMemoryError(RuntimeError):
        pass

    chained_hf_miss = OSError("failed to load model")
    chained_hf_miss.__cause__ = LocalEntryNotFoundError("missing snapshot")

    assert worker._is_cache_miss_error(LocalEntryNotFoundError("not in cache")) is True
    assert (
        worker._is_cache_miss_error(
            IncompleteSnapshotError("incomplete snapshot", snapshot_path=str(tmp_path))
        )
        is True
    )
    assert worker._is_cache_miss_error(chained_hf_miss) is True
    assert (
        worker._is_cache_miss_error(
            OSError(
                "We couldn't connect to 'https://huggingface.co' to load the files, "
                "and couldn't find them in the cached files."
            )
        )
        is True
    )
    assert (
        worker._is_cache_miss_error(
            OSError("compiled CUDA kernel not found in the local cache")
        )
        is False
    )
    assert worker._is_cache_miss_error(FileNotFoundError("No such file or directory: '/etc/x'")) is False
    assert (
        worker._is_cache_miss_error(
            TypeError("from_pretrained() got an unexpected keyword argument 'local_files_only'")
        )
        is False
    )
    assert worker._is_cache_miss_error(OSError("invalid option local_files_only")) is False
    assert worker._is_cache_miss_error(OutOfMemoryError("CUDA out of memory")) is False
    assert worker._is_cache_miss_error(RuntimeError("CUDA out of memory")) is False
    assert worker._is_cache_miss_error(RuntimeError("corrupt tensor")) is False


def test_pocket_only_spells_standalone_cardinals() -> None:
    speak = worker.pocket_spoken_text
    assert speak("We need 88 tables.") == "We need eighty-eight tables."
    codes = "A17 007 2.5 10:25 2026-12-21 v1.2 12/07 12,300 $80 45% +123 456 789"
    assert speak(codes) == codes
    for number in range(1, 1000):
        spoken = speak(f"Send {number} letters.")
        assert not any(char.isdigit() for char in spoken)
        assert speak(spoken) == spoken
        assert speak(f"{number}.50") == f"{number}.50"


def _pocket_request(adapter: Any, ref: Path, lang: str = "en") -> list[tuple[int, int, bytes]]:
    request = {"op": "synthesize", "id": 42, "language": lang, "ref_wav": str(ref),
               "text": "Private phrase.", "ref_text": "Private sample."}
    output = io.BytesIO()
    worker.run_worker_loop(io.StringIO(json.dumps(request) + "\n"), output, adapter)
    return _read_all_frames(output.getvalue())


def test_pocket_profile_levels_cache_and_offline_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    from unittest.mock import Mock

    import soundfile as sf
    import torch
    from pocket_tts import TTSModel

    ref = tmp_path / "reference.wav"
    sf.write(ref, np.tile([0.05, -0.05], 24000), 16000)
    model = Mock(sample_rate=24000, has_voice_cloning=True)
    model.generate_audio_stream.side_effect = lambda *args: iter([torch.tensor([[1., -.5]]), torch.tensor([0.])])
    for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HUB_OFFLINE"):
        monkeypatch.setenv(name, "unused")

    def load(*, language: str) -> Any:
        assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["HF_HOME"] == str(tmp_path)
        assert "HUGGINGFACE_HUB_CACHE" not in os.environ and "HF_HUB_CACHE" not in os.environ
        assert language == "english"
        return model

    monkeypatch.setattr(TTSModel, "load_model", load)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    adapter, *_ = worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
    assert adapter.device == "cpu"
    model.to.assert_not_called()
    frames = _pocket_request(adapter, ref)
    assert [f[0] for f in frames] == [worker.KIND_PCM_CHUNK, worker.KIND_PCM_CHUNK, worker.KIND_DONE]
    assert frames[0][2] == worker.float_audio_to_pcm24k_s16le(np.array([1., -.5]) * worker.POCKET_OUTPUT_GAIN_F32, 24000)
    prompt = model.get_state_for_audio_prompt.call_args.args[0]
    assert prompt.shape == (1, 72000)
    assert float(prompt.abs().max()) == pytest.approx(.70794576)
    assert model.get_state_for_audio_prompt.call_count == 1
    sf.write(ref, np.tile([0.02, -0.02], 48000), 24000)
    assert _pocket_request(adapter, ref)[-1][0] == worker.KIND_DONE
    assert model.get_state_for_audio_prompt.call_count == 2

    def late_error(*args: Any):
        yield torch.ones(8)
        raise ValueError("decoder failed")

    model.generate_audio_stream.side_effect = late_error
    with pytest.raises(ValueError, match="decoder failed"):
        adapter.warmup(str(ref))
    model.generate_audio_stream.side_effect = lambda *args: iter([])
    with pytest.raises(ValueError, match="empty_audio"):
        adapter.warmup(str(ref))
    model.has_voice_cloning = False
    with pytest.raises(RuntimeError):
        worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))


def test_pocket_does_not_forward_invalid_audio_or_private_errors(tmp_path: Path) -> None:
    from unittest.mock import Mock

    import soundfile as sf
    import torch

    ref = tmp_path / "reference.wav"
    sf.write(ref, np.tile([.3, -.3], 40000), 24000)
    model = Mock(sample_rate=16000)
    with pytest.raises(RuntimeError):
        worker.PocketVoiceCloneAdapter(model)
    model.sample_rate = 24000
    adapter = worker.PocketVoiceCloneAdapter(model)

    def error(expected: str, lang: str = "en") -> None:
        (frame,) = _pocket_request(adapter, ref, lang)
        assert frame[:2] == (worker.KIND_ERROR, 42)
        assert json.loads(frame[2])["code"] == expected
        assert b"Private" not in frame[2]

    error("unsupported_language", "ru")
    model.get_state_for_audio_prompt.assert_not_called()
    model.generate_audio_stream.return_value = iter([torch.tensor([float("nan")])])
    error("synthesis_failed")
    model.generate_audio_stream.return_value = iter([])
    error("empty_audio")
    model.generate_audio_stream.side_effect = RuntimeError("Private phrase.")
    error("synthesis_failed")
    sf.write(ref, np.zeros(96000), 24000)
    error("synthesis_failed")
    assert model.get_state_for_audio_prompt.call_count == 1


class _FakePocketModel:
    def __init__(
        self,
        *,
        to_exc: Exception | None = None,
        prompt_exc: Exception | None = None,
        stream_fn: Any = None,
        sample_rate: int = 24_000,
        has_voice_cloning: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.has_voice_cloning = has_voice_cloning
        self.device = "cpu"
        self.to_exc = to_exc
        self.prompt_exc = prompt_exc
        self.stream_fn = stream_fn
        self.to_calls: list[str] = []
        self.prompt_calls = 0
        self.stream_calls: list[tuple[dict[str, Any], str]] = []
        self.closed_streams = 0

    def to(self, device: str) -> "_FakePocketModel":
        self.to_calls.append(device)
        if self.to_exc is not None:
            self.device = "partial-cuda"
            raise self.to_exc
        self.device = device
        return self

    def get_state_for_audio_prompt(self, _tensor: Any) -> dict[str, Any]:
        self.prompt_calls += 1
        if self.prompt_exc is not None:
            raise self.prompt_exc
        return {"device": self.device, "n": self.prompt_calls}

    def generate_audio_stream(self, state: dict[str, Any], text: str):
        import torch

        assert state["device"] == self.device
        self.stream_calls.append((state, text))
        fn = self.stream_fn
        model = self

        def _gen():
            try:
                if fn is not None:
                    yield from fn(model, state, text)
                else:
                    yield torch.tensor([[1.0, -0.5]])
                    yield torch.tensor([0.25])
            finally:
                model.closed_streams += 1

        return _gen()


def _patch_pocket_cuda(
    monkeypatch: pytest.MonkeyPatch,
    *,
    platform: str = "linux",
    cuda_ver: str | None = "12.8",
    hip_ver: str | None = None,
    available: bool | Exception = True,
    device_name: str = "NVIDIA GeForce RTX 4080 Laptop GPU",
) -> list[int]:
    import sys
    import torch

    cleared: list[int] = []
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(torch.version, "cuda", cuda_ver)
    monkeypatch.setattr(torch.version, "hip", hip_ver)

    def _is_available() -> bool:
        if isinstance(available, Exception):
            raise available
        return available

    monkeypatch.setattr(torch.cuda, "is_available", _is_available)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: device_name)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(1))
    monkeypatch.setattr(torch, "set_num_threads", lambda _n: None)
    return cleared


def _write_ref_wav(path: Path) -> Path:
    import soundfile as sf

    sf.write(path, np.tile([0.2, -0.2], 24_000), 24_000)
    return path


def test_pocket_cuda_gate_allows_only_confirmed_linux_nvidia_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from pocket_tts import TTSModel

    _patch_pocket_cuda(monkeypatch)
    assert worker._can_use_pocket_cuda(torch) is True

    for overrides in (
        {"platform": "darwin"},
        {"platform": "win32"},
        {"hip_ver": "6.2.41133"},
        {"cuda_ver": None},
        {"available": False},
        {"available": RuntimeError("CUDA driver init failed")},
        {"device_name": "NVIDIA GeForce RTX 4090"},
        {"device_name": "NVIDIA GeForce RTX 4080"},
    ):
        _patch_pocket_cuda(monkeypatch, **overrides)
        assert worker._can_use_pocket_cuda(torch) is False

    ref = _write_ref_wav(tmp_path / "reference.wav")
    _patch_pocket_cuda(monkeypatch, device_name="NVIDIA GeForce RTX 4090")
    model = _FakePocketModel()
    monkeypatch.setattr(TTSModel, "load_model", lambda *, language: model)
    adapter, *_ = worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
    assert adapter.device == "cpu"
    assert model.to_calls == []


def test_pocket_cuda_success_streams_unchanged_pcm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from pocket_tts import TTSModel

    ref = _write_ref_wav(tmp_path / "reference.wav")
    _patch_pocket_cuda(monkeypatch)
    model = _FakePocketModel()
    loads: list[tuple[str, str, str]] = []

    def _load(*, language: str) -> _FakePocketModel:
        loads.append((language, os.environ["HF_HUB_OFFLINE"], os.environ["HF_HOME"]))
        return model

    monkeypatch.setattr(TTSModel, "load_model", _load)
    adapter, *_ = worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
    assert adapter.device == "cuda"
    assert model.to_calls == ["cuda"]
    assert loads == [("english", "1", str(tmp_path))]

    frames = _pocket_request(adapter, ref)
    assert [f[0] for f in frames] == [worker.KIND_PCM_CHUNK, worker.KIND_PCM_CHUNK, worker.KIND_DONE]
    assert frames[0][2] == worker.float_audio_to_pcm24k_s16le(
        np.array([1.0, -0.5]) * worker.POCKET_OUTPUT_GAIN_F32, 24_000
    )
    assert model.prompt_calls == 1
    assert model.stream_calls[-1][1] == "Private phrase."


def test_pocket_cuda_init_transfer_and_warmup_fallback_to_clean_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from pocket_tts import TTSModel

    ref = _write_ref_wav(tmp_path / "reference.wav")

    # 1) .to("cuda") transfer failure loads clean CPU copy from same cache and stays CPU.
    cleared = _patch_pocket_cuda(monkeypatch)
    bad_cuda = _FakePocketModel(to_exc=RuntimeError("CUDA error: initialization failed"))
    clean_cpu = _FakePocketModel()
    loaded = iter([bad_cuda, clean_cpu])
    monkeypatch.setattr(TTSModel, "load_model", lambda *, language: next(loaded))

    adapter, *_ = worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
    assert adapter.device == "cpu"
    assert bad_cuda.to_calls == ["cuda"]
    assert clean_cpu.to_calls == []
    assert len(cleared) >= 1
    assert _pocket_request(adapter, ref)[-1][0] == worker.KIND_DONE

    assert clean_cpu.prompt_calls == 1

    # 2) Warmup GPU error invalidates GPU profile, loads clean CPU copy, re-warms and stays CPU.
    cleared = _patch_pocket_cuda(monkeypatch)

    def _fail_warmup_gpu(_model: _FakePocketModel, _state: Any, _text: str):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        yield  # pragma: no cover

    gpu_model = _FakePocketModel(stream_fn=_fail_warmup_gpu)
    cpu_model = _FakePocketModel()
    loaded = iter([gpu_model, cpu_model])
    monkeypatch.setattr(TTSModel, "load_model", lambda *, language: next(loaded))

    adapter, *_ = worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
    assert adapter.device == "cpu"
    assert gpu_model.to_calls == ["cuda"]
    assert gpu_model.prompt_calls == 1
    assert cpu_model.to_calls == []
    assert cpu_model.prompt_calls == 1
    assert len(cleared) >= 1
    assert _pocket_request(adapter, ref)[-1][0] == worker.KIND_DONE

    # 3) Non-GPU warmup error on CUDA propagates without CPU fallback.
    _patch_pocket_cuda(monkeypatch)
    empty_gpu = _FakePocketModel(stream_fn=lambda _m, _s, _t: iter([]))
    load_count = 0

    def _load_once(*, language: str) -> _FakePocketModel:
        nonlocal load_count
        load_count += 1
        return empty_gpu

    monkeypatch.setattr(TTSModel, "load_model", _load_once)
    with pytest.raises(ValueError, match="empty_audio"):
        worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
    assert load_count == 1


def test_pocket_cuda_runtime_error_before_pcm_retries_once_on_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from pocket_tts import TTSModel

    ref = _write_ref_wav(tmp_path / "reference.wav")
    cleared = _patch_pocket_cuda(monkeypatch)
    calls = 0

    def _cuda_stream(_model: _FakePocketModel, _state: Any, _text: str):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield torch.tensor([0.2, -0.2])
            return
        # Empty chunk before GPU failure still means zero PCM frames emitted.
        yield torch.tensor([])
        raise RuntimeError("CUBLAS_STATUS_EXECUTION_FAILED")

    gpu_model = _FakePocketModel(stream_fn=_cuda_stream)
    cpu_model = _FakePocketModel()
    load_count = 0

    def _load(*, language: str) -> _FakePocketModel:
        nonlocal load_count
        load_count += 1
        return gpu_model if load_count == 1 else cpu_model

    monkeypatch.setattr(TTSModel, "load_model", _load)
    adapter, *_ = worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
    assert adapter.device == "cuda"

    frames = _pocket_request(adapter, ref)
    assert [f[0] for f in frames] == [worker.KIND_PCM_CHUNK, worker.KIND_PCM_CHUNK, worker.KIND_DONE]
    assert adapter.device == "cpu"
    assert load_count == 2
    assert len(cleared) >= 1
    assert cpu_model.prompt_calls == 1
    assert cpu_model.stream_calls == [({"device": "cpu", "n": 1}, "Private phrase.")]

    # Subsequent request stays on CPU without touching GPU again.
    assert _pocket_request(adapter, ref)[-1][0] == worker.KIND_DONE
    assert calls == 2
    assert load_count == 2

    # If the single CPU retry also fails, emit KIND_ERROR without a second retry.
    _patch_pocket_cuda(monkeypatch)
    retry_loads = 0
    gpu_calls = 0

    def _fail_gpu(_m: Any, _s: Any, _t: str):
        nonlocal gpu_calls
        gpu_calls += 1
        if gpu_calls == 1:
            yield torch.tensor([0.2, -0.2])
            return
        raise RuntimeError("CUDA error: misaligned address")

    def _fail_cpu(_m: Any, _s: Any, _t: str):
        raise RuntimeError("CPU synthesis failure")
        yield  # pragma: no cover

    gpu_m2 = _FakePocketModel(stream_fn=_fail_gpu)
    cpu_m2 = _FakePocketModel(stream_fn=_fail_cpu)

    def _load2(*, language: str) -> _FakePocketModel:
        nonlocal retry_loads
        retry_loads += 1
        return gpu_m2 if retry_loads == 1 else cpu_m2

    monkeypatch.setattr(TTSModel, "load_model", _load2)
    adapter2, *_ = worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
    (err_frame,) = _pocket_request(adapter2, ref)
    assert err_frame[0] == worker.KIND_ERROR
    assert json.loads(err_frame[2])["code"] == "synthesis_failed"
    assert adapter2.device == "cpu"
    assert retry_loads == 2


def test_pocket_cuda_runtime_error_after_first_pcm_never_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from pocket_tts import TTSModel

    ref = _write_ref_wav(tmp_path / "reference.wav")
    _patch_pocket_cuda(monkeypatch)
    calls = 0

    def _fail_mid_stream(_model: _FakePocketModel, _state: Any, _text: str):
        nonlocal calls
        calls += 1
        yield torch.tensor([0.5, -0.5])
        if calls > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    gpu_model = _FakePocketModel(stream_fn=_fail_mid_stream)
    load_count = 0

    def _load(*, language: str) -> _FakePocketModel:
        nonlocal load_count
        load_count += 1
        return gpu_model

    monkeypatch.setattr(TTSModel, "load_model", _load)
    adapter, *_ = worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
    assert adapter.device == "cuda"

    oom_calls = 0

    def _on_oom() -> None:
        nonlocal oom_calls
        oom_calls += 1

    req = {
        "op": "synthesize",
        "id": 42,
        "language": "en",
        "ref_wav": str(ref),
        "text": "Private phrase.",
        "ref_text": "",
    }
    out = io.BytesIO()
    worker.run_worker_loop(io.StringIO(json.dumps(req) + "\n"), out, adapter, on_oom=_on_oom)
    frames = _read_all_frames(out.getvalue())
    assert [f[0] for f in frames] == [worker.KIND_PCM_CHUNK, worker.KIND_ERROR]
    assert json.loads(frames[1][2])["code"] == "cuda_oom"
    assert b"Private" not in frames[1][2]
    assert oom_calls == 1
    assert load_count == 1
    assert gpu_model.closed_streams == 2


def test_pocket_cuda_never_suppresses_invalid_profile_bad_audio_lang_or_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures
    import soundfile as sf
    import torch
    from pocket_tts import TTSModel

    # Deliberately put "cuda" in path to prove bad WAV errors never trigger GPU fallback.
    cuda_dir = tmp_path / "cuda_profile"
    cuda_dir.mkdir()
    ref = _write_ref_wav(cuda_dir / "reference.wav")
    _patch_pocket_cuda(monkeypatch)
    gpu_model = _FakePocketModel()
    load_count = 0

    def _load(*, language: str) -> _FakePocketModel:
        nonlocal load_count
        load_count += 1
        return gpu_model

    monkeypatch.setattr(TTSModel, "load_model", _load)
    adapter, *_ = worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
    assert adapter.device == "cuda"

    # Unsupported language
    (frame,) = _pocket_request(adapter, ref, "ru")
    assert json.loads(frame[2])["code"] == "unsupported_language"

    # Non-finite audio
    gpu_model.stream_fn = lambda _m, _s, _t: iter([torch.tensor([float("nan")])])
    (frame,) = _pocket_request(adapter, ref)
    assert json.loads(frame[2])["code"] == "synthesis_failed"

    # Empty audio
    gpu_model.stream_fn = lambda _m, _s, _t: iter([])
    (frame,) = _pocket_request(adapter, ref)
    assert json.loads(frame[2])["code"] == "empty_audio"

    # Non-GPU RuntimeError with private text
    def _private_err(_m: Any, _s: Any, _t: str):
        raise RuntimeError("Private phrase.")
        yield  # pragma: no cover

    gpu_model.stream_fn = _private_err
    (frame,) = _pocket_request(adapter, ref)
    assert json.loads(frame[2])["code"] == "synthesis_failed"
    assert b"Private" not in frame[2]

    # Cancellation
    def _cancel(_m: Any, _s: Any, _t: str):
        raise concurrent.futures.CancelledError("cancelled")
        yield  # pragma: no cover

    gpu_model.stream_fn = _cancel
    with pytest.raises(concurrent.futures.CancelledError):
        list(
            adapter.generate_voice_clone_streaming(
                text="Hello.",
                language="en",
                ref_audio=str(ref),
                ref_text="",
                xvec_only=True,
                chunk_size=4,
                max_new_tokens=100,
            )
        )

    # Silent and corrupt reference WAVs
    gpu_model.stream_fn = None
    sf.write(ref, np.zeros(48_000), 24_000)
    (frame,) = _pocket_request(adapter, ref)
    assert json.loads(frame[2])["code"] == "synthesis_failed"

    bad_wav = cuda_dir / "corrupt_cuda.wav"
    bad_wav.write_bytes(b"not a wav file")
    (frame,) = _pocket_request(adapter, bad_wav)
    assert json.loads(frame[2])["code"] == "synthesis_failed"

    assert adapter.device == "cuda"
    assert load_count == 1
