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
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    adapter, *_ = worker._load_and_warmup_pocket_model(cache_dir=str(tmp_path), ref_wav=str(ref))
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
