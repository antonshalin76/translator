"""Tests for local Qwen3-TTS 1.7B voice cloning, turn-boundary fallback, clause splitting, and cloud pipelining."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import struct
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from translator_sidecar.gemini_provider import (
    GEMINI_INPUT_RATE_HZ,
    GEMINI_OUTPUT_FRAME_BYTES,
    GEMINI_OUTPUT_RATE_HZ,
    GeminiLiveConfig,
)
from translator_sidecar.gemini_runtime import GeminiLiveProvider, GeminiProviderProtocolError
from translator_sidecar.local_voice_clone_tts import (
    LocalTtsError,
    LocalTtsTimeoutError,
    LocalTtsWorkerClient,
    resolve_pocket_tts_cache_dir_from_env,
)
from translator_sidecar.provider_contract import (
    AudioDirection,
    CloseProviderSession,
    CloseRequestReason,
    LOCAL_POCKET_TTS_MODEL,
    LOCAL_QWEN3_TTS_1_7B_MODEL,
    OpenProviderSession,
    PcmFormat,
    PrivacySafeProviderError,
    ProviderAudioDelta,
    ProviderHealth,
    ProviderId,
    ProviderSessionClosed,
    ProviderState,
    SafeErrorCode,
    SampleFormat,
    SessionCloseReason,
)
from translator_sidecar.voice_clone_tts import (
    CLOUD_CLAUSE_MIN_CHARS,
    LOCAL_CLAUSE_MIN_CHARS,
    TranslationSegmenter,
    VoiceCloneTtsScheduler,
)


def _open_local_request(
    *,
    target_language_code: str = "en",
    voice_clone_tts_model: str = LOCAL_QWEN3_TTS_1_7B_MODEL,
    voice_clone_enabled: bool = True,
) -> OpenProviderSession:
    return OpenProviderSession(
        session_id=uuid4(),
        provider_id=ProviderId.GEMINI,
        direction_id=AudioDirection.MICROPHONE,
        target_language_code=target_language_code,
        requested_input_format=PcmFormat(
            sample_rate_hz=GEMINI_INPUT_RATE_HZ,
            channels=1,
            sample_format=SampleFormat.S16LE,
            frame_duration_ms=20,
        ),
        requested_output_format=PcmFormat(
            sample_rate_hz=GEMINI_OUTPUT_RATE_HZ,
            channels=1,
            sample_format=SampleFormat.S16LE,
            frame_duration_ms=20,
        ),
        debug_text_enabled=False,
        voice_clone_enabled=voice_clone_enabled,
        voice_clone_tts_model=voice_clone_tts_model,
    )


def _live_msg(
    *,
    text: str = "",
    native_pcm: bytes | None = None,
    turn_complete: bool = False,
    finished: bool = False,
    source_language: str | None = None,
) -> Any:
    model_turn = (
        SimpleNamespace(
            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=native_pcm))]
        )
        if native_pcm is not None
        else None
    )
    in_tr = (
        SimpleNamespace(language_code=source_language)
        if source_language is not None
        else None
    )
    out_tr = (
        SimpleNamespace(text=text, finished=finished)
        if text or finished
        else None
    )
    return SimpleNamespace(
        server_content=SimpleNamespace(
            model_turn=model_turn,
            input_transcription=in_tr,
            output_transcription=out_tr,
            turn_complete=turn_complete,
        )
    )


class _FakeLocalClient:
    def __init__(
        self,
        *,
        configured: bool = True,
        ready: bool = True,
        starting: bool | None = None,
        synth_handler: Any = None,
    ) -> None:
        self.configured = configured
        self.ready = ready
        self.starting = (not ready) if starting is None else starting
        self.synth_handler = synth_handler
        self.started_models: list[str] = []
        self.stopped_count = 0
        self.closed = False
        self.calls: list[tuple[str, str, str]] = []

    def is_configured(self) -> bool:
        return self.configured

    def is_ready(self, model_id: str) -> bool:
        return self.ready

    def is_starting(self, model_id: str) -> bool:
        return self.starting and not self.ready

    def ensure_started(self, model_id: str) -> None:
        self.started_models.append(model_id)
        if not self.ready:
            self.starting = True

    async def wait_until_ready(self, model_id: str, *, timeout_s: float) -> None:
        self.ensure_started(model_id)
        assert self.is_ready(model_id)

    async def stop_worker(self) -> None:
        self.stopped_count += 1
        self.ready = False
        self.starting = False

    async def close(self) -> None:
        self.closed = True
        self.ready = False
        self.starting = False

    async def synthesize_stream(
        self,
        *,
        model_id: str,
        text: str,
        target_language_code: str,
    ) -> AsyncIterator[bytes]:
        self.calls.append((model_id, text, target_language_code))
        if self.synth_handler is not None:
            async with contextlib.aclosing(
                self.synth_handler(model_id, text, target_language_code)
            ) as gen:
                async for chunk in gen:
                    yield chunk
            return
        yield b"\x55" * GEMINI_OUTPUT_FRAME_BYTES


@pytest.mark.parametrize("failure", [None, "idle", "before_pcm", "after_pcm"])
def test_pocket_session_routes_only_local_pcm(failure: str | None) -> None:
    async def run() -> None:
        client = _FakeLocalClient()
        start_output = asyncio.Event()
        output = asyncio.Event()
        closed = asyncio.Event()
        local_pcm = b"\x55" * 40
        native_pcm = b"\x99" * GEMINI_OUTPUT_FRAME_BYTES
        phrase = "One translated sentence."
        cloud_calls = []
        published = []

        async def synth(*args):
            if failure != "before_pcm":
                yield local_pcm
            if failure:
                raise LocalTtsError("synthesis_failed")

        client.synth_handler = synth

        async def cloud(*args):
            cloud_calls.append(args)
            yield native_pcm

        class Live:
            async def receive(self):
                await start_output.wait()
                if failure is None:
                    yield _live_msg(text=phrase[:3], native_pcm=native_pcm)
                    await asyncio.sleep(0.7)
                    yield _live_msg(text=phrase[3:], native_pcm=native_pcm, turn_complete=True)
                else:
                    yield _live_msg(text=phrase, native_pcm=native_pcm, turn_complete=True)
                await asyncio.Event().wait()

        @contextlib.asynccontextmanager
        async def connect(*args):
            yield Live()

        async def publish(batch, commit):
            published.extend(batch)
            commit()
            for event in batch:
                if isinstance(event, ProviderAudioDelta):
                    output.set()
                if isinstance(event, ProviderSessionClosed):
                    closed.set()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=1.0, voice_clone_min_segment_chars=1),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "synthetic-voice"},
            session_factory=connect,
            tts_stream_factory=cloud,
            local_tts_client=client,
        )
        try:
            request = _open_local_request(voice_clone_tts_model=LOCAL_POCKET_TTS_MODEL)
            _, health = await provider.open_session(request, publish)
            assert health.state is ProviderState.READY
            if failure == "idle":
                client.ready = False
            start_output.set()
            await asyncio.wait_for((closed if failure else output).wait(), timeout=2.0)
            errors = [
                event for event in published if isinstance(event, PrivacySafeProviderError)
            ]
            if failure:
                assert [(error.code, error.retryable) for error in errors] == [
                    (SafeErrorCode.PROVIDER_UNAVAILABLE, False)
                ]
                assert [
                    event.reason
                    for event in published
                    if isinstance(event, ProviderSessionClosed)
                ] == [SessionCloseReason.PROVIDER_FAILURE]
            else:
                assert errors == []
            expected_pcm = (
                []
                if failure in {"idle", "before_pcm"}
                else [local_pcm.ljust(GEMINI_OUTPUT_FRAME_BYTES, b"\0")]
            )
            assert [
                event.pcm for event in published if isinstance(event, ProviderAudioDelta)
            ] == expected_pcm
            assert client.calls == (
                [] if failure == "idle" else [(LOCAL_POCKET_TTS_MODEL, phrase, "en")]
            )
            assert cloud_calls == []
            assert client.started_models == [LOCAL_POCKET_TTS_MODEL]
        finally:
            await provider.shutdown()

    asyncio.run(run())


def test_pocket_unsupported_target_preserves_running_worker() -> None:
    async def run() -> None:
        client = _FakeLocalClient()
        provider = GeminiLiveProvider(
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "synthetic-voice"},
            local_tts_client=client,
        )
        request = _open_local_request(
            voice_clone_tts_model=LOCAL_POCKET_TTS_MODEL, target_language_code="fr"
        )
        with pytest.raises(GeminiProviderProtocolError, match="^unsupported_language$"):
            await provider.open_session(request, lambda batch, commit: None)
        assert client.started_models == []
        assert client.stopped_count == 0

    asyncio.run(run())


# --- Scenario 9: Clause-level segmentation (Item 3a) ---


def test_clause_segmentation_splits_long_clauses_and_preserves_numbers() -> None:
    seg = TranslationSegmenter(min_chars=16, max_chars=480)
    # Must NOT split on numeric comma (1,000) or time colon (12:30).
    numeric = "We expect about 1,000 attendees at 12:30 today "
    assert seg.push(numeric, clause_min_chars=LOCAL_CLAUSE_MIN_CHARS) == []
    assert seg.flush() == numeric.strip()

    # Local threshold (36 chars): splits after comma + space once >=36 chars.
    seg_local = TranslationSegmenter(min_chars=16, max_chars=480)
    out = seg_local.push(
        "After reviewing the telemetry carefully, we can ship now",
        clause_min_chars=LOCAL_CLAUSE_MIN_CHARS,
    )
    assert out == ["After reviewing the telemetry carefully,"]
    assert seg_local.flush() == "we can ship now"

    # Cloud unpressured threshold (56 chars): does NOT split at 40 chars, DOES split at >=56 chars.
    seg_cloud = TranslationSegmenter(min_chars=16, max_chars=480)
    assert (
        seg_cloud.push(
            "After reviewing the telemetry carefully, we can ship now",
            clause_min_chars=CLOUD_CLAUSE_MIN_CHARS,
        )
        == []
    )
    out2 = seg_cloud.push(
        " without waiting for another cycle; next step is QA ",
        clause_min_chars=CLOUD_CLAUSE_MIN_CHARS,
    )
    assert out2 == [
        "After reviewing the telemetry carefully, we can ship now without waiting for another cycle;"
    ]
    assert seg_cloud.flush() == "next step is QA"

    # Cloud pressured (clause_min_chars=None): no clause split until sentence end.
    seg_pressured = TranslationSegmenter(min_chars=16, max_chars=480)
    assert (
        seg_pressured.push(
            "After reviewing the telemetry carefully, we can ship now; next step is QA ",
            clause_min_chars=None,
        )
        == []
    )


# --- LocalTtsWorkerClient real subprocess lifecycle, mtime reuse, and post-chunk stall ---


def _write_fake_worker_script(path: Path) -> None:
    path.write_text(
        """
import json, struct, sys, time
FRAME = struct.Struct("<BII")
def send(kind, req_id, payload):
    sys.stdout.buffer.write(FRAME.pack(kind, req_id, len(payload)) + payload)
    sys.stdout.buffer.flush()
assert "--ref-text" not in sys.argv and "--ref-wav" not in sys.argv, f"leaked ref in argv: {sys.argv}"
init_line = sys.stdin.readline()
init_cmd = json.loads(init_line)
assert init_cmd.get("op") == "init", f"expected init cmd, got {init_cmd}"
assert init_cmd.get("ref_text") not in " ".join(sys.argv) or not init_cmd.get("ref_text")
send(1, 0, b'{"model_id":"local-qwen3-tts-1.7b"}')
for raw in sys.stdin:
    cmd = json.loads(raw)
    if cmd.get("op") == "shutdown":
        break
    rid = int(cmd["id"])
    text = cmd.get("text", "")
    if text == "STALL_BEFORE_FIRST":
        time.sleep(10)
    elif text == "STALL_AFTER_FIRST":
        send(2, rid, b"\\x44" * 960)
        time.sleep(10)
    elif text == "NON_OOM_ERR":
        send(4, rid, b'{"code":"synthesis_failed","message":"boom"}')
    elif text == "EMPTY_DONE":
        send(3, rid, b'{"chunks":0}')
    else:
        send(2, rid, b"\\x22" * 960)
        send(3, rid, b"{}")
""".strip(),
        encoding="utf-8",
    )


def test_pocket_worker_uses_own_cache_and_warm_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        _write_fake_worker_script(tmp_path / "local_tts_worker.py")
        ref_dir = tmp_path / "reference"
        ref_dir.mkdir()
        (ref_dir / "reference.wav").write_bytes(b"RIFF")
        state_dir = tmp_path / "state"
        pocket_cache = state_dir / "translator/pocket-tts"
        qwen_cache = state_dir / "translator/qwen3-tts/hf_cache"
        client = LocalTtsWorkerClient.from_env({
            "TRANSLATOR_TTS_ROOT": str(tmp_path),
            "TRANSLATOR_TTS_PYTHON": sys.executable,
            "TRANSLATOR_VOICE_CLONE_DIR": str(ref_dir),
            "XDG_STATE_HOME": str(state_dir),
        })
        spawn = asyncio.create_subprocess_exec
        invocations = []

        async def record_model_and_cache(*args, **kwargs):
            invocations.append(args[-4:])
            return await spawn(*args, **kwargs)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", record_model_and_cache)
        try:
            await client.wait_until_ready(LOCAL_QWEN3_TTS_1_7B_MODEL, timeout_s=2.0)
            qwen_proc = client._proc
            assert qwen_proc is not None
            await client.wait_until_ready(LOCAL_POCKET_TTS_MODEL, timeout_s=2.0)
            assert qwen_proc.returncode is not None
            pocket_proc = client._proc
            assert pocket_proc is not None
            await client.wait_until_ready(LOCAL_POCKET_TTS_MODEL, timeout_s=2.0)
            assert client._proc is pocket_proc
            (ref_dir / "reference.txt").write_text("Synthetic text.", encoding="utf-8")
            assert not client.is_ready(LOCAL_POCKET_TTS_MODEL)
            await client.wait_until_ready(LOCAL_POCKET_TTS_MODEL, timeout_s=2.0)
            assert pocket_proc.returncode is not None
            assert invocations == [
                ("--model-id", LOCAL_QWEN3_TTS_1_7B_MODEL, "--cache-dir", str(qwen_cache)),
                ("--model-id", LOCAL_POCKET_TTS_MODEL, "--cache-dir", str(pocket_cache)),
                ("--model-id", LOCAL_POCKET_TTS_MODEL, "--cache-dir", str(pocket_cache)),
            ]
        finally:
            await client.close()

    assert resolve_pocket_tts_cache_dir_from_env({"HOME": str(tmp_path)}) == (
        tmp_path / ".local/state/translator/pocket-tts"
    )
    assert resolve_pocket_tts_cache_dir_from_env({
        "TRANSLATOR_POCKET_TTS_CACHE_DIR": str(tmp_path / "override"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
    }) == tmp_path / "override"
    asyncio.run(run())


@pytest.mark.parametrize("failure", ["missing", "worker_exit", "timeout", "cancel", "switch", "shared"])
def test_pocket_open_does_not_start_live_during_failed_warmup(
    tmp_path: Path, failure: str
) -> None:
    async def run() -> None:
        script = tmp_path / "worker.py"
        if failure == "worker_exit":
            script.write_text("raise SystemExit(1)\n", encoding="utf-8")
        else:
            _write_fake_worker_script(script)
            script.write_text(
                "import sys, time\n"
                f"if {LOCAL_POCKET_TTS_MODEL!r} in sys.argv:\n"
                "    sys.stdin.readline()\n"
                "    time.sleep(30)\n" + script.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
        if failure != "missing":
            (tmp_path / "reference.wav").write_bytes(b"RIFF")
        client = LocalTtsWorkerClient(
            worker_python=Path(sys.executable),
            worker_script=script,
            voice_clone_dir=tmp_path,
            cache_dir=tmp_path / "qwen",
            pocket_cache_dir=tmp_path / "pocket",
        )
        live_calls = []

        @contextlib.asynccontextmanager
        async def connect(*args):
            live_calls.append(args)
            yield None

        provider = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=0.2 if failure == "timeout" else 3.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "synthetic-voice"},
            session_factory=connect,
            local_tts_client=client,
        )
        request = _open_local_request(voice_clone_tts_model=LOCAL_POCKET_TTS_MODEL)
        opening = asyncio.create_task(provider.open_session(request, lambda *args: None))

        async def wait_for_spawn():
            while client._proc is None:
                await asyncio.sleep(0.01)

        try:
            if failure in {"cancel", "switch", "shared"}:
                await asyncio.wait_for(wait_for_spawn(), timeout=2.0)
                proc = client._proc
                assert proc is not None
                if failure == "switch":
                    client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
                    replacement = client._startup_task
                if failure == "shared":
                    other = asyncio.create_task(client.wait_until_ready(LOCAL_POCKET_TTS_MODEL, timeout_s=3))
                    await asyncio.sleep(0)
                opening.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await opening
                if failure == "shared":
                    assert proc.returncode is None and client.is_starting(LOCAL_POCKET_TTS_MODEL)
                    other.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await other
                if failure == "switch":
                    assert client._startup_task is replacement
                    await client.wait_until_ready(LOCAL_QWEN3_TTS_1_7B_MODEL, timeout_s=2.0)
                    assert client._startup_task is replacement
                    assert client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
                else:
                    assert client._proc is None
                assert proc.returncode is not None
            else:
                with pytest.raises(GeminiProviderProtocolError, match="^provider_unavailable$"):
                    await asyncio.wait_for(opening, timeout=2.0)
                assert client._proc is None
            assert live_calls == []
        finally:
            opening.cancel()
            await asyncio.gather(opening, return_exceptions=True)
            await provider.shutdown()

    asyncio.run(run())


def test_local_worker_client_reuses_warm_worker_invalidates_on_mtime_and_bounds_post_chunk_stall(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        script = tmp_path / "fake_worker.py"
        _write_fake_worker_script(script)
        vc_dir = tmp_path / "voice-clone"
        vc_dir.mkdir()
        ref_wav = vc_dir / "reference.wav"
        ref_wav.write_bytes(b"RIFF" + b"\x00" * 64)
        (vc_dir / "reference.txt").write_text("PRIVATE_TRANSCRIPT_DO_NOT_LEAK", encoding="utf-8")

        client = LocalTtsWorkerClient(
            worker_python=Path(sys.executable),
            worker_script=script,
            voice_clone_dir=vc_dir,
            cache_dir=tmp_path / "cache",
            startup_timeout_s=5.0,
            first_chunk_timeout_s=0.35,
            chunk_timeout_s=0.25,
            total_timeout_s=2.0,
        )
        try:
            assert client.is_configured()
            client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
            first_pid = client._proc.pid  # type: ignore[union-attr]

            # Warm reuse on second ensure_started with unchanged mtime.
            client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            assert client._proc.pid == first_pid  # type: ignore[union-attr]

            chunks = [
                c
                async for c in client.synthesize_stream(
                    model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                    text="Hello world.",
                    target_language_code="en",
                )
            ]
            assert chunks == [b"\x22" * 960]

            # Post-first-chunk stall triggers chunk_timeout_s, kills worker, and releases lock.
            received: list[bytes] = []
            with pytest.raises(LocalTtsTimeoutError) as exc_info:
                async for c in client.synthesize_stream(
                    model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                    text="STALL_AFTER_FIRST",
                    target_language_code="en",
                ):
                    received.append(c)
            assert received == [b"\x44" * 960]
            assert exc_info.value.code == "post_chunk_timeout"
            assert client._proc is None
            assert not client._synth_lock.locked()

            # Restart and verify non-OOM ERROR frame also recycles worker cleanly.
            client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)

            with pytest.raises(LocalTtsError) as err_info:
                async for _ in client.synthesize_stream(
                    model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                    text="NON_OOM_ERR",
                    target_language_code="en",
                ):
                    pass
            assert err_info.value.code == "synthesis_failed"
            assert client._proc is None
            assert not client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)

            # Restart and verify mtime invalidation when reference.txt appears.
            client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)

            (vc_dir / "reference.txt").write_text("new text", encoding="utf-8")
            assert not client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
        finally:
            await client.close()

    asyncio.run(run())


# --- Scenarios 5 & 6: Local Voice Clone without VOICE_ID & non-blocking warmup ---


def test_local_voice_clone_without_voice_id_warms_up_nonblocking_then_switches_at_turn_boundary() -> None:
    async def run() -> None:
        keep_open = asyncio.Event()
        turn1_done = asyncio.Event()
        local_played = asyncio.Event()
        local_client = _FakeLocalClient(configured=True, ready=False)

        async def synth_handler(model_id: str, text: str, lang: str):
            yield b"\x77" * GEMINI_OUTPUT_FRAME_BYTES
            local_played.set()

        local_client.synth_handler = synth_handler

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                # Turn 1 arrives while local worker is still warming up -> native audio plays!
                yield _live_msg(
                    text="Warmup phrase.",
                    native_pcm=b"\x11" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=False,
                )
                # Worker becomes ready mid-turn 1 -> switch must wait for turn_done!
                local_client.ready = True
                yield _live_msg(
                    native_pcm=b"\x12" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                turn1_done.set()
                await asyncio.sleep(0.02)
                # Turn 2 -> now uses local GPU TTS!
                yield _live_msg(
                    text="Local GPU voice now.",
                    native_pcm=b"\x99" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key"},  # NO VOICE_ID!
            session_factory=factory,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        req = _open_local_request(target_language_code="en")
        opened, health = await provider.open_session(req, publish)
        assert opened.session_id == req.session_id
        assert health.state is ProviderState.DEGRADED
        assert health.safe_error is not None
        assert health.safe_error.code is SafeErrorCode.PROVIDER_UNAVAILABLE
        assert local_client.started_models == [LOCAL_QWEN3_TTS_1_7B_MODEL]

        await asyncio.wait_for(turn1_done.wait(), timeout=2.0)
        await asyncio.wait_for(local_played.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(
                session_id=req.session_id, reason=CloseRequestReason.USER_STOP
            )
        )
        await provider.wait_publications(req.session_id)

        audio_bytes = [e.pcm for e in published if isinstance(e, ProviderAudioDelta)]
        assert audio_bytes == [
            b"\x11" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x12" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x77" * GEMINI_OUTPUT_FRAME_BYTES,
        ]
        assert any(
            isinstance(e, ProviderHealth) and e.state is ProviderState.READY
            for e in published
        )
        assert local_client.calls == [
            (LOCAL_QWEN3_TTS_1_7B_MODEL, "Local GPU voice now.", "en")
        ]

    asyncio.run(run())


# --- Scenario 7: Unsupported target language (A3) with and without VOICE_ID ---


def test_unsupported_target_language_routes_to_cloud_with_voice_id_and_native_without() -> None:
    async def run() -> None:
        # Part A: WITH VOICE_ID -> routes unconditionally to cloud flash-lite-tts, never starts local worker.
        keep_open_a = asyncio.Event()
        cloud_done = asyncio.Event()
        cloud_calls: list[tuple[str, str]] = []

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            cloud_calls.append((model_id, text))
            yield b"\x33" * GEMINI_OUTPUT_FRAME_BYTES
            cloud_done.set()

        class _PlSession:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(
                    text="Dzien dobry wszystkim.",
                    native_pcm=b"\x99" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await keep_open_a.wait()

        @contextlib.asynccontextmanager
        async def factory_a(req, key, res):
            yield _PlSession()

        local_a = _FakeLocalClient(configured=True, ready=True)
        published_a: list[object] = []

        async def publish_a(batch, commit):
            published_a.extend(batch)
            commit()

        prov_a = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory_a,
            tts_stream_factory=fake_cloud,
            local_tts_client=local_a,  # type: ignore[arg-type]
        )
        req_a = _open_local_request(target_language_code="pl")
        _, health_a = await prov_a.open_session(req_a, publish_a)
        assert health_a.state is ProviderState.READY
        await asyncio.wait_for(cloud_done.wait(), timeout=2.0)
        keep_open_a.set()
        await prov_a.close_session(
            CloseProviderSession(session_id=req_a.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await prov_a.wait_publications(req_a.session_id)
        assert local_a.started_models == []
        assert local_a.stopped_count >= 1
        assert cloud_calls == [("gemini-3.8-flash-lite-tts", "Dzien dobry wszystkim.")]
        assert [e.pcm for e in published_a if isinstance(e, ProviderAudioDelta)] == [
            b"\x33" * GEMINI_OUTPUT_FRAME_BYTES
        ]

        # Part B: WITHOUT VOICE_ID -> native Live audio (DEGRADED, UNSUPPORTED_LANGUAGE).
        keep_open_b = asyncio.Event()
        native_seen = asyncio.Event()

        class _PlNativeSession:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(
                    text="Dzien dobry.",
                    native_pcm=b"\x44" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                native_seen.set()
                await keep_open_b.wait()

        @contextlib.asynccontextmanager
        async def factory_b(req, key, res):
            yield _PlNativeSession()

        local_b = _FakeLocalClient(configured=True, ready=True)
        published_b: list[object] = []

        async def publish_b(batch, commit):
            published_b.extend(batch)
            commit()

        prov_b = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key"},
            session_factory=factory_b,
            local_tts_client=local_b,  # type: ignore[arg-type]
        )
        req_b = _open_local_request(target_language_code="pl")
        _, health_b = await prov_b.open_session(req_b, publish_b)
        assert health_b.state is ProviderState.DEGRADED
        assert health_b.safe_error is not None
        assert health_b.safe_error.code is SafeErrorCode.UNSUPPORTED_LANGUAGE
        await asyncio.wait_for(native_seen.wait(), timeout=2.0)
        await asyncio.sleep(0.02)
        keep_open_b.set()
        await prov_b.close_session(
            CloseProviderSession(session_id=req_b.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await prov_b.wait_publications(req_b.session_id)
        assert [e.pcm for e in published_b if isinstance(e, ProviderAudioDelta)] == [
            b"\x44" * GEMINI_OUTPUT_FRAME_BYTES
        ]

    asyncio.run(run())


# --- Scenario 8 (ALL 5 sub-cases): Mid-turn, cross-turn, and post-first-chunk stall recovery ---


def test_scenario_8_with_voice_id_case_a_retry_and_case_b_no_replay_plus_restart_budget() -> None:
    async def run() -> None:
        keep_open = asyncio.Event()
        all_done = asyncio.Event()
        local_attempt = 0

        local_client = _FakeLocalClient(configured=True, ready=True)

        async def synth_handler(model_id: str, text: str, lang: str):
            nonlocal local_attempt
            local_attempt += 1
            if local_attempt == 1:
                # Case A: fail BEFORE 1st chunk -> must retry SAME segment on cloud!
                local_client.ready = False
                raise LocalTtsError("cuda_oom")
            if local_attempt == 2:
                # Case B (post-first-chunk timeout): emit 1 chunk then stall/timeout -> pad, NO replay!
                yield b"\x61" * GEMINI_OUTPUT_FRAME_BYTES
                local_client.ready = False
                raise LocalTtsTimeoutError("post_chunk_timeout")
            # 3rd attempt (after 2 restarts exhausted): never reached when ready stays False
            yield b"\x62" * GEMINI_OUTPUT_FRAME_BYTES

        local_client.synth_handler = synth_handler
        cloud_calls: list[str] = []

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            cloud_calls.append(text)
            if len(cloud_calls) == 1:
                # Simulate restart #1 becoming READY after cloud handled seg 1.
                local_client.ready = True
                yield b"\x51" * GEMINI_OUTPUT_FRAME_BYTES
            else:
                yield b"\x52" * GEMINI_OUTPUT_FRAME_BYTES
                all_done.set()

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(text="Segment one fails before chunk.", turn_complete=True, finished=True)
                await asyncio.sleep(0.05)
                yield _live_msg(text="Segment two stalls after chunk.", turn_complete=True, finished=True)
                await asyncio.sleep(0.05)
                yield _live_msg(text="Segment three goes to cloud.", turn_complete=True, finished=True)
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        req = _open_local_request(target_language_code="en")
        await provider.open_session(req, publish)
        await asyncio.wait_for(all_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        # Seg 1 retried on cloud; Seg 2 NOT replayed on cloud; Seg 3 routed to cloud!
        assert cloud_calls == [
            "Segment one fails before chunk.",
            "Segment three goes to cloud.",
        ]
        audio = [e for e in published if isinstance(e, ProviderAudioDelta)]
        assert [e.pcm for e in audio] == [
            b"\x51" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x61" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x52" * GEMINI_OUTPUT_FRAME_BYTES,
        ]
        assert [e.sequence for e in audio] == [0, 1, 2]
        # Initial start + 2 bounded restarts = 3 ensure_started calls total.
        assert len(local_client.started_models) == 3

    asyncio.run(run())


def test_scenario_8_without_voice_id_same_turn_case_a_second_segment_never_repeats_speech() -> None:
    async def run() -> None:
        keep_open = asyncio.Event()
        seg1_done = asyncio.Event()
        seg2_failed = asyncio.Event()
        turn2_sent = asyncio.Event()
        local_client = _FakeLocalClient(configured=True, ready=True)
        call_idx = 0

        async def synth_handler(model_id: str, text: str, lang: str):
            nonlocal call_idx
            call_idx += 1
            if call_idx == 1:
                yield b"\x71" * GEMINI_OUTPUT_FRAME_BYTES
                seg1_done.set()
                return
            # 2nd segment of SAME turn fails BEFORE 1st chunk!
            local_client.ready = False
            seg2_failed.set()
            raise LocalTtsError("worker_crashed")

        local_client.synth_handler = synth_handler

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                # Same turn emits seg 1, waits for it to play, then emits seg 2 (still same turn!).
                yield _live_msg(
                    text="First sentence of turn one.",
                    native_pcm=b"\xaa" * GEMINI_OUTPUT_FRAME_BYTES,
                )
                await asyncio.wait_for(seg1_done.wait(), timeout=2.0)
                yield _live_msg(
                    text="Second sentence of turn one.",
                    native_pcm=b"\xab" * GEMINI_OUTPUT_FRAME_BYTES,
                )
                await asyncio.wait_for(seg2_failed.wait(), timeout=2.0)
                await asyncio.sleep(0.02)
                # Remaining native audio of turn 1 MUST STAY SUPPRESSED (no repeated speech)!
                yield _live_msg(
                    native_pcm=b"\xac" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                )
                # Turn 2 MUST play natively in full!
                yield _live_msg(
                    text="Clean turn two.",
                    native_pcm=b"\x22" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                )
                turn2_sent.set()
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=10,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key"},  # NO VOICE_ID
            session_factory=factory,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        req = _open_local_request(target_language_code="en")
        await provider.open_session(req, publish)
        await asyncio.wait_for(turn2_sent.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        audio = [e for e in published if isinstance(e, ProviderAudioDelta)]
        assert [e.pcm for e in audio] == [
            b"\x71" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x22" * GEMINI_OUTPUT_FRAME_BYTES,
        ]
        assert [e.sequence for e in audio] == [0, 1]

    asyncio.run(run())


def test_scenario_8_without_voice_id_cross_turn_post_chunk_stall_gates_truncated_turn_n_plus_1() -> None:
    """Exact plan-audit-r3 & r4 regression:
    Turn N publishes 1 local chunk then stalls until receiver has processed turn_done
    AND discarded opening native audio prefix of turn N+1. On timeout expiry (Case B),
    the remaining native audio tail of turn N+1 MUST remain suppressed, and turn N+2
    MUST play natively in full!
    """

    async def run() -> None:
        keep_open = asyncio.Event()
        turn_n_chunk_published = asyncio.Event()
        turn_n1_prefix_skipped = asyncio.Event()
        fallback_entered = asyncio.Event()
        turn_n2_sent = asyncio.Event()
        local_client = _FakeLocalClient(configured=True, ready=True)

        async def synth_handler(model_id: str, text: str, lang: str):
            yield b"\x81" * GEMINI_OUTPUT_FRAME_BYTES
            turn_n_chunk_published.set()
            # Stall until receiver has advanced to turn N+1 and discarded its opening prefix!
            await asyncio.wait_for(turn_n1_prefix_skipped.wait(), timeout=2.0)
            local_client.ready = False
            raise LocalTtsTimeoutError("post_chunk_timeout")

        local_client.synth_handler = synth_handler

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                # Turn N: emit text & finish turn N.
                yield _live_msg(
                    text="Turn N sentence.",
                    native_pcm=b"\xa0" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.wait_for(turn_n_chunk_published.wait(), timeout=2.0)
                # Turn N+1 opening native audio arrives while Turn N TTS is still stalled -> skipped!
                yield _live_msg(
                    text="Turn N plus one opening.",
                    native_pcm=b"\xb1" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=False,
                )
                turn_n1_prefix_skipped.set()
                await asyncio.wait_for(fallback_entered.wait(), timeout=2.0)
                # Turn N+1 tail arrives AFTER fallback activated -> MUST STAY SUPPRESSED!
                yield _live_msg(
                    native_pcm=b"\xb2" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                # Turn N+2 arrives cleanly -> MUST PLAY IN FULL!
                yield _live_msg(
                    text="Turn N plus two clean.",
                    native_pcm=b"\xc1" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=False,
                )
                yield _live_msg(
                    native_pcm=b"\xc2" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                turn_n2_sent.set()
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            for item in batch:
                if isinstance(item, ProviderHealth) and item.state is ProviderState.DEGRADED:
                    fallback_entered.set()
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key"},  # NO VOICE_ID
            session_factory=factory,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        req = _open_local_request(target_language_code="en")
        await provider.open_session(req, publish)
        await asyncio.wait_for(turn_n2_sent.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        audio = [e for e in published if isinstance(e, ProviderAudioDelta)]
        assert [e.pcm for e in audio] == [
            b"\x81" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\xc1" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\xc2" * GEMINI_OUTPUT_FRAME_BYTES,
        ]
        assert [e.sequence for e in audio] == [0, 1, 2]

    asyncio.run(run())


# --- Scenario 10: Cloud TTS depth-2 bounded prefetch pipelining (Item 3b) ---


def test_cloud_tts_depth2_pipelining_overlaps_ttfb_preserves_order_and_cancels_cleanly() -> None:
    async def run() -> None:
        keep_open = asyncio.Event()
        seg1_first_chunk = asyncio.Event()
        seg2_started_during_seg1 = asyncio.Event()
        seg2_done = asyncio.Event()
        call_events: list[str] = []

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            if "First" in text:
                call_events.append("start:1")
                yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
                seg1_first_chunk.set()
                # Wait for seg 2 prefetch to start BEFORE seg 1 finishes chunk 2!
                await asyncio.wait_for(seg2_started_during_seg1.wait(), timeout=2.0)
                yield b"\x12" * GEMINI_OUTPUT_FRAME_BYTES
                call_events.append("end:1")
            else:
                call_events.append("start:2")
                seg2_started_during_seg1.set()
                yield b"\x21" * GEMINI_OUTPUT_FRAME_BYTES
                yield b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
                call_events.append("end:2")
                seg2_done.set()

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(text="First long cloud sentence.", turn_complete=True, finished=True)
                await asyncio.wait_for(seg1_first_chunk.wait(), timeout=2.0)
                yield _live_msg(text="Second long cloud sentence.", turn_complete=True, finished=True)
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                voice_clone_rpm_limit=100,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
        )
        req = _open_local_request(
            target_language_code="en",
            voice_clone_tts_model="gemini-3.8-flash-lite-tts",
        )
        await provider.open_session(req, publish)
        await asyncio.wait_for(seg2_done.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        # Verify seg 2 started BEFORE seg 1 ended (true overlap!)
        assert call_events.index("start:2") < call_events.index("end:1")
        # Verify strictly ordered PCM output (all seg 1 frames before all seg 2 frames!)
        audio = [e for e in published if isinstance(e, ProviderAudioDelta)]
        assert [e.pcm for e in audio] == [
            b"\x11" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x12" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x21" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x22" * GEMINI_OUTPUT_FRAME_BYTES,
        ]
        assert [e.sequence for e in audio] == [0, 1, 2, 3]

    asyncio.run(run())


def test_cloud_tts_depth2_prefetch_cancels_cleanly_on_close_and_handles_429() -> None:
    async def run() -> None:
        keep_open = asyncio.Event()
        seg1_first_chunk = asyncio.Event()
        seg2_prefetch_started = asyncio.Event()
        seg2_cancelled = asyncio.Event()

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            if "First" in text:
                yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
                seg1_first_chunk.set()
                await asyncio.wait_for(seg2_prefetch_started.wait(), timeout=2.0)
                await asyncio.sleep(5.0)
            else:
                seg2_prefetch_started.set()
                try:
                    await asyncio.sleep(5.0)
                    yield b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
                except asyncio.CancelledError:
                    seg2_cancelled.set()
                    raise

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(text="First long cloud sentence.", turn_complete=True, finished=True)
                await asyncio.wait_for(seg1_first_chunk.wait(), timeout=2.0)
                yield _live_msg(text="Second long cloud sentence.", turn_complete=True, finished=True)
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        async def publish(batch, commit):
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                voice_clone_rpm_limit=100,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
        )
        req = _open_local_request(
            target_language_code="en",
            voice_clone_tts_model="gemini-3.8-flash-lite-tts",
        )
        await provider.open_session(req, publish)
        await asyncio.wait_for(seg2_prefetch_started.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)
        assert seg2_cancelled.is_set()

    asyncio.run(run())


def test_scenario_6_with_voice_id_keeps_cloud_route_until_next_turn_boundary() -> None:
    """Finding 1 regression: when worker becomes READY mid-turn while VOICE_ID warmup
    is using cloud TTS, stay on cloud for the rest of that turn and switch to local on the next turn.
    """

    async def run() -> None:
        keep_open = asyncio.Event()
        seg1_cloud_done = asyncio.Event()
        seg2_cloud_done = asyncio.Event()
        seg3_local_done = asyncio.Event()
        local_client = _FakeLocalClient(configured=True, ready=False)

        async def local_synth(model_id: str, text: str, lang: str):
            yield b"\x77" * GEMINI_OUTPUT_FRAME_BYTES
            seg3_local_done.set()

        local_client.synth_handler = local_synth
        cloud_calls: list[str] = []

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            cloud_calls.append(text)
            if len(cloud_calls) == 1:
                yield b"\x31" * GEMINI_OUTPUT_FRAME_BYTES
                # Worker finishes warming up right after S1 of turn 1!
                local_client.ready = True
                seg1_cloud_done.set()
            else:
                yield b"\x32" * GEMINI_OUTPUT_FRAME_BYTES
                seg2_cloud_done.set()

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                # Turn 1 segment 1 (cloud warmup).
                yield _live_msg(text="Turn one first clause.", turn_complete=False)
                await asyncio.wait_for(seg1_cloud_done.wait(), timeout=2.0)
                # Turn 1 segment 2 (SAME turn 1, even though local_client.ready is now True!).
                yield _live_msg(
                    text="Turn one second clause.", turn_complete=True, finished=True
                )
                await asyncio.wait_for(seg2_cloud_done.wait(), timeout=2.0)
                # Turn 2 segment 3 -> clean turn boundary, MUST switch to local GPU TTS!
                yield _live_msg(
                    text="Turn two switches local.", turn_complete=True, finished=True
                )
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=10,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        req = _open_local_request(target_language_code="en")
        await provider.open_session(req, publish)
        await asyncio.wait_for(seg3_local_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert cloud_calls == ["Turn one first clause.", "Turn one second clause."]
        assert local_client.calls == [
            (LOCAL_QWEN3_TTS_1_7B_MODEL, "Turn two switches local.", "en")
        ]
        audio = [e for e in published if isinstance(e, ProviderAudioDelta)]
        assert [e.pcm for e in audio] == [
            b"\x31" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x32" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x77" * GEMINI_OUTPUT_FRAME_BYTES,
        ]

    asyncio.run(run())


def test_scenario_8_non_oom_error_and_fast_restart_still_enforce_cloud_handoff() -> None:
    """Finding 2 regression:
    - Case A non-OOM error must retry that segment on cloud even if worker remains ready.
    - Case B post-chunk timeout must hand off S+1 to cloud even if worker restarts instantaneously.
    """

    async def run() -> None:
        keep_open = asyncio.Event()
        s1_cloud_done = asyncio.Event()
        s2_local_failed = asyncio.Event()
        s3_cloud_done = asyncio.Event()
        s4_local_done = asyncio.Event()
        local_client = _FakeLocalClient(configured=True, ready=True)
        local_texts: list[str] = []

        async def local_synth(model_id: str, text: str, lang: str):
            local_texts.append(text)
            if "Seg1" in text:
                # Worker stays ready=True (worst case!) and raises non-OOM error before chunk 1.
                raise LocalTtsError("synthesis_failed")
            if "Seg2" in text:
                yield b"\x62" * GEMINI_OUTPUT_FRAME_BYTES
                s2_local_failed.set()
                # Fast restart keeps ready=True, but Case B must STILL route Seg3 to cloud!
                raise LocalTtsTimeoutError("post_chunk_timeout")
            yield b"\x64" * GEMINI_OUTPUT_FRAME_BYTES
            s4_local_done.set()

        local_client.synth_handler = local_synth
        cloud_texts: list[str] = []

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            cloud_texts.append(text)
            if "Seg1" in text:
                yield b"\x51" * GEMINI_OUTPUT_FRAME_BYTES
                s1_cloud_done.set()
            else:
                yield b"\x53" * GEMINI_OUTPUT_FRAME_BYTES
                s3_cloud_done.set()

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(text="Seg1 non-OOM failure.", turn_complete=True, finished=True)
                await asyncio.wait_for(s1_cloud_done.wait(), timeout=2.0)
                yield _live_msg(text="Seg2 post-chunk timeout.", turn_complete=True, finished=True)
                await asyncio.wait_for(s2_local_failed.wait(), timeout=2.0)
                await asyncio.sleep(0.02)
                yield _live_msg(text="Seg3 cloud handoff.", turn_complete=True, finished=True)
                await asyncio.wait_for(s3_cloud_done.wait(), timeout=2.0)
                yield _live_msg(text="Seg4 resumes local.", turn_complete=True, finished=True)
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        req = _open_local_request(target_language_code="en")
        await provider.open_session(req, publish)
        await asyncio.wait_for(s4_local_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        # Seg1 tried local ONCE then retried on cloud; Seg2 NOT replayed; Seg3 handed off to cloud; Seg4 resumed local.
        assert local_texts == [
            "Seg1 non-OOM failure.",
            "Seg2 post-chunk timeout.",
            "Seg4 resumes local.",
        ]
        assert cloud_texts == [
            "Seg1 non-OOM failure.",
            "Seg3 cloud handoff.",
        ]
        audio = [e for e in published if isinstance(e, ProviderAudioDelta)]
        assert [e.pcm for e in audio] == [
            b"\x51" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x62" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x53" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x64" * GEMINI_OUTPUT_FRAME_BYTES,
        ]
        assert [e.sequence for e in audio] == [0, 1, 2, 3]

    asyncio.run(run())


def test_scenario_10_cloud_429_cancels_prefetched_successor_and_reschedules_in_order() -> None:
    """Finding 3 regression: after Seg 1 publishes audio and hits 429 while Seg 2 is
    already prefetched on the same model, cancel that prefetch and reschedule Seg 2
    in order onto the companion model under the updated rate-limit state.
    """

    class _RateLimit429(RuntimeError):
        status_code = 429

    async def run() -> None:
        keep_open = asyncio.Event()
        seg1_first_chunk = asyncio.Event()
        seg2_prefetch_started = asyncio.Event()
        seg2_prefetch_cancelled = asyncio.Event()
        seg2_companion_done = asyncio.Event()
        cloud_calls: list[tuple[str, str]] = []

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            cloud_calls.append((model_id, text))
            if "First" in text:
                yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
                seg1_first_chunk.set()
                await asyncio.wait_for(seg2_prefetch_started.wait(), timeout=2.0)
                raise _RateLimit429("429 RESOURCE_EXHAUSTED retry in 30s")
            if model_id == "gemini-3.8-flash-lite-tts":
                # Prefetched BEFORE 429 cooldown -> must be cancelled!
                seg2_prefetch_started.set()
                try:
                    await asyncio.sleep(5.0)
                    yield b"\xee" * GEMINI_OUTPUT_FRAME_BYTES
                except asyncio.CancelledError:
                    seg2_prefetch_cancelled.set()
                    raise
            # Rescheduled onto companion model gemini-3.8-flash-tts!
            yield b"\x21" * GEMINI_OUTPUT_FRAME_BYTES
            yield b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
            seg2_companion_done.set()

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(
                    text="First cloud segment hits 429.", turn_complete=True, finished=True
                )
                await asyncio.wait_for(seg1_first_chunk.wait(), timeout=2.0)
                yield _live_msg(
                    text="Second cloud segment prefetched.", turn_complete=True, finished=True
                )
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                voice_clone_rpm_limit=100,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
        )
        req = _open_local_request(
            target_language_code="en",
            voice_clone_tts_model="gemini-3.8-flash-lite-tts",
        )
        await provider.open_session(req, publish)
        await asyncio.wait_for(seg2_companion_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert seg2_prefetch_cancelled.is_set()
        assert cloud_calls == [
            ("gemini-3.8-flash-lite-tts", "First cloud segment hits 429."),
            ("gemini-3.8-flash-lite-tts", "Second cloud segment prefetched."),
            ("gemini-3.8-flash-tts", "Second cloud segment prefetched."),
        ]
        audio = [e for e in published if isinstance(e, ProviderAudioDelta)]
        assert [e.pcm for e in audio] == [
            b"\x11" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x21" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x22" * GEMINI_OUTPUT_FRAME_BYTES,
        ]
        assert [e.sequence for e in audio] == [0, 1, 2]

    asyncio.run(run())


def test_scenario_8_without_voice_id_case_b_recovers_back_to_local_after_worker_restart() -> None:
    """impl-audit-r3 Finding 1 regression: without VOICE_ID, Case B enters native fallback;
    once the restarted worker becomes READY, recovery at turn_done must dispatch the next
    turn to local GPU TTS instead of bouncing back to native fallback.
    """

    async def run() -> None:
        keep_open = asyncio.Event()
        fallback_entered = asyncio.Event()
        turn3_local_done = asyncio.Event()
        local_client = _FakeLocalClient(configured=True, ready=True)
        attempt = 0

        async def local_synth(model_id: str, text: str, lang: str):
            nonlocal attempt
            attempt += 1
            if attempt == 1:
                yield b"\x71" * GEMINI_OUTPUT_FRAME_BYTES
                local_client.ready = False
                raise LocalTtsTimeoutError("post_chunk_timeout")
            yield b"\x73" * GEMINI_OUTPUT_FRAME_BYTES
            turn3_local_done.set()

        local_client.synth_handler = local_synth

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                # Turn 1: triggers Case B local failure -> native fallback.
                yield _live_msg(
                    text="Turn one local fails mid-stream.",
                    native_pcm=b"\xa1" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.wait_for(fallback_entered.wait(), timeout=2.0)
                # Turn 2: plays natively while restarted worker finishes warmup.
                yield _live_msg(
                    text="Turn two native fallback.",
                    native_pcm=b"\x22" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=False,
                )
                local_client.ready = True
                yield _live_msg(
                    native_pcm=b"\x23" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.sleep(0.02)
                # Turn 3: MUST resume local GPU TTS cleanly!
                yield _live_msg(
                    text="Turn three recovered local.",
                    native_pcm=b"\x99" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            for item in batch:
                if isinstance(item, ProviderHealth) and item.state is ProviderState.DEGRADED:
                    fallback_entered.set()
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key"},  # NO VOICE_ID
            session_factory=factory,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        req = _open_local_request(target_language_code="en")
        await provider.open_session(req, publish)
        await asyncio.wait_for(turn3_local_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        audio = [e for e in published if isinstance(e, ProviderAudioDelta)]
        assert [e.pcm for e in audio] == [
            b"\x71" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x22" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x23" * GEMINI_OUTPUT_FRAME_BYTES,
            b"\x73" * GEMINI_OUTPUT_FRAME_BYTES,
        ]
        assert [e.sequence for e in audio] == [0, 1, 2, 3]
        assert len(local_client.calls) == 2
        assert local_client.calls[1][1] == "Turn three recovered local."

    asyncio.run(run())


def test_scenario_6_queue_overflow_compaction_preserves_turn_boundaries_for_local_tts() -> None:
    """impl-audit-r3 Finding 2 regression: queue overflow compaction must never merge
    segments across distinct turn_ids when local_tts_requested is True.
    """
    provider = GeminiLiveProvider(
        GeminiLiveConfig(voice_clone_max_coalesced_chars=600),
        environ={"GEMINI_API_KEY": "fake-key"},
    )
    fake_session = SimpleNamespace(
        tts_queue=asyncio.Queue(maxsize=2),
        stream_id=uuid4(),
        utterance_id=uuid4(),
        local_tts_requested=True,
        current_turn_id=0,
    )
    provider._enqueue_tts_segment(fake_session, "Turn zero clause A.", turn_id=0)
    provider._enqueue_tts_segment(fake_session, "Turn zero clause B.", turn_id=0)
    provider._enqueue_tts_segment(fake_session, "Turn one clause C.", turn_id=1)

    drained = []
    while not fake_session.tts_queue.empty():
        drained.append(fake_session.tts_queue.get_nowait())
    assert len(drained) == 2
    assert drained[0].turn_id == 0
    assert drained[0].text == "Turn zero clause A. Turn zero clause B."
    assert drained[1].turn_id == 1
    assert drained[1].text == "Turn one clause C."


def test_scenario_6_positive_turn_flush_ms_keeps_short_cloud_turn_separate_from_next_local_turn() -> None:
    """impl-audit-r4 Finding 1 regression: with voice_clone_turn_flush_ms > 0, short trailing
    text at turn_done of a cloud-routed turn must NOT merge into the next turn's local TTS.
    """

    async def run() -> None:
        keep_open = asyncio.Event()
        s1_cloud_done = asyncio.Event()
        s2_local_done = asyncio.Event()
        local_client = _FakeLocalClient(configured=True, ready=False)

        async def local_synth(model_id: str, text: str, lang: str):
            yield b"\x77" * GEMINI_OUTPUT_FRAME_BYTES
            s2_local_done.set()

        local_client.synth_handler = local_synth
        cloud_calls: list[str] = []

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            cloud_calls.append(text)
            if len(cloud_calls) == 1:
                yield b"\x31" * GEMINI_OUTPUT_FRAME_BYTES
                local_client.ready = True
                s1_cloud_done.set()
            else:
                yield b"\x32" * GEMINI_OUTPUT_FRAME_BYTES

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                # Turn 1 long first sentence goes to cloud during warmup.
                yield _live_msg(
                    text="Turn one opening sentence is long enough to flush immediately.",
                    turn_complete=False,
                )
                await asyncio.wait_for(s1_cloud_done.wait(), timeout=2.0)
                # Short tail of Turn 1 finishes while voice_clone_turn_flush_ms=250!
                yield _live_msg(text="Okay.", turn_complete=True, finished=True)
                # Turn 2 arrives IMMEDIATELY (well before 250ms timer)!
                yield _live_msg(
                    text="Turn two starts cleanly on local GPU.",
                    turn_complete=True,
                    finished=True,
                )
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        async def publish(batch, commit):
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=250,
                voice_clone_min_segment_chars=40,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        req = _open_local_request(target_language_code="en")
        await provider.open_session(req, publish)
        await asyncio.wait_for(s2_local_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert cloud_calls == [
            "Turn one opening sentence is long enough to flush immediately.",
            "Okay.",
        ]
        assert local_client.calls == [
            (LOCAL_QWEN3_TTS_1_7B_MODEL, "Turn two starts cleanly on local GPU.", "en")
        ]

    asyncio.run(run())


def test_resolve_local_reference_rejects_symlinked_directory(tmp_path: Path) -> None:
    """impl-audit-r4 Finding 3 regression: resolve_local_reference must reject a symlinked parent dir."""
    from translator_sidecar.local_voice_clone_tts import resolve_local_reference

    external = tmp_path / "external"
    external.mkdir()
    (external / "reference.wav").write_bytes(b"RIFF" + b"\x00" * 64)
    (external / "reference.txt").write_text("hello", encoding="utf-8")

    link_dir = tmp_path / "voice-clone"
    link_dir.symlink_to(external)
    assert resolve_local_reference(link_dir) is None
    assert resolve_local_reference(external) is not None


def test_effective_route_keeps_cloud_clause_threshold_when_worker_becomes_ready_mid_turn() -> None:
    """impl-audit-r6 Finding 2 regression: when a turn is already routed to cloud
    (cloud_routed_turn_id == current_turn_id) and cloud budget is pressured,
    worker readiness mid-turn must NOT drop segmentation down to local 36-char clauses.
    """

    async def run() -> None:
        keep_open = asyncio.Event()
        s1_cloud_done = asyncio.Event()
        s2_cloud_done = asyncio.Event()
        local_client = _FakeLocalClient(configured=True, ready=False)
        cloud_calls: list[str] = []

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            cloud_calls.append(text)
            if len(cloud_calls) == 1:
                yield b"\x31" * GEMINI_OUTPUT_FRAME_BYTES
                local_client.ready = True
                s1_cloud_done.set()
            else:
                yield b"\x32" * GEMINI_OUTPUT_FRAME_BYTES
                s2_cloud_done.set()

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                # Turn 1 seg 1 uses cloud (and pressures rpm_limit=2 -> recent_count=1 >= 1).
                yield _live_msg(
                    text="Opening sentence of turn one uses cloud.",
                    turn_complete=False,
                )
                await asyncio.wait_for(s1_cloud_done.wait(), timeout=2.0)
                # Still Turn 1! Local worker is now ready, BUT Turn 1 stays on pressured cloud,
                # so this 42-char clause before a comma must NOT split at 36 chars.
                yield _live_msg(
                    text="After reviewing all metrics very carefully, ",
                    turn_complete=False,
                )
                yield _live_msg(
                    text="we finish the sentence together.",
                    turn_complete=True,
                    finished=True,
                )
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req, key, res):
            yield _Session()

        async def publish(batch, commit):
            commit()

        scheduler = VoiceCloneTtsScheduler(rpm_limit=2, max_wait_s=5.0)
        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=16,
                voice_clone_rpm_limit=2,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
            tts_scheduler=scheduler,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        req = _open_local_request(target_language_code="en")
        await provider.open_session(req, publish)
        await asyncio.wait_for(s2_cloud_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert local_client.calls == []
        assert cloud_calls == [
            "Opening sentence of turn one uses cloud.",
            "After reviewing all metrics very carefully, we finish the sentence together.",
        ]

    asyncio.run(run())


def test_local_worker_forced_reap_handles_paused_stdout_and_cancelled_graceful_stop(
    tmp_path: Path,
) -> None:
    """impl-audit-r8 Finding 1 & 2 regressions:
    1. A worker flooding stdout beyond StreamReader limit (paused reader) is cleanly reaped
       when synthesize_stream breaks early or is cancelled without deadlocking _synth_lock.
    2. Cancelling stop_worker() during its graceful shutdown wait still forces kill+reap
       in finally before propagating CancelledError so no GPU worker survives.
    """

    async def run() -> None:
        script = tmp_path / "flood_and_stall_worker.py"
        script.write_text(
            """
import json, struct, sys, time
FRAME = struct.Struct("<BII")
def send(kind, req_id, payload):
    sys.stdout.buffer.write(FRAME.pack(kind, req_id, len(payload)) + payload)
    sys.stdout.buffer.flush()
send(1, 0, b'{"model_id":"local-qwen3-tts-1.7b"}')
for raw in sys.stdin:
    cmd = json.loads(raw)
    if cmd.get("op") == "init":
        continue
    if cmd.get("op") == "shutdown":
        # Stall during graceful shutdown so caller cancellation hits proc.wait()!
        time.sleep(10)
        break
    rid = int(cmd["id"])
    # Flood 2 MiB of PCM chunks so StreamReader pauses reading!
    for _ in range(32):
        send(2, rid, b"\\x33" * 65536)
    time.sleep(10)
""".strip(),
            encoding="utf-8",
        )
        vc_dir = tmp_path / "voice-clone"
        vc_dir.mkdir()
        (vc_dir / "reference.wav").write_bytes(b"RIFF" + b"\x00" * 64)

        client = LocalTtsWorkerClient(
            worker_python=Path(sys.executable),
            worker_script=script,
            voice_clone_dir=vc_dir,
            cache_dir=tmp_path / "cache",
            startup_timeout_s=5.0,
            first_chunk_timeout_s=2.0,
            chunk_timeout_s=2.0,
            total_timeout_s=5.0,
        )
        try:
            # Part 1: flood stdout so reader pauses, break out early -> must kill+reap cleanly!
            client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
            pid1 = client._proc.pid  # type: ignore[union-attr]

            gen = client.synthesize_stream(
                model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                text="FLOOD",
                target_language_code="en",
            )
            first = await asyncio.wait_for(gen.__anext__(), timeout=2.0)
            assert len(first) == 65536
            await asyncio.sleep(0.05)  # let child fill pipe & pause StreamReader
            await asyncio.wait_for(gen.aclose(), timeout=2.0)
            assert client._proc is None
            assert not client._synth_lock.locked()
            with pytest.raises(ProcessLookupError):
                os.kill(pid1, 0)

            # Part 2: cancel stop_worker() mid-graceful wait -> finally MUST kill+reap worker!
            client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
            pid2 = client._proc.pid  # type: ignore[union-attr]

            stop_task = asyncio.create_task(client.stop_worker())
            await asyncio.sleep(0.05)  # inside graceful proc.wait()
            stop_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(stop_task, timeout=2.0)
            assert client._proc is None
            assert not client._synth_lock.locked()
            with pytest.raises(ProcessLookupError):
                os.kill(pid2, 0)
        finally:
            await client.close()

    asyncio.run(run())


def test_stop_worker_cancelled_while_waiting_for_synth_lock_still_reaps_worker_and_quarantine(
    tmp_path: Path,
) -> None:
    """impl-audit-r9 Finding regression:
    If stop_worker() is cancelled while waiting to acquire _synth_lock held by an active
    synthesis that later completes cleanly with DONE, stop_worker() MUST still finish
    acquiring the lock, kill & reap the worker, and propagate CancelledError only afterward.
    Also verifies resolve_local_reference rejects quarantined .commit-pending-* / .bak-wav-* dirs.
    """
    from translator_sidecar.local_voice_clone_tts import resolve_local_reference

    async def run() -> None:
        script = tmp_path / "slow_done_worker.py"
        script.write_text(
            """
import json, struct, sys, time
FRAME = struct.Struct("<BII")
def send(kind, req_id, payload):
    sys.stdout.buffer.write(FRAME.pack(kind, req_id, len(payload)) + payload)
    sys.stdout.buffer.flush()
send(1, 0, b'{"model_id":"local-qwen3-tts-1.7b"}')
for raw in sys.stdin:
    cmd = json.loads(raw)
    if cmd.get("op") == "init":
        continue
    if cmd.get("op") == "shutdown":
        break
    rid = int(cmd["id"])
    send(2, rid, b"\\x11" * 960)
    time.sleep(0.25)
    send(3, rid, b"")
""".strip(),
            encoding="utf-8",
        )
        vc_dir = tmp_path / "voice-clone"
        vc_dir.mkdir()
        (vc_dir / "reference.wav").write_bytes(b"RIFF" + b"\x00" * 64)

        # Quarantine markers must hide the reference from sidecar too.
        pending = vc_dir / ".commit-pending-test.part"
        pending.write_bytes(b"")
        assert resolve_local_reference(vc_dir) is None
        pending.unlink()
        assert resolve_local_reference(vc_dir) is not None

        client = LocalTtsWorkerClient(
            worker_python=Path(sys.executable),
            worker_script=script,
            voice_clone_dir=vc_dir,
            cache_dir=tmp_path / "cache",
            startup_timeout_s=5.0,
            first_chunk_timeout_s=2.0,
            chunk_timeout_s=2.0,
            total_timeout_s=5.0,
        )
        try:
            client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
            pid = client._proc.pid  # type: ignore[union-attr]

            # Start an active synthesis that holds _synth_lock until DONE arrives.
            got_first = asyncio.Event()

            async def run_synth() -> list[bytes]:
                out: list[bytes] = []
                async for chunk in client.synthesize_stream(
                    model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                    text="Hello",
                    target_language_code="en",
                ):
                    out.append(chunk)
                    got_first.set()
                return out

            synth_task = asyncio.create_task(run_synth())
            await asyncio.wait_for(got_first.wait(), timeout=2.0)
            assert client._synth_lock.locked()

            # Call stop_worker() while _synth_lock is held; stop_worker() MUST force-kill
            # & reap immediately without waiting for synth_task (even if cancelled mid-reap).
            stop_task = asyncio.create_task(client.stop_worker())
            await asyncio.sleep(0)
            stop_task.cancel()

            with contextlib.suppress(LocalTtsError):
                await asyncio.wait_for(synth_task, timeout=2.0)
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(stop_task, timeout=2.0)

            assert client._proc is None
            assert not client._synth_lock.locked()
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        finally:
            await client.close()

    asyncio.run(run())


def test_cjk_clause_segmentation_splits_without_spaces_and_preserves_numbers() -> None:
    """impl-audit-r10 Finding 2 regression: Japanese `、` and Chinese `，` split clauses without spaces."""
    # Japanese clause with `、` (no space after `、`) >= LOCAL_CLAUSE_MIN_CHARS (36).
    ja_long = "これは非常に重要なシステム設計とリアルタイム翻訳パイプラインの最初の部分であり、次のステップへ進みます"
    seg_ja = TranslationSegmenter(min_chars=16, max_chars=480)
    out_ja = seg_ja.push(ja_long, clause_min_chars=LOCAL_CLAUSE_MIN_CHARS)
    assert out_ja == ["これは非常に重要なシステム設計とリアルタイム翻訳パイプラインの最初の部分であり、"]
    assert seg_ja.flush() == "次のステップへ進みます"

    # Chinese clause with `，` (no space after `，`) >= LOCAL_CLAUSE_MIN_CHARS (36).
    zh_long = "在仔细检查所有实时语音翻译和本地声纹克隆系统的性能指标、显存占用以及端到端延迟之后，我们可以立即开始部署"
    # Note: first `、` is at index 26 (<36), second `，` is at index 40 (>=36) -> splits at `，`.
    seg_zh = TranslationSegmenter(min_chars=16, max_chars=480)
    out_zh = seg_zh.push(zh_long, clause_min_chars=LOCAL_CLAUSE_MIN_CHARS)
    assert out_zh == ["在仔细检查所有实时语音翻译和本地声纹克隆系统的性能指标、显存占用以及端到端延迟之后，"]
    assert seg_zh.flush() == "我们可以立即开始部署"

    # Fullwidth/ASCII numeric separators MUST NOT split mid-number.
    seg_num = TranslationSegmenter(min_chars=16, max_chars=480)
    num_text = "预计今天共有超过１，０００名参会者在１２：３０准时入场参加活动"
    assert seg_num.push(num_text, clause_min_chars=10) == []
    assert seg_num.flush() == num_text


def test_failed_startup_and_idle_worker_exit_trigger_bounded_local_restart_and_recover() -> None:
    """impl-audit-r10 Finding 1 regression:
    1. Failed initial startup (ready=False, starting=False) in native fallback (no VOICE_ID)
       triggers bounded restart at turn boundary and recovers cleanly on the next turn.
    2. Idle worker exit between segments (with VOICE_ID) routes the current turn to cloud,
       triggers bounded restart in the background, and resumes local Qwen on the next turn.
    """

    async def run() -> None:
        # Part A: Failed startup without VOICE_ID -> native fallback schedules restart #1 -> recovers!
        keep_open_a = asyncio.Event()
        turn3_local_done = asyncio.Event()
        local_a = _FakeLocalClient(configured=True, ready=False, starting=False)

        orig_ensure_a = local_a.ensure_started

        def ensure_a(model_id: str) -> None:
            orig_ensure_a(model_id)
            if len(local_a.started_models) == 1:
                # Initial startup fails immediately.
                local_a.ready = False
                local_a.starting = False
            else:
                # Restart #1 succeeds!
                local_a.ready = True
                local_a.starting = False

        local_a.ensure_started = ensure_a  # type: ignore[method-assign]

        async def synth_a(model_id: str, text: str, lang: str):
            yield b"\x91" * GEMINI_OUTPUT_FRAME_BYTES
            turn3_local_done.set()

        local_a.synth_handler = synth_a

        class _SessionA:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                # Turn 1: native fallback plays Turn 1; turn_done schedules restart #1 (becomes ready).
                yield _live_msg(
                    text="Turn one native.",
                    native_pcm=b"\x11" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.sleep(0.02)
                # Turn 2: turn_done sees local_a.is_ready()==True and exits native fallback -> READY!
                yield _live_msg(
                    text="Turn two native recovery boundary.",
                    native_pcm=b"\x22" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.sleep(0.02)
                # Turn 3: synthesized locally by recovered Qwen3-TTS worker!
                yield _live_msg(
                    text="Turn three recovered local.",
                    native_pcm=b"\x33" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await keep_open_a.wait()

        @contextlib.asynccontextmanager
        async def factory_a(req, key, res):
            yield _SessionA()

        pub_a: list[object] = []

        async def publish_a(batch, commit):
            pub_a.extend(batch)
            commit()

        prov_a = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key"},
            session_factory=factory_a,
            local_tts_client=local_a,  # type: ignore[arg-type]
        )
        req_a = _open_local_request(target_language_code="en")
        await prov_a.open_session(req_a, publish_a)
        await asyncio.wait_for(turn3_local_done.wait(), timeout=2.0)
        keep_open_a.set()
        await prov_a.close_session(
            CloseProviderSession(session_id=req_a.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await prov_a.wait_publications(req_a.session_id)
        assert len(local_a.started_models) == 2  # initial + 1 bounded restart
        assert [c[1] for c in local_a.calls] == ["Turn three recovered local."]

        # Part B: Idle worker exit between Turn 1 and Turn 2 (with VOICE_ID) -> cloud Turn 2 + restart -> local Turn 3!
        keep_open_b = asyncio.Event()
        turn1_done = asyncio.Event()
        turn2_cloud_done = asyncio.Event()
        turn3_done = asyncio.Event()
        local_b = _FakeLocalClient(configured=True, ready=True, starting=False)
        orig_ensure_b = local_b.ensure_started

        def ensure_b(model_id: str) -> None:
            orig_ensure_b(model_id)
            if len(local_b.started_models) >= 2:
                # Bounded restart succeeds cleanly.
                local_b.ready = True
                local_b.starting = False

        local_b.ensure_started = ensure_b  # type: ignore[method-assign]

        async def synth_b(model_id: str, text: str, lang: str):
            yield b"\xa1" * GEMINI_OUTPUT_FRAME_BYTES
            if "Turn one" in text:
                turn1_done.set()
            elif "Turn three" in text:
                turn3_done.set()

        local_b.synth_handler = synth_b
        cloud_b_calls: list[str] = []

        async def cloud_b(text: str, model_id: str, voice_id: str, api_key: str):
            cloud_b_calls.append(text)
            yield b"\xb1" * GEMINI_OUTPUT_FRAME_BYTES
            turn2_cloud_done.set()

        class _SessionB:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(text="Turn one local.", turn_complete=True, finished=True)
                await asyncio.wait_for(turn1_done.wait(), timeout=2.0)
                # Worker dies while idle between segments!
                local_b.ready = False
                local_b.starting = False
                yield _live_msg(text="Turn two after idle exit.", turn_complete=True, finished=True)
                await asyncio.wait_for(turn2_cloud_done.wait(), timeout=2.0)
                yield _live_msg(text="Turn three local recovered.", turn_complete=True, finished=True)
                await keep_open_b.wait()

        @contextlib.asynccontextmanager
        async def factory_b(req, key, res):
            yield _SessionB()

        pub_b: list[object] = []

        async def publish_b(batch, commit):
            pub_b.extend(batch)
            commit()

        prov_b = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory_b,
            tts_stream_factory=cloud_b,
            local_tts_client=local_b,  # type: ignore[arg-type]
        )
        req_b = _open_local_request(target_language_code="en")
        await prov_b.open_session(req_b, publish_b)
        await asyncio.wait_for(turn3_done.wait(), timeout=2.0)
        keep_open_b.set()
        await prov_b.close_session(
            CloseProviderSession(session_id=req_b.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await prov_b.wait_publications(req_b.session_id)
        assert cloud_b_calls == ["Turn two after idle exit."]
        assert [c[1] for c in local_b.calls] == [
            "Turn one local.",
            "Turn three local recovered.",
        ]
        assert len(local_b.started_models) == 2

    asyncio.run(run())


def test_cloud_prefetch_consumer_wakes_on_fallback_and_resumes_after_recovery() -> None:
    """impl-audit-r11 Finding regression:
    If native fallback activates while an active cloud prefetch consumer is blocked on
    chunks.get() (and the producer exits early or blocks on network), the consumer MUST
    wake/cancel cleanly so the TTS worker loop resumes synthesizing queued speech once
    fallback clears at the recovery boundary.
    """

    async def run() -> None:
        keep_open = asyncio.Event()
        seg1_first_chunk = asyncio.Event()
        seg2_prefetch_started = asyncio.Event()
        seg2_allow_chunk2 = asyncio.Event()
        seg3_synthesized = asyncio.Event()
        cloud_calls: list[str] = []

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            cloud_calls.append(text)
            if "Segment one" in text:
                yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
                seg1_first_chunk.set()
                await asyncio.wait_for(seg2_prefetch_started.wait(), timeout=2.0)
                yield b"\x12" * GEMINI_OUTPUT_FRAME_BYTES
            elif "Segment two" in text:
                seg2_prefetch_started.set()
                yield b"\x21" * GEMINI_OUTPUT_FRAME_BYTES
                # Wait until fallback is activated while consumer is blocked on chunks.get()!
                await asyncio.wait_for(seg2_allow_chunk2.wait(), timeout=2.0)
                yield b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
            else:
                yield b"\x31" * GEMINI_OUTPUT_FRAME_BYTES
                seg3_synthesized.set()

        provider_ref: list[GeminiLiveProvider] = []
        req = _open_local_request(
            target_language_code="en",
            voice_clone_tts_model="gemini-3.8-flash-lite-tts",
        )
        seg2_chunk1_published = asyncio.Event()

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(text="Segment one cloud.", turn_complete=True, finished=True)
                await asyncio.wait_for(seg1_first_chunk.wait(), timeout=2.0)
                yield _live_msg(text="Segment two prefetched.", turn_complete=True, finished=True)
                await asyncio.wait_for(seg2_chunk1_published.wait(), timeout=2.0)
                # Activate fallback while consumer is blocked awaiting chunk 2 of prefetched seg 2!
                prov = provider_ref[0]
                session = prov._sessions[req.session_id]
                assert session.tts_queue is not None
                await prov._activate_tts_fallback(
                    session,
                    session.tts_queue,
                    safe_code=SafeErrorCode.RATE_LIMITED,
                )
                seg2_allow_chunk2.set()
                await asyncio.sleep(0.03)
                # Turn boundary clears native fallback -> READY!
                yield _live_msg(
                    text="Native fallback boundary turn.",
                    native_pcm=b"\x44" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.sleep(0.03)
                # Next queued speech after recovery MUST synthesize without deadlocking!
                yield _live_msg(text="Segment three after recovery.", turn_complete=True, finished=True)
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req_arg, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            for item in batch:
                if isinstance(item, ProviderAudioDelta) and item.pcm == b"\x21" * GEMINI_OUTPUT_FRAME_BYTES:
                    seg2_chunk1_published.set()
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                voice_clone_rpm_limit=100,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
        )
        provider_ref.append(provider)
        await provider.open_session(req, publish)
        await asyncio.wait_for(seg3_synthesized.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert cloud_calls == [
            "Segment one cloud.",
            "Segment two prefetched.",
            "Segment three after recovery.",
        ]
        audio = [e for e in published if isinstance(e, ProviderAudioDelta)]
        assert b"\x31" * GEMINI_OUTPUT_FRAME_BYTES in [e.pcm for e in audio]
        assert b"\x22" * GEMINI_OUTPUT_FRAME_BYTES not in [e.pcm for e in audio]

    asyncio.run(run())


def test_fallback_epoch_invalidates_buffered_successor_prefetch_even_when_cleared_immediately() -> None:
    """impl-audit-r12 Finding regression:
    Segment 1 is blocked after emitting chunk 1 while Segment 2 (its prefetched successor) has
    ALREADY buffered audio in prefetch_slot[0]. Native fallback activates AND immediately clears
    at a turn boundary BEFORE Segment 1 finishes cancellation. Segment 2's pre-fallback buffered
    audio MUST be discarded and NEVER published after recovery, while post-recovery Segment 3 plays.
    """

    async def run() -> None:
        keep_open = asyncio.Event()
        seg1_first_chunk = asyncio.Event()
        seg2_buffered = asyncio.Event()
        seg3_synthesized = asyncio.Event()
        cloud_calls: list[str] = []

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            cloud_calls.append(text)
            if "Segment one" in text:
                yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
                seg1_first_chunk.set()
                # Wait until fallback is activated & cleared while we are blocked awaiting chunk 2.
                await keep_open.wait()
                yield b"\x12" * GEMINI_OUTPUT_FRAME_BYTES
            elif "Segment two" in text:
                yield b"\x21" * GEMINI_OUTPUT_FRAME_BYTES
                seg2_buffered.set()
            else:
                yield b"\x31" * GEMINI_OUTPUT_FRAME_BYTES
                seg3_synthesized.set()

        provider_ref: list[GeminiLiveProvider] = []
        req = _open_local_request(
            target_language_code="en",
            voice_clone_tts_model="gemini-3.8-flash-lite-tts",
        )

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(text="Segment one cloud.", turn_complete=True, finished=True)
                await asyncio.wait_for(seg1_first_chunk.wait(), timeout=2.0)
                yield _live_msg(text="Segment two prefetched.", turn_complete=True, finished=True)
                # Wait until Segment 2's audio is ALREADY buffered inside prefetch_slot[0]!
                await asyncio.wait_for(seg2_buffered.wait(), timeout=2.0)
                await asyncio.sleep(0.02)

                # Activate fallback AND immediately clear it at a turn boundary BEFORE Segment 1
                # has completed cleanup!
                prov = provider_ref[0]
                session = prov._sessions[req.session_id]
                assert session.tts_queue is not None
                await prov._activate_tts_fallback(
                    session,
                    session.tts_queue,
                    safe_code=SafeErrorCode.RATE_LIMITED,
                )
                # Clear fallback synchronously at turn boundary right after activation.
                yield _live_msg(
                    text="Recovery boundary turn.",
                    native_pcm=b"\x44" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.sleep(0.03)
                # Post-recovery speech MUST synthesize cleanly without Segment 2 leaking!
                yield _live_msg(text="Segment three post recovery.", turn_complete=True, finished=True)
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req_arg, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                voice_clone_rpm_limit=100,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
        )
        provider_ref.append(provider)
        await provider.open_session(req, publish)
        await asyncio.wait_for(seg3_synthesized.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        audio_pcms = [e.pcm for e in published if isinstance(e, ProviderAudioDelta)]
        assert b"\x11" * GEMINI_OUTPUT_FRAME_BYTES in audio_pcms
        assert b"\x31" * GEMINI_OUTPUT_FRAME_BYTES in audio_pcms
        # Pre-fallback buffered Segment 2 MUST NEVER leak after fallback clears!
        assert b"\x21" * GEMINI_OUTPUT_FRAME_BYTES not in audio_pcms
        assert b"\x12" * GEMINI_OUTPUT_FRAME_BYTES not in audio_pcms

    asyncio.run(run())


def test_stale_waiters_preserve_new_epoch_segment_already_dequeued_from_tts_queue() -> None:
    """impl-audit-r13 Finding regression:
    Verify BOTH `_wait_tts_budget()` and `_synthesize_tts_segment()` (`_await_next_chunk`)
    preserve a fresh post-recovery segment at the front of `pending_segments` when their
    `tts_queue.get()` waiter has already dequeued that new-epoch segment while unwinding
    a stale pre-fallback segment.
    """
    from collections import deque
    from translator_sidecar.gemini_runtime import _GeminiSession, _TtsSegment
    from translator_sidecar.gemini_provider import GeminiEventMapper

    async def run() -> None:
        provider = GeminiLiveProvider(
            GeminiLiveConfig(voice_clone_rpm_limit=100, voice_clone_max_coalesced_chars=600),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
        )
        req = _open_local_request(
            target_language_code="en",
            voice_clone_tts_model="gemini-3.8-flash-lite-tts",
        )
        tts_queue: asyncio.Queue[_TtsSegment] = asyncio.Queue(maxsize=8)
        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        session = _GeminiSession(
            request=req,
            publish=publish,
            api_key="fake-key",
            model_id="gemini-live",
            stream_id=uuid4(),
            utterance_id=uuid4(),
            debug_text_enabled=False,
            voice_clone_enabled=True,
            voice_clone_tts_model="gemini-3.8-flash-lite-tts",
            cloud_tts_model="gemini-3.8-flash-lite-tts",
            voice_id="voice_123",
            tts_queue=tts_queue,
        )
        mapper = GeminiEventMapper(req, next_event_sequence=lambda: 1)
        session.mapper = mapper

        # Part 1: `_wait_tts_budget()` unwinding stale epoch-0 segment after `tts_queue.get()`
        # already received a fresh epoch-1 segment in the same tick as fallback activation+clear!
        pending1: deque[_TtsSegment] = deque()
        stale_seg = _TtsSegment(
            text="Stale epoch zero.",
            stream_id=session.stream_id,
            utterance_id=session.utterance_id,
            turn_id=0,
            fallback_epoch=0,
        )
        wait_task = asyncio.create_task(
            provider._wait_tts_budget(session, tts_queue, stale_seg, pending1, 2.0)
        )
        await asyncio.sleep(0.01)
        # Transition fallback epoch 0 -> 1, clear fallback immediately, and enqueue fresh epoch-1 segment
        # directly into the waiting `queue_task`!
        session.tts_fallback_epoch = 1
        fresh_seg1 = _TtsSegment(
            text="Fresh epoch one from budget waiter.",
            stream_id=session.stream_id,
            utterance_id=session.utterance_id,
            turn_id=1,
            fallback_epoch=1,
        )
        tts_queue.put_nowait(fresh_seg1)
        await asyncio.wait_for(wait_task, timeout=2.0)
        assert list(pending1) == [fresh_seg1]

        # Part 2: `_synthesize_tts_segment()` (`_await_next_chunk` with watch_queue=True)
        # unwinding stale epoch-1 segment after `tts_queue.get()` already received fresh epoch-2 segment!
        chunk1_emitted = asyncio.Event()
        block_chunk2 = asyncio.Event()

        async def slow_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
            chunk1_emitted.set()
            await block_chunk2.wait()
            yield b"\x12" * GEMINI_OUTPUT_FRAME_BYTES

        pending2: deque[_TtsSegment] = deque()
        prefetch_slot = [None]
        synth_task = asyncio.create_task(
            provider._synthesize_tts_segment(
                session,
                slow_cloud,
                mapper,
                fresh_seg1,
                "gemini-3.8-flash-lite-tts",
                tts_queue=tts_queue,
                pending_segments=pending2,
                prefetch_slot=prefetch_slot,  # type: ignore[arg-type]
            )
        )
        await asyncio.wait_for(chunk1_emitted.wait(), timeout=2.0)
        await asyncio.sleep(0.01)  # ensure `_await_next_chunk` is actively watching `tts_queue.get()`
        # Advance epoch 1 -> 2, clear fallback immediately, and deliver epoch-2 segment to `queue_task`!
        session.tts_fallback_epoch = 2
        fresh_seg2 = _TtsSegment(
            text="Fresh epoch two from chunk waiter.",
            stream_id=session.stream_id,
            utterance_id=session.utterance_id,
            turn_id=2,
            fallback_epoch=2,
        )
        tts_queue.put_nowait(fresh_seg2)
        await asyncio.wait_for(synth_task, timeout=2.0)
        assert list(pending2) == [fresh_seg2]
        assert prefetch_slot[0] is None

    asyncio.run(run())


def test_stale_partial_429_handler_does_not_reenter_fallback_or_drain_new_epoch_speech() -> None:
    """impl-audit-r14 Finding regression:
    A partial cloud stream returns 429 exhausting cloud routes and awaits cancellation of its
    successor prefetch. During that await, the receiver activates fallback, recovers on a turn
    boundary when local Qwen becomes ready (advancing epoch 0 -> 1), and enqueues fresh speech.
    When the old epoch-0 429 handler resumes, `_activate_tts_fallback(..., expected_epoch=0)`
    MUST ignore the stale activation so fresh epoch-1 speech is NOT drained and plays locally!
    """

    async def run() -> None:
        keep_open = asyncio.Event()
        seg1_chunk1 = asyncio.Event()
        seg2_started = asyncio.Event()
        seg2_cancel_entered = asyncio.Event()
        receiver_recovered_and_queued = asyncio.Event()
        fresh_local_played = asyncio.Event()

        local_client = _FakeLocalClient(configured=True, ready=False, starting=True)

        async def local_synth(model_id: str, text: str, lang: str):
            yield b"\x99" * GEMINI_OUTPUT_FRAME_BYTES
            if "Fresh local after recovery" in text:
                fresh_local_played.set()

        local_client.synth_handler = local_synth

        scheduler = VoiceCloneTtsScheduler(rpm_limit=100, max_wait_s=0.0)
        # Pre-cool companion model so a single 429 on primary exhausts all cloud routes.
        scheduler.record_rate_limit("gemini-3.8-flash-tts", cooldown_s=300.0)

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            if "Segment one" in text:
                yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
                seg1_chunk1.set()
                await asyncio.wait_for(seg2_started.wait(), timeout=2.0)
                raise RuntimeError("429 RESOURCE_EXHAUSTED retry in 60s")
            # Prefetched successor traps cancellation briefly while receiver enters+clears fallback!
            seg2_started.set()
            try:
                await keep_open.wait()
                yield b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
            except asyncio.CancelledError:
                seg2_cancel_entered.set()
                await asyncio.wait_for(receiver_recovered_and_queued.wait(), timeout=2.0)
                raise

        provider_ref: list[GeminiLiveProvider] = []
        req = _open_local_request(target_language_code="en")

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(text="Segment one cloud partial 429.", turn_complete=True, finished=True)
                await asyncio.wait_for(seg1_chunk1.wait(), timeout=2.0)
                yield _live_msg(text="Segment two prefetched successor.", turn_complete=True, finished=True)
                # Wait until the 429 handler is mid-await cancelling Segment 2's prefetch!
                await asyncio.wait_for(seg2_cancel_entered.wait(), timeout=2.0)
                prov = provider_ref[0]
                session = prov._sessions[req.session_id]
                assert session.tts_queue is not None
                # Receiver enters fallback (epoch 0 -> 1), local worker becomes ready, turn boundary recovers!
                await prov._activate_tts_fallback(
                    session,
                    session.tts_queue,
                    safe_code=SafeErrorCode.RATE_LIMITED,
                )
                local_client.ready = True
                local_client.starting = False
                yield _live_msg(
                    text="Turn recovering to local.",
                    native_pcm=b"\x44" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.sleep(0.02)
                # Enqueue fresh epoch-1 speech BEFORE releasing the old epoch-0 prefetch cancellation!
                yield _live_msg(
                    text="Fresh local after recovery.",
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.sleep(0.02)
                receiver_recovered_and_queued.set()
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req_arg, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                voice_clone_rpm_limit=100,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
            tts_scheduler=scheduler,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        provider_ref.append(provider)
        await provider.open_session(req, publish)
        await asyncio.wait_for(fresh_local_played.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert [c[1] for c in local_client.calls] == ["Fresh local after recovery."]
        audio_pcms = [e.pcm for e in published if isinstance(e, ProviderAudioDelta)]
        assert b"\x99" * GEMINI_OUTPUT_FRAME_BYTES in audio_pcms

    asyncio.run(run())


def test_stale_partial_non_429_cloud_error_after_recovery_does_not_kill_tts_worker() -> None:
    """impl-audit-r15 Finding regression:
    A partial cloud stream fails with a non-429 error and awaits successor prefetch cancellation.
    During that await, the receiver enters fallback, recovers to local Qwen (advancing epoch
    0 -> 1), and enqueues fresh speech. When cancellation completes, the stale epoch-0 error
    MUST NOT raise out of `_tts_worker`, allowing fresh epoch-1 speech to synthesize locally.
    """

    async def run() -> None:
        keep_open = asyncio.Event()
        seg1_chunk1 = asyncio.Event()
        seg2_started = asyncio.Event()
        seg2_cancel_entered = asyncio.Event()
        receiver_recovered_and_queued = asyncio.Event()
        fresh_local_played = asyncio.Event()

        local_client = _FakeLocalClient(configured=True, ready=False, starting=True)

        async def local_synth(model_id: str, text: str, lang: str):
            yield b"\x88" * GEMINI_OUTPUT_FRAME_BYTES
            if "Fresh speech after non-429" in text:
                fresh_local_played.set()

        local_client.synth_handler = local_synth

        async def fake_cloud(text: str, model_id: str, voice_id: str, api_key: str):
            if "Segment one" in text:
                yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
                seg1_chunk1.set()
                await asyncio.wait_for(seg2_started.wait(), timeout=2.0)
                raise RuntimeError("500 INTERNAL cloud stream reset")
            seg2_started.set()
            try:
                await keep_open.wait()
                yield b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
            except asyncio.CancelledError:
                seg2_cancel_entered.set()
                await asyncio.wait_for(receiver_recovered_and_queued.wait(), timeout=2.0)
                raise

        provider_ref: list[GeminiLiveProvider] = []
        req = _open_local_request(target_language_code="en")

        class _Session:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(text="Segment one partial non-429.", turn_complete=True, finished=True)
                await asyncio.wait_for(seg1_chunk1.wait(), timeout=2.0)
                yield _live_msg(text="Segment two prefetched.", turn_complete=True, finished=True)
                await asyncio.wait_for(seg2_cancel_entered.wait(), timeout=2.0)
                prov = provider_ref[0]
                session = prov._sessions[req.session_id]
                assert session.tts_queue is not None
                await prov._activate_tts_fallback(
                    session,
                    session.tts_queue,
                    safe_code=SafeErrorCode.RATE_LIMITED,
                )
                local_client.ready = True
                local_client.starting = False
                yield _live_msg(
                    text="Recovery boundary turn.",
                    native_pcm=b"\x44" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.sleep(0.02)
                yield _live_msg(
                    text="Fresh speech after non-429.",
                    turn_complete=True,
                    finished=True,
                )
                await asyncio.sleep(0.02)
                receiver_recovered_and_queued.set()
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def factory(req_arg, key, res):
            yield _Session()

        published: list[object] = []

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                voice_clone_rpm_limit=100,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory,
            tts_stream_factory=fake_cloud,
            local_tts_client=local_client,  # type: ignore[arg-type]
        )
        provider_ref.append(provider)
        await provider.open_session(req, publish)
        await asyncio.wait_for(fresh_local_played.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert [c[1] for c in local_client.calls] == ["Fresh speech after non-429."]
        audio_pcms = [e.pcm for e in published if isinstance(e, ProviderAudioDelta)]
        assert b"\x88" * GEMINI_OUTPUT_FRAME_BYTES in audio_pcms

    asyncio.run(run())


def test_r17b_paused_iterator_reap_subframe_case_b_and_a3_startup_route(
    tmp_path: Path,
) -> None:
    """impl-audit-r17b Findings 1, 2, 3 regressions:
    1. When an active synthesize_stream iterator pauses at a PCM yield (holding _synth_lock
       indefinitely), BOTH a cancelled waiting synthesize_stream AND a cancelled stop_worker()
       immediately kill & reap the GPU worker without hanging.
    2. A sub-frame first local PCM chunk (<960 bytes) followed by a stall selects Case B
       (pads & publishes buffered tail, NEVER replays failed segment on cloud, hands off S+1).
    3. A3 unsupported language with VOICE_ID starts on cloud TTS (READY, initial_fallback=False)
       even when primary cloud model had prior cooldown, preserving S10 cloud rate-limit handling.
    """

    async def run() -> None:
        # --- Part 1: paused iterator holding _synth_lock -> cancelled waiter & cancelled stop reap ---
        script = tmp_path / "pause_worker.py"
        _write_fake_worker_script(script)
        vc_dir = tmp_path / "voice-clone"
        vc_dir.mkdir()
        (vc_dir / "reference.wav").write_bytes(b"RIFF" + b"\x00" * 64)

        for mode in ("stop_worker", "stop_worker_cancelled", "lock_wait_cancel"):
            client = LocalTtsWorkerClient(
                worker_python=Path(sys.executable),
                worker_script=script,
                voice_clone_dir=vc_dir,
                cache_dir=tmp_path / "cache",
                startup_timeout_s=5.0,
            )
            paused_gen = None
            try:
                client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
                for _ in range(100):
                    if client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                        break
                    await asyncio.sleep(0.02)
                assert client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
                pid = client._proc.pid  # type: ignore[union-attr]

                # Pause consumer right at the first yielded chunk (holds _synth_lock indefinitely!).
                paused_gen = client.synthesize_stream(
                    model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                    text="STALL_AFTER_FIRST",
                    target_language_code="en",
                )
                first_chunk = await asyncio.wait_for(paused_gen.__anext__(), timeout=2.0)
                assert len(first_chunk) == 960
                assert client._synth_lock.locked()

                if mode == "stop_worker":
                    await asyncio.wait_for(client.stop_worker(), timeout=2.0)
                    assert client._proc is None
                    with pytest.raises(ProcessLookupError):
                        os.kill(pid, 0)
                elif mode == "stop_worker_cancelled":
                    stop_task = asyncio.create_task(client.stop_worker())
                    await asyncio.sleep(0)  # enter stop_worker()
                    stop_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.wait_for(stop_task, timeout=2.0)
                    assert client._proc is None
                    with pytest.raises(ProcessLookupError):
                        os.kill(pid, 0)
                else:
                    async def _second_consumer() -> None:
                        async for _ in client.synthesize_stream(
                            model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                            text="Second",
                            target_language_code="en",
                        ):
                            pass

                    waiter = asyncio.create_task(_second_consumer())
                    await asyncio.sleep(0.02)
                    waiter.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(waiter, timeout=2.0)
                    # Cancelling a queued waiter MUST NOT SIGKILL the active owner's worker!
                    assert client._proc is not None and client._proc.pid == pid
                    os.kill(pid, 0)
                    # Closing the active generator releases _synth_lock and reaps cleanly.
                    await paused_gen.aclose()
                    paused_gen = None
                    assert client._proc is None
                    with pytest.raises(ProcessLookupError):
                        os.kill(pid, 0)
            finally:
                if paused_gen is not None:
                    with contextlib.suppress(Exception):
                        await paused_gen.aclose()
                await client.close()

        # --- Part 2: sub-frame first local PCM chunk (<960 B) + stall -> Case B (pad, NO replay) ---
        keep_open2 = asyncio.Event()
        seg2_cloud_done = asyncio.Event()
        local2 = _FakeLocalClient(configured=True, ready=True)

        async def subframe_stall(model_id: str, text: str, lang: str):
            # Half a 20ms frame (480 bytes < 960 bytes) — buffered in mapper before stall!
            yield b"\x77" * (GEMINI_OUTPUT_FRAME_BYTES // 2)
            local2.ready = False
            raise LocalTtsTimeoutError("post_chunk_timeout")

        local2.synth_handler = subframe_stall
        cloud2_calls: list[str] = []

        async def cloud2(text: str, model_id: str, voice_id: str, api_key: str):
            cloud2_calls.append(text)
            yield b"\x66" * GEMINI_OUTPUT_FRAME_BYTES
            seg2_cloud_done.set()

        class _Session2:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(text="Subframe segment one.", turn_complete=True, finished=True)
                await asyncio.sleep(0.05)
                yield _live_msg(text="Successor segment two.", turn_complete=True, finished=True)
                await keep_open2.wait()

        @contextlib.asynccontextmanager
        async def factory2(req, key, res):
            yield _Session2()

        pub2: list[object] = []

        async def publish2(batch, commit):
            pub2.extend(batch)
            commit()

        prov2 = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory2,
            tts_stream_factory=cloud2,
            local_tts_client=local2,  # type: ignore[arg-type]
        )
        req2 = _open_local_request(target_language_code="en")
        await prov2.open_session(req2, publish2)
        await asyncio.wait_for(seg2_cloud_done.wait(), timeout=2.0)
        keep_open2.set()
        await prov2.close_session(
            CloseProviderSession(session_id=req2.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await prov2.wait_publications(req2.session_id)

        # Segment 1 MUST NOT be replayed on cloud; its padded sub-frame tail precedes Segment 2!
        assert cloud2_calls == ["Successor segment two."]
        audio2 = [e for e in pub2 if isinstance(e, ProviderAudioDelta)]
        assert len(audio2) == 2
        assert audio2[0].pcm == (b"\x77" * (GEMINI_OUTPUT_FRAME_BYTES // 2)) + (
            b"\x00" * (GEMINI_OUTPUT_FRAME_BYTES // 2)
        )
        assert audio2[1].pcm == b"\x66" * GEMINI_OUTPUT_FRAME_BYTES

        # --- Part 3: A3 unsupported language + VOICE_ID carries cloud dispatch even with pre-existing cooldown ---
        keep_open3 = asyncio.Event()
        turn1_cloud_dispatched = asyncio.Event()
        sched3 = VoiceCloneTtsScheduler(rpm_limit=100, max_wait_s=0.0)
        sched3.record_rate_limit("gemini-3.8-flash-lite-tts", cooldown_s=300.0)
        sched3.record_rate_limit("gemini-3.8-flash-tts", cooldown_s=300.0)
        local3 = _FakeLocalClient(configured=True, ready=True)
        cloud3_models: list[str] = []

        async def cloud3(text: str, model_id: str, voice_id: str, api_key: str):
            cloud3_models.append(model_id)
            yield b"\x55" * GEMINI_OUTPUT_FRAME_BYTES
            turn1_cloud_dispatched.set()

        class _Session3:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield _live_msg(
                    text="Dzien dobry po polsku.",
                    native_pcm=b"\x44" * GEMINI_OUTPUT_FRAME_BYTES,
                    turn_complete=True,
                    finished=True,
                )
                await keep_open3.wait()

        @contextlib.asynccontextmanager
        async def factory3(req, key, res):
            yield _Session3()

        pub3: list[object] = []

        async def publish3(batch, commit):
            pub3.extend(batch)
            commit()

        prov3 = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=1,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            session_factory=factory3,
            tts_stream_factory=cloud3,
            tts_scheduler=sched3,
            local_tts_client=local3,  # type: ignore[arg-type]
        )
        req3 = _open_local_request(target_language_code="pl")
        _, health3 = await prov3.open_session(req3, publish3)
        assert health3.state is ProviderState.READY
        assert local3.stopped_count == 1
        await asyncio.wait_for(turn1_cloud_dispatched.wait(), timeout=2.0)
        keep_open3.set()
        await prov3.close_session(
            CloseProviderSession(session_id=req3.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await prov3.wait_publications(req3.session_id)
        assert cloud3_models == ["gemini-3.8-flash-lite-tts"]
        assert [e.pcm for e in pub3 if isinstance(e, ProviderAudioDelta)] == [
            b"\x55" * GEMINI_OUTPUT_FRAME_BYTES
        ]

        # --- Part 4: total_timeout_s watchdog reaps GPU worker & releases _synth_lock even if iterator stays suspended at yield ---
        watchdog_client = LocalTtsWorkerClient(
            worker_python=Path(sys.executable),
            worker_script=script,
            voice_clone_dir=vc_dir,
            cache_dir=tmp_path / "cache",
            startup_timeout_s=5.0,
            first_chunk_timeout_s=2.0,
            chunk_timeout_s=2.0,
            total_timeout_s=0.15,
        )
        stalled_gen = None
        try:
            watchdog_client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if watchdog_client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert watchdog_client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
            wd_pid = watchdog_client._proc.pid  # type: ignore[union-attr]

            stalled_gen = watchdog_client.synthesize_stream(
                model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                text="STALL_AFTER_FIRST",
                target_language_code="en",
            )
            chunk = await asyncio.wait_for(stalled_gen.__anext__(), timeout=2.0)
            assert len(chunk) == 960
            assert watchdog_client._synth_lock.locked()

            # Do NOT advance stalled_gen — wait past total_timeout_s (0.15s)!
            for _ in range(50):
                if watchdog_client._proc is None and not watchdog_client._synth_lock.locked():
                    break
                await asyncio.sleep(0.02)
            assert watchdog_client._proc is None
            assert not watchdog_client._synth_lock.locked()
            with pytest.raises(ProcessLookupError):
                os.kill(wd_pid, 0)

            # Subsequent restart & synthesis MUST succeed even before stalled_gen is closed!
            watchdog_client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if watchdog_client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert watchdog_client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
            new_pid = watchdog_client._proc.pid  # type: ignore[union-attr]
            assert new_pid != wd_pid

            # Closing the old stalled generator MUST NOT kill the new replacement worker!
            await stalled_gen.aclose()
            stalled_gen = None
            assert watchdog_client._proc is not None and watchdog_client._proc.pid == new_pid

            # DONE with zero PCM chunks for non-empty text MUST raise empty_audio and recycle worker
            # so Case A cloud retry / native fallback is never silently bypassed.
            with pytest.raises(LocalTtsError) as empty_exc:
                async for _ in watchdog_client.synthesize_stream(
                    model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                    text="EMPTY_DONE",
                    target_language_code="en",
                ):
                    pass
            assert empty_exc.value.code == "empty_audio"
            assert watchdog_client._proc is None
            with pytest.raises(ProcessLookupError):
                os.kill(new_pid, 0)
        finally:
            if stalled_gen is not None:
                with contextlib.suppress(Exception):
                    await stalled_gen.aclose()
            await watchdog_client.close()

    asyncio.run(run())


def test_first_chunk_deadline_is_shared_across_stdin_drain_and_empty_frames(
    tmp_path: Path,
) -> None:
    """Single first_chunk_timeout_s budget covers stdin backpressure + empty PCM frames."""
    vc_dir = tmp_path / "voice-clone"
    vc_dir.mkdir()
    (vc_dir / "reference.wav").write_bytes(b"RIFF" + b"\x00" * 44)
    script = tmp_path / "empty_then_stall_worker.py"
    script.write_text(
        """
import json, struct, sys, time
HDR = struct.Struct("<BII")
def wf(k, i, p):
    sys.stdout.buffer.write(HDR.pack(k, i, len(p)) + p)
    sys.stdout.buffer.flush()
for line in sys.stdin:
    cmd = json.loads(line)
    if cmd.get("op") == "init":
        wf(1, 0, b'{"model_id":"local-qwen3-tts-1.7b"}')
    elif cmd.get("op") == "synthesize":
        rid = int(cmd["id"])
        # Emit empty PCM chunks every 0.04s — must NOT extend first_chunk_timeout_s!
        for _ in range(20):
            wf(2, rid, b"")
            time.sleep(0.04)
        time.sleep(10.0)
    elif cmd.get("op") == "shutdown":
        break
""",
        encoding="utf-8",
    )

    async def run() -> None:
        client = LocalTtsWorkerClient(
            worker_python=Path(sys.executable),
            worker_script=script,
            voice_clone_dir=vc_dir,
            cache_dir=tmp_path / "cache",
            startup_timeout_s=5.0,
            first_chunk_timeout_s=0.22,
            chunk_timeout_s=2.0,
            total_timeout_s=5.0,
        )
        try:
            client.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert client.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
            assert client._proc is not None and client._proc.stdin is not None
            orig_drain = client._proc.stdin.drain

            async def _slow_drain() -> None:
                await asyncio.sleep(0.12)
                await orig_drain()

            client._proc.stdin.drain = _slow_drain  # type: ignore[method-assign]
            t0 = time.monotonic()
            with pytest.raises(LocalTtsTimeoutError) as exc_info:
                async for _ in client.synthesize_stream(
                    model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                    text="Hello.",
                    target_language_code="en",
                ):
                    pass
            elapsed = time.monotonic() - t0
            assert exc_info.value.code == "first_chunk_timeout"
            # Must stay strictly under a single 0.22s budget (never 0.12s + 0.22s = 0.34s).
            assert elapsed < 0.32, f"expected single shared first-chunk budget, got {elapsed:.3f}s"
            assert client._proc is None
        finally:
            await client.close()

    asyncio.run(run())


def test_crossreview_python_tts_lifecycle_quarantine_and_prefetch_fixes(
    tmp_path: Path,
) -> None:
    """Regressions for startup task cleanup, aclose on early exit, post-lock quarantine,
    force-reap watchdog/error isolation, transient quarantine recovery, and prefetched 429 cooldown."""
    vc_dir = tmp_path / "voice-clone"
    vc_dir.mkdir()
    ref_wav = vc_dir / "reference.wav"
    ref_wav.write_bytes(b"RIFF" + b"\x00" * 44)
    pid_log = tmp_path / "spawned_pids.txt"
    script = tmp_path / "slow_ready_worker.py"
    script.write_text(
        f"""
import json, os, struct, sys, time
with open({str(pid_log)!r}, "a", encoding="utf-8") as f:
    f.write(f"{{os.getpid()}}\\n")
HDR = struct.Struct("<BII")
def wf(k, i, p):
    sys.stdout.buffer.write(HDR.pack(k, i, len(p)) + p)
    sys.stdout.buffer.flush()
for line in sys.stdin:
    cmd = json.loads(line)
    if cmd.get("op") == "init":
        time.sleep(0.08)
        wf(1, 0, b'{{"model_id":"local-qwen3-tts-1.7b"}}')
    elif cmd.get("op") == "synthesize":
        rid = int(cmd["id"])
        wf(2, rid, b"\\x11" * 960)
        if cmd.get("text") == "WAIT_AFTER_FIRST":
            time.sleep(10.0)
        wf(3, rid, b'{{"chunks":1}}')
    elif cmd.get("op") == "shutdown":
        break
""",
        encoding="utf-8",
    )

    async def run() -> None:
        # 1. Rapid ensure_started(t1) -> ref change -> ensure_started(t2) -> close() reaps ALL startup tasks.
        c1 = LocalTtsWorkerClient(
            worker_python=Path(sys.executable),
            worker_script=script,
            voice_clone_dir=vc_dir,
            cache_dir=tmp_path / "cache",
            startup_timeout_s=5.0,
        )
        c1.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
        await asyncio.sleep(0.02)
        os.utime(ref_wav, ns=(time.time_ns() + 1_000_000, time.time_ns() + 1_000_000))
        c1.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
        await asyncio.wait_for(c1.close(), timeout=3.0)
        await asyncio.sleep(0.15)
        assert c1._proc is None
        assert not c1.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
        if pid_log.exists():
            for line in pid_log.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    with pytest.raises(ProcessLookupError):
                        os.kill(int(line.strip()), 0)

        # 2. Quarantine marker appearing while waiting on _synth_lock blocks dispatch after acquire.
        c2 = LocalTtsWorkerClient(
            worker_python=Path(sys.executable),
            worker_script=script,
            voice_clone_dir=vc_dir,
            cache_dir=tmp_path / "cache",
            startup_timeout_s=5.0,
            total_timeout_s=0.25,
        )
        try:
            c2.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if c2.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert c2.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)

            await c2._synth_lock.acquire()
            marker = vc_dir / ".commit-pending-test"

            async def _queued_synth() -> None:
                async for _ in c2.synthesize_stream(
                    model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                    text="Queued",
                    target_language_code="en",
                ):
                    pass

            queued = asyncio.create_task(_queued_synth())
            await asyncio.sleep(0.02)
            marker.write_bytes(b"")
            c2._synth_lock.release()
            with pytest.raises(LocalTtsError) as q_exc:
                await asyncio.wait_for(queued, timeout=2.0)
            assert q_exc.value.code == "missing_reference_audio"
            marker.unlink()

            # 3. stop_worker() force-reap cancels active synthesis watchdog and stale unwind does not clobber new worker's error state.
            c2.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if c2.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert c2.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
            paused = c2.synthesize_stream(
                model_id=LOCAL_QWEN3_TTS_1_7B_MODEL,
                text="WAIT_AFTER_FIRST",
                target_language_code="en",
            )
            first = await asyncio.wait_for(paused.__anext__(), timeout=2.0)
            assert len(first) == 960
            await asyncio.wait_for(c2.stop_worker(), timeout=2.0)
            c2.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            for _ in range(100):
                if c2.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL):
                    break
                await asyncio.sleep(0.02)
            assert c2.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
            await asyncio.sleep(0.30)  # past old total_timeout_s=0.25s
            await paused.aclose()
            assert c2.is_ready(LOCAL_QWEN3_TTS_1_7B_MODEL)
            assert c2.last_error() is None
        finally:
            await c2.close()

        # 4. Early return on close_requested invokes aclose() on local stream immediately,
        #    open_session stops resident worker when !is_configured(), and transient quarantine
        #    in _ensure_local_worker_recovery does NOT latch permanent failure.
        closed_local_stream = False

        async def _closable_local_stream(*_a: Any, **_kw: Any):
            nonlocal closed_local_stream
            try:
                yield b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
                yield b"\x33" * GEMINI_OUTPUT_FRAME_BYTES
            finally:
                closed_local_stream = True

        from translator_sidecar.gemini_runtime import GeminiProviderProtocolError, _TtsSegment

        local_fake = _FakeLocalClient(configured=False, ready=False)
        prov = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key"},
            local_tts_client=local_fake,  # type: ignore[arg-type]
        )
        with pytest.raises(GeminiProviderProtocolError):
            await prov.open_session(_open_local_request(), lambda b, c: asyncio.sleep(0))
        assert local_fake.stopped_count == 1

        sess = SimpleNamespace(
            local_tts_requested=True,
            local_tts_permanently_failed=False,
            local_tts_restarts=0,
            close_requested=False,
            closed_published=False,
            tts_fallback_active=False,
            tts_fallback_epoch=0,
            voice_clone_tts_model=LOCAL_QWEN3_TTS_1_7B_MODEL,
            request=_open_local_request(),
            publish_lock=asyncio.Lock(),
            last_tts_audio_turn_id=None,
        )
        prov._ensure_local_worker_recovery(sess)  # type: ignore[arg-type]
        assert sess.local_tts_permanently_failed is False

        local_fake.configured = True
        local_fake.ready = True
        local_fake.synth_handler = _closable_local_stream
        sess.close_requested = True
        mapper = SimpleNamespace(
            slice_pcm=lambda *a, **kw: [],
            reset_partial_audio=lambda: None,
        )
        seg = _TtsSegment(
            text="Hi.",
            stream_id=uuid4(),
            utterance_id=uuid4(),
            turn_id=1,
            fallback_epoch=0,
        )
        await prov._synthesize_local_tts_segment(sess, mapper, seg)  # type: ignore[arg-type]
        assert closed_local_stream is True

        # 5. _start_cloud_prefetch does not eagerly mutate cloud_routed_turn_id AND records 429 cooldown
        #    even if cancelled before consumer drains chunks.
        sched = VoiceCloneTtsScheduler(rpm_limit=100, max_wait_s=0.0)
        prov_pf = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            tts_scheduler=sched,
            local_tts_client=local_fake,  # type: ignore[arg-type]
        )
        pf_failed = asyncio.Event()

        async def _rate_limited_stream(*_a: Any, **_kw: Any):
            if False:
                yield b""
            pf_failed.set()
            raise RuntimeError("429 RESOURCE_EXHAUSTED retry after 45s")

        pf_sess = SimpleNamespace(
            voice_id="voice_123",
            api_key="fake-key",
            local_tts_requested=True,
            cloud_routed_turn_id=None,
            local_force_cloud_next_segment=True,
            close_requested=False,
            tts_fallback_active=False,
            tts_fallback_epoch=0,
        )
        pf_seg = _TtsSegment(text="Next.", stream_id=uuid4(), utterance_id=uuid4(), turn_id=2)
        pf = prov_pf._start_cloud_prefetch(
            pf_sess,  # type: ignore[arg-type]
            _rate_limited_stream,
            pf_seg,
            "gemini-3.8-flash-tts",
        )
        assert pf_sess.cloud_routed_turn_id is None
        assert pf_sess.local_force_cloud_next_segment is True
        await asyncio.wait_for(pf_failed.wait(), timeout=2.0)
        await asyncio.sleep(0.02)
        await pf.cancel()
        assert pf.rate_limit_recorded is True
        # Cooldown for flash-tts must now be active in the scheduler even though pf was cancelled!
        dec = sched.next_decision("gemini-3.8-flash-tts")
        assert dec.model_id != "gemini-3.8-flash-tts"

        # 6. Synchronous exception in stream_factory during _start_cloud_prefetch enqueues error
        #    onto chunks instead of stalling chunks.get() indefinitely.
        def _sync_boom(*_a: Any, **_kw: Any):
            raise RuntimeError("429 RESOURCE_EXHAUSTED retry after 30s")

        sched_sync = VoiceCloneTtsScheduler(rpm_limit=100, max_wait_s=0.0)
        prov_sync = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            tts_scheduler=sched_sync,
            local_tts_client=local_fake,  # type: ignore[arg-type]
        )
        pf_sync = prov_sync._start_cloud_prefetch(
            pf_sess,  # type: ignore[arg-type]
            _sync_boom,
            pf_seg,
            "gemini-3.8-flash-lite-tts",
        )
        item = await asyncio.wait_for(pf_sync.chunks.get(), timeout=2.0)
        assert isinstance(item, RuntimeError)
        assert pf_sync.rate_limit_recorded is True
        await pf_sync.cancel()

        # 7. _schedule_local_restart ignores closing sessions and unconfigured (quarantined) stores,
        #    and _can_synthesize_now respects effective route when turn is pinned to cloud in cooldown.
        local_fake.started_models.clear()
        closing_sess = SimpleNamespace(
            local_tts_requested=True,
            local_tts_permanently_failed=False,
            local_restart_count=0,
            close_requested=True,
            voice_clone_tts_model=LOCAL_QWEN3_TTS_1_7B_MODEL,
        )
        prov_sync._schedule_local_restart(closing_sess)  # type: ignore[arg-type]
        assert local_fake.started_models == []
        assert closing_sess.local_restart_count == 0

        local_fake.configured = False
        quarantined_sess = SimpleNamespace(
            local_tts_requested=True,
            local_tts_permanently_failed=False,
            local_restart_count=0,
            close_requested=False,
            voice_clone_tts_model=LOCAL_QWEN3_TTS_1_7B_MODEL,
        )
        prov_sync._schedule_local_restart(quarantined_sess)  # type: ignore[arg-type]
        assert local_fake.started_models == []
        assert quarantined_sess.local_restart_count == 0

        local_fake.configured = True
        local_fake.ready = True
        sched_cd = VoiceCloneTtsScheduler(rpm_limit=100, max_wait_s=0.0)
        sched_cd.record_rate_limit("gemini-3.8-flash-lite-tts", cooldown_s=300.0)
        sched_cd.record_rate_limit("gemini-3.8-flash-tts", cooldown_s=300.0)
        prov_cd = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_123"},
            tts_scheduler=sched_cd,
            local_tts_client=local_fake,  # type: ignore[arg-type]
        )
        pinned_sess = SimpleNamespace(
            local_tts_requested=True,
            local_language_supported=True,
            local_tts_permanently_failed=False,
            local_force_cloud_next_segment=True,
            cloud_routed_turn_id=3,
            current_turn_id=3,
            a3_initial_cloud_dispatch_pending=False,
            voice_id="voice_123",
            voice_clone_tts_model=LOCAL_QWEN3_TTS_1_7B_MODEL,
            cloud_tts_model="gemini-3.8-flash-lite-tts",
        )
        assert prov_cd._can_synthesize_now(pinned_sess) is False  # type: ignore[arg-type]

        # 8. stop_worker() inside an outer cancelled task's finally block completes cleanly
        #    without falsely raising CancelledError from cancelling its own child startup task.
        c3 = LocalTtsWorkerClient(
            worker_python=Path(sys.executable),
            worker_script=script,
            voice_clone_dir=vc_dir,
            cache_dir=tmp_path / "cache",
            startup_timeout_s=5.0,
        )
        cleanup_reached_after_stop = False

        async def _outer_cancelled() -> None:
            nonlocal cleanup_reached_after_stop
            c3.ensure_started(LOCAL_QWEN3_TTS_1_7B_MODEL)
            try:
                await asyncio.sleep(10.0)
            finally:
                await c3.stop_worker()
                cleanup_reached_after_stop = True

        outer = asyncio.create_task(_outer_cancelled())
        await asyncio.sleep(0.02)
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(outer, timeout=3.0)
        assert cleanup_reached_after_stop is True
        assert c3._proc is None

    asyncio.run(run())


# --- Pocket tentative pre-synthesis during 250ms final-punctuation idle window ---


def test_pocket_tentative_starts_before_idle_and_publishes_only_after_confirm() -> None:
    seg = TranslationSegmenter(min_chars=16, max_chars=480)
    assert seg.peek() is None
    assert seg.push("...") == []
    assert seg.peek() is None
    assert seg.flush() is None
    assert seg.push("Hello.") == []
    assert seg.peek() == "Hello."
    assert seg.peek() == "Hello."  # peek must not consume buffer
    assert seg.flush() == "Hello."
    assert seg.peek() is None

    async def run() -> None:
        client = _FakeLocalClient()
        synth_started = asyncio.Event()
        audio_published = asyncio.Event()
        published: list[object] = []
        chunk1 = b"\x51" * (GEMINI_OUTPUT_FRAME_BYTES // 2)
        chunk2 = b"\x52" * (GEMINI_OUTPUT_FRAME_BYTES // 2 + 20)

        async def synth(model_id: str, text: str, lang: str):
            synth_started.set()
            yield chunk1
            yield chunk2

        client.synth_handler = synth

        class Live:
            async def receive(self):
                yield _live_msg(text="Hello.")
                await asyncio.Event().wait()

        @contextlib.asynccontextmanager
        async def connect(*args):
            yield Live()

        async def publish(batch, commit):
            published.extend(batch)
            commit()
            if any(isinstance(e, ProviderAudioDelta) for e in batch):
                audio_published.set()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=1.0),
            environ={"GEMINI_API_KEY": "fake-key"},
            session_factory=connect,
            local_tts_client=client,  # type: ignore[arg-type]
        )
        try:
            req = _open_local_request(voice_clone_tts_model=LOCAL_POCKET_TTS_MODEL)
            await provider.open_session(req, publish)
            started_at = time.monotonic()
            await asyncio.wait_for(synth_started.wait(), timeout=0.15)
            # Synthesis started before the 250ms idle timer, yet nothing may be published yet.
            await asyncio.sleep(0.08)
            assert [e for e in published if isinstance(e, ProviderAudioDelta)] == []
            assert time.monotonic() - started_at < 0.24

            await asyncio.wait_for(audio_published.wait(), timeout=1.0)
            await asyncio.sleep(0.05)
            raw_expected = chunk1 + chunk2
            expected_frames = [
                raw_expected[:GEMINI_OUTPUT_FRAME_BYTES],
                raw_expected[GEMINI_OUTPUT_FRAME_BYTES:].ljust(
                    GEMINI_OUTPUT_FRAME_BYTES, b"\0"
                ),
            ]
            assert [
                e.pcm for e in published if isinstance(e, ProviderAudioDelta)
            ] == expected_frames
            assert client.calls == [(LOCAL_POCKET_TTS_MODEL, "Hello.", "en")]
        finally:
            await provider.shutdown()

        # Guard: Qwen and non-final punctuation (1600ms) must NOT pre-synthesize before idle.
        for model_id, text in (
            (LOCAL_QWEN3_TTS_1_7B_MODEL, "Hello."),
            (LOCAL_POCKET_TTS_MODEL, "Hello"),
        ):
            guard_client = _FakeLocalClient()
            guard_started = asyncio.Event()

            async def guard_synth(*args):
                guard_started.set()
                yield b"\x53" * GEMINI_OUTPUT_FRAME_BYTES

            guard_client.synth_handler = guard_synth

            class GuardLive:
                async def receive(self):
                    yield _live_msg(text=text)
                    await asyncio.Event().wait()

            @contextlib.asynccontextmanager
            async def guard_connect(*args):
                yield GuardLive()

            async def guard_publish(batch, commit):
                commit()

            guard_prov = GeminiLiveProvider(
                GeminiLiveConfig(connect_timeout_s=1.0),
                environ={"GEMINI_API_KEY": "fake-key"},
                session_factory=guard_connect,
                local_tts_client=guard_client,  # type: ignore[arg-type]
            )
            try:
                await guard_prov.open_session(
                    _open_local_request(voice_clone_tts_model=model_id),
                    guard_publish,
                )
                await asyncio.sleep(0.12)
                assert not guard_started.is_set()
                assert guard_client.calls == []
            finally:
                await guard_prov.shutdown()

    asyncio.run(run())


def test_pocket_tentative_exact_once_confirm_and_duplicate_phrase_in_separate_turns() -> None:
    async def run() -> None:
        client = _FakeLocalClient()
        turn0_started = asyncio.Event()
        turn0_finish = asyncio.Event()
        turn1_send = asyncio.Event()
        turn1_started = asyncio.Event()
        turn1_finish = asyncio.Event()
        published_audio: list[bytes] = []
        audio_events = [asyncio.Event(), asyncio.Event()]
        call_index = 0

        async def synth(model_id: str, text: str, lang: str):
            nonlocal call_index
            idx = call_index
            call_index += 1
            if idx == 0:
                turn0_started.set()
                yield b"\x61" * GEMINI_OUTPUT_FRAME_BYTES
            else:
                turn1_started.set()
                yield b"\x62" * GEMINI_OUTPUT_FRAME_BYTES

        client.synth_handler = synth

        class Live:
            async def receive(self):
                # Turn 0: confirm via finished/turn_complete before 250ms idle.
                yield _live_msg(text="Hello.")
                await turn0_finish.wait()
                yield _live_msg(finished=True, turn_complete=True)
                # Turn 1: same phrase, confirm via 250ms idle, then late turn_complete.
                await turn1_send.wait()
                yield _live_msg(text="Hello.")
                await turn1_finish.wait()
                yield _live_msg(turn_complete=True)
                await asyncio.Event().wait()

        @contextlib.asynccontextmanager
        async def connect(*args):
            yield Live()

        async def publish(batch, commit):
            for event in batch:
                if isinstance(event, ProviderAudioDelta):
                    published_audio.append(event.pcm)
                    if len(published_audio) <= len(audio_events):
                        audio_events[len(published_audio) - 1].set()
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=1.0),
            environ={"GEMINI_API_KEY": "fake-key"},
            session_factory=connect,
            local_tts_client=client,  # type: ignore[arg-type]
        )
        try:
            req = _open_local_request(voice_clone_tts_model=LOCAL_POCKET_TTS_MODEL)
            await provider.open_session(req, publish)

            await asyncio.wait_for(turn0_started.wait(), timeout=0.2)
            await asyncio.sleep(0.05)
            assert published_audio == []
            turn0_finish.set()
            await asyncio.wait_for(audio_events[0].wait(), timeout=1.0)
            await asyncio.sleep(0.05)
            assert published_audio == [b"\x61" * GEMINI_OUTPUT_FRAME_BYTES]

            turn1_send.set()
            await asyncio.wait_for(turn1_started.wait(), timeout=0.2)
            await asyncio.sleep(0.05)
            assert len(published_audio) == 1
            # Let the 250ms idle timer confirm turn 1, then send turn_complete.
            await asyncio.wait_for(audio_events[1].wait(), timeout=1.0)
            turn1_finish.set()
            await asyncio.sleep(0.08)

            assert published_audio == [
                b"\x61" * GEMINI_OUTPUT_FRAME_BYTES,
                b"\x62" * GEMINI_OUTPUT_FRAME_BYTES,
            ]
            assert client.calls == [
                (LOCAL_POCKET_TTS_MODEL, "Hello.", "en"),
                (LOCAL_POCKET_TTS_MODEL, "Hello.", "en"),
            ]
        finally:
            await provider.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("before_dispatch", [True, False])
def test_pocket_extension_drains_cleanly_but_draft_worker_failure_stops_output(
    before_dispatch: bool,
) -> None:
    async def run() -> None:
        client = _FakeLocalClient()
        draft1_chunk1 = asyncio.Event()
        send_extension1 = asyncio.Event()
        draft2_failed = asyncio.Event()
        closed = asyncio.Event()
        send_turn2 = asyncio.Event()
        drained_cleanly: list[str] = []
        closed_early: list[str] = []
        published: list[object] = []
        first_audio = asyncio.Event()

        async def synth(model_id: str, text: str, lang: str):
            completed = False
            try:
                if text == "Hello.":
                    draft1_chunk1.set()
                    yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
                    yield b"\x12" * GEMINI_OUTPUT_FRAME_BYTES
                elif text == "Oops.":
                    client.ready = False  # The worker client stops the subprocess on a synthesis error.
                    draft2_failed.set()
                    raise LocalTtsError("bad_draft")
                elif text == "Hello. How are you?":
                    yield b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
                else:
                    yield b"\x33" * GEMINI_OUTPUT_FRAME_BYTES
                completed = True
            finally:
                if completed:
                    drained_cleanly.append(text)
                elif text == "Hello.":
                    closed_early.append(text)

        client.synth_handler = synth

        class Live:
            async def receive(self):
                # Turn 0: short draft extended before 250ms timeout.
                yield _live_msg(text="Hello.")
                await send_extension1.wait()
                yield _live_msg(text=" How are you?", turn_complete=True)
                # Turn 1: the worker dies before the draft can be confirmed.
                await send_turn2.wait()
                yield _live_msg(text="Oops.")
                if before_dispatch:
                    client.ready = False
                    draft2_failed.set()
                    # Let the queued draft reach dispatch, then invalidate it.
                    await asyncio.sleep(0)
                    interrupted = _live_msg()
                    interrupted.server_content.interrupted = True
                    yield interrupted
                await asyncio.Event().wait()

        @contextlib.asynccontextmanager
        async def connect(*args):
            yield Live()

        async def publish(batch, commit):
            published.extend(batch)
            commit()
            if any(isinstance(e, ProviderAudioDelta) for e in batch):
                first_audio.set()
            if any(isinstance(e, ProviderSessionClosed) for e in batch):
                closed.set()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=1.0),
            environ={"GEMINI_API_KEY": "fake-key"},
            session_factory=connect,
            local_tts_client=client,  # type: ignore[arg-type]
        )
        try:
            req = _open_local_request(voice_clone_tts_model=LOCAL_POCKET_TTS_MODEL)
            await provider.open_session(req, publish)

            await asyncio.wait_for(draft1_chunk1.wait(), timeout=0.2)
            await asyncio.sleep(0.03)
            assert [e for e in published if isinstance(e, ProviderAudioDelta)] == []
            send_extension1.set()
            await asyncio.wait_for(first_audio.wait(), timeout=1.0)

            assert closed_early == []
            assert "Hello." in drained_cleanly
            assert [e.pcm for e in published if isinstance(e, ProviderAudioDelta)] == [
                b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
            ]

            await asyncio.sleep(0.02)
            send_turn2.set()
            await asyncio.wait_for(draft2_failed.wait(), timeout=0.2)
            await asyncio.wait_for(closed.wait(), timeout=1.0)

            assert [
                (e.code, e.retryable) for e in published if isinstance(e, PrivacySafeProviderError)
            ] == [(SafeErrorCode.PROVIDER_UNAVAILABLE, False)]
            assert client.started_models == [LOCAL_POCKET_TTS_MODEL]
            assert [e.pcm for e in published if isinstance(e, ProviderAudioDelta)] == [
                b"\x22" * GEMINI_OUTPUT_FRAME_BYTES,
            ]
            assert client.calls == [
                (LOCAL_POCKET_TTS_MODEL, "Hello.", "en"),
                (LOCAL_POCKET_TTS_MODEL, "Hello. How are you?", "en"),
            ] + ([] if before_dispatch else [(LOCAL_POCKET_TTS_MODEL, "Oops.", "en")])
        finally:
            await provider.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize(
    "boundary",
    [
        "disconnect",
        "go_away",
        "interrupt",
        "interrupt_complete",
        "partial_disconnect",
        "extended_disconnect",
    ],
)
def test_pocket_tentative_disconnect_before_confirm_discards_and_reconnect_speaks_once(
    boundary: str,
) -> None:
    async def run() -> None:
        client = _FakeLocalClient()
        confirmed_done = asyncio.Event()
        draft_started = asyncio.Event()
        draft_drained = asyncio.Event()
        reconnected = asyncio.Event()
        reconnect_spoken = asyncio.Event()
        allow_reconnect_text = asyncio.Event()
        published_audio: list[bytes] = []
        hello_attempt = 0
        closed_early = False

        async def synth(model_id: str, text: str, lang: str):
            nonlocal hello_attempt, closed_early
            if text == "Already confirmed first sentence.":
                yield b"\x21" * GEMINI_OUTPUT_FRAME_BYTES
                return
            if text != "Hello.":
                yield b"\x77" * GEMINI_OUTPUT_FRAME_BYTES
                return
            attempt = hello_attempt
            hello_attempt += 1
            completed = False
            try:
                if attempt == 0 and boundary != "partial_disconnect":
                    draft_started.set()
                    yield b"\x33" * GEMINI_OUTPUT_FRAME_BYTES
                    yield b"\x34" * GEMINI_OUTPUT_FRAME_BYTES
                else:
                    yield b"\x44" * GEMINI_OUTPUT_FRAME_BYTES
                completed = True
            finally:
                if attempt == 0 and boundary != "partial_disconnect":
                    if completed:
                        draft_drained.set()
                    else:
                        closed_early = True

        client.synth_handler = synth
        conn_num = 0

        class Live1:
            async def receive(self):
                yield _live_msg(text="Already confirmed first sentence.")
                await confirmed_done.wait()
                await asyncio.sleep(0.02)
                if boundary == "partial_disconnect":
                    yield _live_msg(text="I didn't agree to")
                    await asyncio.sleep(0.03)
                    raise ConnectionError("abrupt_disconnect_partial")
                yield _live_msg(text="Hello.")
                await asyncio.wait_for(draft_started.wait(), timeout=0.15)
                if boundary == "extended_disconnect":
                    yield _live_msg(text=" additional")
                    await asyncio.wait_for(draft_drained.wait(), timeout=0.5)
                    await asyncio.sleep(0.03)
                    raise ConnectionError("abrupt_disconnect_after_extension")
                await asyncio.sleep(0.03)
                if boundary == "disconnect":
                    raise ConnectionError("abrupt_disconnect_before_idle")
                if boundary == "go_away":
                    yield SimpleNamespace(go_away=object(), server_content=None)
                    return
                interrupted = _live_msg(turn_complete=boundary == "interrupt_complete")
                interrupted.server_content.interrupted = True
                yield interrupted
                await allow_reconnect_text.wait()
                yield _live_msg(text="Hello.")
                await asyncio.Event().wait()

        class Live2:
            async def receive(self):
                reconnected.set()
                await allow_reconnect_text.wait()
                yield _live_msg(text="Hello.")
                await asyncio.Event().wait()

        @contextlib.asynccontextmanager
        async def connect(*args):
            nonlocal conn_num
            conn_num += 1
            yield Live1() if conn_num == 1 else Live2()

        async def publish(batch, commit):
            for event in batch:
                if isinstance(event, ProviderAudioDelta):
                    published_audio.append(event.pcm)
                    if event.pcm == b"\x21" * GEMINI_OUTPUT_FRAME_BYTES:
                        confirmed_done.set()
                    elif event.pcm == b"\x44" * GEMINI_OUTPUT_FRAME_BYTES:
                        reconnect_spoken.set()
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                connect_timeout_s=1.0,
                reconnect_backoff_base_s=0.02,
            ),
            environ={"GEMINI_API_KEY": "fake-key"},
            session_factory=connect,
            local_tts_client=client,  # type: ignore[arg-type]
        )
        try:
            req = _open_local_request(voice_clone_tts_model=LOCAL_POCKET_TTS_MODEL)
            await provider.open_session(req, publish)

            if boundary in {"partial_disconnect", "extended_disconnect"}:
                await asyncio.wait_for(reconnected.wait(), timeout=1.0)
            if boundary != "partial_disconnect":
                await asyncio.wait_for(draft_drained.wait(), timeout=1.0)
            assert not closed_early
            # Unconfirmed text must NOT be flushed by finally on disconnect; confirmed audio stays.
            assert published_audio == [b"\x21" * GEMINI_OUTPUT_FRAME_BYTES]

            allow_reconnect_text.set()
            await asyncio.wait_for(reconnect_spoken.wait(), timeout=1.0)
            await asyncio.sleep(0.05)
            assert published_audio == [
                b"\x21" * GEMINI_OUTPUT_FRAME_BYTES,
                b"\x44" * GEMINI_OUTPUT_FRAME_BYTES,
            ]
            expected_calls = [
                (LOCAL_POCKET_TTS_MODEL, "Already confirmed first sentence.", "en"),
                (LOCAL_POCKET_TTS_MODEL, "Hello.", "en"),
            ]
            if boundary != "partial_disconnect":
                expected_calls.append((LOCAL_POCKET_TTS_MODEL, "Hello.", "en"))
            assert client.calls == expected_calls
        finally:
            await provider.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize(
    "case",
    [
        "extension",
        "confirm_finished",
        "confirm_turn_done",
        "unrelated_language",
        "interrupt",
        "unconfirmed_go_away",
    ],
)
def test_pocket_tentative_receive_timer_guard_across_blocked_health_publish(
    case: str,
) -> None:
    async def run() -> None:
        client = _FakeLocalClient()
        draft_started = asyncio.Event()
        draft_drained = asyncio.Event()
        health_blocked = asyncio.Event()
        release_health = asyncio.Event()
        audio_published = asyncio.Event()
        published_audio: list[bytes] = []
        closed_early = False

        async def synth(model_id: str, text: str, lang: str):
            nonlocal closed_early
            completed = False
            try:
                if text == "Hello.":
                    draft_started.set()
                    yield b"\x33" * GEMINI_OUTPUT_FRAME_BYTES
                elif text == "Hello. additional":
                    yield b"\x44" * GEMINI_OUTPUT_FRAME_BYTES
                else:
                    yield b"\x55" * GEMINI_OUTPUT_FRAME_BYTES
                completed = True
            finally:
                if text == "Hello.":
                    if completed:
                        draft_drained.set()
                    else:
                        closed_early = True

        client.synth_handler = synth

        class Live:
            async def receive(self):
                yield _live_msg(text="Hello.")
                await asyncio.wait_for(draft_started.wait(), timeout=0.15)
                await asyncio.sleep(0.03)
                if case == "extension":
                    yield _live_msg(
                        text=" additional",
                        turn_complete=True,
                        source_language="ru",
                    )
                elif case == "confirm_finished":
                    yield _live_msg(finished=True, source_language="ru")
                elif case == "confirm_turn_done":
                    yield _live_msg(turn_complete=True, source_language="ru")
                elif case == "unrelated_language":
                    yield _live_msg(source_language="ru")
                elif case == "interrupt":
                    msg = _live_msg(source_language="ru")
                    msg.server_content.interrupted = True
                    yield msg
                else:
                    msg = _live_msg(source_language="ru")
                    msg.go_away = object()
                    yield msg
                await asyncio.Event().wait()

        conn_num = 0

        class IdleLive:
            async def receive(self):
                await asyncio.Event().wait()
                if False:
                    yield None

        @contextlib.asynccontextmanager
        async def connect(*args):
            nonlocal conn_num
            conn_num += 1
            yield Live() if conn_num == 1 else IdleLive()

        async def publish(batch, commit):
            if any(
                isinstance(e, ProviderHealth) and e.source_language == "ru"
                for e in batch
            ):
                health_blocked.set()
                await release_health.wait()
            for event in batch:
                if isinstance(event, ProviderAudioDelta):
                    published_audio.append(event.pcm)
                    audio_published.set()
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                connect_timeout_s=1.0,
                reconnect_backoff_base_s=0.02,
            ),
            environ={"GEMINI_API_KEY": "fake-key"},
            session_factory=connect,
            local_tts_client=client,  # type: ignore[arg-type]
        )
        try:
            req = _open_local_request(voice_clone_tts_model=LOCAL_POCKET_TTS_MODEL)
            await provider.open_session(req, publish)

            await asyncio.wait_for(health_blocked.wait(), timeout=0.5)
            if case == "unrelated_language":
                # Unrelated message must preserve the 250ms idle timer.
                release_health.set()
                await asyncio.wait_for(audio_published.wait(), timeout=0.6)
                assert published_audio == [b"\x33" * GEMINI_OUTPUT_FRAME_BYTES]
                assert client.calls == [(LOCAL_POCKET_TTS_MODEL, "Hello.", "en")]
                return

            if case in {"interrupt", "unconfirmed_go_away"}:
                # Pending text must clear synchronously before the blocked health await.
                await asyncio.wait_for(draft_drained.wait(), timeout=0.15)
                await asyncio.sleep(0.30)
                assert published_audio == []
                release_health.set()
                await asyncio.sleep(0.08)
                assert not closed_early
                assert published_audio == []
                assert client.calls == [(LOCAL_POCKET_TTS_MODEL, "Hello.", "en")]
                return

            # Block health publish past the 250ms idle window: old timer must NOT fire.
            await asyncio.sleep(0.32)
            assert published_audio == []
            release_health.set()

            await asyncio.wait_for(audio_published.wait(), timeout=1.0)
            await asyncio.sleep(0.05)
            assert not closed_early
            if case == "extension":
                assert published_audio == [b"\x44" * GEMINI_OUTPUT_FRAME_BYTES]
                assert client.calls == [
                    (LOCAL_POCKET_TTS_MODEL, "Hello.", "en"),
                    (LOCAL_POCKET_TTS_MODEL, "Hello. additional", "en"),
                ]
            else:
                assert published_audio == [b"\x33" * GEMINI_OUTPUT_FRAME_BYTES]
                assert client.calls == [(LOCAL_POCKET_TTS_MODEL, "Hello.", "en")]
        finally:
            release_health.set()
            await provider.shutdown()

    asyncio.run(run())


def test_pocket_tentative_close_before_confirm_does_not_hang_or_publish() -> None:
    async def run() -> None:
        client = _FakeLocalClient()
        chunk_yielded = asyncio.Event()
        published: list[object] = []

        async def synth(model_id: str, text: str, lang: str):
            chunk_yielded.set()
            yield b"\x66" * GEMINI_OUTPUT_FRAME_BYTES
            await asyncio.Event().wait()

        client.synth_handler = synth

        class Live:
            async def receive(self):
                yield _live_msg(text="Hello.")
                await asyncio.Event().wait()

        @contextlib.asynccontextmanager
        async def connect(*args):
            yield Live()

        async def publish(batch, commit):
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=1.0),
            environ={"GEMINI_API_KEY": "fake-key"},
            session_factory=connect,
            local_tts_client=client,  # type: ignore[arg-type]
        )
        try:
            req = _open_local_request(voice_clone_tts_model=LOCAL_POCKET_TTS_MODEL)
            await provider.open_session(req, publish)
            await asyncio.wait_for(chunk_yielded.wait(), timeout=0.2)
            await asyncio.sleep(0.02)

            await asyncio.wait_for(
                provider.close_session(
                    CloseProviderSession(
                        session_id=req.session_id,
                        reason=CloseRequestReason.USER_STOP,
                    )
                ),
                timeout=1.0,
            )
            await asyncio.wait_for(provider.wait_publications(req.session_id), timeout=1.0)

            assert [e for e in published if isinstance(e, ProviderAudioDelta)] == []
            assert [
                e.reason
                for e in published
                if isinstance(e, ProviderSessionClosed)
            ] == [SessionCloseReason.USER_STOP]
        finally:
            await provider.shutdown()

    asyncio.run(run())
