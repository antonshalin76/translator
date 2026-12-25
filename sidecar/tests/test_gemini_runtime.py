import asyncio
import json
from pathlib import Path
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest

from translator_sidecar.vad import VadObserver

from translator_sidecar.gemini_provider import (
    GEMINI_INPUT_FRAME_BYTES,
    GEMINI_LIVE_TRANSLATE_MODEL,
    GEMINI_OUTPUT_FRAME_BYTES,
    GeminiLiveConfig,
)
from translator_sidecar.gemini_runtime import GeminiLiveProvider, GeminiProviderProtocolError
from translator_sidecar.provider_contract import (
    AudioDirection,
    CloseProviderSession,
    CloseRequestReason,
    OpenProviderSession,
    PcmFormat,
    PrivacySafeProviderError,
    ProviderAudioDelta,
    ProviderHealth,
    ProviderId,
    ProviderInputFrame,
    ProviderSessionClosed,
    ProviderState,
    ProviderTranscriptDelta,
    ProviderTranslationDelta,
    SafeErrorCode,
    SampleFormat,
    SessionCloseReason,
    UpdateDebugText,
)


class FakeLiveSession:
    def __init__(self, incoming: list[object], *, send_error: Exception | None = None) -> None:
        self.sent_audio: list[tuple[bytes, str]] = []
        self._incoming = asyncio.Queue()
        for item in incoming:
            self._incoming.put_nowait(item)
        self._send_error = send_error
        self.closed = False

    def push(self, item: object) -> None:
        self._incoming.put_nowait(item)

    async def send_realtime_input(self, *, audio) -> None:
        if self._send_error is not None:
            raise self._send_error
        self.sent_audio.append((audio.data, audio.mime_type))

    async def receive(self) -> AsyncIterator[object]:
        while not self.closed:
            item = await self._incoming.get()
            if item is _STOP:
                return
            if isinstance(item, Exception):
                raise item
            yield item


_STOP = object()


def make_open_request(
    *,
    target_language_code: str = "en",
    debug_text_enabled: bool = False,
) -> OpenProviderSession:
    return OpenProviderSession(
        session_id=uuid4(),
        provider_id=ProviderId.GEMINI,
        model_id=GEMINI_LIVE_TRANSLATE_MODEL,
        direction_id=AudioDirection.MICROPHONE,
        target_language_code=target_language_code,
        echo_target_language=False,
        requested_input_format=PcmFormat(
            sample_rate_hz=16_000,
            channels=1,
            sample_format=SampleFormat.S16LE,
            frame_duration_ms=20,
        ),
        requested_output_format=PcmFormat(
            sample_rate_hz=24_000,
            channels=1,
            sample_format=SampleFormat.S16LE,
            frame_duration_ms=20,
        ),
        debug_text_enabled=debug_text_enabled,
    )


def make_input_frame(
    req: OpenProviderSession,
    stream_id,
    utterance_id,
    seq: int,
    *,
    end_of_utterance: bool = False,
) -> ProviderInputFrame:
    return ProviderInputFrame(
        session_id=req.session_id,
        direction_id=req.direction_id,
        stream_id=stream_id,
        utterance_id=utterance_id,
        sequence=seq,
        capture_monotonic_ns=1_000 + seq * 20_000_000,
        sample_rate_hz=16_000,
        channels=1,
        sample_format=SampleFormat.S16LE,
        frame_duration_ms=20,
        target_language_code=req.target_language_code,
        pcm=b"\x01\x02" * (GEMINI_INPUT_FRAME_BYTES // 2),
        end_of_utterance=end_of_utterance,
    )


def test_missing_api_key_fails_closed_without_leaking_secrets() -> None:
    async def run() -> None:
        provider = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "   "},
        )
        req = make_open_request()
        published: list[tuple[object, ...]] = []

        async def publish(batch, commit):
            published.append(batch)
            commit()

        with pytest.raises(GeminiProviderProtocolError, match="provider_auth_failed"):
            await provider.open_session(req, publish)
        assert published == []

    asyncio.run(run())


def test_quiet_reply_reaches_live_without_waiting_for_another_frame() -> None:
    async def run() -> None:
        mic, speaker = FakeLiveSession([]), FakeLiveSession([])

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            yield mic if req.direction_id == AudioDirection.MICROPHONE else speaker

        async def publish(batch, commit):
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=20),
            environ={"GEMINI_API_KEY": "offline"},
            session_factory=factory,
        )
        async def send(frame, live):
            await provider.submit_frame(frame)
            async with asyncio.timeout(3):
                while len(live.sent_audio) <= frame.sequence:
                    await asyncio.sleep(0)
            wire, mime = live.sent_audio[frame.sequence]
            assert (len(wire), mime) == (len(frame.pcm), "audio/pcm;rate=16000")
            return wire

        req, stream, turn = make_open_request(), uuid4(), uuid4()
        other = make_open_request().model_copy(update={"direction_id": AudioDirection.SPEAKER})
        try:
            await provider.open_session(req, publish)
            await provider.open_session(other, publish)
            for i, level in enumerate([0] * 75 + [48, 100, 210, 240, 200]):
                pulse = level.to_bytes(2, "little") * 10 + bytes(80)
                pulse += (-level).to_bytes(2, "little", signed=True) * 10 + bytes(80)
                pcm = (pulse * 4)[:GEMINI_INPUT_FRAME_BYTES]
                frame = make_input_frame(req, stream, turn, i).model_copy(update={"pcm": pcm})
                wire = await send(frame, mic)
                assert frame.pcm == pcm
                if i < 78:
                    assert wire == pcm
            assert int.from_bytes(wire[:2], "little") == 1600
            frame = make_input_frame(other, uuid4(), uuid4(), 0).model_copy(update={"pcm": pcm})
            assert await send(frame, speaker) == pcm
        finally:
            await provider.shutdown()

    asyncio.run(run())


def test_continuous_streaming_batches_input_and_chunks_large_output_bursts() -> None:
    async def run() -> None:
        # 40 output frames in one burst -> must be published in <= 16-frame chunks!
        burst_bytes = b"\x33" * (GEMINI_OUTPUT_FRAME_BYTES * 40)
        fake_session = FakeLiveSession(
            [
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=burst_bytes))]
                        ),
                        input_transcription=SimpleNamespace(text="should be hidden", language_code="en-US"),
                        output_transcription=SimpleNamespace(text="should be hidden", language_code="es"),
                    )
                ),
                *[
                    SimpleNamespace(server_content=SimpleNamespace(
                        input_transcription=SimpleNamespace(language_code=code)
                    ))
                    for code in ("en-GB", None, "und", "bad code", "zz", "fr")
                ],
            ]
        )

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            assert api_key == "AIzaFakeSecretNeverLogged"
            yield fake_session

        provider = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=100, publish_batch_frames=16),
            environ={"GEMINI_API_KEY": "AIzaFakeSecretNeverLogged"},
            session_factory=factory,
        )
        req = make_open_request(debug_text_enabled=False)
        batches: list[tuple[object, ...]] = []

        async def publish(batch, commit):
            batches.append(batch)
            commit()

        opened, health = await provider.open_session(req, publish)
        assert opened.capabilities.cloud_egress is True
        assert health.state is ProviderState.READY

        stream_id = uuid4()
        utterance_id = uuid4()
        # Submit 5 frames = 100ms -> triggers 1 batched send_realtime_input
        for seq in range(5):
            await provider.submit_frame(make_input_frame(req, stream_id, utterance_id, seq))

        await asyncio.sleep(0.05)
        assert len(fake_session.sent_audio) == 1
        assert len(fake_session.sent_audio[0][0]) == GEMINI_INPUT_FRAME_BYTES * 5
        assert fake_session.sent_audio[0][1] == "audio/pcm;rate=16000"

        # Wait for output burst to publish in chunks <= 16 frames
        for _ in range(20):
            audio_batches = [b for b in batches if any(isinstance(e, ProviderAudioDelta) for e in b)]
            if sum(len(b) for b in audio_batches) == 40:
                break
            await asyncio.sleep(0.02)

        audio_batches = [b for b in batches if any(isinstance(e, ProviderAudioDelta) for e in b)]
        assert sum(len(b) for b in audio_batches) == 40
        assert all(len(b) <= 16 for b in audio_batches)
        assert [e.source_language for b in batches for e in b if isinstance(e, ProviderHealth)] == ["en", "fr"]
        assert not any(
            isinstance(e, (ProviderTranscriptDelta, ProviderTranslationDelta))
            for b in batches
            for e in b
        )

        # Toggle debug_text mid-session and push transcription
        await provider.update_debug_text(UpdateDebugText(session_id=req.session_id, enabled=True))
        fake_session.push(
            SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=None,
                    input_transcription=SimpleNamespace(text="Привет"),
                    output_transcription=SimpleNamespace(text="Hello"),
                )
            )
        )
        await asyncio.sleep(0.05)
        text_events = [
            e
            for b in batches
            for e in b
            if isinstance(e, (ProviderTranscriptDelta, ProviderTranslationDelta))
        ]
        assert [e.text for e in text_events] == ["Привет", "Hello"]

        fake_session.push(_STOP)
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)
        closed_events = [
            e for b in batches for e in b if isinstance(e, ProviderSessionClosed)
        ]
        assert len(closed_events) == 1
        assert closed_events[0].reason is SessionCloseReason.USER_STOP
        # Secret never leaks into any published event
        assert "AIzaFakeSecretNeverLogged" not in repr(batches)

    asyncio.run(run())


def test_go_away_reconnects_with_resumption_handle_and_falls_back_cold() -> None:
    async def run() -> None:
        connect_handles: list[str | None] = []
        session1 = FakeLiveSession(
            [
                SimpleNamespace(
                    session_resumption_update=SimpleNamespace(
                        new_handle="resume-token-1", resumable=True
                    ),
                    server_content=SimpleNamespace(
                        input_transcription=SimpleNamespace(language_code="ja")
                    ),
                ),
                SimpleNamespace(go_away=SimpleNamespace(time_left="1s")),
                _STOP,
            ]
        )
        session3 = FakeLiveSession(
            [
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    inline_data=SimpleNamespace(
                                        data=b"\x55" * GEMINI_OUTPUT_FRAME_BYTES
                                    )
                                )
                            ]
                        )
                    )
                )
            ]
        )

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            connect_handles.append(resumption_handle)
            if len(connect_handles) == 1:
                yield session1
            elif len(connect_handles) == 2:
                # A pending voice job can publish fresh health while Live reconnects.
                current = provider._require_session(req.session_id)
                await provider._activate_tts_fallback(current, asyncio.Queue())
                # Resumption connect fails -> must immediately fall back to cold handle=None
                raise RuntimeError("stale resumption handle")
            else:
                yield session3

        provider = GeminiLiveProvider(
            GeminiLiveConfig(reconnect_backoff_base_s=0.01),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        req = make_open_request()
        batches: list[tuple[object, ...]] = []

        async def publish(batch, commit):
            batches.append(batch)
            commit()

        await provider.open_session(req, publish)
        for _ in range(30):
            if any(isinstance(e, ProviderAudioDelta) for b in batches for e in b):
                break
            await asyncio.sleep(0.02)

        assert connect_handles == [None, "resume-token-1", None]
        health = [e for b in batches for e in b if isinstance(e, ProviderHealth)]
        assert health[0].source_language == "ja"
        assert any(e.state is ProviderState.RESTARTING for e in health)
        assert health[-1].state is ProviderState.READY
        assert all(e.source_language is None for e in health[1:])

        session3.push(_STOP)
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

    asyncio.run(run())

def test_auth_error_during_stream_is_terminal_and_not_retried() -> None:
    async def run() -> None:
        attempts = 0

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            nonlocal attempts
            attempts += 1
            yield FakeLiveSession([RuntimeError("401 UNAUTHENTICATED")])

        provider = GeminiLiveProvider(
            GeminiLiveConfig(reconnect_backoff_base_s=0.01),
            environ={"GEMINI_API_KEY": "AIzaBadKey"},
            session_factory=factory,
        )
        req = make_open_request()
        batches: list[tuple[object, ...]] = []

        async def publish(batch, commit):
            batches.append(batch)
            commit()

        await provider.open_session(req, publish)
        for _ in range(30):
            if any(isinstance(e, ProviderSessionClosed) for b in batches for e in b):
                break
            await asyncio.sleep(0.02)

        assert attempts == 1
        errors = [e for b in batches for e in b if isinstance(e, PrivacySafeProviderError)]
        assert len(errors) == 1
        assert errors[0].code is SafeErrorCode.PROVIDER_AUTH_FAILED
        closed = [e for b in batches for e in b if isinstance(e, ProviderSessionClosed)]
        assert closed[0].reason is SessionCloseReason.PROVIDER_FAILURE
        await provider.wait_publications(req.session_id)

    asyncio.run(run())


def test_initial_connect_failure_fails_open_session_closed_and_cleans_up() -> None:
    async def run() -> None:
        @asynccontextmanager
        async def failing_factory(req, api_key, resumption_handle):
            raise RuntimeError("401 UNAUTHENTICATED bad key")
            yield  # pragma: no cover

        provider = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "AIzaBad"},
            session_factory=failing_factory,
        )
        req = make_open_request()
        published: list[tuple[object, ...]] = []

        async def publish(batch, commit):
            published.append(batch)
            commit()

        with pytest.raises(GeminiProviderProtocolError, match="provider_auth_failed"):
            await provider.open_session(req, publish)
        assert published == []
        assert req.session_id not in provider._sessions

    asyncio.run(run())


def test_dynamic_stream_and_utterance_ids_follow_submitted_frame() -> None:
    async def run() -> None:
        fake_session = FakeLiveSession([])

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            yield fake_session

        provider = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=20, max_reconnect_attempts=1, reconnect_backoff_base_s=0.01),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        req = make_open_request(debug_text_enabled=True)
        batches: list[tuple[object, ...]] = []

        async def publish(batch, commit):
            batches.append(batch)
            commit()

        await provider.open_session(req, publish)
        real_stream_id = uuid4()
        real_utterance_id = uuid4()
        assert real_stream_id != req.session_id
        assert real_utterance_id != req.session_id

        await provider.submit_frame(make_input_frame(req, real_stream_id, real_utterance_id, 0))
        fake_session.push(
            SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                inline_data=SimpleNamespace(data=b"\x44" * GEMINI_OUTPUT_FRAME_BYTES)
                            )
                        ]
                    ),
                    input_transcription=SimpleNamespace(text="тест"),
                    output_transcription=SimpleNamespace(text="test"),
                )
            )
        )
        for _ in range(30):
            if any(isinstance(e, ProviderAudioDelta) for b in batches for e in b):
                break
            await asyncio.sleep(0.02)

        emitted = [e for b in batches for e in b]
        audio = [e for e in emitted if isinstance(e, ProviderAudioDelta)]
        transcripts = [e for e in emitted if isinstance(e, ProviderTranscriptDelta)]
        translations = [e for e in emitted if isinstance(e, ProviderTranslationDelta)]
        assert len(audio) == 1
        assert audio[0].stream_id == real_stream_id
        assert audio[0].utterance_id == real_utterance_id
        assert transcripts[0].stream_id == real_stream_id
        assert transcripts[0].utterance_id == real_utterance_id
        assert translations[0].stream_id == real_stream_id
        assert translations[0].utterance_id == real_utterance_id

        fake_session.push(_STOP)
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

    asyncio.run(run())


def test_receiver_continues_across_multiple_turn_complete_cycles_without_reconnecting() -> None:
    async def run() -> None:
        connect_count = 0

        class MultiTurnLiveSession:
            def __init__(self) -> None:
                self._turns = [
                    [
                        SimpleNamespace(
                            server_content=SimpleNamespace(
                                model_turn=SimpleNamespace(
                                    parts=[
                                        SimpleNamespace(
                                            inline_data=SimpleNamespace(
                                                data=b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
                                            )
                                        )
                                    ]
                                ),
                                turn_complete=True,
                            )
                        )
                    ],
                    [
                        SimpleNamespace(
                            server_content=SimpleNamespace(
                                model_turn=SimpleNamespace(
                                    parts=[
                                        SimpleNamespace(
                                            inline_data=SimpleNamespace(
                                                data=b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
                                            )
                                        )
                                    ]
                                ),
                                turn_complete=True,
                            )
                        )
                    ],
                ]
                self._gate = asyncio.Event()

            async def send_realtime_input(self, *, audio) -> None:
                return None

            async def receive(self):
                if self._turns:
                    for item in self._turns.pop(0):
                        yield item
                    return
                await self._gate.wait()

            def release(self) -> None:
                self._gate.set()

        live = MultiTurnLiveSession()

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            nonlocal connect_count
            connect_count += 1
            yield live

        provider = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        req = make_open_request()
        batches: list[tuple[object, ...]] = []

        async def publish(batch, commit):
            batches.append(batch)
            commit()

        await provider.open_session(req, publish)
        for _ in range(30):
            if sum(1 for b in batches for e in b if isinstance(e, ProviderAudioDelta)) == 2:
                break
            await asyncio.sleep(0.02)

        audio = [e for b in batches for e in b if isinstance(e, ProviderAudioDelta)]
        assert len(audio) == 2
        assert connect_count == 1

        live.release()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

    asyncio.run(run())


def test_go_away_preserves_unsent_input_batch_and_reload_updates_config() -> None:
    async def run() -> None:
        observed_debug_flags: list[bool] = []
        sent_payloads: list[bytes] = []

        class CountingSession:
            def __init__(self, initial_items: list[object]) -> None:
                self._incoming = asyncio.Queue()
                for item in initial_items:
                    self._incoming.put_nowait(item)

            def push(self, item: object) -> None:
                self._incoming.put_nowait(item)

            async def send_realtime_input(self, *, audio) -> None:
                sent_payloads.append(audio.data)

            async def receive(self):
                while True:
                    item = await self._incoming.get()
                    if item is _STOP:
                        return
                    yield item

        s1 = CountingSession([])
        s2 = CountingSession([])

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            observed_debug_flags.append(req.debug_text_enabled)
            yield s1 if len(observed_debug_flags) == 1 else s2

        provider = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=100, input_idle_flush_ms=200),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        req = make_open_request(debug_text_enabled=False)
        batches: list[tuple[object, ...]] = []

        async def publish(batch, commit):
            batches.append(batch)
            commit()

        opened, _ = await provider.open_session(req, publish)
        assert opened.capabilities.cancellation is False

        stream_id = uuid4()
        utterance_id = uuid4()
        # Submit 2 frames (40ms < 100ms batch) and trigger go_away before idle flush
        await provider.submit_frame(make_input_frame(req, stream_id, utterance_id, 0))
        await provider.submit_frame(make_input_frame(req, stream_id, utterance_id, 1))
        await asyncio.sleep(0.01)
        assert sent_payloads == []
        s1.push(SimpleNamespace(go_away=SimpleNamespace(time_left="1s")))

        for _ in range(30):
            if sent_payloads and len(observed_debug_flags) >= 2:
                break
            await asyncio.sleep(0.02)

        assert observed_debug_flags[:2] == [False, False]
        assert sum(len(p) for p in sent_payloads) == GEMINI_INPUT_FRAME_BYTES * 2

        # Enabling debug text mid-session triggers config reload reconnect with updated flag
        await provider.update_debug_text(UpdateDebugText(session_id=req.session_id, enabled=True))
        for _ in range(30):
            if len(observed_debug_flags) >= 3:
                break
            await asyncio.sleep(0.02)
        assert observed_debug_flags[-1] is True

        s2.push(_STOP)
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

    asyncio.run(run())


def test_reconnect_handshake_timeout_and_resumption_failures_are_bounded() -> None:
    async def run() -> None:
        attempts = 0

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                yield FakeLiveSession(
                    [
                        SimpleNamespace(
                            session_resumption_update=SimpleNamespace(
                                new_handle="h1", resumable=True
                            )
                        ),
                        ConnectionError("drop-1"),
                    ]
                )
            elif attempts == 2:
                # Hang during reconnect handshake to test connect_timeout_s bound
                await asyncio.sleep(5.0)
                yield FakeLiveSession([])
            else:
                yield FakeLiveSession([ConnectionError("drop-final")])

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                connect_timeout_s=0.05,
                max_reconnect_attempts=2,
                reconnect_backoff_base_s=0.01,
            ),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        req = make_open_request()
        batches: list[tuple[object, ...]] = []

        async def publish(batch, commit):
            batches.append(batch)
            commit()

        await provider.open_session(req, publish)
        for _ in range(40):
            if any(isinstance(e, ProviderSessionClosed) for b in batches for e in b):
                break
            await asyncio.sleep(0.02)

        assert attempts == 3  # initial + 2 retries (max_reconnect_attempts=2)
        closed = [e for b in batches for e in b if isinstance(e, ProviderSessionClosed)]
        assert closed[0].reason is SessionCloseReason.PROVIDER_FAILURE
        await provider.wait_publications(req.session_id)

    asyncio.run(run())


def test_cancelled_open_session_and_invalid_frame_admission() -> None:
    async def run() -> None:
        gate = asyncio.Event()

        @asynccontextmanager
        async def slow_factory(req, api_key, resumption_handle):
            await gate.wait()
            yield FakeLiveSession([])

        provider = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=5.0),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=slow_factory,
        )
        req = make_open_request()

        async def publish(batch, commit):
            commit()

        open_task = asyncio.create_task(provider.open_session(req, publish))
        await asyncio.sleep(0.02)
        open_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await open_task
        assert req.session_id not in provider._sessions
        assert req.session_id not in provider._event_sequences

        # Now open cleanly and verify strict frame admission
        live = FakeLiveSession([])

        @asynccontextmanager
        async def ok_factory(req, api_key, resumption_handle):
            yield live

        provider2 = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=ok_factory,
        )
        await provider2.open_session(req, publish)
        stream_id = uuid4()
        utterance_id = uuid4()
        await provider2.submit_frame(make_input_frame(req, stream_id, utterance_id, 0))

        # Out-of-order sequence rejected
        with pytest.raises(GeminiProviderProtocolError, match="input_sequence_mismatch"):
            await provider2.submit_frame(make_input_frame(req, stream_id, utterance_id, 5))

        # Changed target language rejected
        bad_target = make_input_frame(req, stream_id, utterance_id, 1).model_copy(
            update={"target_language_code": "fr"}
        )
        with pytest.raises(GeminiProviderProtocolError, match="target_language_mismatch"):
            await provider2.submit_frame(bad_target)

        live.push(_STOP)
        await provider2.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider2.wait_publications(req.session_id)

    asyncio.run(run())


def test_config_reload_during_connect_triggers_follow_up_and_resets_cold_partial_audio() -> None:
    async def run() -> None:
        # Part 1: cold config_reload (resumption_handle is None) resets partial remainder PCM.
        cold_flags: list[bool] = []
        live_a = FakeLiveSession(
            [
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"\x11" * 500))]
                        )
                    )
                )
            ]
        )
        live_b = FakeLiveSession(
            [
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"\x22" * 960))]
                        )
                    )
                )
            ]
        )

        @asynccontextmanager
        async def cold_factory(req, api_key, resumption_handle):
            cold_flags.append(req.debug_text_enabled)
            yield live_a if len(cold_flags) == 1 else live_b

        cold_provider = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=cold_factory,
        )
        cold_req = make_open_request().model_copy(update={"debug_text_enabled": True})
        cold_batches: list[tuple[object, ...]] = []

        async def publish_cold(batch, commit):
            cold_batches.append(batch)
            commit()

        await cold_provider.open_session(cold_req, publish_cold)
        await asyncio.sleep(0.05)  # allow live_a to consume the 500-byte remainder
        await cold_provider.update_debug_text(
            UpdateDebugText(session_id=cold_req.session_id, enabled=False)
        )
        for _ in range(40):
            if any(hasattr(e, "pcm") for b in cold_batches for e in b):
                break
            await asyncio.sleep(0.02)
        assert cold_flags == [True, False]
        cold_audio = [e for b in cold_batches for e in b if hasattr(e, "pcm")]
        assert len(cold_audio) == 1
        assert cold_audio[0].pcm == b"\x22" * 960
        live_b.push(_STOP)
        await cold_provider.close_session(
            CloseProviderSession(session_id=cold_req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await cold_provider.wait_publications(cold_req.session_id)

        # Part 2: toggle arriving mid-reconnect-handshake is not lost by config_reload_event.clear().
        connect_flags: list[bool] = []
        second_connect_entered = asyncio.Event()
        release_second_connect = asyncio.Event()
        live_1 = FakeLiveSession([ConnectionError("drop-1")])
        live_2 = FakeLiveSession([])
        live_3 = FakeLiveSession([])
        sessions = [live_1, live_2, live_3]

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            connect_flags.append(req.debug_text_enabled)
            idx = len(connect_flags)
            if idx == 2:
                second_connect_entered.set()
                await release_second_connect.wait()
            yield sessions[idx - 1]

        provider = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=2.0, reconnect_backoff_base_s=0.01),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        req = make_open_request().model_copy(update={"debug_text_enabled": True})

        async def publish(batch, commit):
            commit()

        await provider.open_session(req, publish)
        await asyncio.wait_for(second_connect_entered.wait(), timeout=2.0)
        await provider.update_debug_text(UpdateDebugText(session_id=req.session_id, enabled=False))
        release_second_connect.set()

        for _ in range(50):
            if len(connect_flags) >= 3:
                break
            await asyncio.sleep(0.02)

        assert connect_flags[:3] == [True, True, False]
        live_3.push(_STOP)
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

    asyncio.run(run())


def test_close_session_interrupts_backoff_and_connecting_handshake() -> None:
    async def run() -> None:
        connect_gate = asyncio.Event()

        @asynccontextmanager
        async def hang_on_reconnect(req, api_key, resumption_handle):
            if not connect_gate.is_set():
                connect_gate.set()
                yield FakeLiveSession([ConnectionError("drop")])
            else:
                await asyncio.sleep(10.0)
                yield FakeLiveSession([])

        # Case 1: close arrives during long reconnect backoff
        provider1 = GeminiLiveProvider(
            GeminiLiveConfig(
                connect_timeout_s=10.0,
                max_reconnect_attempts=3,
                reconnect_backoff_base_s=5.0,
            ),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=hang_on_reconnect,
        )
        req1 = make_open_request()
        batches1: list[tuple[object, ...]] = []

        async def publish1(batch, commit):
            batches1.append(batch)
            commit()

        await provider1.open_session(req1, publish1)
        await asyncio.sleep(0.05)  # now sleeping in 5s backoff
        started = time.monotonic()
        await provider1.close_session(
            CloseProviderSession(session_id=req1.session_id, reason=CloseRequestReason.USER_STOP)
        )
        assert time.monotonic() - started < 0.5
        closed1 = [e for b in batches1 for e in b if isinstance(e, ProviderSessionClosed)]
        assert closed1[0].reason is SessionCloseReason.USER_STOP
        await provider1.wait_publications(req1.session_id)

        # Case 2: close arrives while reconnect ctx.__aenter__() is hanging
        first_call = True
        entered_second = asyncio.Event()

        @asynccontextmanager
        async def hang_after_first(req, api_key, resumption_handle):
            nonlocal first_call
            if first_call:
                first_call = False
                yield FakeLiveSession([ConnectionError("drop-immediately")])
            else:
                entered_second.set()
                await asyncio.sleep(10.0)
                yield FakeLiveSession([])

        provider2 = GeminiLiveProvider(
            GeminiLiveConfig(
                connect_timeout_s=10.0,
                max_reconnect_attempts=3,
                reconnect_backoff_base_s=0.01,
            ),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=hang_after_first,
        )
        req2 = make_open_request()
        batches2: list[tuple[object, ...]] = []

        async def publish2(batch, commit):
            batches2.append(batch)
            commit()

        await provider2.open_session(req2, publish2)
        await asyncio.wait_for(entered_second.wait(), timeout=2.0)
        started2 = time.monotonic()
        await provider2.close_session(
            CloseProviderSession(session_id=req2.session_id, reason=CloseRequestReason.USER_STOP)
        )
        assert time.monotonic() - started2 < 0.5
        closed2 = [e for b in batches2 for e in b if isinstance(e, ProviderSessionClosed)]
        assert closed2[0].reason is SessionCloseReason.USER_STOP
        await provider2.wait_publications(req2.session_id)

    asyncio.run(run())


def test_publication_error_and_cancelled_connect_still_cleanup_sessions() -> None:
    async def run() -> None:
        # 1. Broken publish during close must still remove session & let shutdown clean remaining ones.
        live_1 = FakeLiveSession([])
        live_2 = FakeLiveSession([])
        connect_count = 0

        @asynccontextmanager
        async def two_sessions(req, api_key, resumption_handle):
            nonlocal connect_count
            connect_count += 1
            yield live_1 if connect_count == 1 else live_2

        provider = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=two_sessions,
        )
        req1 = make_open_request()
        req2 = make_open_request()

        async def broken_publish(batch, commit):
            raise RuntimeError("provider transport is closed")

        async def ok_publish(batch, commit):
            commit()

        await provider.open_session(req1, broken_publish)
        await provider.open_session(req2, ok_publish)

        live_1.push(_STOP)
        await asyncio.sleep(0.05)
        await provider.wait_publications(req1.session_id)
        assert req1.session_id not in provider._sessions
        assert req1.session_id not in provider._event_sequences

        live_2.push(_STOP)
        await provider.shutdown()
        assert provider._sessions == {}
        assert provider._event_sequences == {}

        # 2. Cancelling runner_task during a pending __aenter__ cancels enter_task and exits cleanly.
        enter_cancelled = asyncio.Event()
        entered_gate = asyncio.Event()

        @asynccontextmanager
        async def slow_enter(req, api_key, resumption_handle):
            nonlocal enter_cancelled
            entered_gate.set()
            try:
                await asyncio.sleep(10.0)
                yield FakeLiveSession([])
            except asyncio.CancelledError:
                enter_cancelled.set()
                raise

        first = True
        in_slow = asyncio.Event()

        @asynccontextmanager
        async def drop_then_slow(req, api_key, resumption_handle):
            nonlocal first
            if first:
                first = False
                yield FakeLiveSession([ConnectionError("drop")])
            else:
                in_slow.set()
                try:
                    await asyncio.sleep(10.0)
                    yield FakeLiveSession([])
                except asyncio.CancelledError:
                    enter_cancelled.set()
                    raise

        provider_cancel = GeminiLiveProvider(
            GeminiLiveConfig(connect_timeout_s=10.0, reconnect_backoff_base_s=0.01),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=drop_then_slow,
        )
        req3 = make_open_request()
        await provider_cancel.open_session(req3, ok_publish)
        await asyncio.wait_for(in_slow.wait(), timeout=2.0)
        session = provider_cancel._sessions[req3.session_id]
        assert session.runner_task is not None
        session.runner_task.cancel()
        await asyncio.wait_for(enter_cancelled.wait(), timeout=2.0)
        await provider_cancel.wait_publications(req3.session_id)
        assert req3.session_id not in provider_cancel._sessions

    asyncio.run(run())


def test_submit_frame_and_update_debug_text_noop_after_server_close() -> None:
    async def run() -> None:
        @asynccontextmanager
        async def auth_fail_factory(req, api_key, resumption_handle):
            yield FakeLiveSession(
                [RuntimeError("401 UNAUTHENTICATED: API key invalid")]
            )

        provider = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=auth_fail_factory,
        )
        req = make_open_request()

        async def publish(batch, commit):
            commit()

        await provider.open_session(req, publish)
        session = provider._sessions[req.session_id]
        await asyncio.wait_for(session.closed_event.wait(), timeout=2.0)
        assert session.closed is True

        # While the closed session is still in the registry before wait_publications,
        # in-flight frames and debug text updates must no-op instead of raising open_session_required.
        await provider.submit_frame(make_input_frame(req, uuid4(), uuid4(), 0))
        await provider.update_debug_text(
            UpdateDebugText(session_id=req.session_id, enabled=True)
        )

        await provider.wait_publications(req.session_id)
        assert req.session_id not in provider._sessions

        with pytest.raises(GeminiProviderProtocolError, match="open_session_required"):
            await provider.submit_frame(make_input_frame(req, uuid4(), uuid4(), 0))
        with pytest.raises(GeminiProviderProtocolError, match="open_session_required"):
            await provider.update_debug_text(
                UpdateDebugText(session_id=req.session_id, enabled=True)
            )

    asyncio.run(run())


def test_mid_publish_reload_rollback_preserves_audio_sequence_continuity() -> None:
    async def run() -> None:
        msg_4_frames = SimpleNamespace(
            server_content=SimpleNamespace(
                model_turn=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            inline_data=SimpleNamespace(
                                data=b"\x11" * (4 * GEMINI_OUTPUT_FRAME_BYTES)
                            )
                        )
                    ]
                )
            )
        )
        msg_2_frames = SimpleNamespace(
            server_content=SimpleNamespace(
                model_turn=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            inline_data=SimpleNamespace(
                                data=b"\x22" * (2 * GEMINI_OUTPUT_FRAME_BYTES)
                            )
                        )
                    ]
                )
            )
        )
        live_1 = FakeLiveSession([msg_4_frames])
        live_2 = FakeLiveSession([msg_2_frames])
        connections = 0

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            nonlocal connections
            connections += 1
            yield live_1 if connections == 1 else live_2

        provider = GeminiLiveProvider(
            GeminiLiveConfig(publish_batch_frames=2),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        req = make_open_request()

        committed_audio: list[int] = []
        second_slice_entered = asyncio.Event()
        suspend_second_slice = asyncio.Event()
        second_conn_committed = asyncio.Event()
        audio_publish_calls = 0

        async def publish(batch, commit):
            nonlocal audio_publish_calls
            audio_items = [
                item for item in batch if isinstance(item, ProviderAudioDelta)
            ]
            if audio_items:
                audio_publish_calls += 1
                if audio_publish_calls == 2:
                    second_slice_entered.set()
                    await suspend_second_slice.wait()
            commit()
            for item in audio_items:
                committed_audio.append(item.sequence)
            if len(committed_audio) == 4:
                second_conn_committed.set()

        await provider.open_session(req, publish)
        await asyncio.wait_for(second_slice_entered.wait(), timeout=2.0)
        # Trigger live config reload while the second 2-frame slice is awaiting publish commit.
        await provider.update_debug_text(
            UpdateDebugText(session_id=req.session_id, enabled=True)
        )
        await asyncio.wait_for(second_conn_committed.wait(), timeout=2.0)
        assert committed_audio == [0, 1, 2, 3]

        await provider.close_session(
            CloseProviderSession(
                session_id=req.session_id,
                reason=CloseRequestReason.USER_STOP,
            )
        )
        await provider.wait_publications(req.session_id)

    asyncio.run(run())


def test_publish_closed_commit_semantics_on_cancel_and_fatal_error() -> None:
    async def run() -> None:
        # 1. Cancelling _publish_closed before commit leaves closed_published=False so
        # close_session's timeout fallback still emits CLOSE_TIMEOUT.
        live_1 = FakeLiveSession([])

        @asynccontextmanager
        async def close_factory(req, api_key, resumption_handle):
            yield live_1

        provider_1 = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=close_factory,
        )
        req_1 = make_open_request()
        closed_publish_started = asyncio.Event()
        allow_fallback_publish = asyncio.Event()
        suspend_gate = asyncio.Event()
        suspend_close = False
        closed_reasons: list[SessionCloseReason] = []

        async def gating_publish(batch, commit):
            nonlocal suspend_close
            closed_items = [
                item for item in batch if isinstance(item, ProviderSessionClosed)
            ]
            if closed_items and suspend_close:
                suspend_close = False
                closed_publish_started.set()
                await suspend_gate.wait()
            commit()
            for item in closed_items:
                closed_reasons.append(item.reason)
                if item.reason is SessionCloseReason.CLOSE_TIMEOUT:
                    allow_fallback_publish.set()

        await provider_1.open_session(req_1, gating_publish)
        session_1 = provider_1._sessions[req_1.session_id]
        suspend_close = True
        assert session_1.runner_task is not None
        # Request graceful close first, then suspend _publish_closed before commit and cancel runner_task.
        session_1.close_requested = True
        session_1.requested_close_reason = SessionCloseReason.USER_STOP
        session_1.close_requested_event.set()
        await session_1.input_queue.put(None)
        await asyncio.wait_for(closed_publish_started.wait(), timeout=2.0)
        assert session_1.closed_published is False
        session_1.runner_task.cancel()
        await asyncio.gather(session_1.runner_task, return_exceptions=True)
        await provider_1._publish_closed(session_1, SessionCloseReason.CLOSE_TIMEOUT)
        await asyncio.wait_for(allow_fallback_publish.wait(), timeout=2.0)
        assert closed_reasons == [SessionCloseReason.CLOSE_TIMEOUT]

        # 2. On fatal auth error, session.closed and session.closed_event are both set
        # at _publish_closed commit time BEFORE ctx.__aexit__ completes.
        aexit_entered = asyncio.Event()
        release_aexit = asyncio.Event()

        @asynccontextmanager
        async def slow_aexit_factory(req, api_key, resumption_handle):
            try:
                yield FakeLiveSession(
                    [RuntimeError("401 UNAUTHENTICATED: API key invalid")]
                )
            finally:
                aexit_entered.set()
                await release_aexit.wait()

        provider_2 = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=slow_aexit_factory,
        )
        req_2 = make_open_request()

        async def fast_publish(batch, commit):
            commit()

        await provider_2.open_session(req_2, fast_publish)
        session_2 = provider_2._sessions[req_2.session_id]
        await asyncio.wait_for(aexit_entered.wait(), timeout=2.0)
        await asyncio.wait_for(session_2.closed_event.wait(), timeout=2.0)
        assert session_2.closed is True
        release_aexit.set()
        await provider_2.wait_publications(req_2.session_id)

    asyncio.run(run())


def test_resumed_reload_clears_uncommitted_partial_audio_remainder() -> None:
    async def run() -> None:
        msg_1 = SimpleNamespace(
            session_resumption_update=SimpleNamespace(
                new_handle="h-res",
                resumable=True,
            ),
            server_content=SimpleNamespace(
                model_turn=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            inline_data=SimpleNamespace(
                                data=b"\x11" * (3 * GEMINI_OUTPUT_FRAME_BYTES + 480)
                            )
                        )
                    ]
                )
            ),
        )
        msg_2 = SimpleNamespace(
            server_content=SimpleNamespace(
                model_turn=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            inline_data=SimpleNamespace(
                                data=b"\x22" * GEMINI_OUTPUT_FRAME_BYTES
                            )
                        )
                    ]
                )
            )
        )
        live_1 = FakeLiveSession([msg_1])
        live_2 = FakeLiveSession([msg_2])
        handles_seen: list[str | None] = []

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            handles_seen.append(resumption_handle)
            yield live_1 if len(handles_seen) == 1 else live_2

        provider = GeminiLiveProvider(
            GeminiLiveConfig(publish_batch_frames=2),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        req = make_open_request()

        committed_frames: list[tuple[int, bytes]] = []
        second_slice_entered = asyncio.Event()
        suspend_second_slice = asyncio.Event()
        resumed_frame_committed = asyncio.Event()
        audio_publish_calls = 0

        async def publish(batch, commit):
            nonlocal audio_publish_calls
            audio_items = [
                item for item in batch if isinstance(item, ProviderAudioDelta)
            ]
            if audio_items:
                audio_publish_calls += 1
                if audio_publish_calls == 2:
                    second_slice_entered.set()
                    await suspend_second_slice.wait()
            commit()
            for item in audio_items:
                committed_frames.append((item.sequence, item.pcm))
            if len(committed_frames) == 3:
                resumed_frame_committed.set()

        await provider.open_session(req, publish)
        await asyncio.wait_for(second_slice_entered.wait(), timeout=2.0)
        await provider.update_debug_text(
            UpdateDebugText(session_id=req.session_id, enabled=True)
        )
        await asyncio.wait_for(resumed_frame_committed.wait(), timeout=2.0)

        assert handles_seen == [None, "h-res"]
        assert [seq for seq, _ in committed_frames] == [0, 1, 2]
        assert committed_frames[2][1] == b"\x22" * GEMINI_OUTPUT_FRAME_BYTES

        await provider.close_session(
            CloseProviderSession(
                session_id=req.session_id,
                reason=CloseRequestReason.USER_STOP,
            )
        )
        await provider.wait_publications(req.session_id)

    asyncio.run(run())


def test_vad_observer_observes_sent_pcm_once_on_retry_rotations_long_gaps_and_transcripts(
    tmp_path: Path,
) -> None:
    class _FixedScorer:
        def __init__(self, prob: float) -> None:
            self._prob = prob

        def score(self, input_tensor) -> float:
            return self._prob

        def reset(self) -> None:
            return None

    async def run() -> None:
        clock = [10_000_000_000]

        def now_ns() -> int:
            return clock[0]

        created: list[VadObserver] = []
        report_dir = tmp_path / "runtime"

        def make_observer(direction: str) -> VadObserver:
            obs = VadObserver(
                direction,
                environ={"XDG_RUNTIME_DIR": str(report_dir)},
                scorer_factory=lambda: _FixedScorer(0.0),
            )
            created.append(obs)
            return obs

        live_1 = FakeLiveSession([], send_error=ConnectionError("socket reset"))
        live_2 = FakeLiveSession(
            [
                # Non-empty text must be observed even when debug_text_enabled=False,
                # without retaining text or publishing transcript deltas.
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        input_transcription=SimpleNamespace(
                            text="CONFIDENTIAL_SPOKEN_PHRASE",
                            language_code="en-US",
                        )
                    )
                ),
                # Language-only / empty text must NOT count as transcript events.
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        input_transcription=SimpleNamespace(language_code="en-US")
                    )
                ),
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        input_transcription=SimpleNamespace(text="   ")
                    )
                ),
            ]
        )
        connects = 0

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            nonlocal connects
            connects += 1
            yield live_1 if connects == 1 else live_2

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                input_batch_ms=40,
                input_idle_flush_ms=50,
                reconnect_backoff_base_s=0.01,
            ),
            environ={"GEMINI_API_KEY": "AIzaSecretKey"},
            session_factory=factory,
            vad_observer_factory=make_observer,
            now_ns=now_ns,
        )
        req = make_open_request(debug_text_enabled=False)
        batches: list[tuple[object, ...]] = []

        async def publish(batch, commit):
            batches.append(batch)
            commit()

        await provider.open_session(req, publish)
        # Lazy: no observer created before audio or transcription arrives.
        assert created == []

        stream_id = uuid4()
        utterance_id = uuid4()
        # Submit 2 frames (40ms = 640 samples): live_1 fails send_realtime_input,
        # reconnects to live_2, and retries pending_input_batch once.
        f0 = make_input_frame(req, stream_id, utterance_id, 0)
        f1 = make_input_frame(req, stream_id, utterance_id, 1)
        await provider.submit_frame(f0)
        await provider.submit_frame(f1)

        for _ in range(50):
            if live_2.sent_audio and created and created[0].snapshot()["transcript_events"] == 1:
                break
            await asyncio.sleep(0.02)

        assert connects == 2
        assert live_1.sent_audio == []
        assert len(live_2.sent_audio) == 1
        assert live_2.sent_audio[0][0] == f0.pcm + f1.pcm

        # Advance clock past long-gap threshold (3s >= 2s) and send 2 more frames.
        clock[0] += 3_000_000_000
        f2 = make_input_frame(req, stream_id, utterance_id, 2)
        f3 = make_input_frame(req, stream_id, utterance_id, 3)
        await provider.submit_frame(f2)
        await provider.submit_frame(f3)

        for _ in range(50):
            if len(live_2.sent_audio) == 2:
                break
            await asyncio.sleep(0.02)

        assert live_2.sent_audio[1][0] == f2.pcm + f3.pcm

        live_2.push(_STOP)
        await provider.close_session(
            CloseProviderSession(
                session_id=req.session_id,
                reason=CloseRequestReason.USER_STOP,
            )
        )
        await provider.wait_publications(req.session_id)

        assert len(created) == 1
        assert created[0].join(timeout=3.0)
        report_file = report_dir / "translator" / "vad-microphone.json"
        raw_text = report_file.read_text(encoding="utf-8")
        assert "CONFIDENTIAL_SPOKEN_PHRASE" not in raw_text
        assert "AIzaSecretKey" not in raw_text
        assert str(req.session_id) not in raw_text

        data = json.loads(raw_text)
        # 4 frames * 320 samples = 1280 accepted (failed send was NOT double-counted).
        assert data["direction"] == "microphone"
        assert data["accepted_samples"] == 1280
        # 2 contiguous 640-sample sequences separated by long-gap reset -> 1 window (512) each.
        assert data["analysed_samples"] == 1024
        assert data["unanalysed_samples"] == 256
        assert data["discontinuities"] == 1
        assert data["transcript_events"] == 1
        assert data["transcript_in_projected_inactivity"] == 1
        # debug_text_enabled=False -> still no transcript deltas published to daemon.
        assert not any(
            isinstance(e, ProviderTranscriptDelta)
            for b in batches
            for e in b
        )

    asyncio.run(run())


def test_vad_observer_terminates_on_failed_open_auth_error_and_cancellation() -> None:
    class _ZeroScorer:
        def score(self, input_tensor) -> float:
            return 0.0

        def reset(self) -> None:
            return None

    async def run() -> None:
        # 1) Failed initial open never creates an observer.
        created_fail: list[VadObserver] = []

        @asynccontextmanager
        async def failing_factory(req, api_key, resumption_handle):
            raise RuntimeError("401 UNAUTHENTICATED")
            yield  # pragma: no cover

        provider_fail = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "AIzaBad"},
            session_factory=failing_factory,
            vad_observer_factory=lambda d: created_fail.append(
                VadObserver(d, environ={}, scorer_factory=_ZeroScorer)
            ) or created_fail[-1],
        )
        req_fail = make_open_request()

        async def publish(batch, commit):
            commit()

        with pytest.raises(GeminiProviderProtocolError, match="provider_auth_failed"):
            await provider_fail.open_session(req_fail, publish)
        assert created_fail == []

        # 2) Auth error during stream closes observer cleanly.
        created_err: list[VadObserver] = []
        live_err = FakeLiveSession([])

        @asynccontextmanager
        async def err_factory(req, api_key, resumption_handle):
            yield live_err

        provider_err = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=20),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=err_factory,
            vad_observer_factory=lambda d: created_err.append(
                VadObserver(d, environ={}, scorer_factory=_ZeroScorer)
            ) or created_err[-1],
        )
        req_err = make_open_request()
        closed_events: list[ProviderSessionClosed] = []

        async def publish_err(batch, commit):
            for e in batch:
                if isinstance(e, ProviderSessionClosed):
                    closed_events.append(e)
            commit()

        await provider_err.open_session(req_err, publish_err)
        await provider_err.submit_frame(make_input_frame(req_err, uuid4(), uuid4(), 0))
        for _ in range(30):
            if created_err:
                break
            await asyncio.sleep(0.01)
        assert len(created_err) == 1
        live_err.push(RuntimeError("401 UNAUTHENTICATED"))
        for _ in range(40):
            if closed_events:
                break
            await asyncio.sleep(0.02)
        await provider_err.wait_publications(req_err.session_id)
        assert created_err[0].join(timeout=3.0)

        # 3) Cancelled runner closes observer cleanly.
        created_cancel: list[VadObserver] = []
        live_cancel = FakeLiveSession([])

        @asynccontextmanager
        async def cancel_factory(req, api_key, resumption_handle):
            yield live_cancel

        provider_cancel = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=20),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=cancel_factory,
            vad_observer_factory=lambda d: created_cancel.append(
                VadObserver(d, environ={}, scorer_factory=_ZeroScorer)
            ) or created_cancel[-1],
        )
        req_cancel = make_open_request()
        await provider_cancel.open_session(req_cancel, publish)
        await provider_cancel.submit_frame(make_input_frame(req_cancel, uuid4(), uuid4(), 0))
        for _ in range(30):
            if created_cancel:
                break
            await asyncio.sleep(0.01)
        assert len(created_cancel) == 1
        runner = provider_cancel._require_session(req_cancel.session_id).runner_task
        assert runner is not None
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)
        await provider_cancel.wait_publications(req_cancel.session_id)
        assert created_cancel[0].join(timeout=3.0)

    asyncio.run(run())


def test_vad_observer_saturation_never_blocks_pcm_transport_and_protects_stale_publication(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        report_dir = tmp_path / "xdg"
        entered = threading.Event()
        gate = threading.Event()
        observers: list[VadObserver] = []

        class _BlockingScorer:
            def score(self, input_tensor) -> float:
                entered.set()
                gate.wait(timeout=5.0)
                return 0.9

            def reset(self) -> None:
                return None

        class _FastZeroScorer:
            def score(self, input_tensor) -> float:
                return 0.0

            def reset(self) -> None:
                return None

        def factory_obs(direction: str) -> VadObserver:
            if not observers:
                obs = VadObserver(
                    direction,
                    environ={"XDG_RUNTIME_DIR": str(report_dir)},
                    scorer_factory=_BlockingScorer,
                    max_queued_bytes=1280,
                    max_queued_items=1,
                )
            else:
                obs = VadObserver(
                    direction,
                    environ={"XDG_RUNTIME_DIR": str(report_dir)},
                    scorer_factory=_FastZeroScorer,
                )
            observers.append(obs)
            return obs

        live_1 = FakeLiveSession([])
        live_2 = FakeLiveSession([])
        sessions_iter = iter((live_1, live_2))

        @asynccontextmanager
        async def session_factory(req, api_key, resumption_handle):
            yield next(sessions_iter)

        provider = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=40, input_idle_flush_ms=50),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=session_factory,
            vad_observer_factory=factory_obs,
        )

        async def publish(batch, commit):
            commit()

        # Session 1: saturates blocked VAD observer; FakeLiveSession must receive every PCM byte unaffected.
        req1 = make_open_request()
        await provider.open_session(req1, publish)
        s1_stream, s1_utt = uuid4(), uuid4()
        sent_expected = bytearray()
        for seq in range(8):
            frame = make_input_frame(req1, s1_stream, s1_utt, seq)
            sent_expected.extend(frame.pcm)
            await provider.submit_frame(frame)

        for _ in range(50):
            if sum(len(p) for p, _ in live_1.sent_audio) == len(sent_expected):
                break
            await asyncio.sleep(0.02)
        assert b"".join(p for p, _ in live_1.sent_audio) == bytes(sent_expected)
        assert entered.wait(timeout=2.0)

        # Close Session 1 while its VAD worker is still blocked on gate.
        live_1.push(_STOP)
        await provider.close_session(
            CloseProviderSession(session_id=req1.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req1.session_id)

        # Session 2 on same direction runs, closes, and writes newer report.
        req2 = make_open_request()
        await provider.open_session(req2, publish)
        s2_stream, s2_utt = uuid4(), uuid4()
        for seq in range(2):
            await provider.submit_frame(make_input_frame(req2, s2_stream, s2_utt, seq))
        for _ in range(50):
            if len(live_2.sent_audio) == 1:
                break
            await asyncio.sleep(0.02)
        live_2.push(_STOP)
        await provider.close_session(
            CloseProviderSession(session_id=req2.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req2.session_id)

        assert len(observers) == 2
        assert observers[1].join(timeout=3.0)
        report_file = report_dir / "translator" / "vad-microphone.json"
        session2_report = json.loads(report_file.read_text(encoding="utf-8"))
        assert session2_report["accepted_samples"] == 640
        assert session2_report["projected_samples"] == 0

        # Release Session 1's blocked worker AFTER Session 2 published -> must not overwrite!
        gate.set()
        assert observers[0].join(timeout=3.0)
        assert json.loads(report_file.read_text(encoding="utf-8")) == session2_report
        assert observers[0].snapshot()["dropped_samples"] > 0

    asyncio.run(run())


def test_vad_observer_resets_on_transport_rotation_and_isolates_speaker_direction(
    tmp_path: Path,
) -> None:
    class _ZeroScorer:
        def score(self, input_tensor) -> float:
            return 0.0

        def reset(self) -> None:
            return None

    async def run() -> None:
        report_dir = tmp_path / "rt"
        observers: list[VadObserver] = []

        def make_obs(direction: str) -> VadObserver:
            obs = VadObserver(
                direction,
                environ={"XDG_RUNTIME_DIR": str(report_dir)},
                scorer_factory=_ZeroScorer,
            )
            observers.append(obs)
            return obs

        live_1 = FakeLiveSession([])
        live_2 = FakeLiveSession([])
        connects = 0

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            nonlocal connects
            connects += 1
            yield live_1 if connects == 1 else live_2

        provider = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=40, input_idle_flush_ms=50),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
            vad_observer_factory=make_obs,
        )
        req = make_open_request().model_copy(
            update={"direction_id": AudioDirection.SPEAKER}
        )

        async def publish(batch, commit):
            commit()

        await provider.open_session(req, publish)
        stream_id, utt_id = uuid4(), uuid4()
        # Send 2 frames (640 samples) before go_away transport rotation.
        await provider.submit_frame(make_input_frame(req, stream_id, utt_id, 0))
        await provider.submit_frame(make_input_frame(req, stream_id, utt_id, 1))
        for _ in range(50):
            if live_1.sent_audio:
                break
            await asyncio.sleep(0.02)
        assert len(live_1.sent_audio) == 1

        # Trigger go_away -> rotates to live_2 and resets observer continuity.
        live_1.push(SimpleNamespace(go_away=SimpleNamespace(time_left="1s")))
        live_1.push(_STOP)
        for _ in range(50):
            if connects == 2:
                break
            await asyncio.sleep(0.02)
        assert connects == 2

        await provider.submit_frame(make_input_frame(req, stream_id, utt_id, 2))
        await provider.submit_frame(make_input_frame(req, stream_id, utt_id, 3))
        for _ in range(50):
            if live_2.sent_audio:
                break
            await asyncio.sleep(0.02)
        assert len(live_2.sent_audio) == 1

        live_2.push(_STOP)
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert len(observers) == 1
        assert observers[0].join(timeout=3.0)
        report = json.loads((report_dir / "translator" / "vad-speaker.json").read_text(encoding="utf-8"))
        assert report["direction"] == "speaker"
        assert report["accepted_samples"] == 1280
        assert report["analysed_samples"] == 1024
        assert report["discontinuities"] == 1

    asyncio.run(run())


def test_vad_startup_error_cannot_interrupt_or_retry_audio() -> None:
    async def run() -> None:
        live = FakeLiveSession([])
        attempts = 0

        def unavailable(direction: str) -> VadObserver:
            nonlocal attempts
            attempts += 1
            raise RuntimeError("observer failed to start")

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            yield live

        async def publish(batch, commit):
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=20),
            environ={"GEMINI_API_KEY": "offline"},
            session_factory=factory,
            vad_observer_factory=unavailable,
        )
        req = make_open_request()
        await provider.open_session(req, publish)
        stream, turn = uuid4(), uuid4()
        frames = [make_input_frame(req, stream, turn, i) for i in range(3)]
        try:
            for frame in frames:
                await provider.submit_frame(frame)
            for _ in range(50):
                if len(live.sent_audio) == len(frames):
                    break
                await asyncio.sleep(0.01)
            assert [p[0] for p in live.sent_audio] == [f.pcm for f in frames]
            assert attempts == 1
        finally:
            await provider.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("reject", [False, True])
def test_vad_marker_during_post_gap_send_is_unclassified(tmp_path: Path, reject: bool) -> None:
    async def run() -> None:
        entered, resume, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class SlowLive(FakeLiveSession):
            async def send_realtime_input(self, *, audio) -> None:
                if len(self.sent_audio) == 2:
                    entered.set()
                    await resume.wait()
                    completed.set()
                    if reject:
                        raise RuntimeError("401 UNAUTHENTICATED")
                await super().send_realtime_input(audio=audio)

        live = SlowLive([])

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            yield live

        async def publish(batch, commit):
            commit()

        observer = VadObserver(
            "microphone", report_path=tmp_path / "report.json",
            scorer_factory=lambda: SimpleNamespace(score=lambda _: 0.0, reset=lambda: None),
        )
        provider = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=20),
            environ={"GEMINI_API_KEY": "offline"},
            session_factory=factory,
            vad_observer_factory=lambda _: observer,
        )
        req, stream, turn = make_open_request(), uuid4(), uuid4()
        try:
            await provider.open_session(req, publish)
            session = provider._require_session(req.session_id)
            async with asyncio.timeout(3):
                for i in range(2):
                    await provider.submit_frame(make_input_frame(req, stream, turn, i).model_copy(
                        update={"pcm": bytes(GEMINI_INPUT_FRAME_BYTES)}
                    ))
                while observer.snapshot()["analysed_samples"] < 512:
                    await asyncio.sleep(0.005)
                # Evict one frame before the sender can run again.
                for i in range(2, session.input_queue.maxsize + 3):
                    await provider.submit_frame(make_input_frame(req, stream, turn, i))
                await entered.wait()
                assert session.vad_gap_offsets == [0]
                live.push(SimpleNamespace(server_content=SimpleNamespace(
                    input_transcription=SimpleNamespace(text="yes")
                )))
                while not observer.snapshot()["transcript_events"]:
                    await asyncio.sleep(0.005)
                resume.set()
                await completed.wait()
        finally:
            resume.set()
            await provider.shutdown()
        assert observer.join(timeout=2)
        assert observer.snapshot()["transcript_events"] == 1
        assert observer.snapshot()["transcript_in_projected_inactivity"] == 0
        assert (len(live.sent_audio) == 2) == reject

    asyncio.run(run())


def test_vad_gap_follows_inflight_audio_on_input_queue_overflow() -> None:
    async def run() -> None:
        entered, resume = asyncio.Event(), asyncio.Event()
        events: list[int | str] = []

        class SlowLive(FakeLiveSession):
            async def send_realtime_input(self, *, audio) -> None:
                entered.set()
                await resume.wait()
                await super().send_realtime_input(audio=audio)

        live = SlowLive([])

        @asynccontextmanager
        async def factory(req, api_key, resumption_handle):
            yield live

        async def publish(batch, commit):
            commit()

        observer = SimpleNamespace(
            audio=lambda pcm: events.append(pcm[0]),
            reset=lambda: events.append("gap"),
            close=lambda: None,
        )
        provider = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=20),
            environ={"GEMINI_API_KEY": "offline"},
            session_factory=factory,
            vad_observer_factory=lambda _: observer,
        )
        req = make_open_request()
        await provider.open_session(req, publish)
        stream, turn = uuid4(), uuid4()
        capacity = provider._require_session(req.session_id).input_queue.maxsize
        try:
            for i in range(capacity + 2):
                frame = make_input_frame(req, stream, turn, i).model_copy(
                    update={"pcm": bytes([i]) * GEMINI_INPUT_FRAME_BYTES}
                )
                await provider.submit_frame(frame)
                if not i:
                    await asyncio.wait_for(entered.wait(), timeout=1)
            resume.set()
            for _ in range(50):
                if len(live.sent_audio) == capacity + 1:
                    break
                await asyncio.sleep(0.01)
            assert [x[0] for x, _ in live.sent_audio] == [0, *range(2, capacity + 2)]
            assert events == [0, "gap", *range(2, capacity + 2)]
        finally:
            resume.set()
            await provider.shutdown()

    asyncio.run(run())
