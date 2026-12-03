from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from types import SimpleNamespace
from uuid import uuid4

import pytest

from translator_sidecar.gemini_provider import (
    GEMINI_INPUT_RATE_HZ,
    GEMINI_LIVE_TRANSLATE_MODEL,
    GEMINI_OUTPUT_FRAME_BYTES,
    GEMINI_OUTPUT_RATE_HZ,
    GeminiEventMapper,
    GeminiLiveConfig,
    build_live_connect_config,
)
from translator_sidecar.gemini_runtime import (
    GeminiLiveProvider,
    GeminiProviderProtocolError,
)
from translator_sidecar.provider_contract import (
    AudioDirection,
    CloseProviderSession,
    CloseRequestReason,
    OpenProviderSession,
    PcmFormat,
    PrivacySafeProviderError,
    ProviderAudioDelta,
    ProviderSessionClosed,
    ProviderState,
    ProviderTranscriptDelta,
    ProviderTranslationDelta,
    ProviderId,
    SafeErrorCode,
    SampleFormat,
    SessionCloseReason,
    UpdateDebugText,
)
from translator_sidecar import voice_clone_tts
from translator_sidecar.voice_clone_tts import (
    DEFAULT_TTS_HTTP_TIMEOUT_MS,
    TranslationSegmenter,
    extract_output_transcription,
    open_default_tts_stream_factory,
)


def _open_request(
    *,
    voice_clone_enabled: bool = True,
    voice_clone_tts_model: str = "gemini-3.8-flash-lite-tts",
    debug_text_enabled: bool = False,
) -> OpenProviderSession:
    return OpenProviderSession(
        session_id=uuid4(),
        provider_id=ProviderId.GEMINI,
        model_id=GEMINI_LIVE_TRANSLATE_MODEL,
        direction_id=AudioDirection.MICROPHONE,
        target_language_code="en",
        echo_target_language=False,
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
        debug_text_enabled=debug_text_enabled,
        voice_clone_enabled=voice_clone_enabled,
        voice_clone_tts_model=voice_clone_tts_model,
    )


def test_translation_segmenter_handles_incremental_sentences_decimals_and_caps() -> None:
    segmenter = TranslationSegmenter(max_chars=40)

    assert segmenter.push("Version 3.") == []
    assert segmenter.push("5 is ready. Next") == ["Version 3.5 is ready."]
    assert segmenter.has_buffered_text()
    assert segmenter.push(" sentence!") == ["Next sentence!"]
    assert not segmenter.has_buffered_text()

    # Safety length cap splits at whitespace / clause boundary instead of growing unbounded.
    capped = segmenter.push("This is a relatively long translated phrase without punctuation marks")
    assert len(capped) == 1
    assert len(capped[0]) <= 40
    tail = segmenter.flush()
    assert tail is not None
    assert "without punctuation marks" in (capped[0] + " " + tail)

    assert segmenter.push("Wait...\nMore.") == ["Wait...", "More."]
    assert segmenter.push("Line one\nLine two") == ["Line one"]
    assert segmenter.flush() == "Line two"
    assert segmenter.push("Hello.") == ["Hello."]
    assert segmenter.push("..") == []
    assert segmenter.push('"') == []
    assert segmenter.push("。") == []
    assert not segmenter.has_buffered_text()
    assert segmenter.flush() is None
    assert segmenter.push("Привет! 你好。") == ["Привет!", "你好。"]
    segmenter.clear()
    assert segmenter.flush() is None


def test_build_live_connect_config_enables_internal_output_transcription_for_voice_clone() -> None:
    req_private = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
    cfg = build_live_connect_config(req_private)
    assert cfg.input_audio_transcription is None
    assert cfg.output_audio_transcription is not None

    req_debug = _open_request(voice_clone_enabled=True, debug_text_enabled=True)
    cfg_debug = build_live_connect_config(req_debug)
    assert cfg_debug.input_audio_transcription is not None
    assert cfg_debug.output_audio_transcription is not None


def test_event_mapper_suppresses_audio_and_pads_tts_tail() -> None:
    req = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
    seq = iter(range(1, 50))
    mapper = GeminiEventMapper(req, next_event_sequence=lambda: next(seq))
    stream_id = uuid4()
    utterance_id = uuid4()

    msg = SimpleNamespace(
        server_content=SimpleNamespace(
            model_turn=SimpleNamespace(
                parts=[
                    SimpleNamespace(
                        inline_data=SimpleNamespace(data=b"\x11" * GEMINI_OUTPUT_FRAME_BYTES)
                    )
                ]
            ),
            input_transcription=SimpleNamespace(text="секрет"),
            output_transcription=SimpleNamespace(text="Hello.", finished=False),
        )
    )
    assert extract_output_transcription(msg) == ("Hello.", False)
    assert (
        mapper.map_message(
            msg,
            stream_id=stream_id,
            utterance_id=utterance_id,
            debug_text_enabled=False,
            now_ns=10,
            suppress_audio=True,
        )
        == ()
    )

    events = mapper.slice_pcm(
        b"\x22" * (GEMINI_OUTPUT_FRAME_BYTES + 100),
        stream_id=stream_id,
        utterance_id=utterance_id,
        now_ns=20,
        pad_final=True,
    )
    assert len(events) == 2
    assert len(events[0].pcm) == GEMINI_OUTPUT_FRAME_BYTES
    assert len(events[1].pcm) == GEMINI_OUTPUT_FRAME_BYTES
    assert events[1].pcm[:100] == b"\x22" * 100
    assert events[1].pcm[100:] == b"\x00" * (GEMINI_OUTPUT_FRAME_BYTES - 100)


class _FakeLiveSession:
    def __init__(self, messages: list[Any], *, keep_open_event: asyncio.Event) -> None:
        self._messages = messages
        self._keep_open_event = keep_open_event
        self.sent_audio: list[bytes] = []

    async def send_realtime_input(self, *, audio: Any) -> None:
        self.sent_audio.append(bytes(audio.data))

    async def receive(self) -> AsyncIterator[Any]:
        for msg in self._messages:
            await asyncio.sleep(0.01)
            yield msg
        await self._keep_open_event.wait()


def test_voice_clone_cascade_missing_voice_id_fails_closed() -> None:
    async def run() -> None:
        provider = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "fake-key"},
        )
        with pytest.raises(GeminiProviderProtocolError, match="provider_unavailable"):
            await provider.open_session(_open_request(), lambda batch, commit: commit())

    asyncio.run(run())


def test_voice_clone_cascade_streams_tts_and_enforces_privacy_and_idle_flush() -> None:
    async def run() -> None:
        keep_open = asyncio.Event()
        direct_audio_marker = b"\x99" * GEMINI_OUTPUT_FRAME_BYTES
        cloned_audio_marker = b"\x42" * GEMINI_OUTPUT_FRAME_BYTES
        messages = [
            SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                inline_data=SimpleNamespace(data=direct_audio_marker)
                            )
                        ]
                    ),
                    input_transcription=SimpleNamespace(text="Привет, я Антон", finished=False),
                    output_transcription=SimpleNamespace(text="Hi, my", finished=None),
                )
            ),
            SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=None,
                    input_transcription=None,
                    output_transcription=SimpleNamespace(text=" name is Anton.", finished=None),
                )
            ),
            # Second phrase has no trailing punctuation and relies on idle flush timer.
            SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=None,
                    input_transcription=None,
                    output_transcription=SimpleNamespace(text="Good morning", finished=None),
                )
            ),
        ]

        tts_calls: list[tuple[str, str, str]] = []
        seen_segments = asyncio.Event()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            assert build_live_connect_config(request, resumption_handle=resumption).output_audio_transcription is not None
            yield _FakeLiveSession(messages, keep_open_event=keep_open)

        async def fake_tts_stream(text: str, tts_model: str, voice_id: str, api_key: str):
            tts_calls.append((text, tts_model, voice_id))
            if len(tts_calls) >= 2:
                seen_segments.set()
            yield cloned_audio_marker + b"\x07\x08"

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=60,
                connect_timeout_s=2.0,
            ),
            environ={
                "GEMINI_API_KEY": "fake-api-key",
                "VOICE_ID": "voice_synthetic_test_id",
            },
            session_factory=session_factory,
            tts_stream_factory=fake_tts_stream,
        )

        request = _open_request(
            voice_clone_enabled=True,
            voice_clone_tts_model="gemini-3.8-flash-tts",
            debug_text_enabled=False,
        )
        opened, _health = await provider.open_session(request, publish)
        assert opened.capabilities.transcript_delta is False
        assert opened.capabilities.translation_delta is False

        await asyncio.wait_for(seen_segments.wait(), timeout=2.0)
        await asyncio.sleep(0.05)

        keep_open.set()
        await provider.close_session(
            CloseProviderSession(
                session_id=request.session_id,
                reason=CloseRequestReason.USER_STOP,
            )
        )
        await provider.wait_publications(request.session_id)

        assert tts_calls == [
            ("Hi, my name is Anton.", "gemini-3.8-flash-tts", "voice_synthetic_test_id"),
            ("Good morning", "gemini-3.8-flash-tts", "voice_synthetic_test_id"),
        ]
        # Strict privacy when debug_text_enabled=False: no transcript/translation events leaked.
        assert not any(
            isinstance(ev, (ProviderTranscriptDelta, ProviderTranslationDelta))
            for ev in published
        )
        audio_events = [ev for ev in published if isinstance(ev, ProviderAudioDelta)]
        assert len(audio_events) == 4  # 2 complete + 2 padded tail frames
        assert [ev.sequence for ev in audio_events] == [0, 1, 2, 3]
        assert audio_events[0].pcm == cloned_audio_marker
        assert all(ev.pcm != direct_audio_marker for ev in audio_events)
        assert any(isinstance(ev, ProviderSessionClosed) for ev in published)
        sequences = [getattr(ev, "event_sequence") for ev in published]
        assert sequences == sorted(sequences) and len(sequences) == len(set(sequences))

    asyncio.run(run())


def test_voice_clone_debug_text_and_tts_keep_event_sequences_monotonic() -> None:
    async def run() -> None:
        keep_open = asyncio.Event()
        tts_done = asyncio.Event()
        messages = [
            SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=None,
                    input_transcription=SimpleNamespace(text="Тест", finished=True),
                    output_transcription=SimpleNamespace(text="Test.", finished=True),
                )
            )
        ]

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _FakeLiveSession(messages, keep_open_event=keep_open)

        async def fake_tts_stream(text: str, tts_model: str, voice_id: str, api_key: str):
            yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
            tts_done.set()

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(voice_clone_idle_flush_ms=60, connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=fake_tts_stream,
        )
        request = _open_request(voice_clone_enabled=True, debug_text_enabled=True)
        await provider.open_session(request, publish)

        await asyncio.wait_for(tts_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        # Toggling debug text triggers clean reload without corrupting sequences.
        await provider.update_debug_text(
            UpdateDebugText(session_id=request.session_id, enabled=False)
        )
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(
                session_id=request.session_id,
                reason=CloseRequestReason.USER_STOP,
            )
        )
        await provider.wait_publications(request.session_id)

        assert any(isinstance(ev, ProviderTranscriptDelta) for ev in published)
        assert any(isinstance(ev, ProviderTranslationDelta) for ev in published)
        assert any(isinstance(ev, ProviderAudioDelta) for ev in published)
        sequences = [getattr(ev, "event_sequence") for ev in published]
        assert sequences == sorted(sequences) and len(sequences) == len(set(sequences))

    asyncio.run(run())


def test_open_default_tts_stream_factory_sets_timeout_and_closes_aio_client(monkeypatch) -> None:
    created: dict[str, object] = {}
    closed_called = False

    class _FakeAio:
        async def aclose(self) -> None:
            nonlocal closed_called
            closed_called = True

    class _FakeGenaiClient:
        def __init__(self, *, api_key: str, http_options: dict[str, object]) -> None:
            created["api_key"] = api_key
            created["http_options"] = http_options
            self.aio = _FakeAio()

    monkeypatch.setattr(voice_clone_tts.genai, "Client", _FakeGenaiClient)

    async def run() -> None:
        async with open_default_tts_stream_factory(
            api_key="fake-api-key",
            api_version="v1beta",
        ) as factory:
            assert callable(factory)
            assert not closed_called
        assert closed_called

    asyncio.run(run())
    assert created == {
        "api_key": "fake-api-key",
        "http_options": {
            "api_version": "v1beta",
            "timeout": DEFAULT_TTS_HTTP_TIMEOUT_MS,
        },
    }


def test_voice_clone_go_away_preserves_flushed_tts_across_reconnect() -> None:
    async def run() -> None:
        conn_index = 0
        resumption_handles: list[str | None] = []
        keep_open_conn2 = asyncio.Event()
        second_tts_done = asyncio.Event()

        class _ConnectionSession:
            def __init__(self, messages: list[Any], *, wait_event: asyncio.Event | None) -> None:
                self._messages = messages
                self._wait_event = wait_event

            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                for msg in self._messages:
                    await asyncio.sleep(0.01)
                    yield msg
                if self._wait_event is not None:
                    await self._wait_event.wait()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            nonlocal conn_index
            conn_index += 1
            resumption_handles.append(resumption)
            if conn_index == 1:
                msgs = [
                    SimpleNamespace(
                        session_resumption_update=SimpleNamespace(new_handle="resume-1"),
                        server_content=SimpleNamespace(
                            model_turn=None,
                            input_transcription=None,
                            output_transcription=SimpleNamespace(
                                text="Pending phrase before reconnect",
                                finished=False,
                            ),
                        ),
                    ),
                    SimpleNamespace(go_away=SimpleNamespace(time_left="1s")),
                ]
                yield _ConnectionSession(msgs, wait_event=None)
            else:
                msgs = [
                    SimpleNamespace(
                        server_content=SimpleNamespace(
                            model_turn=None,
                            input_transcription=None,
                            output_transcription=SimpleNamespace(
                                text="After reconnect.",
                                finished=True,
                            ),
                        )
                    )
                ]
                yield _ConnectionSession(msgs, wait_event=keep_open_conn2)

        tts_calls: list[str] = []

        async def fake_tts_stream(text: str, tts_model: str, voice_id: str, api_key: str):
            tts_calls.append(text)
            await asyncio.sleep(0.06)
            yield b"\x55" * GEMINI_OUTPUT_FRAME_BYTES
            if len(tts_calls) >= 2:
                second_tts_done.set()

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(voice_clone_idle_flush_ms=60, connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=fake_tts_stream,
        )
        request = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(request, publish)

        await asyncio.wait_for(second_tts_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open_conn2.set()
        await provider.close_session(
            CloseProviderSession(
                session_id=request.session_id,
                reason=CloseRequestReason.USER_STOP,
            )
        )
        await provider.wait_publications(request.session_id)

        assert resumption_handles == [None, "resume-1"]
        assert tts_calls == [
            "Pending phrase before reconnect",
            "After reconnect.",
        ]
        audio_events = [ev for ev in published if isinstance(ev, ProviderAudioDelta)]
        assert len(audio_events) == 2
        assert [ev.sequence for ev in audio_events] == [0, 1]
        health_states = [ev.state for ev in published if hasattr(ev, "state")]
        assert ProviderState.RESTARTING in health_states
        assert ProviderState.READY in health_states
        sequences = [getattr(ev, "event_sequence") for ev in published]
        assert sequences == sorted(sequences) and len(sequences) == len(set(sequences))

    asyncio.run(run())


def test_voice_clone_tts_error_propagates_and_closes_session() -> None:
    async def run() -> None:
        keep_open = asyncio.Event()
        messages = [
            SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=None,
                    input_transcription=None,
                    output_transcription=SimpleNamespace(text="Hello.", finished=True),
                )
            )
        ]

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _FakeLiveSession(messages, keep_open_event=keep_open)

        async def failing_tts_stream(text: str, tts_model: str, voice_id: str, api_key: str):
            raise RuntimeError("401 unauthorized")
            yield b""

        published: list[object] = []
        closed_seen = asyncio.Event()

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()
            if any(isinstance(ev, ProviderSessionClosed) for ev in batch):
                closed_seen.set()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(voice_clone_idle_flush_ms=60, connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=failing_tts_stream,
        )
        request = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(request, publish)

        await asyncio.wait_for(closed_seen.wait(), timeout=2.0)
        await provider.wait_publications(request.session_id)

        errors = [ev for ev in published if isinstance(ev, PrivacySafeProviderError)]
        assert len(errors) == 1
        assert errors[0].code is SafeErrorCode.PROVIDER_AUTH_FAILED
        assert errors[0].retryable is False
        closed = [ev for ev in published if isinstance(ev, ProviderSessionClosed)]
        assert len(closed) == 1
        assert closed[0].reason is SessionCloseReason.PROVIDER_FAILURE
        assert not any(isinstance(ev, ProviderAudioDelta) for ev in published)

    asyncio.run(run())
