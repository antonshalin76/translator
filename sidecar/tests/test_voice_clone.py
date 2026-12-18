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
    ProviderHealth,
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
    TranslationSegmenter,
    TtsRateLimitInfo,
    VoiceCloneTtsScheduler,
    extract_output_transcription,
    open_default_tts_stream_factory,
    parse_tts_rate_limit,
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
    segmenter = TranslationSegmenter(min_chars=0, max_chars=40)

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
    assert cfg.input_audio_transcription is not None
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


def test_cloud_clone_waits_for_slow_live_deltas_but_flushes_the_sentence() -> None:
    async def run() -> None:
        done = asyncio.Event()
        pending: asyncio.Queue[str] = asyncio.Queue()

        class Live(_FakeLiveSession):
            async def receive(self) -> AsyncIterator[Any]:
                while True:
                    text = await pending.get()
                    yield SimpleNamespace(server_content=SimpleNamespace(
                        output_transcription=SimpleNamespace(text=text, finished=False)
                    ))

        @contextlib.asynccontextmanager
        async def connect(*args):
            yield Live([], keep_open_event=done)

        calls: list[str] = []

        async def synthesize(text, *args):
            calls.append(text)
            done.set()
            yield bytes(GEMINI_OUTPUT_FRAME_BYTES)

        async def publish(batch, commit):
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "test-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=connect, tts_stream_factory=synthesize,
        )
        request = _open_request()
        await provider.open_session(request, publish)
        try:
            pending.put_nowait("I")
            await asyncio.sleep(1.20)
            pending.put_nowait(" agree.")
            await asyncio.wait_for(done.wait(), timeout=1)
            assert calls == ["I agree."]
        finally:
            await provider.close_session(CloseProviderSession(
                session_id=request.session_id, reason=CloseRequestReason.USER_STOP,
            ))
            await provider.wait_publications(request.session_id)

    asyncio.run(run())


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
                    input_transcription=SimpleNamespace(text="Привет, я Антон", finished=False, language_code="ru"),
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
                voice_clone_turn_flush_ms=0,
                voice_clone_min_segment_chars=0,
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
        assert [e.source_language for e in published if isinstance(e, ProviderHealth)] == ["ru"]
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
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=60,
                voice_clone_turn_flush_ms=0,
                connect_timeout_s=2.0,
            ),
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
            "timeout": 15_000,
            "retry_options": {"attempts": 1},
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
        tts_completed = 0

        async def fake_tts_stream(text: str, tts_model: str, voice_id: str, api_key: str):
            nonlocal tts_completed
            tts_calls.append(text)
            await asyncio.sleep(0.06)
            yield b"\x55" * GEMINI_OUTPUT_FRAME_BYTES
            tts_completed += 1
            if tts_completed >= 2:
                second_tts_done.set()

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=60,
                voice_clone_turn_flush_ms=0,
                connect_timeout_s=2.0,
            ),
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
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=60,
                voice_clone_turn_flush_ms=0,
                connect_timeout_s=2.0,
            ),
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


def test_translation_segmenter_coalesces_short_sentences_and_turn_boundaries() -> None:
    segmenter = TranslationSegmenter(min_chars=80, max_chars=480)

    assert segmenter.push("Yes.") == []
    segmenter.mark_turn_boundary()
    assert segmenter.push("I agree.") == []
    segmenter.mark_turn_boundary()
    out = segmenter.push(
        "Let us continue the discussion in about five minutes after we review the notes."
    )
    assert out == [
        "Yes. I agree. Let us continue the discussion in about five minutes after we review the notes."
    ]
    assert not segmenter.has_buffered_text()


def test_tts_scheduler_paces_rpm_and_spills_over_to_companion_model() -> None:
    now_s = 100.0
    scheduler = VoiceCloneTtsScheduler(rpm_limit=9, max_wait_s=8.0, now=lambda: now_s)

    for _ in range(9):
        decision = scheduler.next_decision("gemini-3.8-flash-lite-tts")
        assert decision.action == "run"
        assert decision.model_id == "gemini-3.8-flash-lite-tts"
        scheduler.record_request(decision.model_id)

    for _ in range(9):
        decision = scheduler.next_decision("gemini-3.8-flash-lite-tts")
        assert decision.action == "run"
        assert decision.model_id == "gemini-3.8-flash-tts"
        scheduler.record_request(decision.model_id)

    now_s += 55.0
    wait_decision = scheduler.next_decision("gemini-3.8-flash-lite-tts")
    assert wait_decision.action == "wait"
    assert wait_decision.wait_s == pytest.approx(5.0)

    now_s += 5.1
    reopened = scheduler.next_decision("gemini-3.8-flash-lite-tts")
    assert reopened.action == "run"
    assert reopened.model_id == "gemini-3.8-flash-lite-tts"


def test_parse_tts_rate_limit_extracts_daily_and_retry_delay() -> None:
    daily_details = {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": "generativelanguage.googleapis.com/generate_requests_per_model_per_day",
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel",
                        }
                    ],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "76883s",
                },
            ],
        }
    }

    class _Structured429(Exception):
        def __init__(self, payload: dict[str, Any]) -> None:
            super().__init__("429 RESOURCE_EXHAUSTED")
            self.code = 429
            self.details = payload

    parsed_daily = parse_tts_rate_limit(_Structured429(daily_details))
    assert parsed_daily == TtsRateLimitInfo(is_daily=True, cooldown_s=76883.0)

    parsed_rpm = parse_tts_rate_limit(RuntimeError("429 RESOURCE_EXHAUSTED retry in 4.2s"))
    assert parsed_rpm == TtsRateLimitInfo(is_daily=False, cooldown_s=5.0)

    assert parse_tts_rate_limit(RuntimeError("401 unauthorized")) is None


def test_voice_clone_turn_coalescing_and_queue_batching_cut_tts_requests() -> None:
    async def run() -> None:
        keep_open = asyncio.Event()
        gate_first_tts = asyncio.Event()
        all_tts_done = asyncio.Event()

        class _MultiTurnSession:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                for text in ("Hi.", "Sure.", "Okay."):
                    await asyncio.sleep(0.01)
                    yield SimpleNamespace(
                        server_content=SimpleNamespace(
                            model_turn=None,
                            input_transcription=None,
                            output_transcription=SimpleNamespace(text=text, finished=True),
                            turn_complete=True,
                        )
                    )
                await asyncio.sleep(0.12)
                for chunk in (
                    "First full sentence is definitely long enough to flush immediately on its own.",
                    "Second full sentence is also long enough to queue behind the active synthesis.",
                    "Third full sentence should coalesce into the single queued follow-up call.",
                ):
                    await asyncio.sleep(0.005)
                    yield SimpleNamespace(
                        server_content=SimpleNamespace(
                            model_turn=None,
                            input_transcription=None,
                            output_transcription=SimpleNamespace(text=chunk, finished=True),
                            turn_complete=True,
                        )
                    )
                gate_first_tts.set()
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _MultiTurnSession()

        tts_calls: list[str] = []

        async def fake_tts_stream(text: str, tts_model: str, voice_id: str, api_key: str):
            tts_calls.append(text)
            if len(tts_calls) == 1:
                await asyncio.wait_for(gate_first_tts.wait(), timeout=2.0)
            yield b"\x21" * GEMINI_OUTPUT_FRAME_BYTES
            if len(tts_calls) >= 2:
                all_tts_done.set()

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=100,
                voice_clone_turn_flush_ms=60,
                voice_clone_min_segment_chars=60,
                voice_clone_max_segment_chars=400,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=fake_tts_stream,
        )
        request = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(request, publish)

        await asyncio.wait_for(all_tts_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(
                session_id=request.session_id,
                reason=CloseRequestReason.USER_STOP,
            )
        )
        await provider.wait_publications(request.session_id)

        assert len(tts_calls) == 2
        assert tts_calls[0] == "Hi. Sure. Okay."
        assert "First full sentence" in tts_calls[1]
        assert "Second full sentence" in tts_calls[1]
        assert "Third full sentence" in tts_calls[1]

    asyncio.run(run())


def test_voice_clone_429_daily_quota_fails_over_to_companion_model_and_persists_across_sessions() -> None:
    class _Daily429Error(Exception):
        def __init__(self) -> None:
            super().__init__("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel")
            self.code = 429
            self.details = {
                "error": {
                    "details": [
                        {
                            "violations": [
                                {
                                    "quotaMetric": "generativelanguage.googleapis.com/generate_requests_per_model_per_day",
                                    "quotaId": "GenerateRequestsPerDayPerProjectPerModel",
                                }
                            ]
                        },
                        {"retryDelay": "76883s"},
                    ]
                }
            }

    async def run() -> None:
        now_s = 10.0
        scheduler = VoiceCloneTtsScheduler(rpm_limit=9, max_wait_s=8.0, now=lambda: now_s)
        tts_attempts: list[tuple[str, str]] = []
        session_done = asyncio.Event()
        keep_open = asyncio.Event()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            msgs = [
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="Hello.", finished=True),
                        turn_complete=True,
                    )
                )
            ]
            yield _FakeLiveSession(msgs, keep_open_event=keep_open)

        async def failover_tts_stream(text: str, tts_model: str, voice_id: str, api_key: str):
            tts_attempts.append((tts_model, text))
            if tts_model == "gemini-3.8-flash-lite-tts":
                raise _Daily429Error()
            yield b"\x31" * GEMINI_OUTPUT_FRAME_BYTES
            session_done.set()

        published_1: list[object] = []

        async def publish_1(batch: tuple[object, ...], commit) -> None:
            published_1.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=60,
                voice_clone_turn_flush_ms=0,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=failover_tts_stream,
            tts_scheduler=scheduler,
        )

        req1 = _open_request(
            voice_clone_enabled=True,
            voice_clone_tts_model="gemini-3.8-flash-lite-tts",
        )
        await provider.open_session(req1, publish_1)
        await asyncio.wait_for(session_done.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req1.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req1.session_id)

        assert tts_attempts == [
            ("gemini-3.8-flash-lite-tts", "Hello."),
            ("gemini-3.8-flash-tts", "Hello."),
        ]
        assert any(isinstance(ev, ProviderAudioDelta) for ev in published_1)
        assert not any(isinstance(ev, PrivacySafeProviderError) for ev in published_1)

        tts_attempts.clear()
        session_done.clear()
        keep_open.clear()
        published_2: list[object] = []

        async def publish_2(batch: tuple[object, ...], commit) -> None:
            published_2.extend(batch)
            commit()

        req2 = _open_request(
            voice_clone_enabled=True,
            voice_clone_tts_model="gemini-3.8-flash-lite-tts",
        )
        await provider.open_session(req2, publish_2)
        await asyncio.wait_for(session_done.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req2.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req2.session_id)

        assert tts_attempts == [("gemini-3.8-flash-tts", "Hello.")]
        assert any(isinstance(ev, ProviderAudioDelta) for ev in published_2)

    asyncio.run(run())


def test_voice_clone_both_models_rate_limited_falls_back_to_native_audio_and_recovers() -> None:
    async def run() -> None:
        now_s = 100.0
        scheduler = VoiceCloneTtsScheduler(rpm_limit=9, max_wait_s=8.0, now=lambda: now_s)
        fallback_seen = asyncio.Event()
        native_turn_done = asyncio.Event()
        recovered_ready = asyncio.Event()
        resumed_tts_done = asyncio.Event()
        keep_open = asyncio.Event()
        native_pcm = b"\x77" * GEMINI_OUTPUT_FRAME_BYTES
        cloned_pcm = b"\x88" * GEMINI_OUTPUT_FRAME_BYTES

        class _FallbackLiveSession:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=native_pcm))]
                        ),
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="First turn.", finished=True),
                        turn_complete=True,
                    )
                )
                await asyncio.wait_for(fallback_seen.wait(), timeout=2.0)
                # Turn 2 finishes while 7s of cooldown remain (action == "wait" <= max_wait_s=8s):
                # must stay DEGRADED and NOT recover prematurely!
                nonlocal now_s
                now_s += 5.0
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=native_pcm))]
                        ),
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="Still waiting.", finished=True),
                        turn_complete=True,
                    )
                )
                # Turn 3 finishes after cooldown expires -> recovers cleanly to READY.
                now_s += 10.0
                native_turn_done.set()
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=native_pcm))]
                        ),
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="Native fallback.", finished=True),
                        turn_complete=True,
                    )
                )
                await asyncio.wait_for(recovered_ready.wait(), timeout=2.0)
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="Back on clone.", finished=True),
                        turn_complete=True,
                    )
                )
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _FallbackLiveSession()

        tts_calls: list[tuple[str, str]] = []

        async def tts_stream(text: str, tts_model: str, voice_id: str, api_key: str):
            tts_calls.append((tts_model, text))
            if now_s < 115.0:
                raise RuntimeError("429 RESOURCE_EXHAUSTED retry in 12s")
            yield cloned_pcm
            resumed_tts_done.set()

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()
            for ev in batch:
                if isinstance(ev, ProviderHealth):
                    if ev.state is ProviderState.DEGRADED:
                        fallback_seen.set()
                    elif ev.state is ProviderState.READY:
                        assert native_turn_done.is_set(), "premature recovery while in wait window"
                        recovered_ready.set()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=60,
                voice_clone_turn_flush_ms=0,
                voice_clone_max_wait_s=8.0,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=tts_stream,
            tts_scheduler=scheduler,
        )
        request = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(request, publish)

        await asyncio.wait_for(resumed_tts_done.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=request.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(request.session_id)

        degraded_events = [
            ev
            for ev in published
            if isinstance(ev, ProviderHealth) and ev.state is ProviderState.DEGRADED
        ]
        assert len(degraded_events) == 1
        assert degraded_events[0].safe_error is not None
        assert degraded_events[0].safe_error.code is SafeErrorCode.RATE_LIMITED
        assert not any(isinstance(ev, PrivacySafeProviderError) for ev in published)

        audio_events = [ev for ev in published if isinstance(ev, ProviderAudioDelta)]
        assert [ev.sequence for ev in audio_events] == list(range(len(audio_events)))
        assert any(ev.pcm == native_pcm for ev in audio_events)
        assert any(ev.pcm == cloned_pcm for ev in audio_events)
        assert tts_calls == [
            ("gemini-3.8-flash-lite-tts", "First turn."),
            ("gemini-3.8-flash-tts", "First turn."),
            ("gemini-3.8-flash-lite-tts", "Back on clone."),
        ]

    asyncio.run(run())


def test_translation_segmenter_enforces_max_chars_even_with_late_sentence_end() -> None:
    segmenter = TranslationSegmenter(min_chars=80, max_chars=480)
    text = ("word " * 100) + "end."
    segments = segmenter.push(text)
    tail = segmenter.flush()
    all_parts = segments + ([tail] if tail is not None else [])
    assert len(segments) >= 1
    assert all(len(part) <= 480 for part in all_parts)
    assert "end." in " ".join(all_parts)


def test_voice_clone_mid_stream_error_and_partial_bytes_failover() -> None:
    async def run_mid_stream_auth_error() -> None:
        keep_open = asyncio.Event()
        closed_seen = asyncio.Event()
        msgs = [
            SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=None,
                    input_transcription=None,
                    output_transcription=SimpleNamespace(text="Midstream fail.", finished=True),
                    turn_complete=True,
                )
            )
        ]

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _FakeLiveSession(msgs, keep_open_event=keep_open)

        async def failing_after_frame(text: str, tts_model: str, voice_id: str, api_key: str):
            yield b"\x12" * GEMINI_OUTPUT_FRAME_BYTES
            raise RuntimeError("401 unauthorized")

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()
            if any(isinstance(ev, ProviderSessionClosed) for ev in batch):
                closed_seen.set()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(voice_clone_idle_flush_ms=60, voice_clone_turn_flush_ms=0, connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=failing_after_frame,
        )
        req = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(req, publish)
        await asyncio.wait_for(closed_seen.wait(), timeout=2.0)
        await provider.wait_publications(req.session_id)

        errors = [ev for ev in published if isinstance(ev, PrivacySafeProviderError)]
        assert len(errors) == 1
        assert errors[0].code is SafeErrorCode.PROVIDER_AUTH_FAILED
        assert errors[0].retryable is False

    async def run_subframe_remainder_reset_on_failover() -> None:
        keep_open = asyncio.Event()
        failover_done = asyncio.Event()
        expected_frame = b"\xbb" * GEMINI_OUTPUT_FRAME_BYTES
        msgs = [
            SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=None,
                    input_transcription=None,
                    output_transcription=SimpleNamespace(text="Retry me.", finished=True),
                    turn_complete=True,
                )
            )
        ]

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _FakeLiveSession(msgs, keep_open_event=keep_open)

        async def partial_then_failover(text: str, tts_model: str, voice_id: str, api_key: str):
            if tts_model == "gemini-3.8-flash-lite-tts":
                # Emit <960 bytes (buffered in mapper._remainder) before failing 429.
                yield b"\xaa" * 100
                raise RuntimeError("429 RESOURCE_EXHAUSTED retry in 15s")
            yield expected_frame
            failover_done.set()

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(voice_clone_idle_flush_ms=60, voice_clone_turn_flush_ms=0, connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=partial_then_failover,
        )
        req = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(req, publish)
        await asyncio.wait_for(failover_done.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        audio_events = [ev for ev in published if isinstance(ev, ProviderAudioDelta)]
        assert len(audio_events) == 1
        assert audio_events[0].pcm == expected_frame

    asyncio.run(run_mid_stream_auth_error())
    asyncio.run(run_subframe_remainder_reset_on_failover())


def test_voice_clone_pre_exhausted_session_starts_degraded_and_preserves_degraded_across_go_away() -> None:
    async def run() -> None:
        scheduler = VoiceCloneTtsScheduler(rpm_limit=9, max_wait_s=8.0, now=lambda: 500.0)
        scheduler.record_rate_limit("gemini-3.8-flash-lite-tts", cooldown_s=3600.0)
        scheduler.record_rate_limit("gemini-3.8-flash-tts", cooldown_s=3600.0)

        native_pcm = b"\x66" * GEMINI_OUTPUT_FRAME_BYTES
        second_conn_audio = asyncio.Event()
        keep_open = asyncio.Event()
        conn_num = 0

        class _Conn:
            def __init__(self, msgs: list[Any], *, hold: bool) -> None:
                self._msgs = msgs
                self._hold = hold

            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                for msg in self._msgs:
                    await asyncio.sleep(0.01)
                    yield msg
                if self._hold:
                    second_conn_audio.set()
                    await keep_open.wait()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            nonlocal conn_num
            conn_num += 1
            if conn_num == 1:
                msgs = [
                    SimpleNamespace(
                        server_content=SimpleNamespace(
                            model_turn=SimpleNamespace(
                                parts=[SimpleNamespace(inline_data=SimpleNamespace(data=native_pcm))]
                            ),
                            input_transcription=None,
                            output_transcription=SimpleNamespace(text="Turn one.", finished=True),
                            turn_complete=True,
                        )
                    ),
                    SimpleNamespace(go_away=SimpleNamespace(time_left="1s")),
                ]
                yield _Conn(msgs, hold=False)
            else:
                msgs = [
                    SimpleNamespace(
                        server_content=SimpleNamespace(
                            model_turn=SimpleNamespace(
                                parts=[SimpleNamespace(inline_data=SimpleNamespace(data=native_pcm))]
                            ),
                            input_transcription=None,
                            output_transcription=SimpleNamespace(text="Turn two.", finished=True),
                            turn_complete=True,
                        )
                    )
                ]
                yield _Conn(msgs, hold=True)

        tts_called = False

        async def unused_tts_stream(text: str, tts_model: str, voice_id: str, api_key: str):
            nonlocal tts_called
            tts_called = True
            yield b""

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(voice_clone_idle_flush_ms=60, voice_clone_turn_flush_ms=0, connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=unused_tts_stream,
            tts_scheduler=scheduler,
        )
        req = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        _opened, initial_health = await provider.open_session(req, publish)
        assert initial_health.state is ProviderState.DEGRADED
        assert initial_health.safe_error is not None
        assert initial_health.safe_error.code is SafeErrorCode.RATE_LIMITED

        await asyncio.wait_for(second_conn_audio.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert tts_called is False
        audio_events = [ev for ev in published if isinstance(ev, ProviderAudioDelta)]
        assert len(audio_events) == 2
        assert all(ev.pcm == native_pcm for ev in audio_events)
        assert [ev.sequence for ev in audio_events] == [0, 1]
        published_states = [ev.state for ev in published if isinstance(ev, ProviderHealth)]
        assert ProviderState.READY not in published_states
        assert ProviderState.DEGRADED in published_states

    asyncio.run(run())


def test_voice_clone_mid_stream_429_immediately_activates_fallback_when_all_models_exhausted() -> None:
    async def run() -> None:
        scheduler = VoiceCloneTtsScheduler(rpm_limit=9, max_wait_s=8.0, now=lambda: 200.0)
        scheduler.record_rate_limit("gemini-3.8-flash-tts", cooldown_s=3600.0)

        fallback_seen = asyncio.Event()
        turn2_published = asyncio.Event()
        keep_open = asyncio.Event()
        cloned_pcm = b"\x44" * GEMINI_OUTPUT_FRAME_BYTES
        native_pcm = b"\x55" * GEMINI_OUTPUT_FRAME_BYTES

        class _MidStreamSession:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="Turn one.", finished=True),
                        turn_complete=True,
                    )
                )
                await asyncio.wait_for(fallback_seen.wait(), timeout=2.0)
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=native_pcm))]
                        ),
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="Turn two.", finished=True),
                        turn_complete=True,
                    )
                )
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _MidStreamSession()

        tts_calls: list[tuple[str, str]] = []

        async def mid_stream_429_tts(text: str, tts_model: str, voice_id: str, api_key: str):
            tts_calls.append((tts_model, text))
            yield cloned_pcm
            raise RuntimeError("429 RESOURCE_EXHAUSTED retry in 3600s")

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()
            for ev in batch:
                if isinstance(ev, ProviderHealth) and ev.state is ProviderState.DEGRADED:
                    fallback_seen.set()
                elif isinstance(ev, ProviderAudioDelta) and ev.pcm == native_pcm:
                    turn2_published.set()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(voice_clone_idle_flush_ms=60, voice_clone_turn_flush_ms=0, connect_timeout_s=2.0),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=mid_stream_429_tts,
            tts_scheduler=scheduler,
        )
        req = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(req, publish)

        await asyncio.wait_for(turn2_published.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert tts_calls == [("gemini-3.8-flash-lite-tts", "Turn one.")]
        audio_events = [ev for ev in published if isinstance(ev, ProviderAudioDelta)]
        assert [ev.pcm for ev in audio_events] == [cloned_pcm, native_pcm]
        assert [ev.sequence for ev in audio_events] == [0, 1]

    asyncio.run(run())


def test_voice_clone_local_rpm_exhaustion_switches_to_native_audio_on_next_turn_without_drop() -> None:
    async def run() -> None:
        scheduler = VoiceCloneTtsScheduler(rpm_limit=1, max_wait_s=8.0, now=lambda: 100.0)
        scheduler.record_rate_limit("gemini-3.8-flash-tts", cooldown_s=3600.0)

        turn1_audio_emitted = asyncio.Event()
        turn2_audio_emitted = asyncio.Event()
        keep_open = asyncio.Event()
        cloned_pcm = b"\x44" * GEMINI_OUTPUT_FRAME_BYTES
        native_pcm = b"\x55" * GEMINI_OUTPUT_FRAME_BYTES

        class _RpmExhaustionSession:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                # Turn 1 consumes the single RPM slot on gemini-3.8-flash-lite-tts.
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="First turn.", finished=True),
                        turn_complete=True,
                    )
                )
                await asyncio.wait_for(turn1_audio_emitted.wait(), timeout=2.0)
                await asyncio.sleep(0.02)
                # Idle resumption update must NOT trigger DEGRADED while no new turn is active.
                yield SimpleNamespace(
                    session_resumption_update=SimpleNamespace(new_handle="idle-handle"),
                    server_content=None,
                )
                assert not any(
                    isinstance(ev, ProviderHealth) and ev.state is ProviderState.DEGRADED
                    for ev in published
                )
                # Turn 2 arrives with native audio -> turn ingress must immediately activate
                # fallback and emit native_pcm without suppressing it.
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=native_pcm))]
                        ),
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="Second turn.", finished=True),
                        turn_complete=True,
                    )
                )
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _RpmExhaustionSession()

        tts_calls: list[tuple[str, str]] = []

        async def ok_tts(text: str, tts_model: str, voice_id: str, api_key: str):
            tts_calls.append((tts_model, text))
            yield cloned_pcm

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()
            for ev in batch:
                if isinstance(ev, ProviderAudioDelta):
                    if ev.pcm == cloned_pcm:
                        turn1_audio_emitted.set()
                    elif ev.pcm == native_pcm:
                        turn2_audio_emitted.set()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=60,
                voice_clone_turn_flush_ms=0,
                voice_clone_rpm_limit=1,
                voice_clone_max_wait_s=8.0,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=ok_tts,
            tts_scheduler=scheduler,
        )
        req = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(req, publish)

        await asyncio.wait_for(turn2_audio_emitted.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert tts_calls == [("gemini-3.8-flash-lite-tts", "First turn.")]
        audio_events = [ev for ev in published if isinstance(ev, ProviderAudioDelta)]
        assert [ev.pcm for ev in audio_events] == [cloned_pcm, native_pcm]
        assert [ev.sequence for ev in audio_events] == [0, 1]
        degraded = [
            ev
            for ev in published
            if isinstance(ev, ProviderHealth) and ev.state is ProviderState.DEGRADED
        ]
        assert len(degraded) == 1
        assert degraded[0].safe_error is not None
        assert degraded[0].safe_error.code is SafeErrorCode.RATE_LIMITED

    asyncio.run(run())


def test_voice_clone_rpm_exhaustion_with_stale_buffered_tail_switches_immediately_on_next_turn() -> None:
    async def run() -> None:
        scheduler = VoiceCloneTtsScheduler(rpm_limit=1, max_wait_s=8.0, now=lambda: 100.0)
        scheduler.record_rate_limit("gemini-3.8-flash-tts", cooldown_s=3600.0)

        turn1_audio_emitted = asyncio.Event()
        turn2_audio_emitted = asyncio.Event()
        keep_open = asyncio.Event()
        cloned_pcm = b"\x44" * GEMINI_OUTPUT_FRAME_BYTES
        native_pcm = b"\x55" * GEMINI_OUTPUT_FRAME_BYTES
        long_sentence = (
            "This first sentence is definitely longer than eighty characters so it flushes immediately."
        )

        class _StaleTailSession:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                # Turn 1 emits >=80 char sentence (exhausts RPM) + short <80 char tail held behind 900ms timer.
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(
                            text=f"{long_sentence} Short tail.",
                            finished=True,
                        ),
                        turn_complete=True,
                    )
                )
                await asyncio.wait_for(turn1_audio_emitted.wait(), timeout=2.0)
                await asyncio.sleep(0.02)
                # Turn 2 arrives well before 900ms while stale "Short tail." is still in segmenter:
                # fallback must still activate immediately and emit native_pcm.
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=native_pcm))]
                        ),
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="Second turn.", finished=True),
                        turn_complete=True,
                    )
                )
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _StaleTailSession()

        tts_calls: list[tuple[str, str]] = []

        async def ok_tts(text: str, tts_model: str, voice_id: str, api_key: str):
            tts_calls.append((tts_model, text))
            yield cloned_pcm

        published: list[object] = []

        async def publish(batch: tuple[object, ...], commit) -> None:
            published.extend(batch)
            commit()
            for ev in batch:
                if isinstance(ev, ProviderAudioDelta):
                    if ev.pcm == cloned_pcm:
                        turn1_audio_emitted.set()
                    elif ev.pcm == native_pcm:
                        turn2_audio_emitted.set()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=1400,
                voice_clone_turn_flush_ms=900,
                voice_clone_min_segment_chars=80,
                voice_clone_rpm_limit=1,
                voice_clone_max_wait_s=8.0,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=ok_tts,
            tts_scheduler=scheduler,
        )
        req = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(req, publish)

        await asyncio.wait_for(turn2_audio_emitted.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert tts_calls == [("gemini-3.8-flash-lite-tts", long_sentence)]
        audio_events = [ev for ev in published if isinstance(ev, ProviderAudioDelta)]
        assert [ev.pcm for ev in audio_events] == [cloned_pcm, native_pcm]
        assert [ev.sequence for ev in audio_events] == [0, 1]
        assert any(
            isinstance(ev, ProviderHealth) and ev.state is ProviderState.DEGRADED
            for ev in published
        )

    asyncio.run(run())


def test_adaptive_segmenter_flushes_short_sentences_when_idle_and_coalesces_under_pressure() -> None:
    segmenter = TranslationSegmenter(min_chars=16, max_chars=480)
    assert segmenter.push("Hi.") == []
    assert segmenter.push(" Okay, sounds good.") == ["Hi. Okay, sounds good."]
    # Under pressure (min_chars=80), short sentence waits to coalesce
    assert segmenter.push("Hi, how are you?", min_chars=80) == []
    assert (
        segmenter.push(
            " Let's keep talking until this whole segment reaches eighty characters.",
            min_chars=80,
        )
        == [
            "Hi, how are you? Let's keep talking until this whole segment reaches eighty characters."
        ]
    )

    now_s = [100.0]
    scheduler = VoiceCloneTtsScheduler(rpm_limit=4, max_wait_s=8.0, now=lambda: now_s[0])
    assert not scheduler.is_budget_pressured("gemini-3.8-flash-lite-tts")
    scheduler.record_request("gemini-3.8-flash-lite-tts")  # 1 < 4 // 2 -> not pressured
    assert not scheduler.is_budget_pressured("gemini-3.8-flash-lite-tts")

    async def run() -> None:
        keep_open = asyncio.Event()
        first_done = asyncio.Event()
        second_done = asyncio.Event()
        loop = asyncio.get_running_loop()
        first_flush_elapsed_s: list[float] = []

        class _AdaptiveSession:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                t_start = loop.time()
                # Idle + unpressured: 16-char sentence flushes immediately (request #2 -> 2 >= 4 // 2 -> now pressured!)
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(
                            text="Hi, how are you?", finished=False
                        ),
                        turn_complete=False,
                    )
                )
                await asyncio.wait_for(first_done.wait(), timeout=0.25)
                first_flush_elapsed_s.append(loop.time() - t_start)

                # Under RPM pressure (effective min_chars=80), short follow-up sentences stay buffered:
                # 1) Yield 2a must NOT flush on its own even after 60ms.
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(
                            text="First short phrase.", finished=False
                        ),
                        turn_complete=False,
                    )
                )
                await asyncio.sleep(0.06)
                assert len(tts_calls) == 1

                # 2) Yield 2b arrives with turn_complete=True (<80 chars total -> still respects 80-char
                # threshold and defers to voice_clone_turn_flush_ms=300ms instead of flushing immediately).
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(
                            text=" Second short phrase.", finished=True
                        ),
                        turn_complete=True,
                    )
                )
                await asyncio.sleep(0.06)
                assert len(tts_calls) == 1

                await asyncio.wait_for(second_done.wait(), timeout=1.0)
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _AdaptiveSession()

        tts_calls: list[str] = []

        async def ok_tts(text: str, tts_model: str, voice_id: str, api_key: str):
            tts_calls.append(text)
            yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
            if len(tts_calls) == 1:
                first_done.set()
            elif len(tts_calls) == 2:
                second_done.set()

        async def publish(batch: tuple[object, ...], commit) -> None:
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=600,
                voice_clone_turn_flush_ms=300,
                voice_clone_min_segment_chars=16,
                voice_clone_rpm_limit=4,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=ok_tts,
            tts_scheduler=scheduler,
        )
        req = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(req, publish)
        await asyncio.wait_for(second_done.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)
        assert first_flush_elapsed_s and first_flush_elapsed_s[0] < 0.25
        assert tts_calls == [
            "Hi, how are you?",
            "First short phrase. Second short phrase.",
        ]

    asyncio.run(run())


def test_open_default_tts_stream_factory_prewarms_model_nonblocking_and_cancels_on_close(
    monkeypatch,
) -> None:
    prewarm_models: list[str] = []
    prewarm_cancelled = False
    closed_called = False
    prewarm_started = asyncio.Event()

    class _FakeModels:
        async def get(self, *, model: str) -> object:
            nonlocal prewarm_cancelled
            prewarm_models.append(model)
            prewarm_started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                prewarm_cancelled = True
                raise
            return SimpleNamespace(name=model)

    class _FakeAio:
        def __init__(self) -> None:
            self.models = _FakeModels()

        async def aclose(self) -> None:
            nonlocal closed_called
            assert prewarm_cancelled
            closed_called = True

    class _FakeGenaiClient:
        def __init__(self, *, api_key: str, http_options: dict[str, object]) -> None:
            self.aio = _FakeAio()

    monkeypatch.setattr(voice_clone_tts.genai, "Client", _FakeGenaiClient)

    async def run() -> None:
        async with open_default_tts_stream_factory(
            api_key="fake-api-key",
            api_version="v1beta",
            prewarm_model="gemini-3.8-flash-lite-tts",
        ) as factory:
            assert callable(factory)
            await asyncio.wait_for(prewarm_started.wait(), timeout=1.0)
            assert not closed_called
        assert prewarm_models == ["gemini-3.8-flash-lite-tts"]
        assert prewarm_cancelled
        assert closed_called

    asyncio.run(run())

    # Failing prewarm must never bubble out or prevent normal TTS streaming.
    failed_models: list[str] = []
    failed_attempted = asyncio.Event()

    class _FailingModels:
        async def get(self, *, model: str) -> object:
            failed_models.append(model)
            failed_attempted.set()
            raise RuntimeError("transient network hiccup")

        async def generate_content_stream(self, *, model: str, contents: str, config: object):
            async def _gen():
                yield SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"\x55" * 16))]
                            )
                        )
                    ]
                )

            return _gen()

    class _FailingAio:
        def __init__(self) -> None:
            self.models = _FailingModels()

        async def aclose(self) -> None:
            return None

    class _FailingClient:
        def __init__(self, *, api_key: str, http_options: dict[str, object]) -> None:
            self.aio = _FailingAio()

    monkeypatch.setattr(voice_clone_tts.genai, "Client", _FailingClient)

    async def run_failing() -> None:
        chunks: list[bytes] = []
        async with open_default_tts_stream_factory(
            api_key="fake-api-key",
            api_version="v1beta",
            prewarm_model="gemini-3.8-flash-lite-tts",
        ) as factory:
            await asyncio.wait_for(failed_attempted.wait(), timeout=1.0)
            await asyncio.sleep(0.01)
            async for chunk in factory("Hello", "gemini-3.8-flash-lite-tts", "voice_id", "fake-api-key"):
                chunks.append(chunk)
        assert failed_models == ["gemini-3.8-flash-lite-tts"]
        assert chunks == [b"\x55" * 16]

    asyncio.run(run_failing())


def test_voice_clone_enqueue_coalesces_on_queue_full_instead_of_dropping_short_segments() -> None:
    async def run() -> None:
        keep_open = asyncio.Event()
        gate_first_tts = asyncio.Event()
        burst_enqueued = asyncio.Event()
        all_tts_done = asyncio.Event()

        labels = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
        short_burst = " ".join(f"Short clause {tag}." for tag in labels)

        class _BurstSession:
            async def send_realtime_input(self, *, audio: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[Any]:
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(
                            text="Lead sentence right now.", finished=False
                        ),
                        turn_complete=False,
                    )
                )
                await asyncio.sleep(0.02)
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(
                            text=short_burst, finished=False
                        ),
                        turn_complete=False,
                    )
                )
                burst_enqueued.set()
                await asyncio.sleep(0.02)
                gate_first_tts.set()
                await keep_open.wait()

        @contextlib.asynccontextmanager
        async def session_factory(request: OpenProviderSession, api_key: str, resumption: str | None):
            yield _BurstSession()

        tts_calls: list[str] = []

        async def ok_tts(text: str, tts_model: str, voice_id: str, api_key: str):
            tts_calls.append(text)
            if len(tts_calls) == 1:
                await asyncio.wait_for(gate_first_tts.wait(), timeout=2.0)
            yield b"\x11" * GEMINI_OUTPUT_FRAME_BYTES
            if len(tts_calls) >= 2:
                all_tts_done.set()

        async def publish(batch: tuple[object, ...], commit) -> None:
            commit()

        provider = GeminiLiveProvider(
            GeminiLiveConfig(
                voice_clone_idle_flush_ms=500,
                voice_clone_turn_flush_ms=250,
                voice_clone_min_segment_chars=16,
                voice_clone_max_coalesced_chars=600,
                voice_clone_queue_max_segments=4,
                voice_clone_rpm_limit=100,
                connect_timeout_s=2.0,
            ),
            environ={"GEMINI_API_KEY": "fake-key", "VOICE_ID": "voice_synthetic_test_id"},
            session_factory=session_factory,
            tts_stream_factory=ok_tts,
        )
        req = _open_request(voice_clone_enabled=True, debug_text_enabled=False)
        await provider.open_session(req, publish)
        await asyncio.wait_for(all_tts_done.wait(), timeout=2.0)
        keep_open.set()
        await provider.close_session(
            CloseProviderSession(session_id=req.session_id, reason=CloseRequestReason.USER_STOP)
        )
        await provider.wait_publications(req.session_id)

        assert len(tts_calls) == 2
        assert tts_calls[0] == "Lead sentence right now."
        for tag in labels:
            assert f"Short clause {tag}." in tts_calls[1]

        # Also verify genuine overflow beyond max_coalesced_chars * maxsize evicts oldest cleanly without raising.
        fake_session = SimpleNamespace(
            tts_queue=asyncio.Queue(maxsize=2),
            stream_id=uuid4(),
            utterance_id=uuid4(),
        )
        for idx in range(4):
            provider._enqueue_tts_segment(fake_session, f"{idx}-" + ("x" * 390))
        drained: list[str] = []
        while not fake_session.tts_queue.empty():
            drained.append(fake_session.tts_queue.get_nowait().text)
        assert len(drained) == 2
        assert drained[0].startswith("2-") and drained[1].startswith("3-")

    asyncio.run(run())
