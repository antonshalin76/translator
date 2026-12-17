from types import SimpleNamespace
from uuid import uuid4

import pytest

from translator_sidecar.gemini_provider import (
    GEMINI_API_VERSION,
    GEMINI_INPUT_RATE_HZ,
    GEMINI_LIVE_TRANSLATE_MODEL,
    GEMINI_OUTPUT_FRAME_BYTES,
    GEMINI_OUTPUT_RATE_HZ,
    GeminiEventMapper,
    GeminiLiveConfig,
    build_live_connect_config,
    classify_gemini_error,
    extract_resumption_handle,
    has_go_away,
)
from translator_sidecar.provider_contract import (
    AudioDirection,
    OpenProviderSession,
    PcmFormat,
    ProviderAudioDelta,
    ProviderId,
    ProviderTranscriptDelta,
    ProviderTranslationDelta,
    SafeErrorCode,
    SampleFormat,
)


def make_open_request(
    *,
    target_language_code: str = "de",
    echo_target_language: bool = True,
    debug_text_enabled: bool = False,
) -> OpenProviderSession:
    return OpenProviderSession(
        session_id=uuid4(),
        provider_id=ProviderId.GEMINI,
        model_id=GEMINI_LIVE_TRANSLATE_MODEL,
        direction_id=AudioDirection.MICROPHONE,
        target_language_code=target_language_code,
        echo_target_language=echo_target_language,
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
    )


def test_build_live_connect_config_sets_translation_and_resumption() -> None:
    req_off = make_open_request(
        target_language_code="ja",
        echo_target_language=True,
        debug_text_enabled=False,
    )
    cfg_off = build_live_connect_config(req_off, resumption_handle="handle-123")

    assert GEMINI_API_VERSION == "v1beta"
    assert cfg_off.translation_config.target_language_code == "ja"
    assert cfg_off.translation_config.echo_target_language is True
    assert cfg_off.session_resumption.handle == "handle-123"
    assert cfg_off.input_audio_transcription is not None
    assert cfg_off.output_audio_transcription is None
    assert cfg_off.speech_config is None
    speaker = req_off.model_copy(update={"direction_id": AudioDirection.SPEAKER})
    incoming = build_live_connect_config(speaker)
    assert incoming.speech_config.voice_config.prebuilt_voice_config.voice_name == "Kore"
    assert incoming.output_audio_transcription is None

    req_on = make_open_request(
        target_language_code="zh-Hans",
        echo_target_language=False,
        debug_text_enabled=True,
    )
    cfg_on = build_live_connect_config(req_on)
    assert cfg_on.input_audio_transcription is not None
    assert cfg_on.output_audio_transcription is not None


def test_config_rejects_invalid_batch_sizes() -> None:
    with pytest.raises(ValueError):
        GeminiLiveConfig(credential_env_name="")
    with pytest.raises(ValueError):
        GeminiLiveConfig(input_batch_ms=0)
    with pytest.raises(ValueError):
        GeminiLiveConfig(publish_batch_frames=0)
    with pytest.raises(ValueError):
        GeminiLiveConfig(publish_batch_frames=65)
    with pytest.raises(ValueError):
        GeminiLiveConfig(connect_timeout_s=0)


def test_event_mapper_slices_exact_24khz_frames_across_chunks() -> None:
    req = make_open_request(debug_text_enabled=False)
    stream_id = uuid4()
    utterance_id = uuid4()
    seq = iter(range(10, 100))
    mapper = GeminiEventMapper(
        req,
        next_event_sequence=lambda: next(seq),
    )

    half = b"\x11" * (GEMINI_OUTPUT_FRAME_BYTES // 2)
    full_plus_half = b"\x22" * (GEMINI_OUTPUT_FRAME_BYTES + GEMINI_OUTPUT_FRAME_BYTES // 2)

    msg1 = SimpleNamespace(
        server_content=SimpleNamespace(
            model_turn=SimpleNamespace(
                parts=[SimpleNamespace(inline_data=SimpleNamespace(data=half))]
            ),
            input_transcription=SimpleNamespace(text="secret input"),
            output_transcription=SimpleNamespace(text="secret output"),
        )
    )
    assert (
        mapper.map_message(
            msg1,
            stream_id=stream_id,
            utterance_id=utterance_id,
            debug_text_enabled=False,
            now_ns=123,
        )
        == ()
    )

    msg2 = SimpleNamespace(
        server_content=SimpleNamespace(
            model_turn=SimpleNamespace(
                parts=[SimpleNamespace(inline_data=SimpleNamespace(data=full_plus_half))]
            ),
            input_transcription=None,
            output_transcription=None,
        )
    )
    events = mapper.map_message(
        msg2,
        stream_id=stream_id,
        utterance_id=utterance_id,
        debug_text_enabled=False,
        now_ns=456,
    )
    assert len(events) == 2
    assert all(isinstance(item, ProviderAudioDelta) for item in events)
    assert events[0].stream_id == stream_id
    assert events[0].utterance_id == utterance_id
    assert events[0].sequence == 0
    assert events[1].sequence == 1
    assert events[0].pcm == half + (b"\x22" * (GEMINI_OUTPUT_FRAME_BYTES // 2))
    assert len(events[1].pcm) == GEMINI_OUTPUT_FRAME_BYTES
    assert events[0].sample_rate_hz == 24_000


def test_event_mapper_respects_debug_text_privacy_gate() -> None:
    req = make_open_request(debug_text_enabled=True)
    stream_id = uuid4()
    utterance_id = uuid4()
    seq = iter(range(1, 50))
    mapper = GeminiEventMapper(
        req,
        next_event_sequence=lambda: next(seq),
    )
    msg = SimpleNamespace(
        server_content=SimpleNamespace(
            model_turn=None,
            input_transcription=SimpleNamespace(text="Привет"),
            output_transcription=SimpleNamespace(text="Hello"),
        )
    )

    assert (
        mapper.map_message(
            msg,
            stream_id=stream_id,
            utterance_id=utterance_id,
            debug_text_enabled=False,
            now_ns=1,
        )
        == ()
    )

    events = mapper.map_message(
        msg,
        stream_id=stream_id,
        utterance_id=utterance_id,
        debug_text_enabled=True,
        now_ns=2,
    )
    assert len(events) == 2
    assert isinstance(events[0], ProviderTranscriptDelta)
    assert events[0].text == "Привет"
    assert isinstance(events[1], ProviderTranslationDelta)
    assert events[1].text == "Hello"

    final_only = SimpleNamespace(
        server_content=SimpleNamespace(
            model_turn=None,
            input_transcription=SimpleNamespace(text="", finished=True),
            output_transcription=SimpleNamespace(text=None, finished=True),
        )
    )
    final_events = mapper.map_message(
        final_only,
        stream_id=stream_id,
        utterance_id=utterance_id,
        debug_text_enabled=True,
        now_ns=3,
    )
    assert len(final_events) == 2
    assert isinstance(final_events[0], ProviderTranscriptDelta)
    assert (final_events[0].text, final_events[0].is_final) == ("", True)
    assert isinstance(final_events[1], ProviderTranslationDelta)
    assert (final_events[1].text, final_events[1].is_final) == ("", True)


def test_resumption_and_go_away_helpers_and_error_classification() -> None:
    msg = SimpleNamespace(
        session_resumption_update=SimpleNamespace(new_handle="h-99", resumable=True),
        go_away=SimpleNamespace(time_left="30s"),
    )
    assert extract_resumption_handle(msg) == "h-99"
    assert has_go_away(msg) is True

    assert classify_gemini_error(RuntimeError("401 UNAUTHENTICATED: API key invalid")) is SafeErrorCode.PROVIDER_AUTH_FAILED
    assert classify_gemini_error(RuntimeError("HTTP 403 Forbidden")) is SafeErrorCode.PROVIDER_AUTH_FAILED
    assert classify_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED quota")) is SafeErrorCode.RATE_LIMITED
    assert classify_gemini_error(RuntimeError("status=429")) is SafeErrorCode.RATE_LIMITED
    assert classify_gemini_error(RuntimeError("unsupported language code")) is SafeErrorCode.UNSUPPORTED_LANGUAGE
    assert classify_gemini_error(RuntimeError("socket reset by peer")) is SafeErrorCode.PROVIDER_UNAVAILABLE
    # Ephemeral ports and byte counts must not false-positive as 401/403/429.
    assert classify_gemini_error(RuntimeError("connection reset on port 40123")) is SafeErrorCode.PROVIDER_UNAVAILABLE
    assert classify_gemini_error(RuntimeError("truncated 1403 bytes")) is SafeErrorCode.PROVIDER_UNAVAILABLE
    assert classify_gemini_error(RuntimeError("peer 10.0.0.1:42901 closed")) is SafeErrorCode.PROVIDER_UNAVAILABLE

    class StructuredError(RuntimeError):
        def __init__(self, *, code=None, status_code=None, response=None) -> None:
            super().__init__("opaque failure")
            self.code = code
            self.status_code = status_code
            self.response = response

    assert classify_gemini_error(StructuredError(code=401)) is SafeErrorCode.PROVIDER_AUTH_FAILED
    assert classify_gemini_error(StructuredError(status_code=403)) is SafeErrorCode.PROVIDER_AUTH_FAILED
    assert classify_gemini_error(StructuredError(response=SimpleNamespace(status_code=429))) is SafeErrorCode.RATE_LIMITED
    assert (
        classify_gemini_error(
            StructuredError(code=lambda: SimpleNamespace(name="PERMISSION_DENIED"))
        )
        is SafeErrorCode.PROVIDER_AUTH_FAILED
    )
    assert (
        classify_gemini_error(
            StructuredError(code=lambda: SimpleNamespace(name="RESOURCE_EXHAUSTED"))
        )
        is SafeErrorCode.RATE_LIMITED
    )
