import json
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import ValidationError
import pytest

from translator_sidecar.provider_contract import (
    LOCAL_POCKET_TTS_MODEL,
    SAFE_ERROR_MESSAGES,
    AudioDirection,
    CloseProviderSession,
    CloseRequestReason,
    ComputeDevice,
    ModelHealth,
    ModelKind,
    ModelState,
    OpenProviderSession,
    PcmFormat,
    PrivacySafeProviderError,
    ProviderCapabilities,
    ProviderHealth,
    ProviderId,
    ProviderInputFrame,
    ProviderLatency,
    ProviderProbeRequest,
    ProviderProbeResponse,
    ProviderQueues,
    ProviderSessionClosed,
    ProviderSessionOpened,
    ProviderState,
    SafeErrorCode,
    SampleFormat,
    SessionCloseReason,
    UpdateDebugText,
    make_provider_error,
    provider_log_fields,
    validate_target_language_code,
)
from translator_sidecar.generated.translator.provider.v1 import provider_pb2


def input_pcm_format() -> PcmFormat:
    return PcmFormat(
        sample_rate_hz=16_000,
        channels=1,
        sample_format=SampleFormat.S16LE,
        frame_duration_ms=20,
    )


def output_pcm_format() -> PcmFormat:
    return PcmFormat(
        sample_rate_hz=24_000,
        channels=1,
        sample_format=SampleFormat.S16LE,
        frame_duration_ms=20,
    )


def test_target_language_code_validates_bcp47_and_rejects_invalid() -> None:
    assert validate_target_language_code("en") == "en"
    assert validate_target_language_code("pt-BR") == "pt-BR"
    assert validate_target_language_code("zh-Hans") == "zh-Hans"
    for invalid in (
        "",
        "zz",
        "zh",
        "pt",
        "zh-hans",
        "EN",
        " en ",
        "pt-br",
        "english",
        "en-us",
        "en_US",
    ):
        with pytest.raises(ValueError):
            validate_target_language_code(invalid)


def test_provider_health_matches_the_versioned_wire_shape() -> None:
    health = ProviderHealth(
        session_id=uuid4(),
        direction_id=AudioDirection.MICROPHONE,
        event_sequence=7,
        provider_id=ProviderId.GEMINI,
        provider_name="gemini-live-translate",
        state=ProviderState.READY,
        models=[
            ModelHealth(
                kind=ModelKind.SPEECH_TO_SPEECH,
                id="gemini-4-live-translate",
                state=ModelState.READY,
                device=ComputeDevice.CLOUD,
            )
        ],
        queues=ProviderQueues(
            provider_input_buffered_ms=40,
            provider_output_buffered_ms=0,
            queue_lag_ms=12,
        ),
    )

    payload = health.model_dump(mode="json")

    assert payload["schema_version"] == "translator.provider.health.v1"
    assert payload["provider_id"] == "gemini"
    assert payload["models"][0]["kind"] == "speech_to_speech"
    assert payload["models"][0]["device"] == "cloud"
    assert "pcm" not in payload
    assert "transcript" not in payload


def test_lifecycle_messages_use_distinct_versions_and_stable_identity() -> None:
    session_id = UUID("8ec8cb30-6881-4896-b413-7649b58cdfb2")
    opened_request = OpenProviderSession(
        session_id=session_id,
        provider_id=ProviderId.GEMINI,
        model_id="gemini-4-live-translate",
        direction_id=AudioDirection.MICROPHONE,
        target_language_code="en",
        echo_target_language=False,
        requested_input_format=input_pcm_format(),
        requested_output_format=output_pcm_format(),
        debug_text_enabled=False,
    )
    opened_event = ProviderSessionOpened(
        session_id=session_id,
        direction_id=AudioDirection.MICROPHONE,
        event_sequence=1,
        negotiated_input_format=input_pcm_format(),
        negotiated_output_format=output_pcm_format(),
        capabilities=ProviderCapabilities(
            audio_output=True,
            transcript_delta=False,
            translation_delta=False,
            cancellation=True,
            cloud_egress=True,
        ),
    )
    close_request = CloseProviderSession(
        session_id=session_id,
        reason=CloseRequestReason.USER_STOP,
    )
    closed_event = ProviderSessionClosed(
        session_id=session_id,
        direction_id=AudioDirection.MICROPHONE,
        event_sequence=9,
        reason=SessionCloseReason.USER_STOP,
    )

    assert opened_request.provider_id is ProviderId.GEMINI
    assert opened_event.capabilities.cloud_egress is True
    assert close_request.session_id == closed_event.session_id

    golden_path = (
        Path(__file__).resolve().parents[2]
        / "tests/contract-fixtures/open_session.json"
    )
    golden = json.loads(golden_path.read_text())
    assert opened_request.model_dump(mode="json", exclude_none=True) == golden
    with pytest.raises(ValidationError):
        OpenProviderSession.model_validate({**golden, "voice_profile": {"gender": "male"}})
    with pytest.raises(ValidationError):
        OpenProviderSession.model_validate({**golden, "model_id": "gemini-2.0-flash"})
    with pytest.raises(ValidationError):
        OpenProviderSession.model_validate(
            {**golden, "model_id": "gemini-3.5-live-translate-preview"}
        )
    with pytest.raises(ValidationError):
        OpenProviderSession.model_validate(
            {**golden, "schema_version": "translator.provider.health.v1"}
        )

    mic_cloned = OpenProviderSession.model_validate(
        {
            **golden,
            "voice_clone_enabled": True,
            "voice_clone_tts_model": "gemini-3.8-flash-tts",
        }
    )
    assert mic_cloned.voice_clone_enabled is True
    assert mic_cloned.voice_clone_tts_model == "gemini-3.8-flash-tts"

    mic_pocket = OpenProviderSession.model_validate(
        {**golden, "voice_clone_enabled": True, "voice_clone_tts_model": LOCAL_POCKET_TTS_MODEL}
    )
    assert mic_pocket.model_dump(mode="json")["voice_clone_tts_model"] == "local-pocket-tts-en"

    with pytest.raises(ValidationError):
        OpenProviderSession.model_validate(
            {**golden, "voice_clone_tts_model": "gemini-unknown-tts"}
        )
    with pytest.raises(ValidationError):
        OpenProviderSession.model_validate(
            {
                **golden,
                "direction_id": "speaker",
                "voice_clone_enabled": True,
            }
        )


def test_runtime_debug_update_and_probe_have_distinct_versioned_contracts() -> None:
    session_id = uuid4()
    generation_id = uuid4()

    update = UpdateDebugText(session_id=session_id, enabled=False)
    probe = ProviderProbeRequest()
    response = ProviderProbeResponse(generation_id=generation_id)

    assert update.model_dump(mode="json") == {
        "schema_version": "translator.provider.update_debug_text.v1",
        "session_id": str(session_id),
        "enabled": False,
    }
    assert response.model_dump(mode="json") == {
        "schema_version": "translator.provider.probe_response.v1",
        "generation_id": str(generation_id),
    }


def test_streaming_contracts_preserve_asymmetric_pcm_rates() -> None:
    session_id = uuid4()
    stream_id = uuid4()
    utterance_id = uuid4()
    input_frame = ProviderInputFrame(
        session_id=session_id,
        direction_id=AudioDirection.MICROPHONE,
        stream_id=stream_id,
        utterance_id=utterance_id,
        sequence=3,
        capture_monotonic_ns=1_000_000,
        sample_rate_hz=16_000,
        channels=1,
        sample_format=SampleFormat.S16LE,
        frame_duration_ms=20,
        target_language_code="ja",
        end_of_utterance=False,
        pcm=b"\x00\x01\x02\x03",
    )
    latency = ProviderLatency(
        session_id=session_id,
        direction_id=AudioDirection.MICROPHONE,
        stream_id=stream_id,
        event_sequence=5,
        utterance_id=utterance_id,
        tts_first_audio_ms=220,
        provider_total_ms=475,
    )

    assert input_frame.target_language_code == "ja"
    assert input_frame.model_dump(mode="json")["sample_rate_hz"] == 16_000
    assert latency.event_sequence == 5


def test_provider_error_and_safe_codes() -> None:
    error = make_provider_error(
        session_id=uuid4(),
        direction_id=AudioDirection.SPEAKER,
        event_sequence=11,
        code=SafeErrorCode.RATE_LIMITED,
        retryable=True,
    )
    fields = provider_log_fields(error)
    assert fields == {
        "event": "provider_error",
        "code": "rate_limited",
        "retryable": True,
    }
    assert SAFE_ERROR_MESSAGES[SafeErrorCode.UNSUPPORTED_LANGUAGE] == "Target language is not supported"
    assert provider_pb2.SAFE_ERROR_CODE_RATE_LIMITED == 6
    with pytest.raises(ValidationError):
        PrivacySafeProviderError.model_validate(
            {
                "schema_version": "translator.provider.error.v1",
                "session_id": str(uuid4()),
                "direction_id": "speaker",
                "event_sequence": 1,
                "code": "provider_unavailable",
                "retryable": True,
                "safe_message": "leaked text",
            }
        )
