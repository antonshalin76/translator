"""Versioned provider contracts shared with the Rust daemon."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal, TypedDict
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

DEFAULT_GEMINI_MODEL_ID = "gemini-4-live-translate"
DEFAULT_VOICE_CLONE_TTS_MODEL = "gemini-3.8-flash-lite-tts"
LOCAL_QWEN3_TTS_1_7B_MODEL = "local-qwen3-tts-1.7b"
LOCAL_POCKET_TTS_MODEL = "local-pocket-tts-en"
SUPPORTED_VOICE_CLONE_TTS_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash-lite-tts",
    "gemini-3.8-flash-tts",
    LOCAL_QWEN3_TTS_1_7B_MODEL,
    LOCAL_POCKET_TTS_MODEL,
)
VoiceCloneTtsModel = Literal[
    "gemini-3.8-flash-lite-tts",
    "gemini-3.8-flash-tts",
    "local-qwen3-tts-1.7b",
    "local-pocket-tts-en",
]
LOCAL_QWEN3_SUPPORTED_TARGET_LANGUAGES: frozenset[str] = frozenset(
    {
        "en",
        "ru",
        "de",
        "es",
        "fr",
        "it",
        "pt-BR",
        "ja",
        "ko",
        "zh-Hans",
    }
)

def is_local_voice_clone_tts_model(model: str) -> bool:
    return model in (LOCAL_QWEN3_TTS_1_7B_MODEL, LOCAL_POCKET_TTS_MODEL)


def is_local_pocket_tts_model(model: str) -> bool:
    return model == LOCAL_POCKET_TTS_MODEL


def is_local_voice_clone_target_language_supported(
    model: str, target_language_code: str
) -> bool:
    if is_local_pocket_tts_model(model):
        return target_language_code == "en"
    return (
        model == LOCAL_QWEN3_TTS_1_7B_MODEL
        and target_language_code in LOCAL_QWEN3_SUPPORTED_TARGET_LANGUAGES
    )


SUPPORTED_TARGET_LANGUAGE_CODES: tuple[str, ...] = (
    "en",
    "ru",
    "de",
    "es",
    "fr",
    "it",
    "pt-BR",
    "pl",
    "uk",
    "tr",
    "zh-Hans",
    "ja",
    "ko",
    "ar",
    "hi",
    "nl",
    "sv",
    "cs",
    "he",
    "vi",
)

def validate_target_language_code(value: str) -> str:
    """Validate exact membership in the canonical Gemini Live Translate allowlist (e.g. 'en', 'pt-BR', 'zh-Hans')."""
    if not isinstance(value, str) or value not in SUPPORTED_TARGET_LANGUAGE_CODES:
        raise ValueError("unsupported BCP-47 target language code")
    return value


TargetLanguageCode = Annotated[str, AfterValidator(validate_target_language_code)]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AudioDirection(str, Enum):
    MICROPHONE = "microphone"
    SPEAKER = "speaker"


class SampleFormat(str, Enum):
    S16LE = "s16le"


class ProviderId(str, Enum):
    GEMINI = "gemini"


class SafeErrorCode(str, Enum):
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    QUEUE_OVERFLOW = "queue_overflow"
    CANCELLED = "cancelled"
    PROVIDER_AUTH_FAILED = "provider_auth_failed"
    RATE_LIMITED = "rate_limited"


SAFE_ERROR_MESSAGES: dict[SafeErrorCode, str] = {
    SafeErrorCode.PROVIDER_UNAVAILABLE: "Provider is unavailable",
    SafeErrorCode.UNSUPPORTED_LANGUAGE: "Target language is not supported",
    SafeErrorCode.QUEUE_OVERFLOW: "Provider queue limit was reached",
    SafeErrorCode.CANCELLED: "Provider operation was cancelled",
    SafeErrorCode.PROVIDER_AUTH_FAILED: "Provider authentication failed",
    SafeErrorCode.RATE_LIMITED: "Provider rate limit was reached",
}


class PcmFormat(ContractModel):
    sample_rate_hz: Literal[16000, 24000, 48000]
    channels: Literal[1, 2]
    sample_format: Literal[SampleFormat.S16LE]
    frame_duration_ms: Literal[20, 40, 60, 80, 100]


class OpenProviderSession(ContractModel):
    schema_version: Literal["translator.provider.open_session.v1"] = (
        "translator.provider.open_session.v1"
    )
    session_id: UUID
    provider_id: ProviderId
    model_id: Literal["gemini-4-live-translate"] = DEFAULT_GEMINI_MODEL_ID
    direction_id: AudioDirection
    target_language_code: TargetLanguageCode
    echo_target_language: bool = False
    requested_input_format: PcmFormat
    requested_output_format: PcmFormat
    debug_text_enabled: bool = False
    voice_clone_enabled: bool = False
    voice_clone_tts_model: VoiceCloneTtsModel = DEFAULT_VOICE_CLONE_TTS_MODEL

    @model_validator(mode="after")
    def validate_voice_clone_direction(self) -> OpenProviderSession:
        if self.voice_clone_enabled and self.direction_id is not AudioDirection.MICROPHONE:
            raise ValueError(
                "voice_clone_enabled is supported only for microphone direction"
            )
        return self


class ProviderCapabilities(ContractModel):
    audio_output: Literal[True] = True
    transcript_delta: bool
    translation_delta: bool
    cancellation: bool
    cloud_egress: bool


class ProviderSessionOpened(ContractModel):
    schema_version: Literal["translator.provider.session_opened.v1"] = (
        "translator.provider.session_opened.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    event_sequence: int = Field(ge=0)
    negotiated_input_format: PcmFormat
    negotiated_output_format: PcmFormat
    capabilities: ProviderCapabilities


class ProviderProbeRequest(ContractModel):
    schema_version: Literal["translator.provider.probe_request.v1"] = (
        "translator.provider.probe_request.v1"
    )


class ProviderProbeResponse(ContractModel):
    schema_version: Literal["translator.provider.probe_response.v1"] = (
        "translator.provider.probe_response.v1"
    )
    generation_id: UUID


class CloseRequestReason(str, Enum):
    USER_STOP = "user_stop"
    ROUTE_REMOVED = "route_removed"
    DEVICE_UNAVAILABLE = "device_unavailable"
    PROVIDER_SWITCH = "provider_switch"
    DAEMON_SHUTDOWN = "daemon_shutdown"


class SessionCloseReason(str, Enum):
    USER_STOP = "user_stop"
    ROUTE_REMOVED = "route_removed"
    DEVICE_UNAVAILABLE = "device_unavailable"
    PROVIDER_SWITCH = "provider_switch"
    DAEMON_SHUTDOWN = "daemon_shutdown"
    PROVIDER_FAILURE = "provider_failure"
    CLOSE_TIMEOUT = "close_timeout"


class CloseProviderSession(ContractModel):
    schema_version: Literal["translator.provider.close_session.v1"] = (
        "translator.provider.close_session.v1"
    )
    session_id: UUID
    reason: CloseRequestReason


class CancelReason(str, Enum):
    LATENCY_POLICY = "latency_policy"
    ROUTE_REMOVED = "route_removed"
    USER_INTERRUPT = "user_interrupt"
    QUEUE_OVERFLOW = "queue_overflow"


class CancelUtterance(ContractModel):
    schema_version: Literal["translator.provider.cancel_utterance.v1"] = (
        "translator.provider.cancel_utterance.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    utterance_id: UUID
    reason: CancelReason


class UpdateDebugText(ContractModel):
    schema_version: Literal["translator.provider.update_debug_text.v1"] = (
        "translator.provider.update_debug_text.v1"
    )
    session_id: UUID
    enabled: bool


class ProviderInputFrame(ContractModel):
    schema_version: Literal["translator.provider.input.v1"] = (
        "translator.provider.input.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    stream_id: UUID
    utterance_id: UUID
    sequence: int = Field(ge=0)
    capture_monotonic_ns: int = Field(ge=0)
    sample_rate_hz: Literal[16000, 24000, 48000]
    channels: Literal[1, 2]
    sample_format: Literal[SampleFormat.S16LE]
    frame_duration_ms: Literal[20, 40, 60, 80, 100]
    target_language_code: TargetLanguageCode
    pcm: bytes
    end_of_utterance: bool = False


class ProviderAudioDelta(ContractModel):
    schema_version: Literal["translator.provider.audio_delta.v1"] = (
        "translator.provider.audio_delta.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    stream_id: UUID
    utterance_id: UUID
    sequence: int = Field(ge=0)
    event_sequence: int = Field(ge=0)
    provider_monotonic_ns: int = Field(ge=0)
    sample_rate_hz: Literal[16000, 24000, 48000]
    channels: Literal[1, 2]
    sample_format: Literal[SampleFormat.S16LE]
    frame_duration_ms: Literal[20, 40, 60, 80, 100]
    pcm: bytes


class ProviderTranscriptDelta(ContractModel):
    schema_version: Literal["translator.provider.transcript_delta.v1"] = (
        "translator.provider.transcript_delta.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    stream_id: UUID
    utterance_id: UUID
    event_sequence: int = Field(ge=0)
    text: str
    is_final: bool


class ProviderTranslationDelta(ContractModel):
    schema_version: Literal["translator.provider.translation_delta.v1"] = (
        "translator.provider.translation_delta.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    stream_id: UUID
    utterance_id: UUID
    event_sequence: int = Field(ge=0)
    text: str
    stable_prefix: bool
    is_final: bool


class UtteranceOutcome(str, Enum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    DROPPED = "dropped"


class ProviderUtteranceFinal(ContractModel):
    schema_version: Literal["translator.provider.utterance_final.v1"] = (
        "translator.provider.utterance_final.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    stream_id: UUID
    utterance_id: UUID
    event_sequence: int = Field(ge=0)
    final_audio_sequence: int | None = Field(default=None, ge=0)
    outcome: UtteranceOutcome


class ProviderSessionClosed(ContractModel):
    schema_version: Literal["translator.provider.session_closed.v1"] = (
        "translator.provider.session_closed.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    event_sequence: int = Field(ge=0)
    reason: SessionCloseReason


class ProviderState(str, Enum):
    STARTING = "starting"
    READY = "ready"
    DEGRADED = "degraded"
    BACKPRESSURE = "backpressure"
    RESTARTING = "restarting"
    UNAVAILABLE = "unavailable"
    CLOSED = "closed"


class ModelKind(str, Enum):
    SPEECH_TO_SPEECH = "speech_to_speech"


class ModelState(str, Enum):
    NOT_LOADED = "not_loaded"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"


class ComputeDevice(str, Enum):
    CLOUD = "cloud"


class ModelHealth(ContractModel):
    kind: ModelKind
    id: str
    state: ModelState
    device: ComputeDevice | None = None
    safe_error_code: str | None = None


class ProviderQueues(ContractModel):
    provider_input_buffered_ms: int = Field(ge=0)
    provider_output_buffered_ms: int = Field(ge=0)
    queue_lag_ms: int = Field(ge=0)


class ProviderRetry(ContractModel):
    attempt: int = Field(ge=0)
    next_retry_after_ms: int = Field(ge=0)
    reason_code: str


class SafeErrorSummary(ContractModel):
    code: SafeErrorCode
    message: str
    retryable: bool

    @model_validator(mode="after")
    def validate_static_message(self) -> SafeErrorSummary:
        if self.message != SAFE_ERROR_MESSAGES[self.code]:
            raise ValueError("message must be the static message for code")
        return self


class ProviderHealth(ContractModel):
    schema_version: Literal["translator.provider.health.v1"] = (
        "translator.provider.health.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    event_sequence: int = Field(ge=0)
    provider_id: ProviderId
    provider_name: str
    state: ProviderState
    models: tuple[ModelHealth, ...]
    queues: ProviderQueues
    retry: ProviderRetry | None = None
    safe_error: SafeErrorSummary | None = None
    source_language: str | None = None


class ProviderLatency(ContractModel):
    schema_version: Literal["translator.provider.latency.v1"] = (
        "translator.provider.latency.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    stream_id: UUID
    event_sequence: int = Field(ge=0)
    utterance_id: UUID | None = None
    asr_first_text_ms: int | None = Field(default=None, ge=0)
    asr_final_text_ms: int | None = Field(default=None, ge=0)
    mt_first_text_ms: int | None = Field(default=None, ge=0)
    tts_first_audio_ms: int | None = Field(default=None, ge=0)
    provider_total_ms: int | None = Field(default=None, ge=0)


class PrivacySafeProviderError(ContractModel):
    schema_version: Literal["translator.provider.error.v1"] = (
        "translator.provider.error.v1"
    )
    session_id: UUID
    direction_id: AudioDirection
    stream_id: UUID | None = None
    utterance_id: UUID | None = None
    event_sequence: int = Field(ge=0)
    code: SafeErrorCode
    retryable: bool
    safe_message: str = Field(max_length=160)

    @model_validator(mode="after")
    def validate_static_message(self) -> PrivacySafeProviderError:
        if self.safe_message != SAFE_ERROR_MESSAGES[self.code]:
            raise ValueError("safe_message must be the static message for code")
        return self


def make_provider_error(
    *,
    session_id: UUID,
    direction_id: AudioDirection,
    event_sequence: int,
    code: SafeErrorCode,
    retryable: bool,
    stream_id: UUID | None = None,
    utterance_id: UUID | None = None,
) -> PrivacySafeProviderError:
    return PrivacySafeProviderError(
        session_id=session_id,
        direction_id=direction_id,
        event_sequence=event_sequence,
        stream_id=stream_id,
        utterance_id=utterance_id,
        code=code,
        retryable=retryable,
        safe_message=SAFE_ERROR_MESSAGES[code],
    )


class ProviderLogFields(TypedDict):
    event: Literal["provider_error"]
    code: str
    retryable: bool


def provider_log_fields(error: PrivacySafeProviderError) -> ProviderLogFields:
    """Project an error to fields permitted in normal operational logs."""
    return {
        "event": "provider_error",
        "code": error.code.value,
        "retryable": error.retryable,
    }
