"""Pure Google Gemini Live Translate configuration, framing, and safe error mapping."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from google.genai import types

from .provider_contract import (
    DEFAULT_GEMINI_MODEL_ID,
    OpenProviderSession,
    PcmFormat,
    ProviderAudioDelta,
    ProviderTranscriptDelta,
    ProviderTranslationDelta,
    SafeErrorCode,
    SampleFormat,
)

GEMINI_LIVE_TRANSLATE_MODEL = DEFAULT_GEMINI_MODEL_ID
GEMINI_PROVIDER_NAME = "gemini-live-translate"
GEMINI_API_VERSION = "v1beta"
GEMINI_INPUT_RATE_HZ = 16_000
GEMINI_OUTPUT_RATE_HZ = 24_000
GEMINI_FRAME_DURATION_MS = 20
GEMINI_INPUT_FRAME_BYTES = GEMINI_INPUT_RATE_HZ * 2 * GEMINI_FRAME_DURATION_MS // 1000
GEMINI_OUTPUT_FRAME_BYTES = GEMINI_OUTPUT_RATE_HZ * 2 * GEMINI_FRAME_DURATION_MS // 1000
_DEFAULT_CREDENTIAL_ENV = "GEMINI_API_KEY"

GeminiMappedEvent = (
    ProviderAudioDelta | ProviderTranscriptDelta | ProviderTranslationDelta
)


@dataclass(frozen=True, slots=True)
class GeminiLiveConfig:
    credential_env_name: str = _DEFAULT_CREDENTIAL_ENV
    model: str = GEMINI_LIVE_TRANSLATE_MODEL
    api_version: str = GEMINI_API_VERSION
    input_batch_ms: int = 100
    input_idle_flush_ms: int = 40
    publish_batch_frames: int = 16
    max_reconnect_attempts: int = 3
    reconnect_backoff_base_s: float = 0.5
    connect_timeout_s: float = 15.0

    def __post_init__(self) -> None:
        if not self.credential_env_name:
            raise ValueError("credential_env_name_required")
        if self.model != GEMINI_LIVE_TRANSLATE_MODEL:
            raise ValueError("model_must_be_pinned_gemini_live_translate")
        if not 20 <= self.input_batch_ms <= 500:
            raise ValueError("input_batch_ms must be between 20 and 500")
        if not 1 <= self.publish_batch_frames <= 32:
            raise ValueError("publish_batch_frames must be between 1 and 32")
        if self.max_reconnect_attempts < 0:
            raise ValueError("max_reconnect_attempts must be non-negative")
        if self.connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be positive")


def gemini_input_pcm_format() -> PcmFormat:
    return PcmFormat(
        sample_rate_hz=GEMINI_INPUT_RATE_HZ,
        channels=1,
        sample_format=SampleFormat.S16LE,
        frame_duration_ms=GEMINI_FRAME_DURATION_MS,
    )


def gemini_output_pcm_format() -> PcmFormat:
    return PcmFormat(
        sample_rate_hz=GEMINI_OUTPUT_RATE_HZ,
        channels=1,
        sample_format=SampleFormat.S16LE,
        frame_duration_ms=GEMINI_FRAME_DURATION_MS,
    )


def build_live_connect_config(
    request: OpenProviderSession,
    *,
    resumption_handle: str | None = None,
) -> types.LiveConnectConfig:
    resumption = (
        types.SessionResumptionConfig(handle=resumption_handle)
        if resumption_handle
        else types.SessionResumptionConfig()
    )
    transcription = (
        types.AudioTranscriptionConfig() if request.debug_text_enabled else None
    )
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        input_audio_transcription=transcription,
        output_audio_transcription=transcription,
        translation_config=types.TranslationConfig(
            target_language_code=request.target_language_code,
            echo_target_language=request.echo_target_language,
        ),
        session_resumption=resumption,
    )


def extract_resumption_handle(message: Any) -> str | None:
    update = getattr(message, "session_resumption_update", None)
    if update is None:
        return None
    handle = getattr(update, "new_handle", None)
    resumable = getattr(update, "resumable", True)
    if isinstance(handle, str) and handle.strip() and bool(resumable):
        return handle.strip()
    return None


def has_go_away(message: Any) -> bool:
    return getattr(message, "go_away", None) is not None


def classify_gemini_error(error: BaseException) -> SafeErrorCode:
    text = str(error).lower()
    if any(
        token in text
        for token in (
            "api key",
            "api_key",
            "unauthenticated",
            "permission_denied",
            "permission denied",
            "unauthorized",
            "401",
            "403",
            "provider_auth_failed",
        )
    ):
        return SafeErrorCode.PROVIDER_AUTH_FAILED
    if any(
        token in text
        for token in ("429", "rate limit", "rate_limit", "resource_exhausted", "quota")
    ):
        return SafeErrorCode.RATE_LIMITED
    if "language" in text and any(
        token in text for token in ("unsupported", "invalid", "bcp", "target_language")
    ):
        return SafeErrorCode.UNSUPPORTED_LANGUAGE
    return SafeErrorCode.PROVIDER_UNAVAILABLE


class GeminiEventMapper:
    """Slices Gemini 24 kHz audio bytes into 20 ms frames and guards debug text."""

    def __init__(
        self,
        request: OpenProviderSession,
        *,
        next_event_sequence: Callable[[], int],
    ) -> None:
        self._request = request
        self._next_event_sequence = next_event_sequence
        self._audio_sequence = 0
        self._remainder = b""

    def reset_partial_audio(self) -> None:
        self._remainder = b""

    def map_message(
        self,
        message: Any,
        *,
        stream_id: UUID,
        utterance_id: UUID,
        debug_text_enabled: bool,
        now_ns: int,
    ) -> tuple[GeminiMappedEvent, ...]:
        server_content = getattr(message, "server_content", None)
        if server_content is None:
            return ()

        events: list[GeminiMappedEvent] = []
        model_turn = getattr(server_content, "model_turn", None)
        parts = getattr(model_turn, "parts", None) if model_turn is not None else None
        if parts:
            raw_chunks: list[bytes] = []
            for part in parts:
                inline_data = getattr(part, "inline_data", None)
                data = getattr(inline_data, "data", None) if inline_data is not None else None
                if isinstance(data, (bytes, bytearray)) and data:
                    raw_chunks.append(bytes(data))
            if raw_chunks:
                combined = self._remainder + b"".join(raw_chunks)
                complete_bytes = len(combined) - (
                    len(combined) % GEMINI_OUTPUT_FRAME_BYTES
                )
                complete = combined[:complete_bytes]
                self._remainder = combined[complete_bytes:]
                for offset in range(0, len(complete), GEMINI_OUTPUT_FRAME_BYTES):
                    events.append(
                        ProviderAudioDelta(
                            session_id=self._request.session_id,
                            direction_id=self._request.direction_id,
                            stream_id=stream_id,
                            utterance_id=utterance_id,
                            sequence=self._audio_sequence,
                            event_sequence=self._next_event_sequence(),
                            provider_monotonic_ns=now_ns,
                            sample_rate_hz=GEMINI_OUTPUT_RATE_HZ,
                            channels=1,
                            sample_format=SampleFormat.S16LE,
                            frame_duration_ms=GEMINI_FRAME_DURATION_MS,
                            pcm=complete[offset : offset + GEMINI_OUTPUT_FRAME_BYTES],
                        )
                    )
                    self._audio_sequence += 1

        if debug_text_enabled:
            in_tr = getattr(server_content, "input_transcription", None)
            in_text = getattr(in_tr, "text", None) if in_tr is not None else None
            if isinstance(in_text, str) and in_text:
                events.append(
                    ProviderTranscriptDelta(
                        session_id=self._request.session_id,
                        direction_id=self._request.direction_id,
                        stream_id=stream_id,
                        utterance_id=utterance_id,
                        event_sequence=self._next_event_sequence(),
                        text=in_text,
                        is_final=bool(getattr(in_tr, "finished", False)),
                    )
                )

            out_tr = getattr(server_content, "output_transcription", None)
            out_text = getattr(out_tr, "text", None) if out_tr is not None else None
            if isinstance(out_text, str) and out_text:
                events.append(
                    ProviderTranslationDelta(
                        session_id=self._request.session_id,
                        direction_id=self._request.direction_id,
                        stream_id=stream_id,
                        utterance_id=utterance_id,
                        event_sequence=self._next_event_sequence(),
                        text=out_text,
                        stable_prefix=False,
                        is_final=bool(getattr(out_tr, "finished", False)),
                    )
                )

        return tuple(events)
