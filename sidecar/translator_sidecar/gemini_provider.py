"""Pure Google Gemini Live Translate configuration, framing, and safe error mapping."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from google.genai import types
from langcodes import Language, tag_is_valid

from .provider_contract import (
    DEFAULT_GEMINI_MODEL_ID,
    AudioDirection,
    OpenProviderSession,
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
_DEFAULT_VOICE_ID_ENV = "VOICE_ID"

GeminiMappedEvent = (
    ProviderAudioDelta | ProviderTranscriptDelta | ProviderTranslationDelta
)


@dataclass(frozen=True, slots=True)
class GeminiLiveConfig:
    credential_env_name: str = _DEFAULT_CREDENTIAL_ENV
    voice_clone_env_name: str = _DEFAULT_VOICE_ID_ENV
    api_version: str = GEMINI_API_VERSION
    input_batch_ms: int = 20
    input_idle_flush_ms: int = 20
    voice_clone_idle_flush_ms: int | None = None
    voice_clone_turn_flush_ms: int = 250
    voice_clone_min_segment_chars: int = 16
    voice_clone_max_segment_chars: int = 480
    voice_clone_max_coalesced_chars: int = 600
    voice_clone_rpm_limit: int = 9
    voice_clone_max_wait_s: float = 8.0
    voice_clone_queue_max_segments: int = 8
    publish_batch_frames: int = 16
    max_reconnect_attempts: int = 3
    reconnect_backoff_base_s: float = 0.5
    connect_timeout_s: float = 15.0

    def __post_init__(self) -> None:
        if not self.credential_env_name:
            raise ValueError("credential_env_name_required")
        if not self.voice_clone_env_name:
            raise ValueError("voice_clone_env_name_required")
        if not 20 <= self.input_batch_ms <= 500:
            raise ValueError("input_batch_ms must be between 20 and 500")
        if self.voice_clone_idle_flush_ms is not None and not 50 <= self.voice_clone_idle_flush_ms <= 10000:
            raise ValueError("voice_clone_idle_flush_ms must be between 50 and 10000")
        if not 0 <= self.voice_clone_turn_flush_ms <= 10000:
            raise ValueError("voice_clone_turn_flush_ms must be between 0 and 10000")
        if not 20 <= self.voice_clone_max_segment_chars <= 2000:
            raise ValueError("voice_clone_max_segment_chars must be between 20 and 2000")
        if not 0 <= self.voice_clone_min_segment_chars <= self.voice_clone_max_segment_chars:
            raise ValueError("voice_clone_min_segment_chars must be between 0 and voice_clone_max_segment_chars")
        if not 40 <= self.voice_clone_max_coalesced_chars <= 4000:
            raise ValueError("voice_clone_max_coalesced_chars must be between 40 and 4000")
        if not 1 <= self.voice_clone_rpm_limit <= 100:
            raise ValueError("voice_clone_rpm_limit must be between 1 and 100")
        if not 0.0 <= self.voice_clone_max_wait_s <= 60.0:
            raise ValueError("voice_clone_max_wait_s must be between 0.0 and 60.0")
        if not 1 <= self.voice_clone_queue_max_segments <= 64:
            raise ValueError("voice_clone_queue_max_segments must be between 1 and 64")
        if not 1 <= self.publish_batch_frames <= 32:
            raise ValueError("publish_batch_frames must be between 1 and 32")
        if self.max_reconnect_attempts < 0:
            raise ValueError("max_reconnect_attempts must be non-negative")
        if self.connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be positive")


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
    output_transcription = (
        types.AudioTranscriptionConfig()
        if (request.debug_text_enabled or request.voice_clone_enabled)
        else None
    )
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        # Omit the voice on the microphone to preserve Live Translate's instant matching.
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore")
            )
        ) if request.direction_id is AudioDirection.SPEAKER else None,
        # Gemini includes the detected language only with input transcription.
        # The mapper still gates all text on debug_text_enabled.
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=output_transcription,
        translation_config=types.TranslationConfig(
            target_language_code=request.target_language_code,
            echo_target_language=request.echo_target_language,
        ),
        session_resumption=resumption,
    )


def extract_source_language(server_content: Any) -> str | None:
    transcript = getattr(server_content, "input_transcription", None)
    tag = getattr(transcript, "language_code", None)
    if not isinstance(tag, str) or len(tag) > 63 or not tag_is_valid(tag):
        return None
    code = Language.get(tag).language
    if not code or not re.fullmatch(r"[a-z]{2,3}", code) or code in {"und", "mul", "zxx"}:
        return None
    return code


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


_AUTH_STATUS_RE = re.compile(r"\b(?:401|403)\b")
_RATE_LIMIT_STATUS_RE = re.compile(r"\b429\b")
_AUTH_STATUS_NAMES = frozenset(
    {"UNAUTHENTICATED", "PERMISSION_DENIED", "UNAUTHORIZED", "FORBIDDEN"}
)
_RATE_LIMIT_STATUS_NAMES = frozenset(
    {"RESOURCE_EXHAUSTED", "TOO_MANY_REQUESTS"}
)


def _extract_error_codes(error: BaseException) -> tuple[set[int], set[str]]:
    numeric_codes: set[int] = set()
    named_codes: set[str] = set()
    candidates: list[Any] = [error]
    response = getattr(error, "response", None)
    if response is not None:
        candidates.append(response)

    for candidate in candidates:
        for attr in ("code", "status_code", "status"):
            raw = getattr(candidate, attr, None)
            if callable(raw):
                with contextlib.suppress(Exception):
                    raw = raw()
            if raw is None:
                continue
            if isinstance(raw, int) and not isinstance(raw, bool):
                numeric_codes.add(raw)
                continue
            if isinstance(raw, str):
                named_codes.add(raw.strip().upper())
                continue
            name = getattr(raw, "name", None)
            if isinstance(name, str):
                named_codes.add(name.strip().upper())
            value = getattr(raw, "value", None)
            if isinstance(value, int) and not isinstance(value, bool):
                numeric_codes.add(value)
    return numeric_codes, named_codes


def classify_gemini_error(error: BaseException) -> SafeErrorCode:
    numeric_codes, named_codes = _extract_error_codes(error)
    if not numeric_codes.isdisjoint({401, 403}) or not named_codes.isdisjoint(
        _AUTH_STATUS_NAMES
    ):
        return SafeErrorCode.PROVIDER_AUTH_FAILED
    if 429 in numeric_codes or not named_codes.isdisjoint(_RATE_LIMIT_STATUS_NAMES):
        return SafeErrorCode.RATE_LIMITED

    text = str(error).lower()
    if _AUTH_STATUS_RE.search(text) is not None or any(
        token in text
        for token in (
            "api key",
            "api_key",
            "unauthenticated",
            "permission_denied",
            "permission denied",
            "unauthorized",
            "provider_auth_failed",
        )
    ):
        return SafeErrorCode.PROVIDER_AUTH_FAILED
    if _RATE_LIMIT_STATUS_RE.search(text) is not None or any(
        token in text
        for token in ("rate limit", "rate_limit", "resource_exhausted", "quota")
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

    def rollback_audio_sequence(self, next_sequence: int) -> None:
        if next_sequence != self._audio_sequence:
            self._remainder = b""
        self._audio_sequence = next_sequence

    def slice_pcm(
        self,
        raw_pcm: bytes,
        *,
        stream_id: UUID,
        utterance_id: UUID,
        now_ns: int,
        pad_final: bool = False,
    ) -> tuple[ProviderAudioDelta, ...]:
        combined = self._remainder + raw_pcm
        complete_bytes = len(combined) - (
            len(combined) % GEMINI_OUTPUT_FRAME_BYTES
        )
        complete = combined[:complete_bytes]
        self._remainder = combined[complete_bytes:]
        frames = [complete]
        if pad_final and self._remainder:
            pad_len = GEMINI_OUTPUT_FRAME_BYTES - len(self._remainder)
            frames.append(self._remainder + (b"\x00" * pad_len))
            self._remainder = b""
        events: list[ProviderAudioDelta] = []
        for block in frames:
            for offset in range(0, len(block), GEMINI_OUTPUT_FRAME_BYTES):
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
                        pcm=block[offset : offset + GEMINI_OUTPUT_FRAME_BYTES],
                    )
                )
                self._audio_sequence += 1
        return tuple(events)

    def map_message(
        self,
        message: Any,
        *,
        stream_id: UUID,
        utterance_id: UUID,
        debug_text_enabled: bool,
        now_ns: int,
        suppress_audio: bool = False,
    ) -> tuple[GeminiMappedEvent, ...]:
        server_content = getattr(message, "server_content", None)
        if server_content is None:
            return ()

        events: list[GeminiMappedEvent] = []
        if not suppress_audio:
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
                    events.extend(
                        self.slice_pcm(
                            b"".join(raw_chunks),
                            stream_id=stream_id,
                            utterance_id=utterance_id,
                            now_ns=now_ns,
                        )
                    )

        if debug_text_enabled:
            in_tr = getattr(server_content, "input_transcription", None)
            if in_tr is not None:
                in_text = getattr(in_tr, "text", None)
                in_finished = bool(getattr(in_tr, "finished", False))
                if (isinstance(in_text, str) and in_text) or in_finished:
                    events.append(
                        ProviderTranscriptDelta(
                            session_id=self._request.session_id,
                            direction_id=self._request.direction_id,
                            stream_id=stream_id,
                            utterance_id=utterance_id,
                            event_sequence=self._next_event_sequence(),
                            text=in_text if isinstance(in_text, str) else "",
                            is_final=in_finished,
                        )
                    )

            out_tr = getattr(server_content, "output_transcription", None)
            if out_tr is not None:
                out_text = getattr(out_tr, "text", None)
                out_finished = bool(getattr(out_tr, "finished", False))
                if (isinstance(out_text, str) and out_text) or out_finished:
                    events.append(
                        ProviderTranslationDelta(
                            session_id=self._request.session_id,
                            direction_id=self._request.direction_id,
                            stream_id=stream_id,
                            utterance_id=utterance_id,
                            event_sequence=self._next_event_sequence(),
                            text=out_text if isinstance(out_text, str) else "",
                            stable_prefix=False,
                            is_final=out_finished,
                        )
                    )

        return tuple(events)
