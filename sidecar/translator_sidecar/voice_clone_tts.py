"""Translation text segmentation and Gemini Voice Replication streaming TTS helpers."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal

from google import genai
from google.genai import types

from .gemini_provider import classify_gemini_error
from .provider_contract import SafeErrorCode

_SENTENCE_ENDINGS = frozenset(".!?。！？")
_CLOSING_PUNCTUATION = frozenset(".!?。！？\"')]}»”’")
_CLAUSE_BREAK_CHARS = frozenset(",;:—–")
_CJK_CLAUSE_BREAK_CHARS = frozenset("、，；：")
_CLAUSE_SEPARATORS = (",", ";", ":", "—", "–", "、", "，", "；", "：", " ")
DEFAULT_TTS_HTTP_TIMEOUT_MS = 15_000
DEFAULT_SEGMENT_MIN_CHARS = 16
LOCAL_CLAUSE_MIN_CHARS = 36
CLOUD_CLAUSE_MIN_CHARS = 56
COALESCED_SEGMENT_MIN_CHARS = 80
DEFAULT_SEGMENT_MAX_CHARS = 480
DEFAULT_TTS_RPM_LIMIT = 9
DEFAULT_TTS_MAX_WAIT_S = 8.0
DEFAULT_TTS_MAX_COALESCED_CHARS = 600
_RPM_WINDOW_S = 60.0
_COMPANION_TTS_MODEL: dict[str, str] = {
    "gemini-3.8-flash-lite-tts": "gemini-3.8-flash-tts",
    "gemini-3.8-flash-tts": "gemini-3.8-flash-lite-tts",
}
_RETRY_HMS_RE = re.compile(
    r"retry\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


def _has_speakable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def coalesce_tts_text(
    existing: str,
    extra: str,
    *,
    max_chars: int = DEFAULT_TTS_MAX_COALESCED_CHARS,
) -> str | None:
    """Merge extra speakable text into existing text when within max_chars."""
    left = existing.strip()
    right = extra.strip()
    if not _has_speakable_text(right):
        return left or None
    if not left:
        return right
    separator = "" if right[0] in _CLOSING_PUNCTUATION else " "
    combined = f"{left}{separator}{right}"
    if len(combined) > max_chars:
        return None
    return combined


@dataclass(frozen=True, slots=True)
class TtsRateLimitInfo:
    is_daily: bool
    cooldown_s: float


def _walk_details(node: Any) -> tuple[float | None, bool]:
    delay_s: float | None = None
    is_daily = False
    stack: list[Any] = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                lower_key = str(key).lower()
                if lower_key == "retrydelay" and isinstance(value, str):
                    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)s\s*", value, re.IGNORECASE)
                    if match is not None:
                        parsed = float(match.group(1))
                        delay_s = parsed if delay_s is None else max(delay_s, parsed)
                elif lower_key in {"quotametric", "quotaid"} and isinstance(value, str):
                    lower_val = value.lower()
                    if "per_day" in lower_val or "perday" in lower_val:
                        is_daily = True
                if isinstance(value, (dict, list, tuple)):
                    stack.append(value)
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return delay_s, is_daily


def _parse_retry_delay_seconds(error_text: str) -> float | None:
    hms = _RETRY_HMS_RE.search(error_text)
    if hms is not None:
        hours = int(hms.group(1) or 0)
        minutes = int(hms.group(2) or 0)
        seconds = float(hms.group(3))
        return hours * 3600.0 + minutes * 60.0 + seconds
    return None


def parse_tts_rate_limit(error: BaseException) -> TtsRateLimitInfo | None:
    """Classify a rate-limit exception and extract its cooldown window."""
    if classify_gemini_error(error) is not SafeErrorCode.RATE_LIMITED:
        return None
    details = getattr(error, "details", None)
    structured_delay, structured_daily = _walk_details(details) if details is not None else (None, False)
    error_text = str(error)
    lower_text = error_text.lower()
    is_daily = structured_daily or any(
        marker in lower_text for marker in ("per_day", "perday", "per day")
    )
    delay_s = structured_delay if structured_delay is not None else _parse_retry_delay_seconds(error_text)
    if delay_s is not None:
        cooldown_s = min(86_400.0, max(5.0, delay_s))
    else:
        cooldown_s = 3_600.0 if is_daily else 15.0
    return TtsRateLimitInfo(is_daily=is_daily, cooldown_s=cooldown_s)


@dataclass(frozen=True, slots=True)
class TtsScheduleDecision:
    action: Literal["run", "wait", "fallback"]
    model_id: str | None = None
    wait_s: float = 0.0


class VoiceCloneTtsScheduler:
    """Provider-scoped TTS rate pacer, cooldown tracker, and dual-model failover."""

    def __init__(
        self,
        *,
        rpm_limit: int = DEFAULT_TTS_RPM_LIMIT,
        max_wait_s: float = DEFAULT_TTS_MAX_WAIT_S,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        if rpm_limit < 1:
            raise ValueError("rpm_limit must be at least 1")
        if max_wait_s < 0:
            raise ValueError("max_wait_s must be non-negative")
        self._rpm_limit = rpm_limit
        self._max_wait_s = max_wait_s
        self._now = now
        self._request_times: dict[str, deque[float]] = {}
        self._cooldown_until: dict[str, float] = {}

    @staticmethod
    def candidate_models(primary_model: str) -> tuple[str, ...]:
        companion = _COMPANION_TTS_MODEL.get(primary_model)
        if companion and companion != primary_model:
            return (primary_model, companion)
        return (primary_model,)

    def _model_wait_s(self, model_id: str, current: float) -> float:
        wait_s = 0.0
        cooldown_until = self._cooldown_until.get(model_id, 0.0)
        if cooldown_until > current:
            wait_s = max(wait_s, cooldown_until - current)
        window = self._request_times.get(model_id)
        if window is not None:
            cutoff = current - _RPM_WINDOW_S
            while window and window[0] <= cutoff:
                window.popleft()
            if len(window) >= self._rpm_limit:
                rpm_wait = (window[0] + _RPM_WINDOW_S) - current
                wait_s = max(wait_s, rpm_wait)
        return max(0.0, wait_s)

    def next_decision(
        self,
        primary_model: str,
        *,
        exclude: set[str] | None = None,
    ) -> TtsScheduleDecision:
        current = self._now()
        best_wait_model: str | None = None
        best_wait_s: float | None = None
        for model_id in self.candidate_models(primary_model):
            if exclude and model_id in exclude:
                continue
            wait_s = self._model_wait_s(model_id, current)
            if wait_s == 0.0:
                return TtsScheduleDecision(action="run", model_id=model_id, wait_s=0.0)
            if best_wait_s is None or wait_s < best_wait_s:
                best_wait_s = wait_s
                best_wait_model = model_id
        if best_wait_model is not None and best_wait_s is not None and best_wait_s <= self._max_wait_s:
            return TtsScheduleDecision(action="wait", model_id=best_wait_model, wait_s=best_wait_s)
        return TtsScheduleDecision(action="fallback")

    def record_request(self, model_id: str) -> None:
        current = self._now()
        window = self._request_times.setdefault(model_id, deque())
        cutoff = current - _RPM_WINDOW_S
        while window and window[0] <= cutoff:
            window.popleft()
        window.append(current)

    def record_rate_limit(self, model_id: str, *, cooldown_s: float) -> None:
        current = self._now()
        target = current + max(1.0, cooldown_s)
        prev = self._cooldown_until.get(model_id, 0.0)
        if target > prev:
            self._cooldown_until[model_id] = target

    def recent_request_count(self, model_id: str) -> int:
        current = self._now()
        window = self._request_times.get(model_id)
        if window is None:
            return 0
        cutoff = current - _RPM_WINDOW_S
        while window and window[0] <= cutoff:
            window.popleft()
        return len(window)

    def is_budget_pressured(self, primary_model: str) -> bool:
        return (
            self.recent_request_count(primary_model) >= max(1, self._rpm_limit // 2)
            or self._model_wait_s(primary_model, self._now()) > 0.0
        )

    def has_ready_model(self, primary_model: str) -> bool:
        return self.next_decision(primary_model).action == "run"


class TranslationSegmenter:
    """Buffers streaming translation deltas into batched speakable TTS segments."""

    def __init__(
        self,
        *,
        min_chars: int = DEFAULT_SEGMENT_MIN_CHARS,
        max_chars: int = DEFAULT_SEGMENT_MAX_CHARS,
    ) -> None:
        if max_chars < 20:
            raise ValueError("max_chars must be at least 20")
        if min_chars < 0 or min_chars > max_chars:
            raise ValueError("min_chars must be between 0 and max_chars")
        self._min_chars = min_chars
        self._max_chars = max_chars
        self._buffer = ""
        self._pending_space = False

    def buffered_len(self) -> int:
        return len(self._buffer.strip())

    def has_buffered_text(self) -> bool:
        return _has_speakable_text(self._buffer)

    def cloud_idle_ms(self) -> int:
        # Live Translate often emits one partial word group every 1–1.25 s.
        tail = self._buffer.rstrip().rstrip("\"')]}»”’").rstrip()
        if tail and tail[-1] in _SENTENCE_ENDINGS:
            if len(tail) < 2 or tail[-1] != "." or not tail[-2].isdigit():
                return 250
        return 1600

    def mark_turn_boundary(self) -> None:
        if self._buffer and not self._buffer[-1].isspace():
            self._pending_space = True

    def clear(self) -> None:
        self._buffer = ""
        self._pending_space = False

    def push(
        self,
        delta: str,
        *,
        min_chars: int | None = None,
        clause_min_chars: int | None = None,
    ) -> list[str]:
        if not delta:
            return []
        if self._pending_space:
            self._pending_space = False
            if (
                self._buffer
                and not self._buffer[-1].isspace()
                and not delta[0].isspace()
                and delta[0] not in _CLOSING_PUNCTUATION
            ):
                self._buffer += " "
        self._buffer += delta
        segments: list[str] = []
        while True:
            split_idx = self._find_split_index(
                min_chars=min_chars,
                clause_min_chars=clause_min_chars,
            )
            if split_idx is None:
                break
            chunk = self._buffer[:split_idx].strip()
            self._buffer = self._buffer[split_idx:].lstrip()
            if _has_speakable_text(chunk):
                segments.append(chunk)
        return segments

    def peek(self) -> str | None:
        chunk = self._buffer.strip()
        return chunk if _has_speakable_text(chunk) else None

    def flush(self) -> str | None:
        chunk = self.peek()
        self._buffer = ""
        self._pending_space = False
        return chunk

    def _find_split_index(
        self,
        min_chars: int | None = None,
        clause_min_chars: int | None = None,
    ) -> int | None:
        effective_min = (
            self._min_chars
            if min_chars is None
            else max(0, min(min_chars, self._max_chars))
        )
        effective_clause_min = (
            None
            if clause_min_chars is None or clause_min_chars <= 0
            else min(clause_min_chars, self._max_chars)
        )
        buf = self._buffer
        length = len(buf)
        scan_limit = min(length, self._max_chars)
        for idx in range(scan_limit):
            ch = buf[idx]
            end: int | None = None
            if ch == "\n":
                end = idx + 1
            elif ch in _SENTENCE_ENDINGS:
                if ch == "." and idx > 0 and buf[idx - 1].isdigit():
                    if idx + 1 >= length or buf[idx + 1].isdigit():
                        continue
                end = idx + 1
                while end < length and buf[end] in _CLOSING_PUNCTUATION:
                    end += 1
            if (
                end is not None
                and end <= self._max_chars
                and (effective_min == 0 or end >= effective_min)
            ):
                return end
        if effective_clause_min is not None:
            for idx in range(scan_limit):
                ch = buf[idx]
                is_cjk_clause = ch in _CJK_CLAUSE_BREAK_CHARS
                if not is_cjk_clause and ch not in _CLAUSE_BREAK_CHARS:
                    continue
                if (
                    ch in {",", ":", "，", "："}
                    and idx > 0
                    and buf[idx - 1].isdigit()
                    and (idx + 1 >= length or buf[idx + 1].isdigit())
                ):
                    continue
                # Require trailing whitespace for ASCII/dash clause breaks so mid-token
                # punctuation (e.g. 1,000 or 12:30) or incomplete tokens never split early.
                # CJK clause punctuation (、，；：) naturally has no following space.
                if not is_cjk_clause and (idx + 1 >= length or not buf[idx + 1].isspace()):
                    continue
                end = idx + 1
                while end < length and buf[end] in _CLOSING_PUNCTUATION:
                    end += 1
                if end <= self._max_chars and end >= effective_clause_min:
                    return end
        if length >= self._max_chars:
            window = buf[: self._max_chars]
            min_clause = max(1, self._max_chars // 3)
            for sep in _CLAUSE_SEPARATORS:
                pos = window.rfind(sep)
                if pos >= min_clause:
                    return pos + len(sep)
            return self._max_chars
        return None


def extract_output_transcription(message: Any) -> tuple[str, bool]:
    server_content = getattr(message, "server_content", None)
    if server_content is None:
        return "", False
    out_tr = getattr(server_content, "output_transcription", None)
    if out_tr is None:
        return "", False
    text = getattr(out_tr, "text", None)
    finished = bool(getattr(out_tr, "finished", False))
    return (text if isinstance(text, str) else ""), finished


TtsStreamFactory = Callable[[str, str, str, str], AsyncIterator[bytes]]


async def stream_voice_clone_tts(
    client: Any,
    *,
    text: str,
    tts_model: str,
    voice_id: str,
) -> AsyncIterator[bytes]:
    """Stream raw 24 kHz mono little-endian s16le PCM bytes from Gemini TTS."""
    stream = await client.aio.models.generate_content_stream(
        model=tts_model,
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(voice=voice_id)
            ),
        ),
    )
    async for chunk in stream:
        for candidate in getattr(chunk, "candidates", None) or ():
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", None) or ():
                inline_data = getattr(part, "inline_data", None)
                data = getattr(inline_data, "data", None) if inline_data is not None else None
                if isinstance(data, (bytes, bytearray)) and data:
                    yield bytes(data)


@asynccontextmanager
async def open_default_tts_stream_factory(
    *,
    api_key: str,
    api_version: str,
    timeout_ms: int = DEFAULT_TTS_HTTP_TIMEOUT_MS,
    prewarm_model: str | None = None,
) -> AsyncIterator[TtsStreamFactory]:
    """Yield a session-scoped TTS streamer reusing one bounded-timeout genai.Client."""
    if timeout_ms < 1:
        raise ValueError("timeout_ms must be at least 1")
    client = genai.Client(
        api_key=api_key,
        http_options={
            "api_version": api_version,
            "timeout": timeout_ms,
            "retry_options": {"attempts": 1},
        },
    )

    async def _prewarm() -> None:
        if not prewarm_model:
            return
        models_api = getattr(getattr(client, "aio", None), "models", None)
        get_fn = getattr(models_api, "get", None)
        if not callable(get_fn):
            return
        with contextlib.suppress(Exception):
            await get_fn(model=prewarm_model)

    async def _stream(
        text: str,
        tts_model: str,
        voice_id: str,
        _api_key: str,
    ) -> AsyncIterator[bytes]:
        async for pcm_chunk in stream_voice_clone_tts(
            client,
            text=text,
            tts_model=tts_model,
            voice_id=voice_id,
        ):
            yield pcm_chunk

    prewarm_task = asyncio.create_task(_prewarm()) if prewarm_model else None
    try:
        yield _stream
    finally:
        if prewarm_task is not None:
            if not prewarm_task.done():
                prewarm_task.cancel()
            await asyncio.gather(prewarm_task, return_exceptions=True)
        with contextlib.suppress(Exception):
            await client.aio.aclose()
