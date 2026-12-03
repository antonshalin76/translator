"""Translation text segmentation and Gemini Voice Replication streaming TTS helpers."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from google import genai
from google.genai import types

_SENTENCE_ENDINGS = frozenset(".!?。！？")
_CLOSING_PUNCTUATION = frozenset(".!?。！？\"')]}»”’")
_CLAUSE_SEPARATORS = (",", ";", ":", "—", "–", " ")
DEFAULT_TTS_HTTP_TIMEOUT_MS = 15_000


def _has_speakable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


class TranslationSegmenter:
    """Buffers streaming translation deltas into low-latency speakable TTS segments."""

    def __init__(self, *, max_chars: int = 180) -> None:
        if max_chars < 20:
            raise ValueError("max_chars must be at least 20")
        self._max_chars = max_chars
        self._buffer = ""

    def has_buffered_text(self) -> bool:
        return _has_speakable_text(self._buffer)

    def clear(self) -> None:
        self._buffer = ""

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buffer += delta
        segments: list[str] = []
        while True:
            split_idx = self._find_split_index()
            if split_idx is None:
                break
            chunk = self._buffer[:split_idx].strip()
            self._buffer = self._buffer[split_idx:].lstrip()
            if _has_speakable_text(chunk):
                segments.append(chunk)
        return segments

    def flush(self) -> str | None:
        chunk = self._buffer.strip()
        self._buffer = ""
        return chunk if _has_speakable_text(chunk) else None

    def _find_split_index(self) -> int | None:
        buf = self._buffer
        length = len(buf)
        for idx, ch in enumerate(buf):
            if ch == "\n":
                return idx + 1
            if ch in _SENTENCE_ENDINGS:
                if ch == "." and idx > 0 and buf[idx - 1].isdigit():
                    if idx + 1 >= length or buf[idx + 1].isdigit():
                        continue
                end = idx + 1
                while end < length and buf[end] in _CLOSING_PUNCTUATION:
                    end += 1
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
) -> AsyncIterator[TtsStreamFactory]:
    """Yield a session-scoped TTS streamer reusing one bounded-timeout genai.Client."""
    if timeout_ms < 1:
        raise ValueError("timeout_ms must be at least 1")
    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": api_version, "timeout": timeout_ms},
    )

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

    try:
        yield _stream
    finally:
        with contextlib.suppress(Exception):
            await client.aio.aclose()
