"""Keep-alive checks and renewal for stored Gemini replicated voices."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from google import genai
from google.genai import types

from .gemini_provider import GEMINI_API_VERSION, classify_gemini_error

DEFAULT_VOICE_ID_ENV = "VOICE_ID"
DEFAULT_API_KEY_ENV = "GEMINI_API_KEY"
DEFAULT_KEEPALIVE_THRESHOLD_DAYS = 90
DEFAULT_HTTP_TIMEOUT_MS = 15_000
KEEPALIVE_TTS_MODEL = "gemini-3.8-flash-lite-tts"
KEEPALIVE_PROMPT = "ok"


@dataclass(frozen=True, slots=True)
class VoiceKeepaliveResult:
    status: Literal["skipped_unconfigured", "healthy", "renewed"]
    days_remaining: int | None
    expire_time: str | None
    renewed: bool

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "event": "voice_keepalive",
            "status": self.status,
            "days_remaining": self.days_remaining,
            "expire_time": self.expire_time,
            "renewed": self.renewed,
        }


def _parse_expire_time(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    return None


def _days_until(expire_dt: datetime | None, now: datetime) -> int | None:
    if expire_dt is None:
        return None
    return max(0, int((expire_dt - now).total_seconds() // 86400))


def _format_expire_time(expire_dt: datetime | None, raw: Any) -> str | None:
    if expire_dt is not None:
        return expire_dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _normalize_now(now: datetime | None) -> datetime:
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        return current_time.replace(tzinfo=timezone.utc)
    return current_time


def _build_keepalive_config(voice_id: str) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(voice=voice_id)
        ),
    )


def _evaluate_healthy_result(
    voice_info: Any,
    current_time: datetime,
    *,
    threshold_days: int,
    force: bool,
) -> VoiceKeepaliveResult | None:
    raw_expire = getattr(voice_info, "expire_time", None)
    expire_dt = _parse_expire_time(raw_expire)
    days_remaining = _days_until(expire_dt, current_time)
    if not force and days_remaining is not None and days_remaining >= threshold_days:
        return VoiceKeepaliveResult(
            status="healthy",
            days_remaining=days_remaining,
            expire_time=_format_expire_time(expire_dt, raw_expire),
            renewed=False,
        )
    return None


def _build_renewed_result(refreshed: Any, current_time: datetime) -> VoiceKeepaliveResult:
    refreshed_raw_expire = getattr(refreshed, "expire_time", None)
    refreshed_expire_dt = _parse_expire_time(refreshed_raw_expire)
    return VoiceKeepaliveResult(
        status="renewed",
        days_remaining=_days_until(refreshed_expire_dt, current_time),
        expire_time=_format_expire_time(refreshed_expire_dt, refreshed_raw_expire),
        renewed=True,
    )


def _validate_keepalive_args(
    api_key: str,
    voice_id: str,
    *,
    threshold_days: int,
    timeout_ms: int,
) -> tuple[str, str]:
    if threshold_days < 1:
        raise ValueError("threshold_days must be at least 1")
    if timeout_ms < 1:
        raise ValueError("timeout_ms must be at least 1")
    return api_key.strip(), voice_id.strip()


def _new_keepalive_client(api_key: str, *, timeout_ms: int) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options={
            "api_version": GEMINI_API_VERSION,
            "timeout": timeout_ms,
            "retry_options": {"attempts": 1},
        },
    )


def ensure_voice_keepalive(
    api_key: str,
    voice_id: str,
    *,
    threshold_days: int = DEFAULT_KEEPALIVE_THRESHOLD_DAYS,
    force: bool = False,
    timeout_ms: int = DEFAULT_HTTP_TIMEOUT_MS,
    client: Any | None = None,
    now: datetime | None = None,
) -> VoiceKeepaliveResult:
    """Extend Gemini stored replicated voice TTL when fewer than threshold_days remain."""
    clean_api_key, clean_voice_id = _validate_keepalive_args(
        api_key,
        voice_id,
        threshold_days=threshold_days,
        timeout_ms=timeout_ms,
    )
    if not clean_api_key or not clean_voice_id:
        return VoiceKeepaliveResult(
            status="skipped_unconfigured",
            days_remaining=None,
            expire_time=None,
            renewed=False,
        )

    owns_client = client is None
    active_client = client or _new_keepalive_client(clean_api_key, timeout_ms=timeout_ms)
    current_time = _normalize_now(now)
    try:
        voice_info = active_client.voices.get(clean_voice_id)
        healthy = _evaluate_healthy_result(
            voice_info,
            current_time,
            threshold_days=threshold_days,
            force=force,
        )
        if healthy is not None:
            return healthy

        active_client.models.generate_content(
            model=KEEPALIVE_TTS_MODEL,
            contents=KEEPALIVE_PROMPT,
            config=_build_keepalive_config(clean_voice_id),
        )
        refreshed = active_client.voices.get(clean_voice_id)
        return _build_renewed_result(refreshed, current_time)
    finally:
        if owns_client:
            with contextlib.suppress(Exception):
                active_client.close()


async def async_ensure_voice_keepalive(
    api_key: str,
    voice_id: str,
    *,
    threshold_days: int = DEFAULT_KEEPALIVE_THRESHOLD_DAYS,
    force: bool = False,
    timeout_ms: int = DEFAULT_HTTP_TIMEOUT_MS,
    client: Any | None = None,
    now: datetime | None = None,
) -> VoiceKeepaliveResult:
    """Async counterpart of ensure_voice_keepalive using native cancellable asyncio I/O."""
    clean_api_key, clean_voice_id = _validate_keepalive_args(
        api_key,
        voice_id,
        threshold_days=threshold_days,
        timeout_ms=timeout_ms,
    )
    if not clean_api_key or not clean_voice_id:
        return VoiceKeepaliveResult(
            status="skipped_unconfigured",
            days_remaining=None,
            expire_time=None,
            renewed=False,
        )

    owns_client = client is None
    active_client = client or _new_keepalive_client(clean_api_key, timeout_ms=timeout_ms)
    current_time = _normalize_now(now)
    try:
        voice_info = await active_client.aio.voices.get(clean_voice_id)
        healthy = _evaluate_healthy_result(
            voice_info,
            current_time,
            threshold_days=threshold_days,
            force=force,
        )
        if healthy is not None:
            return healthy

        await active_client.aio.models.generate_content(
            model=KEEPALIVE_TTS_MODEL,
            contents=KEEPALIVE_PROMPT,
            config=_build_keepalive_config(clean_voice_id),
        )
        refreshed = await active_client.aio.voices.get(clean_voice_id)
        return _build_renewed_result(refreshed, current_time)
    finally:
        if owns_client:
            with contextlib.suppress(Exception):
                await active_client.aio.aclose()


def _load_dotenv_fallback(env_path: Path | None = None) -> None:
    """Populate missing GEMINI_API_KEY / VOICE_ID from repo .env for direct CLI runs."""
    needed = {DEFAULT_API_KEY_ENV, DEFAULT_VOICE_ID_ENV}
    if all(key in os.environ for key in needed):
        return
    resolved_path = env_path if env_path is not None else Path(__file__).resolve().parents[2] / ".env"
    if not resolved_path.is_file():
        return
    for raw_line in resolved_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in needed or key in os.environ:
            continue
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
            cleaned = cleaned[1:-1]
        if cleaned:
            os.environ[key] = cleaned


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check and renew Gemini replicated voice retention TTL."
    )
    parser.add_argument(
        "--threshold-days",
        type=int,
        default=DEFAULT_KEEPALIVE_THRESHOLD_DAYS,
        help="Synthesize a short keep-alive clip when remaining TTL drops below this.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force a keep-alive synthesis even if remaining TTL exceeds threshold.",
    )
    args = parser.parse_args(argv)
    _load_dotenv_fallback()

    api_key = os.environ.get(DEFAULT_API_KEY_ENV, "")
    voice_id = os.environ.get(DEFAULT_VOICE_ID_ENV, "")
    try:
        result = ensure_voice_keepalive(
            api_key,
            voice_id,
            threshold_days=args.threshold_days,
            force=args.force,
        )
    except Exception as exc:
        code = classify_gemini_error(exc)
        print(
            json.dumps(
                {
                    "event": "voice_keepalive_failed",
                    "code": code.value,
                }
            ),
            file=sys.stderr,
        )
        return 1

    print(json.dumps(result.to_safe_dict()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
