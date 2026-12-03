"""Keep-alive checks and renewal for stored Gemini replicated voices."""

from __future__ import annotations

import argparse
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


def ensure_voice_keepalive(
    api_key: str,
    voice_id: str,
    *,
    threshold_days: int = DEFAULT_KEEPALIVE_THRESHOLD_DAYS,
    force: bool = False,
    client: Any | None = None,
    now: datetime | None = None,
) -> VoiceKeepaliveResult:
    """Extend Gemini stored replicated voice TTL when fewer than threshold_days remain."""
    if threshold_days < 1:
        raise ValueError("threshold_days must be at least 1")
    clean_api_key = api_key.strip()
    clean_voice_id = voice_id.strip()
    if not clean_api_key or not clean_voice_id:
        return VoiceKeepaliveResult(
            status="skipped_unconfigured",
            days_remaining=None,
            expire_time=None,
            renewed=False,
        )

    active_client = client or genai.Client(
        api_key=clean_api_key,
        http_options={"api_version": GEMINI_API_VERSION},
    )
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)

    voice_info = active_client.voices.get(clean_voice_id)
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

    active_client.models.generate_content(
        model=KEEPALIVE_TTS_MODEL,
        contents=KEEPALIVE_PROMPT,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(voice=clean_voice_id)
            ),
        ),
    )
    refreshed = active_client.voices.get(clean_voice_id)
    refreshed_raw_expire = getattr(refreshed, "expire_time", None)
    refreshed_expire_dt = _parse_expire_time(refreshed_raw_expire)
    return VoiceKeepaliveResult(
        status="renewed",
        days_remaining=_days_until(refreshed_expire_dt, current_time),
        expire_time=_format_expire_time(refreshed_expire_dt, refreshed_raw_expire),
        renewed=True,
    )


def _load_dotenv_fallback() -> None:
    """Populate missing GEMINI_API_KEY / VOICE_ID from repo .env for direct CLI runs."""
    needed = {DEFAULT_API_KEY_ENV, DEFAULT_VOICE_ID_ENV}
    if all(os.environ.get(key, "").strip() for key in needed):
        return
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in needed or os.environ.get(key, "").strip():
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
