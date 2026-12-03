from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

from translator_sidecar import voice_keepalive
from translator_sidecar.voice_keepalive import (
    KEEPALIVE_TTS_MODEL,
    ensure_voice_keepalive,
    main,
)


class _FakeVoices:
    def __init__(self, expire_times: list[str]) -> None:
        self._expire_times = list(expire_times)
        self.get_calls: list[str] = []

    def get(self, voice_id: str) -> SimpleNamespace:
        self.get_calls.append(voice_id)
        expire = self._expire_times.pop(0) if len(self._expire_times) > 1 else self._expire_times[0]
        return SimpleNamespace(expire_time=expire)


class _FakeModels:
    def __init__(self) -> None:
        self.generate_calls: list[dict[str, object]] = []

    def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
        self.generate_calls.append(
            {
                "model": model,
                "contents": contents,
                "config": config,
            }
        )
        return SimpleNamespace()


class _FakeClient:
    def __init__(self, expire_times: list[str]) -> None:
        self.voices = _FakeVoices(expire_times)
        self.models = _FakeModels()


def test_keepalive_skips_synthesis_when_above_threshold() -> None:
    now = datetime(2026, 12, 3, tzinfo=timezone.utc)
    client = _FakeClient(["2027-12-03T00:00:00Z"])

    result = ensure_voice_keepalive(
        "fake-api-key",
        "voice_fake_secret_id",
        threshold_days=90,
        client=client,
        now=now,
    )

    assert result.status == "healthy"
    assert result.renewed is False
    assert result.days_remaining == 365
    assert client.voices.get_calls == ["voice_fake_secret_id"]
    assert client.models.generate_calls == []


def test_keepalive_renews_when_below_threshold_or_forced() -> None:
    now = datetime(2026, 12, 3, tzinfo=timezone.utc)
    client = _FakeClient(["2027-01-15T00:00:00Z", "2027-12-03T00:00:00Z"])

    result = ensure_voice_keepalive(
        "fake-api-key",
        "voice_fake_secret_id",
        threshold_days=90,
        client=client,
        now=now,
    )

    assert result.status == "renewed"
    assert result.renewed is True
    assert result.days_remaining == 365
    assert len(client.models.generate_calls) == 1
    assert client.models.generate_calls[0]["model"] == KEEPALIVE_TTS_MODEL
    assert len(client.voices.get_calls) == 2

    forced_client = _FakeClient(["2027-12-03T00:00:00Z", "2027-12-04T00:00:00Z"])
    forced = ensure_voice_keepalive(
        "fake-api-key",
        "voice_fake_secret_id",
        threshold_days=90,
        force=True,
        client=forced_client,
        now=now,
    )
    assert forced.status == "renewed"
    assert len(forced_client.models.generate_calls) == 1


def test_keepalive_skips_cleanly_when_unconfigured() -> None:
    result = ensure_voice_keepalive("fake-api-key", "")
    assert result.status == "skipped_unconfigured"
    assert result.renewed is False
    assert result.days_remaining is None


def test_keepalive_cli_never_leaks_secrets_on_failure(monkeypatch, capsys) -> None:
    secret_key = "fake-secret-api-key-value"
    secret_voice = "voice_secret_marker_999"

    def _boom(*args, **kwargs):
        raise RuntimeError(f"401 permission denied for {secret_voice} using {secret_key}")

    monkeypatch.setenv("GEMINI_API_KEY", secret_key)
    monkeypatch.setenv("VOICE_ID", secret_voice)
    monkeypatch.setattr(voice_keepalive, "ensure_voice_keepalive", _boom)

    rc = main([])
    captured = capsys.readouterr()

    assert rc == 1
    assert captured.out == ""
    payload = json.loads(captured.err)
    assert payload == {
        "event": "voice_keepalive_failed",
        "code": "provider_auth_failed",
    }
    assert secret_key not in captured.err
    assert secret_voice not in captured.err
