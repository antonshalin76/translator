from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from translator_sidecar import __main__ as sidecar_main
from translator_sidecar import voice_keepalive
from translator_sidecar.voice_keepalive import (
    _load_dotenv_fallback,
    async_ensure_voice_keepalive,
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
    assert client.models.generate_calls[0]["model"] == "gemini-3.8-flash-lite-tts"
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


class _FakeAsyncVoices:
    def __init__(self, expire_times: list[str]) -> None:
        self._expire_times = list(expire_times)
        self.get_calls: list[str] = []

    async def get(self, voice_id: str) -> SimpleNamespace:
        self.get_calls.append(voice_id)
        expire = self._expire_times.pop(0) if len(self._expire_times) > 1 else self._expire_times[0]
        return SimpleNamespace(expire_time=expire)


class _FakeAsyncModels:
    def __init__(self) -> None:
        self.generate_calls: list[dict[str, object]] = []

    async def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
        self.generate_calls.append(
            {
                "model": model,
                "contents": contents,
                "config": config,
            }
        )
        return SimpleNamespace()


class _FakeAsyncAio:
    def __init__(self, expire_times: list[str]) -> None:
        self.voices = _FakeAsyncVoices(expire_times)
        self.models = _FakeAsyncModels()
        self.aclose_called = False

    async def aclose(self) -> None:
        self.aclose_called = True


class _FakeAsyncClient:
    def __init__(self, expire_times: list[str]) -> None:
        self.aio = _FakeAsyncAio(expire_times)


def test_async_keepalive_sets_bounded_timeout_renews_and_closes_client(monkeypatch) -> None:
    created: dict[str, object] = {}
    now = datetime(2026, 12, 3, tzinfo=timezone.utc)
    fake_client = _FakeAsyncClient(["2027-01-15T00:00:00Z", "2027-12-03T00:00:00Z"])

    def _client_factory(*, api_key: str, http_options: dict[str, object]) -> _FakeAsyncClient:
        created["api_key"] = api_key
        created["http_options"] = http_options
        return fake_client

    monkeypatch.setattr(voice_keepalive.genai, "Client", _client_factory)

    async def run() -> None:
        result = await async_ensure_voice_keepalive(
            "fake-api-key",
            "voice_fake_secret_id",
            threshold_days=90,
            now=now,
        )
        assert result.status == "renewed"
        assert result.renewed is True
        assert result.days_remaining == 365

    asyncio.run(run())
    assert created == {
        "api_key": "fake-api-key",
        "http_options": {
            "api_version": "v1beta",
            "timeout": 15_000,
            "retry_options": {"attempts": 1},
        },
    }
    assert fake_client.aio.aclose_called is True


def test_startup_keepalive_cancellation_does_not_hang(monkeypatch) -> None:
    started = asyncio.Event()

    async def _slow_keepalive(*args, **kwargs):
        started.set()
        await asyncio.Future()

    monkeypatch.setenv("GEMINI_API_KEY", "fake-api-key")
    monkeypatch.setenv("VOICE_ID", "voice_fake_secret_id")
    monkeypatch.setattr(sidecar_main, "async_ensure_voice_keepalive", _slow_keepalive)

    async def run() -> None:
        task = asyncio.create_task(sidecar_main._run_startup_keepalive())
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=0.2)

    asyncio.run(run())


def test_keepalive_dotenv_fallback_honors_explicit_empty_env_override(
    tmp_path, monkeypatch, capsys
) -> None:
    import os

    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "GEMINI_API_KEY=fake-key-from-dotenv\nVOICE_ID=voice_from_dotenv\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("VOICE_ID", "")
    _load_dotenv_fallback(env_path=dotenv_file)
    assert os.environ["GEMINI_API_KEY"] == "fake-key-from-dotenv"
    assert os.environ["VOICE_ID"] == ""

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("VOICE_ID", raising=False)
    _load_dotenv_fallback(env_path=dotenv_file)
    assert os.environ["GEMINI_API_KEY"] == "fake-key-from-dotenv"
    assert os.environ["VOICE_ID"] == "voice_from_dotenv"

    called = False

    def _unexpected_client(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("genai.Client should not be constructed when VOICE_ID=''")

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-from-env")
    monkeypatch.setenv("VOICE_ID", "")
    monkeypatch.setattr(voice_keepalive.genai, "Client", _unexpected_client)
    rc = main([])
    captured = capsys.readouterr()

    assert rc == 0
    assert called is False
    assert json.loads(captured.out) == {
        "event": "voice_keepalive",
        "status": "skipped_unconfigured",
        "days_remaining": None,
        "expire_time": None,
        "renewed": False,
    }
