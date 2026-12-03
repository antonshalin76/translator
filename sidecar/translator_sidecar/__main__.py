"""Executable entrypoint for the supervised Gemini Live Translate sidecar."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import time
from pathlib import Path
from uuid import UUID

from .gemini_provider import GeminiLiveConfig, classify_gemini_error
from .gemini_runtime import GeminiLiveProvider
from .grpc_server import ProviderGrpcServer, SidecarServerConfig
from .voice_keepalive import DEFAULT_VOICE_ID_ENV, ensure_voice_keepalive


def _required_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"missing_{name.lower()}")
    return value


def _build_server(config: SidecarServerConfig) -> ProviderGrpcServer:
    provider = GeminiLiveProvider(
        GeminiLiveConfig(),
        now_ns=config.now_ns,
    )
    return ProviderGrpcServer(
        config,
        gemini_provider=provider,
        provider_ready=provider.credential_present,
    )


async def _run_startup_keepalive() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    voice_id = os.environ.get(DEFAULT_VOICE_ID_ENV, "").strip()
    if not api_key or not voice_id:
        return
    try:
        result = await asyncio.to_thread(ensure_voice_keepalive, api_key, voice_id)
        print(json.dumps(result.to_safe_dict()), file=sys.stderr, flush=True)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "event": "voice_keepalive_failed",
                    "code": classify_gemini_error(exc).value,
                }
            ),
            file=sys.stderr,
            flush=True,
        )


async def _serve() -> None:
    config = SidecarServerConfig(
        socket_path=Path(_required_environment("TRANSLATOR_SIDECAR_SOCKET")),
        token=_required_environment("TRANSLATOR_SIDECAR_TOKEN"),
        generation_id=UUID(_required_environment("TRANSLATOR_SIDECAR_GENERATION")),
        now_ns=time.monotonic_ns,
    )
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for caught_signal in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(caught_signal, stopped.set)

    server = _build_server(config)
    await server.start()
    keepalive_task = asyncio.create_task(_run_startup_keepalive())
    try:
        await stopped.wait()
    finally:
        if not keepalive_task.done():
            keepalive_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await keepalive_task
        await server.stop()


def main() -> None:
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
