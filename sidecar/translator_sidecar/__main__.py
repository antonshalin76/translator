"""Executable entrypoint for the supervised Gemini Live Translate sidecar."""

from __future__ import annotations

import asyncio
import os
import signal
import time
from pathlib import Path
from uuid import UUID

from .gemini_provider import GeminiLiveConfig
from .gemini_runtime import GeminiLiveProvider
from .grpc_server import ProviderGrpcServer, SidecarServerConfig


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
    try:
        await stopped.wait()
    finally:
        await server.stop()


def main() -> None:
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
