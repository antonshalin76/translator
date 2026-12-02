"""Test-only mock sidecar entrypoint backed by ProviderEngine."""

from __future__ import annotations

import asyncio
import os
import signal
import time
from pathlib import Path
from uuid import UUID

from translator_sidecar.grpc_server import ProviderGrpcServer, SidecarServerConfig
from translator_sidecar.provider_engine import ProviderEngine


def _required_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"missing_{name.lower()}")
    return value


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

    server = ProviderGrpcServer(
        config,
        engine=ProviderEngine(),
        provider_ready=True,
    )
    await server.start()
    try:
        await stopped.wait()
    finally:
        await server.stop()


if __name__ == "__main__":
    asyncio.run(_serve())
