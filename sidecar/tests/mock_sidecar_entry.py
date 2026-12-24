"""Test-only mock sidecar entrypoint backed by ProviderEngine."""

from __future__ import annotations

import asyncio
import os
import signal
import time
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import grpc

from translator_sidecar.generated.translator.provider.v1 import provider_pb2
from translator_sidecar.grpc_server import ProviderGrpcServer, SidecarServerConfig, _ProviderServicer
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
    # The Rust duplex test can independently hold or reject each session open.
    if gate_dir := os.getenv("TRANSLATOR_FAKE_PULSE"):
        stream = _ProviderServicer.Stream

        async def gated(
            servicer: _ProviderServicer,
            requests: AsyncIterator[provider_pb2.ProviderRequest],
            context: grpc.aio.ServicerContext,
        ) -> AsyncIterator[provider_pb2.ProviderEvent]:
            async for event in stream(servicer, requests, context):
                if event.HasField("session_opened") or event.HasField("session_closed"):
                    opened = event.HasField("session_opened")
                    session = event.session_opened if opened else event.session_closed
                    mic = session.direction_id == provider_pb2.AUDIO_DIRECTION_MICROPHONE
                    gate = Path(gate_dir) / ("mic" if mic else "speaker")
                    with gate.with_suffix(".sessions").open("a") as log:
                        log.write(("+" if opened else "-") + session.session_id + "\n")
                    if not opened:
                        yield event
                        continue
                    if gate.with_suffix(".hold").exists():
                        gate.with_suffix(".waiting").touch()
                        while gate.with_suffix(".hold").exists():
                            await asyncio.sleep(0.01)
                    if gate.with_suffix(".busy").exists():
                        gate.with_suffix(".busy").unlink()
                        await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "busy")
                    if gate.with_suffix(".reject").exists():
                        with gate.with_suffix(".reject").open("ab") as rejected:
                            rejected.write(b"x")
                        await context.abort(grpc.StatusCode.UNAVAILABLE, "unavailable")
                yield event

        with patch.object(_ProviderServicer, "Stream", gated):
            await server.start()
    else:
        await server.start()
    try:
        await stopped.wait()
    finally:
        await server.stop()


if __name__ == "__main__":
    asyncio.run(_serve())
