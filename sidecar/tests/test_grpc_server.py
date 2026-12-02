import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import grpc
import pytest

import translator_sidecar.__main__ as main_module
from translator_sidecar.gemini_provider import (
    GEMINI_INPUT_FRAME_BYTES,
    GEMINI_LIVE_TRANSLATE_MODEL,
    GEMINI_OUTPUT_FRAME_BYTES,
    GeminiLiveConfig,
)
from translator_sidecar.gemini_runtime import GeminiLiveProvider
from translator_sidecar.generated.translator.provider.v1 import (
    provider_pb2,
    provider_pb2_grpc,
)
from translator_sidecar.grpc_server import (
    AUTH_METADATA_KEY,
    BoundedChannel,
    ChannelOverflow,
    ProviderGrpcServer,
    SidecarServerConfig,
)
from translator_sidecar.provider_engine import ProviderEngine

TOKEN = "ab" * 32


def run(coroutine):
    return asyncio.run(coroutine)


def open_request(
    session_id: UUID,
    direction: int = provider_pb2.AUDIO_DIRECTION_MICROPHONE,
    *,
    debug_text_enabled: bool = False,
    target_language_code: str = "en",
    echo_target_language: bool = False,
) -> provider_pb2.ProviderRequest:
    return provider_pb2.ProviderRequest(
        open_session=provider_pb2.OpenProviderSession(
            schema_version="translator.provider.open_session.v1",
            session_id=str(session_id),
            provider_id=provider_pb2.PROVIDER_ID_GEMINI,
            model_id=GEMINI_LIVE_TRANSLATE_MODEL,
            direction_id=direction,
            target_language_code=target_language_code,
            echo_target_language=echo_target_language,
            requested_input_format=provider_pb2.PcmFormat(
                sample_rate_hz=16_000,
                channels=1,
                sample_format=provider_pb2.SAMPLE_FORMAT_S16LE,
                frame_duration_ms=20,
            ),
            requested_output_format=provider_pb2.PcmFormat(
                sample_rate_hz=24_000,
                channels=1,
                sample_format=provider_pb2.SAMPLE_FORMAT_S16LE,
                frame_duration_ms=20,
            ),
            debug_text_enabled=debug_text_enabled,
        )
    )


def frame_request(
    session_id: UUID,
    direction: int = provider_pb2.AUDIO_DIRECTION_MICROPHONE,
    *,
    sequence: int = 0,
    utterance_id: UUID | None = None,
    pcm: bytes = b"\x01\x02" * (GEMINI_INPUT_FRAME_BYTES // 2),
) -> provider_pb2.ProviderRequest:
    return provider_pb2.ProviderRequest(
        input_frame=provider_pb2.ProviderInputFrame(
            schema_version="translator.provider.input.v1",
            session_id=str(session_id),
            direction_id=direction,
            stream_id=str(UUID(int=direction)),
            utterance_id=str(utterance_id or uuid4()),
            sequence=sequence,
            capture_monotonic_ns=sequence * 20_000_000,
            sample_rate_hz=16_000,
            channels=1,
            sample_format=provider_pb2.SAMPLE_FORMAT_S16LE,
            frame_duration_ms=20,
            target_language_code="en",
            pcm=pcm,
            end_of_utterance=False,
        )
    )


def close_request(session_id: UUID) -> provider_pb2.ProviderRequest:
    return provider_pb2.ProviderRequest(
        close_session=provider_pb2.CloseProviderSession(
            schema_version="translator.provider.close_session.v1",
            session_id=str(session_id),
            reason=provider_pb2.CLOSE_REQUEST_REASON_USER_STOP,
        )
    )


def test_bounded_channel_capacity_rejects_overflow() -> None:
    channel: BoundedChannel[int] = BoundedChannel(4)
    for item in range(4):
        channel.put_nowait(item)
    with pytest.raises(ChannelOverflow):
        channel.put_nowait(5)


def test_unauthenticated_probe_and_stream_are_rejected(tmp_path: Path) -> None:
    async def scenario() -> None:
        tmp_path.chmod(0o700)
        sock = tmp_path / "sidecar.sock"
        server = ProviderGrpcServer(
            SidecarServerConfig(
                socket_path=sock,
                token=TOKEN,
                generation_id=uuid4(),
                now_ns=lambda: 0,
            ),
            engine=ProviderEngine(),
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"unix:{sock}") as channel:
                stub = provider_pb2_grpc.ProviderTransportStub(channel)
                with pytest.raises(grpc.aio.AioRpcError) as probe_err:
                    await stub.Probe(
                        provider_pb2.ProviderProbeRequest(
                            schema_version="translator.provider.probe_request.v1"
                        )
                    )
                assert probe_err.value.code() is grpc.StatusCode.UNAUTHENTICATED

                with pytest.raises(grpc.aio.AioRpcError) as stream_err:
                    call = stub.Stream(iter([open_request(uuid4())]))
                    await call.read()
                assert stream_err.value.code() is grpc.StatusCode.UNAUTHENTICATED
        finally:
            await server.stop()

    run(scenario())


def test_authenticated_probe_and_gemini_runtime_burst_over_uds(tmp_path: Path) -> None:
    class FakeLive:
        def __init__(self) -> None:
            self.sent: list[bytes] = []
            self.q: asyncio.Queue[object] = asyncio.Queue()

        async def send_realtime_input(self, *, audio) -> None:
            assert audio.mime_type == "audio/pcm;rate=16000"
            assert len(audio.data) == 640
            self.sent.append(audio.data)
            # Only release 24 kHz output once expected 16 kHz 640-byte input arrives
            self.q.put_nowait(
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        model_turn=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    inline_data=SimpleNamespace(data=b"\x77" * (960 * 32))
                                )
                            ]
                        )
                    )
                )
            )

        async def receive(self):
            while True:
                item = await self.q.get()
                if item is None:
                    return
                yield item

    fake_live = FakeLive()

    @asynccontextmanager
    async def factory(req, api_key, resumption_handle):
        yield fake_live

    async def scenario() -> None:
        tmp_path.chmod(0o700)
        sock = tmp_path / "sidecar.sock"
        gen_id = uuid4()
        provider = GeminiLiveProvider(
            GeminiLiveConfig(input_batch_ms=20, publish_batch_frames=16),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        server = ProviderGrpcServer(
            SidecarServerConfig(
                socket_path=sock,
                token=TOKEN,
                generation_id=gen_id,
                now_ns=lambda: 123,
            ),
            gemini_provider=provider,
            provider_ready=provider.credential_present,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"unix:{sock}") as channel:
                stub = provider_pb2_grpc.ProviderTransportStub(channel)
                meta = ((AUTH_METADATA_KEY, f"Bearer {TOKEN}"),)
                probe = await stub.Probe(
                    provider_pb2.ProviderProbeRequest(
                        schema_version="translator.provider.probe_request.v1"
                    ),
                    metadata=meta,
                )
                assert probe.generation_id == str(gen_id)
                assert probe.provider_ready is True

                sid = uuid4()
                req_q: asyncio.Queue[provider_pb2.ProviderRequest | None] = asyncio.Queue()
                await req_q.put(open_request(sid))
                await req_q.put(frame_request(sid, sequence=0))

                async def req_gen():
                    while True:
                        item = await req_q.get()
                        if item is None:
                            return
                        yield item

                stream = stub.Stream(req_gen(), metadata=meta)
                audio_count = 0
                opened_seen = False
                closed_seen = False
                async for event in stream:
                    kind = event.WhichOneof("event")
                    if kind == "session_opened":
                        opened_seen = True
                        assert event.session_opened.capabilities.cancellation is False
                    elif kind == "audio_delta":
                        audio_count += 1
                        assert event.audio_delta.sample_rate_hz == 24_000
                        assert event.audio_delta.channels == 1
                        assert event.audio_delta.frame_duration_ms == 20
                        assert len(event.audio_delta.pcm) == 960
                        if audio_count == 32:
                            fake_live.q.put_nowait(None)
                            await req_q.put(close_request(sid))
                            await req_q.put(None)
                    elif kind == "session_closed":
                        closed_seen = True
                        break
                assert opened_seen
                assert len(fake_live.sent) == 1
                assert audio_count == 32
                assert closed_seen
        finally:
            await server.stop()

    run(scenario())


def test_main_builds_gemini_server_and_probe_tracks_credential(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = SidecarServerConfig(
        socket_path=tmp_path / "sidecar.sock",
        token=TOKEN,
        generation_id=uuid4(),
        now_ns=lambda: 0,
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("TRANSLATOR_SIDECAR_TEST_BACKEND", "mock")
    server_missing = main_module._build_server(cfg)
    assert isinstance(server_missing.gemini_provider, GeminiLiveProvider)
    assert callable(server_missing.provider_ready)
    assert server_missing.provider_ready() is False

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaPresent")
    server_ready = main_module._build_server(cfg)
    assert isinstance(server_ready.gemini_provider, GeminiLiveProvider)
    assert server_ready.provider_ready() is True


def test_open_session_with_empty_model_id_fails_closed(tmp_path: Path) -> None:
    async def scenario() -> None:
        tmp_path.chmod(0o700)
        sock = tmp_path / "sidecar.sock"
        gen_id = uuid4()
        provider = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "AIzaValid"},
        )
        server = ProviderGrpcServer(
            SidecarServerConfig(
                socket_path=sock,
                token=TOKEN,
                generation_id=gen_id,
                now_ns=lambda: 0,
            ),
            gemini_provider=provider,
            provider_ready=True,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"unix:{sock}") as channel:
                stub = provider_pb2_grpc.ProviderTransportStub(channel)
                meta = ((AUTH_METADATA_KEY, f"Bearer {TOKEN}"),)
                bad_open = open_request(uuid4())
                bad_open.open_session.model_id = ""
                stream = stub.Stream(iter([bad_open]), metadata=meta)
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    async for _ in stream:
                        pass
                assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        finally:
            await server.stop()

    run(scenario())


def test_ungraceful_client_stream_abort_cleans_up_session_registry(tmp_path: Path) -> None:
    class BlockingLive:
        def __init__(self) -> None:
            self.q: asyncio.Queue[object] = asyncio.Queue()

        async def send_realtime_input(self, *, audio) -> None:
            pass

        async def receive(self):
            while True:
                item = await self.q.get()
                if item is None:
                    return
                yield item

    live = BlockingLive()

    @asynccontextmanager
    async def factory(req, api_key, resumption_handle):
        yield live

    async def scenario() -> None:
        tmp_path.chmod(0o700)
        sock = tmp_path / "sidecar.sock"
        gen_id = uuid4()
        provider = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        server = ProviderGrpcServer(
            SidecarServerConfig(
                socket_path=sock,
                token=TOKEN,
                generation_id=gen_id,
                now_ns=lambda: 0,
            ),
            gemini_provider=provider,
            provider_ready=True,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"unix:{sock}") as channel:
                stub = provider_pb2_grpc.ProviderTransportStub(channel)
                meta = ((AUTH_METADATA_KEY, f"Bearer {TOKEN}"),)
                sid = uuid4()
                req_q: asyncio.Queue[provider_pb2.ProviderRequest | None] = asyncio.Queue()
                await req_q.put(open_request(sid))

                async def req_gen():
                    while True:
                        item = await req_q.get()
                        if item is None:
                            return
                        yield item

                stream = stub.Stream(req_gen(), metadata=meta)
                first_event = await stream.read()
                assert first_event.WhichOneof("event") == "session_opened"
                # Cancel client stream abruptly without close_session
                stream.cancel()
                await asyncio.sleep(0.1)
                assert provider._sessions == {}
                assert provider._event_sequences == {}
                leaked_waiters = [
                    task
                    for task in asyncio.all_tasks()
                    if not task.done()
                    and "BoundedChannel.get" in getattr(task.get_coro(), "__qualname__", "")
                ]
                assert leaked_waiters == []
                await provider.shutdown()
        finally:
            await server.stop()

    run(scenario())


def test_server_close_with_inflight_frames_drains_terminal_events_without_abort(
    tmp_path: Path,
) -> None:
    class AuthFailLive:
        async def send_realtime_input(self, *, audio) -> None:
            pass

        async def receive(self):
            await asyncio.sleep(0.03)
            raise RuntimeError("401 UNAUTHENTICATED: API key invalid")
            yield  # pragma: no cover

    @asynccontextmanager
    async def factory(req, api_key, resumption_handle):
        yield AuthFailLive()

    async def scenario() -> None:
        tmp_path.chmod(0o700)
        sock = tmp_path / "sidecar.sock"
        gen_id = uuid4()
        provider = GeminiLiveProvider(
            GeminiLiveConfig(),
            environ={"GEMINI_API_KEY": "AIzaValid"},
            session_factory=factory,
        )
        server = ProviderGrpcServer(
            SidecarServerConfig(
                socket_path=sock,
                token=TOKEN,
                generation_id=gen_id,
                now_ns=lambda: 0,
            ),
            gemini_provider=provider,
            provider_ready=True,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"unix:{sock}") as channel:
                stub = provider_pb2_grpc.ProviderTransportStub(channel)
                meta = ((AUTH_METADATA_KEY, f"Bearer {TOKEN}"),)
                sid = uuid4()
                req_q: asyncio.Queue[provider_pb2.ProviderRequest | None] = asyncio.Queue()
                await req_q.put(open_request(sid))

                async def req_gen():
                    while True:
                        item = await req_q.get()
                        if item is None:
                            return
                        yield item

                async def pump_inflight_requests(stop_pump: asyncio.Event) -> None:
                    utt = uuid4()
                    seq = 0
                    while not stop_pump.is_set() and seq < 200:
                        await req_q.put(frame_request(sid, sequence=seq, utterance_id=utt))
                        if seq in (0, 5):
                            await req_q.put(
                                provider_pb2.ProviderRequest(
                                    update_debug_text=provider_pb2.UpdateDebugText(
                                        schema_version="translator.provider.update_debug_text.v1",
                                        session_id=str(sid),
                                        enabled=True,
                                    )
                                )
                            )
                        seq += 1
                        await asyncio.sleep(0.005)
                    await req_q.put(None)

                stop_pump = asyncio.Event()
                stream = stub.Stream(req_gen(), metadata=meta)
                pump = asyncio.create_task(pump_inflight_requests(stop_pump))
                seen_events: list[tuple[str, object]] = []
                try:
                    async for event in stream:
                        kind = event.WhichOneof("event")
                        if kind == "error":
                            seen_events.append((kind, (event.error.code, event.error.retryable)))
                        elif kind == "session_closed":
                            seen_events.append((kind, event.session_closed.reason))
                        else:
                            seen_events.append((kind or "unknown", None))
                finally:
                    stop_pump.set()
                    await req_q.put(None)
                    await asyncio.gather(pump, return_exceptions=True)

                assert (
                    "error",
                    (
                        provider_pb2.SAFE_ERROR_CODE_PROVIDER_AUTH_FAILED,
                        False,
                    ),
                ) in seen_events
                assert (
                    "session_closed",
                    provider_pb2.SESSION_CLOSE_REASON_PROVIDER_FAILURE,
                ) in seen_events
                await asyncio.sleep(0.05)
                assert provider._sessions == {}
                assert provider._event_sequences == {}
                await provider.shutdown()
        finally:
            await server.stop()

    run(scenario())
