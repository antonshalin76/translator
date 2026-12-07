"""Async Google Gemini Live Translate runtime backend."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from google import genai
from google.genai import types

from .gemini_provider import (
    GEMINI_FRAME_DURATION_MS,
    GEMINI_INPUT_FRAME_BYTES,
    GEMINI_INPUT_RATE_HZ,
    GEMINI_LIVE_TRANSLATE_MODEL,
    GEMINI_OUTPUT_RATE_HZ,
    GEMINI_PROVIDER_NAME,
    GeminiEventMapper,
    GeminiLiveConfig,
    build_live_connect_config,
    classify_gemini_error,
    extract_resumption_handle,
    has_go_away,
)
from .provider_contract import (
    AudioDirection,
    CancelUtterance,
    CloseProviderSession,
    CloseRequestReason,
    ComputeDevice,
    ModelHealth,
    ModelKind,
    ModelState,
    OpenProviderSession,
    PcmFormat,
    ProviderAudioDelta,
    ProviderCapabilities,
    ProviderHealth,
    ProviderId,
    ProviderInputFrame,
    ProviderQueues,
    ProviderSessionClosed,
    ProviderSessionOpened,
    ProviderState,
    SAFE_ERROR_MESSAGES,
    SafeErrorCode,
    SafeErrorSummary,
    SampleFormat,
    SessionCloseReason,
    UpdateDebugText,
    make_provider_error,
)
from .voice_clone_tts import (
    COALESCED_SEGMENT_MIN_CHARS,
    TranslationSegmenter,
    TtsStreamFactory,
    VoiceCloneTtsScheduler,
    coalesce_tts_text,
    extract_output_transcription,
    open_default_tts_stream_factory,
    parse_tts_rate_limit,
)

PublishEvents = Callable[[tuple[object, ...], Callable[[], None]], Any]
SessionFactory = Callable[
    [OpenProviderSession, str, str | None],
    AbstractAsyncContextManager[Any],
]

_INPUT_QUEUE_MAX_FRAMES = 16


class GeminiProviderProtocolError(ValueError):
    pass


class _PartialAudioEmittedError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class _TtsSegment:
    text: str
    stream_id: UUID
    utterance_id: UUID


@dataclass(slots=True)
class _GeminiSession:
    request: OpenProviderSession
    publish: PublishEvents
    api_key: str
    model_id: str
    stream_id: UUID
    utterance_id: UUID
    debug_text_enabled: bool
    voice_clone_enabled: bool = False
    voice_clone_tts_model: str = "gemini-3.8-flash-lite-tts"
    voice_id: str | None = None
    publish_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    input_queue: asyncio.Queue[bytes | None] = field(
        default_factory=lambda: asyncio.Queue(maxsize=_INPUT_QUEUE_MAX_FRAMES)
    )
    pending_input_batch: bytearray = field(default_factory=bytearray)
    next_input_sequence: int = 0
    pinned_stream_id: UUID | None = None
    pinned_utterance_id: UUID | None = None
    runner_task: asyncio.Task[None] | None = None
    tts_queue: asyncio.Queue[_TtsSegment] | None = None
    tts_worker_task: asyncio.Task[None] | None = None
    tts_error: BaseException | None = None
    tts_failed_event: asyncio.Event = field(default_factory=asyncio.Event)
    tts_fallback_active: bool = False
    tts_in_flight: bool = False
    committed_audio_sequence: int = 0
    close_requested: bool = False
    close_requested_event: asyncio.Event = field(default_factory=asyncio.Event)
    requested_close_reason: SessionCloseReason | None = None
    closed: bool = False
    closed_published: bool = False
    closed_event: asyncio.Event = field(default_factory=asyncio.Event)
    ready_event: asyncio.Event = field(default_factory=asyncio.Event)
    config_reload_event: asyncio.Event = field(default_factory=asyncio.Event)
    startup_error: BaseException | None = None
    resumption_handle: str | None = None
    mapper: GeminiEventMapper | None = None


class GeminiLiveProvider:
    def __init__(
        self,
        config: GeminiLiveConfig | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        session_factory: SessionFactory | None = None,
        tts_stream_factory: TtsStreamFactory | None = None,
        tts_scheduler: VoiceCloneTtsScheduler | None = None,
        now_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._config = config or GeminiLiveConfig()
        self._environ = environ if environ is not None else os.environ
        self._session_factory = session_factory or self._default_session_factory
        self._tts_stream_factory = tts_stream_factory
        self._tts_scheduler = tts_scheduler or VoiceCloneTtsScheduler(
            rpm_limit=self._config.voice_clone_rpm_limit,
            max_wait_s=self._config.voice_clone_max_wait_s,
        )
        self._now_ns = now_ns
        self._sessions: dict[UUID, _GeminiSession] = {}
        self._event_sequences: dict[UUID, int] = {}
        self._closed = False

    def credential_present(self) -> bool:
        return bool(self._environ.get(self._config.credential_env_name, "").strip())

    async def open_session(
        self,
        request: OpenProviderSession,
        publish: PublishEvents,
    ) -> tuple[ProviderSessionOpened, ProviderHealth]:
        if self._closed:
            raise GeminiProviderProtocolError("provider_closed")
        if request.provider_id is not ProviderId.GEMINI:
            raise GeminiProviderProtocolError("unsupported_provider")
        if request.model_id != GEMINI_LIVE_TRANSLATE_MODEL:
            raise GeminiProviderProtocolError("unsupported_model")
        if request.session_id in self._sessions:
            raise GeminiProviderProtocolError("duplicate_session")
        self._validate_io_formats(
            request.requested_input_format,
            request.requested_output_format,
        )

        api_key = self._environ.get(self._config.credential_env_name, "").strip()
        if not api_key:
            raise GeminiProviderProtocolError("provider_auth_failed")

        voice_id: str | None = None
        if request.voice_clone_enabled:
            if request.direction_id is not AudioDirection.MICROPHONE:
                raise GeminiProviderProtocolError("voice_clone_unsupported_direction")
            voice_id = self._environ.get(self._config.voice_clone_env_name, "").strip()
            if not voice_id:
                raise GeminiProviderProtocolError(
                    SafeErrorCode.PROVIDER_UNAVAILABLE.value
                )

        stream_id = request.session_id
        initial_fallback = (
            request.voice_clone_enabled
            and self._tts_scheduler.next_decision(request.voice_clone_tts_model).action == "fallback"
        )
        session = _GeminiSession(
            request=request,
            publish=publish,
            api_key=api_key,
            model_id=GEMINI_LIVE_TRANSLATE_MODEL,
            stream_id=stream_id,
            utterance_id=stream_id,
            debug_text_enabled=request.debug_text_enabled,
            voice_clone_enabled=request.voice_clone_enabled,
            voice_clone_tts_model=request.voice_clone_tts_model,
            voice_id=voice_id,
            tts_queue=(
                asyncio.Queue(maxsize=self._config.voice_clone_queue_max_segments)
                if request.voice_clone_enabled
                else None
            ),
            tts_fallback_active=initial_fallback,
        )
        session.mapper = GeminiEventMapper(
            request,
            next_event_sequence=lambda: self._next_event_sequence(request.session_id),
        )
        self._sessions[request.session_id] = session
        session.runner_task = asyncio.create_task(self._session_loop(request.session_id))

        try:
            await asyncio.wait_for(
                session.ready_event.wait(),
                timeout=self._config.connect_timeout_s,
            )
        except asyncio.TimeoutError:
            await self._abort_opening_session(session)
            raise GeminiProviderProtocolError(
                SafeErrorCode.PROVIDER_UNAVAILABLE.value
            ) from None
        except asyncio.CancelledError:
            await self._abort_opening_session(session)
            raise

        if session.startup_error is not None:
            await asyncio.gather(session.runner_task, return_exceptions=True)
            self._sessions.pop(request.session_id, None)
            self._event_sequences.pop(request.session_id, None)
            code = classify_gemini_error(session.startup_error)
            raise GeminiProviderProtocolError(code.value)

        opened = ProviderSessionOpened(
            session_id=request.session_id,
            direction_id=request.direction_id,
            event_sequence=self._next_event_sequence(request.session_id),
            negotiated_input_format=request.requested_input_format,
            negotiated_output_format=request.requested_output_format,
            capabilities=ProviderCapabilities(
                transcript_delta=request.debug_text_enabled,
                translation_delta=request.debug_text_enabled,
                cancellation=False,
                cloud_egress=True,
            ),
        )
        return opened, self._operational_health(session)

    async def _abort_opening_session(self, session: _GeminiSession) -> None:
        session.close_requested = True
        session.close_requested_event.set()
        with contextlib.suppress(asyncio.QueueFull):
            session.input_queue.put_nowait(None)
        if session.runner_task is not None and not session.runner_task.done():
            session.runner_task.cancel()
            await asyncio.gather(session.runner_task, return_exceptions=True)
        self._sessions.pop(session.request.session_id, None)
        self._event_sequences.pop(session.request.session_id, None)

    async def submit_frame(self, frame: ProviderInputFrame) -> None:
        session = self._require_session(frame.session_id)
        if session.close_requested or session.closed:
            return
        self._validate_frame(session, frame)
        try:
            session.input_queue.put_nowait(frame.pcm)
        except asyncio.QueueFull:
            # Drop oldest queued frame to keep live call audio bounded and low-latency.
            with contextlib.suppress(asyncio.QueueEmpty):
                session.input_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                session.input_queue.put_nowait(frame.pcm)

    async def cancel_utterance(self, request: CancelUtterance) -> None:
        self._require_session(request.session_id)
        raise GeminiProviderProtocolError("cancellation_unsupported")

    async def update_debug_text(self, request: UpdateDebugText) -> None:
        session = self._require_session(request.session_id)
        if session.close_requested or session.closed:
            return
        if session.debug_text_enabled != request.enabled:
            session.debug_text_enabled = request.enabled
            session.config_reload_event.set()

    async def close_session(self, request: CloseProviderSession) -> None:
        session = self._sessions.get(request.session_id)
        if session is None:
            return
        if not session.close_requested:
            session.close_requested = True
            session.requested_close_reason = _close_reason(request.reason)
            session.close_requested_event.set()
            with contextlib.suppress(asyncio.QueueFull):
                session.input_queue.put_nowait(None)
        if session.runner_task is not None and not session.runner_task.done():
            try:
                await asyncio.wait_for(session.closed_event.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                session.runner_task.cancel()
                await asyncio.gather(session.runner_task, return_exceptions=True)
                await self._publish_closed(session, SessionCloseReason.CLOSE_TIMEOUT)

    async def wait_publications(self, session_id: UUID) -> None:
        try:
            session = self._sessions.get(session_id)
            if session is None:
                return
            if (
                session.runner_task is not None
                and session.runner_task is not asyncio.current_task()
            ):
                try:
                    await asyncio.wait_for(session.runner_task, timeout=2.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    session.runner_task.cancel()
                    await asyncio.gather(session.runner_task, return_exceptions=True)
                except Exception:
                    # Transport may already have aborted before runner_task exited cleanly.
                    pass
        finally:
            self._sessions.pop(session_id, None)
            self._event_sequences.pop(session_id, None)

    async def shutdown(self) -> None:
        self._closed = True
        for session_id in tuple(self._sessions):
            try:
                await self.close_session(
                    CloseProviderSession(
                        session_id=session_id,
                        reason=CloseRequestReason.DAEMON_SHUTDOWN,
                    )
                )
            except Exception:
                pass
            finally:
                with contextlib.suppress(Exception):
                    await self.wait_publications(session_id)

    async def _session_loop(self, session_id: UUID) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            return
        fault_attempts = 0
        first_connect = True
        try:
            while not session.close_requested:
                # Clear before snapshotting debug_text_enabled so toggles arriving during connect trigger a fresh reload.
                session.config_reload_event.clear()
                resumption_handle = session.resumption_handle
                active_request = session.request.model_copy(
                    update={"debug_text_enabled": session.debug_text_enabled}
                )
                ctx = self._session_factory(
                    active_request,
                    session.api_key,
                    resumption_handle,
                )
                entered = False
                try:
                    enter_task = asyncio.create_task(ctx.__aenter__())
                    close_wait_task = asyncio.create_task(session.close_requested_event.wait())
                    try:
                        done, pending = await asyncio.wait(
                            (enter_task, close_wait_task),
                            timeout=self._config.connect_timeout_s,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                        if not done:
                            raise asyncio.TimeoutError
                        if close_wait_task in done and session.close_requested:
                            if (
                                enter_task in done
                                and not enter_task.cancelled()
                                and enter_task.exception() is None
                            ):
                                entered = True
                            break
                        live_session = enter_task.result()
                        entered = True
                    finally:
                        if not close_wait_task.done():
                            close_wait_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await close_wait_task
                        if not entered:
                            if not enter_task.done():
                                enter_task.cancel()
                                await asyncio.gather(enter_task, return_exceptions=True)
                            elif (
                                not enter_task.cancelled()
                                and enter_task.exception() is None
                            ):
                                entered = True
                    if first_connect:
                        first_connect = False
                        session.ready_event.set()
                    else:
                        async with session.publish_lock:
                            if (
                                session.voice_clone_enabled
                                and session.tts_fallback_active
                                and self._tts_scheduler.has_ready_model(
                                    session.voice_clone_tts_model
                                )
                            ):
                                session.tts_fallback_active = False
                                if session.mapper is not None:
                                    session.mapper.reset_partial_audio()
                            await self._publish_events(
                                session,
                                (self._operational_health(session),),
                            )
                    if session.voice_clone_enabled:
                        self._raise_if_tts_failed(session)
                        if session.tts_worker_task is None or session.tts_worker_task.done():
                            session.tts_worker_task = asyncio.create_task(
                                self._tts_worker(session)
                            )
                    go_away, config_reload, healthy_traffic = (
                        await self._run_live_connection(
                            session,
                            live_session,
                        )
                    )
                    if healthy_traffic:
                        fault_attempts = 0
                    if session.close_requested:
                        break
                    if config_reload:
                        if session.mapper is not None and (
                            not session.voice_clone_enabled or session.tts_fallback_active
                        ):
                            session.mapper.reset_partial_audio()
                        continue
                    if go_away:
                        if session.mapper is not None and (
                            not session.voice_clone_enabled or session.tts_fallback_active
                        ):
                            session.mapper.reset_partial_audio()
                        async with session.publish_lock:
                            await self._publish_events(
                                session,
                                (self._health(session, ProviderState.RESTARTING),),
                            )
                        continue
                    # Unexpected clean EOF from server: reconnect boundedly.
                    raise ConnectionError("gemini_live_stream_ended")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if session.close_requested:
                        break
                    if first_connect:
                        session.startup_error = exc
                        session.ready_event.set()
                        return
                    if resumption_handle is not None:
                        session.resumption_handle = None
                    code = classify_gemini_error(exc)
                    if code in {
                        SafeErrorCode.PROVIDER_AUTH_FAILED,
                        SafeErrorCode.UNSUPPORTED_LANGUAGE,
                    }:
                        await self._stop_tts_worker(session)
                        await self._publish_error(session, code, retryable=False)
                        await self._publish_closed(
                            session,
                            SessionCloseReason.PROVIDER_FAILURE,
                        )
                        return
                    fault_attempts += 1
                    if fault_attempts > self._config.max_reconnect_attempts:
                        await self._stop_tts_worker(session)
                        await self._publish_error(session, code, retryable=True)
                        await self._publish_closed(
                            session,
                            SessionCloseReason.PROVIDER_FAILURE,
                        )
                        return
                    if session.mapper is not None and (
                        not session.voice_clone_enabled or session.tts_fallback_active
                    ):
                        session.mapper.reset_partial_audio()
                    async with session.publish_lock:
                        await self._publish_events(
                            session,
                            (
                                self._health(
                                    session,
                                    ProviderState.RESTARTING,
                                    safe_code=code,
                                ),
                            ),
                        )
                    delay = self._config.reconnect_backoff_base_s * (
                        2 ** (fault_attempts - 1)
                    )
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(
                            session.close_requested_event.wait(),
                            timeout=delay,
                        )
                finally:
                    if entered:
                        await ctx.__aexit__(None, None, None)

            await self._stop_tts_worker(session)
            await self._publish_closed(
                session,
                session.requested_close_reason or SessionCloseReason.USER_STOP,
            )
        finally:
            await self._stop_tts_worker(session)
            session.closed = True
            session.ready_event.set()
            session.closed_event.set()

    def _enqueue_tts_segment(self, session: _GeminiSession, text: str) -> None:
        tts_queue = session.tts_queue
        if tts_queue is None or not text:
            return
        segment = _TtsSegment(
            text=text,
            stream_id=session.stream_id,
            utterance_id=session.utterance_id,
        )
        try:
            tts_queue.put_nowait(segment)
        except asyncio.QueueFull:
            items: list[_TtsSegment] = []
            while True:
                try:
                    items.append(tts_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            items.append(segment)
            compacted: list[_TtsSegment] = []
            for item in items:
                if (
                    compacted
                    and compacted[-1].stream_id == item.stream_id
                    and compacted[-1].utterance_id == item.utterance_id
                ):
                    merged = coalesce_tts_text(
                        compacted[-1].text,
                        item.text,
                        max_chars=self._config.voice_clone_max_coalesced_chars,
                    )
                    if merged is not None:
                        compacted[-1] = _TtsSegment(
                            text=merged,
                            stream_id=item.stream_id,
                            utterance_id=item.utterance_id,
                        )
                        continue
                compacted.append(item)
            if tts_queue.maxsize > 0 and len(compacted) > tts_queue.maxsize:
                compacted = compacted[-tts_queue.maxsize :]
            for item in compacted:
                with contextlib.suppress(asyncio.QueueFull):
                    tts_queue.put_nowait(item)

    @staticmethod
    def _raise_if_tts_failed(session: _GeminiSession) -> None:
        if not session.tts_failed_event.is_set():
            return
        exc = session.tts_error
        session.tts_error = None
        session.tts_failed_event.clear()
        if exc is not None:
            raise exc

    async def _stop_tts_worker(self, session: _GeminiSession) -> None:
        task = session.tts_worker_task
        session.tts_worker_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _publish_batch_events(
        self,
        session: _GeminiSession,
        events: tuple[object, ...],
    ) -> None:
        step = self._config.publish_batch_frames
        for offset in range(0, len(events), step):
            chunk = events[offset : offset + step]
            audio_events = [
                item
                for item in chunk
                if isinstance(item, ProviderAudioDelta)
            ]
            next_audio_seq = (
                audio_events[-1].sequence + 1 if audio_events else None
            )

            def _advance_committed_audio(
                seq: int | None = next_audio_seq,
            ) -> None:
                if seq is not None:
                    session.committed_audio_sequence = seq

            await self._publish_events(
                session,
                chunk,
                on_commit=_advance_committed_audio,
            )

    def _drain_tts_coalesced(
        self,
        tts_queue: asyncio.Queue[_TtsSegment],
        segment: _TtsSegment,
    ) -> tuple[_TtsSegment, _TtsSegment | None]:
        while True:
            try:
                nxt = tts_queue.get_nowait()
            except asyncio.QueueEmpty:
                return segment, None
            merged = coalesce_tts_text(
                segment.text,
                nxt.text,
                max_chars=self._config.voice_clone_max_coalesced_chars,
            )
            if merged is None:
                return segment, nxt
            segment = _TtsSegment(
                text=merged,
                stream_id=nxt.stream_id,
                utterance_id=nxt.utterance_id,
            )

    async def _wait_tts_budget(
        self,
        session: _GeminiSession,
        tts_queue: asyncio.Queue[_TtsSegment],
        segment: _TtsSegment,
        deferred_segment: _TtsSegment | None,
        wait_s: float,
    ) -> tuple[_TtsSegment, _TtsSegment | None]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, wait_s)
        while not session.close_requested and not session.tts_fallback_active:
            remaining = deadline - loop.time()
            if remaining <= 0.0:
                return segment, deferred_segment
            close_task = asyncio.create_task(session.close_requested_event.wait())
            queue_task: asyncio.Task[_TtsSegment] | None = (
                asyncio.create_task(tts_queue.get()) if deferred_segment is None else None
            )
            wait_tasks: list[asyncio.Task[Any]] = [close_task]
            if queue_task is not None:
                wait_tasks.append(queue_task)
            try:
                done, pending = await asyncio.wait(
                    wait_tasks,
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if not done or session.close_requested:
                    return segment, deferred_segment
                if queue_task is not None and queue_task in done:
                    nxt = queue_task.result()
                    merged = coalesce_tts_text(
                        segment.text,
                        nxt.text,
                        max_chars=self._config.voice_clone_max_coalesced_chars,
                    )
                    if merged is not None:
                        segment = _TtsSegment(
                            text=merged,
                            stream_id=nxt.stream_id,
                            utterance_id=nxt.utterance_id,
                        )
                    else:
                        deferred_segment = nxt
            finally:
                for task in wait_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*wait_tasks, return_exceptions=True)
        return segment, deferred_segment

    async def _activate_tts_fallback(
        self,
        session: _GeminiSession,
        tts_queue: asyncio.Queue[_TtsSegment],
    ) -> None:
        async with session.publish_lock:
            if session.tts_fallback_active or session.closed_published or session.close_requested:
                return
            session.tts_fallback_active = True
            while True:
                try:
                    tts_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            if session.mapper is not None:
                session.mapper.reset_partial_audio()
            await self._publish_events(
                session,
                (self._operational_health(session),),
            )

    async def _synthesize_tts_segment(
        self,
        session: _GeminiSession,
        stream_factory: TtsStreamFactory,
        mapper: GeminiEventMapper,
        segment: _TtsSegment,
        model_id: str,
    ) -> None:
        self._tts_scheduler.record_request(model_id)
        emitted_any_audio = False
        assert session.voice_id is not None
        try:
            async for raw_pcm in stream_factory(
                segment.text,
                model_id,
                session.voice_id,
                session.api_key,
            ):
                if session.close_requested or session.tts_fallback_active:
                    return
                if not raw_pcm:
                    continue
                async with session.publish_lock:
                    if (
                        session.closed_published
                        or session.close_requested
                        or session.tts_fallback_active
                    ):
                        return
                    audio_events = mapper.slice_pcm(
                        raw_pcm,
                        stream_id=segment.stream_id,
                        utterance_id=segment.utterance_id,
                        now_ns=self._now_ns(),
                    )
                    if audio_events:
                        emitted_any_audio = True
                        await self._publish_batch_events(session, audio_events)
            if not session.close_requested and not session.tts_fallback_active:
                async with session.publish_lock:
                    if (
                        session.closed_published
                        or session.close_requested
                        or session.tts_fallback_active
                    ):
                        return
                    tail_events = mapper.slice_pcm(
                        b"",
                        stream_id=segment.stream_id,
                        utterance_id=segment.utterance_id,
                        now_ns=self._now_ns(),
                        pad_final=True,
                    )
                    if tail_events:
                        await self._publish_batch_events(session, tail_events)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not session.close_requested and not session.tts_fallback_active:
                if emitted_any_audio:
                    async with session.publish_lock:
                        if (
                            not session.closed_published
                            and not session.close_requested
                            and not session.tts_fallback_active
                        ):
                            tail_events = mapper.slice_pcm(
                                b"",
                                stream_id=segment.stream_id,
                                utterance_id=segment.utterance_id,
                                now_ns=self._now_ns(),
                                pad_final=True,
                            )
                            if tail_events:
                                await self._publish_batch_events(session, tail_events)
                    raise _PartialAudioEmittedError from exc
                async with session.publish_lock:
                    if not session.tts_fallback_active:
                        mapper.reset_partial_audio()
            raise

    async def _tts_worker(self, session: _GeminiSession) -> None:
        tts_queue = session.tts_queue
        mapper = session.mapper
        assert tts_queue is not None
        assert mapper is not None
        assert session.voice_id is not None
        factory_ctx = (
            contextlib.nullcontext(self._tts_stream_factory)
            if self._tts_stream_factory is not None
            else open_default_tts_stream_factory(
                api_key=session.api_key,
                api_version=self._config.api_version,
                prewarm_model=session.voice_clone_tts_model,
            )
        )
        deferred_segment: _TtsSegment | None = None
        try:
            async with factory_ctx as stream_factory:
                while not session.close_requested:
                    if deferred_segment is not None:
                        segment = deferred_segment
                        deferred_segment = None
                    else:
                        segment = await tts_queue.get()
                    if session.close_requested:
                        return
                    if session.tts_fallback_active:
                        session.tts_in_flight = False
                        continue
                    session.tts_in_flight = True
                    try:
                        segment, deferred_segment = self._drain_tts_coalesced(tts_queue, segment)

                        tried_models: set[str] = set()
                        while not session.close_requested and not session.tts_fallback_active:
                            decision = self._tts_scheduler.next_decision(
                                session.voice_clone_tts_model,
                                exclude=tried_models,
                            )
                            if decision.action == "wait":
                                segment, deferred_segment = await self._wait_tts_budget(
                                    session,
                                    tts_queue,
                                    segment,
                                    deferred_segment,
                                    decision.wait_s,
                                )
                                continue
                            if decision.action == "fallback" or decision.model_id is None:
                                await self._activate_tts_fallback(session, tts_queue)
                                deferred_segment = None
                                break

                            model_id = decision.model_id
                            try:
                                await self._synthesize_tts_segment(
                                    session,
                                    stream_factory,
                                    mapper,
                                    segment,
                                    model_id,
                                )
                                break
                            except _PartialAudioEmittedError as partial_exc:
                                orig = partial_exc.__cause__
                                if orig is not None:
                                    rate_limit = parse_tts_rate_limit(orig)
                                    if rate_limit is not None:
                                        self._tts_scheduler.record_rate_limit(
                                            model_id,
                                            cooldown_s=rate_limit.cooldown_s,
                                        )
                                        if (
                                            self._tts_scheduler.next_decision(
                                                session.voice_clone_tts_model
                                            ).action
                                            == "fallback"
                                        ):
                                            await self._activate_tts_fallback(
                                                session, tts_queue
                                            )
                                            deferred_segment = None
                                        break
                                    raise orig from None
                                break
                            except Exception as exc:
                                rate_limit = parse_tts_rate_limit(exc)
                                if rate_limit is not None:
                                    self._tts_scheduler.record_rate_limit(
                                        model_id,
                                        cooldown_s=rate_limit.cooldown_s,
                                    )
                                    tried_models.add(model_id)
                                    continue
                                raise
                    finally:
                        session.tts_in_flight = deferred_segment is not None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not session.close_requested:
                session.tts_error = exc
                session.tts_failed_event.set()
        finally:
            session.tts_in_flight = False
            mapper.reset_partial_audio()
            mapper.rollback_audio_sequence(session.committed_audio_sequence)

    async def _run_live_connection(
        self,
        session: _GeminiSession,
        live_session: Any,
    ) -> tuple[bool, bool, bool]:
        go_away_seen = False
        config_reload_seen = False
        healthy_traffic = False
        stop_connection = asyncio.Event()
        loop = asyncio.get_running_loop()
        segmenter = (
            TranslationSegmenter(
                min_chars=self._config.voice_clone_min_segment_chars,
                max_chars=self._config.voice_clone_max_segment_chars,
            )
            if session.voice_clone_enabled
            else None
        )

        def effective_min_chars() -> int:
            base = self._config.voice_clone_min_segment_chars
            if self._tts_scheduler.is_budget_pressured(session.voice_clone_tts_model):
                return min(
                    self._config.voice_clone_max_segment_chars,
                    max(base, COALESCED_SEGMENT_MIN_CHARS),
                )
            return base
        idle_timer: asyncio.TimerHandle | None = None

        def cancel_idle_timer() -> None:
            nonlocal idle_timer
            if idle_timer is not None:
                idle_timer.cancel()
                idle_timer = None

        def on_idle_flush() -> None:
            nonlocal idle_timer
            idle_timer = None
            if (
                segmenter is None
                or session.close_requested
                or session.tts_fallback_active
                or stop_connection.is_set()
            ):
                return
            flushed = segmenter.flush()
            if flushed:
                self._enqueue_tts_segment(session, flushed)

        def arm_idle_timer(delay_ms: int | None = None) -> None:
            nonlocal idle_timer
            cancel_idle_timer()
            if (
                segmenter is not None
                and segmenter.has_buffered_text()
                and not session.close_requested
                and not session.tts_fallback_active
                and not stop_connection.is_set()
            ):
                effective_ms = (
                    self._config.voice_clone_idle_flush_ms
                    if delay_ms is None
                    else delay_ms
                )
                idle_timer = loop.call_later(
                    effective_ms / 1000.0,
                    on_idle_flush,
                )

        async def send_pending() -> None:
            if not session.pending_input_batch:
                return
            payload = bytes(session.pending_input_batch)
            await live_session.send_realtime_input(
                audio=types.Blob(
                    data=payload,
                    mime_type=f"audio/pcm;rate={GEMINI_INPUT_RATE_HZ}",
                )
            )
            del session.pending_input_batch[: len(payload)]

        async def sender() -> None:
            max_batch_bytes = GEMINI_INPUT_FRAME_BYTES * max(
                1, self._config.input_batch_ms // GEMINI_FRAME_DURATION_MS
            )
            idle_timeout = self._config.input_idle_flush_ms / 1000.0
            await send_pending()
            while not session.close_requested and not stop_connection.is_set():
                try:
                    chunk = await asyncio.wait_for(
                        session.input_queue.get(),
                        timeout=idle_timeout if session.pending_input_batch else 0.25,
                    )
                except asyncio.TimeoutError:
                    await send_pending()
                    continue

                if chunk is None:
                    await send_pending()
                    return

                session.pending_input_batch.extend(chunk)
                if len(session.pending_input_batch) >= max_batch_bytes:
                    await send_pending()

        async def receiver() -> None:
            nonlocal go_away_seen, healthy_traffic
            mapper = session.mapper
            assert mapper is not None
            while not session.close_requested and not stop_connection.is_set():
                yielded_any = False
                interaction_complete = False
                async for message in live_session.receive():
                    yielded_any = True
                    if session.close_requested:
                        return
                    new_handle = extract_resumption_handle(message)
                    if new_handle is not None:
                        session.resumption_handle = new_handle
                    if has_go_away(message):
                        go_away_seen = True
                    server_content = getattr(message, "server_content", None)
                    turn_done = _is_interaction_complete(server_content)

                    if session.voice_clone_enabled:
                        assert segmenter is not None
                        tts_queue = session.tts_queue
                        assert tts_queue is not None
                        if (
                            not session.tts_fallback_active
                            and not session.tts_in_flight
                            and _has_turn_output(message, server_content)
                            and self._tts_scheduler.next_decision(
                                session.voice_clone_tts_model
                            ).action
                            == "fallback"
                        ):
                            cancel_idle_timer()
                            segmenter.clear()
                            await self._activate_tts_fallback(session, tts_queue)
                        if session.tts_fallback_active:
                            cancel_idle_timer()
                            segmenter.clear()
                            async with session.publish_lock:
                                mapped = mapper.map_message(
                                    message,
                                    stream_id=session.stream_id,
                                    utterance_id=session.utterance_id,
                                    debug_text_enabled=session.debug_text_enabled,
                                    now_ns=self._now_ns(),
                                    suppress_audio=False,
                                )
                                if mapped:
                                    healthy_traffic = True
                                    await self._publish_batch_events(session, mapped)
                                if (
                                    turn_done
                                    and not session.close_requested
                                    and self._tts_scheduler.has_ready_model(
                                        session.voice_clone_tts_model
                                    )
                                ):
                                    session.tts_fallback_active = False
                                    mapper.reset_partial_audio()
                                    await self._publish_events(
                                        session,
                                        (self._health(session, ProviderState.READY),),
                                    )
                        else:
                            out_text, out_finished = extract_output_transcription(message)
                            if out_text:
                                healthy_traffic = True
                                cancel_idle_timer()
                                for seg in segmenter.push(
                                    out_text,
                                    min_chars=effective_min_chars(),
                                ):
                                    self._enqueue_tts_segment(session, seg)
                                arm_idle_timer()
                            if go_away_seen:
                                cancel_idle_timer()
                                flushed = segmenter.flush()
                                if flushed:
                                    self._enqueue_tts_segment(session, flushed)
                            elif out_finished or turn_done:
                                cancel_idle_timer()
                                if (
                                    segmenter.buffered_len() >= effective_min_chars()
                                    or self._config.voice_clone_turn_flush_ms == 0
                                ):
                                    flushed = segmenter.flush()
                                    if flushed:
                                        self._enqueue_tts_segment(session, flushed)
                                elif segmenter.has_buffered_text():
                                    segmenter.mark_turn_boundary()
                                    arm_idle_timer(self._config.voice_clone_turn_flush_ms)
                            if session.debug_text_enabled:
                                async with session.publish_lock:
                                    mapped = mapper.map_message(
                                        message,
                                        stream_id=session.stream_id,
                                        utterance_id=session.utterance_id,
                                        debug_text_enabled=session.debug_text_enabled,
                                        now_ns=self._now_ns(),
                                        suppress_audio=True,
                                    )
                                    if mapped:
                                        healthy_traffic = True
                                        await self._publish_batch_events(session, mapped)
                    else:
                        async with session.publish_lock:
                            mapped = mapper.map_message(
                                message,
                                stream_id=session.stream_id,
                                utterance_id=session.utterance_id,
                                debug_text_enabled=session.debug_text_enabled,
                                now_ns=self._now_ns(),
                            )
                            if mapped:
                                healthy_traffic = True
                                await self._publish_batch_events(session, mapped)

                    if go_away_seen:
                        return
                    if turn_done:
                        interaction_complete = True
                if not yielded_any or not interaction_complete:
                    return

        async def watch_reload() -> None:
            nonlocal config_reload_seen
            await session.config_reload_event.wait()
            config_reload_seen = True

        async def watch_tts_failure() -> None:
            await session.tts_failed_event.wait()
            self._raise_if_tts_failed(session)

        send_task = asyncio.create_task(sender())
        recv_task = asyncio.create_task(receiver())
        reload_task = asyncio.create_task(watch_reload())
        tasks: list[asyncio.Task[None]] = [send_task, recv_task, reload_task]
        if session.voice_clone_enabled:
            tasks.append(asyncio.create_task(watch_tts_failure()))
        try:
            done, pending = await asyncio.wait(
                tasks,
                return_when=asyncio.FIRST_COMPLETED,
            )
            stop_connection.set()
            cancel_idle_timer()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                exc = task.exception()
                if exc is not None:
                    raise exc
        finally:
            stop_connection.set()
            cancel_idle_timer()
            if segmenter is not None:
                if not session.close_requested and not session.tts_fallback_active:
                    flushed = segmenter.flush()
                    if flushed:
                        self._enqueue_tts_segment(session, flushed)
                segmenter.clear()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if session.mapper is not None and (
                not session.voice_clone_enabled or session.tts_fallback_active
            ):
                session.mapper.rollback_audio_sequence(session.committed_audio_sequence)

        return go_away_seen, config_reload_seen, healthy_traffic

    @asynccontextmanager
    async def _default_session_factory(
        self,
        request: OpenProviderSession,
        api_key: str,
        resumption_handle: str | None,
    ) -> AsyncIterator[Any]:
        client = genai.Client(
            api_key=api_key,
            http_options={"api_version": self._config.api_version},
        )
        config = build_live_connect_config(
            request,
            resumption_handle=resumption_handle,
        )
        async with client.aio.live.connect(
            model=GEMINI_LIVE_TRANSLATE_MODEL,
            config=config,
        ) as live:
            yield live

    async def _publish_error(
        self,
        session: _GeminiSession,
        code: SafeErrorCode,
        *,
        retryable: bool,
    ) -> None:
        async with session.publish_lock:
            await self._publish_events(
                session,
                (
                    make_provider_error(
                        session_id=session.request.session_id,
                        direction_id=session.request.direction_id,
                        event_sequence=self._next_event_sequence(
                            session.request.session_id
                        ),
                        code=code,
                        retryable=retryable,
                    ),
                ),
            )

    async def _publish_closed(
        self,
        session: _GeminiSession,
        reason: SessionCloseReason,
    ) -> None:
        async with session.publish_lock:
            if session.closed_published:
                session.closed = True
                session.closed_event.set()
                return

            def _mark_closed() -> None:
                session.closed_published = True
                session.closed = True
                session.closed_event.set()

            await self._publish_events(
                session,
                (
                    ProviderSessionClosed(
                        session_id=session.request.session_id,
                        direction_id=session.request.direction_id,
                        event_sequence=self._next_event_sequence(
                            session.request.session_id
                        ),
                        reason=reason,
                    ),
                ),
                on_commit=_mark_closed,
            )

    async def _publish_events(
        self,
        session: _GeminiSession,
        batch: tuple[object, ...],
        *,
        on_commit: Callable[[], None] | None = None,
    ) -> None:
        if not batch:
            return
        committed = False

        def commit() -> None:
            nonlocal committed
            committed = True
            if on_commit is not None:
                on_commit()

        await session.publish(batch, commit)
        if not committed:
            raise RuntimeError("provider_publication_not_committed")

    def _operational_health(self, session: _GeminiSession) -> ProviderHealth:
        if session.voice_clone_enabled and session.tts_fallback_active:
            return self._health(
                session,
                ProviderState.DEGRADED,
                safe_code=SafeErrorCode.RATE_LIMITED,
            )
        return self._health(session, ProviderState.READY)

    def _health(
        self,
        session: _GeminiSession,
        state: ProviderState,
        *,
        safe_code: SafeErrorCode | None = None,
    ) -> ProviderHealth:
        safe_error = (
            SafeErrorSummary(
                code=safe_code,
                message=SAFE_ERROR_MESSAGES[safe_code],
                retryable=True,
            )
            if safe_code is not None
            else None
        )
        return ProviderHealth(
            session_id=session.request.session_id,
            direction_id=session.request.direction_id,
            event_sequence=self._next_event_sequence(session.request.session_id),
            provider_id=ProviderId.GEMINI,
            provider_name=GEMINI_PROVIDER_NAME,
            state=state,
            models=(
                ModelHealth(
                    kind=ModelKind.SPEECH_TO_SPEECH,
                    id=session.model_id,
                    state=(
                        ModelState.READY
                        if state in {ProviderState.READY, ProviderState.DEGRADED}
                        else ModelState.LOADING
                    ),
                    device=ComputeDevice.CLOUD,
                    safe_error_code=safe_code.value if safe_code is not None else None,
                ),
            ),
            queues=ProviderQueues(
                provider_input_buffered_ms=session.input_queue.qsize()
                * GEMINI_FRAME_DURATION_MS,
                provider_output_buffered_ms=0,
                queue_lag_ms=0,
            ),
            safe_error=safe_error,
        )

    def _require_session(self, session_id: UUID) -> _GeminiSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise GeminiProviderProtocolError("open_session_required")
        return session

    @staticmethod
    def _validate_io_formats(input_fmt: PcmFormat, output_fmt: PcmFormat) -> None:
        for value, expected_rate in (
            (input_fmt, GEMINI_INPUT_RATE_HZ),
            (output_fmt, GEMINI_OUTPUT_RATE_HZ),
        ):
            if value.channels != 1 or value.sample_format is not SampleFormat.S16LE:
                raise GeminiProviderProtocolError("unsupported_pcm_format")
            if value.frame_duration_ms != GEMINI_FRAME_DURATION_MS:
                raise GeminiProviderProtocolError("unsupported_frame_duration")
            if value.sample_rate_hz != expected_rate:
                raise GeminiProviderProtocolError("unsupported_sample_rate")

    @staticmethod
    def _validate_frame(session: _GeminiSession, frame: ProviderInputFrame) -> None:
        if frame.session_id != session.request.session_id:
            raise GeminiProviderProtocolError("session_identity_mismatch")
        if frame.direction_id != session.request.direction_id:
            raise GeminiProviderProtocolError("direction_identity_mismatch")
        if frame.channels != 1 or frame.sample_format != SampleFormat.S16LE:
            raise GeminiProviderProtocolError("unsupported_pcm_format")
        if frame.sample_rate_hz != GEMINI_INPUT_RATE_HZ:
            raise GeminiProviderProtocolError("unsupported_sample_rate")
        if frame.frame_duration_ms != GEMINI_FRAME_DURATION_MS:
            raise GeminiProviderProtocolError("unsupported_frame_duration")
        if frame.target_language_code != session.request.target_language_code:
            raise GeminiProviderProtocolError("target_language_mismatch")
        if len(frame.pcm) != GEMINI_INPUT_FRAME_BYTES:
            raise GeminiProviderProtocolError("pcm_length_mismatch")
        if frame.sequence != session.next_input_sequence:
            raise GeminiProviderProtocolError("input_sequence_mismatch")
        if session.pinned_stream_id is None:
            session.pinned_stream_id = frame.stream_id
            session.pinned_utterance_id = frame.utterance_id
        else:
            if frame.stream_id != session.pinned_stream_id:
                raise GeminiProviderProtocolError("stream_identity_mismatch")
            if frame.utterance_id != session.pinned_utterance_id:
                raise GeminiProviderProtocolError("utterance_identity_mismatch")
        session.next_input_sequence += 1
        session.stream_id = frame.stream_id
        session.utterance_id = frame.utterance_id

    def _next_event_sequence(self, session_id: UUID) -> int:
        next_value = self._event_sequences.get(session_id, 0) + 1
        self._event_sequences[session_id] = next_value
        return next_value


def _has_turn_output(message: Any, server_content: Any) -> bool:
    if server_content is None:
        return False
    model_turn = getattr(server_content, "model_turn", None)
    if model_turn is not None and getattr(model_turn, "parts", None):
        return True
    out_text, _ = extract_output_transcription(message)
    return bool(out_text)


def _is_interaction_complete(server_content: Any) -> bool:
    if server_content is None:
        return False
    status = getattr(server_content, "interaction_status", None)
    status_enum = getattr(types, "InteractionStatus", None)
    if status is not None and status_enum is not None:
        unspecified = getattr(status_enum, "INTERACTION_STATUS_UNSPECIFIED", None)
        if status != unspecified:
            return status == getattr(status_enum, "IDLE", None)
    return bool(getattr(server_content, "turn_complete", False))


def _close_reason(reason: CloseRequestReason) -> SessionCloseReason:
    return {
        CloseRequestReason.USER_STOP: SessionCloseReason.USER_STOP,
        CloseRequestReason.ROUTE_REMOVED: SessionCloseReason.ROUTE_REMOVED,
        CloseRequestReason.DEVICE_UNAVAILABLE: SessionCloseReason.DEVICE_UNAVAILABLE,
        CloseRequestReason.PROVIDER_SWITCH: SessionCloseReason.PROVIDER_SWITCH,
        CloseRequestReason.DAEMON_SHUTDOWN: SessionCloseReason.DAEMON_SHUTDOWN,
    }[reason]
