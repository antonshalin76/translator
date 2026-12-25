"""Async Google Gemini Live Translate runtime backend."""

from __future__ import annotations

import asyncio
from collections import deque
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
    extract_source_language,
    has_go_away,
)
from .local_voice_clone_tts import (
    LocalTtsError,
    LocalTtsNotReadyError,
    LocalTtsWorkerClient,
)
from .provider_contract import (
    AudioDirection,
    CancelUtterance,
    CloseProviderSession,
    CloseRequestReason,
    ComputeDevice,
    DEFAULT_VOICE_CLONE_TTS_MODEL,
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
    is_local_pocket_tts_model,
    is_local_voice_clone_target_language_supported,
    is_local_voice_clone_tts_model,
    make_provider_error,
)
from .quiet_reply import QuietReply
from .vad import VadObserver
from .voice_clone_tts import (
    CLOUD_CLAUSE_MIN_CHARS,
    COALESCED_SEGMENT_MIN_CHARS,
    LOCAL_CLAUSE_MIN_CHARS,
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
_MAX_LOCAL_TTS_RESTARTS = 2
_CLOUD_PREFETCH_QUEUE_MAX_CHUNKS = 64
_VAD_LONG_GAP_NS = 2_000_000_000


class GeminiProviderProtocolError(ValueError):
    pass


class _PartialAudioEmittedError(Exception):
    pass


class _PocketTtsUnavailableError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class _TtsSegment:
    text: str
    stream_id: UUID
    utterance_id: UUID
    turn_id: int = 0
    fallback_epoch: int = 0
    confirm_future: asyncio.Future[bool] | None = None


async def _aclose_if_possible(ait: Any) -> None:
    if ait is None:
        return
    aclose = getattr(ait, "aclose", None)
    if callable(aclose):
        with contextlib.suppress(Exception):
            await aclose()


@dataclass(slots=True)
class _CloudPrefetch:
    segment: _TtsSegment
    model_id: str
    chunks: asyncio.Queue[bytes | BaseException | None]
    task: asyncio.Task[None]
    rate_limit_recorded: bool = False

    async def cancel(self) -> None:
        if not self.task.done():
            self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


@dataclass(slots=True)
class _GeminiSession:
    request: OpenProviderSession
    publish: PublishEvents
    api_key: str
    model_id: str
    stream_id: UUID
    utterance_id: UUID
    debug_text_enabled: bool
    source_language: str | None = None
    voice_clone_enabled: bool = False
    voice_clone_tts_model: str = DEFAULT_VOICE_CLONE_TTS_MODEL
    cloud_tts_model: str = DEFAULT_VOICE_CLONE_TTS_MODEL
    local_tts_requested: bool = False
    local_language_supported: bool = True
    a3_initial_cloud_dispatch_pending: bool = False
    local_restart_count: int = 0
    local_tts_permanently_failed: bool = False
    cloud_routed_turn_id: int | None = None
    local_force_cloud_next_segment: bool = False
    voice_id: str | None = None
    publish_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    input_queue: asyncio.Queue[tuple[int, bytes] | None] = field(
        default_factory=lambda: asyncio.Queue(maxsize=_INPUT_QUEUE_MAX_FRAMES)
    )
    pending_input_batch: bytearray = field(default_factory=bytearray)
    next_input_sequence: int = 0
    pinned_stream_id: UUID | None = None
    pinned_utterance_id: UUID | None = None
    runner_task: asyncio.Task[None] | None = None
    tts_queue: asyncio.Queue[_TtsSegment] | None = None
    tts_pending_segments: deque[_TtsSegment] = field(default_factory=deque)
    tts_worker_task: asyncio.Task[None] | None = None
    tts_error: BaseException | None = None
    tts_failed_event: asyncio.Event = field(default_factory=asyncio.Event)
    tts_fallback_active: bool = False
    tts_fallback_epoch: int = 0
    tts_fallback_event: asyncio.Event = field(default_factory=asyncio.Event)
    tts_fallback_safe_code: SafeErrorCode = SafeErrorCode.RATE_LIMITED
    tts_in_flight: bool = False
    current_turn_id: int = 0
    current_turn_suppressed_native_audio: bool = False
    last_tts_audio_turn_id: int | None = None
    tts_fallback_suppress_turn_id: int | None = None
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
    quiet_reply: QuietReply = field(default_factory=QuietReply)
    vad_observer: VadObserver | None = None
    vad_started: bool = False
    last_vad_audio_ns: int | None = None
    vad_next_sequence: int = 0
    vad_gap_offsets: list[int] = field(default_factory=list)


class GeminiLiveProvider:
    def __init__(
        self,
        config: GeminiLiveConfig | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        session_factory: SessionFactory | None = None,
        tts_stream_factory: TtsStreamFactory | None = None,
        tts_scheduler: VoiceCloneTtsScheduler | None = None,
        local_tts_client: LocalTtsWorkerClient | None = None,
        vad_observer_factory: Callable[[str], VadObserver] | None = None,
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
        self._local_tts_client = (
            local_tts_client
            if local_tts_client is not None
            else LocalTtsWorkerClient.from_env(self._environ)
        )
        self._vad_observer_factory = vad_observer_factory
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
        local_model_selected = (
            request.voice_clone_enabled
            and is_local_voice_clone_tts_model(request.voice_clone_tts_model)
        )
        pocket_model_selected = (
            request.voice_clone_enabled
            and is_local_pocket_tts_model(request.voice_clone_tts_model)
        )
        local_language_supported = not local_model_selected or (
            is_local_voice_clone_target_language_supported(
                request.voice_clone_tts_model, request.target_language_code
            )
        )
        local_tts_requested = local_model_selected and local_language_supported
        cloud_tts_model = (
            DEFAULT_VOICE_CLONE_TTS_MODEL
            if local_model_selected
            else request.voice_clone_tts_model
        )
        initial_fallback = False
        initial_fallback_code = SafeErrorCode.RATE_LIMITED
        a3_initial_cloud_dispatch_pending = False
        remaining_open_timeout = self._config.connect_timeout_s

        if request.voice_clone_enabled:
            if request.direction_id is not AudioDirection.MICROPHONE:
                raise GeminiProviderProtocolError("voice_clone_unsupported_direction")
            # Pocket TTS must never route utterances to Gemini cloud voice cloning.
            if not pocket_model_selected:
                voice_id = (
                    self._environ.get(self._config.voice_clone_env_name, "").strip()
                    or None
                )
            if pocket_model_selected:
                if not local_language_supported:
                    raise GeminiProviderProtocolError(
                        SafeErrorCode.UNSUPPORTED_LANGUAGE.value
                    )
                started = time.monotonic()
                try:
                    await self._local_tts_client.wait_until_ready(
                        request.voice_clone_tts_model,
                        timeout_s=remaining_open_timeout,
                    )
                except LocalTtsError:
                    raise GeminiProviderProtocolError(
                        SafeErrorCode.PROVIDER_UNAVAILABLE.value
                    ) from None
                if self._closed:
                    raise GeminiProviderProtocolError("provider_closed")
                if request.session_id in self._sessions:
                    raise GeminiProviderProtocolError("duplicate_session")
                remaining_open_timeout -= time.monotonic() - started
                if remaining_open_timeout <= 0.0:
                    raise GeminiProviderProtocolError(
                        SafeErrorCode.PROVIDER_UNAVAILABLE.value
                    )
            elif local_model_selected:
                if local_language_supported:
                    if not self._local_tts_client.is_configured():
                        await self._local_tts_client.stop_worker()
                        raise GeminiProviderProtocolError(
                            SafeErrorCode.PROVIDER_UNAVAILABLE.value
                        )
                    self._local_tts_client.ensure_started(request.voice_clone_tts_model)
                    if not self._local_tts_client.is_ready(
                        request.voice_clone_tts_model
                    ):
                        if voice_id is None:
                            initial_fallback = True
                            initial_fallback_code = SafeErrorCode.PROVIDER_UNAVAILABLE
                        else:
                            initial_fallback = (
                                self._tts_scheduler.next_decision(
                                    cloud_tts_model
                                ).action
                                == "fallback"
                            )
                else:
                    # Target language outside Qwen3-TTS support: never keep GPU worker warm.
                    await self._local_tts_client.stop_worker()
                    if voice_id is None:
                        initial_fallback = True
                        initial_fallback_code = SafeErrorCode.UNSUPPORTED_LANGUAGE
                    else:
                        # A3: with VOICE_ID present, carry the unsupported-language route
                        # unconditionally into initial cloud gemini-3.8-flash-lite-tts
                        # dispatch; S10 rate-limit handling governs cooldowns once attempted.
                        initial_fallback = False
                        a3_initial_cloud_dispatch_pending = True
            else:
                if request.direction_id is AudioDirection.MICROPHONE:
                    await self._local_tts_client.stop_worker()
                if not voice_id:
                    raise GeminiProviderProtocolError(
                        SafeErrorCode.PROVIDER_UNAVAILABLE.value
                    )
                initial_fallback = (
                    self._tts_scheduler.next_decision(cloud_tts_model).action
                    == "fallback"
                )
        elif request.direction_id is AudioDirection.MICROPHONE:
            await self._local_tts_client.stop_worker()

        stream_id = request.session_id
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
            cloud_tts_model=cloud_tts_model,
            local_tts_requested=local_tts_requested,
            local_language_supported=local_language_supported,
            a3_initial_cloud_dispatch_pending=a3_initial_cloud_dispatch_pending,
            voice_id=voice_id,
            tts_queue=(
                asyncio.Queue(maxsize=self._config.voice_clone_queue_max_segments)
                if request.voice_clone_enabled
                else None
            ),
            tts_fallback_active=initial_fallback,
            tts_fallback_safe_code=initial_fallback_code,
        )
        if initial_fallback:
            session.tts_fallback_event.set()
        session.mapper = GeminiEventMapper(
            request,
            next_event_sequence=lambda: self._next_event_sequence(request.session_id),
        )
        self._sessions[request.session_id] = session
        session.runner_task = asyncio.create_task(self._session_loop(request.session_id))

        try:
            await asyncio.wait_for(
                session.ready_event.wait(),
                timeout=remaining_open_timeout,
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
        if session.vad_observer is not None:
            session.vad_observer.close()
        self._sessions.pop(session.request.session_id, None)
        self._event_sequences.pop(session.request.session_id, None)

    def _get_vad_observer(self, session: _GeminiSession) -> VadObserver | None:
        if session.closed or session.close_requested or session.vad_started:
            return session.vad_observer
        session.vad_started = True
        # Failure to allocate an analysis worker must never restart the Live session.
        try:
            direction = session.request.direction_id.value
            if self._vad_observer_factory is not None:
                session.vad_observer = self._vad_observer_factory(direction)
            else:
                session.vad_observer = VadObserver(direction, environ=self._environ)
        except Exception:
            return None
        return session.vad_observer

    async def submit_frame(self, frame: ProviderInputFrame) -> None:
        session = self._require_session(frame.session_id)
        if session.close_requested or session.closed:
            return
        self._validate_frame(session, frame)
        pcm = session.quiet_reply.apply(frame.pcm, frame.capture_monotonic_ns)
        chunk = (frame.sequence, pcm)
        try:
            session.input_queue.put_nowait(chunk)
        except asyncio.QueueFull:
            # Drop oldest queued frame to keep live call audio bounded and low-latency.
            with contextlib.suppress(asyncio.QueueEmpty):
                session.input_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                session.input_queue.put_nowait(chunk)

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
        with contextlib.suppress(Exception):
            await self._local_tts_client.close()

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
                        if session.vad_observer is not None:
                            session.vad_observer.reset()
                        session.last_vad_audio_ns = None
                        async with session.publish_lock:
                            session.source_language = None
                            session.current_turn_id += 1
                            session.current_turn_suppressed_native_audio = False
                            session.tts_fallback_suppress_turn_id = None
                            if (
                                session.voice_clone_enabled
                                and session.tts_fallback_active
                                and self._can_recover_from_native_fallback(session)
                            ):
                                session.tts_fallback_active = False
                                session.tts_fallback_event.clear()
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
                            session.source_language = None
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
                    if isinstance(exc, _PocketTtsUnavailableError) or code in {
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
                        session.source_language = None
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
            if session.vad_observer is not None:
                session.vad_observer.close()
            await self._stop_tts_worker(session)
            session.closed = True
            session.ready_event.set()
            session.closed_event.set()

    def _local_tts_ready(self, session: _GeminiSession) -> bool:
        return (
            session.local_tts_requested
            and not session.local_tts_permanently_failed
            and self._local_tts_client.is_ready(session.voice_clone_tts_model)
        )

    def _effective_route_is_local(
        self,
        session: _GeminiSession,
        turn_id: int,
    ) -> bool:
        if session.local_force_cloud_next_segment:
            return False
        if session.cloud_routed_turn_id == turn_id:
            return False
        return self._local_tts_ready(session)

    def _can_dispatch_local_for_segment(
        self,
        session: _GeminiSession,
        segment: _TtsSegment,
    ) -> bool:
        return self._effective_route_is_local(session, segment.turn_id)

    def _can_synthesize_now(self, session: _GeminiSession) -> bool:
        if self._effective_route_is_local(session, session.current_turn_id):
            return True
        if session.a3_initial_cloud_dispatch_pending and session.voice_id is not None:
            return True
        if session.voice_id is not None:
            return (
                self._tts_scheduler.next_decision(session.cloud_tts_model).action
                != "fallback"
            )
        return False

    def _can_recover_from_native_fallback(self, session: _GeminiSession) -> bool:
        if self._local_tts_ready(session):
            return True
        if session.voice_id is not None:
            return self._tts_scheduler.has_ready_model(session.cloud_tts_model)
        return False

    def _fallback_safe_code_for_unavailable(
        self, session: _GeminiSession
    ) -> SafeErrorCode:
        if is_local_voice_clone_tts_model(session.voice_clone_tts_model):
            if not session.local_language_supported and session.voice_id is None:
                return SafeErrorCode.UNSUPPORTED_LANGUAGE
            if session.voice_id is None:
                return SafeErrorCode.PROVIDER_UNAVAILABLE
        return SafeErrorCode.RATE_LIMITED

    def _schedule_local_restart(self, session: _GeminiSession) -> None:
        if (
            not session.local_tts_requested
            or is_local_pocket_tts_model(session.voice_clone_tts_model)
            or session.local_tts_permanently_failed
            or session.close_requested
            or not self._local_tts_client.is_configured()
        ):
            return
        if session.local_restart_count < _MAX_LOCAL_TTS_RESTARTS:
            session.local_restart_count += 1
            self._local_tts_client.ensure_started(session.voice_clone_tts_model)
        else:
            session.local_tts_permanently_failed = True

    def _ensure_local_worker_recovery(self, session: _GeminiSession) -> None:
        """Apply bounded restart budget when local startup failed or worker exited while idle."""
        if (
            not session.local_tts_requested
            or session.local_tts_permanently_failed
            or session.close_requested
        ):
            return
        model_id = session.voice_clone_tts_model
        if self._local_tts_client.is_ready(model_id):
            return
        if self._local_tts_client.is_starting(model_id):
            return
        if not self._local_tts_client.is_configured():
            # Do not permanently latch failure on transient quarantine markers during
            # atomic reference replacement; consume zero restarts and retry once clear.
            return
        self._schedule_local_restart(session)

    @staticmethod
    def _segment_stale(session: _GeminiSession, segment: _TtsSegment) -> bool:
        return (
            session.tts_fallback_active
            or segment.fallback_epoch != session.tts_fallback_epoch
        )

    @staticmethod
    def _segment_discarded(segment: _TtsSegment) -> bool:
        fut = segment.confirm_future
        return fut is not None and fut.done() and (
            fut.cancelled() or fut.exception() is not None or not fut.result()
        )

    async def _await_segment_confirmation(
        self,
        session: _GeminiSession,
        segment: _TtsSegment,
    ) -> bool:
        confirm_future = segment.confirm_future
        if confirm_future is None:
            return True
        if session.close_requested or self._segment_stale(session, segment):
            return False
        if confirm_future.done():
            return (
                not confirm_future.cancelled()
                and confirm_future.exception() is None
                and bool(confirm_future.result())
            )
        close_task = asyncio.create_task(session.close_requested_event.wait())
        fallback_task = asyncio.create_task(session.tts_fallback_event.wait())
        try:
            await asyncio.wait(
                (confirm_future, close_task, fallback_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in (close_task, fallback_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(close_task, fallback_task, return_exceptions=True)
        if session.close_requested or self._segment_stale(session, segment):
            return False
        return (
            confirm_future.done()
            and not confirm_future.cancelled()
            and confirm_future.exception() is None
            and bool(confirm_future.result())
        )

    @staticmethod
    def _can_coalesce_segments(
        session: _GeminiSession,
        left: _TtsSegment,
        right: _TtsSegment,
    ) -> bool:
        if left.confirm_future is not None or right.confirm_future is not None:
            return False
        if (
            left.stream_id != right.stream_id
            or left.utterance_id != right.utterance_id
            or left.fallback_epoch != right.fallback_epoch
        ):
            return False
        # Preserve turn boundaries whenever a local/cloud voice-clone cutover can occur
        # so text from a cloud-routed turn is never merged under a newer turn's ID.
        if getattr(session, "local_tts_requested", False) and left.turn_id != right.turn_id:
            return False
        return True

    def _enqueue_tts_segment(
        self,
        session: _GeminiSession,
        text: str,
        *,
        turn_id: int | None = None,
    ) -> None:
        tts_queue = session.tts_queue
        if tts_queue is None or not text:
            return
        segment = _TtsSegment(
            text=text,
            stream_id=session.stream_id,
            utterance_id=session.utterance_id,
            turn_id=getattr(session, "current_turn_id", 0)
            if turn_id is None
            else turn_id,
            fallback_epoch=getattr(session, "tts_fallback_epoch", 0),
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
            items = [item for item in items if not self._segment_discarded(item)]
            items.append(segment)
            compacted: list[_TtsSegment] = []
            for item in items:
                if compacted and self._can_coalesce_segments(
                    session, compacted[-1], item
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
                            turn_id=max(compacted[-1].turn_id, item.turn_id),
                            fallback_epoch=item.fallback_epoch,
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
        session: _GeminiSession,
        tts_queue: asyncio.Queue[_TtsSegment],
        segment: _TtsSegment,
        pending_segments: deque[_TtsSegment] | None = None,
    ) -> tuple[_TtsSegment, _TtsSegment | None]:
        if segment.confirm_future is not None:
            return segment, None
        while True:
            if pending_segments:
                nxt = pending_segments.popleft()
            else:
                try:
                    nxt = tts_queue.get_nowait()
                except asyncio.QueueEmpty:
                    return segment, None
            if not self._can_coalesce_segments(session, segment, nxt):
                return segment, nxt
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
                turn_id=max(segment.turn_id, nxt.turn_id),
                fallback_epoch=segment.fallback_epoch,
            )

    async def _wait_tts_budget(
        self,
        session: _GeminiSession,
        tts_queue: asyncio.Queue[_TtsSegment],
        segment: _TtsSegment,
        pending_segments: deque[_TtsSegment],
        wait_s: float,
    ) -> _TtsSegment:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, wait_s)
        while not session.close_requested and not self._segment_stale(session, segment):
            remaining = deadline - loop.time()
            if remaining <= 0.0:
                return segment
            close_task = asyncio.create_task(session.close_requested_event.wait())
            fallback_task = asyncio.create_task(session.tts_fallback_event.wait())
            queue_task: asyncio.Task[_TtsSegment] | None = (
                asyncio.create_task(tts_queue.get()) if not pending_segments else None
            )
            wait_tasks: list[asyncio.Task[Any]] = [close_task, fallback_task]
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
                dequeued: _TtsSegment | None = None
                if (
                    queue_task is not None
                    and queue_task.done()
                    and not queue_task.cancelled()
                    and queue_task.exception() is None
                ):
                    dequeued = queue_task.result()
                if (
                    not done
                    or session.close_requested
                    or self._segment_stale(session, segment)
                ):
                    if (
                        dequeued is not None
                        and not session.close_requested
                        and not self._segment_stale(session, dequeued)
                    ):
                        pending_segments.appendleft(dequeued)
                    return segment
                if dequeued is not None:
                    nxt = dequeued
                    if self._segment_stale(session, nxt):
                        continue
                    merged = (
                        coalesce_tts_text(
                            segment.text,
                            nxt.text,
                            max_chars=self._config.voice_clone_max_coalesced_chars,
                        )
                        if self._can_coalesce_segments(session, segment, nxt)
                        else None
                    )
                    if merged is not None:
                        segment = _TtsSegment(
                            text=merged,
                            stream_id=nxt.stream_id,
                            utterance_id=nxt.utterance_id,
                            turn_id=max(segment.turn_id, nxt.turn_id),
                            fallback_epoch=segment.fallback_epoch,
                        )
                    else:
                        pending_segments.append(nxt)
            finally:
                for task in wait_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*wait_tasks, return_exceptions=True)
        return segment

    async def _activate_tts_fallback(
        self,
        session: _GeminiSession,
        tts_queue: asyncio.Queue[_TtsSegment],
        *,
        safe_code: SafeErrorCode = SafeErrorCode.RATE_LIMITED,
        expected_epoch: int | None = None,
    ) -> None:
        async with session.publish_lock:
            if (
                session.tts_fallback_active
                or session.closed_published
                or session.close_requested
                or (
                    expected_epoch is not None
                    and session.tts_fallback_epoch != expected_epoch
                )
            ):
                return
            if is_local_pocket_tts_model(session.voice_clone_tts_model):
                raise _PocketTtsUnavailableError
            session.tts_fallback_active = True
            session.tts_fallback_epoch += 1
            session.tts_fallback_event.set()
            session.tts_fallback_safe_code = safe_code
            session.local_force_cloud_next_segment = False
            if (
                session.last_tts_audio_turn_id == session.current_turn_id
                or session.current_turn_suppressed_native_audio
            ):
                session.tts_fallback_suppress_turn_id = session.current_turn_id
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

    def _start_cloud_prefetch(
        self,
        session: _GeminiSession,
        stream_factory: TtsStreamFactory,
        segment: _TtsSegment,
        model_id: str,
    ) -> _CloudPrefetch:
        assert session.voice_id is not None
        self._tts_scheduler.record_request(model_id)
        chunks: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue(
            maxsize=_CLOUD_PREFETCH_QUEUE_MAX_CHUNKS
        )
        voice_id = session.voice_id
        api_key = session.api_key
        prefetch: _CloudPrefetch | None = None

        async def _produce() -> None:
            cloud_stream: Any = None
            try:
                cloud_stream = stream_factory(
                    segment.text,
                    model_id,
                    voice_id,
                    api_key,
                )
                async for raw_pcm in cloud_stream:
                    if session.close_requested or self._segment_stale(session, segment):
                        break
                    if raw_pcm:
                        await chunks.put(raw_pcm)
                await chunks.put(None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                rate_limit = parse_tts_rate_limit(exc)
                if rate_limit is not None:
                    self._tts_scheduler.record_rate_limit(
                        model_id,
                        cooldown_s=rate_limit.cooldown_s,
                    )
                    if prefetch is not None:
                        prefetch.rate_limit_recorded = True
                await chunks.put(exc)
            finally:
                await _aclose_if_possible(cloud_stream)

        prefetch = _CloudPrefetch(
            segment=segment,
            model_id=model_id,
            chunks=chunks,
            task=asyncio.create_task(_produce()),
        )
        return prefetch

    async def _publish_tts_chunk(
        self,
        session: _GeminiSession,
        mapper: GeminiEventMapper,
        segment: _TtsSegment,
        raw_pcm: bytes,
    ) -> bool:
        async with session.publish_lock:
            if (
                session.closed_published
                or session.close_requested
                or self._segment_stale(session, segment)
            ):
                return False
            audio_events = mapper.slice_pcm(
                raw_pcm,
                stream_id=segment.stream_id,
                utterance_id=segment.utterance_id,
                now_ns=self._now_ns(),
            )
            if audio_events:
                session.last_tts_audio_turn_id = segment.turn_id
                await self._publish_batch_events(session, audio_events)
                return True
        return False

    async def _flush_tts_tail(
        self,
        session: _GeminiSession,
        mapper: GeminiEventMapper,
        segment: _TtsSegment,
    ) -> None:
        async with session.publish_lock:
            if (
                session.closed_published
                or session.close_requested
                or self._segment_stale(session, segment)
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
                session.last_tts_audio_turn_id = segment.turn_id
                await self._publish_batch_events(session, tail_events)

    async def _synthesize_local_tts_segment(
        self,
        session: _GeminiSession,
        mapper: GeminiEventMapper,
        segment: _TtsSegment,
    ) -> None:
        emitted_any_audio = False
        confirmed = segment.confirm_future is None
        discarded = False
        local_stream: Any = None
        try:
            local_stream = self._local_tts_client.synthesize_stream(
                model_id=session.voice_clone_tts_model,
                text=segment.text,
                target_language_code=session.request.target_language_code,
            )
            async for raw_pcm in local_stream:
                if session.close_requested or self._segment_stale(session, segment):
                    return
                if not raw_pcm or discarded:
                    continue
                if not confirmed:
                    confirmed = await self._await_segment_confirmation(session, segment)
                    if session.close_requested or self._segment_stale(session, segment):
                        return
                    if not confirmed:
                        # Drain obsolete stream to completion so the local worker stays alive.
                        discarded = True
                        continue
                if await self._publish_tts_chunk(session, mapper, segment, raw_pcm):
                    emitted_any_audio = True
                elif (
                    not session.closed_published
                    and not session.close_requested
                    and not self._segment_stale(session, segment)
                ):
                    # Sub-frame non-empty worker PCM chunk was buffered into mapper:
                    # select Case B on subsequent stall so we pad the tail instead of
                    # discarding it and replaying the segment on cloud TTS.
                    emitted_any_audio = True
            if (
                confirmed
                and not session.close_requested
                and not self._segment_stale(session, segment)
            ):
                await self._flush_tts_tail(session, mapper, segment)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not session.close_requested and not self._segment_stale(session, segment):
                if emitted_any_audio:
                    await self._flush_tts_tail(session, mapper, segment)
                    raise _PartialAudioEmittedError from exc
                async with session.publish_lock:
                    if not self._segment_stale(session, segment):
                        mapper.reset_partial_audio()
            raise
        finally:
            await _aclose_if_possible(local_stream)

    async def _synthesize_tts_segment(
        self,
        session: _GeminiSession,
        stream_factory: TtsStreamFactory,
        mapper: GeminiEventMapper,
        segment: _TtsSegment,
        model_id: str,
        *,
        tts_queue: asyncio.Queue[_TtsSegment] | None = None,
        pending_segments: deque[_TtsSegment] | None = None,
        prefetch_slot: list[_CloudPrefetch | None] | None = None,
        prefetched_source: _CloudPrefetch | None = None,
    ) -> None:
        if prefetched_source is None:
            self._tts_scheduler.record_request(model_id)
        emitted_any_audio = False
        assert session.voice_id is not None

        def _try_launch_next_prefetch(candidate: _TtsSegment) -> None:
            if prefetch_slot is None or pending_segments is None or tts_queue is None:
                return
            merged_next, extra = self._drain_tts_coalesced(
                session, tts_queue, candidate, pending_segments
            )
            if extra is not None:
                pending_segments.appendleft(extra)
            if (
                session.close_requested
                or self._segment_stale(session, merged_next)
            ):
                return
            if (
                self._can_dispatch_local_for_segment(session, merged_next)
                or self._tts_scheduler.is_budget_pressured(session.cloud_tts_model)
            ):
                pending_segments.appendleft(merged_next)
                return
            dec = self._tts_scheduler.next_decision(session.cloud_tts_model)
            if dec.action == "run" and dec.model_id is not None:
                prefetch_slot[0] = self._start_cloud_prefetch(
                    session, stream_factory, merged_next, dec.model_id
                )
            else:
                pending_segments.appendleft(merged_next)

        def _check_ready_prefetch() -> None:
            if (
                prefetch_slot is None
                or pending_segments is None
                or tts_queue is None
                or prefetch_slot[0] is not None
                or session.close_requested
                or self._segment_stale(session, segment)
                or self._tts_scheduler.is_budget_pressured(session.cloud_tts_model)
            ):
                return
            if pending_segments:
                nxt = pending_segments.popleft()
                _try_launch_next_prefetch(nxt)
            elif not tts_queue.empty():
                with contextlib.suppress(asyncio.QueueEmpty):
                    _try_launch_next_prefetch(tts_queue.get_nowait())

        live_ait: AsyncIterator[bytes] | None = (
            None
            if prefetched_source is not None
            else stream_factory(
                segment.text,
                model_id,
                session.voice_id,
                session.api_key,
            ).__aiter__()
        )

        async def _next_chunk() -> bytes | None:
            if prefetched_source is not None:
                item = await prefetched_source.chunks.get()
                if isinstance(item, BaseException):
                    raise item
                return item
            assert live_ait is not None
            try:
                return await live_ait.__anext__()
            except StopAsyncIteration:
                return None

        async def _await_next_chunk(watch_queue: bool) -> bytes | None:
            if session.close_requested or self._segment_stale(session, segment):
                return None
            if prefetched_source is not None and not prefetched_source.chunks.empty():
                item = prefetched_source.chunks.get_nowait()
                if isinstance(item, BaseException):
                    raise item
                return item
            chunk_task = asyncio.create_task(_next_chunk())
            close_task = asyncio.create_task(session.close_requested_event.wait())
            fallback_task = asyncio.create_task(session.tts_fallback_event.wait())
            try:
                while not chunk_task.done():
                    if session.close_requested or self._segment_stale(session, segment):
                        return None
                    wait_set: set[asyncio.Task[Any]] = {
                        chunk_task,
                        close_task,
                        fallback_task,
                    }
                    queue_task: asyncio.Task[_TtsSegment] | None = None
                    if (
                        watch_queue
                        and prefetch_slot is not None
                        and prefetch_slot[0] is None
                        and pending_segments is not None
                        and not pending_segments
                        and tts_queue is not None
                        and not self._tts_scheduler.is_budget_pressured(
                            session.cloud_tts_model
                        )
                    ):
                        queue_task = asyncio.create_task(tts_queue.get())
                        wait_set.add(queue_task)
                    try:
                        done, _ = await asyncio.wait(
                            wait_set,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        chunk_failed = (
                            chunk_task.done()
                            and not chunk_task.cancelled()
                            and chunk_task.exception() is not None
                        )
                        should_stop = (
                            close_task in done
                            or fallback_task in done
                            or session.close_requested
                            or self._segment_stale(session, segment)
                        )
                        if queue_task is not None:
                            if queue_task not in done:
                                queue_task.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await queue_task
                            if (
                                queue_task.done()
                                and not queue_task.cancelled()
                                and queue_task.exception() is None
                            ):
                                nxt_seg = queue_task.result()
                                if should_stop or chunk_failed:
                                    if (
                                        not session.close_requested
                                        and not self._segment_stale(session, nxt_seg)
                                        and pending_segments is not None
                                    ):
                                        pending_segments.appendleft(nxt_seg)
                                    if should_stop:
                                        return None
                                elif not self._segment_stale(session, nxt_seg):
                                    _try_launch_next_prefetch(nxt_seg)
                        if should_stop:
                            return None
                    except asyncio.CancelledError:
                        if queue_task is not None and not queue_task.done():
                            queue_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await queue_task
                        raise
                if session.close_requested or self._segment_stale(session, segment):
                    return None
                return await chunk_task
            finally:
                for task in (chunk_task, close_task, fallback_task):
                    if not task.done():
                        task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

        try:
            while True:
                if session.close_requested or self._segment_stale(session, segment):
                    return
                if emitted_any_audio:
                    _check_ready_prefetch()
                can_watch_queue = (
                    emitted_any_audio
                    and prefetch_slot is not None
                    and pending_segments is not None
                    and tts_queue is not None
                    and prefetch_slot[0] is None
                    and not pending_segments
                    and not self._tts_scheduler.is_budget_pressured(
                        session.cloud_tts_model
                    )
                )
                raw_pcm = await _await_next_chunk(can_watch_queue)

                if raw_pcm is None:
                    break
                if session.close_requested or self._segment_stale(session, segment):
                    return
                if not raw_pcm:
                    continue
                if await self._publish_tts_chunk(session, mapper, segment, raw_pcm):
                    emitted_any_audio = True
            if not session.close_requested and not self._segment_stale(session, segment):
                await self._flush_tts_tail(session, mapper, segment)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not session.close_requested and not self._segment_stale(session, segment):
                if emitted_any_audio:
                    await self._flush_tts_tail(session, mapper, segment)
                    raise _PartialAudioEmittedError from exc
                async with session.publish_lock:
                    if not self._segment_stale(session, segment):
                        mapper.reset_partial_audio()
            raise
        finally:
            await _aclose_if_possible(live_ait)
            if prefetched_source is not None:
                await prefetched_source.cancel()

    async def _tts_worker(self, session: _GeminiSession) -> None:
        tts_queue = session.tts_queue
        mapper = session.mapper
        assert tts_queue is not None
        assert mapper is not None
        factory_ctx = (
            contextlib.nullcontext(None)
            if session.voice_id is None
            else (
                contextlib.nullcontext(self._tts_stream_factory)
                if self._tts_stream_factory is not None
                else open_default_tts_stream_factory(
                    api_key=session.api_key,
                    api_version=self._config.api_version,
                    prewarm_model=session.cloud_tts_model,
                )
            )
        )
        pending_segments = session.tts_pending_segments
        pending_segments.clear()
        prefetch_slot: list[_CloudPrefetch | None] = [None]

        async def _cancel_prefetch(*, requeue_front: bool = False) -> None:
            if prefetch_slot[0] is not None:
                pf = prefetch_slot[0]
                prefetch_slot[0] = None
                await pf.cancel()
                if requeue_front and not self._segment_stale(session, pf.segment):
                    pending_segments.appendleft(pf.segment)

        async def _purge_stale_work() -> None:
            if prefetch_slot[0] is not None and self._segment_stale(
                session, prefetch_slot[0].segment
            ):
                await _cancel_prefetch(requeue_front=False)
            if pending_segments:
                fresh = [
                    item
                    for item in pending_segments
                    if not self._segment_stale(session, item)
                ]
                pending_segments.clear()
                pending_segments.extend(fresh)

        try:
            async with factory_ctx as stream_factory:
                while not session.close_requested:
                    await _purge_stale_work()
                    active_prefetch: _CloudPrefetch | None = None
                    if prefetch_slot[0] is not None:
                        active_prefetch = prefetch_slot[0]
                        prefetch_slot[0] = None
                        segment = active_prefetch.segment
                    elif pending_segments:
                        segment = pending_segments.popleft()
                    else:
                        segment = await tts_queue.get()

                    if session.close_requested:
                        if active_prefetch is not None:
                            await active_prefetch.cancel()
                        return
                    if self._segment_stale(session, segment):
                        if active_prefetch is not None:
                            await active_prefetch.cancel()
                        await _purge_stale_work()
                        session.tts_in_flight = (
                            bool(pending_segments) or prefetch_slot[0] is not None
                        )
                        continue
                    if self._segment_discarded(segment):
                        session.tts_in_flight = (
                            bool(pending_segments) or prefetch_slot[0] is not None
                        )
                        continue

                    session.tts_in_flight = True
                    try:
                        if active_prefetch is None:
                            segment, extra = self._drain_tts_coalesced(
                                session, tts_queue, segment, pending_segments
                            )
                            if extra is not None:
                                pending_segments.appendleft(extra)

                        # Route 1: Local Qwen3-TTS 1.7B GPU worker when ready and turn-eligible.
                        if active_prefetch is None and self._can_dispatch_local_for_segment(
                            session, segment
                        ):
                            try:
                                await self._synthesize_local_tts_segment(
                                    session, mapper, segment
                                )
                                continue
                            except _PartialAudioEmittedError:
                                if session.close_requested:
                                    break
                                # Case B: partial audio already emitted & padded cleanly.
                                # Never replay segment; force next segment onto cloud handoff
                                # only when VOICE_ID is present (native fallback governs recovery
                                # when VOICE_ID is absent).
                                if session.voice_id is not None:
                                    session.local_force_cloud_next_segment = True
                                    session.cloud_routed_turn_id = segment.turn_id
                                self._schedule_local_restart(session)
                                if session.voice_id is None:
                                    await _cancel_prefetch()
                                    await self._activate_tts_fallback(
                                        session,
                                        tts_queue,
                                        safe_code=SafeErrorCode.PROVIDER_UNAVAILABLE,
                                        expected_epoch=segment.fallback_epoch,
                                    )
                                    await _purge_stale_work()
                                continue
                            except LocalTtsNotReadyError:
                                if session.close_requested:
                                    break
                                # Worker warming up or exited before chunk 1 -> recover if idle
                                # and fall through cleanly to cloud/native fallback.
                                pass
                            except LocalTtsError:
                                if session.close_requested:
                                    break
                                # Case A: failed/timed out before chunk 1 -> bounded restart &
                                # explicit cloud retry for THIS segment (never retry locally).
                                self._schedule_local_restart(session)
                                if session.voice_id is None:
                                    await _cancel_prefetch()
                                    await self._activate_tts_fallback(
                                        session,
                                        tts_queue,
                                        safe_code=SafeErrorCode.PROVIDER_UNAVAILABLE,
                                        expected_epoch=segment.fallback_epoch,
                                    )
                                    await _purge_stale_work()
                                    continue
                        # If local Qwen3-TTS failed initial startup or exited between segments
                        # while idle, schedule bounded recovery in the background while routing
                        # this segment through cloud or native fallback.
                        self._ensure_local_worker_recovery(session)

                        # Route 2: No cloud VOICE_ID available -> activate native fallback cleanly.
                        if session.voice_id is None or stream_factory is None:
                            if active_prefetch is not None:
                                await active_prefetch.cancel()
                            await _cancel_prefetch()
                            await self._activate_tts_fallback(
                                session,
                                tts_queue,
                                safe_code=self._fallback_safe_code_for_unavailable(
                                    session
                                ),
                                expected_epoch=segment.fallback_epoch,
                            )
                            await _purge_stale_work()
                            continue

                        # Route 3: Cloud Gemini Voice Clone TTS (with depth-2 bounded prefetch).
                        if session.local_tts_requested:
                            session.cloud_routed_turn_id = segment.turn_id
                            if session.local_force_cloud_next_segment:
                                session.local_force_cloud_next_segment = False

                        tried_models: set[str] = set()
                        force_initial_a3_cloud = False
                        if session.a3_initial_cloud_dispatch_pending:
                            session.a3_initial_cloud_dispatch_pending = False
                            force_initial_a3_cloud = True
                        while not session.close_requested and not self._segment_stale(
                            session, segment
                        ):
                            if active_prefetch is not None:
                                model_id = active_prefetch.model_id
                                current_prefetch = active_prefetch
                                active_prefetch = None
                                force_initial_a3_cloud = False
                            elif force_initial_a3_cloud:
                                current_prefetch = None
                                force_initial_a3_cloud = False
                                model_id = session.cloud_tts_model
                            else:
                                current_prefetch = None
                                decision = self._tts_scheduler.next_decision(
                                    session.cloud_tts_model,
                                    exclude=tried_models,
                                )
                                if decision.action == "wait":
                                    segment = await self._wait_tts_budget(
                                        session,
                                        tts_queue,
                                        segment,
                                        pending_segments,
                                        decision.wait_s,
                                    )
                                    continue
                                if decision.action == "fallback" or decision.model_id is None:
                                    await _cancel_prefetch()
                                    await self._activate_tts_fallback(
                                        session,
                                        tts_queue,
                                        safe_code=SafeErrorCode.RATE_LIMITED,
                                        expected_epoch=segment.fallback_epoch,
                                    )
                                    await _purge_stale_work()
                                    break
                                model_id = decision.model_id

                            try:
                                await self._synthesize_tts_segment(
                                    session,
                                    stream_factory,
                                    mapper,
                                    segment,
                                    model_id,
                                    tts_queue=tts_queue,
                                    pending_segments=pending_segments,
                                    prefetch_slot=prefetch_slot,
                                    prefetched_source=current_prefetch,
                                )
                                break
                            except _PartialAudioEmittedError as partial_exc:
                                orig = partial_exc.__cause__
                                if orig is not None:
                                    rate_limit = parse_tts_rate_limit(orig)
                                    if rate_limit is not None:
                                        if not (
                                            current_prefetch is not None
                                            and current_prefetch.rate_limit_recorded
                                        ):
                                            self._tts_scheduler.record_rate_limit(
                                                model_id,
                                                cooldown_s=rate_limit.cooldown_s,
                                            )
                                        if (
                                            self._tts_scheduler.next_decision(
                                                session.cloud_tts_model
                                            ).action
                                            == "fallback"
                                        ):
                                            await _cancel_prefetch(requeue_front=False)
                                            await self._activate_tts_fallback(
                                                session,
                                                tts_queue,
                                                safe_code=SafeErrorCode.RATE_LIMITED,
                                                expected_epoch=segment.fallback_epoch,
                                            )
                                            await _purge_stale_work()
                                        else:
                                            # Cancel successor prefetch admitted before the cooldown
                                            # and return its segment to ordered scheduling under the
                                            # updated rate-limit state.
                                            await _cancel_prefetch(requeue_front=True)
                                        break
                                    await _cancel_prefetch()
                                    if session.close_requested or self._segment_stale(
                                        session, segment
                                    ):
                                        break
                                    raise orig from None
                                break
                            except Exception as exc:
                                rate_limit = parse_tts_rate_limit(exc)
                                if rate_limit is not None:
                                    if not (
                                        current_prefetch is not None
                                        and current_prefetch.rate_limit_recorded
                                    ):
                                        self._tts_scheduler.record_rate_limit(
                                            model_id,
                                            cooldown_s=rate_limit.cooldown_s,
                                        )
                                    tried_models.add(model_id)
                                    await _cancel_prefetch(requeue_front=True)
                                    continue
                                await _cancel_prefetch()
                                if session.close_requested or self._segment_stale(
                                    session, segment
                                ):
                                    break
                                raise
                    finally:
                        await _purge_stale_work()
                        session.tts_in_flight = (
                            bool(pending_segments) or prefetch_slot[0] is not None
                        )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not session.close_requested:
                session.tts_error = (
                    _PocketTtsUnavailableError()
                    if is_local_pocket_tts_model(session.voice_clone_tts_model)
                    else exc
                )
                session.tts_failed_event.set()
        finally:
            await _cancel_prefetch()
            pending_segments.clear()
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
            if not self._effective_route_is_local(
                session, session.current_turn_id
            ) and self._tts_scheduler.is_budget_pressured(session.cloud_tts_model):
                return min(
                    self._config.voice_clone_max_segment_chars,
                    max(base, COALESCED_SEGMENT_MIN_CHARS),
                )
            return base

        def effective_clause_min_chars() -> int | None:
            if self._effective_route_is_local(session, session.current_turn_id):
                return LOCAL_CLAUSE_MIN_CHARS
            if not self._tts_scheduler.is_budget_pressured(session.cloud_tts_model):
                return CLOUD_CLAUSE_MIN_CHARS
            return None
        idle_timer: asyncio.TimerHandle | None = None
        segmenter_turn_id: int | None = None
        tentative_draft: _TtsSegment | None = None

        def cancel_idle_timer() -> None:
            nonlocal idle_timer
            if idle_timer is not None:
                idle_timer.cancel()
                idle_timer = None

        def discard_tentative_draft() -> None:
            nonlocal tentative_draft
            draft = tentative_draft
            tentative_draft = None
            if (
                draft is not None
                and draft.confirm_future is not None
                and not draft.confirm_future.done()
            ):
                draft.confirm_future.set_result(False)

        def tentative_draft_matches(text: str | None, owner_turn_id: int) -> bool:
            return (
                tentative_draft is not None
                and text is not None
                and tentative_draft.confirm_future is not None
                and not tentative_draft.confirm_future.done()
                and tentative_draft.text == text
                and tentative_draft.stream_id == session.stream_id
                and tentative_draft.utterance_id == session.utterance_id
                and tentative_draft.turn_id == owner_turn_id
                and tentative_draft.fallback_epoch == session.tts_fallback_epoch
            )

        def maybe_prepare_tentative_draft() -> None:
            nonlocal tentative_draft
            if (
                tentative_draft is not None
                or segmenter is None
                or session.tts_queue is None
                or session.close_requested
                or session.tts_fallback_active
                or stop_connection.is_set()
                or not is_local_pocket_tts_model(session.voice_clone_tts_model)
                or not session.local_language_supported
                or session.tts_in_flight
                or not session.tts_queue.empty()
                or bool(session.tts_pending_segments)
                or segmenter.cloud_idle_ms() != 250
            ):
                return
            draft_text = segmenter.peek()
            if not draft_text:
                return
            owner_turn_id = (
                segmenter_turn_id
                if segmenter_turn_id is not None
                else session.current_turn_id
            )
            if not self._effective_route_is_local(session, owner_turn_id):
                return
            draft = _TtsSegment(
                text=draft_text,
                stream_id=session.stream_id,
                utterance_id=session.utterance_id,
                turn_id=owner_turn_id,
                fallback_epoch=session.tts_fallback_epoch,
                confirm_future=loop.create_future(),
            )
            try:
                session.tts_queue.put_nowait(draft)
            except asyncio.QueueFull:
                return
            tentative_draft = draft

        def clear_segmenter() -> None:
            nonlocal segmenter_turn_id
            discard_tentative_draft()
            if segmenter is not None:
                segmenter.clear()
            segmenter_turn_id = None

        def flush_segmenter(fallback_turn_id: int) -> None:
            nonlocal segmenter_turn_id, tentative_draft
            if segmenter is None:
                discard_tentative_draft()
                return
            flushed = segmenter.flush()
            owner_turn_id = (
                segmenter_turn_id if segmenter_turn_id is not None else fallback_turn_id
            )
            segmenter_turn_id = None
            if flushed and tentative_draft_matches(flushed, owner_turn_id):
                draft = tentative_draft
                tentative_draft = None
                assert draft is not None and draft.confirm_future is not None
                draft.confirm_future.set_result(True)
                return
            discard_tentative_draft()
            if flushed:
                self._enqueue_tts_segment(session, flushed, turn_id=owner_turn_id)

        def on_idle_flush() -> None:
            nonlocal idle_timer
            idle_timer = None
            if (
                segmenter is None
                or session.close_requested
                or session.tts_fallback_active
                or stop_connection.is_set()
            ):
                discard_tentative_draft()
                return
            flush_segmenter(session.current_turn_id)

        def arm_idle_timer(
            delay_ms: int | None = None,
            *,
            allow_tentative: bool = True,
        ) -> None:
            nonlocal idle_timer
            cancel_idle_timer()
            if (
                segmenter is not None
                and segmenter.has_buffered_text()
                and not session.close_requested
                and not session.tts_fallback_active
                and not stop_connection.is_set()
            ):
                effective_ms = delay_ms if delay_ms is not None else self._config.voice_clone_idle_flush_ms
                if effective_ms is None:
                    local = self._effective_route_is_local(session, session.current_turn_id)
                    # Live may pause for over a second after a single word.
                    # Pocket needs the whole phrase to preserve its prosody.
                    qwen = local and not is_local_pocket_tts_model(session.voice_clone_tts_model)
                    effective_ms = 500 if qwen else segmenter.cloud_idle_ms()
                idle_timer = loop.call_later(
                    effective_ms / 1000.0,
                    on_idle_flush,
                )
                if allow_tentative and delay_ms is None:
                    maybe_prepare_tentative_draft()

        vad_send_pending = False

        async def send_pending() -> None:
            nonlocal vad_send_pending
            if not session.pending_input_batch:
                return
            payload = bytes(session.pending_input_batch)
            # A failed send stays unresolved until this connection is replaced.
            vad_send_pending = True
            await live_session.send_realtime_input(
                audio=types.Blob(
                    data=payload,
                    mime_type=f"audio/pcm;rate={GEMINI_INPUT_RATE_HZ}",
                )
            )
            vad_send_pending = False
            del session.pending_input_batch[: len(payload)]
            gaps = session.vad_gap_offsets
            session.vad_gap_offsets = []
            observer = self._get_vad_observer(session)
            if observer is not None:
                now = self._now_ns()
                if (
                    session.last_vad_audio_ns is not None
                    and (now - session.last_vad_audio_ns) >= _VAD_LONG_GAP_NS
                ):
                    observer.reset()
                session.last_vad_audio_ns = now
                # A queue eviction may race an in-flight send or occur halfway
                # through a batch. Split only the analysis copy at that offset.
                start = 0
                for gap in gaps:
                    if gap > start:
                        observer.audio(payload[start:gap])
                    observer.reset()
                    start = gap
                observer.audio(payload[start:])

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

                sequence, pcm = chunk
                if sequence != session.vad_next_sequence:
                    session.vad_gap_offsets.append(len(session.pending_input_batch))
                session.vad_next_sequence = sequence + 1
                session.pending_input_batch.extend(pcm)
                if len(session.pending_input_batch) >= max_batch_bytes:
                    await send_pending()

        async def receive_messages() -> None:
            nonlocal go_away_seen, healthy_traffic, segmenter_turn_id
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
                    if _has_input_transcription_text(server_content):
                        observer = self._get_vad_observer(session)
                        if observer is not None:
                            if vad_send_pending or session.vad_gap_offsets:
                                observer.unclassified_transcripts(1)
                            else:
                                observer.transcript()
                    turn_done = _is_interaction_complete(server_content)
                    pocket_tts = (
                        segmenter is not None
                        and is_local_pocket_tts_model(session.voice_clone_tts_model)
                    )
                    out_text, out_finished = (
                        extract_output_transcription(message)
                        if segmenter is not None
                        else ("", False)
                    )
                    # Cancel/clear pending Pocket text before any await can fire its old idle timer.
                    discard_output = pocket_tts and (
                        bool(getattr(server_content, "interrupted", False))
                        or (go_away_seen and not turn_done and not out_finished)
                    )
                    if discard_output:
                        cancel_idle_timer()
                        clear_segmenter()
                        out_text, out_finished = "", False
                    elif pocket_tts and (out_text or out_finished or turn_done):
                        cancel_idle_timer()
                    language = extract_source_language(server_content)
                    if language and language != session.source_language:
                        async with session.publish_lock:
                            session.source_language = language
                            await self._publish_events(session, (self._operational_health(session),))

                    if session.voice_clone_enabled:
                        assert segmenter is not None
                        tts_queue = session.tts_queue
                        assert tts_queue is not None
                        if (
                            not session.tts_fallback_active
                            and not session.tts_in_flight
                            and _has_turn_output(message, server_content)
                            and not self._can_synthesize_now(session)
                        ):
                            cancel_idle_timer()
                            clear_segmenter()
                            await self._activate_tts_fallback(
                                session,
                                tts_queue,
                                safe_code=self._fallback_safe_code_for_unavailable(
                                    session
                                ),
                            )

                        handled_in_fallback = False
                        if _has_native_audio(server_content) and not session.tts_fallback_active:
                            async with session.publish_lock:
                                if not session.tts_fallback_active:
                                    session.current_turn_suppressed_native_audio = True

                        if session.tts_fallback_active:
                            handled_in_fallback = True
                            cancel_idle_timer()
                            clear_segmenter()
                            async with session.publish_lock:
                                suppress_native = (
                                    session.tts_fallback_suppress_turn_id
                                    == session.current_turn_id
                                )
                                mapped = mapper.map_message(
                                    message,
                                    stream_id=session.stream_id,
                                    utterance_id=session.utterance_id,
                                    debug_text_enabled=session.debug_text_enabled,
                                    now_ns=self._now_ns(),
                                    suppress_audio=suppress_native,
                                )
                                if mapped:
                                    healthy_traffic = True
                                    await self._publish_batch_events(session, mapped)
                                if turn_done:
                                    session.current_turn_id += 1
                                    session.current_turn_suppressed_native_audio = False
                                    session.tts_fallback_suppress_turn_id = None
                                    mapper.reset_partial_audio()
                                    if not session.close_requested:
                                        if self._can_recover_from_native_fallback(session):
                                            session.tts_fallback_active = False
                                            session.tts_fallback_event.clear()
                                            await self._publish_events(
                                                session,
                                                (self._health(session, ProviderState.READY),),
                                            )
                                        else:
                                            self._ensure_local_worker_recovery(session)

                        if not handled_in_fallback:
                            msg_turn_id = session.current_turn_id
                            if out_text:
                                healthy_traffic = True
                                cancel_idle_timer()
                                # If buffered text belongs to an earlier turn and local/cloud
                                # cutover is possible, flush it under its original turn ID first
                                # so it never merges with the incoming turn's delta.
                                if (
                                    session.local_tts_requested
                                    and segmenter.has_buffered_text()
                                    and segmenter_turn_id is not None
                                    and segmenter_turn_id != msg_turn_id
                                ):
                                    flush_segmenter(segmenter_turn_id)
                                segmenter_turn_id = (
                                    msg_turn_id
                                    if segmenter_turn_id is None
                                    else max(segmenter_turn_id, msg_turn_id)
                                )
                                pushed = segmenter.push(
                                    out_text,
                                    min_chars=effective_min_chars(),
                                    clause_min_chars=effective_clause_min_chars(),
                                )
                                if tentative_draft is not None and (
                                    pushed
                                    or not tentative_draft_matches(
                                        segmenter.peek(), segmenter_turn_id
                                    )
                                    or segmenter.cloud_idle_ms() != 250
                                ):
                                    discard_tentative_draft()
                                for seg in pushed:
                                    self._enqueue_tts_segment(
                                        session, seg, turn_id=segmenter_turn_id
                                    )
                                    if segmenter.has_buffered_text():
                                        segmenter_turn_id = msg_turn_id
                                if not segmenter.has_buffered_text():
                                    segmenter_turn_id = None
                                arm_idle_timer(
                                    allow_tentative=not (
                                        go_away_seen or out_finished or turn_done
                                    )
                                )
                            if go_away_seen:
                                cancel_idle_timer()
                                flush_segmenter(msg_turn_id)
                            elif out_finished or turn_done:
                                cancel_idle_timer()
                                if (
                                    session.local_tts_requested
                                    or segmenter.buffered_len() >= effective_min_chars()
                                    or self._config.voice_clone_turn_flush_ms == 0
                                ):
                                    flush_segmenter(msg_turn_id)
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
                            if turn_done:
                                discard_tentative_draft()
                                async with session.publish_lock:
                                    session.current_turn_id += 1
                                    session.current_turn_suppressed_native_audio = False
                                    if (
                                        session.tts_fallback_suppress_turn_id
                                        is not None
                                        and session.tts_fallback_suppress_turn_id
                                        < session.current_turn_id
                                    ):
                                        session.tts_fallback_suppress_turn_id = None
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

        async def receiver() -> None:
            try:
                await receive_messages()
            finally:
                cancel_idle_timer()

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
                if (
                    not is_local_pocket_tts_model(session.voice_clone_tts_model)
                    and not session.close_requested
                    and not session.tts_fallback_active
                ):
                    flush_segmenter(session.current_turn_id)
                clear_segmenter()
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
                safe_code=session.tts_fallback_safe_code,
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
            source_language=session.source_language,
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


def _has_input_transcription_text(server_content: Any) -> bool:
    if server_content is None:
        return False
    in_tr = getattr(server_content, "input_transcription", None)
    if in_tr is None:
        return False
    in_text = getattr(in_tr, "text", None)
    return isinstance(in_text, str) and bool(in_text.strip())


def _has_native_audio(server_content: Any) -> bool:
    if server_content is None:
        return False
    model_turn = getattr(server_content, "model_turn", None)
    if model_turn is None:
        return False
    for part in getattr(model_turn, "parts", None) or ():
        inline_data = getattr(part, "inline_data", None)
        data = getattr(inline_data, "data", None) if inline_data is not None else None
        if isinstance(data, (bytes, bytearray)) and data:
            return True
    return False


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
