"""Async client managing isolated local voice-clone TTS worker subprocesses."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import stat
import struct
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .provider_contract import is_local_pocket_tts_model

FRAME_HEADER = struct.Struct("<BII")
KIND_READY = 1
KIND_PCM_CHUNK = 2
KIND_DONE = 3
KIND_ERROR = 4
MAX_FRAME_BYTES = 16 * 1024 * 1024

DEFAULT_STARTUP_TIMEOUT_S = 300.0
DEFAULT_FIRST_CHUNK_TIMEOUT_S = 15.0
DEFAULT_CHUNK_TIMEOUT_S = 10.0
DEFAULT_TOTAL_TIMEOUT_S = 60.0
DEFAULT_SHUTDOWN_GRACE_S = 1.0


class LocalTtsError(RuntimeError):
    def __init__(self, code: str, message: str | None = None) -> None:
        super().__init__(message or code)
        self.code = code


class LocalTtsTimeoutError(LocalTtsError):
    pass


class LocalTtsNotReadyError(LocalTtsError):
    pass


@dataclass(frozen=True, slots=True)
class LocalReferenceInfo:
    wav_path: Path
    ref_text: str
    wav_mtime_ns: int
    txt_mtime_ns: int | None

    @property
    def cache_key(self) -> tuple[int, int | None]:
        return (self.wav_mtime_ns, self.txt_mtime_ns)


def resolve_local_reference(voice_clone_dir: Path) -> LocalReferenceInfo | None:
    try:
        dir_stat = voice_clone_dir.lstat()
    except OSError:
        return None
    if not stat.S_ISDIR(dir_stat.st_mode):
        return None
    try:
        for entry in os.scandir(voice_clone_dir):
            if entry.name.startswith((".bak-wav-", ".commit-pending-")):
                return None
    except OSError:
        return None

    wav_path = voice_clone_dir / "reference.wav"
    try:
        wav_stat = wav_path.lstat()
    except OSError:
        return None
    if not stat.S_ISREG(wav_stat.st_mode) or wav_stat.st_size <= 0:
        return None

    ref_text = ""
    txt_mtime_ns: int | None = None
    txt_path = voice_clone_dir / "reference.txt"
    try:
        txt_stat = txt_path.lstat()
        if stat.S_ISREG(txt_stat.st_mode):
            ref_text = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
            txt_mtime_ns = txt_stat.st_mtime_ns
    except OSError:
        ref_text = ""
        txt_mtime_ns = None

    return LocalReferenceInfo(
        wav_path=wav_path,
        ref_text=ref_text,
        wav_mtime_ns=wav_stat.st_mtime_ns,
        txt_mtime_ns=txt_mtime_ns,
    )


def _resolve_state_home(env: Mapping[str, str]) -> Path:
    xdg = env.get("XDG_STATE_HOME", "").strip()
    if xdg:
        return Path(xdg)
    home = env.get("HOME", "").strip()
    if home:
        return Path(home) / ".local/state"
    return Path.home() / ".local/state"


def resolve_pocket_tts_cache_dir_from_env(
    environ: Mapping[str, str] | None = None,
) -> Path:
    env = environ if environ is not None else os.environ
    explicit = env.get("TRANSLATOR_POCKET_TTS_CACHE_DIR", "")
    if explicit:
        return Path(explicit)
    return _resolve_state_home(env) / "translator/pocket-tts"


def resolve_local_tts_paths_from_env(
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, Path, Path, Path]:
    env = environ if environ is not None else os.environ
    default_tts_root = Path(__file__).resolve().parents[2] / "tts"
    tts_root = Path(env.get("TRANSLATOR_TTS_ROOT") or default_tts_root)
    tts_python = Path(env.get("TRANSLATOR_TTS_PYTHON") or (tts_root / ".venv/bin/python"))
    state_home = _resolve_state_home(env)
    voice_clone_dir = Path(
        env.get("TRANSLATOR_VOICE_CLONE_DIR") or (state_home / "translator/voice-clone")
    )
    cache_dir = Path(
        env.get("TRANSLATOR_TTS_CACHE_DIR") or (state_home / "translator/qwen3-tts/hf_cache")
    )
    return tts_python, tts_root / "local_tts_worker.py", voice_clone_dir, cache_dir


class LocalTtsWorkerClient:
    """Manages a single warm local TTS worker process with bounded timeouts."""

    def __init__(
        self,
        *,
        worker_python: Path,
        worker_script: Path,
        voice_clone_dir: Path,
        cache_dir: Path,
        pocket_cache_dir: Path | None = None,
        startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S,
        first_chunk_timeout_s: float = DEFAULT_FIRST_CHUNK_TIMEOUT_S,
        chunk_timeout_s: float = DEFAULT_CHUNK_TIMEOUT_S,
        total_timeout_s: float = DEFAULT_TOTAL_TIMEOUT_S,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._worker_python = worker_python
        self._worker_script = worker_script
        self._voice_clone_dir = voice_clone_dir
        self._cache_dir = cache_dir
        self._pocket_cache_dir = pocket_cache_dir or resolve_pocket_tts_cache_dir_from_env()
        self._startup_timeout_s = startup_timeout_s
        self._first_chunk_timeout_s = first_chunk_timeout_s
        self._chunk_timeout_s = chunk_timeout_s
        self._total_timeout_s = total_timeout_s
        self._now = now

        self._synth_lock = asyncio.Lock()
        self._active_lock_release: Callable[[], None] | None = None
        self._active_watchdog: asyncio.Task[None] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._startup_task: asyncio.Task[None] | None = None
        self._startup_tasks: set[asyncio.Task[None]] = set()
        self._startup_waiters: Counter[asyncio.Task[None]] = Counter()
        self._worker_key: tuple[str, tuple[int, int | None]] | None = None
        self._ready = False
        self._failed_error: LocalTtsError | None = None
        self._next_req_id = 0
        self._closed = False

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> LocalTtsWorkerClient:
        worker_python, worker_script, voice_clone_dir, cache_dir = (
            resolve_local_tts_paths_from_env(environ)
        )
        pocket_cache_dir = resolve_pocket_tts_cache_dir_from_env(environ)
        return cls(
            worker_python=worker_python,
            worker_script=worker_script,
            voice_clone_dir=voice_clone_dir,
            cache_dir=cache_dir,
            pocket_cache_dir=pocket_cache_dir,
        )

    def is_configured(self) -> bool:
        return (
            self._worker_python.is_file()
            and self._worker_script.is_file()
            and resolve_local_reference(self._voice_clone_dir) is not None
        )

    def _current_key(self, model_id: str) -> tuple[str, tuple[int, int | None]] | None:
        ref = resolve_local_reference(self._voice_clone_dir)
        if ref is None:
            return None
        return (model_id, ref.cache_key)

    def is_ready(self, model_id: str) -> bool:
        if self._closed or not self._ready or self._proc is None:
            return False
        if self._proc.returncode is not None:
            self._ready = False
            return False
        desired = self._current_key(model_id)
        return desired is not None and self._worker_key == desired

    def is_starting(self, model_id: str) -> bool:
        if self._closed or self._startup_task is None or self._startup_task.done():
            return False
        desired = self._current_key(model_id)
        return desired is not None and self._worker_key == desired

    def last_error(self) -> LocalTtsError | None:
        return self._failed_error

    def ensure_started(self, model_id: str) -> None:
        """Start or warm-reuse the worker in the background without blocking."""
        if self._closed:
            return
        ref = resolve_local_reference(self._voice_clone_dir)
        if ref is None:
            self._failed_error = LocalTtsError("missing_reference_audio")
            self._ready = False
            return
        if not self._worker_python.is_file() or not self._worker_script.is_file():
            self._failed_error = LocalTtsError("worker_unavailable")
            self._ready = False
            return

        desired_key = (model_id, ref.cache_key)
        if self._worker_key == desired_key:
            if self._ready and self._proc is not None and self._proc.returncode is None:
                return
            if self._startup_task is not None and not self._startup_task.done():
                return

        self._failed_error = None
        self._ready = False
        self._worker_key = desired_key
        prev_startup = self._startup_task
        if prev_startup is not None and not prev_startup.done():
            prev_startup.cancel()
        task = asyncio.create_task(
            self._start_worker(model_id, ref, desired_key, prev_startup)
        )
        self._startup_task = task
        self._startup_tasks.add(task)
        task.add_done_callback(self._startup_tasks.discard)

    async def wait_until_ready(
        self,
        model_id: str,
        *,
        timeout_s: float,
    ) -> None:
        """Start or warm-reuse the worker and wait boundedly until ready."""
        if self._closed:
            raise LocalTtsError("worker_closed")
        self.ensure_started(model_id)
        if self.is_ready(model_id):
            return
        if self._failed_error is not None:
            raise self._failed_error
        task = self._startup_task
        assert task is not None
        self._startup_waiters[task] += 1
        try:
            done, _ = await asyncio.wait(
                {task}, timeout=min(timeout_s, self._startup_timeout_s)
            )
            if not done:
                raise LocalTtsTimeoutError("worker_startup_timeout")
        finally:
            self._startup_waiters[task] -= 1
            if not self._startup_waiters[task]:
                del self._startup_waiters[task]
                if self._startup_task is task and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        if task.cancelled() or self._startup_task is not task:
            raise LocalTtsNotReadyError("worker_not_ready")
        if (error := task.exception()) is not None:
            raise LocalTtsError("worker_crashed") from error
        if not self.is_ready(model_id):
            raise self._failed_error or LocalTtsNotReadyError("worker_not_ready")

    async def _start_worker(
        self,
        model_id: str,
        ref: LocalReferenceInfo,
        desired_key: tuple[str, tuple[int, int | None]],
        prev_startup: asyncio.Task[None] | None,
    ) -> None:
        if prev_startup is not None and not prev_startup.done():
            prev_startup.cancel()
            self_cancelled = False
            while not prev_startup.done():
                try:
                    await asyncio.wait({prev_startup})
                except asyncio.CancelledError:
                    self_cancelled = True
            if not prev_startup.cancelled():
                with contextlib.suppress(Exception):
                    prev_startup.exception()
            if self_cancelled:
                raise asyncio.CancelledError

        async with self._synth_lock:
            if self._closed or self._worker_key != desired_key:
                return
            if not await self._kill_worker_locked():
                if not self._closed and self._worker_key == desired_key:
                    self._failed_error = LocalTtsError("worker_reap_failed")
                return
            if self._closed or self._worker_key != desired_key:
                return
            try:
                cache_dir = (
                    self._pocket_cache_dir
                    if is_local_pocket_tts_model(model_id)
                    else self._cache_dir
                )
                proc = await asyncio.create_subprocess_exec(
                    str(self._worker_python),
                    "-u",
                    str(self._worker_script),
                    "--model-id",
                    model_id,
                    "--cache-dir",
                    str(cache_dir),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
            except Exception as exc:
                if not self._closed and self._worker_key == desired_key:
                    self._failed_error = LocalTtsError("worker_spawn_failed", str(exc))
                return

            self._proc = proc
            if self._closed or self._worker_key != desired_key:
                await self._kill_worker_locked(target_proc=proc)
                return
            try:
                assert proc.stdin is not None
                assert proc.stdout is not None
                # Pass warmup reference path & transcript over private stdin pipe so user
                # transcript text is never exposed in /proc/<pid>/cmdline process arguments.
                init_cmd = (
                    json.dumps(
                        {
                            "op": "init",
                            "ref_wav": str(ref.wav_path),
                            "ref_text": ref.ref_text,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode("utf-8")
                startup_deadline = self._now() + self._startup_timeout_s
                proc.stdin.write(init_cmd)
                remaining_startup = startup_deadline - self._now()
                if remaining_startup <= 0.0:
                    raise asyncio.TimeoutError
                await asyncio.wait_for(proc.stdin.drain(), timeout=remaining_startup)
                remaining_startup = startup_deadline - self._now()
                if remaining_startup <= 0.0:
                    raise asyncio.TimeoutError
                kind, _req_id, payload = await asyncio.wait_for(
                    self._read_frame(proc.stdout),
                    timeout=remaining_startup,
                )
                if kind == KIND_READY:
                    if (
                        self._closed
                        or self._worker_key != desired_key
                        or self._proc is not proc
                    ):
                        await self._kill_worker_locked(target_proc=proc)
                        return
                    self._ready = True
                    self._failed_error = None
                    return
                if kind == KIND_ERROR:
                    err_info = _decode_json(payload)
                    raise LocalTtsError(
                        str(err_info.get("code") or "worker_init_failed"),
                        str(err_info.get("message") or ""),
                    )
                raise LocalTtsError("worker_protocol_error")
            except asyncio.CancelledError:
                await self._kill_worker_locked(target_proc=proc)
                raise
            except asyncio.TimeoutError:
                is_current = not self._closed and self._worker_key == desired_key and self._proc is proc
                await self._kill_worker_locked(target_proc=proc)
                if is_current:
                    self._failed_error = LocalTtsTimeoutError("worker_startup_timeout")
            except LocalTtsError as exc:
                is_current = not self._closed and self._worker_key == desired_key and self._proc is proc
                await self._kill_worker_locked(target_proc=proc)
                if is_current:
                    self._failed_error = exc
            except Exception as exc:
                is_current = not self._closed and self._worker_key == desired_key and self._proc is proc
                await self._kill_worker_locked(target_proc=proc)
                if is_current:
                    self._failed_error = LocalTtsError("worker_crashed", str(exc))

    async def synthesize_stream(
        self,
        *,
        model_id: str,
        text: str,
        target_language_code: str,
    ) -> AsyncIterator[bytes]:
        ref = resolve_local_reference(self._voice_clone_dir)
        if ref is None:
            raise LocalTtsError("missing_reference_audio")
        if not self.is_ready(model_id):
            if self.is_starting(model_id):
                raise LocalTtsNotReadyError("warming_up")
            raise self._failed_error or LocalTtsNotReadyError("worker_not_ready")

        await self._synth_lock.acquire()
        lock_held = True

        def _release_synth_lock() -> None:
            nonlocal lock_held
            if lock_held:
                lock_held = False
                if self._active_lock_release is _release_synth_lock:
                    self._active_lock_release = None
                self._synth_lock.release()

        self._active_lock_release = _release_synth_lock
        watchdog_task: asyncio.Task[None] | None = None
        try:
            # Re-resolve reference after acquiring _synth_lock so quarantine markers or
            # reference replacement occurring while queued can never dispatch stale text/WAV.
            ref = resolve_local_reference(self._voice_clone_dir)
            if ref is None:
                self._ready = False
                raise LocalTtsError("missing_reference_audio")
            desired_key = (model_id, ref.cache_key)
            proc = self._proc
            if (
                self._closed
                or not self._ready
                or proc is None
                or proc.returncode is not None
                or proc.stdin is None
                or proc.stdout is None
                or self._worker_key != desired_key
            ):
                self._ready = False
                raise LocalTtsNotReadyError("worker_not_ready")

            self._next_req_id += 1
            req_id = self._next_req_id
            cmd = (
                json.dumps(
                    {
                        "op": "synthesize",
                        "id": req_id,
                        "text": text,
                        "language": target_language_code,
                        "ref_wav": str(ref.wav_path),
                        "ref_text": ref.ref_text,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")

            completed_cleanly = False
            got_first_chunk = False
            watchdog_expired = False
            start_time = self._now()
            first_chunk_deadline = start_time + self._first_chunk_timeout_s
            deadline = start_time + self._total_timeout_s
            next_chunk_deadline = 0.0

            async def _enforce_total_deadline() -> None:
                nonlocal watchdog_expired
                remaining = deadline - self._now()
                if remaining > 0.0:
                    await asyncio.sleep(remaining)
                watchdog_expired = True
                if self._proc is proc:
                    self._failed_error = LocalTtsTimeoutError("total_timeout")
                try:
                    await self._kill_worker_locked(target_proc=proc)
                finally:
                    # Release _synth_lock after proc is confirmed dead so a stalled
                    # consumer suspended at `yield` cannot hold the lock past deadline.
                    _release_synth_lock()

            watchdog_task = asyncio.create_task(_enforce_total_deadline())
            self._active_watchdog = watchdog_task
            try:
                now = self._now()
                remaining_total = deadline - now
                if remaining_total <= 0.0:
                    raise LocalTtsTimeoutError("total_timeout")
                remaining_first = first_chunk_deadline - now
                if remaining_first <= 0.0:
                    raise LocalTtsTimeoutError("first_chunk_timeout")
                proc.stdin.write(cmd)
                await asyncio.wait_for(
                    proc.stdin.drain(),
                    timeout=min(remaining_first, remaining_total),
                )
                while True:
                    if watchdog_expired:
                        raise LocalTtsTimeoutError("total_timeout")
                    now = self._now()
                    remaining_total = deadline - now
                    if remaining_total <= 0.0:
                        raise LocalTtsTimeoutError("total_timeout")
                    if got_first_chunk:
                        remaining_chunk = next_chunk_deadline - now
                        if remaining_chunk <= 0.0:
                            raise LocalTtsTimeoutError("post_chunk_timeout")
                        per_frame_budget = remaining_chunk
                    else:
                        remaining_first = first_chunk_deadline - now
                        if remaining_first <= 0.0:
                            raise LocalTtsTimeoutError("first_chunk_timeout")
                        per_frame_budget = remaining_first
                    timeout = min(per_frame_budget, remaining_total)
                    kind, frame_req_id, payload = await asyncio.wait_for(
                        self._read_frame(proc.stdout),
                        timeout=timeout,
                    )
                    if watchdog_expired:
                        raise LocalTtsTimeoutError("total_timeout")
                    if not lock_held or self._proc is not proc:
                        raise LocalTtsError("worker_stopped")
                    if frame_req_id != req_id:
                        raise LocalTtsError("worker_protocol_mismatch")
                    if kind == KIND_PCM_CHUNK:
                        if payload:
                            got_first_chunk = True
                            yield payload
                            if watchdog_expired:
                                raise LocalTtsTimeoutError("total_timeout")
                            if not lock_held or self._proc is not proc:
                                raise LocalTtsError("worker_stopped")
                            next_chunk_deadline = self._now() + self._chunk_timeout_s
                        continue
                    if kind == KIND_DONE:
                        if text.strip() and not got_first_chunk:
                            raise LocalTtsError(
                                "empty_audio",
                                "Worker finished without emitting PCM audio",
                            )
                        completed_cleanly = True
                        return
                    if kind == KIND_ERROR:
                        err_info = _decode_json(payload)
                        code = str(err_info.get("code") or "synthesis_failed")
                        # Always recycle worker on synthesis ERROR so corrupted worker state
                        # cannot remain ready and bypass bounded restart / cloud handoff.
                        raise LocalTtsError(code, str(err_info.get("message") or ""))
                    raise LocalTtsError("worker_protocol_error")
            except asyncio.CancelledError:
                await self._kill_worker_locked(target_proc=proc)
                raise
            except asyncio.TimeoutError:
                is_current = self._proc is proc
                await self._kill_worker_locked(target_proc=proc)
                if watchdog_expired or self._now() >= deadline:
                    code = "total_timeout"
                elif got_first_chunk:
                    code = "post_chunk_timeout"
                else:
                    code = "first_chunk_timeout"
                err = LocalTtsTimeoutError(code)
                if is_current:
                    self._failed_error = err
                raise err from None
            except LocalTtsError as exc:
                if not completed_cleanly:
                    is_current = self._proc is proc
                    await self._kill_worker_locked(target_proc=proc)
                    if is_current:
                        self._failed_error = exc
                raise
            except Exception as exc:
                is_current = self._proc is proc
                if watchdog_expired:
                    await self._kill_worker_locked(target_proc=proc)
                    err = LocalTtsTimeoutError("total_timeout")
                    if is_current:
                        self._failed_error = err
                    raise err from None
                await self._kill_worker_locked(target_proc=proc)
                err = LocalTtsError("worker_crashed", str(exc))
                if is_current:
                    self._failed_error = err
                raise err from exc
            finally:
                if watchdog_task is not None:
                    if self._active_watchdog is watchdog_task:
                        self._active_watchdog = None
                    if not watchdog_task.done():
                        watchdog_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await watchdog_task
                # If caller broke out of async-for early before DONE, kill & reap ONLY
                # this synthesis's worker proc so a later replacement worker is untouched.
                if not completed_cleanly and self._proc is proc:
                    await self._kill_worker_locked(target_proc=proc)
        finally:
            if watchdog_task is not None:
                if self._active_watchdog is watchdog_task:
                    self._active_watchdog = None
                if not watchdog_task.done():
                    watchdog_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await watchdog_task
            _release_synth_lock()

    async def stop_worker(self) -> None:
        """Stop any running worker and free GPU VRAM while keeping client reusable.

        Cancellation is deferred across startup cancellation, graceful shutdown,
        and forced reaping. If `_synth_lock` is held (for example by an active
        iterator paused at a PCM `yield`), force-kills and reaps the subprocess
        directly without blocking on `_synth_lock` so shutdown can never hang
        and leave a GPU worker alive.
        """
        self._ready = False
        self._worker_key = None
        cancelled = False
        self._startup_task = None
        while self._startup_tasks:
            pending_startups = list(self._startup_tasks)
            for startup in pending_startups:
                if not startup.done():
                    startup.cancel()
            for startup in pending_startups:
                while not startup.done():
                    try:
                        await asyncio.wait({startup})
                    except asyncio.CancelledError:
                        cancelled = True
                if not startup.cancelled():
                    with contextlib.suppress(Exception):
                        startup.exception()
                self._startup_tasks.discard(startup)
        if not self._synth_lock.locked() and not cancelled:
            acquired = False
            try:
                await self._synth_lock.acquire()
                acquired = True
            except asyncio.CancelledError:
                cancelled = True
            if acquired:
                try:
                    self._ready = False
                    self._worker_key = None
                    if not cancelled:
                        try:
                            proc = self._proc
                            if (
                                proc is not None
                                and proc.returncode is None
                                and proc.stdin is not None
                            ):
                                with contextlib.suppress(Exception):
                                    proc.stdin.write(b'{"op":"shutdown"}\n')
                                    await asyncio.wait_for(proc.stdin.drain(), timeout=0.5)
                                    await asyncio.wait_for(
                                        proc.wait(), timeout=DEFAULT_SHUTDOWN_GRACE_S
                                    )
                        except asyncio.CancelledError:
                            cancelled = True
                    try:
                        await self._kill_worker_locked()
                    except asyncio.CancelledError:
                        cancelled = True
                finally:
                    self._synth_lock.release()
                if cancelled:
                    raise asyncio.CancelledError
                return
        # `_synth_lock` is held or stop was already cancelled: cancel any active
        # synthesis watchdog and force-kill & reap directly without waiting on a
        # potentially paused synthesis iterator, then release the stalled synthesis
        # lock once the subprocess is confirmed dead.
        self._ready = False
        self._worker_key = None
        watchdog = self._active_watchdog
        self._active_watchdog = None
        if watchdog is not None and not watchdog.done():
            watchdog.cancel()
        try:
            await self._kill_worker_locked()
        except asyncio.CancelledError:
            cancelled = True
        finally:
            if self._proc is None and self._active_lock_release is not None:
                self._active_lock_release()
        if cancelled:
            raise asyncio.CancelledError

    async def close(self) -> None:
        self._closed = True
        await self.stop_worker()

    async def _kill_worker_locked(
        self,
        *,
        target_proc: asyncio.subprocess.Process | None = None,
    ) -> bool:
        """Send SIGKILL, close subprocess pipes, and await confirmed exit before clearing self._proc.

        Cancellation is deferred until proc.wait() confirms exit so GPU VRAM is
        never left allocated by a surviving worker process.
        """
        proc = self._proc if target_proc is None else target_proc
        if target_proc is None or self._proc is target_proc:
            self._ready = False
        if proc is None:
            return True
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            for fd in (0, 1, 2):
                pipe = transport.get_pipe_transport(fd)
                if pipe is not None:
                    with contextlib.suppress(Exception):
                        pipe.close()
        cancelled = False
        try:
            while proc.returncode is None:
                try:
                    await proc.wait()
                    break
                except asyncio.CancelledError:
                    cancelled = True
                except Exception:
                    break
        finally:
            if self._proc is proc and proc.returncode is not None:
                self._proc = None
        if cancelled:
            raise asyncio.CancelledError
        return self._proc is None

    @staticmethod
    async def _read_frame(stdout: asyncio.StreamReader) -> tuple[int, int, bytes]:
        header = await stdout.readexactly(FRAME_HEADER.size)
        kind, req_id, length = FRAME_HEADER.unpack(header)
        if length > MAX_FRAME_BYTES:
            raise LocalTtsError("worker_frame_too_large")
        payload = await stdout.readexactly(length) if length > 0 else b""
        return kind, req_id, payload


def _decode_json(payload: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(payload.decode("utf-8", errors="replace"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}
