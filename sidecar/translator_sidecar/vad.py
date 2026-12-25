"""Observe-only Silero VAD v6 shadow analyzer for sidecar and Zoom streams."""

from __future__ import annotations

from collections import deque
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np

SILERO_VAD_V6_FILENAME = "silero_vad_v6.onnx"
SILERO_VAD_V6_SHA256 = (
    "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"
)
ALLOWED_DIRECTIONS: frozenset[str] = frozenset(
    {"microphone", "speaker", "zoom-1", "zoom-2", "zoom-3"}
)

SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 512
CONTEXT_SAMPLES = 64
INPUT_SAMPLES = CONTEXT_SAMPLES + WINDOW_SAMPLES
SPEECH_THRESHOLD = 0.5
PRE_ROLL_SAMPLES = 7_680
HANGOVER_SAMPLES = 48_000

_HP80_B0 = 0.9780304792065597
_HP80_B1 = -1.9560609584131194
_HP80_B2 = 0.9780304792065597
_HP80_A1 = -1.9555782403150352
_HP80_A2 = 0.9565436765112031

_DEFAULT_MAX_QUEUED_BYTES = 512 * 1024
_DEFAULT_MAX_QUEUED_ITEMS = 256
_DEFAULT_PUBLISH_INTERVAL_S = 1.0
_MAX_CONTROL_OVERFLOW = 64

_FAILURE_CODES: frozenset[str] = frozenset(
    {
        "model_missing",
        "model_hash_mismatch",
        "ort_import_failed",
        "ort_session_failed",
        "ort_inference_failed",
    }
)

_CMD_AUDIO = 1
_CMD_TRANSCRIPT = 2
_CMD_RESET = 3

_REGISTRY_LOCK = threading.Lock()
_GENERATIONS: dict[str, int] = {}
_PATH_LOCKS: dict[str, threading.Lock] = {}


def _claim_generation(key: str) -> tuple[int, threading.Lock]:
    with _REGISTRY_LOCK:
        gen = _GENERATIONS.get(key, 0) + 1
        _GENERATIONS[key] = gen
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return gen, lock


def _is_latest_generation(key: str, generation: int) -> bool:
    with _REGISTRY_LOCK:
        return _GENERATIONS.get(key) == generation


class WindowScorer(Protocol):
    """Per-stream scorer accepting float32 [1, 576] and returning speech prob."""

    def score(self, input_tensor: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class SileroOrtScorer:
    """Single-stream CPU ONNX Runtime session for Silero VAD v6."""

    def __init__(self, session: Any) -> None:
        import numpy as np

        self._session = session
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)

    @classmethod
    def from_model_path(cls, model_path: Path) -> SileroOrtScorer:
        if not model_path.is_file():
            raise _VadFailure("model_missing")
        try:
            model_bytes = model_path.read_bytes()
        except OSError:
            raise _VadFailure("model_missing") from None
        digest = hashlib.sha256(model_bytes).hexdigest()
        if digest != SILERO_VAD_V6_SHA256:
            raise _VadFailure("model_hash_mismatch")
        try:
            import onnxruntime as ort
        except Exception:
            raise _VadFailure("ort_import_failed") from None
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            session = ort.InferenceSession(
                model_bytes,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        except Exception:
            raise _VadFailure("ort_session_failed") from None
        return cls(session)

    def reset(self) -> None:
        self._h.fill(0.0)
        self._c.fill(0.0)

    def score(self, input_tensor: np.ndarray) -> float:
        import numpy as np

        probs, hn, cn = self._session.run(
            ["speech_probs", "hn", "cn"],
            {"input": input_tensor, "h": self._h, "c": self._c},
        )
        self._h = np.asarray(hn, dtype=np.float32)
        self._c = np.asarray(cn, dtype=np.float32)
        value = float(np.asarray(probs).reshape(-1)[0])
        if not math.isfinite(value):
            raise ValueError("non_finite_probability")
        return value


class _VadFailure(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code if code in _FAILURE_CODES else "ort_session_failed"


class _Hp80Filter:
    """2-pole Butterworth HP80 filter using unrounded double-precision state."""

    __slots__ = ("_x1", "_x2", "_y1", "_y2")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._x1 = 0.0
        self._x2 = 0.0
        self._y1 = 0.0
        self._y2 = 0.0

    def process_pcm(self, pcm: bytes) -> list[float]:
        import numpy as np

        samples = (
            np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
        ).tolist()
        x1, x2 = self._x1, self._x2
        y1, y2 = self._y1, self._y2
        b0, b1, b2 = _HP80_B0, _HP80_B1, _HP80_B2
        a1, a2 = _HP80_A1, _HP80_A2
        out = [0.0] * len(samples)
        for idx, x in enumerate(samples):
            y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2, x1 = x1, x
            y2, y1 = y1, y
            out[idx] = y
        self._x1, self._x2 = x1, x2
        self._y1, self._y2 = y1, y2
        return out


class VadStreamAnalyzer:
    """Causal per-stream VAD windowing and projected-activity accumulator.

    Used by both production VadObserver (record_ranges=False, O(1) memory)
    and offline QA / deterministic tests (record_ranges=True).
    """

    def __init__(
        self,
        scorer: WindowScorer,
        *,
        record_ranges: bool = False,
    ) -> None:
        import numpy as np

        self._scorer = scorer
        self._filter = _Hp80Filter()
        self._pending: list[float] = []
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
        self._input_buf = np.zeros((1, INPUT_SAMPLES), dtype=np.float32)

        self._recorded_ranges: list[tuple[int, int]] | None = (
            [] if record_ranges else None
        )
        self._seq_base_offset = 0
        self._seq_samples = 0
        self._seq_window_end = 0
        self._seq_committed_projected = 0
        self._active = False
        self._active_end = 0
        self._merged_start: int | None = None
        self._merged_end = 0

        self.analysed_samples = 0
        self.completed_projected_samples = 0
        self.openings = 0
        self.discontinuities = 0
        self.transcript_events = 0
        self.transcript_in_projected_inactivity = 0
        self.max_inference_ms = 0.0

    def process_pcm(self, pcm: bytes) -> int:
        """Process even-length s16le 16kHz mono bytes.

        Returns number of unanalysed remainder samples only if scorer raises;
        normal return is 0.
        """
        import numpy as np

        even_len = len(pcm) & ~1
        if even_len == 0:
            return 0
        if even_len != len(pcm):
            pcm = pcm[:even_len]
        chunk_samples = even_len // 2
        filtered = self._filter.process_pcm(pcm)
        pending_before = len(self._pending)
        self._pending.extend(filtered)

        offset = 0
        total_pending = len(self._pending)
        windows_done = 0
        try:
            while total_pending - offset >= WINDOW_SAMPLES:
                win_f32 = np.asarray(
                    self._pending[offset : offset + WINDOW_SAMPLES],
                    dtype=np.float32,
                )
                self._input_buf[0, :CONTEXT_SAMPLES] = self._context
                self._input_buf[0, CONTEXT_SAMPLES:] = win_f32
                t0 = time.perf_counter_ns()
                prob = self._scorer.score(self._input_buf)
                elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                if elapsed_ms > self.max_inference_ms:
                    self.max_inference_ms = elapsed_ms

                self._context[:] = win_f32[-CONTEXT_SAMPLES:]
                offset += WINDOW_SAMPLES
                windows_done += 1
                self._seq_window_end += WINDOW_SAMPLES
                self.analysed_samples += WINDOW_SAMPLES
                self._apply_window_decision(self._seq_window_end, prob)
        except Exception:
            if offset:
                del self._pending[:offset]
            consumed_from_chunk = max(0, windows_done * WINDOW_SAMPLES - pending_before)
            self._seq_samples += consumed_from_chunk
            if self._active and self._active_end <= self._seq_samples:
                self._active = False
            self._finalize_sequence(count_discontinuity=False)
            return chunk_samples - consumed_from_chunk

        if offset:
            del self._pending[:offset]
        self._seq_samples += chunk_samples
        if self._active and self._active_end <= self._seq_samples:
            self._active = False
        return 0

    def _apply_window_decision(self, window_end: int, prob: float) -> None:
        if self._active and self._active_end <= window_end:
            self._active = False

        if prob < SPEECH_THRESHOLD:
            return

        new_end = window_end + HANGOVER_SAMPLES
        if self._active:
            self._active_end = new_end
            self._merged_end = new_end
            return

        self.openings += 1
        self._active = True
        self._active_end = new_end
        new_start = max(0, window_end - PRE_ROLL_SAMPLES)
        if self._merged_start is None:
            self._merged_start = new_start
            self._merged_end = new_end
        elif new_start <= self._merged_end:
            if new_end > self._merged_end:
                self._merged_end = new_end
        else:
            self._seq_committed_projected += self._merged_end - self._merged_start
            if self._recorded_ranges is not None:
                self._recorded_ranges.append(
                    (
                        self._seq_base_offset + self._merged_start,
                        self._seq_base_offset + self._merged_end,
                    )
                )
            self._merged_start = new_start
            self._merged_end = new_end

    def is_projected_active(self) -> bool:
        # Only accepted PCM advances the projection, including on a delayed pipe.
        return self._active and self._seq_samples < self._active_end

    def record_transcript(self) -> None:
        self.transcript_events += 1
        # A new sequence has no measured activity until its first scored window.
        if self._seq_window_end and not self.is_projected_active():
            self.transcript_in_projected_inactivity += 1

    def reset(self, *, count_discontinuity: bool = True) -> None:
        had_samples = self._seq_samples > 0
        self._finalize_sequence(count_discontinuity=count_discontinuity and had_samples)

    def close(self) -> None:
        self._finalize_sequence(count_discontinuity=False)

    def _finalize_sequence(self, *, count_discontinuity: bool) -> None:
        if self._merged_start is not None:
            capped_end = min(self._merged_end, self._seq_samples)
            if capped_end > self._merged_start:
                self._seq_committed_projected += capped_end - self._merged_start
                if self._recorded_ranges is not None:
                    self._recorded_ranges.append(
                        (
                            self._seq_base_offset + self._merged_start,
                            self._seq_base_offset + capped_end,
                        )
                    )
        self.completed_projected_samples += self._seq_committed_projected
        self._seq_base_offset += self._seq_samples
        self._seq_samples = 0
        self._seq_window_end = 0
        self._seq_committed_projected = 0
        self._active = False
        self._active_end = 0
        self._merged_start = None
        self._merged_end = 0
        self._pending.clear()
        self._filter.reset()
        self._context.fill(0.0)
        self._scorer.reset()
        if count_discontinuity:
            self.discontinuities += 1

    def projected_samples(self) -> int:
        total = self.completed_projected_samples + self._seq_committed_projected
        if self._merged_start is not None:
            capped_end = min(self._merged_end, self._seq_samples)
            if capped_end > self._merged_start:
                total += capped_end - self._merged_start
        return total

    def projected_ranges(self) -> tuple[tuple[int, int], ...]:
        if self._recorded_ranges is None:
            return ()
        out = list(self._recorded_ranges)
        if self._merged_start is not None:
            capped_end = min(self._merged_end, self._seq_samples)
            if capped_end > self._merged_start:
                out.append(
                    (
                        self._seq_base_offset + self._merged_start,
                        self._seq_base_offset + capped_end,
                    )
                )
        return tuple(out)


def _shadow_disabled(env: Mapping[str, str]) -> bool:
    raw = env.get("TRANSLATOR_VAD_SHADOW", "").strip().lower()
    return raw in {"0", "false", "off", "no"}


def _resolve_paths(
    direction: str,
    *,
    environ: Mapping[str, str] | None,
    model_path: Path | str | None,
    report_path: Path | str | None,
    has_custom_scorer: bool,
) -> tuple[bool, Path | None, Path | None]:
    env = os.environ if environ is None else environ
    if _shadow_disabled(env):
        return False, None, None

    resolved_report: Path | None
    if report_path is not None:
        resolved_report = Path(report_path)
    else:
        xdg = env.get("XDG_RUNTIME_DIR", "").strip()
        sock = env.get("TRANSLATOR_SIDECAR_SOCKET", "").strip()
        if xdg:
            resolved_report = Path(xdg) / "translator" / f"vad-{direction}.json"
        elif sock:
            resolved_report = Path(sock).parent / f"vad-{direction}.json"
        else:
            resolved_report = None

    resolved_model: Path | None
    if model_path is not None:
        resolved_model = Path(model_path)
    else:
        vad_dir = env.get("TRANSLATOR_VAD_DIR", "").strip()
        if vad_dir:
            resolved_model = Path(vad_dir) / SILERO_VAD_V6_FILENAME
        elif environ is None:
            resolved_model = (
                Path.home() / ".cache" / "translator" / "vad" / SILERO_VAD_V6_FILENAME
            )
        else:
            home = env.get("HOME", "").strip()
            resolved_model = (
                Path(home) / ".cache" / "translator" / "vad" / SILERO_VAD_V6_FILENAME
                if home
                else None
            )

    # Stay completely inert in unconfigured test environments.
    if (
        not has_custom_scorer
        and resolved_model is None
        and resolved_report is None
    ):
        return False, None, None
    return True, resolved_model, resolved_report


def _atomic_write_report(
    report_path: Path,
    payload: dict[str, Any],
    *,
    pub_key: str,
    generation: int,
    path_lock: threading.Lock,
) -> None:
    if not _is_latest_generation(pub_key, generation):
        return
    parent = report_path.parent
    with contextlib.suppress(OSError):
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # NamedTemporaryFile creates a private file without changing existing
        # permissions on a runtime directory shared with the daemon.
        with tempfile.NamedTemporaryFile(mode="w", dir=parent, delete_on_close=False) as tmp:
            json.dump(payload, tmp, separators=(",", ":"), sort_keys=True)
            tmp.close()
            with path_lock:
                if _is_latest_generation(pub_key, generation):
                    os.replace(tmp.name, report_path)


class VadObserver:
    """Non-blocking shadow VAD observer for microphone, speaker, and zoom streams."""

    def __init__(
        self,
        direction: str,
        *,
        environ: Mapping[str, str] | None = None,
        model_path: Path | str | None = None,
        report_path: Path | str | None = None,
        scorer_factory: Callable[[], WindowScorer] | None = None,
        max_queued_bytes: int = _DEFAULT_MAX_QUEUED_BYTES,
        max_queued_items: int = _DEFAULT_MAX_QUEUED_ITEMS,
        record_ranges: bool = False,
        publish_interval_s: float = _DEFAULT_PUBLISH_INTERVAL_S,
    ) -> None:
        raw_direction = direction.value if hasattr(direction, "value") else direction
        if not isinstance(raw_direction, str) or raw_direction not in ALLOWED_DIRECTIONS:
            raise ValueError("unsupported_vad_direction")

        self._direction = raw_direction
        self._scorer_factory = scorer_factory
        self._max_queued_bytes = max(WINDOW_SAMPLES * 2, int(max_queued_bytes))
        self._max_queued_items = max(1, int(max_queued_items))
        self._record_ranges = record_ranges
        self._publish_interval_s = max(0.01, float(publish_interval_s))

        enabled, resolved_model, resolved_report = _resolve_paths(
            raw_direction,
            environ=environ,
            model_path=model_path,
            report_path=report_path,
            has_custom_scorer=scorer_factory is not None,
        )
        self._enabled = enabled
        self._model_path = resolved_model
        self._report_path = resolved_report

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[tuple[Any, ...]] = deque()
        self._queued_bytes = 0
        self._closed = False
        self._pending_drop_gap = False

        self._accepted_samples = 0
        self._analysed_samples = 0
        self._projected_samples = 0
        self._dropped_samples = 0
        self._openings = 0
        self._discontinuities = 0
        self._drop_discontinuities = 0
        self._transcript_events = 0
        self._unclassified_transcript_events = 0
        self._transcript_in_projected_inactivity = 0
        self._max_inference_ms = 0.0
        self._failed = False
        self._failure_code: str | None = None
        self._recorded_ranges_snapshot: tuple[tuple[int, int], ...] = ()

        self._pub_key = (
            f"path:{os.path.abspath(resolved_report)}"
            if resolved_report is not None
            else f"dir:{raw_direction}"
        )
        self._generation = 0
        self._path_lock: threading.Lock | None = None
        self._thread: threading.Thread | None = None

        if self._enabled:
            self._generation, self._path_lock = _claim_generation(self._pub_key)
            self._thread = threading.Thread(
                target=self._worker_loop,
                name=f"vad-{raw_direction}",
                daemon=True,
            )
            self._thread.start()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def direction(self) -> str:
        return self._direction

    def audio(self, pcm: bytes) -> None:
        if not self._enabled or not pcm:
            return
        even_len = len(pcm) & ~1
        if even_len == 0:
            return
        data = bytes(pcm[:even_len])
        n_samples = even_len // 2
        with self._lock:
            if self._closed:
                return
            self._accepted_samples += n_samples
            if self._failed:
                self._dropped_samples += n_samples
                return
            if (
                self._queued_bytes + even_len > self._max_queued_bytes
                or len(self._queue) >= self._max_queued_items
            ):
                self._dropped_samples += n_samples
                if not self._pending_drop_gap:
                    self._pending_drop_gap = True
                    self._drop_discontinuities += 1
                return
            reset_before = self._pending_drop_gap
            self._pending_drop_gap = False
            self._queue.append((_CMD_AUDIO, data, reset_before))
            self._queued_bytes += even_len
            self._cond.notify()

    def unclassified_transcripts(self, count: int) -> None:
        """Count markers that cannot be aligned with confirmed PCM."""
        if self._enabled:
            with self._lock:
                if not self._closed:
                    self._unclassified_transcript_events += count

    def transcript(self) -> None:
        if not self._enabled:
            return
        with self._lock:
            if self._closed:
                return
            if self._failed:
                self._unclassified_transcript_events += 1
                self._cond.notify()
                return
            if len(self._queue) >= self._max_queued_items + _MAX_CONTROL_OVERFLOW:
                self._unclassified_transcript_events += 1
                return
            self._queue.append((_CMD_TRANSCRIPT, self._pending_drop_gap))
            self._cond.notify()

    def reset(self) -> None:
        if not self._enabled:
            return
        with self._lock:
            if self._closed or self._failed:
                return
            count_discontinuity = not self._pending_drop_gap
            self._pending_drop_gap = False
            if self._queue and self._queue[-1][0] == _CMD_RESET:
                return
            self._queue.append((_CMD_RESET, count_discontinuity))
            self._cond.notify()

    def close(self, *, incomplete: tuple[int, int] | None = None) -> None:
        if not self._enabled:
            return
        with self._lock:
            if self._closed:
                return
            if incomplete is not None:
                samples, markers = incomplete
                self._accepted_samples += samples
                self._dropped_samples += samples
                self._unclassified_transcript_events += markers
                self._failed = True
                self._failure_code = self._failure_code or "incomplete_observation"
            self._closed = True
            self._cond.notify_all()

    def join(self, timeout: float | None = None) -> bool:
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._build_snapshot_locked()

    def projected_ranges(self) -> tuple[tuple[int, int], ...]:
        with self._lock:
            return self._recorded_ranges_snapshot

    def _build_snapshot_locked(self) -> dict[str, Any]:
        unanalysed = max(0, self._accepted_samples - self._analysed_samples)
        return {
            "schema_version": 1,
            "direction": self._direction,
            "model": SILERO_VAD_V6_FILENAME,
            "accepted_samples": self._accepted_samples,
            "analysed_samples": self._analysed_samples,
            "projected_samples": self._projected_samples,
            "unanalysed_samples": unanalysed,
            "dropped_samples": self._dropped_samples,
            "openings": self._openings,
            "discontinuities": self._discontinuities + self._drop_discontinuities,
            "transcript_events": self._transcript_events + self._unclassified_transcript_events,
            "transcript_in_projected_inactivity": self._transcript_in_projected_inactivity,
            "max_inference_ms": round(self._max_inference_ms, 3),
            "failed": self._failed,
            "failure_code": self._failure_code,
        }

    def _sync_from_analyzer(
        self,
        analyzer: VadStreamAnalyzer,
        *,
        extra_dropped_samples: int = 0,
    ) -> None:
        with self._lock:
            self._analysed_samples = analyzer.analysed_samples
            self._projected_samples = analyzer.projected_samples()
            self._openings = analyzer.openings
            self._discontinuities = analyzer.discontinuities
            self._transcript_events = analyzer.transcript_events
            self._transcript_in_projected_inactivity = (
                analyzer.transcript_in_projected_inactivity
            )
            self._max_inference_ms = analyzer.max_inference_ms
            if self._record_ranges:
                self._recorded_ranges_snapshot = analyzer.projected_ranges()
            if extra_dropped_samples:
                self._dropped_samples += extra_dropped_samples

    def _discard_remaining_locked(self) -> None:
        while self._queue:
            item = self._queue.popleft()
            if item[0] == _CMD_AUDIO:
                data: bytes = item[1]
                self._queued_bytes -= len(data)
                self._dropped_samples += len(data) // 2
            elif item[0] == _CMD_TRANSCRIPT:
                self._unclassified_transcript_events += 1

    def _publish_if_configured(self) -> None:
        if self._report_path is None or self._path_lock is None:
            return
        with self._lock:
            payload = self._build_snapshot_locked()
        _atomic_write_report(
            self._report_path,
            payload,
            pub_key=self._pub_key,
            generation=self._generation,
            path_lock=self._path_lock,
        )

    def _load_scorer(self) -> WindowScorer:
        if self._scorer_factory is not None:
            try:
                return self._scorer_factory()
            except _VadFailure:
                raise
            except Exception:
                raise _VadFailure("ort_session_failed") from None
        if self._model_path is None:
            raise _VadFailure("model_missing")
        return SileroOrtScorer.from_model_path(self._model_path)

    def _fail(self, code: str) -> None:
        with self._lock:
            self._failed = True
            self._failure_code = code
            self._discard_remaining_locked()
        self._publish_if_configured()
        # Accepted audio still counts, but no further work is queued after failure.
        with self._cond:
            self._cond.wait_for(lambda: self._closed)
        self._publish_if_configured()

    def _worker_loop(self) -> None:
        try:
            analyzer = VadStreamAnalyzer(self._load_scorer(), record_ranges=self._record_ranges)
        except _VadFailure as exc:
            self._fail(exc.code)
            return

        deadline = time.monotonic() + self._publish_interval_s
        dirty = False
        while True:
            with self._cond:
                timeout = max(0.0, deadline - time.monotonic()) if dirty else None
                self._cond.wait_for(lambda: self._queue or self._closed, timeout=timeout)
                if self._closed and not self._queue:
                    break
                if self._closed and not _is_latest_generation(self._pub_key, self._generation):
                    self._discard_remaining_locked()
                    break
                item = self._queue.popleft() if self._queue else None
                if item and item[0] == _CMD_AUDIO:
                    self._queued_bytes -= len(item[1])

            if item:
                if item[0] == _CMD_AUDIO:
                    _, data, reset_before = item
                    if reset_before:
                        analyzer.reset(count_discontinuity=False)
                    lost = analyzer.process_pcm(data)
                    if lost:
                        self._sync_from_analyzer(analyzer, extra_dropped_samples=lost)
                        self._fail("ort_inference_failed")
                        return
                elif item[0] == _CMD_TRANSCRIPT:
                    _, after_drop = item
                    if after_drop:
                        analyzer.transcript_events += 1
                    else:
                        analyzer.record_transcript()
                else:
                    analyzer.reset(count_discontinuity=item[1])
                self._sync_from_analyzer(analyzer)
                dirty = True
            if dirty and time.monotonic() >= deadline:
                self._publish_if_configured()
                deadline = time.monotonic() + self._publish_interval_s
                dirty = False

        analyzer.close()
        self._sync_from_analyzer(analyzer)
        self._publish_if_configured()
