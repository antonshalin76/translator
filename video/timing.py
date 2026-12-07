"""Deterministic delay slewing, bounded frame FIFO, and 24 kHz -> 16 kHz audio timeline."""

from __future__ import annotations

from collections import deque
import math
import threading
from typing import Deque

import numpy as np
from scipy.signal import resample_poly


class SlewedDelayClock:
    """Rate-limits delay adjustments so pose and monitor sync never jump discontinuously."""

    def __init__(
        self,
        max_slew_ms_per_sec: float = 250.0,
        max_delay_ms: float = 6000.0,
        initial_ms: float = 0.0,
    ) -> None:
        self.max_slew_ms_per_sec = max(0.0, float(max_slew_ms_per_sec))
        self.max_delay_ms = max(0.0, float(max_delay_ms))
        self._current_ms = self._clamp(initial_ms)
        self._target_ms = self._current_ms

    @property
    def current_ms(self) -> float:
        return self._current_ms

    @property
    def target_ms(self) -> float:
        return self._target_ms

    def _clamp(self, value_ms: float) -> float:
        return max(0.0, min(float(value_ms), self.max_delay_ms))

    def set_target_ms(self, target_ms: float) -> None:
        self._target_ms = self._clamp(target_ms)

    def step(self, dt_s: float) -> float:
        dt = max(0.0, float(dt_s))
        max_delta = self.max_slew_ms_per_sec * dt
        diff = self._target_ms - self._current_ms
        if abs(diff) <= max_delta:
            self._current_ms = self._target_ms
        elif diff > 0.0:
            self._current_ms += max_delta
        else:
            self._current_ms -= max_delta
        self._current_ms = self._clamp(self._current_ms)
        return self._current_ms

    def reset(self, value_ms: float = 0.0) -> None:
        clamped = self._clamp(value_ms)
        self._current_ms = clamped
        self._target_ms = clamped


class FrameRingBuffer:
    """Thread-safe bounded FIFO holding recent frames indexed by monotonic nanoseconds."""

    def __init__(self, max_frames: int = 240) -> None:
        self._buf: Deque[tuple[int, np.ndarray]] = deque(maxlen=max(1, int(max_frames)))
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def push(self, pts_ns: int, frame: np.ndarray) -> None:
        ts = int(pts_ns)
        with self._lock:
            if self._buf and ts < self._buf[-1][0]:
                self._buf.clear()
            self._buf.append((ts, frame))

    def sample_at(self, target_pts_ns: int) -> tuple[int, np.ndarray] | None:
        target = int(target_pts_ns)
        with self._lock:
            if not self._buf:
                return None
            best: tuple[int, np.ndarray] | None = None
            for entry in self._buf:
                if entry[0] <= target:
                    best = entry
                else:
                    break
            return best if best is not None else self._buf[0]

    def prune_older_than(self, cutoff_pts_ns: int) -> int:
        cutoff = int(cutoff_pts_ns)
        removed = 0
        with self._lock:
            while len(self._buf) > 1 and self._buf[0][0] < cutoff:
                self._buf.popleft()
                removed += 1
        return removed


class PcmTimelineBuffer:
    """Maintains an incremental 16 kHz audio timeline from incoming 24 kHz daemon PCM chunks."""

    def __init__(
        self,
        sample_rate_in: int = 24000,
        sample_rate_out: int = 16000,
        max_duration_s: float = 10.0,
        silence_rms_threshold: float = 0.008,
    ) -> None:
        self.sample_rate_in = int(sample_rate_in)
        self.sample_rate_out = int(sample_rate_out)
        self.max_duration_ns = int(max(0.5, float(max_duration_s)) * 1_000_000_000)
        self.silence_rms_threshold = float(silence_rms_threshold)
        g = math.gcd(self.sample_rate_out, self.sample_rate_in)
        self._up = self.sample_rate_out // g
        self._down = self.sample_rate_in // g
        self._lock = threading.Lock()
        self._chunks: Deque[tuple[int, int, np.ndarray]] = deque()

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()

    def push_chunk(self, pcm_24k: np.ndarray, playout_end_ns: int) -> None:
        arr = np.asarray(pcm_24k)
        if arr.size == 0:
            return
        if np.issubdtype(arr.dtype, np.integer):
            audio_f32 = arr.astype(np.float32) / 32768.0
        else:
            audio_f32 = arr.astype(np.float32, copy=False)
        audio_f32 = np.clip(audio_f32.reshape(-1), -1.0, 1.0)

        if self._up == self._down:
            resampled = audio_f32.copy()
        else:
            resampled = resample_poly(audio_f32, self._up, self._down).astype(np.float32, copy=False)
        if resampled.size == 0:
            return

        end_ns = int(playout_end_ns)
        dur_ns = round(resampled.size * 1_000_000_000 / self.sample_rate_out)
        start_ns = end_ns - dur_ns
        cutoff_ns = end_ns - self.max_duration_ns
        with self._lock:
            self._chunks.append((start_ns, end_ns, resampled))
            while self._chunks and self._chunks[0][1] < cutoff_ns:
                self._chunks.popleft()

    def window_at(
        self,
        pts_ns: int,
        left_ms: float = 400.0,
        right_ms: float = 200.0,
    ) -> tuple[np.ndarray, bool, float]:
        total_samples = round((float(left_ms) + float(right_ms)) * self.sample_rate_out / 1000.0)
        out = np.zeros(max(1, total_samples), dtype=np.float32)
        with self._lock:
            chunks = tuple(self._chunks)
        if not chunks:
            return out, False, 0.0

        win_start_ns = int(pts_ns) - round(float(left_ms) * 1_000_000.0)
        win_end_ns = win_start_ns + round(out.size * 1_000_000_000 / self.sample_rate_out)
        ns_per_sample = 1_000_000_000.0 / self.sample_rate_out

        for c_start_ns, c_end_ns, samples in chunks:
            if c_end_ns <= win_start_ns or c_start_ns >= win_end_ns:
                continue
            ov_start = max(win_start_ns, c_start_ns)
            ov_end = min(win_end_ns, c_end_ns)
            if ov_end <= ov_start:
                continue
            dst_idx = max(0, min(out.size, round((ov_start - win_start_ns) / ns_per_sample)))
            src_idx = max(0, min(samples.size, round((ov_start - c_start_ns) / ns_per_sample)))
            count = min(
                round((ov_end - ov_start) / ns_per_sample),
                out.size - dst_idx,
                samples.size - src_idx,
            )
            if count > 0:
                out[dst_idx : dst_idx + count] = samples[src_idx : src_idx + count]

        rms = float(np.sqrt(np.mean(np.square(out))))
        return out, rms >= self.silence_rms_threshold, rms
