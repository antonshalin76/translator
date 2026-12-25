"""Causal gain for faint replies in validated 20 ms, 16 kHz mono PCM."""

import numpy as np


class QuietReply:
    def __init__(self) -> None:
        self._last_ns: int | None = None
        self._reset()

    def _reset(self) -> None:
        self._quiet = self._weak = self._boost = self._window = 0

    def apply(self, pcm: bytes, capture_ns: int) -> bytes:
        if self._last_ns is not None and not 0 <= capture_ns - self._last_ns < 1_000_000_000:
            self._reset()
        self._last_ns = capture_ns

        samples = np.frombuffer(pcm, dtype="<i2")
        peak = max(-int(samples.min()), int(samples.max()))
        start = 8 if self._boost else 1
        if self._boost:
            self._boost -= 1
        if peak > (1024 if self._boost else 512):
            self._reset()
        elif peak <= 32:
            self._quiet = min(self._quiet + 1, 75)
            self._weak = 0
            if self._quiet >= 12:
                self._boost = 0
        else:
            if self._quiet == 75:
                self._window = 8
            self._quiet = 0
            if self._window:
                self._observe(samples.astype(np.int32), peak)

        # Short pauses break a run but still consume the onset window.
        if self._window:
            self._window -= 1
        if not self._window:
            self._weak = 0

        target = 8 if self._boost else 1
        if start == target:
            return pcm if target == 1 else (samples * target).tobytes()
        start = min(start, max(1, 32767 // max(1, peak)))
        ramp = start * 320 + (target - start) * np.arange(1, 321)
        return np.trunc(samples * ramp / 320).astype("<i2").tobytes()

    def _observe(self, samples: np.ndarray, peak: int) -> None:
        power = int(np.dot(samples, samples))
        if self._weak == 0:
            self._first = power
        # The first frame may be partial. Require modulation beyond it too.
        if self._weak <= 1:
            self._low = self._high = power
        self._low = min(self._low, power)
        self._high = max(self._high, power)
        self._weak += 1
        if self._weak == 3:
            corr = np.correlate(samples, samples, "full")[319:520]
            crossed = np.maximum.accumulate(corr < 0)
            periodic = (crossed[40:] & (2 * corr[40:] > corr[0])).any()
            if peak * peak * 320 <= 4 * power or not periodic:
                self._window = 0
        if (
            self._weak >= 4
            and 5 * self._high >= 6 * self._low
            and max(self._high, self._first) >= 9 * min(self._low, self._first)
        ):
            self._boost = 150
            self._window = 0
