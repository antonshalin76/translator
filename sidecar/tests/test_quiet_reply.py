"""Quiet PCM must be forwarded in place on the existing 20 ms timeline."""

import numpy as np
import pytest

from translator_sidecar.quiet_reply import QuietReply

SILENCE = bytes(640)
FRAME_NS = 20_000_000


def pulse(level: int) -> bytes:
    period = [level] * 10 + [0] * 40 + [-level] * 10 + [0] * 40
    return np.array((period * 4)[:320], dtype="<i2").tobytes()


def after_silence() -> QuietReply:
    lift = QuietReply()
    for i in range(75):
        assert lift.apply(SILENCE, i * FRAME_NS) == SILENCE
    return lift


def test_quiet_reply_after_silence() -> None:
    lift = after_silence()
    for i, level in enumerate((48, 100, 210), start=75):
        assert lift.apply(pulse(level), i * FRAME_NS) == pulse(level)
    ramp = lift.apply(pulse(240), 78 * FRAME_NS)
    assert np.frombuffer(ramp, "<i2")[[0, 50, 301]].tolist() == [245, -507, 1825]
    assert lift.apply(pulse(200), 79 * FRAME_NS) == pulse(1600)


def test_interrupted_onset_expires() -> None:
    lift = after_silence()
    frames = [pulse(48), pulse(100), SILENCE] * 100
    for i, pcm in enumerate(frames + [pulse(x) for x in (48, 100, 210, 240, 200)], start=75):
        assert lift.apply(pcm, i * FRAME_NS) == pcm


def test_stationary_hum_after_partial_onset() -> None:
    u = 3 * np.pi * (np.arange(320 * 12 - 319) - 480.5) / 400
    for tone in (128 * np.cos(2 * u), -400 * np.cos(2 * u) + 78 * np.cos(u)):
        lift = after_silence()
        for i, samples in enumerate(np.pad(np.rint(tone), (319, 0)).reshape(-1, 320), start=75):
            pcm = samples.astype("<i2").tobytes()
            assert lift.apply(pcm, i * FRAME_NS) == pcm


def test_impulses_unipolar_pulses_noise_and_normal_levels_pass_through() -> None:
    rng = np.random.default_rng(99)
    for pattern in (np.arange(320) == 0, np.arange(320) % 50 < 10, rng.uniform(-1, 1, 320)):
        lift = after_silence()
        for i, level in enumerate((48, 100, 210, 240, 200), start=75):
            pcm = np.rint(pattern * level).astype("<i2").tobytes()
            assert lift.apply(pcm, i * FRAME_NS) == pcm
    lift = after_silence()
    for i, level in enumerate((513, 1000, 2100, 2400, 2000), start=75):
        assert lift.apply(pulse(level), i * FRAME_NS) == pulse(level)


@pytest.mark.parametrize("gap_ns", [-1, 999_999_999, 1_000_000_000])
def test_capture_discontinuity_clears_eligibility_and_active_gain(gap_ns: int) -> None:
    for gap_at in range(75, 80):
        lift = after_silence()
        capture = 74 * FRAME_NS
        for i, level in enumerate((48, 100, 210, 240, 200), start=75):
            capture += gap_ns if i == gap_at else FRAME_NS
            wire = lift.apply(pulse(level), capture)
        assert wire == pulse(1600 if gap_ns == 999_999_999 else 200)


def test_generated_level_changes_do_not_wrap() -> None:
    rng = np.random.default_rng(78)
    for peak in (1024, 1025, 4096, 16383, 32767, 32768):
        lift = after_silence()
        for i, level in enumerate((48, 100, 210, 240), start=75):
            lift.apply(pulse(level), i * FRAME_NS)
        source = rng.integers(-peak, min(32768, peak + 1), size=320)
        source[0] = -peak
        pcm = source.astype("<i2").tobytes()
        wire = lift.apply(pcm, 79 * FRAME_NS)
        result = np.frombuffer(wire, "<i2").astype(np.int32)
        assert np.array_equal(np.sign(result), np.sign(source))
        assert np.all(np.abs(result) >= np.abs(source))
        assert np.all(np.abs(result) <= 8 * np.abs(source))
