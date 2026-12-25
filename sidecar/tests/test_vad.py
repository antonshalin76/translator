from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import stat
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from translator_sidecar.vad import (
    ALLOWED_DIRECTIONS,
    CONTEXT_SAMPLES,
    HANGOVER_SAMPLES,
    INPUT_SAMPLES,
    PRE_ROLL_SAMPLES,
    SAMPLE_RATE_HZ,
    SILERO_VAD_V6_FILENAME,
    SILERO_VAD_V6_SHA256,
    WINDOW_SAMPLES,
    SileroOrtScorer,
    VadObserver,
    VadStreamAnalyzer,
    _HP80_A1,
    _HP80_A2,
    _HP80_B0,
    _HP80_B1,
    _HP80_B2,
    _VadFailure,
)


def _sine_pcm(
    n_samples: int,
    *,
    freq_hz: float = 440.0,
    amp: float = 0.5,
    phase: float = 0.0,
) -> bytes:
    idx = np.arange(n_samples, dtype=np.float64)
    vals = np.sin(2.0 * math.pi * freq_hz * idx / SAMPLE_RATE_HZ + phase) * amp
    pcm = np.clip(np.round(vals * 32767.0), -32768, 32767).astype("<i2")
    return pcm.tobytes()


def _silence_pcm(n_samples: int) -> bytes:
    return b"\x00\x00" * n_samples


def _dc_pcm(n_samples: int, value: int = 10000) -> bytes:
    return np.full(n_samples, value, dtype="<i2").tobytes()


class RecordingScorer:
    """Deterministic scorer recording exact [1, 576] inputs and returning scripted probs."""

    def __init__(self, probs: list[float] | None = None, *, default: float = 0.0) -> None:
        self.probs = list(probs or [])
        self.default = default
        self.inputs: list[np.ndarray] = []
        self.reset_count = 0
        self._idx = 0

    def score(self, input_tensor: np.ndarray) -> float:
        assert input_tensor.shape == (1, INPUT_SAMPLES)
        assert input_tensor.dtype == np.float32
        self.inputs.append(input_tensor.copy())
        if self._idx < len(self.probs):
            val = self.probs[self._idx]
        else:
            val = self.default
        self._idx += 1
        return val

    def reset(self) -> None:
        self.reset_count += 1


class EnergyScorer:
    """Deterministic content-based scorer: triggers when RMS exceeds threshold."""

    def __init__(self, rms_threshold: float = 0.05) -> None:
        self._rms_threshold = rms_threshold
        self.inputs: list[np.ndarray] = []
        self.reset_count = 0

    def score(self, input_tensor: np.ndarray) -> float:
        self.inputs.append(input_tensor.copy())
        window = input_tensor[0, CONTEXT_SAMPLES:]
        rms = float(np.sqrt(np.mean(window * window)))
        return 0.9 if rms >= self._rms_threshold else 0.05

    def reset(self) -> None:
        self.reset_count += 1


class BlockingScorer:
    """Scorer that pauses on a gate for saturation and forced-order tests."""

    def __init__(
        self,
        *,
        entered: threading.Event,
        gate: threading.Event,
        prob: float = 0.9,
    ) -> None:
        self._entered = entered
        self._gate = gate
        self._prob = prob
        self.calls = 0
        self.reset_count = 0

    def score(self, input_tensor: np.ndarray) -> float:
        self.calls += 1
        self._entered.set()
        self._gate.wait(timeout=5.0)
        return self._prob

    def reset(self) -> None:
        self.reset_count += 1


class FailingScorer:
    def __init__(self, fail_on_call: int = 1) -> None:
        self._fail_on_call = fail_on_call
        self.calls = 0

    def score(self, input_tensor: np.ndarray) -> float:
        self.calls += 1
        if self.calls >= self._fail_on_call:
            raise RuntimeError("synthetic inference failure")
        return 0.8

    def reset(self) -> None:
        return None


def _reference_hp80(pcm: bytes) -> list[float]:
    xs = (np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0).tolist()
    x1 = x2 = y1 = y2 = 0.0
    out: list[float] = []
    for x in xs:
        y = _HP80_B0 * x + _HP80_B1 * x1 + _HP80_B2 * x2 - _HP80_A1 * y1 - _HP80_A2 * y2
        x2, x1 = x1, x
        y2, y1 = y1, y
        out.append(y)
    return out


def test_direction_allowlist_and_rejection() -> None:
    for direction in ALLOWED_DIRECTIONS:
        obs = VadObserver(direction, environ={"TRANSLATOR_VAD_SHADOW": "0"})
        assert obs.direction == direction
        assert obs.enabled is False
        obs.close()
        assert obs.join(timeout=1.0)

    for bad in ("", "mic", "../etc/passwd", "zoom-0", "zoom-4", "microphone/../../x"):
        with pytest.raises(ValueError, match="unsupported_vad_direction"):
            VadObserver(bad, environ={"TRANSLATOR_VAD_SHADOW": "0"})


def test_hp80_double_precision_and_context_assembly_and_reset() -> None:
    pcm = _dc_pcm(1024, 16384) + _sine_pcm(512, freq_hz=4000.0, amp=0.5)
    scorer = RecordingScorer(default=0.0)
    analyzer = VadStreamAnalyzer(scorer, record_ranges=True)

    analyzer.process_pcm(pcm[: 512 * 2])
    analyzer.process_pcm(pcm[512 * 2 : 1024 * 2])

    ref = _reference_hp80(pcm[: 1024 * 2])
    w0 = np.asarray(ref[:512], dtype=np.float32)
    w1 = np.asarray(ref[512:1024], dtype=np.float32)

    assert len(scorer.inputs) == 2
    assert np.array_equal(scorer.inputs[0][0, :CONTEXT_SAMPLES], np.zeros(64, dtype=np.float32))
    assert np.array_equal(scorer.inputs[0][0, CONTEXT_SAMPLES:], w0)
    assert np.array_equal(scorer.inputs[1][0, :CONTEXT_SAMPLES], w0[-CONTEXT_SAMPLES:])
    assert np.array_equal(scorer.inputs[1][0, CONTEXT_SAMPLES:], w1)
    # DC step decays close to zero by sample 1023 under HP80.
    assert abs(float(w1[-1])) < 0.01

    # Reset clears filter state, context, and scorer state.
    analyzer.reset()
    assert scorer.reset_count == 1
    assert analyzer.discontinuities == 1

    analyzer.process_pcm(pcm[1024 * 2 :])
    ref_after = _reference_hp80(pcm[1024 * 2 :])
    w2 = np.asarray(ref_after[:512], dtype=np.float32)
    assert np.array_equal(scorer.inputs[2][0, :CONTEXT_SAMPLES], np.zeros(64, dtype=np.float32))
    assert np.array_equal(scorer.inputs[2][0, CONTEXT_SAMPLES:], w2)


def test_partition_invariance_320_512_and_seeded_chunks() -> None:
    # 5 seconds total: 1s silence + 0.5s speech + 3.5s silence (hangover expires cleanly)
    full_pcm = (
        _silence_pcm(16_000)
        + _sine_pcm(8_000, freq_hz=440.0, amp=0.5)
        + _silence_pcm(56_000)
    )

    def run_chunks(chunk_sizes_samples: list[int]) -> tuple[dict[str, int], tuple[tuple[int, int], ...], list[np.ndarray]]:
        scorer = EnergyScorer(rms_threshold=0.05)
        analyzer = VadStreamAnalyzer(scorer, record_ranges=True)
        pos = 0
        for n in chunk_sizes_samples:
            end = min(len(full_pcm), pos + n * 2)
            if end > pos:
                analyzer.process_pcm(full_pcm[pos:end])
            pos = end
        if pos < len(full_pcm):
            analyzer.process_pcm(full_pcm[pos:])
        analyzer.close()
        metrics = {
            "analysed": analyzer.analysed_samples,
            "projected": analyzer.projected_samples(),
            "openings": analyzer.openings,
            "discontinuities": analyzer.discontinuities,
        }
        return metrics, analyzer.projected_ranges(), scorer.inputs

    total_samples = len(full_pcm) // 2
    m_320, r_320, in_320 = run_chunks([320] * (total_samples // 320))
    m_512, r_512, in_512 = run_chunks([512] * (total_samples // 512))

    rng = random.Random(20260417)
    seeded_sizes: list[int] = []
    remaining = total_samples
    while remaining > 0:
        step = min(remaining, rng.randint(1, 2048))
        seeded_sizes.append(step)
        remaining -= step
    m_seed, r_seed, in_seed = run_chunks(seeded_sizes)

    assert m_320 == m_512 == m_seed
    assert r_320 == r_512 == r_seed
    assert len(in_320) == len(in_512) == len(in_seed)
    for a, b, c in zip(in_320, in_512, in_seed):
        assert np.array_equal(a, b)
        assert np.array_equal(a, c)
    assert m_320["openings"] == 1
    assert sum(end - start for start, end in r_320) == m_320["projected"]


def test_silence_produces_zero_openings_and_zero_projection() -> None:
    scorer = RecordingScorer(default=0.4999)
    analyzer = VadStreamAnalyzer(scorer, record_ranges=True)
    analyzer.process_pcm(_silence_pcm(16_000))
    analyzer.close()
    assert analyzer.openings == 0
    assert analyzer.projected_samples() == 0
    assert analyzer.projected_ranges() == ()
    assert analyzer.analysed_samples == (16_000 // WINDOW_SAMPLES) * WINDOW_SAMPLES


def test_interval_overlap_reopen_active_tail_and_clear_boundary_reset() -> None:
    # 250 windows = 128,000 samples (8 seconds)
    probs = [0.0] * 250
    # Trigger 1 at window index 19 -> window_end = 20 * 512 = 10,240
    # Interval 1: [10240 - 7680, 10240 + 48000) = [2560, 58240)
    probs[19] = 0.5  # exact >= 0.5 threshold
    # Trigger 2 at window index 117 -> window_end = 118 * 512 = 60,416
    # Pre-roll starts at 60416 - 7680 = 52,736 <= 58,240 -> overlaps Interval 1!
    # Merged union: [2560, 60416 + 48000) = [2560, 108416)
    probs[117] = 0.8
    # Trigger 3 at window index 245 -> window_end = 246 * 512 = 125,952
    # Pre-roll starts at 125952 - 7680 = 118,272 > 108,416 -> disjoint interval!
    # Active tail capped at observed samples (128,000 + 200 remainder = 128,200)!
    probs[245] = 0.9

    scorer_prod = RecordingScorer(probs)
    analyzer_prod = VadStreamAnalyzer(scorer_prod, record_ranges=False)
    scorer_qa = RecordingScorer(probs)
    analyzer_qa = VadStreamAnalyzer(scorer_qa, record_ranges=True)

    pcm = _silence_pcm(250 * WINDOW_SAMPLES + 200)
    analyzer_prod.process_pcm(pcm)
    analyzer_qa.process_pcm(pcm)

    expected_ranges = ((2_560, 108_416), (118_272, 128_200))
    expected_projected = (108_416 - 2_560) + (128_200 - 118_272)

    # Active tail included even before close/reset!
    assert analyzer_qa.is_projected_active() is True
    assert analyzer_qa.openings == 3
    assert analyzer_qa.projected_ranges() == expected_ranges
    assert analyzer_qa.projected_samples() == expected_projected
    assert analyzer_prod.projected_samples() == expected_projected
    # Production mode keeps zero range storage.
    assert analyzer_prod.projected_ranges() == ()

    # Accepting clear boundary while active closes sequence at samples seen and resets for next.
    analyzer_qa.reset()
    assert analyzer_qa.is_projected_active() is False
    assert analyzer_qa.discontinuities == 1
    assert analyzer_qa.projected_samples() == expected_projected
    assert analyzer_qa.projected_ranges() == expected_ranges

    # Next sequence triggers at window 0 (512) and has only 512 samples seen -> [0, 512).
    scorer_qa.probs.append(0.75)
    analyzer_qa.process_pcm(_silence_pcm(WINDOW_SAMPLES))
    analyzer_qa.close()
    assert analyzer_qa.openings == 4
    assert analyzer_qa.projected_samples() == expected_projected + WINDOW_SAMPLES
    assert analyzer_qa.projected_ranges() == expected_ranges + ((128_200, 128_200 + WINDOW_SAMPLES),)


def test_full_duplex_isolation_and_zoom_49152_batch_and_immutable_copy(
    tmp_path: Path,
) -> None:
    env = {"XDG_RUNTIME_DIR": str(tmp_path)}
    mic = VadObserver(
        "microphone",
        environ=env,
        scorer_factory=lambda: EnergyScorer(rms_threshold=0.05),
    )
    spk = VadObserver(
        "speaker",
        environ=env,
        scorer_factory=lambda: EnergyScorer(rms_threshold=0.05),
    )
    zoom = VadObserver(
        "zoom-2",
        environ=env,
        scorer_factory=lambda: EnergyScorer(rms_threshold=0.05),
    )

    # Mutable bytearray mutated immediately after .audio() must not corrupt observed bytes.
    mutable_speech = bytearray(_sine_pcm(49_152 // 2, freq_hz=440.0, amp=0.5))
    assert len(mutable_speech) == 49_152
    mic.audio(mutable_speech)
    zoom.audio(mutable_speech)
    mutable_speech[:] = b"\x00" * len(mutable_speech)
    spk.audio(_silence_pcm(49_152 // 2))

    # Send 3 consecutive Zoom 49152-byte batches -> zero drops.
    zoom_batch = _sine_pcm(49_152 // 2, freq_hz=600.0, amp=0.5)
    for _ in range(3):
        zoom.audio(zoom_batch)

    mic.close()
    spk.close()
    zoom.close()
    assert mic.join(timeout=3.0)
    assert spk.join(timeout=3.0)
    assert zoom.join(timeout=3.0)

    mic_snap = mic.snapshot()
    spk_snap = spk.snapshot()
    zoom_snap = zoom.snapshot()

    assert mic_snap["direction"] == "microphone"
    assert mic_snap["openings"] == 1
    assert mic_snap["projected_samples"] == 49_152 // 2
    assert mic_snap["dropped_samples"] == 0

    assert spk_snap["direction"] == "speaker"
    assert spk_snap["openings"] == 0
    assert spk_snap["projected_samples"] == 0
    assert spk_snap["dropped_samples"] == 0

    assert zoom_snap["direction"] == "zoom-2"
    assert zoom_snap["accepted_samples"] == 4 * (49_152 // 2)
    assert zoom_snap["analysed_samples"] == 4 * (49_152 // 2)
    assert zoom_snap["dropped_samples"] == 0
    assert zoom_snap["openings"] == 1

    # Private runtime JSON files written cleanly under $XDG_RUNTIME_DIR/translator/.
    vad_dir = tmp_path / "translator"
    assert stat.S_IMODE(vad_dir.stat().st_mode) == 0o700
    for name, expected in (
        ("vad-microphone.json", mic_snap),
        ("vad-speaker.json", spk_snap),
        ("vad-zoom-2.json", zoom_snap),
    ):
        report_file = vad_dir / name
        assert report_file.is_file()
        assert stat.S_IMODE(report_file.stat().st_mode) == 0o600
        loaded = json.loads(report_file.read_text(encoding="utf-8"))
        assert loaded == expected
    assert not list(vad_dir.glob("*.tmp"))


def test_transcripts_follow_sample_coverage_across_worker_delay() -> None:
    obs = VadObserver(
        "microphone",
        environ={},
        scorer_factory=lambda: RecordingScorer([0.0, 1.0]),
    )
    obs.audio(_silence_pcm(512))
    obs.transcript()
    obs.audio(_silence_pcm(94 * 512))
    # 93 negative windows leave 384 samples (24 ms). A stalled producer
    # cannot add silent samples. Only actual PCM may expire the projection.
    time.sleep(0.04)
    obs.transcript()
    obs.audio(_silence_pcm(383))
    obs.transcript()
    obs.audio(_silence_pcm(1))
    obs.transcript()

    obs.close()
    assert obs.join(timeout=3.0)
    snap = obs.snapshot()
    assert snap["transcript_events"] == 4
    assert snap["transcript_in_projected_inactivity"] == 2


def test_controlled_saturation_nonblocking_close_and_start_recovery(
    tmp_path: Path,
) -> None:
    entered = threading.Event()
    gate = threading.Event()
    report_path = tmp_path / "vad-microphone.json"
    scorers: list[BlockingScorer] = []

    def make_blocking() -> BlockingScorer:
        sc = BlockingScorer(entered=entered, gate=gate, prob=0.9)
        scorers.append(sc)
        return sc

    old = VadObserver(
        "microphone",
        report_path=report_path,
        scorer_factory=make_blocking,
        max_queued_bytes=2048,
        max_queued_items=2,
    )

    chunk = _silence_pcm(WINDOW_SAMPLES)  # 1024 bytes
    old.audio(chunk)
    assert entered.wait(timeout=2.0)

    # Saturate bounded queue while worker is blocked: producer must never block.
    t0 = time.monotonic()
    for _ in range(10):
        old.audio(chunk)
    assert (time.monotonic() - t0) < 0.2

    # Non-blocking close even while worker is blocked inside scorer.
    t1 = time.monotonic()
    old.close()
    assert (time.monotonic() - t1) < 0.2

    # Immediately start replacement observer and complete it BEFORE old finishes!
    new = VadObserver(
        "microphone",
        report_path=report_path,
        scorer_factory=lambda: RecordingScorer(default=0.0),
    )
    new.audio(_silence_pcm(1024))
    new.close()
    assert new.join(timeout=3.0)

    newest_on_disk = json.loads(report_path.read_text(encoding="utf-8"))
    assert newest_on_disk["accepted_samples"] == 1024
    assert newest_on_disk["projected_samples"] == 0
    assert newest_on_disk["dropped_samples"] == 0

    # Forced order: release old observer AFTER new has already published.
    gate.set()
    assert old.join(timeout=3.0)

    old_snap = old.snapshot()
    assert old_snap["dropped_samples"] > 0
    assert old_snap["unanalysed_samples"] >= old_snap["dropped_samples"]
    assert old_snap["discontinuities"] >= 1
    assert old_snap["projected_samples"] <= old_snap["analysed_samples"]

    # Stale old observer MUST NOT overwrite newer metrics on disk!
    after_old_on_disk = json.loads(report_path.read_text(encoding="utf-8"))
    assert after_old_on_disk == newest_on_disk


@pytest.mark.parametrize("explicit_reset", [False, True])
def test_overflow_resets_continuity_before_next_accepted_chunk(explicit_reset: bool) -> None:
    entered = threading.Event()
    gate = threading.Event()
    captured: list[np.ndarray] = []
    resets = [0]

    class GateRecordingScorer:
        def score(self, input_tensor: np.ndarray) -> float:
            captured.append(input_tensor.copy())
            if len(captured) == 1:
                entered.set()
                gate.wait(timeout=5.0)
            return 0.0

        def reset(self) -> None:
            resets[0] += 1

    obs = VadObserver(
        "microphone",
        environ={},
        scorer_factory=GateRecordingScorer,
        max_queued_bytes=1024,
        max_queued_items=8,
    )
    chunk_a = _sine_pcm(WINDOW_SAMPLES, freq_hz=440.0, amp=0.5)
    chunk_b = _sine_pcm(WINDOW_SAMPLES, freq_hz=660.0, amp=0.5)
    chunk_c = _sine_pcm(WINDOW_SAMPLES, freq_hz=880.0, amp=0.5)
    chunk_d = _sine_pcm(WINDOW_SAMPLES, freq_hz=1000.0, amp=0.5)

    obs.audio(chunk_a)  # picked up by worker and blocks on gate
    assert entered.wait(timeout=2.0)
    obs.audio(chunk_b)  # One pending window fills the byte budget.
    obs.audio(chunk_c)  # dropped due to overflow -> sets pending drop gap!
    if explicit_reset:
        obs.reset()
    obs.transcript()

    gate.set()
    # Wait until worker drains chunk_b so queue has space again.
    deadline = time.monotonic() + 2.0
    while len(captured) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(captured) == 2

    obs.audio(chunk_d[:640])
    obs.transcript()
    obs.audio(chunk_d[640:])
    obs.transcript()
    obs.close()
    assert obs.join(timeout=3.0)

    assert len(captured) == 3
    # Context before chunk_d MUST be all zeros (never combined with chunk_b across dropped chunk_c).
    assert np.array_equal(captured[2][0, :CONTEXT_SAMPLES], np.zeros(64, dtype=np.float32))
    snap = obs.snapshot()
    assert snap["dropped_samples"] == WINDOW_SAMPLES
    assert snap["discontinuities"] == 1
    assert snap["transcript_events"] == 3
    assert snap["transcript_in_projected_inactivity"] == 1
    assert resets[0] >= 2  # once for drop gap reset, once on close


def test_fault_modes_hash_mismatch_missing_model_and_inference_error(
    tmp_path: Path,
) -> None:
    # 1) Missing model
    missing_report = tmp_path / "missing.json"
    obs_missing = VadObserver(
        "microphone",
        model_path=tmp_path / "does_not_exist.onnx",
        report_path=missing_report,
    )
    obs_missing.audio(_silence_pcm(1024))
    obs_missing.transcript()
    obs_missing.close()
    assert obs_missing.join(timeout=3.0)
    snap_missing = json.loads(missing_report.read_text(encoding="utf-8"))
    assert snap_missing["failed"] is True
    assert snap_missing["failure_code"] == "model_missing"
    assert snap_missing["accepted_samples"] == 1024
    assert snap_missing["analysed_samples"] == 0
    assert snap_missing["unanalysed_samples"] == 1024
    assert snap_missing["dropped_samples"] == 1024
    assert snap_missing["transcript_events"] == 1
    assert snap_missing["transcript_in_projected_inactivity"] == 0

    # 2) Corrupt model hash mismatch
    bad_model = tmp_path / SILERO_VAD_V6_FILENAME
    bad_model.write_bytes(b"not a valid silero onnx model")
    mismatch_report = tmp_path / "mismatch.json"
    obs_bad = VadObserver(
        "speaker",
        model_path=bad_model,
        report_path=mismatch_report,
    )
    obs_bad.audio(_silence_pcm(512))
    obs_bad.close()
    assert obs_bad.join(timeout=3.0)
    snap_bad = json.loads(mismatch_report.read_text(encoding="utf-8"))
    assert snap_bad["failed"] is True
    assert snap_bad["failure_code"] == "model_hash_mismatch"
    # Never leak file paths in JSON report.
    raw_json = mismatch_report.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_json

    # 3) Inference failure mid-chunk
    err_report = tmp_path / "infer_err.json"
    obs_err = VadObserver(
        "zoom-1",
        report_path=err_report,
        scorer_factory=lambda: FailingScorer(fail_on_call=2),
    )
    obs_err.audio(_silence_pcm(1536))  # 3 windows: window 1 succeeds, window 2 raises
    obs_err.close()
    assert obs_err.join(timeout=3.0)
    snap_err = json.loads(err_report.read_text(encoding="utf-8"))
    assert snap_err["failed"] is True
    assert snap_err["failure_code"] == "ort_inference_failed"
    assert snap_err["accepted_samples"] == 1536
    assert snap_err["analysed_samples"] == 512
    assert snap_err["dropped_samples"] == 1024
    assert snap_err["unanalysed_samples"] == 1024


def test_socket_parent_fallback_and_unconfigured_no_side_effects(tmp_path: Path) -> None:
    # Unconfigured env: completely disabled, zero files written.
    obs_unconfigured = VadObserver("microphone", environ={"GEMINI_API_KEY": "AIzaFake"})
    assert obs_unconfigured.enabled is False
    obs_unconfigured.audio(_silence_pcm(1024))
    obs_unconfigured.close()
    assert obs_unconfigured.join(timeout=1.0)

    # Socket parent fallback when XDG_RUNTIME_DIR is absent.
    sock_dir = tmp_path / "sockdir"
    sock_dir.mkdir()
    obs_sock = VadObserver(
        "speaker",
        environ={"TRANSLATOR_SIDECAR_SOCKET": str(sock_dir / "sidecar.sock")},
        scorer_factory=lambda: RecordingScorer(default=0.0),
    )
    obs_sock.audio(_silence_pcm(512))
    obs_sock.close()
    assert obs_sock.join(timeout=3.0)
    assert (sock_dir / "vad-speaker.json").is_file()


def test_silero_ort_scorer_contract_with_mocked_ort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file = tmp_path / SILERO_VAD_V6_FILENAME
    payload = b"mock-silero-model"
    model_file.write_bytes(payload)
    monkeypatch.setattr(
        "translator_sidecar.vad.SILERO_VAD_V6_SHA256",
        hashlib.sha256(payload).hexdigest(),
    )

    created: dict[str, object] = {}

    class FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.log_severity_level = 0

    class FakeInferenceSession:
        def __init__(self, model_bytes, *, sess_options, providers) -> None:
            created["model_bytes"] = model_bytes
            created["intra"] = sess_options.intra_op_num_threads
            created["inter"] = sess_options.inter_op_num_threads
            created["providers"] = list(providers)
            self.calls: list[dict[str, np.ndarray]] = []

        def run(self, output_names, inputs):
            assert output_names == ["speech_probs", "hn", "cn"]
            assert inputs["input"].shape == (1, 576)
            assert inputs["input"].dtype == np.float32
            assert inputs["h"].shape == (1, 1, 128)
            assert inputs["c"].shape == (1, 1, 128)
            self.calls.append({k: v.copy() for k, v in inputs.items()})
            hn = np.full((1, 1, 128), 0.25, dtype=np.float32)
            cn = np.full((1, 1, 128), 0.5, dtype=np.float32)
            return np.array([0.75], dtype=np.float32), hn, cn

    fake_ort = ModuleType("onnxruntime")
    fake_ort.SessionOptions = FakeSessionOptions  # type: ignore[attr-defined]
    fake_ort.InferenceSession = FakeInferenceSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    scorer = SileroOrtScorer.from_model_path(model_file)
    assert created == {
        "model_bytes": payload,
        "intra": 1,
        "inter": 1,
        "providers": ["CPUExecutionProvider"],
    }

    inp = np.zeros((1, 576), dtype=np.float32)
    p1 = scorer.score(inp)
    p2 = scorer.score(inp)
    assert p1 == pytest.approx(0.75)
    assert p2 == pytest.approx(0.75)

    sess = scorer._session
    assert np.all(sess.calls[0]["h"] == 0.0)
    assert np.all(sess.calls[0]["c"] == 0.0)
    assert np.all(sess.calls[1]["h"] == 0.25)
    assert np.all(sess.calls[1]["c"] == 0.5)

    scorer.reset()
    scorer.score(inp)
    assert np.all(sess.calls[2]["h"] == 0.0)
    assert np.all(sess.calls[2]["c"] == 0.0)


def test_real_silero_v6_model_if_configured(tmp_path: Path) -> None:
    explicit_path = os.environ.get("TRANSLATOR_VAD_MODEL_PATH", "").strip()
    vad_dir = os.environ.get("TRANSLATOR_VAD_DIR", "").strip()
    if explicit_path:
        model_path = Path(explicit_path)
    elif vad_dir:
        model_path = Path(vad_dir) / SILERO_VAD_V6_FILENAME
    else:
        pytest.skip("TRANSLATOR_VAD_DIR not configured for real model verification")

    if not model_path.is_file():
        pytest.skip(f"real model not found at {model_path}")

    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == SILERO_VAD_V6_SHA256

    report_path = tmp_path / "vad-microphone.json"
    obs_320 = VadObserver(
        "microphone",
        model_path=model_path,
        report_path=report_path,
        record_ranges=True,
    )
    obs_512 = VadObserver(
        "speaker",
        model_path=model_path,
        environ={},
        record_ranges=True,
    )

    pcm = _silence_pcm(16_000) + _sine_pcm(4_096, freq_hz=220.0, amp=0.5)
    for offset in range(0, len(pcm), 320 * 2):
        obs_320.audio(pcm[offset : offset + 320 * 2])
    for offset in range(0, len(pcm), 512 * 2):
        obs_512.audio(pcm[offset : offset + 512 * 2])

    obs_320.close()
    obs_512.close()
    assert obs_320.join(timeout=10.0)
    assert obs_512.join(timeout=10.0)

    s320 = json.loads(report_path.read_text(encoding="utf-8"))
    s512 = obs_512.snapshot()
    assert s320["failed"] is False
    assert s320["failure_code"] is None
    assert s320["analysed_samples"] == ((len(pcm) // 2) // WINDOW_SAMPLES) * WINDOW_SAMPLES
    assert s320["max_inference_ms"] > 0.0
    assert s512["analysed_samples"] == s320["analysed_samples"]
    assert s512["projected_samples"] == s320["projected_samples"]
    assert s512["openings"] == s320["openings"]
    assert obs_512.projected_ranges() == obs_320.projected_ranges()


def test_interrupted_zoom_only_counts_confirmed_audio_and_unclassified_markers(tmp_path: Path) -> None:
    from io import BytesIO
    from translator_sidecar.zoom_vad import run

    report = tmp_path / "vad-zoom-1.json"
    observer = VadObserver(
        "zoom-1", report_path=report, scorer_factory=lambda: RecordingScorer(default=0.0)
    )
    observer.audio(_silence_pcm(512))
    assert run("zoom-1", BytesIO(b"t\nx 24576 15\n"), lambda _: observer) == 0
    state = json.loads(report.read_text())
    assert state["accepted_samples"] == 512 + 24576
    assert state["analysed_samples"] == 512
    assert state["unanalysed_samples"] == state["dropped_samples"] == 24576
    assert state["transcript_events"] == 16
    assert state["transcript_in_projected_inactivity"] == 1
    assert state["failed"] and state["failure_code"] == "incomplete_observation"
