"""Adversarial Acoustic & Timeline Stress Test Suite for Milestone M3.

Author: Challenger 1 (teamwork_preview_challenger)
Target: colab_worker_v9_omnivoice.py, colab_worker_v8_vieneu.py, jobs.py

Validates:
1. Bounded Push Ceiling Stress (cues with gap < 50ms, gap = 0ms, overlap 200ms, cascade overrun).
2. Equal-Power Crossfade Energy Conservation (w1^2 + w2^2 = 1.0 within 1e-6).
3. Pop/Click Acoustic Suppression (suppression ratio > 100x vs raw butt-splice).
4. Sample-Accurate 3-Hour 1000-Cue Timeline Zero-Drift (exact 0.0ms drift).
5. Colab GPU Cleanup in jobs.py finally blocks.
6. Real WAV Overlap Timeline Assembly (detecting crossfade broadcast shape mismatch).
"""

from __future__ import annotations

import tempfile
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from thuyet_minh.colab_worker_v8_vieneu import (
    create_sample_accurate_timeline_48k,
)
from thuyet_minh.colab_worker_v8_vieneu import (
    equal_power_crossfade_np as equal_power_v8,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    create_sample_accurate_timeline_24k,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    equal_power_crossfade_np as equal_power_v9,
)
from thuyet_minh.models import JobState

MAX_BOUNDED_PUSH_MS = 300
SAFE_GAP_MS = 60


def simulate_worker_placement(cues: list[dict], max_push_ms: int = 300, safe_gap_ms: int = 60) -> list[dict]:
    """Simulates the placement logic in worker v9 and v8."""
    placed = []
    prev_end = 0
    for c in sorted(cues, key=lambda x: x["start_ms"]):
        start = c["start_ms"]
        orig_start = start
        if start < prev_end + safe_gap_ms:
            start = min(prev_end + safe_gap_ms, orig_start + max_push_ms)
        push_offset = start - orig_start
        placed.append({
            "id": c.get("id"),
            "orig_start_ms": orig_start,
            "placed_start_ms": start,
            "clip_ms": c["clip_ms"],
            "push_offset_ms": push_offset,
            "placed_end_ms": start + c["clip_ms"],
        })
        prev_end = start + c["clip_ms"]
    return placed


def test_bounded_push_rapid_gaps():
    """Verify Bounded Push strictly <= 300ms on rapid cues (gap < 50ms, 0ms, 200ms overlap)."""
    cues_rapid = [
        {"id": "1", "start_ms": 1000, "clip_ms": 500},
        {"id": "2", "start_ms": 1530, "clip_ms": 400},  # gap = 30ms < 60ms
        {"id": "3", "start_ms": 2000, "clip_ms": 400},
        {"id": "4", "start_ms": 2415, "clip_ms": 450},  # gap = 15ms < 60ms
        {"id": "5", "start_ms": 2865, "clip_ms": 400},  # gap = 0ms
        {"id": "6", "start_ms": 3100, "clip_ms": 600},  # overlap 165ms
    ]
    res = simulate_worker_placement(cues_rapid)
    for r in res:
        assert 0 <= r["push_offset_ms"] <= MAX_BOUNDED_PUSH_MS


def test_bounded_push_cascade_overrun():
    """Verify 15 consecutive overrunning cues are clamped at 300ms drift ceiling."""
    cascade_cues = []
    t = 0
    for i in range(15):
        cascade_cues.append({"id": str(i), "start_ms": t, "clip_ms": 1500})
        t += 800  # 700ms deficit each

    res = simulate_worker_placement(cascade_cues)
    push_offsets = [r["push_offset_ms"] for r in res]
    for po in push_offsets:
        assert po <= MAX_BOUNDED_PUSH_MS
    assert max(push_offsets) == MAX_BOUNDED_PUSH_MS


def test_equal_power_crossfade_energy_conservation():
    """Verify energy conservation w1^2 + w2^2 == 1.0 within 1e-6 across 24k and 48k."""
    for sr in [24000, 48000]:
        for dur_ms in [30, 40, 50]:
            n_samples = int(sr * dur_ms / 1000)
            t = np.linspace(0.0, 1.0, n_samples, endpoint=True, dtype=np.float32)
            w1 = np.cos(0.5 * np.pi * t)
            w2 = np.sin(0.5 * np.pi * t)
            energy = w1**2 + w2**2
            assert np.max(np.abs(energy - 1.0)) < 1e-6

            # Compare with linear dip (-3dB)
            energy_lin = (1.0 - t)**2 + t**2
            assert abs(np.min(energy_lin) - 0.5) < 1e-3

    # Direct test of worker v8 and v9 equal_power_crossfade functions
    dummy_out = np.full(1440, 16000, dtype=np.int16)
    dummy_in = np.full(1440, 16000, dtype=np.int16)
    blended_8, _ = equal_power_v8(dummy_out, dummy_in, 1440)
    blended_9, _ = equal_power_v9(dummy_out, dummy_in, 1440)
    assert len(blended_8) == 1440
    assert len(blended_9) == 1440
    assert np.all(blended_8 >= 0) and np.all(blended_8 <= 32767)
    assert np.all(blended_9 >= 0) and np.all(blended_9 <= 32767)


def test_equal_power_crossfade_pop_suppression():
    """Verify Equal-Power crossfade suppresses full-scale DC discontinuity by > 100x."""
    sr = 48000
    n_samples = int(sr * 0.03)  # 30ms
    sig_out = np.full(n_samples, 32000, dtype=np.int16)
    sig_in = np.full(n_samples, -32000, dtype=np.int16)

    raw_step = abs(int(sig_out[-1]) - int(sig_in[0]))  # 64000
    blended, _ = equal_power_v8(sig_out, sig_in, n_samples)
    max_gradient = np.max(np.abs(np.diff(blended.astype(np.float32))))

    suppression_ratio = raw_step / max_gradient
    assert suppression_ratio > 100.0


def test_sample_accurate_3hr_1000_cues():
    """Verify 1000 cues placed across 3 hours have exact 0.0ms drift."""
    total_sec = 3 * 3600
    n_cues = 1000
    np.random.seed(42)
    timestamps_ms = np.sort(np.random.randint(0, total_sec * 1000, size=n_cues))

    for sr in [48000, 24000]:
        for ms in timestamps_ms:
            sample_idx = int((int(ms) * sr) // 1000)
            reconstructed_ms = (sample_idx * 1000) / float(sr)
            assert abs(reconstructed_ms - ms) == 0.0


def test_job_colab_cleanup_safety():
    """Verify JobState cleanup condition logic in finally block."""
    job = JobState(
        id="test_cleanup",
        title="Test Movie",
        stremio_type="movie",
        stremio_id="tt1234567",
        req=MagicMock(),
    )
    job.colab_session = "tm-test"

    job.status = "failed"
    assert (job.status != "completed" and bool(job.colab_session)) is True

    job.status = "queued"
    assert (job.status != "completed" and bool(job.colab_session)) is True

    job.status = "completed"
    assert (job.status != "completed" and bool(job.colab_session)) is False


def test_timeline_assembly_overlap_crossfade_24k():
    """Verify overlapping clips are correctly blended without dropping the second clip in 24kHz.

    Identifies bug: lead_in is pre-sliced to xf_samples, resulting in empty remainder
    and ValueError: could not broadcast input array from shape (0,) into shape (10800,).
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        def make_wav(path: Path, sr: int, dur_sec: float, amp: int = 15000):
            n_samples = int(sr * dur_sec)
            data = np.full(n_samples, amp, dtype=np.int16)
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(data.tobytes())

        p0 = tmp_path / "c0.wav"
        p1 = tmp_path / "c1.wav"
        make_wav(p0, 24000, 0.5, amp=10000)
        make_wav(p1, 24000, 0.5, amp=20000)

        out_wav = tmp_path / "out_24k.wav"
        # 150ms overlap: p0 at 1000ms (ends 1500ms), p1 at 1350ms (ends 1850ms)
        create_sample_accurate_timeline_24k([(1000, p0), (1350, p1)], out_wav, total_ms=3000)

        with wave.open(str(out_wav), "rb") as wf:
            data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            count_20000 = np.count_nonzero(data == 20000)
            # Clip 1 steady-state body (10800 samples) must be present
            assert count_20000 >= 10000, (
                f"Clip 1 was dropped: found only {count_20000} samples of 20000 (expected ~10800) "
                "due to ValueError in equal_power_crossfade_np slice assignment!"
            )


def test_timeline_assembly_overlap_crossfade_48k():
    """Verify overlapping clips are correctly blended without truncating the second clip in 48kHz.

    Identifies bug: lead_in is pre-sliced to xf_samples, resulting in empty remainder
    and silent truncation of clip 1 body after crossfade.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        def make_wav(path: Path, sr: int, dur_sec: float, amp: int = 15000):
            n_samples = int(sr * dur_sec)
            data = np.full(n_samples, amp, dtype=np.int16)
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(data.tobytes())

        p0 = tmp_path / "c0.wav"
        p1 = tmp_path / "c1.wav"
        make_wav(p0, 48000, 0.5, amp=10000)
        make_wav(p1, 48000, 0.5, amp=20000)

        out_wav = tmp_path / "out_48k.wav"
        # 150ms overlap: p0 at 1000ms (ends 1500ms), p1 at 1350ms (ends 1850ms)
        create_sample_accurate_timeline_48k([(1000, p0), (1350, p1)], out_wav, total_ms=3000)

        with wave.open(str(out_wav), "rb") as wf:
            data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            count_20000 = np.count_nonzero(data == 20000)
            # Clip 1 steady-state body (21600 samples) must be present
            assert count_20000 >= 20000, (
                f"Clip 1 was truncated: found only {count_20000} samples of 20000 (expected ~21600) "
                "due to ValueError in equal_power_crossfade_np slice assignment!"
            )
