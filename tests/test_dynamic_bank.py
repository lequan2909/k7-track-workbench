"""Tests for Dynamic Reference Bank (Slice 1)."""

from pathlib import Path

import numpy as np
import pytest

from thuyet_minh.director.dynamic_bank import (
    DynamicReferenceBank,
    validate_and_trim_audio,
)


def test_validate_and_trim_audio_valid_range():
    sr = 24000
    # 6.0 seconds audio (within 5.0 - 7.0s)
    samples = np.zeros(int(6.0 * sr), dtype=np.float32)
    trimmed, out_sr = validate_and_trim_audio(samples, sr, min_sec=5.0, max_sec=7.0)
    assert out_sr == sr
    dur = len(trimmed) / out_sr
    assert 5.0 <= dur <= 7.0


def test_validate_and_trim_audio_too_long():
    sr = 24000
    # 10.0 seconds audio -> must be trimmed to max_sec (7.0s)
    samples = np.zeros(int(10.0 * sr), dtype=np.float32)
    trimmed, out_sr = validate_and_trim_audio(samples, sr, min_sec=5.0, max_sec=7.0)
    dur = len(trimmed) / out_sr
    assert pytest.approx(dur, abs=0.01) == 7.0


def test_validate_and_trim_audio_too_short():
    sr = 24000
    # 2.0 seconds audio -> repeats or pads to reach min_sec (5.0s)
    samples = np.ones(int(2.0 * sr), dtype=np.float32)
    trimmed, out_sr = validate_and_trim_audio(samples, sr, min_sec=5.0, max_sec=7.0)
    dur = len(trimmed) / out_sr
    assert dur >= 5.0


def test_dynamic_reference_bank_lookup(tmp_path: Path):
    bank_dir = tmp_path / "dynamic_bank"
    spk_dir = bank_dir / "fenrir"
    spk_dir.mkdir(parents=True)
    
    (spk_dir / "normal.wav").write_bytes(b"RIFF dummy normal wav")
    (spk_dir / "angry.wav").write_bytes(b"RIFF dummy angry wav")
    
    bank = DynamicReferenceBank(bank_dir)
    
    # Exact emotion match
    clip = bank.get_clip("fenrir", "angry")
    assert clip.name == "angry.wav"
    assert clip.is_file()
    
    # Fallback to normal if emotion missing
    clip_fallback = bank.get_clip("fenrir", "happy")
    assert clip_fallback.name == "normal.wav"
    assert clip_fallback.is_file()
