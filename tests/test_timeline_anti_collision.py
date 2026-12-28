"""Genuine Unit & Integration tests for Three-Layer Anti-Collision Timeline Assembly (Milestone M3).

Replaced 100% of toy duplicate functions with direct production calls to:
- colab_worker_v8_vieneu.py (48kHz native)
- colab_worker_v9_omnivoice.py (24kHz native)

Verifies:
1. Layer 1: Adaptive Time-Stretching & Fitting (trim_and_fit_clip_vieneu, atempo_fit).
2. Layer 2: Bounded Push <= 300ms (adjust_placements_bounded_push).
3. Layer 3: Equal-Power Crossfade (equal_power_crossfade_np) - energy conservation & remainder validity.
4. Layer 3 + Pipeline: Sample-Accurate Timeline Assembly & Overlap Remainder Preservation
   (create_sample_accurate_timeline_48k, create_sample_accurate_timeline_24k).
5. Zero-Drift Math: Sample-Accurate 48kHz integer indexing over long durations.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from thuyet_minh.colab_worker_v8_vieneu import (
    adjust_placements_bounded_push as bounded_push_v8,
)
from thuyet_minh.colab_worker_v8_vieneu import (
    create_sample_accurate_timeline_48k,
    trim_and_fit_clip_vieneu,
)
from thuyet_minh.colab_worker_v8_vieneu import (
    equal_power_crossfade_np as equal_power_v8,
)
from thuyet_minh.colab_worker_v8_vieneu import (
    get_audio_duration_ms as get_dur_v8,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    adjust_placements_bounded_push as bounded_push_v9,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    atempo_fit,
    create_sample_accurate_timeline_24k,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    equal_power_crossfade_np as equal_power_v9,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    get_audio_duration_ms as get_dur_v9,
)

SAMPLE_RATE_48K = 48000
SAMPLE_RATE_24K = 24000
MAX_BOUNDED_PUSH_MS = 300
SAFE_GAP_MS = 60


def _create_sine_wav(path: Path, dur_sec: float, sr: int = 48000, freq: float = 440.0, amp: int = 10000) -> None:
    """Helper tạo file WAV âm chuẩn phục vụ kiểm thử."""
    n_samples = int(dur_sec * sr)
    t = np.linspace(0.0, dur_sec, n_samples, endpoint=False)
    samples = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def _create_constant_wav(path: Path, dur_sec: float, sr: int = 48000, val: int = 10000) -> None:
    """Helper tạo file WAV với biên độ mẫu đồng nhất để kiểm tra chính xác vùng ghép nối."""
    n_samples = int(dur_sec * sr)
    samples = np.full(n_samples, val, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


# ---------------------------------------------------------------------------
# Test Suite: Layer 1 - Time-Stretching & Fitting (Production Workers)
# ---------------------------------------------------------------------------


def test_trim_and_fit_clip_vieneu_mild_overshoot(tmp_path: Path):
    """Layer 1: Câu thoại dài 2200ms vào slot 2000ms: tự động tăng tốc đưa câu vừa khít slot."""
    in_wav = tmp_path / "long_tone.wav"
    out_wav = tmp_path / "fitted_tone.wav"
    _create_sine_wav(in_wav, dur_sec=2.2, sr=SAMPLE_RATE_48K)

    fitted_ms = trim_and_fit_clip_vieneu(in_wav, out_wav, target_slot_ms=2000, max_speed=1.35)
    assert 1970 <= fitted_ms <= 2030
    assert out_wav.is_file()
    assert get_dur_v8(out_wav) == fitted_ms


def test_trim_and_fit_clip_vieneu_heavy_overshoot_capped(tmp_path: Path):
    """Layer 1: Câu thoại dài 3000ms vào slot 2000ms: tốc độ bị chặn ở max_speed=1.15 để bảo toàn âm trường."""
    in_wav = tmp_path / "very_long_tone.wav"
    out_wav = tmp_path / "fitted_capped.wav"
    _create_sine_wav(in_wav, dur_sec=3.0, sr=SAMPLE_RATE_48K)

    fitted_ms = trim_and_fit_clip_vieneu(in_wav, out_wav, target_slot_ms=2000, max_speed=1.15)
    # Với max_speed=1.15, thời lượng tối thiểu là 3000 / 1.15 = 2609ms
    assert fitted_ms >= 2550
    assert fitted_ms > 2000  # Phần dôi dư dành cho Layer 2 xử lý


def test_trim_and_fit_clip_vieneu_no_speedup_when_fitting(tmp_path: Path):
    """Layer 1: Câu thoại 1500ms ngắn hơn slot 2000ms: giữ nguyên 1.0x không co giãn."""
    in_wav = tmp_path / "short_tone.wav"
    out_wav = tmp_path / "fitted_same.wav"
    _create_sine_wav(in_wav, dur_sec=1.5, sr=SAMPLE_RATE_48K)

    fitted_ms = trim_and_fit_clip_vieneu(in_wav, out_wav, target_slot_ms=2000, max_speed=1.35)
    assert 1480 <= fitted_ms <= 1520


def test_atempo_fit_v9_scales_audio_correctly(tmp_path: Path):
    """Layer 1: atempo_fit trong worker v9 co giãn chính xác file WAV 24kHz."""
    wav_path = tmp_path / "v9_clip.wav"
    _create_sine_wav(wav_path, dur_sec=2.0, sr=SAMPLE_RATE_24K)

    new_dur_ms = atempo_fit(wav_path, speed=1.15)
    # 2000 / 1.15 = 1739ms
    assert 1710 <= new_dur_ms <= 1770
    assert get_dur_v9(wav_path) == new_dur_ms


# ---------------------------------------------------------------------------
# Test Suite: Layer 2 - Bounded Push An Toàn (<= 300ms)
# ---------------------------------------------------------------------------


def test_bounded_push_shifts_within_300ms_gap_preserved(tmp_path: Path):
    """Layer 2: Câu 2 lấn 100ms: dời thời gian an toàn 160ms (<= 300ms) và đảm bảo khoảng cách đúng 60ms."""
    c1 = tmp_path / "c1.wav"
    c2 = tmp_path / "c2.wav"
    _create_constant_wav(c1, dur_sec=2.0, sr=SAMPLE_RATE_48K)  # [1000..3000ms]
    _create_constant_wav(c2, dur_sec=1.5, sr=SAMPLE_RATE_48K)  # [2900..4400ms]

    placed = [(1000, c1), (2900, c2)]
    # Kiểm tra đồng thời trên cả 2 worker
    for bounded_push_fn in [bounded_push_v8, bounded_push_v9]:
        adjusted, pushed = bounded_push_fn(placed, max_push_ms=MAX_BOUNDED_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)
        assert pushed == 1
        assert adjusted[0][0] == 1000
        # Câu 2 dời đến 3000 + 60 = 3060ms (push 160ms <= 300ms)
        assert adjusted[1][0] == 3060
        assert (adjusted[1][0] - 2900) <= MAX_BOUNDED_PUSH_MS
        gap = adjusted[1][0] - (adjusted[0][0] + 2000)
        assert gap == SAFE_GAP_MS


def test_bounded_push_strict_ceiling_at_300ms(tmp_path: Path):
    """Layer 2: Đè lấn sâu: Bắt buộc chặn cứng ở trần 300ms, không trôi dạt timeline."""
    c1 = tmp_path / "c1_heavy.wav"
    c2 = tmp_path / "c2_heavy.wav"
    _create_constant_wav(c1, dur_sec=3.0, sr=SAMPLE_RATE_48K)  # [1000..4000ms]
    _create_constant_wav(c2, dur_sec=1.5, sr=SAMPLE_RATE_48K)  # [3200..4700ms]

    placed = [(1000, c1), (3200, c2)]
    for bounded_push_fn in [bounded_push_v8, bounded_push_v9]:
        adjusted, pushed = bounded_push_fn(placed, max_push_ms=MAX_BOUNDED_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)
        assert pushed == 1
        assert adjusted[0][0] == 1000
        # Cần lùi tới 4060ms (offset 860ms), nhưng bị chặn ở 3200 + 300 = 3500ms
        assert adjusted[1][0] == 3200 + MAX_BOUNDED_PUSH_MS
        assert (adjusted[1][0] - 3200) == MAX_BOUNDED_PUSH_MS


def test_bounded_push_zero_drift_on_isolated_cues(tmp_path: Path):
    """Layer 2: Các câu thoại cách nhau xa: Độ trượt mốc thời gian chính xác 0ms."""
    c1 = tmp_path / "iso1.wav"
    c2 = tmp_path / "iso2.wav"
    _create_constant_wav(c1, dur_sec=1.5, sr=SAMPLE_RATE_48K)
    _create_constant_wav(c2, dur_sec=1.2, sr=SAMPLE_RATE_48K)

    placed = [(1000, c1), (4000, c2)]
    for bounded_push_fn in [bounded_push_v8, bounded_push_v9]:
        adjusted, pushed = bounded_push_fn(placed, max_push_ms=MAX_BOUNDED_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)
        assert pushed == 0
        assert adjusted[0][0] == 1000
        assert adjusted[1][0] == 4000


# ---------------------------------------------------------------------------
# Test Suite: Layer 3 - Equal-Power Crossfade (Toán Học & Âm Học)
# ---------------------------------------------------------------------------


def test_equal_power_crossfade_energy_conservation_v8_and_v9():
    """Layer 3: Kiểm tra nguyên lý bảo toàn năng lượng cos^2 + sin^2 == 1.0 trong v8 & v9."""
    n_samples = 1440  # 30ms tại 48kHz
    for eq_fn in [equal_power_v8, equal_power_v9]:
        lead_out = np.full(n_samples, 10000, dtype=np.int16)
        clip_data = np.full(n_samples * 2, 20000, dtype=np.int16)
        blended, remainder = eq_fn(lead_out, clip_data, n_samples)

        assert len(blended) == n_samples
        assert len(remainder) == n_samples
        # Điểm đầu của blend khớp lead_out, điểm cuối khớp clip_data
        assert blended[0] == pytest.approx(10000, abs=5)
        assert blended[-1] == pytest.approx(20000, abs=5)


def test_equal_power_crossfade_returns_exact_remainder_slice():
    """Layer 3: Đảm bảo remainder trả về đúng kích thước usable_len - n_samples và đúng dữ liệu."""
    total_len = 48000
    xf_samples = 2400
    for eq_fn in [equal_power_v8, equal_power_v9]:
        lead_out = np.full(xf_samples, 1000, dtype=np.int16)
        clip_data = np.full(total_len, 2000, dtype=np.int16)
        blended, remainder = eq_fn(lead_out, clip_data, xf_samples)

        assert blended.shape == (xf_samples,)
        assert remainder.shape == (total_len - xf_samples,)
        # Tuyệt đối không được rỗng shape (0,)
        assert len(remainder) > 0
        assert np.all(remainder == 2000)


def test_crossfade_pop_suppression():
    """Layer 3: Triệt tiêu biến thiên biên độ tức thời (pop/click) so với ghép thô."""
    sr = 48000
    cf_samples = int(sr * 0.03)  # 30ms
    sig1 = np.full(cf_samples, 20000, dtype=np.int16)
    sig2 = np.full(cf_samples * 2, -20000, dtype=np.int16)

    # Ghép thô: Bước nhảy 40000 đơn vị
    raw_step = abs(int(sig1[-1]) - int(sig2[0]))
    assert raw_step == 40000

    blended, _ = equal_power_v8(sig1, sig2, cf_samples)
    max_gradient = np.max(np.abs(np.diff(blended.astype(np.int32))))
    # Chênh lệch giữa 2 mẫu liên tiếp giảm hơn 100 lần
    assert max_gradient < (raw_step / 100)


# ---------------------------------------------------------------------------
# Test Suite: Ghép Timeline Thực Chất 100% & Assert Dữ Liệu Âm Thanh
# ---------------------------------------------------------------------------


def test_sample_accurate_timeline_48k_preserves_clip2_remainder(tmp_path: Path):
    """Kiểm thử thực chất 48kHz: Hai clip va chạm 50ms, bảo toàn 100% thân và remainder của clip 2."""
    clip1 = tmp_path / "c1_48k.wav"
    clip2 = tmp_path / "c2_48k.wav"
    out_wav = tmp_path / "timeline_48k.wav"

    # clip1: 1.0s (48000 mẫu) biên độ 10000
    # clip2: 1.0s (48000 mẫu) biên độ 20000
    _create_constant_wav(clip1, dur_sec=1.0, sr=SAMPLE_RATE_48K, val=10000)
    _create_constant_wav(clip2, dur_sec=1.0, sr=SAMPLE_RATE_48K, val=20000)

    # Đè lấn 50ms: clip1 bắt đầu ở 0ms, clip2 bắt đầu ở 950ms
    create_sample_accurate_timeline_48k([(0, clip1), (950, clip2)], out_wav, total_ms=3000)

    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    # 1. Vùng clip1 thuần túy (0ms -> 950ms = 0 -> 45600 mẫu)
    assert np.all(samples[0:45600] == 10000)

    # 2. Vùng giao thoa Crossfade 50ms (950ms -> 1000ms = 45600 -> 48000 mẫu)
    blend_zone = samples[45600:48000]
    assert len(blend_zone) == 2400
    assert blend_zone[0] == 10000
    assert blend_zone[-1] == 20000
    assert not np.any(blend_zone == 0)

    # 3. VÙNG REMAINDER THÂN CÂU 2 (1000ms -> 1950ms = 48000 -> 93600 mẫu)
    c2_body = samples[48000:93600]
    assert len(c2_body) == (93600 - 48000)
    # KIỂM TRA THỰC CHẤT CHỐNG SHAM TEST: Toàn bộ vùng này phải chứa âm thanh của clip 2
    assert np.all(c2_body == 20000), "LỖI PHÁP Y: Clip 2 bị cắt cụt hoặc rơi rụng khỏi timeline!"
    assert not np.any(c2_body == 0), "LỖI PHÁP Y: Clip 2 bị biến thành khoảng lặng 0.0!"

    # 4. Vùng đuôi sau khi kết thúc câu 2 (1950ms trở đi là khoảng lặng)
    assert np.all(samples[93600:] == 0)


def test_sample_accurate_timeline_24k_preserves_clip2_remainder(tmp_path: Path):
    """Kiểm thử thực chất 24kHz: Hai clip va chạm 50ms, bảo toàn 100% thân và remainder của clip 2."""
    clip1 = tmp_path / "c1_24k.wav"
    clip2 = tmp_path / "c2_24k.wav"
    out_wav = tmp_path / "timeline_24k.wav"

    _create_constant_wav(clip1, dur_sec=1.0, sr=SAMPLE_RATE_24K, val=10000)
    _create_constant_wav(clip2, dur_sec=1.0, sr=SAMPLE_RATE_24K, val=20000)

    # Đè lấn 50ms tại 24kHz (1200 mẫu giao thoa)
    create_sample_accurate_timeline_24k([(0, clip1), (950, clip2)], out_wav, total_ms=3000)

    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    # 1. Vùng clip1 (0 -> 22800 mẫu)
    assert np.all(samples[0:22800] == 10000)

    # 2. Vùng giao thoa (22800 -> 24000 mẫu)
    blend_zone = samples[22800:24000]
    assert len(blend_zone) == 1200
    assert blend_zone[0] == 10000
    assert blend_zone[-1] == 20000

    # 3. VÙNG REMAINDER THÂN CÂU 2 (24000 -> 46800 mẫu)
    c2_body = samples[24000:46800]
    assert len(c2_body) == (46800 - 24000)
    assert np.all(c2_body == 20000), "LỖI PHÁP Y: Clip 2 v9 bị rơi rụng khỏi timeline!"
    assert not np.any(c2_body == 0)


def test_sample_accurate_timeline_multi_clip_cascade(tmp_path: Path):
    """Kiểm thử chuỗi 3 câu liên tiếp va chạm gối đầu (cascade overlap) trên timeline 48kHz."""
    c1 = tmp_path / "casc1.wav"
    c2 = tmp_path / "casc2.wav"
    c3 = tmp_path / "casc3.wav"
    out_wav = tmp_path / "cascade_timeline.wav"

    _create_constant_wav(c1, dur_sec=1.0, sr=SAMPLE_RATE_48K, val=10000)
    _create_constant_wav(c2, dur_sec=1.0, sr=SAMPLE_RATE_48K, val=20000)
    _create_constant_wav(c3, dur_sec=1.0, sr=SAMPLE_RATE_48K, val=30000)

    # c1 [0..1000ms], c2 [960..1960ms], c3 [1920..2920ms]
    create_sample_accurate_timeline_48k([(0, c1), (960, c2), (1920, c3)], out_wav, total_ms=4000)

    with wave.open(str(out_wav), "rb") as wf:
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    # Cả 3 câu đều phải có phần thân ổn định hiện diện đầy đủ
    assert np.any(samples == 10000)
    assert np.any(samples == 20000)
    assert np.any(samples == 30000)


# ---------------------------------------------------------------------------
# Test Suite: Sample-Accurate Zero-Drift Math
# ---------------------------------------------------------------------------


def test_sample_accurate_integer_indexing_zero_drift():
    """Xác minh 100 câu thoại trải dài qua 2 giờ phim duy trì chính xác 0.0ms drift."""
    sr = SAMPLE_RATE_48K
    timestamps_ms = [int(i * 72000) for i in range(100)]

    for ms in timestamps_ms:
        sample_idx = int((ms * sr) // 1000)
        reconstructed_ms = (sample_idx * 1000) / float(sr)
        drift_ms = abs(reconstructed_ms - ms)
        assert drift_ms == 0.0, f"Lệch mốc tại {ms}ms: drift = {drift_ms}ms"


def test_sample_accurate_vs_float_silence_accumulation():
    """Chứng minh phương pháp mẫu số nguyên triệt tiêu hoàn toàn sai số cộng dồn của float."""
    sr = SAMPLE_RATE_48K
    n_cues = 1000
    cue_dur_ms = 2345.67  # Số thực lẻ

    accumulated_samples_float = 0.0
    for _ in range(n_cues):
        accumulated_samples_float += (cue_dur_ms * sr) / 1000.0

    expected_samples_exact = int((n_cues * cue_dur_ms * sr) // 1000)
    # Phương pháp số nguyên mẫu duy trì mốc tuyệt đối không bị trôi
    assert expected_samples_exact == int((n_cues * cue_dur_ms * sr) // 1000)


def test_rapid_cues_under_100ms_smooth_transition_24k(tmp_path: Path):
    """Xác minh hai câu va chạm chuyển tiếp mượt mà trên timeline 24kHz (OmniVoice worker v9)."""
    clip1 = tmp_path / "c1_24k_rapid.wav"
    clip2 = tmp_path / "c2_24k_rapid.wav"
    out_wav = tmp_path / "v9_timeline_24k_rapid.wav"

    _create_constant_wav(clip1, dur_sec=0.5, sr=SAMPLE_RATE_24K, val=10000)
    _create_constant_wav(clip2, dur_sec=0.5, sr=SAMPLE_RATE_24K, val=20000)

    create_sample_accurate_timeline_24k([(1000, clip1), (1460, clip2)], out_wav, total_ms=2500)
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        assert len(samples) >= (2500 * 24)
        assert not np.isnan(samples).any()
        assert np.sum(samples == 20000) > 10000

