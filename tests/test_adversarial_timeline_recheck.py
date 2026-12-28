"""Empirical Adversarial Verification Suite for Timeline Audio Assembly (Milestone M3 Recheck).

Author: Challenger M3 Recheck 1 (teamwork_preview_challenger)
Target:
- src/thuyet_minh/colab_worker_v8_vieneu.py (create_sample_accurate_timeline_48k)
- src/thuyet_minh/colab_worker_v9_omnivoice.py (create_sample_accurate_timeline_24k)

Stress Scenarios:
1. Exact Overlap Collision Stress: 10ms, 30ms, 50ms overlaps at 48kHz and 24kHz.
2. Sub-Window Clip Stress: clips shorter than 50ms crossfade window (45ms, 30ms, 20ms, 10ms, 5ms, 2ms, 1ms).
3. Both Clips Short Stress: short clip 1 (< 50ms) and short clip 2 (< 50ms).
4. Pop / Click Acoustic Suppression: opposing full-scale polarity (+32000 to -32000), verifying > 100x gradient suppression.
5. Amplitude Preservation: verifying clips are never zeroed out or dropped.
6. Sample-Accurate Zero-Drift Math & Physical Placement: verifying 0.0ms drift across 1000 cues over 3+ hours.
7. Multi-Clip Cascade Overrun: 5 consecutive overlapping clips without amplitude collapse.
8. Robustness & Boundary Edge Cases: 0 total_ms, 1-sample clips, simultaneous start times, unsorted inputs.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from thuyet_minh.colab_worker_v8_vieneu import (
    create_sample_accurate_timeline_48k,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    create_sample_accurate_timeline_24k,
)


def _write_pcm16_wav(path: Path, sr: int, dur_ms: float, amp: int = 15000) -> int:
    """Helper ghi file WAV PCM 16-bit mono đồng nhất biên độ."""
    n_samples = round(dur_ms * sr / 1000.0)
    samples = np.full(n_samples, amp, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return n_samples


def _read_pcm16_wav(path: Path) -> np.ndarray:
    """Helper đọc file WAV thành mảng numpy int16."""
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)


# ---------------------------------------------------------------------------
# 1. Exact Overlap Collision Stress: 10ms, 30ms, 50ms at 48kHz and 24kHz
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr,fn", [
    (48000, create_sample_accurate_timeline_48k),
    (24000, create_sample_accurate_timeline_24k),
])
@pytest.mark.parametrize("overlap_ms", [10, 30, 50])
def test_timeline_collision_overlap_exact_durations(tmp_path: Path, sr: int, fn, overlap_ms: int):
    """Kiểm tra va chạm chồng lấn chính xác 10ms, 30ms, 50ms.

    Yêu cầu:
    - Không có NaN, inf.
    - Phần thân remainder của clip 2 không bị triệt tiêu thành 0.
    - Biên độ hòa trộn Equal-Power nằm trong giới hạn an toàn int16.
    """
    c1 = tmp_path / f"c1_{sr}_{overlap_ms}.wav"
    c2 = tmp_path / f"c2_{sr}_{overlap_ms}.wav"
    out_wav = tmp_path / f"out_{sr}_{overlap_ms}.wav"

    _write_pcm16_wav(c1, sr=sr, dur_ms=500, amp=12000)
    _write_pcm16_wav(c2, sr=sr, dur_ms=500, amp=20000)

    # c1 đặt tại 1000ms (kết thúc ở 1500ms), c2 bắt đầu tại 1500 - overlap_ms
    c2_start_ms = 1500 - overlap_ms
    fn([(1000, c1), (c2_start_ms, c2)], out_wav, total_ms=3000)

    audio = _read_pcm16_wav(out_wav)

    # 1. Kiểm tra không có NaN, inf
    assert not np.isnan(audio).any(), f"Xuất hiện NaN tại sr={sr}, overlap={overlap_ms}ms"
    assert not np.isinf(audio).any(), f"Xuất hiện Inf tại sr={sr}, overlap={overlap_ms}ms"

    # 2. Kiểm tra phần thân clip 2 được giữ nguyên (không bị 0 hóa hay drop)
    c2_samples_total = int(500 * sr / 1000)
    xf_samples = int(overlap_ms * sr / 1000)
    expected_remainder_samples = c2_samples_total - xf_samples
    actual_c2_body_samples = np.sum(audio == 20000)

    # Chấp nhận sai số +/- 1 mẫu ở biên chuyển tiếp
    assert actual_c2_body_samples >= expected_remainder_samples, (
        f"Clip 2 bị rơi rụng hoặc triệt tiêu biên độ tại sr={sr}, overlap={overlap_ms}ms: "
        f"thực tế {actual_c2_body_samples} mẫu != dự kiến {expected_remainder_samples}"
    )

    # 3. Kiểm tra biên độ vùng crossfade: sqrt(12000^2 + 20000^2) ~ 23323
    expected_peak = int(np.sqrt(12000**2 + 20000**2))
    assert abs(audio.max() - expected_peak) <= 5, (
        f"Biên độ đỉnh hòa trộn sai lệch: {audio.max()} vs {expected_peak}"
    )


# ---------------------------------------------------------------------------
# 2. Sub-Window Clip Stress: clips shorter than 50ms crossfade window
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr,fn", [
    (48000, create_sample_accurate_timeline_48k),
    (24000, create_sample_accurate_timeline_24k),
])
@pytest.mark.parametrize("short_dur_ms", [45, 30, 20, 10, 5, 2, 1])
@pytest.mark.parametrize("overlap_ms", [10, 25, 50])
def test_timeline_clip_shorter_than_crossfade_window(
    tmp_path: Path, sr: int, fn, short_dur_ms: int, overlap_ms: int
):
    """Kiểm tra clip thứ 2 ngắn hơn cửa sổ crossfade 50ms (45ms, 30ms, 20ms, 10ms, 5ms, 2ms, 1ms).

    Yêu cầu:
    - Không ném ngoại lệ ValueError (shape mismatch).
    - Không sinh NaN/inf.
    - Không bị triệt tiêu biên độ thành 0 vô cớ.
    """
    c1 = tmp_path / f"c1_{sr}_{short_dur_ms}_{overlap_ms}.wav"
    c2 = tmp_path / f"c2_{sr}_{short_dur_ms}_{overlap_ms}.wav"
    out_wav = tmp_path / f"out_{sr}_{short_dur_ms}_{overlap_ms}.wav"

    _write_pcm16_wav(c1, sr=sr, dur_ms=400, amp=10000)
    _write_pcm16_wav(c2, sr=sr, dur_ms=short_dur_ms, amp=20000)

    c2_start_ms = 1400 - overlap_ms
    fn([(1000, c1), (c2_start_ms, c2)], out_wav, total_ms=2500)

    audio = _read_pcm16_wav(out_wav)

    assert not np.isnan(audio).any()
    assert not np.isinf(audio).any()

    # Mẫu phi 0 phải tồn tại (âm thanh không bị xóa trắng)
    non_zero_count = np.count_nonzero(audio)
    assert non_zero_count > 0, (
        f"Âm thanh bị triệt tiêu toàn bộ thành 0 tại sr={sr}, dur={short_dur_ms}ms, overlap={overlap_ms}ms"
    )

    # Biên độ đỉnh phải đạt mức công suất hòa trộn
    assert audio.max() > 10000, f"Biên độ không đạt mức tối thiểu: max={audio.max()}"


# ---------------------------------------------------------------------------
# 3. Short Clip 1 & Both Clips Short (< 50ms)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr,fn", [
    (48000, create_sample_accurate_timeline_48k),
    (24000, create_sample_accurate_timeline_24k),
])
@pytest.mark.parametrize("c1_dur_ms,c2_dur_ms,overlap_ms", [
    (40, 40, 10),
    (30, 20, 10),
    (20, 40, 10),
    (20, 20, 5),
    (10, 10, 5),
])
def test_timeline_both_clips_shorter_than_window(
    tmp_path: Path, sr: int, fn, c1_dur_ms: int, c2_dur_ms: int, overlap_ms: int
):
    """Kiểm tra khi cả hai clip đều siêu ngắn (< 50ms) và chồng lấn nhau."""
    c1 = tmp_path / f"c1_{sr}_{c1_dur_ms}_{c2_dur_ms}.wav"
    c2 = tmp_path / f"c2_{sr}_{c1_dur_ms}_{c2_dur_ms}.wav"
    out_wav = tmp_path / f"out_both_short_{sr}_{c1_dur_ms}_{c2_dur_ms}.wav"

    _write_pcm16_wav(c1, sr=sr, dur_ms=c1_dur_ms, amp=12000)
    _write_pcm16_wav(c2, sr=sr, dur_ms=c2_dur_ms, amp=18000)

    c2_start_ms = 1000 + c1_dur_ms - overlap_ms
    fn([(1000, c1), (c2_start_ms, c2)], out_wav, total_ms=2000)

    audio = _read_pcm16_wav(out_wav)
    assert not np.isnan(audio).any()
    assert not np.isinf(audio).any()
    assert np.count_nonzero(audio) > 0


# ---------------------------------------------------------------------------
# 4. Pop / Click Suppression: Full-Scale Opposing Polarity (+32000 to -32000)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr,fn", [
    (48000, create_sample_accurate_timeline_48k),
    (24000, create_sample_accurate_timeline_24k),
])
@pytest.mark.parametrize("overlap_ms", [10, 30, 50])
def test_pop_click_suppression_opposing_polarity(tmp_path: Path, sr: int, fn, overlap_ms: int):
    """Kiểm tra khả năng triệt tiêu đứt đoạn pop/click khi gặp bước nhảy cực đại (+32000 -> -32000).

    Tiêu chuẩn:
    - Bước nhảy thô không crossfade: 64,000 đơn vị / mẫu.
    - Tỷ lệ triệt tiêu độ dốc (suppression ratio) phải vượt > 100x.
    """
    c1 = tmp_path / f"c1_pol_{sr}_{overlap_ms}.wav"
    c2 = tmp_path / f"c2_pol_{sr}_{overlap_ms}.wav"
    out_wav = tmp_path / f"out_pol_{sr}_{overlap_ms}.wav"

    _write_pcm16_wav(c1, sr=sr, dur_ms=300, amp=32000)
    _write_pcm16_wav(c2, sr=sr, dur_ms=300, amp=-32000)

    c2_start_ms = 1000 + 300 - overlap_ms
    fn([(1000, c1), (c2_start_ms, c2)], out_wav, total_ms=2000)

    audio = _read_pcm16_wav(out_wav)

    # Đo đạo hàm bậc một (độ dốc) trong vùng chuyển tiếp
    st_idx = int(c2_start_ms * sr / 1000)
    ov_samples = int(overlap_ms * sr / 1000)
    transition_window = audio[st_idx - 5 : st_idx + ov_samples + 5].astype(np.float32)
    max_gradient = float(np.max(np.abs(np.diff(transition_window))))

    raw_step = 64000.0
    suppression_ratio = raw_step / max_gradient if max_gradient > 0 else 999999.0

    assert suppression_ratio > 100.0, (
        f"Triệt tiêu pop/click không đạt chuẩn tại sr={sr}, overlap={overlap_ms}ms: "
        f"ratio={suppression_ratio:.1f}x (yêu cầu > 100x, max_diff={max_gradient})"
    )


# ---------------------------------------------------------------------------
# 5. Multi-Clip Cascade Overrun (5 consecutive overlapping clips)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr,fn", [
    (48000, create_sample_accurate_timeline_48k),
    (24000, create_sample_accurate_timeline_24k),
])
def test_multi_clip_cascade_overrun_no_amplitude_collapse(tmp_path: Path, sr: int, fn):
    """Kiểm tra chuỗi 5 clip liên tiếp va chạm chồng lấn 30ms mỗi đoạn.

    Yêu cầu: Không có clip nào bị nuốt chửng, rơi rụng hoặc triệt tiêu biên độ.
    """
    amps = [6000, 11000, 16000, 21000, 26000]
    placed = []
    curr_start = 1000

    for i, amp in enumerate(amps):
        cp = tmp_path / f"casc_{sr}_{i}.wav"
        _write_pcm16_wav(cp, sr=sr, dur_ms=400, amp=amp)
        placed.append((curr_start, cp))
        curr_start += 400 - 30  # Chồng lấn 30ms

    out_wav = tmp_path / f"out_cascade_{sr}.wav"
    fn(placed, out_wav, total_ms=5000)

    audio = _read_pcm16_wav(out_wav)
    assert not np.isnan(audio).any()
    assert not np.isinf(audio).any()

    # Kiểm tra từng clip đều giữ được thân biên độ đặc trưng
    for i, amp in enumerate(amps):
        steady_count = np.sum(audio == amp)
        assert steady_count > 5000, (
            f"Clip {i} (amp={amp}) bị triệt tiêu trong chuỗi cascade: chỉ còn {steady_count} mẫu!"
        )


# ---------------------------------------------------------------------------
# 6. Sample-Accurate 48kHz and 24kHz Zero-Drift & Physical Placement
# ---------------------------------------------------------------------------


def test_sample_accurate_integer_arithmetic_zero_drift():
    """Kiểm chứng toán học số nguyên: không làm tròn số thực, 0.0ms drift qua 1000 mốc thời gian."""
    np.random.seed(42)
    timestamps = np.sort(np.random.randint(0, 10_000_000, size=1000))  # Đến gần 3 giờ phim

    for sr in [48000, 24000]:
        max_drift_ms = 0.0
        for ms in timestamps:
            sample_idx = int((int(ms) * sr) // 1000)
            reconstructed_ms = (sample_idx * 1000) / float(sr)
            drift = abs(reconstructed_ms - ms)
            max_drift_ms = max(max_drift_ms, drift)
        assert max_drift_ms == 0.0, f"Phát hiện trôi mốc thời gian tại sr={sr}: {max_drift_ms}ms"


@pytest.mark.parametrize("sr,fn", [
    (48000, create_sample_accurate_timeline_48k),
    (24000, create_sample_accurate_timeline_24k),
])
def test_sample_accurate_physical_exact_sample_index(tmp_path: Path, sr: int, fn):
    """Kiểm chứng thực nghiệm vật lý: Mẫu âm thanh đầu tiên của clip nằm đúng chỉ số mẫu int."""
    test_cues = [(1234, 11111), (3456, 17777), (7890, 25555)]
    placed = []

    for ms, val in test_cues:
        cp = tmp_path / f"precise_{sr}_{ms}.wav"
        _write_pcm16_wav(cp, sr=sr, dur_ms=100, amp=val)
        placed.append((ms, cp))

    out_wav = tmp_path / f"out_precise_{sr}.wav"
    fn(placed, out_wav, total_ms=10000)

    audio = _read_pcm16_wav(out_wav)

    for ms, val in test_cues:
        expected_sample_idx = int((ms * sr) // 1000)
        actual_val = audio[expected_sample_idx]
        assert actual_val == val, (
            f"Lệch mẫu vật lý tại sr={sr}, ms={ms}: "
            f"mẫu tại index {expected_sample_idx} là {actual_val}, mong muốn {val}"
        )
        # Mẫu liền trước phải là khoảng lặng 0 (zero lead-in)
        assert audio[expected_sample_idx - 1] == 0, (
            f"Mẫu trước clip không phải silence tại index {expected_sample_idx - 1}"
        )


# ---------------------------------------------------------------------------
# 7. Extreme Robustness & Boundary Conditions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr,fn", [
    (48000, create_sample_accurate_timeline_48k),
    (24000, create_sample_accurate_timeline_24k),
])
def test_robustness_empty_and_zero_duration(tmp_path: Path, sr: int, fn):
    """Kiểm tra các tình huống biên cực đoan: danh sách rỗng, total_ms = 0."""
    out_empty = tmp_path / f"out_empty_{sr}.wav"
    fn([], out_empty, total_ms=0)
    assert out_empty.is_file()
    audio = _read_pcm16_wav(out_empty)
    assert len(audio) == int(2000 * sr / 1000)  # Mặc định thêm đệm 2000ms
    assert (audio == 0).all()


@pytest.mark.parametrize("sr,fn", [
    (48000, create_sample_accurate_timeline_48k),
    (24000, create_sample_accurate_timeline_24k),
])
def test_robustness_unsorted_and_simultaneous_cues(tmp_path: Path, sr: int, fn):
    """Kiểm tra danh sách cue đầu vào chưa được sort và 2 cue bắt đầu cùng lúc."""
    c1 = tmp_path / f"c1_simul_{sr}.wav"
    c2 = tmp_path / f"c2_simul_{sr}.wav"
    _write_pcm16_wav(c1, sr=sr, dur_ms=200, amp=10000)
    _write_pcm16_wav(c2, sr=sr, dur_ms=200, amp=20000)

    out_wav = tmp_path / f"out_simul_{sr}.wav"
    # C2 đưa vào trước C1 nhưng có cùng start_ms = 1000
    fn([(1000, c2), (1000, c1)], out_wav, total_ms=2000)

    audio = _read_pcm16_wav(out_wav)
    assert not np.isnan(audio).any()
    assert np.count_nonzero(audio) > 0
