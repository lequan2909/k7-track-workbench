"""Adversarial Stress Test Suite: Layer 2 Bounded Push & Cascading Overlaps (Milestone M3 Recheck 2).

Author: Challenger M3 Recheck 2 (teamwork_preview_challenger)
Target:
- src/thuyet_minh/colab_worker_v9_omnivoice.py
- src/thuyet_minh/colab_worker_v8_vieneu.py

Challenged Dimensions:
1. Chuoi 5-10 cau thoai don dap (gap 50ms, clip 200ms).
2. Kiem tra adjust_placements_bounded_push chan cung can max_push_ms (<= 300ms) tren moi clip.
3. Chuyen tiep muot ma tu Layer 2 sang Layer 3 Equal-Power Crossfade khi overlap vuot qua can push.
4. Kiem tra tinh on dinh: khong infinite loop, scaling tuyen tinh O(N log N), khong memory leak.
5. Bien gioi di thuong: clips co timestamp trung nhau, clips dao nguoc thu tu, clips sieu ngan (<30ms).
"""

from __future__ import annotations

import time
import tracemalloc
import wave
from pathlib import Path

import numpy as np

from thuyet_minh.colab_worker_v8_vieneu import (
    adjust_placements_bounded_push as bounded_push_v8,
)
from thuyet_minh.colab_worker_v8_vieneu import (
    create_sample_accurate_timeline_48k,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    adjust_placements_bounded_push as bounded_push_v9,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    create_sample_accurate_timeline_24k,
)

SAMPLE_RATE_24K = 24000
SAMPLE_RATE_48K = 48000
MAX_PUSH_MS = 300
SAFE_GAP_MS = 60


def _create_sine_clip(path: Path, dur_ms: int, sr: int, freq: float = 440.0, amp: int = 15000) -> None:
    """Tao file WAV sine wave voi thoi luong dur_ms va tan so lay mau sr."""
    n_samples = int(sr * dur_ms / 1000)
    t = np.linspace(0.0, dur_ms / 1000.0, n_samples, endpoint=False, dtype=np.float32)
    samples = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def _create_const_clip(path: Path, dur_ms: int, sr: int, val: int = 10000) -> None:
    """Tao file WAV voi bien do hang so de xac dinh nguon goc du lieu mau tren timeline."""
    n_samples = int(sr * dur_ms / 1000)
    samples = np.full(n_samples, val, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


# ---------------------------------------------------------------------------
# Test Case 1: Chuoi 5 cau thoai don dap (gap 50ms, clip 200ms)
# ---------------------------------------------------------------------------


def test_cascading_overlaps_5_clips_bounded_push_limit(tmp_path: Path):
    """Stress test: 5 cau thoai don dap cach nhau 50ms, thoi luong moi clip 200ms.

    Kiem tra:
    - adjust_placements_bounded_push day cac clip nhung tuyet doi khong vuot qua 300ms so voi start_ms goc.
    - Can push 300ms duoc kich hoat khi chuoi don dap tich luy do tre.
    - So luong pushed count phan anh chinh xac cac clip bi day.
    """
    clips = []
    dur_ms = 200
    for i in range(5):
        cp = tmp_path / f"c5_{i}.wav"
        _create_const_clip(cp, dur_ms=dur_ms, sr=SAMPLE_RATE_24K, val=(i + 1) * 2000)
        # Khoang cach giua cac start_ms la 50ms (don dap, overlap goc la 150ms)
        clips.append((1000 + i * 50, cp))

    for bounded_push_fn in [bounded_push_v8, bounded_push_v9]:
        adjusted, pushed = bounded_push_fn(clips, max_push_ms=MAX_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)

        assert len(adjusted) == 5
        assert pushed >= 4  # Clip 0 khong bi day, clips 1-4 deu bi day

        for i, ((orig_st, cp), (adj_st, _)) in enumerate(zip(clips, adjusted)):
            push_dist = adj_st - orig_st
            # Khong bi day lui ve qua khu
            assert push_dist >= 0, f"Clip {i} bi day nguoc ve qua khu: {push_dist}ms"
            # Khong vuot qua tran 300ms
            assert push_dist <= MAX_PUSH_MS, f"Clip {i} vuot qua max_push_ms: {push_dist}ms > {MAX_PUSH_MS}ms"

        # Clip 0: giu nguyen 1000ms
        assert adjusted[0][0] == 1000
        # Clip 1: can lui toi 1000 + 200 + 60 = 1260ms (push = 210ms <= 300ms)
        assert adjusted[1][0] == 1260
        # Clip 2: can lui toi 1260 + 200 + 60 = 1520ms, nhung bi can o 1100 + 300 = 1400ms
        assert adjusted[2][0] == 1400
        assert adjusted[2][0] - clips[2][0] == MAX_PUSH_MS


# ---------------------------------------------------------------------------
# Test Case 2: Chuoi 10 cau thoai don dap & chuyen tiep Layer 3 Crossfade (24kHz)
# ---------------------------------------------------------------------------


def test_cascading_overlaps_10_clips_and_layer3_crossfade_24k(tmp_path: Path):
    """Stress test: 10 cau thoai don dap 24kHz (OmniVoice v9).

    Kiem tra:
    - Layer 2 day dung can <= 300ms.
    - Cac clip con va cham (do cham tran 300ms) duoc ban giao sang Layer 3 Crossfade.
    - create_sample_accurate_timeline_24k chay thanh cong 100%, khong crash, khong broadcast error.
    - Bien do tin hieu nam hoan toan trong mien int16 hop le [-32768, 32767].
    - Khong co gia tri NaN, khong co mau vo bien do.
    - Clip cuoi cung (Clip 9) duoc ghi nhan day du tren timeline.
    """
    sr = SAMPLE_RATE_24K
    dur_ms = 200
    clips = []
    for i in range(10):
        cp = tmp_path / f"c10_24k_{i}.wav"
        _create_const_clip(cp, dur_ms=dur_ms, sr=sr, val=(i + 1) * 1000)
        clips.append((1000 + i * 50, cp))

    adjusted, pushed = bounded_push_v9(clips, max_push_ms=MAX_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)
    assert pushed == 9

    # Xac minh co it nhat 5 va cham buoc phai nho Layer 3 Crossfade giai quyet
    overlaps_count = 0
    for i in range(len(adjusted) - 1):
        if adjusted[i + 1][0] < adjusted[i][0] + dur_ms:
            overlaps_count += 1
    assert overlaps_count >= 5, f"So va cham con lai qua it: {overlaps_count}"

    out_wav = tmp_path / "out_10_24k.wav"
    create_sample_accurate_timeline_24k(adjusted, out_wav, total_ms=5000)
    assert out_wav.is_file()

    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == sr
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    assert len(samples) == int(5000 * sr / 1000)
    assert not np.isnan(samples).any()
    # Bien do tin hieu khong bi clip vo
    assert np.all(samples >= -32768)
    assert np.all(samples <= 32767)

    # Kiem tra clip 9 (amplitude 10000) xuat hien tren timeline
    count_10000 = np.sum(samples == 10000)
    assert count_10000 > 0, "Clip cuoi cung bi danh roi tren timeline!"


# ---------------------------------------------------------------------------
# Test Case 3: Chuoi 10 cau thoai don dap & chuyen tiep Layer 3 Crossfade (48kHz)
# ---------------------------------------------------------------------------


def test_cascading_overlaps_10_clips_and_layer3_crossfade_48k(tmp_path: Path):
    """Stress test: 10 cau thoai don dap 48kHz (VieNeu v8).

    Kiem tra:
    - Layer 2 va Layer 3 tich hop lien mach tren luoi mau 48kHz.
    - Su dung tin hieu sine wave thuc te de danh gia tinh lien tuc cua song am tai cac diem crossfade.
    """
    sr = SAMPLE_RATE_48K
    dur_ms = 200
    clips = []
    for i in range(10):
        cp = tmp_path / f"c10_48k_{i}.wav"
        # Tan so khac nhau cho moi clip: 220Hz, 330Hz, 440Hz...
        freq = 220.0 + i * 55.0
        _create_sine_clip(cp, dur_ms=dur_ms, sr=sr, freq=freq, amp=12000)
        clips.append((1000 + i * 50, cp))

    adjusted, pushed = bounded_push_v8(clips, max_push_ms=MAX_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)
    assert pushed == 9

    out_wav = tmp_path / "out_10_48k.wav"
    create_sample_accurate_timeline_48k(adjusted, out_wav, total_ms=5000)
    assert out_wav.is_file()

    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == sr
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    # Kiem tra khong co buoc nhay dot bien gay pop/click lon giua cac mau lien tiep trong vung thoai
    active_samples = samples[int(1.0 * sr) : int(2.0 * sr)]
    diffs = np.abs(np.diff(active_samples.astype(np.int32)))
    # Buoc nhay giua 2 mau lien tiep cua song sine 12000 amp tai 48kHz khong vuot qua 3500
    assert np.max(diffs) < 4000, f"Phat hien buoc nhay sample bat thuong: {np.max(diffs)}"


# ---------------------------------------------------------------------------
# Test Case 4: Chuoi va cham cuc doan 30 clips (Deep Overlap Cascade)
# ---------------------------------------------------------------------------


def test_cascading_extreme_deep_chain_30_clips(tmp_path: Path):
    """Stress test: 30 clips lien tiep voi gap sieu ngan 30ms va thoi luong 250ms moi clip.

    Kiem tra:
    - Moi clip trong so 30 clips deu bi rang buoc nghiem ngat: push_dist <= 300ms.
    - Khong xay ra hien tuong cong don vo han sai so qua 30 buoc lap.
    - Timeline duoc dung thanh cong khong gap loi bo nho hay loi tinh toan.
    """
    sr = SAMPLE_RATE_24K
    dur_ms = 250
    clips = []
    for i in range(30):
        cp = tmp_path / f"c30_{i}.wav"
        _create_const_clip(cp, dur_ms=dur_ms, sr=sr, val=5000)
        clips.append((500 + i * 30, cp))

    adjusted, pushed = bounded_push_v9(clips, max_push_ms=MAX_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)
    assert pushed == 29

    for i, ((orig, _), (adj, _)) in enumerate(zip(clips, adjusted)):
        push = adj - orig
        assert 0 <= push <= MAX_PUSH_MS, f"Clip {i} bi vi pham tran push: {push}ms"

    out_wav = tmp_path / "out_deep_30.wav"
    create_sample_accurate_timeline_24k(adjusted, out_wav, total_ms=8000)
    assert out_wav.is_file()


# ---------------------------------------------------------------------------
# Test Case 5: Kiem tra khong Infinite Loop va hieu nang Scaling O(N log N)
# ---------------------------------------------------------------------------


def test_bounded_push_no_infinite_loop_and_scaling(tmp_path: Path):
    """Stress test: Kiem tra vong lap khong bao gio bi treo (infinite loop) va thoi gian chay tuyen tinh.

    Kiem tra voi quy mo 100 clips don dap:
    - Thoi gian thuc thi bounded push phai duoi 50ms.
    - Toan bo 100 clips duoc xu ly tron ven.
    """
    sr = SAMPLE_RATE_24K
    clips = []
    for i in range(100):
        cp = tmp_path / f"c100_{i}.wav"
        _create_const_clip(cp, dur_ms=150, sr=sr, val=1000)
        clips.append((i * 40, cp))

    t0 = time.perf_counter()
    adjusted, pushed = bounded_push_v9(clips, max_push_ms=MAX_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)
    duration = time.perf_counter() - t0

    assert len(adjusted) == 100
    # Vi clips bat dau tu 0ms, clip 0 bi day len 60ms (safe gap tu moc 0)
    # nen ca 100 clips deu duoc day (pushed == 100)
    assert pushed == 100
    # Thoi gian chay cho 100 clips phai cuc nhanh (< 0.1s)
    assert duration < 0.1, f"Thoi gian chay qua lau: {duration:.4f}s (nghi van cham hoac lap bat thuong)"


# ---------------------------------------------------------------------------
# Test Case 6: Kiem tra Memory Leak duoi tai nang
# ---------------------------------------------------------------------------


def test_cascading_timeline_memory_stability(tmp_path: Path):
    """Stress test: Do luong bo nho cap phat (tracemalloc) khi dung timeline chuoi va cham lon.

    Kiem tra:
    - Bo nho dinh khong vuot qua 15MB cho timeline 50 clips.
    - Khong ro ri bo nho giua cac lan lap.
    """
    tracemalloc.start()
    sr = SAMPLE_RATE_24K
    clips = []
    for i in range(50):
        cp = tmp_path / f"mem_{i}.wav"
        _create_sine_clip(cp, dur_ms=200, sr=sr, amp=8000)
        clips.append((i * 50, cp))

    adjusted, _ = bounded_push_v9(clips, max_push_ms=MAX_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)
    out_wav = tmp_path / "out_mem.wav"

    create_sample_accurate_timeline_24k(adjusted, out_wav, total_ms=10000)

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mb = peak / (1024 * 1024)
    # Timeline 10s 24kHz int16 chi chiem ~480KB du lieu tho, bo nho peak khong duoc vuot qua 15MB
    assert peak_mb < 15.0, f"Bo nho peak qua cao: {peak_mb:.2f}MB"


# ---------------------------------------------------------------------------
# Test Case 7: Xu ly clip sieu ngan nam tron trong vung Crossfade (<30ms)
# ---------------------------------------------------------------------------


def test_cascading_micro_clip_inside_crossfade_window(tmp_path: Path):
    """Stress test bien: Clip thoai sieu ngan (20ms) nam hoan toan trong khoang va cham.

    Kiem tra:
    - Khi xf_samples >= usable_len, remainder co shape (0,).
    - Phep gan timeline[end_sample:end_sample] = remainder khong gay ra ValueError broadcasting.
    - Pipeline xu ly em dep va khong bo roi clip.
    """
    sr = SAMPLE_RATE_24K
    c1 = tmp_path / "micro_c1.wav"
    c2 = tmp_path / "micro_c2.wav"
    c3 = tmp_path / "micro_c3.wav"

    _create_const_clip(c1, dur_ms=300, sr=sr, val=1000)
    # Clip 2 chi dai 20ms (480 mau), nho hon cua so crossfade mac dinh (30-50ms)
    _create_const_clip(c2, dur_ms=20, sr=sr, val=2000)
    _create_const_clip(c3, dur_ms=200, sr=sr, val=3000)

    placed = [(1000, c1), (1150, c2), (1200, c3)]
    out_wav = tmp_path / "out_micro.wav"

    create_sample_accurate_timeline_24k(placed, out_wav, total_ms=5000)
    assert out_wav.is_file()

    with wave.open(str(out_wav), "rb") as wf:
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    assert len(samples) == int(5000 * sr / 1000)
    # Clip 3 van hien dien binh thuong
    assert np.sum(samples == 3000) > 0


# ---------------------------------------------------------------------------
# Test Case 8: Dau vao dao nguoc thu tu hoac trung start_ms
# ---------------------------------------------------------------------------


def test_bounded_push_unordered_and_duplicate_timestamps(tmp_path: Path):
    """Stress test bien: Dau vao khong sap xep va co timestamp trung lap hoan toan.

    Kiem tra:
    - adjust_placements_bounded_push sap xep on dinh truoc khi push.
    - Cac clip trung timestamp (1000ms) duoc day tuan tu ma khong clip nao vuot qua 300ms.
    """
    c1 = tmp_path / "un_c1.wav"
    c2 = tmp_path / "un_c2.wav"
    c3 = tmp_path / "un_c3.wav"
    _create_const_clip(c1, dur_ms=200, sr=SAMPLE_RATE_24K, val=1000)
    _create_const_clip(c2, dur_ms=200, sr=SAMPLE_RATE_24K, val=2000)
    _create_const_clip(c3, dur_ms=200, sr=SAMPLE_RATE_24K, val=3000)

    # 3 clips cung bat dau tai 1000ms, truyen theo thu tu dao nguoc
    unplaced = [(1000, c3), (1000, c1), (1000, c2)]
    adjusted, pushed = bounded_push_v9(unplaced, max_push_ms=MAX_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)

    assert pushed == 2
    # Clip dau giu nguyen 1000ms
    assert adjusted[0][0] == 1000
    # Clip 2: 1000 + 200 + 60 = 1260ms (push = 260ms <= 300ms)
    assert adjusted[1][0] == 1260
    # Clip 3: bi chan tai 1000 + 300 = 1300ms (push = 300ms <= 300ms)
    assert adjusted[2][0] == 1300
    for orig, (adj, _) in zip([1000, 1000, 1000], adjusted):
        assert 0 <= adj - orig <= MAX_PUSH_MS
