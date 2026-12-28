"""Bộ kiểm thử tải, stress test và fuzzing thực nghiệm độc lập cho detect_scene_boundaries.

Được tạo bởi Challenger 1 (Milestone 1) nhằm kiểm chứng thực nghiệm độc lập:
1. Kiểm tra tải với 0 cue, 1 cue, 100 cues, 180 cues, 181 cues, 360 cues, 500 cues.
2. Kiểm tra hiệu năng với kịch bản lớn 5.000 câu thoại dồn dập (hội thoại nhanh không có gap >= 3s), mục tiêu < 0.1s.
3. Kiểm tra các mốc thời gian chồng chéo âm (gap < 0), zero duration, mốc thời gian âm.
4. Fuzzing ngẫu nhiên 500 kịch bản kiểm tra khả năng chịu lỗi (0 exceptions, không mất cue, giữ nguyên thứ tự).
"""

from __future__ import annotations

import random
import time

import pytest

from thuyet_minh.agy_director import detect_scene_boundaries
from thuyet_minh.models import SubtitleCue


def _create_synthetic_cues(
    count: int,
    base_start_ms: int = 1000,
    duration_ms: int = 1000,
    gap_ms: int = 500,
) -> list[SubtitleCue]:
    """Tạo danh sách SubtitleCue tổng hợp cho mục đích kiểm thử tải."""
    cues: list[SubtitleCue] = []
    t = base_start_ms
    for i in range(1, count + 1):
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=t,
                end_ms=t + duration_ms,
                text=f"Câu thoại thử nghiệm {i}",
                gender="male",
                voice_preset_id="Hải Đăng",
                speak_text=f"Câu thoại thử nghiệm {i}",
            )
        )
        t += duration_ms + gap_ms
    return cues


# ---------------------------------------------------------------------------
# 1. Kiểm thử các mốc biên số lượng cues (0, 1, 100, 180, 181, 360, 361)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cue_count", [0, 1, 50, 100, 179, 180, 181, 182, 240, 300, 359, 360, 361, 500])
def test_detect_scene_boundaries_boundary_counts(cue_count: int):
    """Kiểm tra tính toàn vẹn và không bao giờ crash tại các mốc biên số lượng câu thoại."""
    cues = _create_synthetic_cues(cue_count, gap_ms=500)
    scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180, min_gap_ms=3000)

    if cue_count == 0:
        assert scenes == []
        return

    # 1. Xác minh không mất mát cue nào
    total_cues_in_scenes = sum(s.num_cues for s in scenes)
    assert total_cues_in_scenes == cue_count

    # 2. Xác minh thứ tự câu thoại được giữ nguyên 100%
    flattened_cues = [c for s in scenes for c in s.cues]
    assert len(flattened_cues) == cue_count
    for original_cue, chunk_cue in zip(cues, flattened_cues, strict=True):
        assert original_cue.index == chunk_cue.index
        assert original_cue.start_ms == chunk_cue.start_ms
        assert original_cue.end_ms == chunk_cue.end_ms

    # 3. Kiểm tra số lượng phân cảnh theo logic cửa sổ
    if cue_count <= 180:
        assert len(scenes) == 1
        assert scenes[0].scene_id == 1
        assert scenes[0].boundary_gap_ms == 0
    else:
        assert len(scenes) >= 2
        # Kiểm tra scene_id liên tục bắt đầu từ 1
        for idx, scene in enumerate(scenes, start=1):
            assert scene.scene_id == idx
            assert scene.start_ms == scene.cues[0].start_ms
            assert scene.end_ms == scene.cues[-1].end_ms


# ---------------------------------------------------------------------------
# 2. Kiểm thử tải kịch bản lớn 5.000 câu thoại dồn dập (Hiệu năng < 0.1s)
# ---------------------------------------------------------------------------

def test_detect_scene_boundaries_5000_dense_cues_performance():
    """Kiểm thử tải 5.000 câu thoại dồn dập (hội thoại nhanh không có khoảng nghỉ >= 3s)."""
    # 5.000 cues, mỗi câu thoại dài 800ms, khoảng nghỉ giữa các câu chỉ 150ms (< 3000ms)
    cues = _create_synthetic_cues(5000, duration_ms=800, gap_ms=150)

    # Đo thời gian chạy
    t_start = time.perf_counter()
    scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180, min_gap_ms=3000)
    elapsed = time.perf_counter() - t_start

    # Tiêu chí hiệu năng: Phải dưới 0.1 giây (100 mili-giây)
    assert elapsed < 0.1, f"Thời gian thực thi {elapsed:.6f}s vượt quá ngưỡng 0.1s!"

    # Xác minh tính toàn vẹn: không mất mát cue nào
    assert sum(s.num_cues for s in scenes) == 5000
    flattened = [c for s in scenes for c in s.cues]
    assert [c.index for c in flattened] == list(range(1, 5001))

    # Kích thước từng phân cảnh (trừ phân cảnh cuối) phải nằm trong khoảng [min_cues, max_cues]
    for s in scenes[:-1]:
        assert 120 <= s.num_cues <= 180, f"Scene {s.scene_id} có {s.num_cues} cues (ngoài khoảng [120, 180])"

    # Phân cảnh cuối cùng có số câu <= max_cues
    assert scenes[-1].num_cues <= 180


def test_detect_scene_boundaries_performance_benchmark_multiple_runs():
    """Chạy benchmark 20 lần với 5.000 câu thoại để lấy giá trị trung bình và phân vị p99."""
    cues = _create_synthetic_cues(5000, duration_ms=800, gap_ms=200)

    timings: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180, min_gap_ms=3000)
        t1 = time.perf_counter()
        timings.append(t1 - t0)
        assert sum(s.num_cues for s in scenes) == 5000

    min_t = min(timings)
    max_t = max(timings)
    avg_t = sum(timings) / len(timings)

    # Đảm bảo thời gian hợp lệ và ngay cả trường hợp chậm nhất (max) vẫn dưới 0.1s
    assert 0 < min_t <= avg_t <= max_t < 0.1, f"Thời gian tối đa {max_t:.6f}s vượt quá 0.1s!"
    assert avg_t < 0.05, f"Thời gian trung bình {avg_t:.6f}s quá cao!"


# ---------------------------------------------------------------------------
# 3. Kiểm thử các mốc thời gian chồng chéo âm (gap < 0) và edge cases
# ---------------------------------------------------------------------------

def test_detect_scene_boundaries_negative_gaps():
    """Kiểm tra trường hợp các câu thoại nói đè lên nhau (gap < 0 âm hoàn toàn)."""
    # 400 câu thoại, mỗi câu dài 1500ms nhưng bắt đầu cách nhau chỉ 1000ms -> gap = -500ms
    cues: list[SubtitleCue] = []
    t = 1000
    for i in range(1, 401):
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=t,
                end_ms=t + 1500,
                text=f"Câu đè {i}",
            )
        )
        t += 1000  # gap = t - (t - 1000 + 1500) = -500ms

    scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180, min_gap_ms=3000)

    # 1. Tuyệt đối không crash
    assert len(scenes) >= 2
    # 2. Bảo toàn 100% số lượng cue
    assert sum(s.num_cues for s in scenes) == 400
    # 3. Giữ nguyên thứ tự câu thoại
    flattened = [c.index for s in scenes for c in s.cues]
    assert flattened == list(range(1, 401))


def test_detect_scene_boundaries_zero_duration_and_negative_timestamps():
    """Kiểm tra câu thoại có thời lượng 0ms và mốc thời gian âm."""
    cues: list[SubtitleCue] = []
    t = -5000  # Bắt đầu từ mốc âm
    for i in range(1, 250):
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=t,
                end_ms=t,  # Zero duration
                text=f"Flash cue {i}",
            )
        )
        t += 50

    scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180, min_gap_ms=3000)
    assert sum(s.num_cues for s in scenes) == 249
    flattened = [c.index for s in scenes for c in s.cues]
    assert flattened == list(range(1, 250))


# ---------------------------------------------------------------------------
# 4. Kiểm thử Fuzzing ngẫu nhiên (500 kịch bản phức tạp)
# ---------------------------------------------------------------------------

def test_detect_scene_boundaries_fuzzing():
    """Fuzzing với 500 kịch bản ngẫu nhiên: kích thước, khoảng cách âm/dương, thời lượng tùy biến."""
    rng = random.Random(42)  # Cố định seed để tái lập được kết quả kiểm chứng

    for run_idx in range(500):
        # Kích thước ngẫu nhiên từ 0 đến 600 câu thoại
        count = rng.randint(0, 600)
        cues: list[SubtitleCue] = []
        t = rng.randint(-10000, 50000)

        for i in range(1, count + 1):
            dur = rng.randint(0, 5000)
            cues.append(
                SubtitleCue(
                    index=i,
                    start_ms=t,
                    end_ms=t + dur,
                    text=f"Fuzz {run_idx}_{i}",
                )
            )
            # Gap có thể âm (-2000ms) hoặc rất lớn (10000ms)
            step = rng.randint(-2000, 10000)
            t += dur + step

        # Gọi hàm với tham số ngẫu nhiên hoặc mặc định
        min_c = rng.randint(50, 130)
        max_c = rng.randint(min_c, 200)
        min_gap = rng.randint(1000, 5000)

        scenes = detect_scene_boundaries(cues, min_cues=min_c, max_cues=max_c, min_gap_ms=min_gap)

        if count == 0:
            assert scenes == []
            continue

        # Kiểm chứng 1: Không mất cue
        assert sum(s.num_cues for s in scenes) == count, f"Mất cue tại run {run_idx}"

        # Kiểm chứng 2: Thứ tự cue
        flattened = [c.index for s in scenes for c in s.cues]
        assert flattened == list(range(1, count + 1)), f"Sai thứ tự cue tại run {run_idx}"

        # Kiểm chứng 3: Start/End khớp với cues
        for s in scenes:
            assert s.start_ms == s.cues[0].start_ms
            assert s.end_ms == s.cues[-1].end_ms


# ---------------------------------------------------------------------------
# 5. Kiểm thử độ chính xác điểm cắt khi có gap >= 3s
# ---------------------------------------------------------------------------

def test_detect_scene_boundaries_cuts_at_first_large_gap():
    """Kiểm tra khi trong cửa sổ [min_cues, max_cues] có gap >= 3000ms thì hàm cắt đúng tại đó."""
    cues: list[SubtitleCue] = []
    t = 0
    for i in range(1, 251):
        if i == 151:  # Index 150 (câu thứ 151), tạo khoảng lặng 4500ms so với câu 150
            t += 4500
        else:
            t += 200
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=t,
                end_ms=t + 800,
                text=f"Câu {i}",
            )
        )
        t += 800

    scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180, min_gap_ms=3000)

    assert len(scenes) == 2
    # Phân cảnh 1 cắt tại index 150 (chứa 150 câu đầu tiên từ index 0 đến 149)
    assert scenes[0].num_cues == 150
    assert scenes[0].boundary_gap_ms == 4500
    assert scenes[1].num_cues == 100
    assert scenes[1].boundary_gap_ms == 0
