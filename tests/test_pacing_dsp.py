"""Kiểm thử 3 tầng cải tiến ngắt nghỉ (text, gom cue/slot, Audio DSP đồng nhất Colab & PC Worker)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from thuyet_minh.colab_worker_v8_vieneu import (
    compress_internal_silence_48k_np as colab_compress_silence,
)
from thuyet_minh.colab_worker_v8_vieneu import (
    normalize_for_vieneu as colab_normalize_for_vieneu,
)
from thuyet_minh.colab_worker_v8_vieneu import (
    trim_studio_48k_np as colab_trim_48k,
)
from thuyet_minh.models import SubtitleCue
from thuyet_minh.srt_utils import (
    compute_cue_slots,
    merge_rapid_dialogue_cues,
    normalize_for_vieneu,
    split_dialogue_turns,
)


def _load_pc_worker_module():
    path = Path(__file__).resolve().parents[1] / "pc_worker" / "worker_vieneu.py"
    spec = importlib.util.spec_from_file_location("pc_worker_vieneu_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_normalize_for_vieneu_punctuation_and_safe_breath() -> None:
    # Giữ nguyên từ ghép Spider-Man, đổi gạch ngắt nhịp có khoảng trắng và dấu … ;
    raw = "Spider-Man nói… tôi đi ngay; nhưng - anh chờ một chút --"
    norm = normalize_for_vieneu(raw)
    assert "Spider-Man" in norm
    assert "..." in norm
    assert ";" not in norm
    assert norm.endswith("...")
    assert norm == colab_normalize_for_vieneu(raw)

    # Đoạn dài >= 16 từ không dấu: chèn 1 dấu phẩy trước 'nhưng' ở vùng 35%-70%
    long_line = (
        "Hôm nay chúng ta đã đi một quãng đường rất dài nhưng mọi người vẫn chưa thấy "
        "bóng dáng ngôi làng phía trước"
    )
    norm_long = normalize_for_vieneu(long_line)
    assert ", nhưng" in norm_long
    assert norm_long == colab_normalize_for_vieneu(long_line)

    # KHÔNG chèn dấu phẩy trước 'nếu' để tránh cắt đứt bổ ngữ tiếng Việt
    neu_line = (
        "Tôi thật sự không biết nếu anh ấy có kịp quay trở về nhà trước khi trời đổ "
        "cơn mưa lớn tối nay hay không"
    )
    assert ", nếu" not in normalize_for_vieneu(neu_line)

    # Lọc sạch các ký tự sea_g2p đọc thành chữ lạ (~ -> khoảng, * -> sao, # -> thăng, / -> trên, ^ -> mũ)
    assert normalize_for_vieneu("Đi thôi~ Ồ~~") == "Đi thôi Ồ"
    assert "khoảng" in normalize_for_vieneu("Còn ~50 người")
    assert normalize_for_vieneu("Chào *bạn* **thân**") == "Chào bạn thân"
    assert normalize_for_vieneu("#1 là #vôđịch") == "số một là vôđịch"
    assert normalize_for_vieneu("Anh muốn đi/về?") == "Anh muốn đi, về?"
    assert "^" not in normalize_for_vieneu("Vui quá ^_^")
    for s in ("Đi thôi~", "Còn ~50 người", "Chào *bạn*", "#1", "đi/về", "Vui ^_^"):
        assert normalize_for_vieneu(s) == colab_normalize_for_vieneu(s)


def test_merge_rapid_dialogue_cues_limits_and_comma_join() -> None:
    # 1. Thiếu dấu kết câu & gap >= 150ms -> nối bằng ", "
    cues_comma = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Chúng ta phải đi ngay", character="A"),
        SubtitleCue(index=2, start_ms=2180, end_ms=3200, text="trước khi trời tối", character="A"),
    ]
    merged = merge_rapid_dialogue_cues(cues_comma)
    assert len(merged) == 1
    assert merged[0].text == "Chúng ta phải đi ngay, trước khi trời tối"

    # 2. Đã kết thúc câu (.) và gap = 260ms (> 220ms) -> KHÔNG gom để giữ nhịp nghỉ thật
    cues_stop = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Đi thôi.", character="A"),
        SubtitleCue(index=2, start_ms=2260, end_ms=3200, text="Đừng nhìn lại.", character="A"),
    ]
    assert len(merge_rapid_dialogue_cues(cues_stop)) == 2

    # 3. Tổng số từ > 24 -> KHÔNG gom
    long_a = " ".join(["từ"] * 15)
    long_b = " ".join(["chữ"] * 12)
    cues_words = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2500, text=long_a, character="A"),
        SubtitleCue(index=2, start_ms=2600, end_ms=4000, text=long_b, character="A"),
    ]
    assert len(merge_rapid_dialogue_cues(cues_words)) == 2


def test_split_and_compute_cue_slots_dynamic_gap() -> None:
    turns = split_dialogue_turns(
        [SubtitleCue(index=1, start_ms=1000, end_ms=3000, text="- Anh đi đâu?\n- Tôi về nhà.")]
    )
    assert len(turns) == 2
    assert turns[1].start_ms - turns[0].end_ms == 70

    cues = [
        SubtitleCue(index=1, start_ms=0, end_ms=1000, text="Câu 1", character="A"),
        SubtitleCue(index=2, start_ms=1500, end_ms=2500, text="Câu 2", character="B"),
        SubtitleCue(index=3, start_ms=3000, end_ms=4000, text="Câu 3", character="B"),
    ]
    slotted = compute_cue_slots(cues)
    # A -> B (đổi nhân vật): 1500 - 0 - 120 = 1380
    assert slotted[0].slot_max_ms == 1380
    # B -> B (cùng nhân vật): 3000 - 1500 - 80 = 1420
    assert slotted[1].slot_max_ms == 1420


def test_windowed_rms_trim_ignores_single_sample_spike() -> None:
    sr = 48000
    pc_mod = _load_pc_worker_module()

    # 0.5s lặng + 1 sample spike nhiễu ở 0.05s + 0.4s tiếng nói + 0.5s lặng
    audio = np.zeros(int(sr * 1.4), dtype=np.float32)
    audio[int(sr * 0.05)] = 0.08  # spike 1 mẫu đơn lẻ
    t = np.linspace(0.0, 0.4, int(sr * 0.4), dtype=np.float32)
    audio[int(sr * 0.5) : int(sr * 0.9)] = 0.25 * np.sin(2 * np.pi * 220 * t)

    trimmed_colab = colab_trim_48k(audio, sr=sr)
    trimmed_pc = pc_mod.trim_studio_48k_np(audio, sr=sr)

    # Cả 2 worker phải bỏ qua spike 1 mẫu và cắt gọn về ~0.4s + 35ms + 95ms (~0.53s)
    assert 0.45 * sr <= trimmed_colab.size <= 0.62 * sr
    assert abs(trimmed_colab.size - trimmed_pc.size) <= int(0.01 * sr)


def test_internal_silence_compression_preserves_breath() -> None:
    sr = 48000
    pc_mod = _load_pc_worker_module()
    tone = 0.25 * np.sin(2 * np.pi * 220 * np.linspace(0.0, 0.25, int(sr * 0.25), dtype=np.float32))

    # 1. Khoảng lặng thật (-70dB) dài 450ms -> phải nén xuống còn ~180ms
    true_silence = np.zeros(int(sr * 0.45), dtype=np.float32)
    clip_silent = np.concatenate([tone, true_silence, tone])
    out_colab, did_c = colab_compress_silence(clip_silent, sr=sr)
    out_pc, did_p = pc_mod.compress_internal_silence_48k_np(clip_silent, sr=sr)
    assert did_c is True and did_p is True
    assert out_colab.size < clip_silent.size - int(0.18 * sr)
    assert out_pc.size < clip_silent.size - int(0.18 * sr)

    # 2. Tiếng lấy hơi (-43dB) dài 450ms -> KHÔNG được nén
    breath_amp = 10.0 ** (-43.0 / 20.0)
    rng = np.random.default_rng(42)
    breath = (breath_amp * rng.standard_normal(int(sr * 0.45))).astype(np.float32)
    clip_breath = np.concatenate([tone, breath, tone])
    _, did_breath_c = colab_compress_silence(clip_breath, sr=sr)
    _, did_breath_p = pc_mod.compress_internal_silence_48k_np(clip_breath, sr=sr)
    assert did_breath_c is False
    assert did_breath_p is False


def test_pc_worker_wsola_and_zero_double_talk() -> None:
    sr = 48000
    pc_mod = _load_pc_worker_module()

    # WSOLA 1.20x trên sóng 1.0s -> dài khoảng ~0.83s, không NaN/Inf
    t = np.linspace(0.0, 1.0, sr, dtype=np.float32)
    sig = 0.3 * np.sin(2 * np.pi * 180 * t)
    stretched = pc_mod.wsola_time_stretch_np(sig, speed=1.20, sr=sr)
    assert np.all(np.isfinite(stretched))
    assert 0.78 * sr <= stretched.size <= 0.88 * sr

    # Zero Double-Talk: câu 1 dài tới 1.5s, câu 2 chèn vào ở 1.0s dài 0.3s -> phần đuôi dư 1.3s..1.5s bị xóa sạch
    tl = np.zeros(int(sr * 2.0), dtype=np.float32)
    c1 = np.full(int(sr * 1.5), 0.5, dtype=np.float32)
    c2 = np.full(int(sr * 0.3), -0.4, dtype=np.float32)
    tl, prev_end, ov1 = pc_mod.place_clip_zero_double_talk(tl, c1, 0, 0, sr=sr)
    assert ov1 is False
    tl, prev_end, ov2 = pc_mod.place_clip_zero_double_talk(tl, c2, int(sr * 1.0), prev_end, sr=sr, crossfade_ms=45)
    assert ov2 is True
    # Phần đuôi dư của c1 sau khi c2 kết thúc (1.3s..1.5s) phải bằng 0.0 và prev_end trả về đúng 1.3s
    assert prev_end == int(sr * 1.3)
    assert float(np.max(np.abs(tl[int(sr * 1.3) : int(sr * 1.5)]))) == 0.0
    # Không vượt biên độ peak của 2 clip
    assert float(np.max(np.abs(tl))) <= 0.51


def test_reviewer_edge_cases_ellipsis_breath_short_split_multi_silence() -> None:
    sr = 48000
    pc_mod = _load_pc_worker_module()

    # 1. Dấu ba chấm '...' phải trả 55ms (không bị nhận nhầm là dấu chấm 95ms)
    assert pc_mod.compute_dynamic_breath_gap_ms("a", "a", "Chờ đã...") == 55
    assert pc_mod.compute_dynamic_breath_gap_ms("a", "a", "Chờ đã…") == 55
    assert pc_mod.compute_dynamic_breath_gap_ms("a", "a", "Đi thôi.") == 95
    assert pc_mod.compute_dynamic_breath_gap_ms("a", "b", "Chờ đã...") == 115

    # 2. split_dialogue_turns trên cue cực ngắn 200ms không bao giờ tạo end_ms < start_ms
    tiny = split_dialogue_turns(
        [SubtitleCue(index=1, start_ms=1000, end_ms=1200, text="- Ừ.\n- Đi!")]
    )
    assert len(tiny) == 2
    assert all(c.end_ms > c.start_ms for c in tiny)

    # 3. Nhiều đoạn lặng liên tiếp trong cùng 1 clip đều nén đúng, không mất thoại
    tone = 0.25 * np.sin(2 * np.pi * 220 * np.linspace(0.0, 0.2, int(sr * 0.2), dtype=np.float32))
    sil = np.zeros(int(sr * 0.45), dtype=np.float32)
    clip_multi = np.concatenate([tone, sil, tone, sil, tone])
    out_c, did_c = colab_compress_silence(clip_multi, sr=sr)
    out_p, did_p = pc_mod.compress_internal_silence_48k_np(clip_multi, sr=sr)
    assert did_c is True and did_p is True
    assert out_c.size < clip_multi.size - int(0.40 * sr)
    assert out_p.size < clip_multi.size - int(0.40 * sr)

