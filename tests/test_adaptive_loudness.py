"""Kiểm thử cân bằng âm lượng thuyết minh thích ứng theo thoại gốc (5.1 và Stereo 2.0)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from thuyet_minh.adaptive_loudness import (
    apply_adaptive_dub_loudness,
    apply_gain_envelope,
    compute_cue_gains_db,
    compute_cue_speeds,
    detect_urgent_action_cue,
)
from thuyet_minh.media_ffmpeg import build_mix_filter
from thuyet_minh.models import SubtitleCue


def _make_cues(count: int, step_ms: int = 3000, dur_ms: int = 1200) -> list[SubtitleCue]:
    return [
        SubtitleCue(index=i + 1, start_ms=i * step_ms + 200, end_ms=i * step_ms + 200 + dur_ms, text=f"Câu {i + 1}")
        for i in range(count)
    ]


def test_compute_cue_gains_51_bounds_and_contrast():
    cues = _make_cues(7)
    # Tổng 22 giây ở bước 50ms -> 440 frames
    env = np.full(440, -60.0, dtype=np.float32)
    # 5 câu bình thường ở -22 dB, câu 0 thì thầm -36 dB (-14 dB so với median), câu 6 hét -10 dB (+12 dB)
    levels = [-36.0, -22.0, -22.5, -21.5, -22.0, -22.0, -10.0]
    for cue, lv in zip(cues, levels):
        env[cue.start_ms // 50 : cue.end_ms // 50] = lv

    gains, report = compute_cue_gains_db(env, cues, is_surround=True)
    assert report.applied is True
    assert report.mode == "5.1-center"
    # Câu thì thầm dịu xuống rõ với ngưỡng sàn mới -6.0 dB
    assert -6.0 <= gains[0] <= -4.5
    # Các câu bình thường rơi vào deadzone 4.0 dB -> 0.0 dB
    assert all(g == 0.0 for g in gains[1:6])
    # Câu hét nổi lên rõ nhưng kẹp trần +2.5 dB
    assert 1.8 <= gains[6] <= 2.5


def test_compute_cue_gains_20_tighter_bounds():
    cues = _make_cues(7)
    env = np.full(440, -60.0, dtype=np.float32)
    levels = [-40.0, -22.0, -22.0, -22.0, -22.0, -22.0, -6.0]
    for cue, lv in zip(cues, levels):
        env[cue.start_ms // 50 : cue.end_ms // 50] = lv

    gains, report = compute_cue_gains_db(env, cues, is_surround=False)
    assert report.applied is True
    assert report.mode == "2.0-mid"
    assert gains[0] == -5.2
    assert gains[6] == 2.2


def test_compute_cue_gains_smoothing_adjacent_cues():
    # 2 câu cách nhau chỉ 300ms nhưng mức gốc chênh 30 dB -> bị giới hạn bước nhảy <= 1.8 dB
    cues = [
        SubtitleCue(index=1, start_ms=200, end_ms=1000, text="a"),
        SubtitleCue(index=2, start_ms=1300, end_ms=2100, text="b"),
        SubtitleCue(index=3, start_ms=4000, end_ms=4800, text="c"),
        SubtitleCue(index=4, start_ms=7000, end_ms=7800, text="d"),
        SubtitleCue(index=5, start_ms=10000, end_ms=10800, text="e"),
        SubtitleCue(index=6, start_ms=13000, end_ms=13800, text="f"),
    ]
    env = np.full(300, -60.0, dtype=np.float32)
    levels = [-38.0, -8.0, -22.0, -22.0, -22.0, -22.0]
    for cue, lv in zip(cues, levels):
        env[cue.start_ms // 50 : cue.end_ms // 50] = lv

    gains, report = compute_cue_gains_db(env, cues, is_surround=True)
    assert report.applied is True
    assert gains[0] == -5.76
    assert abs(gains[1] - gains[0]) <= 2.81


def test_apply_gain_envelope_no_clip_and_preserves_contrast():
    sr = 48000
    t = np.arange(sr * 8, dtype=np.float32) / sr
    # Tín hiệu giọng phẳng biên độ 0.25 ở cả 2 câu
    samples = 0.25 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    cues = [
        SubtitleCue(index=1, start_ms=500, end_ms=2000, text="nhỏ"),
        SubtitleCue(index=2, start_ms=4500, end_ms=6000, text="to"),
    ]
    out = apply_gain_envelope(samples, cues, [-4.0, 3.0], sr=sr)
    assert float(np.max(np.abs(out))) <= 0.96

    rms_quiet = float(np.sqrt(np.mean(out[int(0.8 * sr) : int(1.7 * sr)] ** 2)))
    rms_loud = float(np.sqrt(np.mean(out[int(4.8 * sr) : int(5.7 * sr)] ** 2)))
    diff_db = 20.0 * np.log10(rms_loud / rms_quiet)
    # Kỳ vọng lệch khoảng 7 dB (-4 dB so với +3 dB)
    assert 6.2 <= diff_db <= 7.5


def test_build_mix_filter_toggles_loudnorm():
    f_default = build_mix_filter(6, 0, audio_output_format="eac3_51", adaptive_loudness_applied=False)
    f_adaptive = build_mix_filter(6, 0, audio_output_format="eac3_51", adaptive_loudness_applied=True)
    assert "loudnorm=" in f_default
    assert "loudnorm=" not in f_adaptive
    assert "alimiter=limit=0.95" in f_adaptive
    # Bắt buộc có duration=first ở mọi nhánh amix có apad để không bao giờ deadlock cuối phim
    assert "amix=inputs=2:duration=first" in f_default
    assert "amix=inputs=2:duration=first" in f_adaptive


def test_apply_adaptive_dub_loudness_end_to_end_stereo(tmp_path: Path):
    """Kiểm thử thực tế qua FFmpeg pipe với file Stereo 2.0 và dub FLAC 48 kHz."""
    sr = 48000
    dur = 18
    t = np.arange(sr * dur, dtype=np.float32) / sr
    cues = _make_cues(6, step_ms=2800, dur_ms=1000)

    # Tạo nguồn gốc 2.0: câu 0 rất nhỏ, câu 1-4 vừa, câu 5 rất to (tập trung ở Mid: L == R)
    orig_mono = np.zeros_like(t)
    amps = [0.02, 0.12, 0.12, 0.12, 0.12, 0.55]
    for cue, amp in zip(cues, amps):
        s0 = int(cue.start_ms * sr / 1000)
        s1 = int(cue.end_ms * sr / 1000)
        orig_mono[s0:s1] = amp * np.sin(2 * np.pi * 600.0 * t[s0:s1])
    orig_stereo = np.stack([orig_mono, orig_mono], axis=1).astype(np.float32)

    orig_wav = tmp_path / "orig_20.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0", str(orig_wav)],
        input=orig_stereo.tobytes(),
        check=True,
    )

    # Tạo file dub phẳng đều nhau ở mọi câu
    dub_mono = np.zeros_like(t)
    for cue in cues:
        s0 = int(cue.start_ms * sr / 1000)
        s1 = int(cue.end_ms * sr / 1000)
        dub_mono[s0:s1] = 0.2 * np.sin(2 * np.pi * 500.0 * t[s0:s1])
    dub_flac = tmp_path / "dub.flac"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", "-c:a", "flac", str(dub_flac)],
        input=dub_mono.tobytes(),
        check=True,
    )

    out_flac = tmp_path / "dub_adaptive.flac"
    report = apply_adaptive_dub_loudness(
        video_source=str(orig_wav),
        dub_path=dub_flac,
        output_path=out_flac,
        cues=cues,
        base_audio_index=0,
        base_channels=2,
    )
    assert report.applied is True
    assert report.mode == "2.0-mid"
    assert report.cues_attenuated >= 1
    assert report.cues_boosted >= 1
    assert out_flac.is_file() and out_flac.stat().st_size > 1000


def test_detect_urgent_action_cue_and_adaptive_pacing():
    urgent_cue = SubtitleCue(index=1, start_ms=200, end_ms=1400, text="Nhanh nhanh nhanh! Chạy đi!")
    normal_cue = SubtitleCue(index=2, start_ms=2000, end_ms=3400, text="Hôm nay trời khá đẹp.")
    is_urg, spd = detect_urgent_action_cue(urgent_cue)
    assert is_urg is True
    assert 1.13 <= spd <= 1.16
    assert detect_urgent_action_cue(normal_cue) == (False, 1.0)

    # Giả lập đường bao 20ms: 5 câu bình thường (~4 đỉnh/s), 1 câu nói rất chậm (~2 đỉnh/s) khe rộng, 1 câu nói rất nhanh (~8 đỉnh/s)
    cues = [
        SubtitleCue(index=1, start_ms=200, end_ms=2200, slot_max_ms=4000, text="Ta đang nghĩ lại chuyện cũ."),
        SubtitleCue(index=2, start_ms=5000, end_ms=7000, slot_max_ms=2100, text="Một câu nói bình thường ở đây."),
        SubtitleCue(index=3, start_ms=8000, end_ms=10000, slot_max_ms=2100, text="Hai câu nói bình thường ở đây."),
        SubtitleCue(index=4, start_ms=11000, end_ms=13000, slot_max_ms=2100, text="Ba câu nói bình thường ở đây."),
        SubtitleCue(index=5, start_ms=14000, end_ms=16000, slot_max_ms=2100, text="Bốn câu nói bình thường ở đây."),
        SubtitleCue(index=6, start_ms=17000, end_ms=19000, slot_max_ms=2100, text="Năm câu nói bình thường ở đây."),
        SubtitleCue(index=7, start_ms=20000, end_ms=22000, slot_max_ms=2100, text="Nhanh nhanh nhanh! Chạy đi!"),
    ]
    env = np.full(1200, -60.0, dtype=np.float32)  # 24s ở bước 20ms
    # Câu 0: chậm (cứ 25 frames = 500ms mới có 1 đỉnh -> 2 đỉnh/s)
    for k in range(10, 110):
        env[k] = -20.0 if (k % 25 in (0, 1, 2)) else -38.0
    # Câu 1..5: bình thường (cứ 12 frames = 240ms 1 đỉnh -> ~4.1 đỉnh/s)
    for cue in cues[1:6]:
        f0, f1 = cue.start_ms // 20, cue.end_ms // 20
        for k in range(f0, f1):
            env[k] = -20.0 if ((k - f0) % 12 in (0, 1, 2)) else -38.0
    # Câu 6: rất nhanh (cứ 6 frames = 120ms 1 đỉnh -> ~8.3 đỉnh/s)
    for k in range(1000, 1100):
        env[k] = -16.0 if (k % 6 in (0, 1)) else -36.0

    speeds, urgents, rep = compute_cue_speeds(env, cues, frame_ms=20)
    assert rep.applied is True
    assert rep.mode == "audio+context"
    # Câu 0 nói chậm & khe rộng -> giảm nhẹ về [0.94, 0.96]
    assert 0.94 <= speeds[0] <= 0.97
    # Câu 1..5 bình thường -> 1.0
    assert all(s == 1.0 for s in speeds[1:6])
    # Câu 6 hô gấp + tốc độ nhanh -> [1.14, 1.18]
    assert urgents[6] is True
    assert 1.14 <= speeds[6] <= 1.18


def test_detect_urgent_action_cue_strict_filtering():
    import unicodedata

    # Câu trần thuật chứa "nguy hiểm" không có dấu ! và > 5 từ -> KHÔNG bị đánh dấu gấp
    narrative = SubtitleCue(
        index=1,
        start_ms=0,
        end_ms=2500,
        text="Tiếp cận á thần chưa biết thân phận rất nguy hiểm.",
    )
    assert detect_urgent_action_cue(narrative) == (False, 1.0)

    # Câu hô lệnh mạnh & câu ngắn có dấu ! -> VẪN được đánh dấu gấp
    urg_strong = SubtitleCue(index=2, start_ms=3000, end_ms=4200, text="Nhanh nhanh nhanh! Chạy đi!")
    is_u1, spd1 = detect_urgent_action_cue(urg_strong)
    assert is_u1 is True
    assert spd1 >= 1.13

    urg_soft_excl = SubtitleCue(index=3, start_ms=5000, end_ms=5800, text="Cẩn thận!")
    is_u2, spd2 = detect_urgent_action_cue(urg_soft_excl)
    assert is_u2 is True
    assert spd2 >= 1.13

    # Chuẩn hóa NFC cho text dạng NFD
    nfd_cue = SubtitleCue(index=4, start_ms=6000, end_ms=6800, text=unicodedata.normalize("NFD", "Cẩn thận!"))
    assert detect_urgent_action_cue(nfd_cue)[0] is True

    # Delivery whisper luôn trả về (False, 1.0)
    whisper_cue = SubtitleCue(index=5, start_ms=7000, end_ms=8000, text="Nhanh lên! Cẩn thận!", delivery="whisper")
    assert detect_urgent_action_cue(whisper_cue) == (False, 1.0)


def test_apply_gain_envelope_holds_whisper_tail_before_next_cue():
    """Câu thì thầm kéo dài sau end_ms + 220ms không bị phồng về 0 dB trước cue kế tiếp."""
    sr = 48000
    t = np.arange(sr * 8, dtype=np.float32) / sr
    samples = 0.25 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    cues = [
        SubtitleCue(index=1, start_ms=500, end_ms=1500, text="thì thầm"),
        SubtitleCue(index=2, start_ms=5000, end_ms=6500, text="bình thường"),
    ]
    out = apply_gain_envelope(samples, cues, [-4.0, 0.0], sr=sr)
    # Tại t = 2.6s (sau end_ms 1.1s, vẫn trước end_ms + 2.2s = 3.7s) phải giữ mức -4 dB
    rms_tail = float(np.sqrt(np.mean(out[int(2.4 * sr) : int(2.8 * sr)] ** 2)))
    rms_norm = float(np.sqrt(np.mean(out[int(5.3 * sr) : int(6.0 * sr)] ** 2)))
    diff_db = 20.0 * np.log10(rms_tail / rms_norm)
    assert -4.4 <= diff_db <= -3.5


def test_apply_adaptive_dub_loudness_streaming_multi_chunk(tmp_path: Path):
    """Kiểm chứng streaming đa khối (> 10s = 2+ chunks) giữ đúng tương phản âm lượng và không clip."""
    sr = 48000
    dur = 24  # 24 giây -> 3 chunks (10s + 10s + 4s)
    t = np.arange(sr * dur, dtype=np.float32) / sr
    cues = _make_cues(6, step_ms=3800, dur_ms=1200)

    orig_mono = np.zeros_like(t)
    amps = [0.02, 0.12, 0.12, 0.12, 0.12, 0.55]
    for cue, amp in zip(cues, amps):
        s0 = int(cue.start_ms * sr / 1000)
        s1 = int(cue.end_ms * sr / 1000)
        orig_mono[s0:s1] = amp * np.sin(2 * np.pi * 600.0 * t[s0:s1])
    orig_stereo = np.stack([orig_mono, orig_mono], axis=1).astype(np.float32)

    orig_wav = tmp_path / "orig_24s.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0", str(orig_wav)],
        input=orig_stereo.tobytes(),
        check=True,
    )

    dub_mono = np.zeros_like(t)
    for cue in cues:
        s0 = int(cue.start_ms * sr / 1000)
        s1 = int(cue.end_ms * sr / 1000)
        dub_mono[s0:s1] = 0.2 * np.sin(2 * np.pi * 500.0 * t[s0:s1])
    dub_flac = tmp_path / "dub_24s.flac"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", "-c:a", "flac", str(dub_flac)],
        input=dub_mono.tobytes(),
        check=True,
    )

    out_flac = tmp_path / "dub_24s_adaptive.flac"
    report = apply_adaptive_dub_loudness(
        video_source=str(orig_wav),
        dub_path=dub_flac,
        output_path=out_flac,
        cues=cues,
        base_audio_index=0,
        base_channels=2,
    )
    assert report.applied is True
    assert out_flac.is_file() and out_flac.stat().st_size > 1000

    # Đọc lại FLAC đầu ra xác nhận chunk 1 (cue 0 nhỏ) và chunk 3 (cue 5 to) vẫn chênh lệch rõ
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out_flac), "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"],
        capture_output=True,
        check=True,
    )
    out_arr = np.frombuffer(proc.stdout, dtype=np.float32)
    assert len(out_arr) >= sr * 23
    assert float(np.max(np.abs(out_arr))) <= 0.97

    q0, q1 = int((cues[0].start_ms + 200) * sr / 1000), int((cues[0].end_ms - 200) * sr / 1000)
    l0, l1 = int((cues[5].start_ms + 200) * sr / 1000), int((cues[5].end_ms - 200) * sr / 1000)
    rms_quiet = float(np.sqrt(np.mean(out_arr[q0:q1] ** 2)))
    rms_loud = float(np.sqrt(np.mean(out_arr[l0:l1] ** 2)))
    assert 20.0 * np.log10(rms_loud / rms_quiet) >= 4.5


def test_compute_cue_gains_delivery_whisper_and_phone():
    cues = _make_cues(7)
    cues[0].delivery = "whisper"
    cues[1].delivery = "phone"
    cues[2].delivery = "whisper"
    env = np.full(440, -60.0, dtype=np.float32)
    # Câu 0 & 1 gốc bị đo ngang bằng thoại thường (-22 dB); câu 2 quá nhỏ (< -48 dB) -> val is None
    levels = [-22.0, -22.0, -55.0, -22.0, -22.0, -22.0, -22.0]
    for cue, lv in zip(cues, levels):
        env[cue.start_ms // 50 : cue.end_ms // 50] = lv

    gains_51, rep_51 = compute_cue_gains_db(env, cues, is_surround=True)
    assert rep_51.applied is True
    assert gains_51[0] <= -4.8
    assert gains_51[1] <= -3.2
    assert gains_51[2] <= -4.8

    gains_20, rep_20 = compute_cue_gains_db(env, cues, is_surround=False)
    assert rep_20.applied is True
    assert gains_20[0] <= -4.2
    assert gains_20[1] <= -2.8
    assert gains_20[2] <= -4.2


def test_agy_director_infers_whisper_and_phone_delivery():
    from thuyet_minh.agy_director import _map_agy_json_to_cues

    vi_cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2500, text="Nói khẽ thôi."),
        SubtitleCue(index=2, start_ms=3000, end_ms=4500, text="Alo, nghe rõ không?"),
        SubtitleCue(index=3, start_ms=5000, end_ms=6500, text="Chạy đi!"),
        SubtitleCue(index=4, start_ms=7000, end_ms=8500, text="Chào buổi sáng."),
    ]
    ref_cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2500, text="[whispers] Keep your voice down."),
        SubtitleCue(index=2, start_ms=3000, end_ms=4500, text="Hello, can you hear me?"),
        SubtitleCue(index=3, start_ms=5000, end_ms=6500, text="Run!"),
        SubtitleCue(index=4, start_ms=7000, end_ms=8500, text="Good morning."),
    ]
    parsed = {
        "bible": [["A", "m", "Hải Đăng", "Lead"], ["B", "f", "Trúc Ly", "Lead"]],
        "cues": [
            [1, "A", "m", "Hải Đăng", "natural"],
            [2, "B", "f", "Trúc Ly", "on phone"],
            [3, "A", "m", "Hải Đăng", "shouting"],
            [4, "B", "f", "Trúc Ly", "natural"],
        ],
    }
    directed, _ = _map_agy_json_to_cues(vi_cues, ref_cues, parsed)
    assert directed[0].delivery == "whisper"
    assert directed[1].delivery == "phone"
    assert directed[2].delivery == "shouting"
    assert directed[3].delivery == "natural"
