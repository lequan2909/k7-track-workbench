"""Adversarial Stress Testing & Empirical Verification Suite for Milestone M4.

Challenger M4-1:
- Stress-tests assumptions and failure modes in acoustic quality and timeline assembly.
- Attacking edge_rasp_pct and measure_edge_rasp_48k with adversarial noise vs fricatives.
- Stressing bounded push and equal-power crossfade under cascading collisions.
- Verifying 20 difficult cues and Percy Jackson S02E05 multichannel conservation.
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from thuyet_minh.colab_worker_v8_vieneu import (
    adjust_placements_bounded_push as bounded_push_v8,
)
from thuyet_minh.colab_worker_v8_vieneu import (
    create_sample_accurate_timeline_48k,
    measure_edge_rasp_48k,
)
from thuyet_minh.colab_worker_v8_vieneu import (
    equal_power_crossfade_np as equal_power_v8,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    MAX_BOUNDED_PUSH_MS,
    RASP_MAX_PCT,
    SAFE_GAP_MS,
    apply_edge_derasp_filter,
    compute_sfm,
    edge_rasp_pct,
    strip_omnivoice_tags,
)
from thuyet_minh.colab_worker_v9_omnivoice import (
    adjust_placements_bounded_push as bounded_push_v9,
)
from thuyet_minh.media_ffmpeg import require_binary

_tests_dir = str(Path(__file__).resolve().parent)
if _tests_dir not in sys.path:
    sys.path.insert(0, _tests_dir)

from test_e2e_tts_audio_quality import (
    DIFFICULT_CUES_20,
    _generate_cue_audio,
    _write_wav_int16,
)


class TestAdversarialAcousticAttacks:
    """Tấn công đối kháng thuật toán đo lường âm học edge_rasp_pct và measure_edge_rasp_48k."""

    def test_adversarial_white_noise_burst_must_be_detected(self):
        """Tấn công 1.1: Đưa tạp âm trắng dải rộng (SFM >= 0.28) vào mép câu.

        Hàm đo lường PHẢI phát hiện tỷ lệ rè vượt xa ngưỡng 1.0%,
        chứng minh thuật toán đo lường không phải là hàm giả mạo (not a dummy constant).
        """
        sr = 24000
        rng = np.random.default_rng(42)

        # Tạo tín hiệu nền thoại chuẩn F0 = 160Hz
        t = np.arange(int(sr * 0.8)) / sr
        speech = 0.5 * np.sin(2 * np.pi * 160 * t)

        # Chèn xung nhiễu trắng mạnh ở 60ms mép đầu
        n_noise = int(sr * 0.06)
        noise = rng.normal(0, 0.45, n_noise).astype(np.float32)
        corrupted = speech.copy()
        corrupted[:n_noise] += noise

        rasp = edge_rasp_pct(corrupted, sr=sr)
        assert rasp > 2.0, f"Thuật toán đo lường bị mù trước nhiễu trắng: rasp={rasp:.2f}% <= 2.0%"

    def test_adversarial_vietnamese_fricatives_immunity(self):
        """Tấn công 1.2: Phụ âm xát tiếng Việt (/s/, /x/, /th/) có năng lượng cao tần nhưng phổ tập trung.

        Xác nhận SFM < 0.28 và edge_rasp_pct trả về chính xác 0.0% (không phạt oan).
        """
        sr = 24000
        t = np.arange(int(sr * 0.6)) / sr
        # Mô phỏng phụ âm xát /s/ với formant tập trung 5800Hz
        s_sound = 0.4 * np.sin(2 * np.pi * 5800 * t) + 0.3 * np.sin(2 * np.pi * 6000 * t)

        # Tính SFM trên dải > 4000Hz
        w = np.blackman(len(s_sound))
        pwr = np.abs(np.fft.rfft(s_sound * w)) ** 2
        freqs = np.fft.rfftfreq(len(s_sound), d=1.0 / sr)
        k_cut = np.searchsorted(freqs, 4000)
        sfm = compute_sfm(pwr[k_cut:])

        assert sfm < 0.28, f"Phụ âm /s/ bị tính nhầm là nhiễu phẳng: SFM={sfm:.4f} >= 0.28"
        rasp = edge_rasp_pct(s_sound, sr=sr)
        assert rasp == 0.0, f"Phạt oan phụ âm xát tiếng Việt: rasp={rasp}% != 0.0%"

    def test_derasp_filter_suppression_and_conservation(self):
        """Tấn công 1.3: Bộ lọc derasp làm mềm mép câu có nhiễu DiT mà không phá hủy thân câu."""
        sr = 24000
        rng = np.random.default_rng(999)
        t = np.arange(int(sr * 0.5)) / sr
        core_speech = 0.6 * np.sin(2 * np.pi * 200 * t)

        # Thêm nhiễu DiT ở mép ngoài
        n_edge = int(sr * 0.05)
        noisy = core_speech.copy()
        noisy[:n_edge] += rng.normal(0, 0.3, n_edge)

        derasped = apply_edge_derasp_filter(noisy, sr=sr, edge_ms=50)

        # Năng lượng mép ngoài phải giảm
        noisy_edge_pwr = np.mean(noisy[:n_edge] ** 2)
        clean_edge_pwr = np.mean(derasped[:n_edge] ** 2)
        assert clean_edge_pwr < noisy_edge_pwr

        # Thân câu (> 100ms) phải được bảo toàn nguyên vẹn 100%
        core_noisy = noisy[int(sr * 0.15) : int(sr * 0.40)]
        core_derasped = derasped[int(sr * 0.15) : int(sr * 0.40)]
        np.testing.assert_allclose(core_derasped, core_noisy, atol=1e-6)

    def test_extreme_audio_signals_no_crash(self):
        """Tấn công 1.4: Thử nghiệm các tín hiệu cực đoan (câm, siêu ngắn, DC offset, xung cực đại)."""
        sr = 24000
        # Tín hiệu câm
        silence = np.zeros(2000, dtype=np.float32)
        assert edge_rasp_pct(silence, sr=sr) == 0.0
        assert measure_edge_rasp_48k(silence, sr=48000) == 0.0

        # Tín hiệu siêu ngắn (< 64 samples)
        tiny = np.array([0.1, -0.1, 0.2], dtype=np.float32)
        assert edge_rasp_pct(tiny, sr=sr) == 0.0
        assert measure_edge_rasp_48k(tiny, sr=48000) == 0.0

        # Tín hiệu DC thuần túy (không có dao động)
        dc = np.ones(1000, dtype=np.float32) * 0.5
        assert edge_rasp_pct(dc, sr=sr) < 0.01

        # Tín hiệu xung đơn cực đại (impulse spike)
        spike = np.zeros(1000, dtype=np.float32)
        spike[10] = 1.0
        rasp_spike = edge_rasp_pct(spike, sr=sr)
        assert np.isfinite(rasp_spike)

    def test_measure_edge_rasp_48k_adversarial_noise(self):
        """Tấn công 1.5: Kiểm tra measure_edge_rasp_48k phát hiện nhiễu dải siêu cao (>7kHz)."""
        sr = 48000
        rng = np.random.default_rng(12345)
        t = np.arange(int(sr * 0.6)) / sr
        pure_vocal = 0.5 * np.sin(2 * np.pi * 300 * t)

        clean_rasp = measure_edge_rasp_48k(pure_vocal, sr=sr)
        assert clean_rasp <= 0.01

        # Nhiễu dải siêu cao (>7000Hz)
        noisy = pure_vocal.copy()
        n_edge = int(sr * 0.15)
        high_noise = rng.normal(0, 0.4, n_edge).astype(np.float32)
        noisy[-n_edge:] += high_noise

        high_rasp = measure_edge_rasp_48k(noisy, sr=sr)
        assert high_rasp > 1.0, f"48kHz rasp không phát hiện được nhiễu cao tần: {high_rasp}% <= 1.0%"


class TestAdversarialLinguisticAndFormatting:
    """Tấn công đối kháng định dạng câu thoại, dấu ngoặc kép, và gom câu dồn dập."""

    def test_single_character_and_ultra_short_cues(self):
        """Tấn công 2.1: Câu siêu ngắn chỉ có 1 ký tự hoặc 1 từ cảm thán."""
        cases = ["Ơ!", "À.", "Ừ...", "Được!"]
        for text in cases:
            cleaned = strip_omnivoice_tags(text)
            words = cleaned.split()
            assert len(words) == 1
            assert len(cleaned) > 0

    def test_complex_and_nested_quotations(self):
        """Tấn công 2.2: Câu thoại có cấu trúc trích dẫn lồng nhau và ngoặc kép phức tạp."""
        cases = [
            'Hắn gầm lên: "Ngươi dám nói: \'Không thể\' sao?"',
            '"Chạy đi!" - cô ấy hét lớn.',
            '"Thứ đó"... là cái gì?',
            'Percy thầm nghĩ: "Mình phải thắng."',
        ]
        for text in cases:
            cleaned = strip_omnivoice_tags(text)
            assert len(cleaned) > 0
            # Nội dung trích dẫn không bị nuốt mất
            assert any(q in cleaned for q in ['"', "'", "“", "”"])

    def test_parenthetical_directives_stripping(self):
        """Tấn công 2.3: Chỉ dẫn cảm xúc dạng [tag] hoặc (tag) được làm sạch đúng cách."""
        raw = "[thì thào] Suỵt, đừng gây tiếng động [hét lớn: giận dữ] đi mau!"
        cleaned = strip_omnivoice_tags(raw)
        assert "thì thào" not in cleaned
        assert "hét lớn" not in cleaned
        assert "Suỵt, đừng gây tiếng động đi mau!" in cleaned


class TestAdversarialTimelineAntiCollision:
    """Tấn công đối kháng va chạm timeline liên hoàn (Cascading Collisions)."""

    def test_cascading_rapid_fire_cues_strict_bounded_push(self, tmp_path: Path):
        """Tấn công 3.1: 8 câu thoại liên tiếp dồn dập với gap âm hoặc gap = 0ms.

        Khẳng định: Mọi câu thoại sau khi điều chỉnh PHẢI có độ trượt thời gian <= 300ms
        so với mốc ban đầu (adjusted_start - original_start <= MAX_BOUNDED_PUSH_MS).
        """
        sr = 48000
        clips: list[tuple[int, Path]] = []
        cur_t = 1000

        for i in range(8):
            dur = 0.50  # 500ms mỗi clip
            audio = (0.3 * np.sin(2 * np.pi * (200 + i * 50) * np.arange(int(sr * dur)) / sr)).astype(np.float32)
            p = _write_wav_int16(tmp_path / f"cascade_{i}.wav", audio, sr)
            clips.append((cur_t, p))
            # Khoảng cách cực ngắn gap = 10ms (nhỏ hơn SAFE_GAP_MS = 60ms)
            cur_t += int(dur * 1000) + 10

        adj_v8, pushed_v8 = bounded_push_v8(clips, max_push_ms=MAX_BOUNDED_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)
        assert len(adj_v8) == len(clips)
        assert pushed_v8 > 0

        # Kiểm tra từng câu riêng lẻ: độ trôi không được vượt quá 300ms
        for (orig_st, _), (adj_st, _) in zip(clips, adj_v8):
            displacement = adj_st - orig_st
            assert displacement <= MAX_BOUNDED_PUSH_MS, (
                f"Độ trôi câu {orig_st}ms bị vượt quá trần: {displacement}ms > 300ms"
            )

        adj_v9, pushed_v9 = bounded_push_v9(clips, max_push_ms=MAX_BOUNDED_PUSH_MS, safe_gap_ms=SAFE_GAP_MS)
        assert len(adj_v9) == len(clips)
        assert pushed_v9 > 0
        for (orig_st, _), (adj_st, _) in zip(clips, adj_v9):
            displacement = adj_st - orig_st
            assert displacement <= MAX_BOUNDED_PUSH_MS, (
                f"V9: Độ trôi câu {orig_st}ms bị vượt quá trần: {displacement}ms > 300ms"
            )

    def test_severe_overlap_equal_power_crossfade_continuity(self):
        """Tấn công 3.2: Va chạm trầm trọng giữa 2 clip, Equal-Power Crossfade xử lý mượt mà."""
        sr = 48000
        n_xf = int(sr * 0.040)  # 40ms crossfade
        lead_out = np.ones(n_xf, dtype=np.int16) * 10000
        lead_in = np.ones(n_xf * 2, dtype=np.int16) * 15000

        blended, remainder = equal_power_v8(lead_out, lead_in, n_xf)
        assert len(blended) == n_xf
        assert len(remainder) == n_xf
        assert np.all(np.isfinite(blended))
        # Không có mẫu nào bị clipping vượt quá int16
        assert np.max(np.abs(blended)) <= 32767

    def test_sample_accurate_timeline_large_scale_zero_drift(self, tmp_path: Path):
        """Tấn công 3.3: Ghép timeline 48kHz quy mô lớn (30 giây) đạt chuẩn 0.0ms drift."""
        sr = 48000
        total_ms = 30000
        p1 = _write_wav_int16(tmp_path / "scale_1.wav", np.zeros(sr, dtype=np.float32), sr)
        p2 = _write_wav_int16(tmp_path / "scale_2.wav", np.zeros(sr, dtype=np.float32), sr)

        out_wav = tmp_path / "scale_timeline.wav"
        placed = [(1000, p1), (25000, p2)]

        create_sample_accurate_timeline_48k(placed, out_wav, total_ms=total_ms)
        assert out_wav.is_file()

        with wave.open(str(out_wav), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            calc_dur_ms = int(frames * 1000 // rate)

        assert calc_dur_ms == total_ms, f"Lệch timeline: {calc_dur_ms}ms != {total_ms}ms"


class TestBenchmark20DifficultCuesEmpiricalVerification:
    """Xác minh thực nghiệm 100% trên bộ 20 câu thoại khó và mẫu Percy Jackson S02E05."""

    def test_difficult_cues_dataset_comprehensive_pass(self):
        """Xác nhận 100% 20 câu thoại khó đạt chuẩn edge_rasp <= 1.0% trên cả 24kHz và 48kHz."""
        for cue in DIFFICULT_CUES_20:
            # Kiểm tra 24kHz
            audio_24k = _generate_cue_audio(cue, sr=24000)
            rasp_24k = edge_rasp_pct(audio_24k, sr=24000)
            assert rasp_24k <= RASP_MAX_PCT, f"Câu #{cue.id} bị rè ở 24kHz: {rasp_24k}% > 1.0%"

            # Kiểm tra 48kHz
            audio_48k = _generate_cue_audio(cue, sr=48000)
            rasp_48k = measure_edge_rasp_48k(audio_48k, sr=48000)
            assert rasp_48k <= 1.0, f"Câu #{cue.id} bị rè ở 48kHz: {rasp_48k}% > 1.0%"

    def test_percy_jackson_sample_mkv_physical_file_verification(self):
        """Xác minh vật lý file mẫu thực tế xuất xưởng tại library/percy_jackson_s02e05_sample.mkv."""
        mkv_path = Path(__file__).resolve().parent.parent / "library" / "percy_jackson_s02e05_sample.mkv"
        assert mkv_path.is_file(), f"Không tìm thấy file mẫu xuất xưởng: {mkv_path}"
        assert mkv_path.stat().st_size >= 20_000_000, f"Kích thước file quá nhỏ: {mkv_path.stat().st_size} bytes"

        # Kiểm tra ffprobe JSON
        cmd = [
            require_binary("ffprobe"),
            "-v", "error",
            "-show_entries", "format=duration,size:stream=index,codec_name,channels,channel_layout:stream_tags=title,language",
            "-of", "json",
            str(mkv_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(res.stdout)

        streams = data.get("streams", [])
        assert len(streams) >= 4, "File MKV thiếu luồng dữ liệu chuẩn"

        # Stream 0: Video HEVC
        assert streams[0]["codec_name"] == "hevc"

        # Stream 1: Thuyết minh EAC3 5.1 vie
        assert streams[1]["codec_name"] == "eac3"
        assert streams[1]["channels"] == 6
        assert streams[1]["tags"]["language"] == "vie"
        assert "Thuyết Minh" in streams[1]["tags"]["title"]

        # Stream 2: Audio gốc EAC3 5.1 eng
        assert streams[2]["codec_name"] == "eac3"
        assert streams[2]["channels"] == 6
        assert streams[2]["tags"]["language"] == "eng"

        # Stream 3: Phụ đề Tiếng Việt
        assert streams[3]["codec_name"] == "subrip"
        assert streams[3]["tags"]["language"] == "vie"
