"""Adversarial stress-test harness cho Milestone M2 (colab_worker_v9_omnivoice).

Tập trung tấn công đối kháng 3 hàm cốt lõi:
1. edge_rasp_pct: Phụ âm xát tiếng Việt (/s/, /x/) vs Tiếng rít rè DiT nhân tạo vs Tín hiệu cực trị.
2. trim_silence_np: Hai đầu mút suy giảm về 0.0, không giật biên độ, bảo toàn âm vang Studio.
3. resolve_guidance_scale: Dynamic CFG boundaries và tính bền vững trước dữ liệu bất thường.
"""

import numpy as np
import pytest

from thuyet_minh import colab_worker_v8_vieneu as v8
from thuyet_minh import colab_worker_v9_omnivoice as w

# ===========================================================================
# 1. TẤN CÔNG HÀM edge_rasp_pct
# ===========================================================================

class TestEdgeRaspAdversarial:
    """Tấn công đối kháng kiểm định tính phân định của edge_rasp_pct."""

    @pytest.fixture
    def sample_rate(self) -> int:
        return 24000

    @pytest.fixture
    def clean_vowel(self, sample_rate: int) -> np.ndarray:
        """Nguyên âm /a/ chuẩn (chuỗi họa âm F0=150Hz nam, F1=700Hz, F2=1200Hz)."""
        sr = sample_rate
        t = np.arange(int(sr * 0.8)) / sr
        f0 = 0.3 * np.sin(2 * np.pi * 150 * t)
        f1 = 0.2 * np.sin(2 * np.pi * 700 * t)
        f2 = 0.1 * np.sin(2 * np.pi * 1200 * t)
        return (f0 + f1 + f2).astype(np.float32)

    def test_vietnamese_fricatives_spectral_flatness_and_no_false_alarm(
        self, sample_rate: int, clean_vowel: np.ndarray
    ):
        """Phụ âm xát tiếng Việt (/s/, /x/, /th/) có năng lượng cao tần lớn:

        Xác nhận:
        1. SFM trên dải cao của phụ âm xát luôn < 0.28 (đỉnh formant tập trung).
        2. edge_rasp_pct <= 1.0% và xấp xỉ 0.0% (sai số dấu phẩy động < 1e-6%, KHÔNG phạt oan).
        3. Khi cả 2 mép đều là phụ âm xát: edge_rasp_pct == 0.0% tuyệt đối.
        """
        sr = sample_rate
        t = np.arange(int(sr * 0.8)) / sr

        # Danh mục các mô hình phụ âm xát tiếng Việt với formant cao tần tập trung
        fricative_models = {
            # /s/ ("sách", "xanh"): Formant mạnh tập trung ở 5500Hz - 6800Hz
            "s_single_formant_5500hz": 0.35 * np.sin(2 * np.pi * 5500 * t),
            "s_dual_formants_5200_6800hz": 0.25 * np.sin(2 * np.pi * 5200 * t) + 0.2 * np.sin(2 * np.pi * 6800 * t),
            # /x/ ("không", "khi", "khó"): Formant mạnh ở 4200Hz - 4800Hz
            "x_formant_4500hz": 0.35 * np.sin(2 * np.pi * 4500 * t),
            "x_broad_formant_4800hz": 0.25 * np.sin(2 * np.pi * 4800 * t) + 0.15 * np.sin(2 * np.pi * 5100 * t),
            # /th/ ("thôi", "thương"): Âm bật xát kết hợp formant 4300Hz
            "th_formant_4300hz": 0.3 * np.sin(2 * np.pi * 4300 * t),
        }

        n_lead = int(sr * 0.08)
        n_trail = int(sr * 0.09)

        for name, fricative in fricative_models.items():
            # 1. Đo lường trực tiếp SFM trên phân đoạn phụ âm xát mép đầu
            seg_lead = fricative[:n_lead]
            w_win = np.blackman(seg_lead.size)
            fft_v = np.fft.rfft(seg_lead * w_win)
            pwr = np.abs(fft_v) ** 2 + 1e-12
            freqs = np.fft.rfftfreq(seg_lead.size, d=1.0 / sr)
            k_cut = np.searchsorted(freqs, 4000)
            high_pwr = pwr[k_cut:]

            sfm_val = w.compute_sfm(high_pwr)
            assert sfm_val < 0.28, f"Phụ âm xát {name} có SFM={sfm_val:.4f} >= 0.28"

            # 2. Thử nghiệm trên audio hoàn chỉnh có phụ âm xát mép đầu
            audio_lead = clean_vowel.copy()
            audio_lead[:n_lead] += fricative[:n_lead].astype(np.float32)
            rasp_lead = w.edge_rasp_pct(audio_lead, sr=sr)
            assert rasp_lead <= 1.0, f"Phạt oan mép đầu {name}: {rasp_lead}% > 1.0%"
            assert np.isclose(rasp_lead, 0.0, atol=1e-6), f"Mép đầu không triệt tiêu về 0.0 {name}: {rasp_lead}%"

            # 3. Thử nghiệm trên audio hoàn chỉnh có phụ âm xát mép cuối
            audio_trail = clean_vowel.copy()
            audio_trail[-n_trail:] += fricative[:n_trail].astype(np.float32)
            rasp_trail = w.edge_rasp_pct(audio_trail, sr=sr)
            assert rasp_trail <= 1.0, f"Phạt oan mép cuối {name}: {rasp_trail}% > 1.0%"
            assert np.isclose(rasp_trail, 0.0, atol=1e-6), f"Mép cuối không triệt tiêu về 0.0 {name}: {rasp_trail}%"

            # 4. Khi cả 2 đầu đều là phụ âm xát: SFM < 0.28 ở cả 2 mép -> rasp == 0.0% tuyệt đối
            audio_both = clean_vowel.copy()
            audio_both[:n_lead] += fricative[:n_lead].astype(np.float32)
            audio_both[-n_trail:] += fricative[:n_trail].astype(np.float32)
            rasp_both = w.edge_rasp_pct(audio_both, sr=sr)
            assert rasp_both == 0.0, f"Phạt oan cả 2 đầu {name}: {rasp_both}% != 0.0%"

    def test_artificial_dit_rasp_detected_100_percent(self, sample_rate: int, clean_vowel: np.ndarray):
        """Tiếng rít rè DiT nhân tạo (nhiễu phẳng SFM >= 0.28):

        Xác nhận:
        1. SFM dải cao của nhiễu trắng/rè luôn >= 0.28 (phân phối phẳng).
        2. edge_rasp_pct > 1.0% trên toàn bộ các mức nhiễu lỗi DiT (bắt đúng 100%, không bỏ sót).
        """
        sr = sample_rate
        rng = np.random.default_rng(20261122)

        n_lead = int(sr * 0.08)
        n_trail = int(sr * 0.09)

        # 1. Kiểm tra trực tiếp SFM trên nhiễu phẳng
        white_noise = rng.normal(0, 0.3, n_lead).astype(np.float32)
        fft_w = np.fft.rfft(white_noise * np.blackman(n_lead))
        pwr_w = np.abs(fft_w) ** 2 + 1e-12
        freqs_w = np.fft.rfftfreq(n_lead, d=1.0 / sr)
        high_w = pwr_w[np.searchsorted(freqs_w, 4000):]
        sfm_noise = w.compute_sfm(high_w)
        assert sfm_noise >= 0.28, f"SFM của nhiễu trắng={sfm_noise:.4f} < 0.28"

        # 2. Tấn công với các mức biên độ nhiễu trắng DiT thực tế (std >= 0.05)
        dit_noise_levels = [0.05, 0.1, 0.2, 0.35, 0.5]
        for std in dit_noise_levels:
            # Nhiễu mép đầu
            audio_lead = clean_vowel.copy()
            audio_lead[:n_lead] += rng.normal(0, std, n_lead).astype(np.float32)
            val_lead = w.edge_rasp_pct(audio_lead, sr=sr)
            assert val_lead > 1.0, f"Bỏ sót nhiễu mép đầu std={std}: {val_lead:.2f}% <= 1.0%"

            # Nhiễu mép cuối
            audio_trail = clean_vowel.copy()
            audio_trail[-n_trail:] += rng.normal(0, std, n_trail).astype(np.float32)
            val_trail = w.edge_rasp_pct(audio_trail, sr=sr)
            assert val_trail > 1.0, f"Bỏ sót nhiễu mép cuối std={std}: {val_trail:.2f}% <= 1.0%"

        # 3. Nhiễu dải cao DiT (>3800Hz) với phân phối phẳng trên dải tần đo lường
        noise_raw = rng.normal(0, 0.3, n_lead).astype(np.float32)
        fft_n = np.fft.rfft(noise_raw)
        freqs = np.fft.rfftfreq(n_lead, 1.0 / sr)
        fft_n[freqs < 3800] = 0.0
        hp_noise = np.fft.irfft(fft_n, n=n_lead).astype(np.float32)

        audio_hp = clean_vowel.copy()
        audio_hp[:n_lead] += hp_noise
        val_hp = w.edge_rasp_pct(audio_hp, sr=sr)
        assert val_hp > 1.0, f"Bỏ sót nhiễu dải cao DiT mép đầu: {val_hp:.2f}% <= 1.0%"

    def test_extreme_signals_handling(self, sample_rate: int):
        """Xử lý an toàn các tín hiệu cực trị: câm, cực ngắn (<50ms), biên độ cực lớn."""
        sr = sample_rate

        # 1. Tín hiệu câm hoàn toàn
        silence_cases = [
            np.zeros(sr, dtype=np.float32),
            np.zeros(sr, dtype=np.float64),
            np.full(sr, 1e-7, dtype=np.float32),  # Nhiễu nền cực nhỏ < -120 dBFS
        ]
        for s in silence_cases:
            assert w.edge_rasp_pct(s, sr=sr) == 0.0

        # 2. Tín hiệu cực ngắn (< 50ms = 1200 samples tại 24kHz)
        short_lengths = [0, 1, 10, 63, 64, 100, 240, 500, 1000, 1199]
        for n in short_lengths:
            short_audio = np.random.default_rng(n).normal(0, 0.3, n).astype(np.float32)
            res = w.edge_rasp_pct(short_audio, sr=sr)
            assert isinstance(res, float)
            assert not np.isnan(res) and not np.isinf(res)

        # 3. Tín hiệu biên độ cực lớn (không tràn số, không ném ngoại lệ)
        large_amps = [2.0, 10.0, 500.0, 10000.0]
        t = np.arange(sr) / sr
        for amp in large_amps:
            loud_audio = (amp * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
            res = w.edge_rasp_pct(loud_audio, sr=sr)
            assert isinstance(res, float)
            assert not np.isnan(res) and not np.isinf(res)
            assert res <= 1.0  # Sóng sin sạch dù biên độ lớn vẫn không rè

        # 4. Tín hiệu DC Offset (thành phần một chiều)
        dc_audio = np.full(sr, 0.8, dtype=np.float32)
        res_dc = w.edge_rasp_pct(dc_audio, sr=sr)
        assert res_dc <= 1.0


# ===========================================================================
# 2. KIỂM TRA HÀM trim_silence_np
# ===========================================================================

class TestTrimSilenceNpAdversarial:
    """Kiểm tra đối kháng tính liên tục, suy giảm hai đầu mút và bảo toàn âm vang."""

    @pytest.fixture
    def sample_rate(self) -> int:
        return 24000

    def test_endpoints_decay_to_zero_strictly(self, sample_rate: int):
        """Hai đầu mút bắt buộc phải suy giảm về 0.0 (Tukey raised-cosine)."""
        sr = sample_rate
        rng = np.random.default_rng(999)

        # Thử nghiệm trên nhiều loại tín hiệu bắt đầu/kết thúc đột ngột
        signals = [
            ("Cosine (bắt đầu tại đỉnh biên độ 0.8)", 0.8 * np.cos(2 * np.pi * 200 * np.linspace(0, 0.5, int(sr * 0.5)))),
            ("Square wave (xung vuông biên độ 0.5)", np.sign(np.sin(2 * np.pi * 150 * np.linspace(0, 0.5, int(sr * 0.5)))) * 0.5),
            ("Nhiễu ngẫu nhiên", rng.normal(0, 0.3, int(sr * 0.5))),
            ("Cắt cụt biên độ cố định", np.full(int(sr * 0.5), 0.6)),
        ]

        pad_pre = np.zeros(int(sr * 0.2), dtype=np.float32)
        pad_post = np.zeros(int(sr * 0.2), dtype=np.float32)

        for name, sig in signals:
            padded = np.concatenate([pad_pre, sig, pad_post]).astype(np.float32)
            trimmed = w.trim_silence_np(padded, sr=sr)
            assert trimmed.size > 0, f"Bị cắt sạch mất tín hiệu {name}"

            # Đầu mút đầu tiên phải đúng bằng 0.0
            assert trimmed[0] == 0.0, f"Đầu mút bắt đầu không bằng 0.0 ({name}): {trimmed[0]}"
            # Đầu mút cuối cùng phải gần như triệt tiêu hoàn toàn (|val| < 1e-4)
            assert abs(trimmed[-1]) < 1e-4, f"Đầu mút kết thúc giật biên độ ({name}): {trimmed[-1]}"

    def test_smooth_fade_curves_no_clicks(self, sample_rate: int):
        """Đảm bảo đường bao fade-in và fade-out biến thiên mượt mà, không có bước nhảy dốc."""
        sr = sample_rate
        sig = np.full(int(sr * 0.4), 0.8, dtype=np.float32)
        pad = np.zeros(int(sr * 0.1), dtype=np.float32)
        audio = np.concatenate([pad, sig, pad])

        trimmed = w.trim_silence_np(audio, sr=sr, fade_in_ms=12, fade_out_ms=18)
        assert trimmed.size > 0

        # Kiểm tra fade-in: tăng đơn điệu từ 0.0 lên giá trị ổn định
        fin_samples = int(sr * 0.012)
        ramp_in = trimmed[:fin_samples]
        diffs_in = np.diff(ramp_in)
        assert np.all(diffs_in >= -1e-6), "Fade-in không đơn điệu tăng mượt mà"

        # Kiểm tra fade-out: giảm đơn điệu về 0.0
        fout_samples = int(sr * 0.018)
        ramp_out = trimmed[-fout_samples:]
        diffs_out = np.diff(ramp_out)
        assert np.all(diffs_out <= 1e-6), "Fade-out không đơn điệu giảm mượt mà"

    def test_preserves_studio_reverb_tail(self, sample_rate: int):
        """Bảo toàn trọn vẹn âm vang Studio (đuôi phân rã hàm mũ)."""
        sr = sample_rate
        # Thoại 500ms + Đuôi âm vang 300ms (suy hao từ 0.5 xuống -44 dBFS)
        t_speech = np.arange(int(sr * 0.5)) / sr
        speech = 0.5 * np.sin(2 * np.pi * 300 * t_speech)

        t_reverb = np.arange(int(sr * 0.3)) / sr
        reverb = 0.5 * np.exp(-t_reverb * 15.0) * np.sin(2 * np.pi * 300 * t_reverb)

        pad = np.zeros(int(sr * 0.4))
        audio = np.concatenate([pad, speech, reverb, pad]).astype(np.float32)

        trimmed = w.trim_silence_np(audio, sr=sr, thresh_hold_db=-48.0, tail_keep_ms=35)
        trimmed_ms = trimmed.size * 1000 / sr
        assert trimmed_ms >= 800.0, f"Bị cắt mất đuôi âm vang: chỉ giữ được {trimmed_ms:.1f}ms / 800ms"

    def test_internal_pauses_preserved(self, sample_rate: int):
        """Khoảng lặng ngắt nghỉ giữa các từ bên trong câu không bị cắt nhầm."""
        sr = sample_rate
        t_word = np.arange(int(sr * 0.2)) / sr
        word1 = (0.5 * np.sin(2 * np.pi * 300 * t_word)).astype(np.float32)
        pause = np.zeros(int(sr * 0.25), dtype=np.float32)  # Nghỉ 250ms giữa 2 từ
        word2 = (0.5 * np.sin(2 * np.pi * 400 * t_word)).astype(np.float32)

        pad_edge = np.zeros(int(sr * 0.3), dtype=np.float32)
        audio = np.concatenate([pad_edge, word1, pause, word2, pad_edge])

        trimmed = w.trim_silence_np(audio, sr=sr)
        expected_min_ms = (0.2 + 0.25 + 0.2) * 1000  # 650ms
        trimmed_ms = trimmed.size * 1000 / sr
        assert trimmed_ms >= expected_min_ms, f"Khoảng lặng giữa câu bị cắt: {trimmed_ms}ms < {expected_min_ms}ms"

    def test_extreme_trim_inputs(self, sample_rate: int):
        """Xử lý an toàn mảng rỗng, mảng toàn 0, và mảng cực ngắn."""
        sr = sample_rate
        assert w.trim_silence_np(np.zeros(0, dtype=np.float32), sr=sr).size == 0
        assert w.trim_silence_np(np.zeros(sr, dtype=np.float32), sr=sr).size == 0
        short_silent = np.zeros(100, dtype=np.float32)
        assert w.trim_silence_np(short_silent, sr=sr).size == 0
        short_loud = np.full(100, 0.5, dtype=np.float32)
        assert w.trim_silence_np(short_loud, sr=sr).size == 100


# ===========================================================================
# 3. KIỂM TRA HÀM resolve_guidance_scale
# ===========================================================================

class TestResolveGuidanceScaleAdversarial:
    """Kiểm tra đối kháng ma trận Dynamic CFG và giá trị biên."""

    def test_short_cues_dynamic_cfg_strict_boundaries(self):
        """Câu siêu ngắn (<= 4 từ): guidance bắt buộc phải nằm trong dải an toàn 1.5 - 1.8."""
        for wc in [0, 1, 2, 3, 4]:
            assert w.resolve_guidance_scale(0.0, word_count=wc) == 1.5
            assert w.resolve_guidance_scale(0.349, word_count=wc) == 1.5
            assert w.resolve_guidance_scale(0.35, word_count=wc) == 1.6
            assert w.resolve_guidance_scale(0.5, word_count=wc) == 1.6
            assert w.resolve_guidance_scale(0.699, word_count=wc) == 1.6
            assert w.resolve_guidance_scale(0.70, word_count=wc) == 1.8
            assert w.resolve_guidance_scale(1.0, word_count=wc) == 1.8

    def test_normal_cues_and_none_backward_compatible(self):
        """Câu dài (> 4 từ) hoặc word_count=None: giữ nguyên 3 mức chuẩn 1.8 / 2.2 / 2.6."""
        for wc in [5, 6, 10, 50, None]:
            assert w.resolve_guidance_scale(0.0, word_count=wc) == 1.8
            assert w.resolve_guidance_scale(0.349, word_count=wc) == 1.8
            assert w.resolve_guidance_scale(0.35, word_count=wc) == 2.2
            assert w.resolve_guidance_scale(0.5, word_count=wc) == 2.2
            assert w.resolve_guidance_scale(0.699, word_count=wc) == 2.2
            assert w.resolve_guidance_scale(0.70, word_count=wc) == 2.6
            assert w.resolve_guidance_scale(1.0, word_count=wc) == 2.6

    def test_extreme_and_invalid_emotion_intensity(self):
        """Giá trị emotion_intensity âm hoặc vượt 1.0 được kẹp (clamp) an toàn."""
        assert w.resolve_guidance_scale(-100.0, word_count=2) == 1.5
        assert w.resolve_guidance_scale(-0.01, word_count=10) == 1.8
        assert w.resolve_guidance_scale(100.0, word_count=2) == 1.8
        assert w.resolve_guidance_scale(1.5, word_count=10) == 2.6


# ===========================================================================
# 4. TẤN CÔNG ĐỐI KHÁNG HÀM measure_edge_rasp_48k (colab_worker_v8_vieneu)
# ===========================================================================

class TestMeasureEdgeRasp48kAdversarial:
    """Tấn công đối kháng kiểm định tính đúng đắn và độ nhạy của measure_edge_rasp_48k."""

    @pytest.fixture
    def sample_rate(self) -> int:
        return 48000

    @pytest.fixture
    def clean_harmonic_speech(self, sample_rate: int) -> np.ndarray:
        """Tín hiệu giọng nói họa âm sạch F0=220Hz, F1=660Hz, F2=1320Hz ở 48kHz."""
        sr = sample_rate
        t = np.arange(int(sr * 1.0)) / sr
        f0 = 0.3 * np.sin(2 * np.pi * 220.0 * t)
        f1 = 0.2 * np.sin(2 * np.pi * 660.0 * t)
        f2 = 0.1 * np.sin(2 * np.pi * 1320.0 * t)
        return (f0 + f1 + f2).astype(np.float32)

    def test_measure_edge_rasp_48k_zeros_strictly_zero(self, sample_rate: int):
        """1. Mảng câm hoàn toàn (np.zeros) và sub-audible bắt buộc trả về chính xác 0.0%."""
        sr = sample_rate
        zero_lengths = [
            128,
            int(sr * 0.1),   # 100ms
            int(sr * 0.2),   # 200ms (đúng kích thước cửa sổ mép)
            int(sr * 0.5),   # 500ms
            sr,              # 1000ms
            sr * 5,          # 5000ms
        ]
        for sz in zero_lengths:
            z_f32 = np.zeros(sz, dtype=np.float32)
            assert v8.measure_edge_rasp_48k(z_f32, sr=sr) == 0.0, f"zeros_f32 size={sz} không bằng 0.0%"

            z_f64 = np.zeros(sz, dtype=np.float64)
            assert v8.measure_edge_rasp_48k(z_f64, sr=sr) == 0.0, f"zeros_f64 size={sz} không bằng 0.0%"

        # Tín hiệu sub-audible dưới ngưỡng nghe (-120 dBFS, RMS < 1e-4)
        sub_audible = np.full(sr, 1e-6, dtype=np.float32)
        assert v8.measure_edge_rasp_48k(sub_audible, sr=sr) == 0.0

    def test_measure_edge_rasp_48k_cushion_padding_clean(
        self, sample_rate: int, clean_harmonic_speech: np.ndarray
    ):
        """2. Audio sạch đệm khoảng lặng cushion >= 200ms bắt buộc đạt <= 1.0% (không false positive 70.84%)."""
        sr = sample_rate
        speech = clean_harmonic_speech

        # Thử nghiệm các mức đệm cushion từ 50ms đến 1000ms
        cushion_durations_ms = [50, 100, 150, 200, 250, 300, 500, 1000]
        for c_ms in cushion_durations_ms:
            pad = np.zeros(int(sr * c_ms / 1000), dtype=np.float32)
            audio_cushion = np.concatenate([pad, speech, pad])
            res = v8.measure_edge_rasp_48k(audio_cushion, sr=sr)
            assert isinstance(res, float)
            assert 0.0 <= res <= 1.0, f"Cushion {c_ms}ms bị phạt oan: {res:.2f}% > 1.0%"
            if c_ms >= 200:
                assert res == 0.0, f"Cushion >= 200ms ({c_ms}ms) không bằng 0.0%: {res:.6f}%"

        # Đệm lệch: Chỉ đệm mép đầu (mép cuối là âm thanh sạch kết thúc)
        pad_200 = np.zeros(int(sr * 0.2), dtype=np.float32)
        audio_lead_only = np.concatenate([pad_200, speech])
        assert v8.measure_edge_rasp_48k(audio_lead_only, sr=sr) <= 1.0

        # Đệm lệch: Chỉ đệm mép cuối (mép đầu là âm thanh sạch bắt đầu)
        audio_trail_only = np.concatenate([speech, pad_200])
        assert v8.measure_edge_rasp_48k(audio_trail_only, sr=sr) <= 1.0

    def test_measure_edge_rasp_48k_high_frequency_noise_injection_detected(
        self, sample_rate: int, clean_harmonic_speech: np.ndarray
    ):
        """3. Bơm nhiễu dải cao mép câu (>7000Hz) bắt buộc phát hiện chính xác > 1.0% (không false negative)."""
        sr = sample_rate
        speech = clean_harmonic_speech
        n_edge = int(sr * 0.20)  # Cửa sổ mép 200ms
        rng = np.random.default_rng(20261122)

        # 3.1. Nhiễu trắng dải rộng ở các mức biên độ từ nhỏ đến lớn (std từ 0.05 đến 0.4)
        for std in [0.05, 0.1, 0.2, 0.35]:
            # Nhiễu mép đầu
            noisy_lead = speech.copy()
            noisy_lead[:n_edge] += rng.normal(0, std, n_edge).astype(np.float32)
            res_lead = v8.measure_edge_rasp_48k(noisy_lead, sr=sr)
            assert res_lead > 1.0, f"Bỏ sót nhiễu mép đầu std={std}: {res_lead:.2f}% <= 1.0%"

            # Nhiễu mép cuối
            noisy_trail = speech.copy()
            noisy_trail[-n_edge:] += rng.normal(0, std, n_edge).astype(np.float32)
            res_trail = v8.measure_edge_rasp_48k(noisy_trail, sr=sr)
            assert res_trail > 1.0, f"Bỏ sót nhiễu mép cuối std={std}: {res_trail:.2f}% <= 1.0%"

        # 3.2. Nhiễu thuần dải cao High-Pass (> 7000Hz)
        noise_raw = rng.normal(0, 0.15, n_edge).astype(np.float32)
        fft_hp = np.fft.rfft(noise_raw)
        freqs_hp = np.fft.rfftfreq(n_edge, 1.0 / sr)
        fft_hp[freqs_hp < 7000] = 0.0
        hp_noise = np.fft.irfft(fft_hp, n=n_edge).astype(np.float32)

        noisy_hp = speech.copy()
        noisy_hp[-n_edge:] += hp_noise
        res_hp = v8.measure_edge_rasp_48k(noisy_hp, sr=sr)
        assert res_hp > 1.0, f"Bỏ sót nhiễu thuần dải cao >7kHz mép cuối: {res_hp:.2f}% <= 1.0%"

        # 3.3. Tần số đơn cao tần mép câu (8kHz, 10kHz, 16kHz, 22kHz)
        t_edge = np.arange(n_edge) / sr
        for freq in [8000, 10000, 16000, 22000]:
            tone = (0.15 * np.sin(2 * np.pi * freq * t_edge)).astype(np.float32)
            audio_tone = speech.copy()
            audio_tone[:n_edge] += tone
            res_tone = v8.measure_edge_rasp_48k(audio_tone, sr=sr)
            assert res_tone > 1.0, f"Bỏ sót đơn âm cao tần {freq}Hz mép đầu: {res_tone:.2f}% <= 1.0%"

    def test_measure_edge_rasp_48k_boundary_and_dtype_robustness(
        self, sample_rate: int, clean_harmonic_speech: np.ndarray
    ):
        """4. Tính bền vững trước dữ liệu cực trị, dtype, kích thước biên và giá trị NaN/Inf."""
        sr = sample_rate
        speech = clean_harmonic_speech

        # Mảng rỗng và mảng < 128 mẫu
        assert v8.measure_edge_rasp_48k(np.array([], dtype=np.float32), sr=sr) == 0.0
        for sz in [1, 15, 64, 127]:
            assert v8.measure_edge_rasp_48k(np.ones(sz, dtype=np.float32) * 0.2, sr=sr) == 0.0

        # Kích thước quanh ngưỡng 2*n (n = int(sr * 0.2) = 9600 mẫu, 2*n = 19200)
        n = int(sr * 0.2)
        for sz in [n - 1, n, n + 1, 2 * n - 1, 2 * n, 2 * n + 1]:
            t_buf = np.arange(sz) / sr
            buf = (0.25 * np.sin(2 * np.pi * 300 * t_buf)).astype(np.float32)
            res_buf = v8.measure_edge_rasp_48k(buf, sr=sr)
            assert 0.0 <= res_buf <= 1.0

        # Định dạng 2D: (1, N) và (N, 1)
        res_row = v8.measure_edge_rasp_48k(speech.reshape(1, -1), sr=sr)
        res_col = v8.measure_edge_rasp_48k(speech.reshape(-1, 1), sr=sr)
        assert res_row <= 1.0
        assert res_col <= 1.0

        # Kiểu dữ liệu int16
        speech_i16 = (speech * 32767).astype(np.int16)
        assert v8.measure_edge_rasp_48k(speech_i16, sr=sr) <= 1.0

        # Chứa NaN / Inf
        nan_arr = np.full(1000, np.nan, dtype=np.float32)
        inf_arr = np.full(1000, np.inf, dtype=np.float32)
        assert v8.measure_edge_rasp_48k(nan_arr, sr=sr) == 0.0
        assert v8.measure_edge_rasp_48k(inf_arr, sr=sr) == 0.0

