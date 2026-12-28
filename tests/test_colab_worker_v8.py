"""Unit tests for Colab Worker v8 Dynamic Reference resolution."""

from pathlib import Path

from thuyet_minh.colab_worker_v8_vieneu import resolve_vieneu_dynamic_ref


def test_resolve_vieneu_dynamic_ref_exact_match(tmp_path: Path):
    actor_dir = tmp_path / "fenrir"
    actor_dir.mkdir()
    angry_wav = actor_dir / "angry.wav"
    angry_wav.touch()
    normal_wav = actor_dir / "normal.wav"
    normal_wav.touch()

    ref = resolve_vieneu_dynamic_ref(tmp_path, "fenrir", "angry")
    assert ref == angry_wav


def test_resolve_vieneu_dynamic_ref_fallback_to_normal(tmp_path: Path):
    actor_dir = tmp_path / "fenrir"
    actor_dir.mkdir()
    normal_wav = actor_dir / "normal.wav"
    normal_wav.touch()

    ref = resolve_vieneu_dynamic_ref(tmp_path, "fenrir", "sad")
    assert ref == normal_wav


def test_resolve_vieneu_dynamic_ref_none_dir():
    assert resolve_vieneu_dynamic_ref(None, "fenrir", "normal") is None


def test_resolve_vieneu_dynamic_ref_unknown_actor(tmp_path: Path):
    actor_dir = tmp_path / "fenrir"
    actor_dir.mkdir()
    normal_wav = actor_dir / "normal.wav"
    normal_wav.touch()

    ref = resolve_vieneu_dynamic_ref(tmp_path, "nonexistent_actor", "normal")
    assert ref is None


def test_ensure_dynamic_voice_bank_already_ready(tmp_path: Path):
    from thuyet_minh.colab_worker_v8_vieneu import ensure_dynamic_voice_bank

    bank_dir = tmp_path / "dynamic_bank"
    bank_dir.mkdir()
    (bank_dir / ".ready").write_text("ok")

    res = ensure_dynamic_voice_bank(tmp_path, {})
    assert res == bank_dir


def _make_dummy_wav(path: Path, dur_sec: float = 1.0, sr: int = 48000, val: int = 2000):
    import wave

    import numpy as np
    samples = (np.ones(int(dur_sec * sr), dtype=np.int16) * val)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_get_audio_duration_ms(tmp_path: Path):
    from thuyet_minh.colab_worker_v8_vieneu import get_audio_duration_ms

    wav = tmp_path / "test_500ms.wav"
    _make_dummy_wav(wav, dur_sec=0.5)
    assert get_audio_duration_ms(wav) == 500
    assert get_audio_duration_ms(tmp_path / "nonexistent.wav") == 0


def test_create_sample_accurate_timeline_48k_zero_drift(tmp_path: Path):
    import wave

    import numpy as np

    from thuyet_minh.colab_worker_v8_vieneu import create_sample_accurate_timeline_48k

    clip1 = tmp_path / "clip1.wav"
    clip2 = tmp_path / "clip2.wav"
    _make_dummy_wav(clip1, dur_sec=0.4, val=1000)
    _make_dummy_wav(clip2, dur_sec=0.4, val=3000)

    out_wav = tmp_path / "timeline.wav"
    placed = [(1000, clip1), (2000, clip2)]
    create_sample_accurate_timeline_48k(placed, out_wav, total_ms=3000)

    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 48000
        assert wf.getnchannels() == 1
        raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16)

    # 0 -> 1000ms: phải là khoảng lặng hoàn toàn (silence = 0)
    assert np.all(arr[: 1000 * 48] == 0)
    # 1000ms -> 1400ms: phải là clip 1 (val = 1000)
    assert np.all(arr[1000 * 48 : 1400 * 48] == 1000)
    # 1400ms -> 2000ms: khoảng lặng giữa 2 câu
    assert np.all(arr[1400 * 48 : 2000 * 48] == 0)
    # 2000ms -> 2400ms: clip 2 (val = 3000)
    assert np.all(arr[2000 * 48 : 2400 * 48] == 3000)


def test_trim_and_fit_clip_vieneu_speedup(tmp_path: Path):
    from thuyet_minh.colab_worker_v8_vieneu import (
        get_audio_duration_ms,
        trim_and_fit_clip_vieneu,
    )

    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    _make_dummy_wav(in_wav, dur_sec=2.0)

    # target_slot là 1000ms (1.0s), input là 2000ms (2.0s) -> phải tự động tăng tốc
    new_dur = trim_and_fit_clip_vieneu(in_wav, out_wav, target_slot_ms=1000, max_speed=1.35)
    assert out_wav.is_file()
    assert new_dur < 2000
    assert get_audio_duration_ms(out_wav) == new_dur


def test_cushion_short_text_vieneu():
    """Kiểm tra đệm khoảng lặng cho câu siêu ngắn 1-4 từ trong worker v8."""
    from thuyet_minh.colab_worker_v8_vieneu import cushion_short_text_vieneu

    assert cushion_short_text_vieneu("Ừ.") == "... Ừ. ..."
    assert cushion_short_text_vieneu("Đi thôi.") == "... Đi thôi. ..."
    assert cushion_short_text_vieneu("Cứu tôi với!") == "... Cứu tôi với! ..."
    assert cushion_short_text_vieneu("Tôi hiểu rồi nhé.") == "... Tôi hiểu rồi nhé. ..."
    # Câu 5 từ trở lên: không đệm
    assert cushion_short_text_vieneu("Chúng ta cùng đi về nhà.") == "Chúng ta cùng đi về nhà."
    # Giữ nguyên nếu đã có sẵn chấm lửng
    assert cushion_short_text_vieneu("... Chờ đã ...") == "... Chờ đã ..."
    # Câu có thẻ cảm xúc
    assert cushion_short_text_vieneu("[cười] Này!") == "... [cười] Này! ..."
    assert cushion_short_text_vieneu("[thở dài] Chán quá đi!") == "... [thở dài] Chán quá đi! ..."


def test_short_dialogue_word_count_filtering():
    """Kiểm tra đếm từ cho câu thoại ngắn không bị tính nhầm thẻ và dấu chấm lửng."""
    import re

    for text, expected_count in [
        ("Này!", 1),
        ("... Này! ...", 1),
        ("... Cứu tôi với! ...", 3),
        ("... Đi mau kẻo muộn! ...", 4),
        ("[cười] ... Cứu tôi với! ...", 3),
        ("[thở dài] Đi thôi nào!", 3),
        ("Ai bảo các cậu đến đây?", 6),
    ]:
        words = re.sub(r"\[[^\]]+\]|\.{2,}", " ", text).split()
        assert len(words) == expected_count


def test_build_vieneu_text_prompt_with_nonverbal_cue():
    """Kiểm tra ánh xạ thẻ cảm xúc và chèn nonverbal_cue cho worker v8."""
    from thuyet_minh.colab_worker_v8_vieneu import (
        build_vieneu_text_prompt,
        normalize_for_vieneu,
    )

    assert normalize_for_vieneu("[laugh] Xin chào") == "[cười] Xin chào"
    assert normalize_for_vieneu("[sigh] Thôi xong") == "[thở dài] Thôi xong"
    assert build_vieneu_text_prompt("Xin chào", "[cười]") == "[cười] Xin chào"
    assert build_vieneu_text_prompt("Xin chào", "[laugh]") == "[cười] Xin chào"
    assert build_vieneu_text_prompt("[cười] Xin chào", "[cười]") == "[cười] Xin chào"
    assert build_vieneu_text_prompt("", None) == ""


def test_trim_studio_48k_np_preserves_reverb_and_fades():
    """Kiểm tra trim_studio_48k_np bảo toàn đuôi âm vang và áp dụng micro-fade ở 48kHz."""
    import numpy as np

    from thuyet_minh.colab_worker_v8_vieneu import trim_studio_48k_np

    sr = 48000
    # Tạo tín hiệu xung có phần thân 200ms và đuôi suy hao 100ms
    t_body = np.arange(int(sr * 0.20)) / sr
    body = 0.5 * np.sin(2 * np.pi * 440 * t_body)
    t_decay = np.arange(int(sr * 0.10)) / sr
    decay = 0.5 * np.exp(-t_decay * 20.0) * np.sin(2 * np.pi * 440 * t_decay)
    silence_pre = np.zeros(int(sr * 0.10))
    silence_post = np.zeros(int(sr * 0.20))
    audio = np.concatenate([silence_pre, body, decay, silence_post]).astype(np.float32)

    trimmed = trim_studio_48k_np(audio, sr=sr, lead_keep_ms=40, tail_keep_ms=120, fade_ms=15)
    assert trimmed.size > 0
    # Mẫu đầu và mẫu cuối xấp xỉ 0 do linear fade ramp
    assert abs(trimmed[0]) < 1e-4
    assert abs(trimmed[-1]) < 1e-4
    # Độ dài sau cắt phải giữ tối thiểu phần thân + đuôi decay (0.3s = 14400 samples)
    assert trimmed.size >= int(sr * 0.30)


def test_measure_edge_rasp_48k_synthetic():
    """Kiểm tra hàm đo measure_edge_rasp_48k với tín hiệu chuẩn và tín hiệu rè nhân tạo."""
    import numpy as np

    from thuyet_minh.colab_worker_v8_vieneu import measure_edge_rasp_48k

    sr = 48000
    t = np.arange(int(sr * 0.5)) / sr
    clean = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    # Tín hiệu sạch: energy >7kHz gần như bằng 0
    assert measure_edge_rasp_48k(clean, sr=sr) <= 1.0

    # Bơm nhiễu dải cao ở mép đuôi
    rng = np.random.default_rng(2026)
    noisy = clean.copy()
    n_edge = int(sr * 0.20)
    noisy[-n_edge:] += rng.normal(0, 0.3, n_edge).astype(np.float32)
    assert measure_edge_rasp_48k(noisy, sr=sr) > 1.0


def test_measure_edge_rasp_48k_silence_returns_zero():
    """Kiểm tra measure_edge_rasp_48k trả về chính xác 0.0% khi đo mảng hoàn toàn câm."""
    import numpy as np

    from thuyet_minh.colab_worker_v8_vieneu import measure_edge_rasp_48k

    sr = 48000

    # 1. Mảng câm 1 giây (48000 mẫu float32)
    zeros_1s = np.zeros(sr, dtype=np.float32)
    assert measure_edge_rasp_48k(zeros_1s, sr=sr) == 0.0

    # 2. Mảng câm đúng bằng kích thước cửa sổ mép 200ms (9600 mẫu)
    zeros_200ms = np.zeros(int(sr * 0.2), dtype=np.float32)
    assert measure_edge_rasp_48k(zeros_200ms, sr=sr) == 0.0

    # 3. Mảng câm 500ms (24000 mẫu)
    zeros_500ms = np.zeros(int(sr * 0.5), dtype=np.float32)
    assert measure_edge_rasp_48k(zeros_500ms, sr=sr) == 0.0

    # 4. Mảng câm kiểu float64
    zeros_f64 = np.zeros(sr, dtype=np.float64)
    assert measure_edge_rasp_48k(zeros_f64, sr=sr) == 0.0

    # 5. Tín hiệu cực nhỏ dưới ngưỡng nghe (-120 dBFS, RMS < 1e-4)
    sub_audible = np.full(sr, 1e-6, dtype=np.float32)
    assert measure_edge_rasp_48k(sub_audible, sr=sr) == 0.0


def test_measure_edge_rasp_48k_padded_silence_speech():
    """Kiểm tra âm thanh sạch có đệm khoảng lặng đầu/đuôi không bị phạt rè oan (<= 1.0%)."""
    import numpy as np

    from thuyet_minh.colab_worker_v8_vieneu import measure_edge_rasp_48k

    sr = 48000
    dur_speech = 1.0
    t_sp = np.arange(int(sr * dur_speech), dtype=np.float32) / sr
    speech = (0.3 * np.sin(2 * np.pi * 440.0 * t_sp)).astype(np.float32)

    pad_pre = np.zeros(int(sr * 0.5), dtype=np.float32)
    pad_post = np.zeros(int(sr * 0.5), dtype=np.float32)

    # 1. Đệm khoảng lặng cả đầu và cuối 500ms (mép 200ms hoàn toàn là silence)
    audio_padded = np.concatenate([pad_pre, speech, pad_post])
    rasp_padded = measure_edge_rasp_48k(audio_padded, sr=sr)
    assert isinstance(rasp_padded, float)
    assert 0.0 <= rasp_padded <= 1.0

    # 2. Đệm lệch mép đầu (mép cuối là sóng sin 440Hz sạch)
    audio_lead_pad = np.concatenate([pad_pre, speech])
    assert measure_edge_rasp_48k(audio_lead_pad, sr=sr) <= 1.0

    # 3. Đệm lệch mép cuối (mép đầu là sóng sin 440Hz sạch)
    audio_trail_pad = np.concatenate([speech, pad_post])
    assert measure_edge_rasp_48k(audio_trail_pad, sr=sr) <= 1.0

    # 4. Đệm ngắn 50ms (< 200ms cửa sổ mép câu)
    pad_50ms = np.zeros(int(sr * 0.05), dtype=np.float32)
    audio_short_pad = np.concatenate([pad_50ms, speech, pad_50ms])
    assert measure_edge_rasp_48k(audio_short_pad, sr=sr) <= 1.0

    # 5. Mảng lớn 5 phút (14.4 triệu mẫu) có đệm 2s đầu và 3s cuối
    large_audio = np.zeros(sr * 300, dtype=np.float32)
    large_audio[sr * 2 : sr * 297] = 0.3 * np.sin(2 * np.pi * 440.0 * np.arange(sr * 295) / sr)
    assert 0.0 <= measure_edge_rasp_48k(large_audio, sr=sr) <= 1.0


def test_measure_edge_rasp_48k_boundary_extremes():
    """Kiểm tra các trường hợp biên cực trị (mảng rỗng, siêu ngắn, DC offset, NaN)."""
    import numpy as np

    from thuyet_minh.colab_worker_v8_vieneu import measure_edge_rasp_48k

    sr = 48000

    # 1. Mảng rỗng 0 mẫu
    empty = np.array([], dtype=np.float32)
    assert measure_edge_rasp_48k(empty, sr=sr) == 0.0

    # 2. Mảng siêu ngắn (< 128 mẫu)
    for sz in (1, 10, 16, 63, 64, 127):
        tiny = np.ones(sz, dtype=np.float32) * 0.1
        res = measure_edge_rasp_48k(tiny, sr=sr)
        assert isinstance(res, float)
        assert res == 0.0

    # 3. Mảng quanh ngưỡng FFT 128 mẫu
    for sz in (128, 129, 256, 512):
        t_edge = np.arange(sz, dtype=np.float32) / sr
        edge_buf = (0.3 * np.sin(2 * np.pi * 440.0 * t_edge)).astype(np.float32)
        res = measure_edge_rasp_48k(edge_buf, sr=sr)
        assert isinstance(res, float)
        assert 0.0 <= res <= 1.0

    # 4. Tín hiệu DC Offset lớn (0.95 biên độ tĩnh)
    dc = np.ones(sr, dtype=np.float32) * 0.95
    res_dc = measure_edge_rasp_48k(dc, sr=sr)
    assert isinstance(res_dc, float)
    assert 0.0 <= res_dc <= 1.0
    assert not np.isnan(res_dc)

    # 5. Dữ liệu bất thường NaN và Inf
    nan_buf = np.full(1000, np.nan, dtype=np.float32)
    assert measure_edge_rasp_48k(nan_buf, sr=sr) == 0.0

    inf_buf = np.full(1000, np.inf, dtype=np.float32)
    assert measure_edge_rasp_48k(inf_buf, sr=sr) == 0.0


def test_vieneu_voice_map_presets():
    """Kiểm tra đồng bộ danh mục giọng đọc chuẩn: Nam Minh, Hoài My, Trúc Ly, vùng miền và ensemble."""
    from thuyet_minh.colab_worker_v8_vieneu import (
        VIENEU_NATIVE_VOICES,
        VIENEU_VOICE_MAP,
    )

    # 1. Giọng phát thanh viên chuẩn / Edge TTS legacy mapping
    assert VIENEU_VOICE_MAP["nam minh"] == "Minh Quân"
    assert VIENEU_VOICE_MAP["vi-vn-namminhneural"] == "Minh Quân"
    assert VIENEU_VOICE_MAP["hoài my"] == "Mai Anh"
    assert VIENEU_VOICE_MAP["vi-vn-hoaimyneural"] == "Mai Anh"
    assert VIENEU_VOICE_MAP["trúc ly"] == "Trúc Ly"
    assert VIENEU_VOICE_MAP["ly"] == "Trúc Ly"

    # 2. 12 diễn viên ensemble
    for actor_id, expected_native in [
        ("fenrir", "Mạnh Dũng"),
        ("enceladus", "Minh Quân"),
        ("charon", "Thái Sơn"),
        ("orus", "Hải Đăng"),
        ("umbriel", "Đức Trí"),
        ("algieba", "Đức Trí"),
        ("kore", "Thùy Dung"),
        ("callirrhoe", "Mỹ Duyên"),
        ("leda", "Mai Anh"),
        ("aoede", "Trúc Ly"),
        ("autonoe", "Ngọc Huyền"),
    ]:
        assert VIENEU_VOICE_MAP[actor_id] == expected_native
        assert expected_native in VIENEU_NATIVE_VOICES

    # 3. Giọng vùng miền & độ tuổi đặc thù
    assert VIENEU_VOICE_MAP["nam_bac"] == "Hải Đăng"
    assert VIENEU_VOICE_MAP["nu_bac"] == "Mai Anh"
    assert VIENEU_VOICE_MAP["bac_trung_nien"] == "Hải Đăng"
    assert VIENEU_VOICE_MAP["nam_trung"] == "Thái Sơn"
    assert VIENEU_VOICE_MAP["nu_trung"] == "Thùy Dung"
    assert VIENEU_VOICE_MAP["hue_nam"] == "Thái Sơn"
    assert VIENEU_VOICE_MAP["hue_nu"] == "Thùy Dung"
    assert VIENEU_VOICE_MAP["nam_nam"] == "Anh Khôi"
    assert VIENEU_VOICE_MAP["nu_nam"] == "Trúc Ly"
    assert VIENEU_VOICE_MAP["nam_tre"] == "Anh Khôi"
    assert VIENEU_VOICE_MAP["nam_trung_nien"] == "Mạnh Dũng"

    # 4. Preset mặc định & snake_case studio
    assert VIENEU_VOICE_MAP["preset_vi_female"] == "Trúc Ly"
    assert VIENEU_VOICE_MAP["preset_vi_male"] == "Hải Đăng"
    assert VIENEU_VOICE_MAP["nam_minh"] == "Minh Quân"
    assert VIENEU_VOICE_MAP["hoai_my"] == "Mai Anh"
    assert VIENEU_VOICE_MAP["truc_ly"] == "Trúc Ly"
    assert VIENEU_VOICE_MAP["hai_dang"] == "Hải Đăng"
    assert VIENEU_VOICE_MAP["minh_quan"] == "Minh Quân"
    assert VIENEU_VOICE_MAP["anh_khoi"] == "Anh Khôi"
    assert VIENEU_VOICE_MAP["thanh_nien_1"] == "Anh Khôi"
    assert VIENEU_VOICE_MAP["phu_nu_1"] == "Mai Anh"
    assert VIENEU_VOICE_MAP["narrator_male"] == "Minh Quân"
    assert VIENEU_VOICE_MAP["narrator_female"] == "Trúc Ly"



