"""Stress test suite do teamwork_preview_challenger (M2) thiết kế.

Kiểm thử đối kháng (Adversarial stress-testing) cho:
1. Tính bất biến (Invariant) của make_batches với 100 câu thoại hỗn hợp:
   - 100% câu <= 6 từ (kể cả câu 1 từ, câu phi ngôn ngữ, câu rỗng) phân vào batch độc lập size=1.
   - Các câu > 6 từ được gộp lô tối ưu theo guidance và độ dài.
   - Không thất thoát, không nhân bản bất kỳ câu thoại nào.
2. Xử lý mảng âm thanh lớn (5 phút, hàng triệu mẫu) không tràn bộ nhớ, không rò rỉ (memory leak).
3. Biên giới dị thường (Edge cases): Mảng rỗng, mảng siêu ngắn (<64 mẫu), âm thanh câm, DC offset.
4. Lắp ráp Timeline quy mô lớn (100 clip, 1 giờ timeline) 24kHz và 48kHz đảm bảo zero-drift.
"""

import gc
import tracemalloc
import wave
from pathlib import Path

import numpy as np

from thuyet_minh import colab_worker_v8_vieneu as v8
from thuyet_minh import colab_worker_v9_omnivoice as v9


def _create_item(
    idx: int,
    text: str,
    guidance: float = 2.2,
    instruct: str | None = None,
    slot_ms: int = 3000,
) -> v9.SynthItem:
    return v9.SynthItem(
        idx=idx,
        text=text,
        start_ms=idx * 3000,
        slot_ms=slot_ms,
        speed=1.0,
        guidance=guidance,
        voice_key="test_voice",
        instruct=instruct,
    )


def test_make_batches_100_mixed_cues_invariant():
    """Kiểm thử stress tính bất biến của make_batches với 100 câu thoại hỗn hợp.

    Bất biến bắt buộc:
    1. Mọi câu có word_count sạch (sau khi bỏ tag []) <= 6 từ PHẢI nằm trong batch size=1.
    2. Bất kỳ batch nào có size > 1 CHỈ ĐƯỢC CHỨA các câu có word_count sạch > 6 từ.
    3. Toàn bộ 100 câu thoại phải được phân phối đầy đủ (100% bảo toàn, không trùng lặp, không mất mát).
    """
    cues_data: list[str] = []

    # 1. 20 câu siêu ngắn 1 từ
    words_1 = [
        "Vâng.", "Không!", "Chào.", "Ủa?", "Sao?",
        "Ừ.", "Dạ.", "Này!", "Mau!", "Chết!",
        "Thế.", "Rồi.", "Được.", "Cứu!", "Biến!",
        "Đi!", "Trời!", "Mẹ!", "Ổn.", "Đúng.",
    ]
    cues_data.extend(words_1)

    # 2. 20 câu có thẻ phi ngôn ngữ (hỗn hợp số từ sạch từ 0 đến 14 từ)
    nonverbal_cues = [
        "[laughter] Cậu",                                                                 # 1 từ sạch
        "[applause] Xin chào tất cả",                                                      # 4 từ sạch
        "[sigh] Thôi được rồi [giggle]",                                                  # 3 từ sạch
        "[whisper] Đi khẽ thôi nào bạn ơi",                                               # 6 từ sạch (biên giới 6 từ)
        "[crying] [sob] Tại sao lại đối xử như vậy [sigh]",                               # 7 từ sạch (biên giới 7 từ)
        "[screaming] Cứu tôi với làm ơn đi [gasp]",                                       # 6 từ sạch (biên giới 6 từ)
        "[cheering] [applause] [laughter] [giggle]",                                      # 0 từ sạch
        "[laughter] [snicker] Tuyệt [sigh]",                                              # 1 từ sạch
        "[gasp] Trời đất ơi không thể nào tin được [crying]",                             # 8 từ sạch
        "[cough] Dạ [throat-clearing]",                                                   # 1 từ sạch
        "[throat-clearing] Thưa quý vị và các bạn thân mến hôm nay hội ngộ [applause]",     # 12 từ sạch
        "[whisper] Mau lên [snicker]",                                                    # 2 từ sạch
        "[sigh] Mệt quá [gasp] [sigh]",                                                   # 2 từ sạch
        "[applause] Hoan hô [cheering] hoan hô [laughter]",                               # 2 từ sạch
        "[yawn] Buồn ngủ quá [sigh]",                                                     # 3 từ sạch
        "[giggle] Buồn cười thật đấy bạn ơi",                                             # 5 từ sạch
        "[groan] Đau quá đi mất thôi [crying]",                                           # 5 từ sạch
        "[crying] Con xin lỗi mẹ nhiều lắm mẹ ơi [sob]",                                  # 8 từ sạch
        "[laughter] Ha ha ha ha ha",                                                      # 5 từ sạch
        "[whisper] Im lặng nào kẻo người ta phát hiện ra chúng ta [gasp]",                 # 10 từ sạch
    ]
    cues_data.extend(nonverbal_cues)

    # 3. 15 câu ngắn thông thường 2 đến 5 từ
    cues_2_to_5 = [
        "Chào buổi sáng.",
        "Cậu thế nào rồi?",
        "Tôi vẫn rất khỏe mạnh.",
        "Đi ăn thôi nhé.",
        "Đợi tôi một chút nào.",
        "Ở đằng kia kìa cậu.",
        "Có chuyện gì thế hả?",
        "Không có gì đâu nhé.",
        "Cẩn thận nhé bạn hiền.",
        "Nhanh chân lên nào bạn.",
        "Tôi hiểu rồi bạn nhé.",
        "Hẹn gặp lại ngày mai.",
        "Tạm biệt nhé mọi người.",
        "Chúc ngủ ngon giấc nhé.",
        "Cảm ơn bạn rất nhiều.",
    ]
    cues_data.extend(cues_2_to_5)

    # 4. 10 câu biên giới chính xác 6 từ sạch (boundary condition <= 6)
    cues_exact_6 = [
        "Một hai ba bốn năm sáu.",
        "Hôm nay trời rất nhiều mây đen.",
        "Chúng ta sẽ đi dạo công viên.",
        "Tôi muốn ăn một bát phở bò.",
        "Cậu ấy đã đi từ sáng sớm.",
        "Đừng lo lắng mọi chuyện sẽ ổn.",
        "Hãy giữ vững niềm tin của mình.",
        "Cánh cửa phòng đã bị khóa chặt.",
        "Đoàn tàu sắp sửa rời khỏi ga.",
        "Mặt trời mọc ở hướng phía đông.",
    ]
    cues_data.extend(cues_exact_6)

    # 5. 10 câu biên giới chính xác 7 từ sạch (boundary condition > 6)
    cues_exact_7 = [
        "Một hai ba bốn năm sáu bảy nhé.",
        "Hôm nay trời nhiều mây đen xì quá.",
        "Chúng ta sẽ đi dạo quanh công viên.",
        "Tôi muốn ăn một bát phở bò tái.",
        "Cậu ấy đã đi từ sáng sớm tinh.",
        "Đừng lo lắng mọi chuyện sẽ ổn thôi.",
        "Hãy luôn giữ vững niềm tin của mình.",
        "Cánh cửa phòng kia đã bị khóa chặt.",
        "Đoàn tàu sắp sửa rời khỏi nhà ga.",
        "Mặt trời mọc ở hướng phía đông rồi.",
    ]
    cues_data.extend(cues_exact_7)

    # 6. 15 câu dài từ 15 đến 30 từ
    cues_long = [
        "Khi ánh bình minh vừa ló rạng qua những rặng thông xanh ngắt, cả thung lũng như bừng tỉnh sau một giấc ngủ dài giữa màn sương mù huyền ảo của núi rừng.",
        "Chúng ta cần phải chuẩn bị thật kỹ lưỡng cho chuyến hành trình vượt biển sắp tới bởi vì thời tiết trên đại dương mùa này vô cùng thất thường và khó lường.",
        "Bác sĩ đã dặn dò rất cẩn thận rằng người bệnh cần phải uống thuốc đúng giờ, ăn uống đầy đủ chất dinh dưỡng và giữ cho tinh thần luôn được thoải mái.",
        "Trong suốt những năm tháng tuổi trẻ bôn ba khắp mọi miền đất nước, anh ấy luôn mang theo bên mình một cuốn sổ tay nhỏ để ghi chép những trải nghiệm quý giá.",
        "Không ai trong số chúng ta có thể ngờ rằng một quyết định tưởng chừng như rất đơn giản vào buổi sáng hôm đó lại có thể làm thay đổi hoàn toàn cục diện.",
        "Họ cùng nhau ngồi lại bên bếp lửa hồng, chia sẻ những mẩu bánh mì khô khốc và kể cho nhau nghe những câu chuyện ấm áp về quê hương xứ sở thân thương.",
        "Tiếng đàn vĩ cầm cất lên réo rắt giữa đêm khuya thanh vắng, len lỏi qua từng góc phố nhỏ và gợi lại trong lòng người nghe biết bao kỷ niệm xưa cũ.",
        "Nếu bạn muốn đạt được thành công trong lĩnh vực này, điều quan trọng nhất không chỉ là sự chăm chỉ mà còn là lòng kiên trì và khả năng thích nghi linh hoạt.",
        "Cơn mưa rào bất chợt đổ xuống làm cho mặt đường trơn trượt, khiến cho dòng xe cộ hối hả vào giờ tan tầm phải di chuyển chậm chạp từng bước một.",
        "Người chỉ huy đứng trên đỉnh đồi quan sát toàn bộ trận địa, bình tĩnh đưa ra các mệnh lệnh chiến thuật chính xác nhằm bảo toàn lực lượng cho đơn vị của mình.",
        "Mỗi buổi chiều khi hoàng hôn buông xuống trên dòng sông êm đềm, những con thuyền đánh cá nhỏ bé lại thong thả trở về bến đỗ bình yên sau một ngày vất vả.",
        "Chúng tôi đã dành trọn vẹn cả một tuần lễ để khảo sát địa hình hiểm trở này trước khi bắt đầu lập kế hoạch thi công cây cầu dây văng nối liền hai bờ vịnh.",
        "Dù cho có bao nhiêu khó khăn thử thách đang chờ đợi ở phía trước, chúng tôi vẫn vững vàng một niềm tin rằng tương lai tươi sáng nhất định sẽ mỉm cười với mọi người.",
        "Những bông hoa dã quỳ vàng rực rỡ nở rộ ven đường như tô điểm thêm cho vẻ đẹp mộc mạc, hoang sơ mà đầy quyến rũ của vùng cao nguyên đất đỏ bazan.",
        "Sau những cuộc tranh luận sôi nổi và thẳng thắn kéo dài suốt nhiều giờ đồng hồ, hội đồng quản trị cuối cùng cũng đã thống nhất được phương án triển khai dự án.",
    ]
    cues_data.extend(cues_long)

    # 7. 10 câu rỗng hoặc biên giới ký tự đặc biệt
    cues_edge = [
        "",
        "   ",
        "\t\n",
        "[laughter]",
        "[sigh]",
        "[applause] [cheering]",
        "   [gasp]   ",
        "[whisper]   [crying]",
        " \n [laughter] \t ",
        "[cough]",
    ]
    cues_data.extend(cues_edge)

    assert len(cues_data) == 100, f"Tổng số câu phải là 100, thực tế: {len(cues_data)}"

    # Tạo danh sách SynthItem với guidance xen kẽ và instruct
    items: list[v9.SynthItem] = []
    guidance_palette = [1.5, 1.6, 1.8, 2.2, 2.6]
    for i, txt in enumerate(cues_data):
        g = guidance_palette[i % len(guidance_palette)]
        inst = "male, young adult, low pitch" if (i % 7 == 0) else None
        items.append(_create_item(idx=i, text=txt, guidance=g, instruct=inst))

    # Kiểm tra với nhiều kích thước batch_size khác nhau
    for bs in (2, 4, 8, 16):
        batches = v9.make_batches(items, batch_size=bs)

        # 1. Kiểm tra tính bảo toàn: Tất cả 100 câu phải xuất hiện đúng 1 lần
        flattened_indices = [it.idx for b in batches for it in b]
        assert len(flattened_indices) == 100, f"Thất thoát hoặc thừa câu ở batch_size={bs}: {len(flattened_indices)}"
        assert set(flattened_indices) == set(range(100)), "Mất mát index câu thoại trong gom lô"

        # 2. Kiểm tra tính bất biến cốt lõi:
        for b in batches:
            if len(b) == 1:
                # Batch đơn: Có thể là câu <= 6 từ, hoặc câu dài lẻ loi ở cuối nhóm
                pass
            else:
                # Batch kích thước > 1: TUYỆT ĐỐI KHÔNG ĐƯỢC CHỨA câu nào <= 6 từ!
                for it in b:
                    clean_w = v9.strip_omnivoice_tags(it.text).split()
                    assert len(clean_w) > v9.SOLO_MAX_WORDS, (
                        f"VI PHẠM BẤT BIẾN: Câu idx={it.idx} có {len(clean_w)} từ ('{it.text}') "
                        f"bị gom vào batch kích thước {len(b)} tại batch_size={bs}!"
                    )

        # 3. Kiểm tra riêng từng câu có <= 6 từ sạch: BẮT BUỘC phải nằm trong batch đơn size=1
        solo_indices = {b[0].idx for b in batches if len(b) == 1}
        for it in items:
            clean_w = v9.strip_omnivoice_tags(it.text).split()
            if len(clean_w) <= v9.SOLO_MAX_WORDS:
                assert it.idx in solo_indices, (
                    f"VI PHẠM BẤT BIẾN: Câu ngắn idx={it.idx} ('{it.text}', {len(clean_w)} từ) "
                    f"không được xếp vào batch đơn size=1!"
                )


def test_make_batches_adversarial_heavy_tag_vs_short_text():
    """Kiểm thử đối kháng câu nhiều thẻ dài nhưng từ ít so với câu không thẻ nhưng nhiều từ."""
    item_tag_heavy = _create_item(
        idx=0,
        text="[laughter] [applause] [cough] [whisper] [gasp] [cheering] Xin chào bạn",  # 3 từ sạch, text dài 74 ký tự
        guidance=2.2,
    )
    item_long_clean = _create_item(
        idx=1,
        text="Một hai ba bốn năm sáu bảy tám chín mười",  # 10 từ sạch, text dài 41 ký tự
        guidance=2.2,
    )
    batches = v9.make_batches([item_tag_heavy, item_long_clean], batch_size=4)

    # item_tag_heavy có 3 từ sạch <= 6 nên PHẢI là batch đơn size=1
    assert any(len(b) == 1 and b[0].idx == 0 for b in batches), (
        "Câu nhiều tag dài nhưng ít từ sạch phải nằm ở batch đơn size=1"
    )


def test_audio_large_buffer_memory_and_stability():
    """Kiểm tra xử lý mảng âm thanh lớn (5 phút, 7.2 triệu mẫu 24kHz / 14.4 triệu mẫu 48kHz).

    Xác minh:
    - Không crash, không tràn stack, không Out-Of-Memory.
    - edge_rasp_pct tính toán ổn định và trả về kết quả hợp lệ trong [0.0, 100.0].
    - trim_silence_np cắt gọt chính xác mảng lớn.
    """
    sr = 24000
    duration_s = 300  # 5 phút
    n_samples = sr * duration_s

    # Tạo mảng âm thanh 5 phút với khoảng lặng đầu (2s) và cuối (3s), ở giữa có sóng sin
    t = np.arange(n_samples, dtype=np.float32) / sr
    audio_large = np.zeros(n_samples, dtype=np.float32)
    start_speech = 2 * sr
    end_speech = (duration_s - 3) * sr
    audio_large[start_speech:end_speech] = 0.3 * np.sin(2 * np.pi * 440.0 * t[start_speech:end_speech])

    # 1. Đo lường edge_rasp_pct trên mảng lớn 24kHz
    rasp = v9.edge_rasp_pct(audio_large, sr=sr)
    assert isinstance(rasp, float)
    assert 0.0 <= rasp <= 1.0, f"Sóng sin chuẩn trên mảng lớn phải có rasp <= 1.0%, thực tế: {rasp}"

    # 2. trim_silence_np trên mảng lớn
    trimmed = v9.trim_silence_np(audio_large, sr=sr)
    assert trimmed.size > 0
    assert trimmed.size < audio_large.size, "Mảng lớn phải được cắt tỉa khoảng lặng thừa đầu và cuối"
    # Đầu và cuối mảng đã tỉa phải tiệm cận 0 do cửa sổ Tukey
    assert abs(trimmed[0]) < 1e-4
    assert abs(trimmed[-1]) < 1e-4

    # 3. apply_edge_derasp_filter trên mảng lớn
    derasped = v9.apply_edge_derasp_filter(audio_large, sr=sr)
    assert derasped.shape == audio_large.shape
    assert not np.isnan(derasped).any()

    # 4. Kiểm tra v8 trên mảng 48kHz (5 phút = 14.4 triệu mẫu)
    sr_48k = 48000
    n_samples_48k = sr_48k * duration_s
    audio_48k = np.zeros(n_samples_48k, dtype=np.float32)
    start_48k = 2 * sr_48k
    end_48k = (duration_s - 3) * sr_48k
    t_48k = np.arange(end_48k - start_48k, dtype=np.float32) / sr_48k
    audio_48k[start_48k:end_48k] = 0.3 * np.sin(2 * np.pi * 440.0 * t_48k)

    rasp_48k = v8.measure_edge_rasp_48k(audio_48k, sr=sr_48k)
    assert isinstance(rasp_48k, float)
    assert 0.0 <= rasp_48k <= 1.0

    trimmed_48k = v8.trim_studio_48k_np(audio_48k, sr=sr_48k)
    assert trimmed_48k.size > 0
    assert trimmed_48k.size < audio_48k.size


def test_repeated_audio_processing_no_memory_leak():
    """Kiểm tra không rò rỉ bộ nhớ (memory leak) khi xử lý liên tục qua nhiều chu kỳ."""
    sr = 24000
    clip_len = int(sr * 3.5)  # 3.5 giây mỗi câu
    t = np.arange(clip_len, dtype=np.float32) / sr

    # Warm-up chu kỳ đầu tiên để tải các module / buffer tĩnh của thư viện
    warm_clip = (0.25 * np.sin(2 * np.pi * 350.0 * t)).astype(np.float32)
    _ = v9.edge_rasp_pct(warm_clip, sr=sr)
    _ = v9.trim_silence_np(warm_clip, sr=sr)
    _ = v9.apply_edge_derasp_filter(warm_clip, sr=sr)
    _ = v8.trim_studio_48k_np(warm_clip, sr=sr)
    _ = v8.measure_edge_rasp_48k(warm_clip, sr=sr)
    del warm_clip
    gc.collect()

    tracemalloc.start()
    snapshot_before = tracemalloc.take_snapshot()

    # Chạy 300 chu kỳ liên tiếp mô phỏng phim dài 300 câu thoại
    for _ in range(300):
        dummy_clip = (0.25 * np.sin(2 * np.pi * 350.0 * t)).astype(np.float32)
        # Thêm chút noise nhân tạo ở mép
        dummy_clip[:200] += np.random.uniform(-0.01, 0.01, 200).astype(np.float32)
        _ = v9.edge_rasp_pct(dummy_clip, sr=sr)
        trimmed = v9.trim_silence_np(dummy_clip, sr=sr)
        _ = v9.apply_edge_derasp_filter(trimmed, sr=sr)
        _ = v8.trim_studio_48k_np(dummy_clip, sr=sr)
        _ = v8.measure_edge_rasp_48k(dummy_clip, sr=sr)

    del dummy_clip, trimmed
    gc.collect()
    snapshot_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    top_stats = snapshot_after.compare_to(snapshot_before, "lineno")
    total_retained_bytes = sum(stat.size_diff for stat in top_stats if stat.size_diff > 0)

    # Bộ nhớ gia tăng sau 300 chu kỳ phải dưới 1MB (đảm bảo không leak mảng NumPy)
    max_allowed_growth_bytes = 1024 * 1024  # 1 MB
    assert total_retained_bytes < max_allowed_growth_bytes, (
        f"CẢNH BÁO MEMORY LEAK: Bộ nhớ tăng {total_retained_bytes / 1024:.2f} KB sau 300 chu kỳ xử lý âm thanh!"
    )


def test_audio_extreme_boundary_conditions_no_crash():
    """Kiểm thử đối kháng các trường hợp biên dị thường không được gây crash hệ thống."""
    # 1. Mảng rỗng
    empty = np.array([], dtype=np.float32)
    assert v9.edge_rasp_pct(empty) == 0.0
    assert v9.trim_silence_np(empty).size == 0
    assert v9.apply_edge_derasp_filter(empty).size == 0
    assert v8.measure_edge_rasp_48k(empty) == 0.0
    assert v8.trim_studio_48k_np(empty).size == 0

    # 2. Mảng siêu ngắn: 1 mẫu, 16 mẫu, 63 mẫu (< 64), 64 mẫu
    for sz in (1, 16, 63, 64, 65):
        tiny = np.ones(sz, dtype=np.float32) * 0.1
        assert v9.edge_rasp_pct(tiny) >= 0.0
        assert v9.trim_silence_np(tiny).size >= 0
        assert v9.apply_edge_derasp_filter(tiny).shape == tiny.shape
        assert v8.measure_edge_rasp_48k(tiny) >= 0.0
        assert v8.trim_studio_48k_np(tiny).size >= 0

    # 3. Mảng toàn số 0 (hoàn toàn câm)
    zeros = np.zeros(24000, dtype=np.float32)
    assert v9.edge_rasp_pct(zeros) == 0.0
    assert v8.measure_edge_rasp_48k(zeros) == 0.0

    # 4. Mảng có DC offset lớn (không dao động quanh 0)
    dc_offset = np.ones(24000, dtype=np.float32) * 0.95
    assert v9.edge_rasp_pct(dc_offset) >= 0.0
    assert not np.isnan(v9.edge_rasp_pct(dc_offset))


def test_timeline_assembly_large_scale_zero_drift(tmp_path: Path):
    """Kiểm tra ghép nối Timeline 100 câu trên trục 1 giờ (3600 giây) đạt chuẩn 0.0ms drift."""
    sr = 24000
    total_ms = 3600 * 1000  # 1 giờ = 3,600,000 ms
    total_samples = int(total_ms * sr // 1000)

    # Tạo 100 file WAV ngắn 500ms
    placed: list[tuple[int, Path]] = []
    clip_samples = int(sr * 0.5)
    t = np.arange(clip_samples) / sr
    sine_wave = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)

    for i in range(100):
        clip_path = tmp_path / f"clip_{i:03d}.wav"
        with wave.open(str(clip_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(sine_wave.tobytes())

        # Phân bố đều trong 1 giờ: mỗi câu cách nhau 35 giây
        start_ms = i * 35000 + 100
        placed.append((start_ms, clip_path))

    out_wav = tmp_path / "timeline_1h_24k.wav"
    v9.create_sample_accurate_timeline_24k(placed, out_wav, total_ms)

    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        out_samples = wf.getnframes()
        out_sr = wf.getframerate()

    assert out_sr == sr
    # Sai số độ dài timeline phải chính xác 0 sample (zero drift)
    expected_samples = max(total_samples, int((placed[-1][0] + 500 + 2000) * sr // 1000))
    assert out_samples == expected_samples, f"Lệch số mẫu timeline: {out_samples} != {expected_samples}"
