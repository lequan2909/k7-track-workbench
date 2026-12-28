"""Harness kiểm thử đối kháng độc lập cho hàm merge_rapid_dialogue_cues (Milestone M1).

Bộ test này thực hiện stress-test các trường hợp dị biệt và tấn công biên:
1. Chuỗi 50-100 câu ngắn dồn dập (chain stress & span partitioning).
2. Mốc thời gian dị biệt (gap = 0, gap < 0, đảo ngược, duration = 0, chạm biên 300ms/8000ms).
3. Độc lập người nói và phân tách vai diễn (interleaved speakers, conflict tags, dialogue turns).
4. Tag người nói phức tạp (bracket, colon, case-insensitivity, mixed styles, accent tags).
5. Ký tự Unicode lạ, dấu câu lồng nhau, khoảng trắng bất thường, emoji.
6. Tính bất biến của đối tượng đầu vào (Immutability / No side effects).
7. Đồng bộ hóa speak_text và kế thừa phân cấp cảm xúc (Emotion priority).
"""

from __future__ import annotations

import copy

from thuyet_minh.srt_utils import SubtitleCue, merge_rapid_dialogue_cues


class TestRapidDialogueAdversarialSuite:
    """Bộ kiểm thử đối kháng toàn diện cho merge_rapid_dialogue_cues."""

    # -------------------------------------------------------------------------
    # 1. Stress Test chuỗi câu dồn dập (50-100 câu)
    # -------------------------------------------------------------------------
    def test_stress_50_rapid_cues_continuous_chain(self):
        """50 câu ngắn dồn dập của cùng 1 người nói trong giới hạn 8000ms phải gom thành đúng 1 cue."""
        cues = []
        for i in range(50):
            # Mỗi câu kéo dài 100ms, nghỉ 40ms -> chuỗi 50 câu: span = 50*100 + 49*40 = 6960ms < 8000ms
            start = i * 140
            end = start + 100
            cues.append(
                SubtitleCue(
                    index=i + 1,
                    start_ms=start,
                    end_ms=end,
                    text=f"Từ_{i}",
                    speaker_id="percy",
                    character="Percy Jackson",
                    voice_preset_id="voice_nam_minh",
                    gender="male",
                )
            )

        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300, max_span_ms=8000)

        assert len(merged) == 1
        res = merged[0]
        assert res.index == 1
        assert res.start_ms == 0
        assert res.end_ms == 49 * 140 + 100  # 6960ms
        assert res.speaker_id == "percy"
        assert res.character == "Percy Jackson"
        # Kiểm tra toàn bộ 50 từ có mặt theo đúng thứ tự
        words = res.text.split()
        assert len(words) == 50
        assert words[0] == "Từ_0"
        assert words[-1] == "Từ_49"

    def test_stress_100_rapid_cues_span_partitioning(self):
        """100 câu ngắn dồn dập (tổng thời lượng > 8000ms) phải được phân mảnh chuẩn xác, không cue nào vượt 8000ms."""
        cues = []
        for i in range(100):
            # Mỗi câu 150ms, nghỉ 50ms (step 200ms). Tổng thời lượng = ~20s
            start = i * 200
            end = start + 150
            cues.append(
                SubtitleCue(
                    index=i + 1,
                    start_ms=start,
                    end_ms=end,
                    text=f"câu_{i}.",
                    speaker_id="annabeth",
                    character="Annabeth",
                )
            )

        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300, max_span_ms=8000)

        # Đảm bảo có phân cụm và số lượng cụm hợp lý
        assert len(merged) > 1
        # Kiểm tra tính toàn vẹn và bất biến thời gian
        for idx, cue in enumerate(merged, start=1):
            assert cue.index == idx
            assert cue.end_ms > cue.start_ms
            span = cue.end_ms - cue.start_ms
            assert span <= 8000, f"Cue {idx} vượt quá max_span_ms: {span}ms"
            if idx < len(merged):
                next_cue = merged[idx]
                assert cue.end_ms <= next_cue.start_ms, "Các cụm sau khi gom không được đè lấn nhau"

        # Kiểm tra không từ nào bị thất thoát
        all_text = " ".join(c.text for c in merged)
        for i in range(100):
            assert f"câu_{i}." in all_text

    # -------------------------------------------------------------------------
    # 2. Mốc thời gian dị biệt (Zero gap, Negative gap, Boundary checks)
    # -------------------------------------------------------------------------
    def test_gap_zero_exact_abutting_cues(self):
        """gap = 0ms (hai câu chạm sát nhau) phải gom thành công."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Đi nhanh!", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=2000, end_ms=3000, text="Kẻ thù tới rồi.", speaker_id="spk1"),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 1
        assert merged[0].start_ms == 1000
        assert merged[0].end_ms == 3000
        assert merged[0].text == "Đi nhanh! Kẻ thù tới rồi."

    def test_gap_negative_overlapping_cues(self):
        """gap < 0ms (hai câu bị chồng lấn thời gian) tuyệt đối KHÔNG được gom."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=2500, text="Tôi đang nói.", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=2400, end_ms=3500, text="Tôi chen ngang.", speaker_id="spk1"),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 2
        assert merged[0].text == "Tôi đang nói."
        assert merged[1].text == "Tôi chen ngang."

    def test_chronologically_reversed_cues(self):
        """Cues bị đảo lộn thứ tự thời gian (cue sau bắt đầu trước cue trước) không gây crash và không gom bậy."""
        cues = [
            SubtitleCue(index=1, start_ms=5000, end_ms=6000, text="Câu sau nhưng ở trước.", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=1000, end_ms=2000, text="Câu trước nhưng ở sau.", speaker_id="spk1"),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 2
        assert merged[0].start_ms == 5000
        assert merged[1].start_ms == 1000

    def test_exact_gap_boundary(self):
        """Kiểm tra chính xác tại ranh giới gap = 300ms (gom) và gap = 301ms (không gom)."""
        # gap = 300ms
        cues_300 = [
            SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Một.", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=2300, end_ms=3000, text="Hai.", speaker_id="spk1"),
        ]
        res_300 = merge_rapid_dialogue_cues(cues_300, max_gap_ms=300)
        assert len(res_300) == 1

        # gap = 301ms
        cues_301 = [
            SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Một.", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=2301, end_ms=3000, text="Hai.", speaker_id="spk1"),
        ]
        res_301 = merge_rapid_dialogue_cues(cues_301, max_gap_ms=300)
        assert len(res_301) == 2

    def test_exact_span_boundary(self):
        """Kiểm tra chính xác tại ranh giới total_span = 8000ms (gom) và total_span = 8001ms (tách cụm)."""
        # span = 8000ms
        cues_8000 = [
            SubtitleCue(index=1, start_ms=1000, end_ms=4500, text="Đoạn đầu.", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=4600, end_ms=9000, text="Đoạn đuôi.", speaker_id="spk1"),
        ]
        res_8000 = merge_rapid_dialogue_cues(cues_8000, max_gap_ms=300, max_span_ms=8000)
        assert len(res_8000) == 1
        assert res_8000[0].end_ms == 9000

        # span = 8001ms
        cues_8001 = [
            SubtitleCue(index=1, start_ms=1000, end_ms=4500, text="Đoạn đầu.", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=4600, end_ms=9001, text="Đoạn đuôi.", speaker_id="spk1"),
        ]
        res_8001 = merge_rapid_dialogue_cues(cues_8001, max_gap_ms=300, max_span_ms=8000)
        assert len(res_8001) == 2

    # -------------------------------------------------------------------------
    # 3. Phân tách người nói & Chống gộp nhầm (Speaker Isolation)
    # -------------------------------------------------------------------------
    def test_interleaved_speakers_rapid_fire(self):
        """Nhiều người nói đối đáp dồn dập (gap 30ms) tuyệt đối không được gộp nhầm giữa các vai."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1400, text="Đi đâu?", speaker_id="spk_a", character="A"),
            SubtitleCue(index=2, start_ms=1430, end_ms=1800, text="Về nhà.", speaker_id="spk_b", character="B"),
            SubtitleCue(index=3, start_ms=1830, end_ms=2200, text="Tại sao?", speaker_id="spk_a", character="A"),
            SubtitleCue(index=4, start_ms=2230, end_ms=2600, text="Trời mưa.", speaker_id="spk_b", character="B"),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 4
        assert [c.speaker_id for c in merged] == ["spk_a", "spk_b", "spk_a", "spk_b"]

    def test_clustered_speakers_correct_grouping(self):
        """Các cụm câu cùng người nói xen kẽ (A-A-B-B-A-A) phải gom thành đúng 3 cụm (A, B, A)."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1400, text="Đợi đã.", speaker_id="spk_a", character="A"),
            SubtitleCue(index=2, start_ms=1450, end_ms=1800, text="Nghe này.", speaker_id="spk_a", character="A"),
            SubtitleCue(index=3, start_ms=1900, end_ms=2300, text="Tôi bận.", speaker_id="spk_b", character="B"),
            SubtitleCue(index=4, start_ms=2350, end_ms=2700, text="Đi ngay đây.", speaker_id="spk_b", character="B"),
            SubtitleCue(index=5, start_ms=2800, end_ms=3200, text="Khoan đã nào.", speaker_id="spk_a", character="A"),
            SubtitleCue(index=6, start_ms=3250, end_ms=3600, text="Chỉ một phút thôi.", speaker_id="spk_a", character="A"),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 3
        assert merged[0].speaker_id == "spk_a"
        assert merged[0].text == "Đợi đã. Nghe này."
        assert merged[1].speaker_id == "spk_b"
        assert merged[1].text == "Tôi bận. Đi ngay đây."
        assert merged[2].speaker_id == "spk_a"
        assert merged[2].text == "Khoan đã nào. Chỉ một phút thôi."

    def test_differentiation_by_gender_or_voice_preset(self):
        """Khi speaker_id hoặc character trống, vẫn phải ngăn gom nếu gender hoặc voice_preset_id xung đột."""
        # Xung đột gender
        cues_gender = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1500, text="Alo?", gender="male"),
            SubtitleCue(index=2, start_ms=1600, end_ms=2100, text="Ai đấy?", gender="female"),
        ]
        res_g = merge_rapid_dialogue_cues(cues_gender, max_gap_ms=300)
        assert len(res_g) == 2

        # Xung đột voice_preset_id
        cues_voice = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1500, text="Chào bác.", voice_preset_id="voice_nam_minh"),
            SubtitleCue(index=2, start_ms=1600, end_ms=2100, text="Chào cháu.", voice_preset_id="voice_nam_tram"),
        ]
        res_v = merge_rapid_dialogue_cues(cues_voice, max_gap_ms=300)
        assert len(res_v) == 2

    def test_dialogue_dash_prevents_merging(self):
        """Dấu gạch đầu dòng báo hiệu hội thoại (- hoặc – hoặc —) phải ngăn việc gom câu."""
        # Hyphen
        cues_hyphen = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1500, text="- Xin chào.", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=1600, end_ms=2100, text="- Tạm biệt.", speaker_id="spk1"),
        ]
        assert len(merge_rapid_dialogue_cues(cues_hyphen, max_gap_ms=300)) == 2

        # Leading whitespace before dash
        cues_space_dash = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1500, text="   - Xin chào.", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=1600, end_ms=2100, text="Vâng chào.", speaker_id="spk1"),
        ]
        assert len(merge_rapid_dialogue_cues(cues_space_dash, max_gap_ms=300)) == 2

    # -------------------------------------------------------------------------
    # 4. Thẻ người nói phức tạp (Tags & SDH Cues)
    # -------------------------------------------------------------------------
    def test_complex_speaker_tags_with_diacritics_and_symbols(self):
        """Thẻ người nói tiếng Việt có dấu, ký tự đặc biệt như dấu chấm, dấu gạch nối."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1800, text="[NGƯỜI DẪN CHUYỆN]: Ngày xửa ngày xưa."),
            SubtitleCue(index=2, start_ms=1900, end_ms=2700, text="[NGƯỜI DẪN CHUYỆN]: Tại một ngôi làng nọ."),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 1
        assert merged[0].text == "[NGƯỜI DẪN CHUYỆN]: Ngày xửa ngày xưa. Tại một ngôi làng nọ."

    def test_mixed_tag_styles_bracket_and_colon(self):
        """Khớp thẻ người nói giữa kiểu ngoặc vuông [CHRONOS] và kiểu hai chấm CHRONOS:."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1800, text="[CHRONOS]: Ngươi không thể trốn."),
            SubtitleCue(index=2, start_ms=1900, end_ms=2700, text="CHRONOS: Thời gian đã điểm."),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 1
        # Giữ tag đầu tiên, loại bỏ tag ở câu sau
        assert merged[0].text == "[CHRONOS]: Ngươi không thể trốn. Thời gian đã điểm."

    def test_tag_conflict_prevents_merge(self):
        """Hai thẻ nhân vật khác nhau trong text bắt buộc ngăn gom."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1800, text="[HERMES]: Mau lên!"),
            SubtitleCue(index=2, start_ms=1900, end_ms=2700, text="[ARES]: Đang chuẩn bị."),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 2

    def test_cue_without_tag_following_tagged_cue(self):
        """Câu sau không có tag nhưng cùng người nói với câu trước có tag thì được gom vào câu trước."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1800, text="[ZEUS]: Ngươi dám chống lệnh?", speaker_id="zeus"),
            SubtitleCue(index=2, start_ms=1900, end_ms=2700, text="Sẽ phải trả giá!", speaker_id="zeus"),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 1
        assert merged[0].text == "[ZEUS]: Ngươi dám chống lệnh? Sẽ phải trả giá!"

    def test_tagged_cue_following_untagged_cue_not_merged(self):
        """Câu sau có tag mới xuất hiện trong khi câu trước không có tag thì không gom (đề phòng đổi vai)."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1800, text="Tôi không chắc."),
            SubtitleCue(index=2, start_ms=1900, end_ms=2700, text="[ATHENA]: Ta biết rõ điều đó."),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 2

    # -------------------------------------------------------------------------
    # 5. Ký tự Unicode, Dấu câu lồng nhau & Khoảng trắng
    # -------------------------------------------------------------------------
    def test_nested_quotes_and_ellipsis(self):
        """Xử lý các dấu ngoặc kép lồng nhau, dấu ba chấm và chấm than hỏi chấm liên hợp."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1600, text='Hắn hét lên: "Chạy đi!?..."', speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=1700, end_ms=2400, text="‘Không thể nào!’...", speaker_id="spk1"),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 1
        assert merged[0].text == 'Hắn hét lên: "Chạy đi!?..." ‘Không thể nào!’...'

    def test_unicode_whitespace_and_newlines(self):
        """Chuẩn hóa nhiều dấu cách, ký tự xuống dòng và tab giữa các câu gom."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1600, text="Câu một.\n\tDòng hai.   ", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=1700, end_ms=2400, text="   Câu ba.\n\nTiếp tục.", speaker_id="spk1"),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 1
        # Phải được chuẩn hóa thành khoảng trắng đơn lẻ
        assert merged[0].text == "Câu một. Dòng hai. Câu ba. Tiếp tục."

    def test_emoji_and_special_symbols(self):
        """Emoji và ký tự toán học, âm nhạc không gây lỗi regex hoặc làm mất chuỗi."""
        cues = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1600, text="Hát lên nào ♪ ♫", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=1700, end_ms=2400, text="Tuyệt vời quá! 🔥🚀", speaker_id="spk1"),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 1
        assert merged[0].text == "Hát lên nào ♪ ♫ Tuyệt vời quá! 🔥🚀"

    # -------------------------------------------------------------------------
    # 6. Tính bất biến đối tượng đầu vào (Immutability / Side Effect Freedom)
    # -------------------------------------------------------------------------
    def test_input_immutability(self):
        """Hàm merge_rapid_dialogue_cues không được làm thay đổi mảng hoặc đối tượng SubtitleCue gốc ban đầu."""
        original = [
            SubtitleCue(index=1, start_ms=1000, end_ms=1500, text="Câu 1", speaker_id="spk1"),
            SubtitleCue(index=2, start_ms=1600, end_ms=2100, text="Câu 2", speaker_id="spk1"),
        ]
        snapshot = copy.deepcopy(original)

        merged = merge_rapid_dialogue_cues(original, max_gap_ms=300)

        assert len(merged) == 1
        # Đối tượng trong original không bị đổi text hay end_ms
        assert original[0].end_ms == snapshot[0].end_ms
        assert original[0].text == snapshot[0].text
        assert original[1].end_ms == snapshot[1].end_ms
        assert original[1].text == snapshot[1].text

    # -------------------------------------------------------------------------
    # 7. Đồng bộ speak_text & Phân cấp cảm xúc điện ảnh (Emotion Priority)
    # -------------------------------------------------------------------------
    def test_speak_text_synchronization(self):
        """Trường speak_text phải được nối đồng bộ tương ứng với text và làm sạch tag nếu có."""
        cues = [
            SubtitleCue(
                index=1,
                start_ms=1000,
                end_ms=1500,
                text="[ARES]: Đánh!",
                speak_text="[ARES]: Tấn công ngay lập tức!",
                speaker_id="ares",
            ),
            SubtitleCue(
                index=2,
                start_ms=1600,
                end_ms=2100,
                text="[ARES]: Không nương tay.",
                speak_text="[ARES]: Không được nương tay.",
                speaker_id="ares",
            ),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 1
        assert merged[0].text == "[ARES]: Đánh! Không nương tay."
        assert merged[0].speak_text == "[ARES]: Tấn công ngay lập tức! Không được nương tay."

    def test_emotion_intensity_inheritance(self):
        """Cảm xúc điện ảnh có cường độ cao hơn từ câu con phải được ưu tiên kế thừa cho toàn cụm."""
        cues = [
            SubtitleCue(
                index=1,
                start_ms=1000,
                end_ms=1500,
                text="Tôi nghe thấy gì đó...",
                speaker_id="spk1",
                emotion="thì thầm",
                emotion_intensity=0.3,
                delivery="whispering",
            ),
            SubtitleCue(
                index=2,
                start_ms=1600,
                end_ms=2100,
                text="Coi chừng đấy!",
                speaker_id="spk1",
                emotion="hốt hoảng",
                emotion_intensity=0.85,
                delivery="shouting",
            ),
        ]
        merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
        assert len(merged) == 1
        assert merged[0].emotion == "hốt hoảng"
        assert merged[0].emotion_intensity == 0.85
        assert merged[0].delivery == "shouting"
