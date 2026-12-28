"""Tests for subtitle parsing, merging, slot allocation, and Gemini translation."""

from __future__ import annotations

import json

import pytest

from thuyet_minh.srt_utils import (
    compute_cue_slots,
    merge_short_cues,
    normalize_for_f5tts,
    normalize_tts_text,
    parse_subtitles,
    serialize_srt,
    split_dialogue_turns,
    translate_cues_auto,
    translate_cues_with_custom_llm,
    translate_cues_with_gemini,
    wrap_subtitle_text,
)


def test_parse_and_clean_srt():
    raw = (
        "1\n"
        "00:00:01,000 --> 00:00:02,500\n"
        "<i>{\\an8}Xin chào</i>\n"
        "mọi người!\n\n"
        "2\n"
        "00:00:03,000 --> 00:00:04,500\n"
        "Hôm nay trời đẹp.\n"
    )
    cues = parse_subtitles(raw)
    assert len(cues) == 2
    assert cues[0].text == "Xin chào mọi người!"
    assert cues[0].start_ms == 1000
    assert cues[0].end_ms == 2500


def test_merge_short_cues_and_compute_slots():
    raw = (
        "1\n00:00:01,000 --> 00:00:02,000\nTôi đang đi\n\n"
        "2\n00:00:02,150 --> 00:00:03,200\nvề nhà ngay.\n\n"
        "3\n00:00:05,000 --> 00:00:06,500\nHẹn gặp lại!\n"
    )
    merged = merge_short_cues(parse_subtitles(raw), max_gap_ms=300)
    assert len(merged) == 2
    assert merged[0].text == "Tôi đang đi về nhà ngay."
    assert merged[0].start_ms == 1000
    assert merged[0].end_ms == 3200

    slotted = compute_cue_slots(merged, safety_gap_ms=80)
    assert slotted[0].slot_max_ms == 5000 - 1000 - 80

    roundtrip = parse_subtitles(serialize_srt(slotted))
    assert [c.text for c in roundtrip] == ["Tôi đang đi về nhà ngay.", "Hẹn gặp lại!"]


def test_merge_short_cues_merges_400ms_pause_but_preserves_dialogue_turns():
    raw = (
        "1\n00:00:01,000 --> 00:00:02,000\nNếu anh muốn\n\n"
        "2\n00:00:02,400 --> 00:00:03,500\nthì chúng ta đi thôi.\n\n"
        "3\n00:00:04,000 --> 00:00:05,000\n- Đi đâu?\n\n"
        "4\n00:00:05,200 --> 00:00:06,200\n- Về nhà.\n"
    )
    merged = merge_short_cues(parse_subtitles(raw))
    assert [c.text for c in merged] == [
        "Nếu anh muốn thì chúng ta đi thôi.",
        "- Đi đâu?",
        "- Về nhà.",
    ]


def test_merge_short_cues_does_not_merge_unpunctuated_capitalized_sentences():
    """Case thực tế phụ đề không có dấu chấm cuối dòng (mốc 1:11:00 La Tiểu Hắc 2)."""
    raw = (
        "1\n00:00:01,000 --> 00:00:02,400\nNếu chúng ta không tìm ra thủ phạm thật sự\n\n"
        "2\n00:00:02,550 --> 00:00:03,800\nChiến tranh là không thể tránh khỏi\n\n"
        "3\n00:00:03,950 --> 00:00:04,600\nNếu do dự\n\n"
        "4\n00:00:04,750 --> 00:00:06,000\nChúng ta không cứu được ai\n"
    )
    merged = merge_short_cues(parse_subtitles(raw))
    assert len(merged) == 4
    assert [c.text for c in merged] == [
        "Nếu chúng ta không tìm ra thủ phạm thật sự",
        "Chiến tranh là không thể tránh khỏi",
        "Nếu do dự",
        "Chúng ta không cứu được ai",
    ]


def test_sanitize_bloated_ass_anime_srt():
    from thuyet_minh.srt_utils import sanitize_bloated_srt

    spam = "\n\n".join(
        f'{i}\n00:03:21,600 --> 00:03:23,500\n<font face="Jockey One">{{\\an7}}ko</font>'
        for i in range(1, 5000)
    )
    raw = (
        "1\n00:01:08,490 --> 00:01:10,260\n<font face=\"Gandhi Sans\"><b><i>It's this dream again.</i></b></font>\n\n"
        + spam
        + "\n\n5001\n00:04:00,000 --> 00:04:02,000\n{\\pos(100,200)}SIGN BOARD\n\n"
        + "5002\n00:04:10,000 --> 00:04:12,000\nDenji!\n"
    )
    cleaned = sanitize_bloated_srt(raw)
    cues = parse_subtitles(cleaned)
    texts = [c.text for c in cues]
    assert "It's this dream again." in texts
    assert "Denji!" in texts
    assert "SIGN BOARD" not in texts
    assert len(cues) <= 3


def test_merge_short_cues_merges_proper_noun_after_vietnamese_connector():
    raw = (
        "1\n00:00:01,000 --> 00:00:02,000\nAnh nói với\n\n"
        "2\n00:00:02,150 --> 00:00:03,400\nMary rằng chúng ta sẽ đi sớm.\n"
    )
    merged = merge_short_cues(parse_subtitles(raw))
    assert len(merged) == 1
    assert merged[0].text == "Anh nói với Mary rằng chúng ta sẽ đi sớm."


@pytest.mark.asyncio
async def test_translate_cues_with_gemini_mock(monkeypatch):
    cues = compute_cue_slots(
        parse_subtitles("1\n00:00:01,000 --> 00:00:03,000\nGet out of here now!\n")
    )

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": json.dumps([{"id": 1, "vi": "Ra khỏi đây ngay!"}])}
                            ]
                        }
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return FakeResp()

    monkeypatch.setattr("thuyet_minh.srt_utils.httpx.AsyncClient", FakeClient)
    out = await translate_cues_with_gemini(cues, api_key="fake-key")
    assert out[0].text == "Ra khỏi đây ngay!"


@pytest.mark.asyncio
async def test_translate_cues_with_custom_llm_mock(monkeypatch):
    from thuyet_minh.models import AppConfig

    cues = compute_cue_slots(
        parse_subtitles("1\n00:00:01,000 --> 00:00:03,000\nGet out of here now!\n")
    )

    class FakeOpenAIResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps([{"id": 1, "vi": "Chạy mau lên!"}])
                        }
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            assert "chat/completions" in url
            assert headers["Authorization"] == "Bearer fake-token"
            return FakeOpenAIResp()

    monkeypatch.setattr("thuyet_minh.srt_utils.httpx.AsyncClient", FakeClient)
    out = await translate_cues_with_custom_llm(
        cues,
        api_base_url="https://api.selfh.vip/v1/chat/completions",
        api_key="fake-token",
        model="gemini-3.8-flash-high",
    )
    assert out[0].text == "Chạy mau lên!"

    # Test translate_cues_auto dispatching
    cfg = AppConfig(
        llm_api_base_url="https://api.selfh.vip/v1/chat/completions",
        llm_api_key="fake-token",
        llm_model="gemini-3.8-flash-high",
    )
    auto_out = await translate_cues_auto(cues, cfg)
    assert auto_out[0].text == "Chạy mau lên!"



def test_split_dialogue_turns_breaks_two_dash_turns_proportionally():
    raw = (
        "1\n00:00:01,000 --> 00:00:05,000\n- Bạn có ổn không?\n- Tôi vẫn ổn, cảm ơn nhé.\n\n"
        "2\n00:00:06,000 --> 00:00:08,000\nXe 20-30 mét phía trước!\n"
    )
    split = split_dialogue_turns(merge_short_cues(parse_subtitles(raw)))
    assert len(split) == 3
    assert split[0].text == "Bạn có ổn không?"
    assert split[1].text == "Tôi vẫn ổn, cảm ơn nhé."
    assert split[0].start_ms == 1000
    assert split[0].end_ms < split[1].start_ms
    assert split[1].end_ms == 5000
    assert split[2].text == "Xe 20-30 mét phía trước!"


def test_normalize_tts_text_converts_all_caps_titles_and_shouts():
    assert normalize_tts_text("KẺ CẮP LINH HỒN") == "Kẻ cắp linh hồn"
    assert normalize_tts_text("TẬP 5: KẺ CẮP LINH HỒN!") == "Tập 5: Kẻ cắp linh hồn!"
    assert normalize_tts_text("ĐỪNG BẮN! NGUY HIỂM LẮM!") == "Đừng bắn! Nguy hiểm lắm!"
    assert normalize_tts_text("AI ĐÓ? KHÔNG CÓ AI CẢ!") == "Ai đó? Không có ai cả!"
    assert normalize_tts_text("- ĐI ĐÂU ĐẤY? - VỀ NHÀ!") == "- Đi đâu đấy? - Về nhà!"


def test_normalize_tts_text_preserves_acronyms_mixed_case_and_nfc():
    assert normalize_tts_text("TÔI ĐẾN TỪ FBI VÀ CIA.") == "Tôi đến từ FBI và CIA."
    assert normalize_tts_text("Gọi cho FBI và AI ngay!") == "Gọi cho FBI và AI ngay!"
    assert normalize_tts_text("Tôi đã bảo là KHÔNG ĐƯỢC rồi mà!") == "Tôi đã bảo là không được rồi mà!"
    assert normalize_tts_text("Tên tôi là John, sống ở Việt Nam.") == "Tên tôi là John, sống ở Việt Nam."
    assert normalize_tts_text("Phương án A và loại B đều tốt.") == "Phương án A và loại B đều tốt."
    # Decomposed Unicode (NFD) -> precomposed NFC
    nfd_title = "KE\u0309 CA\u0306\u0301P LINH HO\u0302\u0300N"
    assert normalize_tts_text(nfd_title) == "Kẻ cắp linh hồn"


def test_split_dialogue_turns_no_space_after_dash_in_ice_age():
    raw = (
        "2\n00:00:09,958 --> 00:00:12,958\n-To all the sex we're gonna have--\n-To all the good times...\n\n"
        "5\n00:00:26,250 --> 00:00:28,000\n-What the hell?\n-What is it?\n"
    )
    cues = parse_subtitles(raw)
    split = split_dialogue_turns(cues)
    assert len(split) == 4
    assert split[0].text == "To all the sex we're gonna have--"
    assert split[1].text == "To all the good times..."
    assert split[2].text == "What the hell?"
    assert split[3].text == "What is it?"
    assert split[0].start_ms == 9958
    assert split[0].end_ms < split[1].start_ms
    assert split[1].end_ms == 12958


def test_split_dialogue_turns_inline_without_space():
    raw = "1\n00:00:01,000 --> 00:00:04,000\n-What the hell? -What is it?\n"
    cues = parse_subtitles(raw)
    split = split_dialogue_turns(cues)
    assert len(split) == 2
    assert split[0].text == "What the hell?"
    assert split[1].text == "What is it?"
    assert split[0].start_ms == 1000
    assert split[0].end_ms < split[1].start_ms
    assert split[1].end_ms == 4000


def test_merge_short_cues_does_not_remerge_split_dialogue_turns():
    raw = "2\n00:00:09,958 --> 00:00:12,958\n-To all the sex we're gonna have--\n-To all the good times...\n"
    cues = split_dialogue_turns(parse_subtitles(raw))
    merged = merge_short_cues(cues)
    assert len(merged) == 2
    assert merged[0].text == "To all the sex we're gonna have--"
    assert merged[1].text == "To all the good times..."


def test_wrap_subtitle_text():
    short = "Xin chào mọi người!"
    assert wrap_subtitle_text(short, max_chars_per_line=40) == short

    long_text = "Chúng sẽ không ngừng săn lùng bạn cho đến khi ADN của bạn bị xóa sổ khỏi bề mặt hành tinh."
    wrapped = wrap_subtitle_text(long_text, max_chars_per_line=42)
    assert "\n" in wrapped
    lines = wrapped.split("\n")
    assert len(lines) == 2
    for line in lines:
        assert len(line) <= 50

    punct_text = "Tin được không, chủ nhà bỏ lại cái tủ lạnh quái đản này đấy."
    wrapped_p = wrap_subtitle_text(punct_text, max_chars_per_line=40)
    assert "\n" in wrapped_p


def test_normalize_for_f5tts():
    assert normalize_for_f5tts("Hoa Kỳ") == "hoa kỳ"
    assert normalize_for_f5tts("cao cấp nhất Hoa Kỳ.") == "cao cấp nhất hoa kỳ."
    assert normalize_for_f5tts("Ừ. Anh biết.") == "ừ. anh biết."
    assert normalize_for_f5tts("- Ừ, đúng vậy.") == "ừ, đúng vậy."
    assert normalize_for_f5tts("Ừ. Được.") == "ừ. được."
    assert normalize_for_f5tts("Ở đây có ai không?") == "ở đây có ai không?"
    assert normalize_for_f5tts("Ông ấy đi đâu?") == "ông ấy đi đâu?"
    assert normalize_for_f5tts("Ủa sao vậy?") == "ủa sao vậy?"
    assert normalize_for_f5tts("TÔI ĐẾN TỪ FBI VÀ CIA.") == "tôi đến từ ép bi ai và xi ai ây."
    assert normalize_for_f5tts("Sedgewick thì sao?") == "sedgewick thì sao?"


def test_verbalize_vietnamese_numbers():
    from thuyet_minh.srt_utils import verbalize_vietnamese_numbers

    assert verbalize_vietnamese_numbers("Còn 15km nữa là đạt 80%") == "Còn mười lăm ki lô mét nữa là đạt tám mươi phần trăm"
    assert verbalize_vietnamese_numbers("Nhiệt độ 3.5 độ C lúc 12:30") == "Nhiệt độ ba phẩy năm độ xê lúc mười hai giờ rưỡi"
    assert verbalize_vietnamese_numbers("Năm 2026 có 105 người") == "Năm hai nghìn không trăm hai mươi sáu có một trăm linh năm người"


def test_normalize_for_f5tts_numbers_and_brands():
    assert normalize_for_f5tts("Xem video trên YOUTUBE cách 15 km.") == "xem video trên diu túp cách mười lăm ki lô mét."


@pytest.mark.asyncio
async def test_direct_script_with_gemini(monkeypatch):
    import json
    from unittest.mock import AsyncMock, MagicMock

    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import direct_script_with_gemini

    cues = [
        SubtitleCue(index=1, start_ms=0, end_ms=2000, text="Hello Martha, are you ready?"),
        SubtitleCue(index=2, start_ms=2500, end_ms=4500, text="Yes Burton, I have 15km left."),
    ]

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = MagicMock()
    mock_json_content = [
        {
            "id": 1,
            "display_text": "Chào Martha, cậu sẵn sàng chưa?",
            "speak_text": "chào ma tha, cậu sẵn sàng chưa",
            "character": "Burton",
            "gender": "female",
            "voice_preset_id": "preset_vi_female_low",
            "style": "thì thầm",
            "bass_boost": 0.5,
            "speed": 0.95,
        },
        {
            "id": 2,
            "display_text": "Ừ Burton, tôi còn 15 km nữa.",
            "speak_text": "ừ bơ tơn, tôi còn mười lăm ki lô mét nữa",
            "character": "Martha",
            "gender": "female",
            "voice_preset_id": "preset_vi_female",
            "style": "bình thường",
            "bass_boost": 0.0,
            "speed": 1.0,
        },
    ]
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": json.dumps(mock_json_content, ensure_ascii=False)}}]
    }

    mock_client_instance = AsyncMock()
    mock_client_instance.post.return_value = mock_resp
    mock_client_instance.__aenter__.return_value = mock_client_instance
    mock_client_instance.__aexit__.return_value = None

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: mock_client_instance)

    res = await direct_script_with_gemini(
        cues,
        api_base_url="https://api.example.com/v1",
        api_key="fake-key",
    )

    assert len(res) == 2
    assert res[0].text == "Chào Martha, cậu sẵn sàng chưa?"
    assert res[0].speak_text == "chào ma tha, cậu sẵn sàng chưa"
    assert res[0].character == "Burton"
    assert res[0].voice_preset_id == "preset_vi_female_low"
    assert res[0].style == "thì thầm"
    assert res[0].bass_boost == 0.5
    assert res[0].speed == 0.95

    assert res[1].text == "Ừ Burton, tôi còn 15 km nữa."
    assert res[1].speak_text == "ừ bơ tơn, tôi còn mười lăm ki lô mét nữa"
    assert res[1].character == "Martha"
    assert res[1].voice_preset_id == "preset_vi_female"


@pytest.mark.asyncio
async def test_direct_script_with_gemini_vieneu(monkeypatch):
    import json
    from unittest.mock import AsyncMock, MagicMock

    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import direct_script_with_gemini

    cues = [
        SubtitleCue(index=1, start_ms=0, end_ms=2000, text="You think I will trust you?"),
        SubtitleCue(index=2, start_ms=2500, end_ms=4500, text="Wait! There is a sound."),
    ]

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = MagicMock()
    mock_json_content = [
        {
            "id": 1,
            "display_text": "Cậu nghĩ tôi sẽ tin cậu sao?",
            "speak_text": "[cười] Cậu nghĩ tôi sẽ tin lời cậu sao?",
            "character": "Martha",
            "gender": "female",
            "voice_preset_id": "preset_vi_female",
            "style": "châm chọc",
            "bass_boost": 0.0,
            "speed": 1.0,
        },
        {
            "id": 2,
            "display_text": "Đợi đã! Có tiếng động.",
            "speak_text": "Đợi đã! [0.5] Có tiếng động.",
            "character": "David",
            "gender": "male",
            "voice_preset_id": "preset_vi_male_whisper",
            "style": "thì thầm",
            "bass_boost": 0.5,
            "speed": 0.95,
        },
    ]
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": json.dumps(mock_json_content, ensure_ascii=False)}}]
    }

    mock_client_instance = AsyncMock()
    mock_client_instance.post.return_value = mock_resp
    mock_client_instance.__aenter__.return_value = mock_client_instance
    mock_client_instance.__aexit__.return_value = None

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: mock_client_instance)

    res = await direct_script_with_gemini(
        cues,
        api_base_url="https://api.example.com/v1",
        api_key="fake-key",
        target_engine="vieneu",
    )

    assert len(res) == 2
    assert res[0].speak_text == "[cười] Cậu nghĩ tôi sẽ tin lời cậu sao?"
    assert res[1].speak_text == "Đợi đã! ... Có tiếng động."


@pytest.mark.asyncio
async def test_direct_script_sanitizes_central_voices(monkeypatch):
    import json
    from unittest.mock import AsyncMock, MagicMock

    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import direct_script_with_gemini

    cues = [
        SubtitleCue(index=1, start_ms=0, end_ms=2000, text="Cơ trưởng: Sẵn sàng ném bom!"),
    ]

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = MagicMock()
    mock_json_content = [
        {
            "id": 1,
            "display_text": "Cơ trưởng: Sẵn sàng ném bom!",
            "speak_text": "Sẵn sàng ném bom!",
            "character": "Cơ trưởng",
            "gender": "male",
            "voice_preset_id": "Quang Sơn",
            "style": "hùng hồn",
            "bass_boost": 1.5,
            "speed": 1.0,
        },
    ]
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": json.dumps(mock_json_content, ensure_ascii=False)}}]
    }

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_resp
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = None

    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: mock_client)

    res = await direct_script_with_gemini(
        cues,
        api_base_url="https://api.example.com/v1",
        api_key="fake-key",
        target_engine="vieneu",
    )

    assert len(res) == 1
    # Quang Sơn phải tự động được thanh lọc thành Anh Khôi (Nam Bắc trầm uy lực)
    assert res[0].voice_preset_id == "Anh Khôi"








# ---------------------------------------------------------------------------
# filter_junk_subtitles: lọc credit / quảng cáo / lời hát, KHÔNG lọc nhầm thoại
# ---------------------------------------------------------------------------

def _srt(lines: list[str]) -> str:
    blocks = []
    for i, text in enumerate(lines, start=1):
        blocks.append(f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},900\n{text}\n")
    return "\n".join(blocks)


def test_filter_junk_removes_credit_ads_and_lyrics():
    from thuyet_minh.srt_utils import filter_junk_subtitles, parse_subtitles

    lines = [
        "Phụ đề bởi Nhóm ABC",
        "Xin chào.",
        "Hãy subscribe kênh Ghiền Mì Gõ để không bỏ lỡ video hấp dẫn",
        "♪ Lời bài hát mở đầu ♪",
        "♪ La la la\nAnh đi đâu đấy?",
        "(tiếng cười)",
        "Tôi về nhà.",
        "Câu thoại số chín.",
        "Xem phim tại www.phimhay.example",
        "Câu thoại số mười.",
        "Câu thoại cuối cùng.",
        "Biên dịch: Ann",
    ]
    out, removed = filter_junk_subtitles(_srt(lines))
    texts = [c.text for c in parse_subtitles(out)]
    assert texts == [
        "Xin chào.",
        "Anh đi đâu đấy?",
        "Tôi về nhà.",
        "Câu thoại số chín.",
        "Câu thoại số mười.",
        "Câu thoại cuối cùng.",
    ]
    assert len(removed) == 7


def test_filter_junk_keeps_real_dialogue():
    from thuyet_minh.srt_utils import filter_junk_subtitles

    lines = [
        "Người dịch bởi vì thiếu người à?",
        "Nhớ like và subscribe nha.",  # thoại thật, không có "kênh"
        "Dịch cái này giúp tôi đi.",  # "dịch" nhưng không có ":" / "bởi"
        "I don't subscribe to that theory.",
        "Không phải anh.Me đâu.",  # fansub thiếu dấu cách, không phải domain
        "Biên dịch viên đang tới đây.",
        "Tôi đang theo dõi hắn qua kênh liên lạc.",
        "Vào www.google.com mà tra.",
        "(Anh ta nói dối đấy, tin tôi đi)",
    ] + [f"Câu giữa phim {k}." for k in range(6)] + ["Biên dịch: Ann"]
    content = _srt(lines)
    out, removed = filter_junk_subtitles(content)
    # Dòng cuối có "Biên dịch:" ở vị trí credit -> bị lọc; các dòng còn lại giữ nguyên
    assert [r.split(":", 1)[0] for r in removed] == ["credit"]
    for keep in lines[:-1]:
        assert keep in out


def test_filter_junk_noop_returns_original():
    from thuyet_minh.srt_utils import filter_junk_subtitles

    content = _srt(["Xin chào.", "Tạm biệt."])
    assert filter_junk_subtitles(content) == (content, [])
    # Toàn rác -> không xóa sạch phụ đề
    only_junk = _srt(["Biên dịch: Ann"])
    assert filter_junk_subtitles(only_junk) == (only_junk, [])


# ===========================================================================
# Test Suite cho merge_rapid_dialogue_cues (Milestone M1)
# ===========================================================================


def test_merge_rapid_dialogue_cues_same_speaker_normal():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Chào bạn", speaker_id="spk_1", character="Peter"),
        SubtitleCue(index=2, start_ms=2150, end_ms=3200, text="mình về rồi đây", speaker_id="spk_1", character="Peter"),
    ]
    # gap = 150ms <= 300ms -> gom và giữ nhịp nghỉ bằng dấu phẩy khi câu trước chưa kết thúc câu
    merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)

    assert len(merged) == 1
    assert merged[0].index == 1
    assert merged[0].start_ms == 1000
    assert merged[0].end_ms == 3200
    assert merged[0].text == "Chào bạn, mình về rồi đây"
    assert merged[0].speaker_id == "spk_1"
    assert merged[0].character == "Peter"


def test_merge_rapid_dialogue_cues_with_sentence_terminators():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    # Điểm khác biệt quan trọng nhất so với merge_short_cues
    cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=1800, text="Được rồi.", speaker_id="spk_1"),
        SubtitleCue(index=2, start_ms=1950, end_ms=2800, text="Đi thôi!", speaker_id="spk_1"),
        SubtitleCue(index=3, start_ms=2900, end_ms=3600, text="Ai đó?", speaker_id="spk_1"),
    ]
    # gap 1-2 = 150ms, gap 2-3 = 100ms -> gom cả 3
    merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)

    assert len(merged) == 1
    assert merged[0].start_ms == 1000
    assert merged[0].end_ms == 3600
    assert merged[0].text == "Được rồi. Đi thôi! Ai đó?"
    assert merged[0].speaker_id == "spk_1"


def test_merge_rapid_dialogue_cues_preserves_isolated_single_cue():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2500, text="Chào buổi sáng.", speaker_id="spk_1"),
        # Khoảng trống 2500ms -> không gom
        SubtitleCue(index=2, start_ms=5000, end_ms=5800, text="Tôi hiểu rồi.", speaker_id="spk_1"),
        # Khoảng trống 200ms -> gom với cue 2
        SubtitleCue(index=3, start_ms=6000, end_ms=6800, text="Làm ngay đây.", speaker_id="spk_1"),
    ]
    merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)

    assert len(merged) == 2
    assert merged[0].index == 1
    assert merged[0].start_ms == 1000
    assert merged[0].end_ms == 2500
    assert merged[0].text == "Chào buổi sáng."

    assert merged[1].index == 2
    assert merged[1].start_ms == 5000
    assert merged[1].end_ms == 6800
    assert merged[1].text == "Tôi hiểu rồi. Làm ngay đây."


def test_merge_rapid_dialogue_cues_text_cleaning_and_whitespace():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="  Nhanh lên!\n ", speaker_id="spk_1"),
        SubtitleCue(index=2, start_ms=2100, end_ms=3000, text=" Xe tới rồi.   ", speaker_id="spk_1"),
    ]
    merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)

    assert len(merged) == 1
    assert merged[0].text == "Nhanh lên! Xe tới rồi."
    assert "\n" not in merged[0].text
    assert "  " not in merged[0].text


def test_merge_rapid_dialogue_cues_exact_boundary_timestamps():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=1500, text="Một.", speaker_id="spk_1"),
        SubtitleCue(index=2, start_ms=1600, end_ms=2200, text="Hai.", speaker_id="spk_1"),
        SubtitleCue(index=3, start_ms=2300, end_ms=3000, text="Ba.", speaker_id="spk_1"),
        SubtitleCue(index=4, start_ms=3100, end_ms=3800, text="Bốn.", speaker_id="spk_1"),
    ]
    merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)

    assert len(merged) == 1
    assert merged[0].start_ms == 1000
    assert merged[0].end_ms == 3800
    assert merged[0].duration_ms == 2800
    assert merged[0].text == "Một. Hai. Ba. Bốn."


def test_merge_rapid_dialogue_cues_preserves_speaker_metadata():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    cues = [
        SubtitleCue(
            index=1,
            start_ms=1000,
            end_ms=2000,
            text="Cố lên!",
            character="Percy",
            speaker_id="percy_01",
            gender="male",
            voice_preset_id="preset_vi_male_young",
            style="hùng hồn",
        ),
        SubtitleCue(
            index=2,
            start_ms=2100,
            end_ms=3000,
            text="Chúng ta làm được mà!",
            character="Percy",
            speaker_id="percy_01",
            gender="male",
            voice_preset_id="preset_vi_male_young",
            style="hùng hồn",
        ),
    ]
    merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)

    assert len(merged) == 1
    cue = merged[0]
    assert cue.character == "Percy"
    assert cue.speaker_id == "percy_01"
    assert cue.gender == "male"
    assert cue.voice_preset_id == "preset_vi_male_young"
    assert cue.style == "hùng hồn"
    assert cue.text == "Cố lên! Chúng ta làm được mà!"


def test_merge_rapid_dialogue_cues_different_speakers_not_merged():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    # Trường hợp A: Khác speaker_id
    cues_diff_id = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Bạn có sao không?", speaker_id="spk_1"),
        SubtitleCue(index=2, start_ms=2050, end_ms=3000, text="Tôi ổn.", speaker_id="spk_2"),
    ]
    merged_id = merge_rapid_dialogue_cues(cues_diff_id, max_gap_ms=300)
    assert len(merged_id) == 2
    assert merged_id[0].text == "Bạn có sao không?"
    assert merged_id[1].text == "Tôi ổn."

    # Trường hợp B: Khác character
    cues_diff_char = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Chạy đi!", character="Percy"),
        SubtitleCue(index=2, start_ms=2050, end_ms=3000, text="Đợi tớ với!", character="Annabeth"),
    ]
    merged_char = merge_rapid_dialogue_cues(cues_diff_char, max_gap_ms=300)
    assert len(merged_char) == 2


def test_merge_rapid_dialogue_cues_gap_exceeds_max_gap_not_merged():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    # Biên đạt: gap = 220ms sau dấu chấm -> gom (giữ nhịp nghỉ thật khi gap > 220ms)
    cues_exact = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Câu một.", speaker_id="spk_1"),
        SubtitleCue(index=2, start_ms=2220, end_ms=3000, text="Câu hai.", speaker_id="spk_1"),
    ]
    assert len(merge_rapid_dialogue_cues(cues_exact, max_gap_ms=300)) == 1

    # Biên vượt: gap = 301ms với max_gap_ms = 300 -> không gom
    cues_over = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Câu một.", speaker_id="spk_1"),
        SubtitleCue(index=2, start_ms=2301, end_ms=3000, text="Câu hai.", speaker_id="spk_1"),
    ]
    res_over = merge_rapid_dialogue_cues(cues_over, max_gap_ms=300)
    assert len(res_over) == 2
    assert res_over[0].text == "Câu một."
    assert res_over[1].text == "Câu hai."


def test_merge_rapid_dialogue_cues_total_span_exceeds_max_span():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    # Chuỗi 4 cues, mỗi cue dài 1800ms, gap = 100ms, max_span_ms = 7000
    # Cue 1: 0 - 1800 (span = 1800)
    # Cue 2: 1900 - 3700 (span = 3700)
    # Cue 3: 3800 - 5600 (span = 5600)
    # Cue 4: 5700 - 7500 (span nếu gom = 7500 > 7000 -> ngắt cụm)
    cues = [
        SubtitleCue(index=1, start_ms=0, end_ms=1800, text="Đoạn một.", speaker_id="spk_1"),
        SubtitleCue(index=2, start_ms=1900, end_ms=3700, text="Đoạn hai.", speaker_id="spk_1"),
        SubtitleCue(index=3, start_ms=3800, end_ms=5600, text="Đoạn ba.", speaker_id="spk_1"),
        SubtitleCue(index=4, start_ms=5700, end_ms=7500, text="Đoạn bốn.", speaker_id="spk_1"),
    ]
    merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300, max_span_ms=7000)

    assert len(merged) == 2
    # Cụm 1: Cue 1 + 2 + 3 (span = 5600ms <= 7000ms)
    assert merged[0].start_ms == 0
    assert merged[0].end_ms == 5600
    assert merged[0].text == "Đoạn một. Đoạn hai. Đoạn ba."

    # Cụm 2: Cue 4 (bắt đầu cụm mới)
    assert merged[1].start_ms == 5700
    assert merged[1].end_ms == 7500
    assert merged[1].text == "Đoạn bốn."


def test_merge_rapid_dialogue_cues_empty_and_single_cue():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    # Danh sách rỗng
    assert merge_rapid_dialogue_cues([]) == []

    # Danh sách 1 cue
    single = [SubtitleCue(index=5, start_ms=1000, end_ms=2000, text="Một mình tôi.")]
    res = merge_rapid_dialogue_cues(single)
    assert len(res) == 1
    assert res[0].index == 1
    assert res[0].text == "Một mình tôi."
    assert res[0].start_ms == 1000
    assert res[0].end_ms == 2000


def test_merge_rapid_dialogue_cues_negative_gap_handling():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    # Cue 2 bắt đầu trước khi Cue 1 kết thúc (gap = -100ms)
    cues_overlap = [
        SubtitleCue(index=1, start_ms=1000, end_ms=2500, text="Tôi đang nói.", speaker_id="spk_1"),
        SubtitleCue(index=2, start_ms=2400, end_ms=3500, text="Vẫn là tôi nói tiếp.", speaker_id="spk_1"),
    ]
    # gap < 0 không thoả 0 <= gap <= max_gap_ms -> giữ nguyên không crash
    res = merge_rapid_dialogue_cues(cues_overlap, max_gap_ms=300)
    assert len(res) in (1, 2)
    if len(res) == 1:
        assert res[0].start_ms == 1000
        assert res[0].end_ms == 3500
    else:
        assert res[0].start_ms == 1000
        assert res[1].start_ms == 2400


def test_merge_rapid_dialogue_cues_handles_bracket_name_tags():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    # Cùng tag nhân vật [Peter]:
    cues_same_tag = [
        SubtitleCue(index=1, start_ms=1000, end_ms=1800, text="[Peter]: Được rồi."),
        SubtitleCue(index=2, start_ms=1900, end_ms=2600, text="[Peter]: Đi thôi!"),
    ]
    res_same = merge_rapid_dialogue_cues(cues_same_tag, max_gap_ms=300)
    assert len(res_same) == 1
    # Tag [Peter]: chỉ xuất hiện một lần duy nhất ở đầu câu kết quả
    assert res_same[0].text == "[Peter]: Được rồi. Đi thôi!"

    # Khác tag nhân vật -> tuyệt đối không gom
    cues_diff_tag = [
        SubtitleCue(index=1, start_ms=1000, end_ms=1800, text="[Peter]: Được rồi."),
        SubtitleCue(index=2, start_ms=1900, end_ms=2600, text="[Mary]: Đi thôi!"),
    ]
    res_diff = merge_rapid_dialogue_cues(cues_diff_tag, max_gap_ms=300)
    assert len(res_diff) == 2


def test_merge_rapid_dialogue_cues_respects_dialogue_dash():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues

    # Các cue có dấu gạch ngang đối thoại biểu thị đổi lượt thoại
    cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=1800, text="- Đi đâu đấy?"),
        SubtitleCue(index=2, start_ms=1900, end_ms=2600, text="- Về nhà."),
    ]
    merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
    assert len(merged) == 2
    assert merged[0].text == "- Đi đâu đấy?"
    assert merged[1].text == "- Về nhà."


def test_pipeline_split_then_merge_rapid_dialogue():
    from thuyet_minh.srt_utils import (
        merge_rapid_dialogue_cues,
        parse_subtitles,
        split_dialogue_turns,
    )

    raw = (
        "1\n00:00:01,000 --> 00:00:04,000\n- Cẩn thận!\n- Thấy rồi!\n\n"
        "2\n00:00:04,150 --> 00:00:05,200\nCúi xuống mau!\n"
    )
    # Bước 1: Parse SRT
    cues = parse_subtitles(raw)

    # Bước 2: Tách lượt thoại (split_dialogue_turns)
    split_cues = split_dialogue_turns(cues)
    assert len(split_cues) == 3

    # Bước 3: Gom câu nhanh
    # Nếu cue 2 và 3 cùng thuộc speaker_2 và gap < 300ms -> gom cue 2 và 3, giữ cue 1 riêng
    split_cues[1].speaker_id = "speaker_2"
    split_cues[2].speaker_id = "speaker_2"
    split_cues[2].start_ms = split_cues[1].end_ms + 100

    merged = merge_rapid_dialogue_cues(split_cues, max_gap_ms=300)
    assert len(merged) == 2
    assert merged[0].text == "Cẩn thận!"
    assert merged[1].text == "Thấy rồi! Cúi xuống mau!"


def test_merge_rapid_dialogue_vs_merge_short_cues_comparison():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import merge_rapid_dialogue_cues, merge_short_cues

    cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=1800, text="Được rồi.", speaker_id="spk_1"),
        SubtitleCue(index=2, start_ms=1950, end_ms=2800, text="Đi thôi!", speaker_id="spk_1"),
        SubtitleCue(index=3, start_ms=3200, end_ms=4000, text="Tôi đang chuẩn bị", speaker_id="spk_1"),
        SubtitleCue(index=4, start_ms=4100, end_ms=5000, text="đồ đạc xong rồi.", speaker_id="spk_1"),
    ]

    # merge_short_cues:
    # - Cue 1 & 2 kết thúc bằng dấu chấm/than -> BỊ CHẶN, không gom.
    # - Cue 2 & 3: gap = 3200 - 2800 = 400ms > 300ms -> không gom.
    # - Cue 3 & 4 là câu chưa xong ("Tôi đang chuẩn bị") -> ĐƯỢC GOM.
    # -> Kết quả merge_short_cues ra 3 cues.
    short_merged = merge_short_cues(cues, max_gap_ms=300)
    assert len(short_merged) == 3
    assert short_merged[0].text == "Được rồi."
    assert short_merged[1].text == "Đi thôi!"
    assert short_merged[2].text == "Tôi đang chuẩn bị đồ đạc xong rồi."

    # merge_rapid_dialogue_cues:
    # - Gom cả Cue 1 & 2 ("Được rồi. Đi thôi!")
    # - Cue 2 & 3: gap = 400ms > 300ms -> ngắt cụm.
    # - Gom cả Cue 3 & 4 ("Tôi đang chuẩn bị đồ đạc xong rồi.")
    # -> Kết quả merge_rapid_dialogue_cues ra đúng 2 cues hoàn chỉnh!
    rapid_merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
    assert len(rapid_merged) == 2
    assert rapid_merged[0].text == "Được rồi. Đi thôi!"
    assert rapid_merged[1].text == "Tôi đang chuẩn bị đồ đạc xong rồi."


def test_pipeline_e2e_merge_slots_and_serialize():
    from thuyet_minh.srt_utils import (
        compute_cue_slots,
        merge_rapid_dialogue_cues,
        parse_subtitles,
        serialize_srt,
    )

    raw_srt = (
        "1\n00:00:01,000 --> 00:00:01,800\nĐược rồi.\n\n"
        "2\n00:00:01,950 --> 00:00:02,800\nĐi thôi!\n\n"
        "3\n00:00:05,000 --> 00:00:06,500\nHẹn gặp lại sau.\n"
    )
    cues = parse_subtitles(raw_srt)
    # Gán cùng speaker cho 2 câu đầu
    cues[0].speaker_id = "spk_1"
    cues[1].speaker_id = "spk_1"
    cues[2].speaker_id = "spk_2"

    merged = merge_rapid_dialogue_cues(cues, max_gap_ms=300)
    assert len(merged) == 2
    assert merged[0].text == "Được rồi. Đi thôi!"
    assert merged[0].start_ms == 1000
    assert merged[0].end_ms == 2800

    # Phân bổ slot âm thanh chống đè (đổi nhân vật spk_1 -> spk_2 dùng khoảng thở 120ms)
    slotted = compute_cue_slots(merged, safety_gap_ms=80)
    assert slotted[0].slot_max_ms == 5000 - 1000 - 120

    # Xuất ngược ra SRT và đọc lại
    srt_output = serialize_srt(slotted)
    roundtrip = parse_subtitles(srt_output)
    assert len(roundtrip) == 2
    assert roundtrip[0].text == "Được rồi. Đi thôi!"
    assert roundtrip[1].text == "Hẹn gặp lại sau."

