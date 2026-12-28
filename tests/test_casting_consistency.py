"""Phân vai nhất quán: thẻ SDH đáng tin, khóa Hồ sơ chính xác, hậu kiểm 0 token, rà lại thẻ mơ hồ."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from thuyet_minh.models import SubtitleCue
from thuyet_minh.sdh_matcher import SDHCue
from thuyet_minh.srt_utils import (
    _consolidate_casting,
    _match_bible_lock,
    _reliable_sdh_tags,
    _tag_purity,
    direct_script_with_gemini,
)


def _cue(i, st, en, text="x", character="", voice="", gender="male"):
    return SubtitleCue(index=i, start_ms=st, end_ms=en, text=text, character=character,
                       voice_preset_id=voice, voice_actor=voice, gender=gender)


def _sdh(i, st, en, text, tag="", character=""):
    return SDHCue(index=i, start_ms=st, end_ms=en, text=text, speaker_tag=tag, character=character or tag)


def test_reliable_tags_skip_split_turns_multi_generic_and_inherited():
    cues = [
        _cue(1, 0, 2000),          # thẻ thật, câu SDH riêng
        _cue(2, 3000, 3600),       # lượt 1 tách từ câu SDH 2 người
        _cue(3, 3600, 4200),       # lượt 2 cùng câu SDH đó
        _cue(4, 5000, 7000),       # câu SDH có 2 lượt thoại trong 1 câu Việt
        _cue(5, 8000, 9000),       # thẻ chung chung MAN
        _cue(6, 10000, 11000),     # hiệu ứng âm thanh
        _cue(7, 12000, 13000),     # tên kế thừa (in nghiêng), không có speaker_tag
        _cue(8, 14000, 15000),     # thẻ 'robot 1' (không phải generic)
    ]
    sdh = [
        _sdh(1, 0, 2000, "[XBOT] Hello there.", "XBOT"),
        _sdh(2, 3000, 4200, "[Claud] Hello?", "Claud"),
        _sdh(3, 5000, 7000, "- [Claud] Yes? - [Rat Man] No.", "Claud"),
        _sdh(4, 8000, 9000, "[MAN] Hey!", "MAN"),
        _sdh(5, 10000, 11000, "[gasps] Oh!", "gasps"),
        _sdh(6, 12000, 13000, "Still talking.", "", character="XBOT"),
        _sdh(7, 14000, 15000, "[ROBOT 1] Beep.", "ROBOT 1"),
    ]
    tags = _reliable_sdh_tags(cues, sdh)
    assert tags == {1: "xbot", 2: "", 3: "", 4: "", 5: "", 6: "", 7: "", 8: "robot 1"}


def test_match_bible_lock_no_substring_collisions():
    a, b, sokka, zuko, ai, xbot = ({"name": n} for n in ("A", "B", "Sokka", "Zuko", "Ai", "XBOT 4000"))
    lookup = {"robot 1": a, "robot 12": b, "sokka": sokka, "hoàng tử zuko": zuko, "ai": ai, "xbot 4000": xbot,
              "k-vrc": a}
    assert _match_bible_lock("Robot 1", lookup) is a
    assert _match_bible_lock("robot 12", lookup) is b
    assert _match_bible_lock("robot 12 nói", lookup) is None  # không đoán theo chuỗi con
    assert _match_bible_lock("K-VRC (robot)", lookup) is a  # bỏ phần trong ngoặc rồi khớp chính xác
    assert _match_bible_lock("XBOT", lookup) is xbot  # phần đầu của đúng 1 tên trong Hồ sơ
    for other in ("Cha của Sokka", "Lính của Zuko", "Hoàng tử", "Ai đó", "robot"):
        assert _match_bible_lock(other, lookup) is None, other


def test_reliable_tags_reject_delivery_colon_italic_and_mixed():
    cues = [_cue(1, 0, 3000), _cue(2, 4000, 7000), _cue(3, 8000, 11000), _cue(4, 12000, 15000), _cue(5, 16000, 20000)]
    sdh = [
        _sdh(1, 0, 3000, "[laughs] That's funny.", "laughs"),
        _sdh(2, 4000, 7000, "<i>- [AANG] Where?</i> <i>- Over here.</i>", "AANG"),
        _sdh(3, 8000, 11000, "KATARA: Aang! AANG: Coming.", "KATARA"),
        _sdh(4, 12000, 15000, "Where are you? [AANG] Here.", "AANG"),
        _sdh(5, 16000, 18000, "[ZUKO] Stop.", "ZUKO"),
        _sdh(6, 18000, 20000, "[IROH] Calm down.", "IROH"),  # câu Việt 5 gộp 2 người nói
    ]
    assert _reliable_sdh_tags(cues, sdh) == {1: "", 2: "", 3: "", 4: "", 5: ""}


def test_consolidate_by_tag_and_one_voice_per_character():
    cues = [
        _cue(1, 0, 1, character="XBOT", voice="algieba"),
        _cue(2, 2, 3, character="XBOT", voice="algieba"),
        _cue(3, 4, 5, character="XBOT", voice="algieba"),
        _cue(4, 6, 7, character="11-45-G", voice="autonoe", gender="female"),  # thiểu số trong thẻ 'robot 1'
        _cue(5, 8, 9, character="K-VRC", voice="orus"),
        _cue(6, 10, 11, character="K-VRC", voice="umbriel"),  # cùng nhân vật nhưng lô khác chọn giọng khác
        _cue(7, 12, 13, character="K-VRC", voice="orus"),
    ]
    tags = {1: "robot 1", 2: "robot 1", 3: "robot 1", 4: "robot 1", 5: "", 6: "", 7: ""}
    assert _tag_purity(cues, tags) == 0.75
    changed, ambiguous = _consolidate_casting(cues, tags, use_tags=True)
    assert ambiguous == []
    assert (cues[3].character, cues[3].voice_preset_id, cues[3].gender) == ("XBOT", "algieba", "male")
    assert cues[5].voice_preset_id == "orus"
    assert changed == 2

    # Tên vai chung chung và giới tính khác nhau: không bị ép chung 1 giọng
    cs = [_cue(1, 0, 1, character="Cảnh sát", voice="Anh Khôi"), _cue(2, 1, 2, character="Cảnh sát", voice="Anh Khôi"),
          _cue(3, 2, 3, character="Cảnh sát", voice="Trúc Ly", gender="female"),
          _cue(4, 3, 4, character="Kim", voice="kore", gender="female"), _cue(5, 4, 5, character="Kim", voice="orus")]
    _consolidate_casting(cs, {}, use_tags=False)
    assert [c.voice_preset_id for c in cs] == ["Anh Khôi", "Anh Khôi", "Trúc Ly", "kore", "orus"]


def test_consolidate_prefers_bible_character_in_tag_group():
    cues = [_cue(i, i, i + 1, character="Cậu bé", voice="preset_vi_child_boy") for i in range(1, 4)]
    cues += [_cue(i, i, i + 1, character="Aang", voice="preset_vi_dang_khuyet") for i in range(4, 8)]
    tags = {i: "aang" for i in range(1, 5)}
    _consolidate_casting(cues, tags, use_tags=True, bible_names={"Aang"})
    assert {c.character for c in cues} == {"Aang"}
    assert {c.voice_preset_id for c in cues} == {"preset_vi_dang_khuyet"}
    assert _tag_purity(cues, tags) == 1.0


def test_consolidate_skips_tags_when_sdh_unreliable_and_flags_ambiguous():
    cues = [_cue(i, i, i + 1, character=("A" if i % 2 else "B"), voice=("v1" if i % 2 else "v2")) for i in range(1, 5)]
    tags = {c.index: "robot 2" for c in cues}
    changed, ambiguous = _consolidate_casting(cues, tags, use_tags=False)
    assert (changed, ambiguous) == (0, [])
    assert [c.character for c in cues] == ["A", "B", "A", "B"]
    _, ambiguous = _consolidate_casting(cues, tags, use_tags=True)
    assert ambiguous == ["robot 2"]  # 50/50 -> để Gemini rà lại


def _llm(content):
    r = MagicMock()
    r.status_code = 200
    r.raise_for_status.return_value = None
    r.json.return_value = {"choices": [{"message": {"content": content}}]}
    return r


@pytest.mark.asyncio
async def test_director_sends_sdh_speaker_and_reviews_ambiguous_tag():
    cues = [_cue(i, i * 3000, i * 3000 + 2000, text=f"Câu {i}") for i in range(1, 5)]
    sdh = [_sdh(i, i * 3000, i * 3000 + 2000, f"[robot 2] line {i}", "robot 2") for i in range(1, 5)]
    casting = [
        {"id": i, "display_text": f"Câu {i}", "speak_text": f"Câu {i}", "character": ("K-VRC" if i % 2 else "11-45-G"),
         "gender": ("male" if i % 2 else "female"), "voice_preset_id": ("orus" if i % 2 else "autonoe")}
        for i in range(1, 5)
    ]
    bible = {"characters": [
        {"name": "K-VRC", "gender": "male", "voice_preset_id": "orus"},
        {"name": "11-45-G", "gender": "female", "voice_preset_id": "autonoe"},
    ]}

    async def fake_post(url, headers=None, json=None):
        if json["messages"][0]["role"] == "system":
            return _llm(__import__("json").dumps(casting, ensure_ascii=False))
        return _llm('{"tag_map": {"robot 2": "k-vrc"}}')  # khác hoa thường -> vẫn ánh xạ về tên gốc

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.side_effect = fake_post
        out = await direct_script_with_gemini(
            cues=cues, api_base_url="https://llm.test/v1", api_key="k", target_engine="omnivoice",
            character_bible=bible, sdh_cues=sdh,
        )
        first_payload = json.loads(mock_post.call_args_list[0][1]["json"]["messages"][1]["content"])
        system_prompt = mock_post.call_args_list[0][1]["json"]["messages"][0]["content"]

    assert all(item.get("sdh_speaker") == "robot 2" for item in first_payload)
    assert "sdh_speaker" in system_prompt
    assert mock_post.call_count == 2  # 1 lô phân vai + 1 lệnh rà lại thẻ mơ hồ
    assert {(c.character, c.voice_preset_id, c.gender) for c in out} == {("K-VRC", "orus", "male")}


@pytest.mark.asyncio
@pytest.mark.parametrize("review_reply", ["boom", '{"tag_map": ["A"]}', '"text"'])
async def test_director_review_failure_keeps_first_pass(review_reply):
    cues = [_cue(i, i * 3000, i * 3000 + 2000, text=f"Câu {i}") for i in range(1, 5)]
    sdh = [_sdh(i, i * 3000, i * 3000 + 2000, f"[robot 2] line {i}", "robot 2") for i in range(1, 5)]
    casting = [
        {"id": i, "display_text": f"Câu {i}", "speak_text": f"Câu {i}", "character": ("A" if i % 2 else "B"),
         "gender": "male", "voice_preset_id": ("fenrir" if i % 2 else "orus")}
        for i in range(1, 5)
    ]

    async def fake_post(url, headers=None, json=None):
        if json["messages"][0]["role"] == "system":
            return _llm(__import__("json").dumps(casting))
        if review_reply == "boom":
            raise RuntimeError("boom")
        return _llm(review_reply)

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.side_effect = fake_post
        out = await direct_script_with_gemini(
            cues=cues, api_base_url="https://llm.test/v1", api_key="k", target_engine="omnivoice", sdh_cues=sdh,
        )
    assert [c.character for c in out] == ["A", "B", "A", "B"]


@pytest.mark.asyncio
async def test_director_no_sdh_speaker_when_timeline_unreliable():
    cues = [_cue(1, 0, 2000, text="Câu 1")]
    sdh = [_sdh(1, 0, 2000, "[XBOT] Hi.", "XBOT")]

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = _llm("[]")
        await direct_script_with_gemini(cues=cues, api_base_url="https://llm.test/v1", api_key="k",
                                        target_engine="omnivoice", sdh_cues=sdh, sdh_reliable=False)
        payload = json.loads(mock_post.call_args[1]["json"]["messages"][1]["content"])
    assert "sdh_speaker" not in payload[0]
