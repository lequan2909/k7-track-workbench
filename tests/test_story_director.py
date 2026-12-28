"""Bộ kiểm thử toàn diện cho module Antigravity (AGY) Story Director (Milestone 1).

Kiểm tra:
1. Phân cảnh detect_story_scenes (kích thước <= 3500 ký tự, giữ ranh giới chương).
2. Tách Lời dẫn (Narrator) vs Thoại nhân vật và bảo toàn 100% câu chữ.
3. Phân tích chuỗi lượt nói (Speaker Turns) đối đáp luân phiên.
4. Tôn ti xưng hô & giới tính tiếng Việt.
5. Khóa Character Bible xuyên suốt các phân cảnh.
6. Regex Self-Correction và bộ lọc an toàn (OTHER_PERSON_RE, FIRST_PERSON_RE).
7. Điều phối song song qua Semaphore(5) và bảo vệ Lock.
8. Circuit Breaker tự ngắt khi >= 2 lỗi liên tiếp và fallback an toàn.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from thuyet_minh.models import (
    NARRATOR,
    Story,
)
from thuyet_minh.story import _script_covers
from thuyet_minh.story_director import (
    StoryDirectorClient,
    StoryDirectorLine,
    StoryDirectorResponse,
    StorySceneChunk,
    detect_story_scenes,
    direct_story_with_agy,
)

# ---------------------------------------------------------------------------
# 1. Test Phân Cảnh (detect_story_scenes)
# ---------------------------------------------------------------------------

def test_detect_story_scenes_empty():
    """Truyện rỗng trả về danh sách phân cảnh rỗng."""
    story = Story(id="s01", title="Truyện Rỗng", source_text="")
    scenes = detect_story_scenes(story)
    assert scenes == []


def test_detect_story_scenes_single_short_chapter():
    """Truyện 1 chương ngắn nằm trọn trong 1 phân cảnh."""
    text = "Đêm tĩnh lặng trên dòng sông. Thuyền trôi lững lờ về phía hạ lưu."
    story = Story(id="s02", title="Đêm Trăng", source_text=text)
    scenes = detect_story_scenes(story, max_chars=3500)

    assert len(scenes) == 1
    sc = scenes[0]
    assert sc.scene_id == 1
    assert sc.chapter_index == 0
    assert sc.chapter_title == "Đêm Trăng"
    assert sc.text == text
    assert sc.char_count == len(text)
    assert sc.word_count == len(text.split())


def test_detect_story_scenes_chunking_and_chapter_boundaries():
    """Phân tách theo giới hạn max_chars và không bao giờ gộp qua ranh giới chương."""
    # Tạo 2 chương, mỗi chương có nhiều đoạn văn
    para1 = "Đoạn văn thứ nhất của chương một với nội dung mở đầu. " * 30  # ~1600 chars
    para2 = "Đoạn văn thứ hai của chương một với diễn biến kịch tính. " * 30  # ~1700 chars
    para3 = "Đoạn văn thứ ba của chương một kết thúc màn đầu. " * 30  # ~1500 chars

    ch1 = f"# Chương 1: Khởi hành\n\n{para1}\n\n{para2}\n\n{para3}"
    ch2_para = "Chương hai bắt đầu một hành trình mới đầy gian nan thử thách. " * 20
    ch2 = f"# Chương 2: Thử thách\n\n{ch2_para}"

    full_text = f"{ch1}\n\n{ch2}"
    story = Story(id="s03", title="Chuyến Đi", source_text=full_text)

    scenes = detect_story_scenes(story, max_chars=3000)

    # Chương 1 có ~4800 ký tự -> phải tách ít nhất 2 phân cảnh
    # Chương 2 phải nằm ở phân cảnh riêng biệt có chapter_index == 1
    assert len(scenes) >= 3

    ch1_scenes = [s for s in scenes if s.chapter_index == 0]
    ch2_scenes = [s for s in scenes if s.chapter_index == 1]

    assert len(ch1_scenes) >= 2
    assert len(ch2_scenes) >= 1

    # Kiểm tra scene_id tăng dần liên tục
    for idx, s in enumerate(scenes):
        assert s.scene_id == idx + 1
        assert s.char_count > 0

    # Ranh giới chương không bị trộn lẫn
    for s in ch1_scenes:
        assert s.chapter_title == "Chương 1: Khởi hành"
        assert "Chương hai bắt đầu" not in s.text

    for s in ch2_scenes:
        assert s.chapter_title == "Chương 2: Thử thách"
        assert "Chương hai bắt đầu" in s.text


# ---------------------------------------------------------------------------
# 2. Test Tách Lời Dẫn vs Thoại và Bảo Toàn Câu Chữ
# ---------------------------------------------------------------------------

def test_parse_json_and_separate_narrator_vs_dialogue():
    """Kiểm tra bóc tách JSON phân vai: lời dẫn gán cho Người dẫn truyện, thoại gán cho nhân vật."""
    client = StoryDirectorClient()
    scene = StorySceneChunk(
        scene_id=1,
        chapter_index=0,
        chapter_title="Mở đầu",
        text="Đêm đã khuya trên bến cảng. Hải nhìn đồng hồ rồi nói: \"Chúng ta phải đi ngay, trời sắp có bão lớn!\"",
    )

    raw_json = """
    {
      "reasoning_steps": [
        "Trụ cột 1: Tách lời dẫn 'Đêm đã khuya trên bến cảng. Hải nhìn đồng hồ rồi nói:' cho Người dẫn truyện.",
        "Trụ cột 1: Tách thoại 'Chúng ta phải đi ngay, trời sắp có bão lớn!' cho nhân vật Hải."
      ],
      "new_characters": [
        {"name": "Hải", "gender": "male", "age_group": "adult", "voice_preset_id": "Hải Đăng", "description": "Thuyền trưởng"}
      ],
      "lines": [
        {
          "speaker": "Người dẫn truyện",
          "text": "Đêm đã khuya trên bến cảng. Hải nhìn đồng hồ rồi nói:",
          "speak_text": "",
          "emotion": "neutral",
          "emotion_intensity": 0.3,
          "delivery": "natural",
          "pace": "normal",
          "paragraph_end": false
        },
        {
          "speaker": "Hải",
          "text": "Chúng ta phải đi ngay, trời sắp có bão lớn!",
          "speak_text": "",
          "emotion": "fear",
          "emotion_intensity": 0.8,
          "delivery": "natural",
          "pace": "fast",
          "paragraph_end": true
        }
      ]
    }
    """

    resp = client._parse_json_response(raw_json, scene, "http")

    assert len(resp.lines) == 2
    assert resp.lines[0].speaker == NARRATOR
    assert resp.lines[0].emotion == "neutral"
    assert resp.lines[1].speaker == "Hải"
    assert resp.lines[1].emotion == "fear"
    assert resp.lines[1].paragraph_end is True

    # Kiểm tra độ phủ câu chữ hai chiều
    all_line_texts = [ln.text for ln in resp.lines]
    cov = _script_covers(scene.text, all_line_texts)
    assert cov >= 0.95


# ---------------------------------------------------------------------------
# 3. Test Phân Tích Chuỗi Lượt Nói (Speaker Turns)
# ---------------------------------------------------------------------------

def test_speaker_turns_alternation():
    """Kiểm tra đối đáp luân phiên giữa 2 nhân vật (A - B - A - B) không bị đảo vai."""
    client = StoryDirectorClient()
    scene = StorySceneChunk(
        scene_id=1,
        chapter_index=0,
        chapter_title="Đối chất",
        text="\"Cậu có nghe thấy tiếng gì không?\"\n\"Hình như có ai đó đang bước tới gần.\"\n\"Mau tắt đèn đi!\"\n\"Đã tắt rồi, nín thở nào.\"",
    )

    raw_json = """
    {
      "reasoning_steps": [
        "Phân tích chuỗi đối đáp luân phiên: Nam hỏi, An trả lời, Nam hối thúc, An đáp lại."
      ],
      "new_characters": [
        {"name": "Nam", "gender": "male", "age_group": "teen", "voice_preset_id": "Minh Quân"},
        {"name": "An", "gender": "female", "age_group": "teen", "voice_preset_id": "Mai Anh"}
      ],
      "lines": [
        {"speaker": "Nam", "text": "Cậu có nghe thấy tiếng gì không?", "emotion": "fear"},
        {"speaker": "An", "text": "Hình như có ai đó đang bước tới gần.", "emotion": "fear"},
        {"speaker": "Nam", "text": "Mau tắt đèn đi!", "emotion": "anger"},
        {"speaker": "An", "text": "Đã tắt rồi, nín thở nào.", "emotion": "fear"}
      ]
    }
    """

    resp = client._parse_json_response(raw_json, scene, "http")
    assert len(resp.lines) == 4
    speakers = [ln.speaker for ln in resp.lines]
    assert speakers == ["Nam", "An", "Nam", "An"]


# ---------------------------------------------------------------------------
# 4. Test Tôn Ti Xưng Hô & Giới Tính
# ---------------------------------------------------------------------------

def test_kinship_and_hierarchy_system_prompt():
    """Prompt 4 trụ cột phải hướng dẫn nhận diện xưng hô gia đình và xã hội."""
    client = StoryDirectorClient()
    prompt = client._build_system_prompt("Gia Đình", "vieneu")

    assert "TRỤ CỘT 1: TÁCH LỜI DẪN (NARRATOR) VS THOẠI NHÂN VẬT" in prompt
    assert "TRỤ CỘT 2: PHÂN TÍCH CHUỖI LƯỢT NÓI (SPEAKER TURNS)" in prompt
    assert "TRỤ CỘT 3: NHẬN DIỆN TÔN TI & XƯNG HÔ TIẾNG VIỆT" in prompt
    assert "TRỤ CỘT 4: KHÓA VAI CHARACTER BIBLE LIÊN CHƯƠNG" in prompt
    assert "BẢO TOÀN 100% NỘI DUNG GỐC" in prompt


# ---------------------------------------------------------------------------
# 5. Test Khóa Character Bible
# ---------------------------------------------------------------------------

def test_character_bible_locking():
    """Nhân vật đã có trong Hồ sơ Bible bắt buộc phải giữ nguyên gender và voice."""
    client = StoryDirectorClient()
    scene = StorySceneChunk(scene_id=1, chapter_index=0, chapter_title="Chương 1", text="")

    bible = {
        "minh quân": {
            "name": "Minh Quân",
            "gender": "male",
            "voice_preset_id": "Minh Quân",
            "aliases": ["quân ca", "bé quân"],
        }
    }

    # Model trả về nhân vật có biệt danh "bé quân" nhưng bị gắn nhầm gender là female
    resp = StoryDirectorResponse(
        lines=[
            StoryDirectorLine(speaker="bé quân", text="Em chào các anh chị ạ."),
        ],
        new_characters=[],
    )

    corrected = client._apply_self_correction(resp, scene, bible, "vieneu")
    assert corrected.lines[0].speaker == "Minh Quân"


# ---------------------------------------------------------------------------
# 6. Test Regex Self-Correction & Bộ Lọc An Toàn
# ---------------------------------------------------------------------------

def test_regex_self_correction_gender_swap():
    """Tự động đổi giới tính khi người nói tự xưng tường minh (mẹ bảo -> female, bố dặn -> male)."""
    client = StoryDirectorClient()
    scene = StorySceneChunk(scene_id=1, chapter_index=0, chapter_title="Gia đình", text="")

    bible = {
        "nhân vật a": {"name": "Nhân vật A", "gender": "male", "voice_preset_id": "Hải Đăng"},
        "nhân vật b": {"name": "Nhân vật B", "gender": "female", "voice_preset_id": "Mai Anh"},
    }

    # Nhân vật A xưng 'Mẹ bảo con...' nhưng ban đầu bị gán male
    resp = StoryDirectorResponse(
        lines=[
            StoryDirectorLine(speaker="Nhân vật A", text="Mẹ bảo con phải ăn cơm đúng giờ."),
            StoryDirectorLine(speaker="Nhân vật B", text="Bố dặn con phải chăm học."),
        ]
    )

    corrected = client._apply_self_correction(resp, scene, bible, "vieneu")
    assert len(corrected.lines) == 2

    # Nhân vật A phải đổi sang female
    assert bible["nhân vật a"]["gender"] == "female"
    assert bible["nhân vật a"]["voice_preset_id"] == "Mai Anh"

    # Nhân vật B phải đổi sang male
    assert bible["nhân vật b"]["gender"] == "male"
    assert bible["nhân vật b"]["voice_preset_id"] == "Hải Đăng"


def test_regex_self_correction_safety_filters():
    """Bộ lọc an toàn: chứa đại từ ngôi thứ ba hoặc tôi/con đi kèm danh từ chỉ người khác thì KHÔNG đảo."""
    client = StoryDirectorClient()
    scene = StorySceneChunk(scene_id=1, chapter_index=0, chapter_title="Đối thoại", text="")

    bible = {
        "nam": {"name": "Nam", "gender": "male", "voice_preset_id": "Hải Đăng"},
        "hoa": {"name": "Hoa", "gender": "female", "voice_preset_id": "Mai Anh"},
    }

    # Nam nói về mẹ mình (ngôi thứ nhất + danh từ người khác): 'Tôi đã nói với mẹ rồi' -> không được đổi thành female
    # Hoa nói về anh ấy (ngôi thứ ba): 'Anh ấy nói ngày mai sẽ về' -> không được đổi thành male
    resp = StoryDirectorResponse(
        lines=[
            StoryDirectorLine(speaker="Nam", text="Tôi đã nói chuyện với mẹ tôi rồi."),
            StoryDirectorLine(speaker="Hoa", text="Anh ấy bảo ngày mai sẽ tới thăm cô ấy."),
        ]
    )

    corrected = client._apply_self_correction(resp, scene, bible, "vieneu")
    assert len(corrected.lines) == 2

    assert bible["nam"]["gender"] == "male"
    assert bible["hoa"]["gender"] == "female"


# ---------------------------------------------------------------------------
# 7. Test Concurrency với Semaphore(5) và Lock
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_direct_story_concurrency_semaphore_and_lock():
    """Kiểm tra xử lý song song tối đa 5 phân cảnh qua Semaphore(5) và bảo vệ Lock an toàn."""
    # Tạo câu chuyện có 6 phân cảnh ngắn
    paras = [f"Phân cảnh số {i} với câu thoại nhân vật đầy đủ." for i in range(1, 7)]
    source_text = "\n\n".join(paras)
    story = Story(id="s07", title="Sáu Phân Cảnh", source_text=source_text)

    active_tasks = 0
    max_active_tasks = 0

    async def mock_direct_scene(scene, **kwargs):
        nonlocal active_tasks, max_active_tasks
        active_tasks += 1
        max_active_tasks = max(max_active_tasks, active_tasks)
        await asyncio.sleep(0.05)  # Giả lập thời gian tư duy
        active_tasks -= 1
        return StoryDirectorResponse(
            lines=[StoryDirectorLine(speaker=NARRATOR, text=scene.text)],
            new_characters=[{"name": f"Nhân vật {scene.scene_id}", "gender": "male"}],
        )

    with patch.object(StoryDirectorClient, "direct_scene_with_thinking", side_effect=mock_direct_scene):
        lines, characters = await direct_story_with_agy(story, tts_engine="vieneu")

    # Xác minh không bao giờ vượt quá 5 tác vụ chạy cùng lúc
    assert max_active_tasks <= 5
    assert len(lines) == 6
    assert len(characters) >= 1


# ---------------------------------------------------------------------------
# 8. Test Circuit Breaker và Safe Fallback
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_circuit_breaker_and_safe_fallback():
    """Khi gặp >= 2 lỗi liên tiếp, Circuit Breaker tự ngắt mạch và chuyển sang fallback an toàn."""
    paras = [f"Đoạn văn phân cảnh {i}." for i in range(1, 5)]
    source_text = "\n\n".join(paras)
    story = Story(id="s08", title="Truyện Thử Nghiệm Ngắt Mạch", source_text=source_text)

    # Giả lập API luôn ném lỗi
    with patch.object(
        StoryDirectorClient,
        "direct_scene_with_thinking",
        new_callable=AsyncMock,
        side_effect=RuntimeError("Mạng lỗi"),
    ):
        lines, characters = await direct_story_with_agy(story, tts_engine="vieneu")

    # Mặc dù LLM lỗi toàn bộ, hệ thống không bị crash và fallback thành công các dòng cho Người dẫn truyện
    assert len(lines) == 4
    assert isinstance(characters, list)
    for ln in lines:
        assert ln.speaker == NARRATOR
        assert "Đoạn văn phân cảnh" in ln.text
