"""Unit tests for Dynamic Gemini Voice Director (v8_dynamic)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from thuyet_minh.models import SubtitleCue
from thuyet_minh.srt_utils import (
    build_movie_character_bible,
    direct_script_with_gemini,
    normalize_acting_emotion,
)


def test_normalize_acting_emotion():
    # Angry variants
    for em in ["anger", "angry", "Tức giận", "phẫn nộ", "threatening", "disgust"]:
        assert normalize_acting_emotion(em) == "angry"

    # Happy variants
    for em in ["joy", "happy", "Vui vẻ", "hạnh phúc", "playful", "excited"]:
        assert normalize_acting_emotion(em) == "happy"

    # Sad variants
    for em in ["sadness", "sad", "Đau buồn", "despair", "nghẹn ngào", "khóc"]:
        assert normalize_acting_emotion(em) == "sad"

    # Normal variants / Fallback
    for em in ["neutral", "normal", "bình thường", "deliberate", "unknown", ""]:
        assert normalize_acting_emotion(em) == "normal"


@pytest.mark.asyncio
async def test_build_movie_character_bible_dynamic_ensemble():
    fake_response = {
        "choices": [
            {
                "message": {
                    "content": """
```json
{
  "summary": "Phim hoạt hình hành động giả tưởng",
  "characters": [
    {
      "name": "Aang",
      "aliases": ["Thế thần"],
      "gender": "male",
      "age_group": "teen",
      "voice_actor": "algieba",
      "voice_preset_id": "algieba",
      "description": "Cậu bé Avatar tinh nghịch, nhanh nhẹn"
    },
    {
      "name": "Katara",
      "aliases": ["Ngự thủy sư"],
      "gender": "female",
      "age_group": "teen",
      "voice_actor": "kore",
      "voice_preset_id": "kore",
      "description": "Nữ chiến binh dũng cảm, cá tính"
    }
  ]
}
```
"""
                }
            }
        ]
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = fake_response
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        bible = await build_movie_character_bible(
            title="Avatar The Last Airbender",
            api_base_url="https://llm.test/v1",
            api_key="test-key",
            target_engine="v8_dynamic",
            detected_characters=["Aang", "Katara"],
        )

        assert "characters" in bible
        chars = bible["characters"]
        assert len(chars) == 2
        assert chars[0]["voice_actor"] == "algieba"
        assert chars[1]["voice_actor"] == "kore"

        # Check prompt sent to LLM contains dynamic actors
        sent_body = mock_post.call_args[1]["json"]
        user_prompt = sent_body["messages"][1]["content"]
        assert "fenrir" in user_prompt
        assert "algieba" in user_prompt
        assert "kore" in user_prompt


@pytest.mark.asyncio
async def test_direct_script_with_gemini_dynamic_ensemble():
    cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=3000, text="Dừng lại ngay!"),
        SubtitleCue(index=2, start_ms=4000, end_ms=6000, text="Chúng ta đã thắng rồi!"),
        SubtitleCue(index=3, start_ms=7000, end_ms=9000, text="Mọi chuyện đã kết thúc rồi sao?"),
    ]

    fake_response = {
        "choices": [
            {
                "message": {
                    "content": """
[
  {
    "id": 1,
    "display_text": "Dừng lại ngay!",
    "speak_text": "Dừng lại ngay!",
    "character": "Katara",
    "gender": "female",
    "voice_actor": "kore",
    "voice_preset_id": "kore",
    "emotion": "angry",
    "style": "tức giận"
  },
  {
    "id": 2,
    "display_text": "Chúng ta đã thắng rồi!",
    "speak_text": "Chúng ta đã thắng rồi!",
    "character": "Aang",
    "gender": "male",
    "voice_actor": "algieba",
    "voice_preset_id": "algieba",
    "emotion": "happy",
    "style": "vui sướng"
  },
  {
    "id": 3,
    "display_text": "Mọi chuyện đã kết thúc rồi sao?",
    "speak_text": "Mọi chuyện đã kết thúc rồi sao?",
    "character": "Katara",
    "gender": "female",
    "voice_actor": "kore",
    "voice_preset_id": "kore",
    "emotion": "sad",
    "style": "u buồn"
  }
]
"""
                }
            }
        ]
    }

    bible = {
        "characters": [
            {"name": "Aang", "gender": "male", "voice_actor": "algieba", "voice_preset_id": "algieba"},
            {"name": "Katara", "gender": "female", "voice_actor": "kore", "voice_preset_id": "kore"},
        ]
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = fake_response
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        directed = await direct_script_with_gemini(
            cues=cues,
            api_base_url="https://llm.test/v1",
            api_key="test-key",
            target_engine="v8_dynamic",
            character_bible=bible,
        )

        assert len(directed) == 3
        assert directed[0].voice_actor == "kore"
        assert directed[0].emotion == "angry"

        assert directed[1].voice_actor == "algieba"
        assert directed[1].emotion == "happy"

        assert directed[2].voice_actor == "kore"
        assert directed[2].emotion == "sad"


@pytest.mark.asyncio
async def test_direct_script_alias_resolution_and_turn_tracking():
    """Verify that temporary subtitle tags like 'robot 1' / 'robot 2' resolve to canonical character names and locked voices."""
    cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=3000, text="Khảo sát chuyên sâu nhân loại hậu tận thế"),
        SubtitleCue(index=2, start_ms=4000, end_ms=6000, text="Sát sạt thôi mà! Mìn cũ rích rồi."),
    ]

    fake_response = {
        "choices": [
            {
                "message": {
                    "content": """
[
  {
    "id": 1,
    "display_text": "Khảo sát chuyên sâu nhân loại hậu tận thế",
    "speak_text": "Khảo sát chuyên sâu nhân loại hậu tận thế",
    "character": "robot 1",
    "gender": "male",
    "voice_actor": "fenrir",
    "voice_preset_id": "fenrir",
    "emotion": "normal",
    "style": "khoa học",
    "reason": "Robot 1 phân tích khoa học xã hội"
  },
  {
    "id": 2,
    "display_text": "Sát sạt thôi mà! Mìn cũ rích rồi.",
    "speak_text": "Sát sạt thôi mà! Mìn cũ rích rồi.",
    "character": "robot 2",
    "gender": "female",
    "voice_actor": "callirrhoe",
    "voice_preset_id": "callirrhoe",
    "emotion": "happy",
    "style": "tếu táo",
    "reason": "Robot 2 đùa cợt lạc quan"
  }
]
"""
                }
            }
        ]
    }

    bible = {
        "characters": [
            {
                "name": "11-45-G",
                "aliases": ["robot 1", "robot kim tự tháp"],
                "gender": "female",
                "voice_actor": "kore",
                "voice_preset_id": "kore",
            },
            {
                "name": "K-VRC",
                "aliases": ["robot 2", "robot đỏ", "robot lùn"],
                "gender": "male",
                "voice_actor": "algieba",
                "voice_preset_id": "algieba",
            },
        ]
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = fake_response
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        directed = await direct_script_with_gemini(
            cues=cues,
            api_base_url="https://llm.test/v1",
            api_key="test-key",
            target_engine="v8_dynamic",
            character_bible=bible,
        )

        assert len(directed) == 2
        # 'robot 1' resolves to '11-45-G' (female, kore)
        assert directed[0].character == "11-45-G"
        assert directed[0].gender == "female"
        assert directed[0].voice_actor == "kore"

        # 'robot 2' resolves to 'K-VRC' (male, algieba)
        assert directed[1].character == "K-VRC"
        assert directed[1].gender == "male"
        assert directed[1].voice_actor == "algieba"

