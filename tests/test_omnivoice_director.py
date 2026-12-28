"""Tests cho Gemini Director nhánh OmniVoice v9 và đóng gói kho giọng v9."""

import json
import tarfile
import wave
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from thuyet_minh.colab_runner import build_omnivoice_bank_archive
from thuyet_minh.models import SubtitleCue
from thuyet_minh.srt_utils import (
    _resolve_omnivoice_voice,
    build_movie_character_bible,
    direct_script_with_gemini,
)


def _mock_llm(content: str):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    mock_resp.raise_for_status.return_value = None
    return mock_resp


def test_resolve_omnivoice_voice():
    assert _resolve_omnivoice_voice("kore", "female") == "kore"
    assert _resolve_omnivoice_voice("nam_bac_chinh", "male") == "algieba"  # ID cũ
    assert _resolve_omnivoice_voice("preset_vi_child_boy", "male") == "tre_em_trai"
    assert _resolve_omnivoice_voice("Hải Đăng", "female", "child") == "tre_em_gai"
    assert _resolve_omnivoice_voice("Anh Khôi", "male") == "fenrir"  # tên VieNeu -> mặc định


@pytest.mark.asyncio
async def test_bible_omnivoice_uses_ensemble_catalog_and_children():
    content = json.dumps(
        {
            "summary": "x",
            "characters": [
                {"name": "Petey", "gender": "male", "age_group": "child", "voice_preset_id": "preset_vi_child_boy"},
                {"name": "Hắc Long", "gender": "male", "age_group": "adult", "voice_preset_id": "umbriel"},
            ],
        }
    )
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = _mock_llm(content)
        bible = await build_movie_character_bible(
            title="Phim", api_base_url="https://llm.test/v1", api_key="k", target_engine="omnivoice"
        )
        prompt = mock_post.call_args[1]["json"]["messages"][1]["content"]

    assert "tre_em_trai" in prompt and "umbriel" in prompt
    assert "Anh Khôi" not in prompt  # không còn luật tên giọng VieNeu
    chars = bible["characters"]
    assert chars[0]["voice_preset_id"] == "tre_em_trai"
    assert chars[1]["voice_actor"] == "umbriel"


@pytest.mark.asyncio
async def test_director_omnivoice_parses_acting_plan():
    cues = [
        SubtitleCue(index=1, start_ms=0, end_ms=2000, text="Mày dám à?"),
        SubtitleCue(index=2, start_ms=3000, end_ms=5000, text="Con xin lỗi mẹ."),
    ]
    content = json.dumps(
        [
            {
                "id": 1, "display_text": "Mày dám à?", "speak_text": "[0.5] Mày dám à?",
                "character": "robot 1", "gender": "male", "voice_preset_id": "fenrir",
                "emotion": "anger", "emotion_intensity": 1.7, "delivery": "explosive",
                "pace": "fast", "pause_before_ms": 400, "nonverbal_cue": "[dissatisfaction-hnn]",
            },
            {
                "id": 2, "display_text": "Con xin lỗi mẹ.", "speak_text": "Con xin lỗi mẹ.",
                "character": "Bé Na", "gender": "female", "voice_preset_id": "tre_em_gai",
                "emotion": "buồn bã", "delivery": "lạ", "pace": "chậm", "nonverbal_cue": "[breath]",
            },
        ],
        ensure_ascii=False,
    )
    bible = {
        "characters": [
            {"name": "Hắc Long", "aliases": ["robot 1"], "gender": "male", "voice_preset_id": "umbriel"},
        ]
    }
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = _mock_llm(content)
        out = await direct_script_with_gemini(
            cues=cues, api_base_url="https://llm.test/v1", api_key="k",
            target_engine="omnivoice", character_bible=bible,
        )
        system_prompt = mock_post.call_args[1]["json"]["messages"][0]["content"]

    assert "emotion_intensity" in system_prompt and "[surprise-oh]" in system_prompt
    assert "Viết thường 100%" not in system_prompt  # không còn luật F5
    # OmniVoice không có tham số nào cho các trường này -> không yêu cầu Gemini sinh ra
    for unused in ("bass_boost", "style", "delivery", "voice_actor", "\"speed\""):
        assert unused not in system_prompt, unused

    a, b = out
    assert a.character == "Hắc Long" and a.voice_preset_id == "umbriel" and a.voice_actor == "umbriel"
    assert a.speak_text == "Mày dám à?"  # nhãn [0.5] bị loại
    assert a.emotion == "anger" and a.emotion_intensity == 1.0  # bị kẹp về [0, 1]
    assert (a.delivery, a.pace, a.pause_before_ms) == ("explosive", "fast", 400)
    assert a.nonverbal_cue == "[dissatisfaction-hnn]"

    assert b.voice_preset_id == "tre_em_gai" and b.gender == "female"
    assert b.emotion == "sadness"  # 'buồn bã' quy về nhãn v9
    assert (b.delivery, b.pace, b.nonverbal_cue) == ("natural", "normal", None)


def _wav(path, sec=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(np.zeros(int(24000 * sec), dtype=np.int16).tobytes())


def test_build_omnivoice_bank_archive(tmp_path):
    dyn = tmp_path / "dynamic_bank"
    _wav(dyn / "fenrir" / "normal.wav")
    _wav(dyn / "fenrir" / "angry.wav")
    golden = tmp_path / "golden.json"
    golden.write_text(
        json.dumps(
            {
                "fenrir": {
                    "normal": {"text": "Câu đầy đủ.", "duration": 6.0, "orig_duration": 6.0},
                    "angry": {"text": "Câu bị cắt dở", "duration": 7.0, "orig_duration": 9.5},
                }
            }
        ),
        encoding="utf-8",
    )
    custom = tmp_path / "custom"
    _wav(custom / "hai_dang" / "normal.wav")
    (custom / "hai_dang" / "normal.txt").write_text("Xin chào.", encoding="utf-8")

    out = build_omnivoice_bank_archive(tmp_path / "bank.tar.gz", dyn, golden, custom)
    assert out is not None
    with tarfile.open(out) as tar:
        names = set(tar.getnames())
        assert {"fenrir/normal.wav", "fenrir/angry.wav", "hai_dang/normal.wav", "hai_dang/normal.txt"} <= names
        assert "fenrir/normal.txt" in names
        # Clip đã bị cắt thì không kèm transcript lệch
        assert "fenrir/angry.txt" not in names
        assert tar.extractfile("fenrir/normal.txt").read().decode() == "Câu đầy đủ."


def test_build_omnivoice_bank_archive_empty(tmp_path):
    assert build_omnivoice_bank_archive(tmp_path / "x.tar.gz", tmp_path / "a", tmp_path / "b.json", tmp_path / "c") is None


def test_mild_anger_is_read_as_neutral():
    from thuyet_minh.srt_utils import _apply_acting_plan

    cue = SubtitleCue(index=1, start_ms=0, end_ms=1000, text="Bộ hai mươi tuổi hay gì?")
    _apply_acting_plan(cue, {"emotion": "anger", "emotion_intensity": 0.5})
    assert cue.emotion == "neutral"
    _apply_acting_plan(cue, {"emotion": "anger", "emotion_intensity": 0.8})
    assert cue.emotion == "anger"
    _apply_acting_plan(cue, {"emotion": "anger"})  # thiếu intensity: không đoán là giận nhẹ
    assert cue.emotion == "anger"
    _apply_acting_plan(cue, {"emotion": "anger", "emotion_intensity": 0.4, "delivery": "shouting"})
    assert cue.emotion == "anger"
