"""Bộ kiểm thử đơn vị và tích hợp cho module agy_director.py.

Bao gồm:
- Data Models (SceneChunk, AGYDirectorResponse)
- Thuật toán phân đoạn phân cảnh điện ảnh (detect_scene_boundaries)
- Hàm kiểm định toàn vẹn kịch bản (_validate_cues_integrity)
- Khởi tạo AGYVoiceDirectorClient & Autonomous Tool Use (_execute_cast_lookup_tool)
- Autonomous Self-Correction (mâu thuẫn giới tính & Character Bible lock)
- Hàm cầu nối direct_script_with_agy kèm 3-Tier Fallback & Circuit Breaker
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from thuyet_minh.agy_director import (
    AGYDirectorResponse,
    AGYVoiceDirectorClient,
    SceneChunk,
    _merge_character_bible,
    _validate_cues_integrity,
    detect_scene_boundaries,
    direct_script_with_agy,
)
from thuyet_minh.models import SubtitleCue


def _make_cues(count: int, gap_ms: int = 1000, duration_ms: int = 800) -> list[SubtitleCue]:
    """Hàm bổ trợ tạo danh sách câu thoại mẫu."""
    cues: list[SubtitleCue] = []
    t = 1000
    for i in range(1, count + 1):
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=t,
                end_ms=t + duration_ms,
                text=f"Câu thoại số {i}",
                gender="male",
                voice_preset_id="Hải Đăng",
                speak_text=f"Câu thoại số {i}",
            )
        )
        t += duration_ms + gap_ms
    return cues


# ---------------------------------------------------------------------------
# 1. Kiểm thử Data Models
# ---------------------------------------------------------------------------

def test_scene_chunk_properties():
    cues = _make_cues(5, gap_ms=200, duration_ms=1000)
    chunk = SceneChunk(
        scene_id=1,
        cues=cues,
        start_ms=cues[0].start_ms,
        end_ms=cues[-1].end_ms,
        boundary_gap_ms=3500,
    )
    assert chunk.num_cues == 5
    assert chunk.duration_ms == cues[-1].end_ms - cues[0].start_ms
    assert chunk.duration_sec == chunk.duration_ms / 1000.0


def test_agy_director_response_defaults():
    resp = AGYDirectorResponse()
    assert resp.reasoning_steps == []
    assert resp.character_bible == {}
    assert resp.directed_cues == []
    assert resp.confidence_score == 1.0
    assert resp.backend_used == "auto"
    assert resp.tool_calls_made == []


# ---------------------------------------------------------------------------
# 2. Kiểm thử detect_scene_boundaries
# ---------------------------------------------------------------------------

def test_detect_scene_boundaries_empty():
    assert detect_scene_boundaries([]) == []


def test_detect_scene_boundaries_single_scene():
    cues = _make_cues(100)
    scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180)
    assert len(scenes) == 1
    assert scenes[0].scene_id == 1
    assert scenes[0].num_cues == 100
    assert scenes[0].boundary_gap_ms == 0


def test_detect_scene_boundaries_with_large_gap():
    # Tạo 300 câu với một khoảng lặng 5000ms tại câu 140 (index 139)
    cues: list[SubtitleCue] = []
    t = 0
    for i in range(1, 301):
        if i == 140:
            t += 5000
        else:
            t += 1000
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=t,
                end_ms=t + 800,
                text=f"Câu {i}",
                gender="male",
                speak_text=f"Câu {i}",
            )
        )
        t += 800

    scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180, min_gap_ms=3000)
    assert len(scenes) == 2
    assert scenes[0].num_cues == 139
    assert scenes[0].boundary_gap_ms >= 3000
    assert scenes[1].num_cues == 161


def test_detect_scene_boundaries_no_large_gap():
    # Tạo 300 câu không có gap >= 3000ms, max gap là 2200ms tại câu 160 (index 159)
    cues: list[SubtitleCue] = []
    t = 0
    for i in range(1, 301):
        if i == 160:
            t += 2200
        else:
            t += 500
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=t,
                end_ms=t + 400,
                text=f"Câu {i}",
                gender="male",
                speak_text=f"Câu {i}",
            )
        )
        t += 400

    scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180, min_gap_ms=3000)
    assert len(scenes) == 2
    assert scenes[0].num_cues == 159
    assert scenes[0].boundary_gap_ms == 2200


def test_detect_scene_boundaries_overlapping_cues():
    # 200 câu với thời gian chồng lấn nhẹ (gap = -50ms)
    cues: list[SubtitleCue] = []
    t = 0
    for i in range(1, 201):
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=t,
                end_ms=t + 1000,
                text=f"Câu {i}",
                gender="female",
                speak_text=f"Câu {i}",
            )
        )
        t += 950  # end_ms=1000 > next start_ms=950 => gap = -50ms

    scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180)
    assert len(scenes) == 2
    assert scenes[0].num_cues <= 180


# ---------------------------------------------------------------------------
# 3. Kiểm thử _validate_cues_integrity
# ---------------------------------------------------------------------------

def test_validate_cues_integrity_success():
    orig = _make_cues(10)
    res = [c.model_copy() for c in orig]
    assert _validate_cues_integrity(res, orig) is True


def test_validate_cues_integrity_empty():
    assert _validate_cues_integrity([], []) is True


def test_validate_cues_integrity_failures():
    orig = _make_cues(5)

    # 1. Lệch độ dài
    assert _validate_cues_integrity(orig[:4], orig) is False

    # 2. Sai index
    bad_idx = [c.model_copy() for c in orig]
    bad_idx[0].index = 999
    assert _validate_cues_integrity(bad_idx, orig) is False

    # 3. Lệch timestamp
    bad_time = [c.model_copy() for c in orig]
    bad_time[1].start_ms += 100
    assert _validate_cues_integrity(bad_time, orig) is False

    # 4. Thiếu text và speak_text
    bad_text = [c.model_copy() for c in orig]
    bad_text[2].text = ""
    bad_text[2].speak_text = ""
    assert _validate_cues_integrity(bad_text, orig) is False

    # 5. Giới tính không hợp lệ
    bad_gender = [c.model_copy() for c in orig]
    bad_gender[3].gender = "unknown"
    assert _validate_cues_integrity(bad_gender, orig) is False

    # 6. Sai kiểu đối tượng
    assert _validate_cues_integrity("not_a_list", orig) is False  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Kiểm thử AGYVoiceDirectorClient Initialization & Tool Use
# ---------------------------------------------------------------------------

def test_agy_client_init():
    client = AGYVoiceDirectorClient(
        model="gemini-3.8-flash-high",
        reasoning_budget=2048,
        effort="medium",
        timeout=60.0,
        backend="http",
        enable_tools=False,
        api_base_url="http://localhost:8080/v1",
        api_key="secret-key",
    )
    assert client.model == "gemini-3.8-flash-high"
    assert client.reasoning_budget == 2048
    assert client.effort == "medium"
    assert client.timeout == 60.0
    assert client.backend == "http"
    assert client.enable_tools is False
    assert client.api_base_url == "http://localhost:8080/v1"
    assert client.api_key == "secret-key"


@pytest.mark.asyncio
async def test_cast_lookup_tool_success():
    client = AGYVoiceDirectorClient()
    mock_meta = {
        "cast": ["Walker Scobell", "Leah Sava Jeffries", "Aryan Simhadri"],
        "description": "Percy Jackson embarks on a dangerous quest across America.",
        "resolved_imdb_id": "tt12324366",
    }

    with patch("thuyet_minh.stremio_client.fetch_meta", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = mock_meta
        logs: list[str] = []
        res = await client._execute_cast_lookup_tool(
            movie_metadata={"imdb_id": "tt12324366", "media_type": "series"},
            detected_sdh_names=["Percy", "Annabeth"],
            log_cb=logs.append,
        )

        assert res is not None
        assert res["type"] == "cast_and_synopsis_lookup"
        assert res["imdb_id"] == "tt12324366"
        assert len(res["cast"]) == 3
        assert "Percy Jackson" in res["synopsis"]
        assert any("Đã lấy danh sách diễn viên" in m for m in logs)


@pytest.mark.asyncio
async def test_cast_lookup_tool_no_id():
    client = AGYVoiceDirectorClient()
    res = await client._execute_cast_lookup_tool(
        movie_metadata={},
        detected_sdh_names=[],
    )
    assert res is None


@pytest.mark.asyncio
async def test_cast_lookup_tool_exception_handled():
    client = AGYVoiceDirectorClient()
    with patch("thuyet_minh.stremio_client.fetch_meta", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.side_effect = RuntimeError("Network down")
        res = await client._execute_cast_lookup_tool(
            movie_metadata={"imdb_id": "tt9999999"},
            detected_sdh_names=[],
        )
        assert res is None


# ---------------------------------------------------------------------------
# 5. Kiểm thử Autonomous Self-Correction
# ---------------------------------------------------------------------------

def test_self_correction_gender_pronouns():
    client = AGYVoiceDirectorClient()

    cues = [
        SubtitleCue(
            index=1,
            start_ms=1000,
            end_ms=2000,
            text="Mẹ đây con, đừng sợ!",
            speak_text="Mẹ đây con, đừng sợ!",
            character="UNKNOWN",
            gender="male",  # Gán nhầm giới tính nam
            voice_preset_id="Hải Đăng",
        ),
        SubtitleCue(
            index=2,
            start_ms=2500,
            end_ms=3500,
            text="Bố sẽ bảo vệ con trai.",
            speak_text="Bố sẽ bảo vệ con trai.",
            character="UNKNOWN",
            gender="female",  # Gán nhầm giới tính nữ
            voice_preset_id="Mai Anh",
        ),
    ]

    resp = AGYDirectorResponse(directed_cues=cues)
    logs: list[str] = []
    corrected = client._apply_self_correction(
        response=resp,
        original_cues=cues,
        character_bible=None,
        target_engine="v8_vieneu",
        log_cb=logs.append,
    )

    # Câu 1 có 'mẹ' -> phải sửa thành female / Mai Anh
    assert corrected.directed_cues[0].gender == "female"
    assert corrected.directed_cues[0].voice_preset_id == "Mai Anh"

    # Câu 2 có 'bố' -> phải sửa thành male / Hải Đăng
    assert corrected.directed_cues[1].gender == "male"
    assert corrected.directed_cues[1].voice_preset_id == "Hải Đăng"

    assert any("Tự động rà soát" in log for log in logs)


def test_self_correction_character_bible_lock():
    client = AGYVoiceDirectorClient()

    bible = {
        "characters": [
            {
                "name": "Sally Jackson",
                "gender": "female",
                "voice_preset_id": "Thùy Dung",
                "aliases": ["Sally", "Mẹ"],
            },
            {
                "name": "Percy Jackson",
                "gender": "male",
                "voice_preset_id": "Minh Quân",
                "aliases": ["Percy"],
            },
        ]
    }

    cues = [
        SubtitleCue(
            index=1,
            start_ms=1000,
            end_ms=2000,
            text="Con sẵn sàng rồi.",
            speak_text="Con sẵn sàng rồi.",
            character="Percy",
            gender="female",  # Sai lệch so với Bible
            voice_preset_id="Mai Anh",
        ),
        SubtitleCue(
            index=2,
            start_ms=2500,
            end_ms=3500,
            text="Đi thôi con trai.",
            speak_text="Đi thôi con trai.",
            character="Sally",
            gender="male",  # Sai lệch so với Bible
            voice_preset_id="Hải Đăng",
        ),
    ]

    resp = AGYDirectorResponse(directed_cues=cues)
    corrected = client._apply_self_correction(
        response=resp,
        original_cues=cues,
        character_bible=bible,
        target_engine="v8_vieneu",
    )

    assert corrected.directed_cues[0].gender == "male"
    assert corrected.directed_cues[0].voice_preset_id == "Minh Quân"
    assert corrected.directed_cues[0].character == "Percy Jackson"

    assert corrected.directed_cues[1].gender == "female"
    assert corrected.directed_cues[1].voice_preset_id == "Thùy Dung"
    assert corrected.directed_cues[1].character == "Sally Jackson"


def test_merge_character_bible():
    current_bible = {
        "characters": [
            {"name": "Percy", "gender": "male", "voice_preset_id": "Minh Quân"},
        ]
    }
    new_bible = {
        "characters": [
            {"name": "Percy", "gender": "male", "voice_preset_id": "Minh Quân"},  # Trùng
            {"name": "Annabeth", "gender": "female", "voice_preset_id": "Mai Anh"},  # Mới
        ]
    }

    _merge_character_bible(current_bible, new_bible)
    chars = current_bible["characters"]
    assert len(chars) == 2
    assert chars[0]["name"] == "Percy"
    assert chars[1]["name"] == "Annabeth"


# ---------------------------------------------------------------------------
# 6. Kiểm thử direct_scene_with_thinking (Mock HTTP)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_direct_scene_with_thinking_http():
    client = AGYVoiceDirectorClient(
        api_base_url="http://mock-llm.local",
        api_key="test-key",
        backend="http",
    )

    cues = _make_cues(3)
    chunk = SceneChunk(scene_id=1, cues=cues, start_ms=1000, end_ms=5000, boundary_gap_ms=0)

    mock_llm_json = {
        "reasoning_steps": ["Tư duy bước 1: Xác định nhân vật.", "Tư duy bước 2: Gán giọng."],
        "character_bible": {"characters": [{"name": "A", "gender": "male", "voice_preset_id": "Hải Đăng"}]},
        "directed_cues": [
            {
                "id": 1,
                "display_text": "Câu thoại số 1",
                "speak_text": "Câu thoại số một",
                "character": "Nhân vật A",
                "gender": "male",
                "voice_preset_id": "Hải Đăng",
                "style": "tự tin",
                "speed": 1.05,
            },
            {
                "id": 2,
                "display_text": "Câu thoại số 2",
                "speak_text": "Câu thoại số hai",
                "character": "Nhân vật B",
                "gender": "female",
                "voice_preset_id": "Mai Anh",
                "style": "nhẹ nhàng",
            },
            {
                "id": 3,
                "display_text": "Câu thoại số 3",
                "speak_text": "Câu thoại số ba",
                "character": "Nhân vật A",
                "gender": "male",
                "voice_preset_id": "Hải Đăng",
            },
        ],
    }

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {
        "choices": [{"message": {"content": f"```json\n{import_json_dumps(mock_llm_json)}\n```"}}]
    }
    mock_post_resp.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_post_resp
        logs: list[str] = []
        resp = await client.direct_scene_with_thinking(
            scene=chunk,
            movie_title="Test Movie",
            log_cb=logs.append,
        )

        assert len(resp.directed_cues) == 3
        assert resp.directed_cues[0].speak_text == "Câu thoại số một"
        assert resp.directed_cues[1].gender == "female"
        assert resp.directed_cues[1].voice_preset_id == "Mai Anh"
        assert any("Tư duy bước 1" in l for l in logs)


def import_json_dumps(data: Any) -> str:
    import json
    return json.dumps(data, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 7. Kiểm thử direct_script_with_agy (3-Tier Fallback & Circuit Breaker)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_direct_script_with_agy_success():
    cues = _make_cues(35)  # Gom vào 1 scene
    config = MagicMock()
    config.llm_model = "gemini-3.8-flash-high"
    config.llm_api_base_url = "http://mock-llm.local"
    config.llm_api_key = "test-key"

    fake_directed = [c.model_copy() for c in cues]
    for c in fake_directed:
        c.gender = "male"
        c.voice_preset_id = "Hải Đăng"

    with patch.object(
        AGYVoiceDirectorClient,
        "direct_scene_with_thinking",
        new_callable=AsyncMock,
    ) as mock_direct:
        mock_direct.return_value = AGYDirectorResponse(
            reasoning_steps=["Đã phân tích xong"],
            directed_cues=fake_directed,
            confidence_score=0.95,
        )

        logs: list[str] = []
        result = await direct_script_with_agy(
            cues=cues,
            config=config,
            log_cb=logs.append,
        )

        assert len(result) == 35
        assert mock_direct.call_count == 1
        assert any("Bắt đầu đạo diễn kịch bản" in l for l in logs)
        assert any("hoàn tất" in l for l in logs)


@pytest.mark.asyncio
async def test_direct_script_with_agy_fallback_on_error():
    cues = _make_cues(35)
    config = MagicMock()
    config.llm_model = "gemini-3.8-flash-high"
    config.llm_api_base_url = ""

    fallback_cues = [c.model_copy() for c in cues]
    for c in fallback_cues:
        c.voice_preset_id = "Mai Anh"
        c.gender = "female"

    with patch.object(
        AGYVoiceDirectorClient,
        "direct_scene_with_thinking",
        new_callable=AsyncMock,
    ) as mock_direct, patch(
        "thuyet_minh.agy_director.direct_script_auto",
        new_callable=AsyncMock,
    ) as mock_auto:
        mock_direct.side_effect = TimeoutError("Timeout 90s")
        mock_auto.return_value = fallback_cues

        logs: list[str] = []
        result = await direct_script_with_agy(
            cues=cues,
            config=config,
            log_cb=logs.append,
        )

        assert len(result) == 35
        assert mock_auto.call_count == 1
        assert any("Kích hoạt direct_script_auto" in l for l in logs)


@pytest.mark.asyncio
async def test_direct_script_with_agy_circuit_breaker():
    # Tạo 700 câu chia thành các phân cảnh (lô 140-160 câu)
    cues = _make_cues(700, gap_ms=1000)
    config = MagicMock()
    config.llm_model = "gemini-3.8-flash-high"

    async def _mock_auto_func(cues_arg, **kwargs):
        return [c.model_copy() for c in cues_arg]

    with patch.object(
        AGYVoiceDirectorClient,
        "direct_scene_with_thinking",
        new_callable=AsyncMock,
    ) as mock_direct, patch(
        "thuyet_minh.agy_director.direct_script_auto",
        new_callable=AsyncMock,
    ) as mock_auto:
        # Mock AGY thất bại ở 2 phân cảnh đầu
        mock_direct.side_effect = RuntimeError("API down")
        mock_auto.side_effect = _mock_auto_func

        logs: list[str] = []
        result = await direct_script_with_agy(
            cues=cues,
            config=config,
            log_cb=logs.append,
        )

        assert len(result) == 700
        # Ngắt mạch sau 2 lỗi liên tiếp: chỉ gọi mock_direct đúng 2 lần
        assert mock_direct.call_count == 2
        assert mock_auto.call_count >= 3
        assert any("AGY Circuit Breaker" in l for l in logs)


def test_self_correction_adversarial_third_person_and_relations():
    """Kiểm chứng tính an toàn: Không bao giờ đảo giới tính khi có đại từ ngôi thứ 3 hoặc từ quan hệ."""
    client = AGYVoiceDirectorClient()

    cues = [
        SubtitleCue(
            index=1,
            start_ms=1000,
            end_ms=2000,
            text="Anh ấy đi đâu rồi?",
            speak_text="Anh ấy đi đâu rồi?",
            character="Hermione",
            gender="female",
            voice_preset_id="Mai Anh",
        ),
        SubtitleCue(
            index=2,
            start_ms=2100,
            end_ms=3000,
            text="Tôi nhớ mẹ tôi quá.",
            speak_text="Tôi nhớ mẹ tôi quá.",
            character="Harry",
            gender="male",
            voice_preset_id="Hải Đăng",
        ),
        SubtitleCue(
            index=3,
            start_ms=3100,
            end_ms=4000,
            text="Cô ấy nói gã đó rất nguy hiểm.",
            speak_text="Cô ấy nói gã đó rất nguy hiểm.",
            character="Ron",
            gender="male",
            voice_preset_id="Hải Đăng",
        ),
    ]

    resp = AGYDirectorResponse(directed_cues=cues)
    corrected = client._apply_self_correction(
        response=resp,
        original_cues=cues,
        character_bible=None,
        target_engine="v8_vieneu",
    )

    # Hermione nói về "Anh ấy" -> giữ nguyên nữ
    assert corrected.directed_cues[0].gender == "female"
    assert corrected.directed_cues[0].voice_preset_id == "Mai Anh"

    # Harry xưng "Tôi" nói về "mẹ tôi" -> giữ nguyên nam
    assert corrected.directed_cues[1].gender == "male"
    assert corrected.directed_cues[1].voice_preset_id == "Hải Đăng"

    # Ron nói về "Cô ấy" và "gã" -> giữ nguyên nam
    assert corrected.directed_cues[2].gender == "male"
    assert corrected.directed_cues[2].voice_preset_id == "Hải Đăng"


def test_self_correction_target_engine_omnivoice():
    """Kiểm chứng phân nhánh voice preset đúng theo target_engine omnivoice."""
    client = AGYVoiceDirectorClient()

    cues = [
        SubtitleCue(
            index=1,
            start_ms=1000,
            end_ms=2000,
            text="Mẹ đây con, đừng sợ!",
            speak_text="Mẹ đây con, đừng sợ!",
            character="UNKNOWN",
            gender="male",  # Gán nhầm nam
            voice_preset_id="enceladus",
        ),
        SubtitleCue(
            index=2,
            start_ms=2100,
            end_ms=3000,
            text="Bố sẽ bảo vệ con trai.",
            speak_text="Bố sẽ bảo vệ con trai.",
            character="UNKNOWN",
            gender="female",  # Gán nhầm nữ
            voice_preset_id="ly",
        ),
    ]

    resp = AGYDirectorResponse(directed_cues=cues)
    corrected = client._apply_self_correction(
        response=resp,
        original_cues=cues,
        character_bible=None,
        target_engine="omnivoice",
    )

    # Đổi sang nữ và gán preset của omnivoice ('ly')
    assert corrected.directed_cues[0].gender == "female"
    assert corrected.directed_cues[0].voice_preset_id == "ly"

    # Đổi sang nam và gán preset của omnivoice ('enceladus')
    assert corrected.directed_cues[1].gender == "male"
    assert corrected.directed_cues[1].voice_preset_id == "enceladus"


@pytest.mark.asyncio
async def test_direct_via_cli_process_killed_on_cancel():
    """Kiểm chứng subprocess bị kill và wait khi có ngoại lệ hoặc bị hủy trong _direct_via_cli."""
    import asyncio

    from thuyet_minh.agy_director import SceneChunk

    client = AGYVoiceDirectorClient(backend="cli")
    cues = _make_cues(2)
    chunk = SceneChunk(scene_id=1, cues=cues, start_ms=1000, end_ms=3000, boundary_gap_ms=0)

    mock_proc = MagicMock()
    mock_proc.communicate = AsyncMock(side_effect=asyncio.CancelledError("Task cancelled"))
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock()

    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as mock_exec:
        mock_exec.return_value = mock_proc
        with pytest.raises(asyncio.CancelledError):
            await client._direct_via_cli(chunk, "prompt", [])

        mock_proc.kill.assert_called_once()
        mock_proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_character_bible_accumulation_across_scenes():
    """Kiểm chứng Character Bible được tích lũy xuyên suốt các phân cảnh khi character_bible ban đầu là None."""
    cues = _make_cues(280, gap_ms=1000)
    config = MagicMock()
    config.llm_model = "gemini-3.8-flash-high"

    # Scene 1 có 140 cues, Scene 2 có 140 cues
    resp1 = AGYDirectorResponse(
        directed_cues=[c.model_copy() for c in cues[:140]],
        character_bible={
            "characters": [
                {"name": "Percy Jackson", "gender": "male", "voice_preset_id": "Minh Quân", "aliases": ["Percy"]}
            ]
        },
    )
    resp2 = AGYDirectorResponse(
        directed_cues=[c.model_copy() for c in cues[140:]],
        character_bible={},
    )

    with patch.object(AGYVoiceDirectorClient, "direct_scene_with_thinking", new_callable=AsyncMock) as m_direct:
        m_direct.side_effect = [resp1, resp2]
        res = await direct_script_with_agy(cues=cues, config=config, character_bible=None)

        assert len(res) == 280
        # Kiểm tra scene 2 được gọi với character_bible tích lũy từ scene 1
        scene2_bible = m_direct.call_args_list[1].kwargs["character_bible"]
        assert "characters" in scene2_bible
        assert any(c["name"] == "Percy Jackson" for c in scene2_bible["characters"])



@pytest.mark.asyncio
async def test_auto_backend_tries_antigravity_cli_first_then_custom_api():
    """auto: fcc-claude trước; lỗi thì sang API tùy chỉnh, có log báo chuyển."""
    client = AGYVoiceDirectorClient(api_base_url="http://mock-llm.local", api_key="k", enable_tools=False)
    cues = _make_cues(3)
    chunk = SceneChunk(scene_id=1, cues=cues, start_ms=1000, end_ms=5000, boundary_gap_ms=0)
    calls: list[str] = []

    async def claude(*a, **k):
        calls.append("claude")
        raise RuntimeError("fcc-claude thất bại")

    async def http(*a, **k):
        calls.append("http")
        return AGYDirectorResponse(directed_cues=[c.model_copy() for c in cues])

    logs: list[str] = []
    with patch("thuyet_minh.agy_director.os.path.exists", return_value=True), \
            patch.object(client, "_direct_via_claude", side_effect=claude), \
            patch.object(client, "_direct_via_http_thinking", side_effect=http):
        resp = await client.direct_scene_with_thinking(scene=chunk, movie_title="T", log_cb=logs.append)
    assert calls == ["claude", "http"] and len(resp.directed_cues) == 3
    assert any("chuyển backend dự phòng" in m for m in logs)
