"""Kiểm chứng thực nghiệm (Empirical Verification Suite) cho Milestone 1: AGY Story Director.

Thực hiện bởi Challenger 2 để kiểm chứng:
1. Cơ chế Concurrency (asyncio.Semaphore(5), asyncio.Lock, race condition, order preservation).
2. Circuit Breaker (ngắt mạch khi >= 2 lỗi liên tiếp, an toàn fallback, cutoff ngăn gọi API thừa).
3. Độ bao phủ câu chữ (_script_covers >= 0.92) với các dạng dấu câu, khoảng trắng dị biệt, và Unicode normalization.
"""

from __future__ import annotations

import asyncio
import random
import unicodedata
from unittest.mock import patch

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
    direct_story_with_agy,
)

# ---------------------------------------------------------------------------
# 1. Concurrency: Semaphore(5) và Coroutine Safety
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_concurrency_max_five_active_tasks():
    """Kiểm chứng thực nghiệm: Semaphore(5) đảm bảo tối đa 5 tác vụ chạy đồng thời."""
    # Tạo 20 phân cảnh, mỗi phân cảnh > 3500 ký tự để không bị gom
    paras = [" ".join(["Đoạn văn này được lặp lại nhiều lần để tạo phân cảnh dài."] * 60) for _ in range(20)]
    source_text = "\n\n".join(paras)
    story = Story(id="s_conc_20", title="20 Cảnh Concurrency", source_text=source_text)

    active_tasks = 0
    max_active_tasks = 0
    total_calls = 0
    lock = asyncio.Lock()

    async def mock_direct_scene(scene, **kwargs):
        nonlocal active_tasks, max_active_tasks, total_calls
        async with lock:
            active_tasks += 1
            total_calls += 1
            max_active_tasks = max(max_active_tasks, active_tasks)

        # Giả lập thời gian xử lý ngẫu nhiên từ 10ms đến 30ms
        await asyncio.sleep(random.uniform(0.01, 0.03))

        async with lock:
            active_tasks -= 1

        return StoryDirectorResponse(
            lines=[StoryDirectorLine(speaker="Nhân vật A", text=scene.text)],
            new_characters=[{"name": f"Nhân vật Cảnh {scene.scene_id}", "gender": "male"}],
        )

    with patch.object(StoryDirectorClient, "direct_scene_with_thinking", side_effect=mock_direct_scene):
        lines, _characters = await direct_story_with_agy(story, tts_engine="vieneu")

    assert total_calls == 20, f"Tổng số cuộc gọi phải là 20, thực tế: {total_calls}"
    assert max_active_tasks <= 5, f"Vượt quá giới hạn Semaphore(5): {max_active_tasks}"
    assert max_active_tasks >= 4, f"Độ đồng thời quá thấp (không đạt mức song song): {max_active_tasks}"
    assert len(lines) > 0


@pytest.mark.asyncio
async def test_concurrency_order_preservation_under_random_delays():
    """Kiểm chứng thực nghiệm: Dù các phân cảnh hoàn thành lộn xộn, kết quả đầu ra luôn đúng thứ tự."""
    chapters = [
        f"# Chương {i}\n\nĐoạn văn mở đầu của chương {i} với câu thoại số {i}."
        for i in range(1, 9)
    ]
    source_text = "\n\n".join(chapters)
    story = Story(id="s_order_8", title="8 Chương Lộn Xộn", source_text=source_text)

    # Đảo ngược độ trễ: chương 1 trễ nhất, chương 8 nhanh nhất
    async def mock_direct_scene(scene, **kwargs):
        delay = (9 - scene.scene_id) * 0.01
        await asyncio.sleep(delay)
        return StoryDirectorResponse(
            lines=[StoryDirectorLine(speaker="Nhân vật A", text=scene.text)],
            new_characters=[],
        )

    with patch.object(StoryDirectorClient, "direct_scene_with_thinking", side_effect=mock_direct_scene):
        lines, _characters = await direct_story_with_agy(story, tts_engine="vieneu")

    # Kiểm tra chỉ số chương tăng dần liên tục không bị đảo lộn
    chapter_indices = [ln.chapter for ln in lines]
    assert chapter_indices == sorted(chapter_indices), f"Thứ tự chương bị đảo lộn: {chapter_indices}"

    # Kiểm tra ID dòng tuần tự 1, 2, 3...
    ids = [ln.id for ln in lines]
    assert ids == list(range(1, len(lines) + 1)), "ID dòng không liên tục từ 1"


@pytest.mark.asyncio
async def test_concurrency_race_condition_on_accumulated_bible():
    """Kiểm chứng thực nghiệm: Tranh chấp cập nhật Character Bible giữa các coroutine không làm mất dữ liệu."""
    paras = [" ".join(["Đoạn văn kiểm tra tranh chấp dữ liệu nhân vật."] * 60) for _ in range(15)]
    source_text = "\n\n".join(paras)
    story = Story(id="s_bible_race", title="Tranh Chấp Bible", source_text=source_text)

    async def mock_direct_scene(scene, **kwargs):
        await asyncio.sleep(0.01)
        # Các phân cảnh cùng trả về nhân vật trùng tên và nhân vật mới
        return StoryDirectorResponse(
            lines=[StoryDirectorLine(speaker="Nhân vật A", text=scene.text)],
            new_characters=[
                {"name": "Trùm Phản Diện", "gender": "male", "voice_preset_id": "Hải Đăng"},
                {"name": f"Đệ Tử {scene.scene_id}", "gender": "female", "voice_preset_id": "Mai Anh"},
            ],
        )

    with patch.object(StoryDirectorClient, "direct_scene_with_thinking", side_effect=mock_direct_scene):
        _lines, characters = await direct_story_with_agy(story, tts_engine="vieneu")

    char_names = {c.name.lower() for c in characters}
    assert "trùm phản diện" in char_names, "Nhân vật dùng chung bị thất lạc"
    for i in range(1, 16):
        assert f"đệ tử {i}" in char_names, f"Nhân vật đệ tử {i} bị mất do race condition"


# ---------------------------------------------------------------------------
# 2. Circuit Breaker: Ngắt Mạch, Cutoff & Fallback An Toàn
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_circuit_breaker_cutoff_prevents_excess_calls():
    """Kiểm chứng thực nghiệm: Khi Circuit Breaker ngắt mạch, các phân cảnh sau không được gọi LLM API."""
    paras = [" ".join(["Phân cảnh dài kiểm tra ngắt mạch nhanh."] * 60) for _ in range(20)]
    source_text = "\n\n".join(paras)
    story = Story(id="s_cb_cutoff", title="Cutoff 20 Cảnh", source_text=source_text)

    scenes_invoked = set()
    lock = asyncio.Lock()

    async def mock_direct_scene(scene, **kwargs):
        async with lock:
            scenes_invoked.add(scene.scene_id)
        await asyncio.sleep(0.01)
        raise RuntimeError("API sập toàn hệ thống")

    with patch.object(StoryDirectorClient, "direct_scene_with_thinking", side_effect=mock_direct_scene):
        lines, _characters = await direct_story_with_agy(story, tts_engine="vieneu")

    # Với Semaphore(5) và Circuit Breaker ngắt sau 2 lỗi liên tiếp:
    # Ban đầu 5 slot vào. Slot 1 fail (2 lần) giải phóng slot cho scene 6.
    # Ngay sau đó slot 2 fail (2 lần) ngắt breaker.
    # Số scene được gọi API tối đa chỉ là 6 scene (scenes 1..6).
    # Các scene từ 7..20 tuyệt đối không được gọi API.
    assert len(scenes_invoked) <= 6, f"Quá nhiều phân cảnh gọi API sau khi ngắt: {len(scenes_invoked)}"
    assert max(scenes_invoked) <= 6, f"Phân cảnh gọi API vượt ngưỡng: {max(scenes_invoked)}"

    # 100% các dòng phải được fallback về Người dẫn truyện
    assert len(lines) > 0
    for ln in lines:
        assert ln.speaker == NARRATOR


@pytest.mark.asyncio
async def test_circuit_breaker_intermittent_errors_and_out_of_order_retries():
    """Kiểm chứng thực nghiệm: Tác động của cơ chế retry đồng thời đối với Circuit Breaker."""
    # 6 phân cảnh: phân cảnh 1 và 3 lỗi, phân cảnh 2 thành công
    paras = [" ".join([f"Phân cảnh số {i} nội dung đầy đủ."] * 60) for i in range(1, 7)]
    source_text = "\n\n".join(paras)
    story = Story(id="s_intermittent", title="Lỗi Xen Kẽ", source_text=source_text)

    async def mock_direct_scene(scene, **kwargs):
        await asyncio.sleep(0.01)
        if scene.scene_id in (1, 3):
            raise RuntimeError(f"Lỗi phân cảnh {scene.scene_id}")
        return StoryDirectorResponse(
            lines=[StoryDirectorLine(speaker="Nhân vật A", text=scene.text)],
            new_characters=[],
        )

    with patch.object(StoryDirectorClient, "direct_scene_with_thinking", side_effect=mock_direct_scene):
        lines, _characters = await direct_story_with_agy(story, tts_engine="vieneu")

    # Hệ thống luôn hoàn thành và xuất đầy đủ số dòng kịch bản
    assert len(lines) > 0


# ---------------------------------------------------------------------------
# 3. Độ Bao Phủ Câu Chữ (_script_covers >= 0.92) Với Dấu Câu & Khoảng Trắng
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("test_name", "source_text", "output_lines", "expected_status"),
    [
        (
            "Nhiều khoảng trắng và tab",
            "Hải   nói:    \t  \"Chúng ta phải đi!\"",
            ["Hải nói:", "Chúng ta phải đi!"],
            True,
        ),
        (
            "Xuống dòng giữa đoạn văn",
            "Hải nói:\n\"Chúng ta phải đi!\"\nTrời đã tối.",
            ["Hải nói:", "Chúng ta phải đi!", "Trời đã tối."],
            True,
        ),
        (
            "Khoảng trắng không ngắt (Non-breaking space \\u00a0)",
            "Hải\u00a0nói:\u00a0\"Đi\u00a0ngay!\"",
            ["Hải nói:", "Đi ngay!"],
            True,
        ),
        (
            "Khoảng trắng độ rộng 0 (Zero-width space \\u200b)",
            "Hải\u200bnói:\u200b\"Đi\u200bngay!\"",
            ["Hải nói:", "Đi ngay!"],
            True,
        ),
        (
            "Ký tự BOM (Byte Order Mark \\ufeff)",
            "\ufeffHải nói: \"Đi ngay!\"",
            ["Hải nói:", "Đi ngay!"],
            True,
        ),
        (
            "Khoảng trắng mỏng (Thin space \\u2009)",
            "Hải\u2009nói:\u2009\"Đi\u2009ngay!\"",
            ["Hải nói:", "Đi ngay!"],
            True,
        ),
        (
            "Ngoặc kép tiếng Pháp (Guillemets « »)",
            "« Đi ngay! » - Hải hét lớn.",
            ["Đi ngay!", "- Hải hét lớn."],
            True,
        ),
        (
            "Ngoặc kép tiếng Pháp có gạch ngang bị lược bỏ",
            "« Đi ngay! » - Hải hét lớn.",
            ["Đi ngay!", "Hải hét lớn."],
            True,
        ),
        (
            "Ngoặc kép cong (Smart quotes “ ”)",
            "“Chúng ta đi thôi,” cô nói.",
            ["Chúng ta đi thôi,", "cô nói."],
            True,
        ),
        (
            "Ngoặc đơn cong (Single quotes ‘ ’)",
            "‘Chúng ta đi thôi,’ cô nói.",
            ["Chúng ta đi thôi,", "cô nói."],
            True,
        ),
        (
            "Ngoặc kép Đức (German quotes „ “)",
            "„Chúng ta đi thôi,“ cô nói.",
            ["Chúng ta đi thôi,", "cô nói."],
            True,
        ),
        (
            "Gạch đầu dòng thoại (Em-dash \\u2014)",
            "\u2014 Chúng ta phải đi! \u2014 Hải nói.",
            ["Chúng ta phải đi!", "Hải nói."],
            True,
        ),
        (
            "Gạch đầu dòng thoại (En-dash –)",
            "– Chúng ta phải đi! – Hải nói.",
            ["Chúng ta phải đi!", "Hải nói."],
            True,
        ),
        (
            "Dấu chấm lửng (Ellipsis … vs ...)",
            "Hải ngập ngừng: \"Tôi... tôi không biết…\"",
            ["Hải ngập ngừng:", "Tôi... tôi không biết…"],
            True,
        ),
        (
            "Dấu chấm hỏi chấm than kết hợp (!?!)",
            "\"Thật sao!?!\" - cô ngạc nhiên.",
            ["Thật sao!?!", "cô ngạc nhiên."],
            True,
        ),
        (
            "Ngoặc đơn và ngoặc vuông lồng chú thích",
            "Hải (cười lớn) [nói thầm]: \"Được rồi!\"",
            ["Hải (cười lớn) [nói thầm]:", "Được rồi!"],
            True,
        ),
        (
            "Định dạng Markdown sao và gạch dưới",
            "*Hải* hét lên: **Chạy mau!**",
            ["Hải hét lên:", "Chạy mau!"],
            True,
        ),
        (
            "Ký hiệu tiền tệ và phần trăm",
            "Giá vé là 500.000₫, giảm 20% hôm nay.",
            ["Giá vé là 500.000₫, giảm 20% hôm nay."],
            True,
        ),
        (
            "Phát hiện nuốt câu (Bỏ sót cụm từ chính)",
            "Hải nhìn đồng hồ trên tay rồi quay sang bảo Minh rằng chúng ta phải lên thuyền ngay.",
            ["Hải nhìn đồng hồ trên tay."],
            False,
        ),
        (
            "Phát hiện bịa thêm câu (Hallucination)",
            "Hải nhìn đồng hồ trên tay rồi quay sang bảo Minh rằng chúng ta phải lên thuyền ngay.",
            [
                "Hải nhìn đồng hồ trên tay rồi quay sang bảo Minh rằng chúng ta phải lên thuyền ngay.",
                "Sau đó họ cùng nhau ăn một bữa tối thật ngon miệng bên bờ biển.",
            ],
            False,
        ),
    ],
)
def test_script_covers_punctuation_and_whitespace(test_name, source_text, output_lines, expected_status):
    """Kiểm tra thực nghiệm: _script_covers >= 0.92 với dấu câu và khoảng trắng."""
    cov = _script_covers(source_text, output_lines)
    is_covered = cov >= 0.92
    assert is_covered == expected_status, f"{test_name}: cov={cov:.4f}, kỳ vọng={expected_status}"


def test_script_covers_unicode_normalization_edge_case():
    """Kiểm chứng thực nghiệm: Trường hợp đặc thù NFC vs NFD trong _script_covers.

    LƯU Ý KỸ THUẬT QUAN TRỌNG (CAVEAT/FINDING):
    Khi văn bản đầu vào là NFD (decomposed) và đầu ra là NFC (precomposed) hoặc ngược lại,
    Python isalnum() trả về False cho các combining diacritics (\u0300-\u0323),
    dẫn đến _alnum() loại bỏ toàn bộ dấu thanh trong NFD.
    Hệ quả là _script_covers giảm xuống ~66.7% - 75% (< 0.92).
    """
    text_nfc = "Hải nói: \"Trời mưa tầm tã trên dòng sông lớn.\""
    text_nfd = unicodedata.normalize("NFD", text_nfc)

    # Đảm bảo 2 chuỗi là biểu diễn khác nhau
    assert text_nfc != text_nfd

    cov_cross = _script_covers(text_nfc, [text_nfd])
    # Kiểm chứng thực nghiệm: NFD vs NFC không đạt 0.92 nếu không được chuẩn hóa NFC trước
    assert cov_cross < 0.92, "NFD vs NFC bất ngờ đạt >= 0.92 mà không cần normalize"

    # Khi được chuẩn hóa NFC, độ phủ đạt 100%
    text_nfd_fixed = unicodedata.normalize("NFC", text_nfd)
    assert _script_covers(text_nfc, [text_nfd_fixed]) == 1.0
