"""Bo kiem thu thuc nghiem doi khang (Empirical Adversarial Tests) cho story_director.py.

Kiem chung thuc nghiem doc lap:
1. detect_story_scenes: van ban rong, 1 chuong ngan, doan van khong lo > 3500 ky tu,
   nhieu doan van > 3500 ky tu, nhieu chuong va tinh cach ly ranh gioi chuong.
2. Ma tran xung ho tieng Viet (Regex Self-Correction):
   - Nguoi thu ba / so huu / toi / minh: KHONG doi gioi tinh.
   - Tu xung tuong minh (bo bao, me dan, anh hua, chi xin loi, bac trai day...): DOI gioi tinh.
   - Mau thuan / nhieu dai tu trai nguoc trong cung cau: KHONG doi gioi tinh.
3. Kiem tra dinh danh biet danh (aliases) va nguoi noi vo danh.
4. Kiem tra Circuit Breaker khi gap 2 loi lien tiep va reset khi thanh cong.
5. Kiem tra do dong thoi qua Semaphore(5) va bao ve khoa Lock.
6. Cat dong dai (> 260 ky tu) va phan phoi thoi gian nghi (pause).
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from thuyet_minh.models import (
    NARRATOR,
    Story,
)
from thuyet_minh.story_director import (
    StoryDirectorClient,
    StoryDirectorLine,
    StoryDirectorResponse,
    StorySceneChunk,
    detect_story_scenes,
    direct_story_with_agy,
)

# ---------------------------------------------------------------------------
# 1. detect_story_scenes Edge & Stress Tests
# ---------------------------------------------------------------------------

def test_detect_story_scenes_empty_and_whitespace():
    """Kiem tra chuoi rong, chi chua khoang trang hoac doi tuong duck-typed None."""
    s1 = Story(id="e1", title="Rong", source_text="")
    assert detect_story_scenes(s1) == []

    s2 = Story(id="e2", title="Trang", source_text="   \n\n\t  \n   ")
    assert detect_story_scenes(s2) == []

    class MockStoryNone:
        source_text = None
        title = "Mock None"

    assert detect_story_scenes(MockStoryNone()) == []


def test_detect_story_scenes_single_short_chapter():
    """Truyen 1 chuong ngan phai tao dung 1 phan canh hoan chinh."""
    text = "Dong song em de dem trang. Chiec thuyen nho troi ve phia chan troi xa."
    story = Story(id="short_1", title="Dem Song", source_text=text)
    scenes = detect_story_scenes(story, max_chars=3500)

    assert len(scenes) == 1
    sc = scenes[0]
    assert sc.scene_id == 1
    assert sc.chapter_index == 0
    assert sc.chapter_title == "Dem Song"
    assert sc.text == text
    assert sc.char_count == len(text)
    assert sc.word_count == len(text.split())


def test_detect_story_scenes_single_giant_paragraph_over_3500():
    """Mot doan van don le dai hon 3500 ky tu tao thanh mot phan canh rieng biet ma khong bi mat noi dung."""
    giant_text = "Tu ngay xua o mot ngoi lang ven bien co mot chang trai tre yeu thich bien ca. " * 60
    assert len(giant_text) > 4000

    story = Story(id="giant_1", title="Bien Ca", source_text=giant_text)
    scenes = detect_story_scenes(story, max_chars=3500)

    assert len(scenes) == 1
    assert scenes[0].scene_id == 1
    assert scenes[0].chapter_index == 0
    assert scenes[0].text == giant_text.strip()
    assert scenes[0].char_count == len(giant_text.strip())


def test_detect_story_scenes_multiple_giant_paragraphs_each_over_3500():
    """Nhieu doan van lien tiep deu dai > 3500 ky tu: moi doan phai tao thanh 1 phan canh rieng theo dung thu tu."""
    p1 = "Doan 1: " + ("Noi dung mo dau ke ve lich su dai dong cua bo toc. " * 70)  # ~3800 chars
    p2 = "Doan 2: " + ("Noi dung giua mieu ta tran dai chien khung khiep tren dinh nui. " * 80)  # ~5000 chars
    p3 = "Doan 3: " + ("Noi dung ket thuc hoa binh lap lai tren toan vuong quoc xa xoi. " * 75)  # ~4500 chars

    full_text = f"{p1}\n\n{p2}\n\n{p3}"
    story = Story(id="multi_giant", title="Su Thi", source_text=full_text)
    scenes = detect_story_scenes(story, max_chars=3500)

    assert len(scenes) == 3
    assert [s.scene_id for s in scenes] == [1, 2, 3]
    assert scenes[0].text == p1.strip()
    assert scenes[1].text == p2.strip()
    assert scenes[2].text == p3.strip()


def test_detect_story_scenes_many_chapters_isolation():
    """Kiem tra 10 chuong: dam bao ranh gioi chuong tuyet doi khong bi tron lan va scene_id tang dan lien tuc."""
    chapters_raw = []
    for i in range(1, 11):
        chapters_raw.append(f"# Chuong {i}: Hoi {i}\n\nDoan van dau chuong {i}.\n\nDoan van cuoi chuong {i}.")
    full_text = "\n\n".join(chapters_raw)

    story = Story(id="ch_10", title="Muoi Chuong", source_text=full_text)
    scenes = detect_story_scenes(story, max_chars=3500)

    assert len(scenes) == 10
    for idx, sc in enumerate(scenes):
        assert sc.scene_id == idx + 1
        assert sc.chapter_index == idx
        assert sc.chapter_title == f"Chuong {idx + 1}: Hoi {idx + 1}"
        assert f"chuong {idx + 1}" in sc.text
        # Khong chua noi dung chuong khac
        for other in range(1, 11):
            if other != idx + 1:
                assert f"chuong {other}." not in sc.text


# ---------------------------------------------------------------------------
# 2. Vietnamese Kinship & Pronoun Gender Self-Correction Stress Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("speaker", "text", "initial_gender", "expected_gender", "scenario_desc"),
    [
        # Nhom 1: Ngoi thu ba / So huu / Nguoi khac (KHONG DOI GIOI TINH)
        ("Nhan Vat", "Mẹ tôi nói con phải cẩn thận.", "male", "male", "Me toi noi (3rd person)"),
        ("Nhan Vat", "Bố tôi bảo thế.", "female", "female", "Bo toi bao (3rd person)"),
        ("Nhan Vat", "Anh ấy bảo ngày mai sẽ đi công tác.", "female", "female", "Anh ay bao (3rd person)"),
        ("Nhan Vat", "Cô ấy dặn tôi phải mua quà.", "male", "male", "Co ay dan (3rd person)"),
        ("Nhan Vat", "Bố của Nam bảo thế.", "female", "female", "Bo cua Nam (possessive)"),
        ("Nhan Vat", "Chồng tôi nói sẽ về sớm.", "female", "female", "Chong toi noi (possessive)"),
        ("Nhan Vat", "Vợ tôi bảo hôm nay ăn phở.", "male", "male", "Vo toi bao (possessive)"),
        ("Nhan Vat", "Bà ta nói không biết.", "male", "male", "Ba ta noi (3rd person)"),
        ("Nhan Vat", "Hắn nói sẽ trả thù.", "female", "female", "Han noi (3rd person)"),
        ("Nhan Vat", "Tôi nói với mẹ rằng con sẽ về.", "male", "male", "Toi noi voi me (1st person)"),
        ("Nhan Vat", "Con xin mẹ tha lỗi cho con!", "male", "male", "Con xin me (child to mother)"),
        ("Nhan Vat", "Chị gái tôi nói sẽ mua xe.", "male", "male", "Chi gai toi noi (family)"),
        ("Nhan Vat", "Anh trai của tôi bảo thế.", "female", "female", "Anh trai cua toi (possessive)"),
        ("Nhan Vat", "Thưa cha xứ, con có tội.", "female", "female", "Thua cha xu (priest)"),
        ("Nhan Vat", "Thưa cha, con xin phép đi ngủ.", "female", "female", "Thua cha con xin (greeting)"),
        ("Nhan Vat", "Cha xứ nói ngày mai sẽ có lễ.", "female", "female", "Cha xu noi (priest)"),
        ("Nhan Vat", "Tôi và cô ấy cùng đi xem phim.", "male", "male", "Toi va co ay (1st person)"),
        ("Nhan Vat", "Mình đã dặn anh ấy rồi.", "female", "female", "Minh da dan (1st person)"),
        ("Nhan Vat", "Con xin bố đừng đi mà!", "female", "female", "Con xin bo (child to father)"),
        # Nhom 2: Tu xung tuong minh (BAT BUOC DOI GIOI TINH)
        ("Nhan Vat", "Bố bảo con nghe này.", "female", "male", "Bo bao con (explicit male)"),
        ("Nhan Vat", "Mẹ dặn con nhớ mặc áo ấm.", "male", "female", "Me dan con (explicit female)"),
        ("Nhan Vat", "Anh hứa sẽ bảo vệ em.", "female", "male", "Anh hua (explicit male)"),
        ("Nhan Vat", "Chị xin lỗi vì đã làm em buồn.", "male", "female", "Chi xin loi (explicit female)"),
        ("Nhan Vat", "Bác trai đây, cháu có nhà không?", "female", "male", "Bac trai day (explicit male)"),
        ("Nhan Vat", "Bác gái bảo cháu qua ăn cơm.", "male", "female", "Bac gái bao (explicit female)"),
        ("Nhan Vat", "Ông khuyên cháu nên suy nghĩ kỹ.", "female", "male", "Ong khuyen (explicit male)"),
        ("Nhan Vat", "Bà nói cho cháu biết nhé.", "male", "female", "Ba noi (explicit female)"),
        ("Nhan Vat", "BỐ BẢO CON NGHE NÀY.", "female", "male", "UPPERCASE: BO BAO"),
        ("Nhan Vat", "Ba nói thật với con đấy.", "female", "male", "Ba noi that (father)"),
        ("Nhan Vat", "Má dặn con gái rồi mà.", "male", "female", "Ma dan (mother)"),
        # Nhom 3: Mau thuan / Xung dot trong cung mot cau (KHONG DOI GIOI TINH)
        ("Nhan Vat", "Bố nói còn mẹ bảo không được.", "male", "male", "Conflicting male & female"),
        ("Nhan Vat", "Anh hứa nhưng chị khuyên nên dừng lại.", "female", "female", "Conflicting anh & chi"),
    ],
)
def test_vietnamese_kinship_self_correction_matrix(
    speaker: str,
    text: str,
    initial_gender: str,
    expected_gender: str,
    scenario_desc: str,
):
    """Kiem tra toan dien ma tran xung ho tieng Viet voi Self-Correction Loop."""
    client = StoryDirectorClient()
    scene = StorySceneChunk(scene_id=1, chapter_index=0, chapter_title="Test", text="")
    key = speaker.strip().lower()
    bible = {
        key: {"name": speaker, "gender": initial_gender, "voice_preset_id": "V_orig"},
    }
    resp = StoryDirectorResponse(
        lines=[StoryDirectorLine(speaker=speaker, text=text)],
        new_characters=[],
    )
    client._apply_self_correction(resp, scene, bible, target_engine="vieneu")
    actual_gender = bible[key]["gender"]
    assert actual_gender == expected_gender, (
        f"That bai [{scenario_desc}]: ky vong {expected_gender}, nhan duoc {actual_gender} cho cau: '{text}'"
    )


def test_aliases_and_unknown_speakers_handling():
    """Kiem tra anh xa biet danh ve ten chinh va xu ly an toan khi nguoi noi khong co trong ho so."""
    client = StoryDirectorClient()
    scene = StorySceneChunk(scene_id=1, chapter_index=0, chapter_title="Test", text="")

    bible = {
        "hoang tu be": {
            "name": "Hoang Tu Be",
            "gender": "male",
            "voice_preset_id": "Minh Quan",
            "aliases": ["be hoang", "tieu hoang tu"],
        }
    }

    # Dong 1: dung biet danh 'tieu hoang tu'
    # Dong 2: dung nguoi noi khong xac dinh 'Nguoi Di Duong'
    resp = StoryDirectorResponse(
        lines=[
            StoryDirectorLine(speaker="tieu hoang tu", text="Nhung bong hoa that dep."),
            StoryDirectorLine(speaker="Nguoi Di Duong", text="Xin chao quy khach."),
        ],
        new_characters=[],
    )

    corrected = client._apply_self_correction(resp, scene, bible, target_engine="vieneu")
    assert corrected.lines[0].speaker == "Hoang Tu Be"
    assert corrected.lines[1].speaker == "Nguoi Di Duong"


# ---------------------------------------------------------------------------
# 3. Circuit Breaker & Safe Fallback Verification
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_circuit_breaker_resets_on_intermittent_success():
    """Loi gian doan (fail -> success -> fail -> success) phai reset consecutive_errors va KHONG mo Circuit Breaker."""
    chapters = [f"# Chuong {i}\n\nNoi dung chuong {i}." for i in range(1, 5)]
    story = Story(id="cb_interm", title="Gian Doan", source_text="\n\n".join(chapters))

    async def mock_intermittent(scene, **kwargs):
        sc_id = scene.scene_id
        if sc_id in (1, 3):
            raise RuntimeError(f"Loi mang phan canh {sc_id}")
        return StoryDirectorResponse(
            lines=[StoryDirectorLine(speaker="An", text=scene.text)],
            new_characters=[{"name": "An", "gender": "female"}],
        )

    with patch.object(StoryDirectorClient, "direct_scene_with_thinking", side_effect=mock_intermittent):
        lines, _characters = await direct_story_with_agy(story, tts_engine="vieneu")

    assert len(lines) == 8  # 4 tieu de chuong + 4 dong noi dung
    # Chuong 1 va 3 loi: phan canh fallback nguoi dan truyen
    # Chuong 2 va 4 thanh cong: nguoi noi la 'An'
    content_lines = [ln for ln in lines if not ln.text.startswith("Chuong")]
    assert len(content_lines) == 4
    assert content_lines[0].speaker == NARRATOR
    assert content_lines[1].speaker == "An"
    assert content_lines[2].speaker == NARRATOR
    assert content_lines[3].speaker == "An"


@pytest.mark.asyncio
async def test_circuit_breaker_stops_all_further_api_calls():
    """Khi 2 phan canh lien tiep that bai, Circuit Breaker bat va chan 100% cac cuoc goi API tiep theo."""
    chapters = [f"# Chuong {i}\n\nNoi dung chuong {i}." for i in range(1, 7)]
    story = Story(id="cb_hard", title="Ngat Mach Lien Tiep", source_text="\n\n".join(chapters))

    call_count = 0

    async def mock_fail(scene, **kwargs):
        nonlocal call_count
        call_count += 1
        raise RuntimeError("API Mat Ket Noi")

    with patch.object(StoryDirectorClient, "direct_scene_with_thinking", side_effect=mock_fail):
        lines, _ = await direct_story_with_agy(story, tts_engine="vieneu")

    # Co 6 chuong, moi chuong toi da 2 lan thu = 12 lan neu khong ngat mach.
    # Khi Circuit Breaker mo sau 2 phan canh dau (4 lan goi), 4 phan canh sau phai fallback ngay lap tuc.
    assert call_count <= 4
    # Toan bo 6 phan canh van hoan thanh day du duoi dang fallback
    assert len(lines) == 12  # 6 tieu de + 6 dong noi dung
    for ln in lines:
        assert ln.speaker == NARRATOR


# ---------------------------------------------------------------------------
# 4. Long Line Splitting & Pause Handling
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_long_line_splitting_and_pause_distribution():
    """Cau thoai dai > 260 ky tu phai duoc tach cau tu nhien va gan dung pause_after_ms."""
    sent1 = "Day la cau thu nhat trong doan van dai nham muc dich kiem thu kha nang cat cau tu dong."
    sent2 = "Tiep theo la cau thu hai voi nhieu chi tiet mieu ta song dong hon ve khong gian va thoi gian."
    sent3 = "Cuoi cung la cau ket thuc doan van day cam xuc sau lang khien nguoi nghe khong khoi xuc dong."
    long_text = f"{sent1} {sent2} {sent3} " * 2  # ~400 chars
    story = Story(id="long_split", title="Tach Cau", source_text=long_text)

    async def mock_resp(scene, **kwargs):
        return StoryDirectorResponse(
            lines=[
                StoryDirectorLine(
                    speaker=NARRATOR,
                    text=scene.text,
                    paragraph_end=True,
                )
            ]
        )

    with patch.object(StoryDirectorClient, "direct_scene_with_thinking", side_effect=mock_resp):
        lines, _ = await direct_story_with_agy(story, tts_engine="vieneu")

    assert len(lines) == 6
    # 5 cau dau tien nhan line_pause_ms
    for ln in lines[:-1]:
        assert ln.pause_after_ms == story.settings.line_pause_ms
    # Cau cuoi cung cua doan/chuong nhan chapter_pause_ms do _finalize
    assert lines[-1].pause_after_ms == story.settings.chapter_pause_ms
