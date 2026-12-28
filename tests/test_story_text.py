"""Kiểm thử xử lý văn bản và kịch bản của Phòng thu truyện nói (LLM giả)."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile

import pytest

from thuyet_minh import story as st
from thuyet_minh.models import (
    NARRATOR,
    AppConfig,
    Story,
    StoryBrief,
    StoryCharacter,
    StoryLine,
    StorySettings,
)

CFG = AppConfig(llm_api_base_url="http://llm.invalid/v1", llm_api_key="k")


def _zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


# ---------------- extract_text


def test_extract_txt_and_cp1258_fallback():
    text, chapters = st.extract_text("a.txt", "Chương 1\nXin chào.\n\nChương 2\nTạm biệt.".encode())
    assert "Xin chào." in text
    assert chapters == ["Chương 1", "Chương 2"]
    text, _ = st.extract_text("b.txt", "Việt".encode("utf-16"))
    assert text == "Việt"


def test_extract_docx_paragraphs_and_headings():
    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    doc = (
        f"<w:document {w}><w:body>"
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Mở đầu</w:t></w:r></w:p>'
        "<w:p><w:r><w:t>Câu một. </w:t></w:r><w:r><w:t>Câu hai.</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Đoạn hai.</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    text, chapters = st.extract_text("x.docx", _zip({"word/document.xml": doc}))
    assert chapters == ["Mở đầu"]
    assert "Câu một. Câu hai.\n\nĐoạn hai." in text


def test_extract_epub_spine_order():
    container = (
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
        '<rootfile full-path="OEBPS/content.opf"/></rootfiles></container>'
    )
    opf = (
        '<package xmlns="http://www.idpf.org/2007/opf"><manifest>'
        '<item id="c1" href="ch1.xhtml"/><item id="c2" href="text/ch2.xhtml"/></manifest>'
        '<spine><itemref idref="c2"/><itemref idref="c1"/></spine></package>'
    )
    ch1 = "<html><head><title>T1</title></head><body><h1>Chương Một</h1><p>Mưa rơi.</p></body></html>"
    ch2 = "<html><head><title>Lời tựa</title></head><body><p>Ngày xưa &amp; nay.</p></body></html>"
    data = _zip({
        "META-INF/container.xml": container,
        "OEBPS/content.opf": opf,
        "OEBPS/ch1.xhtml": ch1,
        "OEBPS/text/ch2.xhtml": ch2,
    })
    text, chapters = st.extract_text("b.epub", data)
    assert chapters == ["Lời tựa", "Chương Một"]
    assert text.index("Ngày xưa & nay.") < text.index("Mưa rơi.")
    assert [n for n, _ in st.split_chapters(text)] == chapters


def test_extract_rejects_bad_files():
    with pytest.raises(ValueError, match="không hỗ trợ"):
        st.extract_text("a.pdf", b"x")
    with pytest.raises(ValueError, match="hỏng"):
        st.extract_text("a.docx", b"not a zip")
    with pytest.raises(ValueError, match="20 MB"):
        st.extract_text("a.txt", b"a" * (st.MAX_UPLOAD_BYTES + 1))


# ---------------- split


def test_split_chapters():
    assert st.split_chapters("Không có tiêu đề.", "Truyện A") == [("Truyện A", "Không có tiêu đề.")]
    parts = st.split_chapters("Lời mở.\n## Một\nA.\nPhần lớn thời gian anh ở nhà.\nHồi II\nB.", "T")
    assert [n for n, _ in parts] == ["T", "Một", "Hồi II"]
    assert "Phần lớn" in parts[1][1]


def test_split_sentences():
    assert st.split_sentences("Ồ. Anh đi đâu vậy? Tôi về nhà rồi!") == ["Ồ. Anh đi đâu vậy?", "Tôi về nhà rồi!"]
    long = ", ".join(["một câu rất dài"] * 40) + "."
    parts = st.split_sentences(long, max_chars=100)
    assert all(len(p) <= 100 for p in parts)
    assert " ".join(parts).replace(" ", "") == long.replace(" ", "")


# ---------------- scripts không LLM


def test_quick_script_pauses():
    s = StorySettings()
    chars, lines, chapters = st.quick_script("T", "## A\nCâu một dài dòng một chút. Câu hai cũng dài dòng nhé.\n\nĐoạn hai.\n## B\nHết.", s)
    assert chars == [] and chapters == ["A", "B"]
    assert [ln.id for ln in lines] == list(range(1, len(lines) + 1))
    assert all(ln.speaker == NARRATOR for ln in lines)
    by_text = {ln.text: ln for ln in lines}
    assert by_text["Câu một dài dòng một chút."].pause_after_ms == s.line_pause_ms
    assert by_text["Câu hai cũng dài dòng nhé."].pause_after_ms == s.paragraph_pause_ms
    assert by_text["Đoạn hai."].pause_after_ms == s.chapter_pause_ms
    assert by_text["Hết."].chapter == 1


def test_tagged_script():
    text = "Trời tối.\n[Lan|vui] Chào anh!\n[Ông Ba] Ừ.\nMinh: Đi thôi.\n[Người dẫn truyện] Họ đi."
    chars, lines, _ = st.tagged_script("T", text, StorySettings())
    names = {c.name: c for c in chars}
    assert set(names) == {"Lan", "Ông Ba", "Minh"}
    assert names["Lan"].gender == "female" and names["Ông Ba"].age_group == "elder"
    assert [ln.speaker for ln in lines] == [NARRATOR, "Lan", "Ông Ba", "Minh", NARRATOR]
    assert lines[1].emotion == "joy" and lines[1].emotion_intensity == 0.7


# ---------------- voices, cues


def _story(**settings) -> Story:
    return Story(
        id="abcdef0123",
        title="T",
        characters=[StoryCharacter(name="Lan", gender="female"), StoryCharacter(name="Bé Tí", age_group="child")],
        lines=[
            StoryLine(id=1, text="Harry đến.", emotion="anger", emotion_intensity=0.5),
            StoryLine(id=2, speaker="Lan", text="Tôi giận lắm!", emotion="anger", emotion_intensity=0.9, nonverbal_cue="[sigh]"),
            StoryLine(id=3, speaker="Bé Tí", text="Dạ.", emotion="joy", emotion_intensity=0.8),
        ],
        settings=StorySettings(**settings),
        created_at="x",
        updated_at="x",
    )


def test_suggest_voices():
    chars = [
        StoryCharacter(name="A", gender="female"),
        StoryCharacter(name="B", gender="female"),
        StoryCharacter(name="C", gender="male", age_group="elder"),
        StoryCharacter(name="D", age_group="child"),
        StoryCharacter(name="E", voice_id="fenrir"),
    ]
    out = st.suggest_voices(chars, "ly")
    v = {c.name: c.voice_id for c in out}
    assert v["E"] == "fenrir" and v["C"] == "charon" and v["D"] == "tre_em_trai"
    assert v["A"] != v["B"] and "ly" not in (v["A"], v["B"])
    assert chars[0].voice_id == ""  # không sửa danh sách gốc


def test_pronunciations():
    out = st.apply_pronunciations("harry và Harry Potter, Harrys", {"Harry": "Ha-ri", "Harry Potter": "Ha-ri Pót-tơ"})
    assert out == "Ha-ri và Ha-ri Pót-tơ, Harrys"


def test_build_cues_modes_and_hash():
    full = st.build_cues(_story(pronunciations={"harry": "Ha-ri"}))
    _line, cue, h = full[0]
    assert cue.speak_text == "Ha-ri đến." and cue.voice_preset_id == "ly" and cue.index == 1
    assert cue.emotion == "anger" and cue.emotion_intensity == 0.5  # full: giữ nguyên
    assert full[2][1].voice_preset_id == "preset_vi_child_boy"  # engine mặc định vieneu_48k: tre_em_trai -> preset v8
    assert full[1][1].gender == "female"

    light = st.build_cues(_story(emotion_mode="light"))
    assert light[0][1].emotion == "neutral" and light[0][1].emotion_intensity == 0.35
    assert light[1][1].emotion == "anger" and light[1][1].emotion_intensity == 0.45

    off = st.build_cues(_story(emotion_mode="off"))
    assert {(c.emotion, c.emotion_intensity, c.nonverbal_cue) for _, c, _ in off} == {("neutral", 0.2, None)}

    again = st.build_cues(_story(pronunciations={"harry": "Ha-ri"}))
    assert [x[2] for x in again] == [x[2] for x in full]
    changed = _story(pronunciations={"harry": "Ha-ri"})
    changed.lines[1].text = "Tôi vui lắm!"
    hashes = [x[2] for x in st.build_cues(changed)]
    assert hashes[0] == h and hashes[1] != full[1][2]


# ---------------- LLM giả


def _fake_llm(monkeypatch, responses):
    calls = []

    async def fake(cfg, system, user, temperature=0.4, timeout=180, attempts=2):
        calls.append((system, user))
        r = responses(len(calls), user) if callable(responses) else responses[len(calls) - 1]
        return r

    monkeypatch.setattr(st, "chat_json", fake)
    return calls


SRC = 'Trời mưa to. "Về nhà thôi," Nam nói.'
GOOD = {
    "new_characters": [{"name": "Nam", "gender": "male", "age_group": "teen", "description": "cậu bé"}],
    "lines": [
        {"speaker": "Người dẫn truyện", "text": "Trời mưa to.", "emotion": "neutral"},
        {"speaker": "Nam", "text": "Về nhà thôi,", "emotion": "vui", "emotion_intensity": 3, "delivery": "xx"},
        {"speaker": "Người dẫn truyện", "text": "Nam nói.", "paragraph_end": True},
    ],
}


def test_llm_script_ok(monkeypatch):
    calls = _fake_llm(monkeypatch, [GOOD])
    progress = []
    chars, lines, chapters = asyncio.run(st.llm_script(CFG, "T", SRC, StorySettings(), lambda d, t, m: progress.append((d, t))))
    assert len(calls) == 1 and progress == [(1, 1)]
    assert [c.name for c in chars] == ["Nam"] and chars[0].age_group == "teen"
    assert [ln.speaker for ln in lines] == [NARRATOR, "Nam", NARRATOR]
    assert lines[1].emotion == "joy" and lines[1].emotion_intensity == 1.0 and lines[1].delivery == "natural"
    assert chapters == ["T"]


def test_llm_script_retry_then_fallback(monkeypatch):
    short = {"lines": [{"speaker": "Nam", "text": "Về nhà."}]}
    calls = _fake_llm(monkeypatch, [short, GOOD])
    _, lines, _ = asyncio.run(st.llm_script(CFG, "T", SRC, StorySettings()))
    assert len(calls) == 2 and "CẢNH BÁO" in calls[1][1]
    assert lines[1].speaker == "Nam"

    calls = _fake_llm(monkeypatch, [short, short])
    chars, lines, _ = asyncio.run(st.llm_script(CFG, "T", SRC, StorySettings()))
    assert len(calls) == 2 and chars == []
    assert all(ln.speaker == NARRATOR for ln in lines)
    assert st.coverage_ratio(SRC, [ln.text for ln in lines]) == 1.0


def test_llm_script_requires_config():
    with pytest.raises(RuntimeError, match="Chưa cấu hình LLM"):
        asyncio.run(st.llm_script(AppConfig(), "T", SRC, StorySettings()))


def test_generate_story(monkeypatch):
    outline = {
        "title": "Rừng xanh",
        "summary": "Tóm tắt.",
        "characters": [],
        "chapters": [{"title": "Lạc đường", "beats": ["a"]}, {"title": "Về nhà", "beats": ["b"]}],
    }

    def resp(n, user):
        if n == 1:
            return outline
        data = json.loads(user)
        return {"text": f"Nội dung {data['chapter_number']}.", "summary": f"S{data['chapter_number']}"}

    calls = _fake_llm(monkeypatch, resp)
    out = asyncio.run(st.generate_story(CFG, StoryBrief(premise="Bé lạc rừng", chapters=2, minutes=2)))
    assert out["title"] == "Rừng xanh"
    assert out["text"] == "## Lạc đường\n\nNội dung 1.\n\n## Về nhà\n\nNội dung 2."
    assert json.loads(calls[2][1])["previous_chapter_summary"] == "S1"
    assert [n for n, _ in st.split_chapters(out["text"])] == ["Lạc đường", "Về nhà"]


def test_podcast_script(monkeypatch):
    _fake_llm(monkeypatch, [{"lines": [
        {"speaker": "Minh", "text": "Chào các bạn [laughter]", "emotion": "joy"},
        {"speaker": "Lan", "text": "Hôm nay ta bàn về mưa."},
    ]}])
    chars, lines, chapters = asyncio.run(st.podcast_script(CFG, "Mưa", "Bài viết", 3, "orus", "kore"))
    assert {c.name: c.voice_id for c in chars} == {"Minh": "orus", "Lan": "kore"}
    assert lines[0].text == "Chào các bạn" and lines[0].nonverbal_cue == "[laughter]"
    assert lines[1].speaker == "Lan" and chapters == ["Mưa"]


# ---------------- StoryStore


def test_story_store(tmp_path):
    store = st.StoryStore(tmp_path / "data" / "stories")
    sid = store.new_id()
    story = store.save(Story(id=sid, title="A", created_at="x", updated_at="x"))
    assert story.updated_at != "x"
    assert store.get(sid).title == "A"
    assert store.list()[0]["id"] == sid and store.list()[0]["lines"] == 0
    assert store.get("../../etc") is None
    with pytest.raises(ValueError):
        store.dir("../x")
    store.delete(sid)
    assert store.get(sid) is None and store.list() == []


# ---------------- Sửa lỗi theo review


def test_extract_rejects_zip_bomb(monkeypatch):
    monkeypatch.setattr(st, "MAX_UNZIPPED_TEXT_BYTES", 1000)
    big = '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' + " " * 5000 + "</w:body></w:document>"
    with pytest.raises(ValueError, match="sau giải nén"):
        st.extract_text("a.docx", _zip({"word/document.xml": big}))


def test_settings_bounds_reject_bad_pauses():
    from pydantic import ValidationError

    for bad in ({"chapter_pause_ms": 9000}, {"line_pause_ms": -1}, {"bgm_volume": 2}):
        with pytest.raises(ValidationError):
            StorySettings(**bad)


def test_tagged_script_colon_rule():
    text = 'Mẹ bảo: "Con đi chợ nhé."\nLưu ý: chợ đóng cửa sớm.\nNam: "Dạ vâng."\nNam: Con đi đây.'
    chars, lines, _ = st.tagged_script("T", text, StorySettings())
    assert [c.name for c in chars] == ["Nam"]
    assert lines[0].speaker == NARRATOR and lines[0].text.startswith("Mẹ bảo")
    assert lines[1].speaker == NARRATOR
    assert lines[2].speaker == "Nam" and lines[2].text == "Dạ vâng."


def test_pronunciations_acronym_case_sensitive():
    out = st.apply_pronunciations("Ai đã dùng AI? Không ai biết.", {"AI": "ây ai"})
    assert out == "Ai đã dùng ây ai? Không ai biết."


def test_normalize_vi_text_and_build_cues():
    n = st.normalize_vi_text
    assert n("1.000.000 đồng") == "1000000 đồng"
    assert n("3,5 kg") == "3 phẩy 5 kg"
    assert n("10:30 sáng") == "10 giờ 30 sáng"
    assert n("50%") == "50 phần trăm"
    assert n("2/9/1945") == "ngày 2 tháng 9 năm 1945"
    assert n("Chương IV") == "Chương 4" and n("Phần lớn") == "Phần lớn"
    assert n("Chờ…") == "Chờ..."
    s = _story()
    s.lines[0].text = "Giá 50% lúc 10:30."
    assert st.build_cues(s)[0][1].speak_text == "Giá 50 phần trăm lúc 10 giờ 30."


def test_is_speakable():
    assert st.is_speakable("Chào [laughter]")
    assert not st.is_speakable("[Nhạc nổi lên]")
    assert not st.is_speakable("...") and not st.is_speakable("* * *")


def test_child_hint_does_not_override_chosen_voice():
    s = _story()
    s.characters[1].voice_id = "fenrir"  # Bé Tí là trẻ em nhưng người dùng chọn giọng người lớn
    assert st.build_cues(s)[2][1].voice_preset_id == "fenrir"
    assert st.build_cues(_story(tts_engine="omnivoice_v9"))[2][1].voice_preset_id == "tre_em_trai"


def test_norm_emotion_whole_words():
    assert st._norm_emotion("trung lập") == "neutral"
    assert st._norm_emotion("tổn thương") == "sadness"
    assert st._norm_emotion("terrified") == "fear" and st._norm_emotion("scared") == "fear"


def test_llm_script_rejects_duplicated_output(monkeypatch):
    dup = {"lines": [{"speaker": "Nam", "text": SRC}, {"speaker": "Nam", "text": SRC}]}
    calls = _fake_llm(monkeypatch, [dup, dup])
    _, lines, _ = asyncio.run(st.llm_script(CFG, "T", SRC, StorySettings()))
    assert len(calls) == 2 and all(ln.speaker == NARRATOR for ln in lines)


def test_llm_script_drops_rewritten_speak_text(monkeypatch):
    good = json.loads(json.dumps(GOOD))
    good["lines"][0]["speak_text"] = "Hôm ấy bầu trời đổ một cơn mưa rất lớn và lạnh."
    good["lines"][2]["speak_text"] = "Nam nói."  # giống text: bỏ
    _fake_llm(monkeypatch, [good])
    _, lines, _ = asyncio.run(st.llm_script(CFG, "T", SRC, StorySettings()))
    assert lines[0].speak_text == ""
    assert st._speak_text_ok("Có 3 con mèo.", "Có ba con mèo.")


def test_llm_script_raises_on_transport_error(monkeypatch):
    async def fail(*a, **kw):
        raise st.LLMTransportError("LLM lỗi (HTTP 401), hãy thử lại")

    monkeypatch.setattr(st, "chat_json", fail)
    with pytest.raises(RuntimeError, match="HTTP 401"):
        asyncio.run(st.llm_script(CFG, "T", SRC, StorySettings()))


def test_podcast_uses_settings_and_reports_truncation(monkeypatch):
    _fake_llm(monkeypatch, [{"lines": [{"speaker": "Lan", "text": "Xin chào các bạn thân mến."}]}])
    notes = []
    settings = StorySettings(chapter_pause_ms=3000)
    _, lines, _ = asyncio.run(st.podcast_script(
        CFG, "M", "x" * 50000, 3, "orus", "kore", settings=settings, on_progress=lambda d, t, m: notes.append(m)
    ))
    assert lines[-1].pause_after_ms == 3000
    assert notes and "40000" in notes[0]
