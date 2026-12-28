"""Phòng thu truyện nói: lưu trữ truyện, đọc file văn bản, dựng kịch bản (không LLM / LLM) và cue cho worker v9."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import io
import json
import logging
import os
import posixpath
import re
import shutil
import uuid
import zipfile
from collections import Counter
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import httpx

from thuyet_minh import custom_voices
from thuyet_minh.models import (
    NARRATOR,
    AppConfig,
    Story,
    StoryBrief,
    StoryCharacter,
    StoryLine,
    StorySettings,
    SubtitleCue,
    utc_now_iso,
)
from thuyet_minh.series_cast import canonical_v8_voice
from thuyet_minh.srt_utils import (
    _ACTING_DELIVERIES,
    _ACTING_EMOTION_TO_V9,
    _ACTING_EMOTIONS,
    _ACTING_NONVERBAL,
    _ACTING_PACES,
    _clamp_float,
    _resolve_omnivoice_voice,
    narrator_voice_catalog,
    normalize_acting_emotion,
    omnivoice_voice_gender,
    parse_subtitles,
)

logger = logging.getLogger(__name__)

_STORY_ID_RE = re.compile(r"[0-9a-f]{10}")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_UNZIPPED_TEXT_BYTES = 100 * 1024 * 1024  # chống zip bomb: tổng kích thước giải nén của phần văn bản
_ZIP_BINARY_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".bmp", ".ttf", ".otf", ".woff", ".woff2", ".mp3", ".mp4", ".m4a", ".ogg", ".wav")
ProgressFn = Callable[[int, int, str], Any] | None
ScriptResult = tuple[list[StoryCharacter], list[StoryLine], list[str]]


# ---------------------------------------------------------------- Lưu trữ


def valid_story_id(story_id: str) -> bool:
    return bool(_STORY_ID_RE.fullmatch(str(story_id or "")))


class StoryStore:
    """Lưu truyện ở <root_dir>/<story_id>/story.json (root_dir = <store_root>/data/stories)."""

    def __init__(self, root_dir: Path) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def new_id(self) -> str:
        while True:
            sid = uuid.uuid4().hex[:10]
            if not (self.root / sid).exists():
                return sid

    def dir(self, story_id: str) -> Path:
        if not valid_story_id(story_id):  # chống path traversal
            raise ValueError("Mã truyện không hợp lệ")
        return self.root / story_id

    def get(self, story_id: str) -> Story | None:
        if not valid_story_id(story_id):
            return None
        path = self.root / story_id / "story.json"
        try:
            return Story.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except Exception:  # noqa: BLE001
            logger.warning("story.json hỏng: %s", story_id)
            return None

    def save(self, story: Story) -> Story:
        d = self.dir(story.id)
        d.mkdir(parents=True, exist_ok=True)
        story.updated_at = utc_now_iso()
        tmp = d / f".story.{uuid.uuid4().hex[:8]}.tmp"
        tmp.write_text(story.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, d / "story.json")
        return story

    def delete(self, story_id: str) -> None:
        shutil.rmtree(self.dir(story_id), ignore_errors=True)

    def list(self) -> list[dict[str, Any]]:
        out = []
        for d in self.root.iterdir() if self.root.exists() else []:
            story = self.get(d.name) if d.is_dir() else None
            if story is None:
                continue
            out.append({
                "id": story.id,
                "title": story.title,
                "kind": story.kind,
                "lines": len(story.lines),
                "characters": len(story.characters),
                "duration_sec": story.duration_sec,
                "updated_at": story.updated_at,
                "has_outputs": bool(story.outputs),
            })
        out.sort(key=lambda s: s["updated_at"], reverse=True)
        return out


# ---------------------------------------------------------------- LLM


class LLMTransportError(RuntimeError):
    """LLM không gọi được (HTTP lỗi, hết hạn mức, mạng): không nên âm thầm thay bằng kịch bản khác."""


async def chat_json(
    cfg: AppConfig, system: str, user: str, temperature: float = 0.4, timeout: float = 180, attempts: int = 2
) -> Any:
    """Gọi LLM (OpenAI-compatible /chat/completions) và trả JSON đã parse. Lỗi không chứa URL/khóa."""
    if not cfg.llm_api_base_url.strip() or not cfg.llm_api_key.strip():
        raise RuntimeError("Chưa cấu hình LLM API (địa chỉ và khóa) trong tab Cấu hình")
    url = cfg.llm_api_base_url.strip()
    if not url.endswith("/chat/completions"):
        url = url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {cfg.llm_api_key.strip()}", "Content-Type": "application/json"}
    body = {
        "model": cfg.llm_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
    }
    last = ""
    transport = False
    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(max(1, attempts)):
            try:
                resp = await client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                raw = resp.json()["choices"][0]["message"]["content"].strip()
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
                return json.loads(raw)
            except httpx.HTTPStatusError as exc:
                last, transport = f"HTTP {exc.response.status_code}", True
            except httpx.HTTPError as exc:
                last, transport = type(exc).__name__, True
            except (ValueError, KeyError, IndexError, TypeError):
                last, transport = "phản hồi không phải JSON hợp lệ", False
            if attempt + 1 < attempts:
                await asyncio.sleep(1.0)
    raise (LLMTransportError if transport else RuntimeError)(f"LLM lỗi ({last}), hãy thử lại")


# ---------------------------------------------------------------- Đọc file


def _decode_text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for enc in ("utf-8-sig", "utf-16", "cp1258"):
        try:
            text = data.decode(enc)
        except UnicodeDecodeError:
            continue
        if enc == "utf-16" and "\x00" in text:
            continue
        return text
    return data.decode("utf-8", errors="replace")


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_text(zf: zipfile.ZipFile) -> str:
    root = ET.fromstring(zf.read("word/document.xml"))
    paras = []
    for p in root.iter(f"{_W}p"):
        parts = []
        for node in p.iter():
            if node.tag == f"{_W}t" and node.text:
                parts.append(node.text)
            elif node.tag in (f"{_W}tab",):
                parts.append(" ")
            elif node.tag in (f"{_W}br", f"{_W}cr"):
                parts.append("\n")
        text = "".join(parts).strip()
        if not text:
            continue
        style = p.find(f"{_W}pPr/{_W}pStyle")
        sval = (style.get(f"{_W}val") or "").lower() if style is not None else ""
        if sval.startswith(("heading", "title", "tieude", "u1", "u2")):
            text = "## " + text.replace("\n", " ")
        paras.append(text)
    return "\n\n".join(paras)


class _HtmlText(HTMLParser):
    _BLOCKS: ClassVar[set[str]] = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "tr", "section", "hr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.heading = ""  # h1/h2 đầu tiên
        self.title = ""
        self._in: dict[str, int] = {}
        self._heading_done = False

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        self._in[tag] = self._in.get(tag, 0) + 1
        if tag in self._BLOCKS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if self._in.get(tag):
            self._in[tag] -= 1
        if tag in ("h1", "h2") and self.heading.strip():
            self._heading_done = True
        if tag in self._BLOCKS:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._in.get("script") or self._in.get("style"):
            return
        if self._in.get("title"):
            self.title += data
            return
        if self._in.get("head"):
            return
        if (self._in.get("h1") or self._in.get("h2")) and not self._heading_done:
            self.heading += data
        self.parts.append(data)


def _html_to_text(markup: str) -> tuple[str, str]:
    """Trả (văn bản theo đoạn, tên chương = h1/h2 đầu tiên hoặc <title>)."""
    p = _HtmlText()
    p.feed(markup)
    text = re.sub(r"[ \t\r\f\v]+", " ", "".join(p.parts))
    paras = [ln.strip() for ln in re.split(r"\n\s*\n", text) if ln.strip()]
    name = re.sub(r"\s+", " ", p.heading or p.title).strip()
    return "\n\n".join(re.sub(r"\s*\n\s*", " ", x) for x in paras), name


def _epub_text(zf: zipfile.ZipFile) -> tuple[str, list[str]]:
    names = set(zf.namelist())
    docs: list[str] = []
    try:
        container = ET.fromstring(zf.read("META-INF/container.xml"))
        opf_path = next(el.get("full-path") for el in container.iter() if el.tag.endswith("rootfile"))
        opf = ET.fromstring(zf.read(opf_path))
        base = posixpath.dirname(opf_path)
        manifest = {
            el.get("id"): el.get("href")
            for el in opf.iter()
            if el.tag.endswith("}item") or el.tag == "item"
        }
        for el in opf.iter():
            if el.tag.endswith("itemref") and el.get("idref") in manifest:
                href = unquote(manifest[el.get("idref")].split("#")[0])
                path = posixpath.normpath(posixpath.join(base, href))
                if path in names:
                    docs.append(path)
    except (KeyError, StopIteration, ET.ParseError):
        docs = []
    if not docs:
        docs = sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))
    blocks: list[str] = []
    chapters: list[str] = []
    for path in docs:
        body, name = _html_to_text(_decode_text(zf.read(path)))
        if not body:
            continue
        name = name or f"Chương {len(chapters) + 1}"
        if body.startswith(name):  # tiêu đề đã nằm trong thẻ h1: không đọc 2 lần
            body = body[len(name):].strip()
        if not body:
            continue
        chapters.append(name)
        blocks.append(f"## {name}\n\n{body}")
    return "\n\n".join(blocks), chapters


def extract_text(filename: str, data: bytes) -> tuple[str, list[str]]:
    """Đọc TXT/MD/SRT/DOCX/EPUB thành (văn bản, tên chương). Lỗi người dùng => ValueError tiếng Việt."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("File quá lớn (tối đa 20 MB)")
    ext = Path(filename or "").suffix.lower()
    try:
        if ext in (".txt", ".md", ".markdown", ""):
            text = _decode_text(data)
        elif ext in (".srt", ".vtt"):
            text = "\n".join(c.text.replace("\n", " ") for c in parse_subtitles(_decode_text(data)))
        elif ext in (".docx", ".epub"):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                # file_size là trần mà ZipExtFile đọc ra, nên chặn theo tổng này là đủ
                unzipped = sum(i.file_size for i in zf.infolist() if not i.filename.lower().endswith(_ZIP_BINARY_EXTS))
                if unzipped > MAX_UNZIPPED_TEXT_BYTES:
                    raise ValueError("File quá lớn sau giải nén (tối đa 100 MB văn bản)")
                if ext == ".epub":
                    text, chapters = _epub_text(zf)
                    if not text.strip():
                        raise ValueError("Không đọc được nội dung EPUB")
                    return text, chapters
                text = _docx_text(zf)
        else:
            raise ValueError("Định dạng file không hỗ trợ (chỉ nhận TXT, MD, SRT, DOCX, EPUB)")
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
        raise ValueError(f"File {ext.lstrip('.').upper()} hỏng hoặc không đúng định dạng") from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("File không có nội dung văn bản")
    chapters = [name for name, _ in split_chapters(text)] if _has_headings(text) else []
    return text, chapters


# ---------------------------------------------------------------- Tách chương, đoạn, câu

_MD_HEADING_RE = re.compile(r"^#{1,3}\s+(.+?)\s*#*\s*$")
_KW_HEADING_RE = re.compile(r"^(?:Chương|Chapter|Phần|Hồi|CHƯƠNG|CHAPTER|PHẦN|HỒI)\s+[\w\dIVXLC]+", re.UNICODE)


def _heading_name(line: str) -> str | None:
    s = line.strip()
    m = _MD_HEADING_RE.match(s)
    if m:
        return m.group(1).strip()
    # "Phần lớn thời gian..." là câu văn, không phải tiêu đề: tiêu đề ngắn và không kết thúc bằng dấu câu
    if _KW_HEADING_RE.match(s) and len(s) <= 60 and not re.search(r"[.!?,;…\"”]$", s):
        return s.strip("*_ ")
    return None


def _has_headings(text: str) -> bool:
    return any(_heading_name(ln) for ln in text.splitlines())


def split_chapters(text: str, title: str = "") -> list[tuple[str, str]]:
    """Tách theo dòng tiêu đề (# / Chương N...). Không có tiêu đề => 1 chương tên = tiêu đề truyện."""
    chapters: list[tuple[str, list[str]]] = []
    cur_name, cur_lines = "", []
    for line in (text or "").replace("\r\n", "\n").split("\n"):
        name = _heading_name(line)
        if name is not None:
            if "\n".join(cur_lines).strip():
                chapters.append((cur_name, cur_lines))
            cur_name, cur_lines = name, []
        else:
            cur_lines.append(line)
    if "\n".join(cur_lines).strip() or (cur_name and not chapters):
        chapters.append((cur_name, cur_lines))
    fallback = title.strip() or "Truyện"
    out = []
    for i, (name, lines) in enumerate(chapters):
        out.append((name or (fallback if i == 0 else f"Chương {i + 1}"), "\n".join(lines).strip()))
    return out or [(fallback, "")]


def _paragraphs(body: str) -> list[list[str]]:
    """Đoạn = khối cách nhau bởi dòng trống (mỗi đoạn là danh sách dòng). Không có dòng trống => mỗi dòng 1 đoạn."""
    body = body.strip()
    if not body:
        return []
    if re.search(r"\n\s*\n", body):
        blocks = re.split(r"\n\s*\n", body)
        return [[ln.strip() for ln in b.split("\n") if ln.strip()] for b in blocks if b.strip()]
    return [[ln.strip()] for ln in body.split("\n") if ln.strip()]


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])[\"”’)\]»]*\s+")
_SHORT_SENTENCE = 15  # "Ồ.", "Dạ." đọc liền câu kế bên cho tự nhiên


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    out: list[str] = []
    for piece in re.split(r"(?<=[,;:])\s+", sentence):
        words = piece.split()
        while words:
            chunk = ""
            while words and len(chunk) + len(words[0]) + 1 <= max_chars or (words and not chunk):
                chunk = f"{chunk} {words.pop(0)}".strip()
            if out and len(out[-1]) + len(chunk) + 1 <= max_chars:
                out[-1] = f"{out[-1]} {chunk}"
            else:
                out.append(chunk)
    return out


def split_sentences(paragraph: str, max_chars: int = 220) -> list[str]:
    """Tách câu theo .!?… (giữ dấu), gộp câu ngắn, cắt câu quá dài theo dấu phẩy/chấm phẩy."""
    text = re.sub(r"\s+", " ", paragraph or "").strip()
    if not text:
        return []
    parts: list[str] = []
    pos = 0
    for m in _SENT_SPLIT_RE.finditer(text):
        parts.append(text[pos : m.end()].strip())
        pos = m.end()
    parts.append(text[pos:].strip())
    pieces: list[str] = []
    for p in filter(None, parts):
        pieces.extend(_hard_split(p, max_chars) if len(p) > max_chars else [p])
    merged: list[str] = []
    for p in pieces:
        if merged and (len(p) < _SHORT_SENTENCE or len(merged[-1]) < _SHORT_SENTENCE) and len(merged[-1]) + len(p) + 1 <= max_chars:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


# ---------------------------------------------------------------- Chuẩn hóa nhân vật / cảm xúc

# Thứ tự quan trọng: nhãn đầu tiên khớp nguyên cụm từ sẽ thắng (trung tính trước, "tổn thương" trước "thương")
_VI_EMOTIONS: dict[str, tuple[str, ...]] = {
    "neutral": ("bình thường", "trung tính", "trung lập", "bình thản", "kể", "calm", "neutral"),
    "sadness": ("buồn", "khóc", "u sầu", "nghẹn ngào", "tổn thương", "sad", "hurt", "crying"),
    "despair": ("tuyệt vọng", "đau khổ", "hopeless", "desperate"),
    "joy": ("vui", "hạnh phúc", "phấn khích", "hào hứng", "cười", "mừng", "happy", "delighted", "excited", "cheerful"),
    "anger": ("giận", "tức", "phẫn nộ", "quát", "gắt", "angry", "furious", "mad", "rage"),
    "fear": ("sợ", "hoảng", "run rẩy", "lo lắng", "scared", "afraid", "terrified", "frightened", "nervous"),
    "surprise": ("ngạc nhiên", "bất ngờ", "sửng sốt", "surprised", "shocked", "amazed"),
    "affection": ("yêu", "thương", "trìu mến", "dịu dàng", "loving", "tender", "affectionate"),
    "disgust": ("ghê", "kinh tởm", "khinh", "disgusted", "contempt"),
}
_VI_DELIVERIES = {"thì thầm": "whisper", "thì thào": "whisper", "hét": "shouting", "ngập ngừng": "hesitant"}


def _norm_emotion(value: Any) -> str:
    em = str(value or "").strip().lower()
    if em in _ACTING_EMOTIONS:
        return em
    for label, keys in _VI_EMOTIONS.items():
        if any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", em) for k in keys):
            return label
    return _ACTING_EMOTION_TO_V9[normalize_acting_emotion(em)]


_NARRATOR_ALIASES = {"người dẫn truyện", "người dẫn", "dẫn truyện", "narrator", "người kể", "kể chuyện"}


def _norm_speaker(name: Any) -> str:
    s = re.sub(r"\s+", " ", str(name or "")).strip().strip("[]\"'“”:")
    return NARRATOR if not s or s.lower() in _NARRATOR_ALIASES else s[:40]


_FEMALE_WORDS = (
    "bà", "cô", "chị", "mẹ", "má", "dì", "thím", "mợ", "nàng", "nữ", "công chúa", "hoàng hậu", "cô bé",
    "bé gái", "em gái", "con gái", "phu nhân", "nữ hoàng", "tiểu thư", "lan", "hoa", "mai", "linh", "hương",
    "thảo", "ngọc", "trang", "hằng", "nga", "thu", "vy", "my", "nhung", "yến", "loan", "hạnh", "tuyết",
    "mary", "anna", "emma", "alice", "sarah", "lily", "elsa", "anne", "jane", "kate", "lisa", "hermione",
)
_CHILD_WORDS = ("bé", "cậu bé", "cô bé", "nhóc", "cu", "thằng bé", "em bé")
_ELDER_WORDS = ("ông", "bà", "cụ", "lão", "già", "bác")


def _guess_character(name: str, gender: str = "", age_group: str = "", description: str = "") -> StoryCharacter:
    tokens = name.lower().split()
    low = name.lower()
    g = gender.strip().lower()
    if g not in ("male", "female"):
        g = "female" if any(w in tokens or low.startswith(w + " ") or low == w for w in _FEMALE_WORDS) else "male"
    age = age_group.strip().lower()
    age = {"senior": "elder", "old": "elder", "young_adult": "adult", "kid": "child"}.get(age, age)
    if age not in ("child", "teen", "adult", "elder"):
        first = tokens[0] if tokens else ""
        if low.startswith(_CHILD_WORDS[1:3]) or first in ("bé", "nhóc", "cu"):
            age = "child"
        elif first in _ELDER_WORDS:
            age = "elder"
        else:
            age = "adult"
    return StoryCharacter(name=name, gender=g, age_group=age, description=str(description or "")[:300])  # type: ignore[arg-type]


def _ensure_character(characters: list[StoryCharacter], name: str, **kw: Any) -> str:
    """Thêm nhân vật nếu chưa có (so không phân biệt hoa thường); trả tên chuẩn đã lưu."""
    if name == NARRATOR:
        return name
    for c in characters:
        if c.name.lower() == name.lower():
            return c.name
    characters.append(_guess_character(name, **kw))
    return name


def _finalize(lines: list[StoryLine], settings: StorySettings) -> list[StoryLine]:
    """Đánh id tăng dần, cuối chương nghỉ chapter_pause_ms."""
    for i, ln in enumerate(lines):
        ln.id = i + 1
        if i + 1 == len(lines) or lines[i + 1].chapter != ln.chapter:
            ln.pause_after_ms = settings.chapter_pause_ms
    return lines


def _heading_line(name: str, chapter: int, settings: StorySettings) -> StoryLine:
    return StoryLine(id=0, chapter=chapter, text=name, pause_after_ms=settings.paragraph_pause_ms, emotion="neutral", emotion_intensity=0.3)


# ---------------------------------------------------------------- Kịch bản không LLM


def quick_script(title: str, text: str, settings: StorySettings) -> ScriptResult:
    """Đọc nhanh: mỗi câu 1 dòng người dẫn truyện, nghỉ theo vị trí câu/đoạn/chương."""
    chapters = split_chapters(text, title)
    lines: list[StoryLine] = []
    for ci, (name, body) in enumerate(chapters):
        if len(chapters) > 1:
            lines.append(_heading_line(name, ci, settings))
        for para in _paragraphs(body):
            sents = split_sentences(" ".join(para))
            for si, s in enumerate(sents):
                last = si + 1 == len(sents)
                pause = settings.paragraph_pause_ms if last else settings.line_pause_ms
                lines.append(StoryLine(id=0, chapter=ci, text=s, pause_after_ms=pause, emotion="neutral", emotion_intensity=0.3))
    return [], _finalize(lines, settings), [name for name, _ in chapters]


_BRACKET_LINE_RE = re.compile(r"^\[([^\]|]{1,40})(?:\|([^\]]{1,30}))?\]\s*(.+)$")
_COLON_LINE_RE = re.compile(r"^([^:\[\]]{1,30}):\s+(.+)$")


# "Mẹ bảo: ..." là lời dẫn, không phải tên người nói
_SPEECH_VERBS = {"nói", "bảo", "hỏi", "đáp", "kêu", "la", "hét", "thưa", "gọi", "quát", "thầm", "rằng", "nghĩ", "trả", "lời", "dặn", "nhắc"}
_NOT_SPEAKERS = {"lưu ý", "chú ý", "ghi chú", "ví dụ", "kết luận", "tóm lại", "câu hỏi", "đáp án", "mẹo", "nguồn", "note", "tip"}


def _colon_name(line: str) -> str | None:
    m = _COLON_LINE_RE.match(line)
    if not m:
        return None
    name = m.group(1).strip()
    low = name.lower()
    if (
        not name[:1].isupper()
        or len(name.split()) > 4
        or re.search(r"[.!?,;…\"“”]", name)
        or low in _NOT_SPEAKERS
        or _SPEECH_VERBS & set(low.split())
    ):
        return None
    return name


def _strip_quotes(text: str) -> str:
    return text.strip().strip("\"“”").strip() or text.strip()


def _parse_tagged(line: str, known: set[str] | None = None) -> tuple[str, str, str]:
    """Trả (người nói, nhãn cảm xúc thô, lời). Không thẻ => người dẫn truyện.

    `Tên: lời` chỉ nhận khi tên thuộc `known` (đã khai báo bằng [Tên] hoặc xuất hiện ở nhiều dòng).
    """
    m = _BRACKET_LINE_RE.match(line)
    if m:
        return _norm_speaker(m.group(1)), (m.group(2) or "").strip(), _strip_quotes(m.group(3))
    name = _colon_name(line)
    if name and (known is None or name.lower() in known):
        return _norm_speaker(name), "", _strip_quotes(line.split(":", 1)[1])
    return NARRATOR, "", line


def _tagged_speakers(text: str) -> set[str]:
    """Tên (chữ thường) được chấp nhận cho cú pháp `Tên: lời`.

    Văn bản đã dùng thẻ [Tên] => mọi `Tên:` hợp lệ; văn xuôi thường => chỉ tên lặp ở >= 2 dòng ("Lưu ý:" 1 lần là lời dẫn).
    """
    counts: Counter[str] = Counter()
    known: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        m = _BRACKET_LINE_RE.match(line)
        if m:
            known.add(_norm_speaker(m.group(1)).lower())
        elif (name := _colon_name(line)) is not None:
            counts[name.lower()] += 1
    return known | {n for n, c in counts.items() if c >= 2 or known}


def tagged_script(title: str, text: str, settings: StorySettings) -> ScriptResult:
    """Cú pháp TTS-Story: `[Tên] lời`, `[Tên|vui] lời`, `Tên: lời`; dòng không thẻ là người dẫn truyện."""
    chapters = split_chapters(text, title)
    known = _tagged_speakers(text)
    characters: list[StoryCharacter] = []
    lines: list[StoryLine] = []
    for ci, (name, body) in enumerate(chapters):
        if len(chapters) > 1:
            lines.append(_heading_line(name, ci, settings))
        for para in _paragraphs(body):
            for li, raw in enumerate(para):
                speaker, emo_raw, words = _parse_tagged(raw, known)
                speaker = _ensure_character(characters, speaker)
                emo_low = emo_raw.lower()
                emotion = _norm_emotion(emo_raw) if emo_raw else "neutral"
                delivery = next((v for k, v in _VI_DELIVERIES.items() if k in emo_low), "")
                if not delivery and emo_low in _ACTING_DELIVERIES:
                    delivery = emo_low
                sents = split_sentences(words)
                for si, s in enumerate(sents):
                    end_para = li + 1 == len(para) and si + 1 == len(sents)
                    lines.append(StoryLine(
                        id=0,
                        chapter=ci,
                        speaker=speaker,
                        text=s,
                        emotion=emotion,
                        emotion_intensity=0.7 if emo_raw else (0.3 if speaker == NARRATOR else 0.5),
                        delivery=delivery or "natural",
                        pause_after_ms=settings.paragraph_pause_ms if end_para else settings.line_pause_ms,
                    ))
    return characters, _finalize(lines, settings), [name for name, _ in chapters]


# ---------------------------------------------------------------- Kịch bản LLM

_CHUNK_CHARS = 3500
_MAX_MISSING = 0.08

_SCRIPT_SYSTEM = f"""Bạn là đạo diễn truyện nói (audiobook) tiếng Việt. Nhiệm vụ: chuyển đoạn văn được giao thành kịch bản đọc nhiều giọng.
QUY TẮC BẮT BUỘC:
1. GIỮ NGUYÊN LỜI VĂN GỐC từng chữ. Không tóm tắt, không lược bỏ, không viết lại, không thêm câu. Mọi câu của đoạn văn phải xuất hiện đúng thứ tự.
2. Tách lời thoại khỏi lời dẫn: phần dẫn như "anh nói", "cô hỏi khẽ" thuộc về "{NARRATOR}". Lời nói trực tiếp thuộc về nhân vật nói câu đó.
3. Bỏ ngoặc kép, gạch đầu dòng quanh lời thoại trong `text`.
4. Mỗi dòng tối đa khoảng 2 câu (dưới 220 ký tự); câu dài thì tách thành nhiều dòng cùng người nói.
5. `speak_text`: bản để đọc, viết số và ký hiệu thành chữ tiếng Việt (ví dụ "3" -> "ba", "%" -> "phần trăm"), giữ dấu câu để diễn cảm. Không cần thì để chuỗi rỗng.
6. Cảm xúc theo ngữ cảnh. `emotion` chỉ thuộc: {", ".join(sorted(_ACTING_EMOTIONS))}. `emotion_intensity` từ 0 đến 1. "{NARRATOR}" chủ yếu neutral, cường độ nhẹ (<= 0.35).
7. `delivery` chỉ thuộc: {", ".join(sorted(_ACTING_DELIVERIES))}. `pace` chỉ thuộc: {", ".join(sorted(_ACTING_PACES))}.
8. `nonverbal_cue` là null hoặc 1 trong: {", ".join(sorted(_ACTING_NONVERBAL))}; dùng tiết chế.
9. `speaker`: dùng đúng tên nhân vật đã biết nếu là người đó; nhân vật mới thì khai báo trong `new_characters` (gender: male|female, age_group: child|teen|adult|elder, description ngắn).
10. `paragraph_end`: true nếu dòng là câu cuối của một đoạn văn gốc.
ĐẦU RA: DUY NHẤT một object JSON {{"new_characters": [...], "lines": [{{"speaker", "text", "speak_text", "emotion", "emotion_intensity", "delivery", "pace", "nonverbal_cue", "paragraph_end"}}]}}. Không giải thích."""


def _alnum(text: str) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def coverage_ratio(source: str, outputs: list[str]) -> float:
    """Tỉ lệ ký tự chữ-số của khối gốc có mặt trong các dòng kịch bản (đếm theo đa tập hợp)."""
    src = Counter(_alnum(source))
    total = sum(src.values())
    if not total:
        return 1.0
    got = Counter(_alnum(" ".join(outputs)))
    return sum((src & got).values()) / total


def _script_covers(source: str, outputs: list[str]) -> float:
    """Độ phủ hai chiều: min(phần gốc giữ lại, phần kịch bản có trong gốc). Bắt cả bỏ sót lẫn lặp/bịa thêm."""
    return min(coverage_ratio(source, outputs), coverage_ratio(" ".join(outputs), [source]))


def _speak_text_ok(text: str, speak: str) -> bool:
    """speak_text chỉ được đổi số/ký hiệu thành chữ, không được viết lại nội dung."""
    letters = re.sub(r"\d", "", text)
    if coverage_ratio(letters, [speak]) < 0.85:
        return False
    digits = sum(ch.isdigit() for ch in text)
    return len(_alnum(speak)) <= 1.3 * len(_alnum(text)) + 25 * digits + 10


def _chunks(chapters: list[tuple[str, str]]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for ci, (_, body) in enumerate(chapters):
        cur: list[str] = []
        for para in _paragraphs(body):
            ptext = " ".join(para)
            if cur and sum(len(x) + 2 for x in cur) + len(ptext) > _CHUNK_CHARS:
                out.append((ci, "\n\n".join(cur)))
                cur = []
            cur.append(ptext)
        if cur:
            out.append((ci, "\n\n".join(cur)))
    return out


def _line_from_entry(entry: dict[str, Any], chapter: int, characters: list[StoryCharacter], settings: StorySettings) -> list[StoryLine]:
    text = re.sub(r"\s+", " ", str(entry.get("text") or "")).strip().strip("\"“”").strip()
    if not text:
        return []
    speaker = _ensure_character(characters, _norm_speaker(entry.get("speaker")))
    nonverbal = str(entry.get("nonverbal_cue") or "").strip().lower()
    speak = re.sub(r"\s+", " ", str(entry.get("speak_text") or "")).strip()
    if speak and not _speak_text_ok(text, speak):
        speak = ""
    delivery = str(entry.get("delivery") or "").strip().lower()
    pace = str(entry.get("pace") or "").strip().lower().replace(" ", "_")
    base = {
        "chapter": chapter,
        "speaker": speaker,
        "emotion": _norm_emotion(entry.get("emotion")),
        "emotion_intensity": _clamp_float(entry.get("emotion_intensity"), 0.0, 1.0, 0.5),
        "delivery": delivery if delivery in _ACTING_DELIVERIES else "natural",
        "pace": pace if pace in _ACTING_PACES else "normal",
        "nonverbal_cue": nonverbal if nonverbal in _ACTING_NONVERBAL else None,
    }
    pieces = split_sentences(text) if len(text) > 260 else [text]
    out = []
    for i, piece in enumerate(pieces):
        out.append(StoryLine(id=0, text=piece, speak_text=speak if len(pieces) == 1 and speak != text else "", pause_after_ms=settings.line_pause_ms, **base))
        base["nonverbal_cue"] = None
    if entry.get("paragraph_end"):
        out[-1].pause_after_ms = settings.paragraph_pause_ms
    return out


async def _notify(on_progress: ProgressFn, done: int, total: int, msg: str) -> None:
    if on_progress is None:
        return
    res = on_progress(done, total, msg)
    if asyncio.iscoroutine(res):
        await res


async def llm_script(
    cfg: AppConfig, title: str, text: str, settings: StorySettings, on_progress: ProgressFn = None
) -> ScriptResult:
    """Truyện phân vai: LLM tách lời dẫn/lời thoại theo khối ~3500 ký tự, tuần tự, có kiểm tra độ phủ."""
    if not cfg.llm_api_base_url.strip() or not cfg.llm_api_key.strip():
        raise RuntimeError("Chưa cấu hình LLM API (địa chỉ và khóa) trong tab Cấu hình")
    chapters = split_chapters(text, title)
    chunks = _chunks(chapters)
    characters: list[StoryCharacter] = []
    lines: list[StoryLine] = []
    seen_heading: set[int] = set()
    for k, (ci, block) in enumerate(chunks):
        if len(chapters) > 1 and ci not in seen_heading:
            seen_heading.add(ci)
            lines.append(_heading_line(chapters[ci][0], ci, settings))
        known = [c.model_dump(include={"name", "gender", "age_group", "description"}) for c in characters]
        context = [f"{ln.speaker}: {ln.text}" for ln in lines[-6:]]
        user = json.dumps(
            {"title": title, "known_characters": known, "previous_lines": context, "text": block},
            ensure_ascii=False,
        )
        block_lines: list[StoryLine] | None = None
        warning = ""
        for attempt in range(2):
            try:
                result = await chat_json(cfg, _SCRIPT_SYSTEM, warning + user, temperature=0.3)
            except LLMTransportError:
                raise  # sai khóa / hết hạn mức / mạng: báo người dùng, không âm thầm đọc nhanh
            except RuntimeError as exc:
                logger.warning("Khối %d lỗi LLM: %s", k + 1, exc)
                result = {}
            if not isinstance(result, dict):
                result = {"lines": result} if isinstance(result, list) else {}
            trial_chars = [c.model_copy() for c in characters]
            for nc in result.get("new_characters") or []:
                if isinstance(nc, dict) and str(nc.get("name") or "").strip():
                    _ensure_character(
                        trial_chars,
                        _norm_speaker(nc["name"]),
                        gender=str(nc.get("gender") or ""),
                        age_group=str(nc.get("age_group") or ""),
                        description=str(nc.get("description") or ""),
                    )
            trial: list[StoryLine] = []
            for entry in result.get("lines") or []:
                if isinstance(entry, dict):
                    trial.extend(_line_from_entry(entry, ci, trial_chars, settings))
            cov = _script_covers(block, [ln.text for ln in trial])
            if trial and cov >= 1 - _MAX_MISSING:
                block_lines, characters = trial, trial_chars
                break
            warning = (
                f"CẢNH BÁO: lần trước kịch bản chỉ khớp {cov:.0%} với nội dung gốc. "
                "Phải giữ NGUYÊN VẸN từng câu, không bỏ sót, không tóm tắt, không lặp, không thêm câu; "
                "speak_text chỉ đổi số và ký hiệu thành chữ.\n"
            )
        if block_lines is None:
            note = f"Khối {k + 1}/{len(chunks)}: LLM bỏ sót nội dung, dùng chế độ đọc nhanh cho khối này"
            logger.warning(note)
            _, block_lines, _ = quick_script(title, block, settings)
            for ln in block_lines:
                ln.chapter = ci
                ln.pause_after_ms = settings.line_pause_ms if ln.pause_after_ms == settings.chapter_pause_ms else ln.pause_after_ms
        else:
            note = f"Đã phân vai khối {k + 1}/{len(chunks)}"
        if block_lines:
            block_lines[-1].pause_after_ms = max(block_lines[-1].pause_after_ms, settings.paragraph_pause_ms)
        lines.extend(block_lines)
        await _notify(on_progress, k + 1, len(chunks), note)
    return characters, _finalize(lines, settings), [name for name, _ in chapters]


_OUTLINE_SYSTEM = """Bạn là nhà văn Việt Nam viết truyện để đọc thành truyện nói. Lập DÀN Ý theo yêu cầu.
ĐẦU RA: DUY NHẤT một object JSON {"title": "...", "summary": "2-3 câu", "characters": [{"name", "gender": "male|female", "age_group": "child|teen|adult|elder", "description"}], "chapters": [{"title": "...", "beats": ["sự kiện 1", "..."]}]}.
Tên nhân vật dễ đọc thành tiếng tiếng Việt. Số chương đúng như yêu cầu."""

_CHAPTER_SYSTEM = """Bạn là nhà văn Việt Nam viết truyện để đọc thành truyện nói. Viết MỘT chương theo dàn ý.
Văn xuôi tiếng Việt tự nhiên, giàu hình ảnh, câu không quá dài; lời thoại đặt trong ngoặc kép kèm lời dẫn rõ ai nói (ví dụ: "Đi thôi," Nam nói.).
Không viết tiêu đề chương, không markdown.
ĐẦU RA: DUY NHẤT một object JSON {"text": "nội dung chương, các đoạn cách nhau bằng dòng trống", "summary": "tóm tắt chương 2 câu"}."""


async def _generate_story_with_agy(cfg: AppConfig, brief: StoryBrief) -> dict[str, str] | None:
    """Ưu tiên dùng AGY CLI (File-First) sáng tác trọn truyện nhanh ~15-25s thay vì gọi Nemotron nhiều lượt."""
    import contextlib
    import shutil
    import tempfile

    agy_bin = shutil.which("agy")
    if not agy_bin:
        return None
    words = brief.minutes * 180
    model = (getattr(cfg, "agy_model", "") or "gemini-4-hydrogen-medium").strip()
    workdir = Path(tempfile.mkdtemp(prefix="agy_story_"))
    out_json = workdir / "story_out.json"
    prompt = (
        "Bạn là nhà văn truyện nói tiếng Việt chuyên nghiệp.\n"
        f"Hãy sáng tác trọn vẹn câu chuyện gồm {brief.chapters} chương (tổng khoảng {words} từ) theo yêu cầu sau:\n"
        f"{json.dumps(brief.model_dump(), ensure_ascii=False)}\n\n"
        "QUY TẮC VIẾT:\n"
        "- Viết văn tiếng Việt tự nhiên, giàu cảm xúc, phù hợp đọc thành tiếng (câu vừa phải, đặt dấu phẩy/ba chấm hợp lý, có đối thoại rõ ràng).\n"
        "- Mỗi chương bắt đầu bằng tiêu đề `## Chương X: ...`, các đoạn cách nhau bằng dòng trống.\n"
        f"- Ghi DUY NHẤT 1 file UTF-8 JSON hợp lệ tại `{out_json}` theo cấu trúc:\n"
        '  {"title": "Tiêu đề truyện", "summary": "Tóm tắt 2 câu", "text": "## Chương 1: ...\\n\\nNội dung..."}\n'
        "- Không in toàn bộ JSON ra màn hình, chỉ xác nhận đã ghi file xong."
    )
    cmd = [
        agy_bin,
        "-m",
        model,
        "--effort",
        "medium",
        "--disable-slash-commands",
        "--output-format",
        "json",
        "--print-timeout",
        "120s",
        "-p",
        prompt,
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(workdir),
        )
        try:
            await asyncio.wait_for(proc.communicate(), timeout=135.0)
        except (asyncio.CancelledError, Exception):
            with contextlib.suppress(Exception):
                proc.kill()
                await proc.wait()
            raise
        if out_json.is_file() and out_json.stat().st_size > 20:
            data = json.loads(out_json.read_text(encoding="utf-8"))
            if isinstance(data, dict) and str(data.get("text") or "").strip():
                return {
                    "title": str(data.get("title") or brief.premise[:60]).strip(),
                    "summary": str(data.get("summary") or "").strip(),
                    "text": str(data.get("text") or "").strip(),
                }
    except Exception:  # noqa: BLE001
        return None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return None


async def generate_story(cfg: AppConfig, brief: StoryBrief) -> dict[str, str]:
    """Sáng tác truyện: ưu tiên AGY CLI siêu tốc (~15-25s), fallback về LLM API (chat_json) nếu AGY không khả dụng."""
    agy_res = await _generate_story_with_agy(cfg, brief)
    if agy_res is not None:
        return agy_res

    words = brief.minutes * 180
    outline = await chat_json(
        cfg,
        _OUTLINE_SYSTEM,
        json.dumps({**brief.model_dump(), "total_words": words}, ensure_ascii=False),
        temperature=0.8,
    )
    if not isinstance(outline, dict):
        raise RuntimeError("LLM trả dàn ý không hợp lệ, hãy thử lại")  # noqa: TRY004
    title = str(outline.get("title") or brief.premise[:60]).strip()
    plan = [c for c in outline.get("chapters") or [] if isinstance(c, dict)][: brief.chapters] or [{"title": title, "beats": []}]
    # shortcut: mỗi chương 1 lần gọi; truyện 1 chương rất dài (> ~2000 từ) có thể bị LLM viết ngắn hơn, cần chia nhỏ theo beats nếu gặp
    per_chapter = max(150, words // len(plan))
    blocks: list[str] = []
    prev_summary = ""
    for i, ch in enumerate(plan):
        name = str(ch.get("title") or f"Chương {i + 1}").strip()
        user = json.dumps(
            {
                "story_title": title,
                "story_summary": outline.get("summary", ""),
                "characters": outline.get("characters", []),
                "audience": brief.audience,
                "genre": brief.genre,
                "style": brief.style,
                "moral": brief.moral,
                "chapter_number": i + 1,
                "total_chapters": len(plan),
                "chapter_title": name,
                "beats": ch.get("beats", []),
                "previous_chapter_summary": prev_summary,
                "target_words": per_chapter,
            },
            ensure_ascii=False,
        )
        res = await chat_json(cfg, _CHAPTER_SYSTEM, user, temperature=0.8)
        body = str((res or {}).get("text") if isinstance(res, dict) else res or "").strip()
        if not body:
            raise RuntimeError(f"LLM không viết được chương {i + 1}, hãy thử lại")
        prev_summary = str(res.get("summary") or "") if isinstance(res, dict) else ""
        blocks.append(f"## {name}\n\n{body}")
    return {"title": title, "summary": str(outline.get("summary") or ""), "text": "\n\n".join(blocks)}


_PODCAST_HOSTS = (("Minh", "male"), ("Lan", "female"))

_PODCAST_SYSTEM = f"""Bạn viết kịch bản podcast tiếng Việt 2 người dẫn: "Minh" (nam) và "Lan" (nữ), trò chuyện tự nhiên, thân thiện về tài liệu được cung cấp.
Cấu trúc: mở đầu chào hỏi và giới thiệu chủ đề; thảo luận lần lượt các ý chính (giải thích dễ hiểu, ví dụ, hỏi đáp qua lại); kết lại tóm tắt và chào.
Câu ngắn, văn nói tự nhiên; trung thành với nội dung tài liệu, không bịa số liệu. Thỉnh thoảng (vừa phải) dùng `nonverbal_cue` "[laughter]".
`emotion` chỉ thuộc: {", ".join(sorted(_ACTING_EMOTIONS))}; `pace` chỉ thuộc: {", ".join(sorted(_ACTING_PACES))}.
ĐẦU RA: DUY NHẤT object JSON {{"lines": [{{"speaker": "Minh|Lan", "text", "speak_text", "emotion", "emotion_intensity", "delivery", "pace", "nonverbal_cue"}}]}}."""


_PODCAST_MAX_CHARS = 40000


async def podcast_script(
    cfg: AppConfig,
    title: str,
    source_text: str,
    minutes: int,
    host_male: str,
    host_female: str,
    settings: StorySettings | None = None,
    on_progress: ProgressFn = None,
) -> ScriptResult:
    """Podcast 2 người dẫn (Minh nam, Lan nữ) từ bài viết nguồn."""
    settings = settings or StorySettings()
    minutes = max(1, min(60, int(minutes or 5)))
    if len(source_text) > _PODCAST_MAX_CHARS:
        await _notify(on_progress, 0, 1, f"Tài liệu dài {len(source_text)} ký tự, podcast chỉ dùng {_PODCAST_MAX_CHARS} ký tự đầu")
    user = json.dumps(
        {"title": title, "target_minutes": minutes, "target_words": minutes * 170, "document": source_text[:_PODCAST_MAX_CHARS]},
        ensure_ascii=False,
    )
    result = await chat_json(cfg, _PODCAST_SYSTEM, user, temperature=0.7)
    entries = result.get("lines") if isinstance(result, dict) else result
    characters = [
        StoryCharacter(name="Minh", gender="male", voice_id=host_male, description="Người dẫn podcast"),
        StoryCharacter(name="Lan", gender="female", voice_id=host_female, description="Người dẫn podcast"),
    ]
    lines: list[StoryLine] = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        spk = str(entry.get("speaker") or "").strip().lower()
        entry = {**entry, "speaker": "Lan" if spk.startswith("lan") else "Minh"}
        raw = str(entry.get("text") or "")
        if "[laughter]" in raw.lower() or "[cười]" in raw.lower():
            entry["nonverbal_cue"] = entry.get("nonverbal_cue") or "[laughter]"
        entry["text"] = re.sub(r"\[[^\]]*\]", " ", raw)
        lines.extend(_line_from_entry(entry, 0, characters, settings))
    if not lines:
        raise RuntimeError("LLM không tạo được kịch bản podcast, hãy thử lại")
    return characters, _finalize(lines, settings), [title]


# ---------------------------------------------------------------- Giọng và cue


def suggest_voices(characters: list[StoryCharacter], narrator_voice: str) -> list[StoryCharacter]:
    """Chỉ điền nhân vật chưa có giọng: trẻ em, người già ưu tiên charon/leda, còn lại xoay vòng cùng giới tính."""
    # giọng của tôi chỉ dùng khi người dùng chọn: tự gán không được đổi giọng (và hash clip) của truyện cũ
    catalog = {g: [v["id"] for v in vs if not v.get("custom")] for g, vs in narrator_voice_catalog().items()}
    narrator = (narrator_voice or "").strip().lower()
    out = [c.model_copy() for c in characters]
    used = {c.voice_id for c in out if c.voice_id}
    for c in out:
        if c.voice_id:
            continue
        if c.age_group == "child":
            c.voice_id = "tre_em_gai" if c.gender == "female" else "tre_em_trai"
            continue
        pool = catalog.get(c.gender) or catalog.get("male", [])
        elder = "leda" if c.gender == "female" else "charon"
        if c.age_group == "elder" and elder not in used and elder != narrator:
            c.voice_id = elder
        else:
            free = [v for v in pool if v not in used and v != narrator]
            if c.age_group != "elder":  # giữ giọng già cho nhân vật già khi còn giọng khác
                free = [v for v in free if v not in ("charon", "leda")] or free
            if not free:  # hết giọng: dùng lại, vẫn tránh giọng người dẫn nếu được
                free = [v for v in pool if v != narrator] or pool
                n = sum(1 for x in out if x.voice_id and omnivoice_voice_gender(x.voice_id) == c.gender)
                free = free[n % len(free) :] + free[: n % len(free)]
            c.voice_id = free[0]
        used.add(c.voice_id)
    return out


@functools.lru_cache(maxsize=16)
def _pron_matcher(items: tuple[tuple[str, str], ...]) -> Callable[[str], str]:
    def _caps(k: str) -> bool:  # viết tắt toàn chữ HOA (AI, NASA): khớp đúng hoa thường
        return len(k) >= 2 and k == k.upper() and k != k.lower()

    exact = {k: v for k, v in items if _caps(k)}
    loose = {k.lower(): v for k, v in items if not _caps(k)}
    keys = sorted([(k, False) for k in exact] + [(k, True) for k in loose], key=lambda x: (-len(x[0]), x[1]))
    alt = "|".join(f"(?i:{re.escape(k)})" if ci else re.escape(k) for k, ci in keys)
    rx = re.compile(rf"(?<!\w)(?:{alt})(?!\w)")
    return lambda text: rx.sub(lambda m: exact.get(m.group(0)) or loose[m.group(0).lower()], text)


def apply_pronunciations(text: str, pronunciations: dict[str, str]) -> str:
    """Thay từ theo từ điển phát âm: khớp nguyên từ, từ dài trước.

    Không phân biệt hoa thường ("Harry" khớp "harry"), trừ từ viết tắt toàn chữ HOA ("AI", "NASA") chỉ
    khớp đúng như vậy để không đổi nhầm từ tiếng Việt ("Ai đã...", "không ai").
    """
    items = tuple(sorted((k.strip(), v) for k, v in (pronunciations or {}).items() if k.strip()))
    return _pron_matcher(items)(text) if items else text


_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def _roman_to_int(roman: str) -> int:
    total = 0
    for i, ch in enumerate(roman):
        v = _ROMAN[ch]
        total += -v if i + 1 < len(roman) and _ROMAN[roman[i + 1]] > v else v
    return total


def normalize_vi_text(text: str) -> str:
    """Chuẩn hóa số/ký hiệu hay gặp trong văn xuôi tiếng Việt trước khi gửi worker (worker chỉ đọc số nguyên).

    1.000.000 -> 1000000; 3,5 -> 3 phẩy 5; 50% -> 50 phần trăm; 10:30 -> 10 giờ 30;
    2/9/1945 -> ngày 2 tháng 9 năm 1945; Chương IV -> Chương 4; … -> ...
    """
    t = text.replace("…", "...")
    t = re.sub(
        r"\b((?i:Chương|Phần|Hồi|Tập|Quyển|Chapter|Part))\s+([IVXLC]+)\b",
        lambda m: f"{m.group(1)} {_roman_to_int(m.group(2))}",
        t,
    )

    def _date(m: re.Match[str]) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        return f"ngày {d} tháng {mo} năm {y}" if 1 <= d <= 31 and 1 <= mo <= 12 else m.group(0)

    t = re.sub(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4})(?![\d/])", _date, t)
    t = re.sub(
        r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])",
        lambda m: f"{int(m.group(1))} giờ" + (f" {int(m.group(2))}" if int(m.group(2)) else ""),
        t,
    )
    # nhóm nghìn: 1.000.000 (kiểu Việt) hoặc 12,000 (kiểu Anh)
    t = re.sub(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?![\d.]|,\d)", lambda m: m.group(0).replace(".", ""), t)
    t = re.sub(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,]|\.\d)", lambda m: m.group(0).replace(",", ""), t)
    t = re.sub(r"(?<![\d.,])(\d+)[,.](\d{1,2})(?![\d.,])", r"\1 phẩy \2", t)  # 3,5 / 3.5 (1-2 chữ số lẻ)
    return re.sub(r"(\d)\s*%", r"\1 phần trăm", t)


def is_speakable(text: str) -> bool:
    """Worker bỏ mọi [thẻ] rồi bỏ câu không còn chữ/số ("[Nhạc nổi lên]", "...", "* * *"): không gửi lên Colab."""
    return any(ch.isalnum() for ch in re.sub(r"\[[^\]]*\]", "", text or ""))


def clip_hash(
    speak_text: str, voice: str, emotion: str, intensity: float, delivery: str, pace: str, speed: float, nonverbal: str | None,
    engine: str = "v9",
) -> str:
    # engine: "v9" (OmniVoice, giữ nguyên để clip cũ dùng lại được) hoặc "v8" (VieNeu)
    payload = json.dumps(
        [speak_text, voice, emotion, round(float(intensity), 3), delivery, pace, round(float(speed), 3), nonverbal, engine],
        ensure_ascii=False,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _voice_rev(voice: str) -> str:
    """Giọng của tôi: kèm mtime các clip mẫu (.wav) để thay clip thì clip đã đọc bằng giọng cũ không bị dùng lại."""
    if not voice.startswith("my_"):
        return voice
    try:
        d = custom_voices.clip_path(voice).parent
        rev = max((p.stat().st_mtime_ns for p in d.glob("*.wav") if "." not in p.stem), default=0)
    except (ValueError, OSError):
        return voice
    return f"{voice}@{rev}"


_V8_CHILD_MAP = {"tre_em_trai": "preset_vi_child_boy", "tre_em_gai": "preset_vi_child_girl"}


def _v8_voice(voice_id: str, gender: str, child: str = "") -> str:
    """Giọng cho worker v8: giọng có trong danh mục v8 giữ nguyên (không qua bộ quy đổi v9); còn lại quy đổi như v9."""
    picked = canonical_v8_voice(_V8_CHILD_MAP.get(voice_id, voice_id) if voice_id else "")
    if picked:
        return picked
    resolved = _resolve_omnivoice_voice(voice_id, gender, child)
    return _V8_CHILD_MAP.get(resolved, resolved)  # worker v8 không biết tre_em_*


def build_cues(story: Story, only_ids: set[int] | None = None) -> list[tuple[StoryLine, SubtitleCue, str]]:
    """Dựng cue cho worker v9 (timing=clips) và clip_hash của từng dòng (`only_ids`: chỉ các dòng này)."""
    s = story.settings
    chars = {c.name.lower(): c for c in suggest_voices(story.characters, s.narrator_voice)}
    engine = "v8" if s.tts_engine == "vieneu_48k" else "v9"
    resolve = _v8_voice if engine == "v8" else _resolve_omnivoice_voice
    narrator_voice = resolve(s.narrator_voice or "ly", omnivoice_voice_gender(s.narrator_voice))
    out: list[tuple[StoryLine, SubtitleCue, str]] = []
    revs: dict[str, str] = {}
    for line in story.lines:
        if only_ids is not None and line.id not in only_ids:
            continue
        char = chars.get(line.speaker.lower()) if line.speaker != NARRATOR else None
        is_narrator = char is None
        if is_narrator:
            voice = narrator_voice
        else:
            # gợi ý giọng trẻ em chỉ khi người dùng chưa chọn giọng
            child = "child" if char.age_group == "child" and not char.voice_id else ""
            voice = resolve(char.voice_id, char.gender, child)
        gender = omnivoice_voice_gender(voice)
        speak = normalize_vi_text(apply_pronunciations((line.speak_text or line.text).strip(), s.pronunciations))
        emotion = line.emotion if line.emotion in _ACTING_EMOTIONS else _norm_emotion(line.emotion)
        intensity = _clamp_float(line.emotion_intensity, 0.0, 1.0, 0.5)
        delivery = line.delivery if line.delivery in _ACTING_DELIVERIES else "natural"
        pace = line.pace if line.pace in _ACTING_PACES else "normal"
        nonverbal = line.nonverbal_cue if line.nonverbal_cue in _ACTING_NONVERBAL else None
        if s.emotion_mode == "off":
            emotion, intensity, delivery, nonverbal = "neutral", 0.2, "natural", None
        elif s.emotion_mode == "light":
            if emotion in ("anger", "disgust") and intensity < 0.7:
                emotion = "neutral"
            intensity = min(intensity, 0.45)
        if is_narrator and s.emotion_mode != "full":
            intensity = min(intensity, 0.35)
        cue = SubtitleCue(
            index=line.id,
            start_ms=0,
            end_ms=0,
            text=line.text,
            speak_text=speak,
            character=line.speaker,
            gender=gender,
            voice_preset_id=voice,
            voice_actor=voice,
            emotion=emotion,
            emotion_intensity=intensity,
            delivery=delivery,
            pace=pace,
            nonverbal_cue=nonverbal,
            speed=s.speed,
        )
        if voice not in revs:
            revs[voice] = _voice_rev(voice)
        rev = revs[voice]
        out.append((line, cue, clip_hash(speak, rev, emotion, intensity, delivery, pace, s.speed, nonverbal, engine)))
    return out
