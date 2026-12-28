"""Subtitle parsing, sentence merging, slot fitting, and Gemini translation."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import unicodedata

logger = logging.getLogger(__name__)
import itertools
from collections.abc import Iterable
from typing import Any

import httpx
import pysubs2

from thuyet_minh.models import SubtitleCue

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ASS_TAG_RE = re.compile(r"\{[^}]+\}")
_SDH_DESC_RE = re.compile(r"\[[^\]]+\]")
_SPACE_RE = re.compile(r"\s+")
_SENTENCE_END_RE = re.compile(r'[.!?:…"\”\)\]\-–—]\s*$')
_SENTENCE_BOUNDARY_RE = re.compile(r"(?:^|[.!?…:\n]\s*|(?:^|\s)[-–—]\s*|[\"“'(\[]\s*)$")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def clean_dialogue_turn_text(text: str) -> str:
    """Strip leading dialogue dash markers and whitespace."""
    return re.sub(r"^[-–—]+\s*", "", text.strip()).strip()

_UNAMBIGUOUS_ACRONYMS = {
    "FBI",
    "CIA",
    "NSA",
    "NASA",
    "NATO",
    "UNESCO",
    "UNICEF",
    "USSR",
    "SWAT",
    "KGB",
    "UFO",
    "VIP",
    "TV",
    "DNA",
    "ADN",
    "HIV",
    "COVID",
    "GPS",
    "USB",
    "ATM",
    "SMS",
    "CEO",
    "CFO",
    "CTO",
    "DVD",
    "CD",
    "PC",
    "SOS",
    "USA",
    "UK",
    "EU",
    "UN",
    "WHO",
    "TPHCM",
    "CSGT",
    "UBND",
    "HCM",
    "OK",
    "DJ",
    "MC",
    "IQ",
    "WIFI",
}
_MIXED_CASE_ONLY_ACRONYMS = {"AI", "IT", "ID", "PR", "HR"}


_ACRONYM_SPEECH_MAP: dict[str, str] = {
    "FBI": "ép bi ai",
    "CIA": "xi ai ây",
    "VIP": "vê ai pi",
    "TV": "ti vi",
    "AI": "ây ai",
    "DNA": "đê en a",
    "CEO": "xi i ô",
    "KFC": "kép xi",
    "OK": "ô kê",
    "SOS": "ét ô ét",
    "USA": "u ét a",
    "NASA": "na xa",
    "COVID": "cô vít",
    "COVID-19": "cô vít 19",
    "YOUTUBE": "diu túp",
    "GOOGLE": "gu gồ",
    "FACEBOOK": "phây buốc",
    "CAPTAIN": "thuyền trưởng",
    "ROGER": "rõ",
    "COPY": "nghe rõ",
    "MAYDAY": "cấp cứu",
}
_ACRONYM_SPEECH_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _ACRONYM_SPEECH_MAP) + r")\b"
)


_VI_DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
_UNIT_MAP: dict[str, str] = {
    "%": "phần trăm",
    "km/h": "ki lô mét trên giờ",
    "km": "ki lô mét",
    "m": "mét",
    "cm": "xen ti mét",
    "mm": "mi li mét",
    "kg": "ki lô gam",
    "g": "gam",
    "mg": "mi li gam",
    "ml": "mi li lít",
    "l": "lít",
    "s": "giây",
    "h": "giờ",
    "ph": "phút",
    "°c": "độ xê",
    "độ c": "độ xê",
}


def int_to_vietnamese(n: int) -> str:
    """Convert an integer to its spoken Vietnamese natural text equivalent."""
    if n == 0:
        return "không"
    if n < 0:
        return "âm " + int_to_vietnamese(-n)

    def read_triple(num: int, show_hundred_zero: bool = False) -> str:
        h = num // 100
        t = (num % 100) // 10
        u = num % 10
        res = []
        if h > 0 or show_hundred_zero:
            res.append(_VI_DIGITS[h] + " trăm")
        if t == 0:
            if h > 0 or show_hundred_zero:
                if u > 0:
                    res.append("linh")
                    res.append(_VI_DIGITS[u])
            else:
                res.append(_VI_DIGITS[u])
        elif t == 1:
            res.append("mười")
            if u == 5:
                res.append("lăm")
            elif u > 0:
                res.append(_VI_DIGITS[u])
        else:
            res.append(_VI_DIGITS[t] + " mươi")
            if u == 1:
                res.append("mốt")
            elif u == 4:
                res.append("tư")
            elif u == 5:
                res.append("lăm")
            elif u > 0:
                res.append(_VI_DIGITS[u])
        return " ".join(res)

    chunks: list[tuple[int, int]] = []
    names = ["", "nghìn", "triệu", "tỷ"]
    temp = n
    idx = 0
    while temp > 0:
        chunk = temp % 1000
        if chunk > 0:
            chunks.append((chunk, idx))
        temp //= 1000
        idx += 1

    parts: list[str] = []
    for chunk, i in reversed(chunks):
        show_hz = (i < len(chunks) - 1) and (chunk < 100)
        c_str = read_triple(chunk, show_hundred_zero=show_hz)
        scale = names[i]
        if scale:
            parts.append(c_str + " " + scale)
        else:
            parts.append(c_str)
    return " ".join(parts)


def decimal_to_vietnamese(num_str: str) -> str:
    """Convert a decimal number string (e.g. '3.5' or '3,5') to spoken Vietnamese."""
    parts = re.split(r"[.,]", num_str)
    if len(parts) == 2:
        whole = int(parts[0]) if parts[0] else 0
        dec = parts[1]
        dec_words = " ".join(_VI_DIGITS[int(d)] for d in dec if d.isdigit())
        return f"{int_to_vietnamese(whole)} phẩy {dec_words}"
    try:
        return int_to_vietnamese(int(num_str))
    except ValueError:
        return num_str


def verbalize_vietnamese_numbers(text: str) -> str:
    """Verbalize numbers, units, percentages, decimals, and times into natural spoken Vietnamese words."""
    # 1. Times HH:MM
    def _sub_time(m: re.Match[str]) -> str:
        hh = int(m.group(1))
        mm = int(m.group(2))
        h_str = int_to_vietnamese(hh) + " giờ"
        if mm == 0:
            return h_str
        if mm == 30:
            return h_str + " rưỡi"
        return h_str + " " + int_to_vietnamese(mm) + " phút"

    text = re.sub(r"\b([0-1]?[0-9]|2[0-3]):([0-5][0-9])\b", _sub_time, text)

    # 2. Number + Unit (supports decimals, e.g. 3.5 độ C, 15km, 80%)
    units_pattern = "|".join(re.escape(k) for k in sorted(_UNIT_MAP.keys(), key=len, reverse=True))

    def _sub_unit(m: re.Match[str]) -> str:
        raw_num = m.group(1)
        unit = m.group(2).lower()
        num_str = decimal_to_vietnamese(raw_num)
        unit_str = _UNIT_MAP.get(unit, unit)
        return f"{num_str} {unit_str}"

    text = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*(" + units_pattern + r")(?!\w)",
        _sub_unit,
        text,
        flags=re.IGNORECASE,
    )

    # 3. Decimals without units (e.g. 3.5, 3,5)
    def _sub_dec(m: re.Match[str]) -> str:
        return decimal_to_vietnamese(m.group(0))

    text = re.sub(r"\b\d+[.,]\d+\b", _sub_dec, text)

    # 4. Standalone integers
    def _sub_int(m: re.Match[str]) -> str:
        num = int(m.group(1))
        return int_to_vietnamese(num)

    return re.sub(r"\b(\d+)\b", _sub_int, text)


def normalize_for_f5tts(text: str) -> str:
    """Normalize spoken text specifically for F5-TTS ViVoice synthesis.

    - Normalizes Unicode to NFC.
    - Expands well-known numbers, units, times, and percentages into words.
    - Expands well-known uppercase acronyms and proper nouns phonetically (e.g. 'FBI' -> 'ép bi ai').
    - Strips leading dialogue dashes and redundant whitespace.
    - Converts text to lowercase because ViVoice was trained on 1,000h of lowercase transcripts.
    """
    clean = unicodedata.normalize("NFC", text).strip()
    if not clean:
        return ""
    # Strip leading bullet/dialogue dashes so they are not pronounced as hyphen/pause
    clean = re.sub(r"^[-–—]\s*", "", clean)
    clean = verbalize_vietnamese_numbers(clean)

    def _replace_acronym(m: re.Match[str]) -> str:
        return _ACRONYM_SPEECH_MAP.get(m.group(0).upper(), m.group(0))

    clean = _ACRONYM_SPEECH_RE.sub(_replace_acronym, clean)
    clean = _SPACE_RE.sub(" ", clean).strip()
    return clean.lower()


_SAFE_CLAUSE_CONJ_RE = re.compile(
    r"\b(?:nhưng|tuy nhiên|bởi vì|cho nên|vì vậy|thế nên|mặc dù)\b",
    re.IGNORECASE,
)


def _insert_long_clause_breath(text: str) -> str:
    """Chèn tối đa 1 dấu phẩy lấy hơi cho đoạn không dấu câu dài >= 16 từ trước từ nối mệnh đề chắc chắn."""
    segments = re.split(r"([.,!?;:…])", text)
    out: list[str] = []
    for seg in segments:
        if not seg or seg in ".,!?;:…":
            out.append(seg)
            continue
        words = seg.split()
        if len(words) < 16:
            out.append(seg)
            continue
        low_bound = int(len(words) * 0.35)
        high_bound = int(len(words) * 0.70)
        best_pos: int | None = None
        for m in _SAFE_CLAUSE_CONJ_RE.finditer(seg):
            prefix_words = len(seg[: m.start()].split())
            if low_bound <= prefix_words <= high_bound:
                best_pos = m.start()
                break
        if best_pos is not None and best_pos > 0:
            left = seg[:best_pos].rstrip()
            right = seg[best_pos:].lstrip()
            if left and not left.endswith((",", ".", "!", "?", ";", ":")):
                seg = f"{left}, {right}"
        out.append(seg)
    return "".join(out)


def normalize_for_vieneu(text: str) -> str:
    """Normalize spoken text specifically for VieNeu-TTS synthesis.

    - Normalizes Unicode to NFC.
    - Converts pause duration tags [0.3], [0.5], [1s] directly into natural ellipsis pauses (...).
    - Preserves valid inline emotion cues: [cười], [thở dài], [hắng giọng], [đằng hắng].
    - Strips unwanted/invalid bracketed sound descriptors (e.g. [tiếng súng], [nhạc nền], {cảm_xúc}, <tag>).
    - Verbalizes numbers, units, times, and percentages into natural Vietnamese words.
    - Preserves English proper nouns and mixed-case code-switching text for VieNeu-TTS bilingual G2P.
    - Normalizes natural breathing punctuation (…, ;, spaced dashes, duplicate marks) without breaking hyphenated words.
    - Inserts a single safe comma pause in punctuation-free segments >= 16 words before strong clause conjunctions.
    """
    clean = unicodedata.normalize("NFC", text).strip()
    if not clean:
        return ""

    # 1. Strip HTML and ASS curly-brace tags
    clean = _HTML_TAG_RE.sub("", clean)
    clean = _ASS_TAG_RE.sub("", clean)

    # 2. Chuyển đổi toàn bộ nhãn số tạm dừng [0.3], [0.5], [1s] thành dấu ba chấm " ... "
    # để tránh việc G2P/Tokenizer đọc literal thành "ừm không chấm ba"
    clean = re.sub(r"\[\s*\d+(?:[.,]\d+)?(?:\s*(?:s|giây))?\s*\]", " ... ", clean, flags=re.IGNORECASE)

    # 3. Protect valid emotion tags [cười], [thở dài], [hắng giọng]
    placeholders: dict[str, str] = {}

    def _protect_tag(m: re.Match[str]) -> str:
        inside = m.group(1).strip()
        if re.match(r"^(cười|thở dài|hắng giọng|đằng hắng)$", inside, re.IGNORECASE):
            tag_content = f"[{inside.lower()}]"
            ph = f"__VIENEU_TAG_{len(placeholders)}__"
            placeholders[ph] = tag_content
            return ph
        # Loại bỏ các thẻ khác trong ngoặc vuông
        return ""

    clean = re.sub(r"\[([^\]]+)\]", _protect_tag, clean)

    # 4. Strip leading bullet/dialogue dashes
    clean = re.sub(r"^[-–\u2014]+\s*", "", clean)

    # 5. Chuẩn hóa dấu câu ngắt nhịp tự nhiên (giữ nguyên từ ghép như Spider-Man)
    # và dọn các ký tự đặc biệt mà sea_g2p của VieNeu-TTS tự đọc thành chữ lạ (khoảng/sao/thăng/trên/mũ)
    clean = re.sub(r"[~～]\s*(?=\d)", "khoảng ", clean)
    clean = re.sub(r"[~～]+", "", clean)
    clean = re.sub(r"(?<!\d)\*+|\*+(?!\d)", "", clean)
    clean = re.sub(r"#(\d+)", r"số \1", clean)
    clean = re.sub(r"#+", "", clean)
    clean = re.sub(r"(?<=[^\W\d_])\s*/\s*(?=[^\W\d_])", ", ", clean)
    clean = re.sub(r"(?<!\d)\^|\^(?!\d)", "", clean)
    clean = clean.replace("…", "...")
    clean = clean.replace(";", ", ")
    # Dấu ngắt lời cuối câu (-- hoặc - ở cuối) -> ...
    clean = re.sub(r"\s*(?:--|–|\u2014)\s*$", "...", clean)
    clean = re.sub(r"\s+-\s*$", "...", clean)
    # Dấu ngắt nhịp giữa câu có khoảng trắng 2 bên hoặc gạch kép -> ,
    clean = re.sub(r"\s*--\s*", ", ", clean)
    clean = re.sub(r"\s+[-–\u2014]\s+", ", ", clean)

    # 6. Verbalize numbers, units, times outside protected tags
    clean = verbalize_vietnamese_numbers(clean)

    # 7. Chèn điểm lấy hơi an toàn cho câu dài thiếu dấu câu (>= 16 từ)
    clean = _insert_long_clause_breath(clean)

    # 8. Dọn dấu câu lặp và khoảng trắng quanh dấu câu
    clean = re.sub(r"\.{4,}", "...", clean)
    clean = re.sub(r"(?<!\.)\.\.(?!\.)", "...", clean)
    clean = re.sub(r",\s*,+", ", ", clean)
    clean = re.sub(r"\s+([,!?])", r"\1", clean)
    clean = re.sub(r"([,;!?])([^\s.\"'»)\]}!?])", r"\1 \2", clean)

    # 9. Restore valid protected VieNeu tags
    for ph, tag in placeholders.items():
        clean = clean.replace(ph, tag)

    clean = _SPACE_RE.sub(" ", clean).strip()
    return clean



def normalize_tts_text(text: str) -> str:
    """Normalize subtitle text for Vietnamese TTS synthesis.

    - Normalizes Unicode to standard precomposed NFC.
    - Converts shout-caps and all-caps titles (e.g. 'KẺ CẮP LINH HỒN' -> 'Kẻ cắp linh hồn')
      so multilingual TTS doesn't spell or mispronounce them in English.
    - Preserves standard well-known acronyms (FBI, CIA, NASA, TV, VIP, etc.).
    - Preserves normal mixed-case sentences and proper nouns.
    """
    clean = unicodedata.normalize("NFC", text).strip()
    if not clean:
        return ""
    letters = [ch for ch in clean if ch.isalpha()]
    is_all_caps_cue = len(letters) >= 2 and all(ch.isupper() for ch in letters)

    def _replace_word(match: re.Match[str]) -> str:
        word = match.group(0)
        if word in _UNAMBIGUOUS_ACRONYMS:
            return word
        if not is_all_caps_cue and word in _MIXED_CASE_ONLY_ACRONYMS:
            return word
        should_lower = False
        if is_all_caps_cue or len(word) >= 2 and word.isupper():
            should_lower = True

        if not should_lower:
            return word

        lowered = word.lower()
        prefix = clean[: match.start()]
        if _SENTENCE_BOUNDARY_RE.search(prefix):
            return lowered[0].upper() + lowered[1:]
        return lowered

    return _WORD_RE.sub(_replace_word, clean)


def clean_subtitle_text(raw_text: str) -> str:
    """Strip HTML/ASS styling tags, SDH sound descriptions, and collapse newlines into clean spoken text."""
    text = raw_text.replace("\\N", "\n").replace("\\n", "\n")
    text = _ASS_TAG_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)
    text = _SDH_DESC_RE.sub("", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    has_dash = any(line.startswith(("-", "–", "—")) for line in lines)
    if len(lines) >= 2 and has_dash:
        return "\n".join(normalize_tts_text(line) for line in lines)
    collapsed = _SPACE_RE.sub(" ", " ".join(lines)).strip()
    return normalize_tts_text(collapsed)


# ---------------------------------------------------------------------------
# Lọc dòng rác trong phụ đề tải về (credit dịch giả, quảng cáo, lời bài hát, mô tả âm thanh)
# ---------------------------------------------------------------------------

# Quảng cáo / URL: lọc ở MỌI vị trí. Cố ý hẹp để không xóa nhầm thoại thật
# (vd "Nhớ like và subscribe nha" là thoại phim -> chỉ coi là quảng cáo khi có "kênh/channel").
_JUNK_AD_RE = re.compile(
    r"\b(?:opensubtitles|subscene|addic7ed|yifysubtitles|podnapisi|subdl|subsource|phudeviet|subtitlecat|tvsubtitles)\b"
    r"|ghiền\s*mì\s*gõ",
    re.IGNORECASE,
)
# Chỉ xét ở vùng biên (vài cue đầu/cuối): URL, lời mời đăng ký kênh, credit dịch giả.
# Ở giữa phim các mẫu này dễ là thoại thật ("theo dõi kênh tin tức", "vào www.google.com mà tra").
_JUNK_EDGE_AD_RE = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|\b(?:subscribe|đăng\s*k[ýí])\b[^\n]{0,40}\b(?:kênh|channel)\b",
    re.IGNORECASE,
)
# Credit: từ khóa rõ nghĩa + ":" hoặc "bởi/by" + tên ngắn, không phải câu hỏi.
_JUNK_CREDIT_RE = re.compile(
    r"^\W*(?:biên\s*dịch|người\s*dịch|dịch\s*giả|dịch\s*thuật|dịch\s*bởi|phụ\s*đề(?:\s*tiếng\s*việt)?|việt\s*hóa"
    r"|vietsub|hiệu\s*đính|translated\s*by|translation\s*by|subtitles?\s*by|subbed\s*by|captions?\s*by"
    r"|synced\s*(?:and\s*corrected\s*)?by|ripped\s*by)\b"
    r"\s*(?::|\bbởi\b(?!\s*vì)|\bby\b)?\s*[^?!\n]{1,40}$",
    re.IGNORECASE,
)
_JUNK_CREDIT_EDGE = 4  # số cue đầu/cuối được xét credit
_LYRIC_LINE_RE = re.compile(
    r"^\s*[♪♫♩♬🎵🎶]|[♪♫♩♬🎵🎶]\s*$"
    r"|^\s*[\[\(]\s*(?:singing|hát|ca\s*hát|music|nhạc|theme\s*song|song|lyrics?)\b[^\]\)]{0,40}[\]\)]\s*$",
    re.IGNORECASE,
)
_ASS_MUSIC_STYLE_RE = re.compile(
    r"(?:^|[\s_\-.])(?:op|ed|opening|ending|song|songs|lyric|lyrics|karaoke|romaji|kanji|music|theme)(?:$|[\s_\-.0-9])",
    re.IGNORECASE,
)
_PAREN_DESC_LINE_RE = re.compile(r"^\s*\((?:[^()?!,.\s]+\s*){1,4}\)\s*$")


def _visible_lines(event_text: str) -> list[str]:
    text = event_text.replace("\\N", "\n").replace("\\n", "\n")
    text = _ASS_TAG_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)
    return [ln.strip() for ln in text.splitlines()]


def filter_junk_subtitles(content: str) -> tuple[str, list[str]]:
    """Bỏ dòng rác khỏi phụ đề trước khi căn khớp và đưa sang TTS.

    - Quảng cáo / URL / tên trang phụ đề: xóa cả cue, ở mọi vị trí.
    - Credit dịch giả: xóa cả cue, chỉ trong `_JUNK_CREDIT_EDGE` cue thoại đầu và cuối.
    - Style nhạc của file .ass (OP/ED/Song/Lyrics/Karaoke/Romaji/Kanji): xóa cả cue (có chốt an toàn <= 50%).
    - Lời bài hát (dòng bắt đầu/kết thúc bằng ♪/♫/♩/♬/🎵/🎶 hoặc [singing]/[hát]) và dòng mô tả
      trọn trong ngoặc tròn: xóa theo DÒNG, cue chỉ bị xóa khi không còn dòng thoại nào.

    Trả về (nội dung SRT mới, danh sách mô tả các dòng đã xóa). Không có gì để xóa, hoặc xóa
    hết sạch phụ đề, thì trả lại nguyên `content` và danh sách rỗng.
    """
    try:
        subs = pysubs2.SSAFile.from_string(content)
    except Exception:  # noqa: BLE001
        return content, []
    events = [ev for ev in subs if not ev.is_comment and any(_visible_lines(ev.text))]
    n = len(events)
    if n == 0:
        return content, []

    content_low = content.lower()
    is_ass_source = "[v4+ styles]" in content_low or "[v4 styles]" in content_low
    music_style_ids: set[int] = set()
    if is_ass_source:
        music_style_ids = {id(ev) for ev in events if _ASS_MUSIC_STYLE_RE.search(ev.style or "")}
        # Chốt an toàn: không xóa theo style nếu tỷ lệ bị xóa > 50% tổng số câu
        if len(music_style_ids) > n * 0.5:
            music_style_ids.clear()

    removed: list[str] = []
    keep_ids: set[int] = set()
    for pos, ev in enumerate(events):
        lines = [ln for ln in _visible_lines(ev.text) if ln]
        joined = " ".join(lines)
        if id(ev) in music_style_ids:
            removed.append(f"style nhạc ({ev.style}): {joined[:60]}")
            continue
        if _JUNK_AD_RE.search(joined):
            removed.append(f"quảng cáo: {joined[:60]}")
            continue
        at_edge = pos < _JUNK_CREDIT_EDGE or pos >= n - _JUNK_CREDIT_EDGE
        if at_edge and _JUNK_EDGE_AD_RE.search(joined):
            removed.append(f"quảng cáo: {joined[:60]}")
            continue
        if at_edge and _JUNK_CREDIT_RE.search(joined):
            removed.append(f"credit: {joined[:60]}")
            continue
        kept = [ln for ln in lines if not _LYRIC_LINE_RE.search(ln) and not _PAREN_DESC_LINE_RE.match(ln)]
        if len(kept) != len(lines):
            dropped = [ln for ln in lines if ln not in kept]
            removed.append(f"lời hát/mô tả: {' / '.join(dropped)[:60]}")
            if not kept:
                continue
            ev.text = "\\N".join(kept)
        keep_ids.add(id(ev))
    if not removed or not keep_ids:
        return content, []
    subs.events = [ev for ev in subs if ev.is_comment or id(ev) in keep_ids]
    return subs.to_string("srt"), removed


class SyncQuality:
    """Độ khớp giữa sub Việt đã căn và phụ đề mốc (nhúng trong phim)."""

    def __init__(
        self,
        matched_ratio: float,
        head_ratio: float,
        tail_ratio: float,
        median_abs_ms: int,
        baseline: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.matched_ratio = matched_ratio
        self.head_ratio = head_ratio
        self.tail_ratio = tail_ratio
        self.median_abs_ms = median_abs_ms
        # Tỉ lệ khớp tốt nhất khi CỐ Ý dịch sub Việt đi khoảng ±4/8/15s (khớp do ngẫu nhiên vì phụ đề mốc dày)
        self.baseline = baseline

    @property
    def ok(self) -> bool:
        b_all, b_head, b_tail = self.baseline
        return (
            self.matched_ratio >= max(0.5, b_all + 0.15)
            and self.head_ratio >= b_head + 0.1
            and self.tail_ratio >= b_tail + 0.1
        )


def measure_sync_quality(
    vi_cues: list[SubtitleCue], ref_cues: list[SubtitleCue], window_ms: int = 1000, min_cues: int = 20
) -> SyncQuality | None:
    """Đo mỗi câu Việt có mốc bắt đầu của câu phụ đề mốc nào trong ±window_ms (tự co theo mật độ mốc) không.

    Dùng mốc bắt đầu thay cho tỉ lệ chồng lấn vì câu Việt hay gộp nhiều câu Anh. Tách riêng 20% đầu và
    20% cuối để phát hiện lệch từng đoạn (intro khác nhau, sai tốc độ khung hình). Ít câu quá thì không đo.
    """
    import bisect
    import statistics

    if len(vi_cues) < min_cues or len(ref_cues) < min_cues:
        return None
    ref_starts = sorted(c.start_ms for c in ref_cues)
    vi_starts = [c.start_ms for c in vi_cues]
    # Phụ đề mốc càng dày thì cửa sổ càng hẹp, nếu không lệch vài giây vẫn "trúng" câu khác do ngẫu nhiên
    gaps = [b - a for a, b in itertools.pairwise(ref_starts) if b > a]
    if gaps:
        window_ms = max(250, min(window_ms, int(0.3 * statistics.median(gaps))))

    def diffs_for(shift: int) -> list[int]:
        out: list[int] = []
        for st in vi_starts:
            x = st + shift
            k = bisect.bisect_left(ref_starts, x)
            out.append(min(abs(ref_starts[j] - x) for j in (k - 1, k) if 0 <= j < len(ref_starts)))
        return out

    n = len(vi_starts)
    edge = max(1, n // 5)

    def ratios(d: list[int]) -> tuple[float, float, float]:
        def r(part: list[int]) -> float:
            return round(sum(1 for x in part if x <= window_ms) / len(part), 3)

        return r(d), r(d[:edge]), r(d[-edge:])

    diffs = diffs_for(0)
    real = ratios(diffs)
    shifted = [ratios(diffs_for(s)) for s in (-15300, -7700, -3900, 3900, 7700, 15300)]
    baseline = tuple(max(x[i] for x in shifted) for i in range(3))
    return SyncQuality(
        matched_ratio=real[0],
        head_ratio=real[1],
        tail_ratio=real[2],
        median_abs_ms=int(statistics.median(diffs)),
        baseline=baseline,  # type: ignore[arg-type]
    )


_ASS_TYPESET_RE = re.compile(r"\{\\[^}]*(?:p[1-9]|pos\(|move\(|clip\(|iclip\(|org\()[^}]*\}", re.IGNORECASE)
_ASS_VECTOR_DRAWING_RE = re.compile(r"^\s*m\s+-?\d+(?:\.\d+)?\s+-?\d+(?:\.\d+)?\s+[lbsc]\s+", re.IGNORECASE)
_SRT_HTML_TAG_RE = re.compile(r"<[^>]+>|\{[^}]*\}")


def sanitize_bloated_srt(content: str) -> str:
    """Lọc bỏ hàng chục nghìn dòng typeset/karaoke/vector drawing trùng lặp từ phụ đề ASS anime.

    Giảm file SRT 48 MB (288k dòng) xuống còn vài trăm KB thoại sạch trong < 1s,
    tránh pysubs2 và ffsubsync ngốn hàng GB RAM hoặc khóa event loop.
    """
    if "-->" not in content:
        return content

    blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
    seen_exact: set[tuple[str, str]] = set()
    recent_texts: dict[str, int] = {}
    kept_blocks: list[str] = []
    idx = 0

    for block in blocks:
        # Bỏ nhanh block quá khổng lồ (> 1500 ký tự) - chắc chắn là ASS vector drawing
        if len(block) > 1500:
            continue
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        ts_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), -1)
        if ts_idx < 0 or ts_idx + 1 >= len(lines):
            continue
        ts_line = lines[ts_idx]
        body_raw = "\n".join(lines[ts_idx + 1 :])
        if _ASS_TYPESET_RE.search(body_raw):
            continue
        plain = _SPACE_RE.sub(" ", _SRT_HTML_TAG_RE.sub("", body_raw)).strip()
        if not plain or len(plain) > 600 or _ASS_VECTOR_DRAWING_RE.match(plain):
            continue

        # Khử trùng lặp y hệt (timestamp, text) như 50,000 dòng {\an7}ko cùng mốc
        key = (ts_line, plain.lower())
        if key in seen_exact:
            continue
        seen_exact.add(key)

        # Khử karaoke / hiệu ứng chạy chữ lặp cùng 1 text ngắn quá 4 lần liên tiếp
        low = plain.lower()
        if len(low) <= 24:
            cnt = recent_texts.get(low, 0) + 1
            recent_texts[low] = cnt
            if cnt > 4:
                continue
        if len(recent_texts) > 200:
            recent_texts.clear()

        idx += 1
        kept_blocks.append(f"{idx}\n{ts_line}\n{plain}")

    return "\n\n".join(kept_blocks) + ("\n" if kept_blocks else "")


def parse_subtitles(content: str) -> list[SubtitleCue]:
    """Parse SRT or VTT subtitle text into normalized SubtitleCue items."""
    if len(content) > 250_000 and "-->" in content:
        content = sanitize_bloated_srt(content)
    subs = pysubs2.SSAFile.from_string(content)
    cues: list[SubtitleCue] = []
    for event in subs:
        if event.is_comment:
            continue
        cleaned = clean_subtitle_text(event.text)
        if not cleaned:
            continue
        start_ms = max(0, int(event.start))
        end_ms = max(start_ms + 200, int(event.end))
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                text=cleaned,
            )
        )
    cues.sort(key=lambda c: (c.start_ms, c.end_ms))
    for i, cue in enumerate(cues, start=1):
        cue.index = i
    return cues


_VI_CONNECTOR_WORDS: frozenset[str] = frozenset(
    {
        "và",
        "của",
        "với",
        "cho",
        "là",
        "rằng",
        "thì",
        "mà",
        "để",
        "ở",
        "từ",
        "đến",
        "về",
        "bằng",
        "như",
        "vào",
        "trong",
        "trên",
        "dưới",
        "cùng",
        "nhưng",
        "hay",
        "hoặc",
        "vì",
        "nên",
    }
)


def merge_short_cues(
    cues: Iterable[SubtitleCue],
    max_gap_ms: int = 450,
    max_merged_ms: int = 7500,
) -> list[SubtitleCue]:
    """Merge consecutive cues that belong to the same unfinished sentence, respecting dialogue boundaries."""
    cue_list = list(cues)
    if not cue_list:
        return []

    merged: list[SubtitleCue] = [cue_list[0].model_copy()]
    for nxt in cue_list[1:]:
        prev = merged[-1]
        gap = nxt.start_ms - prev.end_ms
        total_span = nxt.end_ms - prev.start_ms
        ends_sentence = bool(_SENTENCE_END_RE.search(prev.text))
        prev_tail = prev.text.rstrip()
        nxt_head = nxt.text.lstrip()
        prev_last_word = prev_tail.split()[-1].lower() if prev_tail else ""
        # Phụ đề phim (đặc biệt sub phim Trung/SubDL) thường bỏ dấu chấm cuối câu và viết hoa chữ đầu cue mới.
        # Nếu cue trước không kết thúc bằng dấu nối vế (, ; : -) hoặc từ nối tiếng Việt mà cue sau viết hoa -> câu mới, không gộp.
        starts_new_sentence = bool(
            nxt_head
            and nxt_head[0].isupper()
            and not prev_tail.endswith((",", ";", ":", "-", "–", "\u2014"))
            and prev_last_word not in _VI_CONNECTOR_WORDS
        )

        is_diff_speaker = bool(prev.speaker_id and nxt.speaker_id and prev.speaker_id != nxt.speaker_id)
        is_dialogue_speaker = bool(
            (prev.speaker_id and prev.speaker_id.startswith("speaker_"))
            or (nxt.speaker_id and nxt.speaker_id.startswith("speaker_"))
        )
        is_dialogue_dash = nxt.text.startswith(("-", "–", "\u2014")) or prev.text.startswith(("-", "–", "\u2014"))

        if (
            not ends_sentence
            and not starts_new_sentence
            and not is_diff_speaker
            and not is_dialogue_speaker
            and not is_dialogue_dash
            and 0 <= gap <= max_gap_ms
            and total_span <= max_merged_ms
        ):
            prev.end_ms = max(prev.end_ms, nxt.end_ms)
            prev.text = f"{prev.text} {nxt.text}".strip()
        else:
            merged.append(nxt.model_copy())

    for i, cue in enumerate(merged, start=1):
        cue.index = i
    return merged


# ===========================================================================
# Biểu thức chính quy hỗ trợ nhận diện thẻ người nói trong text
# ===========================================================================
_BRACKET_SPEAKER_RE = re.compile(r"^\[([A-ZÀ-Ỹa-zà-ỹ0-9\s._'-]{1,30})\](?::\s*|\s*)")
_COLON_SPEAKER_RE = re.compile(r"^([A-ZÀ-Ỹa-zà-ỹ0-9\s._'-]{1,25}):\s+")


def _extract_text_speaker(text: str) -> tuple[str, str]:
    """Trích xuất thẻ người nói ở đầu câu text nếu có.

    Trả về tuple (tên_người_nói, nội_dung_thoại_đã_bỏ_thẻ).
    Ví dụ:
      '[JOHN]: Đi thôi!' -> ('JOHN', 'Đi thôi!')
      'MARY: Chờ đã.'   -> ('MARY', 'Chờ đã.')
      'Đi thôi!'        -> ('', 'Đi thôi!')
    """
    t = text.strip()
    m_bracket = _BRACKET_SPEAKER_RE.match(t)
    if m_bracket:
        tag = m_bracket.group(1).strip()
        clean = t[m_bracket.end() :].strip()
        return tag, clean
    m_colon = _COLON_SPEAKER_RE.match(t)
    if m_colon:
        tag = m_colon.group(1).strip()
        clean = t[m_colon.end() :].strip()
        return tag, clean
    return "", t


def merge_rapid_dialogue_cues(
    cues: Iterable[SubtitleCue],
    max_gap_ms: int = 300,
    max_span_ms: int = 7000,
    max_words: int = 24,
    sentence_end_max_gap_ms: int = 220,
) -> list[SubtitleCue]:
    """Gom các câu thoại ngắn liên tiếp của cùng một nhân vật/giọng đọc trong khoảng thời gian rất gần (gap <= max_gap_ms).

    Khác với merge_short_cues (vốn chặn khi câu có dấu kết thúc ngữ pháp), hàm này cho phép
    gom cả các câu đã có dấu chấm, hỏi, chấm than (. ! ? ...), nhằm triệt tiêu hiện tượng đói
    ngữ cảnh (Context Starvation) và rè mép câu (>4kHz edge rasp) ở mô hình TTS trên Colab GPU.

    Quy tắc an toàn:
    1. Chỉ gom khi cùng người nói (cùng speaker_id, cùng character, cùng voice_preset_id/gender nếu có).
    2. Không gom khi có sự thay đổi người nói hoặc xuất hiện dấu hiệu đối thoại (leading dialogue dash
       '-', tag người nói [NAME]: khác nhau, hoặc speaker_turn).
    3. Khoảng cách thời gian: 0 <= gap <= max_gap_ms.
    4. Tổng thời lượng sau khi gom không vượt quá max_span_ms (mặc định 7000ms).
    5. Bảo toàn mốc start_ms của câu đầu tiên và end_ms của câu cuối cùng trong cụm gom.
    6. Chuẩn hóa khoảng trắng và xử lý nối text tự nhiên (loại bỏ thẻ tên người nói lặp lại ở câu sau).
    """
    cue_list = list(cues)
    if not cue_list:
        return []

    merged: list[SubtitleCue] = [cue_list[0].model_copy()]
    for nxt in cue_list[1:]:
        prev = merged[-1]
        gap = nxt.start_ms - prev.end_ms
        total_span = nxt.end_ms - prev.start_ms

        prev_tag, _prev_clean = _extract_text_speaker(prev.text)
        nxt_tag, nxt_clean = _extract_text_speaker(nxt.text)

        # 1. Kiểm tra xung đột thẻ người nói trong text ([NAME]: hoặc NAME:)
        has_tag_conflict = False
        if prev_tag and nxt_tag:
            if prev_tag.strip().lower() != nxt_tag.strip().lower():
                has_tag_conflict = True
        elif nxt_tag and not prev_tag:
            has_tag_conflict = True

        # 2. Kiểm tra thuộc tính người nói, nhân vật và giọng đọc
        is_diff_speaker = bool(
            prev.speaker_id and nxt.speaker_id and prev.speaker_id != nxt.speaker_id
        )
        is_diff_character = bool(
            prev.character
            and nxt.character
            and prev.character.strip().lower() != nxt.character.strip().lower()
        )
        is_diff_gender = bool(
            prev.gender
            and nxt.gender
            and prev.gender.strip().lower() != nxt.gender.strip().lower()
        )
        is_diff_voice = bool(
            prev.voice_preset_id
            and nxt.voice_preset_id
            and prev.voice_preset_id != nxt.voice_preset_id
        )

        # 3. Kiểm tra dấu hiệu đổi lượt đối thoại
        is_dialogue_turn = bool(
            nxt.speaker_id == "speaker_turn"
            or (
                prev.speaker_id
                and prev.speaker_id.startswith("speaker_")
                and nxt.speaker_id
                and nxt.speaker_id.startswith("speaker_")
                and prev.speaker_id != nxt.speaker_id
            )
        )
        is_dialogue_dash = (
            prev.text.lstrip().startswith(("-", "–", "\u2014"))
            or nxt.text.lstrip().startswith(("-", "–", "\u2014"))
        )

        prev_stripped = prev.text.strip()
        prev_has_sentence_end = bool(prev_stripped) and prev_stripped[-1] in ".!?…"
        eff_max_gap = min(max_gap_ms, sentence_end_max_gap_ms) if prev_has_sentence_end else max_gap_ms
        combined_words = len(prev_stripped.split()) + len(nxt.text.strip().split())

        can_merge = (
            not has_tag_conflict
            and not is_diff_speaker
            and not is_diff_character
            and not is_diff_gender
            and not is_diff_voice
            and not is_dialogue_turn
            and not is_dialogue_dash
            and 0 <= gap <= eff_max_gap
            and total_span <= max_span_ms
            and combined_words <= max_words
        )

        if can_merge:
            prev.end_ms = max(prev.end_ms, nxt.end_ms)
            # Nếu câu sau có cùng thẻ người nói với câu trước, bỏ thẻ lặp lại ở câu sau
            append_text = (
                nxt_clean
                if (prev_tag and nxt_tag and prev_tag.strip().lower() == nxt_tag.strip().lower())
                else nxt.text.strip()
            )
            # Giữ nhịp dừng tự nhiên:
            # - Nếu câu trước chưa có dấu câu và câu sau viết hoa (không đứng sau từ nối) -> chèn ". "
            # - Nếu câu trước chưa có dấu câu và gap >= 150ms -> chèn ", "
            prev_last_word = prev_stripped.split()[-1].strip(".,!?;:\"'()[]").lower() if prev_stripped else ""
            if (
                bool(prev_stripped)
                and prev_stripped[-1] not in ".!?,;:…"
                and bool(append_text)
                and append_text[0].isupper()
                and prev_last_word not in _VI_CONNECTOR_WORDS
            ):
                joiner = ". "
            elif gap >= 150 and bool(prev_stripped) and prev_stripped[-1] not in ".!?,;:…":
                joiner = ", "
            else:
                joiner = " "
            prev.text = _SPACE_RE.sub(" ", f"{prev_stripped}{joiner}{append_text}").strip()

            # Kế thừa metadata nếu câu trước khuyết mà câu sau có
            if not prev.speaker_id and nxt.speaker_id:
                prev.speaker_id = nxt.speaker_id
            if not prev.character and nxt.character:
                prev.character = nxt.character
            if not prev.gender and nxt.gender:
                prev.gender = nxt.gender
            if not prev.style and nxt.style:
                prev.style = nxt.style
            if not prev.voice_preset_id and nxt.voice_preset_id:
                prev.voice_preset_id = nxt.voice_preset_id
            if not prev.voice_actor and nxt.voice_actor:
                prev.voice_actor = nxt.voice_actor
            if nxt.slot_max_ms is not None:
                prev.slot_max_ms = nxt.slot_max_ms
            prev.pause_after_ms = nxt.pause_after_ms

            # Kế thừa cảm xúc điện ảnh (ưu tiên cường độ cao hơn)
            if getattr(nxt, "emotion_intensity", 0.5) > getattr(prev, "emotion_intensity", 0.5):
                prev.emotion = getattr(nxt, "emotion", prev.emotion)
                prev.emotion_intensity = getattr(nxt, "emotion_intensity", prev.emotion_intensity)
                prev.delivery = getattr(nxt, "delivery", prev.delivery)
                prev.attitude = getattr(nxt, "attitude", prev.attitude)
                prev.tension = getattr(nxt, "tension", prev.tension)

            # Xử lý speak_text nếu có
            if prev.speak_text or nxt.speak_text:
                p_spk = prev.speak_text.strip() or prev_stripped
                n_spk = nxt.speak_text.strip() or append_text
                if prev_tag and nxt_tag and prev_tag.strip().lower() == nxt_tag.strip().lower():
                    _, n_spk_clean = _extract_text_speaker(n_spk)
                    n_spk = n_spk_clean
                spk_joiner = ", " if (gap >= 150 and p_spk and p_spk[-1] not in ".!?,;:…") else " "
                prev.speak_text = _SPACE_RE.sub(" ", f"{p_spk}{spk_joiner}{n_spk}").strip()
        else:
            merged.append(nxt.model_copy())

    for i, cue in enumerate(merged, start=1):
        cue.index = i
    return merged



def split_dialogue_turns(
    cues: Iterable[SubtitleCue],
    gap_ms: int = 70,
) -> list[SubtitleCue]:
    """Split cues containing multiple dialogue turns into proportional separate cues."""
    out: list[SubtitleCue] = []
    for cue in cues:
        text = cue.text.strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        has_leading_dash = text.startswith(("-", "–", "—"))
        parts: list[str] = []

        if len(lines) >= 2 and any(line.startswith(("-", "–", "—")) for line in lines):
            parts = [clean_dialogue_turn_text(line) for line in lines if clean_dialogue_turn_text(line)]
        else:
            full_line = " ".join(lines)
            if has_leading_dash:
                clean_first = clean_dialogue_turn_text(full_line)
                sub_parts = re.split(r"(?<=[.!?…\-\w])\s+[-–—]\s*", clean_first)
                if len(sub_parts) >= 2:
                    parts = [clean_dialogue_turn_text(p) for p in sub_parts if clean_dialogue_turn_text(p)]
            else:
                sub_parts = re.split(r"(?<=[.!?…])\s+[-–—]\s*", full_line)
                if len(sub_parts) >= 2:
                    parts = [clean_dialogue_turn_text(p) for p in sub_parts if clean_dialogue_turn_text(p)]

        if len(parts) >= 2:
            total_span = max(len(parts) * 260, cue.end_ms - cue.start_ms)
            eff_gap = min(gap_ms, max(0, int(total_span * 0.10)))
            usable = max(len(parts) * 200, total_span - eff_gap * (len(parts) - 1))
            total_chars = max(1, sum(len(p) for p in parts))
            cursor = cue.start_ms
            for idx, part in enumerate(parts):
                if idx == len(parts) - 1:
                    end_ms = max(cursor + 200, cue.end_ms)
                else:
                    alloc = max(200, round(usable * (len(part) / total_chars)))
                    end_ms = min(cue.end_ms - 200 * (len(parts) - idx - 1), cursor + alloc)
                    end_ms = max(cursor + 200, end_ms)
                out.append(
                    SubtitleCue(
                        index=len(out) + 1,
                        start_ms=cursor,
                        end_ms=end_ms,
                        text=normalize_tts_text(part),
                        speaker_id=cue.speaker_id or f"speaker_{idx+1}",
                    )
                )
                cursor = end_ms + eff_gap
        else:
            copy = cue.model_copy()
            copy.index = len(out) + 1
            if has_leading_dash:
                copy.text = normalize_tts_text(clean_dialogue_turn_text(copy.text))
                if not copy.speaker_id:
                    copy.speaker_id = "speaker_turn"
            out.append(copy)
    return out


def compute_cue_slots(
    cues: list[SubtitleCue],
    safety_gap_ms: int = 80,
    speaker_change_gap_ms: int = 120,
) -> list[SubtitleCue]:
    """Compute hard slot limits so TTS audio never bleeds into the next cue."""
    out: list[SubtitleCue] = []
    for i, cue in enumerate(cues):
        copy = cue.model_copy()
        if i + 1 < len(cues):
            nxt = cues[i + 1]
            cur_spk = (copy.character or copy.voice_preset_id or copy.speaker_id or "").strip().lower()
            nxt_spk = (nxt.character or nxt.voice_preset_id or nxt.speaker_id or "").strip().lower()
            eff_gap = speaker_change_gap_ms if (cur_spk and nxt_spk and cur_spk != nxt_spk) else safety_gap_ms
            available = nxt.start_ms - copy.start_ms - eff_gap
            copy.slot_max_ms = max(250, available)
        else:
            copy.slot_max_ms = max(copy.duration_ms + 2000, 5000)
        out.append(copy)
    return out


def wrap_subtitle_text(text: str, max_chars_per_line: int = 40) -> str:
    """Intelligently wrap long subtitle text into balanced lines for TV display (Netflix cinema standard <= 42 CPL)."""
    text = text.strip()
    if not text or len(text) <= max_chars_per_line or "\n" in text:
        return text

    words = text.split()
    if len(words) <= 2:
        return text

    mid_target = len(text) // 2
    best_split_idx = -1
    best_penalty = float("inf")

    for i in range(len(words) - 1):
        line1 = " ".join(words[: i + 1])
        line2 = " ".join(words[i + 1 :])

        dist = abs(len(line1) - mid_target)
        penalty = dist * 1.0

        if len(line1) > max_chars_per_line:
            penalty += (len(line1) - max_chars_per_line) * 15.0
        if len(line2) > max_chars_per_line:
            penalty += (len(line2) - max_chars_per_line) * 15.0

        if words[i][-1] in (",", ";", ":", "!", "?", "…"):
            penalty -= 10.0

        if len(words) - (i + 1) == 1 and len(words[-1]) <= 4:
            penalty += 20.0

        if penalty < best_penalty:
            best_penalty = penalty
            best_split_idx = i

    if best_split_idx != -1:
        line1 = " ".join(words[: best_split_idx + 1])
        line2 = " ".join(words[best_split_idx + 1 :])
        return f"{line1}\n{line2}"
    return text


def serialize_srt(
    cues: list[SubtitleCue],
    wrap_lines: bool = True,
    max_chars_per_line: int = 40,
) -> str:
    """Serialize cues back to standard UTF-8 SRT text with smart line wrapping."""
    subs = pysubs2.SSAFile()
    for cue in cues:
        text = cue.text
        if wrap_lines:
            text = wrap_subtitle_text(text, max_chars_per_line=max_chars_per_line)
        subs.append(
            pysubs2.SSAEvent(
                start=cue.start_ms,
                end=cue.end_ms,
                text=text,
            )
        )
    return subs.to_string("srt")


async def translate_cues_with_gemini(
    cues: list[SubtitleCue],
    api_key: str,
    model: str = "gemini-2.5-flash",
    batch_size: int = 40,
    target_lang: str = "vi",
) -> list[SubtitleCue]:
    """Translate subtitle cues to natural spoken target language constrained by slot duration."""
    if not api_key.strip():
        raise ValueError("Thiếu GEMINI_API_KEY để dịch phụ đề tự động.")

    from thuyet_minh.languages import get_language, normalize_lang_code

    norm_lang = normalize_lang_code(target_lang)
    spec = get_language(norm_lang)
    is_cjk = norm_lang in {"zh", "ja", "ko"}
    chars_per_sec = 5 if is_cjk else 15

    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    )
    translated: list[SubtitleCue] = []

    async with httpx.AsyncClient(timeout=90.0) as client:
        for offset in range(0, len(cues), batch_size):
            batch = cues[offset : offset + batch_size]
            payload_items = [
                {
                    "id": c.index,
                    "max_chars": max(6 if is_cjk else 12, int(((c.slot_max_ms or c.duration_ms) / 1000.0) * chars_per_sec)),
                    "text": c.text,
                }
                for c in batch
            ]
            if norm_lang == "vi":
                prompt = (
                    "Bạn là biên tập viên thuyết minh phim tiếng Việt.\n"
                    "Hãy dịch danh sách câu phụ đề JSON sau sang tiếng Việt tự nhiên, khẩu ngữ dễ nghe.\n"
                    "BẮT BUỘC: Mỗi câu dịch phải ngắn gọn, cố gắng KHÔNG vượt quá `max_chars` ký tự "
                    "để đọc kịp thời lượng thoại.\n"
                    "Trả về ĐÚNG JSON array dạng `[{\"id\": <int>, \"vi\": <str>}]`, không thêm giải thích.\n\n"
                    + json.dumps(payload_items, ensure_ascii=False)
                )
            else:
                prompt = (
                    f"You are a professional movie dubbing translator for {spec.english_name}.\n"
                    f"Translate the following JSON subtitle cues into natural, conversational spoken {spec.english_name} suitable for voice-over dubbing.\n"
                    "STRICT RULES:\n"
                    "- Keep proper nouns, character names, and callsigns unchanged.\n"
                    "- Keep each line concise and try NOT to exceed `max_chars` characters so it fits the speaking slot.\n"
                    "- Do NOT add leading dashes or speaker labels.\n"
                    "Return ONLY a valid JSON array `[{\"id\": <int>, \"text\": <str>}]` with no explanation.\n\n"
                    + json.dumps(payload_items, ensure_ascii=False)
                )
            resp = await client.post(
                endpoint,
                params={"key": api_key.strip()},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json"},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw_text)
            by_id = {
                int(item["id"]): str(item.get("vi") if norm_lang == "vi" else (item.get("text") or item.get("vi") or "")).strip()
                for item in parsed
                if "id" in item
            }

            for cue in batch:
                copy = cue.model_copy()
                val = by_id.get(cue.index)
                copy.text = val if val else cue.text
                translated.append(copy)

    return translated


async def translate_cues_with_custom_llm(
    cues: list[SubtitleCue],
    api_base_url: str,
    api_key: str,
    model: str = "gemini-3.8-flash-high",
    batch_size: int = 30,
    target_lang: str = "vi",
) -> list[SubtitleCue]:
    """Translate subtitle cues with context and duration constraints using an OpenAI-compatible endpoint."""
    if not api_key.strip() or not api_base_url.strip():
        raise ValueError("Thiếu LLM_API_KEY hoặc LLM_API_BASE_URL để dịch kịch bản tự động.")

    from thuyet_minh.languages import get_language, normalize_lang_code

    norm_lang = normalize_lang_code(target_lang)
    spec = get_language(norm_lang)

    url = api_base_url.strip()
    if not url.endswith("/chat/completions"):
        url = url.rstrip("/") + "/chat/completions"

    translated: list[SubtitleCue] = []
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        for offset in range(0, len(cues), batch_size):
            batch = cues[offset : offset + batch_size]
            payload_items = [
                {
                    "id": c.index,
                    "speaker": c.speaker_id or "UNKNOWN",
                    "duration_sec": round(((c.slot_max_ms or c.duration_ms) / 1000.0), 2),
                    "max_syllables": max(3, int(((c.slot_max_ms or c.duration_ms) / 1000.0) * 4.0)),
                    "text": c.text,
                }
                for c in batch
            ]
            if norm_lang == "vi":
                system_prompt = (
                    "Bạn là Đạo diễn lồng tiếng và Biên dịch viên phụ đề điện ảnh Hollywood chuyên nghiệp.\n"
                    "Nhiệm vụ: Dịch danh sách các câu thoại tiếng Anh sau sang tiếng Việt chuẩn điện ảnh, tự nhiên, đúng sắc thái nhân vật.\n"
                    "QUY TẮC BẮT BUỘC:\n"
                    "1. BẢO TỒN TÊN RIÊNG VÀ THUẬT NGỮ (TUYỆT ĐỐI KHÔNG DỊCH):\n"
                    "   - Tên người, nhân vật, biệt danh (Callsigns), tên tàu/phi thuyền/xe, địa danh: GIỮ NGUYÊN 100% TIẾNG ANH GỐC.\n"
                    "     (Ví dụ: 'Zima Blue', 'Claire', 'Cutter', 'Lucky 13', 'Dropship'... KHÔNG dịch thành 'Màu xanh Zima', 'Kẻ cắt'...). \n"
                    "   - Thuật ngữ quân sự, khẩu lệnh bộ đàm: Dùng từ ngữ lính chiến súc tích ('Roger' -> 'Rõ', 'Copy' -> 'Nghe rõ', 'Mayday' -> 'Cấp cứu').\n"
                    "2. VĂN PHONG ĐIỆN ẢNH VÀ XƯNG HÔ LINH HOẠT:\n"
                    "   - Không dịch máy hay dịch từng từ (word-by-word). Dùng khẩu ngữ tự nhiên, đanh thép theo cảm xúc cảnh phim.\n"
                    "   - Xưng hô linh hoạt theo ngữ cảnh và quan hệ nhân vật (tôi - cậu, sếp - em, mày - tao), tránh dùng 'bạn - tôi' cứng nhắc.\n"
                    "3. KHỐNG CHẾ THỜI LƯỢNG ÂM TIẾT:\n"
                    "   - Mỗi câu dịch KHÔNG ĐƯỢC vượt quá `max_syllables` (số âm tiết tối đa) để diễn viên lồng tiếng đọc vừa khít `duration_sec`.\n"
                    "4. PHÂN VAI NHÂN VẬT & GIỚI TÍNH:\n"
                    "   - Dựa vào nội dung thoại và cách xưng hô, suy luận tên nhân vật đang nói (`character`), giới tính (`gender`: 'male' hoặc 'female'), và phong cách (`style`).\n"
                    "   - ĐỐI THOẠI QUA LẠI: Khi các câu thoại liên tiếp có `speaker` khác nhau (ví dụ speaker_1 và speaker_2) hoặc là đối thoại hỏi-đáp: BẮT BUỘC gán cho các nhân vật khác nhau (ví dụ nếu phim có 1 nam 1 nữ như Rob và Gail, phải luân phiên gán chuẩn xác nam và nữ, xưng hô tương ứng). Tuyệt đối không để 1 nhân vật tự nói chuyện một mình cả 2 vế.\n"
                    "5. TUYỆT ĐỐI KHÔNG DÙNG DẤU GẠCH ĐẦU DÒNG:\n"
                    "   - Không thêm dấu gạch ngang (-, –) vào đầu câu dịch `vi`. Đây là lời thoại trực tiếp cho diễn viên đọc.\n"
                    "6. ĐỊNH DẠNG ĐẦU RA:\n"
                    "   - Trả về DUY NHẤT một mảng JSON: [{\"id\": <int>, \"vi\": \"<câu dịch>\", \"character\": \"<tên nhân vật>\", \"gender\": \"male\"|\"female\", \"style\": \"<sắc thái>\"}], không giải thích thêm."
                )
            else:
                system_prompt = (
                    f"You are a professional Hollywood dubbing director and script translator for {spec.english_name}.\n"
                    f"Task: Translate the following subtitle lines into natural, cinematic spoken {spec.english_name} matching each character's emotion and pacing.\n"
                    "STRICT RULES:\n"
                    "1. PRESERVE PROPER NOUNS: Keep character names, callsigns, ship names, and proper nouns intact.\n"
                    "2. NATURAL DUBBING STYLE: Use idiomatic spoken dialogue suitable for voice acting, not literal word-by-word translation.\n"
                    "3. DURATION FIT: Keep each translated line concise so it can be spoken comfortably within `duration_sec`.\n"
                    "4. CHARACTER & GENDER: Infer speaking `character`, `gender` ('male' or 'female'), and `style` from dialogue context.\n"
                    "5. NO LEADING DASHES: Never prepend '-', '–', or speaker prefixes to the translated line.\n"
                    "6. OUTPUT FORMAT: Return ONLY a JSON array: "
                    "[{\"id\": <int>, \"text\": \"<translated line>\", \"character\": \"<name>\", \"gender\": \"male\"|\"female\", \"style\": \"<emotion/style>\"}], with no extra explanation."
                )
            resp = await client.post(
                url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": json.dumps(payload_items, ensure_ascii=False)},
                    ],
                    "temperature": 0.2,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            raw_text = data["choices"][0]["message"]["content"].strip()
            if raw_text.startswith("```"):
                raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
                raw_text = re.sub(r"\s*```$", "", raw_text)

            parsed = json.loads(raw_text)
            by_id = {int(item["id"]): item for item in parsed if "id" in item}

            for cue in batch:
                copy = cue.model_copy()
                entry = by_id.get(cue.index)
                if entry:
                    raw_translated = str(
                        (entry.get("vi") if norm_lang == "vi" else (entry.get("text") or entry.get("vi")))
                        or copy.text
                    ).strip()
                    copy.text = clean_dialogue_turn_text(raw_translated)
                    copy.character = str(entry.get("character") or "").strip()
                    copy.gender = str(entry.get("gender") or "").strip().lower()
                    copy.style = str(entry.get("style") or "").strip()
                    if copy.character and copy.character != "UNKNOWN":
                        copy.speaker_id = copy.character
                translated.append(copy)

    return translated


async def translate_cues_auto(
    cues: list[SubtitleCue],
    config: Any,
    batch_size: int = 30,
    target_lang: str = "vi",
) -> list[SubtitleCue]:
    """Dispatch to Custom LLM if configured, otherwise fallback to official Gemini API."""
    if getattr(config, "llm_api_base_url", "") and getattr(config, "llm_api_key", ""):
        return await translate_cues_with_custom_llm(
            cues,
            api_base_url=config.llm_api_base_url,
            api_key=config.llm_api_key,
            model=getattr(config, "llm_model", "gemini-3.8-flash-high") or "gemini-3.8-flash-high",
            batch_size=batch_size,
            target_lang=target_lang,
        )
    return await translate_cues_with_gemini(
        cues,
        api_key=config.gemini_api_key,
        model=config.gemini_model,
        batch_size=batch_size,
        target_lang=target_lang,
    )


_VOICE_PRESETS_PROMPT_CATALOG = """
BẢNG 25 VOICE PRESETS CÓ SẴN CHO F5-TTS (Hãy chọn `voice_preset_id` chính xác từ danh sách này):
- Nữ:
  + preset_vi_female: Nữ trưởng thành 1 (Rõ ràng, dẫn truyện, chính kịch)
  + preset_vi_female_low: Nữ trưởng thành 2 (Trầm ấm, sâu lắng)
  + preset_vi_female_high: Nữ trưởng thành 3 (Thanh sáng, trẻ trung)
  + preset_vi_female_vhigh: Nữ trưởng thành 4 (Cao trong, sắc bén)
  + preset_vi_female_teen: Nữ thiếu nữ (Hồn nhiên, hoạt bát)
  + preset_vi_female_teen_mod: Nữ trẻ (Dễ thương, ngọt ngào)
  + preset_vi_female_middle: Nữ trung niên 1 (Đằm thắm, nhân hậu)
  + preset_vi_female_middle_mod: Nữ trung niên 2 (Chững chạc, nghiêm trang)
  + preset_vi_female_elder: Bà lão 1 (Hiền hậu, trầm nhẹ)
  + preset_vi_female_elder_vlow: Bà lão 2 (Trầm khàn, già nua)
  + preset_vi_female_whisper: Nữ thì thầm (Huyền bí, hồi hộp, kịch tính)
- Trẻ em:
  + preset_vi_child: Bé / Thiếu nhi (Giọng sáng chung)
  + preset_vi_child_girl: Bé gái (Lanh lợi, hồn nhiên)
  + preset_vi_child_boy: Bé trai (Tinh nghịch, hiếu động)
- Nam:
  + preset_vi_male: Nam trưởng thành 1 (Chuẩn rõ, chính diện, dẫn truyện)
  + preset_vi_male_low: Nam trưởng thành 2 (Trầm ấm, điềm tĩnh)
  + preset_vi_male_vlow: Nam trưởng thành 3 (Rất trầm, hào hùng, thủ lĩnh)
  + preset_vi_male_high: Nam thanh niên (Hoạt bát, thanh thoát)
  + preset_vi_male_teen: Nam thiếu niên 1 (Năng động)
  + preset_vi_male_teen_high: Nam thiếu niên 2 (Trẻ trung, non nớt)
  + preset_vi_male_middle: Nam trung niên 1 (Chững chạc, từng trải)
  + preset_vi_male_middle_mod: Nam trung niên 2 (Đĩnh đạc, đanh thép)
  + preset_vi_male_middle_vlow: Nam quyền lực / Phản diện (U ám, đe dọa, dữ tợn)
  + preset_vi_male_elder: Ông lão 1 (Trầm sâu, thông thái)
  + preset_vi_male_whisper: Nam thì thầm (Bí ẩn, căng thẳng)
"""

_VIENEU_VOICES_PROMPT_CATALOG = """
BẢNG GIỌNG VIENEU-TTS CHUẨN ĐIỆN ẢNH (BẮT BUỘC CHỌN `voice_preset_id` TỪ DANH SÁCH NÀY):
(QUY TẮC BẮT BUỘC: 100% chỉ sử dụng giọng miền Bắc và miền Nam chuẩn phát thanh/điện ảnh, TUYỆT ĐỐI KHÔNG dùng giọng miền Trung).
Định dạng Semantic Profile: [voice_preset_id] | Giới tính & Vùng miền | Nhóm tuổi | Âm vực | Khí chất | Loại vai phù hợp | Đại từ xưng hô

1. KHỐI NAM (BẢN ĐỊA & DYNAMIC):
   - [Anh Khôi] | Nam miền Bắc | Trung niên 35-45 | Trầm uy lực | Quyền lực, chỉ huy | Tướng lĩnh, cơ trưởng, người kể chuyện hào hùng | Tôi, Ta, Anh
   - [Hải Đăng] | Nam miền Bắc | Thanh niên 25-35 | Trầm ấm | Truyền cảm, đĩnh đạc | Nam chính, người dẫn truyện | Tôi, Anh, Mình
   - [Minh Quân] | Nam miền Bắc | Thanh niên 18-28 | Thanh cao | Hoạt bát, lanh lợi | Nam thiếu niên, thanh niên thông minh | Tôi, Em, Tớ
   - [Mạnh Dũng] | Nam miền Bắc | Trung niên 30-45 | Trung trầm | Chững chạc, từng trải | Cảnh sát, điều tra, trụ cột gia đình | Tôi, Bác, Chú
   - [Thái Sơn] | Nam miền Nam | Thanh niên 25-35 | Ấm áp | Hào sảng, đôn hậu | Nam chính miền Nam, trượng nghĩa | Tôi, Tui, Anh
   - [Đức Trí] | Nam miền Nam | Trung niên 35-50 | Trầm ấm | Điềm tĩnh, sâu sắc | Cố vấn, kể chuyện miền Nam, nhân vật trưởng thành | Tôi, Anh, Tui
   - [Adam bựa] | Nam miền Bắc | Thanh niên 22-32 | Tự nhiên linh hoạt | Hài hước, tếu táo, phóng khoáng | Cây hài, bạn thân vui tính, nhân vật cá tính | Tôi, Tao, Mày, Tớ
   - [Thiện Minh] | Nam miền Bắc | Trung niên 30-45 | Trầm truyền cảm | Điềm đạm, lôi cuốn | Người kể chuyện, dẫn truyện, nam chính chững chạc | Tôi, Anh, Ta
   - [Thiền Tâm Đức] | Nam miền Bắc | Trung niên 40-55 | Trầm sâu tĩnh tại | Từ tốn, sâu lắng, thông thái | Sư phụ, bậc tiền bối, người kể chuyện chiêm nghiệm | Ta, Tôi, Thầy
   - [Minh Đức] | Nam miền Bắc | Trưởng thành 28-40 | Rõ ràng chuẩn mực | Nghiêm túc, chính trực | Phát thanh viên, biên tập viên, cảnh sát, luật sư | Tôi, Anh
   - [Phạm Tuyên] | Nam miền Bắc | Trưởng thành 30-42 | Trung trầm tự nhiên | Gần gũi, chân thành | Nam chính đời thường, đồng nghiệp, người bạn đáng tin | Tôi, Anh, Mình
   - [Xuân Vĩnh] | Nam miền Bắc | Thanh niên 25-35 | Sáng ấm tự nhiên | Thân thiện, linh hoạt | Thanh niên hiện đại, nhân vật phụ nổi bật | Tôi, Mình, Anh
   - [Thanh Bình] | Nam miền Bắc | Trưởng thành 28-40 | Ấm áp êm ái | Điềm đạm, tri thức | Học giả, bác sĩ, người kể chuyện tình cảm | Tôi, Anh, Mình
   - [Minh Triết] | Nam miền Nam | Trưởng thành 28-40 | Rõ ràng đĩnh đạc | Chuyên nghiệp, sắc sảo | Phát thanh viên miền Nam, điều tra viên, chuyên gia | Tôi, Anh, Tui
   - [Adam] | Nam miền Nam | Thanh niên 22-35 | Tự nhiên phóng khoáng | Trẻ trung, năng động | Nam thanh niên miền Nam, nhân vật hiện đại | Tôi, Tui, Mình
   - [Quốc Tuấn] | Nam miền Bắc | Trung niên 32-45 | Trầm vững chãi | Mạnh mẽ, quyết đoán | Chỉ huy, cảnh sát, người cha, trụ cột gia đình | Tôi, Anh, Chú
   - [preset_vi_male] (vie_nam_minh) | Nam chuẩn | Trưởng thành 25-40 | Trung tính | Chuẩn đài, tự nhiên | Dẫn truyện, nhân vật nam chính diện | Tôi, Anh
   - [preset_vi_male_low] (vie_bac_si) | Nam trầm | Trưởng thành 30-45 | Trầm ấm | Trầm ổn, sâu lắng | Cố vấn, bác sĩ, trí thức | Tôi, Anh
   - [preset_vi_male_vlow] (vie_chien_binh) | Nam rất trầm | Trưởng thành 35-55 | Rất trầm | Hào hùng, uy nghiêm | Tướng quân, chiến binh, thủ lĩnh | Ta, Tôi, Tướng quân
   - [preset_vi_male_high] (vie_nam_tre) | Nam cao | Thanh niên 18-26 | Cao sáng | Năng động, thanh thoát | Học sinh, chàng trai trẻ | Em, Tớ, Tôi
   - [preset_vi_male_middle] (vie_trung_nien_nam) | Nam trung niên | Trung niên 40-55 | Trầm đĩnh đạc | Chững chạc, từng trải | Người cha, thanh tra, quản lý | Tôi, Chú, Bác
   - [preset_vi_male_middle_mod] (vie_canh_sat) | Nam quyết đoán | Trung niên 35-50 | Đanh thép | Sắc bén, dứt khoát | Cảnh sát hình sự, điều tra viên | Tôi, Anh
   - [preset_vi_male_middle_vlow] (vie_nam_phan_dien, vie_sat_thu) | Nam phản diện | Trung niên 35-55 | Trầm đục | Nham hiểm, u ám, đe dọa | Trùm tội phạm, sát thủ, mưu mô | Ta, Tao, Mày, Tôi
   - [preset_vi_male_whisper] (vie_phap_su) | Nam thì thầm | Trưởng thành 25-50 | Thì thầm | Ma mị, căng thẳng | Pháp sư, nội gián, nhân vật thần bí | Ta, Tôi

2. KHỐI NỮ (BẢN ĐỊA & DYNAMIC):
   - [Mai Anh] | Nữ miền Bắc | Thanh niên 20-30 | Trong trẻo | Ngọt ngào, dịu dàng | Nữ chính, cô gái nhân hậu | Em, Tôi, Con
   - [Trúc Ly] | Nữ miền Bắc | Thanh niên 22-32 | Sắc bén | Hoạt bát, kiêu kỳ | Nữ sắc sảo, hiện đại, phóng viên | Tôi, Em, Chị
   - [Thùy Dung] | Nữ miền Nam | Trung niên 35-50 | Đằm thắm | Hiền từ, từng trải | Người mẹ, phát thanh viên miền Nam, phụ nữ gia đình | Mẹ, Bác, Chị
   - [Mỹ Duyên] | Nữ miền Nam | Thanh niên 20-30 | Dịu êm | Mượt mà, sâu lắng | Nữ chính miền Nam | Em, Tui, Dạ
   - [Ngọc Huyền] | Nữ miền Bắc | Thanh niên 22-32 | Tươi tắn | Thanh lịch, tự nhiên | Nữ thứ, bạn thân, giọng tự nhiên miền Bắc | Em, Tôi, Chị
   - [Ngọc Linh] | Nữ miền Bắc | Thanh niên 22-32 | Dịu dàng truyền cảm | Sâu lắng, tinh tế | Người kể chuyện nữ, nữ chính nội tâm | Em, Tôi, Mình
   - [Đoan Trang] | Nữ miền Bắc | Trưởng thành 25-38 | Trong trẻo tự nhiên | Thanh lịch, đoan trang | Nữ chính hiện đại, cô giáo, đồng nghiệp nữ | Em, Tôi, Chị
   - [Thục Đoan] | Nữ miền Nam | Trưởng thành 25-38 | Ngọt ngào sâu lắng | Dịu hiền, ấm áp | Nữ kể chuyện miền Nam, nữ chính tình cảm | Em, Tui, Chị
   - [Quỳnh Anh] | Nữ miền Bắc | Thanh niên 20-30 | Mềm mại trong sáng | Nhẹ nhàng, giàu cảm xúc | Nữ đọc truyện, thiếu nữ, bạn gái | Em, Mình, Tớ
   - [Kim Thanh] | Nữ miền Nam | Trưởng thành 28-42 | Ấm áp truyền cảm | Đằm thắm, tự nhiên | Nữ kể chuyện miền Nam, phụ nữ trưởng thành | Chị, Em, Tui
   - [preset_vi_female] (vie_hoai_my) | Nữ chuẩn | Thanh niên 20-30 | Tự nhiên | Rõ ràng, truyền cảm | Nữ chính, người dẫn chuyện | Em, Tôi
   - [preset_vi_female_high] (vie_nu_tre) | Nữ cao | Thanh niên 18-26 | Cao trong | Vui tươi, hoạt bát | Bạn gái trẻ, thiếu nữ ngây thơ | Em, Mình, Tớ
   - [preset_vi_female_low] | Nữ trầm | Trưởng thành 28-45 | Trầm ấm | Điềm tĩnh, tự chủ | Nữ bác sĩ, nữ chính sâu sắc | Tôi, Em, Chị
   - [preset_vi_female_middle] (vie_trung_nien_nu) | Nữ trung niên | Trung niên 38-55 | Đằm sâu | Từ ái, thấu hiểu | Người mẹ nhân hậu, cô bác | Mẹ, Tôi, Cô, Bác
   - [preset_vi_female_middle_mod] (vie_nu_phan_dien) | Nữ sắc sảo | Trưởng thành 30-50 | Đanh thép | Quyền uy, kiêu hãnh | Nữ phản diện, hoàng hậu ác độc | Ta, Tôi, Chị
   - [preset_vi_female_whisper] | Nữ thì thầm | Trưởng thành 20-40 | Thì thầm | Hồi hộp, bí ẩn | Nữ điệp viên, nhân vật nguy nan | Em, Tôi

3. KHỐI TRẺ EM:
   - [preset_vi_child_boy] (vie_thieu_nhi_nam) | Nam thiếu nhi | Trẻ em 6-12 | Cao vút | Tinh nghịch, ngây thơ, lanh lợi | Bé trai, cậu bé dũng cảm | Con, Cháu, Em, Tớ
   - [preset_vi_child_girl] (vie_thieu_nhi_nu) | Nữ thiếu nhi | Trẻ em 5-11 | Trong veo | Đáng yêu, nũng nịu | Bé gái, tiểu công chúa | Con, Cháu, Em
   - [preset_vi_child] | Trẻ em chung | Trẻ em 5-13 | Trong sáng | Tự nhiên, hồn nhiên | Trẻ em các vai | Con, Cháu

4. KHỐI CAO TUỔI:
   - [preset_vi_male_elder] (vie_ong_gia) | Nam cao tuổi | Người già 65+ | Khàn đục | (ALIAS VAI PHỤ - KHÔNG dùng cho vai chính; vai chính dùng Thái Sơn / Thiền Tâm Đức) | Vai phụ ông lão | Ta, Ông, Bác
   - [preset_vi_female_elder] (vie_ba_lao) | Nữ cao tuổi | Người già 65+ | Chậm rãi | Phúc hậu hoặc nghiêm khắc | Bà lão, người bà, mẹ già | Bà, Ta, U
   - [preset_vi_female_elder_vlow] | Nữ rất già | Người già 70+ | Rất trầm khàn | Sâu lắng, yếu ớt | Bà cố, bà lão cô độc | Bà, Tôi

5. KHỐI NGHỆ SĨ KINH ĐIỂN & VAI ĐẶC BIỆT:
   - [preset_vi_chau_tinh_tri] (vie_chau_tinh_tri, vie_hai_huoc) | Nam kinh điển | Trung niên 30-45 | Biến hóa | Hóm hỉnh, tếu táo, lém lỉnh | Nhân vật hài hước, phong cách Châu Tinh Trì | Tui, Tôi, Sư huynh
   - [preset_vi_tvb_bich_ngoc] (vie_bich_ngoc_tvb, vie_quy_toc) | Nữ kiếm hiệp | Thanh niên 18-28 | Thanh thoát | Dịu dàng, thanh khiết | Nữ chính kiếm hiệp phong cách Bích Ngọc TVB | Thiếp, Muội, Em
   - [preset_vi_dang_khuyet] (vie_dang_khuyet) | Nam anime | Thiếu niên 14-22 | Hào sảng | (ALIAS VAI PHỤ - KHÔNG dùng cho vai chính; vai chính dùng Quốc Tuấn / Phạm Tuyên) | Vai phụ thiếu niên | Tớ, Tôi, Mình
   - [preset_vi_warrior] | Nam dũng tướng | Thanh niên 25-40 | Hùng hồn | Uy dũng, dũng mãnh | Chiến binh, dũng sĩ xông trận | Ta, Tướng quân
   - [preset_vi_sorcerer] | Nam/Nữ bí ẩn | Huyền bí | Trầm khàn vọng âm | Ma mị, huyền bí | Pháp sư, phù thủy, thuật sĩ | Ta, Kẻ hầu
   - [preset_vi_detective] | Nam điều tra | Trung niên 30-45 | Đanh thép | Sắc bén, quyết đoán | Thám tử, cảnh sát hình sự | Tôi, Anh
   - [preset_vi_doctor] | Nam/Nữ trí thức | Trung niên 30-50 | Điềm tĩnh | Ân cần, đáng tin | Bác sĩ, nhà khoa học, học giả | Tôi, Bác sĩ
   - [preset_vi_male_villain] | Nam phản diện | Trung niên 35-55 | Trầm đục | Nham hiểm, tàn nhẫn | Trùm phản diện, sát thủ nguy hiểm | Ta, Mày, Tao
   - [preset_vi_female_villain] | Nữ phản diện | Trẻ/Trung 25-45 | Sắc lạnh | Kiêu kỳ, thủ đoạn | Nữ vương độc ác, phản diện nữ | Ta, Mày, Tôi

6. KHỐI DIỄN VIÊN DYNAMIC ENSEMBLE (HỖ TRỢ ĐA CẢM XÚC):
   - [fenrir] | Nam chính ngầu | Thanh niên 25-35 | Trầm lạnh | Lạnh lùng, quyết đoán | Chiến binh cô độc, nam chính hành động | Tôi, Ta
   - [charon] | Nam trí giả | Lão niên 60+ | Trầm sâu | Bí hiểm, thông tuệ | Nhà thông thái, người dẫn đường | Ta, Lão
   - [autonoe] | Nữ kiêu hãnh | Thanh niên 22-30 | Sắc bén | Tự tin, mạnh mẽ | Nữ chiến binh, nữ cường nhân | Tôi, Chị
   - [callirrhoe] | Nữ đằm thắm | Thanh niên 20-28 | Mềm mại | Dịu dàng, giàu tình cảm | Bạn gái, người yêu, em gái | Em, Mình
   - [orus] | Nam trung niên | Trung niên 40-50 | Trầm ổn | Điềm đạm, ấm áp | Người cha, thủ lĩnh ôn hòa | Bố, Tôi
   - [kore] | Nữ thanh xuân | Thiếu nữ 16-24 | Trẻ trung | Tươi sáng, năng động | Nữ sinh, cô gái trẻ | Em, Tớ
   - [enceladus] | Nam dũng mãnh | Thanh niên 28-40 | Vang dội | Khí thế, mạnh bạo | Đấu sĩ, dũng tướng | Ta, Đại ca
   - [algieba] | Nam quý tộc | Thanh niên 25-35 | Lịch thiệp | Quý phái, từ tốn | Hoàng tử, quý tộc | Tôi, Ta
   - [aoede] | Nữ nghệ sĩ | Thanh niên 20-30 | Ngân vang | Bay bổng, truyền cảm | Nữ nghệ sĩ, ca sĩ | Em, Tôi
   - [leda] | Nữ quý phái | Trung niên 35-45 | Sang trọng | Quý phái, uy nghi | Hoàng hậu, nữ quý tộc | Ta, Phu nhân
   - [ly] | Nam hài hước | Thanh niên 20-30 | Biến hóa | Hóm hỉnh, tếu táo | Bạn thân, cây hài trong nhóm | Tớ, Tao, Tui
   - [umbriel] | Nam bóng đêm | Thanh niên 25-40 | Bí ẩn | Trầm thấp, ma mị | Kẻ theo dõi, nhân vật bí ẩn | Ta, Hắn
"""
# ID giọng trong danh mục Director v8, đúng thứ tự và chính tả
VIENEU_CATALOG_IDS = tuple(re.findall(r"^\s*- \[([^\]]+)\]", _VIENEU_VOICES_PROMPT_CATALOG, re.MULTILINE))
# Có trong danh mục nhưng worker v8 không có file giọng lẫn ánh xạ: đọc ra giọng mặc định
VIENEU_NO_AUDIO = frozenset({
    "preset_vi_warrior", "preset_vi_sorcerer", "preset_vi_detective",
    "preset_vi_doctor", "preset_vi_male_villain", "preset_vi_female_villain",
})

_ACTING_EMOTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "angry": (
        "anger", "angry", "tức giận", "giận", "phẫn nộ", "threatening", "disgust",
        "furious", "rage", "đe dọa", "quát", "gắt",
    ),
    "happy": (
        "joy", "happy", "vui", "hạnh phúc", "playful", "excited", "affection",
        "hào hứng", "phấn khích", "tếu", "cười",
    ),
    "sad": (
        "sadness", "sad", "buồn", "despair", "nghẹn ngào", "khóc", "fear",
        "tuyệt vọng", "đau khổ", "sợ", "u sầu",
    ),
}


def normalize_acting_emotion(emotion: str | None) -> str:
    """Quy cảm xúc tự do (Anh/Việt) của Director về 4 nhãn của Dynamic Bank: angry/happy/sad/normal."""
    em = str(emotion or "").strip().lower()
    if not em:
        return "normal"
    for label, keywords in _ACTING_EMOTION_KEYWORDS.items():
        if em == label or any(k in em for k in keywords):
            return label
    return "normal"


def _dynamic_ensemble_actors() -> list[Any]:
    from thuyet_minh.director.ensemble import CharacterEnsemble

    return CharacterEnsemble.default().actors


def _dynamic_ensemble_prompt_catalog() -> str:
    """Danh mục 12 diễn viên lồng tiếng của Dynamic Reference Bank (v8_dynamic)."""
    lines = [
        "BẢNG 12 DIỄN VIÊN LỒNG TIẾNG DYNAMIC (VieNeu-TTS 48kHz, 4 cảm xúc: normal/angry/happy/sad):",
        "BẮT BUỘC gán `voice_actor` và `voice_preset_id` là 1 trong các ID sau:",
    ]
    for a in _dynamic_ensemble_actors():
        gender_vi = "Nữ" if a.gender == "female" else "Nam"
        roles = ", ".join(a.best_roles[:4])
        lines.append(f"   - {a.voice_id}: {a.name} ({gender_vi}, {a.age_group}) - {a.timbre}. Hợp vai: {roles}")
    return "\n".join(lines)


def _resolve_dynamic_actor(actor_id: str, gender: str) -> str:
    """Ép ID diễn viên về danh sách ensemble hợp lệ (fallback theo giới tính)."""
    from thuyet_minh.director.dynamic_bank import DynamicReferenceBank

    valid = {a.voice_id.lower() for a in _dynamic_ensemble_actors()}
    aid = actor_id.strip().lower()
    if aid in valid:
        return aid
    return DynamicReferenceBank.DEFAULT_FEMALE_SPEAKER if gender == "female" else DynamicReferenceBank.DEFAULT_MALE_SPEAKER


# Giọng trẻ em của v9: tạo bằng Voice Design (bank 12 diễn viên không có giọng trẻ em)
OMNIVOICE_CHILD_VOICES: dict[str, str] = {"tre_em_trai": "male", "tre_em_gai": "female"}

# ID giọng v9 cũ (trước khi dùng bank 12 diễn viên) -> diễn viên tương đương
_OMNIVOICE_LEGACY_IDS: dict[str, str] = {
    "nam_bac_chinh": "algieba",
    "nam_bac_tre": "fenrir",
    "nam_nam_chinh": "orus",
    "nguoi_cao_tuoi_nam": "charon",
    "phan_dien_nam": "umbriel",
    "thuyet_minh_phim": "enceladus",
    "nu_bac_chinh": "kore",
    "nu_bac_tre": "autonoe",
    "nu_nam_chinh": "callirrhoe",
    "nguoi_cao_tuoi_nu": "leda",
}


_ACTING_EMOTIONS = {"neutral", "anger", "sadness", "fear", "joy", "surprise", "disgust", "affection", "despair"}
_ACTING_DELIVERIES = {
    "natural", "soft", "firm", "restrained", "deliberate", "lively",
    "explosive", "broken", "whisper", "shouting", "hesitant",
}
_ACTING_PACES = {"very_slow", "slow", "normal", "fast", "very_fast"}
_ACTING_NONVERBAL = {
    "[laughter]", "[sigh]", "[surprise-ah]", "[surprise-oh]",
    "[question-ah]", "[question-oh]", "[dissatisfaction-hnn]",
}
_ACTING_EMOTION_TO_V9 = {"angry": "anger", "happy": "joy", "sad": "sadness", "normal": "neutral"}


def _clamp_float(value: Any, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return default


def _apply_acting_plan(cue: SubtitleCue, entry: dict[str, Any]) -> None:
    """Đọc và kiểm định các trường Acting Plan (OmniVoice v9) từ kết quả của Director."""
    emotion = str(entry.get("emotion") or "").strip().lower()
    if emotion not in _ACTING_EMOTIONS:
        emotion = _ACTING_EMOTION_TO_V9[normalize_acting_emotion(emotion or str(entry.get("style") or ""))]
    cue.emotion = emotion
    cue.emotion_intensity = _clamp_float(entry.get("emotion_intensity"), 0.0, 1.0, 0.5)
    delivery = str(entry.get("delivery") or "").strip().lower()
    cue.delivery = delivery if delivery in _ACTING_DELIVERIES else "natural"
    # Director hay gắn giận nhẹ cho câu mỉa mai/cằn nhằn: đọc như thường. Thiếu intensity hoặc đang quát thì giữ giận.
    if (
        emotion in {"anger", "disgust"}
        and entry.get("emotion_intensity") is not None
        and cue.emotion_intensity < 0.6
        and cue.delivery not in {"shouting", "explosive"}
    ):
        cue.emotion = "neutral"
    pace = str(entry.get("pace") or "").strip().lower().replace(" ", "_")
    cue.pace = pace if pace in _ACTING_PACES else "normal"
    cue.pause_before_ms = int(_clamp_float(entry.get("pause_before_ms"), 0, 1500, 0))
    cue.pause_after_ms = int(_clamp_float(entry.get("pause_after_ms"), 0, 1500, 0))
    nonverbal = str(entry.get("nonverbal_cue") or "").strip().lower()
    cue.nonverbal_cue = nonverbal if nonverbal in _ACTING_NONVERBAL else None
    if entry.get("attitude"):
        cue.attitude = str(entry["attitude"]).strip().lower()


def _omnivoice_prompt_catalog() -> str:
    """Danh mục giọng OmniVoice v9: 12 diễn viên (clone từ bank thật) + 2 giọng trẻ em."""
    return (
        _dynamic_ensemble_prompt_catalog().replace(
            "BẢNG 12 DIỄN VIÊN LỒNG TIẾNG DYNAMIC (VieNeu-TTS 48kHz, 4 cảm xúc: normal/angry/happy/sad):",
            "BẢNG DIỄN VIÊN OMNIVOICE V9 (giọng Việt thật, mỗi diễn viên có 4 giọng mẫu: normal/angry/happy/sad):",
        ).replace(
            "BẮT BUỘC gán `voice_actor` và `voice_preset_id` là 1 trong các ID sau:",
            "`voice_preset_id` BẮT BUỘC là 1 trong các ID sau:",
        )
        + "\n   - tre_em_trai: Bé trai DƯỚI 10 TUỔI, CHỈ vai phụ ít lời (Nam, child)"
        + "\n   - tre_em_gai: Bé gái DƯỚI 10 TUỔI, CHỈ vai phụ ít lời (Nữ, child)"
    )


_SDH_SPEAKER_RULE = (
    "   - `sdh_speaker` (nếu có): tên người nói mà phụ đề khiếm thính ghi cho ĐÚNG câu này. Đó thường chính là người nói; "
    "các câu cùng `sdh_speaker` thường là cùng một nhân vật (giữ cùng `character` và giọng), trừ khi ngữ cảnh cho thấy rõ là người khác.\n"
)


# Giọng đọc là model tiếng Việt: chữ nước ngoài nguyên văn (Clarisse, Polyphemus) bị đọc méo, rít
_OMNIVOICE_NAME_RULE = (
    "   - TÊN RIÊNG VÀ TỪ NƯỚC NGOÀI trong `speak_text`: BẮT BUỘC phiên âm sang âm tiết tiếng Việt, cách nhau bằng dấu cách "
    "(Clarisse -> Cla rít, Polyphemus -> Pô li phê mút, Annabeth -> An na bét, Percy -> Pơ xi, Grover -> Grô vơ, "
    "YouTube -> Diu túp). Từ viết tắt đọc theo cách người Việt (FBI -> ép bi ai). Cùng một tên luôn phiên âm giống nhau. "
    "`display_text` vẫn giữ tên gốc.\n"
)


def _omnivoice_director_system_prompt(bible_block: str, catalog: str) -> str:
    """System prompt Đạo diễn Gemini cho OmniVoice v9.

    Chỉ yêu cầu các trường worker v9 thực sự dùng. OmniVoice.generate() KHÔNG có tham số
    cảm xúc/phong cách/âm sắc: cảm xúc chỉ đến từ (1) giọng mẫu được chọn, (2) dấu câu trong
    văn bản, (3) tag phi ngôn ngữ, (4) guidance_scale và speed.
    """
    return (
        "Bạn là Đạo diễn lồng tiếng phim (Gemini Voice Director) cho mô hình OmniVoice.\n"
        "Nhiệm vụ: từ phụ đề Việt (kèm phụ đề Anh và phụ đề khiếm thính SDH để tham khảo), phân vai và viết kịch bản đọc cho từng câu.\n\n"
        "CÁCH OMNIVOICE THỂ HIỆN CẢM XÚC (để chỉ đạo đúng):\n"
        "- Mô hình clone giọng từ 1 đoạn giọng mẫu. Cảm xúc chủ yếu đến từ giọng mẫu được chọn (`emotion`).\n"
        "- Ngữ điệu trong câu do DẤU CÂU và cách viết quyết định. Mô hình không nhận nhãn cảm xúc dạng chữ.\n\n"
        + bible_block
        + catalog
        + "\n\n"
        "QUY TẮC:\n"
        "1. `display_text`: phụ đề hiển thị trên TV. Tiếng Việt tự nhiên, đúng ngữ pháp. Giữ tên riêng tiếng Anh, số và đơn vị (15 km, 80%).\n\n"
        "2. `speak_text`: văn bản OmniVoice đọc.\n"
        "   - Giữ chữ hoa đầu câu.\n"
        + _OMNIVOICE_NAME_RULE
        + "   - Chuyển số, ký hiệu, đơn vị thành chữ (15 km -> mười lăm ki lô mét, 80% -> tám mươi phần trăm).\n"
        "   - Dùng dấu câu để diễn: '!' cho câu cảm thán, gấp gáp (không có nghĩa là giận); '?' cho câu hỏi; '...' cho ngập ngừng, bỏ lửng, nghẹn ngào; ',' cho nhịp ngắt hơi.\n"
        "   - Không chèn bất kỳ ngoặc vuông, nhãn hay ghi chú nào vào `speak_text`.\n"
        "   - Đọc vừa trong `duration_sec` (tối đa khoảng `max_syllables` âm tiết). Câu dài thì rút gọn ý, không đổi nghĩa.\n"
        "   - Câu có 2 người nói ('- Cẩn thận! - Tôi biết rồi.'): nối 2 lượt bằng ' ... ' và phân vai theo người nói lượt quan trọng hơn.\n\n"
        "3. Phân vai `character`, `gender`, `voice_preset_id`:\n"
        "   - Nhân vật có trong Hồ sơ: BẮT BUỘC dùng đúng tên gốc (kể cả khi phụ đề gọi bằng biệt danh), `gender` và `voice_preset_id` đã khóa.\n"
        "   - Nhân vật ngoài Hồ sơ: chọn 1 ID trong bảng diễn viên theo giới tính, tuổi, tính cách (dựa vào `sdh_context`, xưng hô). Giữ cố định ID đó cho nhân vật trong suốt phim.\n"
        "   - Bé dưới 10 tuổi vai phụ: 'tre_em_trai' hoặc 'tre_em_gai'. Nhân vật 10-17 tuổi hoặc trẻ em là "
        "VAI CHÍNH: KHÔNG dùng giọng trẻ em, dùng 'orus' (nam) hoặc 'autonoe'/'kore' (nữ).\n"
        "   - Các nhân vật đang nói chuyện với nhau trong cùng một cảnh phải có `voice_preset_id` khác nhau. "
        "Vai phụ ở các cảnh khác nhau được dùng chung giọng theo giới tính, tuổi, tính cách.\n"
        "   - Xác định người nói theo `sdh_speaker`, rồi xưng hô (tao/mày, ông/cháu...) và mạch hội thoại. "
        "Tên được gọi trong câu là người NGHE, không phải người nói ('Morty, cẩn thận!' là người khác nói với Morty). "
        "Một người có thể nói nhiều câu phụ đề liên tiếp. Đừng gán câu cho nhân vật không có mặt trong cảnh.\n"
        + _SDH_SPEAKER_RULE
        + "\n"
        "4. Diễn xuất (xét cảm xúc theo CẢ CẢNH, giữ mạch liền giữa các câu của cùng nhân vật):\n"
        "   - `emotion`: normal | angry | happy | sad. MẶC ĐỊNH là normal. Chọn giọng mẫu gần nhất (sợ hãi, tuyệt vọng -> sad; ngạc nhiên vui, trìu mến -> happy).\n"
        "   - `angry` CHỈ dùng khi nhân vật thật sự quát tháo, đe dọa, nổi điên (SDH ghi [shouting]/[yelling]/[screaming], hoặc cảnh rõ ràng là cãi vã gay gắt). "
        "Mỉa mai, châm chọc, cằn nhằn, khó chịu, khinh bỉ, hỏi vặn, câu cảm thán hay ra lệnh bình thường: để normal, diễn bằng dấu câu.\n"
        "   - Tỷ lệ tham khảo: thoại thông thường có normal từ 60% trở lên và angry dưới 10%; cảnh cãi vã, đánh nhau thì được nhiều hơn.\n"
        "   - `emotion_intensity`: 0.0-1.0. Dưới 0.3 sẽ dùng giọng normal. Thoại thường 0.3-0.5, cao trào 0.7-1.0. "
        "Riêng angry (kể cả đe dọa gằn giọng, giận lạnh) luôn từ 0.6 trở lên; giận dưới mức đó thì chọn normal.\n"
        "   - `pace`: very_slow | slow | normal | fast | very_fast. Câu nhiều chữ trong thời lượng ngắn dùng fast.\n"
        "   - `pause_before_ms`: 0-1500. Khoảng lặng kịch tính trước câu, chỉ khi cảnh cần. Mặc định 0.\n"
        "   - `nonverbal_cue`: null hoặc 1 trong \"[laughter]\" (cười), \"[sigh]\" (thở dài), \"[surprise-ah]\" / \"[surprise-oh]\" (ngạc nhiên), "
        "\"[question-ah]\" / \"[question-oh]\" (hỏi lại, 'hả?'), \"[dissatisfaction-hnn]\" (hừ, bực). Chỉ dùng khi phim thực sự có âm đó (xem `sdh_context`).\n\n"
        "ĐẦU RA: DUY NHẤT một mảng JSON, mỗi phần tử: "
        "{\"id\": <int>, \"display_text\": \"...\", \"speak_text\": \"...\", \"character\": \"...\", \"gender\": \"male\"|\"female\", "
        "\"voice_preset_id\": \"<ID>\", \"emotion\": \"normal\"|\"angry\"|\"happy\"|\"sad\", \"emotion_intensity\": <float>, "
        "\"pace\": \"<pace>\", \"pause_before_ms\": <int>, \"nonverbal_cue\": <string|null>}. Không giải thích thêm."
    )


def _custom_voice(voice_id: str) -> Any:
    """Giọng của tôi (my_xxxxxxxx) trong voices/custom_voices.json, không có thì None."""
    vid = (voice_id or "").strip().lower()
    if not vid.startswith("my_"):
        return None
    from thuyet_minh import (
        custom_voices,  # lazy: tránh vòng import (custom_voices -> colab_runner -> srt_utils)
    )

    try:
        return custom_voices.get(vid)
    except (OSError, ValueError) as exc:  # kho hỏng không được làm hỏng job: rơi về giọng mặc định
        logger.warning("Không đọc được kho giọng của tôi: %s", exc)
        return None


def _custom_voice_list() -> list[Any]:
    from thuyet_minh import custom_voices

    try:
        return custom_voices.load()
    except (OSError, ValueError) as exc:
        logger.warning("Không đọc được kho giọng của tôi: %s", exc)
        return []


def _resolve_omnivoice_voice(voice_id: str, gender: str, age_group: str = "") -> str:
    """Ép ID giọng v9 về danh sách hợp lệ (diễn viên ensemble, giọng trẻ em, ID cũ, giọng của tôi)."""
    vid = voice_id.strip().lower().replace(" ", "_")
    if _custom_voice(vid):
        return vid
    if vid in OMNIVOICE_CHILD_VOICES:
        return vid
    if vid in _OMNIVOICE_LEGACY_IDS:
        return _OMNIVOICE_LEGACY_IDS[vid]
    if "child" in vid or age_group.strip().lower() == "child":
        return "tre_em_gai" if gender == "female" else "tre_em_trai"
    return _resolve_dynamic_actor(vid, gender)




async def build_movie_character_bible(
    title: str,
    api_base_url: str,
    api_key: str,
    model: str = "gemini-3.8-flash-high",
    imdb_id: str | None = None,
    year: int | None = None,
    detected_characters: list[str] | None = None,
    opening_cues: list[SubtitleCue] | None = None,
    target_engine: str = "vieneu",
) -> dict[str, Any]:
    """Call Gemini once to generate a comprehensive Character Bible (Hồ sơ nhân vật)
    and lock characters into appropriate voice presets before directing subtitle cues.
    """
    if not api_key.strip() or not api_base_url.strip():
        return {}

    url = api_base_url.strip()
    if not url.endswith("/chat/completions"):
        url = url.rstrip("/") + "/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }

    opening_text = ""
    if opening_cues:
        lines = []
        for c in opening_cues[:15]:
            lines.append(f"- {c.text}")
        opening_text = "\n".join(lines)

    char_hint = ", ".join(detected_characters[:25]) if detected_characters else "Chưa rõ"
    if target_engine == "v8_dynamic":
        catalog = _dynamic_ensemble_prompt_catalog()
    elif target_engine == "omnivoice":
        catalog = _omnivoice_prompt_catalog()
    elif target_engine in ("vieneu", "v8_vieneu"):
        catalog = _VIENEU_VOICES_PROMPT_CATALOG
    else:
        catalog = _VOICE_PRESETS_PROMPT_CATALOG

    if target_engine in ("omnivoice", "v8_dynamic"):
        child_rule = (
            "   - BÉ TRAI/BÉ GÁI DƯỚI 10 TUỔI đóng vai phụ: age_group='child', voice_preset_id='tre_em_trai'/'tre_em_gai'.\n"
            "   - Nhân vật 10-17 tuổi hoặc trẻ em là VAI CHÍNH: age_group='teen', voice_preset_id='orus' (nam) "
            "hoặc 'autonoe'/'kore' (nữ). KHÔNG dùng giọng trẻ em.\n"
            if target_engine == "omnivoice"
            else ""
        )
        casting_guide = (
            "1. Xác định chính xác ĐỘ TUỔI, GIỚI TÍNH, TÍNH CÁCH của từng nhân vật rồi chọn 1 ID diễn viên trong bảng trên "
            "khớp nhất (giới tính, tuổi, chất giọng, vai hợp). Gán `voice_actor` = `voice_preset_id` = ID đó.\n"
            + child_rule
            + "   - Ưu tiên mỗi nhân vật chính một diễn viên KHÁC NHAU. Chỉ dùng chung diễn viên cho vai phụ ít thoại "
            "và không bao giờ xuất hiện cùng cảnh với nhau.\n"
        )
    else:
        casting_guide = (
            "1. Xác định chính xác ĐỘ TUỔI, GIỚI TÍNH và TÍNH CÁCH từng nhân vật để gán giọng gốc rõ ràng:\n"
            "   - QUY TẮC VÀNG CHO NHÂN VẬT CHÍNH: MỖI nhân vật chính (từ 2 nhân vật chính trở lên) BẮT BUỘC phải dùng một giọng gốc thật KHÁC NHAU hoàn toàn trong danh sách 23 giọng gốc VieNeu v3 Turbo (Bắc/Nam), TUYỆT ĐỐI KHÔNG dùng trùng giọng giữa các vai chính.\n"
            "   - KHÔNG dùng các mã ảo `preset_vi_*`, `fenrir`..`umbriel` cho nhân vật chính (vì chúng chỉ là alias gộp ngược về vài giọng gốc, dễ gây trùng giọng), NGOẠI TRỪ trẻ em dưới 10 tuổi đóng vai phụ (`preset_vi_child_boy` / `preset_vi_child_girl`). Với thiếu niên 10-18 tuổi (như Morty, Summer...), hãy chọn các giọng thật trẻ trung riêng biệt (vd: `Quốc Tuấn`, `Phạm Tuyên`, `Ngọc Linh`, `Đoan Trang`).\n"
            "   - Gợi ý chọn giọng gốc thật theo tính cách & độ tuổi:\n"
            "     + Nam hài hước / tưng tửng / nổi loạn / cá tính mạnh / nhà khoa học điên: 'Adam bựa' hoặc 'Adam'.\n"
            "     + Nam thiếu niên / trẻ / năng động / lanh lợi: 'Quốc Tuấn', 'Phạm Tuyên', 'Hải Đăng', 'Minh Quân'.\n"
            "     + Nam trầm / chỉ huy / cảnh sát / chính trực / trưởng thành: 'Anh Khôi', 'Minh Đức', 'Mạnh Dũng', 'Minh Triết'.\n"
            "     + Nam trung niên / lão niên / kể chuyện / điềm tĩnh / thông thái: 'Thái Sơn', 'Đức Trí', 'Thiện Minh', 'Thiền Tâm Đức', 'Thanh Bình', 'Xuân Vĩnh'.\n"
            "     + Nữ chính dịu dàng / thanh thoát / truyền cảm: 'Mai Anh', 'Ngọc Linh', 'Mỹ Duyên'.\n"
            "     + Nữ trẻ / hiện đại / sắc sảo / cá tính: 'Trúc Ly', 'Đoan Trang', 'Ngọc Huyền'.\n"
            "     + Nữ trung niên / người mẹ / kể chuyện đằm thắm: 'Thùy Dung', 'Thục Đoan', 'Quỳnh Anh', 'Kim Thanh'.\n"
            "   - Chỉ dùng chung giọng cho vai phụ ít thoại không xuất hiện cùng cảnh.\n"
        )

    prompt = (
        f"Bạn là Đạo diễn Tuyển vai và Lồng tiếng phim chuyên nghiệp (Casting Director).\n"
        f"Nhiệm vụ: Phân tích bộ phim sau và lập Hồ sơ nhân vật (Character Bible) chuẩn xác 100% để khóa cố định giọng đọc cho từng nhân vật xuyên suốt bộ phim.\n\n"
        f"THÔNG TIN PHIM:\n"
        f"- Tên phim: {title}\n"
        f"- Năm: {year or 'Chưa rõ'}\n"
        f"- Mã IMDb: {imdb_id or 'Chưa rõ'}\n"
        f"- Tên nhân vật ghi nhận từ phụ đề: {char_hint}\n"
        f"- Lời thoại mở đầu phim:\n{opening_text}\n\n"
        f"{catalog}\n\n"
        f"QUY TẮC BẮT BUỘC KHI PHÂN TÍCH NHÂN VẬT:\n"
        + casting_guide
        + "2. Ghi rõ danh sách biệt danh (aliases) hoặc cách gọi trong phụ đề (ví dụ: ['Petey', 'Pete', 'Allie', 'cậu bé']).\n"
        "3. TUYỆT ĐỐI KHÔNG dùng bất kỳ giọng nào ngoài danh sách trên. TUYỆT ĐỐI KHÔNG dùng giọng miền Trung.\n\n"
        "ĐỊNH DẠNG ĐẦU RA (DUY NHẤT JSON):\n"
        "{\n"
        '  "summary": "Tóm tắt cốt truyện 1-2 câu",\n'
        '  "characters": [\n'
        '    {\n'
        '      "name": "Tên nhân vật",\n'
        '      "aliases": ["tên khác", "biệt danh"],\n'
        '      "gender": "male" hoặc "female",\n'
        '      "age_group": "child" | "teen" | "adult" | "elder",\n'
        '      "voice_preset_id": "<chọn từ danh sách trên>",\n'
        '      "description": "Mô tả vai trò và tính cách"\n'
        '    }\n'
        '  ]\n'
        "}"
    )

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "Bạn là chuyên gia casting phim điện ảnh. Luôn trả về duy nhất JSON hợp lệ."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.1,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            if data and "choices" in data and data["choices"]:
                raw = data["choices"][0]["message"]["content"].strip()
                if raw.startswith("```"):
                    raw = re.sub(r"^```(?:json)?\s*", "", raw)
                    raw = re.sub(r"\s*```$", "", raw)
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and "characters" in parsed:
                    for ch in parsed.get("characters", []):
                        if target_engine in ("vieneu", "v8_vieneu"):
                            vp = str(ch.get("voice_preset_id") or "").strip().lower()
                            if vp in ("quang sơn", "quang son"):
                                ch["voice_preset_id"] = "Anh Khôi"
                            elif vp in ("ngọc trân", "ngoc tran"):
                                ch["voice_preset_id"] = "Trúc Ly"
                        elif target_engine == "omnivoice":
                            g = "female" if str(ch.get("gender") or "").strip().lower() == "female" else "male"
                            vp = _resolve_omnivoice_voice(
                                str(ch.get("voice_preset_id") or ch.get("voice_actor") or ""),
                                g,
                                str(ch.get("age_group") or ""),
                            )
                            ch["voice_actor"] = vp
                            ch["voice_preset_id"] = vp
                        elif target_engine == "v8_dynamic":
                            g = "female" if str(ch.get("gender") or "").strip().lower() == "female" else "male"
                            actor = _resolve_dynamic_actor(
                                str(ch.get("voice_actor") or ch.get("voice_preset_id") or ""), g
                            )
                            ch["voice_actor"] = actor
                            ch["voice_preset_id"] = actor
                    return parsed
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Lỗi tạo Character Bible từ Gemini ({exc}), bỏ qua.")
    return {}


# ---------------------------------------------------------------------------
# Phân vai nhất quán: thẻ SDH đáng tin, khóa Hồ sơ chính xác, hậu kiểm 0 token, rà lại có điều kiện
# ---------------------------------------------------------------------------

# Thẻ người nói chung chung trong SDH / tên vai chung chung: không đủ để xác định 1 nhân vật cố định
_GENERIC_SPEAKER_WORDS = {
    "man", "men", "woman", "women", "guard", "guards", "soldier", "soldiers", "all", "both", "crowd",
    "voice", "voices", "girl", "girls", "boy", "boys", "people", "together", "everyone", "others", "group",
    "announcer", "narrator", "unknown", "computer", "radio", "tv", "pa", "speaker", "kid", "kids",
    "child", "children", "officer", "officers", "reporter", "audience", "male", "female", "old", "young",
    "little", "older", "younger", "policeman", "policemen", "policewoman", "cop", "cops", "waiter", "waitress",
    "pilot", "host", "student", "students", "teacher", "stranger", "person", "lady", "gentleman", "the", "a",
    "người", "dẫn", "truyện", "chuyện",
}
# Tên vai chung chung tiếng Việt do Gemini đặt: KHÔNG gộp giọng theo tên (nhiều người khác nhau cùng nhãn)
_GENERIC_ROLE_NAMES_VI = {
    "người dẫn truyện", "người dẫn chuyện", "lính", "binh lính", "cảnh sát", "người đàn ông", "người phụ nữ",
    "đứa trẻ", "cậu bé", "cô bé", "đám đông", "mọi người", "người lạ", "phóng viên", "bác sĩ", "y tá",
    "ông lão", "bà lão", "cô gái", "chàng trai", "unknown", "người qua đường", "giọng nói", "máy tính",
    # Danh xưng / tước hiệu: đứng một mình không chỉ ra được người cụ thể
    "hoàng tử", "công chúa", "vua", "nhà vua", "hoàng hậu", "nữ hoàng", "hoàng đế", "tướng quân", "đại úy",
    "thuyền trưởng", "chỉ huy", "sếp", "thầy", "cô", "chú", "bác", "ông", "bà", "cha", "mẹ", "bố", "anh", "chị",
    "em", "con", "cháu", "ngài", "quý ngài", "tiểu thư", "thiếu gia", "sư phụ", "đại ca",
}
# Thẻ mô tả cách nói / hành động (không phải tên người): [laughs], [softly], [in Spanish], [whispering]...
_DELIVERY_TAG_WORDS = {
    "laughs", "chuckles", "scoffs", "sobs", "sighs", "gasps", "groans", "grunts", "mutters", "mumbles",
    "whispers", "exhales", "inhales", "sniffs", "sniffles", "screams", "shouts", "yells", "cries", "coughs",
    "clears", "hums", "sings", "giggles", "snickers", "pants", "panting", "breathing", "stammers", "stutters",
    "continues", "both", "muffled", "distorted", "echoing", "singing", "laughing", "crying", "whispering",
    "shouting", "yelling", "sobbing", "chuckling", "sighing", "gasping", "grunting", "groaning", "blows",
    "screaming", "humming", "stammering", "stuttering", "muttering", "mumbling", "coughing", "sniffling",
    "imitating", "mimicking", "continuing", "reading", "speaking", "narrating", "wheezing",
    # Trạng từ mô tả cách nói (danh sách tường minh: KHÔNG suy theo đuôi -ly để khỏi cắt tên Kelly, Billy...)
    "softly", "quietly", "loudly", "sarcastically", "angrily", "nervously", "slowly", "sadly", "happily",
    "excitedly", "calmly", "coldly", "firmly", "gently", "weakly", "breathlessly", "tearfully", "hesitantly",
    "mockingly", "sternly", "sharply", "flatly", "dryly", "seriously", "urgently", "incredulously", "quickly",
    "shakily", "groggily", "drowsily", "sleepily", "playfully", "teasingly", "sheepishly", "bitterly",
    "whispered", "faintly", "distantly", "indistinctly",
}
_TAG_ACTION_VERBS = {
    "mimics", "imitates", "says", "reads", "continues", "sings", "speaks", "calls", "answers", "asks",
    "replies", "repeats", "narrates",
}
_TAG_NOISE_RE = re.compile(
    r"\b(?:over|on|via|through)\s+(?:radio|phone|pa|speaker|tv|intercom)\b|\bvoice\b|\(.*?\)|'s\b", re.IGNORECASE
)
_MARKUP_RE = re.compile(r"<[^>]+>|\{[^}]+\}")
_TURN_MARK_RE = re.compile(r"(?:^|\s)[-–]\s?(?=\S)")
_BRACKET_TAG_RE = re.compile(r"\[[^\]]+\]")
_COLON_TAG_RE = re.compile(r"(?:^|\s)[A-Z][A-Z0-9 .'-]{1,20}:\s")


def _norm_speaker_tag(tag: str) -> str:
    """Chuẩn hóa thẻ người nói: bỏ 'over radio', '(...)', "'s", và phần mô tả hành động phía sau tên
    ('X-Bot 4000 grunting, groaning' -> 'x-bot 4000', 'rat man mimics rattle' -> 'rat man')."""
    t = _TAG_NOISE_RE.sub(" ", str(tag or "")).strip(" :[]()").lower()
    t = t.split(",", 1)[0]  # 'x-bot 4000 grunting, groaning' -> phần trước dấu phẩy
    tokens = re.sub(r"\s+", " ", t).strip().split(" ")
    kept: list[str] = []
    for k, tok in enumerate(tokens):
        word = tok.strip(",;")
        if k > 0 and word in ("and", "&", "và"):
            return ""  # thẻ của 2 người nói cùng lúc ('Morty and Rick') -> không phải 1 người
        if k > 0 and (word in _DELIVERY_TAG_WORDS or word in _TAG_ACTION_VERBS):
            break
        kept.append(word)
    return " ".join(w for w in kept if w).strip()


def _is_generic_speaker_tag(tag: str) -> bool:
    tokens = [t for t in re.split(r"[\s#-]+", tag) if t]
    return not tokens or all(t in _GENERIC_SPEAKER_WORDS or t.isdigit() for t in tokens)


def _is_delivery_tag(tag: str) -> bool:
    tokens = [t for t in re.split(r"[\s,]+", tag.lower()) if t]
    if not tokens:
        return True
    first = tokens[0]
    return first in _DELIVERY_TAG_WORDS or first == "in"  # [softly], [whispering], [in Spanish]


def _sdh_tag_at_start(text: str, raw_tag: str) -> bool:
    """Thẻ phải đứng ĐẦU câu SDH (không phải thẻ của dòng thứ 2)."""
    head = re.sub(r"^[\s\-–]+", "", text)[: len(raw_tag) + 4].lower()
    return raw_tag.strip().lower() in head


def _reliable_sdh_tags(cues: list[SubtitleCue], sdh_cues: list[Any]) -> dict[int, str]:
    """Thẻ người nói SDH đáng tin cho từng câu Việt ('' nếu không chắc).

    Bỏ thẻ khi: câu SDH chồng lấn không đủ (< 50% câu Việt) hoặc câu Việt còn phủ đáng kể (>= 25%) một câu SDH
    mang thẻ khác; câu SDH đó cũng là câu tốt nhất của câu Việt liền kề (một câu SDH bị tách thành nhiều lượt);
    câu SDH có từ 2 lượt thoại / 2 thẻ; thẻ không đứng đầu câu; thẻ là hiệu ứng âm thanh, mô tả cách nói hoặc chung
    chung (MAN, BOTH...). Chỉ dùng thẻ thật trong câu (`speaker_tag`), không dùng tên kế thừa.
    """
    from thuyet_minh.sdh_matcher import is_sound_effect_tag

    if not cues or not sdh_cues:
        return {}
    sdh_sorted = sorted(range(len(sdh_cues)), key=lambda i: sdh_cues[i].start_ms)
    starts = [sdh_cues[i].start_ms for i in sdh_sorted]
    max_len = max((s.end_ms - s.start_ms for s in sdh_cues), default=0)

    def overlaps(c: SubtitleCue) -> list[tuple[int, int]]:
        import bisect

        lo = bisect.bisect_left(starts, c.start_ms - max_len)
        hi = bisect.bisect_left(starts, c.end_ms)
        out = []
        for j in sdh_sorted[lo:hi]:
            s = sdh_cues[j]
            ov = min(c.end_ms, s.end_ms) - max(c.start_ms, s.start_ms)
            if ov > 0:
                out.append((ov, j))
        return sorted(out, reverse=True)

    def tag_of(s: Any) -> str:
        raw = str(getattr(s, "speaker_tag", "") or "")
        norm = _norm_speaker_tag(raw)
        text = _MARKUP_RE.sub("", str(getattr(s, "text", "") or ""))
        if (
            not norm
            or is_sound_effect_tag(raw)
            or _is_delivery_tag(norm)
            or _is_generic_speaker_tag(norm)
            or not _sdh_tag_at_start(text, raw)
        ):
            return ""
        return norm

    ovs = [overlaps(c) for c in cues]
    best = [o[0] if o else (0, -1) for o in ovs]
    tags: dict[int, str] = {}
    for k, c in enumerate(cues):
        ov, i = best[k]
        dur = max(1, c.end_ms - c.start_ms)
        tag = ""
        if i >= 0 and ov >= 0.5 * dur:
            s = sdh_cues[i]
            text = _MARKUP_RE.sub("", str(getattr(s, "text", "") or ""))
            shared = any(0 <= j < len(cues) and best[j][1] == i for j in (k - 1, k + 1))
            multi = (
                len(_TURN_MARK_RE.findall(text)) >= 2
                or len(_BRACKET_TAG_RE.findall(text)) + len(_COLON_TAG_RE.findall(text)) >= 2
            )
            cand = tag_of(s)
            mixed = any(
                ov2 >= 0.25 * dur and tag_of(sdh_cues[j2]) not in ("", cand) for ov2, j2 in ovs[k][1:]
            )
            if cand and not shared and not multi and not mixed:
                tag = cand
        tags[c.index] = tag
    return tags


def _match_bible_lock(character: str, char_lookup: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Khớp tên Gemini trả về với Hồ sơ nhân vật.

    - Chính xác theo tên/bí danh (bỏ phần trong ngoặc: 'K-VRC (robot)' -> 'k-vrc').
    - Hoặc tên Gemini là phần đầu/cuối (theo ranh giới từ) của DUY NHẤT 1 tên trong Hồ sơ ('XBOT' -> 'XBOT 4000'),
      tên dài >= 4 ký tự và không phải tên vai chung chung.
    KHÔNG khớp kiểu 'tên Hồ sơ nằm trong tên Gemini' ('Cha của Sokka' không phải Sokka).
    """
    name = re.sub(r"\s+", " ", re.sub(r"\(.*?\)", " ", character)).strip().lower()
    if not name:
        return None
    for key in (character.strip().lower(), name):
        if key in char_lookup:
            return char_lookup[key]
    if len(name) < 4 or name in _GENERIC_ROLE_NAMES_VI or _is_generic_speaker_tag(name):
        return None
    hits: dict[int, dict[str, Any]] = {}
    pat = re.escape(name)
    for key, entry in char_lookup.items():
        if key and (re.match(rf"{pat}(?!\w)", key) or re.search(rf"(?<!\w){pat}$", key)):
            hits[id(entry)] = entry
    return next(iter(hits.values())) if len(hits) == 1 else None


def _is_child_voice(voice: str) -> bool:
    v = (voice or "").lower()
    return v.startswith(("tre_em", "preset_vi_child"))


def _character_donors(cues: list[SubtitleCue]) -> dict[tuple[str, str], SubtitleCue]:
    """(nhân vật, giới tính) -> câu đại diện mang bộ (voice_preset_id, voice_actor) xuất hiện nhiều nhất.

    Bỏ qua tên vai chung chung ('Cảnh sát', 'Đứa trẻ'...) vì nhiều người khác nhau dùng chung nhãn, và tên mà
    các câu lẫn giọng trẻ em với người lớn (không chắc là cùng một người).
    """
    from collections import Counter

    votes: dict[tuple[str, str], Counter] = {}
    first: dict[tuple[tuple[str, str], tuple[str, str]], SubtitleCue] = {}
    child_mix: dict[tuple[str, str], set[bool]] = {}
    for c in cues:
        name = (c.character or "").strip()
        if not name or name.lower() in _GENERIC_ROLE_NAMES_VI or not c.voice_preset_id:
            continue
        who = (name, c.gender)
        key = (c.voice_preset_id, c.voice_actor)
        votes.setdefault(who, Counter())[key] += 1
        first.setdefault((who, key), c)
        child_mix.setdefault(who, set()).add(_is_child_voice(c.voice_preset_id))
    return {
        who: first[(who, cnt.most_common(1)[0][0])]
        for who, cnt in votes.items()
        if len(child_mix[who]) == 1
    }


def _donor_by_name(donors: dict[tuple[str, str], SubtitleCue], name: str) -> SubtitleCue | None:
    """Câu đại diện của nhân vật theo tên (giới tính chiếm đa số nếu tên có 2 giới tính)."""
    cands = [d for (n, _), d in donors.items() if n == name]
    return cands[0] if len(cands) == 1 else None


def _assign_character(cue: SubtitleCue, donor: SubtitleCue) -> bool:
    changed = (cue.character, cue.gender, cue.voice_preset_id, cue.voice_actor) != (
        donor.character, donor.gender, donor.voice_preset_id, donor.voice_actor
    )
    cue.character = donor.character
    cue.gender = donor.gender
    cue.voice_preset_id = donor.voice_preset_id
    cue.voice_actor = donor.voice_actor
    cue.speaker_id = donor.character
    return changed


def _tag_groups(cues: list[SubtitleCue], tags: dict[int, str]) -> dict[str, list[SubtitleCue]]:
    groups: dict[str, list[SubtitleCue]] = {}
    for c in cues:
        t = tags.get(c.index, "")
        if t and c.character and c.voice_preset_id and c.character.upper() != "UNKNOWN":
            groups.setdefault(t, []).append(c)
    return groups


def _tag_purity(cues: list[SubtitleCue], tags: dict[int, str], min_count: int = 3) -> float | None:
    """Tỉ lệ câu thuộc nhân vật chiếm đa số trong mỗi thẻ SDH (chỉ thẻ có >= min_count câu)."""
    from collections import Counter

    total = top = 0
    for members in _tag_groups(cues, tags).values():
        if len(members) < min_count:
            continue
        total += len(members)
        top += Counter(m.character for m in members).most_common(1)[0][1]
    return round(top / total, 3) if total else None


def _consolidate_casting(
    cues: list[SubtitleCue],
    tags: dict[int, str],
    *,
    use_tags: bool,
    bible_names: set[str] | None = None,
    min_count: int = 3,
    min_share: float = 0.6,
) -> tuple[int, list[str]]:
    """Hậu kiểm 0 token sau Gemini.

    1. (nếu `use_tags`) Mỗi thẻ SDH đáng tin có >= min_count câu:
       - Có đúng 1 nhân vật trong Hồ sơ (`bible_names`) trong nhóm -> cả nhóm về nhân vật đó (Hồ sơ là chuẩn).
       - Có >= 2 nhân vật Hồ sơ -> để Gemini rà lại.
       - Không có -> nhân vật chiếm >= min_share thì gán lại câu thiểu số, ngược lại để Gemini rà lại.
    2. Mỗi (nhân vật, giới tính) chỉ giữ 1 giọng -> hết đổi giọng giữa các lô chạy song song.
    Trả về (số câu đã đổi, danh sách thẻ còn mơ hồ cần rà lại).
    """
    from collections import Counter

    bible = {n.lower(): n for n in (bible_names or set())}
    changed = 0
    ambiguous: list[str] = []
    if use_tags:
        donors = _character_donors(cues)
        for tag, members in _tag_groups(cues, tags).items():
            if len(members) < min_count:
                continue
            counts = Counter(m.character for m in members)
            in_bible = [n for n in counts if n.lower() in bible]
            if len(in_bible) > 1:
                ambiguous.append(tag)
                continue
            if in_bible:
                target = in_bible[0]
            else:
                target, n_top = counts.most_common(1)[0]
                if n_top / len(members) < min_share:
                    ambiguous.append(tag)
                    continue
            donor = _donor_by_name(donors, target)
            if donor is None:
                continue
            for m in members:
                if m.character != target:
                    changed += _assign_character(m, donor)
    donors = _character_donors(cues)
    for c in cues:
        d = donors.get(((c.character or "").strip(), c.gender))
        if d is not None and _assign_character(c, d):
            changed += 1
    return changed, ambiguous


async def _review_ambiguous_tags(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    model: str,
    cues: list[SubtitleCue],
    tags: dict[int, str],
    ambiguous: list[str],
    bible_names: list[str],
) -> dict[str, str]:
    """1 lệnh gọi Gemini nhỏ: mỗi thẻ SDH mơ hồ là nhân vật nào. Lỗi thì trả {} (giữ kết quả lượt 1)."""
    from collections import Counter

    groups = _tag_groups(cues, tags)
    known = sorted({c.character for c in cues if c.character} | set(bible_names))
    table = []
    for tag in ambiguous:
        members = groups.get(tag, [])
        table.append(
            {
                "sdh_tag": tag,
                "hien_tai": dict(Counter(m.character for m in members)),
                "cau_mau": [m.text for m in members[:4]],
            }
        )
    prompt = (
        "Phụ đề khiếm thính (SDH) gắn cùng một thẻ người nói cho các câu dưới đây, nhưng lượt phân vai trước "
        "đã chia chúng cho nhiều nhân vật. Mỗi thẻ SDH thường là MỘT người nói. Với mỗi thẻ, chọn đúng 1 nhân vật "
        f"trong danh sách: {json.dumps(known, ensure_ascii=False)}.\n"
        f"{json.dumps(table, ensure_ascii=False)}\n"
        'Trả về DUY NHẤT JSON: {"tag_map": {"<sdh_tag>": "<tên nhân vật>"}}'
    )
    try:
        resp = await client.post(
            url,
            headers=headers,
            json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0},
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        parsed = json.loads(raw)
        mapping = parsed.get("tag_map") if isinstance(parsed, dict) else None
        if not isinstance(mapping, dict):
            return {}
        canon = {k.lower(): k for k in known}
        return {
            str(tag): canon[str(name).strip().lower()]
            for tag, name in mapping.items()
            if str(tag) in ambiguous and str(name).strip().lower() in canon
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("Rà lại thẻ SDH thất bại, giữ kết quả lượt 1: %s", exc)
        return {}


async def direct_script_with_gemini(
    cues: list[SubtitleCue],
    api_base_url: str,
    api_key: str,
    model: str = "gemini-3.8-flash-high",
    english_cues: list[SubtitleCue] | None = None,
    sdh_cues: list[SubtitleCue] | None = None,
    batch_size: int = 25,
    target_engine: str = "f5tts",
    character_bible: dict[str, Any] | None = None,
    sdh_reliable: bool = True,
) -> list[SubtitleCue]:
    """Gemini Voice Director: cast characters into 25 voice presets and generate clean scripts (display_text & speak_text).

    `sdh_reliable`: timeline SDH khớp phim (sub nhúng hoặc đã căn ngược thành công) -> cho phép gộp phân vai theo thẻ SDH.
    """
    if not api_key.strip() or not api_base_url.strip():
        raise ValueError("Thiếu LLM_API_KEY hoặc LLM_API_BASE_URL để gọi Gemini Voice Director.")

    url = api_base_url.strip()
    if not url.endswith("/chat/completions"):
        url = url.rstrip("/") + "/chat/completions"

    en_by_time = english_cues or []
    sdh_by_time = sdh_cues or []

    directed: list[SubtitleCue] = []
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }

    is_omnivoice = target_engine == "omnivoice"
    is_dynamic = target_engine == "v8_dynamic"
    is_vieneu = target_engine in ("vieneu", "v8_vieneu", "v8_dynamic")
    if is_dynamic:
        catalog = _dynamic_ensemble_prompt_catalog()
    elif is_omnivoice:
        catalog = _omnivoice_prompt_catalog()
    elif is_vieneu:
        catalog = _VIENEU_VOICES_PROMPT_CATALOG
    else:
        catalog = _VOICE_PRESETS_PROMPT_CATALOG

    # Nhúng Bảng Hồ sơ nhân vật (Character Bible) vào đầu System Prompt nếu có
    bible_prompt_block = ""
    char_lookup: dict[str, dict[str, Any]] = {}
    collided_keys: set[str] = set()
    if character_bible and "characters" in character_bible:
        bible_lines = [
            "BẢNG HỒ SƠ NHÂN VẬT ĐÃ KHÓA GIỌNG (BẮT BUỘC TUÂN THỦ 100% - KHÔNG ĐỔI GIỌNG GIỮA CHỪNG):"
        ]
        for ch in character_bible.get("characters", []):
            name = str(ch.get("name") or "").strip()
            aliases = [str(a).strip() for a in ch.get("aliases", []) if str(a).strip()]
            gender = str(ch.get("gender") or "male").strip().lower()
            preset = str(ch.get("voice_preset_id") or ch.get("voice_actor") or ch.get("preset") or "").strip()
            desc = str(ch.get("description") or "").strip()
            if is_dynamic:
                preset = _resolve_dynamic_actor(str(ch.get("voice_actor") or preset), gender)
            elif is_omnivoice:
                preset = _resolve_omnivoice_voice(preset, gender, str(ch.get("age_group") or ""))
            elif not preset:
                preset = "Hải Đăng" if gender == "male" else "Mai Anh"

            entry = {"name": name, "gender": gender, "voice_preset_id": preset}
            for key in ([name] if name else []) + aliases:
                k = key.lower()
                if k in char_lookup and char_lookup[k] is not entry:
                    collided_keys.add(k)  # bí danh dùng chung cho 2 nhân vật -> không dùng để khóa
                char_lookup[k] = entry

            alias_str = f" (Biệt danh: {', '.join(aliases)})" if aliases else ""
            bible_lines.append(
                f"- [{name}]{alias_str}: Giới tính {gender.upper()} -> BẮT BUỘC gán gender='{gender}', voice_preset_id='{preset}'. ({desc})"
            )
        bible_prompt_block = "\n".join(bible_lines) + "\n\n"
        for k in collided_keys:
            char_lookup.pop(k, None)

    if is_vieneu:
        speak_text_rules = (
            "2. `speak_text`: Kịch bản điện ảnh chuẩn âm thanh cho VieNeu-TTS (48kHz, hỗ trợ song ngữ):\n"
            "   - Chuyển 100% số và ký hiệu thành chữ tiếng Việt (15 km -> mười lăm ki lô mét, 80% -> tám mươi phần trăm).\n"
            "   - GIỮ NGUYÊN tên riêng tiếng Anh viết đúng chuẩn (Martha, Burton, David, YouTube, OK, Captain) vì VieNeu-TTS tích hợp sẵn bộ phát âm song ngữ chuẩn bản ngữ, KHÔNG cần bẻ chữ thành 'ma tha', 'đa vít' thô kệch.\n"
            "   - BẮT BUỘC GIỮ NGUYÊN 100% CÁC DẤU CÂU TỰ NHIÊN: dấu phẩy (,), dấu chấm (.), dấu chấm hỏi (?), dấu chấm than (!), dấu ba chấm (...). Dấu câu điều khiển ngữ điệu tự nhiên, tuyệt đối không xóa bỏ.\n"
            "   - QUY TẮC NGẮT NGHỈ VÀ TẠO KHOẢNG LẶNG:\n"
            "     + Trong đối thoại kép (2 người nói qua lại trong 1 câu): BẮT BUỘC chèn dấu ba chấm '...' giữa 2 lượt thoại (ví dụ: `Cẩn thận! ... Tôi biết rồi!`) để ngắt nhịp chính xác.\n"
            "     + TUYỆT ĐỐI KHÔNG dùng nhãn số như [0.3], [0.5], [1] vì mô hình sẽ đọc thành lời. Hãy dùng dấu ba chấm '...' hoặc dấu phẩy ',' để tạo nhịp ngắt nghỉ tự nhiên.\n\n"
        )
        casting_rules = (
            "3. `character`, `gender`, `voice_preset_id` (PHÂN VAI CHÍNH XÁC THEO HỒ SƠ VÀ SUB KHIẾM THÍNH SDH):\n"
            "   - QUY TẮC BẮT BUỘC SỐ 1: Bảng Hồ sơ nhân vật (nếu có ở trên) là CHUẨN MỰC TỐI CAO. Mọi nhân vật đã có trong hồ sơ BẮT BUỘC gán đúng `gender` và `voice_preset_id` đã quy định, TUYỆT ĐỐI KHÔNG tự ý đổi giọng.\n"
            "   - QUY TẮC BẮT BUỘC SỐ 2: Với nhân vật ngoài hồ sơ, ưu tiên chọn từ 23 GIỌNG GỐC THẬT VieNeu v3 Turbo (Bắc/Nam) khác với giọng các nhân vật chính đã khóa trong hồ sơ; KHÔNG dùng `preset_vi_*` hay `fenrir`..`umbriel` trừ bé trai/bé gái dưới 10 tuổi (`preset_vi_child_boy` / `preset_vi_child_girl`):\n"
            "     * Nam hài hước / tưng tửng / nổi loạn: 'Adam bựa', 'Adam'\n"
            "     * Nam thiếu niên / thanh niên năng động: 'Quốc Tuấn', 'Phạm Tuyên', 'Hải Đăng', 'Minh Quân'\n"
            "     * Nam trầm / chỉ huy / cảnh sát / trưởng thành: 'Anh Khôi', 'Minh Đức', 'Mạnh Dũng', 'Minh Triết'\n"
            "     * Nam trung niên / kể chuyện / điềm tĩnh / lão niên: 'Thái Sơn', 'Đức Trí', 'Thiện Minh', 'Thiền Tâm Đức', 'Thanh Bình', 'Xuân Vĩnh'\n"
            "     * Nữ chính dịu dàng / truyền cảm: 'Mai Anh', 'Ngọc Linh', 'Mỹ Duyên'\n"
            "     * Nữ trẻ / cá tính / sắc sảo: 'Trúc Ly', 'Đoan Trang', 'Ngọc Huyền'\n"
            "     * Nữ trung niên / người mẹ / kể chuyện: 'Thùy Dung', 'Thục Đoan', 'Quỳnh Anh', 'Kim Thanh'\n"
            "   - TUYỆT ĐỐI KHÔNG DÙNG GIỌNG MIỀN TRUNG VÀ CÁC GIỌNG NGOÀI DANH MỤC TRÊN.\n"
        )
        if is_dynamic:
            casting_rules = (
                "3. `character`, `gender`, `voice_actor`, `voice_preset_id`, `emotion` (PHÂN VAI 12 DIỄN VIÊN DYNAMIC):\n"
                "   - QUY TẮC BẮT BUỘC SỐ 1: Bảng Hồ sơ nhân vật (nếu có ở trên) là CHUẨN MỰC TỐI CAO. Nhân vật trong hồ sơ BẮT BUỘC giữ đúng `gender` và diễn viên đã khóa.\n"
                "   - QUY TẮC BẮT BUỘC SỐ 2: `character` phải là TÊN GỐC trong hồ sơ, kể cả khi phụ đề gọi bằng biệt danh tạm (vd: 'robot 1').\n"
                "   - QUY TẮC BẮT BUỘC SỐ 3: Nhân vật ngoài hồ sơ chọn 1 ID diễn viên trong BẢNG 12 DIỄN VIÊN theo giới tính, tuổi, tính cách. `voice_actor` = `voice_preset_id` = ID đó.\n"
                "   - `emotion`: chỉ dùng 1 trong 4 nhãn 'normal', 'angry', 'happy', 'sad'.\n"
            )
    else:
        speak_text_rules = (
            "2. `speak_text`: Kịch bản sạch thuần âm cho F5-TTS đọc:\n"
            "   - Viết thường 100% (lowercase).\n"
            "   - Chuyển 100% số và ký hiệu thành chữ tiếng Việt (15 km -> mười lăm ki lô mét, 80% -> tám mươi phần trăm).\n"
            "   - BẮT BUỘC PHIÊN ÂM mọi tên riêng, danh từ tiếng Anh sang chữ thuần Việt viết thường dễ đọc:\n"
            "     Martha -> ma tha, Burton -> bơ tơn, David -> đa vít, Io -> ai ô, YouTube -> diu túp, OK -> ô kê.\n"
            "   - BẮT BUỘC GIỮ NGUYÊN 100% CÁC DẤU CÂU TỰ NHIÊN: dấu phẩy (,), dấu chấm (.), dấu chấm hỏi (?), dấu chấm than (!), dấu ba chấm (...). TUYỆT ĐỐI KHÔNG XÓA BỎ DẤU CÂU.\n"
            "   - Chỉ loại bỏ dấu ngoặc đơn (), ngoặc vuông [], gạch đầu dòng (-), sao (*), thăng (#).\n\n"
        )
        casting_rules = (
            "3. `character`, `gender`, `voice_preset_id` (PHÂN VAI ĐA DẠNG CHO MỌI THỂ LOẠI PHIM):\n"
            "   - Dựa vào ngữ cảnh lời thoại, đại từ xưng hô và SDH để suy luận vai diễn.\n"
            "   - Trẻ em: preset_vi_child, preset_vi_child_girl, preset_vi_child_boy\n"
        )

    system_prompt = (
        "Bạn là Đạo diễn âm thanh và Diễn viên lồng tiếng AI điện ảnh chuyên nghiệp (Gemini Voice Director).\n"
        "Nhiệm vụ: Chỉ đạo kịch bản lồng tiếng đa nhân vật, đa cảm xúc từ bộ ba phụ đề (Việt - Anh - Khiếm thính SDH).\n\n"
        + bible_prompt_block
        + catalog
        + "\n"
        "QUY TẮC BẮT BUỘC KHI XUẤT KỊCH BẢN:\n"
        "1. `display_text`: Văn bản phụ đề hiển thị lên màn hình TV:\n"
        "   - Dùng tiếng Việt chuẩn ngữ pháp, điện ảnh, khẩu ngữ tự nhiên.\n"
        "   - BẮT BUỘC giữ nguyên tên riêng tiếng Anh viết hoa: Martha, Burton, David, YouTube, v.v.\n"
        "   - Giữ nguyên số và đơn vị chuẩn: 15 km, 80%, 3.5 độ C.\n\n"
        + speak_text_rules
        + casting_rules
        + _SDH_SPEAKER_RULE
        + "   - XỬ LÝ PHỤ ĐỀ ĐỐI THOẠI KÉP (2 người cùng nói trong 1 câu, ví dụ: '- Cẩn thận! - Tôi biết rồi.'):\n"
        "     + Gán `character`, `gender`, `voice_preset_id` theo nhân vật có lời thoại quan trọng hoặc mở đầu.\n"
        "     + Trong `speak_text`, chèn dấu ba chấm '...' ở giữa hai lượt thoại để ngắt nhịp rõ ràng.\n\n"
        "4. `style`, `bass_boost`, `speed`:\n"
        "   - `style`: 'bình thường', 'thì thầm', 'tức giận', 'hốt hoảng', 'nghiêm nghị', 'hồi hộp', 'người dẫn truyện', v.v.\n"
        "   - `bass_boost`: số thực dB từ -2.0 đến 3.0 (ví dụ 1.8 cho giọng trầm đanh thép, 0.0 cho bình thường, -0.5 cho giọng sáng thanh).\n"
        "   - `speed`: số thực từ 0.85 đến 1.25 (ví dụ 0.95 cho thì thầm, 1.05 cho khẩn cấp).\n\n"
        + "ĐỊNH DẠNG ĐẦU RA:\n"
        "Trả về DUY NHẤT một mảng JSON: [{\"id\": <int>, \"display_text\": \"<sub TV>\", \"speak_text\": \"<kịch bản TTS>\", \"character\": \"<tên>\", \"gender\": \"male\"|\"female\", \"voice_preset_id\": \"<preset_id>\", "
        + ("\"voice_actor\": \"<ID diễn viên>\", \"emotion\": \"normal\"|\"angry\"|\"happy\"|\"sad\", " if is_dynamic else "")
        + "\"style\": \"<cảm xúc>\", \"bass_boost\": <float>, \"speed\": <float>}], không giải thích thêm."
    )
    if is_omnivoice:
        system_prompt = _omnivoice_director_system_prompt(bible_prompt_block, catalog)

    # Thẻ người nói SDH đáng tin của CHÍNH từng câu (không phải ngữ cảnh ±1.5s quanh câu)
    sdh_tags = _reliable_sdh_tags(cues, list(sdh_by_time)) if sdh_reliable else {}
    sem = asyncio.Semaphore(5)

    async def _process_batch(client: httpx.AsyncClient, batch: list[SubtitleCue]) -> list[SubtitleCue]:
        payload_items = []
        for c in batch:
            c_st = c.start_ms
            # Tìm phụ đề tiếng Anh tương ứng nếu có
            en_match = next(
                (e.text for e in en_by_time if abs(e.start_ms - c_st) < 1500),
                "",
            )
            # Gom toàn bộ gợi ý SDH trong phạm vi thời gian của câu thoại (cả tên nhân vật lẫn âm thanh)
            sdh_matches = [
                s for s in sdh_by_time
                if (max(s.start_ms, c_st - 600) <= min(s.end_ms, c.end_ms + 600))
                or abs(s.start_ms - c_st) < 1500
            ]
            sdh_ctx_parts: list[str] = []
            for s in sdh_matches:
                spk = getattr(s, "character", "") or getattr(s, "speaker_tag", "") or getattr(s, "speaker_id", "") or ""
                part = f"[{spk}]: {s.text}" if spk else s.text
                if part not in sdh_ctx_parts:
                    sdh_ctx_parts.append(part)
            sdh_ctx = " | ".join(sdh_ctx_parts)

            payload_items.append(
                {
                    "id": c.index,
                    "duration_sec": round(((c.slot_max_ms or c.duration_ms) / 1000.0), 2),
                    "max_syllables": max(3, int(((c.slot_max_ms or c.duration_ms) / 1000.0) * 4.0)),
                    "text_vi": c.text,
                    "text_en": en_match,
                    "sdh_context": sdh_ctx,
                    **({"sdh_speaker": sdh_tags[c.index]} if sdh_tags.get(c.index) else {}),
                }
            )

        data = None
        async with sem:
            for attempt in range(2):
                try:
                    resp = await client.post(
                        url,
                        headers=headers,
                        json={
                            "model": model,
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": json.dumps(payload_items, ensure_ascii=False)},
                            ],
                            "temperature": 0.2,
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 1:
                        break
                    await asyncio.sleep(1.0)

        by_id: dict[int, dict] = {}
        if data and "choices" in data and data["choices"]:
            try:
                raw_text = data["choices"][0]["message"]["content"].strip()
                if raw_text.startswith("```"):
                    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
                    raw_text = re.sub(r"\s*```$", "", raw_text)
                parsed = json.loads(raw_text)
                if isinstance(parsed, list):
                    by_id = {int(item["id"]): item for item in parsed if isinstance(item, dict) and "id" in item}
            except Exception:  # noqa: BLE001, S110
                pass

        batch_result: list[SubtitleCue] = []
        for cue in batch:
            copy = cue.model_copy()
            entry = by_id.get(cue.index)
            if entry:
                raw_disp = str(entry.get("display_text") or copy.text).strip()
                copy.text = clean_dialogue_turn_text(raw_disp)
                raw_spk = str(entry.get("speak_text") or copy.text).strip()
                if is_omnivoice:
                    # Bỏ mọi ngoặc vuông LLM lỡ chèn (nhãn nghỉ [0.5]...) - OmniVoice sẽ đọc thành lời
                    no_tags = re.sub(r"\s{2,}", " ", re.sub(r"\[[^\]]*\]", " ", raw_spk)).strip()
                    copy.speak_text = clean_dialogue_turn_text(no_tags or raw_spk)
                elif is_vieneu:
                    copy.speak_text = normalize_for_vieneu(raw_spk)
                else:
                    copy.speak_text = normalize_for_f5tts(raw_spk)
                character = str(entry.get("character") or "").strip()
                gender = str(entry.get("gender") or "").strip().lower()
                preset_id = str(entry.get("voice_preset_id") or "").strip()

                # HẬU KIỂM TỰ ĐỘNG: Khóa cứng giọng nhân vật theo Character Bible
                char_lower = character.lower() if character else ""
                matched_lock = _match_bible_lock(character, char_lookup)
                if matched_lock:
                    gender = matched_lock["gender"]
                    preset_id = matched_lock["voice_preset_id"]
                    # Quy bí danh tạm trong phụ đề (vd: 'robot 1') về tên gốc trong Hồ sơ nhân vật
                    if matched_lock.get("name"):
                        character = matched_lock["name"]

                if is_dynamic:
                    preset_id = _resolve_dynamic_actor(
                        preset_id or str(entry.get("voice_actor") or ""), gender
                    )
                    copy.voice_actor = preset_id
                    copy.emotion = normalize_acting_emotion(
                        str(entry.get("emotion") or entry.get("style") or "")
                    )
                # Thanh lọc giọng cho VieNeu-TTS: Chỉ cho phép giọng bản địa và trẻ em chuẩn (Bắc & Nam, cấm Trung)
                elif target_engine in ("vieneu", "v8_vieneu"):
                    p_lower = preset_id.lower()
                    if p_lower in ("quang sơn", "quang son"):
                        preset_id = "Anh Khôi"
                    elif p_lower in ("ngọc trân", "ngoc tran"):
                        preset_id = "Trúc Ly"

                    if preset_id.lower() not in VIENEU_DIRECTOR_VOICES:
                        if "child" in preset_id or "bé" in char_lower:
                            preset_id = "preset_vi_child_girl" if gender == "female" else "preset_vi_child_boy"
                        elif "elder" in preset_id or "già" in char_lower or "ông" in char_lower or "bà" in char_lower:
                            preset_id = "Thùy Dung" if gender == "female" else "Thái Sơn"
                        else:
                            preset_id = "Mai Anh" if gender == "female" else "Hải Đăng"
                elif is_omnivoice:
                    preset_id = _resolve_omnivoice_voice(
                        preset_id or str(entry.get("voice_actor") or ""),
                        "female" if gender == "female" else "male",
                    )
                    gender = OMNIVOICE_CHILD_VOICES.get(preset_id, gender)
                    copy.voice_actor = preset_id
                    _apply_acting_plan(copy, entry)

                copy.character = character
                copy.gender = "female" if gender == "female" else "male"
                copy.voice_preset_id = preset_id or ("Mai Anh" if copy.gender == "female" else "Hải Đăng")
                copy.style = str(entry.get("style") or "").strip()
                if entry.get("bass_boost") is not None:
                    try:
                        copy.bass_boost = float(entry["bass_boost"])
                    except (ValueError, TypeError):
                        pass
                if entry.get("speed") is not None:
                    try:
                        copy.speed = float(entry["speed"])
                    except (ValueError, TypeError):
                        pass
                if copy.character and copy.character != "UNKNOWN":
                    copy.speaker_id = copy.character
            else:
                if is_omnivoice:
                    copy.speak_text = copy.text
                elif is_vieneu:
                    copy.speak_text = normalize_for_vieneu(copy.text)
                else:
                    copy.speak_text = normalize_for_f5tts(copy.text)
            batch_result.append(copy)

        return batch_result

    batches = [cues[offset : offset + batch_size] for offset in range(0, len(cues), batch_size)]
    async with httpx.AsyncClient(timeout=120.0) as client:
        batch_tasks = [_process_batch(client, b) for b in batches]
        results = await asyncio.gather(*batch_tasks)
        for r in results:
            directed.extend(r)

        # ---- Hậu kiểm nhất quán (0 token) + rà lại có điều kiện (1 lệnh gọi nhỏ). Lỗi không làm mất lượt 1 ----
        try:
            bible_names = {
                str(ch.get("name") or "") for ch in (character_bible or {}).get("characters", []) if ch.get("name")
            }
            purity_before = _tag_purity(directed, sdh_tags)
            changed, ambiguous = _consolidate_casting(
                directed, sdh_tags, use_tags=bool(sdh_tags), bible_names=bible_names
            )
            reviewed: dict[str, str] = {}
            if ambiguous:
                reviewed = await _review_ambiguous_tags(
                    client, url, headers, model, directed, sdh_tags, ambiguous, sorted(bible_names)
                )
                if reviewed:
                    donors = _character_donors(directed)
                    for c in directed:
                        name = reviewed.get(sdh_tags.get(c.index, ""))
                        donor = _donor_by_name(donors, name) if name else None
                        if donor is not None and c.character != name:
                            changed += _assign_character(c, donor)
            logger.info(
                "Director hậu kiểm: độ nhất quán thẻ SDH %s -> %s | đổi %d câu | thẻ mơ hồ %d (Gemini rà lại %d)",
                purity_before, _tag_purity(directed, sdh_tags), changed, len(ambiguous), len(reviewed),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hậu kiểm phân vai lỗi, giữ kết quả Gemini lượt 1: %s", exc)

    return directed


async def direct_script_auto(
    cues: list[SubtitleCue],
    config: Any,
    english_cues: list[SubtitleCue] | None = None,
    sdh_cues: list[SubtitleCue] | None = None,
    batch_size: int = 25,
    target_engine: str = "f5tts",
    character_bible: dict[str, Any] | None = None,
    sdh_reliable: bool = True,
) -> list[SubtitleCue]:
    """Auto-dispatch to Gemini Voice Director if LLM API is configured, otherwise fallback to standard normalization."""
    if getattr(config, "llm_api_base_url", "") and getattr(config, "llm_api_key", ""):
        try:
            return await direct_script_with_gemini(
                cues,
                api_base_url=config.llm_api_base_url,
                api_key=config.llm_api_key,
                model=getattr(config, "llm_model", "gemini-3.8-flash-high") or "gemini-3.8-flash-high",
                english_cues=english_cues,
                sdh_cues=sdh_cues,
                batch_size=batch_size,
                target_engine=target_engine,
                character_bible=character_bible,
                sdh_reliable=sdh_reliable,
            )
        except Exception:
            if not getattr(config, "gemini_api_key", ""):
                raise
    if getattr(config, "gemini_api_key", ""):
        return await direct_script_with_gemini(
            cues,
            api_base_url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            api_key=config.gemini_api_key,
            model=getattr(config, "gemini_model", "gemini-3-flash-preview") or "gemini-3-flash-preview",
            english_cues=english_cues,
            sdh_cues=sdh_cues,
            batch_size=batch_size,
            target_engine=target_engine,
            character_bible=character_bible,
            sdh_reliable=sdh_reliable,
        )
    # Fallback: normalize text directly
    result: list[SubtitleCue] = []
    for c in cues:
        cp = c.model_copy()
        if not getattr(cp, "speak_text", ""):
            if target_engine == "omnivoice":
                cp.speak_text = cp.text
            elif target_engine in ("vieneu", "v8_vieneu"):
                cp.speak_text = normalize_for_vieneu(cp.text)
            else:
                cp.speak_text = normalize_for_f5tts(cp.text)
        result.append(cp)
    return result


# ---------------------------------------------------------------------------
# Chế độ THUYẾT MINH (1 giọng / 2 giọng nam-nữ) cho OmniVoice v9
# ---------------------------------------------------------------------------

# Thứ tự ưu tiên giọng đọc thuyết minh: giọng chuẩn, rõ chữ, trung tính lên đầu; giọng đặc thù (phản diện...) xuống cuối
NARRATOR_VOICE_ORDER: dict[str, list[str]] = {
    "female": ["ly", "leda", "kore", "autonoe", "aoede", "callirrhoe"],
    "male": ["enceladus", "algieba", "charon", "fenrir", "orus", "umbriel"],
}
DEFAULT_NARRATORS = {"male": "enceladus", "female": "ly"}


def narrator_voice_catalog() -> dict[str, list[dict[str, Any]]]:
    """Danh sách giọng thuyết minh theo giới tính, giọng hay/hợp thuyết minh lên đầu (cho giao diện).

    Giọng của tôi nối sau 12 diễn viên, có thêm cờ `custom: True`.
    """
    actors = {a.voice_id.lower(): a for a in _dynamic_ensemble_actors()}
    out: dict[str, list[dict[str, Any]]] = {}
    for gender, order in NARRATOR_VOICE_ORDER.items():
        ids = order + sorted(k for k, a in actors.items() if a.gender == gender and k not in order)
        out[gender] = [
            {"id": vid, "name": actors[vid].name, "timbre": actors[vid].timbre, "recommended": k == 0}
            for k, vid in enumerate(ids)
            if vid in actors
        ]
    for v in _custom_voice_list():
        timbre = v.description or ("Giọng nhân bản" if v.kind == "clone" else "Giọng tạo từ mô tả")
        out.setdefault(v.gender, []).append(
            {"id": v.id, "name": v.name, "timbre": timbre, "recommended": False, "custom": True}
        )
    return out


def omnivoice_voice_gender(voice_id: str) -> str:
    """Giới tính của 1 giọng (diễn viên ensemble, giọng trẻ em, hoặc preset/native/custom); không rõ thì 'male'."""
    vid = (voice_id or "").strip().lower()
    vid_norm = vid.replace(" ", "_")
    canonical = _CANONICAL_NARRATOR_ALIASES.get(vid) or _CANONICAL_NARRATOR_ALIASES.get(vid_norm) or vid
    canonical_norm = canonical.replace(" ", "_")
    if vid in OMNIVOICE_CHILD_VOICES or canonical in OMNIVOICE_CHILD_VOICES:
        return OMNIVOICE_CHILD_VOICES.get(vid) or OMNIVOICE_CHILD_VOICES[canonical]
    custom = _custom_voice(vid) or _custom_voice(vid_norm) or _custom_voice(canonical)
    if custom:
        return custom.gender
    for target in (canonical, canonical_norm, vid, vid_norm):
        if target in _KNOWN_NARRATOR_GENDERS:
            return _KNOWN_NARRATOR_GENDERS[target]
    legacy_target = (
        _OMNIVOICE_LEGACY_IDS.get(vid)
        or _OMNIVOICE_LEGACY_IDS.get(vid_norm)
        or _OMNIVOICE_LEGACY_IDS.get(canonical)
    )
    if legacy_target:
        actor = next((a for a in _dynamic_ensemble_actors() if a.voice_id.lower() == legacy_target), None)
        if actor:
            return actor.gender
    actor = next(
        (a for a in _dynamic_ensemble_actors() if a.voice_id.lower() in (canonical, canonical_norm, vid, vid_norm)),
        None,
    )
    if actor:
        return actor.gender
    return "male"


def apply_manual_casting(bible: dict[str, Any] | None, speaker_map: dict[str, str]) -> dict[str, Any]:
    """Ghi đè giọng trong Hồ sơ nhân vật theo phân vai tay (tên SDH -> ID giọng).

    Nhân vật đã có trong Hồ sơ (khớp tên, biệt danh hoặc tên đầy đủ như 'Morty' -> 'Morty Smith') đổi giọng;
    nhân vật chưa có thì thêm mới. Director sẽ khóa đúng giọng này cho mọi câu của nhân vật.
    """
    bible = dict(bible or {})
    chars = [dict(c) for c in bible.get("characters", [])]
    for name, voice in speaker_map.items():
        name, voice = name.strip(), (voice or "").strip().lower()
        if not name or not voice:
            continue
        lookup = {
            str(k).strip().lower(): c for c in chars for k in [c.get("name"), *c.get("aliases", [])] if str(k or "").strip()
        }
        # Cùng quy tắc khóa giọng của Director: 'Morty' khớp 'Morty Smith' khi Hồ sơ không ghi biệt danh
        entry = _match_bible_lock(name, lookup)
        if entry is None:
            entry = {"name": name, "aliases": [], "description": "Phân vai thủ công"}
            chars.append(entry)
        entry.update(voice_preset_id=voice, voice_actor=voice, gender=omnivoice_voice_gender(voice))
        if voice in OMNIVOICE_CHILD_VOICES:
            entry["age_group"] = "child"
        elif str(entry.get("age_group") or "").lower() == "child":
            entry["age_group"] = "teen"  # Director ép age_group child về giọng trẻ em, bỏ qua giọng người dùng chọn
    bible["characters"] = chars
    return bible


_CANONICAL_NARRATOR_ALIASES: dict[str, str] = {
    # Studio voices
    "nam minh": "nam_minh",
    "namminh": "nam_minh",
    "hoài my": "hoai_my",
    "hoài_my": "hoai_my",
    "hoaimy": "hoai_my",
    "hoai my": "hoai_my",
    "trúc ly": "truc_ly",
    "trúc_ly": "truc_ly",
    "trucly": "truc_ly",
    "truc ly": "truc_ly",
    # Native VieNeu voices
    "hải đăng": "hai_dang",
    "hải_đăng": "hai_dang",
    "haidang": "hai_dang",
    "hai dang": "hai_dang",
    "minh quân": "minh_quan",
    "minh_quân": "minh_quan",
    "minhquan": "minh_quan",
    "minh quan": "minh_quan",
    "anh khôi": "anh_khoi",
    "anh_khôi": "anh_khoi",
    "anhkhoi": "anh_khoi",
    "anh khoi": "anh_khoi",
    "mạnh dũng": "manh_dung",
    "mạnh_dũng": "manh_dung",
    "manhdung": "manh_dung",
    "manh dung": "manh_dung",
    "thái sơn": "thai_son",
    "thái_sơn": "thai_son",
    "thaison": "thai_son",
    "thai son": "thai_son",
    "đức trí": "duc_tri",
    "đức_trí": "duc_tri",
    "ductri": "duc_tri",
    "duc tri": "duc_tri",
    "mai anh": "mai_anh",
    "maianh": "mai_anh",
    "thùy dung": "thuy_dung",
    "thùy_dung": "thuy_dung",
    "thuydung": "thuy_dung",
    "thuy dung": "thuy_dung",
    "ngọc huyền": "ngoc_huyen",
    "ngọc_huyền": "ngoc_huyen",
    "ngochuyen": "ngoc_huyen",
    "ngoc huyen": "ngoc_huyen",
    "mỹ duyên": "my_duyen",
    "mỹ_duyên": "my_duyen",
    "myduyen": "my_duyen",
    "my duyen": "my_duyen",
    "adam bựa": "adam_bua",
    "adam_bựa": "adam_bua",
    "adambua": "adam_bua",
    "adam bua": "adam_bua",
    "thiện minh": "thien_minh",
    "thiện_minh": "thien_minh",
    "thienminh": "thien_minh",
    "thien minh": "thien_minh",
    "thiền tâm đức": "thien_tam_duc",
    "thiền_tâm_đức": "thien_tam_duc",
    "thientamduc": "thien_tam_duc",
    "thien tam duc": "thien_tam_duc",
    "minh đức": "minh_duc",
    "minh_đức": "minh_duc",
    "minhduc": "minh_duc",
    "minh duc": "minh_duc",
    "phạm tuyên": "pham_tuyen",
    "phạm_tuyên": "pham_tuyen",
    "phamtuyen": "pham_tuyen",
    "pham tuyen": "pham_tuyen",
    "xuân vĩnh": "xuan_vinh",
    "xuân_vĩnh": "xuan_vinh",
    "xuanvinh": "xuan_vinh",
    "xuan vinh": "xuan_vinh",
    "thanh bình": "thanh_binh",
    "thanh_bình": "thanh_binh",
    "thanhbinh": "thanh_binh",
    "thanh binh": "thanh_binh",
    "minh triết": "minh_triet",
    "minh_triết": "minh_triet",
    "minhtriet": "minh_triet",
    "minh triet": "minh_triet",
    "quốc tuấn": "quoc_tuan",
    "quốc_tuấn": "quoc_tuan",
    "quoctuan": "quoc_tuan",
    "quoc tuan": "quoc_tuan",
    "ngọc linh": "ngoc_linh",
    "ngọc_linh": "ngoc_linh",
    "ngoclinh": "ngoc_linh",
    "ngoc linh": "ngoc_linh",
    "đoan trang": "doan_trang",
    "đoan_trang": "doan_trang",
    "doantrang": "doan_trang",
    "doan trang": "doan_trang",
    "thục đoan": "thuc_doan",
    "thục_đoan": "thuc_doan",
    "thucdoan": "thuc_doan",
    "thuc doan": "thuc_doan",
    "quỳnh anh": "quynh_anh",
    "quỳnh_anh": "quynh_anh",
    "quynhanh": "quynh_anh",
    "quynh anh": "quynh_anh",
    "kim thanh": "kim_thanh",
    "kimthanh": "kim_thanh",
    # Regional
    "bắc nam": "bac_nam",
    "bắc_nam": "bac_nam",
    "nam bắc": "bac_nam",
    "nam_bắc": "bac_nam",
    "bắc trung niên": "bac_trung_nien",
    "bắc_trung_niên": "bac_trung_nien",
    "bắc trẻ": "bac_tre",
    "bắc_trẻ": "bac_tre",
    "bắc nữ": "bac_nu",
    "bắc_nữ": "bac_nu",
    "nữ bắc": "bac_nu",
    "nữ_bắc": "bac_nu",
    "huế nam": "hue_nam",
    "huế_nam": "hue_nam",
    "nam huế": "hue_nam",
    "nam_huế": "hue_nam",
    "huế nữ": "hue_nu",
    "huế_nữ": "hue_nu",
    "nữ huế": "hue_nu",
    "nữ_huế": "hue_nu",
    "nam trẻ": "nam_tre",
    "nam_trẻ": "nam_tre",
    "nam trung niên": "nam_trung_nien",
    "nam_trung_niên": "nam_trung_nien",
    "nữ nam trẻ": "nu_nam_tre",
    "nữ_nam_trẻ": "nu_nam_tre",
    "nữ nam trung niên": "nu_nam_trung_nien",
    "nữ_nam_trung_niên": "nu_nam_trung_nien",
}


_KNOWN_NARRATOR_GENDERS: dict[str, str] = {
    # Studio voices
    "nam_minh": "male",
    "namminh": "male",
    "nam minh": "male",
    "hoai_my": "female",
    "hoaimy": "female",
    "hoai my": "female",
    "hoài my": "female",
    "hoài_my": "female",
    "truc_ly": "female",
    "trucly": "female",
    "truc ly": "female",
    "trúc ly": "female",
    "trúc_ly": "female",
    # Native VieNeu voices
    "hai_dang": "male",
    "hai dang": "male",
    "hải đăng": "male",
    "hải_đăng": "male",
    "minh_quan": "male",
    "minh quan": "male",
    "minh quân": "male",
    "minh_quân": "male",
    "anh_khoi": "male",
    "anh khoi": "male",
    "anh khôi": "male",
    "anh_khôi": "male",
    "manh_dung": "male",
    "manh dung": "male",
    "mạnh dũng": "male",
    "mạnh_dũng": "male",
    "thai_son": "male",
    "thai son": "male",
    "thái sơn": "male",
    "thái_sơn": "male",
    "duc_tri": "male",
    "duc tri": "male",
    "đức trí": "male",
    "đức_trí": "male",
    "mai_anh": "female",
    "mai anh": "female",
    "thuy_dung": "female",
    "thuy dung": "female",
    "thùy dung": "female",
    "thùy_dung": "female",
    "ngoc_huyen": "female",
    "ngoc huyen": "female",
    "ngọc huyền": "female",
    "ngọc_huyền": "female",
    "my_duyen": "female",
    "my duyen": "female",
    "mỹ duyên": "female",
    "mỹ_duyên": "female",
    "adam_bua": "male",
    "adam bua": "male",
    "adam bựa": "male",
    "adam_bựa": "male",
    "thien_minh": "male",
    "thien minh": "male",
    "thiện minh": "male",
    "thiện_minh": "male",
    "thien_tam_duc": "male",
    "thien tam duc": "male",
    "thiền tâm đức": "male",
    "thiền_tâm_đức": "male",
    "minh_duc": "male",
    "minh duc": "male",
    "minh đức": "male",
    "minh_đức": "male",
    "pham_tuyen": "male",
    "pham tuyen": "male",
    "phạm tuyên": "male",
    "phạm_tuyên": "male",
    "xuan_vinh": "male",
    "xuan vinh": "male",
    "xuân vĩnh": "male",
    "xuân_vĩnh": "male",
    "thanh_binh": "male",
    "thanh binh": "male",
    "thanh bình": "male",
    "thanh_bình": "male",
    "minh_triet": "male",
    "minh triet": "male",
    "minh triết": "male",
    "minh_triết": "male",
    "adam": "male",
    "quoc_tuan": "male",
    "quoc tuan": "male",
    "quốc tuấn": "male",
    "quốc_tuấn": "male",
    "ngoc_linh": "female",
    "ngoc linh": "female",
    "ngọc linh": "female",
    "ngọc_linh": "female",
    "doan_trang": "female",
    "doan trang": "female",
    "đoan trang": "female",
    "đoan_trang": "female",
    "thuc_doan": "female",
    "thuc doan": "female",
    "thục đoan": "female",
    "thục_đoan": "female",
    "quynh_anh": "female",
    "quynh anh": "female",
    "quỳnh anh": "female",
    "quỳnh_anh": "female",
    "kim_thanh": "female",
    "kim thanh": "female",
    # Regional profiles
    "bac_nam": "male",
    "nam_bac": "male",
    "nam_bac_chinh": "male",
    "bac_trung_nien": "male",
    "nam_bac_trung_nien": "male",
    "bac_tre": "male",
    "nam_bac_tre": "male",
    "bac_nu": "female",
    "nu_bac": "female",
    "nu_bac_chinh": "female",
    "nu_bac_tre": "female",
    "nu_bac_trung_nien": "female",
    "trung_nam": "male",
    "nam_trung": "male",
    "hue_nam": "male",
    "nam_hue": "male",
    "nam_trung_tre": "male",
    "nam_trung_trung_nien": "male",
    "trung_nu": "female",
    "nu_trung": "female",
    "hue_nu": "female",
    "nu_hue": "female",
    "nu_trung_tre": "female",
    "nu_trung_trung_nien": "female",
    "nam_nam": "male",
    "nam_nam_chinh": "male",
    "nam_tre": "male",
    "nam_nam_tre": "male",
    "nam_trung_nien": "male",
    "nam_nam_trung_nien": "male",
    "nu_nam": "female",
    "nu_nam_chinh": "female",
    "nu_nam_tre": "female",
    "nu_nam_trung_nien": "female",
    # Character profiles
    "thanh_nien_1": "male",
    "phu_nu_1": "female",
    "nguoi_gia_1": "male",
    "ong_lao_1": "male",
    "ba_lao_1": "female",
    "phan_dien_1": "male",
    "phan_dien_nam": "male",
    "hai_huoc_1": "male",
    "quai_vat_1": "male",
    "narrator_male": "male",
    "narrator_female": "female",
    "thuyet_minh_nam": "male",
    "thuyet_minh_nu": "female",
    # Preset IDs
    "preset_vi_male": "male",
    "preset_vi_male_low": "male",
    "preset_vi_male_vlow": "male",
    "preset_vi_male_high": "male",
    "preset_vi_male_teen": "male",
    "preset_vi_male_teen_high": "male",
    "preset_vi_male_middle": "male",
    "preset_vi_male_middle_mod": "male",
    "preset_vi_male_middle_vlow": "male",
    "preset_vi_male_elder": "male",
    "preset_vi_male_whisper": "male",
    "preset_vi_child_boy": "male",
    "preset_vi_chau_tinh_tri": "male",
    "preset_vi_dang_khuyet": "male",
    "preset_vi_female": "female",
    "preset_vi_female_low": "female",
    "preset_vi_female_high": "female",
    "preset_vi_female_vhigh": "female",
    "preset_vi_female_teen": "female",
    "preset_vi_female_teen_mod": "female",
    "preset_vi_female_middle": "female",
    "preset_vi_female_middle_mod": "female",
    "preset_vi_female_elder": "female",
    "preset_vi_female_elder_vlow": "female",
    "preset_vi_female_whisper": "female",
    "preset_vi_child": "female",
    "preset_vi_child_girl": "female",
    "preset_vi_tvb_bich_ngoc": "female",
}

# Giọng v8 mà Director dự phòng giữ nguyên (chữ thường): cả danh mục có âm thanh, cộng Đức Trí (giọng gốc ngoài danh mục)
VIENEU_DIRECTOR_VOICES = frozenset({v.lower() for v in VIENEU_CATALOG_IDS} | {"đức trí"}) - VIENEU_NO_AUDIO

_KNOWN_NARRATOR_NAMES: dict[str, str] = {
    # Studio voices
    "nam_minh": "Nam Minh",
    "namminh": "Nam Minh",
    "nam minh": "Nam Minh",
    "hoai_my": "Hoài My",
    "hoaimy": "Hoài My",
    "hoai my": "Hoài My",
    "hoài my": "Hoài My",
    "hoài_my": "Hoài My",
    "truc_ly": "Trúc Ly",
    "trucly": "Trúc Ly",
    "truc ly": "Trúc Ly",
    "trúc ly": "Trúc Ly",
    "trúc_ly": "Trúc Ly",
    # Native VieNeu voices
    "hai_dang": "Hải Đăng",
    "hai dang": "Hải Đăng",
    "hải đăng": "Hải Đăng",
    "hải_đăng": "Hải Đăng",
    "minh_quan": "Minh Quân",
    "minh quan": "Minh Quân",
    "minh quân": "Minh Quân",
    "minh_quân": "Minh Quân",
    "anh_khoi": "Anh Khôi",
    "anh khoi": "Anh Khôi",
    "anh khôi": "Anh Khôi",
    "anh_khôi": "Anh Khôi",
    "manh_dung": "Mạnh Dũng",
    "manh dung": "Mạnh Dũng",
    "mạnh dũng": "Mạnh Dũng",
    "mạnh_dũng": "Mạnh Dũng",
    "thai_son": "Thái Sơn",
    "thai son": "Thái Sơn",
    "thái sơn": "Thái Sơn",
    "thái_sơn": "Thái Sơn",
    "duc_tri": "Đức Trí",
    "duc tri": "Đức Trí",
    "đức trí": "Đức Trí",
    "đức_trí": "Đức Trí",
    "mai_anh": "Mai Anh",
    "mai anh": "Mai Anh",
    "thuy_dung": "Thùy Dung",
    "thuy dung": "Thùy Dung",
    "thùy dung": "Thùy Dung",
    "thùy_dung": "Thùy Dung",
    "ngoc_huyen": "Ngọc Huyền",
    "ngoc huyen": "Ngọc Huyền",
    "ngọc huyền": "Ngọc Huyền",
    "ngọc_huyền": "Ngọc Huyền",
    "my_duyen": "Mỹ Duyên",
    "my duyen": "Mỹ Duyên",
    "mỹ duyên": "Mỹ Duyên",
    "mỹ_duyên": "Mỹ Duyên",
    "adam_bua": "Adam bựa",
    "adam bua": "Adam bựa",
    "adam bựa": "Adam bựa",
    "adam_bựa": "Adam bựa",
    "thien_minh": "Thiện Minh",
    "thien minh": "Thiện Minh",
    "thiện minh": "Thiện Minh",
    "thiện_minh": "Thiện Minh",
    "thien_tam_duc": "Thiền Tâm Đức",
    "thien tam duc": "Thiền Tâm Đức",
    "thiền tâm đức": "Thiền Tâm Đức",
    "thiền_tâm_đức": "Thiền Tâm Đức",
    "minh_duc": "Minh Đức",
    "minh duc": "Minh Đức",
    "minh đức": "Minh Đức",
    "minh_đức": "Minh Đức",
    "pham_tuyen": "Phạm Tuyên",
    "pham tuyen": "Phạm Tuyên",
    "phạm tuyên": "Phạm Tuyên",
    "phạm_tuyên": "Phạm Tuyên",
    "xuan_vinh": "Xuân Vĩnh",
    "xuan vinh": "Xuân Vĩnh",
    "xuân vĩnh": "Xuân Vĩnh",
    "xuân_vĩnh": "Xuân Vĩnh",
    "thanh_binh": "Thanh Bình",
    "thanh binh": "Thanh Bình",
    "thanh bình": "Thanh Bình",
    "thanh_bình": "Thanh Bình",
    "minh_triet": "Minh Triết",
    "minh triet": "Minh Triết",
    "minh triết": "Minh Triết",
    "minh_triết": "Minh Triết",
    "adam": "Adam",
    "quoc_tuan": "Quốc Tuấn",
    "quoc tuan": "Quốc Tuấn",
    "quốc tuấn": "Quốc Tuấn",
    "quốc_tuấn": "Quốc Tuấn",
    "ngoc_linh": "Ngọc Linh",
    "ngoc linh": "Ngọc Linh",
    "ngọc linh": "Ngọc Linh",
    "ngọc_linh": "Ngọc Linh",
    "doan_trang": "Đoan Trang",
    "doan trang": "Đoan Trang",
    "đoan trang": "Đoan Trang",
    "đoan_trang": "Đoan Trang",
    "thuc_doan": "Thục Đoan",
    "thuc doan": "Thục Đoan",
    "thục đoan": "Thục Đoan",
    "thục_đoan": "Thục Đoan",
    "quynh_anh": "Quỳnh Anh",
    "quynh anh": "Quỳnh Anh",
    "quỳnh anh": "Quỳnh Anh",
    "quỳnh_anh": "Quỳnh Anh",
    "kim_thanh": "Kim Thanh",
    "kim thanh": "Kim Thanh",
    # Regional profiles
    "bac_nam": "Nam Bắc",
    "nam_bac": "Nam Bắc",
    "nam_bac_chinh": "Nam Bắc",
    "bac_trung_nien": "Bắc Trung Niên",
    "nam_bac_trung_nien": "Bắc Trung Niên",
    "bac_tre": "Bắc Trẻ",
    "nam_bac_tre": "Bắc Trẻ",
    "bac_nu": "Nữ Bắc",
    "nu_bac": "Nữ Bắc",
    "nu_bac_chinh": "Nữ Bắc",
    "nu_bac_tre": "Nữ Bắc Trẻ",
    "nu_bac_trung_nien": "Nữ Bắc Trung Niên",
    "trung_nam": "Nam Trung",
    "nam_trung": "Nam Trung",
    "hue_nam": "Huế Nam",
    "nam_hue": "Huế Nam",
    "nam_trung_tre": "Nam Trung Trẻ",
    "nam_trung_trung_nien": "Nam Trung Trung Niên",
    "trung_nu": "Nữ Trung",
    "nu_trung": "Nữ Trung",
    "hue_nu": "Huế Nữ",
    "nu_hue": "Huế Nữ",
    "nu_trung_tre": "Nữ Trung Trẻ",
    "nu_trung_trung_nien": "Nữ Trung Trung Niên",
    "nam_nam": "Nam Nam",
    "nam_nam_chinh": "Nam Nam",
    "nam_tre": "Nam Trẻ",
    "nam_nam_tre": "Nam Trẻ",
    "nam_trung_nien": "Nam Trung Niên",
    "nam_nam_trung_nien": "Nam Trung Niên",
    "nu_nam": "Nữ Nam",
    "nu_nam_chinh": "Nữ Nam",
    "nu_nam_tre": "Nữ Nam Trẻ",
    "nu_nam_trung_nien": "Nữ Nam Trung Niên",
    # Character profiles
    "thanh_nien_1": "Thanh Niên",
    "phu_nu_1": "Phụ Nữ",
    "nguoi_gia_1": "Người Già",
    "ong_lao_1": "Ông Lão",
    "ba_lao_1": "Bà Lão",
    "phan_dien_1": "Phản Diện",
    "phan_dien_nam": "Phản Diện",
    "hai_huoc_1": "Hài Hước",
    "quai_vat_1": "Quái Vật",
    "narrator_male": "Thuyết Minh Nam",
    "narrator_female": "Thuyết Minh Nữ",
    "thuyet_minh_nam": "Thuyết Minh Nam",
    "thuyet_minh_nu": "Thuyết Minh Nữ",
    # Preset IDs
    "preset_vi_male": "Nam Chuẩn",
    "preset_vi_male_low": "Nam Trầm Ấm",
    "preset_vi_male_vlow": "Nam Rất Trầm",
    "preset_vi_male_high": "Nam Thanh Niên",
    "preset_vi_male_teen": "Nam Thiếu Niên",
    "preset_vi_male_teen_high": "Nam Thiếu Niên Sáng",
    "preset_vi_male_middle": "Nam Trung Niên",
    "preset_vi_male_middle_mod": "Nam Trung Niên Đĩnh Đạc",
    "preset_vi_male_middle_vlow": "Nam Quyền Lực",
    "preset_vi_male_elder": "Ông Lão",
    "preset_vi_male_whisper": "Nam Thì Thầm",
    "preset_vi_child_boy": "Bé Trai",
    "preset_vi_chau_tinh_tri": "Châu Tinh Trì",
    "preset_vi_dang_khuyet": "Đặng Khuyết",
    "preset_vi_female": "Nữ Chuẩn",
    "preset_vi_female_low": "Nữ Trầm Ấm",
    "preset_vi_female_high": "Nữ Thanh Sáng",
    "preset_vi_female_vhigh": "Nữ Cao Trong",
    "preset_vi_female_teen": "Nữ Thiếu Nữ",
    "preset_vi_female_teen_mod": "Nữ Trẻ Dễ Thương",
    "preset_vi_female_middle": "Nữ Trung Niên",
    "preset_vi_female_middle_mod": "Nữ Trung Niên Chững Chạc",
    "preset_vi_female_elder": "Bà Lão",
    "preset_vi_female_elder_vlow": "Bà Lão Trầm Khàn",
    "preset_vi_female_whisper": "Nữ Thì Thầm",
    "preset_vi_child": "Bé Thiếu Nhi",
    "preset_vi_child_girl": "Bé Gái",
    "preset_vi_tvb_bich_ngoc": "Bích Ngọc TVB",
}


def _resolve_narrator(voice_id: str, gender: str) -> str:
    """ID giọng hợp lệ VÀ đúng giới tính của ô chọn, nếu không thì giọng mặc định của giới tính đó."""
    vid = (voice_id or "").strip().lower()
    vid_norm = vid.replace(" ", "_")
    canonical = _CANONICAL_NARRATOR_ALIASES.get(vid) or _CANONICAL_NARRATOR_ALIASES.get(vid_norm) or vid
    canonical_norm = canonical.replace(" ", "_")
    valid = {a.voice_id.lower(): a.gender for a in _dynamic_ensemble_actors()}
    valid.update(_KNOWN_NARRATOR_GENDERS)
    custom = _custom_voice(vid) or _custom_voice(vid_norm) or _custom_voice(canonical)
    if custom:
        valid[vid] = custom.gender
        valid[vid_norm] = custom.gender
        valid[canonical] = custom.gender
        valid[canonical_norm] = custom.gender
    for target in (canonical, canonical_norm, vid, vid_norm):
        if valid.get(target) == gender:
            return target
    return DEFAULT_NARRATORS[gender]


def _single_narrator(voice_id: str) -> tuple[str, str]:
    """(giới tính, ID) cho chế độ 1 giọng: giới tính lấy theo chính diễn viên/preset được chọn."""
    vid = (voice_id or "").strip().lower()
    vid_norm = vid.replace(" ", "_")
    canonical = _CANONICAL_NARRATOR_ALIASES.get(vid) or _CANONICAL_NARRATOR_ALIASES.get(vid_norm) or vid
    canonical_norm = canonical.replace(" ", "_")
    custom = _custom_voice(vid) or _custom_voice(vid_norm) or _custom_voice(canonical)
    if custom:
        gender = custom.gender
        return gender, _resolve_narrator(canonical, gender)
    for target in (canonical, canonical_norm, vid, vid_norm):
        if target in _KNOWN_NARRATOR_GENDERS:
            gender = _KNOWN_NARRATOR_GENDERS[target]
            return gender, _resolve_narrator(target, gender)
    ensemble_actor = next(
        (a for a in _dynamic_ensemble_actors() if a.voice_id.lower() in (canonical, canonical_norm, vid, vid_norm)),
        None,
    )
    if ensemble_actor:
        return ensemble_actor.gender, _resolve_narrator(ensemble_actor.voice_id.lower(), ensemble_actor.gender)
    return "female", DEFAULT_NARRATORS["female"]


def narration_label(mode: str, male: str, female: str, single: str) -> str:
    """Tên hiển thị trên Nuvio, vd 'Thuyết minh 2 giọng (Thanh Bình & Trúc Ly)'."""
    names = {a.voice_id.lower(): a.name for a in _dynamic_ensemble_actors()}
    names |= {v.id: v.name for v in _custom_voice_list()}
    names |= _KNOWN_NARRATOR_NAMES
    if mode == "single":
        vid = _single_narrator(single)[1]
        display_name = names.get(vid) or names.get(vid.replace(" ", "_")) or vid
        return f"Thuyết minh 1 giọng ({display_name})"
    m, f = _resolve_narrator(male, "male"), _resolve_narrator(female, "female")
    m_name = names.get(m) or names.get(m.replace(" ", "_")) or m
    f_name = names.get(f) or names.get(f.replace(" ", "_")) or f
    return f"Thuyết minh 2 giọng ({m_name} & {f_name})"


def apply_narration_voices(cues: list[SubtitleCue], mode: str, male: str, female: str, single: str) -> list[SubtitleCue]:
    """Gán giọng thuyết minh cho mọi câu và đọc trung tính (giọng mẫu normal, guidance thấp, không âm phi ngôn ngữ)."""
    male_v, female_v = _resolve_narrator(male, "male"), _resolve_narrator(female, "female")
    single_g, single_v = _single_narrator(single)
    for c in cues:
        if mode == "single":
            c.gender, c.voice_preset_id = single_g, single_v
        else:
            c.gender = "female" if c.gender == "female" else "male"
            c.voice_preset_id = female_v if c.gender == "female" else male_v
        c.voice_actor = c.voice_preset_id
        c.character = "Thuyết minh nữ" if c.gender == "female" else "Thuyết minh nam"
        c.speaker_id = c.character
        c.emotion = "neutral"
        c.emotion_intensity = 0.2  # < 0.3 -> worker v9 dùng giọng mẫu normal, guidance 1.8 (không diễn quá tay)
        c.delivery = "natural"
        c.nonverbal_cue = None
        if not c.speak_text:
            c.speak_text = c.text
    return cues


def _narration_system_prompt(dual: bool) -> str:
    gender_rule = (
        "3. `gender`: giới tính của NGƯỜI NÓI câu này (male|female), suy từ `text_en`, `sdh_context` (tên/thẻ người nói), "
        "xưng hô tiếng Việt (anh/em, ông/bà, cô/chú...) và mạch hội thoại. Câu có 2 người nói: theo người nói lượt đầu. "
        "Không chắc thì giữ giới tính của câu liền trước cùng người nói.\n\n"
        if dual
        else ""
    )
    gender_field = '"gender": "male"|"female", ' if dual else ""
    return (
        "Bạn là biên tập viên THUYẾT MINH phim tiếng Việt (kiểu thuyết minh truyền hình: "
        + ("1 giọng nam và 1 giọng nữ" if dual else "1 giọng đọc")
        + " đọc lời thoại, không đóng vai, không diễn xuất mạnh).\n"
        "Từ phụ đề Việt (kèm phụ đề Anh và phụ đề khiếm thính SDH để tham khảo), viết kịch bản đọc cho từng câu.\n\n"
        "QUY TẮC:\n"
        "1. `display_text`: phụ đề hiển thị trên TV. Tiếng Việt tự nhiên, đúng ngữ pháp. Giữ tên riêng tiếng Anh, số và đơn vị (15 km, 80%).\n\n"
        "2. `speak_text`: văn bản để đọc thuyết minh.\n"
        "   - Đọc rõ ràng, trung tính, dễ nghe. Giữ chữ hoa đầu câu.\n"
        + _OMNIVOICE_NAME_RULE
        + "   - Chuyển số, ký hiệu, đơn vị thành chữ (15 km -> mười lăm ki lô mét, 80% -> tám mươi phần trăm).\n"
        "   - Dấu câu nhẹ nhàng: dùng '!' tiết chế (chỉ khi thật sự cần), không dùng nhiều dấu '!' liền nhau.\n"
        "   - Không chèn ngoặc vuông, nhãn hay ghi chú nào.\n"
        "   - Đọc vừa trong `duration_sec` (tối đa khoảng `max_syllables` âm tiết). Câu ĐÃ VỪA thì giữ nguyên lời gốc, "
        "KHÔNG rút gọn. Chỉ câu vượt `max_syllables` mới rút gọn: bỏ từ đệm, từ lặp; TUYỆT ĐỐI giữ từ phủ định "
        "(không, chưa, chẳng, đừng), tên riêng, chủ ngữ, con số và ý chính để không đổi nghĩa.\n"
        "   - Câu có 2 người nói ('- Cẩn thận! - Tôi biết rồi.'): nối 2 lượt bằng ' ... '.\n\n"
        + gender_rule
        + f"{'4' if dual else '3'}. `pace`: very_slow | slow | normal | fast | very_fast (câu nhiều chữ trong thời lượng ngắn dùng fast). "
        "`pause_before_ms`: 0-1500, mặc định 0.\n\n"
        "ĐẦU RA: DUY NHẤT một mảng JSON, mỗi phần tử: "
        '{"id": <int>, "display_text": "...", "speak_text": "...", ' + gender_field + '"pace": "<pace>", "pause_before_ms": <int>}. '
        "Không giải thích thêm."
    )


async def direct_narration_with_gemini(
    cues: list[SubtitleCue],
    api_base_url: str,
    api_key: str,
    *,
    mode: str = "dual",
    narrator_male: str = DEFAULT_NARRATORS["male"],
    narrator_female: str = DEFAULT_NARRATORS["female"],
    narrator_single: str = DEFAULT_NARRATORS["female"],
    model: str = "gemini-3.8-flash-high",
    english_cues: list[SubtitleCue] | None = None,
    sdh_cues: list[Any] | None = None,
    batch_size: int = 30,
    sdh_reliable: bool = True,
) -> list[SubtitleCue]:
    """Đạo diễn Gemini cho chế độ thuyết minh: chỉ viết lời đọc gọn + giới tính người nói (2 giọng). Không phân vai."""
    from collections import Counter

    dual = mode != "single"
    url = api_base_url.strip()
    if not url.endswith("/chat/completions"):
        url = url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"}
    system_prompt = _narration_system_prompt(dual)
    en = english_cues or []
    sdh = list(sdh_cues or [])
    sem = asyncio.Semaphore(5)

    def payload_for(c: SubtitleCue) -> dict[str, Any]:
        item: dict[str, Any] = {
            "id": c.index,
            "duration_sec": round((c.slot_max_ms or c.duration_ms) / 1000.0, 2),
            "max_syllables": max(3, int((c.slot_max_ms or c.duration_ms) / 1000.0 * 4.0)),
            "text_vi": c.text,
            "text_en": next((e.text for e in en if abs(e.start_ms - c.start_ms) < 1500), ""),
        }
        if dual:
            parts = []
            for s in sdh:
                if max(s.start_ms, c.start_ms - 600) <= min(s.end_ms, c.end_ms + 600):
                    tag = getattr(s, "speaker_tag", "") or ""
                    parts.append(f"[{tag}]: {s.text}" if tag else s.text)
            item["sdh_context"] = " | ".join(dict.fromkeys(parts))
        return item

    async def run_batch(client: httpx.AsyncClient, batch: list[SubtitleCue]) -> dict[int, dict]:
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps([payload_for(c) for c in batch], ensure_ascii=False)},
            ],
            "temperature": 0.2,
        }
        async with sem:
            for attempt in range(2):
                try:
                    resp = await client.post(url, headers=headers, json=body)
                    resp.raise_for_status()
                    raw = resp.json()["choices"][0]["message"]["content"].strip()
                    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        return {int(x["id"]): x for x in parsed if isinstance(x, dict) and "id" in x}
                    return {}
                except Exception:  # noqa: BLE001
                    if attempt == 0:
                        await asyncio.sleep(1.0)
        return {}

    batches = [cues[i : i + batch_size] for i in range(0, len(cues), batch_size)]
    by_id: dict[int, dict] = {}
    async with httpx.AsyncClient(timeout=120.0) as client:
        for result in await asyncio.gather(*(run_batch(client, b) for b in batches)):
            by_id.update(result)

    out: list[SubtitleCue] = []
    for cue in cues:
        c = cue.model_copy()
        entry = by_id.get(cue.index)
        if entry:
            c.text = clean_dialogue_turn_text(str(entry.get("display_text") or c.text).strip())
            raw_spk = str(entry.get("speak_text") or c.text).strip()
            no_tags = re.sub(r"\s{2,}", " ", re.sub(r"\[[^\]]*\]", " ", raw_spk)).strip()
            c.speak_text = clean_dialogue_turn_text(no_tags or raw_spk)
            if dual and str(entry.get("gender") or "").strip().lower() in ("male", "female"):
                c.gender = str(entry["gender"]).strip().lower()
            pace = str(entry.get("pace") or "").strip().lower().replace(" ", "_")
            c.pace = pace if pace in _ACTING_PACES else "normal"
            c.pause_before_ms = int(_clamp_float(entry.get("pause_before_ms"), 0, 1500, 0))
        else:
            c.speak_text = c.text
        out.append(c)

    # Cùng 1 thẻ người nói SDH đáng tin -> cùng giới tính (đa số), tránh nhảy giọng nam/nữ của cùng 1 nhân vật
    if dual and sdh_reliable and sdh:
        tags = _reliable_sdh_tags(out, sdh)
        groups: dict[str, list[SubtitleCue]] = {}
        for c in out:
            if tags.get(c.index):
                groups.setdefault(tags[c.index], []).append(c)
        for members in groups.values():
            if len(members) >= 3:
                g, n = Counter(m.gender for m in members).most_common(1)[0]
                if g in ("male", "female") and n / len(members) >= 0.6:
                    for m in members:
                        m.gender = g
    return apply_narration_voices(out, mode, narrator_male, narrator_female, narrator_single)
