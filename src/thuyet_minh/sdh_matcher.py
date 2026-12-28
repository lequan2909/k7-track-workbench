"""SDH (Subtitles for the Deaf and Hard of Hearing) speaker extraction and alignment.

Extracts character names, speaker tags, and gender classifications from English SDH/HI
subtitles, then projects them onto Vietnamese subtitle cues via temporal alignment.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import pysubs2

from thuyet_minh.models import SubtitleCue

# Sound effects to ignore (not speaker names)
SOUND_EFFECT_PATTERNS = {
    "music playing", "theme music", "ominous music", "dramatic music", "upbeat music",
    "suspenseful music", "synth music", "tense music", "melancholy music", "eerie music",
    "music fades", "music swells", "beeping", "explosion", "explosions", "gunfire", "gunshots",
    "screaming", "crying", "groaning", "panting", "sighing", "grunting", "coughing",
    "laughter", "laughing", "chuckles", "applause", "cheering", "whooping", "bellowing",
    "clatter", "dishes clatter", "engine roaring", "machine whirring", "alarm blaring",
    "static", "whispering", "breathes heavily", "sniffs", "groans", "gasps", "yells",
    "indistinct chattering", "foreign language", "speaks in foreign language",
    "speaking foreign language", "both yelling", "all laughing", "group laughs",
    "clicking", "mine clicking", "camera shutter clicking", "shutter clicking",
}


def is_sound_effect_tag(tag: str) -> bool:
    """Check if a bracketed tag represents a sound effect/music/action instead of a speaker name."""
    clean = re.sub(r"[\[\]\(\):]", "", tag).strip().lower()
    if not clean:
        return True

    # Check explicitly defined patterns
    if any(fx in clean for fx in SOUND_EFFECT_PATTERNS):
        return True

    # Comma separation usually means list of actions e.g. [screaming, gasping]
    if "," in clean:
        return True

    words = clean.split()
    # Check common sound effect keywords
    sound_nouns = {
        "music", "theme", "song", "melody", "tune", "beat", "applause", "laughter", "chuckle",
        "chuckles", "snicker", "snickers", "gasp", "gasps", "grunt", "grunts", "sigh", "sighs",
        "groan", "groans", "scream", "screams", "yell", "yells", "shriek", "shrieks", "cheer",
        "cheers", "gunfire", "gunshot", "gunshots", "blast", "bang", "boom", "crash", "crashes",
        "thud", "thuds", "smash", "clank", "clanks", "clang", "clangs", "clatter", "rattle",
        "rattles", "whimper", "whimpers", "knock", "knocks", "growl", "growls", "yawn", "yawns",
        "pant", "pants", "snort", "snorts", "sob", "sobs", "bark", "barks", "meow", "meows",
        "chirp", "chirps", "creak", "creaks", "splash", "splashes", "slam", "slams", "click",
        "clicks", "beep", "beeps", "buzz", "buzzes", "snore", "snores", "hum", "hums",
        "giggle", "giggles", "mumble", "mumbles", "mutter", "mutters", "scoff", "scoffs",
        "cough", "coughs", "thunder", "thunderclap", "lightning", "alarm", "siren", "sirens",
        "bell", "chime", "ring", "rings", "ringing", "static", "silence", "sound", "sounds",
        "noise", "noises", "shutter", "footsteps", "explosion", "explosions", "clicking",
        "screaming", "crying", "whispering", "whistle", "whispers", "panting", "sniffs",
        "engine", "machine",
    }
    if any(w in sound_nouns for w in words):
        return True

    # Gerund ending in 'ing' with typical sound words
    return bool(any(w.endswith("ing") and len(w) > 4 and w not in {"king", "ring", "wing", "fling", "ling"} for w in words))

# Explicit female keywords (check female FIRST to avoid 'woman' matching 'man')
FEMALE_KEYWORDS = [
    r"\bwoman\b", r"\bfemale\b", r"\bmother\b", r"\bmom\b", r"\bgirl\b", r"\bsister\b",
    r"\bdaughter\b", r"\bwife\b", r"\bmrs\b", r"\bms\b", r"\bmiss\b", r"\blady\b",
    r"\bqueen\b", r"\bfemale worker\b", r"\bfemale pilot\b", r"\bwaitress\b", r"\bprincess\b",
    r"\bcomputer\b", r"\bai\b", r"\bsystem\b", r"\bhostess\b", r"\bactress\b", r"\bheroine\b",
    r"\bnun\b", r"\baunt\b", r"\bniece\b", r"\bgrandma\b", r"\bgrandmother\b",
    r"\brobot 1\b", r"\b11-45-g\b", r"\bfemale robot\b",
]

# Explicit male keywords
MALE_KEYWORDS = [
    r"\bman\b", r"\bmale\b", r"\bfather\b", r"\bdad\b", r"\bboy\b", r"\bbrother\b",
    r"\bson\b", r"\bhusband\b", r"\bmr\b", r"\blord\b", r"\bking\b", r"\bguy\b",
    r"\bmale worker\b", r"\bmale pilot\b", r"\bwaiter\b", r"\bprince\b", r"\bgentleman\b",
    r"\bpoliceman\b", r"\bactor\b", r"\bhero\b", r"\bpriest\b", r"\buncle\b", r"\bnephew\b",
    r"\bgrandpa\b", r"\bgrandfather\b", r"\bcommander\b",
    r"\brobot 2\b", r"\bx-?bot(\s*4000)?\b", r"\bk-vrc\b", r"\bcat\b",
    r"\bnarrator\b", r"\bvoiceover\b",
]

COMMON_MALE_NAMES = {
    "terence", "sedgewick", "fletcher", "logan", "zima", "yan", "bob", "john",
    "michael", "david", "james", "robert", "william", "richard", "joseph", "thomas",
    "charles", "christopher", "daniel", "matthew", "anthony", "mark", "donald", "steven",
    "paul", "andrew", "joshua", "kenneth", "kevin", "brian", "george", "edward", "ronald",
    "timothy", "jason", "jeffrey", "ryan", "jacob", "gary", "nicholas", "eric", "jonathan",
    "stephen", "larry", "justin", "scott", "brandon", "benjamin", "samuel", "gregory",
    "alexander", "patrick", "frank", "raymond", "jack", "dennis", "jerry", "tyler", "aaron",
    "jose", "adam", "nathan", "henry", "douglas", "zachary", "peter", "kyle", "walter",
    "ethan", "jeremy", "harold", "keith", "christian", "roger", "noah", "gerald", "carl",
    "terry", "sean", "austin", "arthur", "lawrence", "jesse", "dylan", "bryan", "joe",
    "jordan", "billy", "albert", "bruce", "willie", "gabriel", "alan", "juan",
    "wayne", "roy", "ralph", "randy", "eugene", "vincent", "russell", "louis", "philip",
}

COMMON_FEMALE_NAMES = {
    "claire", "pressima", "mary", "patricia", "jennifer", "linda", "elizabeth", "barbara",
    "susan", "jessica", "sarah", "karen", "nancy", "lisa", "margaret", "betty", "sandra",
    "ashley", "dorothy", "kimberly", "emily", "donna", "michelle", "carol", "amanda",
    "melissa", "deborah", "stephanie", "rebecca", "sharon", "laura", "cynthia", "kathleen",
    "amy", "shirley", "angela", "helen", "anna", "brenda", "pamela", "nicole", "samantha",
    "katherine", "christine", "debra", "rachel", "carolyn", "janet", "maria", "heather",
    "diane", "virginia", "julie", "joyce", "victoria", "olivia", "kelly", "christina",
    "lauren", "joan", "evelyn", "judith", "megan", "cheryl", "andrea", "hannah", "martha",
    "jacqueline", "frances", "gloria", "ann", "teresa", "kathryn", "sara", "janice", "jean",
    "alice", "madison", "doris", "abigail", "julia", "judy", "grace", "denise", "amber",
    "marilyn", "beverly", "danielle", "theresa", "sophia", "marie", "diana", "brittany",
    "natalie", "isabella", "charlotte", "rose", "kayla", "alexis", "lori",
    "skye", "goodway", "katie", "caper", "liberty", "sweetie", "ella", "coral",
}


@dataclass
class SDHCue:
    """An English subtitle cue parsed from an SDH/HI track."""

    index: int
    start_ms: int
    end_ms: int
    text: str
    speaker_tag: str = ""
    character: str = ""
    gender: str = ""  # "male", "female", or ""
    is_italic: bool = False
    is_sound_effect: bool = False


def _classify_gender_from_tag(tag: str) -> str:
    """Classify gender from speaker tag string like 'man', 'female pilot', 'Terence'."""
    clean = re.sub(r"[\[\]\(\):]", "", tag).strip().lower()
    if not clean:
        return ""

    # Always check female first to prevent 'woman' matching 'man'
    for pat in FEMALE_KEYWORDS:
        if re.search(pat, clean):
            return "female"

    for pat in MALE_KEYWORDS:
        if re.search(pat, clean):
            return "male"

    # Check words against name dictionary
    words = clean.split()
    for w in words:
        if w in COMMON_FEMALE_NAMES:
            return "female"
        if w in COMMON_MALE_NAMES:
            return "male"

    return ""


def parse_sdh_cues(sdh_srt_text: str) -> list[SDHCue]:
    """Parse raw SDH/HI SRT text and extract speaker tags, gender, and italic styling."""
    subs = pysubs2.SSAFile.from_string(sdh_srt_text)
    results: list[SDHCue] = []

    last_speaker = ""
    last_gender = ""

    for event in subs:
        if event.is_comment:
            continue
        raw_text = event.text.replace(r"\N", "\n").replace(r"\n", "\n")
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if not lines:
            continue
        full_text = " ".join(lines)

        is_italic = (r"{\i1}" in full_text) or ("<i>" in full_text.lower()) or ("<em>" in full_text.lower())

        # Check if entire cue is just sound effect like [theme music playing]
        clean_full = re.sub(r"<[^>]+>|\{[^\}]+\}", "", full_text).strip()
        is_fx = False
        bracket_match = re.fullmatch(r"\[([^\]]+)\]", clean_full)
        if bracket_match:
            inner = bracket_match.group(1).lower().strip()
            if is_sound_effect_tag(inner):
                is_fx = True

        speaker_tag = ""
        character = ""
        gender = ""

        # Search for speaker tags: [Name], (Name), or NAME: at start of line
        for line in lines:
            clean_line = re.sub(r"<[^>]+>|\{[^\}]+\}", "", line).strip()
            # Pattern 1: scan all [Tag] / (Tag) on line so leading SFX like `- [Tofu chuckles] - [Kasumi] Hi` still finds `Kasumi`
            for tag_m in re.finditer(r"[\[\(]([^\]\)]+)[\]\)]", clean_line):
                raw_tag = tag_m.group(1).strip()
                if not is_sound_effect_tag(raw_tag):
                    speaker_tag = raw_tag
                    character = re.sub(r"(over radio|on radio|over speaker|voice)", "", raw_tag, flags=re.IGNORECASE).strip()
                    gender = _classify_gender_from_tag(raw_tag)
                    break
            if character:
                break

            # Pattern 2: NAME: text
            colon_m = re.search(r"^[-\s]*([A-Za-z0-9][A-Za-z0-9\s.'-]{1,20}):\s", clean_line)
            if colon_m:
                raw_tag = colon_m.group(1).strip()
                if not is_sound_effect_tag(raw_tag):
                    speaker_tag = raw_tag
                    character = raw_tag
                    gender = _classify_gender_from_tag(raw_tag)
                    break

        if character:
            last_speaker = character
        if gender:
            last_gender = gender

        # If cue is italic and follows an off-screen/computer persona
        if is_italic and not gender and last_gender:
            character = last_speaker
            gender = last_gender

        results.append(
            SDHCue(
                index=len(results) + 1,
                start_ms=max(0, int(event.start)),
                end_ms=max(int(event.start) + 200, int(event.end)),
                text=full_text,
                speaker_tag=speaker_tag,
                character=character,
                gender=gender,
                is_italic=is_italic,
                is_sound_effect=is_fx,
            )
        )

    return results


def match_sdh_to_vietnamese_cues(
    vi_cues: Sequence[SubtitleCue],
    sdh_cues: Sequence[SDHCue],
    default_lead_gender: str = "male",
) -> list[SubtitleCue]:
    """Align SDH speaker and gender tags onto Vietnamese subtitle cues based on timestamp overlap."""
    updated_cues: list[SubtitleCue] = []
    active_sdh = [c for c in sdh_cues if not c.is_sound_effect]

    last_known_character = ""
    last_known_gender = ""
    last_known_end_ms = 0

    for vi in vi_cues:
        v_st = vi.start_ms
        v_en = vi.end_ms
        vi_is_italic = ("<i>" in vi.text.lower()) or ("<em>" in vi.text.lower())

        best_sdh: SDHCue | None = None
        best_overlap = 0

        for sdh in active_sdh:
            s_st = sdh.start_ms
            s_en = sdh.end_ms
            overlap = max(0, min(v_en, s_en) - max(v_st, s_st))
            if overlap > best_overlap:
                best_overlap = overlap
                best_sdh = sdh

        char = ""
        gender = ""

        if best_sdh and best_overlap > 0:
            if best_sdh.character:
                char = best_sdh.character
            if best_sdh.gender:
                gender = best_sdh.gender
            # If SDH was italic or Vietnamese is italic, prefer off-screen/computer persona
            if (best_sdh.is_italic or vi_is_italic) and not gender and "computer" in last_known_character.lower():
                char = last_known_character
                gender = "female"

        # Continuity cho thông báo hệ thống / máy tính tiếp nối
        is_dialogue_switch = vi.text.strip().startswith(("-", "–", "—"))
        if not char and last_known_character and "computer" in last_known_character.lower() and (v_st - last_known_end_ms) < 2500 and not is_dialogue_switch:
            char = last_known_character
            gender = last_known_gender

        # Lưu ý: TUYỆT ĐỐI KHÔNG tự tiện gán "Người dẫn truyện" cho câu thoại không có thẻ tên.
        # Để char="" và speaker_id="" để Gemini Voice Director dùng ngữ cảnh đối thoại phân vai chính xác.
        if char and not gender:
            gender = default_lead_gender

        if not gender:
            gender = default_lead_gender

        if char:
            last_known_character = char
            last_known_gender = gender
        last_known_end_ms = v_en

        new_cue = vi.model_copy(
            update={
                "character": char,
                "gender": gender,
                "speaker_id": char or (f"SPK_{gender.upper()}" if gender else ""),
            }
        )
        updated_cues.append(new_cue)

    return updated_cues


_SINGING_NOTE_RE = re.compile(r"[♪♫♩♬🎵🎶]")
_SINGING_TAG_RE = re.compile(r"[\[\(]\s*(?:singing|hát|ca\s*hát|song\s*playing|theme\s*song)\b[^\]\)]{0,40}[\]\)]", re.IGNORECASE)


def is_singing_cue_text(text: str) -> bool:
    """Return True if a reference subtitle cue clearly represents singing/lyrics."""
    if not text:
        return False
    clean = re.sub(r"<[^>]+>|\{[^\}]+\}", "", text).replace("\\N", "\n").replace("\\n", "\n").strip()
    if not clean:
        return False
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if not lines:
        return False
    # Bắt nốt nhạc ở đầu/cuối dòng (kể cả phụ đề 2 dòng) hoặc >= 2 nốt nhạc trong cue
    if len(_SINGING_NOTE_RE.findall(clean)) >= 2:
        return True
    if any(re.match(r"^[♪♫♩♬🎵🎶]", ln) or re.search(r"[♪♫♩♬🎵🎶]$", ln) for ln in lines):
        return True
    # Bắt tag [singing] / (singing) / [hát] ở đầu cue (vd: "[singing] Happy birthday...")
    if re.match(r"^[-\s]*[\[\(]\s*(?:singing|hát|ca\s*hát)\b[^\]\)]{0,40}[\]\)]", lines[0], re.IGNORECASE):
        return True
    return bool(_SINGING_TAG_RE.fullmatch(clean))


def filter_singing_cues_from_reference(
    cues: Sequence[SubtitleCue],
    ref_cues: Sequence[SDHCue | SubtitleCue],
    *,
    min_overlap_ratio: float = 0.60,
    max_drop_ratio: float = 0.40,
) -> tuple[list[SubtitleCue], int]:
    """Loại bỏ cue tiếng Việt trùng khớp mốc thời gian với cue hát (♪/♫/[singing]) trong phụ đề SDH/EN.

    Chốt an toàn: nếu tỷ lệ bị loại vượt quá `max_drop_ratio` (mặc định 40%) thì giữ nguyên toàn bộ.
    """
    if not cues or not ref_cues:
        return list(cues), 0

    singing_spans: list[tuple[int, int]] = [
        (r.start_ms, r.end_ms)
        for r in ref_cues
        if r.end_ms > r.start_ms and is_singing_cue_text(r.text)
    ]
    if not singing_spans:
        return list(cues), 0

    kept: list[SubtitleCue] = []
    dropped = 0
    for c in cues:
        dur = max(1, c.end_ms - c.start_ms)
        # Gộp phần chồng lấn (tránh cộng trùng khi nhiều ref_cue chồng nhau)
        overlaps: list[tuple[int, int]] = []
        for s_st, s_en in singing_spans:
            ov_st = max(c.start_ms, s_st)
            ov_en = min(c.end_ms, s_en)
            if ov_en > ov_st:
                overlaps.append((ov_st, ov_en))
        if overlaps:
            overlaps.sort()
            merged_ms = 0
            cur_st, cur_en = overlaps[0]
            for ov_st, ov_en in overlaps[1:]:
                if ov_st <= cur_en:
                    cur_en = max(cur_en, ov_en)
                else:
                    merged_ms += cur_en - cur_st
                    cur_st, cur_en = ov_st, ov_en
            merged_ms += cur_en - cur_st
            if merged_ms / dur >= min_overlap_ratio:
                dropped += 1
                continue
        kept.append(c)

    if dropped == 0 or not kept or (dropped / len(cues)) > max_drop_ratio:
        return list(cues), 0

    reindexed = [c.model_copy(update={"index": i + 1}) for i, c in enumerate(kept)]
    return reindexed, dropped



@dataclass
class SDHQuality:
    """Chất lượng 1 phụ đề SDH cho việc phân vai."""

    total_cues: int
    named_cues: int  # câu có thẻ tên người nói cụ thể (không phải hiệu ứng, mô tả cách nói, tên chung chung)
    tagged_cues: int  # câu có thẻ người nói bất kỳ (kể cả MAN, ROBOT 1...)
    distinct_names: int
    coverage: float  # tỉ lệ câu thoại có thẻ người nói

    @property
    def score(self) -> float:
        return self.named_cues + 0.5 * (self.tagged_cues - self.named_cues) + 3 * self.distinct_names + 20 * self.coverage

    @property
    def is_excellent(self) -> bool:
        """Đủ tốt để dừng dò thêm ứng viên (tiết kiệm request)."""
        return (self.named_cues >= 15 and self.distinct_names >= 2) or (self.tagged_cues >= 15 and self.coverage >= 0.5)


def score_sdh_quality(cues: Sequence[SDHCue]) -> SDHQuality:
    """Chấm SDH theo tên người nói THẬT trong câu (`speaker_tag`), không đếm tên kế thừa từ câu in nghiêng."""
    from thuyet_minh.srt_utils import (
        _is_delivery_tag,
        _is_generic_speaker_tag,
        _norm_speaker_tag,
    )

    dialogue = [c for c in cues if not c.is_sound_effect]
    names: set[str] = set()
    named = tagged = 0
    for c in dialogue:
        raw = c.speaker_tag or ""
        norm = _norm_speaker_tag(raw)
        if not norm or is_sound_effect_tag(raw) or _is_delivery_tag(norm):
            continue
        tagged += 1
        if not _is_generic_speaker_tag(norm):
            named += 1
            names.add(norm)
    return SDHQuality(
        total_cues=len(dialogue),
        named_cues=named,
        tagged_cues=tagged,
        distinct_names=len(names),
        coverage=round(tagged / len(dialogue), 3) if dialogue else 0.0,
    )
