"""Phân vai thủ công (tab 7): chọn SDH nhiều tên nhất từ nguồn free, thống kê, Gemini đoán người nói cho câu không tên."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pysubs2

from thuyet_minh.models import JobCreateRequest, SubtitleCandidate
from thuyet_minh.sdh_matcher import (
    SDHCue,
    is_sound_effect_tag,
    parse_sdh_cues,
)
from thuyet_minh.srt_utils import _is_delivery_tag, _norm_speaker_tag

logger = logging.getLogger(__name__)

# Gemini chắc từ mức này trở lên thì gán luôn, thấp hơn thì để người quản lý quyết
CONFIDENT = 0.85
_FREE_SOURCES = ("subsource", "subdl")  # không giới hạn lượt tải; OpenSubtitles chỉ 20 sub/ngày nên không quét
_MAX_FREE_PROBES = 12
_LEAD_TAG_RE = re.compile(r"^[-\s]*(?:[\[\(][^\]\)]+[\]\)]|[A-Za-z0-9][A-Za-z0-9\s.'-]{1,20}:)\s*")


def is_speaker_name(cue: SDHCue) -> bool:
    """Thẻ SDH là tên người nói, không phải hiệu ứng/cách nói ([Coughs], [Gate opens], [French accent]).

    shortcut: đoán theo hình dạng (mỗi từ viết hoa đầu, sau thẻ còn lời thoại), tên viết thường như 'man on radio' bị bỏ;
    nâng cấp khi cần thì dùng LLM lọc danh sách tên.
    """
    name = cue.character or ""
    norm = _norm_speaker_tag(name)
    if not norm or cue.is_sound_effect or name in {"Người dẫn truyện", "UNKNOWN"}:
        return False
    if is_sound_effect_tag(name) or _is_delivery_tag(norm):
        return False
    if not all(w[:1].isupper() or not w[:1].isalpha() for w in name.split()):
        return False
    return any(ch.isalpha() for ch in spoken_text(cue))


def spoken_text(cue: SDHCue) -> str:
    """Lời thoại sau khi bỏ thẻ tên/hiệu ứng ở đầu câu và thẻ định dạng."""
    text = re.sub(r"<[^>]+>|\{[^}]+\}", "", cue.text)
    return _LEAD_TAG_RE.sub("", text, count=1).strip()


def _is_dialogue(cue: SDHCue) -> bool:
    return not cue.is_sound_effect and any(ch.isalpha() for ch in re.sub(r"\[[^\]]*\]|\([^)]*\)", "", spoken_text(cue)))


def _is_free(c: SubtitleCandidate) -> bool:
    return any(k in f"{c.id} {c.url}".lower() for k in _FREE_SOURCES)


async def pick_richest_free_sdh(
    req: JobCreateRequest,
    candidates: list[SubtitleCandidate],
    download: Callable[[str], Awaitable[str]],
    is_valid: Callable[[str], bool],
) -> tuple[list[SDHCue], str, SubtitleCandidate, int, list[dict[str, Any]]] | None:
    """Tải song song MỌI bản tiếng Anh của SubSource/SubDL, chọn bản có nhiều câu có tên người nói THẬT nhất.

    Không dùng `score_sdh_quality`: nó đếm cả thẻ hiệu ứng ([bleep], [watch beeps]) là tên.
    """
    free = [c for c in candidates if c.lang.lower() in {"eng", "en", "english"} and _is_free(c)]
    free = list({c.url: c for c in free}.values())[:_MAX_FREE_PROBES]
    gate = asyncio.Semaphore(4)

    async def probe(c: SubtitleCandidate):
        async with gate:
            try:
                text = await download(c.url)
            except Exception as exc:  # noqa: BLE001 - 1 nguồn lỗi không làm hỏng cả danh sách
                logger.info("Bỏ qua SDH %s: %s", c.id, exc)
                return None
        if not is_valid(text):
            return None
        cues = parse_sdh_cues(text)
        named = [q.character for q in cues if q.speaker_tag and is_speaker_name(q)]
        return (cues, text, c, len(named), len(set(named))) if cues else None

    results = [r for r in await asyncio.gather(*(probe(c) for c in free)) if r]
    if not results:
        return None
    probed = [{"label": r[2].label or r[2].id, "named": r[3], "names": r[4]} for r in results]
    best = max(results, key=lambda r: (r[3], r[4]))
    return (*best[:4], sorted(probed, key=lambda p: -p["named"]))


def summarize(cues: list[SDHCue]) -> dict[str, Any]:
    """Nhân vật (theo thẻ tên thật), số câu có tên, và danh sách câu thoại chưa rõ người nói."""
    chars: dict[str, dict[str, Any]] = {}
    unnamed: list[dict[str, Any]] = []
    named = effects = 0
    for c in cues:
        if c.speaker_tag and is_speaker_name(c):
            named += 1
            ch = chars.setdefault(c.character, {"name": c.character, "gender": c.gender or "", "lines": 0, "samples": []})
            ch["lines"] += 1
            ch["gender"] = ch["gender"] or c.gender or ""
            if len(ch["samples"]) < 3 and len(spoken_text(c)) > 12:
                ch["samples"].append(spoken_text(c))
        elif _is_dialogue(c):
            unnamed.append({"i": c.index, "start_ms": c.start_ms, "text": spoken_text(c)})
        else:
            effects += 1
    return {
        "characters": sorted(chars.values(), key=lambda ch: -ch["lines"]),
        "named_lines": named,
        "unnamed_lines": unnamed,
        "effect_lines": effects,
    }


def tag_sdh_text(sdh_text: str, speakers: dict[int, str]) -> str:
    """Gắn '[Tên] ' vào đầu các câu SDH (đánh số giống `parse_sdh_cues`) để pipeline coi như SDH có tên."""
    if not speakers:
        return sdh_text
    speakers = {int(k): v for k, v in speakers.items()}  # khóa JSON là chuỗi
    subs = pysubs2.SSAFile.from_string(sdh_text)
    n = 0
    for event in subs:
        if event.is_comment:
            continue
        raw = event.text.replace(r"\N", "\n").replace(r"\n", "\n")
        if not any(line.strip() for line in raw.splitlines()):
            continue
        n += 1
        name = (speakers.get(n) or "").strip().replace("]", "").replace("[", "")
        if name:
            event.text = f"[{name}] {event.text}"
    return subs.to_string("srt")


def _guess_prompt(title: str, names: list[str], window: list[SDHCue], targets: set[int]) -> str:
    lines = []
    for c in window:
        if c.speaker_tag and is_speaker_name(c):
            lines.append(f"{c.index} | {c.character}: {spoken_text(c)}")
        elif c.index in targets:
            lines.append(f"{c.index} | ???: {spoken_text(c)}")
        elif _is_dialogue(c):
            lines.append(f"{c.index} | (không cần đoán): {spoken_text(c)}")
    return (
        f"Phim: {title}\n"
        f"Danh sách nhân vật: {', '.join(names)}\n\n"
        "Dưới đây là phụ đề tiếng Anh theo thứ tự thời gian, dạng `số | người nói: lời thoại`. "
        "Hãy đoán người nói cho từng câu `???`.\n"
        "Quy tắc:\n"
        "- Chỉ chọn tên trong danh sách nhân vật, hoặc null nếu là người khác/không đoán được.\n"
        "- Tên được gọi trong câu thường là NGƯỜI NGHE, không phải người nói.\n"
        "- Hội thoại 2 người thường luân phiên; một người có thể nói nhiều câu liên tiếp.\n"
        "- `confidence` 0.0-1.0: chỉ cho >= 0.85 khi gần như chắc chắn (nội dung, xưng hô, mạch thoại khớp rõ).\n"
        'Trả về DUY NHẤT JSON: {"assignments": [{"i": <số>, "speaker": "<tên>" hoặc null, "confidence": <số>}]}\n\n'
        + "\n".join(lines)
    )


async def guess_speakers(
    cues: list[SDHCue],
    names: list[str],
    title: str,
    api_base_url: str,
    api_key: str,
    model: str,
    chunk: int = 120,
) -> list[dict[str, Any]]:
    """Gemini đoán người nói cho các câu chưa rõ tên, theo từng đoạn có ngữ cảnh 15 câu trước/sau."""
    if not api_key.strip() or not api_base_url.strip():
        raise RuntimeError("Chưa cấu hình LLM API (URL và khóa) trong tab Cài đặt.")
    url = api_base_url.strip()
    if not url.endswith("/chat/completions"):
        url = url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"}
    targets = [c.index for c in cues if not (c.speaker_tag and is_speaker_name(c)) and _is_dialogue(c)]
    valid = {n.lower(): n for n in names}
    pos = {c.index: k for k, c in enumerate(cues)}
    gate = asyncio.Semaphore(3)

    async def run(batch: list[int]) -> list[dict[str, Any]]:
        lo, hi = max(0, pos[batch[0]] - 15), pos[batch[-1]] + 16
        prompt = _guess_prompt(title, names, cues[lo:hi], set(batch))
        async with gate, httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                url,
                headers=headers,
                json={"model": model, "temperature": 0.1, "messages": [
                    {"role": "system", "content": "Bạn là biên tập viên phụ đề phim. Luôn trả về duy nhất JSON hợp lệ."},
                    {"role": "user", "content": prompt},
                ]},
            )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        out = []
        wanted = set(batch)
        for a in json.loads(raw).get("assignments", []):
            try:
                i, conf = int(a.get("i")), float(a.get("confidence") or 0)
            except (TypeError, ValueError):
                continue
            speaker = valid.get(str(a.get("speaker") or "").strip().lower())
            if i in wanted:
                out.append({"i": i, "speaker": speaker, "confidence": round(min(1.0, max(0.0, conf)), 2) if speaker else 0.0})
        return out

    batches = [targets[k : k + chunk] for k in range(0, len(targets), chunk)]
    results = await asyncio.gather(*(run(b) for b in batches), return_exceptions=True)
    guesses: dict[int, dict[str, Any]] = {}
    for r in results:
        if isinstance(r, BaseException):
            logger.warning("Gemini đoán người nói lỗi 1 đoạn: %s", r)
            continue
        guesses.update({g["i"]: g for g in r})
    if batches and not guesses:
        raise RuntimeError("Gemini không trả lời được (lỗi mạng hoặc JSON).")
    # Câu Gemini bỏ sót vẫn trả về để người quản lý thấy
    return [guesses.get(i, {"i": i, "speaker": None, "confidence": 0.0}) for i in targets]
