"""Ghi nhớ giọng nhân vật theo bộ phim (docs/SERIES_CAST.md).

Tập đầu chọn giọng (tự động hoặc tay), các tập sau dùng lại; chặn giọng trẻ em cho vai chính; báo cáo phân vai.
"""

from __future__ import annotations

import os
import re
import threading
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from thuyet_minh.models import SeriesCast, SeriesCharacter, SubtitleCue, utc_now_iso
from thuyet_minh.srt_utils import (
    _GENERIC_ROLE_NAMES_VI,
    _KNOWN_NARRATOR_NAMES,
    OMNIVOICE_CHILD_VOICES,
    VIENEU_CATALOG_IDS,
    VIENEU_NO_AUDIO,
    _custom_voice,
    _dynamic_ensemble_actors,
    _is_generic_speaker_tag,
    _match_bible_lock,
    narrator_voice_catalog,
    omnivoice_voice_gender,
)

SERIES_ID_RE = re.compile(r"^tt\d{5,10}$")
CHILD_VOICE_NAMES = {"tre_em_trai": "Bé trai", "tre_em_gai": "Bé gái"}
# Giọng thay thế khi vai chính bị gán giọng trẻ em (theo thứ tự ưu tiên)
GUARD_VOICES = {"male": ["orus"], "female": ["autonoe", "kore"]}
_SKIP_NAMES = {"người dẫn truyện", "unknown", ""}
# Tuổi trong bộ nhớ -> age_group của diễn viên ensemble
_ACTOR_AGE = {"child": "young_adult", "teen": "young_adult", "adult": "adult", "elder": "senior"}


# Bộ nhớ tách theo engine vì ID giọng khác nhau: v8 VieNeu (preset_vi_* / tên giọng gốc) và v9 OmniVoice
ENGINES = ("v8", "v9")
V8_CHILD_VOICES = {"preset_vi_child_boy": "male", "preset_vi_child_girl": "female", "preset_vi_child": "female"}


def engine_of(target_engine: str) -> str | None:
    """Nhãn engine của job -> khóa bộ nhớ; v8_dynamic (12 diễn viên động) chưa hỗ trợ nhớ giọng."""
    return {"vieneu": "v8", "voxcpm2": "v8", "omnivoice": "v9"}.get(target_engine)


_V8_EXCLUDED_CENTRAL_VOICES = frozenset({"quang sơn", "quang son", "ngọc trân", "ngoc tran"})

# 23 giọng gốc thật của VieNeu-TTS v3 Turbo (Bắc/Nam, bỏ 2 giọng miền Trung Quang Sơn & Ngọc Trân).
# Thứ tự ưu tiên: Đối thoại tự nhiên -> Tin tức / Phát thanh -> Kể chuyện / Đọc truyện.
V8_NATIVE_VOICE_PROFILES: dict[str, dict[str, str]] = {
    # --- NAM: Đối thoại tự nhiên (ưu tiên cho nhân vật hội thoại) ---
    "Hải Đăng": {
        "gender": "male",
        "region": "Bắc",
        "style": "Đối thoại tự nhiên",
        "summary": "Nam trẻ/trưởng thành, rõ chữ, linh hoạt - hợp vai chính năng động, hội thoại đời thường.",
    },
    "Quốc Tuấn": {
        "gender": "male",
        "region": "Bắc",
        "style": "Đối thoại tự nhiên",
        "summary": "Nam thanh niên tươi sáng, nhanh nhẹn - hợp bạn thân, thiếu niên, vai trẻ trung.",
    },
    "Phạm Tuyên": {
        "gender": "male",
        "region": "Bắc",
        "style": "Đối thoại tự nhiên",
        "summary": "Nam trưởng thành bình dị, gần gũi - hợp người bố, nhân viên, vai đời thường.",
    },
    "Xuân Vĩnh": {
        "gender": "male",
        "region": "Bắc",
        "style": "Đối thoại tự nhiên",
        "summary": "Nam điềm đạm, chắc chắn - hợp nhân vật chính trực, đồng đội, trưởng thành.",
    },
    "Adam bựa": {
        "gender": "male",
        "region": "Bắc",
        "style": "Đối thoại tự nhiên",
        "summary": "Nam cá tính, dí dỏm, hơi ngang tàng - hợp vai hài hước, lập dị, châm biếm.",
    },
    "Adam": {
        "gender": "male",
        "region": "Nam",
        "style": "Đối thoại tự nhiên",
        "summary": "Nam miền Nam phóng khoáng, tự nhiên - hợp vai thanh niên miền Nam, thoải mái.",
    },
    # --- NAM: Tin tức / Phát thanh ---
    "Minh Đức": {
        "gender": "male",
        "region": "Bắc",
        "style": "Tin tức / Phát thanh",
        "summary": "Nam chuẩn mực, dõng dạc, nghiêm túc - hợp MC, phát thanh viên, cảnh sát, chỉ huy.",
    },
    "Minh Triết": {
        "gender": "male",
        "region": "Nam",
        "style": "Tin tức / Phát thanh",
        "summary": "Nam miền Nam sắc nét, chững chạc - hợp biên tập viên, chuyên gia, lãnh đạo.",
    },
    # --- NAM: Kể chuyện / Đọc truyện ---
    "Thiện Minh": {
        "gender": "male",
        "region": "Bắc",
        "style": "Kể chuyện / Đọc truyện",
        "summary": "Nam trầm ấm, truyền cảm, nhịp chậm - ưu tiên người dẫn chuyện, lời tự sự.",
    },
    "Thiền Tâm Đức": {
        "gender": "male",
        "region": "Bắc",
        "style": "Kể chuyện / Đọc truyện",
        "summary": "Nam trầm sâu, chậm rãi, chiêm nghiệm - hợp ông lão, bậc thầy, dẫn chuyện cổ trang.",
    },
    "Thanh Bình": {
        "gender": "male",
        "region": "Bắc",
        "style": "Kể chuyện / Đọc truyện",
        "summary": "Nam ấm áp, êm tai, giàu cảm xúc - hợp dẫn chuyện tình cảm, hồi ức.",
    },
    "Thái Sơn": {
        "gender": "male",
        "region": "Nam",
        "style": "Kể chuyện / Đọc truyện",
        "summary": "Nam miền Nam trầm dày, uy lực - hợp vai trung niên, ông già, nhân vật quyền lực.",
    },
    "Đức Trí": {
        "gender": "male",
        "region": "Nam",
        "style": "Kể chuyện / Đọc truyện",
        "summary": "Nam miền Nam trầm sắc, kịch tính - hợp phản diện, thủ lĩnh, nhân vật bí ẩn.",
    },
    # --- NỮ: Đối thoại tự nhiên (ưu tiên cho nhân vật hội thoại) ---
    "Trúc Ly": {
        "gender": "female",
        "region": "Bắc",
        "style": "Đối thoại tự nhiên",
        "summary": "Nữ trẻ trung, tự nhiên, giàu sắc thái - hợp nữ chính, thiếu nữ, hội thoại nhanh.",
    },
    "Ngọc Huyền": {
        "gender": "female",
        "region": "Bắc",
        "style": "Đối thoại tự nhiên",
        "summary": "Nữ nhẹ nhàng, trong trẻo, dễ nghe - hợp cô gái dịu dàng, bạn gái, học sinh.",
    },
    "Đoan Trang": {
        "gender": "female",
        "region": "Bắc",
        "style": "Đối thoại tự nhiên",
        "summary": "Nữ trưởng thành sắc sảo, đĩnh đạc - hợp nữ cường, người mẹ, nhân vật quyết đoán.",
    },
    # --- NỮ: Tin tức / Phát thanh ---
    "Mai Anh": {
        "gender": "female",
        "region": "Bắc",
        "style": "Tin tức / Phát thanh",
        "summary": "Nữ chuẩn phát thanh, rõ ràng, tự tin - hợp nữ chính thông minh, MC, loa thông báo.",
    },
    "Thùy Dung": {
        "gender": "female",
        "region": "Nam",
        "style": "Tin tức / Phát thanh",
        "summary": "Nữ miền Nam sáng rõ, năng động - hợp phóng viên, đồng nghiệp, vai nữ hiện đại.",
    },
    # --- NỮ: Kể chuyện / Đọc truyện ---
    "Ngọc Linh": {
        "gender": "female",
        "region": "Bắc",
        "style": "Kể chuyện / Đọc truyện",
        "summary": "Nữ mềm mại, truyền cảm - hợp dẫn chuyện nữ, nhân vật tâm tình, dịu dàng.",
    },
    "Quỳnh Anh": {
        "gender": "female",
        "region": "Bắc",
        "style": "Kể chuyện / Đọc truyện",
        "summary": "Nữ trầm ấm, giàu cảm xúc - hợp đọc truyện, hồi ức, nhân vật nội tâm.",
    },
    "Thục Đoan": {
        "gender": "female",
        "region": "Nam",
        "style": "Kể chuyện / Đọc truyện",
        "summary": "Nữ miền Nam đằm thắm, chững chạc - hợp người mẹ, phụ nữ trung niên, dẫn chuyện.",
    },
    "Mỹ Duyên": {
        "gender": "female",
        "region": "Nam",
        "style": "Kể chuyện / Đọc truyện",
        "summary": "Nữ miền Nam ngọt ngào, truyền cảm - hợp đọc truyện tình cảm, nhân vật mềm mỏng.",
    },
    "Kim Thanh": {
        "gender": "female",
        "region": "Nam",
        "style": "Kể chuyện / Đọc truyện",
        "summary": "Nữ miền Nam sâu lắng, trầm nhẹ - hợp phụ nữ từng trải, bà cô, lời tự sự.",
    },
}


def v8_voice_catalog() -> dict[str, list[dict[str, Any]]]:
    """Giọng v8 theo giới tính: đưa 23 giọng gốc thật VieNeu-TTS v3 lên đầu, kèm phong cách & tóm tắt."""
    names = {a.voice_id.lower(): a.name for a in _dynamic_ensemble_actors()}
    out: dict[str, list[dict[str, Any]]] = {"male": [], "female": []}
    seen_low: set[str] = set()

    # 1. Đưa đúng 23 giọng gốc thật của VieNeu-TTS v3 Turbo lên đầu
    for vid, meta in V8_NATIVE_VOICE_PROFILES.items():
        seen_low.add(vid.lower())
        out[meta["gender"]].append(
            {
                "id": vid,
                "name": vid,
                "region": meta["region"],
                "style": meta["style"],
                "summary": meta["summary"],
                "is_native": True,
            }
        )

    # 2. Các giọng preset phụ / mở rộng phía sau (giữ tương thích ngược)
    for vid in dict.fromkeys((*VIENEU_CATALOG_IDS, "Đức Trí")):
        low = vid.lower()
        if low in seen_low or low in VIENEU_NO_AUDIO or low in _V8_EXCLUDED_CENTRAL_VOICES:
            continue
        seen_low.add(low)
        gender = "female" if omnivoice_voice_gender(vid) == "female" else "male"
        out[gender].append(
            {
                "id": vid,
                "name": _KNOWN_NARRATOR_NAMES.get(vid) or names.get(low, vid),
                "style": "Preset mở rộng",
                "summary": "",
                "is_native": False,
            }
        )
    return out


def canonical_v8_voice(voice_id: str) -> str | None:
    """ID giọng v8 đúng chính tả ('anh khôi' -> 'Anh Khôi'); không phải giọng v8 thì None."""
    vid = (voice_id or "").strip().lower()
    return next((v["id"] for vs in v8_voice_catalog().values() for v in vs if v["id"].lower() == vid), None)


def _v8_age(voice_id: str) -> str:
    vid = voice_id.lower()
    if vid in V8_CHILD_VOICES:
        return "child"  # không bao giờ cấp cho nhân vật người lớn
    return "senior" if "elder" in vid else ("young_adult" if vid == "preset_vi_dang_khuyet" else "adult")


def series_key(stremio_id: str | None) -> str | None:
    """'tt123456:1:3' -> 'tt123456'; không phải mã IMDb thì None (không ghi nhớ)."""
    key = str(stremio_id or "").split(":", 1)[0].strip()
    return key if SERIES_ID_RE.match(key) else None


def episode_key(stremio_id: str | None) -> str:
    """'tt123456:1:3' -> '1:3'; phim lẻ -> ''."""
    parts = str(stremio_id or "").split(":", 1)
    return parts[1] if len(parts) == 2 else ""


def is_generic_name(name: str) -> bool:
    n = re.sub(r"\s+", " ", str(name or "")).strip().lower()
    return n in _SKIP_NAMES or n in _GENERIC_ROLE_NAMES_VI or _is_generic_speaker_tag(n)


def is_child_voice(voice_id: str) -> bool:
    vid = (voice_id or "").strip().lower()
    return vid in OMNIVOICE_CHILD_VOICES or vid in V8_CHILD_VOICES


def valid_voice_id(voice_id: str, engine: str = "v9") -> bool:
    """Giọng hợp lệ. v9: 12 diễn viên, giọng trẻ em, hoặc giọng của tôi còn tồn tại. v8: giọng gốc VieNeu hoặc preset."""
    if engine == "v8":
        return canonical_v8_voice(voice_id) is not None
    vid = (voice_id or "").strip().lower()
    return (
        vid in OMNIVOICE_CHILD_VOICES
        or any(a.voice_id.lower() == vid for a in _dynamic_ensemble_actors())
        or _custom_voice(vid) is not None
    )


def voice_names(engine: str = "v9") -> dict[str, str]:
    if engine == "v8":
        return {v["id"]: v["name"] for vs in v8_voice_catalog().values() for v in vs}
    names = {v["id"]: v["name"] for vs in narrator_voice_catalog().values() for v in vs}
    return names | CHILD_VOICE_NAMES


class SeriesCastStore:
    """Lưu bộ nhớ giọng ở <root_dir>/<series_id>.json, ghi nguyên tử, có khóa luồng."""

    def __init__(self, root_dir: Path) -> None:
        self.root = Path(root_dir)
        self._lock = threading.Lock()

    def _path(self, series_id: str) -> Path:
        if not SERIES_ID_RE.match(series_id or ""):  # chống path traversal
            raise ValueError("Mã phim không hợp lệ (phải dạng tt + 5-10 chữ số).")
        return self.root / f"{series_id}.json"

    def get(self, series_id: str) -> SeriesCast | None:
        if not SERIES_ID_RE.match(series_id or ""):
            return None
        try:
            return SeriesCast.model_validate_json(self._path(series_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def save(self, cast: SeriesCast) -> SeriesCast:
        path = self._path(cast.series_id)
        cast.updated_at = utc_now_iso()
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self.root / f".{cast.series_id}.{uuid.uuid4().hex[:8]}.tmp"
            tmp.write_text(cast.model_dump_json(indent=2), encoding="utf-8")
            os.replace(tmp, path)
        return cast

    def list(self) -> list[dict[str, Any]]:
        out = []
        for f in sorted(self.root.glob("tt*.json")) if self.root.exists() else []:
            try:
                cast = self.get(f.stem)
            except ValueError:  # file hỏng: bỏ qua, không làm hỏng danh sách
                continue
            if cast is not None:
                out.append({
                    "series_id": cast.series_id,
                    "title": cast.title,
                    "characters": len(cast.characters),
                    "updated_at": cast.updated_at,
                })
        return sorted(out, key=lambda x: x["updated_at"], reverse=True)

    def delete(self, series_id: str) -> bool:
        path = self._path(series_id)
        with self._lock:
            existed = path.is_file()
            path.unlink(missing_ok=True)
        return existed


def _cast_lookup(cast: SeriesCast | None) -> dict[str, Any]:
    if cast is None:
        return {}
    return {
        k.strip().lower(): ch for ch in cast.characters for k in [ch.name, *ch.aliases] if k and k.strip()
    }


def match_series_character(name: str, cast: SeriesCast | None) -> SeriesCharacter | None:
    """Nhân vật đã nhớ khớp tên/biệt danh (cùng quy tắc khóa giọng của Director).

    Thêm chiều ngược: tên đã nhớ là phần ĐẦU của tên mới ('Grover' -> 'Grover Underwood'), duy nhất 1 nhân vật.
    Không khớp phần cuối ('Cha của Sokka' không phải Sokka) và không khớp sở hữu ("Percy's Mom").
    """
    lookup = _cast_lookup(cast)
    if not lookup or not name:
        return None
    hit = _match_bible_lock(name, lookup)
    if hit is not None:
        return hit  # type: ignore[return-value]
    n = re.sub(r"\s+", " ", re.sub(r"\(.*?\)", " ", name)).strip().lower()
    if not n or "'s " in n or is_generic_name(n):
        return None
    hits = {id(ch): ch for k, ch in lookup.items() if len(k) >= 4 and not is_generic_name(k) and n.startswith(k + " ")}
    return next(iter(hits.values())) if len(hits) == 1 else None


def _bible_entry(name: str, bible: dict[str, Any] | None) -> dict[str, Any] | None:
    lookup = {
        str(k).strip().lower(): c
        for c in (bible or {}).get("characters", [])
        for k in [c.get("name"), *(c.get("aliases") or [])]
        if str(k or "").strip()
    }
    return _match_bible_lock(name, lookup) if lookup and name else None


def _entry_voice(entry: dict[str, Any]) -> str:
    return str(entry.get("voice_preset_id") or entry.get("voice_actor") or "").strip().lower()


def _pick_free_voice(
    gender: str,
    want_age: str,
    taken: set[str],
    catalog: dict[str, list[dict[str, Any]]],
    ages: dict[str, str],
) -> str | None:
    free = [
        v["id"] for v in catalog.get(gender, [])
        if not v.get("custom") and v["id"].lower() not in taken and ages.get(v["id"].lower()) != "child"
    ]
    free.sort(key=lambda vid: ages.get(vid.lower()) != want_age)
    return free[0] if free else None


def _engine_catalog_and_ages(engine: str) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    if engine == "v8":
        catalog = v8_voice_catalog()
        ages = {v["id"].lower(): _v8_age(v["id"]) for vs in catalog.values() for v in vs}
    else:
        catalog = narrator_voice_catalog()
        ages = {a.voice_id.lower(): a.age_group for a in _dynamic_ensemble_actors()}
    return catalog, ages


def apply_series_cast(
    bible: dict[str, Any] | None, cast: SeriesCast | None, engine: str = "v9"
) -> tuple[dict[str, Any], list[str]]:
    """Ép giọng nhân vật trong Hồ sơ theo bộ nhớ; nhân vật mới hoặc bị trùng giọng đã có chủ thì đổi sang giọng trống."""
    bible = dict(bible or {})
    chars = [dict(c) for c in bible.get("characters", [])]
    bible["characters"] = chars
    notes: list[str] = []
    if cast is None or not cast.characters:
        return bible, notes
    catalog, ages = _engine_catalog_and_ages(engine)

    # Tách giọng nếu trong bộ nhớ cũ có 2 nhân vật dùng trùng 1 voice_id (trừ trường hợp cả hai đều locked hoặc là trẻ em)
    resolved_cast_voice: dict[int, str] = {}
    owners: dict[str, str] = {}
    ordered_cast = sorted(
        cast.characters,
        key=lambda c: (not bool(c.locked), -(c.lines_total or 0)),
    )
    taken_in_cast: set[str] = {ch.voice_id.lower() for ch in ordered_cast if ch.locked and not is_child_voice(ch.voice_id)}
    for ch in ordered_cast:
        vid = ch.voice_id
        vlow = vid.lower()
        if not is_child_voice(vid) and vlow in owners and not ch.locked:
            gender = "female" if ch.gender == "female" else "male"
            want_age = _ACTOR_AGE.get(str(ch.age_group or "adult").lower(), "adult")
            alt = _pick_free_voice(gender, want_age, taken_in_cast | set(owners), catalog, ages)
            if alt:
                notes.append(f"'{ch.name}': tách giọng trùng {vid} -> {alt} (giọng {vid} đã thuộc về {owners[vlow]}).")
                vid = alt
                vlow = alt.lower()
        resolved_cast_voice[id(ch)] = vid
        if not is_child_voice(vid):
            owners.setdefault(vlow, ch.name)
            taken_in_cast.add(vlow)

    unmatched: list[dict[str, Any]] = []
    matched: set[int] = set()
    for entry in chars:
        ch = next(
            (m for k in [entry.get("name"), *(entry.get("aliases") or [])] if (m := match_series_character(str(k or ""), cast))),
            None,
        )
        if ch is None:
            unmatched.append(entry)
            continue
        matched.add(id(ch))
        vid = resolved_cast_voice.get(id(ch), ch.voice_id)
        # Tuổi 'child' + giọng người lớn => 'teen', nếu không Director đổi lại sang giọng trẻ em
        entry.update(
            voice_preset_id=vid, voice_actor=vid, gender=ch.gender, age_group=fit_age(ch.age_group, vid)
        )
    # Giọng của MỌI nhân vật mới không trùng chủ đều coi là đã dùng, tránh đổi 2 nhân vật mới về cùng 1 giọng
    taken = set(owners) | {v for e in unmatched if (v := _entry_voice(e)) not in owners}
    for entry in unmatched:
        voice = _entry_voice(entry)
        if voice not in owners:
            taken.add(voice)
            continue
        gender = "female" if str(entry.get("gender") or omnivoice_voice_gender(voice)) == "female" else "male"
        want_age = _ACTOR_AGE.get(str(entry.get("age_group") or "adult").lower(), "adult")
        name = entry.get("name", "?")
        picked = _pick_free_voice(gender, want_age, taken, catalog, ages)
        if not picked:
            notes.append(f"Hết giọng trống cho '{name}': giữ giọng {voice} (trùng với {owners[voice]}).")
            continue
        entry.update(voice_preset_id=picked, voice_actor=picked, gender=gender)
        taken.add(picked.lower())
        notes.append(f"'{name}': đổi giọng {voice} -> {picked} (giọng {voice} đã thuộc về {owners[voice]}).")
    # Nhân vật đã nhớ mà Hồ sơ tập này bỏ sót: vẫn đưa vào để Director khóa đúng giọng
    for ch in cast.characters:
        if id(ch) not in matched and not is_generic_name(ch.name):
            vid = resolved_cast_voice.get(id(ch), ch.voice_id)
            chars.append({
                "name": ch.name, "aliases": list(ch.aliases), "gender": ch.gender,
                "age_group": fit_age(ch.age_group, vid), "voice_preset_id": vid,
                "voice_actor": vid, "description": "Nhớ từ các tập trước",
            })
    return bible, notes


def enforce_child_guard(
    cues: list[SubtitleCue],
    bible: dict[str, Any] | None,
    cast: SeriesCast | None = None,
    speaker_map: dict[str, str] | None = None,
) -> tuple[list[SubtitleCue], list[str]]:
    """Vai chính (nhiều câu) không được dùng giọng trẻ em: đổi sang giọng người lớn trẻ; cập nhật cả Hồ sơ.

    Giữ giọng trẻ em khi người dùng chủ động chọn: khóa trong bộ nhớ hoặc phân vai tay (speaker_map) của job này.
    """
    notes: list[str] = []
    counts = Counter(c.character for c in cues if c.character)
    if not counts:
        return cues, notes
    threshold = max(12, 0.06 * len(cues))
    top4 = {n for n, _ in counts.most_common(4)}
    main = [n for n, k in counts.items() if (k >= threshold or n in top4) and not is_generic_name(n)]
    voice_of = {n: Counter(c.voice_preset_id for c in cues if c.character == n).most_common(1)[0][0] for n in main}
    avoid = {v for v in voice_of.values() if not is_child_voice(v)}
    avoid |= {ch.voice_id.lower() for ch in (cast.characters if cast else []) if not is_child_voice(ch.voice_id)}
    catalog = narrator_voice_catalog()
    ages = {a.voice_id.lower(): a.age_group for a in _dynamic_ensemble_actors()}
    manual = {k.strip().lower(): {"v": v} for k, v in (speaker_map or {}).items() if k.strip()}
    for name in sorted(main, key=lambda n: -counts[n]):
        child = [c for c in cues if c.character == name and is_child_voice(c.voice_preset_id)]
        if not child:
            continue
        mem = match_series_character(name, cast)
        if mem is not None and mem.locked and is_child_voice(mem.voice_id):
            continue  # người dùng chủ động chọn giọng trẻ em
        picked = _match_bible_lock(name, manual) if manual else None
        if picked is not None and is_child_voice(str(picked["v"])):
            continue  # phân vai tay chọn giọng trẻ em
        gender = {**OMNIVOICE_CHILD_VOICES, **V8_CHILD_VOICES}[child[0].voice_preset_id.lower()]
        if not is_child_voice(voice_of[name]):
            new = voice_of[name]  # đã có giọng người lớn chính: dồn các câu trẻ em về giọng đó
        elif mem is not None and mem.locked:
            new = mem.voice_id.lower()  # giọng người lớn đã khóa trong bộ nhớ
        else:
            # Ưu tiên giọng trẻ, bỏ giọng người già
            others = [
                v["id"] for v in sorted(catalog.get(gender, []), key=lambda v: ages.get(v["id"]) != "young_adult")
                if not v.get("custom") and ages.get(v["id"]) != "senior"
            ]
            prefs = GUARD_VOICES[gender]
            new = next((v for v in [*prefs, *others] if v not in avoid), prefs[0])
        avoid.add(new)
        old = child[0].voice_preset_id
        for c in child:
            c.voice_preset_id = c.voice_actor = new
        entry = _bible_entry(name, bible)
        if entry is None and bible is not None:
            entry = {"name": name, "aliases": [], "description": "Chặn giọng trẻ em"}
            bible.setdefault("characters", []).append(entry)
        if entry is not None:
            entry.update(voice_preset_id=new, voice_actor=new, gender=gender, age_group="teen", cast_source="guard")
        notes.append(f"🛡 [Chặn giọng trẻ em] '{name}' là vai chính ({counts[name]} câu): đổi {old} -> {new}.")
    return cues, notes


def _char_stats(cues: list[SubtitleCue]) -> dict[str, tuple[int, str, str]]:
    """Tên -> (số câu, giọng dùng nhiều nhất, giới tính)."""
    out: dict[str, tuple[int, str, str]] = {}
    for name in {c.character for c in cues if c.character}:
        own = [c for c in cues if c.character == name]
        voice = Counter(c.voice_preset_id for c in own).most_common(1)[0][0]
        gender = Counter(c.gender for c in own if c.gender).most_common(1)
        g = gender[0][0] if gender else omnivoice_voice_gender(voice)
        out[name] = (len(own), voice, "female" if g == "female" else "male")
    return out


def fit_age(value: Any, voice: str) -> str:
    """Tuổi khớp giọng: giọng trẻ em => 'child'; giọng người lớn mà tuổi 'child' => 'teen' (như apply_manual_casting)."""
    if is_child_voice(voice):
        return "child"
    age = str(value or "adult").lower()
    if age == "child":
        return "teen"
    return age if age in ("teen", "adult", "elder") else "adult"


def update_series_cast(
    cast: SeriesCast,
    bible: dict[str, Any] | None,
    cues: list[SubtitleCue],
    episode: str,
    speaker_map: dict[str, str] | None = None,
    lock_manual: bool = True,
) -> SeriesCast:
    """Cộng số câu, thêm nhân vật mới (>= 3 câu, không phải tên chung), không đổi giọng đã nhớ; speaker_map => khóa.

    lock_manual=False (người dùng tắt "Lưu giọng đã chọn cho cả bộ phim"): không khóa và không thêm nhân vật trong speaker_map.
    """
    now = utc_now_iso()
    manual = {k.strip().lower(): {"v": v} for k, v in (speaker_map or {}).items() if k.strip()}
    used_voices = {ch.voice_id.lower() for ch in cast.characters if not is_child_voice(ch.voice_id)}
    for name, (lines, voice, gender) in _char_stats(cues).items():
        ch = match_series_character(name, cast)
        if ch is not None:
            if name.strip().lower() not in {k.strip().lower() for k in [ch.name, *ch.aliases]}:
                ch.aliases.append(name.strip())  # khớp gần đúng ('Grover Underwood' ~ 'Grover'): nhớ thêm tên này
            entry = _bible_entry(name, bible) or {}
            if not ch.locked and is_child_voice(ch.voice_id) and entry.get("cast_source") == "guard" and not is_child_voice(voice):
                ch.voice_id, ch.age_group = voice, "teen"  # nhớ giọng chặn trẻ em, tập sau không đổi giọng nữa
            if not episode:
                ch.lines_total = max(ch.lines_total, lines)  # phim lẻ chạy lại không cộng dồn
            elif episode not in ch.episodes:
                ch.lines_total += lines
                ch.episodes.append(episode)
            ch.updated_at = now
            continue
        if lines < 3 or not voice or is_generic_name(name):
            continue
        if not lock_manual and manual and _match_bible_lock(name, manual):
            continue
        entry = _bible_entry(name, bible) or {}
        eff_voice = voice
        if not is_child_voice(eff_voice) and eff_voice.lower() in used_voices:
            inferred_engine = "v8" if eff_voice in V8_NATIVE_VOICE_PROFILES else "v9"
            catalog, ages = _engine_catalog_and_ages(inferred_engine)
            want_age = _ACTOR_AGE.get(str(entry.get("age_group") or "adult").lower(), "adult")
            alt = _pick_free_voice(gender, want_age, used_voices, catalog, ages)
            if alt:
                eff_voice = alt
        if not is_child_voice(eff_voice):
            used_voices.add(eff_voice.lower())
        aliases = [str(a) for a in entry.get("aliases") or [] if str(a).strip() and str(a).lower() != name.lower()]
        cast.characters.append(SeriesCharacter(
            name=name, aliases=aliases, gender=gender, age_group=fit_age(entry.get("age_group"), eff_voice),
            voice_id=eff_voice, lines_total=lines, episodes=[episode] if episode else [], updated_at=now,
        ))
    for name, voice in (speaker_map or {}).items() if lock_manual else ():
        name, voice = name.strip(), (voice or "").strip().lower()
        if not name or not voice:
            continue
        ch = match_series_character(name, cast)
        if ch is None:
            ch = SeriesCharacter(name=name, voice_id=voice, episodes=[episode] if episode else [])
            cast.characters.append(ch)
        ch.voice_id, ch.locked, ch.updated_at = voice, True, now
        ch.gender = "female" if omnivoice_voice_gender(voice) == "female" else "male"
        ch.age_group = "child" if is_child_voice(voice) else ("teen" if ch.age_group == "child" else ch.age_group)
    return cast


def build_cast_report(
    series_id: str | None,
    episode: str,
    cues: list[SubtitleCue],
    bible: dict[str, Any] | None,
    cast_before: SeriesCast | None,
    speaker_map: dict[str, str] | None,
    notes: list[str],
    engine: str = "v9",
) -> dict[str, Any]:
    """Báo cáo phân vai của 1 job (data/logs/<job_id>.cast.json), nhân vật nhiều câu lên đầu."""
    names = voice_names(engine)
    manual_lookup = {k.strip().lower(): {"v": v} for k, v in (speaker_map or {}).items() if k.strip()}
    rows = []
    for name, (lines, voice, gender) in _char_stats(cues).items():
        entry = _bible_entry(name, bible) or {}
        if manual_lookup and _match_bible_lock(name, manual_lookup):
            source = "manual"
        elif entry.get("cast_source") == "guard":
            source = "guard"
        elif match_series_character(name, cast_before) is not None:
            source = "series"
        else:
            source = "bible"
        rows.append({
            "name": name, "voice_id": voice, "voice_name": names.get(voice, voice), "gender": gender,
            "age_group": fit_age(entry.get("age_group"), voice), "lines": lines, "source": source,
        })
    rows.sort(key=lambda r: (-r["lines"], r["name"]))
    return {
        "series_id": series_id,
        "episode": episode,
        "characters": rows,
        "male_lines": sum(1 for c in cues if c.gender == "male"),
        "female_lines": sum(1 for c in cues if c.gender == "female"),
        "notes": notes,
    }
