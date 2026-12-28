"""Kho "Giọng của tôi": metadata voices/custom_voices.json + clip omnivoice_bank/<id>/<emotion>.wav (spec 13)."""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any, get_args

from thuyet_minh import colab_runner
from thuyet_minh.media_ffmpeg import require_binary
from thuyet_minh.models import (
    AppConfig,
    CustomVoice,
    DesignAge,
    DesignGender,
    DesignPitch,
    VoiceDesignSpec,
)

log = logging.getLogger(__name__)

VOICE_ID_RE = re.compile(r"my_[0-9a-f]{8}")
GENDERS: tuple[str, ...] = get_args(DesignGender)
AGES: tuple[str, ...] = get_args(DesignAge)
PITCHES: tuple[str, ...] = get_args(DesignPitch)
WHISPER = "whisper"
CLIP_MIN_SEC, CLIP_MAX_SEC, CLIP_DEFAULT_SEC = 3.0, 20.0, 15.0

_lock = threading.RLock()
_voices_dir: Path | None = None
_cache: tuple[Path, int, list[CustomVoice]] | None = None


# ---------------------------------------------------------------- Đường dẫn


def set_voices_dir(path: str | Path) -> None:
    """App gọi lúc khởi động với cfg.voices_dir; chưa gọi thì dùng <PROJECT_ROOT>/voices."""
    global _voices_dir, _cache
    _voices_dir, _cache = Path(path), None


def registry_path() -> Path:
    return (_voices_dir or colab_runner.PROJECT_ROOT / "voices") / "custom_voices.json"


def bank_dir() -> Path:
    # đọc PROJECT_ROOT lúc gọi: cùng chỗ omnivoice_bank_clip / build_omnivoice_bank_archive tìm clip
    return colab_runner.PROJECT_ROOT / "omnivoice_bank"


def check_id(voice_id: str) -> str:
    if not isinstance(voice_id, str) or not VOICE_ID_RE.fullmatch(voice_id):
        raise ValueError("ID giọng của tôi không hợp lệ")
    return voice_id


def clip_path(voice_id: str, emotion: str = "normal") -> Path:
    if emotion not in colab_runner.BANK_EMOTIONS:
        raise ValueError(f"Cảm xúc không hợp lệ (chỉ {', '.join(colab_runner.BANK_EMOTIONS)})")
    return bank_dir() / check_id(voice_id) / f"{emotion}.wav"


def new_voice_id() -> str:
    with _lock:
        taken = {v.id for v in load()}
        while True:
            vid = "my_" + secrets.token_hex(4)
            if vid not in taken and not (bank_dir() / vid).exists():
                return vid


# ---------------------------------------------------------------- Registry


def load() -> list[CustomVoice]:
    """Danh sách giọng của tôi (cache theo mtime). File hỏng thì báo ValueError, không ghi đè mất dữ liệu."""
    global _cache
    path = registry_path()
    try:
        mtime = path.stat().st_mtime_ns
    except FileNotFoundError:
        return []
    with _lock:
        if _cache and _cache[0] == path and _cache[1] == mtime:
            return list(_cache[2])
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            voices = [CustomVoice.model_validate(x) for x in raw]
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Tệp {path.name} bị hỏng, hãy kiểm tra lại") from exc
        _cache = (path, mtime, voices)
        return list(voices)


def save(voices: list[CustomVoice]) -> None:
    global _cache
    path = registry_path()
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps([v.model_dump() for v in voices], ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        _cache = None


def get(voice_id: str) -> CustomVoice | None:
    if not isinstance(voice_id, str) or not VOICE_ID_RE.fullmatch(voice_id):
        return None
    return next((v for v in load() if v.id == voice_id), None)


def add(voice: CustomVoice) -> CustomVoice:
    with _lock:
        voices = load()
        if any(v.id == voice.id for v in voices):
            raise ValueError("ID giọng đã tồn tại")
        save([*voices, voice])
    return voice


def update(voice_id: str, **fields: Any) -> CustomVoice | None:
    """Đổi name/gender/age_group/description (giá trị None bỏ qua). Không thấy giọng thì None."""
    allowed = {"name", "gender", "age_group", "description"}
    bad = set(fields) - allowed
    if bad:
        raise ValueError(f"Không sửa được trường: {', '.join(sorted(bad))}")
    with _lock:
        voices = load()
        for i, v in enumerate(voices):
            if v.id == voice_id:
                data = v.model_dump() | {k: val for k, val in fields.items() if val is not None}
                voices[i] = CustomVoice.model_validate(data)
                save(voices)
                return voices[i]
    return None


def delete(voice_id: str) -> bool:
    """Xóa metadata và thư mục clip. Kiểm job đang chạy (409) là việc của app."""
    check_id(voice_id)
    with _lock:
        voices = load()
        keep = [v for v in voices if v.id != voice_id]
        if len(keep) == len(voices):
            return False
        save(keep)
        shutil.rmtree(bank_dir() / voice_id, ignore_errors=True)
    return True


def set_clip_text(voice_id: str, emotion: str, text: str) -> None:
    """Ghi transcript <emotion>.txt cạnh clip; chuỗi rỗng thì xóa (worker sẽ nhận dạng lại)."""
    txt = clip_path(voice_id, emotion).with_suffix(".txt")
    if text.strip():
        txt.parent.mkdir(parents=True, exist_ok=True)
        txt.write_text(text.strip(), encoding="utf-8")
    else:
        txt.unlink(missing_ok=True)


# ---------------------------------------------------------------- Clip mẫu


def prepare_clip(
    src: str | Path, dst: str | Path, start_sec: float | None = None, end_sec: float | None = None, timeout: int = 120
) -> float:
    """Cắt đoạn (mặc định 15 s đầu, 3..20 s), 24 kHz mono, bỏ lặng đầu/cuối, chuẩn hóa âm lượng. Trả số giây."""
    start = max(0.0, float(start_sec or 0.0))
    end = float(end_sec) if end_sec is not None else start + CLIP_DEFAULT_SEC
    if end - start < CLIP_MIN_SEC:
        raise ValueError(f"Đoạn mẫu phải dài ít nhất {CLIP_MIN_SEC:.0f} giây")
    length = min(end - start, CLIP_MAX_SEC)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.wav")
    trim = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.1"
    # aresample giữa silenceremove và loudnorm: thiếu nó ffmpeg 6.1 treo với một số đoạn cắt (vd -ss 2 -t 20)
    cmd = [
        require_binary("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        # chỉ cho đọc file cục bộ: chặn playlist (m3u8/concat) đội lốt .mp3 trỏ ra mạng LAN
        "-protocol_whitelist", "file", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(src),
        "-vn", "-af", f"{trim},areverse,{trim},areverse,aresample=24000,loudnorm=I=-18:TP=-1.5:LRA=11",
        "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", "-t", f"{length:.3f}", str(tmp),
    ]  # fmt: skip
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if proc.returncode != 0 or not tmp.is_file():
            raise ValueError("Không đọc được tệp âm thanh (định dạng không hỗ trợ hoặc tệp hỏng)")
        with wave.open(str(tmp), "rb") as w:
            dur = w.getnframes() / float(w.getframerate())
        if dur < CLIP_MIN_SEC:
            raise ValueError(f"Sau khi bỏ khoảng lặng, đoạn mẫu chỉ còn {dur:.1f} giây (cần ít nhất {CLIP_MIN_SEC:.0f} giây)")
        os.replace(tmp, dst)
        return dur
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Xử lý âm thanh quá lâu, hãy thử tệp ngắn hơn") from exc
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------- Voice Design

_GENDER_ALIASES = {
    "nam": "male", "man": "male", "boy": "male", "m": "male", "đàn ông": "male", "con trai": "male",
    "nữ": "female", "nu": "female", "woman": "female", "girl": "female", "f": "female", "phụ nữ": "female",
    "đàn bà": "female", "con gái": "female",
}  # fmt: skip
_PITCH_ALIASES = {"deep": "low pitch", "very deep": "very low pitch", "medium": "moderate pitch", "normal": "moderate pitch"}
_AGE_ALIASES = {
    "kid": "child", "trẻ em": "child", "teen": "teenager", "thiếu niên": "teenager", "adult": "young adult",
    "young": "young adult", "thanh niên": "young adult", "middle aged": "middle-aged", "middle age": "middle-aged",
    "trung niên": "middle-aged",
    "elder": "elderly", "old": "elderly", "senior": "elderly", "già": "elderly", "người già": "elderly",
}  # fmt: skip
_AGE_GROUP = {"child": "child", "teenager": "teen", "young adult": "adult", "middle-aged": "adult", "elderly": "elder"}
_VI = {
    "male": "nam", "female": "nữ", "child": "trẻ em", "teenager": "thiếu niên", "young adult": "thanh niên",
    "middle-aged": "trung niên", "elderly": "người già", "very low pitch": "rất trầm", "low pitch": "trầm",
    "moderate pitch": "vừa", "high pitch": "cao", "very high pitch": "rất cao",
}  # fmt: skip


def _match(value: Any, valid: tuple[str, ...], aliases: dict[str, str]) -> str:
    """Giá trị hợp lệ khớp `value` (bỏ qua hoa thường, `_`/`-`), không khớp trả ""."""
    v = re.sub(r"\s+", " ", str(value or "").strip().lower().replace("_", " ").replace("-", " "))
    v = aliases.get(v, v)
    by_key = {x.replace("-", " "): x for x in valid}
    for cand in (v, f"{v} pitch"):  # "low" -> "low pitch"
        if v and cand.replace("-", " ") in by_key:
            return by_key[cand.replace("-", " ")]
    return ""


def _pick(value: Any, valid: tuple[str, ...], aliases: dict[str, str], default: str) -> str:
    return _match(value, valid, aliases) or default


def coerce_spec(raw: Any) -> VoiceDesignSpec:
    """Ép dict bất kỳ (từ Gemini/UI) về VoiceDesignSpec hợp lệ; giá trị lạ về mặc định trung tính."""
    d = raw.model_dump() if isinstance(raw, VoiceDesignSpec) else (raw if isinstance(raw, dict) else {})
    whisper = d.get("whisper")
    return VoiceDesignSpec(
        name=str(d.get("name") or "").strip()[:80],
        gender=_pick(d.get("gender"), GENDERS, _GENDER_ALIASES, "male"),
        age=_pick(d.get("age"), AGES, _AGE_ALIASES, "young adult"),
        pitch=_pick(d.get("pitch"), PITCHES, _PITCH_ALIASES, "moderate pitch"),
        whisper=whisper is True or str(whisper).strip().lower() in {"true", "1", "yes", "whisper", "whispering"},
    )


def build_instruct(spec: VoiceDesignSpec) -> str:
    """Chuỗi instruct đúng từ vựng OmniVoice, vd 'female, young adult, high pitch'."""
    items = [spec.gender, spec.age, spec.pitch] + ([WHISPER] if spec.whisper else [])
    return validate_instruct(", ".join(items))


def validate_instruct(instruct: str) -> str:
    """Kiểm instruct như OmniVoice: mỗi nhóm tối đa 1 mục, chỉ từ hợp lệ. Sai thì ValueError."""
    items = [x.strip() for x in instruct.split(",") if x.strip()]
    groups = (GENDERS, AGES, PITCHES, (WHISPER,))
    for g in groups:
        if sum(x in g for x in items) > 1:
            raise ValueError(f"instruct có nhiều hơn 1 mục cùng nhóm: {instruct}")
    bad = [x for x in items if not any(x in g for g in groups)]
    if bad or not items:
        raise ValueError(f"instruct có từ không hỗ trợ: {', '.join(bad) or '(rỗng)'}")
    return ", ".join(items)


def spec_note(spec: VoiceDesignSpec) -> str:
    s = f"Giọng {_VI[spec.gender]}, {_VI[spec.age]}, cao độ {_VI[spec.pitch]}"
    return s + (", thì thầm" if spec.whisper else "")


_POLISH_SYSTEM = f"""Bạn là đạo diễn chọn giọng. Từ mô tả nhân vật, chọn thông số Voice Design của OmniVoice.
CHỈ dùng đúng các giá trị sau (tiếng Anh, viết thường), mỗi nhóm đúng 1 giá trị:
- gender: {" | ".join(GENDERS)}
- age: {" | ".join(AGES)}
- pitch: {" | ".join(PITCHES)}
- whisper: true | false (chỉ true khi nhân vật luôn nói thì thầm)
Không dùng accent, cảm xúc hay từ nào khác.
Ví dụ quy đổi:
- "hoàng tử đẹp trai" -> male, young adult, low pitch
- "Bạch Tuyết" -> female, young adult, high pitch
- "bà phù thủy" -> female, elderly, low pitch
- "cậu bé tinh nghịch" -> male, child, high pitch
- "ông vua già uy nghiêm" -> male, elderly, very low pitch
- "cô bé quàng khăn đỏ" -> female, child, very high pitch
Trả JSON: {{"voices": [{{"name": "<tên nhân vật>", "gender": "...", "age": "...", "pitch": "...", "whisper": false,
"note": "<1 câu tiếng Việt giải thích lựa chọn>"}}]}} với ĐÚNG số phần tử được yêu cầu, theo thứ tự mô tả."""


async def polish_voices(cfg: AppConfig, description: str, count: int) -> list[dict[str, Any]]:
    """Gemini đọc mô tả, trả đúng `count` giọng {name, gender, age, pitch, whisper, note} hợp lệ."""
    from thuyet_minh.story import chat_json  # lazy: story.py nặng

    description = (description or "").strip()
    if not description:
        raise ValueError("Hãy nhập mô tả nhân vật")
    count = max(1, min(6, int(count)))
    data = await chat_json(cfg, _POLISH_SYSTEM, f"Số giọng cần tạo: {count}\nMô tả:\n{description[:4000]}", 0.3, 120)
    items = data.get("voices") if isinstance(data, dict) else data
    items = items if isinstance(items, list) else []
    out: list[dict[str, Any]] = []
    for i in range(count):
        raw = items[i] if i < len(items) and isinstance(items[i], dict) else {}
        spec = coerce_spec(raw)
        note = str(raw.get("note") or "").strip()[:300] if raw else "Gemini không trả đủ giọng, dùng giá trị trung tính"
        fields = (("gender", GENDERS, _GENDER_ALIASES), ("age", AGES, _AGE_ALIASES), ("pitch", PITCHES, _PITCH_ALIASES))
        odd = [k for k, valid, al in fields if raw and not _match(raw.get(k), valid, al)]
        note = note or spec_note(spec)
        if odd:
            note += f" (Gemini trả giá trị lạ cho {', '.join(odd)}, đã dùng mặc định: hãy kiểm tra ở bảng thủ công)"
        out.append(spec.model_dump() | {"name": spec.name or f"Giọng {i + 1}", "note": note})
    return out


def fallback_instructs() -> dict[str, str]:
    """{voice_id: instruct} cho worker khi mã hóa clip mẫu lỗi: giọng design dùng instruct riêng, clone suy từ giới tính/tuổi."""
    age = {"child": "child", "teen": "teenager", "adult": "young adult", "elder": "elderly"}
    out: dict[str, str] = {}
    try:
        voices = load()
    except ValueError:  # tệp hỏng: worker dùng instruct theo giới tính như cũ
        return out
    for v in voices:
        try:
            out[v.id] = validate_instruct(v.instruct) if v.instruct else f"{v.gender}, {age[v.age_group]}"
        except ValueError:
            out[v.id] = f"{v.gender}, {age[v.age_group]}"
    return out


def keep_candidate(wav: str | Path, name: str, spec: VoiceDesignSpec, text: str) -> CustomVoice:
    """Lưu 1 ứng viên Voice Design thành giọng của tôi (normal.wav + normal.txt = câu mẫu)."""
    if not Path(wav).is_file():
        raise ValueError("Không tìm thấy clip ứng viên")
    spec = coerce_spec(spec)
    with _lock:
        vid = new_voice_id()
        dst = clip_path(vid, "normal")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(wav, dst)
        set_clip_text(vid, "normal", text)
        voice = CustomVoice(
            id=vid,
            name=(name or spec.name or "Giọng của tôi").strip()[:80],
            gender=spec.gender,
            age_group=_AGE_GROUP[spec.age],
            kind="design",
            instruct=build_instruct(spec),
            description=spec_note(spec),
        )
        try:
            return add(voice)
        except Exception:
            shutil.rmtree(dst.parent, ignore_errors=True)
            raise
