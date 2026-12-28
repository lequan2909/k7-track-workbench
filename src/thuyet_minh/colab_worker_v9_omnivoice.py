"""Colab Worker v9: OmniVoice 24kHz High-Fidelity Neural Worker.

Pipeline v9 Architecture:
1. 24kHz Non-Autoregressive Diffusion TTS via OmniVoice (G-OmniVoice fine-tune tiếng Việt của k2-fsa/OmniVoice, Qwen3-0.6B backbone), fp16.
2. Kho giọng: 12 diễn viên x 4 cảm xúc (angry/happy/sad/normal) clone từ WAV tiếng Việt thật;
   giọng trẻ em và speaker thiếu bank dùng Voice Design (`instruct`) rồi khóa giọng.
3. Acting Plan: emotion + delivery -> chọn WAV mẫu, emotion_intensity -> guidance_scale,
   pace -> speed, nonverbal_cue -> tag OmniVoice hợp lệ, pause_before_ms -> lùi vị trí đặt trên timeline.
4. Sinh theo lô (batch) cùng guidance, sau đó câu nào dài hơn khung phụ đề được sinh lại bằng
   `duration=` (đúng độ dài, không méo giọng); atempo chỉ còn là phương án cuối.
5. Sample-Accurate 24kHz timeline rendering (24 samples/ms) for zero-drift alignment.
6. Upsample 24kHz -> 48kHz in final FLAC export (single FFmpeg pass, soxr resampler).
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

JOB_DIR = Path("/content/job")
CONFIG_PATH = Path("/content/tm_config.json")


# Bank giọng đã bung (có .ready) giữ lại giữa các tập của 1 loạt dùng chung phiên Colab
KEEP_IN_JOB_DIR = {"voice_bank", "dynamic_bank", "omnivoice_bank"}


def clean_job_dir(job_dir: Path) -> None:
    """Xóa đầu ra/trung gian của lần chạy trước (clip, timeline, file kết quả), giữ bank giọng."""
    job_dir.mkdir(parents=True, exist_ok=True)
    for item in job_dir.iterdir():
        if item.name in KEEP_IN_JOB_DIR and item.is_dir():
            continue
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)


# G-OmniVoice: OmniVoice fine-tune tiếng Việt (repo khóa, cần hf_token). Lỗi tải -> quay về bản gốc.
OMNIVOICE_MODEL = "g-group-ai-lab/g-omnivoice"
OMNIVOICE_FALLBACK_MODEL = "k2-fsa/OmniVoice"

SAMPLE_RATE = 24000  # OmniVoice native output

# ---------------------------------------------------------------------------
# OmniVoice tags & Acting Plan mapping
# ---------------------------------------------------------------------------

# Tag phi ngôn ngữ OmniVoice hỗ trợ (README v0.2.1). KHÔNG có [breath] và KHÔNG có nhãn nghỉ [0.5].
SUPPORTED_NONVERBAL_TAGS = (
    "laughter", "sigh", "confirmation-en", "question-en", "question-ah", "question-oh",
    "question-ei", "question-yi", "surprise-ah", "surprise-oh", "surprise-wa", "surprise-yo",
    "dissatisfaction-hnn",
)
_SUPPORTED_TAG_RE = re.compile(r"\[(?:" + "|".join(re.escape(t) for t in SUPPORTED_NONVERBAL_TAGS) + r")\]")
_ANY_BRACKET_RE = re.compile(r"\[[^\]]*\]")

# nonverbal_cue của Director (tag gốc hoặc bí danh tiếng Việt) -> tag OmniVoice hợp lệ
NONVERBAL_TAG_MAP: dict[str, str | None] = {
    **{f"[{t}]": f"[{t}]" for t in SUPPORTED_NONVERBAL_TAGS},
    "[cười]": "[laughter]",
    "[laugh]": "[laughter]",
    "[thở dài]": "[sigh]",
    "[ngạc nhiên]": "[surprise-ah]",
    "[hừ]": "[dissatisfaction-hnn]",
    "[hắng giọng]": None,  # OmniVoice không có tag tương ứng
    "[breath]": None,
}

# delivery -> nhãn cảm xúc của bank (None = theo emotion)
DELIVERY_REF_MAP: dict[str, str | None] = {
    "explosive": "angry",
    "shouting": "angry",
    "broken": "sad",
    "lively": "happy",
}

# emotion (từ vựng Director v9 + nhãn bank) -> chuỗi WAV ưu tiên trong bank/<speaker>/
EMOTION_REF_MAP: dict[str, list[str]] = {
    "anger": ["angry", "normal"],
    "angry": ["angry", "normal"],
    "disgust": ["angry", "normal"],
    "sadness": ["sad", "normal"],
    "sad": ["sad", "normal"],
    "despair": ["sad", "angry", "normal"],
    "fear": ["sad", "normal"],
    "joy": ["happy", "normal"],
    "happy": ["happy", "normal"],
    "surprise": ["happy", "normal"],
    "affection": ["happy", "normal"],
    "neutral": ["normal"],
    "normal": ["normal"],
}

# pace -> hệ số speed của OmniVoice (dải hẹp để giữ độ tự nhiên)
PACE_RATE_MAP: dict[str, float] = {
    "very_slow": 0.85,
    "slow": 0.93,
    "normal": 1.0,
    "fast": 1.1,
    "very_fast": 1.2,
}

# Giọng chỉ tạo bằng Voice Design (bank không có trẻ em)
DESIGN_ONLY_VOICES = {"tre_em_trai", "tre_em_gai"}
# Ép câu dài vào khung: tốc độ đọc lại tối đa, tăng tốc file tối đa, và độ lùi tối đa so với mốc phụ đề
MAX_REFIT_SPEED = 1.15
MAX_ATEMPO = 1.08
MAX_PUSH_MS = 300
MAX_BOUNDED_PUSH_MS = 300
SAFE_GAP_MS = 60
# Câu ngắn (<= 6 từ) sinh riêng lẻ batch_size=1 để chống rò rỉ padding attention
SOLO_MAX_WORDS = 6
# Câu <= 6 từ được đệm mềm ngữ cảnh (Acoustic Cushioning) để DiT không bị sụp đổ phân bố
CUSHION_MAX_WORDS = 6
# Tỷ lệ năng lượng >4.2 kHz ở mép câu (%): chuẩn nghiệm thu khắt khe edge_rasp <= 1.0%
RASP_MAX_PCT = 1.0
DEFAULT_ACTOR = {"male": "fenrir", "female": "ly"}

# OmniVoice Voice Design chỉ chấp nhận `instruct` theo từ vựng cố định tiếng Anh
# (gender / age / pitch / whisper). Dùng khi speaker không có trong bank.
OMNIVOICE_INSTRUCTS: dict[str, str] = {
    # 12 diễn viên ensemble (fallback khi thiếu bank)
    "fenrir": "male, young adult, moderate pitch",
    "enceladus": "male, young adult, low pitch",
    "charon": "male, elderly, low pitch",
    "orus": "male, young adult, high pitch",
    "umbriel": "male, middle-aged, very low pitch",
    "algieba": "male, middle-aged, low pitch",
    "ly": "female, young adult, moderate pitch",
    "kore": "female, young adult, high pitch",
    "callirrhoe": "female, middle-aged, moderate pitch",
    "leda": "female, elderly, moderate pitch",
    "aoede": "female, young adult, low pitch",
    "autonoe": "female, teenager, high pitch",
    # Trẻ em (luôn Voice Design)
    "tre_em_trai": "male, child, high pitch",
    "tre_em_gai": "female, child, very high pitch",
    # ID v9 cũ (tương thích ngược)
    "nam_bac_chinh": "male, middle-aged, low pitch",
    "nam_bac_tre": "male, young adult, moderate pitch",
    "nam_nam_chinh": "male, young adult, low pitch",
    "nu_bac_chinh": "female, young adult, moderate pitch",
    "nu_bac_tre": "female, young adult, high pitch",
    "nu_nam_chinh": "female, middle-aged, moderate pitch",
    "nguoi_cao_tuoi_nam": "male, elderly, low pitch",
    "nguoi_cao_tuoi_nu": "female, elderly, moderate pitch",
    "phan_dien_nam": "male, middle-aged, very low pitch",
    "thuyet_minh_phim": "male, middle-aged, moderate pitch",
}

# Câu mẫu trung tính để tạo giọng Voice Design rồi khóa làm voice prompt cho cả phim
DESIGN_REFERENCE_TEXT = (
    "Hôm nay trời trong xanh, gió thổi nhẹ. Chúng ta cùng nhau đi dạo một vòng quanh hồ nhé, "
    "rồi về nhà ăn cơm tối."
)


# Từ vựng instruct hợp lệ (omnivoice/utils/voice_design.py v0.2.1), mỗi nhóm tối đa 1 mục
INSTRUCT_VOCAB: tuple[frozenset[str], ...] = (
    frozenset({"male", "female"}),
    frozenset({"child", "teenager", "young adult", "middle-aged", "elderly"}),
    frozenset({"very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"}),
    frozenset({"whisper"}),
)
DESIGN_KEY_RE = re.compile(r"v\d+_c\d+")


def normalize_design_instruct(instruct: str) -> str | None:
    """Kiểm instruct theo đúng từ vựng OmniVoice; hợp lệ thì trả chuỗi chuẩn `", "`, sai trả None."""
    items = [i.strip().lower() for i in str(instruct or "").split(",")]
    if not items or any(not i for i in items):
        return None
    used: set[int] = set()
    for item in items:
        group = next((g for g, vocab in enumerate(INSTRUCT_VOCAB) if item in vocab), None)
        if group is None or group in used:
            return None
        used.add(group)
    return ", ".join(items)


def resolve_voice_instruct(speaker_id: str, gender: str, custom: dict | None = None) -> str:
    """Trả về chuỗi instruct hợp lệ cho Voice Design (`custom`: instruct của giọng của tôi; fallback theo giới tính)."""
    key = speaker_id.strip().lower()
    own = normalize_design_instruct(str((custom or {}).get(key) or ""))
    if own:
        return own
    if key in OMNIVOICE_INSTRUCTS:
        return OMNIVOICE_INSTRUCTS[key]
    return OMNIVOICE_INSTRUCTS[DEFAULT_ACTOR["female" if gender == "female" else "male"]]


def strip_omnivoice_tags(text: str) -> str:
    """Bỏ mọi tag trong ngoặc vuông để dùng làm ref_text cho voice clone prompt."""
    return re.sub(r"\s{2,}", " ", _ANY_BRACKET_RE.sub(" ", text)).strip()

# ---------------------------------------------------------------------------
# Event emitter (giữ cấu trúc giống v8)
# ---------------------------------------------------------------------------

EVENT_PREFIX = "[THUYETMINH] "


def emit(event: str, payload: dict | None = None) -> None:
    """Emit a JSON event line to stdout for the Colab runner to capture.

    Bắt buộc có tiền tố `[THUYETMINH] ` - colab_runner chỉ nhận diện sự kiện qua tiền tố này.
    Thiếu tiền tố thì `done_audio_only` bị bỏ qua và runner báo "kết thúc bất thường (exit=0)".
    """
    msg = json.dumps({"event": event, **(payload or {})}, ensure_ascii=False)
    print(f"{EVENT_PREFIX}{msg}", flush=True)


# ---------------------------------------------------------------------------
# Text normalization (giữ nguyên từ v8, chỉ cập nhật tag map)
# ---------------------------------------------------------------------------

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
            elif u == 5:
                res.append("lăm")
            elif u > 0:
                res.append(_VI_DIGITS[u])
        return " ".join(res)

    billions = n // 1_000_000_000
    millions = (n % 1_000_000_000) // 1_000_000
    thousands = (n % 1_000_000) // 1000
    remainder = n % 1000
    parts = []
    if billions:
        parts.append(read_triple(billions) + " tỷ")
    if millions:
        parts.append(read_triple(millions, show_hundred_zero=bool(billions)) + " triệu")
    if thousands:
        parts.append(read_triple(thousands, show_hundred_zero=bool(millions or billions)) + " nghìn")
    if remainder:
        parts.append(read_triple(remainder, show_hundred_zero=bool(thousands or millions or billions)))
    return " ".join(parts)



def normalize_for_omnivoice(text: str) -> str:
    """Normalize Vietnamese text for OmniVoice TTS.

    - Giữ nguyên các tag phi ngôn ngữ OmniVoice hỗ trợ ([laughter], [sigh], [surprise-ah]...)
    - Xóa mọi ngoặc vuông khác (nhãn nghỉ [0.5], [breath]...) vì OmniVoice sẽ đọc thành lời
    - Chuyển ký hiệu, số, đơn vị sang dạng đọc được
    """
    if not text:
        return ""

    # 1. Tách và bảo vệ tag hợp lệ khỏi bị normalize
    placeholders: dict[str, str] = {}

    def _protect(m: re.Match[str]) -> str:
        key = f"__OMNITAG{len(placeholders)}__"
        placeholders[key] = m.group(0)
        return f" {key} "

    protected = _SUPPORTED_TAG_RE.sub(_protect, text)
    protected = _ANY_BRACKET_RE.sub(" ", protected)

    # 2. Chuyển đơn vị đo lường trước số
    for unit, spoken in sorted(_UNIT_MAP.items(), key=lambda x: -len(x[0])):
        protected = re.sub(
            r"(\d+(?:[.,]\d+)?)\s*" + re.escape(unit) + r"\b",
            lambda m, u=spoken: f"{m.group(1).replace(',', '.')} {u}",
            protected,
            flags=re.IGNORECASE,
        )

    # 3. Chuyển số nguyên sang chữ
    protected = re.sub(r"\b(\d{1,12})\b", lambda m: int_to_vietnamese(int(m.group(1))), protected)

    # 4. Xóa ký tự đặc biệt không đọc được (giữ dấu câu Việt cơ bản)
    protected = re.sub(r"[^\w\s,.!?;:\-À-ɏḀ-ỿ]", " ", protected)
    protected = re.sub(r"\s{2,}", " ", protected).strip()

    # 5. Khôi phục tag
    for key, tag in placeholders.items():
        protected = protected.replace(key, tag)
    return re.sub(r"\s{2,}", " ", protected).strip()


# ---------------------------------------------------------------------------
# Acting Plan -> tham số OmniVoice
# ---------------------------------------------------------------------------

def build_omnivoice_text_prompt(raw_text: str, nonverbal_cue: str | None) -> str:
    """Chuẩn hóa câu thoại và chèn tag phi ngôn ngữ hợp lệ ở đầu câu.

    Khoảng nghỉ KHÔNG chèn vào văn bản (OmniVoice không hỗ trợ nhãn [0.5]);
    pause_before_ms được xử lý khi đặt clip lên timeline.
    """
    normalized = normalize_for_omnivoice(raw_text)
    if not normalized:
        return ""
    tag = NONVERBAL_TAG_MAP.get(str(nonverbal_cue or "").strip().lower()) if nonverbal_cue else None
    if tag and tag not in normalized:
        return f"{tag} {normalized}"
    return normalized


def cushion_short_text(text: str) -> str:
    """Đệm mềm cho câu quá ngắn (1-6 từ) để tránh mô hình DiT bị vỡ âm / rít rè.

    Sau khi sinh, `trim_silence_np` sẽ cắt bỏ phần khoảng lặng đệm một cách sạch sẽ.
    """
    clean_words = strip_omnivoice_tags(text).split()
    if 0 < len(clean_words) <= CUSHION_MAX_WORDS:
        t = text.strip()
        lead = "... " if not t.startswith("...") else ""
        tail = " ..." if not t.endswith("...") else ""
        return f"{lead}{t}{tail}"
    return text


def resolve_speaking_rate(pace: str, desired_speed: float = 1.0) -> float:
    """Convert Acting Plan pace field to OmniVoice `speed` multiplier."""
    base = PACE_RATE_MAP.get(pace.strip().lower(), 1.0)
    combined = base * float(desired_speed or 1.0)
    return round(max(0.8, min(1.3, combined)), 3)


def resolve_guidance_scale(emotion_intensity: float, word_count: int | None = None) -> float:
    """Map emotion_intensity [0.0-1.0] về guidance scale của OmniVoice.

    - Câu siêu ngắn (<= 4 từ): Tự động hạ xuống dải 1.5 - 1.8 để triệt tiêu bùng nổ phương sai dải cao.
    - Câu bình thường (> 4 từ hoặc word_count=None): Lượng tử hóa 3 mức (1.8 / 2.2 / 2.6) để gom lô lớn.
    """
    x = max(0.0, min(1.0, float(emotion_intensity)))
    if word_count is not None and word_count <= 4:
        if x < 0.35:
            return 1.5
        if x < 0.7:
            return 1.6
        return 1.8

    if x < 0.35:
        return 1.8
    if x < 0.7:
        return 2.2
    return 2.6


def compute_target_slot_ms(cues: list[dict], idx: int) -> int:
    """Khung thời gian tối đa cho câu thứ idx: bám thời lượng phụ đề, không lấn câu sau."""
    cue = cues[idx]
    start_ms = int(cue.get("start_ms") or 0)
    end_ms = int(cue.get("end_ms") or (start_ms + 2000))
    cue_dur_ms = max(500, end_ms - start_ms)
    if idx + 1 < len(cues):
        next_start = int(cues[idx + 1].get("start_ms") or (end_ms + 5000))
        gap_to_next = max(600, next_start - start_ms - 80)
    else:
        gap_to_next = max(cue_dur_ms + 2000, 5000)
    visual_limit = max(cue_dur_ms + 350, int(cue_dur_ms * 1.20))
    # Thuyết minh được đọc lấn sang khoảng lặng tới câu sau (slot_max_ms do local tính theo khoảng trống):
    # bó theo thời gian hiện phụ đề làm câu ngắn bị ép nhanh tới méo giọng, nuốt chữ
    budget = min(int(cue.get("slot_max_ms") or 0), gap_to_next, cue_dur_ms + 3000)
    return max(800, min(visual_limit, gap_to_next), budget)


def compute_pause_offset_ms(pause_before_ms: int, clip_ms: int, slot_ms: int) -> int:
    """Khoảng lặng kịch tính trước câu: chỉ lùi khi còn chỗ trống trong khung."""
    if pause_before_ms <= 0:
        return 0
    slack = slot_ms - clip_ms - 50
    return max(0, min(int(pause_before_ms), slack))


# ---------------------------------------------------------------------------
# Voice bank: omnivoice_bank/<speaker_id>/<emotion>.wav (+ .txt transcript)
# ---------------------------------------------------------------------------

def resolve_omnivoice_ref(
    bank_dir: Path | None,
    speaker_id: str,
    emotion: str,
    delivery: str = "natural",
    gender: str = "male",
    emotion_intensity: float = 0.5,
) -> Path | None:
    """Chọn WAV mẫu phù hợp nhất cho zero-shot cloning.

    Thứ tự: delivery đặc thù -> chuỗi cảm xúc -> normal -> WAV bất kỳ của speaker.
    Cảm xúc nhẹ (intensity < 0.3) dùng giọng normal. Speaker không có trong bank
    rơi về diễn viên mặc định theo giới tính; giọng trẻ em luôn trả về None (Voice Design).
    """
    if not bank_dir or not bank_dir.is_dir():
        return None
    spk = speaker_id.strip().lower()
    if spk in DESIGN_ONLY_VOICES:
        return None

    spk_dir = bank_dir / spk
    if not spk_dir.is_dir():
        spk_dir = bank_dir / DEFAULT_ACTOR["female" if gender == "female" else "male"]
        if not spk_dir.is_dir():
            return None

    chain = EMOTION_REF_MAP.get(emotion.strip().lower(), ["normal"])
    delivery_ref = DELIVERY_REF_MAP.get(delivery.strip().lower())
    candidates = ([delivery_ref] if delivery_ref else []) + chain + ["normal"]
    if emotion_intensity < 0.3 and not delivery_ref:
        candidates = ["normal", *candidates]

    for name in candidates:
        wav = spk_dir / f"{name}.wav"
        if wav.is_file():
            return wav
    wavs = sorted(spk_dir.glob("*.wav"))
    return wavs[0] if wavs else None

def ensure_omnivoice_bank(job_dir: Path, cfg: dict) -> Path | None:
    """Download and extract omnivoice_bank.tar.gz from R2 or use local archive."""
    bank_dir = job_dir / "omnivoice_bank"
    marker = bank_dir / ".ready"
    if marker.exists():
        return bank_dir
    bank_dir.mkdir(parents=True, exist_ok=True)

    tar_path = job_dir / "omnivoice_bank.tar.gz"
    content_tar = Path("/content/omnivoice_bank.tar.gz")

    # 1. R2 URL (fastest)
    url = str(cfg.get("r2_omnivoice_bank_url") or "").strip()
    if url:
        try:
            emit("progress", {"stage": "setup", "message": "🌐 Đang tải OmniVoice Bank từ Cloudflare R2..."})
            urllib.request.urlretrieve(url, str(tar_path))
            subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(bank_dir)], check=True)
            marker.write_text("ok", encoding="utf-8")
            tar_path.unlink(missing_ok=True)
            emit("progress", {"stage": "setup", "message": "✅ Đã nạp OmniVoice Bank từ R2!"})
            return bank_dir
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Lỗi tải OmniVoice Bank từ R2: {exc}"})

    # 2. Local archive
    local_archive = tar_path if tar_path.is_file() else (content_tar if content_tar.is_file() else None)
    if local_archive:
        try:
            emit("progress", {"stage": "setup", "message": "📦 Đang bung OmniVoice Bank từ archive local..."})
            subprocess.run(["tar", "-xzf", str(local_archive), "-C", str(bank_dir)], check=True)
            marker.write_text("ok", encoding="utf-8")
            local_archive.unlink(missing_ok=True)
            emit("progress", {"stage": "setup", "message": "✅ Đã nạp OmniVoice Bank từ local!"})
            return bank_dir
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Lỗi bung OmniVoice Bank: {exc}"})

    emit("progress", {"stage": "setup", "message": "⚠️ Không tìm thấy OmniVoice Bank - sẽ dùng Voice Design fallback."})
    return None


# ---------------------------------------------------------------------------
# Audio utilities (24kHz)
# ---------------------------------------------------------------------------

def get_audio_duration_ms(path: Path) -> int:
    """Read duration in milliseconds directly from WAV header."""
    if not path.is_file():
        return 0
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return int(frames * 1000 / rate) if rate > 0 else 0
    except Exception:  # noqa: BLE001
        return 0


def trim_silence_np(
    audio: np.ndarray,
    threshold_db: float = -48.0,
    lead_keep_ms: int = 20,
    tail_keep_ms: int = 35,
    fade_in_ms: int = 12,
    fade_out_ms: int = 18,
    sr: int = SAMPLE_RATE,
    thresh_act_db: float = -38.0,
    thresh_hold_db: float = -48.0,
    fade_ms: int | None = None,
) -> np.ndarray:
    """Cắt khoảng lặng đầu/cuối bằng VAD năng lượng khung hai ngưỡng và làm mờ mượt mà Tukey raised-cosine."""
    if audio.size == 0:
        return audio

    if fade_ms is not None and fade_ms > 0:
        fade_in_ms = fade_ms
        fade_out_ms = fade_ms

    frame_len = max(16, int(sr * 0.010))  # 10ms frame
    hop_len = max(8, int(sr * 0.005))    # 5ms hop
    if audio.size < frame_len:
        pwr = np.mean(audio.astype(np.float64) ** 2) + 1e-12
        return audio.copy() if 10.0 * np.log10(pwr) >= thresh_hold_db else audio[:0]

    n_frames = (audio.size - frame_len) // hop_len + 1
    shape = (n_frames, frame_len)
    strides = (audio.strides[0] * hop_len, audio.strides[0])
    frames = np.lib.stride_tricks.as_strided(audio, shape=shape, strides=strides)
    frame_pwr = np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12
    frame_db = 10.0 * np.log10(frame_pwr)

    act_mask = frame_db >= thresh_act_db
    hold_mask = frame_db >= thresh_hold_db

    if np.any(act_mask):
        first_act = int(np.argmax(act_mask))
        last_act = int(n_frames - 1 - np.argmax(act_mask[::-1]))
    elif np.any(hold_mask):
        first_act = int(np.argmax(hold_mask))
        last_act = int(n_frames - 1 - np.argmax(hold_mask[::-1]))
    else:
        return audio[:0]

    # Mở rộng về trước và sau với ngưỡng duy trì (hold threshold)
    start_frame = first_act
    while start_frame > 0 and hold_mask[start_frame - 1]:
        start_frame -= 1

    end_frame = last_act
    while end_frame < n_frames - 1 and hold_mask[end_frame + 1]:
        end_frame += 1

    sample_start = start_frame * hop_len
    sample_end = min(audio.size, end_frame * hop_len + frame_len)

    lead_samples = int(sr * lead_keep_ms / 1000)
    tail_samples = int(sr * tail_keep_ms / 1000)

    start = max(0, sample_start - lead_samples)
    end = min(audio.size, sample_end + tail_samples)
    out = audio[start:end].copy()

    # Cửa sổ làm mờ mượt mà Tukey raised-cosine (fade-in 12ms / fade-out 18ms)
    if out.size > 0:
        fin_len = min(int(sr * fade_in_ms / 1000), out.size // 2)
        if fin_len > 1:
            ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(fin_len) / fin_len))
            out[:fin_len] *= ramp_in.astype(out.dtype)

        fout_len = min(int(sr * fade_out_ms / 1000), out.size // 2)
        if fout_len > 1:
            ramp_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(fout_len) / fout_len))
            out[-fout_len:] *= ramp_out.astype(out.dtype)

    return out


def compute_sfm(power_spectrum: np.ndarray) -> float:
    """Tính Hệ số phẳng phổ (Spectral Flatness Measure - SFM) trên dải tần chỉ định."""
    if power_spectrum.size < 4:
        return 0.0
    pwr = power_spectrum.astype(np.float64)
    total_p = np.sum(pwr)
    if total_p <= 1e-12:
        return 0.0
    log_pwr = np.log(pwr + 1e-12)
    geom_mean = np.exp(np.mean(log_pwr))
    arith_mean = np.mean(pwr) + 1e-12
    return float(geom_mean / arith_mean)


def apply_edge_derasp_filter(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    edge_ms: int = 50,
    cutoff_hz: int = 4200,
    gain_db: float = -9.0,
    rasp_thresh_pct: float = 1.0,
    sfm_thresh: float = 0.28,
) -> np.ndarray:
    """Bộ lọc làm mềm cao tần dải mép câu (Gentle Zero-Phase High-Shelf) cho 50ms mép ngoài.

    Chỉ kích hoạt khi phát hiện năng lượng cao tần > 1.0% VÀ Hệ số phẳng phổ SFM >= 0.28.
    Bảo toàn nguyên vẹn 100% âm sắc tự nhiên của thân câu và các phụ âm xát tiếng Việt.
    """
    if audio.size < int(sr * 0.10):  # Không áp dụng cho clip cực ngắn (<100ms)
        return audio

    n_edge = int(sr * edge_ms / 1000)
    out = audio.copy()

    for is_tail in (False, True):
        segment = out[-n_edge:] if is_tail else out[:n_edge]
        rms = np.sqrt(np.mean(segment.astype(np.float64) ** 2))
        if rms < 1e-4:
            continue

        win = np.hanning(len(segment))
        pwr = np.abs(np.fft.rfft(segment * win)) ** 2
        freqs = np.fft.rfftfreq(len(segment), 1.0 / sr)
        k_cut = np.searchsorted(freqs, cutoff_hz)

        total_p = np.sum(pwr) + 1e-12
        high_p = pwr[k_cut:]
        high_p_sum = np.sum(high_p)
        hfer = 100.0 * float(high_p_sum / total_p)
        sfm = compute_sfm(high_p)

        # Nếu phát hiện tạp âm rè kim loại nhân tạo
        if hfer > rasp_thresh_pct and sfm >= sfm_thresh:
            atten = 10.0 ** (gain_db / 20.0)
            X = np.fft.rfft(segment)
            gain = np.ones_like(freqs, dtype=np.float64)
            f_start = max(1000, cutoff_hz - 600)
            f_end = min(sr // 2, cutoff_hz + 600)
            trans = (freqs >= f_start) & (freqs <= f_end)
            if np.any(trans):
                t = (freqs[trans] - f_start) / (f_end - f_start)
                gain[trans] = atten + (1.0 - atten) * 0.5 * (1.0 + np.cos(np.pi * t))
            gain[freqs > f_end] = atten
            filtered = np.fft.irfft(X * gain, n=len(segment)).astype(segment.dtype)

            # Crossfade tuyến tính với tín hiệu gốc hướng về phía thân câu
            fade_ramp = np.linspace(0.0, 1.0, len(segment), dtype=segment.dtype)
            if is_tail:
                blended = segment * (1.0 - fade_ramp) + filtered * fade_ramp
                out[-n_edge:] = blended
            else:
                blended = filtered * (1.0 - fade_ramp) + segment * fade_ramp
                out[:n_edge] = blended

    return out


def normalize_level_np(
    audio: np.ndarray,
    target_db: float = -20.0,
    max_gain_db: float = 12.0,
    peak_max: float = 0.89,
) -> np.ndarray:
    """Đưa mọi câu về cùng độ to (RMS của các khung 20ms có tiếng), tránh câu to câu nhỏ giữa các giọng.

    shortcut: câu thì thầm cũng bị kéo về cùng mức, nếu cần giữ nhỏ thì truyền target_db theo delivery.
    """
    frame = int(SAMPLE_RATE * 0.02)
    n = audio.size // frame
    if n == 0:
        return audio
    power = np.mean(audio[: n * frame].reshape(n, frame).astype(np.float64) ** 2, axis=1)
    active = power[power > 10 ** (-45.0 / 10)]
    if active.size == 0:
        return audio
    level_db = 10 * np.log10(np.mean(active))
    gain_db = float(np.clip(target_db - level_db, -max_gain_db, max_gain_db))
    gain = 10 ** (gain_db / 20)
    peak = float(np.max(np.abs(audio))) * gain
    if peak > peak_max:
        gain *= peak_max / peak
    return (audio * gain).astype(audio.dtype)


def write_wav_int16(path: Path, audio: np.ndarray) -> int:
    """Ghi WAV 24kHz mono int16, trả về thời lượng (ms)."""
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return int(pcm.size * 1000 / SAMPLE_RATE)


def atempo_fit(wav_path: Path, speed: float) -> int:
    """Phương án cuối: tăng tốc nhẹ bằng atempo (chỉ khi `duration=` vẫn chưa vừa khung)."""
    sped = wav_path.with_suffix(".sped.wav")
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(wav_path),
            "-filter:a", f"atempo={speed:.3f}", "-ar", str(SAMPLE_RATE),
            "-ac", "1", "-c:a", "pcm_s16le", str(sped),
        ],
        check=False,
    )
    if res.returncode == 0 and sped.is_file() and sped.stat().st_size > 44:
        sped.replace(wav_path)
    else:
        sped.unlink(missing_ok=True)
    return get_audio_duration_ms(wav_path)

def equal_power_crossfade_np(
    lead_out: np.ndarray,
    lead_in: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Hòa âm chuyển tiếp Equal-Power (cos/sin) bảo toàn 100% công suất âm học.

    lead_out: Đoạn đuôi của câu trước cần fade out (độ dài >= n_samples).
    lead_in: Đoạn đầu của câu sau cần fade in (độ dài >= n_samples).
    n_samples: Số mẫu chuyển tiếp (30ms - 50ms).

    Trả về: (blended_overlap, remainder_lead_in)
    """
    if n_samples <= 1:
        return lead_in[:n_samples], lead_in[n_samples:]

    t = np.linspace(0.0, 1.0, n_samples, endpoint=True, dtype=np.float32)
    gain_out = np.cos(0.5 * np.pi * t).astype(np.float32)
    gain_in = np.sin(0.5 * np.pi * t).astype(np.float32)

    lead_out_f = lead_out[-n_samples:].astype(np.float32)
    lead_in_f = lead_in[:n_samples].astype(np.float32)

    if np.issubdtype(lead_in.dtype, np.integer):
        blended = np.clip(lead_out_f * gain_out + lead_in_f * gain_in, -32768, 32767).astype(lead_in.dtype)
    else:
        blended = (lead_out_f * gain_out + lead_in_f * gain_in).astype(lead_in.dtype)

    return blended, lead_in[n_samples:]


def adjust_placements_bounded_push(
    placed: list[tuple[int, Path]],
    max_push_ms: int = MAX_BOUNDED_PUSH_MS,
    safe_gap_ms: int = SAFE_GAP_MS,
) -> tuple[list[tuple[int, Path]], int]:
    """Chống va chạm timeline Layer 2: Bounded Push <= 300ms với SAFE_GAP_MS.

    Nhận danh sách (start_ms, clip_path), trả về (adjusted_placed, pushed_count).
    """
    adjusted_placed: list[tuple[int, Path]] = []
    prev_end = 0
    pushed = 0
    for start_ms, clip_path in sorted(placed, key=lambda x: x[0]):
        clip_ms = get_audio_duration_ms(clip_path) if clip_path.is_file() else 0
        start = start_ms
        if start < prev_end + safe_gap_ms:
            start = min(prev_end + safe_gap_ms, start_ms + max_push_ms)
            pushed += 1
        adjusted_placed.append((start, clip_path))
        prev_end = start + clip_ms
    return adjusted_placed, pushed


def create_sample_accurate_timeline_24k(
    placed: list[tuple[int, Path]],
    out_wav: Path,
    total_ms: int,
) -> None:
    """Place 24kHz 16-bit mono wav clips onto an absolute millisecond timeline with zero drift.

    Uses integer sample index arithmetic to eliminate floating-point rounding errors
    and Equal-Power Crossfade (cos/sin) to prevent clipping when cues overlap.
    """
    max_placed_end_ms = 0
    for st_ms, p in placed:
        dur = get_audio_duration_ms(p) if p.is_file() else 0
        max_placed_end_ms = max(max_placed_end_ms, st_ms + dur)

    target_total_ms = max(int(total_ms or 0), max_placed_end_ms + 2000)
    total_samples = int((target_total_ms * SAMPLE_RATE) // 1000)
    timeline = np.zeros(total_samples, dtype=np.int16)

    sorted_placed = sorted(placed, key=lambda x: x[0])
    prev_end_sample = 0

    for target_start_ms, clip_path in sorted_placed:
        if not clip_path.is_file():
            continue
        try:
            with wave.open(str(clip_path), "rb") as in_wf:
                in_ch = in_wf.getnchannels()
                in_frames = in_wf.getnframes()
                raw_bytes = in_wf.readframes(in_frames)

            if not raw_bytes or in_frames <= 0:
                continue

            clip_arr = np.frombuffer(raw_bytes, dtype=np.int16)
            if in_ch == 2:
                clip_arr = clip_arr.reshape(-1, 2).mean(axis=1).astype(np.int16)

            # Sample-accurate integer indexing - zero drift
            start_sample = int((target_start_ms * SAMPLE_RATE) // 1000)
            if start_sample >= total_samples:
                continue

            end_sample = min(total_samples, start_sample + len(clip_arr))
            usable_len = end_sample - start_sample
            if usable_len <= 0:
                continue

            clip_data = clip_arr[:usable_len]

            # Kiểm tra va chạm (overlap) với clip trước
            if start_sample < prev_end_sample:
                overlap_samples = min(prev_end_sample - start_sample, usable_len)
                overlap_ms = (overlap_samples * 1000) / SAMPLE_RATE
                xf_ms = max(30, min(50, overlap_ms)) if overlap_ms >= 30 else overlap_ms
                xf_samples = min(int((xf_ms * SAMPLE_RATE) // 1000), usable_len)
                if xf_samples > 1:
                    lead_out = timeline[start_sample : start_sample + xf_samples]
                    blended, remainder = equal_power_crossfade_np(lead_out, clip_data, xf_samples)
                    timeline[start_sample : start_sample + xf_samples] = blended
                    timeline[start_sample + xf_samples : end_sample] = remainder
                else:
                    timeline[start_sample:end_sample] = clip_data
                if prev_end_sample > end_sample:
                    timeline[end_sample:prev_end_sample] = 0
            else:
                timeline[start_sample:end_sample] = clip_data

            prev_end_sample = max(prev_end_sample, end_sample)

        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "assembly", "message": f"⚠️ Bỏ qua clip lỗi {clip_path.name}: {exc}"})

    with wave.open(str(out_wav), "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(SAMPLE_RATE)
        out_wf.writeframes(timeline.tobytes())

# ---------------------------------------------------------------------------
# OmniVoice model setup
# ---------------------------------------------------------------------------

def ensure_omnivoice_installed() -> None:
    """Install OmniVoice and dependencies if not already available."""
    try:
        import omnivoice  # type: ignore[import-untyped]  # noqa: F401
        emit("progress", {"stage": "setup", "message": "✅ OmniVoice đã sẵn sàng."})
    except ImportError:
        emit("progress", {"stage": "setup", "message": "📦 Đang cài đặt OmniVoice..."})
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "omnivoice"],
            check=True,
        )
        emit("progress", {"stage": "setup", "message": "✅ Cài đặt OmniVoice hoàn tất."})


def load_omnivoice_model(use_compile: bool = False):
    """Load OmniVoice ở fp16 (theo khuyến nghị README chính chủ).

    Mặc định KHÔNG dùng torch.compile: trên T4 (40 SM) chế độ `reduce-overhead` + `dynamic=True`
    mất nhiều phút compile, phải compile/record CUDA graph lại mỗi khi độ dài câu thay đổi,
    và in cảnh báo "Not enough SMs to use max_autotune_gemm". Chỉ bật qua cfg `omnivoice_compile`.
    """
    import time

    import torch
    from omnivoice import OmniVoice  # type: ignore[import-untyped]

    t0 = time.monotonic()
    emit("progress", {"stage": "setup", "message": "🚀 Đang nạp mô hình OmniVoice (Qwen3-0.6B, fp16)..."})
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = OMNIVOICE_MODEL
    try:
        model = OmniVoice.from_pretrained(model_id, device_map=device, dtype=dtype)
    except Exception as exc:  # noqa: BLE001
        emit("progress", {"stage": "setup", "message": f"⚠️ Không tải được {model_id} ({exc}), dùng {OMNIVOICE_FALLBACK_MODEL}."})
        model_id = OMNIVOICE_FALLBACK_MODEL
        model = OmniVoice.from_pretrained(model_id, device_map=device, dtype=dtype)
    emit("progress", {"stage": "setup", "message": f"🧠 Mô hình TTS: {model_id}"})
    torch.backends.cuda.matmul.allow_tf32 = True

    if use_compile:
        emit("progress", {"stage": "setup", "message": "🔥 Đang torch.compile (có thể mất vài phút)..."})
        model.llm = torch.compile(model.llm, dynamic=True)

    # 1 lần warmup ngắn để khởi tạo CUDA kernel / cuDNN (vài giây khi không compile)
    model.generate(text="Xin chào.", language="vietnamese", num_step=4)

    emit("progress", {"stage": "setup", "message": f"✅ OmniVoice sẵn sàng tổng hợp! (nạp {time.monotonic() - t0:.0f}s)"})
    return model


def _to_mono_float32(audio) -> np.ndarray:
    """OmniVoice.generate() trả về list[np.ndarray]; chuẩn hóa về 1-D float32."""
    if isinstance(audio, (list, tuple)):
        audio = audio[0] if audio else np.zeros(0, dtype=np.float32)
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).squeeze()


def read_ref_text(ref_wav: Path) -> str | None:
    """Đọc transcript đi kèm (`<tên>.txt` cạnh file WAV) để khỏi phải chạy Whisper ASR."""
    txt = ref_wav.with_suffix(".txt")
    if txt.is_file():
        content = txt.read_text(encoding="utf-8").strip()
        return content or None
    return None


def _prompt_ref_text(prompt) -> str:
    """Transcript OmniVoice đã dùng trong voice prompt (thuộc tính hoặc khóa `ref_text`)."""
    text = prompt.get("ref_text") if isinstance(prompt, dict) else getattr(prompt, "ref_text", None)
    return str(text or "").strip()


def _transcribe_ref(model, ref_wav: Path) -> str:
    """Dự phòng khi prompt không lộ transcript: gọi thẳng ASR của model (nếu có)."""
    try:
        if callable(getattr(model, "transcribe", None)):
            out = model.transcribe(str(ref_wav))
        elif callable(getattr(model, "_asr_pipe", None)):
            out = model._asr_pipe(str(ref_wav))
        else:
            return ""
    except Exception as exc:  # noqa: BLE001
        emit("progress", {"stage": "setup", "message": f"⚠️ Không lấy được transcript {ref_wav.parent.name}/{ref_wav.stem}: {exc}"})
        return ""
    if isinstance(out, dict):
        out = out.get("text")
    return str(out or "").strip()


def release_asr(model) -> None:
    """Bỏ pipeline Whisper khỏi GPU sau khi mã hóa xong các clip mẫu."""
    if getattr(model, "_asr_pipe", None) is None:
        return
    model._asr_pipe = None
    gc.collect()
    with contextlib.suppress(Exception):  # không có CUDA thì thôi
        import torch

        torch.cuda.empty_cache()


def encode_clone_prompt(model, ref_wav: Path, asr_state: dict, transcripts: dict[str, str]):
    """Mã hóa voice prompt; clip thiếu `.txt` thì nạp Whisper ASR 1 lần và ghi lại transcript.

    Nạp ASR lỗi -> raise (giọng đó rơi về instruct, cảnh báo đã log một lần).
    """
    ref_text = read_ref_text(ref_wav)
    if ref_text is not None:
        return model.create_voice_clone_prompt(ref_audio=str(ref_wav), ref_text=ref_text)
    if "error" in asr_state:
        raise RuntimeError(asr_state["error"])
    if not asr_state.get("ready"):
        try:
            if callable(getattr(model, "load_asr_model", None)):
                emit("progress", {"stage": "setup", "message": "🎧 Clip mẫu chưa có transcript, đang nạp Whisper ASR..."})
                model.load_asr_model()
            asr_state["ready"] = True
        except Exception as exc:
            asr_state["error"] = f"nạp ASR lỗi: {exc}"
            emit("progress", {"stage": "setup", "message": f"⚠️ Không nạp được Whisper ASR ({exc}), giọng thiếu transcript sẽ đọc bằng instruct."})
            raise
    prompt = model.create_voice_clone_prompt(ref_audio=str(ref_wav), ref_text=None)
    text = _prompt_ref_text(prompt) or _transcribe_ref(model, ref_wav)
    if text:
        transcripts[f"{ref_wav.parent.name}/{ref_wav.stem}"] = text
    return prompt


def run_voice_design(model, cfg: dict, gen_config, batch_size: int, clips_dir: Path) -> Path | None:
    """Chế độ design: sinh ứng viên giọng từ `instruct` (không clone), tar phẳng `<key>.wav` + manifest."""
    failed: list[str] = []
    jobs: list[tuple[str, str, str]] = []  # (key, instruct, text)
    for item in cfg.get("design_items") or []:
        key = str(item.get("key") or "")
        instruct = normalize_design_instruct(item.get("instruct") or "")
        if not DESIGN_KEY_RE.fullmatch(key) or instruct is None:
            emit("progress", {"stage": "tts", "message": f"⚠️ Bỏ ứng viên `{key}`: khóa hoặc instruct không hợp lệ."})
            failed.append(key)
            continue
        text = normalize_for_omnivoice(str(item.get("text") or "")) or DESIGN_REFERENCE_TEXT
        jobs.append((key, instruct, text))

    total = len(jobs) + len(failed)
    emit("progress", {"stage": "tts", "message": f"🎨 [OmniVoice v9] Đang tạo {len(jobs)} ứng viên giọng từ mô tả..."})

    def generate(batch: list[tuple[str, str, str]]) -> list[np.ndarray | None]:
        try:
            audios = model.generate(
                text=[b[2] for b in batch],
                language="vietnamese",
                instruct=[b[1] for b in batch],
                generation_config=gen_config(2.0),
            )
            return [_to_mono_float32(a) for a in audios]
        except Exception as exc:  # noqa: BLE001
            if len(batch) == 1:
                emit("progress", {"stage": "tts", "message": f"⚠️ Lỗi ứng viên `{batch[0][0]}`: {exc}"})
                return [None]
            return [a for b in batch for a in generate([b])]  # lô lỗi: thử lại từng ứng viên

    manifest: dict[str, dict] = {}
    done = len(failed)
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        for (key, _instruct, _text), audio in zip(batch, generate(batch)):
            trimmed = trim_silence_np(audio) if audio is not None else None
            if trimmed is None or trimmed.size == 0:
                failed.append(key)
                continue
            path = clips_dir / f"{key}.wav"
            manifest[key] = {"file": path.name, "ms": write_wav_int16(path, normalize_level_np(trimmed))}
        done += len(batch)
        emit("tts_progress", {"done": done, "total": total})

    if not manifest:
        emit("error", {"message": f"OmniVoice không tạo được ứng viên giọng nào ({len(failed)} lỗi)."})
        sys.exit(1)

    manifest_path = clips_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    tar_path = JOB_DIR / "voice_design.tar"
    with tarfile.open(tar_path, "w") as tar:
        for entry in manifest.values():
            tar.add(clips_dir / entry["file"], arcname=entry["file"])
        tar.add(manifest_path, arcname="manifest.json")
    emit(
        "done_audio_only",
        {
            "audio_remote_path": str(tar_path),
            "total_cues": total,
            "size_bytes": tar_path.stat().st_size,
            "failed": failed,
            "transcripts": {},
        },
    )
    emit("progress", {"stage": "done", "message": f"🎉 Đã tạo {len(manifest)}/{total} ứng viên giọng (OmniVoice v9)."})
    return tar_path


# ---------------------------------------------------------------------------
# Batch synthesis
# ---------------------------------------------------------------------------

@dataclass
class SynthItem:
    idx: int
    text: str
    start_ms: int
    slot_ms: int
    speed: float
    guidance: float
    voice_key: str  # khóa cache voice prompt (đường dẫn WAV mẫu hoặc design:<speaker>)
    instruct: str | None = None  # chỉ dùng khi không tạo được voice prompt
    pause_before_ms: int = 0
    clip_path: Path | None = None
    clip_ms: int = 0
    natural_ms: int = 0
    rasp: float = 0.0  # % năng lượng cao tần ở mép câu (đo tiếng rè)


def edge_rasp_pct(
    audio: np.ndarray,
    sr: int = 24000,
    lead_ms: int = 80,
    trail_ms: int = 90,
    cutoff_hz: int = 4000,
    sfm_thresh: float = 0.28,
) -> float:
    """Đo lường tỷ lệ năng lượng dải cao mép câu kết hợp VAD và Spectral Flatness Measure (SFM).

    - VAD (Short-Time Energy 10ms/5ms) xác định chính xác mốc chuyển tiếp tiếng nói.
    - Trích xuất vùng mép đầu 80ms và mép cuối 90ms.
    - Dùng cửa sổ Blackman chống rò rỉ phổ họa âm trầm sang dải cao.
    - SFM trên dải >cutoff_hz: Phân biệt chính xác phụ âm xát tự nhiên tiếng Việt (/s/, /x/,
      SFM < 0.28) với tiếng rè kim loại nhân tạo của DiT (SFM >= 0.28).
    - Trả về % năng lượng rè ở mép tệ hơn (chuẩn nghiệm thu: edge_rasp <= 1.0%).
    """
    if audio.size < 64:
        return 0.0

    # 1. Voice Activity Detection (VAD) via Short-Time Energy
    frame_len = max(16, int(sr * 0.010))  # 10ms frame
    hop_len = max(8, int(sr * 0.005))    # 5ms hop
    n_frames = max(1, (audio.size - frame_len) // hop_len + 1)

    rms = np.zeros(n_frames, dtype=np.float32)
    for m in range(n_frames):
        st = m * hop_len
        frame = audio[st : st + frame_len]
        rms[m] = np.sqrt(np.mean(frame.astype(np.float64) ** 2))

    peak_rms = float(np.max(rms)) if n_frames > 0 else 0.0
    if peak_rms < 1e-4:  # Âm thanh câm (< -80 dBFS)
        return 0.0

    peak_db = 20.0 * np.log10(peak_rms)
    thresh_db = max(-45.0, peak_db - 26.0)
    thresh_rms = 10.0 ** (thresh_db / 20.0)

    active_idx = np.flatnonzero(rms >= thresh_rms)
    if active_idx.size == 0:
        return 0.0

    onset_s = int(active_idx[0] * hop_len)
    offset_s = min(audio.size, int(active_idx[-1] * hop_len + frame_len))

    # 2. Trích xuất mép đầu (80ms: T_onset - 40ms đến T_onset + 40ms)
    lead_n = int(sr * lead_ms / 1000)
    lead_st = max(0, onset_s - int(sr * 0.040))
    lead_ed = min(audio.size, lead_st + lead_n)
    lead_edge = audio[lead_st:lead_ed]

    # 3. Trích xuất mép cuối (90ms: T_offset - 30ms đến T_offset + 60ms)
    trail_n = int(sr * trail_ms / 1000)
    trail_st = max(0, offset_s - int(sr * 0.030))
    trail_ed = min(audio.size, trail_st + trail_n)
    trail_edge = audio[trail_st:trail_ed]

    worst_rasp = 0.0
    for edge in (lead_edge, trail_edge):
        if edge.size < 64:
            continue
        edge_rms = np.sqrt(np.mean(edge.astype(np.float64) ** 2))
        if edge_rms < 1e-4:
            continue

        w = np.blackman(edge.size)
        fft_v = np.fft.rfft(edge * w)
        power = np.abs(fft_v) ** 2 + 1e-12
        freqs = np.fft.rfftfreq(edge.size, d=1.0 / sr)

        k_cut = np.searchsorted(freqs, cutoff_hz)
        total_p = float(np.sum(power))
        if total_p <= 0.0:
            continue

        high_p = power[k_cut:]
        high_sum = float(np.sum(high_p))
        hfer = 100.0 * (high_sum / total_p)

        # Tính hệ số phẳng phổ (Spectral Flatness Measure) trên dải cao
        if len(high_p) >= 2 and high_sum > 1e-10:
            geo_mean = np.exp(np.mean(np.log(high_p)))
            arith_mean = np.mean(high_p)
            sfm = float(geo_mean / (arith_mean + 1e-12))
        else:
            sfm = 0.0

        # Nếu SFM >= 0.28: Năng lượng dải cao là tạp âm rè kim loại / rít DiT nhân tạo
        # Nếu SFM < 0.28: Năng lượng dải cao thuộc về phụ âm xát tự nhiên tiếng Việt
        if sfm >= sfm_thresh:
            edge_score = hfer
        else:
            edge_score = 0.0

        worst_rasp = max(worst_rasp, edge_score)

    return float(worst_rasp)


def make_batches(items: list[SynthItem], batch_size: int, max_chars: int = 900) -> list[list[SynthItem]]:
    """Gom lô theo (guidance, kiểu giọng); sắp theo độ dài để giảm padding trong lô."""
    groups: dict[tuple[float, bool], list[SynthItem]] = {}
    for it in items:
        groups.setdefault((it.guidance, it.instruct is not None), []).append(it)
    batches: list[list[SynthItem]] = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda it: len(it.text))
        cur: list[SynthItem] = []
        chars = 0
        for it in group:
            clean_words = strip_omnivoice_tags(it.text).split()
            if len(clean_words) <= SOLO_MAX_WORDS:
                batches.append([it])  # câu ngắn (<= 6 từ) đọc riêng: chống rò rỉ padding attention
                continue
            # Chỉ gộp các câu dài gần nhau (group đã sắp tăng dần nên cur[0] là câu ngắn nhất lô)
            if cur and (len(cur) >= batch_size or chars + len(it.text) > max_chars or len(it.text) > 1.5 * len(cur[0].text)):
                batches.append(cur)
                cur, chars = [], 0
            cur.append(it)
            chars += len(it.text)
        if cur:
            batches.append(cur)
    return batches


def export_story_clips(
    items: list[SynthItem], clips_dir: Path, total_cues: int, transcripts: dict[str, str] | None = None
) -> Path:
    """Chế độ clips: đóng gói từng clip + manifest.json (tên phẳng) thành tar, không dựng timeline."""
    manifest = {
        str(it.idx): {"file": it.clip_path.name, "ms": int(it.clip_ms)}
        for it in items
        if it.clip_path is not None
    }
    manifest_path = clips_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    tar_path = JOB_DIR / "story_clips.tar"
    with tarfile.open(tar_path, "w") as tar:
        for entry in manifest.values():
            tar.add(clips_dir / entry["file"], arcname=entry["file"])
        tar.add(manifest_path, arcname="manifest.json")
    emit(
        "done_audio_only",
        {
            "audio_remote_path": str(tar_path),
            "total_cues": total_cues,
            "size_bytes": tar_path.stat().st_size,
            "failed": [it.idx for it in items if it.clip_path is None],
            "transcripts": transcripts or {},
        },
    )
    emit("progress", {"stage": "done", "message": f"🎉 Đã đọc xong {len(manifest)} câu truyện (OmniVoice v9)."})
    return tar_path


def main() -> None:
    clean_job_dir(JOB_DIR)
    if not CONFIG_PATH.is_file():
        emit("error", {"message": f"Không tìm thấy file cấu hình `{CONFIG_PATH}`"})
        sys.exit(1)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if cfg.get("hf_token"):
        os.environ.setdefault("HF_TOKEN", str(cfg["hf_token"]))  # G-OmniVoice là repo khóa
    ensure_omnivoice_installed()

    import torch
    from omnivoice import OmniVoiceGenerationConfig  # type: ignore[import-untyped]

    cues: list[dict] = cfg.get("cues") or []
    total_ms = int(cfg.get("total_ms") or 0)
    if not total_ms and cues:
        total_ms = max(int(c.get("end_ms", 0)) for c in cues) + 5000

    num_step = int(cfg.get("omnivoice_num_step") or 16)
    batch_size = max(1, int(cfg.get("omnivoice_batch_size") or 8))

    design_mode = cfg.get("timing") == "design"
    bank_dir = None if design_mode else ensure_omnivoice_bank(JOB_DIR, cfg)
    model = load_omnivoice_model(use_compile=bool(cfg.get("omnivoice_compile", False)))

    gen_configs: dict[float, object] = {}

    def gen_config(guidance: float):
        if guidance not in gen_configs:
            gen_configs[guidance] = OmniVoiceGenerationConfig(num_step=num_step, guidance_scale=guidance)
        return gen_configs[guidance]

    clips_dir = JOB_DIR / "omnivoice_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    if design_mode:
        run_voice_design(model, cfg, gen_config, batch_size, clips_dir)
        return

    # ---- 1. Lập danh sách câu cần đọc ----
    total_cues = len(cues)
    items: list[SynthItem] = []
    design_speakers: dict[str, str] = {}  # voice_key -> instruct
    skipped = 0

    for idx, cue in enumerate(cues):
        raw_text = str(cue.get("speak_text") or cue.get("text") or "")
        text = build_omnivoice_text_prompt(raw_text, cue.get("nonverbal_cue"))
        if not strip_omnivoice_tags(text):
            skipped += 1
            continue
        speaker_id = str(cue.get("voice_preset_id") or cue.get("voice_actor") or "").strip().lower()
        gender = "female" if str(cue.get("gender") or "").strip().lower() == "female" else "male"
        intensity = float(cue.get("emotion_intensity") if cue.get("emotion_intensity") is not None else 0.5)
        ref = resolve_omnivoice_ref(
            bank_dir,
            speaker_id,
            emotion=str(cue.get("emotion") or "neutral"),
            delivery=str(cue.get("delivery") or "natural"),
            gender=gender,
            emotion_intensity=intensity,
        )
        if ref is not None:
            voice_key = str(ref)
        else:
            design_key = speaker_id or gender
            voice_key = f"design:{design_key}"
            design_speakers[voice_key] = resolve_voice_instruct(design_key, gender)

        words = len(strip_omnivoice_tags(text).split())
        items.append(
            SynthItem(
                idx=idx,
                text=text,
                start_ms=int(cue.get("start_ms") or 0),
                slot_ms=compute_target_slot_ms(cues, idx),
                speed=resolve_speaking_rate(str(cue.get("pace") or "normal"), float(cue.get("speed") or 1.0)),
                guidance=resolve_guidance_scale(intensity, word_count=words),
                voice_key=voice_key,
                pause_before_ms=int(cue.get("pause_before_ms") or 0),
            )
        )

    # ---- 2. Chuẩn bị voice prompt (mỗi giọng chỉ mã hóa 1 lần) ----
    prompts: dict[str, object] = {}
    used_refs = sorted({it.voice_key for it in items if not it.voice_key.startswith("design:")})
    if used_refs:
        emit("progress", {"stage": "setup", "message": f"🎙️ Đang mã hóa {len(used_refs)} giọng mẫu từ kho diễn viên..."})
    asr_state: dict = {}
    transcripts: dict[str, str] = {}  # "<speaker>/<emotion>" -> transcript ASR, local ghi lại .txt
    for key in used_refs:
        try:
            prompts[key] = encode_clone_prompt(model, Path(key), asr_state, transcripts)
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Lỗi giọng mẫu {Path(key).parent.name}/{Path(key).name}: {exc}"})
    if asr_state.get("ready"):  # trả ~1.6 GB VRAM của Whisper trước khi sinh theo lô
        release_asr(model)

    for key, instruct in design_speakers.items():
        try:
            audio = _to_mono_float32(
                model.generate(
                    text=DESIGN_REFERENCE_TEXT,
                    language="vietnamese",
                    instruct=instruct,
                    generation_config=gen_config(2.0),
                )
            )
            prompts[key] = model.create_voice_clone_prompt(
                ref_audio=(torch.from_numpy(audio.copy()), SAMPLE_RATE),
                ref_text=DESIGN_REFERENCE_TEXT,
            )
            emit("progress", {"stage": "setup", "message": f"🔒 Đã khóa giọng Voice Design `{key[7:]}` ({instruct})"})
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Không khóa được giọng `{key[7:]}`: {exc}"})

    # Giọng nào không có prompt (lỗi mã hóa) thì đọc trực tiếp bằng instruct
    for it in items:
        if it.voice_key not in prompts:
            cue = cues[it.idx]
            it.instruct = resolve_voice_instruct(
                str(cue.get("voice_preset_id") or ""),
                "female" if str(cue.get("gender") or "") == "female" else "male",
                cfg.get("custom_instructs"),
            )

    # ---- 3. Sinh theo lô ----
    def synth(batch: list[SynthItem], durations: list[float] | None = None) -> list[np.ndarray | None]:
        kwargs: dict = {
            "text": [cushion_short_text(it.text) for it in batch],
            "language": "vietnamese",
            "generation_config": gen_config(batch[0].guidance),
        }
        if durations is not None:
            kwargs["duration"] = durations
        else:
            kwargs["speed"] = [it.speed for it in batch]
        if batch[0].instruct is not None:
            kwargs["instruct"] = [it.instruct for it in batch]
        else:
            kwargs["voice_clone_prompt"] = [prompts[it.voice_key] for it in batch]
        try:
            return [_to_mono_float32(a) for a in model.generate(**kwargs)]
        except Exception as exc:  # noqa: BLE001
            if len(batch) == 1:
                emit("progress", {"stage": "tts", "message": f"⚠️ Lỗi câu #{batch[0].idx + 1} ({batch[0].text[:40]}...): {exc}"})
                return [None]
            # Lô lỗi (thường do thiếu VRAM): chia đôi và thử lại
            mid = len(batch) // 2
            torch.cuda.empty_cache()
            left = synth(batch[:mid], durations[:mid] if durations else None)
            right = synth(batch[mid:], durations[mid:] if durations else None)
            return left + right

    def prepare(audio: np.ndarray | None) -> np.ndarray | None:
        if audio is None:
            return None
        trimmed = trim_silence_np(audio)
        if not trimmed.size:
            return None
        derasped = apply_edge_derasp_filter(trimmed)
        return normalize_level_np(derasped) if derasped.size else None

    def store(it: SynthItem, audio: np.ndarray | None, ready: np.ndarray | None = None) -> None:
        final = ready if ready is not None else prepare(audio)
        if final is None:
            return
        it.clip_path = clips_dir / f"clip_{it.idx:05d}.wav"
        it.clip_ms = write_wav_int16(it.clip_path, final)
        it.rasp = edge_rasp_pct(final)

    emit(
        "progress",
        {
            "stage": "tts",
            "message": f"🎬 [OmniVoice v9] Bắt đầu tổng hợp {len(items)} câu thoại (lô {batch_size}, {num_step} bước)...",
        },
    )
    done = skipped
    for batch in make_batches(items, batch_size):
        for it, audio in zip(batch, synth(batch)):
            store(it, audio)
            it.natural_ms = it.clip_ms
        done += len(batch)
        emit("tts_progress", {"done": min(done, total_cues), "total": total_cues})

    # ---- 4. Câu dài hơn khung: đọc lại nhanh hơn chút bằng `speed` (model tự đọc, không méo) ----
    # Chế độ clips (truyện nói): không có khung phụ đề, giữ nguyên độ dài tự nhiên.
    # Không dùng `duration=` nén mạnh / atempo cao: ép 1.4x x 1.25x làm giọng méo và nuốt chữ.
    # Câu ngắn (<= CUSHION_MAX_WORDS) không ép nén tốc độ: giữ nhịp đọc tự nhiên, tránh quéo giọng.
    clips_mode = cfg.get("timing") == "clips"
    overflow = (
        []
        if clips_mode
        else [
            it
            for it in items
            if it.clip_path
            and it.clip_ms > it.slot_ms * 1.05
            and len(strip_omnivoice_tags(it.text).split()) > CUSHION_MAX_WORDS
        ]
    )
    if overflow:
        emit("progress", {"stage": "tts", "message": f"⏱️ {len(overflow)} câu dài hơn khung, đọc lại nhanh hơn nhẹ (tối đa {MAX_REFIT_SPEED}x)..."})
        for it in overflow:
            it.speed = min(1.3, it.speed * min(MAX_REFIT_SPEED, it.clip_ms / float(it.slot_ms)))
        for batch in make_batches(overflow, batch_size):
            for it, audio in zip(batch, synth(batch)):
                if audio is not None:
                    store(it, audio)

    # ---- 4b. Câu bị rè ở mép câu: đọc lại riêng tối đa 2 lần, giữ bản ít rè nhất ----
    noisy = sorted((it for it in items if it.clip_path and it.rasp > RASP_MAX_PCT), key=lambda i: -i.rasp)
    noisy = noisy[: max(20, len(items) // 10)]  # giới hạn thời gian GPU
    if noisy:
        emit("progress", {"stage": "tts", "message": f"🩺 {len(noisy)} câu có tiếng rè ở đầu/cuối câu, đang đọc lại riêng..."})
        fixed = 0
        for it in noisy:
            for _ in range(2):
                cand = prepare(synth([it])[0])
                if cand is not None and edge_rasp_pct(cand) < it.rasp:
                    store(it, None, cand)
                if it.rasp <= RASP_MAX_PCT:
                    fixed += 1
                    break
        emit("progress", {"stage": "tts", "message": f"🩺 Đã khắc phục {fixed}/{len(noisy)} câu rè (câu còn lại giữ bản ít rè nhất)."})

    if not clips_mode:
        for it in items:
            if (
                it.clip_path
                and it.clip_ms > it.slot_ms * 1.08
                and len(strip_omnivoice_tags(it.text).split()) > CUSHION_MAX_WORDS
            ):
                it.clip_ms = atempo_fit(it.clip_path, min(MAX_ATEMPO, it.clip_ms / float(it.slot_ms)))

    failed = [it for it in items if it.clip_path is None]
    if items and len(failed) == len(items):
        emit("error", {"message": f"OmniVoice lỗi toàn bộ {len(items)} câu thoại - dừng để tránh xuất track câm."})
        sys.exit(1)
    if failed:
        emit("progress", {"stage": "tts", "message": f"⚠️ Có {len(failed)}/{len(items)} câu lỗi (bị bỏ trống)."})

    if clips_mode:
        export_story_clips(items, clips_dir, total_cues, transcripts)
        return

    # ---- 5. Ghép timeline chống đè lấn 3 lớp ----
    raw_placed: list[tuple[int, Path]] = []
    for it in sorted(items, key=lambda i: i.start_ms):
        if it.clip_path is None:
            continue
        start = it.start_ms + compute_pause_offset_ms(it.pause_before_ms, it.clip_ms, it.slot_ms)
        raw_placed.append((start, it.clip_path))
    placed, pushed = adjust_placements_bounded_push(raw_placed, MAX_PUSH_MS, SAFE_GAP_MS)
    if pushed:
        emit("progress", {"stage": "assembly", "message": f"↪️ Lùi nhẹ {pushed} câu (<= 300ms) để không đọc chồng câu trước."})

    emit("progress", {"stage": "assembly", "message": "🧩 Đang ghép nối timeline 24kHz sample-accurate (0.0ms drift)..."})
    dub_wav_24k = JOB_DIR / "dub_voice_24k.wav"
    create_sample_accurate_timeline_24k(placed, dub_wav_24k, total_ms)

    output_format = str(cfg.get("output_format") or "flac").strip().lower()
    final_output = JOB_DIR / f"dubbed_chunk.{output_format}"

    # Upsample 24kHz -> 48kHz trong 1 pass FFmpeg (soxr resampler chất lượng cao) + export FLAC
    emit("progress", {"stage": "export", "message": "📦 Đang upsample 24kHz→48kHz và xuất FLAC lossless..."})
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(dub_wav_24k),
            "-af", "aresample=resampler=soxr",
            "-ar", "48000",
            "-c:a", "flac",
            str(final_output),
        ],
        check=True,
    )
    dub_wav_24k.unlink(missing_ok=True)

    emit(
        "done_audio_only",
        {
            "audio_remote_path": str(final_output),
            "total_cues": total_cues,
            "size_bytes": final_output.stat().st_size if final_output.exists() else 0,
            "transcripts": transcripts,
        },
    )
    emit("progress", {"stage": "done", "message": "🎉 Hoàn tất tổng hợp âm thanh OmniVoice v9 48kHz thành công!"})


if __name__ == "__main__":
    main()
