"""Colab Worker v8: VieNeu-TTS 48kHz High-Fidelity Neural Worker.

Pipeline v8 Architecture:
1. 48 kHz High-Fidelity Synthesis via VieNeu-TTS v3 Turbo (MOSS-Audio-Tokenizer-Nano).
2. Native inline emotional cues ([cười], [thở dài], [hắng giọng]) and precise pause tags ([0.5], [1]).
3. Bilingual English-Vietnamese code-switching (proper names read with authentic native prosody).
4. Dual voice assignment: Built-in regional presets (Bắc, Trung, Nam) + 25 Instant Voice Cloned presets.
5. Sample-Accurate 48kHz timeline rendering (48 samples/ms) for zero-drift alignment.
6. Studio 5.1 Center Ducking (-8dB) + EBU R128 mastering directly on Colab GPU.
"""

from __future__ import annotations

import gc
import json
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import unicodedata
import urllib.request
import wave
from pathlib import Path

import numpy as np


def _clear_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001, S110
        pass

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


MAX_BOUNDED_PUSH_MS = 300
MAX_PUSH_MS = 300
SAFE_GAP_MS = 60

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

VIENEU_NATIVE_VOICES: set[str] = {
    # Nam miền Bắc & miền Nam (VieNeu-TTS v3 Turbo + alias tương thích ngược; cấm giọng miền Trung)
    "Hải Đăng",
    "Minh Quân",
    "Anh Khôi",
    "Mạnh Dũng",
    "Thái Sơn",
    "Đức Trí",
    "Adam bựa",
    "Thiện Minh",
    "Thiền Tâm Đức",
    "Minh Đức",
    "Phạm Tuyên",
    "Xuân Vĩnh",
    "Thanh Bình",
    "Minh Triết",
    "Adam",
    "Quốc Tuấn",
    # Nữ miền Bắc & miền Nam (cấm giọng miền Trung)
    "Mai Anh",
    "Trúc Ly",
    "Thùy Dung",
    "Ngọc Huyền",
    "Mỹ Duyên",
    "Ngọc Linh",
    "Đoan Trang",
    "Thục Đoan",
    "Quỳnh Anh",
    "Kim Thanh",
}

VIENEU_VOICE_MAP: dict[str, str] = {
    # 1. Giọng phát thanh viên chuẩn / Edge TTS legacy mapping
    "nam minh": "Minh Quân",
    "nam_minh": "Minh Quân",
    "namminh": "Minh Quân",
    "vi-vn-namminhneural": "Minh Quân",
    "hoài my": "Mai Anh",
    "hoài_my": "Mai Anh",
    "hoai my": "Mai Anh",
    "hoai_my": "Mai Anh",
    "hoaimy": "Mai Anh",
    "vi-vn-hoaimyneural": "Mai Anh",
    # 2. Giọng bản địa (Native VieNeu voices)
    "hải đăng": "Hải Đăng",
    "hải_đăng": "Hải Đăng",
    "hai dang": "Hải Đăng",
    "hai_dang": "Hải Đăng",
    "haidang": "Hải Đăng",
    "minh quân": "Minh Quân",
    "minh_quân": "Minh Quân",
    "minh quan": "Minh Quân",
    "minh_quan": "Minh Quân",
    "minhquan": "Minh Quân",
    "anh khôi": "Anh Khôi",
    "anh_khôi": "Anh Khôi",
    "anh khoi": "Anh Khôi",
    "anh_khoi": "Anh Khôi",
    "anhkhoi": "Anh Khôi",
    "mạnh dũng": "Mạnh Dũng",
    "mạnh_dũng": "Mạnh Dũng",
    "manh dung": "Mạnh Dũng",
    "manh_dung": "Mạnh Dũng",
    "manhdung": "Mạnh Dũng",
    "thái sơn": "Thái Sơn",
    "thái_sơn": "Thái Sơn",
    "thai son": "Thái Sơn",
    "thai_son": "Thái Sơn",
    "thaison": "Thái Sơn",
    "đức trí": "Đức Trí",
    "đức_trí": "Đức Trí",
    "duc tri": "Đức Trí",
    "duc_tri": "Đức Trí",
    "ductri": "Đức Trí",
    "quang sơn": "Anh Khôi",
    "quang son": "Anh Khôi",
    "quang_son": "Anh Khôi",
    "thiện minh": "Thiện Minh",
    "thiện_minh": "Thiện Minh",
    "thien minh": "Thiện Minh",
    "thien_minh": "Thiện Minh",
    "thienminh": "Thiện Minh",
    "adam": "Adam",
    "adam bựa": "Adam bựa",
    "adam_bựa": "Adam bựa",
    "adam bua": "Adam bựa",
    "adam_bua": "Adam bựa",
    "adambua": "Adam bựa",
    "thiền tâm đức": "Thiền Tâm Đức",
    "thiền_tâm_đức": "Thiền Tâm Đức",
    "thien tam duc": "Thiền Tâm Đức",
    "thien_tam_duc": "Thiền Tâm Đức",
    "thientamduc": "Thiền Tâm Đức",
    "minh đức": "Minh Đức",
    "minh_đức": "Minh Đức",
    "minh duc": "Minh Đức",
    "minh_duc": "Minh Đức",
    "minhduc": "Minh Đức",
    "phạm tuyên": "Phạm Tuyên",
    "phạm_tuyên": "Phạm Tuyên",
    "pham tuyen": "Phạm Tuyên",
    "pham_tuyen": "Phạm Tuyên",
    "phamtuyen": "Phạm Tuyên",
    "xuân vĩnh": "Xuân Vĩnh",
    "xuân_vĩnh": "Xuân Vĩnh",
    "xuan vinh": "Xuân Vĩnh",
    "xuan_vinh": "Xuân Vĩnh",
    "xuanvinh": "Xuân Vĩnh",
    "thanh bình": "Thanh Bình",
    "thanh_bình": "Thanh Bình",
    "thanh binh": "Thanh Bình",
    "thanh_binh": "Thanh Bình",
    "thanhbinh": "Thanh Bình",
    "minh triết": "Minh Triết",
    "minh_triết": "Minh Triết",
    "minh triet": "Minh Triết",
    "minh_triet": "Minh Triết",
    "minhtriet": "Minh Triết",
    "quốc tuấn": "Quốc Tuấn",
    "quốc_tuấn": "Quốc Tuấn",
    "quoc tuan": "Quốc Tuấn",
    "quoc_tuan": "Quốc Tuấn",
    "quoctuan": "Quốc Tuấn",
    "mai anh": "Mai Anh",
    "mai_anh": "Mai Anh",
    "maianh": "Mai Anh",
    "trúc ly": "Trúc Ly",
    "trúc_ly": "Trúc Ly",
    "truc ly": "Trúc Ly",
    "truc_ly": "Trúc Ly",
    "trucly": "Trúc Ly",
    "ly": "Trúc Ly",
    "thùy dung": "Thùy Dung",
    "thùy_dung": "Thùy Dung",
    "thuy dung": "Thùy Dung",
    "thuy_dung": "Thùy Dung",
    "thuydung": "Thùy Dung",
    "ngọc huyền": "Ngọc Huyền",
    "ngọc_huyền": "Ngọc Huyền",
    "ngoc huyen": "Ngọc Huyền",
    "ngoc_huyen": "Ngọc Huyền",
    "ngochuyen": "Ngọc Huyền",
    "mỹ duyên": "Mỹ Duyên",
    "mỹ_duyên": "Mỹ Duyên",
    "my duyen": "Mỹ Duyên",
    "my_duyen": "Mỹ Duyên",
    "myduyen": "Mỹ Duyên",
    "ngọc linh": "Ngọc Linh",
    "ngọc_linh": "Ngọc Linh",
    "ngoc linh": "Ngọc Linh",
    "ngoc_linh": "Ngọc Linh",
    "ngoclinh": "Ngọc Linh",
    "đoan trang": "Đoan Trang",
    "đoan_trang": "Đoan Trang",
    "doan trang": "Đoan Trang",
    "doan_trang": "Đoan Trang",
    "doantrang": "Đoan Trang",
    "thục đoan": "Thục Đoan",
    "thục_đoan": "Thục Đoan",
    "thuc doan": "Thục Đoan",
    "thuc_doan": "Thục Đoan",
    "thucdoan": "Thục Đoan",
    "quỳnh anh": "Quỳnh Anh",
    "quỳnh_anh": "Quỳnh Anh",
    "quynh anh": "Quỳnh Anh",
    "quynh_anh": "Quỳnh Anh",
    "quynhanh": "Quỳnh Anh",
    "kim thanh": "Kim Thanh",
    "kim_thanh": "Kim Thanh",
    "kimthanh": "Kim Thanh",
    "ngọc trân": "Trúc Ly",
    "ngoc tran": "Trúc Ly",
    "ngoc_tran": "Trúc Ly",
    # 3. Ánh xạ 12 diễn viên ensemble sang native voice tương thích
    "fenrir": "Mạnh Dũng",
    "enceladus": "Minh Quân",
    "charon": "Thái Sơn",
    "orus": "Hải Đăng",
    "umbriel": "Đức Trí",
    "algieba": "Đức Trí",
    "kore": "Thùy Dung",
    "callirrhoe": "Mỹ Duyên",
    "leda": "Mai Anh",
    "aoede": "Trúc Ly",
    "autonoe": "Ngọc Huyền",
    "bá đạo": "Thái Sơn",
    "ba dao": "Thái Sơn",
    "ba_dao": "Thái Sơn",
    "hải nam": "Hải Đăng",
    "hai nam": "Hải Đăng",
    "hai_nam": "Hải Đăng",
    "hắc long": "Đức Trí",
    "hac long": "Đức Trí",
    "hac_long": "Đức Trí",
    "ngọc nhi": "Thùy Dung",
    "ngoc nhi": "Thùy Dung",
    "ngoc_nhi": "Thùy Dung",
    "diễm my": "Mỹ Duyên",
    "diem my": "Mỹ Duyên",
    "diem_my": "Mỹ Duyên",
    "ánh nguyệt": "Mai Anh",
    "anh nguyet": "Mai Anh",
    "anh_nguyet": "Mai Anh",
    "mộc lan": "Trúc Ly",
    "moc lan": "Trúc Ly",
    "moc_lan": "Trúc Ly",
    "tú anh": "Ngọc Huyền",
    "tu anh": "Ngọc Huyền",
    "tu_anh": "Ngọc Huyền",
    # 4. Giọng vùng miền (Bắc, Trung, Huế, Nam) & độ tuổi
    "nam_bac": "Hải Đăng",
    "nam_bac_chinh": "Hải Đăng",
    "bac_nam": "Hải Đăng",
    "giong_bac_nam": "Hải Đăng",
    "bac_trung_nien": "Hải Đăng",
    "nam_bac_trung_nien": "Hải Đăng",
    "bac_tre": "Hải Đăng",
    "nam_bac_tre": "Hải Đăng",
    "nu_bac": "Mai Anh",
    "nu_bac_chinh": "Mai Anh",
    "bac_nu": "Mai Anh",
    "giong_bac_nu": "Mai Anh",
    "nu_bac_tre": "Mai Anh",
    "nu_bac_trung_nien": "Mai Anh",
    "nam_trung": "Thái Sơn",
    "trung_nam": "Thái Sơn",
    "giong_trung_nam": "Thái Sơn",
    "hue_nam": "Thái Sơn",
    "nam_hue": "Thái Sơn",
    "nam_trung_tre": "Thái Sơn",
    "nam_trung_trung_nien": "Thái Sơn",
    "nu_trung": "Thùy Dung",
    "trung_nu": "Thùy Dung",
    "giong_trung_nu": "Thùy Dung",
    "hue_nu": "Thùy Dung",
    "nu_hue": "Thùy Dung",
    "nu_trung_tre": "Thùy Dung",
    "nu_trung_trung_nien": "Thùy Dung",
    "nam_nam": "Anh Khôi",
    "nam_nam_chinh": "Anh Khôi",
    "giong_nam_nam": "Anh Khôi",
    "nam_tre": "Anh Khôi",
    "nam_nam_tre": "Anh Khôi",
    "nam_trung_nien": "Mạnh Dũng",
    "nam_nam_trung_nien": "Mạnh Dũng",
    "nu_nam": "Trúc Ly",
    "nu_nam_chinh": "Trúc Ly",
    "giong_nam_nu": "Trúc Ly",
    "nu_nam_tre": "Mỹ Duyên",
    "nu_nam_trung_nien": "Trúc Ly",
    # 5. Hình tượng nhân vật đặc biệt
    "thanh_nien_1": "Anh Khôi",
    "phu_nu_1": "Mai Anh",
    "nguoi_gia_1": "Thái Sơn",
    "ong_lao_1": "Thái Sơn",
    "ba_lao_1": "Trúc Ly",
    "phan_dien_1": "Đức Trí",
    "phan_dien_nam": "Đức Trí",
    "hai_huoc_1": "Anh Khôi",
    "quai_vat_1": "Mạnh Dũng",
    "narrator_male": "Minh Quân",
    "narrator_female": "Trúc Ly",
    "thuyet_minh_nam": "Minh Quân",
    "thuyet_minh_nu": "Trúc Ly",
    # 6. Preset IDs từ kho preset tĩnh
    "preset_vi_female": "Trúc Ly",
    "preset_vi_female_low": "Trúc Ly",
    "preset_vi_female_high": "Mai Anh",
    "preset_vi_female_vhigh": "Ngọc Huyền",
    "preset_vi_female_teen": "Thùy Dung",
    "preset_vi_female_teen_mod": "Mỹ Duyên",
    "preset_vi_female_middle": "Trúc Ly",
    "preset_vi_female_middle_mod": "Mai Anh",
    "preset_vi_female_elder": "Trúc Ly",
    "preset_vi_female_elder_vlow": "Trúc Ly",
    "preset_vi_female_whisper": "Trúc Ly",
    "preset_vi_child": "Ngọc Huyền",
    "preset_vi_child_girl": "Ngọc Huyền",
    "preset_vi_child_boy": "Minh Quân",
    "preset_vi_male": "Hải Đăng",
    "preset_vi_male_low": "Đức Trí",
    "preset_vi_male_vlow": "Thái Sơn",
    "preset_vi_male_high": "Anh Khôi",
    "preset_vi_male_teen": "Anh Khôi",
    "preset_vi_male_teen_high": "Anh Khôi",
    "preset_vi_male_middle": "Minh Quân",
    "preset_vi_male_middle_mod": "Minh Quân",
    "preset_vi_male_middle_vlow": "Thái Sơn",
    "preset_vi_male_elder": "Thái Sơn",
    "preset_vi_male_whisper": "Đức Trí",
    "preset_vi_chau_tinh_tri": "Anh Khôi",
    "preset_vi_dang_khuyet": "Hải Đăng",
    "preset_vi_tvb_bich_ngoc": "Trúc Ly",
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

    def _sub_dec(m: re.Match[str]) -> str:
        return decimal_to_vietnamese(m.group(0))

    text = re.sub(r"\b\d+[.,]\d+\b", _sub_dec, text)

    def _sub_int(m: re.Match[str]) -> str:
        num = int(m.group(1))
        return int_to_vietnamese(num)

    return re.sub(r"\b(\d+)\b", _sub_int, text)


_VIENEU_VALID_TAG_CONTENT_RE = re.compile(
    r"^(cười|thở dài|hắng giọng|đằng hắng|laugh|laughter|laughing|sigh|sighs|cough|\d+(?:[.,]\d+)?(?:\s*(?:s|giây))?)$",
    re.IGNORECASE,
)

VIENEU_EMOTION_TAG_MAP: dict[str, str] = {
    "[cười]": "[cười]",
    "[laugh]": "[cười]",
    "[laughter]": "[cười]",
    "[laughing]": "[cười]",
    "[thở dài]": "[thở dài]",
    "[sigh]": "[thở dài]",
    "[sighs]": "[thở dài]",
    "[hắng giọng]": "[hắng giọng]",
    "[đằng hắng]": "[đằng hắng]",
    "[cough]": "[hắng giọng]",
}


def build_vieneu_text_prompt(raw_text: str, nonverbal_cue: str | None = None) -> str:
    """Chuẩn hóa văn bản cho VieNeu, tự động ánh xạ và tích hợp nonverbal_cue."""
    normalized = normalize_for_vieneu(raw_text)
    if not normalized:
        return ""
    tag = VIENEU_EMOTION_TAG_MAP.get(str(nonverbal_cue or "").strip().lower())
    if tag and tag not in normalized:
        return f"{tag} {normalized}"
    return normalized


def cushion_short_text_vieneu(text: str, max_words: int = 4) -> str:
    """Đệm khoảng lặng nhẹ cho câu siêu ngắn 1-4 từ để bảo toàn ngữ điệu và chống vỡ âm."""
    words = re.sub(r"\[[^\]]+\]|\.{2,}", " ", text).split()
    if 0 < len(words) <= max_words:
        t = text.strip()
        lead = "... " if not t.startswith("...") else ""
        tail = " ..." if not t.endswith("...") else ""
        return f"{lead}{t}{tail}"
    return text


_SAFE_CLAUSE_CONJ_RE = re.compile(
    r"\b(?:nhưng|tuy nhiên|bởi vì|cho nên|vì vậy|thế nên|mặc dù)\b",
    re.IGNORECASE,
)


def _insert_long_clause_breath(text: str) -> str:
    """Chèn tối đa 1 dấu phẩy lấy hơi cho đoạn không dấu câu dài >= 16 từ trước từ nối chắc chắn."""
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
    """Normalize spoken text specifically for VieNeu-TTS synthesis."""
    clean = unicodedata.normalize("NFC", text).strip()
    if not clean:
        return ""

    clean = re.sub(r"<[^>]+>", "", clean)
    clean = re.sub(r"\{[^}]+\}", "", clean)

    # 1. Chuyển đổi toàn bộ nhãn số tạm dừng [0.3], [0.5], [1s] thành dấu ba chấm " ... "
    clean = re.sub(r"\[\s*\d+(?:[.,]\d+)?(?:\s*(?:s|giây))?\s*\]", " ... ", clean, flags=re.IGNORECASE)

    # 2. Bảo vệ các nhãn cảm xúc hợp lệ
    placeholders: dict[str, str] = {}

    def _protect_tag(m: re.Match[str]) -> str:
        inside = m.group(1).strip()
        low = inside.lower()
        bracket_tag = f"[{low}]"
        if bracket_tag in VIENEU_EMOTION_TAG_MAP:
            mapped = VIENEU_EMOTION_TAG_MAP[bracket_tag]
            ph = f"__VIENEU_TAG_{len(placeholders)}__"
            placeholders[ph] = mapped
            return ph
        if re.match(r"^(cười|thở dài|hắng giọng|đằng hắng)$", inside, re.IGNORECASE):
            tag_content = f"[{inside.lower()}]"
            ph = f"__VIENEU_TAG_{len(placeholders)}__"
            placeholders[ph] = tag_content
            return ph
        return ""

    clean = re.sub(r"\[([^\]]+)\]", _protect_tag, clean)
    clean = re.sub(r"^[-–\u2014]+\s*", "", clean)

    # 3. Chuẩn hóa dấu câu ngắt nhịp tự nhiên (giữ nguyên từ ghép như Spider-Man)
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
    clean = re.sub(r"\s*(?:--|–|\u2014)\s*$", "...", clean)
    clean = re.sub(r"\s+-\s*$", "...", clean)
    clean = re.sub(r"\s*--\s*", ", ", clean)
    clean = re.sub(r"\s+[-–\u2014]\s+", ", ", clean)

    clean = verbalize_vietnamese_numbers(clean)
    clean = _insert_long_clause_breath(clean)

    clean = re.sub(r"\.{4,}", "...", clean)
    clean = re.sub(r"(?<!\.)\.\.(?!\.)", "...", clean)
    clean = re.sub(r",\s*,+", ", ", clean)
    clean = re.sub(r"\s+([,!?])", r"\1", clean)
    clean = re.sub(r"([,;!?])([^\s.\"'»)\]}!?])", r"\1 \2", clean)

    for ph, tag in placeholders.items():
        clean = clean.replace(ph, tag)

    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def emit(event: str, payload: dict | None = None) -> None:
    msg = json.dumps({"event": event, **(payload or {})}, ensure_ascii=False)
    print(f"[THUYETMINH] {msg}", flush=True)


def run_with_heartbeat(
    cmd: list[str],
    stage: str,
    label: str,
    interval_sec: float = 10.0,
    check: bool = True,
    env: dict | None = None,
) -> subprocess.CompletedProcess:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        bufsize=1,
    )
    stop_heartbeat = threading.Event()

    def _heartbeat() -> None:
        tick = 0
        while not stop_heartbeat.wait(interval_sec):
            tick += 1
            emit(
                "progress",
                {
                    "stage": stage,
                    "message": f"⏳ [{label}] đang chạy... ({tick * int(interval_sec)}s)",
                },
            )

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()

    output_lines: list[str] = []
    try:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            output_lines.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        proc.wait()
    finally:
        stop_heartbeat.set()
        hb_thread.join(timeout=1.0)

    if check and proc.returncode != 0:
        tail = "".join(output_lines[-20:])
        raise RuntimeError(f"Lệnh `{cmd[0]}` thất bại (exit={proc.returncode}):\n{tail}")

    return subprocess.CompletedProcess(
        args=cmd,
        returncode=proc.returncode,
        stdout="".join(output_lines),
    )


def ensure_vieneu_installed() -> None:
    """Ensure `vieneu` and its dependencies are installed on the Colab environment."""
    try:
        import vieneu  # type: ignore[import-untyped]  # noqa: F401
        return
    except ImportError:
        pass

    emit("progress", {"stage": "setup", "message": "📦 Đang cài đặt thư viện VieNeu-TTS v3 Turbo 48kHz..."})
    # Install vieneu with cuda support if available
    cmd = [sys.executable, "-m", "pip", "install", "-q", "vieneu"]
    run_with_heartbeat(cmd, "setup", "Cài đặt package vieneu")
    emit("progress", {"stage": "setup", "message": "✅ Đã cài đặt thành công VieNeu-TTS engine!"})


def get_r2_client(cfg: dict):
    endpoint = str(cfg.get("r2_endpoint") or "").strip()
    access_key = str(cfg.get("r2_access_key_id") or "").strip()
    secret_key = str(cfg.get("r2_secret_access_key") or "").strip()
    if not (endpoint and access_key and secret_key):
        return None
    try:
        import boto3
        from botocore.config import Config

        return boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(signature_version="s3v4"),
            region_name="auto",
        )
    except Exception as e:  # noqa: BLE001
        emit("progress", {"stage": "setup", "message": f"⚠️ Không thể khởi tạo S3/R2 client: {e}"})
        return None


def ensure_voice_bank(job_dir: Path, cfg: dict) -> Path:
    """Ensure voice preset bank is available in job_dir / 'voice_bank' for instant voice cloning."""
    bank_dir = job_dir / "voice_bank"
    marker = bank_dir / ".ready"
    if marker.exists():
        return bank_dir

    bank_dir.mkdir(parents=True, exist_ok=True)
    tar_path = job_dir / "voice_bank.tar.gz"
    content_tar = Path("/content/voice_bank.tar.gz")

    # 1. Local archive uploaded by runner in /content or job_dir
    local_archive = tar_path if tar_path.is_file() else (content_tar if content_tar.is_file() else None)
    if local_archive and local_archive.is_file():
        try:
            emit("progress", {"stage": "setup", "message": "📦 Đang bung Voice Bank 25 presets từ archive local..."})
            subprocess.run(["tar", "-xzf", str(local_archive), "-C", str(bank_dir)], check=True)
            marker.write_text("ok", encoding="utf-8")
            local_archive.unlink(missing_ok=True)
            emit("progress", {"stage": "setup", "message": "✅ Đã nạp thành công 25 mẫu giọng Voice Bank từ local!"})
            return bank_dir
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Lỗi bung Voice Bank từ file local: {exc}"})

    voice_bank_url = str(cfg.get("r2_voice_bank_url") or "").strip()
    if voice_bank_url:
        try:
            emit("progress", {"stage": "setup", "message": "Đang tải Voice Bank 25 presets từ R2 cho VieNeu-TTS..."})
            urllib.request.urlretrieve(voice_bank_url, str(tar_path))
            subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(bank_dir)], check=True)
            marker.write_text("ok", encoding="utf-8")
            tar_path.unlink(missing_ok=True)
            emit("progress", {"stage": "setup", "message": "✅ Đã nạp thành công 25 mẫu giọng Voice Bank!"})
            return bank_dir
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Bung Voice Bank từ URL: {exc}"})

    s3_client = get_r2_client(cfg)
    r2_bucket = str(cfg.get("r2_bucket") or "").strip()
    if s3_client and r2_bucket:
        try:
            s3_client.download_file(r2_bucket, "voice_bank.tar.gz", str(tar_path))
            subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(bank_dir)], check=True)
            marker.write_text("ok", encoding="utf-8")
            tar_path.unlink(missing_ok=True)
            emit("progress", {"stage": "setup", "message": "✅ Đã nạp Voice Bank 25 presets từ R2 client!"})
            return bank_dir
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Tải Voice Bank qua R2 client: {exc}"})

    return bank_dir


def resolve_vieneu_dynamic_ref(
    dynamic_bank_dir: Path | None,
    actor: str,
    emotion: str = "normal",
) -> Path | None:
    """Resolve dynamic reference audio clip for a character actor and emotion.

    Supports hybrid structure:
    1. Subdirectories: dynamic_bank/<actor>/<emotion>.wav, normal.wav, or any *.wav
    2. Flat files: dynamic_bank/<actor>_<emotion>.wav, dynamic_bank/<actor>.wav, dynamic_bank/<actor>_normal.wav
    3. Alias resolution: vie_* <-> preset_vi_*
    """
    if not dynamic_bank_dir or not dynamic_bank_dir.is_dir():
        return None
    actor_clean = actor.strip().lower()
    emotion_clean = emotion.strip().lower() or "normal"

    candidates = [actor_clean]
    if actor_clean.startswith("vie_"):
        candidates.append(actor_clean.replace("vie_", "preset_vi_"))
    elif actor_clean.startswith("preset_vi_"):
        candidates.append(actor_clean.replace("preset_vi_", "vie_"))

    for cand in candidates:
        actor_dir = dynamic_bank_dir / cand
        if actor_dir.is_dir():
            target_wav = actor_dir / f"{emotion_clean}.wav"
            if target_wav.is_file():
                return target_wav

            normal_wav = actor_dir / "normal.wav"
            if normal_wav.is_file():
                return normal_wav

            wavs = list(actor_dir.glob("*.wav"))
            if wavs:
                return wavs[0]

        flat_target = dynamic_bank_dir / f"{cand}_{emotion_clean}.wav"
        if flat_target.is_file():
            return flat_target

        flat_normal = dynamic_bank_dir / f"{cand}.wav"
        if flat_normal.is_file():
            return flat_normal

        flat_alias = dynamic_bank_dir / f"{cand}_normal.wav"
        if flat_alias.is_file():
            return flat_alias

    return None


def ensure_dynamic_voice_bank(job_dir: Path, cfg: dict) -> Path | None:
    """Ensure dynamic 12-character emotion voice bank is available."""
    bank_dir = job_dir / "dynamic_bank"
    marker = bank_dir / ".ready"
    if marker.exists():
        return bank_dir

    def _unnest_dynamic_bank(target_dir: Path) -> None:
        nested = target_dir / "dynamic_bank"
        if nested.is_dir():
            for item in list(nested.iterdir()):
                dest = target_dir / item.name
                if not dest.exists():
                    shutil.move(str(item), str(dest))
            shutil.rmtree(str(nested), ignore_errors=True)

    bank_dir.mkdir(parents=True, exist_ok=True)
    tar_path = job_dir / "dynamic_voice_bank_12.tar.gz"
    content_tar = Path("/content/dynamic_voice_bank_12.tar.gz")
    tar_upgrade = job_dir / "dynamic_voice_bank_upgrade.tar.gz"
    content_upgrade = Path("/content/dynamic_voice_bank_upgrade.tar.gz")

    # 1. Download from R2 URL if configured (ultra-fast 100MB/s)
    url = str(cfg.get("r2_dynamic_bank_url") or "").strip()
    if url:
        try:
            emit("progress", {"stage": "setup", "message": "🌐 Đang tải Dynamic Voice Bank từ Cloudflare R2..."})
            download_tar = tar_upgrade if "upgrade" in url else tar_path
            urllib.request.urlretrieve(url, str(download_tar))
            subprocess.run(["tar", "-xzf", str(download_tar), "-C", str(bank_dir)], check=True)
            _unnest_dynamic_bank(bank_dir)
            marker.write_text("ok", encoding="utf-8")
            download_tar.unlink(missing_ok=True)
            emit("progress", {"stage": "setup", "message": "✅ Đã tải và nạp Dynamic Voice Bank từ R2!"})
            return bank_dir
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Lỗi tải Dynamic Bank từ R2 URL: {exc}"})

    # 2. Local archive uploaded by runner in /content or job_dir
    omni_tar = Path("/content/omnivoice_bank.tar.gz")
    omni_job_tar = job_dir / "omnivoice_bank.tar.gz"
    local_archive = (
        content_upgrade
        if content_upgrade.is_file()
        else (
            tar_upgrade
            if tar_upgrade.is_file()
            else (
                tar_path
                if tar_path.is_file()
                else (
                    content_tar
                    if content_tar.is_file()
                    else (omni_job_tar if omni_job_tar.is_file() else (omni_tar if omni_tar.is_file() else None))
                )
            )
        )
    )
    if local_archive:
        try:
            emit("progress", {"stage": "setup", "message": "📦 Đang bung Dynamic Voice Bank (12 diễn viên, 4 cảm xúc)..."})
            subprocess.run(["tar", "-xzf", str(local_archive), "-C", str(bank_dir)], check=True)
            _unnest_dynamic_bank(bank_dir)
            if omni_tar.is_file() and omni_tar != local_archive:
                subprocess.run(["tar", "-xzf", str(omni_tar), "-C", str(bank_dir)], check=False)
                _unnest_dynamic_bank(bank_dir)
            marker.write_text("ok", encoding="utf-8")
            local_archive.unlink(missing_ok=True)
            emit("progress", {"stage": "setup", "message": "✅ Đã nạp thành công Dynamic Voice Bank 12 Diễn viên!"})
            return bank_dir
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Lỗi bung Dynamic Bank từ file local: {exc}"})

    # 3. Direct R2 S3 client fallback
    s3_client = get_r2_client(cfg)
    r2_bucket = str(cfg.get("r2_bucket") or "").strip()
    if s3_client and r2_bucket:
        try:
            emit("progress", {"stage": "setup", "message": "🌐 Đang tải Dynamic Voice Bank qua R2 client..."})
            key_name = "dynamic_voice_bank_12.tar.gz"
            try:
                s3_client.head_object(Bucket=r2_bucket, Key="dynamic_voice_bank_upgrade.tar.gz")
                key_name = "dynamic_voice_bank_upgrade.tar.gz"
            except Exception:  # noqa: BLE001, S110
                pass
            download_dest = tar_upgrade if key_name == "dynamic_voice_bank_upgrade.tar.gz" else tar_path
            s3_client.download_file(r2_bucket, key_name, str(download_dest))
            subprocess.run(["tar", "-xzf", str(download_dest), "-C", str(bank_dir)], check=True)
            _unnest_dynamic_bank(bank_dir)
            marker.write_text("ok", encoding="utf-8")
            download_dest.unlink(missing_ok=True)
            emit("progress", {"stage": "setup", "message": "✅ Đã nạp Dynamic Voice Bank từ R2 client!"})
            return bank_dir
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Lỗi tải Dynamic Bank qua R2 client: {exc}"})

    return None



def get_audio_duration_ms(path: Path) -> int:
    """Read duration in milliseconds directly from WAV header."""
    if not path.is_file():
        return 0
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return int((frames * 1000) / rate) if rate > 0 else 0
    except Exception:  # noqa: BLE001
        return 0


def trim_studio_48k_np(
    audio: np.ndarray,
    sr: int = 48000,
    threshold_db: float = -45.0,
    lead_keep_ms: int = 35,   # Giữ 35ms trước âm đầu bảo vệ phụ âm bật hơi (h-, kh-, ph-, th-, s-)
    tail_keep_ms: int = 95,   # Giữ 95ms đuôi bảo vệ phụ âm tắc cuối (-p, -t, -c, -ch) và âm vang
    fade_in_ms: int = 10,     # 10ms cosine fade-in
    fade_out_ms: int = 15,    # 15ms cosine fade-out
    fade_ms: int | None = None,  # Tương thích ngược nếu caller truyền fade_ms
) -> np.ndarray:
    """Cắt khoảng lặng đầu/cuối bằng Windowed RMS (10ms/5ms hop) và cosine micro-fade ở 48kHz."""
    if audio.size == 0:
        return audio
    orig_dtype = audio.dtype
    if np.issubdtype(orig_dtype, np.integer):
        arr_f = audio.astype(np.float32) / 32768.0
    else:
        arr_f = audio.astype(np.float32)

    thr = 10.0 ** (threshold_db / 20.0)
    win = max(1, int(sr * 0.010))   # 10ms window
    hop = max(1, int(sr * 0.005))   # 5ms hop

    if arr_f.size <= win:
        rms_all = float(np.sqrt(np.mean(arr_f.astype(np.float64) ** 2)))
        if rms_all <= thr:
            return audio[:0]
        start, end = 0, audio.size
    else:
        n_frames = 1 + (arr_f.size - win) // hop
        csum = np.concatenate(([0.0], np.cumsum(arr_f.astype(np.float64) ** 2)))
        starts = np.arange(n_frames) * hop
        frame_rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / float(win)))
        active = np.flatnonzero(frame_rms > thr)
        if active.size == 0:
            return audio[:0]
        lead = int(sr * lead_keep_ms / 1000)
        tail = int(sr * tail_keep_ms / 1000)
        start = max(0, int(starts[active[0]]) - lead)
        end = min(audio.size, int(starts[active[-1]] + win) + tail)

    out = audio[start:end].copy()
    eff_in = fade_ms if fade_ms is not None else fade_in_ms
    eff_out = fade_ms if fade_ms is not None else fade_out_ms

    if out.size > 2:
        if eff_in > 0:
            fl_in = min(int(sr * eff_in / 1000), out.size // 2)
            if fl_in > 1:
                t = np.linspace(0.0, 1.0, fl_in, dtype=np.float32)
                ramp_in = 0.5 * (1.0 - np.cos(np.pi * t))
                if np.issubdtype(orig_dtype, np.integer):
                    out[:fl_in] = np.round(out[:fl_in].astype(np.float32) * ramp_in).astype(orig_dtype)
                else:
                    out[:fl_in] = (out[:fl_in].astype(np.float32) * ramp_in).astype(orig_dtype)
        if eff_out > 0:
            fl_out = min(int(sr * eff_out / 1000), out.size // 2)
            if fl_out > 1:
                t = np.linspace(0.0, 1.0, fl_out, dtype=np.float32)
                ramp_out = 0.5 * (1.0 + np.cos(np.pi * t))
                if np.issubdtype(orig_dtype, np.integer):
                    out[-fl_out:] = np.round(out[-fl_out:].astype(np.float32) * ramp_out).astype(orig_dtype)
                else:
                    out[-fl_out:] = (out[-fl_out:].astype(np.float32) * ramp_out).astype(orig_dtype)
    return out


def compress_internal_silence_48k_np(
    audio: np.ndarray,
    sr: int = 48000,
    threshold_db: float = -48.0,
    min_silence_ms: int = 300,
    target_silence_ms: int = 180,
    crossfade_ms: int = 16,
) -> tuple[np.ndarray, bool]:
    """Giai đoạn 1: Nén nhẹ khoảng lặng nội bộ thật (< -48dB, >= 300ms) xuống 180ms, không chém tiếng lấy hơi."""
    if audio.size < int(sr * 0.5):
        return audio, False
    orig_dtype = audio.dtype
    arr_f = (audio.astype(np.float32) / 32768.0) if np.issubdtype(orig_dtype, np.integer) else audio.astype(np.float32)

    thr = 10.0 ** (threshold_db / 20.0)
    win = max(1, int(sr * 0.010))
    hop = max(1, int(sr * 0.005))
    n_frames = 1 + (arr_f.size - win) // hop
    if n_frames < 10:
        return audio, False

    csum = np.concatenate(([0.0], np.cumsum(arr_f.astype(np.float64) ** 2)))
    starts = np.arange(n_frames) * hop
    frame_rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / float(win)))
    is_silent = frame_rms < thr

    min_frames = max(1, int(min_silence_ms / 5))
    target_samples = int(sr * target_silence_ms / 1000)
    xfade = max(2, int(sr * crossfade_ms / 1000))

    # Tìm các vùng lặng nằm giữa câu (không tính đầu/đuôi)
    cuts: list[tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if not is_silent[i]:
            i += 1
            continue
        j = i
        while j < n_frames and is_silent[j]:
            j += 1
        if i > 0 and j < n_frames and (j - i) >= min_frames:
            seg_start = int(starts[i])
            seg_end = min(arr_f.size, int(starts[j - 1] + win))
            if seg_end - seg_start > target_samples + xfade:
                keep_left = target_samples // 2
                keep_right = target_samples - keep_left
                cut_s = seg_start + keep_left
                cut_e = seg_end - keep_right
                if cut_e > cut_s + xfade:
                    cuts.append((cut_s, cut_e))
        i = j

    if not cuts:
        return audio, False

    pieces: list[np.ndarray] = []
    cursor = 0
    for cut_s, cut_e in cuts:
        left_end = min(arr_f.size, cut_s + xfade // 2)
        right_start = max(0, cut_e - xfade // 2)
        pieces.append(arr_f[cursor:left_end])
        # Equal-power crossfade nối hai mép lặng
        if right_start + xfade <= arr_f.size and (left_end - cursor) >= xfade:
            t = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
            g_out = np.cos(0.5 * np.pi * t)
            g_in = np.sin(0.5 * np.pi * t)
            tail_seg = pieces[-1][-xfade:]
            head_seg = arr_f[right_start : right_start + xfade]
            if tail_seg.size == xfade and head_seg.size == xfade:
                pieces[-1] = pieces[-1][:-xfade]
                pieces.append(tail_seg * g_out + head_seg * g_in)
                cursor = right_start + xfade
                continue
        cursor = cut_e
    pieces.append(arr_f[cursor:])

    merged_f = np.concatenate(pieces) if pieces else arr_f
    if np.issubdtype(orig_dtype, np.integer):
        return np.clip(np.round(merged_f * 32768.0), -32768, 32767).astype(orig_dtype), True
    return merged_f.astype(orig_dtype), True


def measure_edge_rasp_48k(
    audio: np.ndarray,
    sr: int = 48000,
    edge_ms: int = 200,
    cutoff_hz: int = 7000,
) -> float:
    """Đo tỷ lệ phần trăm năng lượng dải siêu cao (>7kHz) ở mép câu 200ms tại 48kHz.

    Tỷ lệ edge_rasp <= 1.0% là đạt chuẩn Studio không rè kim loại.
    """
    arr = np.asarray(audio).squeeze()
    if arr.ndim != 1 or arr.size < 128:
        return 0.0
    if not np.all(np.isfinite(arr)):
        return 0.0

    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32)

    peak_rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if peak_rms < 1e-4:
        return 0.0

    n = int(sr * edge_ms / 1000)
    edges = [arr] if arr.size < 2 * n else [arr[:n], arr[-n:]]
    worst = 0.0
    for e in edges:
        if e.size < 128:
            continue
        edge_rms = float(np.sqrt(np.mean(e.astype(np.float64) ** 2)))
        if edge_rms < 1e-4:
            continue
        power = np.abs(np.fft.rfft(e * np.hanning(e.size))) ** 2
        total_p = float(np.sum(power))
        if total_p < 1e-10:
            continue
        k = int(len(power) * cutoff_hz / (sr / 2))
        worst = max(worst, float(np.sum(power[k:])) / (total_p + 1e-12))
    return 100.0 * worst


def trim_and_fit_clip_vieneu(
    input_wav: Path,
    output_wav: Path,
    target_slot_ms: int,
    desired_speed: float = 1.0,
    max_speed: float = 1.25,
    stats: dict[str, int] | None = None,
    urgent_presence: bool = False,
) -> int:
    """Trim leading/trailing silence from VieNeu-TTS output and auto-speedup to fit target_slot_ms."""
    if not input_wav.is_file() or input_wav.stat().st_size <= 44:
        return 0

    trim_tmp = output_wav.with_suffix(".trim.wav")
    trimmed_ok = False
    try:
        with wave.open(str(input_wav), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n = wf.getnframes()
            if ch == 1 and sw == 2 and sr > 0:
                raw_bytes = wf.readframes(n)
                raw_samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                trimmed = trim_studio_48k_np(raw_samples, sr=sr)
                if trimmed.size > 0:
                    trimmed_int16 = (np.clip(trimmed, -1.0, 1.0) * 32767.0).astype(np.int16)
                    with wave.open(str(trim_tmp), "wb") as out_wf:
                        out_wf.setnchannels(1)
                        out_wf.setsampwidth(2)
                        out_wf.setframerate(sr)
                        out_wf.writeframes(trimmed_int16.tobytes())
                    trimmed_ok = True
    except Exception:  # noqa: BLE001, S110
        pass

    if not trimmed_ok:
        # Fallback qua ffmpeg silenceremove nếu đọc wave lỗi
        trim_filter = (
            "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB,"
            "areverse,"
            "silenceremove=start_periods=1:start_duration=0.12:start_threshold=-45dB,"
            "areverse,"
            "aresample=48000,aformat=sample_fmts=s16:channel_layouts=mono"
        )
        res = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(input_wav), "-af", trim_filter, str(trim_tmp)],
            check=False,
        )
        trimmed_ok = res.returncode == 0 and trim_tmp.is_file() and trim_tmp.stat().st_size > 44

    work_wav = trim_tmp if trimmed_ok else input_wav

    # 1.5 Giai đoạn 1: Nếu clip vượt slot > 1.05x, nén nhẹ khoảng lặng nội bộ thật (< -48dB, >= 300ms) -> 180ms
    cur_ms = get_audio_duration_ms(work_wav)
    if cur_ms <= 0:
        trim_tmp.unlink(missing_ok=True)
        return 0

    if target_slot_ms > 0 and (cur_ms / float(target_slot_ms)) > 1.05:
        try:
            with wave.open(str(work_wav), "rb") as wf:
                sr_c = wf.getframerate()
                nch_c = wf.getnchannels()
                sw_c = wf.getsampwidth()
                raw_c = wf.readframes(wf.getnframes())
            if nch_c == 1 and sw_c == 2 and sr_c > 0:
                arr_c = np.frombuffer(raw_c, dtype=np.int16)
                comp_arr, did_comp = compress_internal_silence_48k_np(arr_c, sr=sr_c)
                if did_comp and comp_arr.size > 0:
                    with wave.open(str(trim_tmp), "wb") as wout:
                        wout.setnchannels(1)
                        wout.setsampwidth(2)
                        wout.setframerate(sr_c)
                        wout.writeframes(comp_arr.tobytes())
                    work_wav = trim_tmp
                    cur_ms = int(comp_arr.size * 1000 / sr_c)
                    if stats is not None:
                        stats["silence_compressed"] = stats.get("silence_compressed", 0) + 1
        except Exception:  # noqa: BLE001, S110
            pass

    # 2. Giai đoạn 2: Tính toán tốc độ đọc tối ưu (<= 1.05x giữ 1.0x, trần mềm max_speed)
    base_speed = float(desired_speed or 1.0)
    needed_speed = cur_ms / float(target_slot_ms) if target_slot_ms > 0 else 1.0

    final_speed = max(base_speed, needed_speed) if needed_speed > 1.05 else base_speed
    final_speed = max(0.80, min(max_speed, final_speed))

    if stats is not None and final_speed > 1.05:
        stats["sped_105"] = stats.get("sped_105", 0) + 1
        if final_speed > 1.15:
            stats["sped_115"] = stats.get("sped_115", 0) + 1
        if final_speed > 1.20:
            stats["sped_120"] = stats.get("sped_120", 0) + 1

    # 3. Áp dụng ffmpeg atempo (và sắc thái hành động nhẹ nếu urgent_presence=True)
    if abs(final_speed - 1.0) >= 0.03 or urgent_presence:
        sped_tmp = output_wav.with_suffix(".sped.wav")
        if urgent_presence:
            # Nhỉnh cao độ +2% (~0.34 bán cung) + nhấn presence 2.8kHz (+2.4dB) giúp câu hô gấp căng và thoát tiếng hơn
            src_sr = 48000
            try:
                with wave.open(str(work_wav), "rb") as wf_sr:
                    sr_val = wf_sr.getframerate()
                    if sr_val > 0:
                        src_sr = sr_val
            except Exception:  # noqa: BLE001, S110
                pass
            eff_tempo = max(0.5, min(2.0, final_speed / 1.02))
            af_chain = (
                f"equalizer=f=2800:t=q:w=1.2:g=2.4,asetrate={src_sr}*1.02,"
                f"aresample=48000,atempo={eff_tempo:.3f},alimiter=limit=0.95"
            )
        else:
            af_chain = f"atempo={final_speed:.3f}"
        res_sped = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(work_wav),
                "-filter:a",
                af_chain,
                "-ar",
                "48000",
                str(sped_tmp),
            ],
            check=False,
        )
        if res_sped.returncode == 0 and sped_tmp.is_file() and sped_tmp.stat().st_size > 44:
            trim_tmp.unlink(missing_ok=True)
            sped_tmp.replace(output_wav)
            return get_audio_duration_ms(output_wav)
        sped_tmp.unlink(missing_ok=True)

    if work_wav != output_wav:
        work_wav.replace(output_wav)
    trim_tmp.unlink(missing_ok=True)
    return get_audio_duration_ms(output_wav)


def compute_pause_offset_ms(pause_before_ms: int, clip_ms: int, slot_ms: int) -> int:
    """Khoảng lặng kịch tính trước câu: chỉ lùi khi còn chỗ trống trong khung."""
    if pause_before_ms <= 0:
        return 0
    slack = slot_ms - clip_ms - 50
    return max(0, min(int(pause_before_ms), slack))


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
    max_push_ms: int = 280,
    safe_gap_ms: int = SAFE_GAP_MS,
    gap_hints: list[int] | None = None,
) -> tuple[list[tuple[int, Path]], int]:
    """Chống va chạm timeline Layer 2: Bounded Push <= 280ms với Dynamic Breath Gap.

    Nhận danh sách (start_ms, clip_path), trả về (adjusted_placed, pushed_count).
    """
    order = sorted(range(len(placed)), key=lambda i: placed[i][0])
    adjusted_placed: list[tuple[int, Path]] = []
    prev_end = 0
    pushed = 0
    for pos, orig_idx in enumerate(order):
        start_ms, clip_path = placed[orig_idx]
        clip_ms = get_audio_duration_ms(clip_path) if clip_path.is_file() else 0
        req_gap = gap_hints[orig_idx] if (gap_hints is not None and orig_idx < len(gap_hints)) else safe_gap_ms
        start = start_ms
        if pos > 0 and start < prev_end + req_gap:
            start = min(prev_end + req_gap, start_ms + max_push_ms)
            pushed += 1
        adjusted_placed.append((start, clip_path))
        prev_end = start + clip_ms
    return adjusted_placed, pushed


def create_sample_accurate_timeline_48k(
    placed: list[tuple[int, Path]],
    out_wav: Path,
    total_ms: int,
) -> None:
    """Place 48kHz 16-bit mono wav clips onto an absolute millisecond timeline with zero drift.

    Uses integer sample index arithmetic to eliminate floating-point rounding errors
    and Equal-Power Crossfade (cos/sin) to prevent clipping when cues overlap.
    """
    sample_rate = 48000
    max_placed_end_ms = 0
    for st_ms, p in placed:
        dur = get_audio_duration_ms(p) if p.is_file() else 0
        max_placed_end_ms = max(max_placed_end_ms, st_ms + dur)

    target_total_ms = max(int(total_ms or 0), max_placed_end_ms + 2000)
    total_samples = int((target_total_ms * sample_rate) // 1000)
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

            start_sample = int((target_start_ms * sample_rate) // 1000)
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
                overlap_ms = (overlap_samples * 1000) / sample_rate
                xf_ms = max(30, min(50, overlap_ms)) if overlap_ms >= 30 else overlap_ms
                xf_samples = min(int((xf_ms * sample_rate) // 1000), usable_len)
                if xf_samples > 1:
                    lead_out = timeline[start_sample : start_sample + xf_samples]
                    blended, remainder = equal_power_crossfade_np(lead_out, clip_data, xf_samples)
                    timeline[start_sample : start_sample + xf_samples] = blended
                    timeline[start_sample + xf_samples : end_sample] = remainder
                else:
                    timeline[start_sample:end_sample] = clip_data
                if prev_end_sample > end_sample:
                    timeline[end_sample:prev_end_sample] = 0
                prev_end_sample = end_sample
            else:
                timeline[start_sample:end_sample] = clip_data
                prev_end_sample = max(prev_end_sample, end_sample)

        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "assembly", "message": f"⚠️ Bỏ qua clip lỗi {clip_path.name}: {exc}"})

    with wave.open(str(out_wav), "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(sample_rate)
        out_wf.writeframes(timeline.tobytes())


def export_story_clips_vieneu(
    placed_clips: list[tuple[int, Path, int]], clips_dir: Path, total_cues: int
) -> Path:
    """Chế độ clips cho VieNeu-TTS 48kHz: đóng gói từng clip + manifest.json vào tar."""
    manifest = {
        str(idx): {"file": path.name, "ms": dur_ms}
        for idx, path, dur_ms in placed_clips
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
        },
    )
    emit("progress", {"stage": "done", "message": f"🎉 Đã đọc xong {len(manifest)} câu truyện (VieNeu-TTS 48kHz)."})
    return tar_path


def main() -> None:
    clean_job_dir(JOB_DIR)
    if not CONFIG_PATH.is_file():
        emit("error", {"message": f"Không tìm thấy file cấu hình `{CONFIG_PATH}`"})
        sys.exit(1)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ensure_vieneu_installed()

    from vieneu import Vieneu  # type: ignore[import-untyped]

    cues: list[dict] = cfg.get("cues") or []
    total_ms = int(cfg.get("total_ms") or 0)
    if not total_ms and cues:
        total_ms = max(int(c.get("end_ms", 0)) for c in cues) + 5000

    emit("progress", {"stage": "setup", "message": "🚀 Đang khởi động mô hình VieNeu-TTS v3 Turbo 48kHz..."})
    tts = Vieneu()

    # Retrieve available preset voices safely
    discovered_voices: set[str] = set()
    try:
        raw_presets = tts.list_preset_voices()
        if isinstance(raw_presets, list):
            for item in raw_presets:
                if isinstance(item, (list, tuple)):
                    for part in item:
                        if isinstance(part, str) and part.strip():
                            discovered_voices.add(part.strip())
                elif isinstance(item, str) and item.strip():
                    discovered_voices.add(item.strip())
    except Exception:  # noqa: BLE001, S110
        pass

    voice_bank_dir = ensure_voice_bank(JOB_DIR, cfg)
    dynamic_bank_dir = ensure_dynamic_voice_bank(JOB_DIR, cfg)

    enrolled_clone_voices: set[str] = set()
    clone_ref_paths: dict[str, str] = {}
    clone_temp = max(0.40, min(1.0, float(cfg.get("clone_temperature") or 0.70)))
    for vid, ventry in (cfg.get("voices") or {}).items():
        if not isinstance(ventry, dict) or ventry.get("mode") != "clone":
            continue
        ref_p = str(ventry.get("ref_path") or "").strip()
        if not ref_p or not Path(ref_p).is_file():
            continue
        try:
            if hasattr(tts, "add_voice"):
                tts.add_voice(vid, ref_p, denoise=True, use_ref_codes=False)
                enrolled_clone_voices.add(vid)
            else:
                clone_ref_paths[vid] = ref_p
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "setup", "message": f"⚠️ Fallback clone `{vid}` qua ref_audio: {exc}"})
            clone_ref_paths[vid] = ref_p
    if enrolled_clone_voices or clone_ref_paths:
        n_enrolled = len(enrolled_clone_voices) + len(clone_ref_paths)
        emit("progress", {"stage": "setup", "message": f"🧬 Đã nạp {n_enrolled} giọng nhân bản nhân vật chính vào VieNeu-TTS!"})

    clips_mode = cfg.get("timing") == "clips"
    placed_clips: list[tuple[int, Path, int]] = []
    clips_dir = JOB_DIR / "vieneu_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    placed: list[tuple[int, Path]] = []
    placed_meta: list[tuple[str, str]] = []
    pacing_stats: dict[str, int] = {
        "silence_compressed": 0,
        "sped_105": 0,
        "sped_115": 0,
        "sped_120": 0,
    }

    total_cues = len(cues)
    emit("progress", {"stage": "tts", "message": f"🎬 [VieNeu-TTS] Bắt đầu tổng hợp {total_cues} câu thoại chuẩn 48kHz..."})

    for idx, cue in enumerate(cues):
        start_ms = int(cue.get("start_ms") or 0)
        preset_id = str(cue.get("voice_preset_id") or "").strip()
        actor_id = str(cue.get("voice_actor") or cue.get("character") or preset_id).strip()
        emotion = str(cue.get("emotion") or cue.get("style") or "normal").strip()
        gender = str(cue.get("gender") or "male").strip().lower()

        raw_text = str(cue.get("speak_text") or cue.get("text") or "")
        nonverbal = cue.get("nonverbal_cue")
        prompt_text = build_vieneu_text_prompt(raw_text, nonverbal)
        text = cushion_short_text_vieneu(prompt_text)
        if not text:
            emit("tts_progress", {"done": idx + 1, "total": total_cues})
            continue

        raw_clip = clips_dir / f"clip_{idx:05d}_raw.wav"
        fit_clip = (clips_dir / f"clip_{idx}.wav") if clips_mode else (clips_dir / f"clip_{idx:05d}.wav")

        # Tính toán thời lượng hiển thị phụ đề và khoảng cách tới câu kế tiếp
        end_ms = int(cue.get("end_ms") or (start_ms + 2000))
        cue_dur_ms = max(400, end_ms - start_ms)

        raw_slot_max = cue.get("slot_max_ms")
        if raw_slot_max is not None and int(raw_slot_max) > 0:
            gap_to_next = int(raw_slot_max)
        elif idx + 1 < len(cues):
            next_start = int(cues[idx + 1].get("start_ms") or (end_ms + 5000))
            gap_to_next = max(250, next_start - start_ms - 80)
        else:
            gap_to_next = max(cue_dur_ms + 2000, 5000)

        # Visual slot limit: Nới nhẹ (+500ms hoặc 1.25x), tránh ép nói gấp khi cảnh còn trống
        visual_limit = max(cue_dur_ms + 500, int(cue_dur_ms * 1.25))
        target_slot_ms = max(250, min(visual_limit, gap_to_next))

        words = re.sub(r"\[[^\]]+\]|\.{2,}", " ", text).split()
        word_count = len(words)
        cue_desired_speed = float(cue.get("speed") or 1.0)
        is_urgent_cue = float(cue.get("tension") or 0.5) >= 0.80
        if word_count <= 4:
            # Miễn trừ ép tăng tốc vì tràn slot cho câu ngắn, nhưng vẫn giữ tốc độ hành động chủ động nếu có
            target_slot_ms = max(target_slot_ms, min(cue_dur_ms + 2000, gap_to_next))
            max_speed_clip = max(1.0, min(1.18, cue_desired_speed)) if cue_desired_speed > 1.03 else 1.0
        else:
            max_speed_clip = 1.25

        # 0. Priority 0: Enrolled actor clone voices (mode="clone_cast")
        if preset_id in enrolled_clone_voices:
            chosen_voice = preset_id
            ref_audio_path = None
        elif preset_id in clone_ref_paths:
            chosen_voice = "Hải Đăng" if gender == "male" else "Mai Anh"
            ref_audio_path = clone_ref_paths[preset_id]
        else:
            # 1. First priority: Dynamic Reference Bank (character actor + emotion)
            ref_dynamic = resolve_vieneu_dynamic_ref(dynamic_bank_dir, actor_id, emotion) if dynamic_bank_dir else None

            # 2. Second priority: Native voices
            matched_native_voice = (
                preset_id if preset_id in VIENEU_NATIVE_VOICES
                else (
                    VIENEU_VOICE_MAP.get(preset_id.lower())
                    or VIENEU_VOICE_MAP.get(preset_id.lower().replace(" ", "_"))
                    or VIENEU_VOICE_MAP.get(preset_id.lower().replace("_", " "))
                )
            )
            if not matched_native_voice and preset_id in discovered_voices:
                matched_native_voice = preset_id

            # 3. Third priority: Static preset voice bank
            preset_wav = voice_bank_dir / f"{preset_id}.wav"
            ref_audio_path = (
                str(ref_dynamic)
                if ref_dynamic
                else (str(preset_wav) if (preset_wav.is_file() and not matched_native_voice) else None)
            )

            # Fallback to default preset names if ref_audio is not available
            default_voice_name = "Hải Đăng" if gender == "male" else "Mai Anh"
            chosen_voice = matched_native_voice or default_voice_name

        try:
            if preset_id in enrolled_clone_voices:
                audio = tts.infer(text=text, voice=chosen_voice, use_ref_codes=False, temperature=clone_temp)
            elif preset_id in clone_ref_paths:
                audio = tts.infer(text=text, ref_audio=ref_audio_path, denoise=True, use_ref_codes=False, temperature=clone_temp)
            elif ref_audio_path:
                audio = tts.infer(text=text, ref_audio=ref_audio_path, denoise=True)
            else:
                audio = tts.infer(text=text, voice=chosen_voice)

            # VieNeu-TTS outputs 48kHz audio array
            tts.save(audio, str(raw_clip))

            if clips_mode:
                shutil.move(raw_clip, fit_clip)
                with wave.open(str(fit_clip), "r") as wf:
                    dur_ms = int(wf.getnframes() / float(wf.getframerate()) * 1000)
                placed_clips.append((idx, fit_clip, dur_ms))
            else:
                # Dọn sạch silence thừa đầu/đuôi, nén lặng nội bộ (-48dB) và auto-speedup mềm
                trim_and_fit_clip_vieneu(
                    input_wav=raw_clip,
                    output_wav=fit_clip,
                    target_slot_ms=target_slot_ms,
                    desired_speed=cue_desired_speed,
                    max_speed=max_speed_clip,
                    stats=pacing_stats,
                    urgent_presence=is_urgent_cue,
                )
                raw_clip.unlink(missing_ok=True)
                placed.append((start_ms, fit_clip))
                placed_meta.append(
                    (
                        str(cue.get("character") or preset_id or "").strip().lower(),
                        prompt_text.strip(),
                    )
                )
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "tts", "message": f"⚠️ Lỗi câu #{idx + 1} ({text[:30]}...): {exc}"})

        if (idx + 1) % 25 == 0:
            _clear_cuda_cache()

        emit("tts_progress", {"done": idx + 1, "total": total_cues})

    if clips_mode:
        export_story_clips_vieneu(placed_clips, clips_dir, total_cues)
        return

    # Chống va chạm timeline: sort đồng bộ theo start_ms trước khi tính Dynamic Breath Gap
    if placed:
        paired = sorted(zip(placed, placed_meta, strict=False), key=lambda pair: pair[0][0])
        placed = [p for p, _ in paired]
        placed_meta = [m for _, m in paired]

    gap_hints: list[int] = []
    for p_idx in range(len(placed)):
        if p_idx == 0:
            gap_hints.append(0)
            continue
        prev_spk, prev_txt = placed_meta[p_idx - 1]
        cur_spk, _ = placed_meta[p_idx]
        if prev_spk and cur_spk and prev_spk != cur_spk:
            gap_hints.append(115)
        elif prev_txt and not prev_txt.endswith(("...", "…")) and prev_txt[-1] in ".!?":
            gap_hints.append(95)
        else:
            gap_hints.append(55)

    adjusted_placed, pushed = adjust_placements_bounded_push(
        placed,
        max_push_ms=280,
        safe_gap_ms=SAFE_GAP_MS,
        gap_hints=gap_hints,
    )

    if pushed:
        emit("progress", {"stage": "assembly", "message": f"↪️ Lùi nhẹ {pushed} câu (<= 280ms) theo khoảng thở động."})

    emit(
        "progress",
        {
            "stage": "assembly",
            "message": (
                f"📊 [Pacing Stats] nén lặng nội bộ: {pacing_stats['silence_compressed']} | "
                f"atempo >1.05x: {pacing_stats['sped_105']}, >1.15x: {pacing_stats['sped_115']}, "
                f">1.20x: {pacing_stats['sped_120']} | đẩy lùi: {pushed}"
            ),
        },
    )

    emit("progress", {"stage": "assembly", "message": "🧩 Đang ghép nối timeline 48kHz sample-accurate (0.0ms drift)..."})
    dub_wav_48k = JOB_DIR / "dub_voice_48k.wav"
    create_sample_accurate_timeline_48k(adjusted_placed, dub_wav_48k, total_ms)

    output_format = str(cfg.get("output_format") or "flac").strip().lower()
    final_output = JOB_DIR / f"dubbed_chunk.{output_format}"

    # Export lossless flac 48kHz
    emit("progress", {"stage": "export", "message": "📦 Đang xuất âm thanh thuyết minh lossless 48kHz FLAC..."})
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(dub_wav_48k),
            "-c:a",
            "flac",
            "-ar",
            "48000",
            str(final_output),
        ],
        check=True,
    )

    emit(
        "done_audio_only",
        {
            "audio_remote_path": str(final_output),
            "total_cues": total_cues,
            "size_bytes": final_output.stat().st_size if final_output.exists() else 0,
        },
    )
    emit("progress", {"stage": "done", "message": "🎉 Hoàn tất tổng hợp âm thanh VieNeu-TTS 48kHz thành công!"})


if __name__ == "__main__":
    main()
