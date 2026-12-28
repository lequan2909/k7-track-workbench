"""Colab Worker v11: VoxCPM2 48kHz Controllable Cloning & Acting Studio Worker.

Standalone script executed on Google Colab T4 16GB (no imports from `thuyet_minh`).
Uses `openbmb/VoxCPM2` (48kHz native AudioVAE V2 output) with cached per-speaker
reference audio (`build_prompt_cache`) and inline AGY acting guidance `({style})text`.

DSP & Assembly Pipeline (Studio 48kHz - identical to v8/v10):
1. Generate 48kHz speech via VoxCPM2 Controllable Cloning (or Voice Design fallback).
2. Windowed RMS silence trim (-45dB, 10ms win / 5ms hop, 35ms lead / 95ms tail, cosine fade).
3. Internal silence compression (-48dB, >=300ms -> 180ms with 16ms equal-power crossfade).
4. Soft speedup <= 1.25x + urgent_presence (tension >= 0.80) with alimiter=limit=0.95.
5. Dynamic Breath Gap (115ms speaker switch / 95ms sentence end / 55ms continuation)
   + Bounded Push (<= 280ms) + Zero Double-Talk Equal-Power Crossfade (45ms).
6. Sample-accurate 48kHz timeline (0.0ms drift) exported to lossless 48kHz FLAC.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import wave
from pathlib import Path

import numpy as np

JOB_DIR = Path("/content/job")
CONFIG_PATH = Path("/content/tm_config.json")
TARGET_SR = 48000
SAFE_GAP_MS = 55
MAX_BOUNDED_PUSH_MS = 280
CROSSFADE_MS = 45

KEEP_IN_JOB_DIR = {"voice_bank", "dynamic_bank", "omnivoice_bank"}

VIENEU_NATIVE_VOICES: dict[str, str] = {
    "Hải Đăng": "Hải Đăng",
    "Adam bựa": "Adam bựa",
    "Quốc Tuấn": "Quốc Tuấn",
    "Phạm Tuyên": "Phạm Tuyên",
    "Xuân Vĩnh": "Xuân Vĩnh",
    "Adam": "Adam",
    "Thiện Minh": "Thiện Minh",
    "Thái Sơn": "Thái Sơn",
    "Đức Trí": "Đức Trí",
    "Thiền Tâm Đức": "Thiền Tâm Đức",
    "Thanh Bình": "Thanh Bình",
    "Minh Đức": "Minh Đức",
    "Minh Triết": "Minh Triết",
    "Trúc Ly": "Trúc Ly",
    "Đoan Trang": "Đoan Trang",
    "Ngọc Huyền": "Ngọc Huyền",
    "Ngọc Linh": "Ngọc Linh",
    "Quỳnh Anh": "Quỳnh Anh",
    "Thục Đoan": "Thục Đoan",
    "Mỹ Duyên": "Mỹ Duyên",
    "Kim Thanh": "Kim Thanh",
    "Thùy Dung": "Thùy Dung",
    "Mai Anh": "Mai Anh",
}

LEGACY_VOICE_ALIASES: dict[str, str] = {
    "enceladus": "Hải Đăng",
    "alnilam": "Thái Sơn",
    "orus": "Phạm Tuyên",
    "puck": "Adam bựa",
    "charon": "Đức Trí",
    "umbriel": "Thiền Tâm Đức",
    "zephyr": "Trúc Ly",
    "kore": "Đoan Trang",
    "aoede": "Ngọc Huyền",
    "leda": "Ngọc Linh",
    "ly": "Mai Anh",
    "callirrhoe": "Mỹ Duyên",
    "preset_vi_teen_male": "Quốc Tuấn",
    "preset_vi_old_male": "Thiền Tâm Đức",
    "preset_vi_child_boy": "preset_vi_child_boy",
    "preset_vi_child_girl": "preset_vi_child_girl",
}

_VOICE_LOOKUP: dict[str, str] = {
    **{k.lower(): v for k, v in VIENEU_NATIVE_VOICES.items()},
    **{k.lower(): v for k, v in LEGACY_VOICE_ALIASES.items()},
}

_EMOTION_CONTROL_MAP: dict[str, str] = {
    "angry": "angry, intense, firm tone",
    "anger": "angry, intense, firm tone",
    "furious": "furious, shouting, urgent tone",
    "sad": "sad, soft, emotional tone",
    "sadness": "sad, soft, emotional tone",
    "despair": "sorrowful, heavy, trembling tone",
    "happy": "cheerful, bright, energetic tone",
    "joy": "cheerful, bright, energetic tone",
    "excited": "excited, lively, slightly faster pace",
    "fear": "anxious, tense, nervous tone",
    "scared": "scared, shaky, urgent tone",
    "surprise": "surprised, expressive tone",
    "whisper": "quiet, hushed whisper",
    "whispering": "quiet, hushed whisper",
    "affection": "gentle, warm, tender tone",
    "disgust": "sharp, disdainful tone",
    "playful": "playful, teasing, lively tone",
    "teasing": "playful, teasing, lively tone",
    "urgent": "urgent, breathless, fast pace",
    "shouting": "loud, shouting, high energy",
}

_NEUTRAL_STYLES = {"", "normal", "neutral", "natural", "default", "conversation", "sfx"}


def emit(event: str, **payload) -> None:
    print(f"[THUYETMINH] {json.dumps({'event': event, **payload}, ensure_ascii=False)}", flush=True)


def run_with_heartbeat(cmd: list[str], stage: str, label: str, interval_sec: int = 12) -> None:
    stop = threading.Event()

    def _hb() -> None:
        elapsed = 0
        while not stop.wait(interval_sec):
            elapsed += interval_sec
            emit("progress", stage=stage, message=f"⏳ [{label}] Đang xử lý... ({elapsed}s)")

    t = threading.Thread(target=_hb, daemon=True)
    t.start()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-800:]
            raise RuntimeError(f"{label} thất bại (exit {proc.returncode}): {err}")
    finally:
        stop.set()
        t.join(timeout=2)


def ensure_voxcpm_installed() -> None:
    """Install voxcpm + soundfile on Colab runtime if missing."""
    try:
        import voxcpm  # type: ignore[import-not-found]  # noqa: F401
        return
    except ImportError:
        pass
    emit("progress", stage="setup", message="📦 Đang cài đặt VoxCPM2 (48kHz Diffusion TTS)...")
    run_with_heartbeat(
        [sys.executable, "-m", "pip", "install", "-q", "voxcpm", "soundfile"],
        "setup",
        "Cài đặt package voxcpm",
    )
    emit("progress", stage="setup", message="✅ Đã cài đặt thành công VoxCPM2!")


def resolve_voice_id(cue: dict) -> str:
    raw = str(cue.get("voice_preset_id") or cue.get("voice_actor") or "").strip()
    if raw in VIENEU_NATIVE_VOICES or raw in {"preset_vi_child_boy", "preset_vi_child_girl"}:
        return raw
    mapped = _VOICE_LOOKUP.get(raw.lower())
    if mapped:
        return mapped
    gender = str(cue.get("gender") or "").strip().lower()
    return "Trúc Ly" if gender == "female" else "Hải Đăng"


def build_voxcpm2_control(cue: dict) -> str:
    """Build concise VoxCPM2 style control string from AGY style/emotion/delivery/tension."""
    raw_style = str(cue.get("style") or "").strip()
    raw_emotion = str(cue.get("emotion") or "").strip()
    delivery = str(cue.get("delivery") or "").strip().lower()
    tension = float(cue.get("tension", 0.5) or 0.5)
    desired_speed = float(cue.get("speed") or 1.0)

    parts: list[str] = []
    # Prefer explicit English control style produced by AGY Director for VoxCPM2
    if raw_style and raw_style.lower() not in _NEUTRAL_STYLES:
        mapped = _EMOTION_CONTROL_MAP.get(raw_style.lower())
        parts.append(mapped or raw_style)
    elif raw_emotion and raw_emotion.lower() not in _NEUTRAL_STYLES:
        mapped = _EMOTION_CONTROL_MAP.get(raw_emotion.lower())
        if mapped:
            parts.append(mapped)

    if delivery and delivery not in _NEUTRAL_STYLES:
        if delivery == "whisper" and "whisper" not in " ".join(parts).lower():
            parts.append("quiet whisper")
        elif delivery == "shout" and "shout" not in " ".join(parts).lower():
            parts.append("loud shouting")
        elif delivery == "urgent" and "urgent" not in " ".join(parts).lower():
            parts.append("urgent, fast pace")

    if tension >= 0.85 and not any(k in " ".join(parts).lower() for k in ("urgent", "fast", "shout", "angry", "furious")):
        parts.append("tense, urgent")

    if desired_speed >= 1.12 and not any(k in " ".join(parts).lower() for k in ("fast", "rapid", "brisk")):
        parts.append("rapid, brisk pace")
    elif desired_speed >= 1.06 and not any(k in " ".join(parts).lower() for k in ("fast", "rapid", "brisk")):
        parts.append("fast-paced")

    # Strip parentheses to keep `(control)text` framing valid
    joined = ", ".join(p.strip("() ") for p in parts if p.strip())
    return joined[:110].strip(", ")


def format_voxcpm2_text(text: str, control: str, *, fallback_gender: str = "male", use_design: bool = False) -> str:
    """Format input text for VoxCPM2 Controllable Cloning or Voice Design."""
    clean = re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip()
    if not clean:
        return ""
    if use_design:
        gender_desc = "Young Vietnamese female voice, clear and natural" if fallback_gender == "female" else "Young Vietnamese male voice, clear and natural"
        prefix = f"{gender_desc}, {control}" if control else gender_desc
        return f"({prefix}){clean}"
    if control:
        return f"({control}){clean}"
    return clean


def _normalize_search_key(name: str) -> str:
    return re.sub(r"[^a-z0-9\u00c0-\u024f\u1e00-\u1eff]+", "", (name or "").lower())


def index_voice_bank_wavs(dirs: list[Path]) -> dict[str, Path]:
    """Index all available .wav reference voices, preferring 48kHz dynamic_bank over 24kHz voice_bank."""
    wav_map: dict[str, Path] = {}
    # Order so 48kHz dynamic_bank / custom omnivoice_bank overwrite 24kHz voice_bank
    ordered = sorted(dirs, key=lambda p: (0 if p.name == "voice_bank" else (1 if p.name == "dynamic_bank" else 2)))
    for d in ordered:
        if not d.is_dir():
            continue
        for wav_path in sorted(d.rglob("*.wav")):
            if wav_path.name.startswith("."):
                continue
            stem = wav_path.stem
            # Keep only neutral/main reference clips for stable speaker timbre
            if stem.lower() in {"angry", "happy", "sad"}:
                continue
            wav_map[stem] = wav_path
            wav_map[stem.lower()] = wav_path
            wav_map[_normalize_search_key(stem)] = wav_path
            if stem.lower() in {"normal", "neutral"} and wav_path.parent != d:
                parent_name = wav_path.parent.name
                wav_map[parent_name] = wav_path
                wav_map[parent_name.lower()] = wav_path
                wav_map[_normalize_search_key(parent_name)] = wav_path
    return wav_map


_VOICE_TO_WAV_CANDIDATES: dict[str, tuple[str, ...]] = {
    "Hải Đăng": ("orus", "preset_vi_male"),
    "Quốc Tuấn": ("preset_vi_male_teen", "preset_vi_male_high"),
    "Adam bựa": ("preset_vi_male_teen_high", "preset_vi_chau_tinh_tri", "preset_vi_male_high"),
    "Phạm Tuyên": ("enceladus", "preset_vi_male_middle"),
    "Xuân Vĩnh": ("preset_vi_male_middle_mod", "preset_vi_male_middle"),
    "Minh Đức": ("preset_vi_male_middle", "preset_vi_male"),
    "Thiện Minh": ("preset_vi_dang_khuyet", "preset_vi_male_middle_vlow"),
    "Thiền Tâm Đức": ("preset_vi_male_elder", "umbriel"),
    "Thanh Bình": ("preset_vi_male_middle_mod", "enceladus"),
    "Adam": ("preset_vi_male_high", "preset_vi_male"),
    "Minh Triết": ("fenrir", "preset_vi_male_middle_vlow"),
    "Thái Sơn": ("charon", "preset_vi_male_vlow"),
    "Đức Trí": ("umbriel", "algieba", "preset_vi_male_low"),
    "Trúc Ly": ("aoede", "preset_vi_female_middle"),
    "Đoan Trang": ("preset_vi_female", "preset_vi_tvb_bich_ngoc"),
    "Ngọc Huyền": ("autonoe", "preset_vi_female_vhigh"),
    "Ngọc Linh": ("preset_vi_female_middle_mod", "autonoe"),
    "Quỳnh Anh": ("preset_vi_female_low", "preset_vi_female_middle"),
    "Thục Đoan": ("preset_vi_female_elder", "preset_vi_female"),
    "Mỹ Duyên": ("callirrhoe", "preset_vi_female_teen_mod"),
    "Kim Thanh": ("preset_vi_female_elder_vlow", "preset_vi_female_elder"),
    "Thùy Dung": ("kore", "preset_vi_female_teen"),
    "Mai Anh": ("leda", "preset_vi_female_high"),
    "preset_vi_child_boy": ("preset_vi_child_boy", "preset_vi_child"),
    "preset_vi_child_girl": ("preset_vi_child_girl", "preset_vi_child"),
}


def lookup_reference_wav(voice_id: str, gender: str, wav_map: dict[str, Path]) -> Path | None:
    """Resolve best matching reference .wav path for a voice ID."""
    mapped = _VOICE_TO_WAV_CANDIDATES.get(voice_id, ())
    fallback = ("aoede", "preset_vi_female_middle", "preset_vi_female") if gender == "female" else ("orus", "preset_vi_male", "preset_vi_male_middle")
    candidates = [voice_id, *mapped, *fallback]
    for c in candidates:
        for key in (c, c.lower(), _normalize_search_key(c)):
            p = wav_map.get(key)
            if p is not None and p.is_file():
                return p
    return None


def cleanup_tmp_files() -> None:
    if not JOB_DIR.exists():
        return
    for item in JOB_DIR.iterdir():
        if item.name in KEEP_IN_JOB_DIR:
            continue
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)


def write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = TARGET_SR) -> None:
    arr = np.asarray(samples, dtype=np.float32).squeeze()
    if arr.size == 0:
        arr = np.zeros(int(sr * 0.1), dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(arr)))
    if peak > 0.99:
        arr = arr * (0.95 / peak)
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def read_wav_mono_float(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1)
    return samples, sr


def resample_to_target(input_wav: Path, output_wav: Path) -> None:
    with wave.open(str(input_wav), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
    if sr == TARGET_SR and ch == 1:
        shutil.copy2(input_wav, output_wav)
        return
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(input_wav),
            "-af",
            f"aresample={TARGET_SR}:resampler=soxr",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ],
        check=True,
    )


def trim_silence_rms(
    samples: np.ndarray,
    sr: int,
    *,
    db_thresh: float = -45.0,
    win_ms: float = 10.0,
    hop_ms: float = 5.0,
    lead_ms: float = 35.0,
    tail_ms: float = 95.0,
    fade_ms: float = 12.0,
) -> np.ndarray:
    """Windowed RMS silence trimming with cosine edge fade."""
    if len(samples) < int(sr * 0.08):
        return samples
    win = max(1, int(sr * win_ms / 1000.0))
    hop = max(1, int(sr * hop_ms / 1000.0))
    thresh_lin = 10.0 ** (db_thresh / 20.0)
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-5:
        return samples[: int(sr * 0.05)]
    eff_thresh = max(thresh_lin, peak * 0.006)
    active: list[int] = []
    for pos in range(0, max(1, len(samples) - win + 1), hop):
        rms = float(np.sqrt(np.mean(samples[pos : pos + win] ** 2)))
        if rms >= eff_thresh:
            active.append(pos)
    if not active:
        return samples
    st = max(0, active[0] - int(sr * lead_ms / 1000.0))
    en = min(len(samples), active[-1] + win + int(sr * tail_ms / 1000.0))
    out = samples[st:en].copy()
    fade = min(int(sr * fade_ms / 1000.0), len(out) // 4)
    if fade > 4:
        t = np.linspace(0.0, np.pi * 0.5, fade, dtype=np.float32)
        out[:fade] *= np.sin(t) ** 2
        out[-fade:] *= np.cos(t) ** 2
    return out


def compress_internal_silences(
    samples: np.ndarray,
    sr: int,
    *,
    db_thresh: float = -48.0,
    min_sil_ms: float = 300.0,
    keep_sil_ms: float = 180.0,
    xfade_ms: float = 16.0,
) -> tuple[np.ndarray, bool]:
    """Compress long internal pauses >= 300ms down to 180ms with equal-power crossfade."""
    win = max(1, int(sr * 0.01))
    hop = max(1, int(sr * 0.005))
    thresh = 10.0 ** (db_thresh / 20.0)
    min_sil_n = int(sr * min_sil_ms / 1000.0)
    keep_n = int(sr * keep_sil_ms / 1000.0)
    xfade_n = int(sr * xfade_ms / 1000.0)
    n = len(samples)
    if n < min_sil_n + 2 * keep_n:
        return samples, False

    is_sil = []
    for pos in range(0, max(1, n - win + 1), hop):
        rms = float(np.sqrt(np.mean(samples[pos : pos + win] ** 2)))
        is_sil.append(rms < thresh)

    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(is_sil):
        if is_sil[i]:
            j = i
            while j < len(is_sil) and is_sil[j]:
                j += 1
            s_st = i * hop
            s_en = min(n, j * hop + win)
            if s_st > int(sr * 0.05) and s_en < n - int(sr * 0.05) and (s_en - s_st) >= min_sil_n:
                spans.append((s_st, s_en))
            i = j
        else:
            i += 1
    if not spans:
        return samples, False

    parts: list[np.ndarray] = []
    cursor = 0
    half_keep = keep_n // 2
    for s_st, s_en in spans:
        left_end = min(s_en, s_st + half_keep)
        right_start = max(left_end, s_en - (keep_n - half_keep))
        seg = samples[cursor:left_end]
        if seg.size > 0:
            parts.append(seg)
        cursor = right_start
    if cursor < n:
        parts.append(samples[cursor:])
    if len(parts) <= 1:
        return (parts[0] if parts else samples), False

    out = parts[0].copy()
    for nxt in parts[1:]:
        ov = min(xfade_n, len(out) // 3, len(nxt) // 3)
        if ov > 8:
            t = np.linspace(0.0, np.pi * 0.5, ov, dtype=np.float32)
            blended = out[-ov:] * np.cos(t) + nxt[:ov] * np.sin(t)
            out = np.concatenate([out[:-ov], blended, nxt[ov:]])
        else:
            out = np.concatenate([out, nxt])
    return out, True


def _build_atempo_chain(speed: float) -> str:
    stages: list[str] = []
    rem = float(speed)
    while rem > 2.0:
        stages.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        stages.append("atempo=0.5")
        rem /= 0.5
    stages.append(f"atempo={rem:.4f}")
    return ",".join(stages)


def trim_and_fit_clip(
    *,
    input_wav: Path,
    output_wav: Path,
    target_slot_ms: int,
    desired_speed: float = 1.0,
    max_speed: float = 1.25,
    stats: dict | None = None,
    urgent_presence: bool = False,
) -> int:
    """Trim leading/trailing silence, compress internal gaps, apply soft speedup + urgent presence."""
    samples, sr = read_wav_mono_float(input_wav)
    trimmed = trim_silence_rms(samples, sr)
    dur_ms = int(len(trimmed) / float(sr) * 1000)

    if target_slot_ms > 0 and dur_ms > target_slot_ms:
        compressed, did_compress = compress_internal_silences(trimmed, sr)
        if did_compress:
            trimmed = compressed
            dur_ms = int(len(trimmed) / float(sr) * 1000)
            if stats is not None:
                stats["compressed"] = stats.get("compressed", 0) + 1

    tmp_trimmed = output_wav.with_name(f"{output_wav.stem}_trim.wav")
    write_pcm16_wav(tmp_trimmed, trimmed, sr=sr)

    eff_speed = float(desired_speed or 1.0)
    if target_slot_ms > 0 and dur_ms > target_slot_ms:
        needed = dur_ms / max(150.0, float(target_slot_ms))
        eff_speed = max(eff_speed, min(max_speed, needed))
    eff_speed = max(0.88, min(max_speed, eff_speed))

    if stats is not None:
        if eff_speed > 1.20:
            stats["speed_gt_120"] = stats.get("speed_gt_120", 0) + 1
        elif eff_speed > 1.15:
            stats["speed_gt_115"] = stats.get("speed_gt_115", 0) + 1
        elif eff_speed > 1.05:
            stats["speed_gt_105"] = stats.get("speed_gt_105", 0) + 1

    filters: list[str] = []
    if abs(eff_speed - 1.0) > 0.015:
        filters.append(_build_atempo_chain(eff_speed))
    if urgent_presence:
        filters.append("highpass=f=85,equalizer=f=2800:width_type=q:w=1.2:g=1.8,volume=1.18,alimiter=limit=0.95")

    if not filters:
        shutil.move(str(tmp_trimmed), str(output_wav))
        return dur_ms

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_trimmed),
            "-af",
            ",".join(filters),
            "-ar",
            str(TARGET_SR),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ],
        check=True,
    )
    tmp_trimmed.unlink(missing_ok=True)
    with wave.open(str(output_wav), "rb") as wf:
        return int(wf.getnframes() / float(wf.getframerate()) * 1000)


def _dynamic_breath_gap_ms(prev_cue: dict, next_cue: dict) -> int:
    prev_spk = str(prev_cue.get("character") or prev_cue.get("speaker_id") or "").strip().lower()
    next_spk = str(next_cue.get("character") or next_cue.get("speaker_id") or "").strip().lower()
    if prev_spk and next_spk and prev_spk != next_spk:
        return 115
    prev_txt = str(prev_cue.get("text") or "").strip()
    if prev_txt.endswith((".", "!", "?", "…")):
        return 95
    return SAFE_GAP_MS


def assemble_timeline_48k_flac(placed_clips: list[tuple[dict, Path]], total_ms: int, out_flac: Path) -> None:
    """Sample-accurate 48kHz timeline assembly with Dynamic Breath Gap, Bounded Push, and 45ms crossfade."""
    max_end_ms = max(
        [total_ms]
        + [int(c["end_ms"]) + 4000 for c, _ in placed_clips]
    )
    total_samples = max(TARGET_SR, int(TARGET_SR * max_end_ms / 1000.0) + TARGET_SR * 2)
    timeline = np.zeros(total_samples, dtype=np.float32)

    cursor_samples = 0
    prev_cue: dict | None = None
    pushed_count = 0
    xfade_samples_max = int(TARGET_SR * CROSSFADE_MS / 1000.0)

    for cue, clip_path in placed_clips:
        samples, sr = read_wav_mono_float(clip_path)
        if sr != TARGET_SR:
            resamp = clip_path.with_name(f"{clip_path.stem}_48k.wav")
            resample_to_target(clip_path, resamp)
            samples, sr = read_wav_mono_float(resamp)
            resamp.unlink(missing_ok=True)
        if samples.size == 0:
            continue

        desired_start_samples = max(0, int(TARGET_SR * int(cue["start_ms"]) / 1000.0))
        if prev_cue is not None:
            gap_samples = int(TARGET_SR * _dynamic_breath_gap_ms(prev_cue, cue) / 1000.0)
            min_start = cursor_samples + gap_samples
            if desired_start_samples < min_start:
                max_push_samples = int(TARGET_SR * MAX_BOUNDED_PUSH_MS / 1000.0)
                if (min_start - desired_start_samples) <= max_push_samples:
                    desired_start_samples = min_start
                    pushed_count += 1
                else:
                    # Exceeds 280ms push: crossfade cleanly into previous tail so dialogue never overlaps harshly
                    desired_start_samples = max(0, cursor_samples - min(xfade_samples_max, cursor_samples // 4))

        end_samples = desired_start_samples + len(samples)
        if end_samples > len(timeline):
            timeline = np.pad(timeline, (0, end_samples - len(timeline) + TARGET_SR))

        # Equal-power crossfade if touching previous audio
        if desired_start_samples < cursor_samples:
            ov = min(xfade_samples_max, cursor_samples - desired_start_samples, len(samples) // 2)
            if ov > 8:
                t = np.linspace(0.0, np.pi * 0.5, ov, dtype=np.float32)
                timeline[desired_start_samples : desired_start_samples + ov] *= np.cos(t)
                samples = samples.copy()
                samples[:ov] *= np.sin(t)
        timeline[desired_start_samples:end_samples] += samples
        cursor_samples = end_samples
        prev_cue = cue

    if pushed_count > 0:
        emit("progress", stage="tts", message=f"↪️ Lùi nhẹ {pushed_count} câu (<= {MAX_BOUNDED_PUSH_MS}ms) theo khoảng thở động.")

    final_end = max(cursor_samples + int(TARGET_SR * 0.5), int(TARGET_SR * max(0, total_ms) / 1000.0))
    timeline = timeline[: min(len(timeline), final_end)]

    raw_wav = JOB_DIR / "dub_master_48k.wav"
    write_pcm16_wav(raw_wav, timeline, sr=TARGET_SR)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_wav),
            "-c:a",
            "flac",
            "-compression_level",
            "5",
            str(out_flac),
        ],
        check=True,
    )


def _extract_archives(cfg: dict) -> list[Path]:
    import urllib.request

    dirs: list[Path] = []
    # Check both /content/<archive> (uploaded by colab_runner) and /content/job/<archive>, with R2 fallback
    specs = [
        ("voice_bank.tar.gz", "voice_bank", str(cfg.get("r2_voice_bank_url") or "").strip()),
        ("dynamic_voice_bank_upgrade.tar.gz", "dynamic_bank", str(cfg.get("r2_dynamic_bank_url") or "").strip()),
        ("dynamic_voice_bank_12.tar.gz", "dynamic_bank", ""),
        ("omnivoice_bank.tar.gz", "omnivoice_bank", ""),
    ]
    for arc_name, dst_name, r2_url in specs:
        dst_dir = JOB_DIR / dst_name
        arc_candidates = [Path("/content") / arc_name, JOB_DIR / arc_name]
        found_arc = next((p for p in arc_candidates if p.is_file() and p.stat().st_size > 0), None)
        if found_arc is None and r2_url and not dst_dir.is_dir():
            try:
                dl_path = Path("/content") / arc_name
                urllib.request.urlretrieve(r2_url, str(dl_path))
                found_arc = dl_path
            except Exception as exc:  # noqa: BLE001
                emit("progress", stage="setup", message=f"⚠️ Không tải được `{arc_name}` từ R2: {exc}")
        if found_arc is not None:
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.unpack_archive(str(found_arc), str(dst_dir))
            found_arc.unlink(missing_ok=True)
        if dst_dir.is_dir():
            dirs.append(dst_dir)
    return dirs


def _free_kernel_memory() -> str:
    """Release stale tensors/globals (e.g. from Pyannote) before loading 2B VoxCPM2 on 12.7GB Colab RAM."""
    g = globals()
    for stale_key in ("pipeline", "diar_out", "annotation", "waveform_tensor", "wav_16k"):
        if stale_key in g:
            del g[stale_key]
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        mem_info = Path("/proc/meminfo").read_text(encoding="utf-8")
        for ln in mem_info.splitlines():
            if ln.startswith("MemAvailable:"):
                kb = int(ln.split()[1])
                return f"{kb / (1024**2):.1f} GB"
    except Exception:  # noqa: BLE001, S110
        pass
    return "?"


def _generate_voxcpm2_audio(
    model,
    tts_model,
    prompt_cache_map: dict[str, object],
    *,
    text_input: str,
    ref_wav_path: Path | None,
    seed: int = 42,
):
    """Run VoxCPM2 generation using cached per-speaker prompt_cache when available."""
    import torch

    with torch.inference_mode():
        if ref_wav_path is not None and tts_model is not None and hasattr(tts_model, "build_prompt_cache") and hasattr(tts_model, "_generate_with_prompt_cache"):
            key = str(ref_wav_path)
            if key not in prompt_cache_map:
                prompt_cache_map[key] = tts_model.build_prompt_cache(
                    prompt_text=None,
                    prompt_wav_path=None,
                    reference_wav_path=key,
                )
            prompt_cache = prompt_cache_map[key]
            torch.manual_seed(seed)
            chunks = list(
                tts_model._generate_with_prompt_cache(
                    target_text=text_input,
                    prompt_cache=prompt_cache,
                    min_len=1,
                    max_len=2048,
                    inference_timesteps=8,
                    cfg_value=2.5,
                    retry_badcase=True,
                    retry_badcase_max_times=3,
                    retry_badcase_ratio_threshold=6.0,
                    streaming=False,
                )
            )
            if chunks:
                wav_tensor = chunks[0][0] if isinstance(chunks[0], tuple) else chunks[0]
                if hasattr(wav_tensor, "detach"):
                    return wav_tensor.detach().cpu().numpy().squeeze().astype(np.float32)
                return np.asarray(wav_tensor, dtype=np.float32).squeeze()

        return model.generate(
            text=text_input,
            reference_wav_path=str(ref_wav_path) if ref_wav_path is not None else None,
            cfg_value=2.5,
            inference_timesteps=8,
            min_len=1,
            max_len=2048,
            normalize=False,
            denoise=False,
            retry_badcase=True,
            retry_badcase_max_times=3,
            retry_badcase_ratio_threshold=6.0,
            seed=seed,
        )


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cues = cfg.get("cues") or []
    total_ms = int(cfg.get("total_ms") or 0)
    hf_token = str(cfg.get("hf_token") or "").strip()
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    if not cues:
        raise RuntimeError("Không có câu thoại nào để tổng hợp.")

    cleanup_tmp_files()
    bank_dirs = _extract_archives(cfg)
    wav_map = index_voice_bank_wavs(bank_dirs)
    emit("progress", stage="setup", message=f"📦 Đã nạp {len(wav_map)} khóa giọng mẫu tiếng Việt làm tham chiếu cho VoxCPM2.")

    ensure_voxcpm_installed()
    import torch
    from voxcpm import VoxCPM  # type: ignore[import-not-found]

    avail_ram = _free_kernel_memory()
    emit("progress", stage="setup", message=f"🚀 Đang tải và khởi động OpenBMB/VoxCPM2 48kHz (RAM trống: {avail_ram})...")
    # Khởi tạo khung mô hình ở 16-bit (bfloat16) thay vì float32 để tránh đỉnh RAM >13GB gây OOM Kernel trên Colab 12.7GB
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = VoxCPM.from_pretrained(
            "openbmb/VoxCPM2",
            load_denoiser=False,
            optimize=False,
        )
    finally:
        torch.set_default_dtype(prev_dtype)
    gc.collect()
    tts_model = getattr(model, "tts_model", None)
    model_sr = int(getattr(tts_model, "sample_rate", TARGET_SR))
    emit("progress", stage="setup", message=f"✅ Đã sẵn sàng VoxCPM2 ({model_sr} Hz) trên GPU!")

    clips_dir = JOB_DIR / "voxcpm2_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    placed_clips: list[tuple[dict, Path]] = []
    prompt_cache_map: dict[str, object] = {}
    pacing_stats = {"compressed": 0, "speed_gt_105": 0, "speed_gt_115": 0, "speed_gt_120": 0}
    total_cues = len(cues)

    emit("progress", stage="tts", message=f"🎬 [VoxCPM2] Bắt đầu tổng hợp {total_cues} câu thoại chuẩn 48kHz...")
    for idx, cue in enumerate(cues, 1):
        raw_text = str(cue.get("speak_text") or cue.get("text") or "").strip()
        if not raw_text or str(cue.get("character") or "").upper() == "SFX":
            emit("tts_progress", done=idx, total=total_cues)
            continue

        voice_id = resolve_voice_id(cue)
        gender = str(cue.get("gender") or "male").strip().lower()
        ref_wav = lookup_reference_wav(voice_id, gender, wav_map)
        control = build_voxcpm2_control(cue)
        text_input = format_voxcpm2_text(
            raw_text,
            control,
            fallback_gender=gender,
            use_design=(ref_wav is None),
        )
        if not text_input:
            emit("tts_progress", done=idx, total=total_cues)
            continue

        raw_wav = clips_dir / f"raw_{idx:05d}.wav"
        fit_wav = clips_dir / f"fit_{idx:05d}.wav"

        try:
            audio_arr = _generate_voxcpm2_audio(
                model,
                tts_model,
                prompt_cache_map,
                text_input=text_input,
                ref_wav_path=ref_wav,
                seed=42 + (idx % 7),
            )
            write_pcm16_wav(raw_wav, audio_arr, sr=model_sr)
            if model_sr != TARGET_SR:
                resamp = clips_dir / f"rs_{idx:05d}.wav"
                resample_to_target(raw_wav, resamp)
                resamp.replace(raw_wav)

            slot_max_ms = int(cue.get("slot_max_ms") or 0)
            target_slot_ms = slot_max_ms if slot_max_ms > 0 else max(250, int(cue["end_ms"]) - int(cue["start_ms"]))
            cue_desired_speed = float(cue.get("speed") or 1.0)
            tension = float(cue.get("tension", 0.5) or 0.5)
            is_urgent = (
                tension >= 0.80
                or cue_desired_speed >= 1.08
                or any(w in control.lower() for w in ("urgent", "shout", "angry", "furious", "rapid", "fast"))
            )
            max_speed = 1.30 if is_urgent else 1.25

            trim_and_fit_clip(
                input_wav=raw_wav,
                output_wav=fit_wav,
                target_slot_ms=target_slot_ms,
                desired_speed=cue_desired_speed,
                max_speed=max_speed,
                stats=pacing_stats,
                urgent_presence=is_urgent,
            )
            raw_wav.unlink(missing_ok=True)
            placed_clips.append((cue, fit_wav))
        except Exception as exc:  # noqa: BLE001
            emit("progress", stage="tts", message=f"⚠️ [VoxCPM2] Bỏ qua câu {idx} do lỗi tổng hợp: {exc}")

        if idx % 25 == 0:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001, S110
                pass

        emit("tts_progress", done=idx, total=total_cues)

    emit(
        "progress",
        stage="tts",
        message=(
            f"📊 [Pacing Stats] nén lặng nội bộ: {pacing_stats['compressed']} | "
            f"atempo >1.05x: {pacing_stats['speed_gt_105']}, >1.15x: {pacing_stats['speed_gt_115']}, "
            f">1.20x: {pacing_stats['speed_gt_120']}"
        ),
    )
    emit("progress", stage="assembly", message="🧩 Đang ghép nối timeline 48kHz sample-accurate (0.0ms drift)...")
    out_flac = JOB_DIR / "dub_master_48k.flac"
    assemble_timeline_48k_flac(placed_clips, total_ms, out_flac)

    emit("progress", stage="assembly", message="🎉 Hoàn tất tổng hợp âm thanh VoxCPM2 48kHz thành công!")
    emit(
        "done_audio_only",
        audio_remote_path=str(out_flac),
        size_bytes=out_flac.stat().st_size if out_flac.is_file() else 0,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        emit("error", message=str(exc))
        sys.exit(1)
