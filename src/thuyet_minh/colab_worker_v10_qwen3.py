"""Colab Worker v10: Qwen3-TTS 24kHz -> 48kHz Multi-Language Studio Worker.

Standalone script executed on Google Colab T4 16GB (no imports from `thuyet_minh`).
Supports 10 international languages via `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (default)
or `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (optional) using `torch.float16` + `sdpa`.

DSP & Assembly Pipeline (Studio 48kHz):
1. Generate 24kHz speech via Qwen3-TTS CustomVoice with emotion/delivery/tension instruct.
2. Upsample 24kHz -> 48kHz mono PCM16 (FFmpeg soxr).
3. Windowed RMS silence trim (-45dB, 10ms win / 5ms hop, 35ms lead / 95ms tail, cosine fade).
4. Internal silence compression (-48dB, >=300ms -> 180ms with 16ms equal-power crossfade).
5. Soft speedup <= 1.25x + urgent_presence (tension >= 0.80) with alimiter=limit=0.95.
6. Dynamic Breath Gap (115ms speaker switch / 95ms sentence end / 55ms continuation)
   + Bounded Push (<= 280ms) + Zero Double-Talk Equal-Power Crossfade (45ms).
7. Sample-accurate 48kHz timeline (0.0ms drift) exported to lossless 48kHz FLAC.
"""

from __future__ import annotations

import gc
import json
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

QWEN3_LANG_MAP: dict[str, str] = {
    "en": "English",
    "eng": "English",
    "english": "English",
    "zh": "Chinese",
    "zho": "Chinese",
    "chi": "Chinese",
    "chinese": "Chinese",
    "ja": "Japanese",
    "jpn": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "kor": "Korean",
    "korean": "Korean",
    "es": "Spanish",
    "spa": "Spanish",
    "spanish": "Spanish",
    "fr": "French",
    "fra": "French",
    "fre": "French",
    "french": "French",
    "de": "German",
    "deu": "German",
    "ger": "German",
    "german": "German",
    "ru": "Russian",
    "rus": "Russian",
    "russian": "Russian",
    "pt": "Portuguese",
    "por": "Portuguese",
    "portuguese": "Portuguese",
    "it": "Italian",
    "ita": "Italian",
    "italian": "Italian",
}

QWEN3_VALID_SPEAKERS: dict[str, str] = {
    "vivian": "Vivian",
    "serena": "Serena",
    "uncle_fu": "Uncle_Fu",
    "dylan": "Dylan",
    "eric": "Eric",
    "ryan": "Ryan",
    "aiden": "Aiden",
    "ono_anna": "Ono_Anna",
    "sohee": "Sohee",
}

DEFAULT_SPEAKER_BY_LANG: dict[str, tuple[str, str]] = {
    "en": ("Ryan", "Serena"),
    "zh": ("Dylan", "Vivian"),
    "ja": ("Ryan", "Ono_Anna"),
    "ko": ("Aiden", "Sohee"),
    "es": ("Ryan", "Serena"),
    "fr": ("Aiden", "Serena"),
    "de": ("Uncle_Fu", "Serena"),
    "ru": ("Uncle_Fu", "Vivian"),
    "pt": ("Ryan", "Serena"),
    "it": ("Aiden", "Serena"),
}

_EMOTION_INSTRUCT_MAP: dict[str, str] = {
    "angry": "Speak with anger and firm intensity.",
    "anger": "Speak with anger and firm intensity.",
    "furious": "Speak with intense fury and urgency.",
    "sad": "Speak softly with sadness and emotion.",
    "sadness": "Speak softly with sadness and emotion.",
    "despair": "Speak in a heavy, sorrowful tone.",
    "happy": "Speak cheerfully with warmth and energy.",
    "joy": "Speak cheerfully with warmth and energy.",
    "excited": "Speak enthusiastically with bright energy.",
    "fear": "Speak anxiously with nervous tension.",
    "scared": "Speak anxiously with nervous tension.",
    "surprise": "Speak with sudden surprise.",
    "whisper": "Speak in a quiet, hushed whisper.",
    "whispering": "Speak in a quiet, hushed whisper.",
    "affection": "Speak gently and tenderly.",
    "disgust": "Speak with sharp disdain.",
}

_DELIVERY_INSTRUCT_MAP: dict[str, str] = {
    "explosive": "Deliver with explosive force.",
    "shouting": "Deliver loudly and urgently.",
    "whisper": "Deliver in a soft whisper.",
    "broken": "Deliver with a trembling, emotional voice.",
    "lively": "Deliver in a lively, upbeat rhythm.",
    "calm": "Deliver calmly and steadily.",
    "firm": "Deliver firmly and decisively.",
}

_ANY_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def emit(event: str, payload: dict | None = None) -> None:
    """Emit structured JSON event to stdout for ColabDubRunner."""
    msg = json.dumps({"event": event, **(payload or {})}, ensure_ascii=False)
    print(f"[THUYETMINH] {msg}", flush=True)


def clean_job_dir(job_dir: Path) -> None:
    """Clean previous run artifacts while preserving cached voice banks."""
    job_dir.mkdir(parents=True, exist_ok=True)
    for item in job_dir.iterdir():
        if item.name in KEEP_IN_JOB_DIR and item.is_dir():
            continue
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001, S110
        pass


def run_with_heartbeat(
    cmd: list[str],
    stage: str,
    label: str,
    interval_sec: float = 10.0,
    check: bool = True,
) -> subprocess.CompletedProcess:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    stop_event = threading.Event()

    def _hb() -> None:
        tick = 0
        while not stop_event.wait(interval_sec):
            tick += 1
            emit("progress", {"stage": stage, "message": f"⏳ [{label}] đang chạy... ({tick * int(interval_sec)}s)"})

    t = threading.Thread(target=_hb, daemon=True)
    t.start()
    out_lines: list[str] = []
    try:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            out_lines.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        proc.wait()
    finally:
        stop_event.set()
        t.join(timeout=1.0)

    if check and proc.returncode != 0:
        tail = "".join(out_lines[-20:])
        raise RuntimeError(f"Lệnh `{cmd[0]}` thất bại (exit={proc.returncode}):\n{tail}")
    return subprocess.CompletedProcess(args=cmd, returncode=proc.returncode, stdout="".join(out_lines))


def ensure_qwen3_installed() -> None:
    """Ensure `qwen-tts`, `soundfile`, and `librosa` are installed without flash-attn."""
    missing: list[str] = []
    for mod, pkg in (("qwen_tts", "qwen-tts"), ("soundfile", "soundfile"), ("librosa", "librosa")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if not missing:
        return
    emit("progress", {"stage": "setup", "message": f"📦 Đang cài đặt {', '.join(missing)} cho Qwen3-TTS..."})
    run_with_heartbeat(
        [sys.executable, "-m", "pip", "install", "-q", *missing],
        stage="setup",
        label="Cài đặt Qwen3-TTS",
    )
    emit("progress", {"stage": "setup", "message": "✅ Đã cài đặt thành công Qwen3-TTS!"})


def resolve_qwen_language(target_lang: str, explicit_qwen_lang: str = "") -> str:
    if explicit_qwen_lang.strip():
        return explicit_qwen_lang.strip()
    key = str(target_lang or "en").strip().lower()
    return QWEN3_LANG_MAP.get(key, "English")


def resolve_speaker(cue: dict, target_lang: str) -> str:
    for field in ("voice_preset_id", "voice_actor", "character"):
        val = str(cue.get(field) or "").strip().lower()
        if val in QWEN3_VALID_SPEAKERS:
            return QWEN3_VALID_SPEAKERS[val]
    gender = str(cue.get("gender") or "male").strip().lower()
    male_def, female_def = DEFAULT_SPEAKER_BY_LANG.get(str(target_lang or "en").strip().lower(), ("Ryan", "Serena"))
    return female_def if gender == "female" else male_def


def build_qwen_instruct(cue: dict) -> str:
    """Build natural English style instruction from cue emotion, delivery, and tension."""
    parts: list[str] = []
    emotion = str(cue.get("emotion") or cue.get("style") or "").strip().lower()
    delivery = str(cue.get("delivery") or "").strip().lower()
    tension = float(cue.get("tension") or 0.5)

    if emotion in _EMOTION_INSTRUCT_MAP:
        parts.append(_EMOTION_INSTRUCT_MAP[emotion])
    if delivery in _DELIVERY_INSTRUCT_MAP:
        d_str = _DELIVERY_INSTRUCT_MAP[delivery]
        if d_str not in parts:
            parts.append(d_str)
    if tension >= 0.80 and "urgent" not in " ".join(parts).lower():
        parts.append("Speak with urgent dramatic tension.")
    elif tension <= 0.25 and not parts:
        parts.append("Speak calmly and gently.")

    return " ".join(parts).strip()


def clean_text_for_qwen3(text: str) -> str:
    """Clean subtitle markup while preserving native multilingual text and punctuation."""
    t = _HTML_TAG_RE.sub(" ", str(text or ""))
    t = _ANY_BRACKET_RE.sub(" ", t)
    t = re.sub(r"^\s*[-–\u2014]+\s*", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if t and t[-1] not in ".!?。！？…":
        t = f"{t}."
    return t


def compute_max_new_tokens(slot_max_ms: int) -> int:
    """Hard token cap for 12Hz codec (~12 tokens/sec) to prevent runaway loops on short cues."""
    sec = max(0.5, float(slot_max_ms or 2000) / 1000.0)
    return max(48, min(512, int(sec * 14.0) + 36))


def get_audio_duration_ms(path: Path) -> int:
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
    sr: int = TARGET_SR,
    threshold_db: float = -45.0,
    lead_keep_ms: int = 35,
    tail_keep_ms: int = 95,
    fade_in_ms: int = 10,
    fade_out_ms: int = 15,
) -> np.ndarray:
    """Windowed RMS silence trim (-45dB, 10ms win / 5ms hop) with cosine micro-fade at 48kHz."""
    if audio.size == 0:
        return audio
    orig_dtype = audio.dtype
    arr_f = (audio.astype(np.float32) / 32768.0) if np.issubdtype(orig_dtype, np.integer) else audio.astype(np.float32)

    thr = 10.0 ** (threshold_db / 20.0)
    win = max(1, int(sr * 0.010))
    hop = max(1, int(sr * 0.005))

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
    if out.size > 2:
        if fade_in_ms > 0:
            fl_in = min(int(sr * fade_in_ms / 1000), out.size // 2)
            if fl_in > 1:
                t = np.linspace(0.0, 1.0, fl_in, dtype=np.float32)
                ramp_in = 0.5 * (1.0 - np.cos(np.pi * t))
                if np.issubdtype(orig_dtype, np.integer):
                    out[:fl_in] = np.round(out[:fl_in].astype(np.float32) * ramp_in).astype(orig_dtype)
                else:
                    out[:fl_in] = (out[:fl_in].astype(np.float32) * ramp_in).astype(orig_dtype)
        if fade_out_ms > 0:
            fl_out = min(int(sr * fade_out_ms / 1000), out.size // 2)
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
    sr: int = TARGET_SR,
    threshold_db: float = -48.0,
    min_silence_ms: int = 300,
    target_silence_ms: int = 180,
    crossfade_ms: int = 16,
) -> tuple[np.ndarray, bool]:
    """Compress true internal silence (< -48dB, >= 300ms) down to 180ms with 16ms equal-power crossfade."""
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


def upsample_to_48k_wav(input_wav: Path, output_48k_wav: Path) -> bool:
    """Upsample 24kHz WAV to 48kHz mono s16 WAV using FFmpeg soxr resampler."""
    res = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(input_wav),
            "-af",
            "aresample=48000:resampler=soxr,aformat=sample_fmts=s16:channel_layouts=mono",
            "-ar",
            "48000",
            "-ac",
            "1",
            str(output_48k_wav),
        ],
        check=False,
    )
    return res.returncode == 0 and output_48k_wav.is_file() and output_48k_wav.stat().st_size > 44


def trim_and_fit_clip_48k(
    input_wav_48k: Path,
    output_wav: Path,
    target_slot_ms: int,
    desired_speed: float = 1.0,
    max_speed: float = 1.25,
    stats: dict[str, int] | None = None,
    urgent_presence: bool = False,
) -> int:
    """Apply Windowed RMS trim (-45dB), internal silence compression (-48dB), and soft speedup <= 1.25x."""
    if not input_wav_48k.is_file() or input_wav_48k.stat().st_size <= 44:
        return 0

    trim_tmp = output_wav.with_suffix(".trim.wav")
    trimmed_ok = False
    try:
        with wave.open(str(input_wav_48k), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw_bytes = wf.readframes(wf.getnframes())
            if ch == 1 and sw == 2 and sr > 0:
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

    work_wav = trim_tmp if trimmed_ok else input_wav_48k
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

    if abs(final_speed - 1.0) >= 0.03 or urgent_presence:
        sped_tmp = output_wav.with_suffix(".sped.wav")
        if urgent_presence:
            eff_tempo = max(0.5, min(2.0, final_speed / 1.02))
            af_chain = (
                f"equalizer=f=2800:t=q:w=1.2:g=2.4,asetrate={TARGET_SR}*1.02,"
                f"aresample={TARGET_SR},atempo={eff_tempo:.3f},alimiter=limit=0.95"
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
                str(TARGET_SR),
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


def equal_power_crossfade_np(
    lead_out: np.ndarray,
    lead_in: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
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
    gap_hints: list[int] | None = None,
) -> tuple[list[tuple[int, Path]], int]:
    """Bounded Push <= 280ms with Dynamic Breath Gap (115/95/55ms)."""
    order = sorted(range(len(placed)), key=lambda i: placed[i][0])
    adjusted: list[tuple[int, Path]] = []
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
        adjusted.append((start, clip_path))
        prev_end = start + clip_ms
    return adjusted, pushed


def create_sample_accurate_timeline_48k(
    placed: list[tuple[int, Path]],
    out_wav: Path,
    total_ms: int,
    crossfade_ms: int = CROSSFADE_MS,
) -> None:
    """Place 48kHz mono PCM16 clips onto a sample-accurate timeline with Zero Double-Talk 45ms crossfade."""
    sample_rate = TARGET_SR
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

            if start_sample < prev_end_sample:
                overlap_samples = min(prev_end_sample - start_sample, usable_len)
                overlap_ms = (overlap_samples * 1000) / sample_rate
                xf_ms = min(crossfade_ms, overlap_ms)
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


def load_qwen3_model(model_size: str):
    """Load Qwen3-TTS CustomVoice safely with float16 + sdpa (fallback eager) for T4/Pascal GPUs."""
    import torch
    from qwen_tts import Qwen3TTSModel  # type: ignore[import-untyped]

    size_key = str(model_size or "auto").strip().lower()
    use_17b = size_key == "1.7b"
    repo_id = (
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
        if use_17b
        else "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    )
    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    emit("progress", {"stage": "setup", "message": f"🚀 Đang nạp mô hình {repo_id} (float16 + sdpa)..."})
    try:
        return Qwen3TTSModel.from_pretrained(
            repo_id,
            device_map=device_map,
            dtype=dtype,
            attn_implementation="sdpa",
        )
    except Exception as exc:  # noqa: BLE001
        emit("progress", {"stage": "setup", "message": f"⚠️ SDPA không khả dụng ({exc}), thử attn_implementation=eager..."})
        return Qwen3TTSModel.from_pretrained(
            repo_id,
            device_map=device_map,
            dtype=dtype,
            attn_implementation="eager",
        )


def main() -> None:
    clean_job_dir(JOB_DIR)
    if not CONFIG_PATH.is_file():
        emit("error", {"message": f"Không tìm thấy file cấu hình `{CONFIG_PATH}`"})
        sys.exit(1)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ensure_qwen3_installed()

    import soundfile as sf  # type: ignore[import-untyped]

    cues: list[dict] = cfg.get("cues") or []
    total_ms = int(cfg.get("total_ms") or 0)
    if not total_ms and cues:
        total_ms = max(int(c.get("end_ms", 0)) for c in cues) + 5000

    target_lang = str(cfg.get("target_lang") or "en").strip().lower()
    qwen_lang = resolve_qwen_language(target_lang, str(cfg.get("qwen_language") or ""))
    model_size = str(cfg.get("qwen3_model_size") or "auto").strip().lower()

    model = load_qwen3_model(model_size)

    clips_dir = JOB_DIR / "qwen3_clips"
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
    emit(
        "progress",
        {"stage": "tts", "message": f"🌐 [Qwen3-TTS] Bắt đầu tổng hợp {total_cues} câu thoại ({qwen_lang}, 24kHz -> 48kHz)..."},
    )

    for idx, cue in enumerate(cues):
        start_ms = int(cue.get("start_ms") or 0)
        end_ms = int(cue.get("end_ms") or (start_ms + 2000))
        cue_dur_ms = max(400, end_ms - start_ms)

        raw_text = str(cue.get("speak_text") or cue.get("text") or "")
        text = clean_text_for_qwen3(raw_text)
        if not text:
            emit("tts_progress", {"done": idx + 1, "total": total_cues})
            continue

        raw_slot_max = cue.get("slot_max_ms")
        if raw_slot_max is not None and int(raw_slot_max) > 0:
            gap_to_next = int(raw_slot_max)
        elif idx + 1 < len(cues):
            next_start = int(cues[idx + 1].get("start_ms") or (end_ms + 5000))
            gap_to_next = max(250, next_start - start_ms - 80)
        else:
            gap_to_next = max(cue_dur_ms + 2000, 5000)

        visual_limit = max(cue_dur_ms + 500, int(cue_dur_ms * 1.25))
        target_slot_ms = max(250, min(visual_limit, gap_to_next))

        word_count = len(text.split())
        cue_desired_speed = float(cue.get("speed") or 1.0)
        is_urgent_cue = float(cue.get("tension") or 0.5) >= 0.80
        if word_count <= 4:
            target_slot_ms = max(target_slot_ms, min(cue_dur_ms + 2000, gap_to_next))
            max_speed_clip = max(1.0, min(1.18, cue_desired_speed)) if cue_desired_speed > 1.03 else 1.0
        else:
            max_speed_clip = 1.25

        chosen_voice = resolve_speaker(cue, target_lang)
        instruct_str = build_qwen_instruct(cue)
        max_tokens = compute_max_new_tokens(target_slot_ms)

        raw_24k = clips_dir / f"clip_{idx:05d}_24k.wav"
        up_48k = clips_dir / f"clip_{idx:05d}_48k.wav"
        fit_clip = clips_dir / f"clip_{idx:05d}.wav"

        try:
            gen_kwargs: dict = {
                "text": text,
                "language": qwen_lang,
                "speaker": chosen_voice,
                "max_new_tokens": max_tokens,
            }
            if instruct_str:
                gen_kwargs["instruct"] = instruct_str

            wavs, sr = model.generate_custom_voice(**gen_kwargs)
            wav_arr = np.asarray(wavs[0] if isinstance(wavs, (list, tuple)) else wavs, dtype=np.float32).squeeze()
            sf.write(str(raw_24k), wav_arr, int(sr))

            if upsample_to_48k_wav(raw_24k, up_48k):
                trim_and_fit_clip_48k(
                    input_wav_48k=up_48k,
                    output_wav=fit_clip,
                    target_slot_ms=target_slot_ms,
                    desired_speed=cue_desired_speed,
                    max_speed=max_speed_clip,
                    stats=pacing_stats,
                    urgent_presence=is_urgent_cue,
                )
                placed.append((start_ms, fit_clip))
                placed_meta.append(
                    (
                        str(cue.get("character") or chosen_voice or "").strip().lower(),
                        text,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            emit("progress", {"stage": "tts", "message": f"⚠️ Lỗi câu #{idx + 1} ({text[:30]}...): {exc}"})
        finally:
            raw_24k.unlink(missing_ok=True)
            up_48k.unlink(missing_ok=True)

        if (idx + 1) % 25 == 0:
            _clear_cuda_cache()

        emit("tts_progress", {"done": idx + 1, "total": total_cues})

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
        elif prev_txt and not prev_txt.endswith(("...", "…")) and prev_txt[-1] in ".!?。！？":
            gap_hints.append(95)
        else:
            gap_hints.append(55)

    adjusted_placed, pushed = adjust_placements_bounded_push(
        placed,
        max_push_ms=MAX_BOUNDED_PUSH_MS,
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
    create_sample_accurate_timeline_48k(adjusted_placed, dub_wav_48k, total_ms, crossfade_ms=CROSSFADE_MS)

    output_format = str(cfg.get("output_format") or "flac").strip().lower()
    final_output = JOB_DIR / f"dubbed_chunk.{output_format}"

    emit("progress", {"stage": "export", "message": "📦 Đang xuất âm thanh lồng tiếng lossless 48kHz FLAC..."})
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
            str(TARGET_SR),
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
    emit("progress", {"stage": "done", "message": f"🎉 Hoàn tất tổng hợp âm thanh Qwen3-TTS ({qwen_lang}, 48kHz)!"})


if __name__ == "__main__":
    main()
