"""HTTP client gọi Remote VieNeu-TTS API (ví dụ voice.selfh.vip chạy CIT Voice Studio 48 kHz).

- Xác thực bằng 3 header (CF-Access-Client-Id, CF-Access-Client-Secret, X-API-Key) lưu trong config.json cục bộ.
- Retry tự động với backoff (3s -> 5s -> 8s -> 12s -> 15s, tổng ~43s) để vượt qua các đợt down 20-30s.
- Áp dụng đồng nhất bộ DSP ngắt nghỉ 48 kHz (Windowed RMS Trim -45dB, nén lặng nội bộ -48dB,
  Dynamic Breath Gap 115/95/55ms, Bounded Push 280ms, Equal-Power Crossfade 45ms) và xuất FLAC lossless.
"""

from __future__ import annotations

import contextlib
import io
import re
import subprocess
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np

from thuyet_minh.colab_worker_v8_vieneu import (
    compress_internal_silence_48k_np,
    trim_studio_48k_np,
)
from thuyet_minh.models import AppConfig, SubtitleCue
from thuyet_minh.srt_utils import normalize_for_vieneu

_RETRY_BACKOFFS = (3.0, 5.0, 8.0, 12.0, 15.0)
_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 530})

_REMOTE_NATIVE_VOICES: frozenset[str] = frozenset(
    {
        "Hải Đăng",
        "Adam bựa",
        "Trúc Ly",
        "Thiện Minh",
        "Mai Anh",
        "Thùy Dung",
        "Thiền Tâm Đức",
        "Ngọc Huyền",
        "Quang Sơn",
        "Ngọc Trân",
        "Minh Đức",
        "Phạm Tuyên",
        "Thái Sơn",
        "Xuân Vĩnh",
        "Thanh Bình",
        "Ngọc Linh",
        "Đoan Trang",
        "Thục Đoan",
        "Minh Triết",
        "Mỹ Duyên",
        "Quỳnh Anh",
        "Đức Trí",
        "Kim Thanh",
        "Adam",
        "Quốc Tuấn",
    }
)

_FALLBACK_VOICE_MAP: dict[str, str] = {
    "Anh Khôi": "Minh Đức",
    "Minh Quân": "Quốc Tuấn",
    "Mạnh Dũng": "Hải Đăng",
    "preset_vi_child_boy": "Quốc Tuấn",
    "preset_vi_child_girl": "Ngọc Huyền",
    "preset_vi_child": "Ngọc Huyền",
    "preset_vi_male": "Hải Đăng",
    "preset_vi_female": "Trúc Ly",
}

_VALID_NONVERBAL_RE = re.compile(r"^\[(cười|thở dài|hắng giọng|đằng hắng)\]$", re.IGNORECASE)


def normalize_remote_tts_url(url: str) -> str:
    return (url or "").strip().rstrip("/")


def is_remote_tts_configured(cfg: AppConfig) -> bool:
    return bool(normalize_remote_tts_url(getattr(cfg, "remote_tts_url", "")))


def _build_headers(cfg: AppConfig) -> dict[str, str]:
    headers: dict[str, str] = {}
    cf_id = (getattr(cfg, "remote_tts_cf_client_id", "") or "").strip()
    cf_secret = (getattr(cfg, "remote_tts_cf_client_secret", "") or "").strip()
    api_key = (getattr(cfg, "remote_tts_api_key", "") or "").strip()
    if cf_id:
        headers["CF-Access-Client-Id"] = cf_id
    if cf_secret:
        headers["CF-Access-Client-Secret"] = cf_secret
    if api_key:
        headers["X-API-Key"] = api_key
    return headers


def _url_origin(url: str) -> tuple[str, str, int | None]:
    parsed = urlsplit(normalize_remote_tts_url(url))
    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError:
        port = -1
    if port is None:
        if scheme == "https":
            port = 443
        elif scheme == "http":
            port = 80
    return (scheme, hostname, port)


def check_remote_tts_api(
    cfg: AppConfig,
    timeout: float = 4.0,
    override_url: str | None = None,
) -> dict[str, Any]:
    """Kiểm tra nhanh /health của Remote TTS API (không ném ngoại lệ).

    Chỉ gửi các header bí mật (CF-Access, X-API-Key) khi URL mục tiêu trùng khớp chính xác
    (scheme, hostname, port) với URL đã lưu trong cfg.remote_tts_url.
    """
    saved_base = normalize_remote_tts_url(getattr(cfg, "remote_tts_url", ""))
    target_base = normalize_remote_tts_url(override_url) if override_url and override_url.strip() else saved_base
    if not target_base:
        return {"online": False, "configured": False, "error": "Chưa cấu hình Remote TTS API URL."}

    saved_origin = _url_origin(saved_base) if saved_base else ("", "", -1)
    same_origin = bool(saved_base) and bool(saved_origin[1]) and _url_origin(target_base) == saved_origin
    headers = _build_headers(cfg) if same_origin else {}
    try:
        with httpx.Client(timeout=timeout, headers=headers) as client:
            resp = client.get(f"{target_base}/health")
            resp.raise_for_status()
            data = resp.json()
            return {"online": str(data.get("status", "")).lower() == "ok", "configured": True, **data}
    except Exception as exc:  # noqa: BLE001
        return {"online": False, "configured": True, "error": str(exc)}


def resolve_remote_voice_id(raw_vid: str, gender: str = "") -> str:
    vid = (raw_vid or "").strip()
    if vid in _REMOTE_NATIVE_VOICES:
        return vid
    mapped = _FALLBACK_VOICE_MAP.get(vid, "")
    if mapped in _REMOTE_NATIVE_VOICES:
        return mapped
    return "Trúc Ly" if str(gender).lower() == "female" else "Hải Đăng"


def generate_tts_clip_remote(
    cfg: AppConfig,
    text: str,
    voice_id: str = "Hải Đăng",
    *,
    speed: float = 1.0,
    fmt: str = "mp3",
    temperature: float = 0.8,
    silence_duration: float = 0.15,
    timeout: float = 45.0,
    log_cb: Callable[[str], None] | None = None,
) -> bytes:
    """Gọi POST /api/tts/generate có retry tự động chịu down 20-45s."""
    base = normalize_remote_tts_url(getattr(cfg, "remote_tts_url", ""))
    if not base:
        raise ValueError("Chưa cấu hình Remote TTS API URL.")

    clean_text = normalize_for_vieneu(text)
    if not clean_text:
        raise ValueError("Nội dung văn bản rỗng.")

    eff_voice = resolve_remote_voice_id(voice_id)
    eff_fmt = "wav" if fmt.lower() == "wav" else "mp3"
    payload: dict[str, Any] = {
        "text": clean_text,
        "voice_id": eff_voice,
        "speed": round(max(0.70, min(1.50, float(speed))), 2),
        "temperature": round(max(0.1, min(1.5, float(temperature))), 2),
        "silence_duration": round(max(0.0, min(1.0, float(silence_duration))), 2),
        "format": eff_fmt,
    }

    last_err = ""
    with httpx.Client(timeout=timeout, headers=_build_headers(cfg)) as client:
        for attempt in range(len(_RETRY_BACKOFFS) + 1):
            try:
                resp = client.post(f"{base}/api/tts/generate", json=payload)
                if resp.status_code == 200 and len(resp.content) > 200:
                    return resp.content
                if resp.status_code in _RETRYABLE_STATUS and attempt < len(_RETRY_BACKOFFS):
                    wait_s = _RETRY_BACKOFFS[attempt]
                    last_err = f"HTTP {resp.status_code}"
                    if log_cb:
                        log_cb(
                            f"⏳ [Remote TTS] API tạm gián đoạn ({last_err}), thử lại sau {int(wait_s)}s "
                            f"({attempt + 1}/{len(_RETRY_BACKOFFS)})..."
                        )
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"Remote TTS API lỗi HTTP {resp.status_code}: {resp.text[:200]}")
            except httpx.HTTPError as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < len(_RETRY_BACKOFFS):
                    wait_s = _RETRY_BACKOFFS[attempt]
                    if log_cb:
                        log_cb(
                            f"⏳ [Remote TTS] Mất kết nối tạm ({type(exc).__name__}), thử lại sau {int(wait_s)}s "
                            f"({attempt + 1}/{len(_RETRY_BACKOFFS)})..."
                        )
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"Remote TTS API không phản hồi sau nhiều lần thử: {last_err}") from exc

    raise RuntimeError(f"Remote TTS API thất bại: {last_err}")


def _decode_wav_mono_48k(wav_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        arr = np.frombuffer(frames, dtype=np.float32)
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr.astype(np.float32, copy=False)


def _place_clip_zero_double_talk(
    timeline: np.ndarray,
    arr: np.ndarray,
    s_idx: int,
    prev_end: int,
    sr: int = 48000,
    crossfade_ms: int = 45,
) -> tuple[np.ndarray, int, bool]:
    e_idx = s_idx + arr.size
    if e_idx > timeline.size:
        timeline = np.pad(timeline, (0, e_idx - timeline.size + sr))
    if s_idx < prev_end:
        xfade = min(int(sr * crossfade_ms / 1000), prev_end - s_idx, arr.size)
        if xfade > 2:
            t = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
            g_out = np.cos(0.5 * np.pi * t)
            g_in = np.sin(0.5 * np.pi * t)
            timeline[s_idx : s_idx + xfade] = timeline[s_idx : s_idx + xfade] * g_out + arr[:xfade] * g_in
            timeline[s_idx + xfade : e_idx] = arr[xfade:]
        else:
            timeline[s_idx:e_idx] = arr
        if prev_end > e_idx:
            timeline[e_idx:prev_end] = 0.0
        return timeline, e_idx, True
    timeline[s_idx:e_idx] = arr
    return timeline, max(prev_end, e_idx), False


def run_vieneu_v8_on_remote_api(
    cfg: AppConfig,
    cues: list[SubtitleCue],
    total_ms: int,
    output_flac: Path,
    *,
    log_cb: Callable[[str], None] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Path:
    """Tổng hợp toàn bộ kịch bản 48 kHz qua Remote TTS API (voice.selfh.vip) kèm DSP ngắt nghỉ chuẩn."""
    if not cues:
        raise ValueError("Danh sách câu thoại rỗng.")
    sorted_cues = sorted(cues, key=lambda c: int(c.start_ms))
    total = len(sorted_cues)
    sr = 48000
    max_cue_ms = max(int(c.end_ms) for c in sorted_cues) + 3000
    dur_sec = max(int(total_ms or 0), max_cue_ms) / 1000.0
    timeline = np.zeros(int(sr * dur_sec) + sr * 2, dtype=np.float32)

    prev_end = 0
    prev_speaker = ""
    prev_text = ""
    stats = {"silence_compressed": 0, "pushed": 0, "overlapped": 0, "sped": 0}
    t0 = time.monotonic()
    last_log_ts = t0

    for idx, c in enumerate(sorted_cues, 1):
        text = normalize_for_vieneu(getattr(c, "speak_text", "") or c.text)
        if not text:
            continue
        nv = str(getattr(c, "nonverbal_cue", "") or "").strip()
        if nv and _VALID_NONVERBAL_RE.match(nv) and nv not in text:
            text = f"{nv} {text}"

        vid = resolve_remote_voice_id(
            getattr(c, "voice_preset_id", "") or getattr(c, "voice_actor", ""),
            getattr(c, "gender", ""),
        )
        start_ms = int(c.start_ms)
        end_ms = int(c.end_ms or (start_ms + 2000))
        cue_dur_ms = max(400, end_ms - start_ms)
        raw_slot = getattr(c, "slot_max_ms", None)
        if raw_slot is not None and int(raw_slot) > 0:
            gap_to_next = int(raw_slot)
        elif idx < total:
            gap_to_next = max(250, int(sorted_cues[idx].start_ms) - start_ms - 80)
        else:
            gap_to_next = max(cue_dur_ms + 2000, 5000)
        visual_limit = max(cue_dur_ms + 500, int(cue_dur_ms * 1.25))
        target_slot_ms = max(250, min(visual_limit, gap_to_next))

        base_speed = float(getattr(c, "speed", None) or 1.0)
        wav_bytes = generate_tts_clip_remote(
            cfg,
            text,
            vid,
            speed=base_speed,
            fmt="wav",
            log_cb=log_cb,
        )
        arr = _decode_wav_mono_48k(wav_bytes)
        arr = trim_studio_48k_np(arr, sr=sr)
        if arr.size == 0:
            continue

        cur_ms = arr.size * 1000.0 / sr
        word_count = len(re.sub(r"\[[^\]]+\]|\.{2,}", " ", text).split())
        if target_slot_ms > 0 and (cur_ms / float(target_slot_ms)) > 1.05:
            arr_comp, did_comp = compress_internal_silence_48k_np(arr, sr=sr)
            if did_comp and arr_comp.size > 0:
                arr = arr_comp
                cur_ms = arr.size * 1000.0 / sr
                stats["silence_compressed"] += 1

        # Nếu vẫn dài hơn slot > 1.08x và câu > 4 từ: gọi lại API 1 lần với speed native (<= 1.25x)
        needed = cur_ms / float(target_slot_ms) if target_slot_ms > 0 else 1.0
        if word_count > 4 and needed > 1.08:
            target_speed = min(1.25, max(base_speed, needed))
            if target_speed > base_speed + 0.05:
                with contextlib.suppress(Exception):
                    wav2 = generate_tts_clip_remote(cfg, text, vid, speed=target_speed, fmt="wav")
                    arr2 = trim_studio_48k_np(_decode_wav_mono_48k(wav2), sr=sr)
                    if arr2.size > 0:
                        arr = arr2
                        stats["sped"] += 1

        peak = float(np.max(np.abs(arr)))
        if peak > 0.98:
            arr = arr * (0.95 / peak)

        cur_speaker = str(getattr(c, "character", "") or vid).strip().lower()
        s_idx = int(sr * (start_ms / 1000.0))
        if prev_end > 0:
            if prev_speaker and cur_speaker and prev_speaker != cur_speaker:
                breath_ms = 115
            elif prev_text and not prev_text.endswith(("...", "…")) and prev_text[-1] in ".!?":
                breath_ms = 95
            else:
                breath_ms = 55
            req_start = prev_end + int(sr * breath_ms / 1000)
            if s_idx < req_start:
                s_idx = min(req_start, s_idx + int(sr * 0.280))
                stats["pushed"] += 1

        timeline, prev_end, did_ov = _place_clip_zero_double_talk(timeline, arr, s_idx, prev_end, sr=sr)
        if did_ov:
            stats["overlapped"] += 1
        prev_speaker = cur_speaker
        prev_text = text

        if progress_cb:
            with contextlib.suppress(Exception):
                progress_cb(idx, total)
        now = time.monotonic()
        if log_cb and (idx == 1 or idx == total or idx % 25 == 0 or (now - last_log_ts) >= 10.0):
            last_log_ts = now
            spc = max(0.05, (now - t0) / idx)
            eta = int(spc * (total - idx))
            eta_s = f"{eta // 60}p{eta % 60:02d}s" if eta >= 60 else f"{eta}s"
            log_cb(f"🌐 [Remote TTS API] Đã đọc {idx}/{total} câu ({int(idx * 100 / total)}%) · ~{spc:.2f}s/câu · còn ~{eta_s}")

    g_peak = float(np.max(np.abs(timeline)))
    if g_peak > 0.98:
        timeline = timeline * (0.95 / g_peak)

    output_flac.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = output_flac.with_suffix(".remote_tmp.wav")
    try:
        pcm16 = np.clip(np.round(timeline * 32767.0), -32768, 32767).astype(np.int16)
        with wave.open(str(tmp_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(tmp_wav), "-c:a", "flac", "-ar", str(sr), str(output_flac)],
            check=True,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)

    if log_cb:
        log_cb(
            f"📊 [Remote TTS Stats] nén lặng: {stats['silence_compressed']} | speed native: {stats['sped']} | "
            f"đẩy lùi: {stats['pushed']} | crossfade: {stats['overlapped']}"
        )
    return output_flac
