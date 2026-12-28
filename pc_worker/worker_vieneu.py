"""Subprocess worker cho VieNeu-TTS v3 Turbo 48 kHz trên GPU Local (GTX 1080 / CUDA).

Đồng nhất hoàn toàn chuẩn DSP ngắt nghỉ với colab_worker_v8_vieneu.py:
- Windowed RMS Trim (10ms/5ms hop, -45dB, giữ đầu 35ms / đuôi 95ms, cosine fade 10ms/15ms).
- 2-Stage Gentle Fitting: nén lặng nội bộ thật (< -48dB, >= 300ms -> 180ms),
  sau đó soft speed-up (<= 1.05x giữ 1.0x, trần mềm 1.25x; miễn cho câu <= 4 từ;
  ưu tiên ffmpeg atempo nếu có, fallback WSOLA thuần NumPy 22ms Hann).
- Dynamic Breath Gap (115ms đổi vai / 95ms sau .!? / 55ms sau ,...) + Bounded Push <= 280ms.
- Zero Double-Talk: Equal-Power Crossfade 45ms + xóa phần dư đuôi câu trước khi vẫn chồng.
- Ghép timeline sample-accurate 48 kHz (0.0ms drift) và xuất FLAC lossless.
- Khi kết thúc tiến trình, hệ điều hành thu hồi 100% RAM và VRAM về 0 MB.
"""

from __future__ import annotations

import base64
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

FALLBACK_VOICE_MAP = {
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
_IS_WIN = platform.system() == "Windows"
_CREATE_NO_WINDOW = 0x08000000 if _IS_WIN else 0


def _fmt_eta(seconds: float) -> str:
    sec = max(0, round(seconds))
    if sec >= 60:
        return f"{sec // 60}p{sec % 60:02d}s"
    return f"{sec}s"


def trim_studio_48k_np(
    audio: np.ndarray,
    sr: int = 48000,
    threshold_db: float = -45.0,
    lead_keep_ms: int = 35,
    tail_keep_ms: int = 95,
    fade_in_ms: int = 10,
    fade_out_ms: int = 15,
) -> np.ndarray:
    """Cắt khoảng lặng đầu/cuối bằng Windowed RMS (10ms/5ms hop) và cosine micro-fade ở 48kHz."""
    if audio.size == 0:
        return audio
    arr_f = audio.astype(np.float32, copy=False)
    thr = 10.0 ** (threshold_db / 20.0)
    win = max(1, int(sr * 0.010))
    hop = max(1, int(sr * 0.005))

    if arr_f.size <= win:
        rms_all = float(np.sqrt(np.mean(arr_f.astype(np.float64) ** 2)))
        if rms_all <= thr:
            return arr_f[:0]
        start, end = 0, arr_f.size
    else:
        n_frames = 1 + (arr_f.size - win) // hop
        csum = np.concatenate(([0.0], np.cumsum(arr_f.astype(np.float64) ** 2)))
        starts = np.arange(n_frames) * hop
        frame_rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / float(win)))
        active = np.flatnonzero(frame_rms > thr)
        if active.size == 0:
            return arr_f[:0]
        lead = int(sr * lead_keep_ms / 1000)
        tail = int(sr * tail_keep_ms / 1000)
        start = max(0, int(starts[active[0]]) - lead)
        end = min(arr_f.size, int(starts[active[-1]] + win) + tail)

    out = arr_f[start:end].copy()
    if out.size > 2:
        if fade_in_ms > 0:
            fl_in = min(int(sr * fade_in_ms / 1000), out.size // 2)
            if fl_in > 1:
                t = np.linspace(0.0, 1.0, fl_in, dtype=np.float32)
                out[:fl_in] *= 0.5 * (1.0 - np.cos(np.pi * t))
        if fade_out_ms > 0:
            fl_out = min(int(sr * fade_out_ms / 1000), out.size // 2)
            if fl_out > 1:
                t = np.linspace(0.0, 1.0, fl_out, dtype=np.float32)
                out[-fl_out:] *= 0.5 * (1.0 + np.cos(np.pi * t))
    return out


def compress_internal_silence_48k_np(
    audio: np.ndarray,
    sr: int = 48000,
    threshold_db: float = -48.0,
    min_silence_ms: int = 300,
    target_silence_ms: int = 180,
    crossfade_ms: int = 16,
) -> tuple[np.ndarray, bool]:
    """Giai đoạn 1: Nén nhẹ khoảng lặng nội bộ thật (< -48dB, >= 300ms) xuống 180ms, bảo toàn tiếng lấy hơi."""
    if audio.size < int(sr * 0.5):
        return audio, False
    arr_f = audio.astype(np.float32, copy=False)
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
    return np.concatenate(pieces).astype(np.float32, copy=False), True


def wsola_time_stretch_np(audio: np.ndarray, speed: float, sr: int = 48000) -> np.ndarray:
    """WSOLA thuần NumPy (khung 22ms Hann, tìm kiếm tương quan chéo 12ms) giữ nguyên cao độ tiếng Việt."""
    if speed <= 0.0 or abs(speed - 1.0) < 0.03 or audio.size < int(sr * 0.05):
        return audio
    arr = audio.astype(np.float32, copy=False)
    win_len = int(sr * 0.022)  # 22ms (~1056 mẫu ở 48kHz)
    if win_len % 2 == 1:
        win_len += 1
    syn_hop = win_len // 2
    ana_hop = max(1, round(syn_hop * speed))
    search_rad = max(1, int(sr * 0.012))  # ±12ms tìm pha tương đồng
    window = np.hanning(win_len).astype(np.float32)

    out_len = max(win_len, round(arr.size / speed) + win_len)
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)

    # Khung đầu tiên
    first_len = min(win_len, arr.size)
    out[:first_len] += arr[:first_len] * window[:first_len]
    norm[:first_len] += window[:first_len]

    in_pos = ana_hop
    out_pos = syn_hop
    prev_natural = syn_hop  # Vị trí tiếp nối tự nhiên ngay sau khung vừa dán

    while in_pos + win_len <= arr.size and out_pos + win_len <= out_len:
        # Mẫu tham chiếu lấy từ phần nối tiếp tự nhiên của khung trước
        ref_start = min(arr.size - syn_hop, max(0, prev_natural))
        ref = arr[ref_start : ref_start + syn_hop]

        lo = max(0, in_pos - search_rad)
        hi = min(arr.size - win_len, in_pos + search_rad)
        best_pos = in_pos
        if hi > lo and ref.size == syn_hop:
            # Tương quan chéo nhanh bằng bước nhảy 2 mẫu rồi tinh chỉnh quanh đỉnh
            cand_starts = np.arange(lo, hi + 1, 2)
            best_score = -1e30
            for c in cand_starts:
                seg = arr[c : c + syn_hop]
                score = float(np.dot(seg, ref))
                if score > best_score:
                    best_score = score
                    best_pos = int(c)
            for c in range(max(lo, best_pos - 2), min(hi, best_pos + 2) + 1):
                seg = arr[c : c + syn_hop]
                score = float(np.dot(seg, ref))
                if score > best_score:
                    best_score = score
                    best_pos = int(c)

        frame = arr[best_pos : best_pos + win_len]
        out[out_pos : out_pos + win_len] += frame * window
        norm[out_pos : out_pos + win_len] += window

        prev_natural = best_pos + syn_hop
        in_pos += ana_hop
        out_pos += syn_hop

    valid_len = min(out_len, out_pos + syn_hop)
    out = out[:valid_len]
    norm = norm[:valid_len]
    mask = norm > 1e-4
    out[mask] /= norm[mask]
    return out


def speed_adjust_48k(
    audio: np.ndarray,
    speed: float,
    sr: int,
    ffmpeg_bin: str | None,
    scratch_dir: Path | None,
    urgent_presence: bool = False,
) -> np.ndarray:
    """Ưu tiên ffmpeg atempo (kèm Action Presence nếu urgent_presence=True); fallback WSOLA thuần NumPy."""
    if (abs(speed - 1.0) < 0.03 and not urgent_presence) or audio.size == 0:
        return audio
    if ffmpeg_bin and scratch_dir is not None:
        import soundfile as sf

        in_w = scratch_dir / "_spd_in.wav"
        out_w = scratch_dir / "_spd_out.wav"
        try:
            sf.write(str(in_w), audio, sr, subtype="PCM_16")
            if urgent_presence:
                eff_tempo = max(0.5, min(2.0, speed / 1.02))
                af_chain = (
                    f"equalizer=f=2800:t=q:w=1.2:g=2.4,asetrate={sr}*1.02,"
                    f"aresample={sr},atempo={eff_tempo:.3f},alimiter=limit=0.95"
                )
            else:
                af_chain = f"atempo={speed:.3f}"
            res = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(in_w),
                    "-filter:a",
                    af_chain,
                    "-ar",
                    str(sr),
                    str(out_w),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=30,
                creationflags=_CREATE_NO_WINDOW,
            )
            if res.returncode == 0 and out_w.is_file() and out_w.stat().st_size > 44:
                data, _ = sf.read(str(out_w), dtype="float32")
                return np.asarray(data, dtype=np.float32).flatten()
        except Exception:  # noqa: BLE001, S110
            pass
        finally:
            in_w.unlink(missing_ok=True)
            out_w.unlink(missing_ok=True)
    return wsola_time_stretch_np(audio, speed, sr=sr)


def place_clip_zero_double_talk(
    timeline: np.ndarray,
    arr: np.ndarray,
    s_idx: int,
    prev_end: int,
    sr: int = 48000,
    crossfade_ms: int = 45,
) -> tuple[np.ndarray, int, bool]:
    """Đặt clip lên timeline 48kHz; nếu vẫn chồng sau Bounded Push thì Equal-Power Crossfade 45ms + xóa đuôi dư."""
    e_idx = s_idx + arr.size
    if e_idx > timeline.size:
        timeline = np.pad(timeline, (0, e_idx - timeline.size + sr))

    overlapped = False
    if s_idx < prev_end:
        overlapped = True
        xfade = min(int(sr * crossfade_ms / 1000), prev_end - s_idx, arr.size)
        if xfade > 2:
            t = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
            g_out = np.cos(0.5 * np.pi * t)
            g_in = np.sin(0.5 * np.pi * t)
            timeline[s_idx : s_idx + xfade] = timeline[s_idx : s_idx + xfade] * g_out + arr[:xfade] * g_in
            timeline[s_idx + xfade : e_idx] = arr[xfade:]
        else:
            timeline[s_idx:e_idx] = arr
        # Triệt tiêu hoàn toàn phần đuôi dư của câu trước nếu nó còn dài hơn cả câu sau
        if prev_end > e_idx:
            timeline[e_idx:prev_end] = 0.0
        return timeline, e_idx, overlapped
    timeline[s_idx:e_idx] = arr
    return timeline, max(prev_end, e_idx), overlapped


def compute_dynamic_breath_gap_ms(
    prev_speaker: str,
    cur_speaker: str,
    prev_text: str,
) -> int:
    """Tính khoảng thở động: 115ms đổi nhân vật | 95ms cùng nhân vật sau .!? | 55ms sau ,... hoặc không dấu."""
    if prev_speaker and cur_speaker and prev_speaker != cur_speaker:
        return 115
    t = prev_text.strip()
    if t and not t.endswith(("...", "…")) and t[-1] in ".!?":
        return 95
    return 55


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 3:
        raise SystemExit("Usage: worker_vieneu.py <in_config_json> <out_flac>")
    import soundfile as sf
    from vieneu import Vieneu

    in_cfg = Path(sys.argv[1])
    out_flac = Path(sys.argv[2])

    cfg = json.loads(in_cfg.read_text(encoding="utf-8"))
    cues = sorted(cfg.get("cues") or [], key=lambda item: int(item.get("start_ms") or 0))
    if not cues:
        raise SystemExit("Empty cues list")

    total = len(cues)
    t0 = time.time()
    ffmpeg_bin = shutil.which("ffmpeg")
    speed_engine = "ffmpeg atempo" if ffmpeg_bin else "WSOLA NumPy"
    print(f"[pc_vieneu] Đang nạp mô hình VieNeu-TTS v3 Turbo 48 kHz ({total} câu, speed={speed_engine})...", flush=True)
    tts = Vieneu()
    sr = 48000
    available = {vid for _, vid in tts.list_preset_voices()}
    voice_cache: dict[str, object] = {}
    t_ready = time.time()
    print(
        f"[pc_vieneu] Đã nạp xong mô hình sau {t_ready - t0:.1f}s ({len(available)} giọng). Bắt đầu tổng hợp...",
        flush=True,
    )

    def resolve_voice(raw_vid: str, gender: str) -> object:
        vid = (raw_vid or "").strip()
        if vid not in available:
            vid = FALLBACK_VOICE_MAP.get(vid, "")
        if vid not in available:
            vid = "Trúc Ly" if str(gender).lower() == "female" else "Hải Đăng"
        if vid not in voice_cache:
            voice_cache[vid] = tts.get_preset_voice(vid)
        return voice_cache[vid]

    total_ms = int(cfg.get("total_ms") or 0)
    max_cue_ms = max(int(c.get("end_ms") or 0) for c in cues) + 3000
    dur_sec = max(total_ms, max_cue_ms) / 1000.0
    timeline = np.zeros(int(sr * dur_sec) + sr * 2, dtype=np.float32)

    scratch_dir = Path(tempfile.mkdtemp(prefix="pcw_spd_"))
    ref_voice_paths: dict[str, Path] = {}
    enrolled_ref_voices: set[str] = set()
    clone_temp = max(0.40, min(1.0, float(cfg.get("clone_temperature") or 0.70)))
    raw_refs = cfg.get("ref_voices") or {}
    if isinstance(raw_refs, dict) and raw_refs:
        ref_dir = scratch_dir / "ref_voices"
        ref_dir.mkdir(parents=True, exist_ok=True)
        for idx_ref, (vid_key, b64_data) in enumerate(raw_refs.items()):
            if not vid_key or not isinstance(b64_data, str) or not b64_data:
                continue
            try:
                wav_bytes = base64.b64decode(b64_data)
                if len(wav_bytes) > 1000:
                    p = ref_dir / f"ref_{idx_ref:03d}.wav"
                    p.write_bytes(wav_bytes)
                    key_str = str(vid_key).strip()
                    ref_voice_paths[key_str] = p
                    if hasattr(tts, "add_voice"):
                        try:
                            is_actor_clone = key_str.startswith("clone_")
                            tts.add_voice(key_str, str(p), denoise=True, use_ref_codes=not is_actor_clone)
                            enrolled_ref_voices.add(key_str)
                        except Exception:  # noqa: BLE001, S110
                            pass
            except Exception:  # noqa: BLE001, S112
                continue
        if ref_voice_paths:
            print(
                f"[pc_vieneu] Đã nạp {len(ref_voice_paths)} giọng mẫu nhân bản ({', '.join(sorted(ref_voice_paths))}).",
                flush=True,
            )

    prev_end = 0
    prev_speaker = ""
    prev_text = ""
    stats = {
        "silence_compressed": 0,
        "sped_105": 0,
        "sped_115": 0,
        "sped_120": 0,
        "pushed": 0,
        "overlapped": 0,
    }

    last_report_ts = t_ready
    try:
        for idx, c in enumerate(cues, 1):
            text = str(c.get("text") or "").strip()
            if not text:
                continue
            nv = str(c.get("nonverbal_cue") or "").strip()
            if nv and _VALID_NONVERBAL_RE.match(nv) and nv not in text:
                text = f"{nv} {text}"

            vid = str(c.get("voice_preset_id") or c.get("voice_actor") or "").strip()
            ref_wav = ref_voice_paths.get(vid)
            is_actor_clone = vid.startswith("clone_")
            if vid in enrolled_ref_voices:
                if is_actor_clone:
                    audio = tts.infer(text=text, voice=vid, use_ref_codes=False, temperature=clone_temp)
                else:
                    audio = tts.infer(text=text, voice=vid)
            elif ref_wav is not None and ref_wav.is_file():
                if is_actor_clone:
                    audio = tts.infer(text=text, ref_audio=str(ref_wav), denoise=True, use_ref_codes=False, temperature=clone_temp)
                else:
                    audio = tts.infer(text=text, ref_audio=str(ref_wav), denoise=True)
            else:
                voice = resolve_voice(vid, str(c.get("gender") or ""))
                audio = tts.infer(text=text, voice=voice)
            arr = np.asarray(audio, dtype=np.float32).flatten()
            if arr.size == 0:
                continue

            # 1. Windowed RMS Trim (-45dB, giữ đầu 35ms / đuôi 95ms, cosine fade 10ms/15ms)
            arr = trim_studio_48k_np(arr, sr=sr)
            if arr.size == 0:
                continue

            # 2. Tính khung thời gian (Slot Allocation đồng nhất với Colab Worker)
            start_ms = int(c.get("start_ms") or 0)
            end_ms = int(c.get("end_ms") or (start_ms + 2000))
            cue_dur_ms = max(400, end_ms - start_ms)
            raw_slot_max = c.get("slot_max_ms")
            if raw_slot_max is not None and int(raw_slot_max) > 0:
                gap_to_next = int(raw_slot_max)
            elif idx < total:
                next_start = int(cues[idx].get("start_ms") or (end_ms + 5000))
                gap_to_next = max(250, next_start - start_ms - 80)
            else:
                gap_to_next = max(cue_dur_ms + 2000, 5000)

            visual_limit = max(cue_dur_ms + 500, int(cue_dur_ms * 1.25))
            target_slot_ms = max(250, min(visual_limit, gap_to_next))

            word_count = len(re.sub(r"\[[^\]]+\]|\.{2,}", " ", text).split())
            base_speed = float(c.get("speed") or 1.0)
            is_urgent_cue = float(c.get("tension") or 0.5) >= 0.80
            if word_count <= 4:
                target_slot_ms = max(target_slot_ms, min(cue_dur_ms + 2000, gap_to_next))
                max_speed_clip = max(1.0, min(1.18, base_speed)) if base_speed > 1.03 else 1.0
            else:
                max_speed_clip = 1.25

            # 3. Stage 1: Nén nhẹ khoảng lặng nội bộ thật (< -48dB, >= 300ms -> 180ms)
            cur_ms = arr.size * 1000.0 / sr
            if target_slot_ms > 0 and (cur_ms / float(target_slot_ms)) > 1.05:
                arr_comp, did_comp = compress_internal_silence_48k_np(arr, sr=sr)
                if did_comp and arr_comp.size > 0:
                    arr = arr_comp
                    cur_ms = arr.size * 1000.0 / sr
                    stats["silence_compressed"] += 1

            # 4. Stage 2: Soft Speed-up (<= 1.05x giữ 1.0x, trần mềm 1.25x) + Action Presence cho câu hô gấp
            needed_speed = cur_ms / float(target_slot_ms) if target_slot_ms > 0 else 1.0
            final_speed = max(base_speed, needed_speed) if needed_speed > 1.05 else base_speed
            final_speed = max(0.80, min(max_speed_clip, final_speed))
            if final_speed > 1.05:
                stats["sped_105"] += 1
                if final_speed > 1.15:
                    stats["sped_115"] += 1
                if final_speed > 1.20:
                    stats["sped_120"] += 1
            if abs(final_speed - 1.0) >= 0.03 or is_urgent_cue:
                arr = speed_adjust_48k(arr, final_speed, sr, ffmpeg_bin, scratch_dir, urgent_presence=is_urgent_cue)

            peak = float(np.max(np.abs(arr)))
            if peak > 0.98:
                arr = arr * (0.95 / peak)

            # 5. Dynamic Breath Gap + Bounded Push <= 280ms + Zero Double-Talk Crossfade 45ms
            cur_speaker = str(c.get("character") or vid or "").strip().lower()
            s_idx = int(sr * (start_ms / 1000.0))
            if prev_end > 0:
                breath_ms = compute_dynamic_breath_gap_ms(prev_speaker, cur_speaker, prev_text)
                req_start = prev_end + int(sr * breath_ms / 1000)
                if s_idx < req_start:
                    max_push_samples = int(sr * 0.280)
                    s_idx = min(req_start, s_idx + max_push_samples)
                    stats["pushed"] += 1

            timeline, prev_end, did_overlap = place_clip_zero_double_talk(
                timeline, arr, s_idx, prev_end, sr=sr, crossfade_ms=45
            )
            if did_overlap:
                stats["overlapped"] += 1
            prev_speaker = cur_speaker
            prev_text = text

            now = time.time()
            if idx == 1 or idx == total or idx % 25 == 0 or (now - last_report_ts) >= 10.0:
                last_report_ts = now
                elapsed_tts = max(0.1, now - t_ready)
                sec_per_cue = elapsed_tts / idx
                eta_s = sec_per_cue * (total - idx)
                pct = int(idx * 100 / total)
                print(
                    f"[PROGRESS] {idx}/{total} | Đã đọc {idx}/{total} câu ({pct}%) · ~{sec_per_cue:.2f}s/câu · còn ~{_fmt_eta(eta_s)}",
                    flush=True,
                )
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)

    avg_spc = (time.time() - t_ready) / max(1, total)
    print(
        f"[pc_vieneu] [Pacing Stats] nén lặng nội bộ: {stats['silence_compressed']} | "
        f"speed >1.05x: {stats['sped_105']}, >1.15x: {stats['sped_115']}, >1.20x: {stats['sped_120']} | "
        f"đẩy lùi: {stats['pushed']} | crossfade overlap: {stats['overlapped']} | tb: {avg_spc:.2f}s/câu",
        flush=True,
    )
    print("[pc_vieneu] Đang ghép timeline 48 kHz & nén FLAC...", flush=True)
    g_peak = float(np.max(np.abs(timeline)))
    if g_peak > 0.98:
        timeline = timeline * (0.95 / g_peak)

    out_flac.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_flac), timeline, sr, format="FLAC", subtype="PCM_16")
    print(
        f"[pc_vieneu] Hoàn tất FLAC {out_flac.stat().st_size / (1024**2):.1f} MB trong {time.time() - t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
