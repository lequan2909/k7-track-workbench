"""Trích xuất và nhân bản giọng nói các nhân vật chính từ track thoại gốc của phim.

Luồng `clone_cast`:
1. Dùng kết quả tách người nói (`Pyannote 3.1`) + chấm điểm đoạn thoại sạch (`Whisper large-v3`)
   để tìm các đoạn solo sạch nhất cho từng `SPEAKER_XX`.
2. Đếm số câu thoại của từng nhân vật đã được `AGY` định danh:
   - Nhân vật chính (`>= min_lines` câu, tối đa `max_actors` vai nói nhiều nhất) được cắt mẫu
     48 kHz mono từ âm thanh gốc của phim và tạo `VoiceProfile(mode="clone")`.
   - Nhân vật phụ ít thoại (`< min_lines`) hoặc không có đoạn solo sạch giữ nguyên giọng preset
     có sẵn của `VieNeu-TTS` để tránh tốn thời gian và tránh clone nhầm tạp âm.
"""

from __future__ import annotations

import logging
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from thuyet_minh.media_ffmpeg import require_binary
from thuyet_minh.models import SubtitleCue, VoiceProfile

logger = logging.getLogger(__name__)

_EXCLUDED_CHARACTERS = frozenset({"", "sfx", "unknown", "người dẫn truyện", "narrator"})
_CHILD_PRESETS = frozenset({"preset_vi_child_boy", "preset_vi_child_girl"})


def _slugify_character(name: str, fallback_idx: int) -> str:
    norm = unicodedata.normalize("NFKD", name or "")
    ascii_txt = "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_txt).strip("_")
    return slug[:32] or f"char_{fallback_idx}"


def find_solo_speaker_segments(
    diar_segments: list[dict[str, Any]],
    speaker_id: str,
    *,
    min_seg_sec: float = 1.6,
    max_total_sec: float = 7.0,
    pad_guard_sec: float = 0.15,
) -> list[tuple[float, float]]:
    """Tìm các đoạn solo (không chồng chéo với speaker khác) sạch nhất cho `speaker_id`."""
    parsed: list[tuple[float, float, str]] = []
    for seg in diar_segments:
        spk = str(seg.get("speaker") or "").strip()
        try:
            a = float(seg.get("start", 0.0))
            b = float(seg.get("end", 0.0))
        except (TypeError, ValueError):
            continue
        if spk and b > a:
            parsed.append((a, b, spk))

    if not parsed:
        return []

    others = [(a, b) for a, b, s in parsed if s != speaker_id]
    solo_long: list[tuple[float, float, float]] = []
    solo_short: list[tuple[float, float, float]] = []

    for a, b, s in parsed:
        if s != speaker_id:
            continue
        dur = b - a
        if dur < min_seg_sec:
            continue
        has_overlap = any(
            min(b + pad_guard_sec, ob) > max(a - pad_guard_sec, oa)
            for oa, ob in others
        )
        if has_overlap:
            continue
        if dur >= 4.2:
            end_clamped = min(b, a + max_total_sec)
            score = abs((end_clamped - a) - 5.5)
            solo_long.append((score, a, end_clamped))
        else:
            solo_short.append((-dur, a, b))

    if solo_long:
        solo_long.sort(key=lambda x: x[0])
        _, a, b = solo_long[0]
        return [(round(a, 3), round(b, 3))]

    if solo_short:
        solo_short.sort(key=lambda x: x[0])
        chosen: list[tuple[float, float]] = []
        acc = 0.0
        for _, a, b in solo_short:
            if acc >= 5.5 or len(chosen) >= 3:
                break
            take_end = min(b, a + max(1.6, max_total_sec - acc))
            if (take_end - a) >= min_seg_sec:
                chosen.append((round(a, 3), round(take_end, 3)))
                acc += take_end - a
        if acc >= 3.0:
            return chosen

    return []


def pick_clean_clip_spans(
    speaker_id: str,
    diar_segments: list[dict[str, Any]],
    clean_clips: dict[str, list[dict[str, Any]]] | None = None,
    *,
    max_total_sec: float = 7.0,
) -> list[tuple[float, float]]:
    """Ưu tiên chọn đoạn đã được Whisper large-v3 chấm điểm sạch, fallback về solo segments."""
    if clean_clips and isinstance(clean_clips.get(speaker_id), list):
        candidates: list[tuple[float, float, float]] = []
        for item in clean_clips[speaker_id]:
            try:
                a = float(item.get("start", 0.0))
                b = float(item.get("end", 0.0))
                score = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                continue
            if b - a >= 2.0:
                candidates.append((score, a, min(b, a + max_total_sec)))

        candidates.sort(key=lambda x: -x[0])
        if candidates and (candidates[0][2] - candidates[0][1]) >= 4.2:
            _, a, b = candidates[0]
            return [(round(a, 3), round(b, 3))]

        # Nếu các đoạn sạch đều hơi ngắn (2.0-3.1s), ghép 2-3 đoạn sạch nhất thành ~5.5s
        chosen: list[tuple[float, float]] = []
        acc = 0.0
        for _, a, b in candidates:
            if acc >= 5.5 or len(chosen) >= 3:
                break
            take_end = min(b, a + max(2.0, max_total_sec - acc))
            if (take_end - a) >= 2.0:
                chosen.append((round(a, 3), round(take_end, 3)))
                acc += take_end - a
        if acc >= 3.0:
            return chosen

    return find_solo_speaker_segments(diar_segments, speaker_id, max_total_sec=max_total_sec)


def extract_clean_ref_clip_48k(
    video_source: str | Path,
    spans: list[tuple[float, float]],
    out_wav: Path,
    *,
    audio_index: int = 0,
    channels: int = 6,
) -> Path:
    """Cắt và ghép các đoạn thoại sạch từ âm thanh gốc ra WAV 48 kHz mono cho VieNeu clone."""
    if not spans:
        raise ValueError("Danh sách mốc thời gian cắt clip rỗng.")
    ffmpeg = require_binary("ffmpeg")
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    channel_expr = "pan=mono|c0=FC" if channels >= 6 else "pan=mono|c0=0.5*FL+0.5*FR"
    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    for idx, (a, b) in enumerate(spans):
        dur = max(0.5, float(b) - float(a))
        fade_out_st = max(0.0, dur - 0.03)
        filter_parts.append(
            f"[0:a:{audio_index}]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS,"
            f"{channel_expr},aresample=48000,highpass=f=100,afftdn=nf=-25,"
            f"afade=t=in:st=0:d=0.02,afade=t=out:st={fade_out_st:.3f}:d=0.03[s{idx}]"
        )
        concat_inputs.append(f"[s{idx}]")

    if len(concat_inputs) == 1:
        tail_chain = f"{concat_inputs[0]}alimiter=limit=0.92,aformat=sample_fmts=s16:channel_layouts=mono[aout]"
    else:
        tail_chain = (
            f"{''.join(concat_inputs)}concat=n={len(concat_inputs)}:v=0:a=1,"
            "alimiter=limit=0.92,aformat=sample_fmts=s16:channel_layouts=mono[aout]"
        )
    filter_complex = ";".join([*filter_parts, tail_chain])

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_source),
        "-filter_complex",
        filter_complex,
        "-map",
        "[aout]",
        "-c:a",
        "pcm_s16le",
        "-ar",
        "48000",
        "-ac",
        "1",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    return out_wav


def build_actor_clone_profiles(
    cues: list[SubtitleCue],
    diar_res: dict[str, Any],
    video_source: str | Path,
    work_dir: Path,
    *,
    audio_index: int = 0,
    channels: int = 6,
    min_lines: int = 12,
    max_actors: int = 6,
) -> tuple[list[SubtitleCue], dict[str, VoiceProfile], dict[str, Any]]:
    """Chọn nhân vật chính (`>= min_lines` câu) để clone 48 kHz; nhân vật ít thoại giữ giọng sẵn.

    Trả về `(updated_cues, cloned_profiles, summary)`.
    """
    diar_segments = list(diar_res.get("segments") or [])
    clean_clips = diar_res.get("clean_clips") if isinstance(diar_res.get("clean_clips"), dict) else None
    if not cues or not diar_segments:
        return cues, {}, {"cloned": [], "kept_preset": [], "reason": "Thiếu dữ liệu tách speaker"}

    char_cues: dict[str, list[int]] = defaultdict(list)
    char_speakers: dict[str, Counter[str]] = defaultdict(Counter)
    char_presets: dict[str, Counter[str]] = defaultdict(Counter)

    for idx, c in enumerate(cues):
        if not (c.speak_text or c.text or "").strip():
            continue
        ch = (c.character or "").strip()
        if ch.lower() in _EXCLUDED_CHARACTERS:
            continue
        if (c.voice_preset_id or "").strip() in _CHILD_PRESETS:
            continue
        char_cues[ch].append(idx)
        spk = (getattr(c, "speaker_id", "") or "").strip()
        if spk:
            char_speakers[ch][spk] += 1
        if (c.voice_preset_id or "").strip():
            char_presets[ch][c.voice_preset_id.strip()] += 1

    ranked_chars = sorted(char_cues.items(), key=lambda item: -len(item[1]))
    clones_dir = Path(work_dir) / "actor_clones"
    clones_dir.mkdir(parents=True, exist_ok=True)

    cloned_profiles: dict[str, VoiceProfile] = {}
    used_speakers: set[str] = set()
    used_clone_ids: set[str] = set()
    cloned_info: list[dict[str, Any]] = []
    kept_preset_info: list[dict[str, Any]] = []

    updated = [c.model_copy() for c in cues]

    for ch_idx, (char_name, cue_indices) in enumerate(ranked_chars, 1):
        n_lines = len(cue_indices)
        preset_fallback = char_presets[char_name].most_common(1)[0][0] if char_presets[char_name] else ""

        if n_lines < min_lines or len(cloned_profiles) >= max_actors:
            kept_preset_info.append({"character": char_name, "lines": n_lines, "voice": preset_fallback, "reason": "ít thoại"})
            continue

        spk_counts = char_speakers.get(char_name)
        if not spk_counts:
            kept_preset_info.append({"character": char_name, "lines": n_lines, "voice": preset_fallback, "reason": "chưa gắn speaker"})
            continue

        # Chọn cụm SPEAKER_XX chiếm đa số nhưng chưa bị nhân vật chính khác dùng
        chosen_spk = ""
        for spk, cnt in spk_counts.most_common():
            if spk not in used_speakers and cnt >= max(3, int(n_lines * 0.25)):
                chosen_spk = spk
                break
        if not chosen_spk:
            kept_preset_info.append({"character": char_name, "lines": n_lines, "voice": preset_fallback, "reason": "trùng cụm speaker"})
            continue

        spans = pick_clean_clip_spans(chosen_spk, diar_segments, clean_clips=clean_clips)
        if not spans:
            kept_preset_info.append({"character": char_name, "lines": n_lines, "voice": preset_fallback, "reason": "không có đoạn solo sạch"})
            continue

        base_slug = _slugify_character(char_name, ch_idx)
        clone_id = f"clone_{base_slug}"
        suffix = 2
        while clone_id in used_clone_ids:
            clone_id = f"clone_{base_slug}_{suffix}"
            suffix += 1

        out_wav = clones_dir / f"{clone_id}.wav"
        try:
            extract_clean_ref_clip_48k(
                video_source,
                spans,
                out_wav,
                audio_index=audio_index,
                channels=channels,
            )
            if not out_wav.is_file() or out_wav.stat().st_size < 16000:
                raise RuntimeError("Clip cắt ra quá ngắn hoặc rỗng.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Không cắt được mẫu clone cho %s (%s): %s", char_name, chosen_spk, exc)
            out_wav.unlink(missing_ok=True)
            kept_preset_info.append({"character": char_name, "lines": n_lines, "voice": preset_fallback, "reason": "lỗi cắt audio"})
            continue

        used_speakers.add(chosen_spk)
        used_clone_ids.add(clone_id)
        dur_total = round(sum(b - a for a, b in spans), 2)
        cloned_profiles[clone_id] = VoiceProfile(
            id=clone_id,
            name=f"Clone: {char_name}",
            mode="clone",
            file_path=str(out_wav),
            ref_text="",
            instruct="",
        )
        for ci in cue_indices:
            updated[ci].voice_preset_id = clone_id
            updated[ci].voice_actor = clone_id
        cloned_info.append(
            {
                "character": char_name,
                "speaker": chosen_spk,
                "lines": n_lines,
                "clip_sec": dur_total,
                "clone_id": clone_id,
                "whisper_scored": bool(clean_clips and clean_clips.get(chosen_spk)),
            }
        )

    summary = {
        "cloned": cloned_info,
        "kept_preset": kept_preset_info,
        "min_lines": min_lines,
        "max_actors": max_actors,
    }
    return updated, cloned_profiles, summary
