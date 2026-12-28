"""Đồng bộ phụ đề chính xác bằng giọng nói thật (Whisper Anchor Sync)."""

from __future__ import annotations

import json
import logging
import os
import re
import statistics
import subprocess
import threading
import wave
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from thuyet_minh.models import SubtitleCue
from thuyet_minh.srt_utils import parse_subtitles, serialize_srt

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_WHISPER_MODEL: Any = None


@dataclass
class WhisperSyncResult:
    """Kết quả căn khớp neo thời gian bằng Whisper ASR."""

    head_offset_sec: float
    tail_offset_sec: float
    scale: float
    head_anchors: int
    tail_anchors: int
    output_srt_path: Path


def _get_whisper_model() -> Any:
    """Lazy-load singleton faster-whisper tiny.en trên CPU (int8)."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    with _MODEL_LOCK:
        if _WHISPER_MODEL is None:
            from faster_whisper import WhisperModel

            threads = min(4, max(1, os.cpu_count() or 2))
            _WHISPER_MODEL = WhisperModel(
                "tiny.en",
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
            )
    return _WHISPER_MODEL


def _normalize_en_text(text: str) -> str:
    s = re.sub(r"\[[^\]]*\]|\([^\)]*\)|<[^>]*>", " ", text or "")
    s = re.sub(r"[^a-z0-9\s']", " ", s.lower()).replace("'", " ")
    return " ".join(s.split())


def _load_wav_float32(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _probe_duration_and_eng_audio(video_path: Path) -> tuple[float, int | None]:
    """Lấy tổng thời lượng (giây) và stream index của track audio tiếng Anh."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration:stream=index,codec_type:stream_tags=language",
        "-of", "json",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, timeout=15)
    info = json.loads(out.decode("utf-8", errors="replace"))
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    audio_streams = [s for s in (info.get("streams") or []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        return dur, None
    for s in audio_streams:
        lang = str((s.get("tags") or {}).get("language") or "").lower()
        if lang.startswith("en"):
            return dur, int(s["index"])
    return dur, int(audio_streams[0]["index"])


def _extract_wav_segment(
    video_path: Path,
    stream_index: int,
    start_sec: float,
    duration_sec: float,
    out_wav: Path,
) -> bool:
    cmd = [
        "ffmpeg",
        "-y",
        "-v", "error",
        "-ss", f"{max(0.0, start_sec):.2f}",
        "-t", f"{max(1.0, duration_sec):.2f}",
        "-i", str(video_path),
        "-map", f"0:{stream_index}",
        "-ac", "1",
        "-ar", "16000",
        str(out_wav),
    ]
    res = subprocess.run(cmd, check=False, capture_output=True, timeout=45)
    return res.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 1000


def _cluster_median_offset(anchors: list[tuple[float, float]]) -> tuple[float, float, int] | None:
    """Tìm cụm offset nhất quán nhất (bán kính ±1.5s) để loại bỏ nhiễu câu lặp."""
    if len(anchors) < 3:
        return None
    best_cluster: list[tuple[float, float]] = []
    for diff, _sub_t in anchors:
        inliers = [a for a in anchors if abs(a[0] - diff) <= 1.5]
        if len(inliers) > len(best_cluster):
            best_cluster = inliers
    if len(best_cluster) < 3:
        return None
    med_diff = statistics.median(a[0] for a in best_cluster)
    med_time = statistics.median(a[1] for a in best_cluster)
    return med_diff, med_time, len(best_cluster)


def _match_whisper_to_cues(
    segments: list[tuple[float, float, str]],
    cues: list[SubtitleCue],
    max_search_sec: float = 150.0,
) -> list[tuple[float, float]]:
    """Trả về danh sách (offset_sec = whisper_start - cue_start, cue_start_sec)."""
    pairs: list[tuple[float, float]] = []
    for wst, _wen, wtx in segments:
        if len(wtx.split()) < 3:
            continue
        best: tuple[float, float, float] | None = None
        for c in cues:
            cs = c.start_ms / 1000.0
            if abs(cs - wst) > max_search_sec:
                continue
            ctx = _normalize_en_text(c.text)
            if len(ctx.split()) < 3:
                continue
            ratio = SequenceMatcher(None, wtx, ctx).ratio()
            if ratio >= 0.65 and (best is None or ratio > best[0]):
                best = (ratio, wst - cs, cs)
        if best is not None:
            pairs.append((best[1], best[2]))
    return pairs


def anchor_sync_with_whisper(
    video_source: str | Path,
    ref_en_srt: Path,
    out_srt: Path,
    work_dir: Path,
    window_sec: float = 180.0,
) -> WhisperSyncResult | None:
    """Căn khớp chuẩn xác file phụ đề tiếng Anh với audio gốc bằng Whisper ASR.

    Chỉ tách 3 phút đầu và 3 phút cuối audio gốc, so khớp câu thoại thật để tính
    offset và scale tuyến tính, tránh hiện tượng ffsubsync bắt nhầm đỉnh sóng giả.
    """
    video_path = Path(str(video_source))
    if not video_path.is_file() or video_path.stat().st_size < 100_000:
        return None
    if not ref_en_srt.is_file() or ref_en_srt.stat().st_size < 200:
        return None

    cues = parse_subtitles(ref_en_srt.read_text(encoding="utf-8", errors="replace"))
    if len(cues) < 15:
        return None

    try:
        dur_sec, stream_idx = _probe_duration_and_eng_audio(video_path)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Whisper probe bỏ qua: %s", exc)
        return None

    if stream_idx is None or dur_sec < 120.0:
        return None

    work_dir = Path(work_dir)
    head_wav = work_dir / "_whisper_head.wav"
    tail_wav = work_dir / "_whisper_tail.wav"
    tail_start = max(0.0, dur_sec - window_sec)

    try:
        if not _extract_wav_segment(video_path, stream_idx, 0.0, min(window_sec, dur_sec), head_wav):
            return None
        has_tail = dur_sec > (window_sec * 1.6) and _extract_wav_segment(
            video_path, stream_idx, tail_start, window_sec, tail_wav
        )

        model = _get_whisper_model()

        def _transcribe(wav_file: Path, base_offset: float) -> list[tuple[float, float, str]]:
            audio = _load_wav_float32(wav_file)
            if audio.size == 0:
                return []
            segs, _ = model.transcribe(audio, beam_size=1, vad_filter=True)
            return [
                (float(s.start) + base_offset, float(s.end) + base_offset, _normalize_en_text(s.text))
                for s in segs
            ]

        head_segs = _transcribe(head_wav, 0.0)
        head_pairs = _match_whisper_to_cues(head_segs, cues)
        head_cluster = _cluster_median_offset(head_pairs)
        if head_cluster is None:
            return None
        head_off, head_t, head_count = head_cluster

        tail_off = head_off
        tail_count = 0
        scale = 1.0
        # Mở rộng bán kính tìm neo cuối (tới 8% thời lượng, tối đa 10 phút) để bắt kịp sub lệch FPS (25fps vs 23.976fps)
        tail_search_sec = max(150.0, min(600.0, dur_sec * 0.08))

        def _try_tail_window(win_start: float) -> tuple[float, float, int, float] | None:
            if dur_sec <= (window_sec * 1.6):
                return None
            if not _extract_wav_segment(video_path, stream_idx, win_start, window_sec, tail_wav):
                return None
            t_segs = _transcribe(tail_wav, win_start)
            t_pairs = _match_whisper_to_cues(t_segs, cues, max_search_sec=tail_search_sec)
            t_cluster = _cluster_median_offset(t_pairs)
            if t_cluster is None:
                return None
            t_off_val, t_time_val, t_cnt_val = t_cluster
            span = t_time_val - head_t
            if span < 120.0:
                return None
            computed_scale = 1.0 + (t_off_val - head_off) / span
            if not (0.94 <= computed_scale <= 1.06):
                return None
            return t_off_val, t_time_val, t_cnt_val, computed_scale

        tail_found = _try_tail_window(tail_start) if has_tail else None
        if tail_found is None and dur_sec > (window_sec * 1.6):
            # Nếu 3 phút cuối rơi vào nhạc end-credits hoặc sub ngoài hết sớm, lùi vào cuối mạch thoại
            cue_tail_end = max(c.end_ms for c in cues) / 1000.0
            base_ref = min(dur_sec, cue_tail_end) if cue_tail_end > head_t + 240.0 else dur_sec
            fallback_starts: list[float] = []
            if cue_tail_end < dur_sec - window_sec * 0.5 and cue_tail_end > head_t + 240.0:
                fallback_starts.append(max(0.0, cue_tail_end - window_sec * 0.8))
            fallback_starts.append(max(0.0, base_ref * 0.78 - window_sec * 0.5))
            for cand_start in fallback_starts:
                if abs(cand_start - tail_start) < 45.0 or cand_start <= head_t + 120.0:
                    continue
                tail_found = _try_tail_window(cand_start)
                if tail_found is not None:
                    break

        if tail_found is not None:
            tail_off, _tail_t, tail_count, scale = tail_found

        # Áp dụng phép biến đổi tuyến tính: t_new = t_old + head_off + (t_old - head_t) * (scale - 1.0)
        anchored: list[SubtitleCue] = []
        for c in cues:
            cp = c.model_copy()
            st_sec = c.start_ms / 1000.0
            en_sec = c.end_ms / 1000.0
            shift_st = head_off + (st_sec - head_t) * (scale - 1.0)
            shift_en = head_off + (en_sec - head_t) * (scale - 1.0)
            cp.start_ms = max(0, round((st_sec + shift_st) * 1000))
            cp.end_ms = max(cp.start_ms + 200, round((en_sec + shift_en) * 1000))
            anchored.append(cp)

        out_srt.parent.mkdir(parents=True, exist_ok=True)
        out_srt.write_text(serialize_srt(anchored), encoding="utf-8")
        return WhisperSyncResult(
            head_offset_sec=head_off,
            tail_offset_sec=tail_off,
            scale=scale,
            head_anchors=head_count,
            tail_anchors=tail_count,
            output_srt_path=out_srt,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Whisper Anchor Sync gặp lỗi, bỏ qua: %s", exc)
        return None
    finally:
        for tmp_wav in (head_wav, tail_wav):
            if tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)
