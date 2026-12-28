"""Local assembly and post-production for Story Studio (spoken stories).

Voice clips are stitched with stdlib `wave` by sample index (0 drift, Gotcha 5),
then mastered / exported / muxed with ffmpeg (CPU only).
"""

from __future__ import annotations

import shutil
import struct
import subprocess
import wave
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .media_ffmpeg import probe_media, require_binary
from .models import SubtitleCue
from .srt_utils import serialize_srt

_LOUDNORM = "loudnorm=I=-16:TP=-1.5:LRA=11"
_SILENCE_CHUNK = 24000  # frames per silence write, keeps RAM flat


def _run(cmd: list[str], timeout: float) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        raise RuntimeError(f"ffmpeg lỗi ({proc.returncode}): {' | '.join(tail)}")


def _timeout_for(seconds: float) -> float:
    # Long audiobooks need proportionally more time; still bounded.
    return 120.0 + max(0.0, seconds) * 1.5


def audio_duration_sec(path: Path) -> float:
    """Duration in seconds of a local media file (0.0 if unknown)."""
    return probe_media(str(path))[0]


def _write_silence(out: Any, frames: int) -> None:
    while frames > 0:
        n = min(frames, _SILENCE_CHUNK)
        out.write(b"\x00\x00" * n)
        frames -= n


def _wav_header(data_bytes: int, sample_rate: int) -> bytes:
    """Header WAV PCM mono 16-bit. Quá 4 GiB (~24.8 giờ ở 24 kHz) thì ghi 0xFFFFFFFF: ffmpeg đọc tới hết file."""
    cap = 0xFFFFFFFF
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", min(36 + data_bytes, cap), b"WAVE", b"fmt ", 16, 1, 1,
        sample_rate, sample_rate * 2, 2, 16, b"data", min(data_bytes, cap),
    )


def _ensure_format(clip: Path, tmp: Path, sample_rate: int) -> Path:
    """Return a path to a mono 16-bit `sample_rate` WAV version of `clip`."""
    try:
        with wave.open(str(clip), "rb") as w:
            if w.getframerate() == sample_rate and w.getnchannels() == 1 and w.getsampwidth() == 2:
                return clip
    except (wave.Error, EOFError):
        pass  # not plain PCM WAV, let ffmpeg convert it
    ffmpeg = require_binary("ffmpeg")
    _run(
        [ffmpeg, "-y", "-v", "error", "-i", str(clip), "-ac", "1", "-ar", str(sample_rate),
         "-c:a", "pcm_s16le", str(tmp)],
        timeout=300,
    )
    return tmp


def assemble_voice(
    segments: list[tuple[Path | None, int]],
    out_wav: Path,
    lead_in_ms: int = 600,
    tail_ms: int = 1500,
    sample_rate: int = 24000,
) -> list[tuple[int, int]]:
    """Stream-write clips + pauses into one mono 16-bit WAV.

    `segments` = [(clip_path or None, pause_after_ms)]. Returns (start_ms, end_ms)
    per segment; a None clip yields (start, start) and only contributes its pause.
    """
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_wav.with_name(out_wav.stem + ".conv.wav")
    times: list[tuple[int, int]] = []
    cursor = 0  # position in samples

    def ms(samples: int) -> int:
        return round(samples * 1000 / sample_rate)

    def pad(milliseconds: int) -> int:
        return int(sample_rate * max(0, int(milliseconds)) / 1000)

    # Ghi header tay thay cho wave.Wave_write: module wave lỗi struct.error khi file vượt 4 GiB
    with open(out_wav, "wb") as out:
        out.write(_wav_header(0, sample_rate))
        lead = pad(lead_in_ms)
        _write_silence(out, lead)
        cursor += lead
        for clip, pause_ms in segments:
            start = cursor
            if clip is not None:
                src = _ensure_format(Path(clip), tmp, sample_rate)
                with wave.open(str(src), "rb") as w:
                    while True:
                        data = w.readframes(_SILENCE_CHUNK)
                        if not data:
                            break
                        out.write(data)
                        cursor += len(data) // 2
            times.append((ms(start), ms(cursor)))
            gap = pad(pause_ms)
            _write_silence(out, gap)
            cursor += gap
        tail = pad(tail_ms)
        _write_silence(out, tail)
        out.seek(0)
        out.write(_wav_header((cursor + tail) * 2, sample_rate))
    tmp.unlink(missing_ok=True)
    return times


def master_audio(voice_wav: Path, out_flac: Path, bgm: Path | None, bgm_volume: float) -> Path:
    """Loudness-normalized 48 kHz stereo FLAC master, optional ducked background music."""
    ffmpeg = require_binary("ffmpeg")
    out_flac = Path(out_flac)
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    duration = audio_duration_sec(Path(voice_wav))
    tail = f"{_LOUDNORM},aresample=48000,alimiter=limit=0.89"
    if bgm is not None and bgm_volume > 0:
        fade_start = max(0.0, duration - 3.0)
        graph = (
            "[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[v][sc];"
            f"[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,volume={bgm_volume:.3f}[b];"
            "[b][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[bd];"
            f"[bd]afade=t=out:st={fade_start:.3f}:d=3[bf];"
            f"[v][bf]amix=inputs=2:duration=first:normalize=0,{tail}[out]"
        )
        cmd = [ffmpeg, "-y", "-v", "error", "-i", str(voice_wav), "-stream_loop", "-1", "-i", str(bgm),
               "-filter_complex", graph, "-map", "[out]"]
    else:
        cmd = [ffmpeg, "-y", "-v", "error", "-i", str(voice_wav), "-af", tail]
    cmd += ["-ac", "2", "-ar", "48000", "-c:a", "flac", str(out_flac)]
    _run(cmd, _timeout_for(duration))
    return out_flac


def _meta_escape(value: str) -> str:
    out = str(value)
    for ch in ("\\", "=", ";", "#", "\n"):
        out = out.replace(ch, "\\" + ch)
    return out


def export_audio(
    master: Path,
    fmt: str,
    out: Path,
    title: str,
    chapters: list[tuple[str, int, int]],
    cover_image: Path | None = None,
) -> Path:
    """Export master to mp3 / flac / m4b (m4b carries chapters: (name, start_ms, end_ms) and optional cover art)."""
    ffmpeg = require_binary("ffmpeg")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tags = ["-metadata", f"title={title}", "-metadata", "artist=Nuvio Dub"]
    timeout = _timeout_for(audio_duration_sec(Path(master)))
    if fmt == "mp3":
        cmd = [ffmpeg, "-y", "-v", "error", "-i", str(master), "-map", "0:a",
               "-c:a", "libmp3lame", "-q:a", "2", *tags, str(out)]
    elif fmt == "flac":
        cmd = [ffmpeg, "-y", "-v", "error", "-i", str(master), "-map", "0:a", "-c:a", "copy", *tags, str(out)]
    elif fmt == "m4b":
        meta = out.with_suffix(".ffmeta")
        lines = [";FFMETADATA1", f"title={_meta_escape(title)}", "artist=Nuvio Dub"]
        for name, start_ms, end_ms in chapters:
            if end_ms <= start_ms:
                continue
            lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(start_ms)}", f"END={int(end_ms)}",
                      f"title={_meta_escape(name)}"]
        meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
        has_cover = cover_image is not None and Path(cover_image).is_file()
        if has_cover:
            cmd = [
                ffmpeg, "-y", "-v", "error",
                "-i", str(master),
                "-i", str(cover_image),
                "-f", "ffmetadata", "-i", str(meta),
                "-map", "0:a", "-map", "1:0",
                "-map_metadata", "2", "-map_chapters", "2",
                "-c:a", "aac", "-b:a", "128k",
                "-c:v", "copy", "-disposition:v:0", "attached_pic",
                "-movflags", "+faststart", "-f", "mp4", str(out),
            ]
        else:
            cmd = [
                ffmpeg, "-y", "-v", "error",
                "-i", str(master),
                "-f", "ffmetadata", "-i", str(meta),
                "-map", "0:a",
                "-map_metadata", "1", "-map_chapters", "1",
                "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart", "-f", "mp4", str(out),
            ]
        try:
            _run(cmd, timeout)
        finally:
            meta.unlink(missing_ok=True)
        return out
    else:
        raise ValueError(f"Định dạng xuất không hỗ trợ: {fmt}")
    _run(cmd, timeout)
    return out


def write_story_srt(lines_with_times: Iterable[tuple[Any, int, int]], out_srt: Path) -> Path:
    """Write SRT from (text or StoryLine, start_ms, end_ms); entries without a clip (end<=start) are skipped."""
    cues: list[SubtitleCue] = []
    for item, start_ms, end_ms in lines_with_times:
        text = item if isinstance(item, str) else getattr(item, "text", "")
        if end_ms <= start_ms or not str(text).strip():
            continue
        cues.append(SubtitleCue(index=len(cues) + 1, start_ms=int(start_ms), end_ms=int(end_ms), text=str(text)))
    out_srt = Path(out_srt)
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    out_srt.write_text(serialize_srt(cues), encoding="utf-8")
    return out_srt


def _find_font() -> str | None:
    fc = shutil.which("fc-match")
    if not fc:
        return None
    try:
        proc = subprocess.run([fc, "-f", "%{file}", "sans:bold"], capture_output=True, text=True,
                              timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    path = proc.stdout.strip()
    return path if proc.returncode == 0 and path and Path(path).is_file() else None


def _filter_path(path: Path | str) -> str:
    # Escape for use inside an ffmpeg filter option value.
    return str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def make_cover(title: str, out_jpg: Path) -> Path:
    """1280x720 gradient cover with the title drawn when a font is available."""
    ffmpeg = require_binary("ffmpeg")
    out_jpg = Path(out_jpg)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    backgrounds = [
        "gradients=s=1280x720:c0=0x1b2a49:c1=0x6a3d7a:x0=0:y0=0:x1=1280:y1=720:d=1",
        "color=c=0x1b2a49:s=1280x720:d=1",
    ]
    font = _find_font()
    text_file = out_jpg.with_suffix(".title.txt")
    text_filter = ""
    if font and title.strip():
        text_file.write_text(title.strip(), encoding="utf-8")
        size = 72 if len(title) <= 24 else 52 if len(title) <= 40 else 36
        text_filter = (
            f"drawtext=fontfile='{_filter_path(font)}':textfile='{_filter_path(text_file)}':expansion=none:"
            f"fontsize={size}:fontcolor=white:shadowcolor=black@0.6:shadowx=3:shadowy=3:"
            "x=(w-text_w)/2:y=(h-text_h)/2"
        )
    try:
        for vf in ([text_filter, ""] if text_filter else [""]):
            for bg in backgrounds:
                cmd = [ffmpeg, "-y", "-v", "error", "-f", "lavfi", "-i", bg]
                if vf:
                    cmd += ["-vf", vf]
                cmd += ["-frames:v", "1", "-q:v", "3", str(out_jpg)]
                try:
                    _run(cmd, timeout=60)
                    return out_jpg
                except RuntimeError:
                    continue
    finally:
        text_file.unlink(missing_ok=True)
    raise RuntimeError("Không tạo được ảnh bìa bằng ffmpeg.")


def mux_story_mkv(cover_jpg: Path, master_flac: Path, srt: Path | None, out_mkv: Path, title: str) -> Path:
    """Still-image H.264 + AAC 48 kHz stereo + Vietnamese SRT MKV for Nuvio TV (Tizen)."""
    ffmpeg = require_binary("ffmpeg")
    out_mkv = Path(out_mkv)
    out_mkv.parent.mkdir(parents=True, exist_ok=True)
    duration = audio_duration_sec(Path(master_flac))
    cmd = [ffmpeg, "-y", "-v", "error", "-loop", "1", "-framerate", "1", "-i", str(cover_jpg),
           "-i", str(master_flac)]
    has_srt = srt is not None and Path(srt).is_file() and Path(srt).stat().st_size > 0
    if has_srt:
        cmd += ["-i", str(srt)]
    cmd += ["-map", "0:v", "-map", "1:a"]
    if has_srt:
        cmd += ["-map", "2:s", "-c:s", "srt", "-metadata:s:s:0", "language=vie"]
    cmd += [
        "-c:v", "libx264", "-tune", "stillimage", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-vf", "scale=1280:-2", "-r", "1", "-g", "2",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-metadata:s:a:0", "language=vie",
        "-metadata", f"title={title}",
        # Xen kẽ chặt: không có thì khung hình đầu nằm sau ~7s audio, TV dò file nhanh tưởng không có video
        "-max_interleave_delta", "0",
        # -shortest sẽ cắt theo câu phụ đề cuối (mất đuôi lặng và fade nhạc): cắt theo độ dài audio
        *(["-t", f"{duration:.3f}"] if duration > 0 else ["-shortest"]),
        str(out_mkv),
    ]
    _run(cmd, _timeout_for(duration))
    return out_mkv
