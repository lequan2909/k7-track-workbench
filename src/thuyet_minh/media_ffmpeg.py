"""FFprobe inspection, FFmpeg audio alignment/mixing, MKV muxing, and ffsubsync."""

from __future__ import annotations

import itertools
import json
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from thuyet_minh.models import AudioTrackInfo, EmbeddedSubTrack, SyncReport

_TEXT_SUB_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
# ffsubsync có cổng chất lượng riêng (`--quality-max-offset-seconds`, mặc định 30s): khi offset tìm được > 30s
# nó âm thầm bỏ qua sync dù `--max-offset-seconds 120`. Với mốc là PHỤ ĐỀ (tin cậy cao) nâng cổng lên 120s để
# bản phát hành có intro dài/ngắn hơn 30-120s vẫn được căn. Không áp cho mốc audio (offset lớn dễ là căn sai).
_SUB_REF_QUALITY_ARGS = ("--quality-max-offset-seconds", "120")
# Tiêu đề track phụ đề khiếm thính: khớp theo từ (tránh 'hi' trong 'Chinese'/'Hindi', 'cc' trong 'Mecca').
_SDH_TITLE_RE = re.compile(r"\b(?:sdh|hi|cc|hoh|hearing[\s-]*impaired)\b", re.IGNORECASE)

_COMMENTARY_RE = re.compile(
    r"(commentary|director|visual\s*impaired|audio\s*description|descriptive)",
    re.IGNORECASE,
)


def require_binary(name: str) -> str:
    """Locate required CLI binary or raise a clear error."""
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Không tìm thấy `{name}` trên máy. Vui lòng cài đặt `{name}`.")
    return path


def probe_media(source: str, timeout: int = 25) -> tuple[float, list[AudioTrackInfo]]:
    """Inspect duration and audio tracks of a local file or HTTP stream URL."""
    ffprobe = require_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        source,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe lỗi ({proc.returncode}): {proc.stderr.strip()}")

    data = json.loads(proc.stdout or "{}")
    fmt = data.get("format", {})
    duration_sec = float(fmt.get("duration") or 0.0)

    tracks: list[AudioTrackInfo] = []
    audio_idx = 0
    for stream in data.get("streams", []):
        if stream.get("codec_type") != "audio":
            continue
        tags = stream.get("tags", {}) or {}
        disp = stream.get("disposition", {}) or {}
        title = str(tags.get("title") or tags.get("TITLE") or "").strip()
        lang = str(tags.get("language") or tags.get("LANGUAGE") or "und").strip().lower()
        is_commentary = bool(
            disp.get("comment")
            or disp.get("visual_impaired")
            or disp.get("descriptions")
            or _COMMENTARY_RE.search(title)
        )
        tracks.append(
            AudioTrackInfo(
                audio_index=audio_idx,
                stream_index=int(stream.get("index", audio_idx)),
                codec=str(stream.get("codec_name") or "unknown"),
                channels=int(stream.get("channels") or 2),
                channel_layout=str(stream.get("channel_layout") or ""),
                language=lang,
                title=title,
                is_default=bool(disp.get("default")),
                is_commentary=is_commentary,
            )
        )
        audio_idx += 1

    if tracks:
        best = max(
            tracks,
            key=lambda t: (
                not t.is_commentary,
                # Ngôn ngữ gốc trước: bản nhiều thứ tiếng hay đặt lồng tiếng (vd. Bồ Đào Nha 5.1) làm mặc định
                t.language in {"jpn", "kor", "zho", "eng", "und"},
                t.channels >= 6,
                t.channels,
                t.is_default,
                -t.audio_index,
            ),
        )
        best.recommended = True

    return duration_sec, tracks


def probe_subtitle_tracks(source: str, timeout: int = 25) -> list[EmbeddedSubTrack]:
    """Inspect embedded subtitle streams inside a local or HTTP media container."""
    ffprobe = require_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-select_streams",
        "s",
        source,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        return []
    data = json.loads(proc.stdout or "{}")
    sub_tracks: list[EmbeddedSubTrack] = []
    for sub_idx, stream in enumerate(data.get("streams", [])):
        codec = str(stream.get("codec_name") or "unknown").lower()
        tags = stream.get("tags", {}) or {}
        lang = str(tags.get("language") or tags.get("LANGUAGE") or "und").strip().lower()
        title = str(tags.get("title") or tags.get("TITLE") or "").strip()
        disp = stream.get("disposition", {}) or {}
        is_sdh = bool(disp.get("hearing_impaired")) or bool(_SDH_TITLE_RE.search(title))
        sub_tracks.append(
            EmbeddedSubTrack(
                sub_index=sub_idx,
                stream_index=int(stream.get("index", sub_idx)),
                codec=codec,
                language=lang,
                title=title,
                is_text=codec in _TEXT_SUB_CODECS,
                is_pgs=(codec == "hdmv_pgs_subtitle"),
                is_sdh=is_sdh,
            )
        )
    return sub_tracks


def extract_embedded_subtitle(source: str, sub_index: int, output_srt: Path) -> Path:
    """Extract a text-based embedded subtitle track as UTF-8 SRT."""
    ffmpeg = require_binary("ffmpeg")
    output_srt.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
    ]
    if str(source).startswith(("http://", "https://")):
        cmd.extend(["-reconnect", "1", "-reconnect_at_eof", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"])
    cmd.extend(
        [
            "-i",
            source,
            "-map",
            f"0:s:{sub_index}",
            "-c:s",
            "srt",
            str(output_srt),
        ]
    )
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not output_srt.is_file():
        raise RuntimeError(f"Không thể trích sub nhúng 0:s:{sub_index}: {proc.stderr.strip()}")
    # Lọc rác ASS typeset/karaoke phình to (VD: anime có 48 MB sub trùng lặp) ngay trước khi đưa vào ffsubsync
    if output_srt.stat().st_size > 250_000:
        from thuyet_minh.srt_utils import sanitize_bloated_srt

        cleaned = sanitize_bloated_srt(output_srt.read_text(encoding="utf-8", errors="ignore"))
        if cleaned:
            output_srt.write_text(cleaned, encoding="utf-8")
    return output_srt


def build_mix_filter(
    base_channels: int,
    base_audio_index: int,
    use_vocals_removed: bool = False,
    ducking_volume: float = 0.40,
    audio_output_format: str = "aac_20",
    adaptive_loudness_applied: bool = False,
) -> str:
    """Build ffmpeg filter_complex mixing Vietnamese dubbing (input 1) onto base audio.

    Input 0 is video (or video+base audio), Input 1 is dub track, Input 2 (optional) is no_vocals.
    ducking_volume sets residual volume fraction of original dialogue during dubbing (default 0.40 = 40%).
    """
    # In sidechaincompress: mix=1.0 is ~10% residual (-20dB); mix=0.62 gives exactly 40% residual (-8dB).
    mix_val = max(0.0, min(1.0, 1.0 - (ducking_volume * 0.95)))
    # Khi đã cân bằng âm lượng động (Adaptive Loudness), bỏ 1-pass loudnorm để không bị kéo phẳng độ tương phản to/nhỏ
    dub_norm = "" if adaptive_loudness_applied else "loudnorm=I=-16:TP=-1.5:LRA=11,"

    if use_vocals_removed:
        return (
            f"[1:a]{dub_norm}apad,aresample=48000,aformat=channel_layouts=stereo[dub_mix];"
            "[2:a]aresample=48000,aformat=channel_layouts=stereo[bg_stereo];"
            "[bg_stereo][dub_mix]amix=inputs=2:duration=first:normalize=0,"
            "alimiter=limit=0.95[aout]"
        )

    if base_channels >= 6 and audio_output_format == "eac3_51":
        # True 5.1 Surround Center Ducking:
        # Preserve surround/LFE/FL/FR ambient sound; duck center (FC) dialogue to target volume (default 40% = -8dB).
        # Mix Vietnamese dubbing voice cleanly into center channel (FC) and rejoin all 6 channels.
        return (
            f"[1:a]{dub_norm}apad,aresample=48000,aformat=channel_layouts=mono[dub_mono];"
            "[dub_mono]asplit=2[dub_sc][dub_mix];"
            f"[0:a:{base_audio_index}]aresample=48000,aformat=channel_layouts=5.1,channelsplit=channel_layout=5.1[fl][fr][fc][lfe][bl][br];"
            f"[fc][dub_sc]sidechaincompress=threshold=0.003:ratio=20:attack=10:release=350:makeup=1:mix={mix_val:.2f}[fc_duck];"
            "[fc_duck][dub_mix]amix=inputs=2:duration=first:weights=1 1:normalize=0,alimiter=limit=0.95[fc_out];"
            "[fl][fr][fc_out][lfe][bl][br]join=inputs=6:channel_layout=5.1:map=0.0-FL|1.0-FR|2.0-FC|3.0-LFE|4.0-BL|5.0-BR[aout]"
        )

    if base_channels >= 6:
        # Preserve surround/LFE/FL/FR ambient sound; duck center (FC) dialogue to target volume (default 40%).
        return (
            f"[1:a]{dub_norm}apad,aresample=48000,aformat=channel_layouts=stereo,asplit=2[dub_sc][dub_mix];"
            f"[0:a:{base_audio_index}]aresample=48000,"
            "aformat=channel_layouts=5.1,channelsplit=channel_layout=5.1"
            "[fl][fr][fc][lfe][bl][br];"
            "[dub_sc]aformat=channel_layouts=mono[dub_sc_m];"
            "[fc]aformat=channel_layouts=mono[fc_m];"
            f"[fc_m][dub_sc_m]sidechaincompress=threshold=0.003:ratio=20:attack=10:release=350:makeup=1:mix={mix_val:.2f}[fc_duck];"
            "[fl][fr][fc_duck][lfe][bl][br]join=inputs=6:channel_layout=5.1:"
            "map=0.0-FL|1.0-FR|2.0-FC|3.0-LFE|4.0-BL|5.0-BR,"
            "aformat=channel_layouts=stereo[bg_stereo];"
            "[bg_stereo][dub_mix]amix=inputs=2:duration=first:normalize=0,"
            "alimiter=limit=0.95[aout]"
        )

    return (
        f"[1:a]{dub_norm}apad,aresample=48000,aformat=channel_layouts=stereo,asplit=2[dub_sc][dub_mix];"
        f"[0:a:{base_audio_index}]aresample=48000,aformat=channel_layouts=stereo[bg_pre];"
        f"[bg_pre][dub_sc]sidechaincompress=threshold=0.003:ratio=12:attack=10:release=350:makeup=1:mix={mix_val:.2f}[bg_duck];"
        "[bg_duck][dub_mix]amix=inputs=2:duration=first:normalize=0,"
        "alimiter=limit=0.95[aout]"
    )



def mix_dubbed_audio_local(
    video_source: str,
    dub_wav: Path,
    output_audio: Path,
    base_audio_index: int = 0,
    base_channels: int = 6,
    ducking_volume: float = 0.40,
    audio_output_format: str = "eac3_51",
    audio_track_title: str | None = None,
    adaptive_loudness_applied: bool = False,
    dub_lang: str = "vie",
) -> Path:
    """Run True 5.1 Center Ducking or Stereo Ducking directly on Local CPU using FFmpeg."""
    ffmpeg = require_binary("ffmpeg")
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    is_true_51 = (audio_output_format == "eac3_51" and base_channels >= 6)
    filter_complex = build_mix_filter(
        base_channels=base_channels,
        base_audio_index=base_audio_index,
        ducking_volume=ducking_volume,
        audio_output_format=audio_output_format,
        adaptive_loudness_applied=adaptive_loudness_applied,
    )

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(video_source),
        "-i",
        str(dub_wav),
        "-filter_complex",
        filter_complex,
        "-map",
        "[aout]",
        "-metadata:s:a:0",
        f"language={dub_lang or 'vie'}",
    ]
    if audio_track_title:
        cmd.extend(["-metadata:s:a:0", f"title={audio_track_title}"])
    if is_true_51:
        cmd.extend(["-c:a", "eac3", "-b:a", "448k", "-ar", "48000", "-ac", "6", str(output_audio)])
    else:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(output_audio)])

    res = subprocess.run(cmd, check=False)
    if res.returncode != 0 or not output_audio.is_file() or output_audio.stat().st_size == 0:
        raise RuntimeError(f"Hòa âm local thất bại (exit code {res.returncode})")
    return output_audio


def mux_mkv(
    video_source: str,
    dub_wav: Path,
    output_mkv: Path,
    base_audio_index: int = 0,
    base_channels: int = 2,
    base_lang: str = "und",
    no_vocals_wav: Path | None = None,
    sub_srt: Path | None = None,
    ducking_volume: float = 0.40,
    audio_output_format: str = "aac_20",
    audio_track_title: str | None = None,
    adaptive_loudness_applied: bool = False,
    dub_lang: str = "vie",
    sub_title: str | None = None,
) -> Path:
    """Mux video (stream-copied) + mixed Vietnamese AAC/EAC3 track + original track + optional Vietnamese SRT into MKV."""
    ffmpeg = require_binary("ffmpeg")
    output_mkv.parent.mkdir(parents=True, exist_ok=True)
    use_vocals_removed = no_vocals_wav is not None and no_vocals_wav.is_file()
    is_true_51 = (audio_output_format == "eac3_51" and base_channels >= 6)
    filter_complex = build_mix_filter(
        base_channels,
        base_audio_index,
        use_vocals_removed,
        ducking_volume=ducking_volume,
        audio_output_format=audio_output_format,
        adaptive_loudness_applied=adaptive_loudness_applied,
    )

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        video_source,
        "-i",
        str(dub_wav),
    ]
    input_count = 2
    if use_vocals_removed and no_vocals_wav is not None:
        cmd.extend(["-i", str(no_vocals_wav)])
        input_count += 1

    sub_input_idx: int | None = None
    if sub_srt is not None and Path(sub_srt).is_file():
        sub_input_idx = input_count
        cmd.extend(["-i", str(sub_srt)])

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-map",
            f"0:a:{base_audio_index}",
        ]
    )
    eff_lang = (dub_lang or "vie").strip() or "vie"
    if sub_input_idx is not None:
        eff_sub_title = sub_title or ("Tiếng Việt (AI Dịch)" if eff_lang == "vie" else f"Subtitles ({eff_lang.upper()})")
        cmd.extend(
            [
                "-map",
                f"{sub_input_idx}:0",
                "-c:s",
                "srt",
                "-metadata:s:s:0",
                f"language={eff_lang}",
                "-metadata:s:s:0",
                f"title={eff_sub_title}",
                "-disposition:s:0",
                "default",
            ]
        )

    dub_title = audio_track_title or (
        "Thuyết Minh (Dolby 5.1)" if is_true_51 else "Thuyết Minh (Stereo)"
    )
    codec_args = (
        ["-c:a:0", "eac3", "-b:a:0", "448k", "-ar:a:0", "48000", "-ac:a:0", "6"]
        if is_true_51
        else ["-c:a:0", "aac", "-b:a:0", "192k", "-ar:a:0", "48000", "-ac:a:0", "2"]
    )

    cmd.extend(
        [
            "-c:v",
            "copy",
            *codec_args,
            "-c:a:1",
            "copy",
            "-metadata:s:a:0",
            f"language={eff_lang}",
            "-metadata:s:a:0",
            f"title={dub_title}",
            "-metadata:s:a:1",
            f"language={base_lang or 'und'}",
            "-metadata:s:a:1",
            "title=Original Audio",
            "-disposition:a:0",
            "default",
            "-disposition:a:1",
            "0",
            str(output_mkv),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg mux lỗi ({proc.returncode}): {proc.stderr.strip()}")
    return output_mkv


def extract_pgs_timing_srt(video_source: str, sub_index: int, out_srt: Path, min_blocks: int = 20) -> bool:
    """Dựng SRT chỉ có mốc thời gian từ gói PGS (gói hiện -> gói xóa kế tiếp).

    Nhiều bản remux không ghi duration_time cho PGS nên `--pgs-ref-stream` của ffsubsync bỏ cuộc;
    cặp gói hiện (ảnh chữ, lớn) / xóa (~30 byte) thì luôn có.
    """
    proc = subprocess.run(
        [require_binary("ffprobe"), "-v", "error", "-select_streams", f"s:{sub_index}",
         "-show_entries", "packet=pts_time,size", "-of", "csv=p=0", str(video_source)],
        capture_output=True, text=True, check=False,
    )
    rows = []
    for line in proc.stdout.split():
        pts, _, size = line.partition(",")
        try:
            rows.append((float(pts), int(size)))
        except ValueError:
            continue
    rows.sort()
    blocks = []
    for i, (pts, size) in enumerate(rows):
        if size > 50 and i + 1 < len(rows) and rows[i + 1][0] > pts:
            # Trần 10s: mất gói xóa thì câu không kéo dài tới tận câu sau
            blocks.append((pts, min(rows[i + 1][0], pts + 10.0)))
    if proc.returncode != 0 or len(blocks) < min_blocks:
        return False

    def ts(sec: float) -> str:
        ms = round(sec * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    out_srt.write_text(
        "".join(f"{n}\n{ts(a)} --> {ts(b)}\nx\n\n" for n, (a, b) in enumerate(blocks, 1)), encoding="utf-8"
    )
    return True


def _cue_count(srt_path: Path) -> int:
    from thuyet_minh.srt_utils import parse_subtitles

    return len(parse_subtitles(srt_path.read_text(encoding="utf-8")))


def _overlap_count(srt_path: Path) -> int:
    from thuyet_minh.srt_utils import parse_subtitles

    cues = parse_subtitles(srt_path.read_text(encoding="utf-8"))
    return sum(1 for a, b in itertools.pairwise(cues) if b.start_ms < a.end_ms - 50)


def _split_scrambled(srt_out: Path, srt_in: Path) -> bool:
    """Căn từng đoạn xếp sai khúc (câu đè nhau) mà ffsubsync vẫn báo thành công. Đọc lỗi -> coi như hỏng."""
    try:
        return _overlap_count(srt_out) > _overlap_count(srt_in) + max(5, _cue_count(srt_in) // 50)
    except Exception:  # noqa: BLE001
        return True


_SRT_END_TS_RE = re.compile(r"-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def _srt_last_end_sec(path: Path) -> float:
    """Đọc mốc kết thúc (giây) của câu cuối trong file SRT để hậu kiểm chống kéo dãn quá độ dài phim."""
    try:
        matches = _SRT_END_TS_RE.findall(path.read_text(encoding="utf-8", errors="ignore"))
        if not matches:
            return 0.0
        h, m, s, ms = matches[-1]
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000.0
    except OSError:
        return 0.0


def _probe_video_duration_sec(video_source: str) -> float:
    """Lấy nhanh tổng thời lượng video (giây) bằng ffprobe để kiểm tra phụ đề không vượt quá phim."""
    if not video_source or str(video_source).lower().endswith(".srt"):
        return 0.0
    try:
        ffprobe_bin = require_binary("ffprobe")
        out = subprocess.check_output(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_source),
            ],
            stderr=subprocess.DEVNULL,
            timeout=12,
            text=True,
        ).strip()
        val = float(out)
        return val if val > 0 else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def align_srt_with_ffsubsync(
    video_source: str,
    srt_in: Path,
    srt_out: Path,
    tmp_dir: Path,
    *,
    embedded_sub_track: EmbeddedSubTrack | None = None,
    ref_srt_path: Path | None = None,
    use_split_sync: bool = True,
) -> SyncReport:
    """Align SRT against local reference SRT, embedded sub track, full local video, or multi-segment HTTP."""
    from ffsubsync.ffsubsync import make_parser
    from ffsubsync.ffsubsync import run as ffsubsync_run

    srt_out.parent.mkdir(parents=True, exist_ok=True)
    pgs_ref = Path(tmp_dir) / "pgs_ref.srt"
    use_pgs = (
        ref_srt_path is None
        and embedded_sub_track is not None
        and embedded_sub_track.is_pgs
        # Track forced (chỉ biển hiệu) quá thưa: ép cả bộ thoại vào sẽ phá timeline -> cần >= 30% số câu
        and extract_pgs_timing_srt(
            video_source, embedded_sub_track.sub_index, pgs_ref, min_blocks=max(20, _cue_count(srt_in) * 3 // 10)
        )
    )
    if use_pgs:
        ref_srt_path = pgs_ref
    if (
        ref_srt_path is not None
        and Path(ref_srt_path).is_file()
        and Path(ref_srt_path).stat().st_size > 0
        # Tránh lấy file phụ đề tham chiếu quá thưa (như track forced) làm hỏng timeline cả phim
        and _cue_count(Path(ref_srt_path)) >= max(20, _cue_count(srt_in) * 3 // 10)
    ):
        argv = [
            str(ref_srt_path),
            "-i",
            str(srt_in),
            "-o",
            str(srt_out),
            "--skip-sync-on-low-quality",
            "--max-offset-seconds",
            "120",
            *_SUB_REF_QUALITY_ARGS,
        ]
        method = "embedded_pgs" if use_pgs else "sub_to_sub"
    else:
        argv = [
            str(video_source),
            "-i",
            str(srt_in),
            "-o",
            str(srt_out),
            "--skip-sync-on-low-quality",
            "--max-offset-seconds",
            "120",
        ]
        method = "local_full"
        if embedded_sub_track is not None and embedded_sub_track.is_text and not getattr(embedded_sub_track, "is_forced", False):
            argv.extend(["--reference-stream", f"0:s:{embedded_sub_track.sub_index}", *_SUB_REF_QUALITY_ARGS])
            method = "embedded_sub"
        elif str(video_source).startswith(("http://", "https://")):
            argv.extend(
                [
                    "--multi-segment-sync",
                    "--segment-count",
                    "8",
                    "--skip-intro-outro",
                    "--parallel-workers",
                    "4",
                ]
            )
            method = "http_multi_segment"
        elif use_split_sync:
            argv.extend(["--split-penalty", "5"])
            method = "local_full_split"

    try:
        args = make_parser().parse_args(argv)
        res = ffsubsync_run(args)
        ok = bool(res.get("sync_was_successful")) and srt_out.is_file()
        if ok and method in ("embedded_sub", "embedded_pgs", "sub_to_sub") and not str(video_source).lower().endswith(".srt"):
            off = res.get("offset_seconds")
            scl = res.get("framerate_scale_factor")
            if (off is not None and abs(float(off)) > 20.0) or (scl is not None and abs(float(scl) - 1.0) > 0.02):
                ok = False
        if "--split-penalty" in argv and (not ok or _split_scrambled(srt_out, srt_in)):
            # Retry once with global offset+framerate if piecewise split fails on sparse speech.
            plain_argv = [a for a in argv if a not in {"--split-penalty", "5"}]
            res = ffsubsync_run(make_parser().parse_args(plain_argv))
            ok = bool(res.get("sync_was_successful")) and srt_out.is_file()
            method = "local_full"
        if ok and method in ("http_multi_segment", "local_full", "local_full_split"):
            # Hậu kiểm chống kéo dãn sai framerate (ví dụ phim 25fps bị ffsubsync áp nhầm scale=1.0427
            # làm câu cuối vượt quá tổng thời lượng phim trong khi phụ đề gốc nằm gọn trong phim).
            scl = res.get("framerate_scale_factor")
            if scl is not None and abs(float(scl) - 1.0) > 0.01:
                vid_dur = _probe_video_duration_sec(video_source)
                out_end = _srt_last_end_sec(srt_out)
                in_end = _srt_last_end_sec(srt_in)
                if vid_dur > 60.0 and out_end > vid_dur + 10.0 and 0 < in_end <= vid_dur + 15.0:
                    nofps_argv = [a for a in argv if a not in {"--split-penalty", "5"}]
                    if "--no-fix-framerate" not in nofps_argv:
                        nofps_argv.append("--no-fix-framerate")
                    res_retry = ffsubsync_run(make_parser().parse_args(nofps_argv))
                    ok_retry = bool(res_retry.get("sync_was_successful")) and srt_out.is_file()
                    if ok_retry and _srt_last_end_sec(srt_out) <= vid_dur + 15.0:
                        res = res_retry
                        method = f"{method}_nofps"
                    else:
                        srt_out.write_text(srt_in.read_text(encoding="utf-8"), encoding="utf-8")
                        return SyncReport(
                            success=True,
                            offset_seconds=0.0,
                            framerate_scale=1.0,
                            method=f"{method}_kept_raw",
                        )
        if not ok:
            if method in ("embedded_sub", "embedded_pgs", "sub_to_sub") and not str(video_source).lower().endswith(".srt"):
                # Gotcha 6: track/sub tham chiếu không khớp -> căn theo audio gốc thay vì giữ sub lệch
                return align_srt_with_ffsubsync(video_source, srt_in, srt_out, tmp_dir, use_split_sync=use_split_sync)
            srt_out.write_text(srt_in.read_text(encoding="utf-8"), encoding="utf-8")
            return SyncReport(
                success=False,
                offset_seconds=res.get("offset_seconds"),
                framerate_scale=res.get("framerate_scale_factor"),
                method=method,
                error="ffsubsync không đạt ngưỡng chất lượng đồng bộ.",
            )
        return SyncReport(
            success=True,
            offset_seconds=res.get("offset_seconds"),
            framerate_scale=res.get("framerate_scale_factor"),
            method=method,
        )
    except Exception as exc:  # noqa: BLE001
        if method in ("embedded_sub", "embedded_pgs"):
            # Ví dụ PGS không có duration_time -> ffsubsync không lấy được mốc, chuyển sang audio
            return align_srt_with_ffsubsync(video_source, srt_in, srt_out, tmp_dir, use_split_sync=use_split_sync)
        srt_out.write_text(srt_in.read_text(encoding="utf-8"), encoding="utf-8")
        return SyncReport(success=False, method=method, error=str(exc))


def auto_select_and_sync_subtitle(
    video_source: str,
    candidates: list[tuple[str, str]],
    out_srt: Path,
    tmp_dir: Path,
    *,
    embedded_sub_track: EmbeddedSubTrack | None = None,
    aligner: Callable[..., SyncReport] | None = None,
) -> tuple[str, SyncReport]:
    """Run alignment across ranked subtitle candidates and keep the best-synced SRT."""
    if not candidates:
        raise ValueError("Không có ứng viên phụ đề nào để tự động căn chỉnh.")

    align_fn = aligner or align_srt_with_ffsubsync
    best_choice: tuple[tuple[int, float, float], str, Path, SyncReport] | None = None

    for idx, (label, srt_text) in enumerate(candidates):
        cand_in = tmp_dir / f"cand_{idx}_in.srt"
        cand_out = tmp_dir / f"cand_{idx}_out.srt"
        cand_in.write_text(srt_text, encoding="utf-8")

        report = align_fn(
            video_source,
            cand_in,
            cand_out,
            tmp_dir,
            embedded_sub_track=embedded_sub_track,
        )
        scale_dev = abs((report.framerate_scale or 1.0) - 1.0)
        abs_off = abs(report.offset_seconds or 0.0)
        # Prefer successful sync, minimal framerate deviation, and smallest offset.
        rank_key: tuple[int, float, float] = (
            0 if report.success else 1,
            round(scale_dev, 4),
            abs_off,
        )
        if best_choice is None or rank_key < best_choice[0]:
            best_choice = (rank_key, label, cand_out, report)

    assert best_choice is not None
    _, chosen_label, winner_path, winner_report = best_choice
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    out_srt.write_text(winner_path.read_text(encoding="utf-8"), encoding="utf-8")
    winner_report.chosen_label = chosen_label
    return chosen_label, winner_report


def mux_mkv_copy(
    video_source: str,
    dubbed_audio: Path,
    output_mkv: Path,
    base_audio_index: int = 0,
    base_lang: str = "und",
    sub_srt: Path | None = None,
    audio_output_format: str = "eac3_51",
    audio_track_title: str | None = None,
    dub_lang: str = "vie",
    sub_title: str | None = None,
) -> Path:
    """Instantly mux video + pre-mixed Vietnamese audio + original audio + SRT into MKV using 100% stream copy (-c copy).

    Runs in <2 seconds with ~0% CPU because no audio/video decoding or filtering occurs locally.
    """
    ffmpeg = require_binary("ffmpeg")
    output_mkv.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(video_source),
        "-i",
        str(dubbed_audio),
    ]
    sub_input_idx: int | None = None
    if sub_srt is not None and Path(sub_srt).is_file():
        sub_input_idx = 2
        cmd.extend(["-i", str(sub_srt)])

    cmd.extend(
        [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            f"0:a:{base_audio_index}",
        ]
    )
    eff_lang = (dub_lang or "vie").strip() or "vie"
    if sub_input_idx is not None:
        eff_sub_title = sub_title or ("Tiếng Việt (Phụ đề chuẩn)" if eff_lang == "vie" else f"Subtitles ({eff_lang.upper()})")
        cmd.extend(
            [
                "-map",
                f"{sub_input_idx}:0",
                "-c:s",
                "srt",
                "-metadata:s:s:0",
                f"language={eff_lang}",
                "-metadata:s:s:0",
                f"title={eff_sub_title}",
                "-disposition:s:0",
                "default",
            ]
        )
    if audio_track_title:
        track_title = audio_track_title
    else:
        track_title = (
            "Thuyết Minh (Dolby 5.1)"
            if audio_output_format == "eac3_51"
            else "Thuyết Minh (Stereo)"
        )
    cmd.extend(
        [
            "-c:v",
            "copy",
            "-c:a:0",
            "copy",
            "-c:a:1",
            "copy",
            "-metadata:s:a:0",
            f"language={eff_lang}",
            "-metadata:s:a:0",
            f"title={track_title}",
            "-metadata:s:a:1",
            f"language={base_lang or 'und'}",
            "-metadata:s:a:1",
            "title=Original Audio (Gốc)",
            "-disposition:a:0",
            "default",
            "-disposition:a:1",
            "0",
            str(output_mkv),
        ]
    )
    subprocess.run(cmd, check=True)
    return output_mkv

