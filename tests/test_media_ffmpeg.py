"""Real FFmpeg/FFprobe integration tests for track probing, slot fitting, and MKV muxing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from thuyet_minh.media_ffmpeg import (
    align_srt_with_ffsubsync,
    auto_select_and_sync_subtitle,
    extract_embedded_subtitle,
    mux_mkv,
    probe_media,
    probe_subtitle_tracks,
)
from thuyet_minh.models import SyncReport
from thuyet_minh.srt_utils import parse_subtitles


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    assert path, "ffmpeg must be installed to run media tests"
    return path


def test_probe_selects_51_over_commentary_and_mux_51_mkv(tmp_path: Path):
    ff = _ffmpeg()
    src_mkv = tmp_path / "source_51.mkv"
    # Create synthetic 4s video with track 0 = Commentary 2.0, track 1 = eng 5.1.
    subprocess.run(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4:size=320x240:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=duration=4:color=pink",
            "-filter_complex",
            "[1:a]aformat=channel_layouts=stereo[a0];[2:a]aformat=channel_layouts=5.1[a1]",
            "-map",
            "0:v:0",
            "-map",
            "[a0]",
            "-map",
            "[a1]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a:0",
            "aac",
            "-c:a:1",
            "ac3",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:a:0",
            "title=Director Commentary",
            "-disposition:a:0",
            "comment",
            "-metadata:s:a:1",
            "language=eng",
            "-metadata:s:a:1",
            "title=Main 5.1",
            str(src_mkv),
        ],
        check=True,
    )

    dur, tracks = probe_media(str(src_mkv))
    assert dur >= 3.5
    assert len(tracks) == 2
    assert tracks[0].is_commentary is True
    assert tracks[1].recommended is True
    assert tracks[1].channels == 6

    dub_wav = tmp_path / "dub.wav"
    subprocess.run(
        [ff, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=520:duration=4:sample_rate=48000", "-ac", "2", str(dub_wav)],
        check=True,
    )

    out_mkv = tmp_path / "final.mkv"
    mux_mkv(
        str(src_mkv),
        dub_wav,
        out_mkv,
        base_audio_index=1,
        base_channels=6,
        base_lang="eng",
    )

    out_dur, out_tracks = probe_media(str(out_mkv))
    assert out_dur >= 3.5
    assert len(out_tracks) == 2
    assert out_tracks[0].language == "vie"
    assert out_tracks[0].codec == "aac"
    assert out_tracks[0].channels == 2
    assert out_tracks[1].codec == "ac3"


def test_build_mix_filter_applies_loudnorm_and_deep_center_ducking():
    from thuyet_minh.media_ffmpeg import build_mix_filter

    fg_51 = build_mix_filter(base_channels=6, base_audio_index=0)
    assert "loudnorm=I=-16:TP=-1.5:LRA=11" in fg_51
    assert "ratio=20" in fg_51
    assert "threshold=0.003" in fg_51
    assert "fc_duck" in fg_51

    fg_stereo = build_mix_filter(base_channels=2, base_audio_index=0)
    assert "loudnorm=I=-16:TP=-1.5:LRA=11" in fg_stereo
    assert "ratio=12" in fg_stereo
    assert "bg_duck" in fg_stereo


def test_mux_stereo_20_mkv(tmp_path: Path):
    ff = _ffmpeg()
    src_mkv = tmp_path / "source_20.mkv"
    subprocess.run(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=160x120:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "2",
            str(src_mkv),
        ],
        check=True,
    )
    dub_wav = tmp_path / "dub_20.wav"
    subprocess.run(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=600:duration=1",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(dub_wav),
        ],
        check=True,
    )
    out_mkv = tmp_path / "final_20.mkv"
    mux_mkv(str(src_mkv), dub_wav, out_mkv, base_audio_index=0, base_channels=2, base_lang="jpn")
    _, out_tracks = probe_media(str(out_mkv))
    assert len(out_tracks) == 2
    assert out_tracks[0].language == "vie"
    assert out_tracks[1].language == "jpn"


def test_mux_mkv_embeds_vietnamese_subtitle(tmp_path: Path):
    ff = _ffmpeg()
    src_mkv = tmp_path / "src_test.mkv"
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(src_mkv),
        ],
        check=True,
    )
    dub_wav = tmp_path / "dub.wav"
    subprocess.run([ff, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=600:duration=1", str(dub_wav)], check=True)
    sub_srt = tmp_path / "vi.srt"
    sub_srt.write_text("1\n00:00:00,100 --> 00:00:00,900\nXin chào Zima Blue!\n", encoding="utf-8")
    out_mkv = tmp_path / "out_with_sub.mkv"
    mux_mkv(str(src_mkv), dub_wav, out_mkv, base_audio_index=0, base_channels=2, base_lang="eng", sub_srt=sub_srt)
    subs = probe_subtitle_tracks(str(out_mkv))
    assert len(subs) == 1
    assert subs[0].language == "vie"
    assert "Tiếng Việt" in subs[0].title


def test_probe_and_extract_embedded_subtitle_from_mkv(tmp_path: Path):
    ff = _ffmpeg()
    srt_in = tmp_path / "embed.srt"
    srt_in.write_text("1\n00:00:00,500 --> 00:00:01,500\nHello embedded world\n", encoding="utf-8")
    src_mkv = tmp_path / "with_sub.mkv"
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=2",
            "-i", str(srt_in),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-c:s", "srt",
            "-metadata:s:s:0", "language=eng",
            "-metadata:s:s:0", "title=English SDH",
            str(src_mkv),
        ],
        check=True,
    )

    sub_tracks = probe_subtitle_tracks(str(src_mkv))
    assert len(sub_tracks) == 1
    assert sub_tracks[0].language == "eng"
    assert sub_tracks[0].is_text is True

    extracted = tmp_path / "out_embed.srt"
    extract_embedded_subtitle(str(src_mkv), sub_tracks[0].sub_index, extracted)
    assert "Hello embedded world" in extracted.read_text(encoding="utf-8")


def test_align_srt_against_embedded_sub_track_fixes_offset(tmp_path: Path):
    ff = _ffmpeg()
    ref_srt = tmp_path / "ref.srt"
    ref_srt.write_text(
        "1\n00:00:03,000 --> 00:00:04,500\nLine one\n\n"
        "2\n00:00:06,000 --> 00:00:07,500\nLine two\n\n"
        "3\n00:00:09,000 --> 00:00:10,500\nLine three\n",
        encoding="utf-8",
    )
    src_mkv = tmp_path / "ref_video.mkv"
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=12:size=160x120:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=12",
            "-i", str(ref_srt),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-c:s", "srt",
            str(src_mkv),
        ],
        check=True,
    )

    shifted_vi = tmp_path / "shifted_vi.srt"
    shifted_vi.write_text(
        "1\n00:00:00,500 --> 00:00:02,000\nCâu một\n\n"
        "2\n00:00:03,500 --> 00:00:05,000\nCâu hai\n\n"
        "3\n00:00:06,500 --> 00:00:08,000\nCâu ba\n",
        encoding="utf-8",
    )
    out_vi = tmp_path / "synced_vi.srt"
    sub_tracks = probe_subtitle_tracks(str(src_mkv))
    report = align_srt_with_ffsubsync(
        str(src_mkv),
        shifted_vi,
        out_vi,
        tmp_path,
        embedded_sub_track=sub_tracks[0],
        use_split_sync=False,
    )

    assert isinstance(report, SyncReport)
    assert report.success is True
    assert report.offset_seconds is not None
    assert abs(report.offset_seconds - 2.5) < 0.3
    synced_cues = parse_subtitles(out_vi.read_text(encoding="utf-8"))
    assert abs(synced_cues[0].start_ms - 3000) < 300


def test_auto_select_and_sync_picks_best_candidate(tmp_path: Path):
    def fake_aligner(video_source, srt_in: Path, srt_out: Path, work_dir: Path, **kwargs):
        txt = srt_in.read_text(encoding="utf-8")
        if "BAD-CUT" in txt:
            srt_out.write_text(txt, encoding="utf-8")
            return SyncReport(success=False, error="low quality")
        srt_out.write_text(txt.replace("00:00:01,000", "00:00:01,500"), encoding="utf-8")
        return SyncReport(success=True, offset_seconds=0.5, framerate_scale=1.0, method="audio")

    out_srt = tmp_path / "winner.srt"
    label, report = auto_select_and_sync_subtitle(
        "movie.mkv",
        [
            ("sub_bad", "1\n00:00:01,000 --> 00:00:02,000\nBAD-CUT\n"),
            ("sub_good", "1\n00:00:01,000 --> 00:00:02,000\nGOOD-MATCH\n"),
        ],
        out_srt,
        tmp_path,
        aligner=fake_aligner,
    )
    assert label == "sub_good"
    assert report.success is True
    assert "00:00:01,500" in out_srt.read_text(encoding="utf-8")


def test_mux_mkv_copy_command_structure(monkeypatch, tmp_path: Path):
    from thuyet_minh.media_ffmpeg import mux_mkv_copy

    captured_cmd = []

    def fake_run(cmd, check=True):
        captured_cmd.extend(cmd)
        out_file = Path(cmd[-1])
        out_file.write_text("dummy-mkv", encoding="utf-8")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("thuyet_minh.media_ffmpeg.require_binary", lambda name: "ffmpeg")

    src_video = tmp_path / "src.mkv"
    src_video.write_text("video", encoding="utf-8")
    dub_audio = tmp_path / "dub.m4a"
    dub_audio.write_text("audio", encoding="utf-8")
    out_mkv = tmp_path / "out.mkv"
    sub_srt = tmp_path / "sub.srt"
    sub_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")

    res = mux_mkv_copy(str(src_video), dub_audio, out_mkv, sub_srt=sub_srt)
    assert res == out_mkv
    assert "-c:v" in captured_cmd
    assert "copy" in captured_cmd
    assert "-c:a:0" in captured_cmd
    assert "-c:a:1" in captured_cmd


def test_mix_dubbed_audio_local_command_structure(monkeypatch, tmp_path: Path):
    from thuyet_minh.media_ffmpeg import mix_dubbed_audio_local

    captured_cmd = []

    def fake_run(cmd, check=True):
        captured_cmd.extend(cmd)
        out_file = Path(cmd[-1])
        out_file.write_text("dummy-audio", encoding="utf-8")
        ret = type("Proc", (), {"returncode": 0})()
        return ret

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("thuyet_minh.media_ffmpeg.require_binary", lambda name: "ffmpeg")

    src_video = tmp_path / "src.mkv"
    src_video.write_text("video", encoding="utf-8")
    dub_wav = tmp_path / "dub.flac"
    dub_wav.write_text("flac", encoding="utf-8")
    out_audio = tmp_path / "out.eac3"

    res = mix_dubbed_audio_local(
        video_source=str(src_video),
        dub_wav=dub_wav,
        output_audio=out_audio,
        base_channels=6,
        audio_output_format="eac3_51",
    )
    assert res == out_audio
    assert "-c:a" in captured_cmd
    assert "eac3" in captured_cmd
    assert "448k" in captured_cmd
    assert "-filter_complex" in captured_cmd
    fc_idx = captured_cmd.index("-filter_complex")
    fg = captured_cmd[fc_idx + 1]
    assert "fc_duck" in fg
    assert "channelsplit=channel_layout=5.1" in fg




def test_sdh_title_matches_whole_words_only():
    from thuyet_minh.media_ffmpeg import _SDH_TITLE_RE

    for title in ("SDH", "English [SDH]", "English (HI)", "CC", "Hearing Impaired", "eng.hi"):
        assert _SDH_TITLE_RE.search(title), title
    for title in ("Chinese", "Hindi", "Mecca", "Forced", "Thai", "Ukr.Eng"):
        assert not _SDH_TITLE_RE.search(title), title


def test_ffsubsync_quality_gate_only_raised_for_subtitle_reference(tmp_path: Path, monkeypatch):
    import ffsubsync.ffsubsync as ffs

    from thuyet_minh.media_ffmpeg import EmbeddedSubTrack, align_srt_with_ffsubsync

    seen: list = []

    def fake_run(args):
        seen.append(args.quality_max_offset_seconds)
        Path(args.srtout).write_text("1\n00:00:01,000 --> 00:00:02,000\nXin chào\n", encoding="utf-8")
        return {"sync_was_successful": True, "offset_seconds": 0.0, "framerate_scale_factor": 1.0}

    monkeypatch.setattr(ffs, "run", fake_run)
    srt_in = tmp_path / "in.srt"
    srt_in.write_text("1\n00:00:01,000 --> 00:00:02,000\nXin chào\n", encoding="utf-8")
    ref = tmp_path / "ref.srt"
    ref.write_text(
        "".join(f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},500\nHi\n\n" for i in range(1, 21)),
        encoding="utf-8",
    )
    track = EmbeddedSubTrack(sub_index=0, stream_index=2, codec="subrip", language="eng", title="", is_text=True, is_pgs=False, is_sdh=False)

    align_srt_with_ffsubsync("movie.mkv", srt_in, tmp_path / "a.srt", tmp_path, ref_srt_path=ref)
    align_srt_with_ffsubsync("movie.mkv", srt_in, tmp_path / "b.srt", tmp_path, embedded_sub_track=track)
    align_srt_with_ffsubsync("movie.mkv", srt_in, tmp_path / "c.srt", tmp_path, use_split_sync=False)
    # Mốc phụ đề (sub_to_sub, embedded_sub): cổng 120s; mốc audio: giữ mặc định của ffsubsync
    assert seen[0] == 120.0 and seen[1] == 120.0
    assert seen[2] != 120.0



_ONE_CUE = "1\n00:00:01,000 --> 00:00:02,000\nXin chào\n"


def _fake_ffprobe(monkeypatch, stdout: str, returncode: int = 0):
    import subprocess

    import thuyet_minh.media_ffmpeg as mf

    monkeypatch.setattr(mf, "require_binary", lambda name: name)
    monkeypatch.setattr(
        mf.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, returncode, stdout=stdout, stderr="")
    )


def test_extract_pgs_timing_pairs_show_and_clear_packets(tmp_path: Path, monkeypatch):
    """PGS không có duration_time: mốc = gói hiện (lớn) -> gói xóa kế tiếp (~30 byte)."""
    from thuyet_minh.media_ffmpeg import extract_pgs_timing_srt
    from thuyet_minh.srt_utils import parse_subtitles

    rows = "".join(f"{10 + i * 3}.500000,25000\n{12 + i * 3}.000000,30\n" for i in range(25))
    _fake_ffprobe(monkeypatch, rows)
    out = tmp_path / "pgs.srt"
    assert extract_pgs_timing_srt("movie.mkv", 0, out)
    cues = parse_subtitles(out.read_text(encoding="utf-8"))
    assert len(cues) == 25 and (cues[0].start_ms, cues[0].end_ms) == (10500, 12000)
    assert (cues[-1].start_ms, cues[-1].end_ms) == (82500, 84000)

    _fake_ffprobe(monkeypatch, "8.0,25000\n9.0,30\n")  # quá ít câu -> không dùng làm mốc
    assert not extract_pgs_timing_srt("movie.mkv", 0, tmp_path / "few.srt")


def test_embedded_pgs_uses_packet_timings_as_sub_reference(tmp_path: Path, monkeypatch):
    import ffsubsync.ffsubsync as ffs

    from thuyet_minh.media_ffmpeg import EmbeddedSubTrack, align_srt_with_ffsubsync

    _fake_ffprobe(monkeypatch, "".join(f"{i * 3}.0,25000\n{i * 3 + 2}.0,30\n" for i in range(30)))
    calls: list = []

    def fake_run(args):
        calls.append(args)
        Path(args.srtout).write_text(_ONE_CUE, encoding="utf-8")
        return {"sync_was_successful": True, "offset_seconds": 15.2, "framerate_scale_factor": 1.0}

    monkeypatch.setattr(ffs, "run", fake_run)
    srt_in = tmp_path / "in.srt"
    srt_in.write_text(_ONE_CUE, encoding="utf-8")
    track = EmbeddedSubTrack(sub_index=0, stream_index=2, codec="hdmv_pgs_subtitle", language="eng", is_pgs=True)

    report = align_srt_with_ffsubsync("movie.mkv", srt_in, tmp_path / "out.srt", tmp_path, embedded_sub_track=track)

    assert report.success and report.method == "embedded_pgs" and report.offset_seconds == 15.2
    assert len(calls) == 1 and calls[0].reference == str(tmp_path / "pgs_ref.srt")
    assert calls[0].quality_max_offset_seconds == 120.0


def test_embedded_pgs_unreadable_falls_back_to_audio_sync(tmp_path: Path, monkeypatch):
    """Không đọc được gói PGS -> căn theo audio, không giữ sub thô (Gotcha 6)."""
    import ffsubsync.ffsubsync as ffs

    from thuyet_minh.media_ffmpeg import EmbeddedSubTrack, align_srt_with_ffsubsync

    _fake_ffprobe(monkeypatch, "", returncode=1)
    calls: list = []

    def fake_run(args):
        calls.append(args)
        Path(args.srtout).write_text(_ONE_CUE, encoding="utf-8")
        return {"sync_was_successful": True, "offset_seconds": 5.0, "framerate_scale_factor": 1.0}

    monkeypatch.setattr(ffs, "run", fake_run)
    srt_in = tmp_path / "in.srt"
    srt_in.write_text(_ONE_CUE, encoding="utf-8")
    track = EmbeddedSubTrack(sub_index=0, stream_index=2, codec="hdmv_pgs_subtitle", language="eng", is_pgs=True)

    report = align_srt_with_ffsubsync("movie.mkv", srt_in, tmp_path / "out.srt", tmp_path, embedded_sub_track=track)

    assert report.success and report.method == "local_full_split"
    assert len(calls) == 1 and calls[0].reference == "movie.mkv"


def test_split_sync_with_scrambled_blocks_retries_global(tmp_path: Path, monkeypatch):
    """Căn từng đoạn báo thành công nhưng làm câu đè nhau (Rick S05E09) -> chạy lại căn toàn cục."""
    import ffsubsync.ffsubsync as ffs

    from thuyet_minh.media_ffmpeg import align_srt_with_ffsubsync

    def srt(starts):
        return "".join(
            f"{n}\n00:00:{s:02d},000 --> 00:00:{s + 2:02d},000\nCâu {n}\n\n" for n, s in enumerate(starts, 1)
        )

    clean = srt(range(0, 60, 3))  # 20 câu, không chồng
    scrambled = srt(sorted([*range(0, 30, 3), *range(1, 31, 3)]))  # 2 khúc đè lên nhau
    calls: list = []

    def fake_run(args):
        calls.append(args)
        Path(args.srtout).write_text(scrambled if getattr(args, "split_penalty", None) else clean, encoding="utf-8")
        return {"sync_was_successful": True, "offset_seconds": 15.0, "framerate_scale_factor": 1.0}

    monkeypatch.setattr(ffs, "run", fake_run)
    srt_in = tmp_path / "in.srt"
    srt_in.write_text(clean, encoding="utf-8")

    report = align_srt_with_ffsubsync("movie.mkv", srt_in, tmp_path / "out.srt", tmp_path)

    assert report.success and report.method == "local_full" and len(calls) == 2
    assert (tmp_path / "out.srt").read_text(encoding="utf-8") == clean


def test_sparse_forced_pgs_track_is_not_used_as_reference(tmp_path: Path, monkeypatch):
    """Track forced (25 biển hiệu) cho 200 câu thoại: không dùng làm mốc, căn theo audio."""
    import ffsubsync.ffsubsync as ffs

    from thuyet_minh.media_ffmpeg import EmbeddedSubTrack, align_srt_with_ffsubsync

    _fake_ffprobe(monkeypatch, "".join(f"{i * 30}.0,25000\n{i * 30 + 2}.0,30\n" for i in range(25)))
    srt_in = tmp_path / "in.srt"
    srt_in.write_text(
        "".join(f"{n}\n00:{n // 60:02d}:{n % 60:02d},000 --> 00:{n // 60:02d}:{n % 60:02d},500\nCâu\n\n" for n in range(1, 201)),
        encoding="utf-8",
    )
    calls: list = []

    def fake_run(args):
        calls.append(args)
        Path(args.srtout).write_text(srt_in.read_text(encoding="utf-8"), encoding="utf-8")
        return {"sync_was_successful": True, "offset_seconds": 1.0, "framerate_scale_factor": 1.0}

    monkeypatch.setattr(ffs, "run", fake_run)
    track = EmbeddedSubTrack(sub_index=0, stream_index=2, codec="hdmv_pgs_subtitle", language="eng", is_pgs=True)

    report = align_srt_with_ffsubsync("movie.mkv", srt_in, tmp_path / "out.srt", tmp_path, embedded_sub_track=track)

    assert report.method == "local_full_split" and calls[0].reference == "movie.mkv"


def test_probe_prefers_original_language_over_default_dub(monkeypatch):
    """Bản nhiều thứ tiếng đặt lồng tiếng Bồ Đào Nha 5.1 mặc định: track nền phải là tiếng Anh gốc."""
    import json as _json
    import subprocess as _sp

    from thuyet_minh import media_ffmpeg as mf

    streams = [
        {"index": 1, "codec_type": "audio", "codec_name": "eac3", "channels": 6,
         "tags": {"language": "por"}, "disposition": {"default": 1}},
        {"index": 2, "codec_type": "audio", "codec_name": "eac3", "channels": 6,
         "tags": {"language": "eng"}, "disposition": {"default": 0}},
    ]
    out = _json.dumps({"format": {"duration": "60"}, "streams": streams})
    monkeypatch.setattr(mf, "require_binary", lambda name: name)
    monkeypatch.setattr(mf.subprocess, "run", lambda *a, **k: _sp.CompletedProcess(a, 0, out, ""))
    _dur, tracks = mf.probe_media("x.mkv")
    assert [t.language for t in tracks if t.recommended] == ["eng"]


def test_mux_mkv_default_track_titles(monkeypatch, tmp_path: Path):
    """Xác nhận mux_mkv và mux_mkv_copy dùng nhãn chuẩn Thuyết Minh (Dolby 5.1/Stereo) khi không truyền audio_track_title."""
    from thuyet_minh.media_ffmpeg import mux_mkv, mux_mkv_copy

    captured: list[list[str]] = []

    def fake_run(cmd, *a, **k):
        captured.append(list(cmd))
        out_file = Path(cmd[-1])
        out_file.write_text("dummy", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("thuyet_minh.media_ffmpeg.require_binary", lambda name: "ffmpeg")

    src = tmp_path / "src.mkv"
    src.write_text("v", encoding="utf-8")
    dub = tmp_path / "dub.wav"
    dub.write_text("a", encoding="utf-8")
    out = tmp_path / "out.mkv"

    # 1. mux_mkv với 5.1
    mux_mkv(str(src), dub, out, base_channels=6, audio_output_format="eac3_51")
    cmd1 = captured[-1]
    assert "title=Thuyết Minh (Dolby 5.1)" in cmd1

    # 2. mux_mkv với Stereo
    mux_mkv(str(src), dub, out, base_channels=2, audio_output_format="aac_20")
    cmd2 = captured[-1]
    assert "title=Thuyết Minh (Stereo)" in cmd2

    # 3. mux_mkv_copy với 5.1
    mux_mkv_copy(str(src), dub, out, audio_output_format="eac3_51")
    cmd3 = captured[-1]
    assert "title=Thuyết Minh (Dolby 5.1)" in cmd3

