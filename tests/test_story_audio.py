import json
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest

from thuyet_minh import story_audio
from thuyet_minh.story_audio import (
    assemble_voice,
    audio_duration_sec,
    export_audio,
    make_cover,
    master_audio,
    mux_story_mkv,
    write_story_srt,
)

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="cần ffmpeg/ffprobe"
)


def _sine(path: Path, ms: int, sr: int = 24000, channels: int = 1, freq: float = 440.0) -> Path:
    n = int(sr * ms / 1000)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            s = int(8000 * math.sin(2 * math.pi * freq * i / sr))
            frames += struct.pack("<h", s) * channels
        w.writeframes(bytes(frames))
    return path


def _probe(path: Path, *extra: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", *extra, str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def test_assemble_voice_sample_accurate(tmp_path):
    a = _sine(tmp_path / "a.wav", 500)
    b = _sine(tmp_path / "b.wav", 250)
    out = tmp_path / "voice.wav"
    times = assemble_voice([(a, 300), (None, 200), (b, 0)], out, lead_in_ms=600, tail_ms=1500)
    assert times == [(600, 1100), (1400, 1400), (1600, 1850)]
    with wave.open(str(out), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2)
        assert w.getnframes() == 24 * (600 + 500 + 300 + 200 + 250 + 1500)
        w.setpos(24 * 600 - 1)
        assert w.readframes(1) == b"\x00\x00"  # lead-in is silence


@needs_ffmpeg
def test_assemble_voice_converts_foreign_format(tmp_path):
    clip = _sine(tmp_path / "stereo44.wav", 1000, sr=44100, channels=2)
    out = tmp_path / "voice.wav"
    times = assemble_voice([(clip, 0)], out, lead_in_ms=0, tail_ms=0)
    start, end = times[0]
    assert start == 0 and abs(end - 1000) <= 2
    assert not (tmp_path / "voice.conv.wav").exists()


def test_write_story_srt_skips_missing(tmp_path):
    class Line:
        text = "Xin chào"

    srt = write_story_srt([(Line(), 600, 1100), ("bỏ qua", 1400, 1400), ("Tạm biệt", 1600, 1850)],
                          tmp_path / "s.srt")
    body = srt.read_text(encoding="utf-8")
    assert "Xin chào" in body and "Tạm biệt" in body and "bỏ qua" not in body
    assert "00:00:00,600 --> 00:00:01,100" in body


@needs_ffmpeg
def test_master_export_mux_pipeline(tmp_path):
    voice = assemble_voice(
        [(_sine(tmp_path / "a.wav", 1500), 400), (_sine(tmp_path / "b.wav", 1500, freq=660), 0)],
        tmp_path / "voice.wav", lead_in_ms=200, tail_ms=300,
    )
    voice_wav = tmp_path / "voice.wav"
    bgm = _sine(tmp_path / "bgm.wav", 700, sr=44100, channels=2, freq=220)  # shorter: must loop

    plain = master_audio(voice_wav, tmp_path / "plain.flac", None, 0.0)
    master = master_audio(voice_wav, tmp_path / "master.flac", bgm, 0.15)
    for f in (plain, master):
        s = _probe(f)["streams"][0]
        assert (s["sample_rate"], s["channels"]) == ("48000", 2)
        assert abs(audio_duration_sec(f) - audio_duration_sec(voice_wav)) < 0.1  # voice decides length

    chapters = [("Chương 1", 0, 2000), ("Chương 2", 2000, 3900)]
    for fmt in ("mp3", "m4b", "flac"):
        out = export_audio(master, fmt, tmp_path / f"story.{fmt}", "Truyện thử", chapters)
        assert out.is_file() and out.stat().st_size > 0
    chaps = _probe(tmp_path / "story.m4b", "-show_chapters")["chapters"]
    assert [c["tags"]["title"] for c in chaps] == ["Chương 1", "Chương 2"]
    assert not (tmp_path / "story.ffmeta").exists()

    srt = write_story_srt([("Câu một", *voice[0]), ("Câu hai", *voice[1])], tmp_path / "story.srt")
    cover = make_cover("Truyện thử", tmp_path / "cover.jpg")
    mkv = mux_story_mkv(cover, master, srt, tmp_path / "story.mkv", "Truyện thử")
    streams = _probe(mkv)["streams"]
    kinds = sorted(s["codec_type"] for s in streams)
    assert kinds == ["audio", "subtitle", "video"]
    audio = next(s for s in streams if s["codec_type"] == "audio")
    assert (audio["codec_name"], audio["sample_rate"], audio["channels"]) == ("aac", "48000", 2)
    assert audio["tags"]["language"] == "vie"
    video = next(s for s in streams if s["codec_type"] == "video")
    assert (video["pix_fmt"], video["profile"]) == ("yuv420p", "High")  # dò mặc định phải thấy khung hình
    pkts = _probe(mkv, "-show_entries", "packet=stream_index,pts_time,pos")["packets"]
    first_video = min(int(p["pos"]) for p in pkts if p["stream_index"] == 0)
    late_audio = [int(p["pos"]) for p in pkts if p["stream_index"] == 1 and float(p["pts_time"]) > 1.0]
    assert not late_audio or first_video < min(late_audio)  # khung hình đầu không bị đẩy ra sau audio
    # không bị cắt theo câu phụ đề cuối (-shortest cũ làm mất đuôi lặng + fade nhạc)
    assert abs(audio_duration_sec(mkv) - audio_duration_sec(master)) < 0.2


@needs_ffmpeg
def test_make_cover_without_font(tmp_path, monkeypatch):
    monkeypatch.setattr(story_audio, "_find_font", lambda: "/khong/ton/tai.ttf")
    cover = make_cover("Tiêu đề: 'lạ'", tmp_path / "cover.jpg")
    s = _probe(cover)["streams"][0]
    assert (s["width"], s["height"]) == (1280, 720)
    assert not (tmp_path / "cover.title.txt").exists()


def test_export_audio_rejects_unknown_format(tmp_path, monkeypatch):
    monkeypatch.setattr(story_audio, "audio_duration_sec", lambda p: 1.0)
    monkeypatch.setattr(story_audio, "require_binary", lambda n: n)
    with pytest.raises(ValueError):
        export_audio(tmp_path / "m.flac", "ogg", tmp_path / "x.ogg", "t", [])


def test_assemble_voice_header_caps_at_4gib():
    h = story_audio._wav_header(5 * 1024**3, 24000)
    riff, data = struct.unpack("<I", h[4:8])[0], struct.unpack("<I", h[40:44])[0]
    assert riff == data == 0xFFFFFFFF
    assert struct.unpack("<I", story_audio._wav_header(100, 24000)[40:44])[0] == 100
