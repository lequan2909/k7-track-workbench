"""Adversarial verification tests for Percy Jackson S03E01 audio quality and default worker configuration."""

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from thuyet_minh.addon import build_auto_job_request
from thuyet_minh.colab_worker_v8_vieneu import measure_edge_rasp_48k
from thuyet_minh.models import AppConfig, StreamCandidate

PERCY_MKV = Path(__file__).resolve().parent.parent / "library" / "Percy_Jackson_and_the_Olympians_tt12324366_3_1_cf7167b67c.mkv"


def test_percy_jackson_s03e01_mkv_integrity_and_track_metadata():
    """Xác minh file MKV Percy Jackson S03E01 trong Kho phim và metadata track 1 VieNeu-TTS 48kHz."""
    if not PERCY_MKV.is_file():
        pytest.skip(f"File phim {PERCY_MKV} không có trên máy local")

    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(PERCY_MKV),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(res.stdout)
    streams = meta.get("streams", [])

    # Stream 0: Video
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    assert video_stream is not None

    # Stream 1: Audio Thuyet Minh VieNeu-TTS 48kHz 5.1
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    assert len(audio_streams) >= 2, "File MKV phải chứa tối thiểu 2 track audio (Thuyết minh + Gốc)"

    tm_track = audio_streams[0]
    assert tm_track.get("codec_name") == "eac3"
    assert int(tm_track.get("sample_rate", 0)) == 48000
    assert int(tm_track.get("channels", 0)) == 6
    title = tm_track.get("tags", {}).get("title", "")
    assert "VieNeu-TTS 48kHz" in title
    assert "Dolby 5.1" in title

    # Độ lệch thời lượng giữa video và track thuyết minh < 100ms
    v_dur = float(video_stream.get("duration", 0))
    a_dur = float(tm_track.get("duration", 0))
    assert abs(v_dur - a_dur) < 0.100, f"Độ lệch thời lượng video ({v_dur}s) và audio ({a_dur}s) quá lớn"


def test_percy_jackson_s03e01_patched_cues_acoustics(tmp_path: Path):
    """Kiểm tra âm học 2 mốc 4:57 (Cue 39) và 5:08 (Cue 40): không méo, độ dài ~269ms, edge_rasp <= 1.0%."""
    if not PERCY_MKV.is_file():
        pytest.skip(f"File phim {PERCY_MKV} không có trên máy local")

    out_wav = tmp_path / "percy_slice_294_312.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            "294",
            "-to",
            "312",
            "-i",
            str(PERCY_MKV),
            "-map",
            "0:1",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        capture_output=True,
        check=True,
    )

    with wave.open(str(out_wav), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())

    data = np.frombuffer(raw, dtype=np.int16).reshape(-1, n_ch)
    # Kênh thoại Center (FC) là channel index 2 trong 5.1
    fc = data[:, 2].astype(np.float32) / 32768.0

    # Mốc 1: Cue 39 tại 4:54.875s (offset 0.875s trong đoạn 294-312), thời lượng ~269ms
    clip1 = fc[int(0.875 * sr) : int(1.144 * sr)]
    dur1_ms = len(clip1) * 1000 / sr
    assert 200 <= dur1_ms <= 350, f"Độ dài câu thán từ 1 ({dur1_ms}ms) không đúng chuẩn gọn gàng"
    rasp1 = measure_edge_rasp_48k(clip1, sr=sr)
    assert rasp1 <= 1.0, f"Độ rè biên thán từ 1 ({rasp1}%) vượt ngưỡng phòng thu"
    assert np.max(np.abs(clip1)) < 0.99, "Tín hiệu bị clipping ở thán từ 1"

    # Mốc 2: Cue 40 tại 5:06.167s (offset 12.167s trong đoạn 294-312), thời lượng ~269ms
    clip2 = fc[int(12.167 * sr) : int(12.436 * sr)]
    dur2_ms = len(clip2) * 1000 / sr
    assert 200 <= dur2_ms <= 350, f"Độ dài câu thán từ 2 ({dur2_ms}ms) không đúng chuẩn gọn gàng"
    rasp2 = measure_edge_rasp_48k(clip2, sr=sr)
    assert rasp2 <= 1.0, f"Độ rè biên thán từ 2 ({rasp2}%) vượt ngưỡng phòng thu"
    assert np.max(np.abs(clip2)) < 0.99, "Tín hiệu bị clipping ở thán từ 2"


def test_addon_auto_job_request_default_worker():
    """Kiểm tra job tạo từ Nuvio Addon mặc định sử dụng v8_vieneu."""
    cfg = AppConfig()
    stream = StreamCandidate(
        name="TorBox 1080p",
        title="Percy.Jackson.S03E01.1080p.mkv",
        url="http://example.com/video.mkv",
        size_bytes=2_000_000_000,
        filename="video.mkv",
        video_hash="abc123hash",
    )
    req = build_auto_job_request(
        cfg=cfg,
        media_type="series",
        item_id="tt12324366:3:1",
        meta={"name": "Percy Jackson and the Olympians", "resolved_imdb_id": "tt12324366"},
        stream=stream,
    )
    assert req.worker_version == "v8_vieneu"
    assert req.audio_output_format == "eac3_51"
