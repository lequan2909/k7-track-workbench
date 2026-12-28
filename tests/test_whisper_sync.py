"""Kiểm thử thuật toán Whisper Anchor Sync."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from thuyet_minh.models import SubtitleCue
from thuyet_minh.srt_utils import parse_subtitles, serialize_srt
from thuyet_minh.whisper_sync import (
    _cluster_median_offset,
    _match_whisper_to_cues,
    anchor_sync_with_whisper,
)


def test_cluster_median_offset_rejects_outliers():
    anchors = [
        (-0.20, 5.0),
        (-0.15, 10.0),
        (-0.18, 15.0),
        (25.4, 20.0),  # outlier
        (-18.0, 25.0),  # outlier
    ]
    res = _cluster_median_offset(anchors)
    assert res is not None
    med_diff, _med_t, count = res
    assert count == 3
    assert abs(med_diff - (-0.18)) < 0.01


def test_match_whisper_to_cues():
    cues = [
        SubtitleCue(index=1, start_ms=5200, end_ms=7000, text="What the hell who took my kombucha"),
        SubtitleCue(index=2, start_ms=12000, end_ms=14000, text="Can you guys wrap all that up"),
    ]
    segs = [
        (5.0, 6.8, "what the hell who took my kombucha"),
        (11.9, 13.8, "can you guys wrap all that up"),
    ]
    pairs = _match_whisper_to_cues(segs, cues)
    assert len(pairs) == 2
    assert abs(pairs[0][0] - (-0.2)) < 0.05
    assert abs(pairs[1][0] - (-0.1)) < 0.05


def test_anchor_sync_with_whisper_end_to_end(tmp_path: Path):
    video = tmp_path / "movie.mkv"
    video.write_bytes(b"0" * 150_000)

    cues = [
        SubtitleCue(index=i, start_ms=i * 10_000, end_ms=i * 10_000 + 2500, text=f"Sample dialogue sentence number {i} here")
        for i in range(1, 21)
    ]
    ref_srt = tmp_path / "ref_sdh.srt"
    ref_srt.write_text(serialize_srt(cues), encoding="utf-8")
    out_srt = tmp_path / "whisper_anchored_en.srt"

    head_segs = [
        SimpleNamespace(start=i * 10.0 + 2.0, end=i * 10.0 + 4.5, text=f"Sample dialogue sentence number {i} here")
        for i in range(1, 6)
    ]
    tail_segs = [
        SimpleNamespace(start=(i * 10.0 - 1100.0) + 2.0, end=(i * 10.0 - 1100.0) + 4.5, text=f"Sample dialogue sentence number {i} here")
        for i in range(16, 21)
    ]

    class FakeModel:
        def __init__(self):
            self.calls = 0

        def transcribe(self, audio, **kwargs):
            self.calls += 1
            return (head_segs if self.calls == 1 else tail_segs), None

    def fake_extract(v, s, st, dur, wav_out: Path):
        wav_out.write_bytes(b"RIFF" + b"\x00" * 2000)
        return True

    with (
        patch("thuyet_minh.whisper_sync._probe_duration_and_eng_audio", return_value=(1280.0, 1)),
        patch("thuyet_minh.whisper_sync._extract_wav_segment", side_effect=fake_extract),
        patch("thuyet_minh.whisper_sync._load_wav_float32", return_value=np.ones(1600, dtype=np.float32)),
        patch("thuyet_minh.whisper_sync._get_whisper_model", return_value=FakeModel()),
    ):
        res = anchor_sync_with_whisper(video, ref_srt, out_srt, tmp_path)

    assert res is not None
    assert res.head_anchors == 5
    assert res.tail_anchors == 5
    assert abs(res.head_offset_sec - 2.0) < 0.05
    assert abs(res.scale - 1.0) < 0.002
    anchored = parse_subtitles(out_srt.read_text(encoding="utf-8"))
    assert len(anchored) == 20
    assert abs(anchored[0].start_ms - 12_000) <= 50


def test_anchor_sync_with_whisper_fallback_when_credits_silent_and_fps_drift(tmp_path: Path):
    """Phim dài có end-credits im lặng và sub ngoài lệch +4.8% FPS vẫn phải bắt được neo cuối để tính scale."""
    video = tmp_path / "cat_movie.mkv"
    video.write_bytes(b"0" * 150_000)

    # 190 câu phụ đề từ 20s đến 5690s (mỗi 30s một câu), thực tế audio nằm ở t_audio = 1.0 + t_sub * 1.048
    cues = [
        SubtitleCue(
            index=i + 1,
            start_ms=(20 + i * 30) * 1000,
            end_ms=(20 + i * 30) * 1000 + 2500,
            text=f"Unique movie dialogue line index {i + 1} with cat",
        )
        for i in range(190)
    ]
    ref_srt = tmp_path / "ref_sdh.srt"
    ref_srt.write_text(serialize_srt(cues), encoding="utf-8")
    out_srt = tmp_path / "whisper_anchored_en.srt"

    class FakeModelCredits:
        def transcribe(self, audio, **kwargs):
            win_start, win_dur = float(audio[0]), float(audio[1])
            if win_start >= 6050.0:
                # End-credits cuối phim hoàn toàn im lặng / nhạc
                return [], None
            segs = []
            for c in cues:
                t_sub = c.start_ms / 1000.0
                t_audio = 1.0 + t_sub * 1.048
                if win_start <= t_audio <= win_start + win_dur - 3.0:
                    segs.append(
                        SimpleNamespace(
                            start=t_audio - win_start,
                            end=t_audio - win_start + 2.5,
                            text=c.text,
                        )
                    )
            return segs, None

    def fake_extract(v, s, st, dur, wav_out: Path):
        wav_out.write_bytes(f"{st:.2f},{dur:.2f}".encode("ascii") + b"\x00" * 2000)
        return True

    def fake_load_wav(wav_path: Path):
        header = wav_path.read_bytes().split(b"\x00", 1)[0].decode("ascii")
        st_s, dur_s = header.split(",")
        return np.array([float(st_s), float(dur_s)], dtype=np.float32)

    with (
        patch("thuyet_minh.whisper_sync._probe_duration_and_eng_audio", return_value=(6420.0, 1)),
        patch("thuyet_minh.whisper_sync._extract_wav_segment", side_effect=fake_extract),
        patch("thuyet_minh.whisper_sync._load_wav_float32", side_effect=fake_load_wav),
        patch("thuyet_minh.whisper_sync._get_whisper_model", return_value=FakeModelCredits()),
    ):
        res = anchor_sync_with_whisper(video, ref_srt, out_srt, tmp_path)

    assert res is not None
    assert res.head_anchors >= 3
    assert res.tail_anchors >= 3
    assert abs(res.scale - 1.048) < 0.002
    anchored = parse_subtitles(out_srt.read_text(encoding="utf-8"))
    # Câu cuối (t_sub=5690s) phải được kéo chuẩn về gần 1.0 + 5690 * 1.048 = 5964.12s
    expected_last_ms = (1.0 + 5690.0 * 1.048) * 1000.0
    assert abs(anchored[-1].start_ms - expected_last_ms) < 500.0
