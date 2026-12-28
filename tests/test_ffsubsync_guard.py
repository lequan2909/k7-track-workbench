"""Kiểm thử hậu kiểm chống ffsubsync kéo dãn sai framerate vượt quá thời lượng phim."""

from __future__ import annotations

from pathlib import Path

from thuyet_minh import media_ffmpeg


def test_ffsubsync_rejects_bad_scale_exceeding_video_duration(tmp_path: Path, monkeypatch) -> None:
    srt_in = tmp_path / "raw.srt"
    srt_out = tmp_path / "aligned.srt"
    # Phụ đề gốc 25fps nằm gọn trong phim 5525s (01:32:05)
    srt_in.write_text(
        "1\n00:01:12,000 --> 00:01:15,000\nCâu đầu\n\n"
        "2\n01:31:58,000 --> 01:32:00,000\nCâu cuối\n",
        encoding="utf-8",
    )

    calls: list[list[str]] = []

    class DummyParser:
        def parse_args(self, argv: list[str]):
            calls.append(list(argv))
            return argv

    def fake_run(argv: list[str]) -> dict:
        if "--no-fix-framerate" not in argv:
            # Lần 1: ffsubsync áp nhầm scale=1.0427 làm câu cuối vượt quá phim tới 01:35:36 (5736s > 5525s)
            srt_out.write_text(
                "1\n00:00:54,989 --> 00:00:56,074\nCâu đầu\n\n"
                "2\n01:35:35,357 --> 01:35:36,608\nCâu cuối\n",
                encoding="utf-8",
            )
            return {"sync_was_successful": True, "offset_seconds": -20.44, "framerate_scale_factor": 1.0427}
        # Lần 2 (--no-fix-framerate): chỉ chỉnh offset nhẹ, câu cuối nằm gọn trong phim
        srt_out.write_text(
            "1\n00:01:12,500 --> 00:01:15,500\nCâu đầu\n\n"
            "2\n01:31:58,500 --> 01:32:00,500\nCâu cuối\n",
            encoding="utf-8",
        )
        return {"sync_was_successful": True, "offset_seconds": 0.5, "framerate_scale_factor": 1.0}

    import ffsubsync.ffsubsync as ffs_mod

    monkeypatch.setattr(ffs_mod, "make_parser", lambda: DummyParser())
    monkeypatch.setattr(ffs_mod, "run", fake_run)
    monkeypatch.setattr(media_ffmpeg, "_probe_video_duration_sec", lambda _src: 5525.24)

    rep = media_ffmpeg.align_srt_with_ffsubsync("https://example.com/movie.mp4", srt_in, srt_out, tmp_path)
    assert rep.success is True
    assert rep.method == "http_multi_segment_nofps"
    assert rep.framerate_scale == 1.0
    assert rep.offset_seconds == 0.5
    assert len(calls) == 2
    assert "--no-fix-framerate" in calls[1]
