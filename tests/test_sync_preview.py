"""TDD test for POST /api/subtitles/sync-preview endpoint."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from thuyet_minh.app import create_app


def test_sync_preview_returns_report_and_head_mid_tail_cues(tmp_path: Path):
    ff = shutil.which("ffmpeg")
    assert ff, "ffmpeg required"

    ref_srt = tmp_path / "ref.srt"
    lines = []
    for i in range(1, 16):
        s = i * 2
        lines.append(f"{i}\n00:00:{s:02d},000 --> 00:00:{s+1:02d},000\nRef line {i}\n")
    ref_srt.write_text("\n".join(lines), encoding="utf-8")

    src_mkv = tmp_path / "preview.mkv"
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=34:size=160x120:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=34",
            "-i", str(ref_srt),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-c:s", "srt",
            str(src_mkv),
        ],
        check=True,
    )

    vi_srt = tmp_path / "vi_shifted.srt"
    vi_lines = []
    for i in range(1, 16):
        s = i * 2 - 1  # shifted -1.0s earlier
        vi_lines.append(f"{i}\n00:00:{s:02d},000 --> 00:00:{s+1:02d},000\nCâu {i}\n")
    vi_srt.write_text("\n".join(vi_lines), encoding="utf-8")

    app = create_app(root_dir=tmp_path)
    client = TestClient(app)

    resp = client.post(
        "/api/subtitles/sync-preview",
        json={
            "video_url": str(src_mkv),
            "subtitle_srt_text": vi_srt.read_text(encoding="utf-8"),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["report"]["success"] is True
    assert abs(body["report"]["offset_seconds"] - 1.0) < 0.3
    assert body["total_cues"] == 15
    assert len(body["head"]) == 5
    assert len(body["middle"]) == 5
    assert len(body["tail"]) == 5
    assert body["head"][0]["text"] == "Câu 1"
    assert body["tail"][-1]["text"] == "Câu 15"
