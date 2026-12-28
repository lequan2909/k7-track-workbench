"""TDD test at POST /api/library/{item_id}/remux seam using real FFmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from thuyet_minh.app import create_app
from thuyet_minh.media_ffmpeg import probe_media
from thuyet_minh.models import LibraryItem


def test_remux_endpoint_combines_saved_dub_audio_with_new_video_without_colab(
    tmp_path: Path, monkeypatch
):
    ff = shutil.which("ffmpeg")
    assert ff, "ffmpeg required"

    app = create_app(root_dir=tmp_path)
    store = app.state.store

    # If Colab is invoked during local remux, fail immediately.
    def fail_if_colab_called(*args, **kwargs):
        raise AssertionError("Colab must not be called during local remux")

    monkeypatch.setattr("thuyet_minh.colab_runner.ColabDubRunner.start_gpu_session", fail_if_colab_called)

    # Create a real saved dub_vi.m4a and an old placeholder MKV in Kho phim.
    audio_dir = Path(store.config.library_dir) / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    saved_dub = audio_dir / "inception_dub.m4a"
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=520:duration=2",
            "-c:a", "aac", "-ar", "48000", "-ac", "2",
            str(saved_dub),
        ],
        check=True,
    )

    old_mkv = Path(store.config.library_dir) / "old.mkv"
    old_mkv.write_bytes(b"placeholder")
    store.add_library_item(
        LibraryItem(
            id="orig01",
            stremio_type="movie",
            stremio_id="tt1375666",
            imdb_id="tt1375666",
            title="Inception",
            filename="old.mkv",
            file_path=str(old_mkv),
            size_bytes=old_mkv.stat().st_size,
            duration_sec=2.0,
            pipeline_used="local_mux",
            dub_audio_path=str(saved_dub),
        )
    )

    # Create a new local source video (e.g. upgraded 4K release) to remux locally.
    new_source = tmp_path / "inception_4k.mkv"
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2",
            "-metadata:s:a:0", "language=eng",
            str(new_source),
        ],
        check=True,
    )

    client = TestClient(app)
    resp = client.post(
        "/api/library/orig01/remux",
        json={"video_url": str(new_source), "title": "Inception 4K"},
    )
    assert resp.status_code == 200
    new_item = resp.json()["item"]
    assert new_item["title"] == "Inception 4K"
    assert new_item["pipeline_used"] == "local_mux"
    assert Path(new_item["file_path"]).is_file()

    _, tracks = probe_media(new_item["file_path"])
    assert len(tracks) == 2
    assert tracks[0].language == "vie"
    assert tracks[1].language == "eng"
