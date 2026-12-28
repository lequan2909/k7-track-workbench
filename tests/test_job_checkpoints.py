"""Kiểm thử cơ chế Checkpoint, Resume và tự động/chủ động xóa rác."""

from __future__ import annotations

import os
import time
from pathlib import Path

from thuyet_minh.job_checkpoints import (
    cleanup_stale_checkpoints,
    delete_checkpoint,
    inspect_checkpoint,
    load_script_checkpoint,
    migrate_checkpoint,
    prune_work_dir_for_checkpoint,
    save_script_checkpoint,
)
from thuyet_minh.models import SubtitleCue


def test_save_and_load_script_checkpoint(tmp_path: Path) -> None:
    work_dir = tmp_path / "job_abc"
    work_dir.mkdir()
    cues = [
        SubtitleCue(
            index=1,
            start_ms=1000,
            end_ms=3000,
            text="Xin chào",
            character="Vương Lâm",
            gender="male",
            voice_preset_id="Binh",
            emotion="normal",
        )
    ]
    save_script_checkpoint(work_dir, cues, {"worker_version": "v8_vieneu", "narration_mode": "cast"})
    loaded = load_script_checkpoint(work_dir)
    assert loaded is not None
    loaded_cues, meta = loaded
    assert len(loaded_cues) == 1
    assert loaded_cues[0].character == "Vương Lâm"
    assert loaded_cues[0].voice_preset_id == "Binh"
    assert meta["worker_version"] == "v8_vieneu"


def test_prune_removes_junk_and_empty_dirs(tmp_path: Path) -> None:
    # Thư mục chỉ có file rác -> xóa luôn cả thư mục
    junk_dir = tmp_path / "job_junk"
    junk_dir.mkdir()
    (junk_dir / "pyannote_center_16k.wav").write_bytes(b"0" * 100)
    (junk_dir / "ref_sdh.srt").write_text("dummy", encoding="utf-8")
    info_junk = prune_work_dir_for_checkpoint(junk_dir)
    assert info_junk["has_checkpoint"] is False
    assert not junk_dir.exists()

    # Thư mục có checkpoint_cues.json + file rác -> chỉ giữ checkpoint_cues.json
    keep_dir = tmp_path / "job_keep"
    keep_dir.mkdir()
    (keep_dir / "checkpoint_cues.json").write_text('{"cues":[]}', encoding="utf-8")
    (keep_dir / "source_video.bin").write_bytes(b"x" * 2048)
    (keep_dir / "pyannote_center_16k.wav").write_bytes(b"y" * 500)
    info_keep = prune_work_dir_for_checkpoint(keep_dir)
    assert info_keep["has_checkpoint"] is True
    assert "Phụ đề & Phân vai" in info_keep["stages"]
    assert "Video gốc" in info_keep["stages"]
    assert not (keep_dir / "pyannote_center_16k.wav").exists()
    assert (keep_dir / "source_video.bin").is_file()


def test_migrate_and_delete_and_stale_cleanup(tmp_path: Path) -> None:
    old_dir = tmp_path / "job_old"
    old_dir.mkdir()
    (old_dir / "source_video.bin").write_bytes(b"v" * 4096)
    (old_dir / "dub_voice_all.flac").write_bytes(b"a" * 20_000)

    new_dir = tmp_path / "job_new"
    moved = migrate_checkpoint(old_dir, new_dir)
    assert "source_video.bin" in moved
    assert "dub_voice_all.flac" in moved
    assert not old_dir.exists()

    info = inspect_checkpoint(tmp_path, "new")
    assert info["has_checkpoint"] is True
    assert "Âm thanh TTS" in info["stages"]

    freed = delete_checkpoint(tmp_path, "new")
    assert freed >= 24_096
    assert not new_dir.exists()

    # Kiểm tra dọn checkpoint cũ hơn 24h, bỏ qua job đang chạy
    stale_dir = tmp_path / "job_stale"
    stale_dir.mkdir()
    (stale_dir / "source_video.bin").write_bytes(b"z" * 1024)
    old_ts = time.time() - 25 * 3600
    os.utime(stale_dir, (old_ts, old_ts))

    active_dir = tmp_path / "job_active"
    active_dir.mkdir()
    (active_dir / "source_video.bin").write_bytes(b"z" * 1024)
    os.utime(active_dir, (old_ts, old_ts))

    removed, freed_stale = cleanup_stale_checkpoints(tmp_path, active_job_ids={"active"}, max_age_hours=24.0)
    assert removed == 1
    assert freed_stale == 1024
    assert not stale_dir.exists()
    assert active_dir.exists()
