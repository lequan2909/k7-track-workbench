"""Quản lý checkpoint tạm thời cho cơ chế Tiếp tục (Resume) và tự động dọn rác."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from thuyet_minh.models import SubtitleCue

# Chỉ giữ đúng các file có giá trị để resume; mọi file trung gian khác bị xóa ngay khi job lỗi.
CHECKPOINT_KEEP_FILES: frozenset[str] = frozenset(
    {
        "checkpoint_cues.json",
        "aligned.srt",
        "translated_vi.srt",
        "source_video.bin",
        "source_video.bin.part",
        "source_video.bin.chunks.json",
        "dub_voice_all.flac",
    }
)

# Các file chứng tỏ thư mục thực sự có dữ liệu đáng giữ để resume.
_VALUABLE_FILES: frozenset[str] = frozenset(
    {
        "checkpoint_cues.json",
        "source_video.bin",
        "source_video.bin.part",
        "dub_voice_all.flac",
    }
)


def checkpoint_dir_for_job(tmp_dir: Path, job_id: str) -> Path:
    return Path(tmp_dir) / f"job_{job_id}"


def dir_size_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def inspect_checkpoint(tmp_dir: Path, job_id: str) -> dict[str, Any]:
    """Kiểm tra trạng thái checkpoint còn lưu trên đĩa của 1 job."""
    work_dir = checkpoint_dir_for_job(tmp_dir, job_id)
    if not work_dir.is_dir():
        return {"has_checkpoint": False, "size_bytes": 0, "stages": []}

    stages: list[str] = []
    if (work_dir / "checkpoint_cues.json").is_file():
        stages.append("Phụ đề & Phân vai")
    if (work_dir / "source_video.bin").is_file() and (work_dir / "source_video.bin").stat().st_size > 0:
        stages.append("Video gốc")
    elif (work_dir / "source_video.bin.part").is_file() and (work_dir / "source_video.bin.part").stat().st_size > 0:
        stages.append("Video đang tải dở")
    if (work_dir / "dub_voice_all.flac").is_file() and (work_dir / "dub_voice_all.flac").stat().st_size > 10_000:
        stages.append("Âm thanh TTS")

    if not stages:
        return {"has_checkpoint": False, "size_bytes": 0, "stages": []}

    return {
        "has_checkpoint": True,
        "size_bytes": dir_size_bytes(work_dir),
        "stages": stages,
    }


def prune_work_dir_for_checkpoint(work_dir: Path) -> dict[str, Any]:
    """Xóa sạch file rác trung gian trong work_dir; nếu không còn mốc giá trị nào thì xóa luôn thư mục."""
    if not work_dir.is_dir():
        return {"has_checkpoint": False, "size_bytes": 0, "stages": []}

    for child in list(work_dir.iterdir()):
        if child.is_dir():
            if child.name != "actor_clones":
                shutil.rmtree(child, ignore_errors=True)
        elif child.name not in CHECKPOINT_KEEP_FILES:
            child.unlink(missing_ok=True)

    has_valuable = any(
        (work_dir / name).is_file() and (work_dir / name).stat().st_size > 0
        for name in _VALUABLE_FILES
    )
    if not has_valuable:
        shutil.rmtree(work_dir, ignore_errors=True)
        return {"has_checkpoint": False, "size_bytes": 0, "stages": []}

    return inspect_checkpoint(work_dir.parent, work_dir.name.removeprefix("job_"))


def delete_checkpoint(tmp_dir: Path, job_id: str) -> int:
    """Xóa sạch thư mục tạm của 1 job và trả về số byte đã giải phóng."""
    work_dir = checkpoint_dir_for_job(tmp_dir, job_id)
    if not work_dir.is_dir():
        return 0
    freed = dir_size_bytes(work_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    return freed


def cleanup_stale_checkpoints(
    tmp_dir: Path,
    active_job_ids: set[str],
    max_age_hours: float = 24.0,
) -> tuple[int, int]:
    """Tự động xóa các thư mục job_* cũ hơn max_age_hours (hoặc tất cả nếu max_age_hours <= 0)."""
    base = Path(tmp_dir)
    if not base.is_dir():
        return 0, 0

    now = time.time()
    cutoff = now - max(0.0, max_age_hours) * 3600.0
    removed = 0
    freed = 0

    for child in list(base.iterdir()):
        if not child.is_dir() or not child.name.startswith("job_"):
            continue
        job_id = child.name.removeprefix("job_")
        if job_id in active_job_ids:
            continue
        try:
            mtime = child.stat().st_mtime
        except OSError:
            continue
        if max_age_hours <= 0 or mtime < cutoff:
            freed += dir_size_bytes(child)
            shutil.rmtree(child, ignore_errors=True)
            removed += 1

    return removed, freed


def save_script_checkpoint(work_dir: Path, cues: list[SubtitleCue], meta: dict[str, Any]) -> Path:
    """Lưu danh sách cues đã căn khớp + phân vai cùng metadata ra JSON."""
    payload = {
        "version": 1,
        "meta": meta,
        "cues": [c.model_dump(mode="json") for c in cues],
    }
    out = work_dir / "checkpoint_cues.json"
    tmp_out = work_dir / "checkpoint_cues.json.tmp"
    tmp_out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp_out.replace(out)
    return out


def load_script_checkpoint(work_dir: Path) -> tuple[list[SubtitleCue], dict[str, Any]] | None:
    """Nạp lại danh sách cues đã phân vai từ checkpoint_cues.json."""
    path = work_dir / "checkpoint_cues.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_cues = data.get("cues") or []
        if not raw_cues:
            return None
        cues = [SubtitleCue.model_validate(item) for item in raw_cues]
        return cues, dict(data.get("meta") or {})
    except Exception:  # noqa: BLE001
        return None


def migrate_checkpoint(src_dir: Path, dst_dir: Path) -> list[str]:
    """Di chuyển tức thì (move, không nhân đôi dung lượng) các file checkpoint từ job cũ sang job mới."""
    if not src_dir.is_dir() or src_dir.resolve() == dst_dir.resolve():
        return []
    dst_dir.mkdir(parents=True, exist_ok=True)
    moved: list[str] = []
    for name in CHECKPOINT_KEEP_FILES:
        src = src_dir / name
        if src.is_file() and src.stat().st_size > 0:
            dst = dst_dir / name
            shutil.move(str(src), str(dst))
            moved.append(name)
    shutil.rmtree(src_dir, ignore_errors=True)
    return moved
