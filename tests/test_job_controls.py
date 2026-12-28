"""Hủy job, nạp lại lịch sử job sau khi khởi động lại, xóa job đã xong."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import ClassVar

import pytest

from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager
from thuyet_minh.models import JobCreateRequest


class _FakeRunner:
    stopped: ClassVar[list[str]] = []

    def __init__(self, cfg, work_dir, session):
        self.session = session

    def stop_session(self):
        _FakeRunner.stopped.append(self.session)


def _req(sid: str) -> JobCreateRequest:
    return JobCreateRequest(stremio_type="movie", stremio_id=sid, title=sid, video_url="http://x/v.mkv")


def _manager(root: Path) -> JobManager:
    return JobManager(LocalStore(root_dir=root), colab_runner_factory=_FakeRunner)


def test_cancel_running_and_queued_jobs(tmp_path: Path):
    jm = _manager(tmp_path)
    started = asyncio.Event()

    async def fake_execute(job, req):
        started.set()
        await asyncio.Event().wait()

    jm.execute_job = fake_execute

    async def scenario():
        a = jm.start_job(_req("tt1"))
        b = jm.start_job(_req("tt2"), source="nuvio")
        await started.wait()
        jm.cancel_job(b.id)  # đang chờ lượt
        jm.cancel_job(a.id)  # đang chạy
        for _ in range(20):
            await asyncio.sleep(0.01)
        assert a.status == b.status == "failed"
        assert a.error == "Đã hủy theo yêu cầu."
        assert b.source == "nuvio"
        assert not jm._tasks
        assert jm.find_active_job("tt1") is None

    asyncio.run(scenario())
    for _ in range(50):
        if len(_FakeRunner.stopped) >= 2:
            break
        asyncio.run(asyncio.sleep(0.01))
    assert {f"tm-{a}" for a in jm.jobs} <= set(_FakeRunner.stopped)


def test_reload_marks_interrupted_job_failed_and_clear_removes_finished(tmp_path: Path):
    jm = _manager(tmp_path)
    done = jm.create_job_record(_req("tt1"))
    done.status = "completed"
    jm._save_job_logs_to_disk(done)
    interrupted = jm.create_job_record(_req("tt2"))  # đã lưu lúc tạo, daemon "tắt" trước khi xong

    jm2 = _manager(tmp_path)
    assert jm2.jobs[done.id].status == "completed"
    assert jm2.jobs[interrupted.id].status == "failed"
    assert "khởi động lại" in jm2.jobs[interrupted.id].error

    assert jm2.clear_finished_jobs() == 2
    assert not jm2.jobs
    assert not _manager(tmp_path).jobs
    assert (tmp_path / "data" / "logs" / f"{done.id}.log").is_file()


@pytest.mark.asyncio
async def test_failed_job_error_hides_source_link(tmp_path):
    """Lỗi chứa link debrid (dài, có token) chỉ hiện '<link nguồn phim>' trên web."""
    import subprocess

    from thuyet_minh.config import LocalStore
    from thuyet_minh.jobs import JobManager
    from thuyet_minh.models import JobCreateRequest

    link = "https://aiostreams.example/api/v1/debrid/playback/eyJTOKEN/abc/Film.S01E02.mkv"

    def slow_prober(source: str):
        raise subprocess.TimeoutExpired(["/usr/bin/ffprobe", "-v", "quiet", link], 25)

    manager = JobManager(LocalStore(root_dir=tmp_path), sub_prober=slow_prober, media_prober=slow_prober)
    req = JobCreateRequest(stremio_type="series", stremio_id="tt1:1:2", title="Film", video_url=link)
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "failed"
    assert "<link nguồn phim>" in job.error and "eyJTOKEN" not in job.error
    assert not any("eyJTOKEN" in line for line in job.logs)
