"""Loạt tập series: chạy tuần tự trong 1 lượt _run_slot, dùng chung 1 phiên Colab `tm-b<batch_id>`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from thuyet_minh import colab_runner, custom_voices
from thuyet_minh.colab_runner import ColabDubRunner
from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager
from thuyet_minh.models import (
    AudioTrackInfo,
    JobCreateRequest,
    LibraryItem,
    StreamCandidate,
    SubtitleCandidate,
)

SRT = "1\n00:00:01,000 --> 00:00:03,000\nXin chào!\n"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_voices, "_voices_dir", tmp_path / "voices")
    monkeypatch.setattr(custom_voices, "_cache", None)

    def fake_mix_local(video_source, dub_wav, output_audio, **kwargs):
        Path(output_audio).write_bytes(Path(dub_wav).read_bytes())
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", fake_mix_local)


@pytest.fixture
def colab_cmds(tmp_path, monkeypatch) -> list[list[str]]:
    """ColabDubRunner thật, chặn mọi lệnh `colab` (không gọi Colab/mạng thật)."""
    cmds: list[list[str]] = []
    monkeypatch.setattr(colab_runner, "find_colab_bin", lambda: "/usr/bin/colab")
    monkeypatch.setattr(colab_runner, "PROJECT_ROOT", tmp_path / "no_banks")
    monkeypatch.setattr(colab_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(ColabDubRunner, "_open_sessions", set())

    class Done:
        returncode = 0
        stdout = stderr = ""

    def fake_run(cmd, **kwargs):
        if cmd[0] != "/usr/bin/colab":  # subprocess.run là module dùng chung: ffprobe... của pipeline cũng đi qua đây
            return Done()
        cmds.append(cmd)
        if cmd[3] == "download":
            Path(cmd[-1]).write_bytes(b"FLAC-VOICE")
        return Done()

    class FakePopen:
        returncode = 1

        def __init__(self, cmd, **kwargs):
            self.stdout = iter([])
            if cmd[0] != "/usr/bin/colab":  # ffprobe của pipeline: giả như đọc lỗi, không chạy thật
                return
            cmds.append(cmd)
            evt = {"event": "done_audio_only", "audio_remote_path": "/content/job/dubbed_chunk.flac"}
            self.stdout = iter([f"[THUYETMINH] {json.dumps(evt)}\n"])

        def wait(self, **kwargs):
            return 0

        def poll(self):
            return 0

        def communicate(self, *args, **kwargs):
            return "", ""

    monkeypatch.setattr(colab_runner.subprocess, "run", fake_run)
    monkeypatch.setattr(colab_runner.subprocess, "Popen", FakePopen)
    return cmds


def _sub_cmds(cmds: list[list[str]], name: str) -> list[list[str]]:
    return [c for c in cmds if c[3] == name]


def _manager(tmp_path: Path, monkeypatch, streams: dict[str, list[StreamCandidate]], fetched: list[str]) -> JobManager:
    store = LocalStore(root_dir=tmp_path)
    store.config.submaker_url = "http://submaker.test"

    async def fake_meta(url, media_type, item_id):
        return {"name": "Doctor Who", "resolved_imdb_id": item_id}

    async def fake_streams(url, media_type, item_id):
        fetched.append(item_id)
        return streams.get(item_id, [])

    monkeypatch.setattr("thuyet_minh.jobs.fetch_meta", fake_meta)
    monkeypatch.setattr("thuyet_minh.jobs.fetch_streams", fake_streams)

    async def fake_subs(*args, **kwargs):
        return [SubtitleCandidate(id="1", lang="vie", url="https://sub.test/a.srt", label="[vie] WEB")]

    async def fake_sub_text(url):
        return SRT

    def fake_download(url, dest, expected_bytes=0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO")
        return dest

    def fake_probe(source):
        return 60.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="eac3", channels=6, language="eng", recommended=True)]

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"MKV")
        return output_mkv

    return JobManager(
        store,
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
        sub_fetcher=fake_subs,
        sub_text_downloader=fake_sub_text,
        sub_prober=lambda source: [],
    )


def _template(**kw) -> JobCreateRequest:
    return JobCreateRequest(
        stremio_type="series",
        stremio_id="",
        title="Doctor Who",
        video_url="",
        run_ffsubsync=False,
        narration_mode="single",
        **kw,
    )


def _stream(ep: str) -> list[StreamCandidate]:
    return [StreamCandidate(title=ep, name="TorBox 1080p", url=f"https://torbox.test/{ep}.mkv?token=SECRET",
                            filename=f"{ep}.1080p.mkv", size_bytes=2 * 1024**3)]


async def _wait_batch(jm: JobManager) -> None:
    for _ in range(500):
        if not jm._batch_tasks:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("loạt tập không chạy xong")


@pytest.mark.asyncio
async def test_batch_runs_sequentially_with_one_shared_colab_session(tmp_path, monkeypatch, colab_cmds):
    eps = ["tt0436992:7:1", "tt0436992:7:2", "tt0436992:7:3"]
    fetched: list[str] = []
    jm = _manager(tmp_path, monkeypatch, {e: _stream(e) for e in eps}, fetched)
    modes: list[str] = []
    real_execute = jm.execute_job

    async def spy_execute(job, req):
        modes.append(req.narration_mode)
        await real_execute(job, req)

    jm.execute_job = spy_execute  # type: ignore[method-assign]

    batch_id, jobs = jm.start_series_batch(_template(), eps)  # template chọn "single"
    assert [j.status for j in jobs] == ["queued"] * 3
    assert {j.batch_id for j in jobs} == {batch_id}
    assert [j.title for j in jobs] == ["Doctor Who S7E1", "Doctor Who S7E2", "Doctor Who S7E3"]
    await _wait_batch(jm)

    assert [j.status for j in jobs] == ["completed"] * 3, [j.logs[-3:] for j in jobs]
    assert fetched == eps
    assert modes == [jm.store.config.addon_narration_mode] * 3  # chế độ đọc theo Cài đặt Addon (tab 6), không theo template
    session = f"tm-b{batch_id}"
    assert len(_sub_cmds(colab_cmds, "new")) == 1
    assert len(_sub_cmds(colab_cmds, "exec")) == 3
    stops = _sub_cmds(colab_cmds, "stop")
    assert stops == [["/usr/bin/colab", "--auth", jm.store.config.colab_auth, "stop", "-s", session]]
    assert colab_cmds[-1] == stops[0]  # tắt VM sau tập cuối
    assert all(session in c for c in colab_cmds), [c for c in colab_cmds if session not in c]
    assert any("Dùng lại phiên Colab" in line for line in jobs[2].logs)
    assert not any("SECRET" in line for j in jobs for line in j.logs), [line for j in jobs for line in j.logs if "SECRET" in line]
    assert len(jm.store.find_library_by_stremio_id("tt0436992:7:2")) == 1


@pytest.mark.asyncio
async def test_batch_skips_library_and_continues_after_episode_without_source(tmp_path, monkeypatch, colab_cmds):
    eps = ["tt0436992:1:1", "tt0436992:1:2", "tt0436992:1:3"]
    fetched: list[str] = []
    jm = _manager(tmp_path, monkeypatch, {eps[2]: _stream(eps[2])}, fetched)
    (tmp_path / "a.mkv").write_bytes(b"MKV")
    jm.store.add_library_item(LibraryItem(
        id="lib1", stremio_type="series", stremio_id=eps[0], title="Doctor Who", filename="a.mkv",
        file_path=str(tmp_path / "a.mkv"), size_bytes=1, pipeline_used="local_mux",
    ))

    _, jobs = jm.start_series_batch(_template(), eps)
    await _wait_batch(jm)

    assert [j.status for j in jobs] == ["completed", "failed", "completed"], [j.logs for j in jobs]
    assert "đã có trong Kho phim" in jobs[0].logs[-1]
    assert "nguồn video TorBox" in jobs[1].error
    assert fetched == eps[1:]
    assert len(_sub_cmds(colab_cmds, "new")) == 1
    assert len(_sub_cmds(colab_cmds, "stop")) == 1


def test_runner_reopens_dead_shared_session_once(tmp_path, monkeypatch, colab_cmds):
    kw = {"mode": "audio_only", "cues": [], "voice": None, "voice_instruct": "", "video_url": "", "expected_video_bytes": 0,
          "base_audio_index": -1, "base_channels": 2, "base_lang": "eng", "log_cb": lambda _m: None, "keep_session": True}
    ColabDubRunner(colab_runner.AppConfig(), tmp_path, "tm-bx").run_job(output_target=tmp_path / "1.flac", **kw)

    def dead_ls(cmd, **kwargs):  # VM free bị thu hồi: `colab ls` lỗi
        colab_cmds.append(cmd)
        if cmd[3] == "download":
            Path(cmd[-1]).write_bytes(b"x")
        return type("P", (), {"returncode": 1 if cmd[3] == "ls" else 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(colab_runner.subprocess, "run", dead_ls)
    ColabDubRunner(colab_runner.AppConfig(), tmp_path, "tm-bx").run_job(output_target=tmp_path / "2.flac", **kw)
    names = [c[3] for c in colab_cmds if c[3] in ("new", "ls", "stop")]
    assert names == ["new", "ls", "stop", "new"]


def _fake_exec_manager(tmp_path: Path, monkeypatch, hang: set[str]):
    """execute_job giả: tập trong `hang` treo tới khi bị hủy, tập khác xong ngay."""
    stopped: list[str] = []

    class FakeRunner:
        def __init__(self, cfg, work_dir, session):
            self.session = session

        def stop_session(self):
            stopped.append(self.session)

    jm = JobManager(LocalStore(root_dir=tmp_path), colab_runner_factory=FakeRunner)

    async def fake_meta(url, media_type, item_id):
        return {"name": "Doctor Who"}

    async def fake_streams(url, media_type, item_id):
        return _stream(item_id)

    monkeypatch.setattr("thuyet_minh.jobs.fetch_meta", fake_meta)
    monkeypatch.setattr("thuyet_minh.jobs.fetch_streams", fake_streams)
    started = asyncio.Event()

    async def fake_execute(job, req):
        assert req.video_url.startswith("https://torbox.test/") and req.stremio_id == job.stremio_id
        started.set()
        if job.stremio_id in hang:
            await asyncio.Event().wait()
        job.status = "completed"

    jm.execute_job = fake_execute
    return jm, stopped, started


@pytest.mark.asyncio
async def test_cancel_batch_fails_remaining_and_stops_session(tmp_path, monkeypatch):
    eps = ["tt0436992:2:1", "tt0436992:2:2", "tt0436992:2:3"]
    jm, stopped, started = _fake_exec_manager(tmp_path, monkeypatch, set(eps))
    batch_id, jobs = jm.start_series_batch(_template(), eps)
    await started.wait()

    assert jm.cancel_batch(batch_id) == 3
    await _wait_batch(jm)
    assert all(j.status == "failed" and "Đã hủy" in j.error for j in jobs)
    assert f"tm-b{batch_id}" in stopped
    assert not jm._tasks
    assert jm.cancel_batch("khongco") is None


@pytest.mark.asyncio
async def test_cancel_one_episode_keeps_batch_running(tmp_path, monkeypatch):
    eps = ["tt0436992:3:1", "tt0436992:3:2", "tt0436992:3:3"]
    jm, stopped, started = _fake_exec_manager(tmp_path, monkeypatch, {eps[0]})
    _, jobs = jm.start_series_batch(_template(), eps)
    jm.cancel_job(jobs[2].id)  # tập còn chờ: không tắt VM của tập đang chạy
    await started.wait()
    assert stopped == []
    jm.cancel_job(jobs[0].id)
    await _wait_batch(jm)
    assert [j.status for j in jobs] == ["failed", "completed", "failed"]


def test_api_series_batch_validation(tmp_path, monkeypatch):
    from thuyet_minh.app import create_app

    client = TestClient(create_app(root_dir=tmp_path))
    tpl = {"stremio_type": "series", "title": "Doctor Who", "video_url": None, "subtitle_candidates": None}
    bad = [
        {"template": tpl, "episode_ids": []},
        {"template": tpl, "episode_ids": ["tt1:1:1", "tt1:1:1"]},
        {"template": tpl, "episode_ids": ["tt1:1:1", "tt2:1:2"]},
        {"template": tpl, "episode_ids": ["tt1:1"]},
        {"template": tpl, "episode_ids": [f"tt1:1:{i}" for i in range(51)]},
        {"template": {**tpl, "stremio_type": "movie"}, "episode_ids": ["tt1:1:1"]},
    ]
    for body in bad:
        r = client.post("/api/series-batch", json=body)
        assert r.status_code == 400, (body, r.text)
        assert r.json()["detail"]
    assert client.post("/api/series-batch/khongco/cancel").status_code == 404


@pytest.mark.asyncio
async def test_drain_survives_double_cancel():
    """Hủy 2 lần (bấm Hủy loạt rồi Hủy job): vẫn chờ luồng run_job thoát hẳn rồi mới ném CancelledError."""
    import threading

    from thuyet_minh.jobs import _drain

    release = threading.Event()
    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(None, release.wait)
    waiter = asyncio.create_task(_drain(fut))
    await asyncio.sleep(0.05)
    waiter.cancel()
    await asyncio.sleep(0.05)
    waiter.cancel()
    await asyncio.sleep(0.05)
    assert not waiter.done()  # chưa được nhả khi luồng còn chạy
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert fut.done()


def test_episode_id_accepts_prefixed_series_ids():
    from thuyet_minh.jobs import _EPISODE_ID_RE

    assert _EPISODE_ID_RE.fullmatch("tmdb:1396:1:2").group(1) == "tmdb:1396"
    assert _EPISODE_ID_RE.fullmatch("tt2861424:7:1").group(1) == "tt2861424"
    assert _EPISODE_ID_RE.fullmatch("kitsu:123:5") is None  # anime kitsu không có mùa
