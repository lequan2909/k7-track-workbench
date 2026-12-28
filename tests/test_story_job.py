"""Job truyện nói: runner Colab giả ghi tar clip, cache theo hash, chia lô, xuất bản Kho phim, catalog addon."""

from __future__ import annotations

import asyncio
import io
import json
import math
import struct
import tarfile
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from thuyet_minh import jobs as jobs_mod
from thuyet_minh.app import create_app
from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager, extract_story_clips
from thuyet_minh.models import LibraryItem, Story, StorySettings
from thuyet_minh.story import quick_script

TEXT = (
    "Ngày xưa có một cậu bé sống bên bờ sông.\n\n"
    "Mỗi sáng cậu ra bến đợi chuyến đò đầu tiên. Bà lão chèo đò luôn mỉm cười với cậu.\n\n"
    "Một hôm trời nổi gió lớn và con đò không đến. Cậu bé chờ mãi đến tận chiều tối."
)


def _wav_bytes(ms: int = 300, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        n = int(sr * ms / 1000)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 10))) for i in range(n)))
    return buf.getvalue()


def _add(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


class FakeRunner:
    calls: list[dict] = []  # noqa: RUF012
    fail_idx: set[int] = set()  # noqa: RUF012
    on_run = None

    def __init__(self, cfg, work_dir, session):
        self.session = session

    def stop_session(self):
        pass

    def run_job(self, **kw):
        FakeRunner.calls.append(kw)
        if FakeRunner.on_run:
            FakeRunner.on_run()
        manifest = {}
        with tarfile.open(kw["output_target"], "w") as tf:
            for idx, _cue in enumerate(kw["cues"]):
                if idx in FakeRunner.fail_idx:
                    continue
                name = f"clip_{idx:05d}.wav"
                _add(tf, name, _wav_bytes())
                manifest[str(idx)] = {"file": name, "ms": 300}
            _add(tf, "manifest.json", json.dumps(manifest).encode())
        return {"pipeline_used": "local_mux", "output": kw["output_target"], "is_mixed": False}


@pytest.fixture(autouse=True)
def _reset():
    FakeRunner.calls = []
    FakeRunner.fail_idx = set()
    FakeRunner.on_run = None


def _setup(tmp_path: Path, publish: bool = True) -> tuple[JobManager, Story]:
    jm = JobManager(LocalStore(root_dir=tmp_path), colab_runner_factory=FakeRunner)
    settings = StorySettings(publish_to_library=publish, export_formats=["mp3", "m4b"])
    chars, lines, chapters = quick_script("Cậu bé bến sông", TEXT, settings)
    story = Story(id=jm.story_store.new_id(), title="Cậu bé bến sông", characters=chars, lines=lines,
                  chapters=chapters, settings=settings)
    return jm, jm.story_store.save(story)


def _render(jm: JobManager, story_id: str, force: bool = False):
    async def go():
        job = jm.start_story_job(story_id, force=force)
        await jm._tasks[job.id]
        return job

    return asyncio.run(go())


def test_story_job_publishes_and_caches_clips(tmp_path: Path):
    jm, story = _setup(tmp_path)
    n = len(story.lines)

    def user_edits_meanwhile():  # người dùng sửa truyện khi job đang chạy
        s = jm.story_store.get(story.id)
        s.summary = "người dùng vừa sửa"
        jm.story_store.save(s)

    FakeRunner.on_run = user_edits_meanwhile
    job = _render(jm, story.id)
    assert job.status == "completed", job.logs
    assert job.kind == "story" and job.stremio_id == f"story:{story.id}"
    assert len(FakeRunner.calls) == 1
    call = FakeRunner.calls[0]
    assert len(call["cues"]) == n and call["mode"] == "audio_only"
    assert call["extra_cfg"]["timing"] == "clips" and call["extra_cfg"]["llm_api_key"] == ""
    assert any(f"Cần đọc {n}/{n} câu" in log for log in job.logs)

    saved = jm.story_store.get(story.id)
    assert saved.summary == "người dùng vừa sửa"  # không bị ghi đè
    assert set(saved.outputs) == {"mp3", "m4b", "srt"} and saved.duration_sec > 0
    assert saved.last_job_id == job.id and saved.library_item_id == f"story-{story.id}"
    out = jm.story_store.dir(story.id) / "out"
    assert all((out / name).is_file() for name in saved.outputs.values())
    assert len(list((jm.story_store.dir(story.id) / "clips").glob("*.wav"))) == n

    item = jm.store.get_library_item(f"story-{story.id}")
    assert item.kind == "story" and item.poster == f"/stories/{story.id}/cover"
    assert Path(item.file_path).is_file() and item.file_path.endswith(f"_story_{story.id}.mkv")

    # Lần 2: đủ clip trong cache, không gọi Colab
    job2 = _render(jm, story.id)
    assert job2.status == "completed", job2.logs
    assert len(FakeRunner.calls) == 1
    assert any(f"Cần đọc 0/{n} câu (đã có sẵn {n} câu)" in log for log in job2.logs)

    # Sửa 1 câu: chỉ đọc lại câu đó
    s = jm.story_store.get(story.id)
    s.lines[0].text = "Ngày xửa ngày xưa có một cậu bé."
    jm.story_store.save(s)
    _render(jm, story.id)
    assert len(FakeRunner.calls) == 2 and len(FakeRunner.calls[1]["cues"]) == 1

    # force: đọc lại tất cả
    _render(jm, story.id, force=True)
    assert len(FakeRunner.calls[-1]["cues"]) == n


def test_story_job_batches_and_tolerates_missing_clip(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(jobs_mod, "_STORY_BATCH", 2)
    jm, story = _setup(tmp_path, publish=False)
    FakeRunner.fail_idx = {1}
    job = _render(jm, story.id)
    assert job.status == "completed", job.logs
    n = len(story.lines)
    assert len(FakeRunner.calls) == math.ceil(n / 2)
    assert [c["chunk_index"] for c in FakeRunner.calls] == list(range(1, len(FakeRunner.calls) + 1))
    assert any("Cảnh báo" in log for log in job.logs)
    assert jm.store.get_library_item(f"story-{story.id}") is None
    assert job.library_item_id == ""


def test_story_job_rejects_second_active_job(tmp_path: Path):
    jm, story = _setup(tmp_path)

    async def go():
        job = jm.start_story_job(story.id)
        with pytest.raises(RuntimeError):
            jm.start_story_job(story.id)
        jm.cancel_job(job.id)
        await asyncio.sleep(0)

    jm.execute_story_job = lambda job, sid: asyncio.Event().wait()
    asyncio.run(go())
    with pytest.raises(KeyError):
        jm.start_story_job("0123456789")


def test_extract_story_clips_blocks_traversal(tmp_path: Path):
    tar_path = tmp_path / "x.tar"
    with tarfile.open(tar_path, "w") as tf:
        _add(tf, "../evil.wav", _wav_bytes())
        _add(tf, "clip_00000.wav", _wav_bytes())
        _add(tf, "sub/clip_00001.wav", _wav_bytes())
        _add(tf, "clip_00002.wav", b"not a wav")
        _add(tf, "manifest.json", json.dumps({
            "0": {"file": "clip_00000.wav"}, "1": {"file": "sub/clip_00001.wav"},
            "2": {"file": "clip_00002.wav"}, "9": {"file": "clip_00000.wav"},
        }).encode())
    clips = tmp_path / "clips"
    assert extract_story_clips(tar_path, ["aaa", "bbb", "ccc"], clips) == 1
    assert sorted(p.name for p in clips.iterdir()) == ["aaa.wav"]
    assert not (tmp_path / "evil.wav").exists()


def test_addon_catalogs_separate_stories(tmp_path: Path):
    jm, story = _setup(tmp_path)
    assert _render(jm, story.id).status == "completed"
    dub_file = Path(jm.store.config.library_dir) / "dub.mkv"
    dub_file.write_bytes(b"x")
    jm.store.add_library_item(LibraryItem(
        id="dub1", stremio_type="movie", stremio_id="tt1", title="Phim", poster="http://img/p.jpg",
        filename="dub.mkv", file_path=str(dub_file), size_bytes=1, pipeline_used="local_mux",
    ))
    client = TestClient(create_app(root_dir=tmp_path))
    ids = [c["id"] for c in client.get("/manifest.json").json()["catalogs"]]
    assert "thuyetminh_stories" in ids
    st = client.get("/catalog/movie/thuyetminh_stories.json").json()["metas"]
    assert len(st) == 1 and st[0]["name"] == "[Truyện Nói] Cậu bé bến sông"
    assert st[0]["poster"].startswith("http") and st[0]["poster"].endswith(f"/stories/{story.id}/cover")
    movies = client.get("/catalog/movie/thuyetminh_movies.json").json()["metas"]
    assert [m["id"] for m in movies] == ["thuyetminh:tt1"]
    meta = client.get(f"/meta/movie/thuyetminh:story:{story.id}.json").json()["meta"]
    assert meta["name"].startswith("[Truyện Nói]")
    assert client.get(f"/stories/{story.id}/cover").status_code == 200  # ảnh bìa tự tạo
    streams = client.get(f"/stream/movie/story:{story.id}.json").json()["streams"]
    assert streams and streams[0]["url"].endswith(f"/media/story-{story.id}")


# ---------------- Sửa lỗi theo review


def test_story_job_skips_unspeakable_lines(tmp_path: Path):
    from thuyet_minh.models import StoryLine

    jm, story = _setup(tmp_path, publish=False)
    n = len(story.lines)
    story.lines += [StoryLine(id=n + 1, text="[Nhạc nổi lên]"), StoryLine(id=n + 2, text="...")]
    jm.story_store.save(story)
    assert _render(jm, story.id).status == "completed"
    assert len(FakeRunner.calls[0]["cues"]) == n
    assert _render(jm, story.id).status == "completed"
    assert len(FakeRunner.calls) == 1  # không mở Colab lại cho câu không đọc được


def test_story_job_rereads_all_child_lines_together(tmp_path: Path):
    from thuyet_minh.models import StoryCharacter, StoryLine

    jm = JobManager(LocalStore(root_dir=tmp_path), colab_runner_factory=FakeRunner)
    lines = [StoryLine(id=1, text="Ngày xưa có một cậu bé.")]
    lines += [StoryLine(id=i, speaker="Tí", text=f"Con chào bà lần thứ {i}.") for i in range(2, 5)]
    story = jm.story_store.save(Story(
        id=jm.story_store.new_id(), title="Tí", lines=lines, chapters=["Tí"],
        characters=[StoryCharacter(name="Tí", age_group="child")],
        settings=StorySettings(publish_to_library=False, tts_engine="omnivoice_v9")  # Voice Design trẻ em chỉ có ở v9,
    ))
    assert _render(jm, story.id).status == "completed"
    s = jm.story_store.get(story.id)
    s.lines[1].text = "Con chào bà ạ."
    jm.story_store.save(s)
    assert _render(jm, story.id).status == "completed"
    cues = FakeRunner.calls[-1]["cues"]
    assert len(cues) == 3 and {c.voice_preset_id for c in cues} == {"tre_em_trai"}


def test_story_job_ascii_names_and_reserved_master(tmp_path: Path):
    jm, story = _setup(tmp_path, publish=False)
    story.settings.export_formats = ["mp3", "flac"]
    jm.story_store.save(story)
    assert _render(jm, story.id).status == "completed"
    saved = jm.story_store.get(story.id)
    assert saved.outputs["mp3"] == "Cau_be_ben_song.mp3"
    saved.title = "master"
    jm.story_store.save(saved)
    job = _render(jm, story.id)
    assert job.status == "completed", job.logs
    assert jm.story_store.get(story.id).outputs["flac"] == "master.flac"
    assert jobs_mod.ascii_filename("!!!") == "truyen"


def test_story_cancel_keeps_slot_until_runner_returns(tmp_path: Path):
    import threading

    jm, story = _setup(tmp_path, publish=False)
    started, release = threading.Event(), threading.Event()

    def block():
        started.set()
        release.wait(5)

    FakeRunner.on_run = block

    async def go():
        job = jm.start_story_job(story.id)
        task = jm._tasks[job.id]
        while not started.is_set():
            await asyncio.sleep(0.01)
        jm.cancel_job(job.id)
        await asyncio.sleep(0.1)
        held = jm._run_slot.locked()  # luồng run_job còn chạy: chưa nhả lượt GPU
        release.set()
        await asyncio.wait([task], timeout=5)
        return held, jm._run_slot.locked()

    assert asyncio.run(go()) == (True, False)
