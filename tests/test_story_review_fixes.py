"""Sửa lỗi theo review spec 13: khóa sửa khi phân vai, giọng của tôi bị xóa, chống chạy chéo job, bỏ ứng viên."""

from __future__ import annotations

import asyncio
import io
import math
import os
import struct
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from thuyet_minh import colab_runner, custom_voices, story
from thuyet_minh.app import create_app
from thuyet_minh.models import (
    AppConfig,
    CustomVoice,
    JobState,
    StoryCharacter,
    SubtitleCue,
)

TEXT = "Ngày xưa có một cậu bé sống bên bờ sông.\n\nMỗi sáng cậu ra bến đợi chuyến đò đầu tiên."


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(colab_runner, "PROJECT_ROOT", tmp_path)


def _wav_bytes(ms: int = 5000, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 10))) for i in range(int(sr * ms / 1000))))
    return buf.getvalue()


def _create(client: TestClient) -> dict:
    r = client.post("/api/stories", json={"title": "Bến sông", "mode": "quick", "text": TEXT})
    assert r.status_code == 200, r.text
    return r.json()["story"]


def test_put_drops_deleted_custom_voice_and_locks_while_scripting(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    jm = app.state.job_manager
    client = TestClient(app)
    story_ = _create(client)
    story_["characters"] = [{"name": "Nam", "gender": "male", "voice_id": "my_deadbeef"}]
    story_["settings"]["narrator_voice"] = "my_deadbeef"
    r = client.put(f"/api/stories/{story_['id']}", json=story_)
    assert r.status_code == 200, r.text
    body = r.json()["story"]
    assert body["characters"][0]["voice_id"] not in ("", "my_deadbeef")  # về tự chọn
    assert body["settings"]["narrator_voice"] == "ly"
    story_["characters"][0]["voice_id"] = "khong_co"
    assert client.put(f"/api/stories/{story_['id']}", json=story_).status_code == 400  # id lạ khác vẫn bị chặn

    jm.scripting[story_["id"]] = {"job_id": "x", "done": 0, "total": 0, "message": ""}
    assert client.put(f"/api/stories/{story_['id']}", json=body).status_code == 409


def test_rescript_refused_while_story_renders(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    jm = app.state.job_manager

    async def hang(job, story_id):
        await asyncio.Event().wait()

    jm.execute_story_job = hang
    with TestClient(app) as client:
        sid = _create(client)["id"]
        job = client.post(f"/api/stories/{sid}/render", json={}).json()["job"]
        assert client.post(f"/api/stories/{sid}/script", json={"mode": "quick"}).status_code == 409
        with pytest.raises(RuntimeError):
            jm.start_script_job(sid, "llm")
        client.post(f"/api/jobs/{job['id']}/cancel")


def test_create_llm_story_removed_when_script_job_cannot_start(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    jm = app.state.job_manager
    jm.store.config.llm_api_base_url = "http://llm.local"
    jm.store.config.llm_api_key = "k"

    def busy(*a, **k):
        raise RuntimeError("Gemini đang phân vai một truyện khác")

    jm.start_script_job = busy
    client = TestClient(app)
    r = client.post("/api/stories", json={"title": "x", "mode": "llm", "text": TEXT})
    assert r.status_code == 409
    assert client.get("/api/stories").json()["stories"] == []


def test_clip_edits_blocked_only_by_reading_jobs(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    jm = app.state.job_manager
    client = TestClient(app)
    r = client.post("/api/custom-voices/clone", data={"name": "Bố", "gender": "male"}, files={"file": ("a.wav", _wav_bytes())})
    vid = r.json()["voice"]["id"]
    jm.jobs["d"] = JobState(id="d", kind="design", title="t", stremio_type="movie", stremio_id="design:d", status="running_colab")
    assert client.post(f"/api/custom-voices/{vid}/clips/angry", files={"file": ("g.wav", _wav_bytes())}).status_code == 200
    jm.jobs["s"] = JobState(id="s", kind="story", title="t", stremio_type="movie", stremio_id="story:x", status="running_colab")
    assert client.post(f"/api/custom-voices/{vid}/clips/sad", files={"file": ("g.wav", _wav_bytes())}).status_code == 409
    patch = {"emotion": "normal", "ref_text": "chào"}
    assert client.patch(f"/api/custom-voices/{vid}", json=patch).status_code == 409
    assert client.patch(f"/api/custom-voices/{vid}", json={"name": "Ba"}).status_code == 200  # đổi tên vẫn được
    assert client.delete(f"/api/custom-voices/{vid}").status_code == 409
    jm.jobs["s"].status = "completed"
    assert client.delete(f"/api/custom-voices/{vid}").status_code == 200  # job design không chặn xóa


def test_design_keep_is_idempotent_and_discard(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    jm = app.state.job_manager
    client = TestClient(app)
    job_id = "abcdef0123"
    jm._write_design(job_id, {"job_id": job_id, "text": "Câu mẫu.", "voices": [
        {"index": 0, "name": "Tuyết", "instruct": "female, young adult, high pitch",
         "spec": {"name": "Tuyết", "gender": "female", "age": "young adult", "pitch": "high pitch"}, "candidates": [0]},
    ]})  # fmt: skip
    (jm.design_dir(job_id) / "v0_c0.wav").write_bytes(_wav_bytes(300))
    url = f"/api/voice-design/jobs/{job_id}"
    a = client.post(f"{url}/keep", json={"voice": 0, "candidate": 0, "name": "Tuyết"}).json()["voice"]
    b = client.post(f"{url}/keep", json={"voice": 0, "candidate": 0, "name": "Tuyết"}).json()["voice"]
    assert a["id"] == b["id"] and len(custom_voices.load()) == 1
    assert client.get(url).json()["voices"][0]["candidates"][0]["kept"] == a["id"]

    jm.jobs[job_id] = JobState(id=job_id, kind="design", title="t", stremio_type="movie", stremio_id="d", status="running_colab")
    assert client.delete(url).status_code == 409
    jm.jobs[job_id].status = "completed"
    assert client.delete(url).status_code == 200 and not jm.design_dir(job_id).exists()
    assert client.delete(url).status_code == 404


def test_old_design_dirs_cleaned_at_startup(tmp_path: Path):
    old = tmp_path / "data" / "voice_design" / "aaaaaaaaaa"
    old.mkdir(parents=True)
    os.utime(old, (time.time() - 8 * 86400, time.time() - 8 * 86400))
    create_app(root_dir=tmp_path)
    assert not old.exists()


def test_suggest_voices_skips_custom_and_clip_hash_follows_clip(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(custom_voices, "_voices_dir", tmp_path / "voices")
    monkeypatch.setattr(custom_voices, "_cache", None)
    vid = "my_0a1b2c3d"
    clip = custom_voices.clip_path(vid)
    clip.parent.mkdir(parents=True)
    clip.write_bytes(_wav_bytes(300))
    custom_voices.add(CustomVoice(id=vid, name="Mẹ", gender="female"))
    chars = [StoryCharacter(name=f"C{i}", gender="female") for i in range(15)]
    assert all(c.voice_id != vid for c in story.suggest_voices(chars, "ly"))

    s = story.Story(id="s1", title="t", characters=[StoryCharacter(name="A", gender="female", voice_id=vid)],
                    lines=[story.StoryLine(id=0, text="Chào.", speaker="A")])  # fmt: skip
    h1 = story.build_cues(s)[0][2]
    assert story.build_cues(s)[0][2] == h1
    os.utime(clip, ns=(time.time_ns() + 10**9, time.time_ns() + 10**9))
    assert story.build_cues(s)[0][2] != h1  # thay clip mẫu: đọc lại câu


def test_fallback_instructs_and_design_job_skips_bank(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(custom_voices, "_voices_dir", tmp_path / "voices")
    monkeypatch.setattr(custom_voices, "_cache", None)
    custom_voices.add(CustomVoice(id="my_0a1b2c3d", name="Bé", gender="female", age_group="child"))
    custom_voices.add(CustomVoice(id="my_0a1b2c3e", name="D", gender="male", kind="design", instruct="male, elderly, low pitch"))
    assert custom_voices.fallback_instructs() == {"my_0a1b2c3d": "female, child", "my_0a1b2c3e": "male, elderly, low pitch"}

    uploads: list[str] = []
    cfgs: list[dict] = []

    class Proc:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(cmd, **kw):
        if "upload" in cmd:
            uploads.append(cmd[-1])
            if cmd[-1] == "content/tm_config.json":
                import json

                cfgs.append(json.loads(Path(cmd[-2]).read_text(encoding="utf-8")))
        if "download" in cmd:
            Path(cmd[-1]).write_bytes(b"tar")
        return Proc()

    class Popen:
        def __init__(self, cmd, **kw):
            self.stdout = iter(['[THUYETMINH] {"event": "done_audio_only", "audio_remote_path": "/content/x.tar", "size_bytes": 3}\n'])

        def wait(self, **kw):
            return 0

    monkeypatch.setattr("thuyet_minh.colab_runner.find_colab_bin", lambda: "/usr/bin/colab")
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.run", fake_run)
    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.Popen", Popen)
    monkeypatch.setattr(colab_runner, "build_omnivoice_bank_archive", lambda p: (p.write_bytes(b"x"), p)[1])

    def run(extra):
        colab_runner.ColabDubRunner(AppConfig(), tmp_path, "tm-x").run_job(
            mode="audio_only", cues=[SubtitleCue(index=1, start_ms=0, end_ms=0, text="Một")], voice=None,
            voice_instruct="", video_url="", expected_video_bytes=0, base_audio_index=-1, base_channels=2,
            base_lang="vie", output_target=tmp_path / "out.tar", log_cb=lambda _: None, extra_cfg=extra,
        )  # fmt: skip

    run({"timing": "clips"})
    assert "content/omnivoice_bank.tar.gz" in uploads and cfgs[-1]["custom_instructs"]["my_0a1b2c3d"] == "female, child"
    uploads.clear()
    run({"timing": "design", "design_items": []})
    assert "content/omnivoice_bank.tar.gz" not in uploads and "custom_instructs" not in cfgs[-1]
