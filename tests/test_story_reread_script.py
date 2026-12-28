"""Phân vai chạy nền (job kind=script) và đọc lại từng câu (spec 13.5)."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from thuyet_minh import jobs as jobs_mod
from thuyet_minh.app import create_app
from thuyet_minh.jobs import merge_script_characters
from thuyet_minh.models import JobState, StoryCharacter, StoryLine
from thuyet_minh.story import build_cues

TEXT = "Ngày xưa có một cậu bé sống bên bờ sông.\n\nMỗi sáng cậu ra bến đợi chuyến đò đầu tiên."


def _app(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    app.state.store.config.llm_api_base_url, app.state.store.config.llm_api_key = "http://llm.test", "k"
    return app


def _wait(client: TestClient, job_id: str) -> dict:
    for _ in range(300):
        job = client.get(f"/api/jobs/{job_id}").json()["job"]
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError("job không xong")


def _fake_result(title, text, settings):
    chars = [StoryCharacter(name="Cậu bé", gender="male", age_group="child")]
    lines = [StoryLine(id=1, speaker="Cậu bé", text="Con chào bà!"), StoryLine(id=2, text="Bà lão mỉm cười.")]
    return chars, lines, [title]


def test_merge_keeps_voice_of_same_name():
    old = [StoryCharacter(name="Bà Lão", gender="female", voice_id="leda"), StoryCharacter(name="X", voice_id="ly")]
    new = [StoryCharacter(name="bà lão", gender="female"), StoryCharacter(name="Mới", voice_id="")]
    out = merge_script_characters(old, new)
    assert [c.voice_id for c in out] == ["leda", ""] and new[0].voice_id == ""


def test_background_llm_script_progress_and_replace(tmp_path: Path, monkeypatch):
    gate = threading.Event()

    async def fake_llm(cfg, title, text, settings, on_progress=None):
        on_progress(1, 2, "Đã phân vai khối 1/2")
        await asyncio.to_thread(gate.wait, 5)
        on_progress(2, 2, "Đã phân vai khối 2/2")
        return _fake_result(title, text, settings)

    monkeypatch.setattr(jobs_mod, "llm_script", fake_llm)
    app = _app(tmp_path)
    with TestClient(app) as client:
        r = client.post("/api/stories", json={"title": "Bến sông", "mode": "llm", "text": TEXT})
        assert r.status_code == 200, r.text
        story, job = r.json()["story"], r.json()["job"]
        sid = story["id"]
        assert job["kind"] == "script" and job["colab_session"] == ""
        assert story["source_text"] == TEXT and story["lines"]  # kịch bản đọc nhanh tạm thời
        for _ in range(100):
            d = client.get(f"/api/stories/{sid}").json()
            if d.get("scripting", {}).get("done") == 1:
                break
            time.sleep(0.02)
        assert d["scripting"] == {"job_id": job["id"], "done": 1, "total": 2, "message": "Đã phân vai khối 1/2"}
        # tối đa 1 job phân vai; đang phân vai thì không làm lại kịch bản / tạo audio
        assert client.post("/api/stories", json={"mode": "llm", "text": TEXT}).status_code == 409
        assert client.post(f"/api/stories/{sid}/script", json={"mode": "quick"}).status_code == 409
        assert client.post(f"/api/stories/{sid}/render").status_code == 409
        # người dùng chọn giọng cho nhân vật trùng tên trong lúc chờ: phải được giữ
        jm = app.state.job_manager
        cur = jm.story_store.get(sid)
        cur.characters = [StoryCharacter(name="Cậu bé", gender="male", voice_id="tre_em_trai")]
        jm.story_store.save(cur)
        gate.set()
        done = _wait(client, job["id"])
        assert done["status"] == "completed"
        assert any("Khối 1/2" in m for m in done["logs"])
        d = client.get(f"/api/stories/{sid}").json()
        assert "scripting" not in d
        assert [ln["text"] for ln in d["story"]["lines"]] == ["Con chào bà!", "Bà lão mỉm cười."]
        assert d["story"]["characters"][0]["voice_id"] == "tre_em_trai"
        assert d["story"]["kind"] == "story"


def test_script_job_errors_and_cancel(tmp_path: Path, monkeypatch):
    gate = threading.Event()

    async def slow(cfg, title, text, minutes, male, female, settings=None, on_progress=None):
        await asyncio.to_thread(gate.wait, 5)
        raise RuntimeError("LLM lỗi tại https://secret.example/v1?key=abc")

    monkeypatch.setattr(jobs_mod, "podcast_script", slow)
    app = create_app(root_dir=tmp_path)
    with TestClient(app) as client:
        r = client.post("/api/stories", json={"title": "x", "mode": "podcast", "text": TEXT})
        assert r.status_code == 400 and r.json()["detail"].startswith("Chưa cấu hình LLM API")
        app.state.store.config.llm_api_base_url, app.state.store.config.llm_api_key = "http://llm.test", "k"
        sid = client.post("/api/stories", json={"title": "x", "mode": "quick", "text": TEXT}).json()["story"]["id"]
        before = client.get(f"/api/stories/{sid}").json()["story"]["lines"]
        job = client.post(f"/api/stories/{sid}/script", json={"mode": "podcast"}).json()["job"]
        assert client.post(f"/api/jobs/{job['id']}/cancel").json()["job"]["status"] == "failed"
        gate.set()
        for _ in range(100):
            if "scripting" not in client.get(f"/api/stories/{sid}").json():
                break
            time.sleep(0.02)
        assert client.get(f"/api/stories/{sid}").json()["story"]["lines"] == before
        job = client.post(f"/api/stories/{sid}/script", json={"mode": "podcast"}).json()["job"]
        failed = _wait(client, job["id"])
        assert failed["status"] == "failed" and "secret" not in failed["error"]
        assert client.get(f"/api/stories/{sid}").json()["story"]["lines"] == before


def test_reread_deletes_shared_clips(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    jm = app.state.job_manager
    client = TestClient(app)
    text = "Một câu lặp lại.\n\nMột câu lặp lại.\n\nCâu khác hẳn."
    sid = client.post("/api/stories", json={"title": "T", "mode": "quick", "text": text}).json()["story"]["id"]
    story = jm.story_store.get(sid)
    clips = jm.story_store.dir(sid) / "clips"
    clips.mkdir(parents=True)
    entries = build_cues(story)
    for _l, _c, h in entries:
        (clips / f"{h}.wav").write_bytes(b"RIFF")
    target = next(line.id for line, cue, _h in entries if "lặp lại" in cue.text)
    r = client.post(f"/api/stories/{sid}/reread", json={"line_ids": [target]})
    assert r.status_code == 200
    m = r.json()["clips"]
    for line, cue, _h in entries:
        assert m[str(line.id)] is ("lặp lại" not in cue.text)  # câu dùng chung clip cũng đọc lại
    jm.jobs["j"] = JobState(id="j", title="t", stremio_type="movie", stremio_id=f"story:{sid}", kind="story", status="running_colab")
    assert client.post(f"/api/stories/{sid}/reread", json={"line_ids": [target]}).status_code == 409
    assert client.post("/api/stories/zzz/reread", json={"line_ids": [1]}).status_code == 404
