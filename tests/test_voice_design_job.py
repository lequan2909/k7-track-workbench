"""Giọng của tôi + tạo giọng từ mô tả (spec 13.3/13.4): route API, job design, giải nén an toàn, transcript."""

from __future__ import annotations

import io
import json
import math
import os
import struct
import tarfile
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from thuyet_minh import colab_runner, story
from thuyet_minh.app import create_app
from thuyet_minh.jobs import extract_design_clips, save_bank_transcripts
from thuyet_minh.models import JobState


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
    skip: set[str] = set()  # noqa: RUF012

    def __init__(self, cfg, work_dir, session):
        self.session = session

    def stop_session(self):
        pass

    def run_job(self, **kw):
        FakeRunner.calls.append(kw)
        items = kw["extra_cfg"]["design_items"]
        with tarfile.open(kw["output_target"], "w") as tf:
            for it in items:
                if it["key"] not in FakeRunner.skip:
                    _add(tf, f"{it['key']}.wav", _wav_bytes())
            _add(tf, "manifest.json", b"{}")
        payload = {"event": "done_audio_only", "failed": sorted(FakeRunner.skip), "transcripts": {}}
        return {"pipeline_used": "local_mux", "output": kw["output_target"], "is_mixed": False, "payload": payload}


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(colab_runner, "PROJECT_ROOT", tmp_path)
    FakeRunner.calls = []
    FakeRunner.skip = set()


def _app(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    app.state.job_manager._colab_runner_factory = FakeRunner
    return app


def _wait(client: TestClient, job_id: str) -> dict:
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()["job"]
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError("job không xong")


def test_extract_design_clips_only_accepts_flat_wavs(tmp_path: Path):
    tar = tmp_path / "d.tar"
    with tarfile.open(tar, "w") as tf:
        _add(tf, "v0_c0.wav", _wav_bytes())
        _add(tf, "./v1_c2.wav", _wav_bytes())
        _add(tf, "../v0_c1.wav", _wav_bytes())
        _add(tf, "sub/v0_c3.wav", _wav_bytes())
        _add(tf, "v2_c0.wav", b"not a wav")
        _add(tf, "evil.sh", b"rm -rf /")
        _add(tf, "manifest.json", b"{}")
    out = tmp_path / "out"
    assert sorted(extract_design_clips(tar, out)) == ["v0_c0.wav", "v1_c2.wav"]
    assert sorted(p.name for p in out.iterdir()) == ["v0_c0.wav", "v1_c2.wav"]


def test_save_bank_transcripts_validates_keys_and_keeps_user_text(tmp_path: Path):
    bank = tmp_path / "omnivoice_bank" / "my_0123abcd"
    bank.mkdir(parents=True)
    (bank / "normal.wav").write_bytes(_wav_bytes())
    (bank / "sad.wav").write_bytes(_wav_bytes())
    (bank / "sad.txt").write_text("người dùng nhập", encoding="utf-8")
    dyn = tmp_path / "voices" / "dynamic_bank" / "ly"
    dyn.mkdir(parents=True)
    (dyn / "happy.wav").write_bytes(_wav_bytes())
    n = save_bank_transcripts({
        "my_0123abcd/normal": " xin chào ",
        "my_0123abcd/sad": "ASR",
        "my_0123abcd/angry": "không có clip",
        "../my_0123abcd/normal": "x",
        "my_0123abcd/bad": "x",
        "ly/happy": "giọng diễn viên",
        "ly/normal": "",
    })  # fmt: skip
    assert n == 2
    assert (bank / "normal.txt").read_text(encoding="utf-8") == "xin chào"
    assert (bank / "sad.txt").read_text(encoding="utf-8") == "người dùng nhập"
    assert (dyn / "happy.txt").read_text(encoding="utf-8") == "giọng diễn viên"
    assert save_bank_transcripts(None) == 0 and save_bank_transcripts(["x"]) == 0


def test_design_job_end_to_end_and_keep(tmp_path: Path):
    app = _app(tmp_path)
    jm = app.state.job_manager
    old = tmp_path / "data" / "voice_design" / "aaaaaaaaaa"
    old.mkdir(parents=True)
    os.utime(old, (time.time() - 8 * 86400, time.time() - 8 * 86400))
    FakeRunner.skip = {"v1_c1"}
    with TestClient(app) as client:
        voices = [
            {"name": "Bạch Tuyết", "gender": "female", "age": "young adult", "pitch": "high pitch"},
            {"name": "Hoàng tử", "gender": "nam", "age": "weird", "pitch": "low", "whisper": True},
        ]
        r = client.post("/api/voice-design/jobs", json={"voices": voices, "candidates": 2, "text": ""})
        assert r.status_code == 200, r.text
        job_id = r.json()["job"]["id"]
        assert r.json()["job"]["kind"] == "design"
        assert not old.exists()  # ứng viên quá 7 ngày bị dọn
        assert _wait(client, job_id)["status"] == "completed"

        kw = FakeRunner.calls[0]
        cfg = kw["extra_cfg"]
        assert cfg["timing"] == "design" and cfg["llm_api_key"] == "" and cfg["r2_secret_access_key"] == ""
        assert [i["key"] for i in cfg["design_items"]] == ["v0_c0", "v0_c1", "v1_c0", "v1_c1"]
        assert cfg["design_items"][2]["instruct"] == "male, young adult, low pitch, whisper"
        assert all(i["text"] for i in cfg["design_items"])  # câu mẫu mặc định khi để trống

        d = client.get(f"/api/voice-design/jobs/{job_id}").json()
        assert d["status"] == "completed"
        assert [len(v["candidates"]) for v in d["voices"]] == [2, 1]
        url = d["voices"][0]["candidates"][1]["url"]
        assert client.get(url).content[:4] == b"RIFF"
        assert client.get(f"/api/voice-design/jobs/{job_id}/audio/1/1").status_code == 404
        assert client.get("/api/voice-design/jobs/../../x").status_code == 404
        assert client.get("/api/voice-design/jobs/zzzzzzzzzz").status_code == 404

        r = client.post(f"/api/voice-design/jobs/{job_id}/keep", json={"voice": 0, "candidate": 1, "name": "Tuyết"})
        assert r.status_code == 200, r.text
        voice = r.json()["voice"]
        assert voice["kind"] == "design" and voice["instruct"] == "female, young adult, high pitch"
        clip = tmp_path / "omnivoice_bank" / voice["id"] / "normal.wav"
        assert clip.is_file() and clip.with_suffix(".txt").read_text(encoding="utf-8") == d["text"]
        bank = client.get("/api/voice-bank").json()["voices"]
        mine = next(v for v in bank if v["id"] == voice["id"])
        assert mine["custom"] is True and mine["kind"] == "design" and "normal" in mine["clips"]
    assert jm.get_job(job_id).kind == "design"


def test_design_job_failure_when_no_candidates(tmp_path: Path):
    app = _app(tmp_path)
    FakeRunner.skip = {"v0_c0"}
    with TestClient(app) as client:
        job_id = client.post("/api/voice-design/jobs", json={"voices": [{"name": "A"}], "candidates": 1}).json()["job"]["id"]
        job = _wait(client, job_id)
        assert job["status"] == "failed" and "ứng viên" in job["error"]
        assert client.get(f"/api/voice-design/jobs/{job_id}").json()["status"] == "failed"
        bad = client.post("/api/voice-design/jobs", json={"voices": [], "candidates": 1})
        assert bad.status_code == 422
        assert client.post("/api/voice-design/jobs", json={"voices": [{}], "candidates": 5}).status_code == 422


def test_polish_errors_and_result(tmp_path: Path, monkeypatch):
    app = _app(tmp_path)
    client = TestClient(app)
    r = client.post("/api/voice-design/polish", json={"description": "Bạch Tuyết", "count": 2})
    assert r.status_code == 400 and r.json()["detail"].startswith("Chưa cấu hình LLM API")
    app.state.store.config.llm_api_base_url, app.state.store.config.llm_api_key = "http://llm.test", "k"

    async def boom(*_a, **_k):
        raise story.LLMTransportError("LLM lỗi (HTTP 500), hãy thử lại")

    monkeypatch.setattr(story, "chat_json", boom)
    assert client.post("/api/voice-design/polish", json={"description": "x", "count": 1}).status_code == 502
    assert client.post("/api/voice-design/polish", json={"description": "  ", "count": 1}).status_code == 400

    async def ok(*_a, **_k):
        return {"voices": [{"name": "Bạch Tuyết", "gender": "female", "age": "young adult", "pitch": "high pitch", "note": "n"}]}

    monkeypatch.setattr(story, "chat_json", ok)
    r = client.post("/api/voice-design/polish", json={"description": "Bạch Tuyết; hoàng tử", "count": 2})
    assert r.status_code == 200
    vs = r.json()["voices"]
    assert len(vs) == 2 and vs[0]["gender"] == "female" and vs[1]["pitch"] == "moderate pitch"


def test_custom_voice_routes(tmp_path: Path):
    app = _app(tmp_path)
    jm = app.state.job_manager
    client = TestClient(app)
    wav = _wav_bytes(ms=5000)
    r = client.post(
        "/api/custom-voices/clone",
        data={"name": "Giọng bố", "gender": "male", "age_group": "elder", "ref_text": "xin chào"},
        files={"file": ("bo.wav", wav, "audio/wav")},
    )
    assert r.status_code == 200, r.text
    vid = r.json()["voice"]["id"]
    clip = tmp_path / "omnivoice_bank" / vid / "normal.wav"
    assert clip.is_file() and clip.with_suffix(".txt").read_text(encoding="utf-8") == "xin chào"

    bad = client.post("/api/custom-voices/clone", data={"name": "x", "gender": "male"}, files={"file": ("a.exe", wav)})
    assert bad.status_code == 400
    short = client.post("/api/custom-voices/clone", data={"name": "x", "gender": "male"},
                        files={"file": ("a.wav", _wav_bytes(ms=1000))})  # fmt: skip
    assert short.status_code == 400
    assert len([d for d in (tmp_path / "omnivoice_bank").iterdir()]) == 1  # lỗi không để lại thư mục rác

    r = client.post(f"/api/custom-voices/{vid}/clips/angry", files={"file": ("g.wav", wav)})
    assert r.status_code == 200 and (clip.parent / "angry.wav").is_file()
    assert client.post(f"/api/custom-voices/{vid}/clips/evil", files={"file": ("g.wav", wav)}).status_code == 400
    assert client.post("/api/custom-voices/my_ffffffff/clips/angry", files={"file": ("g.wav", wav)}).status_code == 404

    r = client.patch(f"/api/custom-voices/{vid}", json={"name": "Bố", "gender": "male", "age_group": "adult",
                                                        "emotion": "normal", "ref_text": "chào con"})  # fmt: skip
    assert r.status_code == 200 and r.json()["voice"]["name"] == "Bố" and r.json()["voice"]["age_group"] == "adult"
    assert clip.with_suffix(".txt").read_text(encoding="utf-8") == "chào con"
    assert client.patch(f"/api/custom-voices/{vid}", json={"emotion": "sad", "ref_text": "x"}).status_code == 400
    assert client.patch(f"/api/custom-voices/{vid}", json={"gender": "robot"}).status_code == 422

    narr = client.get("/api/narrator-voices").json()
    assert any(v["id"] == vid for v in narr["male"])

    jm.jobs["x"] = JobState(id="x", title="t", stremio_type="movie", stremio_id="tt1", status="running_colab")
    assert client.delete(f"/api/custom-voices/{vid}").status_code == 409
    jm.jobs["x"].status = "completed"
    assert client.delete(f"/api/custom-voices/{vid}").status_code == 200
    assert not clip.parent.exists()
    assert client.delete(f"/api/custom-voices/{vid}").status_code == 404
    assert json.loads((tmp_path / "voices" / "custom_voices.json").read_text(encoding="utf-8")) == []
