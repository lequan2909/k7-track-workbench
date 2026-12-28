"""API Phòng thu truyện: tạo, sửa (validate), id sai, LLM lỗi, render 409, tải file."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

import thuyet_minh.app as app_mod
from thuyet_minh.app import create_app

TEXT = "Ngày xưa có một cậu bé sống bên bờ sông.\n\nMỗi sáng cậu ra bến đợi chuyến đò đầu tiên."


def _client(tmp_path: Path) -> tuple[TestClient, object]:
    app = create_app(root_dir=tmp_path)
    return TestClient(app), app


def _create(client: TestClient, mode: str = "quick", text: str = TEXT) -> dict:
    r = client.post("/api/stories", json={"title": "Bến sông", "mode": mode, "text": text})
    assert r.status_code == 200, r.text
    return r.json()["story"]


def test_create_get_update_story(tmp_path: Path):
    client, app = _client(tmp_path)
    story = _create(client)
    sid = story["id"]
    assert story["kind"] == "quick" and len(story["lines"]) >= 2

    tagged = _create(client, "tagged", "[Lan|vui] Chào bạn nhé!\nTrời hôm nay thật đẹp.")
    assert any(c["name"] == "Lan" and c["voice_id"] for c in tagged["characters"])

    listed = client.get("/api/stories").json()["stories"]
    assert {s["id"] for s in listed} == {sid, tagged["id"]}

    got = client.get(f"/api/stories/{sid}").json()
    assert got["clips"] == {str(line["id"]): False for line in story["lines"]}

    # kết quả job trên đĩa không bị PUT ghi đè
    stories = app.state.job_manager.story_store
    s = stories.get(sid)
    s.outputs = {"mp3": "x.mp3"}
    stories.save(s)

    body = dict(story, title="Bến sông mới", outputs={})
    body["lines"][0]["text"] = "Đã sửa."
    r = client.put(f"/api/stories/{sid}", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["story"]["title"] == "Bến sông mới"
    assert r.json()["story"]["outputs"] == {"mp3": "x.mp3"}

    dup = dict(story, lines=[story["lines"][0], story["lines"][0]])
    assert client.put(f"/api/stories/{sid}", json=dup).status_code == 400
    bad_ch = dict(story, lines=[dict(story["lines"][0], chapter=5)])
    assert client.put(f"/api/stories/{sid}", json=bad_ch).status_code == 400
    bad_voice = dict(story, settings=dict(story["settings"], narrator_voice="khong_co"))
    assert client.put(f"/api/stories/{sid}", json=bad_voice).status_code == 400

    r = client.post(f"/api/stories/{sid}/suggest-voices")
    assert r.status_code == 200
    r = client.post(f"/api/stories/{sid}/script", json={"mode": "tagged"})
    assert r.status_code == 200 and r.json()["story"]["kind"] == "story"

    assert client.delete(f"/api/stories/{sid}").json() == {"ok": True}
    assert client.get(f"/api/stories/{sid}").status_code == 404


def test_invalid_ids_and_missing_files(tmp_path: Path):
    client, _ = _client(tmp_path)
    for bad in ("zzzzzzzzzz", "ABCDEF1234", "..", "0123456789"):
        assert client.get(f"/api/stories/{bad}").status_code == 404
        assert client.get(f"/stories/{bad}/cover").status_code == 404
        assert client.post(f"/api/stories/{bad}/render", json={}).status_code == 404
    sid = _create(client)["id"]
    assert client.get(f"/api/stories/{sid}/files/mp3").status_code == 404
    assert client.get(f"/api/stories/{sid}/files/exe").status_code == 404
    assert client.get(f"/api/stories/{sid}/lines/1/audio").status_code == 404
    assert client.get(f"/stories/{sid}/cover").status_code == 404
    assert client.post("/api/stories", json={"mode": "quick", "text": "  "}).status_code == 400


def test_llm_errors_map_to_400_and_502(tmp_path: Path, monkeypatch):
    client, _ = _client(tmp_path)
    r = client.post("/api/stories", json={"title": "x", "mode": "llm", "text": TEXT})
    assert r.status_code == 400 and r.json()["detail"].startswith("Chưa cấu hình LLM API")

    async def boom(cfg, brief):
        raise RuntimeError("LLM trả lỗi tại https://secret.example/v1?key=abc")

    monkeypatch.setattr(app_mod, "generate_story", boom)
    r = client.post("/api/stories/generate", json={"premise": "Chú mèo đi lạc"})
    assert r.status_code == 502 and "secret" not in r.json()["detail"]


def test_uploads_and_options(tmp_path: Path):
    client, _ = _client(tmp_path)
    r = client.post("/api/stories/extract", files={"file": ("a.txt", TEXT.encode("utf-8"), "text/plain")})
    assert r.status_code == 200 and "cậu bé" in r.json()["text"]
    assert client.post("/api/stories/extract", files={"file": ("a.exe", b"MZ....", "x")}).status_code == 400

    sid = _create(client)["id"]
    assert client.post(f"/api/stories/{sid}/cover", files={"file": ("a.gif", b"GIF89a", "image/gif")}).status_code == 400
    assert client.post(f"/api/stories/{sid}/cover", files={"file": ("a.jpg", b"not an image", "image/jpeg")}).status_code == 400
    assert client.post(f"/api/stories/{sid}/bgm", files={"file": ("a.exe", b"x", "x")}).status_code == 400
    assert client.post(f"/api/stories/{sid}/bgm", files={"file": ("nhac.mp3", b"ID3data", "audio/mpeg")}).json() == {"ok": True}
    assert client.get(f"/api/stories/{sid}").json()["story"]["has_bgm"] is True
    assert client.delete(f"/api/stories/{sid}/bgm").json() == {"ok": True}
    assert client.get(f"/api/stories/{sid}").json()["story"]["has_bgm"] is False

    opts = client.get("/api/story-options").json()
    assert {e["id"] for e in opts["emotions"]} >= {"neutral", "anger", "joy"}
    assert "normal" in opts["paces"] and "whisper" in opts["deliveries"]
    assert any(v["id"] == "tre_em_gai" for v in opts["voices"]) and opts["narrator"]


def test_render_returns_409_when_running(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    jm = app.state.job_manager

    async def hang(job, story_id):
        await asyncio.Event().wait()

    jm.execute_story_job = hang
    with TestClient(app) as client:
        sid = _create(client)["id"]
        r = client.post(f"/api/stories/{sid}/render", json={"force": False})
        assert r.status_code == 200, r.text
        job = r.json()["job"]
        assert job["kind"] == "story" and job["story_id"] == sid
        assert client.post(f"/api/stories/{sid}/render", json={}).status_code == 409
        assert client.delete(f"/api/stories/{sid}").status_code == 409
        client.post(f"/api/jobs/{job['id']}/cancel")


# ---------------- Sửa lỗi theo review


def test_api_blocks_cross_origin_and_huge_uploads(tmp_path: Path):
    client, _ = _client(tmp_path)
    sid = _create(client)["id"]
    evil = {"Origin": "http://evil.example"}
    assert client.delete(f"/api/stories/{sid}", headers=evil).status_code == 403
    assert client.get("/api/stories", headers=evil).status_code == 403
    assert client.get("/api/stories", headers={"Origin": "http://testserver"}).status_code == 200
    assert client.get("/manifest.json", headers=evil).status_code == 200  # addon vẫn mở cho TV
    r = client.post(f"/api/stories/{sid}/bgm", content=b"x", headers={"Content-Length": str(60 * 1024 * 1024)})
    assert r.status_code == 413


def test_put_locks_auto_voices_and_returns_clips(tmp_path: Path):
    client, _ = _client(tmp_path)
    story = _create(client)
    story["characters"] = [{"name": "Nam", "gender": "male"}]
    r = client.put(f"/api/stories/{story['id']}", json=story)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["story"]["characters"][0]["voice_id"] and set(body["clips"]) == {str(ln["id"]) for ln in story["lines"]}
    bad = dict(story, settings={**story["settings"], "chapter_pause_ms": 9000})
    assert client.put(f"/api/stories/{story['id']}", json=bad).status_code == 422


def test_delete_story_and_library_item_stay_in_sync(tmp_path: Path):
    from thuyet_minh.models import LibraryItem

    client, app = _client(tmp_path)
    store, stories = app.state.store, app.state.job_manager.story_store

    def publish(sid: str) -> None:
        f = Path(store.config.library_dir) / f"{sid}.mkv"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
        store.add_library_item(LibraryItem(id=f"story-{sid}", kind="story", stremio_type="movie", stremio_id=f"story:{sid}",
                                           title="T", filename=f.name, file_path=str(f), size_bytes=1, pipeline_used="local_mux"))
        s = stories.get(sid)
        s.library_item_id = f"story-{sid}"
        stories.save(s)

    a, b = _create(client)["id"], _create(client)["id"]
    publish(a)
    publish(b)
    (stories.dir(a) / "cover.jpg").write_bytes(b"jpg-a")
    assert client.delete(f"/api/stories/{a}").status_code == 200
    assert stories.get(a) is None
    assert store.get_library_item(f"story-{a}") is not None  # xóa truyện vẫn giữ bản MKV trong Kho phim
    assert client.get(f"/stories/{a}/cover").content == b"jpg-a"  # poster Nuvio vẫn còn
    assert client.delete(f"/api/library/story-{a}").status_code == 200
    assert client.get(f"/stories/{a}/cover").status_code == 404
    assert client.delete(f"/api/library/story-{b}").status_code == 200
    assert stories.get(b).library_item_id == ""


def test_llm_length_cap(tmp_path: Path):
    client, app = _client(tmp_path)
    app.state.store.config.llm_api_base_url, app.state.store.config.llm_api_key = "http://llm.test", "k"
    r = client.post("/api/stories", json={"title": "T", "mode": "llm", "text": "a. " * 60000})
    assert r.status_code == 400 and "tối đa" in r.json()["detail"]
    assert client.get("/api/story-scripting").json()["active"] is False


def test_bgm_upload_409_while_job_runs(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    jm = app.state.job_manager

    async def hang(job, story_id):
        await asyncio.Event().wait()

    jm.execute_story_job = hang
    with TestClient(app) as client:
        sid = _create(client)["id"]
        job = client.post(f"/api/stories/{sid}/render", json={}).json()["job"]
        r = client.post(f"/api/stories/{sid}/bgm", files={"file": ("a.mp3", b"ID3xxxx", "audio/mpeg")})
        assert r.status_code == 409
        client.post(f"/api/jobs/{job['id']}/cancel")


def test_story_settings_tts_engine(tmp_path: Path):
    client, _app = _client(tmp_path)
    story = _create(client)
    sid = story["id"]
    # Mặc định là vieneu_48k
    assert story["settings"]["tts_engine"] == "vieneu_48k"

    # Cập nhật sang omnivoice_v9
    story["settings"]["tts_engine"] = "omnivoice_v9"
    r = client.put(f"/api/stories/{sid}", json=story)
    assert r.status_code == 200
    updated = r.json()["story"]
    assert updated["settings"]["tts_engine"] == "omnivoice_v9"

    # Lấy lại qua GET xác nhận tính bền vững
    got = client.get(f"/api/stories/{sid}").json()["story"]
    assert got["settings"]["tts_engine"] == "omnivoice_v9"

    # Giá trị không hợp lệ phải bị chặn (422)
    invalid_body = dict(story)
    invalid_body["settings"]["tts_engine"] = "invalid_tts"
    r_bad = client.put(f"/api/stories/{sid}", json=invalid_body)
    assert r_bad.status_code == 422

