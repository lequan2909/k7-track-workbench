"""Tạo thuyết minh từ Nuvio TV: dòng kích hoạt, tự chọn nguồn, chống trùng job."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from fastapi.testclient import TestClient

from thuyet_minh import addon
from thuyet_minh.app import create_app
from thuyet_minh.models import StreamCandidate

GB = 1024**3


def _s(name: str, gb: float) -> StreamCandidate:
    return StreamCandidate(title=name, name=name, url=f"http://x/{name}", size_bytes=int(gb * GB))


def test_pick_auto_stream_prefers_size_then_resolution_then_addon_order():
    streams = [_s("2160p REMUX", 60), _s("720p", 2), _s("1080p WEB", 4), _s("1080p BluRay", 12)]
    assert addon.pick_auto_stream(streams, "1080p", 20).name == "1080p WEB"
    assert addon.pick_auto_stream(streams, "2160p", 20).name == "720p"  # 4K quá dung lượng: lấy nguồn vừa đầu tiên
    assert addon.pick_auto_stream([], "1080p", 20) is None
    assert addon.pick_auto_stream([_s("2160p REMUX", 60)], "1080p", 20) is None  # chỉ có nguồn quá nặng: không tự tải
    assert addon.pick_auto_stream([_s("1080p ?", 0), _s("720p", 2)], "1080p", 20).name == "720p"  # ưu tiên nguồn biết dung lượng


def test_base_meta_id_keeps_non_imdb_prefix():
    assert addon.base_meta_id("series", "tmdb:1396:1:2") == "tmdb:1396"
    assert addon.base_meta_id("series", "tt2861424:6:3") == "tt2861424"
    assert addon.base_meta_id("movie", "tmdb:603") == "tmdb:603"
    assert addon.base_meta_id("series", "kitsu:48981:2") == "kitsu:48981"
    assert addon.base_meta_id("series", "kitsu:48981") == "kitsu:48981"
    assert addon.base_meta_id("series", "mal:5114:12") == "mal:5114"
    assert addon.base_meta_id("series", "tvdb:12345:1:2") == "tvdb:12345"


def test_trigger_creates_one_job_with_addon_defaults(tmp_path: Path, monkeypatch):
    app = create_app(root_dir=tmp_path)
    store, jm = app.state.store, app.state.job_manager
    store.config.addon_narration_mode = "single"
    store.config.addon_narrator_single = "kore"
    started = []

    async def fake_meta(url, media_type, item_id):
        return {"name": "Rick and Morty", "resolved_imdb_id": "tt2861424"}

    async def fake_streams(url, media_type, item_id):
        if item_id.endswith(":6:4"):
            return [_s("1080p E04", 3)]
        return [_s("720p", 2), _s("1080p WEB", 3)]

    async def never_finish(job, req, resume_from_job_id=None):
        started.append(req)
        await asyncio.Event().wait()

    monkeypatch.setattr(addon, "fetch_meta", fake_meta)
    monkeypatch.setattr(addon, "fetch_streams", fake_streams)
    monkeypatch.setattr(addon, "_notice_video", lambda store: _notice(tmp_path))
    monkeypatch.setattr(jm, "execute_job", never_finish)

    client = TestClient(app)
    entries = client.get("/stream/series/tt2861424:6:3.json").json()["streams"]
    # 1 nút tự chọn + mỗi nguồn TorBox 1 link, nguồn tự chọn (1080p) đứng đầu có dấu sao
    assert [e["title"].split("\n")[0] for e in entries] == [
        "🎙 Tạo thuyết minh (tự chọn nguồn)", "🎙 ⭐ Tạo TM: [SDR] 1080p WEB | 3.0 GB", "🎙 Tạo TM: [SDR] 720p | 2.0 GB",
    ]
    assert entries[0]["url"].endswith("/trigger/series/tt2861424:6:3")
    assert all(e["behaviorHints"]["bingeGroup"] == "thuyetminh-trigger" for e in entries)
    pick_720 = entries[2]["url"].split("/trigger/")[1]

    assert client.head("/trigger/series/tt2861424:6:3").status_code == 200
    assert not jm.list_jobs()  # HEAD không tạo job
    assert client.get("/trigger/series/tt2861424:6:4?" + pick_720.split("?")[1]).status_code == 410  # mã của tập khác
    assert client.get(f"/trigger/{pick_720}").status_code == 200  # chọn tay nguồn 720p
    assert client.get("/trigger/series/tt2861424:6:3").status_code == 200  # bấm lại: không tạo job thứ 2
    jobs = [j for j in jm.list_jobs() if j.stremio_id == "tt2861424:6:3"]
    assert len(jobs) == 1
    for _ in range(50):
        if started:
            break
        time.sleep(0.01)
    assert (started[0].narration_mode, started[0].narrator_single, started[0].video_url) == ("single", "kore", "http://x/720p")
    title = client.get("/stream/series/tt2861424:6:3.json").json()["streams"][-1]["title"]
    assert title.startswith("⏳ Đang thuyết minh")

    store.config.addon_trigger_enabled = False
    assert client.get("/stream/movie/tt0000001.json").json()["streams"] == []
    assert client.get("/trigger/movie/tt0000001").status_code == 404


def _notice(tmp_path: Path) -> Path:
    p = tmp_path / "n.mp4"
    p.write_bytes(b"\x00" * 16)
    return p


def test_start_job_dedupes_and_runs_one_at_a_time(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    jm = app.state.job_manager
    running: list[str] = []
    peak = 0
    gate = asyncio.Event()

    async def fake_execute(job, req, resume_from_job_id=None):
        nonlocal peak
        running.append(job.id)
        peak = max(peak, len(running))
        await gate.wait()
        running.remove(job.id)
        job.status = "completed"

    jm.execute_job = fake_execute

    async def scenario():
        req_a = addon.build_auto_job_request(store_cfg(app), "movie", "tt1", {"name": "A"}, _s("a", 1))
        req_b = addon.build_auto_job_request(store_cfg(app), "movie", "tt2", {"name": "B"}, _s("b", 1))
        a = jm.start_job(req_a)
        assert jm.start_job(req_a) is a
        jm.start_job(req_b)
        await asyncio.sleep(0.01)
        assert peak == 1  # job B xếp hàng
        gate.set()
        for _ in range(20):
            await asyncio.sleep(0.01)
        assert all(j.status == "completed" for j in jm.list_jobs())

    asyncio.run(scenario())


def store_cfg(app):
    return app.state.store.config


def test_cross_id_catalog_grouping_and_kitsu_imdb_stream_matching(tmp_path: Path, monkeypatch):
    from thuyet_minh.models import LibraryItem

    app = create_app(root_dir=tmp_path)
    store = app.state.store
    store.config.aiometadata_url = "https://meta.test"
    for ep_id, lib_id in [("kitsu:48981:2", "ep2"), ("tt32766897:1:3", "ep3"), ("tt32766897:1:4", "ep4")]:
        f = tmp_path / f"{lib_id}.mkv"
        f.write_bytes(b"MKV")
        store.add_library_item(
            LibraryItem(
                id=lib_id,
                stremio_type="series",
                stremio_id=ep_id,
                imdb_id="tt32766897",
                title="Ranma ½ (2024)",
                filename=f.name,
                file_path=str(f),
                size_bytes=3,
                pipeline_used="local_mux",
            )
        )

    async def fake_meta(url, media_type, item_id):
        if item_id == "kitsu:48981":
            return {"name": "Ranma ½ (2024)", "resolved_imdb_id": "tt32766897"}
        return {}

    monkeypatch.setattr(addon, "fetch_meta", fake_meta)
    client = TestClient(app)

    # Catalog gộp chung thành 1 bộ thay vì tách đôi Kitsu vs IMDb
    metas = client.get("/catalog/series/thuyetminh_series.json").json()["metas"]
    assert len(metas) == 1
    assert metas[0]["id"] == "thuyetminh:tt32766897"

    # Meta chứa đủ tất cả các tập sắp xếp đúng thứ tự
    videos = client.get("/meta/series/thuyetminh:tt32766897.json").json()["meta"]["videos"]
    assert [v["episode"] for v in videos] == [2, 3, 4]

    # Mở trang Kitsu vẫn phát được tập lưu bằng IMDb, và mở IMDb vẫn phát được tập lưu bằng Kitsu
    st_kitsu_ep4 = client.get("/stream/series/kitsu:48981:4.json").json()["streams"]
    assert any(s["url"].endswith("/media/ep4") for s in st_kitsu_ep4)
    st_imdb_ep2 = client.get("/stream/series/tt32766897:1:2.json").json()["streams"]
    assert any(s["url"].endswith("/media/ep2") for s in st_imdb_ep2)

    req = addon.build_auto_job_request(store.config, "series", "kitsu:48981:5", {"name": "Ranma", "resolved_imdb_id": "tt32766897"}, _s("a", 1))
    assert req.alt_ids == ["tt32766897:1:5"]
