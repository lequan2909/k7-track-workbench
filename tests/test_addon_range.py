"""Tests for Stremio/Nuvio Addon endpoints and HTTP 206 Range streaming."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from thuyet_minh.app import create_app
from thuyet_minh.models import LibraryItem


def test_addon_manifest_stream_and_http_range(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    store = app.state.store

    media_file = Path(store.config.library_dir) / "sample.mkv"
    payload = bytes(range(256)) * 4  # 1024 bytes
    media_file.write_bytes(payload)

    item = LibraryItem(
        id="job123",
        stremio_type="movie",
        stremio_id="tt1375666",
        imdb_id="tt1375666",
        title="Inception",
        poster="https://img.test/p.jpg",
        filename="sample.mkv",
        file_path=str(media_file),
        size_bytes=len(payload),
        duration_sec=120.0,
        pipeline_used="colab_full",
        mix_mode="5.1_center_duck",
        voice_name="Nữ",
    )
    store.add_library_item(item)

    client = TestClient(app)

    m = client.get("/manifest.json")
    assert m.status_code == 200
    assert m.json()["name"] == "Thuyet Minh"

    cat = client.get("/catalog/movie/thuyetminh_movies.json")
    assert cat.status_code == 200
    assert len(cat.json()["metas"]) == 1

    cat_paged = client.get("/catalog/movie/thuyetminh_movies/skip=0.json")
    assert cat_paged.status_code == 200
    assert len(cat_paged.json()["metas"]) == 1

    st = client.get("/stream/movie/tt1375666.json")
    assert st.status_code == 200
    streams = st.json()["streams"]
    assert len(streams) == 1
    assert streams[0]["url"].endswith("/media/job123")

    # Verify HEAD and HTTP 206 partial byte ranges for Samsung Tizen seeking.
    h = client.head("/media/job123")
    assert h.status_code == 200
    assert h.headers["accept-ranges"] == "bytes"
    assert h.headers["content-length"] == "1024"

    r1 = client.get("/media/job123", headers={"Range": "bytes=100-199"})
    assert r1.status_code == 206
    assert r1.headers["content-range"] == "bytes 100-199/1024"
    assert r1.content == payload[100:200]

    r2 = client.get("/media/job123", headers={"Range": "bytes=-64"})
    assert r2.status_code == 206
    assert r2.content == payload[-64:]

    r_bad = client.get("/media/job123", headers={"Range": "bytes=5000-6000"})
    assert r_bad.status_code == 416


def test_addon_manifest_scopes_meta_and_matches_series_alt_ids(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    store = app.state.store

    ep_file = Path(store.config.library_dir) / "ldr_s1e2.mkv"
    ep_file.write_bytes(b"MKV-DATA")
    store.add_library_item(
        LibraryItem(
            id="ep2",
            stremio_type="series",
            stremio_id="tt9561862:1:2",
            imdb_id="tt9561862",
            alt_ids=["tmdb:86831:1:2"],
            title="Love, Death & Robots - S01E02",
            filename="ldr_s1e2.mkv",
            file_path=str(ep_file),
            size_bytes=8,
            pipeline_used="local_mux",
        )
    )

    client = TestClient(app)
    manifest = client.get("/manifest.json").json()
    stream_res = next(r for r in manifest["resources"] if isinstance(r, dict) and r["name"] == "stream")
    meta_res = next(r for r in manifest["resources"] if isinstance(r, dict) and r["name"] == "meta")
    assert "idPrefixes" not in stream_res
    assert meta_res["idPrefixes"] == ["thuyetminh:"]

    # Should match both IMDb episode id and TMDB alternate episode id.
    assert len(client.get("/stream/series/tt9561862:1:2.json").json()["streams"]) == 1
    assert len(client.get("/stream/series/tmdb:86831:1:2.json").json()["streams"]) == 1
    # Should not falsely match episode 1.
    # Tập chưa có trong kho: chỉ có dòng "Tạo thuyết minh"
    rest = client.get("/stream/series/tt9561862:1:1.json").json()["streams"]
    assert [s["url"].split("/trigger/")[-1] for s in rest] == ["series/tt9561862:1:1"]
