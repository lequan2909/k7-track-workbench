"""Phân vai thủ công: danh sách nhân vật từ SDH, khóa giọng theo lựa chọn, nghe thử kho giọng."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from thuyet_minh.app import create_app
from thuyet_minh.srt_utils import apply_manual_casting

SDH = (
    "".join(
        f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},900\n{name}: {line}\n\n"
        for i, (name, line) in enumerate(
            [
                ("AANG", "We have to find the Avatar state."),
                ("KATARA", "Aang, wait for us please!"),
                ("AANG", "I can do this on my own now."),
                ("SOKKA", "Has anybody seen my boomerang?"),
                ("KATARA", "Sokka, it is right behind you."),
            ]
            * 4,
            start=1,
        )
    )
    + "90\n00:01:30,000 --> 00:01:31,000\n[Coughs]\n\n"
    + "91\n00:01:32,000 --> 00:01:33,000\n[Gate opens]\n\n"
    + "92\n00:01:34,000 --> 00:01:35,000\n[French accent] Bonjour, my friends.\n\n"
)


def _payload(**kw):
    base = {
        "stremio_type": "series",
        "stremio_id": "tt0417299:1:1",
        "title": "Avatar",
        "video_url": "http://x/v.mkv",
        "subtitle_candidates": [
            {"id": "a", "lang": "eng", "url": "http://subs/a.srt", "label": "SDH"},
            {"id": "b", "lang": "eng", "url": "http://subs/b.srt", "label": "HI"},
        ],
    }
    return {**base, **kw}


def test_apply_manual_casting_overrides_alias_and_adds_new():
    bible = {
        "characters": [
            {
                "name": "Aang",
                "aliases": ["Avatar"],
                "gender": "male",
                "voice_preset_id": "fenrir",
            }
        ]
    }
    out = apply_manual_casting(bible, {"AVATAR": "orus", "Katara": "kore", "Momo": ""})
    aang, katara = out["characters"]
    assert aang["voice_preset_id"] == "orus" and aang["gender"] == "male"
    assert katara == {
        **katara,
        "name": "Katara",
        "voice_preset_id": "kore",
        "gender": "female",
    }
    assert len(out["characters"]) == 2
    assert bible["characters"][0]["voice_preset_id"] == "fenrir"  # không sửa Hồ sơ gốc


def test_apply_manual_casting_matches_full_name_without_alias():
    bible = {"characters": [{"name": "Morty Smith", "gender": "male", "voice_preset_id": "tre_em_trai", "age_group": "child"}]}
    out = apply_manual_casting(bible, {"Morty": "orus"})
    assert len(out["characters"]) == 1
    assert out["characters"][0]["voice_preset_id"] == "orus"
    assert out["characters"][0]["age_group"] != "child"


def test_characters_api_lists_sdh_names_with_distinct_voices(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    seen: list[str] = []

    async def fake_download(url):
        seen.append(url)
        return SDH

    app.state.job_manager._sub_text_downloader = fake_download
    client = TestClient(app)
    data = client.post("/api/characters", json=_payload()).json()
    names = [c["name"] for c in data["characters"]]
    assert set(names) == {"AANG", "KATARA", "SOKKA"}
    voices = {c["name"]: c["voice"] for c in data["characters"]}
    # Chưa rõ giới tính thì để trống (AI tự chọn) thay vì đoán sai giọng nam cho nhân vật nữ
    assert all(v == "" for v in voices.values())
    assert data["sdh_url"].startswith("http://subs/")

    # Đã chốt bản SDH: job chỉ dùng đúng URL đó
    seen.clear()
    payload = _payload(sdh_subtitle_url="http://subs/pinned.srt")
    client.post("/api/characters", json=payload)
    assert seen == ["http://subs/pinned.srt"]


def test_characters_api_404_without_named_sdh(tmp_path: Path):
    app = create_app(root_dir=tmp_path)

    async def fake_download(url):
        return "1\n00:00:01,000 --> 00:00:02,000\nJust plain dialogue here.\n\n"

    app.state.job_manager._sub_text_downloader = fake_download
    app.state.job_manager._sub_fetcher = lambda *a, **k: _async([])
    assert TestClient(app).post("/api/characters", json=_payload()).status_code == 404


async def _async(v):
    return v


def test_voice_bank_lists_real_clips_and_rejects_unknown(tmp_path: Path):
    client = TestClient(create_app(root_dir=tmp_path))
    voices = client.get("/api/voice-bank").json()["voices"]
    fenrir = next(v for v in voices if v["id"] == "fenrir")
    assert set(fenrir["clips"]) == {"normal", "angry", "happy", "sad"}
    r = client.get("/api/voice-bank/fenrir/angry")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    assert client.get("/api/voice-bank/..%2F..%2Fetc/normal").status_code == 404
    assert client.get("/api/voice-bank/fenrir/scream").status_code == 404
