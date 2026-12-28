"""Bộ nhớ giọng nhân vật theo bộ phim (docs/SERIES_CAST.md)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from thuyet_minh import custom_voices
from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager
from thuyet_minh.models import (
    AudioTrackInfo,
    JobCreateRequest,
    SeriesCast,
    SeriesCharacter,
    SubtitleCue,
)
from thuyet_minh.series_cast import (
    SeriesCastStore,
    apply_series_cast,
    build_cast_report,
    enforce_child_guard,
    episode_key,
    series_key,
    update_series_cast,
)


@pytest.fixture(autouse=True)
def _isolated_custom_voices(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_voices, "_voices_dir", tmp_path / "voices")
    monkeypatch.setattr(custom_voices, "_cache", None)


def _ch(name, voice, **kw):
    gender = kw.pop("gender", "male")
    return SeriesCharacter(name=name, voice_id=voice, gender=gender, **kw)


def _cues(spec: list[tuple[str, str, str, int]]) -> list[SubtitleCue]:
    """[(nhân vật, giọng, giới tính, số câu)] -> danh sách câu."""
    out = []
    for name, voice, gender, n in spec:
        for _ in range(n):
            i = len(out)
            out.append(SubtitleCue(index=i + 1, start_ms=i * 1000, end_ms=i * 1000 + 900, text="x",
                                   character=name, voice_preset_id=voice, voice_actor=voice, gender=gender))
    return out


def test_series_key_and_episode():
    assert series_key("tt12324366:1:3") == "tt12324366"
    assert series_key("tt1375666") == "tt1375666"
    assert series_key("kitsu:123") is None
    assert series_key("tt12:1:1") is None
    assert series_key("") is None
    assert episode_key("tt12324366:1:3") == "1:3"
    assert episode_key("tt1375666") == ""


def test_store_roundtrip_list_delete(tmp_path: Path):
    store = SeriesCastStore(tmp_path / "sc")
    assert store.get("tt1234567") is None
    store.save(SeriesCast(series_id="tt1234567", title="Percy", characters=[_ch("Grover", "orus")]))
    got = store.get("tt1234567")
    assert got is not None and got.characters[0].voice_id == "orus"
    assert store.list() == [{"series_id": "tt1234567", "title": "Percy", "characters": 1, "updated_at": got.updated_at}]
    with pytest.raises(ValueError):
        store.save(SeriesCast(series_id="../evil"))
    assert store.get("../evil") is None
    assert store.delete("tt1234567") is True
    assert store.delete("tt1234567") is False


def test_apply_series_cast_matches_alias_and_reassigns_owned_voice():
    cast = SeriesCast(series_id="tt1234567", characters=[
        _ch("Grover Underwood", "orus", aliases=["Grover"]),
    ])
    bible = {"characters": [
        {"name": "Grover", "gender": "male", "age_group": "teen", "voice_preset_id": "enceladus", "voice_actor": "enceladus"},
        {"name": "Luke", "gender": "male", "age_group": "adult", "voice_preset_id": "orus", "voice_actor": "orus"},
    ]}
    out, notes = apply_series_cast(bible, cast)
    grover, luke = out["characters"]
    assert grover["voice_preset_id"] == grover["voice_actor"] == "orus"
    assert grover["age_group"] == "adult"
    assert luke["voice_preset_id"] not in ("orus", "")
    assert luke["gender"] == "male"
    assert any("Luke" in n for n in notes)
    assert bible["characters"][1]["voice_preset_id"] == "orus"  # không sửa bible gốc


def test_child_guard_main_switched_minor_kept_locked_kept():
    cues = _cues([("Percy", "tre_em_trai", "male", 30), ("Annabeth", "tre_em_gai", "female", 20),
                  ("Kid", "tre_em_trai", "male", 2), ("A", "charon", "male", 5), ("B", "leda", "female", 5)]
                 + [(f"Phụ {k}", "fenrir", "male", 1) for k in range(10)]
                 + [("Bé Sally", "tre_em_gai", "female", 2)])
    bible = {"characters": [{"name": "Percy", "voice_preset_id": "tre_em_trai", "age_group": "child"}]}
    cast = SeriesCast(series_id="tt1234567", characters=[_ch("Annabeth", "tre_em_gai", gender="female", locked=True)])
    cues, notes = enforce_child_guard(cues, bible, cast)
    voices = {c.character: c.voice_preset_id for c in cues}
    assert voices["Percy"] == "orus"
    assert bible["characters"][0]["voice_preset_id"] == "orus"
    assert bible["characters"][0]["age_group"] == "teen"
    assert voices["Annabeth"] == "tre_em_gai"  # locked trong bộ nhớ: giữ
    assert voices["Bé Sally"] == "tre_em_gai"  # vai phụ: giữ
    assert len(notes) == 1 and "Percy" in notes[0]


def test_child_guard_female_avoids_taken_voice():
    cues = _cues([("Annabeth", "tre_em_gai", "female", 20), ("Sally", "autonoe", "female", 15)])
    cues, _ = enforce_child_guard(cues, {"characters": []}, None)
    assert {c.voice_preset_id for c in cues if c.character == "Annabeth"} == {"kore"}


def test_update_series_cast_adds_skips_generic_keeps_voice_and_locks_manual():
    cast = SeriesCast(series_id="tt1234567", characters=[_ch("Grover", "orus", lines_total=10, episodes=["1:3"])])
    cues = _cues([("Grover", "enceladus", "male", 5), ("Annabeth", "kore", "female", 4),
                  ("Guard", "charon", "male", 6), ("Người đàn ông", "charon", "male", 6),
                  ("Người dẫn truyện", "enceladus", "male", 9), ("Tí", "fenrir", "male", 2),
                  ("Luke", "algieba", "male", 3)])
    bible = {"characters": [{"name": "Annabeth", "aliases": ["Annabeth Chase"], "age_group": "teen"}]}
    update_series_cast(cast, bible, cues, "1:4", speaker_map={"Luke": "umbriel"})
    by = {c.name: c for c in cast.characters}
    assert set(by) == {"Grover", "Annabeth", "Luke"}
    assert by["Grover"].voice_id == "orus" and by["Grover"].lines_total == 15 and by["Grover"].episodes == ["1:3", "1:4"]
    assert by["Annabeth"].voice_id == "kore" and by["Annabeth"].gender == "female"
    assert by["Annabeth"].aliases == ["Annabeth Chase"] and by["Annabeth"].age_group == "teen"
    assert by["Luke"].voice_id == "umbriel" and by["Luke"].locked is True
    # chạy lại cùng tập không cộng dồn
    update_series_cast(cast, bible, cues, "1:4")
    assert by["Grover"].lines_total == 15


def test_cast_report_sources_sorted():
    before = SeriesCast(series_id="tt1234567", characters=[_ch("Grover", "orus")])
    cues = _cues([("Grover", "orus", "male", 5), ("Luke", "umbriel", "male", 8), ("Sally", "kore", "female", 2)])
    bible = {"characters": [{"name": "Percy", "cast_source": "guard"}]}
    cues += _cues([("Percy", "orus", "male", 1)])
    rep = build_cast_report("tt1234567", "1:4", cues, bible, before, {"Luke": "umbriel"}, ["n"])
    rows = {r["name"]: r for r in rep["characters"]}
    assert [r["name"] for r in rep["characters"]][:2] == ["Luke", "Grover"]
    assert rows["Luke"]["source"] == "manual"
    assert rows["Grover"]["source"] == "series"
    assert rows["Sally"]["source"] == "bible"
    assert rows["Percy"]["source"] == "guard"
    assert rep["male_lines"] == 14 and rep["female_lines"] == 2
    assert rows["Grover"]["voice_name"] and rep["notes"] == ["n"]


def test_series_cast_api(tmp_path: Path):
    from thuyet_minh.app import create_app

    client = TestClient(create_app(root_dir=tmp_path))
    assert client.get("/api/series-cast/bad").status_code == 400
    assert client.get("/api/series-cast/tt1234567").status_code == 404
    assert client.get("/api/jobs/abcdef0123/cast").status_code == 404
    bad_voice = {"title": "Percy", "characters": [{"name": "Grover", "voice_id": "nope"}]}
    assert client.put("/api/series-cast/tt1234567", json=bad_voice).status_code == 400
    dup = {"characters": [{"name": "Grover", "voice_id": "orus"}, {"name": "grover", "voice_id": "kore"}]}
    assert client.put("/api/series-cast/tt1234567", json=dup).status_code == 400
    ok = {"title": "Percy", "characters": [{"name": "Grover", "voice_id": "orus", "lines_total": 7},
                                           {"name": "Bé", "voice_id": "tre_em_gai", "gender": "female"}]}
    r = client.put("/api/series-cast/tt1234567", json=ok)
    assert r.status_code == 200
    # Đổi giọng mà UI quên cờ locked: server tự khóa, giữ số câu cũ
    r = client.put("/api/series-cast/tt1234567", json={"characters": [{"name": "Grover", "voice_id": "fenrir"}]})
    cast = r.json()["cast"]
    assert cast["title"] == "Percy"
    assert cast["characters"][0]["locked"] is True and cast["characters"][0]["lines_total"] == 7
    assert client.get("/api/series-cast").json()["series"][0]["series_id"] == "tt1234567"
    assert client.delete("/api/series-cast/tt1234567/characters/Nobody").status_code == 404
    assert client.delete("/api/series-cast/tt1234567/characters/grover").json()["cast"]["characters"] == []
    assert client.delete("/api/series-cast/tt1234567").status_code == 200
    assert client.delete("/api/series-cast/tt1234567").status_code == 404


def test_series_cast_prevents_duplicate_voice_collision_on_apply_and_update():
    cast = SeriesCast(
        series_id="tt32766897",
        characters=[
            _ch("Ryoga Hibiki", "Hải Đăng", lines_total=110),
            _ch("Dr. Tofu Ono", "Hải Đăng", lines_total=59),
        ],
    )
    out, notes = apply_series_cast({"characters": []}, cast, engine="v8")
    voices = {c["name"]: c["voice_preset_id"] for c in out["characters"]}
    assert voices["Ryoga Hibiki"] == "Hải Đăng"
    assert voices["Dr. Tofu Ono"] != "Hải Đăng"
    assert any("tách giọng trùng" in n for n in notes)

    # Thêm nhân vật mới bị trùng giọng đã nhớ không ghi trùng voice_id
    cast2 = SeriesCast(series_id="tt32766897", characters=[_ch("Ryoga Hibiki", "Hải Đăng", lines_total=50)])
    cues = _cues([("Dr. Tofu Ono", "Hải Đăng", "male", 6)])
    update_series_cast(cast2, {"characters": []}, cues, "1:6")
    by = {c.name: c.voice_id for c in cast2.characters}
    assert by["Ryoga Hibiki"] == "Hải Đăng"
    assert by["Dr. Tofu Ono"] != "Hải Đăng"


@pytest.mark.asyncio
async def test_two_episode_job_remembers_voices(tmp_path: Path, monkeypatch):
    store = LocalStore(root_dir=tmp_path)
    episode_bibles = {
        # Tập 4 Gemini chọn giọng khác cho Grover và lấy giọng của Grover cho Luke
        "1:3": {"characters": [{"name": "Grover", "gender": "male", "voice_preset_id": "orus", "voice_actor": "orus"},
                               {"name": "Annabeth", "gender": "female", "voice_preset_id": "kore", "voice_actor": "kore"}]},
        "1:4": {"characters": [{"name": "Grover", "gender": "male", "voice_preset_id": "enceladus", "voice_actor": "enceladus"},
                               {"name": "Luke", "gender": "male", "voice_preset_id": "orus", "voice_actor": "orus"}]},
    }
    current = {}

    async def fake_bible(**kwargs):
        return episode_bibles[current["ep"]]

    async def fake_director(cues, config=None, character_bible=None, **kwargs):
        if current["ep"] == "1:4":  # người dùng sửa bộ nhớ trên web trong lúc Director chạy: job không được ghi đè
            mem = manager.series_cast.get("tt12324366")
            next(c for c in mem.characters if c.name == "Grover").aliases.append("G-man")
            manager.series_cast.save(mem)
        chars = character_bible["characters"]
        out = []
        for i, c in enumerate(cues):
            ch = chars[i % len(chars)]
            out.append(c.model_copy(update={"character": ch["name"], "gender": ch["gender"],
                                            "voice_preset_id": ch["voice_preset_id"], "voice_actor": ch["voice_actor"],
                                            "speak_text": c.text}))
        return out

    monkeypatch.setattr("thuyet_minh.jobs.build_movie_character_bible", fake_bible)
    monkeypatch.setattr("thuyet_minh.jobs.direct_script_with_agy", fake_director)

    class FakeColabRunner:
        def run_job(self, **kwargs):
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"DUB")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url, dest: Path, expected_bytes=0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"SOURCE-VIDEO")
        return dest

    def fake_probe(source):
        return 120.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="eac3", channels=6, language="eng", recommended=True)]

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"MKV")
        return output_mkv

    def fake_mix_local(video_source, dub_wav, output_audio, **kwargs):
        Path(output_audio).write_bytes(Path(dub_wav).read_bytes())
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", fake_mix_local)
    manager = JobManager(store, colab_runner_factory=lambda cfg, wd, s: FakeColabRunner(),
                         video_downloader=fake_download, media_prober=fake_probe, muxer=fake_mux, muxer_copy=fake_mux)
    srt = "".join(
        f"{i}\n00:{i:02d}:00,000 --> 00:{i:02d}:03,000\nĐây là câu thoại số {i} khá dài của nhân vật.\n\n"
        for i in range(1, 13)
    )

    async def run(ep: str):
        current["ep"] = ep
        req = JobCreateRequest(
            stremio_type="series", stremio_id=f"tt12324366:{ep}", imdb_id="tt12324366", title="Percy Jackson",
            video_url="https://torbox.test/percy.mkv", subtitle_srt_text=srt, run_ffsubsync=False,
            worker_version="v9_omnivoice", narration_mode="cast",
        )
        job = manager.create_job_record(req)
        await manager.execute_job(job, req)
        assert job.status == "completed", job.logs
        return job

    job3 = await run("1:3")
    cast = manager.series_cast.get("tt12324366")
    assert cast is not None
    assert {c.name: c.voice_id for c in cast.characters} == {"Grover": "orus", "Annabeth": "kore"}
    assert cast.characters[0].episodes == ["1:3"]

    job4 = await run("1:4")
    cast = manager.series_cast.get("tt12324366")
    by = {c.name: c for c in cast.characters}
    assert by["Grover"].voice_id == "orus" and by["Grover"].episodes == ["1:3", "1:4"]
    assert "G-man" in by["Grover"].aliases
    assert by["Luke"].voice_id not in ("orus", "enceladus")  # giọng orus đã thuộc về Grover
    # Annabeth không có trong Hồ sơ tập 4 nhưng đã nhớ: vẫn được đưa vào để khóa giọng
    assert any("Dùng lại 2 nhân vật đã nhớ, thêm 1 nhân vật mới" in line for line in job4.logs)

    report = json.loads((tmp_path / "data" / "logs" / f"{job4.id}.cast.json").read_text(encoding="utf-8"))
    rows = {r["name"]: r for r in report["characters"]}
    assert report["series_id"] == "tt12324366" and report["episode"] == "1:4"
    assert rows["Grover"]["voice_id"] == "orus" and rows["Grover"]["source"] == "series"
    assert rows["Luke"]["source"] == "bible"
    assert rows["Annabeth"]["voice_id"] == "kore" and rows["Annabeth"]["source"] == "series"
    assert report["male_lines"] == 8
    assert manager.read_cast_report(job4.id) == report

    # Xóa job đã xong xóa luôn báo cáo phân vai
    manager.clear_finished_jobs()
    assert not (tmp_path / "data" / "logs" / f"{job3.id}.cast.json").exists()
    assert manager.read_cast_report(job4.id) is None


@pytest.mark.asyncio
async def test_v8_job_remembers_voices_in_separate_store(tmp_path: Path, monkeypatch):
    """v8 VieNeu (mặc định) cũng nhớ giọng theo bộ phim, lưu riêng ở data/series_cast/v8, không đụng bộ nhớ v9."""
    bibles = {
        "7:1": {"characters": [{"name": "Rick", "gender": "male", "voice_preset_id": "preset_vi_male_elder"},
                               {"name": "Beth", "gender": "female", "voice_preset_id": "Trúc Ly"}]},
        # Tập 2 Gemini chọn giọng khác cho Rick và lấy giọng của Rick cho Jerry
        "7:2": {"characters": [{"name": "Rick", "gender": "male", "voice_preset_id": "Hải Đăng"},
                               {"name": "Jerry", "gender": "male", "voice_preset_id": "preset_vi_male_elder"}]},
    }
    current = {}

    async def fake_bible(**kwargs):
        return bibles[current["ep"]]

    async def fake_director(cues, config=None, character_bible=None, **kwargs):
        chars = character_bible["characters"]
        return [c.model_copy(update={"character": (ch := chars[i % len(chars)])["name"], "gender": ch["gender"],
                                     "voice_preset_id": ch["voice_preset_id"], "speak_text": c.text})
                for i, c in enumerate(cues)]

    class FakeColabRunner:
        def run_job(self, **kwargs):
            kwargs["output_target"].parent.mkdir(parents=True, exist_ok=True)
            kwargs["output_target"].write_bytes(b"DUB")
            return {"pipeline_used": "local_mux", "output": kwargs["output_target"]}

    def fake_download(url, dest: Path, expected_bytes=0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"SOURCE-VIDEO")
        return dest

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"MKV")
        return output_mkv

    monkeypatch.setattr("thuyet_minh.jobs.build_movie_character_bible", fake_bible)
    monkeypatch.setattr("thuyet_minh.jobs.direct_script_with_agy", fake_director)
    def fake_mix_local(video_source, dub_wav, output_audio, **kwargs):
        Path(output_audio).write_bytes(Path(dub_wav).read_bytes())
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", fake_mix_local)
    manager = JobManager(
        LocalStore(root_dir=tmp_path), colab_runner_factory=lambda cfg, wd, s: FakeColabRunner(),
        video_downloader=fake_download, muxer=fake_mux, muxer_copy=fake_mux,
        media_prober=lambda s: (120.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="eac3", channels=6,
                                                       language="eng", recommended=True)]),
    )
    srt = "".join(f"{i}\n00:{i:02d}:00,000 --> 00:{i:02d}:03,000\nĐây là câu thoại số {i} khá dài.\n\n" for i in range(1, 13))

    async def run(ep: str):
        current["ep"] = ep
        req = JobCreateRequest(
            stremio_type="series", stremio_id=f"tt2861424:{ep}", imdb_id="tt2861424", title="Rick and Morty",
            video_url="https://torbox.test/rm.mkv", subtitle_srt_text=srt, run_ffsubsync=False,
            worker_version="v8_vieneu", narration_mode="cast",
        )
        job = manager.create_job_record(req)
        await manager.execute_job(job, req)
        assert job.status == "completed", job.logs
        return job

    await run("7:1")
    assert manager.series_cast.get("tt2861424") is None  # không ghi vào bộ nhớ v9
    cast = manager.series_cast_v8.get("tt2861424")
    assert {c.name: c.voice_id for c in cast.characters} == {"Rick": "preset_vi_male_elder", "Beth": "Trúc Ly"}
    assert (tmp_path / "data" / "series_cast" / "v8" / "tt2861424.json").is_file()

    job2 = await run("7:2")
    by = {c.name: c for c in manager.series_cast_v8.get("tt2861424").characters}
    assert by["Rick"].voice_id == "preset_vi_male_elder" and by["Rick"].episodes == ["7:1", "7:2"]
    assert by["Jerry"].voice_id.lower() != "preset_vi_male_elder"  # giọng đã thuộc về Rick
    assert manager.read_cast_report(job2.id)["characters"]


def test_series_cast_api_v8(tmp_path: Path):
    from thuyet_minh.app import create_app

    client = TestClient(create_app(root_dir=tmp_path))
    assert client.get("/api/series-cast?engine=v7").status_code == 400
    voices = client.get("/api/series-cast?engine=v8").json()["voices"]
    assert {"id": "Anh Khôi", "name": "Anh Khôi", "gender": "male"} in voices
    assert client.put("/api/series-cast/tt2861424?engine=v8", json={"characters": [{"name": "Rick", "voice_id": "nope"}]}).status_code == 400
    r = client.put("/api/series-cast/tt2861424?engine=v8", json={"title": "Rick and Morty",
                                                                 "characters": [{"name": "Rick", "voice_id": "anh khôi"}]})
    assert r.json()["cast"]["characters"][0]["voice_id"] == "Anh Khôi"  # đúng chính tả cho worker v8
    assert client.get("/api/series-cast/tt2861424").status_code == 404  # bộ nhớ v9 tách riêng
    assert client.get("/api/series-cast?engine=v8").json()["series"][0]["series_id"] == "tt2861424"
    assert client.delete("/api/series-cast/tt2861424?engine=v8").status_code == 200


def test_v8_catalog_matches_director_voices():
    """Giọng v8 trong bộ nhớ phải là giọng Director v8 giữ nguyên, nếu không fallback sẽ ghi đè giọng đã nhớ."""
    from thuyet_minh.series_cast import (
        canonical_v8_voice,
        is_child_voice,
        v8_voice_catalog,
    )
    from thuyet_minh.srt_utils import VIENEU_DIRECTOR_VOICES

    ids = {v["id"].lower() for vs in v8_voice_catalog().values() for v in vs}
    assert ids == set(VIENEU_DIRECTOR_VOICES)
    assert {"fenrir", "preset_vi_male_low", "đức trí"} <= ids and "preset_vi_warrior" not in ids  # cả danh mục AGY v8
    assert canonical_v8_voice("ANH KHÔI") == "Anh Khôi" and canonical_v8_voice("nope") is None and canonical_v8_voice("ORUS") == "orus"
    assert is_child_voice("preset_vi_child_girl")
