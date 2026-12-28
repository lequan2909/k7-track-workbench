"""Sửa lỗi sau review bộ nhớ giọng theo bộ phim (docs/SERIES_CAST.md)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_manual_cast import SDH, _payload

from thuyet_minh import custom_voices
from thuyet_minh.app import create_app
from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager
from thuyet_minh.models import (
    JobCreateRequest,
    SeriesCast,
    SeriesCharacter,
    SubtitleCue,
)
from thuyet_minh.series_cast import (
    apply_series_cast,
    enforce_child_guard,
    match_series_character,
    update_series_cast,
)


@pytest.fixture(autouse=True)
def _isolated_custom_voices(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_voices, "_voices_dir", tmp_path / "voices")
    monkeypatch.setattr(custom_voices, "_cache", None)


def _ch(name, voice, **kw):
    return SeriesCharacter(name=name, voice_id=voice, gender=kw.pop("gender", "male"), **kw)


def _cues(spec):
    out = []
    for name, voice, gender, n in spec:
        for _ in range(n):
            i = len(out)
            out.append(SubtitleCue(index=i + 1, start_ms=i * 1000, end_ms=i * 1000 + 900, text="x",
                                   character=name, voice_preset_id=voice, voice_actor=voice, gender=gender))
    return out


def _cast(*chars):
    return SeriesCast(series_id="tt1234567", characters=list(chars))


def test_reverse_name_match_full_name_but_not_suffix_or_possessive():
    cast = _cast(_ch("Grover", "orus"))
    assert match_series_character("Grover Underwood", cast).name == "Grover"
    assert match_series_character("Cha của Grover", cast) is None
    assert match_series_character("Grover's Mom", cast) is None
    out, notes = apply_series_cast(
        {"characters": [{"name": "Grover Underwood", "gender": "male", "voice_preset_id": "orus"}]}, cast
    )
    assert out["characters"][0]["voice_preset_id"] == "orus" and notes == []
    update_series_cast(cast, out, _cues([("Grover Underwood", "orus", "male", 5)]), "1:2")
    assert len(cast.characters) == 1 and cast.characters[0].aliases == ["Grover Underwood"]


def test_reassigned_new_character_does_not_take_voice_of_later_new_character():
    cast = _cast(_ch("Percy", "orus"))
    bible = {"characters": [
        {"name": "Luke", "gender": "male", "age_group": "adult", "voice_preset_id": "orus"},
        {"name": "Ares", "gender": "male", "age_group": "adult", "voice_preset_id": "algieba"},
    ]}
    out, _ = apply_series_cast(bible, cast)
    luke, ares = out["characters"][:2]
    assert ares["voice_preset_id"] == "algieba"
    assert luke["voice_preset_id"] not in ("orus", "algieba")


def test_remembered_child_age_with_adult_voice_becomes_teen_and_missing_chars_added():
    cast = _cast(_ch("Aang", "orus", age_group="child", locked=True), _ch("Katara", "kore", gender="female"))
    out, _ = apply_series_cast({}, cast)  # Hồ sơ lỗi/trống: vẫn khóa giọng đã nhớ
    by = {c["name"]: c for c in out["characters"]}
    assert by["Aang"]["voice_preset_id"] == "orus" and by["Aang"]["age_group"] == "teen"
    assert by["Katara"]["voice_preset_id"] == "kore"


def test_guard_reuses_main_adult_voice_manual_child_and_locked_adult():
    cues = _cues([("Percy", "orus", "male", 30), ("Percy", "tre_em_trai", "male", 3)])
    cues, _ = enforce_child_guard(cues, {"characters": []}, None)
    assert {c.voice_preset_id for c in cues} == {"orus"}

    cues = _cues([("Sally", "tre_em_gai", "female", 20)])
    cues, notes = enforce_child_guard(cues, {"characters": []}, None, {"SALLY": "tre_em_gai"})
    assert {c.voice_preset_id for c in cues} == {"tre_em_gai"} and notes == []

    cues = _cues([("Aang", "tre_em_trai", "male", 20)])
    cues, _ = enforce_child_guard(cues, {"characters": []}, _cast(_ch("Aang", "orus", locked=True)))
    assert {c.voice_preset_id for c in cues} == {"orus"}


def test_guard_fallback_never_uses_senior_voice():
    taken = [_ch(f"N{i}", v) for i, v in enumerate(["orus", "fenrir", "enceladus", "umbriel"])]
    cues, _ = enforce_child_guard(_cues([("Percy", "tre_em_trai", "male", 20)]), {"characters": []}, _cast(*taken))
    assert {c.voice_preset_id for c in cues} == {"algieba"}


def test_guard_voice_saved_to_memory_for_unlocked_child():
    cast = _cast(_ch("Kid", "tre_em_trai", age_group="child"))
    bible = {"characters": [{"name": "Kid", "cast_source": "guard", "voice_preset_id": "orus"}]}
    update_series_cast(cast, bible, _cues([("Kid", "orus", "male", 20)]), "1:2")
    assert cast.characters[0].voice_id == "orus" and cast.characters[0].age_group == "teen"


def test_save_off_does_not_add_manual_character():
    cast = _cast()
    cues = _cues([("Luke", "umbriel", "male", 5), ("Ares", "algieba", "male", 5)])
    update_series_cast(cast, None, cues, "1:2", {"Luke": "umbriel"}, lock_manual=False)
    assert [c.name for c in cast.characters] == ["Ares"]


def test_load_jobs_skips_cast_reports_before_limit(tmp_path: Path):
    manager = JobManager(LocalStore(root_dir=tmp_path))
    log_dir = tmp_path / "data" / "logs"
    for i in range(3):
        req = JobCreateRequest(stremio_type="movie", stremio_id=f"tt000000{i}", title="x", video_url="http://x")
        job = manager.create_job_record(req)
        job.status = "completed"
        manager._save_job_logs_to_disk(job)
        (log_dir / f"{job.id}.cast.json").write_text("{}", encoding="utf-8")
        os.utime(log_dir / f"{job.id}.cast.json", (2e9 + i, 2e9 + i))  # báo cáo mới hơn job
    manager.jobs.clear()
    manager._load_jobs_from_disk(limit=3)
    assert len(manager.jobs) == 3


def test_put_keeps_counts_skips_stale_voice_and_fixes_child_age(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    app.state.job_manager.series_cast.save(_cast(
        _ch("Grover", "orus", lines_total=40, episodes=["1:1", "1:2"]), _ch("Old", "my_deadbeef"),
    ))
    body = {"characters": [
        {"name": "Grover", "voice_id": "orus", "age_group": "child", "lines_total": 3, "episodes": []},
        {"name": "Old", "voice_id": "my_deadbeef"},
    ]}
    r = TestClient(app).put("/api/series-cast/tt1234567", json=body)
    assert r.status_code == 200, r.text
    grover = r.json()["cast"]["characters"][0]
    assert grover["lines_total"] == 40 and grover["episodes"] == ["1:1", "1:2"] and grover["age_group"] == "teen"


def test_characters_api_prefills_remembered_voice(tmp_path: Path):
    app = create_app(root_dir=tmp_path)

    async def fake_download(url):
        return SDH

    manager = app.state.job_manager
    manager._sub_text_downloader = fake_download
    manager.series_cast.save(SeriesCast(series_id="tt0417299", characters=[_ch("Aang", "umbriel")]))
    data = TestClient(app).post("/api/characters", json={**_payload(), "worker_version": "v9_omnivoice"}).json()
    by = {c["name"]: c for c in data["characters"]}
    assert by["AANG"]["voice"] == "umbriel" and by["AANG"]["remembered"] is True
    assert not by["KATARA"].get("remembered")
