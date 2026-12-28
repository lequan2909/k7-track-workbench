"""Hợp đồng API gọn cho Web UI: log job rút gọn, che bí mật cấu hình, giọng v8 cho truyện, clip_hash theo engine."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from thuyet_minh import story as st
from thuyet_minh.app import create_app
from thuyet_minh.models import JobState, StoryCharacter, StorySettings


def test_jobs_list_trims_logs_and_full_returns_all(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    client = TestClient(app)
    logs = [f"dòng {i}" for i in range(98)] + ["Lưu ý: thiếu phụ đề", "Lưu ý: giọng trẻ em"]
    job = JobState(id="j1", title="t", stremio_type="movie", stremio_id="tt1", logs=logs)
    app.state.job_manager.jobs[job.id] = job

    got = client.get("/api/jobs").json()["jobs"][0]
    assert got["logs"] == logs[-40:] and got["log_count"] == 100
    assert got["notes"] == ["Lưu ý: thiếu phụ đề", "Lưu ý: giọng trẻ em"]
    assert len(job.logs) == 100  # dữ liệu trong bộ nhớ không bị cắt

    full = client.get("/api/jobs?full=1").json()["jobs"][0]
    assert full["logs"] == logs and full["log_count"] == 100 and len(full["notes"]) == 2


def test_config_hides_secrets_and_put_keeps_or_clears(tmp_path: Path):
    client = TestClient(create_app(root_dir=tmp_path))
    r = client.put("/api/config", json={"llm_api_key": "sk-1", "hf_token": "hf-1", "aiostreams_url": "https://x/tok", "gemini_model": "m1"})
    assert r.status_code == 200 and r.json()["config"]["llm_api_key"] == ""

    got = client.get("/api/config").json()
    cfg, flags = got["config"], got["secrets_set"]
    assert cfg["llm_api_key"] == cfg["hf_token"] == cfg["aiostreams_url"] == "" and cfg["gemini_model"] == "m1"
    assert flags["llm_api_key"] and flags["hf_token"] and flags["aiostreams_url"] and not flags["r2_secret_access_key"]

    # gửi lại cấu hình đã che (bí mật rỗng): giữ khóa cũ; chuỗi mới thì ghi
    client.put("/api/config", json={**cfg, "hf_token": "hf-2"})
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["llm_api_key"] == "sk-1" and saved["hf_token"] == "hf-2" and saved["aiostreams_url"] == "https://x/tok"

    client.put("/api/config", json={"clear_secrets": ["llm_api_key"]})
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["llm_api_key"] == "" and saved["hf_token"] == "hf-2"
    assert client.get("/api/config").json()["secrets_set"]["llm_api_key"] is False


def test_story_options_has_v8_voices_with_children(tmp_path: Path):
    opts = TestClient(create_app(root_dir=tmp_path)).get("/api/story-options").json()
    ids = {v["id"] for v in opts["v8_voices"]}
    assert {"preset_vi_child_boy", "preset_vi_child_girl", "preset_vi_child"} <= ids
    assert all(set(v) == {"id", "name", "gender"} for v in opts["v8_voices"])
    assert any(v["id"] == "tre_em_gai" for v in opts["voices"])


def _story(engine: str) -> st.Story:
    chars = [StoryCharacter(name="Bé Tí", gender="male", voice_id="tre_em_trai"),
             StoryCharacter(name="Bé Na", gender="female", voice_id="tre_em_gai")]  # fmt: skip
    lines = [st.StoryLine(id=0, text="Chào mẹ!", speaker="Bé Tí"), st.StoryLine(id=1, text="Chào anh!", speaker="Bé Na")]
    return st.Story(id="s1", title="t", characters=chars, lines=lines, settings=StorySettings(tts_engine=engine))


def test_clip_hash_differs_by_engine_and_keeps_v9_value():
    args = ("Chào.", "ly", "neutral", 0.5, "natural", "normal", 1.0, None)
    assert st.clip_hash(*args, "v9") == st.clip_hash(*args)  # giá trị cũ của OmniVoice không đổi
    legacy = json.dumps(["Chào.", "ly", "neutral", 0.5, "natural", "normal", 1.0, None, "v9"], ensure_ascii=False)
    assert st.clip_hash(*args, "v9") == hashlib.sha1(legacy.encode("utf-8")).hexdigest()[:16]
    assert st.clip_hash(*args, "v8") != st.clip_hash(*args)
    v8 = st.build_cues(_story("vieneu_48k"))
    v9 = st.build_cues(_story("omnivoice_v9"))
    assert v8[0][2] != v9[0][2]


def test_build_cues_maps_child_voices_for_vieneu():
    v8 = st.build_cues(_story("vieneu_48k"))
    assert [c.voice_preset_id for _, c, _ in v8] == ["preset_vi_child_boy", "preset_vi_child_girl"]
    assert [c.gender for _, c, _ in v8] == ["male", "female"]
    v9 = st.build_cues(_story("omnivoice_v9"))
    assert [c.voice_preset_id for _, c, _ in v9] == ["tre_em_trai", "tre_em_gai"]


def test_build_cues_keeps_v8_voices_for_vieneu():
    """Giọng v8 đã chọn ('Anh Khôi', preset) gửi nguyên cho worker v8, không bị quy đổi sang diễn viên v9."""
    s = _story("vieneu_48k")
    s.characters[0].voice_id, s.characters[1].voice_id = "Anh Khôi", "preset_vi_female"
    s.settings.narrator_voice = "preset_vi_male_elder"
    s.lines.append(st.StoryLine(id=2, text="Ngày xưa.", speaker=st.NARRATOR))
    assert [c.voice_preset_id for _, c, _ in st.build_cues(s)] == ["Anh Khôi", "preset_vi_female", "preset_vi_male_elder"]


def test_story_put_accepts_v8_voice(tmp_path: Path):
    client = TestClient(create_app(root_dir=tmp_path))
    story = client.post("/api/stories", json={"mode": "quick", "title": "t", "text": "Ngày xưa có một cô bé."}).json()["story"]
    body = dict(story, settings={**story["settings"], "tts_engine": "vieneu_48k", "narrator_voice": "Anh Khôi"})
    r = client.put(f"/api/stories/{story['id']}", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["story"]["settings"]["narrator_voice"] == "Anh Khôi"


def test_voice_bank_serves_v8_samples(tmp_path: Path):
    """Tab 7/8 nghe thử giọng v8: diễn viên và preset có clip trên máy; giọng gốc VieNeu và id lạ trả 404."""
    from thuyet_minh.colab_runner import vieneu_bank_clip

    client = TestClient(create_app(root_dir=tmp_path))
    if vieneu_bank_clip("fenrir", "normal") is not None:  # kho giọng có trên máy thật
        assert client.get("/api/voice-bank/fenrir/sad?engine=v8").status_code == 200
        assert client.get("/api/voice-bank/preset_vi_male_elder/normal?engine=v8").status_code == 200
    assert client.get("/api/voice-bank/Hải Đăng/normal?engine=v8").status_code == 404
    assert client.get("/api/voice-bank/..%2F..%2Fconfig/normal?engine=v8").status_code == 404
