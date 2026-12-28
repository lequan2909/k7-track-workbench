"""Kho giọng của tôi, từ vựng Voice Design, Gemini đánh bóng và danh mục giọng (spec 13)."""

from __future__ import annotations

import shutil
import subprocess
import wave

import pytest

from thuyet_minh import colab_runner, custom_voices
from thuyet_minh.models import CustomVoice, JobState, VoiceDesignSpec
from thuyet_minh.srt_utils import (
    _resolve_narrator,
    _resolve_omnivoice_voice,
    narration_label,
    narrator_voice_catalog,
    omnivoice_voice_gender,
)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(colab_runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(custom_voices, "_voices_dir", tmp_path / "voices")
    monkeypatch.setattr(custom_voices, "_cache", None)
    return tmp_path


def _wav(path, seconds=1.0, rate=24000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return path


def test_models_accept_new_kinds_and_strict_id():
    assert JobState(id="j", title="t", stremio_type="movie", stremio_id="x", kind="design").kind == "design"
    assert JobState(id="j", title="t", stremio_type="movie", stremio_id="x", kind="script").kind == "script"
    with pytest.raises(ValueError):
        CustomVoice(id="my_XYZ", name="a")
    with pytest.raises(ValueError):
        VoiceDesignSpec(gender="robot")


def test_registry_crud_and_bank_path(store):
    vid = custom_voices.new_voice_id()
    assert custom_voices.VOICE_ID_RE.fullmatch(vid)
    custom_voices.add(CustomVoice(id=vid, name="Mẹ", gender="female"))
    assert custom_voices.get(vid).name == "Mẹ"
    assert custom_voices.registry_path() == store / "voices" / "custom_voices.json"
    with pytest.raises(ValueError):
        custom_voices.add(CustomVoice(id=vid, name="trùng"))
    assert custom_voices.update(vid, name="Mẹ hiền", gender=None).name == "Mẹ hiền"
    with pytest.raises(ValueError):
        custom_voices.update(vid, id="my_00000000")
    _wav(custom_voices.clip_path(vid, "normal"))
    assert colab_runner.omnivoice_bank_clip(vid, "normal") == store / "omnivoice_bank" / vid / "normal.wav"
    with pytest.raises(ValueError):
        custom_voices.clip_path("../etc", "normal")
    with pytest.raises(ValueError):
        custom_voices.clip_path(vid, "../x")
    assert custom_voices.get("../x") is None
    assert custom_voices.delete(vid) and not (store / "omnivoice_bank" / vid).exists()
    assert custom_voices.get(vid) is None and not custom_voices.delete(vid)


def test_corrupt_registry_raises_and_catalog_survives(store):
    p = custom_voices.registry_path()
    p.parent.mkdir(parents=True)
    p.write_text("{not json")
    with pytest.raises(ValueError):
        custom_voices.load()
    assert narrator_voice_catalog()["male"][0]["id"] == "enceladus"
    assert omnivoice_voice_gender("my_0000abcd") == "male"


def test_catalog_and_resolvers_keep_custom_voice(store):
    custom_voices.add(CustomVoice(id="my_0000abcd", name="Bạch Tuyết", gender="female", kind="design"))
    cat = narrator_voice_catalog()
    assert cat["female"][0]["id"] == "ly" and cat["male"][-1]["id"] == "umbriel"  # 12 diễn viên giữ thứ tự
    assert cat["female"][-1] == {
        "id": "my_0000abcd", "name": "Bạch Tuyết", "timbre": "Giọng tạo từ mô tả", "recommended": False, "custom": True,
    }  # fmt: skip
    assert omnivoice_voice_gender("my_0000abcd") == "female"
    assert _resolve_omnivoice_voice("my_0000abcd", "male", "child") == "my_0000abcd"
    assert _resolve_omnivoice_voice("my_ffffffff", "female") in {a["id"] for a in cat["female"]}  # không có -> diễn viên
    assert _resolve_narrator("my_0000abcd", "female") == "my_0000abcd"
    assert _resolve_narrator("my_0000abcd", "male") == "enceladus"  # sai giới tính ô chọn
    assert narration_label("single", "", "", "my_0000abcd") == "Thuyết minh 1 giọng (Bạch Tuyết)"


def test_coerce_and_build_instruct():
    spec = custom_voices.coerce_spec({"gender": "Nữ", "age": "teen", "pitch": "HIGH", "whisper": "true"})
    assert custom_voices.build_instruct(spec) == "female, teenager, high pitch, whisper"
    junk = custom_voices.coerce_spec({"gender": "robot", "age": 42, "pitch": "british accent"})
    assert custom_voices.build_instruct(junk) == "male, young adult, moderate pitch"
    assert custom_voices.coerce_spec(None).name == ""
    odd = custom_voices.coerce_spec({"gender": "phụ nữ", "age": "Middle Age", "pitch": "very-low pitch", "whisper": "whispering"})
    assert custom_voices.build_instruct(odd) == "female, middle-aged, very low pitch, whisper"
    assert custom_voices.coerce_spec({"gender": "F", "age": "middle-aged", "pitch": "Very_Low"}).age == "middle-aged"
    with pytest.raises(ValueError):
        custom_voices.validate_instruct("male, female")
    with pytest.raises(ValueError):
        custom_voices.validate_instruct("male, british accent")


@pytest.mark.asyncio
async def test_polish_voices_coerces_to_exact_count(monkeypatch):
    seen = {}

    async def fake_chat_json(cfg, system, user, *a, **k):
        seen["system"], seen["user"] = system, user
        return {"voices": [
            {"name": "Bạch Tuyết", "gender": "female", "age": "young adult", "pitch": "high pitch", "note": "Trong trẻo"},
            {"name": "Hoàng tử", "gender": "male", "age": "adult", "pitch": "deep", "whisper": False},
            {"name": "thừa"},
        ]}  # fmt: skip

    monkeypatch.setattr("thuyet_minh.story.chat_json", fake_chat_json)
    out = await custom_voices.polish_voices(None, "nhân vật Bạch Tuyết; hoàng tử đẹp trai", 3)
    assert "very high pitch" in seen["system"] and "Bạch Tuyết" in seen["system"] and "3" in seen["user"]
    assert len(out) == 3
    assert out[0] == {"name": "Bạch Tuyết", "gender": "female", "age": "young adult", "pitch": "high pitch",
                      "whisper": False, "note": "Trong trẻo"}  # fmt: skip
    assert (out[1]["age"], out[1]["pitch"]) == ("young adult", "low pitch") and out[1]["note"].startswith("Giọng nam")
    assert "giá trị lạ" not in out[1]["note"]
    assert out[2]["name"] == "thừa" and "giá trị lạ cho gender, age, pitch" in out[2]["note"]
    out = await custom_voices.polish_voices(None, "x", 2)
    assert len(out) == 2
    with pytest.raises(ValueError):
        await custom_voices.polish_voices(None, "  ", 2)


@pytest.mark.asyncio
async def test_polish_voices_pads_when_llm_returns_too_few(monkeypatch):
    async def fake_chat_json(*a, **k):
        return []

    monkeypatch.setattr("thuyet_minh.story.chat_json", fake_chat_json)
    out = await custom_voices.polish_voices(None, "ai đó", 2)
    assert [v["name"] for v in out] == ["Giọng 1", "Giọng 2"] and all(v["note"] for v in out)


def test_keep_candidate(store, tmp_path):
    wav = _wav(tmp_path / "cand" / "v0_c1.wav")
    spec = VoiceDesignSpec(name="Bà phù thủy", gender="female", age="elderly", pitch="low pitch")
    v = custom_voices.keep_candidate(wav, "", spec, "Câu mẫu.")
    assert v.kind == "design" and v.instruct == "female, elderly, low pitch" and v.age_group == "elder"
    assert v.name == "Bà phù thủy" and custom_voices.get(v.id) == v
    assert custom_voices.clip_path(v.id).with_suffix(".txt").read_text() == "Câu mẫu."
    with pytest.raises(ValueError):
        custom_voices.keep_candidate(tmp_path / "missing.wav", "x", spec, "y")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="cần ffmpeg")
def test_prepare_clip(tmp_path):
    src = tmp_path / "src.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo:d=1",
         "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=44100:duration=25",
         "-filter_complex", "[0][1]concat=n=2:v=0:a=1", str(src)],
        check=True, stdin=subprocess.DEVNULL, timeout=60,
    )  # fmt: skip
    dst = tmp_path / "out" / "normal.wav"
    dur = custom_voices.prepare_clip(src, dst)
    with wave.open(str(dst)) as w:
        assert (w.getframerate(), w.getnchannels()) == (24000, 1)
    assert 13.5 < dur <= 15.0  # 15 s đầu, 1 s lặng đầu bị bỏ
    assert custom_voices.prepare_clip(src, dst, 2, 60) <= 20.0
    with pytest.raises(ValueError):
        custom_voices.prepare_clip(src, dst, 5, 6)
    with pytest.raises(ValueError):
        custom_voices.prepare_clip(src, dst, 0, 3.5)  # chỉ còn 2.5 s sau khi bỏ lặng
    bad = tmp_path / "bad.wav"
    bad.write_text("không phải âm thanh")
    with pytest.raises(ValueError):
        custom_voices.prepare_clip(bad, dst)
