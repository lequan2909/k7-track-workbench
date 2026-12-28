"""Tests for experimental v11_voxcpm2 worker helpers and AGY acting integration."""

from __future__ import annotations

import py_compile
from pathlib import Path

from thuyet_minh.agy_director import _build_agy_file_prompt, _map_agy_json_to_cues
from thuyet_minh.colab_worker_v11_voxcpm2 import (
    build_voxcpm2_control,
    format_voxcpm2_text,
    lookup_reference_wav,
    resolve_voice_id,
)
from thuyet_minh.models import SubtitleCue
from thuyet_minh.series_cast import engine_of


def test_voxcpm2_worker_compiles():
    worker_path = Path(__file__).resolve().parent.parent / "src" / "thuyet_minh" / "colab_worker_v11_voxcpm2.py"
    py_compile.compile(str(worker_path), doraise=True)


def test_voxcpm2_control_and_prompt_formatting():
    assert engine_of("voxcpm2") == "v8"
    assert resolve_voice_id({"voice_preset_id": "Quốc Tuấn", "gender": "male"}) == "Quốc Tuấn"
    assert resolve_voice_id({"voice_preset_id": "", "gender": "female"}) == "Trúc Ly"

    ctrl = build_voxcpm2_control({"style": "excited, lively", "tension": 0.9, "delivery": "natural", "speed": 1.14})
    assert "excited, lively" in ctrl
    assert "tense, urgent" in ctrl
    assert "rapid, brisk pace" in ctrl
    assert format_voxcpm2_text("Chào cậu!", ctrl) == f"({ctrl})Chào cậu!"
    assert format_voxcpm2_text("Chào cậu!", "") == "Chào cậu!"
    assert format_voxcpm2_text("Chào cậu!", "happy", fallback_gender="female", use_design=True) == "(Young Vietnamese female voice, clear and natural, happy)Chào cậu!"


def test_index_voice_bank_prefers_dynamic_48k_over_voice_bank_24k(tmp_path: Path):
    from thuyet_minh.colab_worker_v11_voxcpm2 import index_voice_bank_wavs

    vb = tmp_path / "voice_bank"
    db = tmp_path / "dynamic_bank"
    (vb).mkdir()
    (db / "preset_vi_male_teen").mkdir(parents=True)
    w24 = vb / "preset_vi_male_teen.wav"
    w48 = db / "preset_vi_male_teen" / "normal.wav"
    w_angry = db / "preset_vi_male_teen" / "angry.wav"
    w24.write_bytes(b"24k")
    w48.write_bytes(b"48k")
    w_angry.write_bytes(b"angry")

    idx = index_voice_bank_wavs([vb, db])
    assert idx["preset_vi_male_teen"] == w48
    assert "angry" not in idx


def test_lookup_reference_wav_maps_vietnamese_preset_names(tmp_path: Path):
    teen_wav = tmp_path / "preset_vi_male_teen.wav"
    female_wav = tmp_path / "aoede.wav"
    teen_wav.write_bytes(b"RIFF")
    female_wav.write_bytes(b"RIFF")
    wav_map = {"preset_vi_male_teen": teen_wav, "aoede": female_wav}

    assert lookup_reference_wav("Quốc Tuấn", "male", wav_map) == teen_wav
    assert lookup_reference_wav("Trúc Ly", "female", wav_map) == female_wav


def test_agy_voxcpm2_prompt_and_mapping_converts_nonverbal_to_style(tmp_path: Path):
    prompt = _build_agy_file_prompt(
        tmp_path / "in.srt",
        tmp_path / "out.json",
        total_cues=1,
        target_engine="voxcpm2",
    )
    assert "VOXCPM2 ACTING TAGS" in prompt

    vi = [SubtitleCue(index=1, start_ms=1000, end_ms=3000, text="Cậu làm gì thế?")]
    ref = [SubtitleCue(index=1, start_ms=1000, end_ms=3000, text="[laughs] What are you doing?")]
    parsed = {
        "bible": [["Akane", "f", "Trúc Ly", "Female lead"]],
        "cues": [[1, "Akane", "f", "Trúc Ly", "playful, teasing"]],
    }
    directed, _ = _map_agy_json_to_cues(vi, ref, parsed, target_engine="voxcpm2")
    assert directed[0].voice_preset_id == "Trúc Ly"
    assert directed[0].nonverbal_cue is None
    assert "playful, teasing" in directed[0].style
    assert "laughing lightly" in directed[0].style
