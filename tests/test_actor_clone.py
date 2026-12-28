"""Kiểm thử tính năng clone giọng nhân vật chính (Whisper v3 + Pyannote 3.1) và giữ giọng sẵn cho vai phụ."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from thuyet_minh.actor_clone import (
    build_actor_clone_profiles,
    find_solo_speaker_segments,
    pick_clean_clip_spans,
)
from thuyet_minh.addon import StreamCandidate, build_auto_job_request
from thuyet_minh.agy_director import _map_agy_json_to_cues
from thuyet_minh.local_gpu_client import collect_ref_voices_b64
from thuyet_minh.models import AppConfig, SubtitleCue
from thuyet_minh.pyannote_diarizer import _COLAB_PYANNOTE_SCRIPT


def test_find_solo_speaker_segments_avoids_overlap_and_stitches_short():
    segs = [
        {"start": 1.0, "end": 5.0, "speaker": "SPEAKER_00"},
        {"start": 4.8, "end": 7.0, "speaker": "SPEAKER_01"},  # chồng mép với SPEAKER_00
        {"start": 10.0, "end": 15.2, "speaker": "SPEAKER_00"},  # solo 5.2s sạch
        {"start": 20.0, "end": 22.2, "speaker": "SPEAKER_02"},  # solo ngắn 2.2s
        {"start": 24.0, "end": 26.3, "speaker": "SPEAKER_02"},  # solo ngắn 2.3s
    ]
    spans_00 = find_solo_speaker_segments(segs, "SPEAKER_00")
    assert spans_00 == [(10.0, 15.2)]

    spans_02 = find_solo_speaker_segments(segs, "SPEAKER_02")
    assert len(spans_02) == 2
    assert sum(b - a for a, b in spans_02) >= 4.0


def test_pick_clean_clip_spans_prefers_whisper_scored_clips():
    diar = [{"start": 1.0, "end": 6.0, "speaker": "SPEAKER_00"}]
    clean = {
        "SPEAKER_00": [
            {"start": 12.0, "end": 17.4, "score": 1.18, "text": "We have to go now."},
            {"start": 1.0, "end": 6.0, "score": 0.65, "text": "Yeah."},
        ]
    }
    spans = pick_clean_clip_spans("SPEAKER_00", diar, clean_clips=clean)
    assert spans == [(12.0, 17.4)]


def test_build_actor_clone_profiles_clones_main_and_keeps_minor_preset(tmp_path: Path):
    # Tạo file WAV 48 kHz 2.0 dài 22s để ffmpeg cắt thật
    sr = 48000
    t = np.arange(sr * 22, dtype=np.float32) / sr
    sig = 0.25 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    src_wav = tmp_path / "movie_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0", str(src_wav)],
        input=stereo.tobytes(),
        check=True,
    )

    cues: list[SubtitleCue] = []
    # Nhân vật chính Akane: 14 câu -> đủ ngưỡng >= 12 -> phải clone
    for i in range(1, 15):
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=i * 1000,
                end_ms=i * 1000 + 800,
                text=f"Câu chính {i}",
                speak_text=f"Câu chính {i}",
                character="Akane Tendo",
                gender="female",
                voice_preset_id="Trúc Ly",
                speaker_id="SPEAKER_01",
            )
        )
    # Nhân vật phụ Guard: 3 câu -> < 12 -> giữ nguyên giọng sẵn
    for j in range(15, 18):
        cues.append(
            SubtitleCue(
                index=j,
                start_ms=j * 1000,
                end_ms=j * 1000 + 700,
                text=f"Câu phụ {j}",
                speak_text=f"Câu phụ {j}",
                character="Guard",
                gender="male",
                voice_preset_id="Phạm Tuyên",
                speaker_id="SPEAKER_02",
            )
        )
    # Nhân vật trẻ em: 15 câu nhưng preset trẻ em -> giữ preset trẻ em
    for k in range(18, 33):
        cues.append(
            SubtitleCue(
                index=k,
                start_ms=k * 1000,
                end_ms=k * 1000 + 600,
                text=f"Bé {k}",
                speak_text=f"Bé {k}",
                character="Little Boy",
                gender="male",
                voice_preset_id="preset_vi_child_boy",
                speaker_id="SPEAKER_03",
            )
        )

    diar_res = {
        "segments": [
            {"start": 2.0, "end": 7.5, "speaker": "SPEAKER_01"},
            {"start": 10.0, "end": 14.5, "speaker": "SPEAKER_02"},
            {"start": 16.0, "end": 21.0, "speaker": "SPEAKER_03"},
        ],
        "clean_clips": {
            "SPEAKER_01": [{"start": 2.0, "end": 7.5, "score": 1.2, "text": "Hello Ranma, stop doing that!"}]
        },
    }

    updated, profiles, summary = build_actor_clone_profiles(
        cues,
        diar_res,
        src_wav,
        tmp_path,
        audio_index=0,
        channels=2,
        min_lines=12,
        max_actors=6,
    )

    assert "clone_akane_tendo" in profiles
    wav_out = Path(profiles["clone_akane_tendo"].file_path)
    assert wav_out.is_file()
    with wave.open(str(wav_out), "rb") as wf:
        assert wf.getframerate() == 48000
        assert wf.getnchannels() == 1
        assert wf.getnframes() >= 48000 * 4

    assert all(c.voice_preset_id == "clone_akane_tendo" for c in updated[:14])
    assert all(c.voice_preset_id == "Phạm Tuyên" for c in updated[14:17])
    assert all(c.voice_preset_id == "preset_vi_child_boy" for c in updated[17:])
    assert len(summary["cloned"]) == 1
    assert summary["cloned"][0]["whisper_scored"] is True

    # Kiểm tra đóng gói base64 sang PC Worker
    packed = collect_ref_voices_b64(updated, extra_dirs=[tmp_path / "actor_clones"])
    assert "clone_akane_tendo" in packed


def test_map_agy_preserves_pyannote_speaker_id_and_addon_clone_cast():
    vi = [SubtitleCue(index=1, start_ms=1000, end_ms=2500, text="Chào cậu.")]
    parsed = {
        "bible": [["Akane", "f", "Trúc Ly", "Lead"]],
        "cues": [[1, "Akane", "f", "Trúc Ly", "natural"]],
    }
    directed, _ = _map_agy_json_to_cues(vi, vi, parsed, pyannote_cue_speakers={1: "SPEAKER_07"})
    assert directed[0].speaker_id == "SPEAKER_07"

    cfg = AppConfig(
        addon_narration_mode="clone_cast",
        addon_clone_min_lines=15,
        addon_clone_max_actors=8,
        addon_clone_temperature=0.65,
    )
    stream = StreamCandidate(title="Test Stream", url="https://example.com/v.mkv", size_bytes=10**9, filename="v.mkv")
    req = build_auto_job_request(cfg, "movie", "tt12345", {"name": "Test"}, stream)
    assert req.narration_mode == "clone_cast"
    assert req.clone_min_lines == 15
    assert req.clone_max_actors == 8
    assert req.clone_temperature == 0.65

    assert "VERIFY_WITH_WHISPER" in _COLAB_PYANNOTE_SCRIPT
    assert 'WhisperModel("large-v3"' in _COLAB_PYANNOTE_SCRIPT
    assert "fallback CPU int8" in _COLAB_PYANNOTE_SCRIPT

    v8_src = (Path(__file__).resolve().parents[1] / "src" / "thuyet_minh" / "colab_worker_v8_vieneu.py").read_text(encoding="utf-8")
    assert "enrolled_clone_voices" in v8_src
    assert "tts.add_voice(vid, ref_p, denoise=True, use_ref_codes=False)" in v8_src
    assert "use_ref_codes=False, temperature=clone_temp" in v8_src

    pc_src = (Path(__file__).resolve().parents[1] / "pc_worker" / "worker_vieneu.py").read_text(encoding="utf-8")
    assert "use_ref_codes=not is_actor_clone" in pc_src
    assert "use_ref_codes=False, temperature=clone_temp" in pc_src
