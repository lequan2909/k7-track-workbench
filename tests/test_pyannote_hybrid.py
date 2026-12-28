import json
from pathlib import Path

import pytest

from thuyet_minh import agy_director
from thuyet_minh.models import SubtitleCue
from thuyet_minh.pyannote_diarizer import assign_pyannote_speakers_to_cues


def _cue(idx: int, start_ms: int, end_ms: int, text: str) -> SubtitleCue:
    return SubtitleCue(index=idx, start_ms=start_ms, end_ms=end_ms, text=text)


def test_assign_pyannote_speakers_to_cues_overlap_and_summary():
    cues = [
        _cue(1, 1000, 3000, "Ta là Zoë Nightshade."),
        _cue(2, 3200, 5000, "Xin lỗi nhưng cha cô là Atlas."),
        _cue(3, 5500, 7500, "Đừng có cử động."),
    ]
    segments = [
        {"start": 0.9, "end": 3.1, "speaker": "SPEAKER_10"},
        {"start": 3.2, "end": 5.1, "speaker": "SPEAKER_07"},
        {"start": 5.4, "end": 7.6, "speaker": "SPEAKER_10"},
    ]
    f0 = {"SPEAKER_10": 160.0, "SPEAKER_07": 128.0}

    cue_map, summaries = assign_pyannote_speakers_to_cues(cues, segments, f0)
    assert cue_map == {1: "SPEAKER_10", 2: "SPEAKER_07", 3: "SPEAKER_10"}
    assert summaries[0]["speaker"] == "SPEAKER_10"
    assert summaries[0]["lines"] == 2
    assert summaries[0]["median_f0_hz"] == 160.0
    assert summaries[1]["speaker"] == "SPEAKER_07"
    assert summaries[1]["lines"] == 1


def test_hybrid_agy_prompt_contains_tier_s_child_and_pyannote_rules(tmp_path: Path):
    summaries = [
        {"speaker": "SPEAKER_10", "lines": 59, "median_f0_hz": 160.0, "samples": ["Ta là Zoë Nightshade."]},
        {"speaker": "SPEAKER_09", "lines": 22, "median_f0_hz": 275.0, "samples": ["Con mới 10 tuổi mà."]},
    ]
    prompt = agy_director._build_agy_file_prompt(
        input_srt_path=tmp_path / "in.srt",
        output_json_path=tmp_path / "out.json",
        total_cues=81,
        movie_title="Modern Family S01E01",
        pyannote_summaries=summaries,
    )
    assert "PYANNOTE 3.1 ACOUSTIC SPEAKER CLUSTERS" in prompt
    assert "SPEAKER_10: 59 cues" in prompt
    assert "TIER S - TOP PRIORITY FOR MOST-ACTIVE MAIN CHARACTERS" in prompt
    assert 'NEVER assign "Mai Anh" to conversational characters' in prompt
    assert "Children <=12yo MUST use `preset_vi_child_boy` or `preset_vi_child_girl`" in prompt


@pytest.mark.asyncio
async def test_direct_script_with_agy_file_hybrid_tags_srt(tmp_path: Path, monkeypatch):
    cues = [
        _cue(1, 1000, 3000, "Ta là Zoë."),
        _cue(2, 3200, 5000, "Mẹ ơi con đói."),
    ]
    cue_map = {1: "SPEAKER_10", 2: "SPEAKER_09"}
    summaries = [
        {"speaker": "SPEAKER_10", "lines": 1, "median_f0_hz": 160.0, "samples": ["Ta là Zoë."]},
        {"speaker": "SPEAKER_09", "lines": 1, "median_f0_hz": 275.0, "samples": ["Mẹ ơi con đói."]},
    ]

    class FakeProc:
        returncode = 0

        async def communicate(self):
            (tmp_path / "casting_result_agy.json").write_text(
                json.dumps(
                    {
                        "summary": "Hybrid test",
                        "bible": [
                            ["Zoë", "f", "Đoan Trang", "Strong female"],
                            ["Luke", "m", "preset_vi_child_boy", "10yo boy"],
                        ],
                        "cues": [
                            [1, "Zoë", "f", "Đoan Trang", "serious"],
                            [2, "Luke", "m", "preset_vi_child_boy", "casual"],
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            return b'{"ok": true}', b""

    async def fake_exec(*args, **kwargs):
        return FakeProc()

    monkeypatch.setattr(agy_director.asyncio, "create_subprocess_exec", fake_exec)
    directed, _ = await agy_director.direct_script_with_agy_file(
        cues=cues,
        work_dir=tmp_path,
        movie_title="Test Movie",
        pyannote_cue_speakers=cue_map,
        pyannote_summaries=summaries,
    )
    in_srt = (tmp_path / "agy_input_sub.srt").read_text(encoding="utf-8")
    assert "[SPEAKER_10] Ta là Zoë." in in_srt
    assert "[SPEAKER_09] Mẹ ơi con đói." in in_srt
    assert directed[0].voice_preset_id == "Đoan Trang"
    assert directed[0].gender == "female"
    assert directed[1].voice_preset_id == "preset_vi_child_boy"
    assert directed[1].gender == "male"


def test_run_pyannote_on_colab_pins_version_and_surfaces_stderr(tmp_path: Path):
    import subprocess
    from unittest.mock import MagicMock

    from thuyet_minh.pyannote_diarizer import (
        _COLAB_PYANNOTE_SCRIPT,
        run_pyannote_on_colab,
    )

    assert "pyannote.audio==3.3.2" in _COLAB_PYANNOTE_SCRIPT
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" in _COLAB_PYANNOTE_SCRIPT
    assert "list_audio_backends" in _COLAB_PYANNOTE_SCRIPT
    assert "AudioMetaData" in _COLAB_PYANNOTE_SCRIPT

    wav = tmp_path / "center.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 64)

    runner = MagicMock()
    runner.session_name = "tm-test"
    runner.session_alive.return_value = True
    runner._run_colab.side_effect = [
        None,
        subprocess.CalledProcessError(1, ["colab", "exec"], output="", stderr="pip error line\nactual cause here"),
    ]

    with pytest.raises(RuntimeError, match="actual cause here"):
        run_pyannote_on_colab(runner, wav, tmp_path, hf_token="hf_test")

    # Không gọi `colab install` không ghim phiên bản nữa
    for call_args in runner._run_colab.call_args_list:
        assert call_args[0][0][0] != "install"
