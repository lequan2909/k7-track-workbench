"""Kiểm thử cơ chế AGY File-First Voice Director và fallback 1 giọng mặc định."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from thuyet_minh.agy_director import (
    _map_agy_json_to_cues,
    apply_default_single_voice,
    direct_script_with_agy,
    direct_script_with_agy_file,
)
from thuyet_minh.models import SubtitleCue
from thuyet_minh.sdh_matcher import SDHCue


def _make_cue(idx: int, start_ms: int, end_ms: int, text: str) -> SubtitleCue:
    return SubtitleCue(index=idx, start_ms=start_ms, end_ms=end_ms, text=text)


def test_apply_default_single_voice():
    cues = [_make_cue(1, 0, 1000, "Xin chào."), _make_cue(2, 1100, 2000, "Đi thôi.")]
    out = apply_default_single_voice(cues, default_voice_id="Thái Sơn", default_gender="male")
    assert len(out) == 2
    assert all(c.voice_preset_id == "Thái Sơn" for c in out)
    assert all(c.character == "Người dẫn truyện" for c in out)
    assert all(c.speak_text for c in out)


def test_map_agy_json_to_cues_time_overlap():
    vi_cues = [
        _make_cue(1, 1000, 3000, "Chào buổi sáng."),
        _make_cue(2, 3500, 5500, "Tớ ổn."),
    ]
    sdh_cues = [
        _make_cue(1, 900, 2900, "Good morning."),
        _make_cue(2, 3000, 3400, "[ Sighs ]"),
        _make_cue(3, 3450, 5600, "I'm fine."),
    ]
    parsed = {
        "summary": "Greeting.",
        "bible": [
            ["Katara", "f", "Mai Anh", "Main girl"],
            ["Aang", "m", "Minh Triết", "Main boy"],
        ],
        "cues": [
            [1, "Katara", "f", "Mai Anh", "warm"],
            [2, "SFX", "u", "", "sfx"],
            [3, "Aang", "m", "Minh Triết", "cheerful"],
        ],
    }
    directed, bible = _map_agy_json_to_cues(vi_cues, sdh_cues, parsed, default_voice_id="Hải Đăng")
    assert directed[0].character == "Katara"
    assert directed[0].voice_preset_id == "Mai Anh"
    assert directed[0].gender == "female"
    assert directed[1].character == "Aang"
    assert directed[1].voice_preset_id == "Minh Triết"
    assert directed[1].gender == "male"
    assert len(bible["characters"]) == 2


@pytest.mark.asyncio
async def test_direct_script_with_agy_file_success(tmp_path: Path):
    cues = [_make_cue(1, 1000, 2500, "Này Sokka!"), _make_cue(2, 2600, 4000, "Gì vậy Katara?")]

    class FakeProc:
        returncode = 0

        async def communicate(self):
            payload = {
                "summary": "Short dialogue.",
                "bible": [
                    ["Katara", "f", "Mai Anh", "Sister"],
                    ["Sokka", "m", "Adam bựa", "Brother"],
                ],
                "cues": [
                    [1, "Katara", "f", "Mai Anh", "excited"],
                    [2, "Sokka", "m", "Adam bựa", "curious"],
                ],
            }
            (tmp_path / "casting_result_agy.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            return b'{"status":"SUCCESS"}', b""

    with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=FakeProc())):
        cfg = SimpleNamespace(agy_model="gemini-4-hydrogen-medium")
        bible = {"characters": []}
        out = await direct_script_with_agy(
            cues=cues,
            config=cfg,
            character_bible=bible,
            work_dir=tmp_path,
            default_voice_id="Hải Đăng",
        )

    assert len(out) == 2
    assert out[0].character == "Katara"
    assert out[0].voice_preset_id == "Mai Anh"
    assert out[1].character == "Sokka"
    assert out[1].voice_preset_id == "Adam bựa"
    assert len(bible["characters"]) == 2


@pytest.mark.asyncio
async def test_direct_script_with_agy_file_accepts_sdh_cues(tmp_path: Path):
    vi_cues = [_make_cue(1, 1000, 2500, "Chào Morty!")]
    sdh_cues = [SDHCue(index=1, start_ms=1000, end_ms=2500, text="Hey Morty!", character="Rick")]

    class FakeProc:
        returncode = 0

        async def communicate(self):
            payload = {
                "summary": "Rick greets Morty.",
                "bible": [["Rick", "m", "Adam bựa", "Lead"]],
                "cues": [[1, "Rick", "m", "Adam bựa", "casual"]],
            }
            (tmp_path / "casting_result_agy.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            return b'{"status":"SUCCESS"}', b""

    with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=FakeProc())):
        out, _ = await direct_script_with_agy_file(
            cues=vi_cues,
            work_dir=tmp_path,
            sdh_cues=sdh_cues,
            default_voice_id="enceladus",
        )

    assert len(out) == 1
    assert out[0].character == "Rick"
    assert out[0].voice_preset_id == "Adam bựa"


@pytest.mark.asyncio
async def test_direct_script_with_agy_file_error_fallback_single_voice(tmp_path: Path):
    cues = [_make_cue(1, 1000, 2500, "Câu một."), _make_cue(2, 2600, 4000, "Câu hai.")]
    logs: list[str] = []

    class FailProc:
        returncode = 1

        async def communicate(self):
            return b"", b"CLI auth error"

    with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=FailProc())):
        out, parsed_bible = await direct_script_with_agy_file(
            cues=cues,
            work_dir=tmp_path,
            default_voice_id="Thái Sơn",
            log_cb=logs.append,
        )

    assert parsed_bible is None
    assert len(out) == 2
    assert all(c.voice_preset_id == "Thái Sơn" for c in out)
    assert all(c.character == "Người dẫn truyện" for c in out)
    assert any("1 giọng mặc định" in log for log in logs)


def test_sdh_nonverbal_tag_extraction_and_rate_limit():
    vi_cues = [
        _make_cue(i, i * 1000, i * 1000 + 800, f"Câu thoại số {i} rất dài.")
        for i in range(1, 21)
    ]
    sdh_cues = [
        _make_cue(i, i * 1000, i * 1000 + 800, f"[ Laughs ] Line number {i}." if i in (1, 2, 3, 18) else f"Line {i}.")
        for i in range(1, 21)
    ]
    parsed = {
        "summary": "Test.",
        "bible": [["Rick", "m", "Adam bựa", "Lead"]],
        "cues": [[i, "Rick", "m", "Adam bựa", "casual"] for i in range(1, 21)],
    }
    directed, _ = _map_agy_json_to_cues(vi_cues, sdh_cues, parsed)
    tagged = [(c.index, c.nonverbal_cue) for c in directed if c.nonverbal_cue]
    # Trần 5% của 20 câu = tối đa 1 thẻ -> chỉ câu 1 được gắn, các câu sau bị chặn để không lạm dụng
    assert tagged == [(1, "[cười]")]


@pytest.mark.asyncio
async def test_translate_cues_with_agy_file(tmp_path: Path, monkeypatch):
    from thuyet_minh import agy_director

    en_cues = [
        _make_cue(1, 1000, 3000, "[Zoë] Someone aims to sabotage the quest."),
        _make_cue(2, 3100, 4200, "[rustling, growling]"),
        _make_cue(3, 4500, 6500, "We have to go west."),
    ]

    class FakeProc:
        returncode = 0

        async def communicate(self):
            out_file = tmp_path / "agy_translate_out.json"
            out_file.write_text(
                json.dumps(
                    {
                        "translations": [
                            [1, "Có kẻ đang định phá hoại nhiệm vụ này."],
                            [2, ""],
                            [3, "Chúng ta phải đi về phía tây."],
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            return b'{"ok": true}', b""

    async def fake_exec(*args, **kwargs):
        return FakeProc()

    monkeypatch.setattr(agy_director.asyncio, "create_subprocess_exec", fake_exec)
    translated = await agy_director.translate_cues_with_agy_file(
        en_cues, tmp_path, movie_title="Percy Jackson"
    )
    assert len(translated) == 2
    assert translated[0].text == "Có kẻ đang định phá hoại nhiệm vụ này."
    assert translated[0].start_ms == 1000
    assert translated[1].text == "Chúng ta phải đi về phía tây."
    assert translated[1].start_ms == 4500
