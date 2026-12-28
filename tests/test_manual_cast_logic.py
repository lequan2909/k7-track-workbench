"""Chọn SDH free nhiều tên nhất, thống kê, gắn tên vào SDH, Gemini đoán người nói."""

from __future__ import annotations

import asyncio
import json

from thuyet_minh import manual_cast
from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager
from thuyet_minh.manual_cast import (
    guess_speakers,
    pick_richest_free_sdh,
    summarize,
    tag_sdh_text,
)
from thuyet_minh.models import JobCreateRequest, SubtitleCandidate
from thuyet_minh.sdh_matcher import parse_sdh_cues


def _srt(lines: list[str]) -> str:
    return "".join(f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},900\n{t}\n\n" for i, t in enumerate(lines, 1))


SDH = _srt(["RICK: Morty, get in the car.", "Aw jeez, Rick, okay.", "[engine starts]", "MORTY: Where are we going?", "Somewhere fun."])
REQ = JobCreateRequest(stremio_type="series", stremio_id="tt1:1:1", title="Rick", video_url="http://x")


def test_summarize_counts_named_unnamed_and_effects():
    info = summarize(parse_sdh_cues(SDH))
    assert [c["name"] for c in info["characters"]] == ["RICK", "MORTY"]
    assert info["named_lines"] == 2 and info["effect_lines"] == 1
    assert [u["i"] for u in info["unnamed_lines"]] == [2, 5]


def test_tag_sdh_text_names_lines_by_parser_index():
    tagged = tag_sdh_text(SDH, {2: "MORTY", 5: "RICK"})
    cues = parse_sdh_cues(tagged)
    assert (cues[1].character, cues[4].character) == ("MORTY", "RICK")
    assert summarize(cues)["named_lines"] == 4
    assert tag_sdh_text(SDH, {}) == SDH


def test_pick_richest_free_sdh_skips_opensubtitles_and_takes_most_names():
    # subdl_1 có nhiều thẻ [...] nhưng toàn hiệu ứng: không được tính là tên
    texts = {"http/subdl_1": _srt(["RICK: a b c d", "[bleep] off.", "[watch beeps] oh no.", "[farts] gross!"]), "http/subsource_2": SDH, "http/123": SDH * 3}
    cands = [SubtitleCandidate(id=k.split("/")[1], lang="eng", url=k, label=k) for k in texts]
    seen = []

    async def dl(url):
        seen.append(url)
        return texts[url]

    _cues, _text, cand, named, probed = asyncio.run(pick_richest_free_sdh(REQ, cands, dl, lambda t: True))
    assert cand.url == "http/subsource_2" and named == 2
    assert "http/123" not in seen and len(probed) == 2


def test_guess_speakers_keeps_only_known_names(monkeypatch):
    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            content = json.dumps({"assignments": [
                {"i": 2, "speaker": "morty", "confidence": 0.95},
                {"i": 5, "speaker": "Summer", "confidence": 0.9},  # không có trong danh sách -> bỏ
                {"i": 1, "speaker": "RICK", "confidence": 1},  # câu đã có tên -> bỏ
            ]})
            return {"choices": [{"message": {"content": "```json\n" + content + "\n```"}}]}

    class FakeClient:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, **kw):
            assert "???: Aw jeez, Rick, okay." in kw["json"]["messages"][1]["content"]
            return FakeResp()

    monkeypatch.setattr(manual_cast.httpx, "AsyncClient", FakeClient)
    out = asyncio.run(guess_speakers(parse_sdh_cues(SDH), ["RICK", "MORTY"], "Rick", "http://llm", "k", "m"))
    assert out == [{"i": 2, "speaker": "MORTY", "confidence": 0.95}, {"i": 5, "speaker": None, "confidence": 0.0}]


def test_job_uses_pinned_sdh_with_speaker_overrides(tmp_path):
    jm = JobManager(LocalStore(root_dir=tmp_path))

    async def dl(url):
        return SDH

    jm._sub_text_downloader = dl
    req = REQ.model_copy(update={"sdh_subtitle_url": "http/subdl_1", "sdh_speaker_overrides": {"2": "MORTY"}})
    cues, _t, _c, _q = asyncio.run(jm.pick_best_sdh(req, [], lambda m: None))
    assert cues[1].character == "MORTY"
