"""Tests for Stremio addon client parsing and metadata ID resolution."""

from __future__ import annotations

import pytest

from thuyet_minh.models import SubtitleCandidate
from thuyet_minh.stremio_client import (
    fetch_meta,
    fetch_streams,
    fetch_subtitles,
    normalize_addon_base,
    parse_size_from_text,
    rank_subtitles_for_release,
)


def test_normalize_and_size_parsing():
    assert normalize_addon_base("https://example.com/abc/manifest.json") == "https://example.com/abc"
    assert normalize_addon_base("https://example.com/abc/") == "https://example.com/abc"
    assert parse_size_from_text("TorBox | 4K Remux | 41.2 GB") == int(41.2 * 1000**3)
    assert parse_size_from_text("1080p | 2.5 GiB") == int(2.5 * 1024**3)


@pytest.mark.asyncio
async def test_fetch_meta_streams_and_subtitles(monkeypatch):
    class FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    captured_urls: list[str] = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            captured_urls.append(url)
            if "/meta/" in url:
                return FakeResp(
                    {
                        "meta": {
                            "id": "tmdb:27205",
                            "name": "Inception",
                            "links": [{"url": "https://www.imdb.com/title/tt1375666/"}],
                        }
                    }
                )
            if "/stream/" in url:
                return FakeResp(
                    {
                        "streams": [
                            {
                                "name": "TorBox",
                                "description": "Inception 2010 1080p WEB-DL 11.5 GB",
                                "url": "https://cdn.torbox.app/file.mkv",
                                "behaviorHints": {
                                    "filename": "Inception.2010.mkv",
                                    "videoHash": "abc123",
                                },
                            }
                        ]
                    }
                )
            return FakeResp(
                {
                    "subtitles": [
                        {"id": "en1", "lang": "eng", "url": "https://sub.test/en.srt"},
                        {"id": "vi1", "lang": "vie", "url": "https://sub.test/vi.srt"},
                    ]
                }
            )

    monkeypatch.setattr("thuyet_minh.stremio_client.httpx.AsyncClient", FakeClient)

    meta = await fetch_meta("https://meta.test/manifest.json", "movie", "tmdb:27205")
    assert meta["resolved_imdb_id"] == "tt1375666"

    streams = await fetch_streams("https://stream.test/manifest.json", "movie", "tt1375666")
    assert len(streams) == 1
    assert streams[0].filename == "Inception.2010.mkv"
    assert streams[0].size_bytes == int(11.5 * 1000**3)

    subs = await fetch_subtitles(
        "https://sub.test/manifest.json",
        "movie",
        "tt1375666",
        video_hash="abc123",
        video_size=12345,
        filename="Inception.2010.mkv",
    )
    assert subs[0].lang == "vie"
    assert "videoHash=abc123" in captured_urls[-1]


def test_rank_subtitles_for_release_prefers_matching_release_tags():
    cands = [
        SubtitleCandidate(id="1", lang="vie", url="u1", label="[vie] Movie.2010.BluRay.x264-SPARKS"),
        SubtitleCandidate(id="2", lang="Make Vietnamese", url="u2", label="[Make Vietnamese] translate_1"),
        SubtitleCandidate(id="3", lang="vie", url="u3", label="[vie] Movie.2010.1080p.NF.WEB-DL.x264-NTG"),
        SubtitleCandidate(id="4", lang="eng", url="u4", label="[eng] Movie.2010.1080p.NF.WEB-DL.x264-NTG"),
    ]
    ranked = rank_subtitles_for_release(cands, "Movie.2010.1080p.NF.WEB-DL.DDP5.1.x264-NTG.mkv")
    assert ranked[0].id == "3"
    assert ranked[1].id == "1"
    assert ranked[-1].lang == "eng"
