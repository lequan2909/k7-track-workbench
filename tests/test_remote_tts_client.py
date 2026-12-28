"""Kiểm thử Remote TTS API client (voice.selfh.vip) và viết truyện bằng AGY CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from thuyet_minh.models import AppConfig
from thuyet_minh.remote_tts_client import (
    check_remote_tts_api,
    generate_tts_clip_remote,
    resolve_remote_voice_id,
)
from thuyet_minh.story import StoryBrief, _generate_story_with_agy


def test_resolve_remote_voice_exact_and_fallback():
    assert resolve_remote_voice_id("Hải Đăng") == "Hải Đăng"
    assert resolve_remote_voice_id("Trúc Ly") == "Trúc Ly"
    # Giọng custom/child không có trên server -> fallback về giọng native hợp lệ
    assert resolve_remote_voice_id("preset_vi_child_boy") == "Quốc Tuấn"
    assert resolve_remote_voice_id("preset_vi_female") == "Trúc Ly"


def test_check_remote_tts_api_unconfigured():
    cfg = AppConfig(remote_tts_url="")
    res = check_remote_tts_api(cfg)
    assert res["online"] is False
    assert res["configured"] is False


def test_check_remote_tts_api_does_not_leak_secrets_to_foreign_url():
    cfg = AppConfig(
        remote_tts_url="https://voice.selfh.vip",
        remote_tts_cf_client_id="secret-id",
        remote_tts_cf_client_secret="secret-val",
        remote_tts_api_key="secret-key",
    )
    resp_ok = MagicMock(spec=httpx.Response)
    resp_ok.status_code = 200
    resp_ok.json.return_value = {"status": "ok"}

    captured_headers: list[dict[str, str]] = []

    def fake_client_cls(*, timeout, headers):
        captured_headers.append(dict(headers))
        c = MagicMock()
        c.__enter__.return_value = c
        c.get.return_value = resp_ok
        return c

    with patch("thuyet_minh.remote_tts_client.httpx.Client", side_effect=fake_client_cls):
        # 1. URL khác host -> KHÔNG gửi bất kỳ header bí mật nào
        res_foreign = check_remote_tts_api(cfg, override_url="https://evil.example.com")
        assert res_foreign["online"] is True
        assert captured_headers[-1] == {}

        # 2. URL khác scheme hoặc khác port -> KHÔNG gửi header bí mật
        check_remote_tts_api(cfg, override_url="http://voice.selfh.vip")
        assert captured_headers[-1] == {}
        check_remote_tts_api(cfg, override_url="https://voice.selfh.vip:8443")
        assert captured_headers[-1] == {}

        # 3. URL trùng khớp (scheme, hostname, port) -> CÓ gửi đủ 3 header bí mật
        check_remote_tts_api(cfg, override_url="https://voice.selfh.vip/")
        assert captured_headers[-1] == {
            "CF-Access-Client-Id": "secret-id",
            "CF-Access-Client-Secret": "secret-val",
            "X-API-Key": "secret-key",
        }


def test_generate_tts_clip_remote_retries_on_521_then_succeeds():
    cfg = AppConfig(
        remote_tts_url="https://voice.selfh.vip",
        remote_tts_cf_client_id="cid",
        remote_tts_cf_client_secret="csec",
        remote_tts_api_key="apikey",
    )
    resp_521 = MagicMock(spec=httpx.Response)
    resp_521.status_code = 521
    resp_521.text = "Web server is down"

    resp_200 = MagicMock(spec=httpx.Response)
    resp_200.status_code = 200
    resp_200.content = b"RIFF" + b"\x00" * 512

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.post.side_effect = [resp_521, resp_200]

    sleeps: list[float] = []
    with (
        patch("thuyet_minh.remote_tts_client.httpx.Client", return_value=mock_client),
        patch("thuyet_minh.remote_tts_client.time.sleep", side_effect=sleeps.append),
    ):
        data = generate_tts_clip_remote(cfg, text="Xin chào", voice_id="Hải Đăng", fmt="wav")

    assert data.startswith(b"RIFF")
    assert mock_client.post.call_count == 2
    assert len(sleeps) == 1
    assert sleeps[0] > 0


def test_generate_tts_clip_remote_raises_after_all_retries():
    cfg = AppConfig(remote_tts_url="https://voice.selfh.vip")
    resp_503 = MagicMock(spec=httpx.Response)
    resp_503.status_code = 503
    resp_503.text = "Service Unavailable"

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.post.return_value = resp_503

    with (
        patch("thuyet_minh.remote_tts_client.httpx.Client", return_value=mock_client),
        patch("thuyet_minh.remote_tts_client.time.sleep"),
        pytest.raises(RuntimeError, match="503"),
    ):
        generate_tts_clip_remote(cfg, text="Xin chào", voice_id="Hải Đăng")


@pytest.mark.asyncio
async def test_generate_story_with_agy_success(tmp_path: Path):
    cfg = AppConfig(tmp_dir=str(tmp_path))
    brief = StoryBrief(premise="Chú mèo đen đi tìm ngôi sao lạc", minutes=3, chapters=1)

    async def fake_exec(*cmd, **kwargs):
        cwd = Path(kwargs["cwd"])
        (cwd / "story_out.json").write_text(
            json.dumps(
                {
                    "title": "Chú Mèo Đen Và Ngôi Sao",
                    "summary": "Hành trình tìm sao của mèo mun.",
                    "text": "## Chương 1: Đêm sao\n\nĐêm đó trời trong vắt.\n- Đi thôi! - Mèo mun reo lên.",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        proc = MagicMock()
        proc.returncode = 0

        async def _comm():
            return (b"{}", b"")

        proc.communicate = _comm
        return proc

    with (
        patch("shutil.which", return_value="/usr/local/bin/agy"),
        patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
    ):
        out = await _generate_story_with_agy(cfg, brief)

    assert out is not None
    assert out["title"] == "Chú Mèo Đen Và Ngôi Sao"
    assert "Mèo mun" in out["text"]
