"""Tests for the voice clone upload endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from thuyet_minh.app import create_app


def test_upload_clone_voice_endpoint_saves_role_instruct_and_serves_audio(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    client = TestClient(app)

    resp = client.post(
        "/api/voices/clone",
        data={
            "name": "Chị Mai (Nữ cao)",
            "ref_text": "Xin chào các bạn",
            "instruct": "female, young adult, high pitch",
        },
        files={"file": ("mai.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
    )
    assert resp.status_code == 200
    voice = resp.json()["voice"]
    assert voice["instruct"] == "female, young adult, high pitch"

    audio_resp = client.get(f"/api/voices/{voice['id']}/audio")
    assert audio_resp.status_code == 200
    assert audio_resp.content == b"RIFF0000WAVEfmt "
