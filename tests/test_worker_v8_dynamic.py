"""Tests for Worker Version v8_dynamic (Slice 3)."""

import pytest
from pydantic import ValidationError

from thuyet_minh.models import JobCreateRequest


def test_job_request_worker_version_v8_dynamic():
    req = JobCreateRequest(
        title="Avatar The Last Airbender",
        stremio_type="movie",
        stremio_id="tt0417299",
        video_url="http://example.com/video.mkv",
        worker_version="v8_dynamic",
    )
    assert req.worker_version == "v8_dynamic"


def test_job_request_worker_version_validation():
    base = {"title": "Test Movie", "stremio_type": "movie", "stremio_id": "tt1234567", "video_url": "http://example.com/video.mkv"}
    assert JobCreateRequest(**base).worker_version == "v8_vieneu"
    for ver in ["v8_vieneu", "v8_dynamic", "v9_omnivoice"]:
        assert JobCreateRequest(**base, worker_version=ver).worker_version == ver

    # Client cũ gửi giá trị của worker đã gỡ: ánh xạ sang worker mặc định thay vì báo lỗi
    for ver in ["v1", "v6", "v7"]:
        assert JobCreateRequest(**base, worker_version=ver).worker_version == "v8_vieneu"
    assert JobCreateRequest(**base, worker_version="vieneu").worker_version == "v8_vieneu"
    legacy = JobCreateRequest(**base, subtitle_mode="whisperx", multi_voice_mode="clone_actors", use_vocal_sep=True)
    assert (legacy.subtitle_mode, legacy.multi_voice_mode) == ("auto", "presets")

    # Invalid version should raise ValidationError
    with pytest.raises(ValidationError):
        JobCreateRequest(
            title="Test Movie",
            stremio_type="movie",
            stremio_id="tt1234567",
            video_url="http://example.com/video.mkv",
            worker_version="invalid_ver_xyz",  # type: ignore[arg-type]
        )
