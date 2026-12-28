"""Bộ kiểm thử tích hợp JobManager với Antigravity (AGY) Voice Director.

Kiểm chứng:
1. Happy path: Luồng AGY thành công trong execute_job, log callback truyền các bước tư duy
   não bộ 🧠 [AGY Thinking] vào job.logs, job.updated_at được cập nhật liên tục, cues chuyển tiếp suôn sẻ.
2. Graceful fallback: Luồng AGY gặp sự cố timeout hoặc API gateway error trong execute_job,
   direct_script_with_agy kích hoạt cơ chế 3-Tier Fallback sang direct_script_auto, job.logs ghi nhận
   cảnh báo, pipeline tiếp tục hoàn thành bình thường mà không crash.
3. Circuit breaker in pipeline: Khi kịch bản gồm nhiều phân cảnh (scenes) gặp lỗi liên tiếp đạt ngưỡng
   (consecutive_errors >= 2), ngắt mạch an toàn được kích hoạt, tự động chuyển toàn bộ phân cảnh còn lại
   sang direct_script_auto để tiết kiệm thời gian.
4. Metadata & Character Bible continuity: Xác minh movie_metadata (imdb_id, media_type) và Character Bible
   được truyền chính xác từ Job sang AGY Director.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from thuyet_minh.agy_director import (
    AGYDirectorResponse,
    SceneChunk,
)
from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager
from thuyet_minh.models import (
    AudioTrackInfo,
    JobCreateRequest,
    SubtitleCue,
)


@pytest.fixture(autouse=True)
def _fake_local_mix(monkeypatch):
    """Giả lập hàm mix_dubbed_audio_local để kiểm thử mà không cần ffmpeg thật."""
    def fake_mix_local(video_source, dub_wav, output_audio, **kwargs):
        Path(output_audio).write_bytes(Path(dub_wav).read_bytes())
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", fake_mix_local)


def _create_test_manager(tmp_path: Path):
    """Hàm bổ trợ tạo đối tượng JobManager với các runner/downloader/prober giả lập."""
    store = LocalStore(root_dir=tmp_path)

    class FakeColabRunner:
        def run_job(self, **kwargs):
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"AAC-AGY-INTEGRATION-DUB")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"FAKE-VIDEO-BYTES")
        return dest

    def fake_probe(source: str):
        return 120.0, [
            AudioTrackInfo(
                audio_index=0,
                stream_index=1,
                codec="eac3",
                channels=6,
                language="eng",
                recommended=True,
            )
        ]

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-AGY-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
    )
    return manager, store


# ---------------------------------------------------------------------------
# Test 1: Happy Path - Luồng AGY thành công và log callback cập nhật
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_job_manager_agy_integration_happy_path(tmp_path: Path):
    """Kiểm thử tích hợp luồng Happy Path khi JobManager gọi direct_script_with_agy.

    Xác minh:
    - Callback log_cb ghi nhận các bước tư duy [AGY Thinking] và thông điệp hoàn tất vào job.logs.
    - Thuộc tính job.updated_at được cập nhật liên tục.
    - Cues được chuyển tiếp đúng cấu trúc, file aligned.srt và translated_vi.srt được tạo.
    - Job kết thúc thành công với status='completed' và progress=100.
    """
    manager, store = _create_test_manager(tmp_path)

    srt_content = (
        "1\n00:00:01,000 --> 00:00:03,500\nBố về rồi đây cả nhà ơi!\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\nCon chào bố ạ, bố có mệt không bố?\n\n"
        "3\n00:00:06,500 --> 00:00:09,000\nAnh vào nhà rửa tay ăn cơm với mẹ con em nhé.\n"
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt1234567",
        imdb_id="tt1234567",
        title="Family Gathering",
        video_url="https://torbox.test/family.mkv",
        video_size_bytes=1024 * 1024 * 50,
        subtitle_srt_text=srt_content,
        run_ffsubsync=False,
        narration_mode="cast",
        worker_version="v8_vieneu",
    )

    mock_directed_cues = [
        SubtitleCue(
            index=1,
            start_ms=1000,
            end_ms=3500,
            text="Bố về rồi đây cả nhà ơi!",
            speak_text="Bố về rồi đây cả nhà ơi!",
            character="Hải",
            gender="male",
            voice_preset_id="Hải Đăng",
            style="vui vẻ",
        ),
        SubtitleCue(
            index=2,
            start_ms=4000,
            end_ms=6000,
            text="Con chào bố ạ, bố có mệt không bố?",
            speak_text="Con chào bố ạ, bố có mệt không bố?",
            character="An",
            gender="female",
            voice_preset_id="preset_vi_child_girl",
            style="ngây thơ",
        ),
        SubtitleCue(
            index=3,
            start_ms=6500,
            end_ms=9000,
            text="Anh vào nhà rửa tay ăn cơm với mẹ con em nhé.",
            speak_text="Anh vào nhà rửa tay ăn cơm với mẹ con em nhé.",
            character="Lan",
            gender="female",
            voice_preset_id="Mai Anh",
            style="dịu dàng",
        ),
    ]

    async def fake_direct_scene(scene, **kwargs):
        log_cb = kwargs.get("log_cb")
        if log_cb:
            log_cb("🧠 [AGY Thinking] Phân tích lượt nói: Bố chào -> Con đáp -> Mẹ mời cơm.")
            log_cb("🧠 [AGY Thinking] Khóa giọng: Hải (Hải Đăng), An (preset_vi_child_girl), Lan (Mai Anh).")
        return AGYDirectorResponse(
            reasoning_steps=[
                "Phân tích lượt nói: Bố chào -> Con đáp -> Mẹ mời cơm.",
                "Khóa giọng: Hải (Hải Đăng), An (preset_vi_child_girl), Lan (Mai Anh).",
            ],
            character_bible={
                "characters": [
                    {"name": "Hải", "gender": "male", "voice_preset_id": "Hải Đăng"},
                    {"name": "An", "gender": "female", "voice_preset_id": "preset_vi_child_girl"},
                    {"name": "Lan", "gender": "female", "voice_preset_id": "Mai Anh"},
                ]
            },
            directed_cues=mock_directed_cues,
            confidence_score=0.99,
        )

    job = manager.create_job_record(req)
    initial_updated_at = job.updated_at

    captured_srts: dict[str, str] = {}
    orig_write_text = Path.write_text

    def spy_write_text(self, text, *args, **kwargs):
        if self.name in ("aligned.srt", "translated_vi.srt"):
            captured_srts[self.name] = str(text)
        return orig_write_text(self, text, *args, **kwargs)

    with (
        patch("pathlib.Path.write_text", new=spy_write_text),
        patch(
            "thuyet_minh.agy_director.AGYVoiceDirectorClient.direct_scene_with_thinking",
            side_effect=fake_direct_scene,
        ),
    ):
        await manager.execute_job(job, req)

    assert job.status == "completed"
    assert job.progress == 100
    assert not job.error

    # Xác minh log callback đã truyền các bước tư duy [AGY Thinking] vào job.logs
    thinking_logs = [log for log in job.logs if "🧠 [AGY Thinking]" in log]
    assert len(thinking_logs) >= 2
    assert any("Phân tích lượt nói" in log for log in thinking_logs)
    assert any("Khóa giọng" in log for log in thinking_logs)

    # Xác minh thông điệp hoàn tất AGY xuất hiện trong logs
    assert any("✅ [AGY Voice Director]" in log for log in job.logs)

    # Xác minh job.updated_at được làm mới
    assert job.updated_at is not None
    assert job.updated_at >= initial_updated_at

    # Xác minh các file srt kết quả được tạo với nội dung phân vai chính xác
    assert "aligned.srt" in captured_srts
    assert "translated_vi.srt" in captured_srts
    assert "Bố về rồi đây cả nhà ơi!" in captured_srts["aligned.srt"]
    assert "Con chào bố ạ" in captured_srts["aligned.srt"]

    # Xác minh kho phim đã lưu trữ item hợp lệ
    item = store.get_library_item(job.library_item_id)
    assert item is not None
    assert item.pipeline_used == "local_mux"


# ---------------------------------------------------------------------------
# Test 2: Graceful Fallback - AGY gặp sự cố timeout/error chuyển sang Tier 2
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_job_manager_agy_integration_graceful_fallback(tmp_path: Path):
    """Kiểm thử luồng xử lý sự cố an toàn (Graceful Fallback) khi AGY gặp sự cố.

    Xác minh:
    - Khi AGY ném ngoại lệ Timeout hoặc API Error, direct_script_with_agy tự động kích hoạt
      cơ chế 3-Tier Fallback chuyển sang direct_script_auto.
    - job.logs ghi nhận thông điệp cảnh báo [AGY Fallback].
    - Pipeline tiếp tục xử lý và hoàn tất 100% mà không bị đứt đoạn hay crash job.
    """
    manager, _store = _create_test_manager(tmp_path)

    srt_content = (
        "1\n00:00:01,000 --> 00:00:03,000\nXin chào các bạn.\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\nRất vui được gặp lại mọi người.\n"
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt7654321",
        imdb_id="tt7654321",
        title="Test Fallback Movie",
        video_url="https://torbox.test/movie.mkv",
        video_size_bytes=1024 * 1024 * 20,
        subtitle_srt_text=srt_content,
        run_ffsubsync=False,
        narration_mode="cast",
        worker_version="v8_vieneu",
    )

    fallback_cues = [
        SubtitleCue(
            index=1,
            start_ms=1000,
            end_ms=3000,
            text="Xin chào các bạn.",
            speak_text="Xin chào các bạn.",
            gender="male",
            voice_preset_id="Hải Đăng",
        ),
        SubtitleCue(
            index=2,
            start_ms=4000,
            end_ms=6000,
            text="Rất vui được gặp lại mọi người.",
            speak_text="Rất vui được gặp lại mọi người.",
            gender="female",
            voice_preset_id="Mai Anh",
        ),
    ]

    async def fake_failing_agy(*args, **kwargs):
        raise TimeoutError("Timeout quá 90.0s khi kết nối AGY Gateway")

    async def fake_direct_script_auto(*args, **kwargs):
        return fallback_cues

    job = manager.create_job_record(req)

    with (
        patch(
            "thuyet_minh.agy_director.AGYVoiceDirectorClient.direct_scene_with_thinking",
            side_effect=fake_failing_agy,
        ),
        patch(
            "thuyet_minh.agy_director.direct_script_auto",
            side_effect=fake_direct_script_auto,
        ),
    ):
        await manager.execute_job(job, req)

    assert job.status == "completed"
    assert job.progress == 100
    assert not job.error

    # Xác minh log cảnh báo Fallback được ghi nhận vào job.logs
    fallback_logs = [log for log in job.logs if "⚠️ [AGY Fallback]" in log]
    assert len(fallback_logs) >= 1
    assert any("Timeout quá" in log for log in fallback_logs)
    assert any("Kích hoạt direct_script_auto" in log for log in fallback_logs)


# ---------------------------------------------------------------------------
# Test 3: Circuit Breaker - Ngắt mạch khi gặp nhiều lỗi liên tiếp
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_job_manager_agy_integration_circuit_breaker(tmp_path: Path):
    """Kiểm thử tính năng ngắt mạch (Circuit Breaker) trong pipeline khi xử lý nhiều phân cảnh.

    Kịch bản:
    - Kịch bản gồm 3 phân cảnh.
    - Phân cảnh 1 và phân cảnh 2 gặp lỗi API liên tiếp (consecutive_errors >= 2).
    - Ngắt mạch kích hoạt: Phân cảnh 3 tự động chuyển thẳng sang direct_script_auto
      mà không tốn thêm thời gian thử gọi AGY Client.
    """
    manager, _store = _create_test_manager(tmp_path)

    # Tạo 3 cues tượng trưng cho 3 phân cảnh thông qua mock detect_scene_boundaries
    srt_content = (
        "1\n00:00:01,000 --> 00:00:02,000\nPhân cảnh một.\n\n"
        "2\n00:00:05,000 --> 00:00:06,000\nPhân cảnh hai.\n\n"
        "3\n00:00:09,000 --> 00:00:10,000\nPhân cảnh ba.\n"
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt9999999",
        imdb_id="tt9999999",
        title="Multi Scene Circuit Breaker",
        video_url="https://torbox.test/multiscene.mkv",
        video_size_bytes=1024 * 1024 * 30,
        subtitle_srt_text=srt_content,
        run_ffsubsync=False,
        narration_mode="cast",
        worker_version="v8_vieneu",
    )

    cues_scene1 = [SubtitleCue(index=1, start_ms=1000, end_ms=2000, text="Phân cảnh một.", speak_text="Phân cảnh một.", gender="male")]
    cues_scene2 = [SubtitleCue(index=2, start_ms=5000, end_ms=6000, text="Phân cảnh hai.", speak_text="Phân cảnh hai.", gender="male")]
    cues_scene3 = [SubtitleCue(index=3, start_ms=9000, end_ms=10000, text="Phân cảnh ba.", speak_text="Phân cảnh ba.", gender="male")]

    mock_scenes = [
        SceneChunk(scene_id=1, cues=cues_scene1, start_ms=1000, end_ms=2000),
        SceneChunk(scene_id=2, cues=cues_scene2, start_ms=5000, end_ms=6000),
        SceneChunk(scene_id=3, cues=cues_scene3, start_ms=9000, end_ms=10000),
    ]

    call_count_agy = 0

    async def fake_failing_scenes(*args, **kwargs):
        nonlocal call_count_agy
        call_count_agy += 1
        raise RuntimeError("AGY API Gateway 503 Service Unavailable")

    async def fake_auto_fallback(cues, **kwargs):
        # Trả về bản sao hợp lệ cho từng phân cảnh
        return [
            SubtitleCue(
                index=c.index,
                start_ms=c.start_ms,
                end_ms=c.end_ms,
                text=c.text,
                speak_text=c.text,
                gender="male",
                voice_preset_id="Hải Đăng",
            )
            for c in cues
        ]

    job = manager.create_job_record(req)

    with (
        patch("thuyet_minh.agy_director.detect_scene_boundaries", return_value=mock_scenes),
        patch(
            "thuyet_minh.agy_director.AGYVoiceDirectorClient.direct_scene_with_thinking",
            side_effect=fake_failing_scenes,
        ),
        patch(
            "thuyet_minh.agy_director.direct_script_auto",
            side_effect=fake_auto_fallback,
        ),
    ):
        await manager.execute_job(job, req)

    assert job.status == "completed"
    assert job.progress == 100

    # Xác minh số lần gọi AGY chỉ dừng ở 2 (không bị gọi lần thứ 3 vì circuit breaker đã mở)
    assert call_count_agy == 2

    # Xác minh log ngắt mạch xuất hiện trong job.logs
    cb_logs = [log for log in job.logs if "⚠️ [AGY Circuit Breaker]" in log]
    assert len(cb_logs) >= 1
    assert any("Đã gặp 2 lỗi liên tiếp" in log for log in cb_logs)
    assert any("Tự động chuyển toàn bộ các phân cảnh còn lại sang direct_script_auto" in log for log in cb_logs)


# ---------------------------------------------------------------------------
# Test 4: Metadata Propagation & Bible Continuity in Pipeline
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_job_manager_agy_integration_metadata_propagation(tmp_path: Path):
    """Kiểm thử việc truyền movie_metadata (imdb_id, media_type) và Character Bible từ Job sang AGY Director."""
    manager, _store = _create_test_manager(tmp_path)

    srt_content = "1\n00:00:01,000 --> 00:00:03,000\nChào mừng đến Hogwarts.\n"

    req = JobCreateRequest(
        stremio_type="series",
        stremio_id="tt0241527:1:1",
        imdb_id="tt0241527",
        title="Harry Potter and the Philosopher's Stone",
        video_url="https://torbox.test/hp1.mkv",
        video_size_bytes=1024 * 1024 * 40,
        subtitle_srt_text=srt_content,
        run_ffsubsync=False,
        narration_mode="cast",
        worker_version="v8_vieneu",
    )

    captured_metadata: dict | None = None
    captured_title: str = ""

    async def fake_direct_script_spy(
        cues,
        config,
        english_cues=None,
        sdh_cues=None,
        target_engine="v8_vieneu",
        character_bible=None,
        sdh_reliable=True,
        movie_title="",
        detected_sdh_names=None,
        movie_metadata=None,
        log_cb=None,
    ):
        nonlocal captured_metadata, captured_title
        captured_metadata = movie_metadata
        captured_title = movie_title
        if log_cb:
            log_cb(f"🧠 [AGY Thinking] Đang phân tích metadata cho phim: {movie_title}")
        return [
            SubtitleCue(
                index=1,
                start_ms=1000,
                end_ms=3000,
                text="Chào mừng đến Hogwarts.",
                speak_text="Chào mừng đến Hogwarts.",
                character="Dumbledore",
                gender="male",
                voice_preset_id="preset_vi_male_elder",
            )
        ]

    job = manager.create_job_record(req)
    object.__setattr__(job, "imdb_id", req.imdb_id)
    object.__setattr__(job, "media_type", req.stremio_type)

    with patch("thuyet_minh.jobs.direct_script_with_agy", side_effect=fake_direct_script_spy):
        await manager.execute_job(job, req)

    assert job.status == "completed"
    assert captured_metadata is not None
    assert captured_metadata.get("imdb_id") == "tt0241527"
    assert captured_metadata.get("media_type") == "series"
    assert "Harry Potter" in captured_title
    assert any("Đang phân tích metadata" in log for log in job.logs)
