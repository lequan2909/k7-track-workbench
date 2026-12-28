"""Integration-style TDD tests at the JobManager boundary."""

from __future__ import annotations

from pathlib import Path

import pytest

from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager
from thuyet_minh.models import (
    AudioTrackInfo,
    JobCreateRequest,
    SubtitleCandidate,
    SyncReport,
)


@pytest.fixture(autouse=True)
def _fake_local_mix(monkeypatch):
    """Worker v8/v9 trả track giọng thuần rồi hòa âm local: giả lập ffmpeg (copy nguyên byte track giọng)."""

    def fake_mix_local(video_source, dub_wav, output_audio, **kwargs):
        Path(output_audio).write_bytes(Path(dub_wav).read_bytes())
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", fake_mix_local)


@pytest.mark.asyncio
async def test_job_manager_runs_colab_audio_only_muxes_locally_and_keeps_dub_audio(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    seen_colab_modes: list[str] = []
    seen_progress: list[int] = []

    class FakeColabRunner:
        def run_job(self, **kwargs):
            seen_colab_modes.append(kwargs["mode"])
            progress_cb = kwargs.get("progress_cb")
            if progress_cb:
                progress_cb(1, 2)
                seen_progress.append(manager.get_job(job.id).progress)
                progress_cb(2, 2)
                seen_progress.append(manager.get_job(job.id).progress)
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"AAC-DUB-TRACK")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"SOURCE-VIDEO")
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
        assert Path(dub_wav).read_bytes() == b"AAC-DUB-TRACK"
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt1375666",
        imdb_id="tt1375666",
        title="Inception",
        video_url="https://torbox.test/inception.mkv",
        video_size_bytes=5 * 1024**3,
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nXin chào!\n",
        run_ffsubsync=False,
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    assert job.progress == 100
    assert seen_colab_modes == ["audio_only"]
    assert any(30 < p < 85 for p in seen_progress)

    item = store.get_library_item(job.library_item_id)
    assert item is not None
    assert item.pipeline_used == "local_mux"
    assert item.dub_audio_path
    assert Path(item.dub_audio_path).is_file()
    assert Path(item.dub_audio_path).read_bytes() == b"AAC-DUB-TRACK"


@pytest.mark.asyncio
async def test_job_manager_auto_subtitle_mode_downloads_video_then_selects_and_syncs(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    events: list[str] = []

    class FakeColabRunner:
        def run_job(self, **kwargs):
            events.append("colab")
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"AAC-AUTO-DUB")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        events.append("download_video")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"LOCAL-VIDEO")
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

    def fake_sub_prober(source: str):
        return []

    async def fake_sub_downloader(url: str) -> str:
        if "ntg" in url:
            return "1\n00:00:01,000 --> 00:00:03,000\nXin chào NTG!\n"
        return "1\n00:00:01,000 --> 00:00:03,000\nXin chào BluRay!\n"

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        events.append("mux")
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-AUTO-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
        sub_prober=fake_sub_prober,
        sub_text_downloader=fake_sub_downloader,
    )

    req = JobCreateRequest(
        stremio_type="series",
        stremio_id="tt9561862:1:2",
        imdb_id="tt9561862",
        title="Three Robots",
        video_url="https://torbox.test/three_robots.mkv",
        video_filename="Love.Death.and.Robots.S01E02.1080p.NF.WEB-DL.x264-NTG.mkv",
        subtitle_mode="auto",
        subtitle_candidates=[
            SubtitleCandidate(id="1", lang="vie", url="https://sub.test/bluray.srt", label="[vie] BluRay"),
            SubtitleCandidate(id="2", lang="vie", url="https://sub.test/ntg.srt", label="[vie] WEB-DL NTG"),
        ],
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    assert "colab" in events
    assert "download_video" in events
    assert events[-1] == "mux"
    assert any("Zero-Click SubMaker" in line and "WEB-DL NTG" in line for line in job.logs)


@pytest.mark.asyncio
async def test_job_manager_falls_back_to_aac20_if_source_is_stereo(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    seen_runner_kwargs: dict = {}

    class FakeColabRunner:
        def run_job(self, **kwargs):
            seen_runner_kwargs.update(kwargs)
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"AAC-FALLBACK")
            return {"pipeline_used": "local_mux", "output": out_audio, "is_mixed": True}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO")
        return dest

    def fake_probe(source: str):
        # Stereo 2 channels
        return 60.0, [
            AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)
        ]

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt9999999",
        title="Stereo Fallback Movie",
        video_url="https://torbox.test/stereo.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nXin chào Stereo!\n",
        audio_output_format="eac3_51",
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    item = store.get_library_item(job.library_item_id)
    assert item is not None
    assert item.audio_output_format == "aac_20"
    assert item.mix_mode == "2.0_ducking"
    assert any("Tự động chuyển định dạng đầu ra sang AAC 2.0" in line for line in job.logs)


@pytest.mark.asyncio
async def test_job_manager_keeps_eac351_if_source_is_surround(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    seen_runner_kwargs: dict = {}

    class FakeColabRunner:
        def run_job(self, **kwargs):
            seen_runner_kwargs.update(kwargs)
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"EAC3-SURROUND")
            return {"pipeline_used": "local_mux", "output": out_audio, "is_mixed": True}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO")
        return dest

    def fake_probe(source: str):
        # 6 channels EAC3 5.1
        return 120.0, [
            AudioTrackInfo(audio_index=0, stream_index=1, codec="eac3", channels=6, language="eng", recommended=True)
        ]

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-51-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt8888888",
        title="Surround Movie",
        video_url="https://torbox.test/surround.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nXin chào 5.1!\n",
        audio_output_format="eac3_51",
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    item = store.get_library_item(job.library_item_id)
    assert item is not None
    assert item.audio_output_format == "eac3_51"
    assert item.mix_mode == "5.1_center_duck"


@pytest.mark.asyncio
async def test_job_manager_prefers_embedded_subs_and_filters_submaker_junk(tmp_path: Path):
    from thuyet_minh.models import EmbeddedSubTrack

    store = LocalStore(root_dir=tmp_path)
    events: list[str] = []

    class FakeColabRunner:
        def run_job(self, **kwargs):
            events.append("colab")
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"AAC-DUB")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO")
        return dest

    def fake_probe(source: str):
        return 120.0, [
            AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)
        ]

    # Video container has embedded English SDH and embedded English text
    def fake_sub_prober(source: str):
        return [
            EmbeddedSubTrack(sub_index=0, stream_index=2, codec="subrip", language="eng", title="English SDH", is_text=True, is_sdh=True),
            EmbeddedSubTrack(sub_index=1, stream_index=3, codec="subrip", language="eng", title="English", is_text=True, is_sdh=False),
        ]

    def fake_sub_extractor(source: str, sub_index: int, out_srt: Path):
        events.append(f"extract_embedded_{sub_index}")
        out_srt.parent.mkdir(parents=True, exist_ok=True)
        if sub_index == 0:
            out_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\n[Morty]: Oh man!\n", encoding="utf-8")
        else:
            out_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nOh man!\n", encoding="utf-8")
        return out_srt

    sub_download_urls_called: list[str] = []

    async def fake_sub_downloader(url: str) -> str:
        sub_download_urls_called.append(url)
        if "junk" in url:
            return "1\n00:00:01,000 --> 00:00:04,000\nSubtitle Problem Detected\n\n2\n00:00:04,500 --> 00:00:07,500\nAn unexpected error occurred\n"
        return "1\n00:00:01,000 --> 00:00:03,000\nTrời ơi Rick!\n"

    def fake_sub_aligner(video_source, srt_in, srt_out, work_dir, embedded_sub_track=None):
        events.append("align_ffsubsync")
        # Mặc định allow_embedded_sub_sync=False: không lấy track sub nhúng trong .mkv làm mốc nữa
        assert embedded_sub_track is None
        srt_out.write_text(Path(srt_in).read_text(encoding="utf-8"), encoding="utf-8")
        return SyncReport(success=True, offset_seconds=0.0, framerate_scale=1.0, method="local_full_split")

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        events.append("mux")
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-MKV")
        return output_mkv


    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
        sub_prober=fake_sub_prober,
        sub_extractor=fake_sub_extractor,
        sub_text_downloader=fake_sub_downloader,
        sub_aligner=fake_sub_aligner,
    )

    req = JobCreateRequest(
        stremio_type="series",
        stremio_id="tt2861424:5:9",
        title="Rick and Morty S05E09",
        video_url="https://torbox.test/rick_and_morty.mkv",
        subtitle_mode="auto",
        subtitle_candidates=[
            SubtitleCandidate(id="6986008", lang="vie", url="https://sub.test/junk.srt", label="[vie] Junk Candidate"),
            SubtitleCandidate(id="7121395", lang="vie", url="https://sub.test/valid.srt", label="[vie] Valid Candidate"),
        ],
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    # Extracted embedded SDH and Eng from container
    assert "extract_embedded_0" in events
    assert "extract_embedded_1" in events
    # Skipped junk candidate and picked valid candidate
    assert "https://sub.test/junk.srt" in sub_download_urls_called
    assert "https://sub.test/valid.srt" in sub_download_urls_called
    assert any("Bỏ qua sub Việt rác/hỏng" in line and "Junk Candidate" in line for line in job.logs)
    assert any("Zero-Click SubMaker" in line and "Valid Candidate" in line for line in job.logs)
    # Required ffsubsync was executed against embedded reference
    assert "align_ffsubsync" in events


@pytest.mark.asyncio
async def test_job_manager_runs_vieneu_single_session_without_splitting(monkeypatch, tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    sessions_opened: list[str] = []
    seen_colab_modes: list[str] = []

    def fake_mix_local(video_source, dub_wav, output_audio, **kwargs):
        Path(output_audio).write_bytes(b"MIXED-EAC3-51")
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", fake_mix_local)

    class FakeColabRunner:
        def __init__(self, session: str):
            self.session = session

        def run_job(self, **kwargs):
            seen_colab_modes.append(kwargs["mode"])
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"FLAC-VIENEU-DUB")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"SOURCE-VIDEO")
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

    def fake_colab_factory(cfg, work_dir, session):
        sessions_opened.append(session)
        return FakeColabRunner(session)

    def fake_mux_copy(video_source, audio_source, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-VIENEU-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=fake_colab_factory,
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer_copy=fake_mux_copy,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt9561862",
        imdb_id="tt9561862",
        title="Three Robots",
        video_url="https://torbox.test/three_robots.mkv",
        video_size_bytes=300 * 1024**2,
        subtitle_srt_text=(
            "1\n00:00:01,000 --> 00:00:03,000\nXin chào!\n\n"
            "2\n00:00:04,000 --> 00:00:06,000\nChúng ta đi đâu?\n\n"
            "3\n00:00:07,000 --> 00:00:09,000\nĐi lối này.\n\n"
            "4\n00:00:10,000 --> 00:00:12,000\nĐi thôi nào!\n\n"
            "5\n00:00:13,000 --> 00:00:15,000\nĐược rồi.\n"
        ),
        run_ffsubsync=False,
        worker_version="v8_vieneu",
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    assert job.progress == 100
    # Crucial assertion: Exactly 1 single Colab session was opened (no _p1 and no _p2)
    assert len(sessions_opened) == 1
    assert sessions_opened[0] == job.colab_session
    assert "_p1" not in sessions_opened[0]
    assert "_p2" not in sessions_opened[0]
    assert any("[Pipeline v8 VieNeu] Bắt đầu tổng hợp toàn bộ 5 câu thoại trên 1 phiên Colab duy nhất" in line for line in job.logs)


@pytest.mark.asyncio
async def test_job_manager_runs_v8_dynamic_single_session(monkeypatch, tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    sessions_opened: list[str] = []
    seen_colab_workers: list[str] = []

    def fake_mix_local(video_source, dub_wav, output_audio, **kwargs):
        Path(output_audio).write_bytes(b"MIXED-EAC3-51")
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", fake_mix_local)

    class FakeColabRunner:
        def __init__(self, session: str):
            self.session = session

        def run_job(self, **kwargs):
            seen_colab_workers.append(kwargs.get("worker_version", ""))
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"FLAC-DYNAMIC-DUB")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"SOURCE-VIDEO")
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

    def fake_colab_factory(cfg, work_dir, session):
        sessions_opened.append(session)
        return FakeColabRunner(session)

    def fake_mux_copy(video_source, audio_source, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-DYNAMIC-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=fake_colab_factory,
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer_copy=fake_mux_copy,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt9561862",
        imdb_id="tt9561862",
        title="Three Robots Dynamic",
        video_url="https://torbox.test/three_robots.mkv",
        video_size_bytes=300 * 1024**2,
        subtitle_srt_text=(
            "1\n00:00:01,000 --> 00:00:03,000\nXin chào!\n\n"
            "2\n00:00:04,000 --> 00:00:06,000\nChúng ta đi đâu?\n\n"
            "3\n00:00:07,000 --> 00:00:09,000\nĐi lối này.\n\n"
            "4\n00:00:10,000 --> 00:00:12,000\nĐi thôi nào!\n\n"
            "5\n00:00:13,000 --> 00:00:15,000\nĐược rồi.\n"
        ),
        run_ffsubsync=False,
        worker_version="v8_dynamic",
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    assert job.progress == 100
    assert len(sessions_opened) == 1
    assert sessions_opened[0] == job.colab_session
    assert seen_colab_workers == ["v8_dynamic"]
    assert any("[Pipeline v8 Dynamic VieNeu] Bắt đầu tổng hợp toàn bộ 5 câu thoại trên 1 phiên Colab duy nhất" in line for line in job.logs)



@pytest.mark.asyncio
async def test_job_manager_skips_opensubtitles_limit_reached_and_picks_next_candidate(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    events: list[str] = []

    class FakeColabRunner:
        def run_job(self, **kwargs):
            events.append("colab")
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"AAC-AUTO-DUB")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"LOCAL-VIDEO")
        return dest

    def fake_probe(source: str):
        return 120.0, [
            AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)
        ]

    def fake_sub_prober(source: str):
        return []

    sub_download_urls_called: list[str] = []

    async def fake_sub_downloader(url: str) -> str:
        sub_download_urls_called.append(url)
        if "limit_reached" in url:
            return (
                "1\n00:00:00,000 --> 04:00:00,000\n"
                "OpenSubtitles daily download limit reached\n"
                "You have downloaded your allowed 20 subtitles for 24h.\n\n"
                "2\n04:00:01,000 --> 04:00:02,500\n"
                "This informational subtitle was generated by the addon.\n"
            )
        return "1\n00:00:01,000 --> 00:00:03,000\nChào mừng bạn đến với SubSource!\n"

    def fake_sub_aligner(video_source, srt_in, srt_out, work_dir, embedded_sub_track=None):
        srt_out.write_text(Path(srt_in).read_text(encoding="utf-8"), encoding="utf-8")
        return SyncReport(success=True, offset_seconds=0.0, framerate_scale=1.0, method="local_split")

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-MKV")
        return output_mkv


    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
        sub_prober=fake_sub_prober,
        sub_text_downloader=fake_sub_downloader,
        sub_aligner=fake_sub_aligner,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt37675123",
        title="Allen",
        video_url="https://torbox.test/allen.mkv",
        subtitle_mode="auto",
        subtitle_candidates=[
            SubtitleCandidate(id="13040299", lang="vie", url="https://sub.test/limit_reached.srt", label="[vie] OpenSubtitles Limit"),
            SubtitleCandidate(id="subsource_10284563", lang="vie", url="https://sub.test/subsource.srt", label="[vie] SubSource Valid"),
        ],
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    assert "https://sub.test/limit_reached.srt" in sub_download_urls_called
    assert "https://sub.test/subsource.srt" in sub_download_urls_called
    # Verified: skipped limit reached candidate, picked SubSource
    assert any("Bỏ qua sub Việt rác/hỏng" in line and "OpenSubtitles Limit" in line for line in job.logs)
    assert any("Zero-Click SubMaker" in line and "SubSource Valid" in line for line in job.logs)


@pytest.mark.asyncio
async def test_job_manager_picks_sdh_with_character_tags_and_stops_early(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)

    class FakeColabRunner:
        def run_job(self, **kwargs):
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"AAC-AUTO-DUB")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"LOCAL-VIDEO")
        return dest

    def fake_probe(source: str):
        return 120.0, [
            AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)
        ]

    def fake_sub_prober(source: str):
        return []

    sub_download_urls_called: list[str] = []

    # Tạo nội dung SDH giả lập có 20 mốc gắn tag tên nhân vật
    rich_sdh_cues = []
    for i in range(1, 21):
        char = "COBB" if i % 2 == 1 else "ARTHUR"
        st = f"00:{i:02d}:00,000"
        et = f"00:{i:02d}:02,000"
        rich_sdh_cues.append(f"{i}\n{st} --> {et}\n[{char}]: Câu thoại số {i} trong phim.\n")
    rich_sdh_text = "\n".join(rich_sdh_cues)

    async def fake_sub_downloader(url: str) -> str:
        sub_download_urls_called.append(url)
        if "vietnamese" in url:
            return "1\n00:00:01,000 --> 00:00:03,000\nLời thoại tiếng Việt chuẩn.\n"
        if "plain_eng" in url:
            return "1\n00:00:01,000 --> 00:00:03,000\nJust normal English dialogue without tags.\n"
        if "rich_sdh" in url:
            return rich_sdh_text
        if "extra_third" in url:
            return "1\n00:00:01,000 --> 00:00:03,000\nShould not be downloaded.\n"
        return "1\n00:00:01,000 --> 00:00:03,000\nUnknown sub\n"

    def fake_sub_aligner(video_source, srt_in, srt_out, work_dir, embedded_sub_track=None, ref_srt_path=None):
        srt_out.write_text(Path(srt_in).read_text(encoding="utf-8"), encoding="utf-8")
        return SyncReport(success=True, offset_seconds=0.0, framerate_scale=1.0, method="sub_to_sub")

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-MKV")
        return output_mkv


    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
        sub_prober=fake_sub_prober,
        sub_text_downloader=fake_sub_downloader,
        sub_aligner=fake_sub_aligner,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt1375666",
        title="Inception",
        video_url="https://torbox.test/inception.mkv",
        subtitle_mode="auto",
        subtitle_candidates=[
            SubtitleCandidate(id="subsource_vie", lang="vie", url="https://sub.test/vietnamese.srt", label="[vie] SubSource"),
            # Candidate 1: cùng nguồn SubSource, có nhãn SDH nhưng ruột không có tag nhân vật
            SubtitleCandidate(id="subsource_plain_sdh", lang="eng", url="https://sub.test/plain_eng.srt", label="[eng] SubSource Plain SDH"),
            # Candidate 2: cùng nguồn SubSource, có 20 tag nhân vật (đạt chuẩn xịn >= 15)
            SubtitleCandidate(id="subsource_rich_sdh", lang="eng", url="https://sub.test/rich_sdh.srt", label="[eng] SubSource Rich SDH"),
            # Candidate 3: không bao giờ được gọi tới vì Candidate 2 đã dừng sớm
            SubtitleCandidate(id="subsource_extra_third", lang="eng", url="https://sub.test/extra_third.srt", label="[eng] SubSource Extra Third"),
        ],
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    # Candidate 1 và 2 được gọi, nhưng Candidate 3 KHÔNG được gọi
    assert "https://sub.test/plain_eng.srt" in sub_download_urls_called
    assert "https://sub.test/rich_sdh.srt" in sub_download_urls_called
    assert "https://sub.test/extra_third.srt" not in sub_download_urls_called

    # Kiểm tra log ghi nhận mốc có tên nhân vật
    assert any("20 mốc có tên nhân vật" in line for line in job.logs)


@pytest.mark.asyncio
async def test_job_manager_falls_back_to_imdb_search_when_hash_candidates_have_no_character_tags(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    cfg = store._load_config()
    cfg.submaker_url = "https://submaker.test"
    store.save_config(cfg)

    class FakeColabRunner:
        def run_job(self, **kwargs):
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"AAC-AUTO-DUB")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"LOCAL-VIDEO")
        return dest

    def fake_probe(source: str):
        return 120.0, [
            AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)
        ]

    def fake_sub_prober(source: str):
        return []

    rich_sdh_cues = []
    for i in range(1, 21):
        char = "AANG" if i % 2 == 1 else "GYATSO"
        rich_sdh_cues.append(f"{i}\n00:{i:02d}:00,000 --> 00:{i:02d}:02,000\n[{char}]: Thoại số {i}.\n")
    rich_sdh_text = "\n".join(rich_sdh_cues)

    sub_download_urls_called: list[str] = []

    async def fake_sub_downloader(url: str) -> str:
        sub_download_urls_called.append(url)
        if "vietnamese" in url:
            return "1\n00:00:01,000 --> 00:00:03,000\nLời thoại tiếng Việt.\n"
        if "plain_hash_sdh" in url:
            return "1\n00:00:01,000 --> 00:00:03,000\nPlain English dialogue from hash.\n"
        if "rich_imdb_sdh" in url:
            return rich_sdh_text
        return "1\n00:00:01,000 --> 00:00:03,000\nUnknown\n"

    async def fake_sub_fetcher(addon_url: str, media_type: str, item_id: str, **kwargs):
        # Trả về danh sách phụ đề theo IMDb ID thuần túy (có chứa bản rich SDH)
        return [
            SubtitleCandidate(id="subsource_rich_imdb", lang="eng", url="https://sub.test/rich_imdb_sdh.srt", label="[eng] SubSource Rich IMDb SDH"),
        ]

    def fake_sub_aligner(video_source, srt_in, srt_out, work_dir, embedded_sub_track=None, ref_srt_path=None):
        srt_out.write_text(Path(srt_in).read_text(encoding="utf-8"), encoding="utf-8")
        return SyncReport(success=True, offset_seconds=0.0, framerate_scale=1.0, method="sub_to_sub")

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-MKV")
        return output_mkv


    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
        sub_prober=fake_sub_prober,
        sub_text_downloader=fake_sub_downloader,
        sub_aligner=fake_sub_aligner,
        sub_fetcher=fake_sub_fetcher,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt18259538",
        title="Avatar Aang",
        video_url="https://torbox.test/aang.mkv",
        subtitle_mode="auto",
        subtitle_candidates=[
            SubtitleCandidate(id="subsource_vie", lang="vie", url="https://sub.test/vietnamese.srt", label="[vie] SubSource"),
            # Ban đầu theo hash chỉ có bản plain (0 tag tên)
            SubtitleCandidate(id="subsource_plain_hash", lang="eng", url="https://sub.test/plain_hash_sdh.srt", label="[eng] SubSource Plain Hash"),
        ],
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    # Phải gọi URL của bản mở rộng IMDb SDH
    assert "https://sub.test/rich_imdb_sdh.srt" in sub_download_urls_called
    # Đã bốc trúng bản 20 mốc có tên nhân vật
    assert any("20 mốc có tên nhân vật" in line for line in job.logs)


@pytest.mark.asyncio
async def test_job_manager_never_uses_external_sub_as_reference_for_sub_to_sub(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    align_calls: list[dict] = []

    class FakeColabRunner:
        def run_job(self, **kwargs):
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"AAC")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO")
        return dest

    def fake_probe(source: str):
        return 60.0, [
            AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)
        ]

    def fake_sub_prober(source: str):
        # Video has NO embedded subtitles!
        return []

    async def fake_sub_downloader(url: str) -> str:
        if "vietnamese" in url:
            return "1\n00:00:14,000 --> 00:00:16,000\nChào em.\n"
        if "sdh" in url:
            return "1\n00:00:32,000 --> 00:00:34,000\nTOM: Hi there.\n"
        return "1\n00:00:01,000 --> 00:00:03,000\nUnknown\n"

    def fake_sub_aligner(video_source, srt_in, srt_out, work_dir, embedded_sub_track=None, ref_srt_path=None):
        align_calls.append({
            "video_source": str(video_source),
            "srt_in": str(srt_in),
            "srt_out": str(srt_out),
            "ref_srt_path": str(ref_srt_path) if ref_srt_path else None,
        })
        srt_out.write_text(Path(srt_in).read_text(encoding="utf-8"), encoding="utf-8")
        return SyncReport(success=True, offset_seconds=0.0, framerate_scale=1.0, method="sub_to_sub" if ref_srt_path else "local_full")

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
        sub_prober=fake_sub_prober,
        sub_text_downloader=fake_sub_downloader,
        sub_aligner=fake_sub_aligner,
    )

    req = JobCreateRequest(
        stremio_type="series",
        stremio_id="tt8708280:1:1",
        title="State of the Union S01E01",
        video_url="https://torbox.test/sotu.mkv",
        subtitle_mode="auto",
        subtitle_candidates=[
            SubtitleCandidate(id="sub_vie", lang="vie", url="https://sub.test/vietnamese.srt", label="[vie] SubSource"),
            SubtitleCandidate(id="sub_sdh", lang="eng", url="https://sub.test/sdh.srt", label="[eng] SubSource SDH"),
        ],
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    # Call 1: Aligning Vietnamese subtitle against video audio -> ref_srt_path MUST be None!
    assert len(align_calls) >= 1
    first_call = align_calls[0]
    assert first_call["ref_srt_path"] is None, "External SDH must NEVER be used as ref_srt_path for sub_to_sub!"

    # Call 2: Reverse alignment of external SDH against aligned Vietnamese sub
    if len(align_calls) >= 2:
        second_call = align_calls[1]
        assert "aligned.srt" in second_call["ref_srt_path"]
        assert "ref_sdh.srt" in second_call["srt_in"]


# ===========================================================================
# Milestone M3: Anti-Collision Timeline & Pipeline Integration Tests
# ===========================================================================


@pytest.mark.asyncio
async def test_job_manager_integrates_merge_rapid_dialogue_cues(tmp_path: Path):
    """Xác nhận JobManager tự động gom các câu ngắn liên tiếp (gap <= 300ms) của cùng nhân vật."""
    store = LocalStore(root_dir=tmp_path)
    seen_colab_cues = []

    class FakeColabRunner:
        def run_job(self, **kwargs):
            seen_colab_cues.extend(kwargs.get("cues", []))
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"FLAC-MERGED-DUB")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO")
        return dest

    def fake_probe(source: str):
        return 60.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)]

    def fake_mux_copy(video_source, audio_source, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-MKV")
        return output_mkv

    def fake_sub_aligner(video_src, srt_in, srt_out, work_dir, **kw):
        srt_out.write_text(srt_in.read_text(encoding="utf-8"), encoding="utf-8")
        return SyncReport(success=True, method="mock_test")

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer_copy=fake_mux_copy,
        sub_aligner=fake_sub_aligner,
    )

    # 4 câu thoại: Câu 1 & 2 cùng COBB (gap 150ms -> gom), Câu 3 & 4 cùng ARTHUR (gap 100ms -> gom)
    sub_text = (
        "1\n00:00:01,000 --> 00:00:02,500\nCOBB: Chờ đã.\n\n"
        "2\n00:00:02,650 --> 00:00:04,000\nCOBB: Đừng đi lối đó.\n\n"
        "3\n00:00:04,200 --> 00:00:05,500\nARTHUR: Tại sao?\n\n"
        "4\n00:00:05,600 --> 00:00:07,000\nARTHUR: Có bẫy à?\n"
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt1375666",
        title="Inception Rapid Dialogue",
        video_url="https://torbox.test/inception.mkv",
        subtitle_srt_text=sub_text,
        run_ffsubsync=False,
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    # Kiểm tra log gom câu âm học
    assert any("Acoustic Preprocessing" in line and "Đã gom 2 câu thoại ngắn liên tiếp" in line for line in job.logs)
    # Xác nhận chỉ còn đúng 2 câu gửi sang Colab
    assert len(seen_colab_cues) == 2
    assert "Chờ đã. Đừng đi lối đó." in seen_colab_cues[0].text
    assert "Tại sao? Có bẫy à?" in seen_colab_cues[1].text


@pytest.mark.asyncio
async def test_job_manager_executes_true_51_center_ducking_with_correct_parameters(monkeypatch, tmp_path: Path):
    """Xác nhận True 5.1 Center Ducking được gọi với đúng base_channels=6 và ducking_volume=0.40 (-8dB)."""
    store = LocalStore(root_dir=tmp_path)
    mixing_kwargs = {}

    def spy_mix_local(video_source, dub_wav, output_audio, **kwargs):
        mixing_kwargs.update(kwargs)
        mixing_kwargs["video_source"] = str(video_source)
        mixing_kwargs["dub_wav"] = str(dub_wav)
        Path(output_audio).write_bytes(b"EAC3-51-DUCKED")
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", spy_mix_local)

    class FakeColabRunner:
        def run_job(self, **kwargs):
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"RAW-VOICE-FLAC")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"SOURCE-VIDEO-51")
        return dest

    def fake_probe(source: str):
        # 6 kênh 5.1 surround
        return 120.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="eac3", channels=6, language="eng", recommended=True)]

    def fake_mux_copy(video_source, audio_source, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-51-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer_copy=fake_mux_copy,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt1375666",
        title="Inception 5.1 Center Ducking",
        video_url="https://torbox.test/inception_51.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nThoại kênh trung tâm.\n",
        audio_output_format="eac3_51",
        run_ffsubsync=False,
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    # Kiểm tra các tham số truyền vào hàm hòa âm 5.1 Center Ducking
    assert mixing_kwargs["base_channels"] == 6
    assert mixing_kwargs["audio_output_format"] == "eac3_51"
    assert mixing_kwargs["ducking_volume"] == pytest.approx(0.40, abs=1e-2)  # Chuẩn -8dB
    assert "Dolby 5.1" in mixing_kwargs.get("audio_track_title", "")

    item = store.get_library_item(job.library_item_id)
    assert item is not None
    assert item.mix_mode == "5.1_center_duck"
    assert item.audio_output_format == "eac3_51"


@pytest.mark.asyncio
async def test_job_manager_uses_instant_mux_copy_when_audio_is_premixed(monkeypatch, tmp_path: Path):
    """Xác nhận khi âm thanh đã được hòa âm xong (is_mixed=True), pipeline gọi Instant Mux (-c copy)."""
    store = LocalStore(root_dir=tmp_path)
    mux_copy_called = []

    def fake_mix_local(video_source, dub_wav, output_audio, **kwargs):
        Path(output_audio).write_bytes(b"PREMIXED-AUDIO")
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", fake_mix_local)

    class FakeColabRunner:
        def run_job(self, **kwargs):
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"VOICE-TRACK")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"SOURCE-VIDEO")
        return dest

    def fake_probe(source: str):
        return 60.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)]

    def fake_mux_copy(video_source, audio_source, output_mkv, **kwargs):
        mux_copy_called.append({"video": str(video_source), "audio": str(audio_source)})
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"INSTANT-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer_copy=fake_mux_copy,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt1111111",
        title="Instant Mux Movie",
        video_url="https://torbox.test/movie.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nKiểm tra instant mux.\n",
        run_ffsubsync=False,
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    assert len(mux_copy_called) == 1
    assert any("Instant Mux" in line and "trong 2 giây" in line for line in job.logs)


@pytest.mark.asyncio
async def test_job_manager_always_stops_colab_session_in_finally_on_failure(monkeypatch, tmp_path: Path):
    """Xác nhận khi pipeline gặp sự cố ngoại lệ, colab stop bắt buộc được gọi trong khối finally."""
    store = LocalStore(root_dir=tmp_path)
    stopped_sessions = []

    class FakeColabRunnerWithSession:
        def __init__(self, session: str):
            self.session = session

        def stop_session(self):
            stopped_sessions.append(self.session)

        def run_job(self, **kwargs):
            # Cố tình ném ngoại lệ mô phỏng lỗi OOM trên GPU
            raise RuntimeError("Colab T4 CUDA Out of Memory Exception!")

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO")
        return dest

    def fake_probe(source: str):
        return 60.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)]

    def fake_factory(cfg, work_dir, session):
        return FakeColabRunnerWithSession(session)

    manager = JobManager(
        store,
        colab_runner_factory=fake_factory,
        video_downloader=fake_download,
        media_prober=fake_probe,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt2222222",
        title="Colab Error Movie",
        video_url="https://torbox.test/error.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nSẽ gặp lỗi.\n",
        run_ffsubsync=False,
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    # Job phải ở trạng thái thất bại và có thông báo lỗi
    assert job.status == "failed"
    assert "CUDA Out of Memory" in (job.error or "")

    # Khẳng định then chốt: stop_session bắt buộc đã được gọi trong finally
    assert len(stopped_sessions) >= 1
    assert stopped_sessions[0] == job.colab_session


@pytest.mark.asyncio
async def test_embedded_sdh_anchor_not_overwritten_by_external_whisper(monkeypatch, tmp_path: Path):
    """Khi container đã có SDH nhúng chuẩn, không được chạy Whisper lên ref_sdh.srt tải ngoài để ghi đè mốc."""
    from thuyet_minh.models import EmbeddedSubTrack

    store = LocalStore(root_dir=tmp_path)
    whisper_called = False

    def fake_whisper(*args, **kwargs):
        nonlocal whisper_called
        whisper_called = True
        raise AssertionError("Không được chạy Whisper ghi đè khi đã có embedded SDH chuẩn")

    monkeypatch.setattr("thuyet_minh.jobs.anchor_sync_with_whisper", fake_whisper)

    class FakeColabRunner:
        def stop_session(self):
            return None

        def run_job(self, **kwargs):
            out_audio: Path = kwargs["output_target"]
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(b"FLAC-OK")
            return {"pipeline_used": "local_mux", "output": out_audio}

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO")
        return dest

    def fake_probe(source: str):
        return 120.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="eac3", channels=6, language="eng", recommended=True)]

    def fake_sub_prober(source: str):
        return [
            EmbeddedSubTrack(
                sub_index=0, stream_index=2, codec="subrip", language="eng", title="SDH", is_text=True, is_sdh=True
            )
        ]

    def _fmt_ts(sec: int) -> str:
        return f"00:{sec // 60:02d}:{sec % 60:02d},000"

    def fake_sub_extractor(source: str, sub_index: int, out_srt: Path):
        out_srt.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for idx in range(1, 20):
            st = idx * 4
            lines.append(f"{idx}\n{_fmt_ts(st)} --> {_fmt_ts(st + 2)}\n[Alice]: Embedded line {idx}.\n")
        out_srt.write_text("\n".join(lines), encoding="utf-8")
        return out_srt

    async def fake_sub_downloader(url: str) -> str:
        if "sdh" in url:
            lines = []
            for idx in range(1, 20):
                # Bản tải ngoài cố tình lệch +10s so với phim
                st = idx * 4 + 10
                lines.append(f"{idx}\n{_fmt_ts(st)} --> {_fmt_ts(st + 2)}\n[Alice]: External line {idx}.\n")
            return "\n".join(lines)
        lines = []
        for idx in range(1, 20):
            st = idx * 4
            lines.append(f"{idx}\n{_fmt_ts(st)} --> {_fmt_ts(st + 2)}\nCâu thoại tiếng Việt {idx}.\n")
        return "\n".join(lines)

    seen_ref_paths: list[str] = []

    def fake_sub_aligner(video_source, srt_in, srt_out, work_dir, embedded_sub_track=None, ref_srt_path=None):
        if ref_srt_path is not None:
            seen_ref_paths.append(Path(ref_srt_path).name)
        srt_out.write_text(Path(srt_in).read_text(encoding="utf-8"), encoding="utf-8")
        return SyncReport(success=True, offset_seconds=0.0, framerate_scale=1.0, method="sub_to_sub")

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL-MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(),
        video_downloader=fake_download,
        media_prober=fake_probe,
        muxer=fake_mux,
        muxer_copy=fake_mux,
        sub_prober=fake_sub_prober,
        sub_extractor=fake_sub_extractor,
        sub_text_downloader=fake_sub_downloader,
        sub_aligner=fake_sub_aligner,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt2321555",
        title="Embedded SDH Anchor Test",
        video_url="https://torbox.test/cat.mkv",
        subtitle_mode="auto",
        subtitle_candidates=[
            SubtitleCandidate(id="vie1", lang="vie", url="https://sub.test/vie.srt", label="[vie] SubDL"),
            SubtitleCandidate(id="sdh1", lang="eng", url="https://sub.test/sdh.srt", label="[eng] SDH"),
        ],
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    assert whisper_called is False
    assert "embedded_sdh.srt" in seen_ref_paths
    assert any("Embedded Anchor" in line and "embedded_sdh.srt" in line for line in job.logs)
















