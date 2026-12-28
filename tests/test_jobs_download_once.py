"""Đợt 3: tải phim 1 lần dùng chung cho sub nhúng / sync / mux, và ưu tiên SDH nhúng."""

from __future__ import annotations

from pathlib import Path

import pytest

from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager
from thuyet_minh.models import (
    AudioTrackInfo,
    EmbeddedSubTrack,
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


def _sdh_text(n: int, names: tuple[str, ...]) -> str:
    blocks = []
    for i in range(n):
        name = names[i % len(names)]
        blocks.append(f"{i + 1}\n00:00:{i * 2 + 1:02d},000 --> 00:00:{i * 2 + 2:02d},500\n[{name}] Line {i}.\n")
    return "\n".join(blocks)


VIE = "\n".join(f"{i + 1}\n00:00:{i * 2 + 1:02d},000 --> 00:00:{i * 2 + 2:02d},500\nCâu {i}.\n" for i in range(3))


def _manager(store, events, *, download_failures: int = 0, sdh_embedded_text: str | None = None):
    calls = {"download": 0}

    class FakeColabRunner:
        def run_job(self, **kwargs):
            out: Path = kwargs["output_target"]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"AAC")
            return {"pipeline_used": "local_mux", "output": out}

    def fake_download(url, dest, expected_bytes=0, log_cb=None):
        calls["download"] += 1
        if calls["download"] <= download_failures:
            raise RuntimeError("link hết hạn")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO")
        return dest

    def fake_probe(source):
        return 60.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)]

    def fake_mux(video_source, dub_wav, output_mkv, **kwargs):
        events.append(("mux", str(video_source)))
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"MKV")
        return output_mkv

    def fake_sub_prober(source):
        return [
            EmbeddedSubTrack(sub_index=0, stream_index=2, codec="subrip", language="eng", title="English SDH", is_text=True, is_sdh=True),
            EmbeddedSubTrack(sub_index=1, stream_index=3, codec="subrip", language="eng", title="English", is_text=True),
        ]

    def fake_sub_extractor(source, sub_index, out_srt):
        events.append(("extract", str(source), sub_index))
        out_srt.parent.mkdir(parents=True, exist_ok=True)
        if sub_index == 0:
            out_srt.write_text(sdh_embedded_text or _sdh_text(20, ("MORTY", "RICK")), encoding="utf-8")
        else:
            out_srt.write_text(_sdh_text(20, ("x",)).replace("[x] ", ""), encoding="utf-8")
        return out_srt

    async def fake_sub_downloader(url):
        if "sdh" in url:
            return _sdh_text(20, ("MORTY", "RICK"))
        return VIE

    def fake_sub_aligner(video_source, srt_in, srt_out, work_dir, embedded_sub_track=None, ref_srt_path=None):
        events.append(("align", str(video_source), str(ref_srt_path or "")))
        srt_out.write_text(Path(srt_in).read_text(encoding="utf-8"), encoding="utf-8")
        return SyncReport(success=True, offset_seconds=0.0, framerate_scale=1.0, method="sub_to_sub")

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
    return manager, calls


def _req(**kw):
    base = {
        "stremio_type": "movie", "stremio_id": "tt0000001", "title": "Test", "video_url": "https://torbox.test/movie.mkv",
        "subtitle_mode": "auto", "multi_voice_mode": "single",
        "subtitle_candidates": [SubtitleCandidate(id="v1", lang="vie", url="https://sub.test/vie.srt", label="[vie] v")],
    }
    base.update(kw)
    return JobCreateRequest(**base)


@pytest.mark.asyncio
async def test_embedded_subs_read_from_single_local_download(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    events: list = []
    manager, calls = _manager(store, events)
    req = _req()
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed", job.logs[-3:]
    assert calls["download"] == 1  # 1 lần cho cả trích sub nhúng, sync và mux
    extract_sources = {e[1] for e in events if e[0] == "extract"}
    assert extract_sources and all(s.endswith("source_video.bin") for s in extract_sources)
    assert all(e[1].endswith("source_video.bin") for e in events if e[0] in ("align", "mux"))


@pytest.mark.asyncio
async def test_early_download_failure_falls_back_to_url_and_mux_retries(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    events: list = []
    manager, calls = _manager(store, events, download_failures=1)
    req = _req()
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed", job.logs[-3:]
    assert calls["download"] == 2  # lần đầu lỗi, bước mux tải lại
    assert any(e[0] == "extract" and e[1].startswith("https://") for e in events)
    assert any("Tải phim trước thất bại" in line for line in job.logs)


@pytest.mark.asyncio
async def test_prefers_embedded_sdh_when_quality_comparable(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    events: list = []
    manager, _ = _manager(store, events)
    req = _req(subtitle_candidates=[
        SubtitleCandidate(id="v1", lang="vie", url="https://sub.test/vie.srt", label="[vie] v"),
        SubtitleCandidate(id="s1", lang="eng", url="https://subsource.test/sdh.srt", label="[eng] subsource sdh"),
    ])
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed", job.logs[-3:]
    assert any("Dùng SDH nhúng" in line for line in job.logs)
    aligns = [e for e in events if e[0] == "align"]
    assert aligns and aligns[0][2].endswith("embedded_sdh.srt")  # mốc sub_to_sub là sub nhúng (Gotcha 6)


@pytest.mark.asyncio
async def test_keeps_external_sdh_when_embedded_much_poorer(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    events: list = []
    poor = _sdh_text(20, ("x",)).replace("[x] ", "")  # SDH nhúng không có tên người nói
    manager, _ = _manager(store, events, sdh_embedded_text=poor)
    req = _req(subtitle_candidates=[
        SubtitleCandidate(id="v1", lang="vie", url="https://sub.test/vie.srt", label="[vie] v"),
        SubtitleCandidate(id="s1", lang="eng", url="https://subsource.test/sdh.srt", label="[eng] subsource sdh"),
    ])
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed", job.logs[-3:]
    assert not any("Dùng SDH nhúng" in line for line in job.logs)
    assert any("mốc có tên nhân vật, 2 tên" in line for line in job.logs)


@pytest.mark.asyncio
async def test_failed_early_download_is_not_retried_before_mux(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    events: list = []
    manager, calls = _manager(store, events, download_failures=5)
    req = _req(subtitle_candidates=[
        SubtitleCandidate(id="v1", lang="vie", url="https://sub.test/vie.srt", label="[vie] v"),
        SubtitleCandidate(id="s1", lang="eng", url="https://subsource.test/sdh.srt", label="[eng] subsource sdh"),
    ])
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "failed"
    assert calls["download"] == 2  # 1 lần ở bước phụ đề + đúng 1 lần thử lại ở bước mux
    assert not any(e[0] == "extract" and e[2] == 0 and "embedded_sdh" in str(e) for e in events)


@pytest.mark.asyncio
async def test_invalid_placeholder_video_fails_immediately_without_url_fallback(tmp_path: Path):
    from thuyet_minh.colab_runner import InvalidSourceVideoError

    store = LocalStore(root_dir=tmp_path)
    events: list = []
    manager, calls = _manager(store, events)

    def placeholder_download(url, dest, expected_bytes=0, log_cb=None):
        calls["download"] += 1
        raise InvalidSourceVideoError("Nguồn TorBox/Debrid chưa cache xong (downloading_v3.mp4).")

    manager._video_downloader = placeholder_download
    req = _req()
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "failed"
    assert calls["download"] == 1  # dừng ngay, không fallback đọc URL hay thử lại ở mux
    assert "downloading_v3.mp4" in job.error
    assert not any(e[0] == "extract" for e in events)


@pytest.mark.asyncio
async def test_video_without_audio_track_fails_before_colab(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    events: list = []
    manager, _ = _manager(store, events)
    manager._media_prober = lambda src: (30.0, [])
    req = _req(subtitle_candidates=[SubtitleCandidate(id="v1", lang="vie", url="https://sub.test/vie.srt", label="[vie] v")])
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "failed"
    assert "không có track âm thanh" in job.error
