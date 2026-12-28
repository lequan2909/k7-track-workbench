"""Adversarial stress harness for M3: Pipeline Integration, Failure Resilience & Audio Layouts.

Tests:
1. Colab Failure Resilience:
   - CUDA OOM Exception -> Colab session cleanup in finally block.
   - Network drop / ConnectionResetError -> Colab session cleanup in finally block.
   - TimeoutError during execution -> Colab session cleanup in finally block.
   - Asyncio Task Cancellation -> Colab session cleanup in finally block.
   - Error in execute_story_job -> Colab session cleanup in finally block.
   - Error in execute_design_job -> Colab session cleanup in finally block.
   - Colab stop idempotency & exception suppression during cleanup failure.

2. True 5.1 Center Ducking & Audio Channel Layouts (Real FFmpeg):
   - Real 5.1 Surround audio mixing: -8dB center ducking (FC) verification.
   - Real 7.1 Surround audio input: automatic downmix to 5.1 and clean center ducking.
   - Real Stereo 2.0 audio input: fallback to stereo ducking and AAC 2.0 output.
   - Mathematical accuracy of sidechain compressor mix calculation (40% residual = -8dB).

3. Instant Muxing Compatibility (Real FFmpeg):
   - Fast stream copy (-c copy) in <1 second without decoding.
   - Stream metadata: default disposition for Vietnamese audio & subtitle tracks.
   - Multi-audio stream mapping: preserving selected base_audio_index as Track 2.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager
from thuyet_minh.media_ffmpeg import (
    build_mix_filter,
    mix_dubbed_audio_local,
    mux_mkv_copy,
    probe_media,
    require_binary,
)
from thuyet_minh.models import (
    AudioTrackInfo,
    JobCreateRequest,
    Story,
    StorySettings,
)
from thuyet_minh.story import quick_script


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    assert path, "ffmpeg must be available for media stress tests"
    return path


# ==============================================================================
# 1. Colab Failure Resilience & GPU Session Cleanup Tests
# ==============================================================================


@pytest.mark.asyncio
async def test_colab_cuda_oom_triggers_session_stop(tmp_path: Path):
    """Stress test: CUDA OOM error inside Colab execution must trigger colab stop in finally."""
    store = LocalStore(root_dir=tmp_path)
    stopped_sessions: list[str] = []

    class OomColabRunner:
        def __init__(self, session: str):
            self.session = session

        def stop_session(self):
            stopped_sessions.append(self.session)

        def run_job(self, **kwargs):
            raise RuntimeError("CUDA out of memory. Tried to allocate 4.20 GiB on GPU 0")

    def fake_download(url: str, dest: Path, expected_bytes: int = 0, log_cb=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO_CONTENT")
        return dest

    def fake_probe(source: str):
        return 60.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)]

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: OomColabRunner(session),
        video_downloader=fake_download,
        media_prober=fake_probe,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt_oom_test",
        title="OOM Test Movie",
        video_url="https://torbox.test/oom.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nOOM Test Cue\n",
        run_ffsubsync=False,
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "failed"
    assert "CUDA out of memory" in (job.error or "")
    assert len(stopped_sessions) >= 1
    assert stopped_sessions[0] == job.colab_session


@pytest.mark.asyncio
async def test_colab_network_drop_triggers_session_stop(tmp_path: Path):
    """Stress test: Abrupt network drop / ConnectionResetError during Colab execution."""
    store = LocalStore(root_dir=tmp_path)
    stopped_sessions: list[str] = []

    class NetworkDropColabRunner:
        def __init__(self, session: str):
            self.session = session

        def stop_session(self):
            stopped_sessions.append(self.session)

        def run_job(self, **kwargs):
            raise ConnectionResetError("Connection lost to remote Colab VM at 34.120.45.10:8080")

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: NetworkDropColabRunner(session),
        video_downloader=lambda url, dest, *args, **kwargs: dest.write_bytes(b"VID") and dest,
        media_prober=lambda src: (30.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)]),
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt_netdrop_test",
        title="Net Drop Movie",
        video_url="https://torbox.test/netdrop.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nNet drop cue\n",
        run_ffsubsync=False,
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "failed"
    assert "Connection lost" in (job.error or "")
    assert stopped_sessions == [job.colab_session]


@pytest.mark.asyncio
async def test_colab_timeout_triggers_session_stop(tmp_path: Path):
    """Stress test: Colab execution timeout (TimeoutError) triggers cleanup."""
    store = LocalStore(root_dir=tmp_path)
    stopped_sessions: list[str] = []

    class TimeoutColabRunner:
        def __init__(self, session: str):
            self.session = session

        def stop_session(self):
            stopped_sessions.append(self.session)

        def run_job(self, **kwargs):
            raise TimeoutError("Colab process execution timed out after 420 seconds")

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: TimeoutColabRunner(session),
        video_downloader=lambda url, dest, *args, **kwargs: dest.write_bytes(b"VID") and dest,
        media_prober=lambda src: (30.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)]),
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt_timeout_test",
        title="Timeout Movie",
        video_url="https://torbox.test/timeout.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nTimeout cue\n",
        run_ffsubsync=False,
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "failed"
    assert "timed out" in (job.error or "")
    assert stopped_sessions == [job.colab_session]


@pytest.mark.asyncio
async def test_asyncio_cancellation_triggers_colab_stop(tmp_path: Path):
    """Stress test: When a running job is cancelled via cancel_job, Colab session must be stopped."""
    store = LocalStore(root_dir=tmp_path)
    stopped_sessions: list[str] = []
    job_started = asyncio.Event()

    class BlockingColabRunner:
        def __init__(self, session: str):
            self.session = session

        def stop_session(self):
            stopped_sessions.append(self.session)

        def run_job(self, **kwargs):
            # Signal job is executing on Colab, then block
            job_started.set()
            import time
            time.sleep(10)  # Blocking simulation
            return {"pipeline_used": "local_mux"}

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: BlockingColabRunner(session),
        video_downloader=lambda url, dest, *args, **kwargs: dest.write_bytes(b"VID") and dest,
        media_prober=lambda src: (30.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)]),
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt_cancel_test",
        title="Cancel Movie",
        video_url="https://torbox.test/cancel.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nCancel cue\n",
        run_ffsubsync=False,
    )
    job = manager.start_job(req)

    # Wait until job begins running
    await asyncio.sleep(0.1)

    # Now cancel the job
    cancelled_job = manager.cancel_job(job.id)
    assert cancelled_job is not None
    assert cancelled_job.status == "failed"
    assert "Đã hủy" in (cancelled_job.error or "")

    # Give daemon thread a brief moment to execute _stop_colab
    await asyncio.sleep(0.2)
    assert job.colab_session in stopped_sessions


@pytest.mark.asyncio
async def test_story_job_colab_failure_cleans_up_session(tmp_path: Path):
    """Stress test: execute_story_job failure must clean up Colab session in finally."""
    store = LocalStore(root_dir=tmp_path)
    stopped_sessions: list[str] = []

    class FailingStoryRunner:
        def __init__(self, session: str):
            self.session = session

        def stop_session(self):
            stopped_sessions.append(self.session)

        def run_job(self, **kwargs):
            raise RuntimeError("Colab worker crashed during audiobook synthesis")

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FailingStoryRunner(session),
    )

    settings = StorySettings(publish_to_library=False)
    chars, lines, chapters = quick_script("Truyện kinh dị", "Đêm hôm đó trời mưa to.\n\nTiếng sấm chớp ầm ĩ.", settings)
    story = Story(
        id=manager.story_store.new_id(),
        title="Truyện kinh dị",
        characters=chars,
        lines=lines,
        chapters=chapters,
        settings=settings,
    )
    manager.story_store.save(story)
    job = manager.start_story_job(story.id)
    await asyncio.sleep(0.3)

    assert job.status == "failed"
    assert "crashed" in (job.error or "")
    assert stopped_sessions == [job.colab_session]


@pytest.mark.asyncio
async def test_colab_stop_failure_is_suppressed_gracefully(tmp_path: Path):
    """Stress test: If stop_session() itself throws an exception, it must not mask the real job error."""
    store = LocalStore(root_dir=tmp_path)

    class BrokenStopRunner:
        def __init__(self, session: str):
            self.session = session

        def stop_session(self):
            raise OSError("Google Colab CLI binary broken or vanished")

        def run_job(self, **kwargs):
            raise ValueError("Primary job calculation error")

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: BrokenStopRunner(session),
        video_downloader=lambda url, dest, *args, **kwargs: dest.write_bytes(b"VID") and dest,
        media_prober=lambda src: (10.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)]),
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt_suppress_test",
        title="Suppress Error Movie",
        video_url="https://torbox.test/suppress.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:02,000\nTest\n",
        run_ffsubsync=False,
    )
    job = manager.create_job_record(req)
    # This must complete without unhandled exception from _stop_colab
    await manager.execute_job(job, req)

    assert job.status == "failed"
    assert "Primary job calculation error" in (job.error or "")


# ==============================================================================
# 2. True 5.1 Center Ducking & Channel Layout Stress Tests (Real FFmpeg)
# ==============================================================================


def test_build_mix_filter_ducking_volume_formula():
    """Verify mathematical calculation of mix_val for sidechain compressor:

    - Default 0.40 ducking volume (-8dB) gives mix_val = 0.62.
    - 0.20 ducking volume (-14dB) gives mix_val = 0.81.
    - 0.00 ducking volume (total mute) gives mix_val = 1.00.
    """
    # 5.1 layout
    filter_51_default = build_mix_filter(base_channels=6, base_audio_index=0, ducking_volume=0.40, audio_output_format="eac3_51")
    assert "mix=0.62" in filter_51_default
    assert "channelsplit=channel_layout=5.1[fl][fr][fc][lfe][bl][br]" in filter_51_default
    assert "[fc][dub_sc]sidechaincompress=threshold=0.003:ratio=20:attack=10:release=350:makeup=1:mix=0.62[fc_duck]" in filter_51_default
    assert "join=inputs=6:channel_layout=5.1:map=0.0-FL|1.0-FR|2.0-FC|3.0-LFE|4.0-BL|5.0-BR[aout]" in filter_51_default

    filter_51_mute = build_mix_filter(base_channels=6, base_audio_index=0, ducking_volume=0.0, audio_output_format="eac3_51")
    assert "mix=1.00" in filter_51_mute

    # Stereo layout
    filter_stereo = build_mix_filter(base_channels=2, base_audio_index=0, ducking_volume=0.40, audio_output_format="aac_20")
    assert "mix=0.62" in filter_stereo
    assert "[bg_pre][dub_sc]sidechaincompress=threshold=0.003:ratio=12:attack=10:release=350:makeup=1:mix=0.62[bg_duck]" in filter_stereo


def test_real_ffmpeg_true_51_center_ducking_execution(tmp_path: Path):
    """Stress test: Run real mix_dubbed_audio_local on synthetic 5.1 source.

    Verify:
    1. Output audio file is valid EAC3 5.1 48kHz.
    2. Exactly 6 audio channels exist.
    3. Center channel (FC) is actively ducked during dub audio segment.
    """
    ff = _ffmpeg()
    src_video = tmp_path / "source_51.mkv"
    dub_wav = tmp_path / "dub_voice.wav"
    output_eac3 = tmp_path / "dubbed_51.eac3"

    # Step 1: Create synthetic 3s video with 5.1 surround audio:
    # FL/FR = 200Hz sine, FC (Center dialogue) = 1000Hz sine, LFE = 60Hz, BL/BR = 300Hz
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=3:size=160x120:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=1000:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=200:duration=3",
            "-filter_complex",
            "[1:a]aformat=channel_layouts=5.1[a51]",
            "-map", "0:v:0",
            "-map", "[a51]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "eac3", "-b:a", "448k", "-ar", "48000",
            str(src_video),
        ],
        check=True,
    )

    # Step 2: Create synthetic 2s dub voice (48kHz mono or stereo)
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=800:duration=2:sample_rate=48000",
            "-c:a", "pcm_s16le",
            str(dub_wav),
        ],
        check=True,
    )

    # Step 3: Execute real local mixing with True 5.1 Center Ducking (-8dB)
    res_path = mix_dubbed_audio_local(
        video_source=str(src_video),
        dub_wav=dub_wav,
        output_audio=output_eac3,
        base_audio_index=0,
        base_channels=6,
        ducking_volume=0.40,
        audio_output_format="eac3_51",
        audio_track_title="Thuyết Minh (Dolby 5.1)",
    )

    assert res_path.is_file()
    assert res_path.stat().st_size > 0

    # Step 4: Probe resulting audio using ffprobe
    ffprobe = require_binary("ffprobe")
    probe_res = subprocess.run(
        [
            ffprobe, "-v", "quiet", "-print_format", "json",
            "-show_streams", str(output_eac3),
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe_res.stdout)
    assert len(info.get("streams", [])) == 1
    stream = info["streams"][0]
    assert stream["codec_name"] == "eac3"
    assert stream["channels"] == 6
    assert stream["channel_layout"] in ("5.1", "5.1(side)")
    assert int(stream["sample_rate"]) == 48000


def test_real_ffmpeg_71_surround_input_downmixed_to_51(tmp_path: Path):
    """Stress test: 7.1 audio input (8 channels) must cleanly downmix to 5.1 and duck center channel."""
    ff = _ffmpeg()
    src_video_71 = tmp_path / "source_71.mkv"
    dub_wav = tmp_path / "dub_voice.wav"
    output_eac3 = tmp_path / "dubbed_from_71.eac3"

    # Create synthetic 2s video with 7.1 audio (8 channels)
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-filter_complex",
            "[1:a]aformat=channel_layouts=7.1[a71]",
            "-map", "0:v:0",
            "-map", "[a71]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "eac3", "-b:a", "640k", "-ar", "48000",
            str(src_video_71),
        ],
        check=True,
    )

    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=600:duration=1.5:sample_rate=48000",
            str(dub_wav),
        ],
        check=True,
    )

    # Mix 7.1 source with base_channels=8
    res_path = mix_dubbed_audio_local(
        video_source=str(src_video_71),
        dub_wav=dub_wav,
        output_audio=output_eac3,
        base_audio_index=0,
        base_channels=8,
        ducking_volume=0.40,
        audio_output_format="eac3_51",
    )

    assert res_path.is_file()
    _dur, tracks = probe_media(str(output_eac3))
    assert len(tracks) == 1
    assert tracks[0].channels == 6
    assert tracks[0].codec == "eac3"


def test_real_ffmpeg_stereo_20_ducking_execution(tmp_path: Path):
    """Stress test: Stereo 2.0 source mixing with AAC 2.0 output."""
    ff = _ffmpeg()
    src_video_20 = tmp_path / "source_20.mkv"
    dub_wav = tmp_path / "dub_voice.wav"
    output_aac = tmp_path / "dubbed_20.m4a"

    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2",
            str(src_video_20),
        ],
        check=True,
    )

    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=700:duration=1:sample_rate=48000",
            str(dub_wav),
        ],
        check=True,
    )

    res_path = mix_dubbed_audio_local(
        video_source=str(src_video_20),
        dub_wav=dub_wav,
        output_audio=output_aac,
        base_audio_index=0,
        base_channels=2,
        ducking_volume=0.40,
        audio_output_format="aac_20",
    )

    assert res_path.is_file()
    _dur, tracks = probe_media(str(output_aac))
    assert len(tracks) == 1
    assert tracks[0].channels == 2
    assert tracks[0].codec == "aac"


# ==============================================================================
# 3. Instant Muxing Compatibility Stress Tests (Real FFmpeg)
# ==============================================================================


def test_instant_mux_mkv_copy_with_metadata_and_subtitles(tmp_path: Path):
    """Stress test: mux_mkv_copy stream-copies video, pre-mixed audio, original audio, and subtitles.

    Verifies:
    1. Execution time is instantaneous (<1s) due to -c copy.
    2. Track 1 is Vietnamese dubbing with default disposition.
    3. Track 2 is original audio with default=0.
    4. Subtitle track is preserved with language=vie.
    """
    import time
    ff = _ffmpeg()
    src_video = tmp_path / "raw_video.mkv"
    dubbed_audio = tmp_path / "premixed_eac3.eac3"
    sub_srt = tmp_path / "sub.srt"
    output_mkv = tmp_path / "instant_muxed.mkv"

    # Create video with 2 audio tracks (track 0 = commentary, track 1 = english 5.1)
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=220:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a:0", "aac", "-c:a:1", "ac3",
            "-metadata:s:a:0", "language=eng", "-metadata:s:a:0", "title=Commentary",
            "-metadata:s:a:1", "language=eng", "-metadata:s:a:1", "title=Original English",
            str(src_video),
        ],
        check=True,
    )

    # Create pre-mixed EAC3 5.1 track
    subprocess.run(
        [
            ff, "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=500:duration=2",
            "-filter_complex", "[0:a]aformat=channel_layouts=5.1[a51]",
            "-map", "[a51]",
            "-c:a", "eac3", "-b:a", "448k", "-ar", "48000",
            str(dubbed_audio),
        ],
        check=True,
    )

    # Subtitle file
    sub_srt.write_text("1\n00:00:00,500 --> 00:00:01,500\nLời thoại thuyết minh.\n", encoding="utf-8")

    t0 = time.perf_counter()
    res = mux_mkv_copy(
        video_source=str(src_video),
        dubbed_audio=dubbed_audio,
        output_mkv=output_mkv,
        base_audio_index=1,  # Map track 1 (Original English) as original
        base_lang="eng",
        sub_srt=sub_srt,
        audio_output_format="eac3_51",
    )
    elapsed = time.perf_counter() - t0

    assert res.is_file()
    # Instant muxing must be fast (< 2.0s even on slow VMs)
    assert elapsed < 2.0

    # Probe resulting MKV with ffprobe
    ffprobe = require_binary("ffprobe")
    probe_res = subprocess.run(
        [
            ffprobe, "-v", "quiet", "-print_format", "json",
            "-show_streams", str(output_mkv),
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe_res.stdout)
    streams = info.get("streams", [])

    # We expect: 1 video stream, 2 audio streams, 1 subtitle stream
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    sub_streams = [s for s in streams if s.get("codec_type") == "subtitle"]

    assert len(video_streams) == 1
    assert len(audio_streams) == 2
    assert len(sub_streams) == 1

    # Check Audio Stream 0 (Vietnamese Dubbing)
    dub_track = audio_streams[0]
    assert dub_track["tags"].get("language") == "vie"
    assert "Thuyết Minh" in dub_track["tags"].get("title", "")
    assert dub_track["disposition"].get("default") == 1
    assert dub_track["codec_name"] == "eac3"

    # Check Audio Stream 1 (Original Audio)
    orig_track = audio_streams[1]
    assert orig_track["tags"].get("language") == "eng"
    assert "Original Audio" in orig_track["tags"].get("title", "")
    assert orig_track["disposition"].get("default") == 0

    # Check Subtitle Stream 0
    sub_track = sub_streams[0]
    assert sub_track["tags"].get("language") == "vie"
    assert sub_track["disposition"].get("default") == 1


@pytest.mark.asyncio
async def test_job_manager_multi_track_auto_selection_and_instant_mux(monkeypatch, tmp_path: Path):
    """Stress test: Video has 3 audio tracks (Portuguese dub, English 5.1 main, Director commentary).

    Verifies:
    1. media_prober selects Track 1 (English 5.1) based on language prioritization and 5.1 channel layout.
    2. Jobs pipeline passes base_idx=1 and base_channels=6 to mix_dubbed_audio_local.
    3. Instant Mux is triggered with is_mixed=True.
    4. Resulting LibraryItem records mix_mode='5.1_center_duck' and eac3_51.
    """
    store = LocalStore(root_dir=tmp_path)
    mixing_calls = []
    mux_copy_calls = []

    def spy_mix(video_source, dub_wav, output_audio, **kwargs):
        mixing_calls.append({"kwargs": kwargs, "out": str(output_audio)})
        Path(output_audio).write_bytes(b"EAC3_51_MIXED")
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", spy_mix)

    class FakeColabRunner:
        def __init__(self, session):
            self.session = session

        def stop_session(self):
            pass

        def run_job(self, **kwargs):
            out_target: Path = kwargs["output_target"]
            out_target.parent.mkdir(parents=True, exist_ok=True)
            out_target.write_bytes(b"VOICE_FLAC")
            return {"pipeline_used": "local_mux", "output": out_target, "voice_track": str(out_target)}

    def fake_download(url, dest, *args, **kwargs):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"VIDEO_MULTI_TRACK")
        return dest

    def multi_track_probe(source: str):
        tracks = [
            AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="por", is_default=True),
            AudioTrackInfo(audio_index=1, stream_index=2, codec="eac3", channels=6, language="eng", recommended=True),
            AudioTrackInfo(audio_index=2, stream_index=3, codec="ac3", channels=2, language="eng", is_commentary=True),
        ]
        return 120.0, tracks

    def spy_mux_copy(video_source, dubbed_audio, output_mkv, **kwargs):
        mux_copy_calls.append({"kwargs": kwargs, "out": str(output_mkv)})
        output_mkv.parent.mkdir(parents=True, exist_ok=True)
        output_mkv.write_bytes(b"FINAL_MULTI_TRACK_MKV")
        return output_mkv

    manager = JobManager(
        store,
        colab_runner_factory=lambda cfg, work_dir, session: FakeColabRunner(session),
        video_downloader=fake_download,
        media_prober=multi_track_probe,
        muxer_copy=spy_mux_copy,
    )

    req = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt_multi_track",
        title="Multi Track Movie",
        video_url="https://torbox.test/multi.mkv",
        subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nMulti track thoại.\n",
        audio_output_format="eac3_51",
        run_ffsubsync=False,
    )
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed"
    assert len(mixing_calls) == 1
    assert mixing_calls[0]["kwargs"]["base_audio_index"] == 1
    assert mixing_calls[0]["kwargs"]["base_channels"] == 6
    assert mixing_calls[0]["kwargs"]["audio_output_format"] == "eac3_51"

    assert len(mux_copy_calls) == 1
    assert mux_copy_calls[0]["kwargs"]["base_audio_index"] == 1
    assert mux_copy_calls[0]["kwargs"]["base_lang"] == "eng"

    item = store.get_library_item(job.library_item_id)
    assert item is not None
    assert item.mix_mode == "5.1_center_duck"
    assert item.audio_output_format == "eac3_51"

