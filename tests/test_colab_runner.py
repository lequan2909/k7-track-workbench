"""Tests for pipeline selection, HTTP streaming download, and guaranteed colab stop."""

from __future__ import annotations

import http.server
import socketserver
import subprocess
import threading
from pathlib import Path

import pytest

from thuyet_minh.colab_runner import (
    ColabDubRunner,
    _parallel_range_download,
    decide_pipeline,
    stream_download_with_resume,
)
from thuyet_minh.models import AppConfig, SubtitleCue


def test_decide_pipeline_threshold():
    gb = 1024**3
    assert decide_pipeline(12 * gb, 30.0, "auto") == "audio_only"
    assert decide_pipeline(40 * gb, 30.0, "auto") == "audio_only"
    assert decide_pipeline(0, 30.0, "auto") == "audio_only"
    assert decide_pipeline(40 * gb, 30.0, "colab_full") == "full_colab"
    assert decide_pipeline(5 * gb, 30.0, "local_mux") == "audio_only"


def test_stream_download_with_resume(tmp_path: Path):
    data = b"0123456789ABCDEF" * 2048  # 32 KB
    src = tmp_path / "remote.mkv"
    src.write_bytes(data)

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            rng = self.headers.get("Range")
            start = 0
            end = len(data) - 1
            status = 200
            if rng and rng.startswith("bytes="):
                s_str, e_str = rng.replace("bytes=", "").split("-", 1)
                start = int(s_str)
                if e_str:
                    end = min(len(data) - 1, int(e_str))
                status = 206
            slice_data = data[start : end + 1]
            self.send_response(status)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(slice_data)))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.end_headers()
            self.wfile.write(slice_data)

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        pass

    srv = Server(("127.0.0.1", 0), RangeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        dest = tmp_path / "downloaded.mkv"
        # Pre-seed partial .part file to verify Range resume.
        part = dest.with_suffix(".mkv.part")
        part.write_bytes(data[:4096])

        stream_download_with_resume(f"http://127.0.0.1:{port}/file", dest, expected_bytes=len(data))
        assert dest.read_bytes() == data

        dest_parallel = tmp_path / "parallel.mkv"
        _parallel_range_download(
            f"http://127.0.0.1:{port}/file",
            dest_parallel,
            total_bytes=len(data),
            workers=4,
            chunk_size=4096,
        )
        assert dest_parallel.read_bytes() == data
    finally:
        srv.shutdown()


def test_colab_runner_always_stops_on_failure(monkeypatch, tmp_path: Path):
    calls: list[list[str]] = []

    monkeypatch.setattr("thuyet_minh.colab_runner.find_colab_bin", lambda: "/usr/bin/colab")
    monkeypatch.setattr("time.sleep", lambda _: None)

    class FakeProc:
        def __init__(self, rc=0):
            self.returncode = rc
            self.stdout = ""
            self.stderr = ""

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return FakeProc(0)

    class FailingPopen:
        def __init__(self, cmd, **kwargs):
            calls.append(cmd)
            self.stdout = iter([])

        def wait(self, **kwargs):
            return 1

    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.run", fake_run)
    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.Popen", FailingPopen)

    runner = ColabDubRunner(AppConfig(), tmp_path, "tm-test123")
    with pytest.raises(RuntimeError, match="kết thúc bất thường"):
        runner.run_job(
            mode="audio_only",
            cues=[SubtitleCue(index=1, start_ms=0, end_ms=1000, text="Xin chào")],
            voice=None,
            voice_instruct="",
            video_url="https://example.com/v.mkv",
            expected_video_bytes=1024,
            base_audio_index=0,
            base_channels=2,
            base_lang="eng",
                output_target=tmp_path / "out.m4a",
            log_cb=lambda _: None,
        )

    assert any("new" in c and "--gpu" in c for c in calls)
    assert any("exec" in c and "--timeout" in c and "0" in c for c in calls)
    assert any("stop" in c and "tm-test123" in c for c in calls)


def test_colab_runner_audio_only_emits_tts_progress_and_stops(monkeypatch, tmp_path: Path):
    calls: list[list[str]] = []
    progress_updates: list[tuple[int, int]] = []

    monkeypatch.setattr("thuyet_minh.colab_runner.find_colab_bin", lambda: "/usr/bin/colab")
    monkeypatch.setattr("time.sleep", lambda _: None)

    class FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kwargs):
        assert kwargs.get("stdin") == subprocess.DEVNULL
        assert kwargs.get("timeout") is not None
        calls.append(cmd)
        if "download" in cmd:
            Path(cmd[-1]).write_bytes(b"fake-m4a-audio")
        return FakeProc()

    class SuccessPopen:
        def __init__(self, cmd, **kwargs):
            assert kwargs.get("stdin") == subprocess.DEVNULL
            calls.append(cmd)
            self.stdout = iter(
                [
                    '[THUYETMINH] {"event": "tts_progress", "done": 1, "total": 2}\n',
                    '[THUYETMINH] {"event": "tts_progress", "done": 2, "total": 2}\n',
                    '[THUYETMINH] {"event": "done_audio_only", "mode": "audio_only", "audio_remote_path": "content/job/dub_vi.m4a", "size_bytes": 14}\n',
                ]
            )

        def wait(self, **kwargs):
            return 0

    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.run", fake_run)
    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.Popen", SuccessPopen)

    out_audio = tmp_path / "dub_vi.m4a"
    runner = ColabDubRunner(AppConfig(), tmp_path, "tm-audio1")
    result = runner.run_job(
        mode="audio_only",
        cues=[
            SubtitleCue(index=1, start_ms=0, end_ms=1000, text="Một"),
            SubtitleCue(index=2, start_ms=1200, end_ms=2200, text="Hai"),
        ],
        voice=None,
        voice_instruct="",
        video_url="https://example.com/unused.mkv",
        expected_video_bytes=0,
        base_audio_index=0,
        base_channels=2,
        base_lang="eng",
        output_target=out_audio,
        log_cb=lambda _: None,
        progress_cb=lambda done, total: progress_updates.append((done, total)),
    )

    assert result["pipeline_used"] == "local_mux"
    assert out_audio.read_bytes() == b"fake-m4a-audio"
    assert result["payload"]["size_bytes"] == 14  # trả nguyên payload done_audio_only
    assert progress_updates == [(1, 2), (2, 2)]
    assert any("upload" in c and "content/tm_config.json" in c for c in calls)
    assert not any("mkdir_job.py" in " ".join(c) for c in calls)


def test_colab_runner_selects_worker_v9_script_by_default(tmp_path, monkeypatch):
    calls = []

    class FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if "download" in cmd:
            Path(cmd[-1]).write_bytes(b"v2-audio")
        return FakeProc()

    class SuccessPopen:
        def __init__(self, cmd, **kwargs):
            calls.append(cmd)
            self.stdout = iter(
                [
                    '[THUYETMINH] {"event": "done_audio_only", "mode": "audio_only", "audio_remote_path": "content/job/dub_vi.m4a", "size_bytes": 8}\n',
                ]
            )

        def wait(self, **kwargs):
            return 0

    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.run", fake_run)
    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.Popen", SuccessPopen)

    out_audio = tmp_path / "dub_v2.m4a"
    runner = ColabDubRunner(AppConfig(), tmp_path, "tm-v2-test")
    runner.run_job(
        mode="audio_only",
        cues=[SubtitleCue(index=1, start_ms=0, end_ms=1000, text="Một")],
        voice=None,
        voice_instruct="",
        video_url="https://example.com/v2.mkv",
        expected_video_bytes=0,
        base_audio_index=0,
        base_channels=2,
        base_lang="eng",
        output_target=out_audio,
        log_cb=lambda _: None,
    )

    exec_cmd = next(c for c in calls if "exec" in c)
    assert "colab_worker_v8_vieneu.py" in " ".join(exec_cmd)
    assert any("download" in c and "content/job/dub_vi.m4a" in c for c in calls)
    assert any("stop" in c and "tm-v2-test" in c for c in calls)


def test_colab_runner_stops_if_start_session_fails_and_uses_extended_timeout(monkeypatch, tmp_path: Path):
    recorded: list[tuple[list[str], int | None]] = []

    monkeypatch.setattr("thuyet_minh.colab_runner.find_colab_bin", lambda: "/usr/bin/colab")
    monkeypatch.setattr("time.sleep", lambda _: None)

    class FakeProc:
        def __init__(self, rc=0, stderr=""):
            self.returncode = rc
            self.stdout = ""
            self.stderr = stderr

    def fake_run(cmd, **kwargs):
        recorded.append((cmd, kwargs.get("timeout")))
        if "new" in cmd:
            return FakeProc(1, stderr="assign failed")
        if "stop" in cmd:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 60))
        return FakeProc(0)

    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.run", fake_run)

    runner = ColabDubRunner(AppConfig(), tmp_path, "tm-failstart")
    with pytest.raises(RuntimeError, match="assign failed"):
        runner.run_job(
            mode="audio_only",
            cues=[SubtitleCue(index=1, start_ms=0, end_ms=1000, text="Xin chào")],
            voice=None,
            voice_instruct="",
            video_url="https://example.com/v.mkv",
            expected_video_bytes=1024,
            base_audio_index=0,
            base_channels=2,
            base_lang="eng",
                output_target=tmp_path / "out.m4a",
            log_cb=lambda _: None,
        )

    new_calls = [t for cmd, t in recorded if "new" in cmd]
    stop_calls = [cmd for cmd, _ in recorded if "stop" in cmd]
    assert len(new_calls) == 5 and all(t == 420 for t in new_calls)
    assert any("tm-failstart" in cmd for cmd in stop_calls)


def test_colab_runner_filters_hf_and_tqdm_noise_from_logs(monkeypatch, tmp_path: Path):
    logs: list[str] = []

    monkeypatch.setattr("thuyet_minh.colab_runner.find_colab_bin", lambda: "/usr/bin/colab")
    monkeypatch.setattr("time.sleep", lambda _: None)

    class FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kwargs):
        if "download" in cmd:
            Path(cmd[-1]).write_bytes(b"fake-m4a-audio")
        return FakeProc()

    class NoisyPopen:
        def __init__(self, cmd, **kwargs):
            self.stdout = iter(
                [
                    "/usr/local/lib/python3.13/dist-packages/pydub/utils.py:300: SyntaxWarning: invalid escape sequence '\\('\n",
                    "m = re.match('([su]([0-9]{1,2})p?)', token)\n",
                    "Error while fetching `HF_TOKEN` secret value from your vault: 'Requesting secret HF_TOKEN timed out.'\n",
                    "Warning: You are sending unauthenticated requests to the HF Hub.\n",
                    "Downloading bytes:           |  0.00B\n",
                    "Reconstructing (incomplete total...): |          |  0.00B /  0.00B\n",
                    "Fetching 13 files:   0%|          | 0/13 [00:00<?, ?it/s]\n",
                    "Loading weights:   0%|          | 0/527 [00:00<?, ?it/s]\n",
                    "CUDA device: Tesla T4\n",
                    '[THUYETMINH] {"event": "done_audio_only", "mode": "audio_only", "audio_remote_path": "content/job/dub_vi.m4a", "size_bytes": 14}\n',
                ]
            )

        def wait(self, **kwargs):
            return 0

    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.run", fake_run)
    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.Popen", NoisyPopen)

    runner = ColabDubRunner(AppConfig(), tmp_path, "tm-noise")
    runner.run_job(
        mode="audio_only",
        cues=[SubtitleCue(index=1, start_ms=0, end_ms=1000, text="Xin chào")],
        voice=None,
        voice_instruct="",
        video_url="https://example.com/v.mkv",
        expected_video_bytes=1024,
        base_audio_index=0,
        base_channels=2,
        base_lang="eng",
        output_target=tmp_path / "out.m4a",
        log_cb=logs.append,
    )

    joined = "\n".join(logs)
    assert "CUDA device: Tesla T4" in joined
    assert "HF_TOKEN" not in joined
    assert "SyntaxWarning" not in joined
    assert "Downloading bytes" not in joined
    assert "Fetching 13 files" not in joined
    assert "Loading weights" not in joined


def test_colab_runner_extra_cfg_merged_into_uploaded_config(tmp_path, monkeypatch):
    import json

    uploaded: dict[str, dict] = {}

    class FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kwargs):
        if "upload" in cmd and cmd[-1] == "content/tm_config.json":
            uploaded["cfg"] = json.loads(Path(cmd[-2]).read_text(encoding="utf-8"))
        if "download" in cmd:
            Path(cmd[-1]).write_bytes(b"tar")
        return FakeProc()

    class SuccessPopen:
        def __init__(self, cmd, **kwargs):
            self.stdout = iter(
                ['[THUYETMINH] {"event": "done_audio_only", "audio_remote_path": "/content/job/story_clips.tar", "size_bytes": 3}\n']
            )

        def wait(self, **kwargs):
            return 0

    monkeypatch.setattr("thuyet_minh.colab_runner.find_colab_bin", lambda: "/usr/bin/colab")
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.run", fake_run)
    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.Popen", SuccessPopen)

    def run(**extra):
        ColabDubRunner(AppConfig(), tmp_path, "tm-extra").run_job(
            mode="audio_only",
            cues=[SubtitleCue(index=1, start_ms=0, end_ms=0, text="Một")],
            voice=None,
            voice_instruct="",
            video_url="",
            expected_video_bytes=0,
            base_audio_index=-1,
            base_channels=2,
            base_lang="vie",
            output_target=tmp_path / "out.tar",
            log_cb=lambda _: None,
            **extra,
        )
        return uploaded.pop("cfg")

    default_cfg = run()
    assert "timing" not in default_cfg
    clips_cfg = run(extra_cfg={"timing": "clips", "output_format": "tar"})
    assert clips_cfg["timing"] == "clips"
    assert clips_cfg["output_format"] == "tar"  # extra_cfg thắng giá trị mặc định
    assert {k: v for k, v in clips_cfg.items() if k not in ("timing", "output_format")} == {
        k: v for k, v in default_cfg.items() if k != "output_format"
    }


def test_validate_remote_video_rejects_debrid_placeholder_and_stub_size(tmp_path: Path):
    from thuyet_minh.colab_runner import (
        InvalidSourceVideoError,
        validate_remote_video_response,
    )

    with pytest.raises(InvalidSourceVideoError, match="downloading_v3.mp4"):
        validate_remote_video_response("https://torrentio.strem.fun/videos/downloading_v3.mp4", actual_bytes=118_743, expected_bytes=19_000_000_000)

    with pytest.raises(InvalidSourceVideoError, match="text/html"):
        validate_remote_video_response("https://cdn.test/movie.mkv", content_type="text/html; charset=utf-8")

    with pytest.raises(InvalidSourceVideoError, match="quá nhỏ"):
        validate_remote_video_response("https://cdn.test/movie.mkv", actual_bytes=120_000, expected_bytes=5 * 1024**3)

    # Video thật khớp dung lượng phải pass bình thường
    validate_remote_video_response("https://cdn.test/movie.mkv", actual_bytes=5 * 1024**3, expected_bytes=5 * 1024**3, content_type="video/x-matroska")

    # Kiểm tra redirect HTTP thật sang /videos/downloading_v3.mp4 bị chặn ngay không tải file
    class RedirectHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/resolve":
                self.send_response(302)
                self.send_header("Location", "/videos/downloading_v3.mp4")
                self.end_headers()
            else:
                payload = b"FAKE" * 100
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        pass

    srv = Server(("127.0.0.1", 0), RedirectHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        dest = tmp_path / "stub.mkv"
        with pytest.raises(InvalidSourceVideoError):
            stream_download_with_resume(f"http://127.0.0.1:{port}/resolve", dest, expected_bytes=10 * 1024**3)
        assert not dest.exists()
        assert not dest.with_suffix(".mkv.part").exists()
    finally:
        srv.shutdown()
