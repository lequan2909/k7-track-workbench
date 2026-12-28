"""Tests for ColabDubRunner routing with worker_version='v8_vieneu'."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from thuyet_minh.colab_runner import ColabDubRunner
from thuyet_minh.models import AppConfig, SubtitleCue


def test_colab_runner_routes_vieneu_worker(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("thuyet_minh.colab_runner.find_colab_bin", lambda: "/usr/bin/colab")
    monkeypatch.setattr("time.sleep", lambda _: None)

    uploaded_files: dict[str, str] = {}

    def fake_run_colab(self, args: list[str], check: bool = True, timeout: int = 180):
        if args and args[0] == "upload":
            uploaded_files[args[4]] = args[3]
        res = MagicMock()
        res.returncode = 0
        res.stdout = ""
        res.stderr = ""
        return res

    monkeypatch.setattr(ColabDubRunner, "_run_colab", fake_run_colab)
    monkeypatch.setattr(ColabDubRunner, "start_gpu_session", lambda *args, **kwargs: None)
    monkeypatch.setattr(ColabDubRunner, "stop_session", lambda *args, **kwargs: None)

    # Mock Popen
    class MockPopen:
        def __init__(self, *args, **kwargs):
            self.returncode = 0
            self.stdout = [
                '[THUYETMINH] {"event": "done_audio_only", "audio_remote_path": "/content/job/dubbed_chunk.flac"}\n'
            ]

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("subprocess.Popen", MockPopen)

    cfg = AppConfig(
        torbox_api_key="fake",
        gemini_api_key="fake",
        tmp_dir=str(tmp_path),
        library_dir=str(tmp_path),
    )
    runner = ColabDubRunner(cfg, tmp_path, "session_test")

    cues = [
        SubtitleCue(
            index=1,
            start_ms=1000,
            end_ms=3000,
            text="[cười] Cậu nghĩ tôi sẽ tin cậu sao?",
            speak_text="[cười] Cậu nghĩ tôi sẽ tin lời cậu sao?",
        ),
    ]

    out_file = tmp_path / "out.flac"
    res = runner.run_job(
        mode="audio_only",
        cues=cues,
        voice=None,
        voice_instruct="",
        video_url="",
        expected_video_bytes=0,
        base_audio_index=-1,
        base_channels=2,
        base_lang="vie",
        output_target=out_file,
        log_cb=lambda _: None,
        worker_version="v8_vieneu",
    )

    assert res.get("pipeline_used") == "local_mux"
    assert res.get("output") == out_file
    # Verify colab_worker_v8_vieneu.py was uploaded to content/tm_worker.py
    assert "content/tm_worker.py" in uploaded_files
    assert "colab_worker_v8_vieneu.py" in uploaded_files["content/tm_worker.py"]

    # Verify config uploaded has preserved tags for VieNeu
    cfg_path = Path(uploaded_files["content/tm_config.json"])
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg_data["cues"][0]["text"] == "[cười] Cậu nghĩ tôi sẽ tin lời cậu sao?"
