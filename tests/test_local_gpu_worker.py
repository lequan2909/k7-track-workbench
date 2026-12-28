import json
from pathlib import Path

from thuyet_minh.addon import build_auto_job_request
from thuyet_minh.local_gpu_client import check_local_gpu_worker, normalize_worker_url
from thuyet_minh.models import AppConfig, StreamCandidate


def test_normalize_worker_url_and_unconfigured_health():
    assert normalize_worker_url("  http://192.168.1.50:8790/  ") == "http://192.168.1.50:8790"
    st = check_local_gpu_worker("")
    assert st["online"] is False
    assert st["configured"] is False


def test_addon_propagates_gpu_backend_to_job_request():
    cfg = AppConfig(
        local_gpu_worker_url="http://192.168.1.50:8790",
        addon_gpu_backend="local_pc",
        addon_narration_mode="cast",
    )
    stream = StreamCandidate(
        title="Test 1080p",
        url="https://example.com/movie.mkv",
        filename="Movie.2026.1080p.mkv",
        size_bytes=2_000_000_000,
    )
    req = build_auto_job_request(cfg, "movie", "tt1234567", {"name": "Test Movie"}, stream)
    assert req.gpu_backend == "local_pc"
    assert req.narration_mode == "cast"


def test_pc_worker_files_exist_and_isolate_torch():
    import ast

    root = Path(__file__).resolve().parents[1] / "pc_worker"
    tree = ast.parse((root / "server.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    # Đảm bảo process server chính KHÔNG import torch/pyannote/vieneu -> Idle = 0 MB VRAM
    assert "torch" not in imported
    assert "vieneu" not in imported
    assert "pyannote" not in imported
    assert (root / "worker_pyannote.py").is_file()
    assert (root / "worker_vieneu.py").is_file()
    assert (root / "setup_win11.ps1").is_file()
    assert (root / "start_worker.bat").is_file()
    assert json.loads(json.dumps({"ok": True}))["ok"] is True


def test_collect_ref_voices_b64_packages_child_voices_only(tmp_path: Path) -> None:
    from thuyet_minh.local_gpu_client import collect_ref_voices_b64
    from thuyet_minh.models import SubtitleCue

    fake_wav = b"RIFF" + b"\x00" * 2048
    (tmp_path / "preset_vi_child_boy.wav").write_bytes(fake_wav)
    (tmp_path / "preset_vi_child_girl.wav").write_bytes(fake_wav)

    cues = [
        SubtitleCue(index=1, start_ms=0, end_ms=1000, text="Chào!", voice_preset_id="preset_vi_child_boy"),
        SubtitleCue(index=2, start_ms=1200, end_ms=2200, text="Vào đi.", voice_preset_id="Xuân Vĩnh"),
        SubtitleCue(index=3, start_ms=2400, end_ms=3400, text="Hack", voice_preset_id="../secret"),
    ]
    refs = collect_ref_voices_b64(cues, search_dirs=[tmp_path])
    assert set(refs.keys()) == {"preset_vi_child_boy"}
    assert len(refs["preset_vi_child_boy"]) > 100


def test_run_vieneu_v8_on_local_pc_includes_tension(tmp_path: Path) -> None:
    from unittest.mock import MagicMock, patch

    from thuyet_minh.local_gpu_client import run_vieneu_v8_on_local_pc
    from thuyet_minh.models import SubtitleCue

    captured_payloads: list[dict] = []

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.iter_bytes.return_value = [b"fLaC" + b"\x00" * 64]
    mock_resp.__enter__.return_value = mock_resp

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client

    def fake_stream(method, url, **kwargs):
        if kwargs.get("json") is not None:
            captured_payloads.append(kwargs["json"])
        elif kwargs.get("data") is not None:
            captured_payloads.append(json.loads(kwargs["data"]["config_json"]))
        return mock_resp

    mock_client.stream.side_effect = fake_stream

    cues = [
        SubtitleCue(index=1, start_ms=0, end_ms=1000, text="Chạy đi!", tension=0.9),
        SubtitleCue(index=2, start_ms=1500, end_ms=2500, text="Bình thường."),
    ]
    out_flac = tmp_path / "out.flac"
    with patch("thuyet_minh.local_gpu_client.httpx.Client", return_value=mock_client):
        run_vieneu_v8_on_local_pc("http://192.168.1.50:8790", cues, 3000, out_flac)

    assert len(captured_payloads) == 1
    sent_cues = captured_payloads[0]["cues"]
    assert sent_cues[0]["tension"] == 0.9
    assert sent_cues[1]["tension"] == 0.5
