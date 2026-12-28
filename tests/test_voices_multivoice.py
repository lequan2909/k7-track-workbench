"""Tests for multi-character voice preset library and multi-voice worker routing (Phase 2.1)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from thuyet_minh.app import create_app
from thuyet_minh.colab_runner import ColabDubRunner
from thuyet_minh.config import LocalStore
from thuyet_minh.models import AppConfig, SubtitleCue, VoiceProfile

VALID_OMNIVOICE_TAGS = {
    "female",
    "male",
    "child",
    "teenager",
    "young adult",
    "middle-aged",
    "elderly",
    "very low pitch",
    "low pitch",
    "moderate pitch",
    "high pitch",
    "very high pitch",
    "whisper",
}


def test_default_voice_presets_cover_diverse_roles_and_valid_tags(tmp_path: Path):
    store = LocalStore(root_dir=tmp_path)
    voices = store.list_voices()

    assert len(voices) == 25
    ids = {v.id for v in voices}
    # Diverse native voices covering 4+ adult females and 4+ adult males
    assert {"preset_vi_female", "preset_vi_female_low", "preset_vi_female_high", "preset_vi_female_vhigh"} <= ids
    assert {"preset_vi_male", "preset_vi_male_low", "preset_vi_male_vlow", "preset_vi_male_high"} <= ids
    assert {"preset_vi_child", "preset_vi_child_girl", "preset_vi_child_boy"} <= ids
    assert {"preset_vi_female_elder", "preset_vi_male_elder", "preset_vi_female_whisper", "preset_vi_male_whisper"} <= ids

    for v in voices:
        tags = {t.strip() for t in v.instruct.split(",") if t.strip()}
        assert tags, f"Preset {v.id} has empty instruct"
        assert tags <= VALID_OMNIVOICE_TAGS, f"Invalid OmniVoice tags in {v.id}: {tags - VALID_OMNIVOICE_TAGS}"


def test_legacy_single_preset_store_auto_upgrades_and_seed_preserves_custom_voices(tmp_path: Path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(parents=True)
    voices_file = voices_dir / "voices.json"
    voices_file.write_text(
        json.dumps(
            [
                {
                    "id": "preset_vi_female",
                    "name": "Mặc định (Nữ thuyết minh rõ ràng)",
                    "mode": "design",
                    "file_path": "",
                    "ref_text": "",
                    "instruct": "female, young adult, moderate pitch",
                }
            ]
        ),
        encoding="utf-8",
    )
    store = LocalStore(root_dir=tmp_path)

    upgraded = store.list_voices()
    assert len(upgraded) == 25

    # Add a custom clone voice, delete one preset, then seed via API endpoint
    custom = VoiceProfile(
        id="voice_custom1",
        name="Giọng Riêng",
        mode="clone",
        file_path=str(voices_dir / "custom.wav"),
    )
    store.save_voice(custom)
    assert store.delete_voice("preset_vi_male") is True

    app = create_app(root_dir=tmp_path)
    client = TestClient(app)
    resp = client.post("/api/voices/seed-defaults")
    assert resp.status_code == 200
    returned_ids = {v["id"] for v in resp.json()["voices"]}
    assert "voice_custom1" in returned_ids
    assert "preset_vi_male" in returned_ids
    assert len(returned_ids) == 26


def test_colab_runner_serializes_multi_voice_profiles_and_speaker_ids(monkeypatch, tmp_path: Path):
    uploaded_cfg: dict = {}
    upload_cmds: list[list[str]] = []

    monkeypatch.setattr("thuyet_minh.colab_runner.find_colab_bin", lambda: "/usr/bin/colab")

    clone_wav = tmp_path / "ref_male.wav"
    clone_wav.write_bytes(b"RIFFdemo")

    class FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kwargs):
        if "upload" in cmd:
            upload_cmds.append(cmd)
            if "content/tm_config.json" in cmd:
                uploaded_cfg.update(json.loads(Path(cmd[-2]).read_text(encoding="utf-8")))
        if "download" in cmd:
            Path(cmd[-1]).write_bytes(b"fake-m4a")
        return FakeProc()

    class SuccessPopen:
        def __init__(self, cmd, **kwargs):
            self.stdout = iter(
                ['[THUYETMINH] {"event": "done_audio_only", "audio_remote_path": "content/job/dub_vi.m4a", "size_bytes": 8}\n']
            )

        def wait(self, **kwargs):
            return 0

    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.run", fake_run)
    monkeypatch.setattr("thuyet_minh.colab_runner.subprocess.Popen", SuccessPopen)

    v_female = VoiceProfile(
        id="preset_vi_female",
        name="Nữ 1",
        mode="design",
        instruct="female, young adult, moderate pitch",
    )
    v_female_low = VoiceProfile(
        id="preset_vi_female_low",
        name="Nữ 2",
        mode="design",
        instruct="female, young adult, low pitch",
    )
    v_clone = VoiceProfile(
        id="voice_clone_m",
        name="Nam mẫu",
        mode="clone",
        file_path=str(clone_wav),
        ref_text="Xin chào",
    )

    runner = ColabDubRunner(AppConfig(), tmp_path, "tm-mv1")
    runner.run_job(
        mode="audio_only",
        cues=[
            SubtitleCue(index=1, start_ms=0, end_ms=1000, text="Chào bạn", speaker_id="SPEAKER_00"),
            SubtitleCue(index=2, start_ms=1200, end_ms=2200, text="Chào cô", speaker_id="SPEAKER_01"),
            SubtitleCue(index=3, start_ms=2400, end_ms=3400, text="Đi thôi", speaker_id="SPEAKER_02"),
        ],
        voice=v_female,
        voice_instruct="",
        voice_profiles={
            v_female.id: v_female,
            v_female_low.id: v_female_low,
            v_clone.id: v_clone,
        },
        speaker_map={
            "SPEAKER_00": v_female.id,
            "SPEAKER_01": v_female_low.id,
            "SPEAKER_02": v_clone.id,
        },
        video_url="https://example.com/v.mkv",
        expected_video_bytes=0,
        base_audio_index=0,
        base_channels=2,
        base_lang="eng",
        output_target=tmp_path / "dub.m4a",
        log_cb=lambda _: None,
    )

    assert set(uploaded_cfg["voices"].keys()) >= {"preset_vi_female", "preset_vi_female_low", "voice_clone_m"}
    assert uploaded_cfg["speaker_map"] == {
        "SPEAKER_00": "preset_vi_female",
        "SPEAKER_01": "preset_vi_female_low",
        "SPEAKER_02": "voice_clone_m",
    }
    assert [c["speaker_id"] for c in uploaded_cfg["cues"]] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]
    clone_uploads = [c for c in upload_cmds if str(clone_wav) in c]
    assert len(clone_uploads) == 1
