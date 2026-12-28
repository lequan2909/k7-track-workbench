"""Tests for multi-language dubbing backend and Qwen3-TTS worker v10."""

from __future__ import annotations

import asyncio
import py_compile
from pathlib import Path

from fastapi.testclient import TestClient

from thuyet_minh import colab_worker_v10_qwen3 as worker_v10
from thuyet_minh import media_ffmpeg
from thuyet_minh.addon import build_auto_job_request
from thuyet_minh.app import create_app
from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager
from thuyet_minh.languages import (
    QWEN3_VOICES,
    SUPPORTED_LANGUAGES,
    get_language,
    is_qwen3_voice,
    lang_aliases,
    matches_lang,
    normalize_lang_code,
    resolve_qwen3_voice,
)
from thuyet_minh.models import (
    AppConfig,
    AudioTrackInfo,
    JobCreateRequest,
    StreamCandidate,
    SubtitleCandidate,
    SyncReport,
)
from thuyet_minh.stremio_client import rank_subtitles_for_release


def test_languages_registry_and_helpers():
    codes = [lang.code for lang in SUPPORTED_LANGUAGES]
    assert codes == ["vi", "en", "zh", "ja", "ko", "es", "fr", "de", "ru", "pt", "it"]
    assert get_language("vi").iso3 == "vie"
    assert get_language("vi").default_engine == "v8_vieneu"
    for lang in SUPPORTED_LANGUAGES:
        if lang.code != "vi":
            assert lang.default_engine == "v10_qwen3"
            assert is_qwen3_voice(lang.default_male)
            assert is_qwen3_voice(lang.default_female)

    assert normalize_lang_code("vie") == "vi"
    assert normalize_lang_code("chi") == "zh"
    assert normalize_lang_code("fre") == "fr"
    assert normalize_lang_code("ger") == "de"
    assert normalize_lang_code("en-US") == "en"
    assert normalize_lang_code("Japanese") == "ja"
    assert normalize_lang_code("unknown_xyz") == "vi"

    assert "zho" in lang_aliases("zh")
    assert "chi" in lang_aliases("zh")
    assert matches_lang("jpn", "ja")
    assert matches_lang("fre", "fr")
    assert not matches_lang("eng", "ja")


def test_qwen3_voices_catalog_and_resolution():
    voice_ids = [v["id"] for v in QWEN3_VOICES]
    assert set(voice_ids) == {
        "Vivian",
        "Serena",
        "Uncle_Fu",
        "Dylan",
        "Eric",
        "Ryan",
        "Aiden",
        "Ono_Anna",
        "Sohee",
    }
    for v in QWEN3_VOICES:
        for key in ("id", "name", "gender", "region", "style", "recommended"):
            assert key in v

    assert resolve_qwen3_voice("ryan", "male", "en") == "Ryan"
    assert resolve_qwen3_voice("ono_anna", "female", "ja") == "Ono_Anna"
    assert resolve_qwen3_voice("enceladus", "male", "zh") == "Dylan"
    assert resolve_qwen3_voice("ly", "female", "ja") == "Ono_Anna"
    assert resolve_qwen3_voice("", "female", "ko") == "Sohee"


def test_api_languages_endpoint(tmp_path: Path):
    app = create_app(root_dir=tmp_path)
    client = TestClient(app)

    resp = client.get("/api/languages")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["languages"]) == 11
    assert len(data["qwen3_voices"]) == 9
    required_keys = {"code", "iso3", "label", "english_name", "default_engine", "default_male", "default_female"}
    for item in data["languages"]:
        assert required_keys.issubset(item.keys())


def test_rank_subtitles_for_target_lang():
    subs = [
        SubtitleCandidate(id="1", lang="vie", url="http://x/vi.srt", label="Movie.VI.srt"),
        SubtitleCandidate(id="2", lang="eng", url="http://x/en.srt", label="Movie.EN.srt"),
        SubtitleCandidate(id="3", lang="jpn", url="http://x/ja.srt", label="Movie.JA.srt"),
    ]
    ranked_ja = rank_subtitles_for_release(subs, "Movie.2025.1080p.mkv", target_lang="ja")
    assert ranked_ja[0].lang == "jpn"
    assert ranked_ja[1].lang == "eng"

    ranked_vi = rank_subtitles_for_release(subs, "Movie.2025.1080p.mkv", target_lang="vi")
    assert ranked_vi[0].lang == "vie"
    assert ranked_vi[1].lang == "eng"


def test_addon_build_auto_job_request_respects_target_lang():
    stream = StreamCandidate(
        title="Test",
        url="http://example.com/v.mkv",
        filename="Test.1080p.mkv",
        size_bytes=1024,
    )
    cfg_vi = AppConfig(addon_target_lang="vi")
    req_vi = build_auto_job_request(cfg_vi, "movie", "tt1234567", {"name": "Test"}, stream)
    assert req_vi.target_lang == "vi"
    assert req_vi.worker_version == "v8_vieneu"

    cfg_ja = AppConfig(addon_target_lang="ja")
    req_ja = build_auto_job_request(cfg_ja, "movie", "tt1234567", {"name": "Test"}, stream)
    assert req_ja.target_lang == "ja"
    assert req_ja.worker_version == "v10_qwen3"


def test_ffmpeg_metadata_dub_lang(tmp_path: Path, monkeypatch):
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        recorded_cmds.append(list(cmd))
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-media-bytes")

        class _Res:
            returncode = 0
            stderr = ""
            stdout = ""

        return _Res()

    monkeypatch.setattr(media_ffmpeg, "require_binary", lambda name: name)
    monkeypatch.setattr(media_ffmpeg.subprocess, "run", fake_run)

    dub_wav = tmp_path / "dub.wav"
    dub_wav.write_bytes(b"wav")
    sub_srt = tmp_path / "sub.srt"
    sub_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nHello\n", encoding="utf-8")

    media_ffmpeg.mix_dubbed_audio_local("video.mkv", dub_wav, tmp_path / "out.m4a", base_channels=2, dub_lang="jpn")
    assert "language=jpn" in recorded_cmds[-1]

    media_ffmpeg.mux_mkv("video.mkv", dub_wav, tmp_path / "out1.mkv", sub_srt=sub_srt, dub_lang="fra")
    assert recorded_cmds[-1].count("language=fra") == 2  # audio + subtitle

    media_ffmpeg.mux_mkv_copy("video.mkv", dub_wav, tmp_path / "out2.mkv", sub_srt=sub_srt, dub_lang="eng")
    assert recorded_cmds[-1].count("language=eng") == 2

    # Default backward compatibility ("vie")
    media_ffmpeg.mux_mkv_copy("video.mkv", dub_wav, tmp_path / "out3.mkv", sub_srt=sub_srt)
    assert recorded_cmds[-1].count("language=vie") == 2


def test_job_manager_auto_routes_multilang_and_preserves_vi(tmp_path: Path):
    def _run_case(target_lang: str):
        case_dir = tmp_path / f"case_{target_lang}"
        case_dir.mkdir(parents=True, exist_ok=True)
        store = LocalStore(case_dir)
        store.save_config(
            AppConfig(
                library_dir=str(case_dir / "library"),
                tmp_dir=str(case_dir / "tmp"),
                voices_dir=str(case_dir / "voices"),
                colab_full_limit_gb=30.0,
            )
        )
        captured: dict = {}

        class FakeRunner:
            def __init__(self, cfg, work_dir, session_name):
                self.session_name = session_name

            def run_job(self, **kwargs):
                captured["worker_version"] = kwargs["worker_version"]
                captured["target_lang"] = kwargs.get("target_lang")
                captured["cues"] = kwargs["cues"]
                out = Path(kwargs["output_target"])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"fake-mkv-content")
                return {"pipeline_used": "colab_full", "output_path": str(out), "payload": {}}

        jm = JobManager(
            store,
            colab_runner_factory=FakeRunner,
            media_prober=lambda _src: (120.0, [AudioTrackInfo(audio_index=0, stream_index=1, codec="aac", channels=2, language="eng", recommended=True)]),
            sub_prober=lambda _src: [],
            sub_aligner=lambda _v, inp, out, _wd, **_kw: (out.write_text(inp.read_text(encoding="utf-8"), encoding="utf-8"), SyncReport(success=True, method="mock"))[1],
        )

        req = JobCreateRequest(
            stremio_type="movie",
            stremio_id=f"tt9999{target_lang}",
            title=f"Movie {target_lang}",
            video_url="http://example.com/movie.mkv",
            video_size_bytes=500_000_000,
            subtitle_mode="manual",
            subtitle_srt_text="1\n00:00:01,000 --> 00:00:03,000\nHello world!\n",
            target_lang=target_lang,
            force_pipeline="colab_full",
            run_ffsubsync=False,
            narration_mode="dual",
        )
        job = jm.create_job_record(req)
        asyncio.run(jm.execute_job(job, req))
        assert job.status == "completed", f"Job failed: {job.error}"
        item = store.get_library_item(job.library_item_id)
        assert item is not None
        return captured, item

    cap_ja, item_ja = _run_case("ja")
    assert cap_ja["worker_version"] == "v10_qwen3"
    assert cap_ja["target_lang"] == "ja"
    assert item_ja.target_lang == "ja"
    assert all(is_qwen3_voice(c.voice_preset_id) for c in cap_ja["cues"])

    cap_vi, item_vi = _run_case("vi")
    assert cap_vi["worker_version"] == "v8_vieneu"
    assert cap_vi["target_lang"] == "vi"
    assert item_vi.target_lang == "vi"


def test_worker_v10_qwen3_compiles_and_helpers():
    worker_path = Path(__file__).resolve().parent.parent / "src" / "thuyet_minh" / "colab_worker_v10_qwen3.py"
    py_compile.compile(str(worker_path), doraise=True)

    assert worker_v10.resolve_qwen_language("ja") == "Japanese"
    assert worker_v10.resolve_qwen_language("zh") == "Chinese"
    assert worker_v10.resolve_speaker({"voice_preset_id": "Ono_Anna", "gender": "female"}, "ja") == "Ono_Anna"
    assert worker_v10.resolve_speaker({"voice_preset_id": "invalid", "gender": "female"}, "ko") == "Sohee"
    assert worker_v10.clean_text_for_qwen3("<i>[sigh] - Hello</i>") == "Hello."
    assert "anger" in worker_v10.build_qwen_instruct({"emotion": "angry", "tension": 0.9}).lower()
    assert 48 <= worker_v10.compute_max_new_tokens(1500) <= 512
