"""Chế độ thuyết minh 2 giọng nam/nữ (mặc định) và 1 giọng cho OmniVoice v9."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from thuyet_minh.models import JobCreateRequest, SubtitleCue
from thuyet_minh.sdh_matcher import SDHCue
from thuyet_minh.srt_utils import (
    apply_narration_voices,
    direct_narration_with_gemini,
    narration_label,
    narrator_voice_catalog,
)


def _llm(content):
    r = MagicMock()
    r.raise_for_status.return_value = None
    r.json.return_value = {"choices": [{"message": {"content": content}}]}
    return r


def _cues(n):
    return [SubtitleCue(index=i, start_ms=i * 3000, end_ms=i * 3000 + 2000, text=f"Câu {i}") for i in range(1, n + 1)]


def test_default_request_is_dual_narration():
    req = JobCreateRequest(stremio_type="movie", stremio_id="tt1", title="x", video_url="https://x/y.mkv")
    assert (req.narration_mode, req.narrator_male, req.narrator_female) == ("dual", "enceladus", "ly")


def test_narrator_catalog_puts_best_voices_first():
    cat = narrator_voice_catalog()
    assert cat["female"][0]["id"] == "ly" and cat["female"][0]["recommended"]
    assert cat["male"][0]["id"] == "enceladus" and cat["male"][0]["recommended"]
    assert cat["male"][-1]["id"] == "umbriel"  # giọng phản diện xuống cuối
    assert all(not v["recommended"] for v in cat["male"][1:])
    assert narration_label("dual", "enceladus", "ly", "ly") == "Thuyết minh 2 giọng (Thanh Bình & Trúc Ly)"


def test_apply_narration_voices_neutral_delivery_and_fallbacks():
    cues = _cues(3)
    cues[0].gender, cues[1].gender, cues[2].gender = "female", "male", ""
    cues[0].emotion, cues[0].emotion_intensity, cues[0].nonverbal_cue = "anger", 0.9, "[laughter]"
    out = apply_narration_voices(cues, "dual", "khong_ton_tai", "kore", "ly")
    assert [c.voice_preset_id for c in out] == ["kore", "enceladus", "enceladus"]  # giọng lạ -> mặc định
    assert all(c.emotion == "neutral" and c.emotion_intensity < 0.3 and c.nonverbal_cue is None for c in out)
    single = apply_narration_voices(_cues(2), "single", "enceladus", "ly", "algieba")
    assert {(c.voice_preset_id, c.gender) for c in single} == {("algieba", "male")}


@pytest.mark.asyncio
async def test_narration_director_genders_and_sdh_smoothing():
    cues = _cues(4)
    sdh = [SDHCue(index=i, start_ms=i * 3000, end_ms=i * 3000 + 2000, text=f"[KATE] line {i}", speaker_tag="KATE")
           for i in range(1, 5)]
    reply = [{"id": i, "display_text": f"Câu {i}", "speak_text": f"Câu {i} gọn.", "gender": g, "pace": "fast"}
             for i, g in zip(range(1, 5), ["female", "female", "male", "female"], strict=True)]
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as post:
        post.return_value = _llm(json.dumps(reply))
        out = await direct_narration_with_gemini(cues, "https://llm.test/v1", "k", mode="dual", sdh_cues=sdh)
        prompt = post.call_args[1]["json"]["messages"][0]["content"]
        payload = json.loads(post.call_args[1]["json"]["messages"][1]["content"])
    assert "THUYẾT MINH" in prompt and "`gender`" in prompt
    assert "voice_preset_id" not in prompt and "emotion" not in prompt  # không phân vai, không diễn cảm xúc
    assert "KATE" in payload[0]["sdh_context"]
    # 3/4 câu của KATE là nữ -> câu lệch được kéo về nữ
    assert [c.voice_preset_id for c in out] == ["ly"] * 4
    assert out[0].speak_text == "Câu 1 gọn." and out[0].pace == "fast"


@pytest.mark.asyncio
async def test_narration_director_single_mode_and_llm_failure():
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as post:
        post.side_effect = RuntimeError("down")
        out = await direct_narration_with_gemini(_cues(2), "https://llm.test/v1", "k", mode="single",
                                                 narrator_single="enceladus")
        prompt = post.call_args[1]["json"]["messages"][0]["content"]
    assert "`gender`" not in prompt
    assert [(c.speak_text, c.voice_preset_id) for c in out] == [("Câu 1", "enceladus"), ("Câu 2", "enceladus")]


@pytest.mark.asyncio
async def test_v9_job_defaults_to_dual_narration(tmp_path: Path, monkeypatch):
    from test_jobs_download_once import _manager, _req

    from thuyet_minh.config import LocalStore

    def fake_mix_local(video_source, dub_wav, output_audio, **kwargs):
        Path(output_audio).write_bytes(b"MIXED")
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", fake_mix_local)

    store = LocalStore(root_dir=tmp_path)
    events: list = []
    manager, _ = _manager(store, events)
    manager._muxer_copy = manager._muxer  # Instant Mux giả lập (không gọi ffmpeg thật)
    store.config.llm_api_base_url = ""  # test không được gọi LLM thật qua mạng
    store.config.llm_api_key = ""
    req = _req(worker_version="v9_omnivoice")
    job = manager.create_job_record(req)
    await manager.execute_job(job, req)

    assert job.status == "completed", job.logs[-3:]
    assert any("Đang biên tập" in line or "Chưa cấu hình LLM" in line for line in job.logs)
    assert not any("Character Bible" in line for line in job.logs)  # không phân vai
    # Không có LLM/SDH để nhận giới tính -> chỉ giọng nam được dùng -> nhãn ghi đúng là 1 giọng
    assert any("Chưa cấu hình LLM" in line for line in job.logs)
    item = store.get_library_item(job.library_item_id)
    assert item.voice_name == "Thuyết minh 1 giọng (Thanh Bình)"


def test_narrator_ids_are_normalized_and_gender_checked():
    assert narration_label("dual", "Enceladus", "LY", "ly") == "Thuyết minh 2 giọng (Thanh Bình & Trúc Ly)"
    assert narration_label("single", "", "", "BAD") == "Thuyết minh 1 giọng (Trúc Ly)"
    # Giọng nữ đặt vào ô nam (và ngược lại) -> về giọng mặc định đúng giới tính
    out = apply_narration_voices(_cues(2), "dual", "ly", "enceladus", "ly")
    out[0].gender = "female"
    out = apply_narration_voices(out, "dual", "ly", "enceladus", "ly")
    assert [c.voice_preset_id for c in out] == ["ly", "enceladus"]


def test_prompts_force_vietnamese_transliteration_of_foreign_names():
    """Tên nước ngoài nguyên văn (Clarisse, Polyphemus) làm giọng OmniVoice méo: prompt phải bắt phiên âm."""
    from thuyet_minh import srt_utils as su

    for prompt in (su._narration_system_prompt(True), su._narration_system_prompt(False),
                   su._omnivoice_director_system_prompt("", "")):
        assert su._OMNIVOICE_NAME_RULE in prompt
        assert "tên tiếng Anh phổ biến giữ nguyên" not in prompt


def test_single_narration_with_regional_and_studio_presets():
    """Kiểm tra chế độ thuyết minh 1 giọng (Single) với giọng vùng miền và studio presets."""
    from thuyet_minh.srt_utils import _single_narrator

    # 1. Giọng phát thanh viên Studio
    g, vid = _single_narrator("nam_minh")
    assert g == "male" and vid == "nam_minh"
    assert narration_label("single", "", "", "nam_minh") == "Thuyết minh 1 giọng (Nam Minh)"

    g, vid = _single_narrator("hoai_my")
    assert g == "female" and vid == "hoai_my"
    assert narration_label("single", "", "", "hoai_my") == "Thuyết minh 1 giọng (Hoài My)"

    # 2. Giọng vùng miền & độ tuổi đặc thù
    g, vid = _single_narrator("bac_trung_nien")
    assert g == "male" and vid == "bac_trung_nien"
    assert narration_label("single", "", "", "bac_trung_nien") == "Thuyết minh 1 giọng (Bắc Trung Niên)"

    g, vid = _single_narrator("nam_tre")
    assert g == "male" and vid == "nam_tre"
    assert narration_label("single", "", "", "nam_tre") == "Thuyết minh 1 giọng (Nam Trẻ)"

    g, vid = _single_narrator("hue_nu")
    assert g == "female" and vid == "hue_nu"
    assert narration_label("single", "", "", "hue_nu") == "Thuyết minh 1 giọng (Huế Nữ)"

    g, vid = _single_narrator("hue_nam")
    assert g == "male" and vid == "hue_nam"
    assert narration_label("single", "", "", "hue_nam") == "Thuyết minh 1 giọng (Huế Nam)"

    # 3. Gán voice cho SubtitleCues
    cues = _cues(3)
    out = apply_narration_voices(cues, "single", "enceladus", "ly", "hue_nu")
    assert all(c.voice_preset_id == "hue_nu" and c.gender == "female" for c in out)
    assert all(c.character == "Thuyết minh nữ" for c in out)

    out_male = apply_narration_voices(_cues(2), "single", "enceladus", "ly", "bac_trung_nien")
    assert all(c.voice_preset_id == "bac_trung_nien" and c.gender == "male" for c in out_male)
    assert all(c.character == "Thuyết minh nam" for c in out_male)


@pytest.mark.asyncio
async def test_default_job_uses_vieneu_worker(tmp_path: Path, monkeypatch):
    """Xác nhận job tạo mặc định không chỉ định worker_version tự động dùng v8_vieneu."""
    from test_jobs_download_once import _manager, _req

    from thuyet_minh.config import LocalStore
    from thuyet_minh.models import DEFAULT_WORKER_VERSION

    def fake_mix_local(video_source, dub_wav, output_audio, **kwargs):
        Path(output_audio).write_bytes(b"MIXED")
        return Path(output_audio)

    monkeypatch.setattr("thuyet_minh.media_ffmpeg.mix_dubbed_audio_local", fake_mix_local)

    store = LocalStore(root_dir=tmp_path)
    events: list = []
    manager, _ = _manager(store, events)
    manager._muxer_copy = manager._muxer
    store.config.llm_api_base_url = ""
    store.config.llm_api_key = ""

    # Yêu cầu mặc định: không truyền worker_version
    req = _req()
    assert req.worker_version == DEFAULT_WORKER_VERSION
    assert req.worker_version == "v8_vieneu"

    job = manager.create_job_record(req)
    await manager.execute_job(job, req)
    assert any("v8 VieNeu" in line for line in job.logs)


def test_omnivoice_voice_gender_comprehensive_coverage():
    """Kiểm tra omnivoice_voice_gender nhận diện đúng giới tính cho tất cả giọng VieNeu, studio và vùng miền."""
    from thuyet_minh.srt_utils import omnivoice_voice_gender

    # Giọng nữ: phải trả về 'female' (không bị ép về 'male')
    female_voices = [
        "hoai_my", "hoài my", "hoài_my",
        "mai_anh", "mai anh",
        "truc_ly", "trúc ly", "trúc_ly", "ly",
        "thuy_dung", "thùy dung", "thùy_dung",
        "ngoc_huyen", "ngọc huyền", "ngọc_huyền",
        "my_duyen", "mỹ duyên", "mỹ_duyên",
        "hue_nu", "huế nữ", "huế_nữ",
        "nu_bac", "nu_bac_chinh", "nu_trung", "nu_nam",
        "preset_vi_female", "preset_vi_female_low", "preset_vi_child_girl",
    ]
    for v in female_voices:
        assert omnivoice_voice_gender(v) == "female", f"Giọng nữ {v} bị gán sai giới tính"

    # Giọng nam: phải trả về 'male'
    male_voices = [
        "nam_minh", "nam minh",
        "hai_dang", "hải đăng", "hải_đăng",
        "minh_quan", "minh quân", "minh_quân", "enceladus",
        "anh_khoi", "anh khôi", "anh_khôi",
        "manh_dung", "mạnh dũng", "mạnh_dũng",
        "thai_son", "thái sơn", "thái_sơn",
        "duc_tri", "đức trí", "đức_trí",
        "bac_trung_nien", "bắc trung niên", "bắc_trung_niên",
        "nam_tre", "nam trẻ", "hue_nam", "huế nam",
        "preset_vi_male", "preset_vi_child_boy",
    ]
    for v in male_voices:
        assert omnivoice_voice_gender(v) == "male", f"Giọng nam {v} bị gán sai giới tính"


def test_accented_and_spaced_narrator_resolutions():
    """Kiểm tra phân giải giọng đọc có dấu tiếng Việt và có khoảng trắng."""
    from thuyet_minh.srt_utils import _resolve_narrator, _single_narrator

    # 1. _resolve_narrator với tên có dấu tiếng Việt
    assert _resolve_narrator("hoài my", "female") == "hoai_my"
    assert _resolve_narrator("trúc ly", "female") == "truc_ly"
    assert _resolve_narrator("hải đăng", "male") == "hai_dang"
    assert _resolve_narrator("minh quân", "male") == "minh_quan"
    assert _resolve_narrator("thùy dung", "female") == "thuy_dung"

    # 2. _single_narrator với tên có dấu tiếng Việt
    g1, vid1 = _single_narrator("hoài my")
    assert g1 == "female" and vid1 == "hoai_my"
    assert narration_label("single", "", "", "hoài my") == "Thuyết minh 1 giọng (Hoài My)"

    g2, vid2 = _single_narrator("hải đăng")
    assert g2 == "male" and vid2 == "hai_dang"
    assert narration_label("single", "", "", "hải đăng") == "Thuyết minh 1 giọng (Hải Đăng)"

    assert narration_label("dual", "hải đăng", "hoài my", "") == "Thuyết minh 2 giọng (Hải Đăng & Hoài My)"


def test_manual_cast_and_series_cast_preserves_female_gender():
    """Xác minh manual casting và series cast bảo toàn giới tính female khi dùng giọng VieNeu."""
    from thuyet_minh.models import SeriesCast
    from thuyet_minh.series_cast import update_series_cast
    from thuyet_minh.srt_utils import apply_manual_casting

    # 1. apply_manual_casting
    bible = {"characters": [{"name": "Sally", "gender": "female", "voice_preset_id": "ly"}]}
    updated_bible = apply_manual_casting(bible, {"Sally": "hoai_my"})
    assert updated_bible["characters"][0]["gender"] == "female"
    assert updated_bible["characters"][0]["voice_preset_id"] == "hoai_my"

    # 2. update_series_cast
    cast = SeriesCast(series_id="tt12324366")
    cues = [
        SubtitleCue(
            index=i,
            start_ms=i * 1000,
            end_ms=i * 1000 + 800,
            text="Lời thoại",
            character="Sally",
            voice_preset_id="hoai_my",
            voice_actor="hoai_my",
            gender="female",
        )
        for i in range(1, 5)
    ]
    updated_cast = update_series_cast(cast, None, cues, "1:1", speaker_map={"Sally": "hoai_my"})
    assert updated_cast.characters[0].name == "Sally"
    assert updated_cast.characters[0].gender == "female"
    assert updated_cast.characters[0].voice_id == "hoai_my"


def test_job_create_request_empty_or_none_worker_version():
    """Kiểm tra JobCreateRequest tự động ép empty hoặc None về DEFAULT_WORKER_VERSION."""
    from thuyet_minh.models import DEFAULT_WORKER_VERSION

    req_empty = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt1",
        title="Test Movie",
        video_url="http://example.com/video.mkv",
        worker_version="",  # type: ignore[arg-type]
    )
    assert req_empty.worker_version == DEFAULT_WORKER_VERSION
    assert req_empty.worker_version == "v8_vieneu"

    req_none = JobCreateRequest(
        stremio_type="movie",
        stremio_id="tt2",
        title="Test Movie 2",
        video_url="http://example.com/video.mkv",
        worker_version=None,  # type: ignore[arg-type]
    )
    assert req_none.worker_version == DEFAULT_WORKER_VERSION
    assert req_none.worker_version == "v8_vieneu"


