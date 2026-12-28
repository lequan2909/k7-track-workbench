"""Unit tests cho colab_worker_v9_omnivoice (không cần GPU / torch / omnivoice thật)."""

import json
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from thuyet_minh import colab_worker_v9_omnivoice as w

# Từ vựng instruct hợp lệ của OmniVoice Voice Design (omnivoice/utils/voice_design.py)
_VALID_INSTRUCT_ITEMS = {
    "male", "female",
    "child", "teenager", "young adult", "middle-aged", "elderly",
    "very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch",
    "whisper",
}


def test_emit_has_runner_prefix(capsys):
    w.emit("done_audio_only", {"audio_remote_path": "/content/job/x.flac"})
    line = capsys.readouterr().out.strip()
    assert line.startswith("[THUYETMINH] ")
    payload = json.loads(line[len("[THUYETMINH] ") :])
    assert payload["event"] == "done_audio_only"


def test_instructs_use_valid_vocabulary():
    for speaker, instruct in w.OMNIVOICE_INSTRUCTS.items():
        items = [i.strip() for i in instruct.split(",")]
        assert set(items) <= _VALID_INSTRUCT_ITEMS, (speaker, instruct)
    assert w.resolve_voice_instruct("unknown", "female").startswith("female")
    assert w.resolve_voice_instruct("", "male").startswith("male")


def test_text_prompt_drops_unsupported_tags_and_maps_nonverbal():
    # Nhãn nghỉ và [breath] không được OmniVoice hỗ trợ -> bị loại khỏi văn bản
    assert w.normalize_for_omnivoice("[0.5] Xin chào [breath] bạn có 2 con mèo") == "Xin chào bạn có hai con mèo"
    assert w.normalize_for_omnivoice("[laughter] Hay đấy!") == "[laughter] Hay đấy!"
    assert w.build_omnivoice_text_prompt("Thật sao?", "[cười]") == "[laughter] Thật sao?"
    assert w.build_omnivoice_text_prompt("Ừ.", "[hắng giọng]") == "Ừ."
    assert w.build_omnivoice_text_prompt("[0.5]", None) == ""


def test_guidance_and_speed_ranges():
    assert w.resolve_guidance_scale(0.0) == 1.8
    assert w.resolve_guidance_scale(0.5) == 2.2
    assert w.resolve_guidance_scale(1.0) == 2.6
    assert 0.8 <= w.resolve_speaking_rate("very_slow", 0.5) <= 1.3
    assert w.resolve_speaking_rate("very_fast", 2.0) == 1.3


def test_pause_offset_only_uses_free_slot_time():
    assert w.compute_pause_offset_ms(0, 1000, 3000) == 0
    assert w.compute_pause_offset_ms(600, 1000, 3000) == 600
    assert w.compute_pause_offset_ms(600, 2800, 3000) == 150
    assert w.compute_pause_offset_ms(600, 3000, 3000) == 0


def _write_wav(path: Path, seconds: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(np.zeros(int(24000 * seconds), dtype=np.int16).tobytes())


def test_resolve_ref_emotion_delivery_and_children(tmp_path):
    for emo in ("normal", "angry", "sad", "happy"):
        _write_wav(tmp_path / "fenrir" / f"{emo}.wav")
    _write_wav(tmp_path / "ly" / "normal.wav")

    assert w.resolve_omnivoice_ref(tmp_path, "fenrir", "anger", emotion_intensity=0.8).name == "angry.wav"
    assert w.resolve_omnivoice_ref(tmp_path, "fenrir", "joy", delivery="broken").name == "sad.wav"
    # Cảm xúc nhẹ -> giọng normal
    assert w.resolve_omnivoice_ref(tmp_path, "fenrir", "anger", emotion_intensity=0.1).name == "normal.wav"
    # Speaker lạ -> diễn viên mặc định theo giới tính
    assert w.resolve_omnivoice_ref(tmp_path, "unknown", "sadness", gender="female").parent.name == "ly"
    # Trẻ em luôn dùng Voice Design, không rơi về giọng người lớn
    assert w.resolve_omnivoice_ref(tmp_path, "tre_em_trai", "neutral") is None


def test_make_batches_groups_by_guidance_and_size():
    items = [
        w.SynthItem(idx=i, text="x" * (i + 1), start_ms=0, slot_ms=1000, speed=1.0,
                    guidance=1.8 if i % 2 else 2.6, voice_key="k")
        for i in range(10)
    ]
    batches = w.make_batches(items, batch_size=3)
    assert sum(len(b) for b in batches) == 10
    for b in batches:
        assert len(b) <= 3
        assert len({it.guidance for it in b}) == 1


def test_trim_silence_np():
    audio = np.concatenate([np.zeros(2400), np.full(4800, 0.5), np.zeros(4800)]).astype(np.float32)
    trimmed = w.trim_silence_np(audio)
    assert 4800 <= trimmed.size <= 4800 + int(24000 * 0.07)


# ---------------------------------------------------------------------------
# Chạy thử main() với model giả lập
# ---------------------------------------------------------------------------

class _FakeModel:
    """Sinh sóng sin: 0.08s/ký tự chia speed, hoặc đúng `duration` nếu được truyền."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate(self, text, language=None, voice_clone_prompt=None, instruct=None,
                 speed=None, duration=None, generation_config=None, **_):
        texts = text if isinstance(text, list) else [text]
        self.calls.append({"n": len(texts), "duration": duration, "instruct": instruct,
                           "prompts": voice_clone_prompt})
        out = []
        for i, t in enumerate(texts):
            if duration is not None:
                sec = duration[i] if isinstance(duration, list) else duration
            else:
                sp = speed[i] if isinstance(speed, list) else (speed or 1.0)
                sec = 0.08 * len(t) / sp
            n = int(24000 * sec)
            out.append(0.3 * np.sin(np.linspace(0, 440 * 2 * np.pi * sec, n)).astype(np.float32))
        return out

    def create_voice_clone_prompt(self, ref_audio, ref_text=None, **_):
        return {"ref": str(ref_audio)[:40], "text": ref_text}


@pytest.fixture
def fake_runtime(tmp_path, monkeypatch):
    fake_omni = types.ModuleType("omnivoice")
    fake_omni.OmniVoiceGenerationConfig = lambda **kw: dict(kw)
    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda a: a
    fake_torch.cuda = types.SimpleNamespace(empty_cache=lambda: None, is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "omnivoice", fake_omni)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    job_dir = tmp_path / "job"
    bank = job_dir / "omnivoice_bank"
    for emo in ("normal", "angry"):
        _write_wav(bank / "fenrir" / f"{emo}.wav")
    (bank / ".ready").write_text("ok")

    model = _FakeModel()
    monkeypatch.setattr(w, "JOB_DIR", job_dir)
    monkeypatch.setattr(w, "CONFIG_PATH", tmp_path / "cfg.json")
    monkeypatch.setattr(w, "ensure_omnivoice_installed", lambda: None)
    monkeypatch.setattr(w, "load_omnivoice_model", lambda use_compile=False: model)
    return model, job_dir


def test_main_batches_refits_overflow_and_exports(fake_runtime, tmp_path, capsys):
    model, job_dir = fake_runtime
    cues = [
        # Câu ngắn vừa khung
        {"start_ms": 0, "end_ms": 2000, "speak_text": "Xin chào.", "voice_preset_id": "fenrir",
         "gender": "male", "emotion": "anger", "emotion_intensity": 0.8, "pause_before_ms": 300},
        # Câu rất dài trong khung 1.5s -> phải sinh lại bằng duration=
        {"start_ms": 3000, "end_ms": 4500, "speak_text": "Đây là một câu thoại rất dài " * 3,
         "voice_preset_id": "fenrir", "gender": "male", "emotion": "neutral"},
        # Trẻ em -> Voice Design + khóa giọng
        {"start_ms": 6000, "end_ms": 8000, "speak_text": "Mẹ ơi!", "voice_preset_id": "tre_em_gai",
         "gender": "female", "nonverbal_cue": "[cười]"},
        # Câu rỗng sau chuẩn hóa -> bỏ qua
        {"start_ms": 9000, "end_ms": 9500, "speak_text": "[0.5]", "voice_preset_id": "fenrir"},
    ]
    (tmp_path / "cfg.json").write_text(json.dumps({"cues": cues, "total_ms": 12000}), encoding="utf-8")

    w.main()

    events = [
        json.loads(line[len("[THUYETMINH] ") :])
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[THUYETMINH] ")
    ]
    names = [e["event"] for e in events]
    assert "done_audio_only" in names
    assert "error" not in names
    assert events[[e["event"] for e in events].index("tts_progress")]["total"] == 4

    # Câu tràn khung được đọc lại bằng speed (không nén bằng duration=)
    assert any("đọc lại nhanh hơn nhẹ" in e.get("message", "") for e in events)
    assert all(c["duration"] is None for c in model.calls)
    # Voice Design dùng instruct hợp lệ cho trẻ em, sau đó clone bằng prompt đã khóa
    assert any(c["instruct"] == w.OMNIVOICE_INSTRUCTS["tre_em_gai"] for c in model.calls)
    assert all(c["instruct"] is None for c in model.calls if c["prompts"] is not None)

    out = job_dir / "dubbed_chunk.flac"
    assert out.is_file() and out.stat().st_size > 0
    # Câu tràn khung được rút ngắn nhưng không ép quá MAX_REFIT_SPEED x MAX_ATEMPO (tránh méo giọng)
    long_clip = job_dir / "omnivoice_clips" / "clip_00001.wav"
    natural_ms = 0.08 * len(w.build_omnivoice_text_prompt(cues[1]["speak_text"], None)) * 1000
    clip_ms = w.get_audio_duration_ms(long_clip)
    assert clip_ms < natural_ms
    assert clip_ms >= natural_ms / (w.MAX_REFIT_SPEED * w.MAX_ATEMPO) - 100


def test_main_refit_brings_moderate_overflow_into_slot(fake_runtime, tmp_path):
    _model, job_dir = fake_runtime
    # ~2.6s tự nhiên trong khung 2.4s (dur 2000 * 1.2) -> đọc lại nhanh hơn nhẹ là vừa khung
    cues = [{"start_ms": 0, "end_ms": 2000, "speak_text": "Chúng ta phải đi ngay bây giờ", "voice_preset_id": "fenrir"}]
    (tmp_path / "cfg.json").write_text(json.dumps({"cues": cues, "total_ms": 5000}), encoding="utf-8")
    w.main()
    slot = w.compute_target_slot_ms(cues, 0)
    assert w.get_audio_duration_ms(job_dir / "omnivoice_clips" / "clip_00000.wav") <= slot * 1.05


def test_slot_uses_free_gap_until_next_line():
    # Phụ đề hiện 1.2s nhưng 5.3s sau mới tới câu kế: được đọc trong khoảng trống (tối đa dur + 3s)
    cues = [{"start_ms": 0, "end_ms": 1200, "slot_max_ms": 5220}, {"start_ms": 5300, "end_ms": 6000}]
    assert w.compute_target_slot_ms(cues, 0) == 4200
    # Không có slot_max_ms (request cũ): giữ cách tính cũ
    assert w.compute_target_slot_ms([{"start_ms": 0, "end_ms": 1200}, {"start_ms": 5300}], 0) == 1550


def test_main_pushes_next_line_instead_of_overlapping(fake_runtime, tmp_path, capsys, monkeypatch):
    _model, _job_dir = fake_runtime
    placed: list = []
    real_timeline = w.create_sample_accurate_timeline_24k
    monkeypatch.setattr(w, "create_sample_accurate_timeline_24k", lambda p, out, total: (placed.extend(p), real_timeline(p, out, total))[1])
    long = "Chúng ta không thể để cậu ấy rơi vào bẫy của lão ta được"  # ~4.6s tự nhiên
    cues = [{"start_ms": 0, "end_ms": 3000, "slot_max_ms": 3500, "speak_text": long, "voice_preset_id": "fenrir"},
            {"start_ms": 3600, "end_ms": 5000, "slot_max_ms": 4000, "speak_text": "Bác xin lỗi.", "voice_preset_id": "fenrir"}]
    (tmp_path / "cfg.json").write_text(json.dumps({"cues": cues, "total_ms": 9000}), encoding="utf-8")
    w.main()
    (s0, c0), (s1, _c1) = sorted(placed)
    end0 = s0 + w.get_audio_duration_ms(c0)
    assert s1 >= min(end0 + 60, 3600 + w.MAX_PUSH_MS)  # không đọc chồng câu trước
    assert s1 <= 3600 + w.MAX_PUSH_MS  # lùi có giới hạn, không trôi tích lũy


def test_main_clips_mode_exports_tar_without_refit(fake_runtime, tmp_path, capsys, monkeypatch):
    import tarfile

    model, job_dir = fake_runtime
    real_synth_text = "Đây là một câu truyện rất dài " * 3  # dài hơn mọi khung nhưng không bị refit
    cues = [
        {"start_ms": 0, "end_ms": 0, "speak_text": real_synth_text, "voice_preset_id": "fenrir"},
        {"start_ms": 0, "end_ms": 0, "speak_text": "LOI", "voice_preset_id": "fenrir"},
        {"start_ms": 0, "end_ms": 0, "speak_text": "Hết.", "voice_preset_id": "fenrir"},
    ]
    orig_generate = model.generate

    def generate(text, **kw):
        texts = text if isinstance(text, list) else [text]
        if any("LOI" in t for t in texts):
            raise RuntimeError("boom")
        return orig_generate(text, **kw)

    monkeypatch.setattr(model, "generate", generate)
    monkeypatch.setattr(w, "atempo_fit", lambda *a, **k: pytest.fail("atempo không được gọi ở chế độ clips"))
    cfg = {"cues": cues, "timing": "clips", "omnivoice_batch_size": 1}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")

    w.main()

    events = [
        json.loads(line[len("[THUYETMINH] ") :])
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[THUYETMINH] ")
    ]
    assert "error" not in [e["event"] for e in events]
    assert all(c["duration"] is None for c in model.calls)  # không sinh lại tràn khung
    assert not (job_dir / "dubbed_chunk.flac").exists()
    assert not (job_dir / "dub_voice_24k.wav").exists()

    done = next(e for e in events if e["event"] == "done_audio_only")
    tar_path = job_dir / "story_clips.tar"
    assert done["audio_remote_path"] == str(tar_path)
    assert done["total_cues"] == 3
    assert done["failed"] == [1]
    assert done["size_bytes"] == tar_path.stat().st_size > 0

    manifest = json.loads((job_dir / "omnivoice_clips" / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"0", "2"}
    assert manifest["0"]["file"] == "clip_00000.wav"
    natural_ms = 0.08 * len(w.build_omnivoice_text_prompt(real_synth_text, None)) * 1000
    assert manifest["0"]["ms"] > natural_ms * 0.8  # giữ độ dài tự nhiên
    with tarfile.open(tar_path) as tar:
        assert sorted(tar.getnames()) == ["clip_00000.wav", "clip_00002.wav", "manifest.json"]


def test_load_model_prefers_g_omnivoice_and_falls_back(monkeypatch):
    import sys
    import types

    loaded: list[str] = []

    class FakeModel:
        def generate(self, **kw):
            return None

    class FakeOmniVoice:
        @staticmethod
        def from_pretrained(model_id, **kw):
            loaded.append(model_id)
            if model_id == w.OMNIVOICE_MODEL and fail["g"]:
                raise OSError("401 gated repo")
            return FakeModel()

    fake_torch = types.SimpleNamespace(
        float16="f16", float32="f32", cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "omnivoice", types.SimpleNamespace(OmniVoice=FakeOmniVoice))
    monkeypatch.setattr(w, "emit", lambda *a, **k: None)

    fail = {"g": False}
    w.load_omnivoice_model()
    assert loaded == ["g-group-ai-lab/g-omnivoice"]
    fail["g"], loaded[:] = True, []
    w.load_omnivoice_model()
    assert loaded == ["g-group-ai-lab/g-omnivoice", "k2-fsa/OmniVoice"]


def test_normalize_level_equalizes_loud_and_quiet_lines():
    t = np.arange(w.SAMPLE_RATE) / w.SAMPLE_RATE
    tone = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    quiet, loud = tone * 0.06, tone * 0.6  # chênh 20dB (trong giới hạn tăng tối đa 12dB)
    silence = np.zeros(w.SAMPLE_RATE // 2, dtype=np.float32)

    def rms_db(x):
        return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)))

    q = w.normalize_level_np(np.concatenate([silence, quiet]))[silence.size:]  # khoảng lặng không kéo lệch mức
    lo = w.normalize_level_np(loud)
    assert abs(rms_db(q) - rms_db(lo)) < 1.0
    assert abs(rms_db(lo) - (-20.0)) < 1.0
    assert np.max(np.abs(w.normalize_level_np(tone))) <= 0.89 + 1e-6
    assert w.normalize_level_np(np.zeros(1000, dtype=np.float32)).max() == 0


# ---------------------------------------------------------------------------
# Tạo giọng từ mô tả (timing == "design") và ASR lười cho clip thiếu transcript
# ---------------------------------------------------------------------------

def _events(capsys) -> list[dict]:
    return [
        json.loads(line[len("[THUYETMINH] ") :])
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[THUYETMINH] ")
    ]


def test_normalize_design_instruct_vocabulary():
    assert w.normalize_design_instruct("Female, young adult,  high pitch") == "female, young adult, high pitch"
    assert w.normalize_design_instruct("male, whisper") == "male, whisper"
    assert w.normalize_design_instruct("male, female") is None  # 2 mục cùng nhóm
    assert w.normalize_design_instruct("male, british accent") is None
    assert w.normalize_design_instruct("") is None
    assert w.normalize_design_instruct("male,, low pitch") is None
    for instruct in w.OMNIVOICE_INSTRUCTS.values():
        assert w.normalize_design_instruct(instruct) == instruct


def test_main_design_mode_exports_candidates(fake_runtime, tmp_path, capsys, monkeypatch):
    import tarfile

    model, job_dir = fake_runtime
    monkeypatch.setattr(w, "ensure_omnivoice_bank", lambda *a: pytest.fail("design không cần bank"))
    cfg = {
        "timing": "design",
        "omnivoice_batch_size": 2,
        "design_items": [
            {"key": "v0_c0", "instruct": "female, young adult, high pitch", "text": "Xin chào."},
            {"key": "v0_c1", "instruct": "female, young adult, high pitch", "text": ""},
            {"key": "v1_c0", "instruct": "male, british accent", "text": "Chào."},  # sai từ vựng
            {"key": "../x", "instruct": "male", "text": "Chào."},  # khóa không hợp lệ
        ],
    }
    (tmp_path / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")

    w.main()

    events = _events(capsys)
    assert "error" not in [e["event"] for e in events]
    # Chỉ ứng viên hợp lệ tới model, bằng instruct, không clone
    assert sum(c["n"] for c in model.calls if c["instruct"]) == 2
    assert all(c["prompts"] is None for c in model.calls)
    assert all(set(c["instruct"]) == {"female, young adult, high pitch"} for c in model.calls if c["instruct"])

    done = next(e for e in events if e["event"] == "done_audio_only")
    tar_path = job_dir / "voice_design.tar"
    assert done["audio_remote_path"] == str(tar_path)
    assert sorted(done["failed"]) == ["../x", "v1_c0"]
    assert done["transcripts"] == {}
    with tarfile.open(tar_path) as tar:
        assert sorted(tar.getnames()) == ["manifest.json", "v0_c0.wav", "v0_c1.wav"]
    manifest = json.loads((job_dir / "omnivoice_clips" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["v0_c0"]["file"] == "v0_c0.wav" and manifest["v0_c0"]["ms"] > 0
    # Câu rỗng -> câu mẫu mặc định (dài hơn "Xin chào.")
    assert manifest["v0_c1"]["ms"] > manifest["v0_c0"]["ms"]


def test_main_design_mode_all_invalid_is_error(fake_runtime, tmp_path, capsys):
    cfg = {"timing": "design", "design_items": [{"key": "v0_c0", "instruct": "robot"}]}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(SystemExit):
        w.main()
    assert "error" in [e["event"] for e in _events(capsys)]


def _clips_cfg(tmp_path, voice="my_0a1b2c3d"):
    cues = [{"speak_text": "Xin chào.", "voice_preset_id": voice, "gender": "female"}]
    (tmp_path / "cfg.json").write_text(json.dumps({"cues": cues, "timing": "clips"}), encoding="utf-8")


def test_lazy_asr_transcribes_once_and_reports(fake_runtime, tmp_path, capsys, monkeypatch):
    model, job_dir = fake_runtime
    bank = job_dir / "omnivoice_bank"
    _write_wav(bank / "my_0a1b2c3d" / "normal.wav")  # không có .txt
    _write_wav(bank / "fenrir" / "sad.wav")
    (bank / "fenrir" / "normal.txt").write_text("Câu mẫu có sẵn.", encoding="utf-8")
    asr = {"loads": 0, "clone_ref_texts": []}

    def load_asr_model():
        asr["loads"] += 1

    def create_voice_clone_prompt(ref_audio, ref_text=None, **_):
        asr["clone_ref_texts"].append(ref_text)
        return types.SimpleNamespace(ref_text=ref_text or "Lời nhận dạng.")

    monkeypatch.setattr(model, "load_asr_model", load_asr_model, raising=False)
    monkeypatch.setattr(model, "create_voice_clone_prompt", create_voice_clone_prompt)
    cues = [
        {"speak_text": "Một.", "voice_preset_id": "my_0a1b2c3d", "gender": "female"},
        {"speak_text": "Hai.", "voice_preset_id": "fenrir", "emotion": "sad", "emotion_intensity": 0.9},
        {"speak_text": "Ba.", "voice_preset_id": "fenrir", "emotion": "neutral"},
    ]
    (tmp_path / "cfg.json").write_text(json.dumps({"cues": cues, "timing": "clips"}), encoding="utf-8")

    w.main()

    done = next(e for e in _events(capsys) if e["event"] == "done_audio_only")
    assert asr["loads"] == 1  # 2 clip thiếu transcript nhưng chỉ nạp ASR 1 lần
    assert sorted(asr["clone_ref_texts"], key=str) == sorted([None, None, "Câu mẫu có sẵn."], key=str)
    assert done["transcripts"] == {"my_0a1b2c3d/normal": "Lời nhận dạng.", "fenrir/sad": "Lời nhận dạng."}
    assert all(c["instruct"] is None for c in model.calls)


def test_lazy_asr_failure_falls_back_to_instruct(fake_runtime, tmp_path, capsys, monkeypatch):
    model, job_dir = fake_runtime
    _write_wav(job_dir / "omnivoice_bank" / "my_0a1b2c3d" / "normal.wav")

    def load_asr_model():
        raise RuntimeError("no whisper")

    monkeypatch.setattr(model, "load_asr_model", load_asr_model, raising=False)
    _clips_cfg(tmp_path)

    w.main()

    events = _events(capsys)
    assert any("Whisper ASR" in e.get("message", "") and "instruct" in e.get("message", "") for e in events)
    done = next(e for e in events if e["event"] == "done_audio_only")
    assert done["failed"] == [] and done["transcripts"] == {}
    assert model.calls[-1]["instruct"] == [w.resolve_voice_instruct("my_0a1b2c3d", "female")]


def test_transcript_from_model_asr_when_prompt_hides_it(fake_runtime, tmp_path, capsys, monkeypatch):
    model, job_dir = fake_runtime
    _write_wav(job_dir / "omnivoice_bank" / "my_0a1b2c3d" / "normal.wav")
    monkeypatch.setattr(model, "load_asr_model", lambda: None, raising=False)
    monkeypatch.setattr(model, "_asr_pipe", lambda path: {"text": " Whisper nói. "}, raising=False)
    _clips_cfg(tmp_path)

    w.main()

    done = next(e for e in _events(capsys) if e["event"] == "done_audio_only")
    assert done["transcripts"] == {"my_0a1b2c3d/normal": "Whisper nói."}


def test_custom_voice_falls_back_to_own_instruct_and_asr_released(fake_runtime, tmp_path, capsys, monkeypatch):
    model, job_dir = fake_runtime
    _write_wav(job_dir / "omnivoice_bank" / "my_0a1b2c3d" / "normal.wav")
    _write_wav(job_dir / "omnivoice_bank" / "my_0a1b2c3e" / "normal.wav")
    monkeypatch.setattr(model, "load_asr_model", lambda: None, raising=False)
    monkeypatch.setattr(model, "_asr_pipe", lambda path: {"text": "x"}, raising=False)

    def clone(ref_audio, ref_text=None, **_):
        if "my_0a1b2c3d" in str(ref_audio):
            raise RuntimeError("clip hỏng")
        return types.SimpleNamespace(ref_text="Lời.")

    monkeypatch.setattr(model, "create_voice_clone_prompt", clone)
    cues = [
        {"speak_text": "Một.", "voice_preset_id": "my_0a1b2c3d", "gender": "female"},
        {"speak_text": "Hai.", "voice_preset_id": "my_0a1b2c3e", "gender": "male"},
    ]
    custom = {"my_0a1b2c3d": "female, child, very high pitch", "my_0a1b2c3e": "robot"}
    (tmp_path / "cfg.json").write_text(json.dumps({"cues": cues, "timing": "clips", "custom_instructs": custom}), encoding="utf-8")

    w.main()

    assert any(c["instruct"] == ["female, child, very high pitch"] for c in model.calls)
    assert model._asr_pipe is None  # Whisper đã được nhả khỏi GPU trước khi sinh
    # instruct sai từ vựng: bỏ qua, về instruct theo giới tính
    assert w.resolve_voice_instruct("my_0a1b2c3e", "male", custom) == w.resolve_voice_instruct("x", "male")


def test_edge_rasp_detects_noisy_edges():
    sr = 24000
    t = np.arange(sr) / sr
    clean = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    assert w.edge_rasp_pct(clean) < 1.0
    rng = np.random.default_rng(0)
    noisy = clean.copy()
    noisy[-4800:] = rng.normal(0, 0.3, 4800).astype(np.float32)  # 0.2s cuối toàn tiếng rè
    assert w.edge_rasp_pct(noisy) > w.RASP_MAX_PCT


def test_make_batches_solo_short_and_groups_similar_lengths():
    def item(i, text):
        return w.SynthItem(idx=i, text=text, start_ms=0, slot_ms=3000, speed=1.0, guidance=1.8, voice_key="k")
    short = item(0, "Nhà Tiên Tri.")
    a = item(1, "Một câu khá dài gồm khoảng mười hai chữ để thử gộp lô nhé")
    b = item(2, "Một câu khá dài khác cũng khoảng mười hai chữ để gộp lô")
    huge = item(3, "Câu này dài gấp nhiều lần " * 6)
    batches = w.make_batches([short, a, b, huge], batch_size=8)
    assert [short] in batches  # câu ngắn đọc riêng
    assert any({id(x) for x in bt} == {id(a), id(b)} for bt in batches)  # câu dài gần nhau gộp lô
    assert [huge] in batches  # câu dài gấp nhiều lần không gộp chung


def test_main_rereads_lines_with_raspy_edges(fake_runtime, tmp_path, capsys):
    model, job_dir = fake_runtime
    real_generate = model.generate
    seen: dict[str, int] = {}

    def raspy_first(text, **kw):
        out = real_generate(text, **kw)
        texts = text if isinstance(text, list) else [text]
        rng = np.random.default_rng(1)
        for i, t in enumerate(texts):
            if "Tiên Tri" in t:
                seen[t] = seen.get(t, 0) + 1
                if seen[t] == 1:  # lần đầu sinh rè ở cuối câu, lần đọc lại thì sạch
                    out[i] = np.concatenate([out[i], rng.normal(0, 0.3, 4800).astype(np.float32)])
        return out

    model.generate = raspy_first
    cues = [{"start_ms": 0, "end_ms": 3000, "speak_text": "Nhà Tiên Tri.", "voice_preset_id": "fenrir"}]
    (tmp_path / "cfg.json").write_text(json.dumps({"cues": cues, "total_ms": 5000}), encoding="utf-8")
    w.main()
    out = capsys.readouterr().out
    assert "Đã khắc phục 1/1 câu rè" in out
    clip = job_dir / "omnivoice_clips" / "clip_00000.wav"
    with wave.open(str(clip)) as f:
        audio = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768
    assert w.edge_rasp_pct(audio) <= w.RASP_MAX_PCT


# ===========================================================================
# Milestone M2: Bộ kiểm thử Anti-Rasp, Cushioning, Solo Batching & Dynamic CFG
# ===========================================================================


def test_cushion_short_text_variations():
    """Kiểm tra hàm đệm mềm cushion_short_text cho các câu thoại ngắn."""
    # Câu 1-3 từ: được đệm ... đầu và cuối
    assert w.cushion_short_text("Được.") == "... Được. ..."
    assert w.cushion_short_text("Đi mau!") == "... Đi mau! ..."
    assert w.cushion_short_text("Tôi hiểu rồi.") == "... Tôi hiểu rồi. ..."

    # Câu đúng 6 từ (ngưỡng tối đa CUSHION_MAX_WORDS)
    assert w.cushion_short_text("Chúng ta cùng đi về nhà.") == "... Chúng ta cùng đi về nhà. ..."

    # Câu > 6 từ: giữ nguyên không đệm
    assert w.cushion_short_text("Chúng ta cùng đi về nhà ăn cơm tối.") == "Chúng ta cùng đi về nhà ăn cơm tối."

    # Câu có tag phi ngôn ngữ: bóc tách từ sạch để đếm, bảo toàn tag
    assert w.cushion_short_text("[laughter] Hay đấy!") == "... [laughter] Hay đấy! ..."

    # Câu đã có sẵn dấu chấm lửng: không đệm trùng lặp
    assert w.cushion_short_text("... Chờ đã ...") == "... Chờ đã ..."

    # Chuỗi rỗng hoặc chỉ khoảng trắng
    assert w.cushion_short_text("") == ""
    assert w.cushion_short_text("   ") == "   "


def test_resolve_guidance_scale_dynamic_cfg():
    """Kiểm tra cơ chế Dynamic CFG: hạ guidance scale cho câu ngắn để chống rè mép."""
    # Câu ngắn (<= 4 từ): guidance bị giới hạn ở 1.5 - 1.8
    assert w.resolve_guidance_scale(0.0, word_count=2) == 1.5
    assert w.resolve_guidance_scale(0.5, word_count=3) == 1.6
    assert w.resolve_guidance_scale(1.0, word_count=4) == 1.8

    # Câu bình thường (> 4 từ): giữ dải tiêu chuẩn 1.8 - 2.6
    assert w.resolve_guidance_scale(0.0, word_count=10) == 1.8
    assert w.resolve_guidance_scale(0.5, word_count=10) == 2.2
    assert w.resolve_guidance_scale(1.0, word_count=10) == 2.6

    # Giá trị ngoài khoảng [0.0, 1.0] được clamp an toàn
    assert w.resolve_guidance_scale(-0.5, word_count=10) == 1.8
    assert w.resolve_guidance_scale(1.5, word_count=10) == 2.6


def test_make_batches_strict_solo_for_short_cues():
    """Đảm bảo 100% câu ngắn (<= SOLO_MAX_WORDS) được sinh ở lô đơn batch_size=1."""
    def _item(idx: int, text: str, guidance: float = 2.2) -> w.SynthItem:
        return w.SynthItem(idx=idx, text=text, start_ms=0, slot_ms=2000, speed=1.0, guidance=guidance, voice_key="k")

    items = [
        _item(0, "Được."),                                                      # 1 từ -> Solo
        _item(1, "Đi mau!"),                                                    # 2 từ -> Solo
        _item(2, "Chúng ta không thể tiếp tục đứng nhìn cậu ấy nguy hiểm nữa"),   # 12 từ -> Gộp
        _item(3, "Bác sĩ đã dặn dò rất kỹ về tình trạng sức khỏe của cháu"),     # 13 từ -> Gộp
        _item(4, "Nhà Tiên Tri."),                                              # 3 từ -> Solo
    ]
    batches = w.make_batches(items, batch_size=4)

    # Các câu ngắn idx=0, idx=1, idx=4 phải nằm trong batch riêng kích thước 1
    solo_indices = {b[0].idx for b in batches if len(b) == 1}
    assert 0 in solo_indices
    assert 1 in solo_indices
    assert 4 in solo_indices

    # Hai câu dài idx=2 và idx=3 được gộp chung vào 1 batch
    grouped_batches = [b for b in batches if len(b) > 1]
    assert len(grouped_batches) == 1
    assert {it.idx for it in grouped_batches[0]} == {2, 3}


def test_edge_rasp_clean_audio_and_silence():
    """Tín hiệu sạch và khoảng lặng phải đạt edge_rasp <= 1.0% (tiêu chuẩn nghiệm thu)."""
    sr = 24000
    # Sóng sin 300Hz mô phỏng nguyên âm chuẩn
    t = np.arange(int(sr * 1.0)) / sr
    clean = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    assert w.edge_rasp_pct(clean, sr=sr) <= 1.0

    # Tín hiệu có đệm khoảng lặng 100ms đầu và 150ms cuối
    pad_pre = np.zeros(int(sr * 0.10), dtype=np.float32)
    pad_post = np.zeros(int(sr * 0.15), dtype=np.float32)
    clean_padded = np.concatenate([pad_pre, clean, pad_post])
    assert w.edge_rasp_pct(clean_padded, sr=sr) <= 1.0

    # Khoảng lặng tuyệt đối và mảng ngắn
    assert w.edge_rasp_pct(np.zeros(sr, dtype=np.float32), sr=sr) == 0.0
    assert w.edge_rasp_pct(np.zeros(32, dtype=np.float32), sr=sr) == 0.0


def test_edge_rasp_vietnamese_fricatives_no_false_alarm():
    """Phụ âm xát tự nhiên tiếng Việt (/s/, /x/) không bị báo động giả nhờ chỉ số SFM < 0.28."""
    sr = 24000
    t = np.arange(int(sr * 0.8)) / sr
    clean_vowel = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)

    # Mô phỏng phụ âm xát /s/ tại mép đầu (đỉnh năng lượng formant 5500Hz)
    n_lead = int(sr * 0.08)
    t_lead = t[:n_lead]
    formant_s = (0.2 * np.sin(2 * np.pi * 5500 * t_lead)).astype(np.float32)
    audio_with_s = clean_vowel.copy()
    audio_with_s[:n_lead] += formant_s

    # Với thuật toán mới tích hợp SFM, phụ âm xát có SFM thấp nên được nhận diện là tự nhiên
    assert w.edge_rasp_pct(audio_with_s, sr=sr) <= 1.0

    # Mô phỏng phụ âm xát /x/ tại mép cuối (đỉnh năng lượng formant 4800Hz)
    n_trail = int(sr * 0.09)
    t_trail = t[:n_trail]
    formant_x = (0.2 * np.sin(2 * np.pi * 4800 * t_trail)).astype(np.float32)
    audio_with_x = clean_vowel.copy()
    audio_with_x[-n_trail:] += formant_x

    assert w.edge_rasp_pct(audio_with_x, sr=sr) <= 1.0


def test_edge_rasp_detects_artificial_dit_rasp():
    """Phát hiện chính xác tiếng rè DiT nhân tạo (phổ phẳng SFM >= 0.28) ở mép đầu hoặc mép cuối."""
    sr = 24000
    t = np.arange(int(sr * 1.0)) / sr
    clean = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    rng = np.random.default_rng(2026)

    # 1. Bơm nhiễu rè nhân tạo ở mép đầu (80ms)
    n_lead = int(sr * 0.08)
    rasp_lead = clean.copy()
    rasp_lead[:n_lead] += rng.normal(0, 0.3, n_lead).astype(np.float32)
    val_lead = w.edge_rasp_pct(rasp_lead, sr=sr)
    assert val_lead > 1.0, f"Mép đầu rè phải vượt 1.0%, nhưng nhận được {val_lead:.2f}%"

    # 2. Bơm nhiễu rè nhân tạo ở mép cuối (90ms)
    n_trail = int(sr * 0.09)
    rasp_trail = clean.copy()
    rasp_trail[-n_trail:] += rng.normal(0, 0.3, n_trail).astype(np.float32)
    val_trail = w.edge_rasp_pct(rasp_trail, sr=sr)
    assert val_trail > 1.0, f"Mép cuối rè phải vượt 1.0%, nhưng nhận được {val_trail:.2f}%"


def test_compute_sfm_and_apply_edge_derasp_filter():
    """Kiểm tra bộ lọc làm mềm dải cao Gentle High-Shelf De-Rasp cho 50ms mép ngoài."""
    sr = 24000
    t = np.arange(int(sr * 0.5)) / sr
    clean = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    rng = np.random.default_rng(42)

    # Thêm nhiễu phẳng tần số cao (>4.2kHz) ở 50ms mép ngoài
    n_edge = int(sr * 0.05)
    noisy = clean.copy()
    noisy[:n_edge] += rng.normal(0, 0.25, n_edge).astype(np.float32)

    # Đảm bảo filter xử lý được và trả về mảng đúng kích thước
    filtered = w.apply_edge_derasp_filter(noisy, sr=sr)
    assert filtered.shape == noisy.shape
    assert filtered.dtype == noisy.dtype
    # Đo năng lượng mép đầu sau khi lọc đã giảm
    orig_edge_pwr = np.mean(noisy[:n_edge] ** 2)
    filt_edge_pwr = np.mean(filtered[:n_edge] ** 2)
    assert filt_edge_pwr < orig_edge_pwr


def test_main_rereads_and_satisfies_acceptance_criteria(fake_runtime, tmp_path, capsys):
    """Kiểm tra luồng đọc lại trong main() đảm bảo clip cuối cùng đạt edge_rasp <= 1.0%."""
    model, job_dir = fake_runtime
    real_generate = model.generate
    seen: dict[str, int] = {}

    def raspy_first_then_clean(text, **kw):
        out = real_generate(text, **kw)
        texts = text if isinstance(text, list) else [text]
        rng = np.random.default_rng(777)
        for i, t in enumerate(texts):
            if "Tiên Tri" in t:
                seen[t] = seen.get(t, 0) + 1
                if seen[t] == 1:
                    # Lần 1: Bơm tiếng rè nhân tạo ở mép cuối
                    out[i] = np.concatenate([out[i], rng.normal(0, 0.35, 4800).astype(np.float32)])
        return out

    model.generate = raspy_first_then_clean
    cues = [{"start_ms": 0, "end_ms": 2500, "speak_text": "Nhà Tiên Tri.", "voice_preset_id": "fenrir"}]
    (tmp_path / "cfg.json").write_text(json.dumps({"cues": cues, "total_ms": 5000}), encoding="utf-8")

    w.main()
    out = capsys.readouterr().out
    assert "Đã khắc phục 1/1 câu rè" in out

    clip = job_dir / "omnivoice_clips" / "clip_00000.wav"
    with wave.open(str(clip)) as f:
        audio = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768.0

    # Đạt chuẩn nghiệm thu khắt khe edge_rasp <= 1.0%
    assert w.edge_rasp_pct(audio) <= 1.0
