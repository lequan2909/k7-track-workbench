"""Pydantic models for Thuyet Minh configuration, subtitles, media, and jobs."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from thuyet_minh.languages import normalize_lang_code


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


class AppConfig(BaseModel):
    """Persisted local application configuration."""

    aiometadata_url: str = ""
    aiostreams_url: str = ""
    submaker_url: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3-flash-preview"
    llm_api_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "gemini-3.8-flash-high"
    whisper_model: str = "large-v3"
    allow_embedded_sub_sync: bool = False
    library_dir: str = str(Path.cwd() / "library")
    voices_dir: str = str(Path.cwd() / "voices")
    tmp_dir: str = str(Path.cwd() / "tmp")
    colab_full_limit_gb: float = 30.0
    colab_gpu: str = "T4"
    colab_auth: Literal["oauth2", "adc"] = "oauth2"
    local_gpu_worker_url: str = ""
    default_gpu_backend: Literal["auto", "colab", "local_pc"] = "auto"
    remote_tts_url: str = ""
    remote_tts_cf_client_id: str = ""
    remote_tts_cf_client_secret: str = ""
    remote_tts_api_key: str = ""
    host: str = "0.0.0.0"
    port: int = 8787
    lan_base_url: str = ""
    hf_token: str = ""
    r2_bucket: str = ""
    r2_endpoint: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_public_url: str = ""
    r2_max_size_gb: float = 9.0
    # Mặc định khi bấm "Tạo thuyết minh" ngay trên Nuvio TV (addon)
    addon_trigger_enabled: bool = True
    addon_narration_mode: Literal["dual", "single", "cast", "clone_cast"] = "dual"
    addon_clone_min_lines: int = Field(default=12, ge=3, le=100)
    addon_clone_max_actors: int = Field(default=6, ge=1, le=20)
    addon_clone_temperature: float = Field(default=0.70, ge=0.40, le=1.0)
    addon_narrator_male: str = "enceladus"
    addon_narrator_female: str = "ly"
    addon_narrator_single: str = "ly"
    addon_audio_output_format: Literal["eac3_51", "aac_20"] = "eac3_51"
    addon_ducking_volume: float = 0.40
    addon_resolution: Literal["2160p", "1080p", "720p"] = "1080p"
    addon_max_size_gb: float = 20.0
    addon_gpu_backend: Literal["auto", "colab", "local_pc"] = "auto"
    addon_target_lang: str = "vi"
    qwen3_model_size: Literal["auto", "0.6b", "1.7b"] = "auto"
    adaptive_dub_loudness: bool = True


class SubtitleCue(BaseModel):
    """Single normalized subtitle cue in milliseconds."""

    index: int
    start_ms: int
    end_ms: int
    text: str
    slot_max_ms: int | None = None
    speaker_id: str = ""
    character: str = ""
    gender: str = ""
    style: str = ""
    speak_text: str = ""
    voice_preset_id: str = ""
    voice_actor: str = ""
    emotion: str = "normal"
    bass_boost: float | None = None
    speed: float | None = None
    # Acting Plan (OmniVoice v9) - mặc định trung tính, các engine khác bỏ qua
    emotion_intensity: float = 0.5
    attitude: str = "neutral"
    delivery: str = "natural"
    tension: float = 0.5
    pace: str = "normal"
    pause_before_ms: int = 0
    pause_after_ms: int = 0
    nonverbal_cue: str | None = None

    @property
    def duration_ms(self) -> int:
        return max(1, self.end_ms - self.start_ms)


class AudioTrackInfo(BaseModel):
    """Audio stream metadata extracted via ffprobe."""

    audio_index: int
    stream_index: int
    codec: str
    channels: int
    channel_layout: str = ""
    language: str = "und"
    title: str = ""
    is_default: bool = False
    is_commentary: bool = False
    recommended: bool = False


class StreamCandidate(BaseModel):
    """Normalized stream option returned by a Stremio stream addon."""

    title: str
    name: str = ""
    url: str
    filename: str = ""
    size_bytes: int = 0
    video_hash: str = ""


class SubtitleCandidate(BaseModel):
    """Normalized subtitle option returned by a Stremio subtitle addon."""

    id: str
    lang: str
    url: str
    label: str = ""


class EmbeddedSubTrack(BaseModel):
    """Subtitle stream metadata extracted via ffprobe from an MKV/MP4 container."""

    sub_index: int
    stream_index: int
    codec: str
    language: str = "und"
    title: str = ""
    is_text: bool = False
    is_pgs: bool = False
    is_sdh: bool = False


class SyncReport(BaseModel):
    """Outcome of automatic subtitle alignment."""

    success: bool
    offset_seconds: float | None = None
    framerate_scale: float | None = None
    method: str = ""
    chosen_label: str = ""
    error: str = ""


class VoiceProfile(BaseModel):
    """Local Vietnamese reference voice or voice-design preset."""

    id: str
    name: str
    mode: Literal["clone", "design"] = "clone"
    file_path: str = ""
    ref_text: str = ""
    instruct: str = ""


class LibraryItem(BaseModel):
    """Completed dubbed video stored in local Kho phim."""

    id: str
    stremio_type: Literal["movie", "series"]
    stremio_id: str
    imdb_id: str = ""
    alt_ids: list[str] = Field(default_factory=list)
    title: str
    poster: str = ""
    filename: str
    file_path: str
    size_bytes: int
    duration_sec: float = 0.0
    pipeline_used: Literal["colab_full", "local_mux"]
    mix_mode: str = "channel_aware"
    voice_name: str = ""
    dub_audio_path: str = ""
    audio_output_format: str = "eac3_51"
    target_lang: str = "vi"
    kind: Literal["dub", "story"] = "dub"
    created_at: str = Field(default_factory=utc_now_iso)


DEFAULT_WORKER_VERSION: Literal["v8_vieneu", "v8_dynamic", "v9_omnivoice", "v10_qwen3", "v11_voxcpm2"] = "v8_vieneu"


class JobCreateRequest(BaseModel):
    """Payload to start a new Vietnamese dubbing job."""

    stremio_type: Literal["movie", "series"]
    stremio_id: str
    imdb_id: str = ""
    alt_ids: list[str] = Field(default_factory=list)
    title: str
    poster: str = ""
    video_url: str
    video_size_bytes: int = 0
    video_filename: str = ""
    video_hash: str = ""
    base_audio_index: int | None = None
    embedded_sub_index: int | None = None
    subtitle_mode: Literal["auto", "manual"] = "auto"
    subtitle_candidates: list[SubtitleCandidate] = Field(default_factory=list)
    subtitle_url: str = ""
    subtitle_srt_text: str = ""
    subtitle_lang: str = "vie"
    target_lang: str = "vi"
    needs_translate: bool = False
    run_ffsubsync: bool = True
    use_vocal_sep: bool = False
    voice_id: str = ""
    voice_instruct: str = ""
    multi_voice_mode: Literal["single", "presets"] = "presets"
    ducking_volume: float = 0.40
    # Chế độ cast: tên nhân vật SDH -> ID giọng do người dùng gán tay (tab Phân vai thủ công)
    speaker_map: dict[str, str] = Field(default_factory=dict)
    sdh_subtitle_url: str = ""
    sdh_speaker_overrides: dict[int, str] = Field(default_factory=dict)  # số thứ tự câu SDH -> tên nhân vật
    force_pipeline: Literal["auto", "colab_full", "local_mux"] = "auto"
    gpu_backend: Literal["auto", "colab", "local_pc"] = "auto"
    worker_version: Literal["v8_vieneu", "v8_dynamic", "v9_omnivoice", "v10_qwen3", "v11_voxcpm2"] = DEFAULT_WORKER_VERSION
    audio_output_format: Literal["eac3_51", "aac_20"] = "eac3_51"
    # Chế độ đọc: thuyết minh 2 giọng nam/nữ (mặc định), 1 giọng, đa vai preset, hoặc clone giọng chính
    narration_mode: Literal["dual", "single", "cast", "clone_cast"] = "dual"
    clone_min_lines: int = Field(default=12, ge=3, le=100)
    clone_max_actors: int = Field(default=6, ge=1, le=20)
    clone_temperature: float = Field(default=0.70, ge=0.40, le=1.0)
    narrator_male: str = "enceladus"
    narrator_female: str = "ly"
    narrator_single: str = "ly"
    # Chế độ cast: lưu giọng chọn tay (speaker_map) vào bộ nhớ giọng theo bộ phim (data/series_cast)
    save_cast_to_series: bool = True

    # Client cũ vẫn gửi giá trị của worker v1-v7 đã gỡ: ánh xạ sang lựa chọn hiện hành thay vì báo lỗi 422.
    @field_validator("worker_version", mode="before")
    @classmethod
    def _map_legacy_worker(cls, v: object) -> object:
        if not v or v == "vieneu":
            return DEFAULT_WORKER_VERSION
        if v in {"v1", "v2", "v3", "v4", "v5", "v6", "v7"}:
            return DEFAULT_WORKER_VERSION
        return v

    @field_validator("target_lang", mode="before")
    @classmethod
    def _normalize_target_lang(cls, v: object) -> str:
        return normalize_lang_code(str(v or "vi"))

    @field_validator("subtitle_mode", mode="before")
    @classmethod
    def _map_legacy_subtitle_mode(cls, v: object) -> object:
        return "auto" if v == "whisperx" else v  # WhisperX/Demucs chỉ chạy trên worker cũ

    @field_validator("multi_voice_mode", mode="before")
    @classmethod
    def _map_legacy_multi_voice(cls, v: object) -> object:
        return "presets" if v == "clone_actors" else v  # clone_actors chỉ worker cũ dùng


class JobState(BaseModel):
    """Runtime status and progress log for a dubbing job."""

    id: str
    title: str
    stremio_type: Literal["movie", "series"]
    stremio_id: str
    status: Literal[
        "queued",
        "preparing_sub",
        "running_colab",
        "downloading",
        "mixing",
        "exporting",
        "muxing",
        "completed",
        "failed",
    ] = "queued"
    progress: int = 0
    pipeline: str = "auto"
    colab_session: str = ""
    error: str = ""
    library_item_id: str = ""
    source: Literal["web", "nuvio"] = "web"
    kind: Literal["dub", "story", "design", "script"] = "dub"
    story_id: str = ""
    batch_id: str = ""  # job thuộc loạt tập series (POST /api/series-batch), job lẻ để rỗng
    logs: list[str] = Field(default_factory=list)
    request_payload: dict[str, Any] | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


# ---------------- Giọng của tôi (nhân bản / tạo từ mô tả) ----------------

# Từ vựng instruct OmniVoice 0.2.1 (omnivoice/utils/voice_design.py): sai từ thì model báo ValueError
DesignGender = Literal["male", "female"]
DesignAge = Literal["child", "teenager", "young adult", "middle-aged", "elderly"]
DesignPitch = Literal["very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"]


class VoiceDesignSpec(BaseModel):
    """Mô tả 1 giọng cần tạo bằng Voice Design (mỗi nhóm đúng 1 từ hợp lệ)."""

    name: str = ""
    gender: DesignGender = "male"
    age: DesignAge = "young adult"
    pitch: DesignPitch = "moderate pitch"
    whisper: bool = False


class CustomVoice(BaseModel):
    """Giọng của tôi: metadata ở voices/custom_voices.json, clip ở omnivoice_bank/<id>/<emotion>.wav."""

    id: str
    name: str
    gender: Literal["male", "female"] = "male"
    age_group: Literal["child", "teen", "adult", "elder"] = "adult"
    kind: Literal["clone", "design"] = "clone"
    instruct: str = ""
    description: str = ""
    created_at: str = Field(default_factory=utc_now_iso)

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        if not re.fullmatch(r"my_[0-9a-f]{8}", v):
            raise ValueError("ID giọng của tôi phải dạng my_ + 8 ký tự hex thường")
        return v


class SeriesCharacter(BaseModel):
    """Giọng đã nhớ của 1 nhân vật trong bộ phim (dùng lại cho các tập sau)."""

    name: str
    aliases: list[str] = Field(default_factory=list)
    gender: Literal["male", "female"] = "male"
    age_group: Literal["child", "teen", "adult", "elder"] = "adult"
    voice_id: str
    locked: bool = False  # True = người dùng chọn tay, máy không bao giờ đổi
    lines_total: int = 0
    episodes: list[str] = Field(default_factory=list)  # vd "1:3", "1:4"
    updated_at: str = Field(default_factory=utc_now_iso)


class SeriesCast(BaseModel):
    """Bộ nhớ giọng nhân vật của 1 bộ phim, lưu ở data/series_cast/<series_id>.json."""

    series_id: str
    title: str = ""
    characters: list[SeriesCharacter] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)


# ---------------- Phòng thu truyện nói (tab 8) ----------------

NARRATOR = "Người dẫn truyện"


class StoryCharacter(BaseModel):
    """Nhân vật trong truyện nói và giọng đọc đã gán."""

    name: str
    gender: Literal["male", "female"] = "male"
    age_group: Literal["child", "teen", "adult", "elder"] = "adult"
    description: str = ""
    voice_id: str = ""  # "" = tự chọn khi đọc


class StoryLine(BaseModel):
    """Một câu trong kịch bản truyện nói."""

    id: int  # duy nhất trong truyện, tăng dần
    chapter: int = 0  # chỉ số trong Story.chapters
    speaker: str = NARRATOR
    text: str  # chữ hiển thị (SRT)
    speak_text: str = ""  # chữ để đọc; rỗng => text
    emotion: str = "neutral"
    emotion_intensity: float = 0.5
    delivery: str = "natural"
    pace: str = "normal"
    pause_after_ms: int = Field(default=350, ge=0, le=5000)
    nonverbal_cue: str | None = None


class StorySettings(BaseModel):
    """Tùy chọn đọc và xuất bản của truyện nói."""

    tts_engine: Literal["vieneu_48k", "omnivoice_v9"] = "vieneu_48k"
    narrator_voice: str = "ly"
    emotion_mode: Literal["off", "light", "full"] = "full"
    speed: float = Field(default=1.0, ge=0.8, le=1.3)
    line_pause_ms: int = Field(default=350, ge=0, le=5000)
    paragraph_pause_ms: int = Field(default=900, ge=0, le=5000)
    chapter_pause_ms: int = Field(default=2000, ge=0, le=5000)
    # khớp nguyên từ, không phân biệt hoa thường; riêng từ toàn chữ HOA (AI, NASA) khớp đúng hoa thường
    pronunciations: dict[str, str] = Field(default_factory=dict)
    bgm_volume: float = Field(default=0.15, ge=0, le=1)  # 0 = tắt nhạc nền
    export_formats: list[Literal["mp3", "m4b", "flac"]] = Field(default_factory=lambda: ["mp3"])
    publish_to_library: bool = True


class Story(BaseModel):
    """Truyện nói lưu ở data/stories/<id>/story.json."""

    id: str
    title: str
    kind: Literal["story", "podcast", "quick"] = "story"
    summary: str = ""
    chapters: list[str] = Field(default_factory=list)
    source_text: str = ""
    characters: list[StoryCharacter] = Field(default_factory=list)
    lines: list[StoryLine] = Field(default_factory=list)
    settings: StorySettings = Field(default_factory=StorySettings)
    has_cover: bool = False
    has_bgm: bool = False
    outputs: dict[str, str] = Field(default_factory=dict)  # "mp3"/"m4b"/"flac"/"srt"/"mkv" -> tên file
    duration_sec: float = 0.0
    library_item_id: str = ""
    last_job_id: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class StoryBrief(BaseModel):
    """Yêu cầu sáng tác truyện bằng LLM."""

    premise: str
    genre: str = ""
    audience: Literal["thiếu nhi", "thiếu niên", "người lớn"] = "người lớn"
    minutes: int = Field(default=5, ge=1, le=60)  # ~180 từ/phút
    num_characters: int = Field(default=3, ge=1, le=12)
    style: str = ""
    moral: str = ""
    chapters: int = Field(default=1, ge=1, le=10)
