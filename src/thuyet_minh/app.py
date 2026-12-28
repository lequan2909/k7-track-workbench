"""FastAPI application serving the Web UI, management APIs, and `Thuyet Minh` Addon."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from thuyet_minh import custom_voices
from thuyet_minh.addon import build_addon_router
from thuyet_minh.colab_runner import (
    BANK_EMOTIONS,
    ColabLogin,
    colab_auth_ok,
    colab_logout,
    omnivoice_bank_clip,
    vieneu_bank_clip,
)
from thuyet_minh.config import LocalStore
from thuyet_minh.jobs import JobManager, is_valid_sub
from thuyet_minh.languages import languages_api_payload
from thuyet_minh.local_gpu_client import check_local_gpu_worker
from thuyet_minh.manual_cast import (
    CONFIDENT,
    guess_speakers,
    pick_richest_free_sdh,
    summarize,
)
from thuyet_minh.media_ffmpeg import (
    align_srt_with_ffsubsync,
    auto_select_and_sync_subtitle,
    probe_media,
    probe_subtitle_tracks,
    require_binary,
)
from thuyet_minh.models import (
    NARRATOR,
    AppConfig,
    CustomVoice,
    JobCreateRequest,
    SeriesCast,
    SeriesCharacter,
    Story,
    StoryBrief,
    StoryCharacter,
    StoryLine,
    StorySettings,
    SubtitleCandidate,
    VoiceProfile,
)
from thuyet_minh.remote_tts_client import check_remote_tts_api, generate_tts_clip_remote
from thuyet_minh.sdh_matcher import parse_sdh_cues
from thuyet_minh.series_cast import (
    ENGINES,
    SERIES_ID_RE,
    canonical_v8_voice,
    fit_age,
    is_child_voice,
    match_series_character,
    series_key,
    v8_voice_catalog,
    valid_voice_id,
)
from thuyet_minh.srt_utils import (
    _ACTING_DELIVERIES,
    OMNIVOICE_CHILD_VOICES,
    narrator_voice_catalog,
    omnivoice_voice_gender,
    parse_subtitles,
)
from thuyet_minh.story import (
    MAX_UPLOAD_BYTES,
    build_cues,
    extract_text,
    generate_story,
    is_speakable,
    quick_script,
    suggest_voices,
    tagged_script,
    valid_story_id,
)
from thuyet_minh.stremio_client import (
    download_subtitle_text,
    fetch_catalog,
    fetch_manifest,
    fetch_meta,
    fetch_streams,
    fetch_subtitles,
    rank_subtitles_for_release,
)

STATIC_DIR = Path(__file__).with_name("static")
STATIC_INDEX = STATIC_DIR / "index.html"
STATIC_LEGACY_INDEX = STATIC_DIR / "index_legacy.html"
STATIC_DIST_DIR = STATIC_DIR / "dist"
STATIC_DIST_INDEX = STATIC_DIST_DIR / "index.html"
STATIC_DIST_ASSETS = STATIC_DIST_DIR / "assets"


class SeriesBatchRequest(BaseModel):
    template: dict[str, Any]
    episode_ids: list[str]


class ProbeRequest(BaseModel):
    url: str


class ColabCodeRequest(BaseModel):
    code: str


class SubtitlePreviewRequest(BaseModel):
    url: str


class SyncPreviewRequest(BaseModel):
    video_url: str
    video_filename: str = ""
    subtitle_url: str = ""
    subtitle_srt_text: str = ""
    subtitle_candidates: list[SubtitleCandidate] = []


class VoiceDesignRequest(BaseModel):
    name: str
    instruct: str


class RemuxRequest(BaseModel):
    video_url: str
    base_audio_index: int | None = None
    title: str | None = None


class StoryCreateRequest(BaseModel):
    title: str = ""
    mode: Literal["quick", "tagged", "llm", "podcast"] = "quick"
    text: str
    settings: StorySettings | None = None
    podcast_minutes: int = 5


class StoryUpdateRequest(BaseModel):
    """Chỉ các trường người dùng được sửa; trường kết quả (outputs, duration...) giữ theo bản trên đĩa."""

    title: str
    chapters: list[str] = []
    characters: list[StoryCharacter] = []
    lines: list[StoryLine] = []
    settings: StorySettings = StorySettings()


class StoryScriptRequest(BaseModel):
    mode: Literal["llm", "podcast", "tagged", "quick"] = "quick"
    podcast_minutes: int = 5


class StoryRereadRequest(BaseModel):
    line_ids: list[int] = Field(default_factory=list, max_length=5000)


class CustomVoicePatch(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    gender: Literal["male", "female"] | None = None
    age_group: Literal["child", "teen", "adult", "elder"] | None = None
    description: str | None = Field(default=None, max_length=500)
    emotion: str = "normal"
    ref_text: str | None = Field(default=None, max_length=2000)


class VoicePolishRequest(BaseModel):
    description: str = Field(max_length=4000)
    count: int = Field(default=1, ge=1, le=6)


class VoiceDesignJobRequest(BaseModel):
    voices: list[dict[str, Any]] = Field(min_length=1, max_length=6)
    candidates: int = Field(default=2, ge=1, le=4)
    text: str = Field(default="", max_length=300)


class VoiceKeepRequest(BaseModel):
    voice: int = Field(ge=0)
    candidate: int = Field(ge=0)
    name: str = Field(default="", max_length=80)


class StoryRenderRequest(BaseModel):
    force: bool = False


_STORY_EMOTIONS = {
    "neutral": "Trung tính", "joy": "Vui", "sadness": "Buồn", "anger": "Giận dữ", "fear": "Sợ hãi",
    "surprise": "Ngạc nhiên", "affection": "Trìu mến", "despair": "Tuyệt vọng", "disgust": "Ghê tởm",
}
_STORY_PACES = ["very_slow", "slow", "normal", "fast", "very_fast"]
class SeriesCastUpdate(BaseModel):
    title: str = ""
    characters: list[dict[str, Any]] = Field(default_factory=list)


_CHILD_NAMES = {"tre_em_trai": "Bé trai", "tre_em_gai": "Bé gái"}
_COVER_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
_BGM_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
_STORY_FILE_FMTS = {"mp3", "m4b", "flac", "srt"}
_LLM_SCRIPT_MAX_CHARS = 150_000  # ~43 khối LLM tuần tự trong 1 request; dài hơn thì tách truyện
_MULTIPART_SLACK = 1024 * 1024
_CLONE_MAX_BYTES = 30 * 1024 * 1024
_CLONE_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


def _upload_limit(path: str) -> int | None:
    """Trần kích thước body cho các route tải file (chặn trước khi Starlette spool multipart ra đĩa)."""
    if path == "/api/stories/extract":
        return MAX_UPLOAD_BYTES
    if path.startswith("/api/stories/") and path.endswith("/cover"):
        return 10 * 1024 * 1024
    if path.startswith("/api/stories/") and path.endswith("/bgm"):
        return 50 * 1024 * 1024
    if path.startswith("/api/custom-voices/"):
        return _CLONE_MAX_BYTES
    return None


_SECRET_FIELDS = (
    "gemini_api_key",
    "llm_api_key",
    "hf_token",
    "r2_access_key_id",
    "r2_secret_access_key",
    "aiostreams_url",
    "submaker_url",
    "remote_tts_cf_client_id",
    "remote_tts_cf_client_secret",
    "remote_tts_api_key",
)


def _public_config(cfg: AppConfig) -> dict:
    """Cấu hình gửi ra trình duyệt: che trường bí mật, chỉ báo đã có giá trị hay chưa."""
    data = cfg.model_dump()
    secrets_set = {k: bool(data[k]) for k in _SECRET_FIELDS}
    return {"config": {**data, **dict.fromkeys(_SECRET_FIELDS, "")}, "secrets_set": secrets_set}


def _story_voices() -> list[dict[str, str]]:
    out = [{"id": v["id"], "name": v["name"], "gender": g} for g, vs in narrator_voice_catalog().items() for v in vs]
    out += [{"id": vid, "name": _CHILD_NAMES.get(vid, vid), "gender": g} for vid, g in OMNIVOICE_CHILD_VOICES.items()]
    return out


def _llm_error(exc: RuntimeError) -> HTTPException:
    msg = re.sub(r"https?://\S+", "<link>", str(exc))
    return HTTPException(status_code=400 if msg.startswith("Chưa cấu hình LLM API") else 502, detail=msg)


async def _read_limited(file: UploadFile, limit: int) -> bytes:
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"File quá lớn (tối đa {limit // (1024 * 1024)} MB).")
    if not data:
        raise HTTPException(status_code=400, detail="File rỗng.")
    return data


def _convert_cover(src: Path, dest: Path) -> None:
    """Đổi ảnh tải lên thành jpg 1280x720 (cắt giữa cho đủ khung)."""
    part = dest.with_name(".cover.part.jpg")
    proc = subprocess.run(
        [require_binary("ffmpeg"), "-y", "-v", "error", "-i", str(src), "-frames:v", "1",
         "-vf", "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720", "-q:v", "3", str(part)],
        capture_output=True, timeout=60, check=False,
    )
    if proc.returncode != 0 or not part.is_file():
        part.unlink(missing_ok=True)
        raise ValueError("Ảnh bìa không hợp lệ hoặc không đọc được.")
    part.replace(dest)


def create_app(root_dir: Path | None = None) -> FastAPI:
    """Create configured FastAPI instance with Web UI + Thuyet Minh Stremio/Nuvio Addon."""
    store = LocalStore(root_dir=root_dir)
    custom_voices.set_voices_dir(store.config.voices_dir)
    job_manager = JobManager(store)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        await job_manager.shutdown()

    app = FastAPI(title="Thuyet Minh - Nuvio Dub Manager", version="0.1.0", lifespan=_lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.store = store
    app.state.job_manager = job_manager

    @app.middleware("http")
    async def _guard_api(request: Request, call_next: Any):
        """/api/* chỉ cho chính Web UI (cùng origin): trang lạ không được xóa truyện, đốt GPU, đăng xuất Colab.

        Addon Stremio/Nuvio (manifest, catalog, stream, media) không nằm dưới /api nên vẫn mở CORS.
        """
        path = request.url.path
        if path.startswith("/api/"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host", ""):
                return JSONResponse(status_code=403, content={"detail": "Không cho phép gọi API từ trang web khác."})
            limit = _upload_limit(path) if request.method == "POST" else None
            if limit is not None:
                # shortcut: chỉ kiểm Content-Length (trình duyệt luôn gửi với FormData); body chunked không bị chặn ở đây
                try:
                    size = int(request.headers.get("content-length") or 0)
                except ValueError:
                    size = 0
                if size > limit + _MULTIPART_SLACK:
                    return JSONResponse(
                        status_code=413, content={"detail": f"File quá lớn (tối đa {limit // (1024 * 1024)} MB)."}
                    )
        return await call_next(request)

    # Mount Stremio/Nuvio Addon routes at root (/manifest.json, /stream/..., /media/...)
    app.include_router(build_addon_router(store, job_manager))

    if STATIC_DIST_ASSETS.is_dir():
        app.mount("/assets", StaticFiles(directory=STATIC_DIST_ASSETS), name="assets")
    else:

        @app.get("/assets/{asset_path:path}")
        async def dist_assets(asset_path: str):
            base = STATIC_DIST_ASSETS.resolve()
            target = (STATIC_DIST_ASSETS / asset_path).resolve()
            if not target.is_relative_to(base) or not target.is_file():
                raise HTTPException(status_code=404, detail="Không tìm thấy tài nguyên.")
            return FileResponse(target)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        target = STATIC_DIST_INDEX if STATIC_DIST_INDEX.is_file() else STATIC_INDEX
        return HTMLResponse(
            target.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, must-revalidate"},
        )

    @app.get("/legacy", response_class=HTMLResponse)
    async def legacy_index():
        target = STATIC_LEGACY_INDEX if STATIC_LEGACY_INDEX.is_file() else STATIC_INDEX
        return HTMLResponse(target.read_text(encoding="utf-8"))

    @app.get("/api/config")
    async def get_config(request: Request):
        store.config = store._load_config()
        base = store.get_addon_base_url(request.headers.get("host"))
        return {**_public_config(store.config), "addon_manifest_url": f"{base}/manifest.json"}

    @app.put("/api/config")
    async def update_config(payload: dict, request: Request):
        current_data = store.config.model_dump()
        clear = set(payload.get("clear_secrets") or [])
        for k, v in payload.items():
            if k in current_data and not (k in _SECRET_FIELDS and v in ("", None)):  # bí mật gửi rỗng: giữ giá trị cũ
                current_data[k] = v
        for k in clear & set(_SECRET_FIELDS):
            current_data[k] = ""
        new_cfg = AppConfig.model_validate(current_data)
        saved = store.save_config(new_cfg)
        base = store.get_addon_base_url(request.headers.get("host"))
        return {**_public_config(saved), "addon_manifest_url": f"{base}/manifest.json"}

    @app.get("/api/catalog")
    async def api_catalog(
        media_type: str = "movie",
        search: str = "",
        catalog_id: str = "",
    ):
        url = store.config.aiometadata_url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="Chưa cấu hình URL aiometadata.")
        if not catalog_id:
            manifest = await fetch_manifest(url)
            catalogs = [
                c
                for c in manifest.get("catalogs", [])
                if c.get("type") == media_type
            ]
            if not catalogs:
                return {"metas": []}
            if search:
                searchable = [
                    c
                    for c in catalogs
                    if any(ex.get("name") == "search" for ex in (c.get("extra") or []))
                ]
                catalog_id = (searchable[0] if searchable else catalogs[0])["id"]
            else:
                catalog_id = catalogs[0]["id"]
        metas = await fetch_catalog(url, media_type, catalog_id, search=search or None)
        return {"catalog_id": catalog_id, "metas": metas}

    @app.get("/api/meta/{media_type}/{item_id}")
    async def api_meta(media_type: str, item_id: str):
        url = store.config.aiometadata_url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="Chưa cấu hình URL aiometadata.")
        meta = await fetch_meta(url, media_type, item_id)
        return {"meta": meta}

    @app.get("/api/streams/{media_type}/{item_id}")
    async def api_streams(media_type: str, item_id: str, imdb_id: str = ""):
        url = store.config.aiostreams_url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="Chưa cấu hình URL aiostreams (TorBox).")
        streams = await fetch_streams(url, media_type, item_id)
        if not streams and imdb_id and imdb_id != item_id:
            streams = await fetch_streams(url, media_type, imdb_id)
        return {"streams": [s.model_dump() for s in streams]}

    @app.post("/api/probe")
    async def api_probe(req: ProbeRequest):
        try:
            (duration_sec, tracks), sub_tracks = await asyncio.gather(
                asyncio.to_thread(probe_media, req.url), asyncio.to_thread(probe_subtitle_tracks, req.url)
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "duration_sec": duration_sec,
            "tracks": [t.model_dump() for t in tracks],
            "subtitle_tracks": [s.model_dump() for s in sub_tracks],
        }

    @app.get("/api/languages")
    async def api_languages():
        return languages_api_payload()

    @app.get("/api/subtitles/{media_type}/{item_id}")
    async def api_subtitles(
        media_type: str,
        item_id: str,
        imdb_id: str = "",
        video_hash: str = "",
        video_size: int = 0,
        filename: str = "",
        target_lang: str = "vi",
    ):
        url = store.config.submaker_url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="Chưa cấu hình URL SubMaker.")
        subs = await fetch_subtitles(
            url,
            media_type,
            item_id,
            video_hash=video_hash,
            video_size=video_size,
            filename=filename,
            target_lang=target_lang,
        )
        if not subs and imdb_id and imdb_id != item_id:
            subs = await fetch_subtitles(
                url,
                media_type,
                imdb_id,
                video_hash=video_hash,
                video_size=video_size,
                filename=filename,
                target_lang=target_lang,
            )
        subs = rank_subtitles_for_release(subs, filename, target_lang=target_lang)
        return {"subtitles": [s.model_dump() for s in subs]}

    @app.post("/api/subtitles/preview")
    async def api_subtitle_preview(req: SubtitlePreviewRequest):
        text = await download_subtitle_text(req.url)
        cues = parse_subtitles(text)
        return {
            "total_cues": len(cues),
            "preview": [c.model_dump() for c in cues[:12]],
            "raw_srt": text,
        }

    @app.post("/api/subtitles/sync-preview")
    async def api_subtitle_sync_preview(req: SyncPreviewRequest):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            sub_tracks = await asyncio.to_thread(probe_subtitle_tracks, req.video_url)
            ref_sub = next(
                (t for t in sub_tracks if (t.is_text or t.is_pgs) and t.language in {"eng", "en", "jpn", "und"}),
                next((t for t in sub_tracks if t.is_text or t.is_pgs), None),
            )
            out_srt = work_dir / "synced.srt"

            if req.subtitle_srt_text.strip() or req.subtitle_url.strip():
                srt_text = (
                    req.subtitle_srt_text
                    if req.subtitle_srt_text.strip()
                    else await download_subtitle_text(req.subtitle_url)
                )
                in_srt = work_dir / "in.srt"
                in_srt.write_text(srt_text, encoding="utf-8")
                report = await asyncio.to_thread(
                    lambda: align_srt_with_ffsubsync(
                        req.video_url,
                        in_srt,
                        out_srt,
                        work_dir,
                        embedded_sub_track=ref_sub,
                        use_split_sync=False,
                    )
                )
            elif req.subtitle_candidates:
                ranked = rank_subtitles_for_release(req.subtitle_candidates, req.video_filename)
                downloaded: list[tuple[str, str]] = []
                for c in ranked[:3]:
                    txt = await download_subtitle_text(c.url)
                    if txt.strip():
                        downloaded.append((c.label or c.id, txt))
                if not downloaded:
                    raise HTTPException(status_code=400, detail="Không tải được ứng viên phụ đề nào.")
                _, report = await asyncio.to_thread(
                    lambda: auto_select_and_sync_subtitle(
                        req.video_url,
                        downloaded,
                        out_srt,
                        work_dir,
                        embedded_sub_track=ref_sub,
                    )
                )
            else:
                raise HTTPException(status_code=400, detail="Thiếu phụ đề để kiểm tra đồng bộ.")

            cues = parse_subtitles(out_srt.read_text(encoding="utf-8"))
            total = len(cues)
            mid_start = max(0, (total // 2) - 2)
            tail_start = max(0, total - 5)
            return {
                "report": report.model_dump(),
                "total_cues": total,
                "head": [c.model_dump() for c in cues[:5]],
                "middle": [c.model_dump() for c in cues[mid_start : mid_start + 5]],
                "tail": [c.model_dump() for c in cues[tail_start:]],
            }

    @app.get("/api/narrator-voices")
    async def api_narrator_voices():
        """Giọng thuyết minh theo giới tính, giọng hợp thuyết minh nhất lên đầu."""
        return narrator_voice_catalog()

    @app.get("/api/voice-bank")
    async def api_voice_bank():
        """Giọng OmniVoice v9 kèm cảm xúc có clip mẫu thật (để nghe thử trên web)."""
        out = []
        for gender, voices in narrator_voice_catalog().items():
            for v in voices:
                clips = {}
                for emo in BANK_EMOTIONS:
                    wav = omnivoice_bank_clip(v["id"], emo)
                    if wav is not None:
                        txt = wav.with_suffix(".txt")
                        clips[emo] = txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""
                extra = {}
                if v.get("custom"):
                    cv = custom_voices.get(v["id"])
                    extra = cv.model_dump(include={"age_group", "kind", "instruct", "description"}) if cv else {}
                out.append({**v, **extra, "gender": gender, "clips": clips})
        return {"voices": out}

    @app.get("/api/voice-bank/{voice_id}/{emotion}")
    async def api_voice_bank_clip(voice_id: str, emotion: str, engine: str = "v9"):
        if engine == "v8":  # id phải nằm trong danh mục v8 (chặn path traversal)
            valid = {v["id"] for vs in v8_voice_catalog().values() for v in vs}
            wav = vieneu_bank_clip(voice_id, emotion) if voice_id in valid and emotion in BANK_EMOTIONS else None
        else:
            valid = {v["id"] for vs in narrator_voice_catalog().values() for v in vs}
            wav = omnivoice_bank_clip(voice_id, emotion) if voice_id in valid and emotion in BANK_EMOTIONS else None
        if wav is None:
            raise HTTPException(status_code=404, detail="Không có clip mẫu.")
        return FileResponse(wav, media_type="audio/wav")

    # ------------------------------------------------------------ Giọng của tôi (tab 4, spec 13.3)

    def _custom_or_404(voice_id: str) -> CustomVoice:
        try:
            voice = custom_voices.get(voice_id)
        except ValueError as exc:  # custom_voices.json hỏng
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if voice is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy giọng của tôi.")
        return voice

    async def _save_clip(file: UploadFile, dst: Path, start_sec: float | None, end_sec: float | None) -> float:
        """Tệp tải lên -> clip mẫu 24 kHz mono đã cắt và chuẩn hóa ở `dst` (ValueError -> 400)."""
        ext = Path(file.filename or "").suffix.lower()
        if ext not in _CLONE_EXTS:
            raise HTTPException(status_code=400, detail=f"Chỉ nhận tệp {', '.join(sorted(_CLONE_EXTS))}.")
        data = await _read_limited(file, _CLONE_MAX_BYTES)
        with tempfile.TemporaryDirectory(dir=store.config.tmp_dir) as td:
            src = Path(td) / f"upload{ext}"
            src.write_bytes(data)
            try:
                return await asyncio.to_thread(custom_voices.prepare_clip, src, dst, start_sec, end_sec)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/custom-voices/clone")
    async def api_custom_voice_clone(
        name: Annotated[str, Form(max_length=80)],
        gender: Annotated[Literal["male", "female"], Form()],
        file: Annotated[UploadFile, File(...)],
        age_group: Annotated[Literal["child", "teen", "adult", "elder"], Form()] = "adult",
        ref_text: Annotated[str, Form(max_length=2000)] = "",
        start_sec: Annotated[float | None, Form()] = None,
        end_sec: Annotated[float | None, Form()] = None,
    ):
        if not name.strip():
            raise HTTPException(status_code=400, detail="Hãy đặt tên cho giọng.")
        Path(store.config.tmp_dir).mkdir(parents=True, exist_ok=True)
        vid = custom_voices.new_voice_id()
        dst = custom_voices.clip_path(vid, "normal")
        try:
            await _save_clip(file, dst, start_sec, end_sec)
            custom_voices.set_clip_text(vid, "normal", ref_text)
            voice = custom_voices.add(
                CustomVoice(id=vid, name=name.strip(), gender=gender, age_group=age_group, kind="clone")
            )
        except BaseException:
            shutil.rmtree(dst.parent, ignore_errors=True)
            raise
        return {"voice": voice.model_dump()}

    def _no_bank_job() -> None:
        """Job đọc (dub/truyện) đã/đang gửi clip mẫu lên Colab và sẽ ghi lại transcript: không đổi/xóa clip lúc này."""
        if any(j.kind not in ("script", "design") and j.status not in ("completed", "failed") for j in job_manager.list_jobs()):
            raise HTTPException(status_code=409, detail="Đang có job đọc chạy, hãy chờ xong hoặc hủy job rồi sửa giọng.")

    @app.post("/api/custom-voices/{voice_id}/clips/{emotion}")
    async def api_custom_voice_clip(
        voice_id: str,
        emotion: str,
        file: Annotated[UploadFile, File(...)],
        ref_text: Annotated[str, Form(max_length=2000)] = "",
        start_sec: Annotated[float | None, Form()] = None,
        end_sec: Annotated[float | None, Form()] = None,
    ):
        voice = _custom_or_404(voice_id)
        if emotion not in BANK_EMOTIONS:
            raise HTTPException(status_code=400, detail=f"Cảm xúc chỉ được: {', '.join(BANK_EMOTIONS)}.")
        _no_bank_job()
        Path(store.config.tmp_dir).mkdir(parents=True, exist_ok=True)
        await _save_clip(file, custom_voices.clip_path(voice.id, emotion), start_sec, end_sec)
        custom_voices.set_clip_text(voice.id, emotion, ref_text)  # rỗng: xóa .txt cũ, worker nhận dạng lại
        return {"voice": voice.model_dump(), "emotion": emotion}

    @app.patch("/api/custom-voices/{voice_id}")
    async def api_custom_voice_patch(voice_id: str, req: CustomVoicePatch):
        _custom_or_404(voice_id)
        if req.name is not None and not req.name.strip():
            raise HTTPException(status_code=400, detail="Tên giọng không được trống.")
        if req.ref_text is not None:
            if req.emotion not in BANK_EMOTIONS:
                raise HTTPException(status_code=400, detail=f"Cảm xúc chỉ được: {', '.join(BANK_EMOTIONS)}.")
            if not custom_voices.clip_path(voice_id, req.emotion).is_file():
                raise HTTPException(status_code=400, detail="Giọng chưa có clip cho cảm xúc này.")
            _no_bank_job()
            custom_voices.set_clip_text(voice_id, req.emotion, req.ref_text)
        voice = custom_voices.update(
            voice_id,
            name=req.name.strip() if req.name is not None else None,
            gender=req.gender,
            age_group=req.age_group,
            description=req.description,
        )
        return {"voice": voice.model_dump() if voice else None}

    @app.delete("/api/custom-voices/{voice_id}")
    async def api_custom_voice_delete(voice_id: str):
        _custom_or_404(voice_id)
        _no_bank_job()  # job đang chạy có thể đã/đang đóng gói clip của giọng này gửi lên Colab
        custom_voices.delete(voice_id)
        return {"ok": True}

    # ------------------------------------------------------------ Tạo giọng từ mô tả (tab 4, spec 13.4)

    @app.post("/api/voice-design/polish")
    async def api_voice_design_polish(req: VoicePolishRequest):
        try:
            return {"voices": await custom_voices.polish_voices(store.config, req.description, req.count)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise _llm_error(exc) from exc

    @app.post("/api/voice-design/jobs")
    async def api_voice_design_start(req: VoiceDesignJobRequest):
        try:
            job = job_manager.start_design_job(req.voices, req.candidates, req.text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job": job.model_dump()}

    def _design_or_404(job_id: str) -> dict[str, Any]:
        try:
            design = job_manager.read_design(job_id)
        except ValueError:
            design = None
        if design is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy job tạo giọng (có thể đã quá 7 ngày).")
        return design

    @app.get("/api/voice-design/jobs/{job_id}")
    async def api_voice_design_get(job_id: str):
        design = _design_or_404(job_id)
        job = job_manager.get_job(job_id)
        has_any = any(v.get("candidates") for v in design["voices"])
        return {
            "job_id": job_id,
            "status": job.status if job else ("completed" if has_any else "failed"),
            "progress": job.progress if job else (100 if has_any else 0),
            "error": job.error if job else "",
            "text": design.get("text", ""),
            "voices": [
                {
                    "index": v["index"],
                    "name": v["name"],
                    "instruct": v["instruct"],
                    "candidates": [
                        {
                            "index": c,
                            "url": f"/api/voice-design/jobs/{job_id}/audio/{v['index']}/{c}",
                            "kept": _kept_voice(v, c),
                        }
                        for c in v.get("candidates", [])
                    ],
                }
                for v in design["voices"]
            ],
        }

    def _kept_voice(meta: dict[str, Any], c: int) -> str:
        """Id giọng đã giữ từ ứng viên này (còn trong kho), không có thì ""."""
        vid = str((meta.get("kept") or {}).get(str(c)) or "")
        try:
            return vid if vid and custom_voices.get(vid) is not None else ""
        except ValueError:
            return ""

    @app.delete("/api/voice-design/jobs/{job_id}")
    async def api_voice_design_discard(job_id: str):
        _design_or_404(job_id)
        try:
            job_manager.discard_design(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True}

    def _candidate_wav(job_id: str, v: int, c: int) -> Path:
        _design_or_404(job_id)
        wav = job_manager.design_dir(job_id) / f"v{int(v)}_c{int(c)}.wav"
        if not wav.is_file():
            raise HTTPException(status_code=404, detail="Không có ứng viên này.")
        return wav

    @app.get("/api/voice-design/jobs/{job_id}/audio/{v}/{c}")
    async def api_voice_design_audio(job_id: str, v: int, c: int):
        return FileResponse(_candidate_wav(job_id, v, c), media_type="audio/wav")

    @app.post("/api/voice-design/jobs/{job_id}/keep")
    async def api_voice_design_keep(job_id: str, req: VoiceKeepRequest):
        design = _design_or_404(job_id)
        wav = _candidate_wav(job_id, req.voice, req.candidate)
        meta = next((v for v in design["voices"] if v["index"] == req.voice), None)
        if meta is None:
            raise HTTPException(status_code=404, detail="Không có giọng này trong job.")
        kept = _kept_voice(meta, req.candidate)
        if kept:  # bấm "Giữ" lần nữa (mở lại trang): trả giọng đã giữ, không tạo bản trùng
            return {"voice": custom_voices.get(kept).model_dump()}  # type: ignore[union-attr]
        try:
            voice = custom_voices.keep_candidate(wav, req.name.strip() or meta["name"], meta["spec"], design.get("text", ""))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        meta.setdefault("kept", {})[str(req.candidate)] = voice.id
        job_manager._write_design(job_id, design)
        return {"voice": voice.model_dump()}

    async def _sdh_candidates(req: JobCreateRequest) -> list[SubtitleCandidate]:
        """Ứng viên theo hash của nguồn (từ tab 1) + tra mở rộng theo mã phim để có thêm bản SDH free."""
        cands = list(req.subtitle_candidates)
        url = store.config.submaker_url.strip()
        if url:
            for kwargs in ({"video_hash": req.video_hash, "video_size": req.video_size_bytes, "filename": req.video_filename}, {}):
                if kwargs and cands:
                    continue  # tab 1 đã lấy danh sách theo hash rồi
                try:
                    cands += await fetch_subtitles(url, req.stremio_type, req.stremio_id, **kwargs)
                except Exception as exc:  # noqa: BLE001 - SubMaker lỗi thì dùng danh sách đang có
                    print(f"[Phân vai] Lỗi lấy phụ đề SubMaker: {exc}", flush=True)
        return cands

    async def _load_sdh(req: JobCreateRequest):
        """SDH đã chốt (sdh_subtitle_url) hoặc bản nhiều tên nhất từ nguồn free; không có thì như pipeline tự động."""
        jm = job_manager
        if req.sdh_subtitle_url:
            text = await jm._sub_text_downloader(req.sdh_subtitle_url)
            cues = parse_sdh_cues(text) if is_valid_sub(text) else []
            cand = SubtitleCandidate(id="sdh", lang="eng", url=req.sdh_subtitle_url, label="SDH đã chọn")
            return cues, cand, []
        cands = await _sdh_candidates(req)
        best = await pick_richest_free_sdh(req, cands, jm._sub_text_downloader, is_valid_sub)
        if best is not None and best[3] > 0:
            return best[0], best[2], best[4]
        cues, _text, cand, _q = await jm.pick_best_sdh(req, cands, lambda _m: None)
        return cues or [], cand, best[4] if best else []

    @app.post("/api/characters")
    async def api_characters(req: JobCreateRequest):
        """Nhân vật trong SDH, thống kê câu có/không tên, kèm giọng gợi ý khác nhau theo giới tính."""
        cues, cand, probed = await _load_sdh(req)
        info = summarize(cues) if cues else None
        if not info or cand is None or not info["characters"]:
            raise HTTPException(status_code=404, detail="Không tìm thấy phụ đề SDH có tên nhân vật cho nguồn này.")
        engine = "v9" if req.worker_version == "v9_omnivoice" else "v8"  # giọng gợi ý và bộ nhớ theo engine của job
        catalog = v8_voice_catalog() if engine == "v8" else narrator_voice_catalog()
        # Giọng đã nhớ của bộ phim điền sẵn (UI không gửi lại nếu người dùng không đổi), giọng có chủ không gợi ý cho người khác
        cast = job_manager.cast_store(engine).get(series_key(req.stremio_id) or "")
        used = {c.voice_id.lower() for c in (cast.characters if cast else []) if not is_child_voice(c.voice_id)}
        for ch in info["characters"]:
            mem = match_series_character(ch["name"], cast)
            if mem is not None:
                ch["voice"], ch["remembered"] = mem.voice_id, True
                continue
            if ch["gender"] not in ("male", "female"):
                ch["voice"] = ""  # chưa rõ giới tính: để Character Bible/Director tự chọn, người dùng có thể gán tay
                continue
            pool = [  # giọng của tôi: chỉ khi chọn tay; giọng trẻ em v8 không gợi ý cho nhân vật chưa rõ tuổi
                v["id"] for v in catalog.get(ch["gender"], []) if not v.get("custom") and not is_child_voice(v["id"])
            ]
            free = [v for v in pool if v not in used]
            ch["voice"] = (free or pool or [""])[0]  # hết giọng thì dùng lại giọng đầu
            used.add(ch["voice"])
        return {
            **info,
            "sdh_url": cand.url,
            "sdh_label": cand.label or cand.id,
            "named_cues": info["named_lines"],
            "probed": probed,
            "engine": engine,
            "voices": _engine_voices("v8") if engine == "v8" else [
                {"id": v["id"], "name": v["name"], "gender": omnivoice_voice_gender(v["id"])}
                for vs in catalog.values() for v in vs
            ] + [{"id": "tre_em_trai", "name": "Bé trai", "gender": "male"}, {"id": "tre_em_gai", "name": "Bé gái", "gender": "female"}],
        }

    @app.post("/api/characters/guess")
    async def api_guess_speakers(req: JobCreateRequest):
        """Gemini đoán người nói cho các câu chưa rõ tên của bản SDH đã chọn (req.sdh_subtitle_url)."""
        if not req.sdh_subtitle_url:
            raise HTTPException(status_code=400, detail="Chưa chọn bản SDH.")
        cues, _cand, _p = await _load_sdh(req)
        info = summarize(cues) if cues else None
        if not info or not info["characters"]:
            raise HTTPException(status_code=404, detail="Bản SDH không có tên nhân vật.")
        cfg = store.config
        try:
            guesses = await guess_speakers(
                cues, [c["name"] for c in info["characters"]], req.title,
                cfg.llm_api_base_url, cfg.llm_api_key, cfg.llm_model or "gemini-3.8-flash-high",
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Gemini lỗi: {exc}") from exc
        return {"guesses": guesses, "confident_threshold": CONFIDENT}

    @app.get("/api/voices")
    async def api_list_voices():
        return {"voices": [v.model_dump() for v in store.list_voices()]}

    @app.post("/api/voices/seed-defaults")
    async def api_seed_default_voices():
        return {"voices": [v.model_dump() for v in store.seed_default_voices()]}

    @app.post("/api/voices/clone")
    async def api_add_clone_voice(
        name: Annotated[str, Form(...)],
        file: Annotated[UploadFile, File(...)],
        ref_text: Annotated[str, Form()] = "",
        instruct: Annotated[str, Form()] = "",
    ):
        vid = f"voice_{uuid.uuid4().hex[:8]}"
        ext = Path(file.filename or "sample.wav").suffix or ".wav"
        dest = Path(store.config.voices_dir) / f"{vid}{ext}"
        content = await file.read()
        await asyncio.to_thread(dest.write_bytes, content)
        profile = VoiceProfile(
            id=vid,
            name=name.strip(),
            mode="clone",
            file_path=str(dest),
            ref_text=ref_text.strip(),
            instruct=instruct.strip(),
        )
        store.save_voice(profile)
        return {"voice": profile.model_dump()}

    @app.get("/api/voices/{voice_id}/audio")
    async def api_get_clone_voice_audio(voice_id: str):
        voice = store.get_voice(voice_id)
        if not voice or not voice.file_path or not Path(voice.file_path).is_file():
            raise HTTPException(status_code=404, detail="Không tìm thấy file âm thanh giọng mẫu.")
        return FileResponse(voice.file_path)

    @app.post("/api/voices/design")
    async def api_add_design_voice(req: VoiceDesignRequest):
        vid = f"design_{uuid.uuid4().hex[:8]}"
        profile = VoiceProfile(
            id=vid,
            name=req.name.strip(),
            mode="design",
            instruct=req.instruct.strip(),
        )
        store.save_voice(profile)
        return {"voice": profile.model_dump()}

    @app.delete("/api/voices/{voice_id}")
    async def api_delete_voice(voice_id: str):
        if not store.delete_voice(voice_id):
            raise HTTPException(status_code=404, detail="Không tìm thấy giọng mẫu.")
        return {"ok": True}

    @app.get("/api/jobs")
    async def api_list_jobs(full: bool = False):
        jobs = []
        for j in job_manager.list_jobs():
            d = j.model_dump()  # bản sao: không cắt log trong bộ nhớ/trên đĩa
            d["log_count"] = len(j.logs)
            d["notes"] = [m for m in j.logs if m.startswith("Lưu ý: ")]
            d["checkpoint"] = job_manager.get_job_checkpoint(j.id)
            if not full:
                d["logs"] = j.logs[-40:]
            jobs.append(d)
        return {"jobs": jobs}

    @app.get("/api/jobs/{job_id}")
    async def api_get_job(job_id: str):
        job = job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.")
        d = job.model_dump()
        d["checkpoint"] = job_manager.get_job_checkpoint(job.id)
        return {"job": d}

    @app.post("/api/jobs")
    async def api_start_job(req: JobCreateRequest):
        job = job_manager.start_job(req)
        return {"job": job.model_dump()}

    @app.post("/api/series-batch")
    async def api_start_series_batch(body: SeriesBatchRequest):
        # Trường nguồn/phụ đề của template bị bỏ qua: mỗi tập tự lấy nguồn TorBox như job từ TV
        tpl = {
            **body.template,
            "stremio_id": body.template.get("stremio_id") or "",
            "video_url": "",
            "video_size_bytes": 0,
            "video_filename": "",
            "video_hash": "",
            "subtitle_candidates": [],
            "base_audio_index": None,
            "embedded_sub_index": None,
        }
        try:
            template = JobCreateRequest.model_validate(tpl)
            batch_id, jobs = job_manager.start_series_batch(template, body.episode_ids)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=f"Cấu hình mẫu không hợp lệ: {exc.errors()[0].get('msg', '')}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"batch_id": batch_id, "jobs": [j.model_dump() for j in jobs]}

    @app.post("/api/series-batch/{batch_id}/cancel")
    async def api_cancel_series_batch(batch_id: str):
        cancelled = job_manager.cancel_batch(batch_id)
        if cancelled is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy loạt tập.")
        return {"cancelled": cancelled}

    @app.post("/api/jobs/{job_id}/cancel")
    async def api_cancel_job(job_id: str):
        job = job_manager.cancel_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.")
        return {"job": job.model_dump()}

    @app.delete("/api/jobs")
    async def api_clear_finished_jobs():
        return {"removed": job_manager.clear_finished_jobs()}

    @app.delete("/api/jobs/{job_id}")
    async def api_delete_job(job_id: str):
        try:
            ok = job_manager.delete_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.")
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/retry")
    async def api_retry_job(job_id: str):
        try:
            job = job_manager.retry_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job": job.model_dump()}

    @app.post("/api/jobs/{job_id}/resume")
    async def api_resume_job(job_id: str):
        old = job_manager.get_job(job_id)
        if old is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.")
        refreshed_url = ""
        payload = old.request_payload or {}
        cfg = store.config
        if (
            cfg.aiostreams_url
            and payload.get("stremio_id")
            and payload.get("stremio_type") in ("movie", "series")
            and not Path(str(payload.get("video_url") or "")).is_file()
        ):
            try:
                streams = await asyncio.wait_for(
                    fetch_streams(cfg.aiostreams_url, str(payload["stremio_type"]), str(payload["stremio_id"])),
                    timeout=8.0,
                )
                old_fn = str(payload.get("video_filename") or "")
                old_sz = int(payload.get("video_size_bytes") or 0)
                matched = next(
                    (
                        s
                        for s in streams
                        if (old_fn and s.filename == old_fn) or (old_sz > 0 and s.size_bytes == old_sz)
                    ),
                    streams[0] if streams else None,
                )
                if matched and matched.url:
                    refreshed_url = matched.url
            except Exception:  # noqa: BLE001
                refreshed_url = ""
        try:
            job = job_manager.resume_job(job_id, refreshed_video_url=refreshed_url)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Không tìm thấy job.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job": job.model_dump()}

    @app.delete("/api/jobs/{job_id}/checkpoint")
    async def api_delete_job_checkpoint(job_id: str):
        try:
            freed = job_manager.delete_job_checkpoint(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True, "freed_bytes": freed}

    @app.delete("/api/checkpoints")
    async def api_cleanup_all_checkpoints():
        removed, freed = job_manager.cleanup_all_checkpoints()
        return {"ok": True, "removed": removed, "freed_bytes": freed}

    @app.get("/api/jobs/{job_id}/cast")
    async def api_job_cast_report(job_id: str):
        report = job_manager.read_cast_report(job_id)
        if report is None:
            raise HTTPException(status_code=404, detail="Job này không có báo cáo phân vai.")
        return report

    # ---------------- Giọng theo bộ phim (data/series_cast) ----------------

    def _series_id(series_id: str) -> str:
        if not SERIES_ID_RE.match(series_id):
            raise HTTPException(status_code=400, detail="Mã phim không hợp lệ (phải dạng tt + 5-10 chữ số).")
        return series_id

    def _cast_store(engine: str):
        if engine not in ENGINES:
            raise HTTPException(status_code=400, detail="Engine phải là v8 hoặc v9.")
        return job_manager.cast_store(engine)

    def _engine_voices(engine: str) -> list[dict[str, str]]:
        if engine == "v8":
            return [{"id": v["id"], "name": v["name"], "gender": g} for g, vs in v8_voice_catalog().items() for v in vs]
        return _story_voices()

    @app.get("/api/series-cast")
    async def api_list_series_cast(engine: str = "v9"):
        return {"series": _cast_store(engine).list(), "voices": _engine_voices(engine)}

    @app.get("/api/series-cast/{series_id}")
    async def api_get_series_cast(series_id: str, engine: str = "v9"):
        cast = _cast_store(engine).get(_series_id(series_id))
        if cast is None:
            raise HTTPException(status_code=404, detail="Chưa có giọng nhớ cho phim này.")
        return {"cast": cast.model_dump()}

    @app.put("/api/series-cast/{series_id}")
    async def api_put_series_cast(series_id: str, req: SeriesCastUpdate, engine: str = "v9"):
        _series_id(series_id)
        store = _cast_store(engine)
        old = store.get(series_id)
        old_by_name = {c.name.strip().lower(): c for c in (old.characters if old else [])}
        chars: list[SeriesCharacter] = []
        seen: set[str] = set()
        for raw in req.characters:
            name = str(raw.get("name") or "").strip()
            key = name.lower()
            if not name:
                raise HTTPException(status_code=400, detail="Tên nhân vật không được trống.")
            if key in seen:
                raise HTTPException(status_code=400, detail=f"Tên nhân vật bị trùng: {name}.")
            seen.add(key)
            voice = str(raw.get("voice_id") or "").strip().lower()
            if engine == "v8":  # worker v8 cần đúng chính tả tên giọng gốc ('Anh Khôi')
                voice = canonical_v8_voice(voice) or voice
            prev = old_by_name.get(key)
            # Chỉ kiểm giọng đổi mới: giọng của tôi đã xóa ở nhân vật khác không được chặn việc lưu
            if (prev is None or prev.voice_id.lower() != voice.lower()) and not valid_voice_id(voice, engine):
                raise HTTPException(status_code=400, detail=f"Giọng không hợp lệ cho '{name}': {voice or '(trống)'}.")
            # Trường UI không gửi giữ theo bộ nhớ cũ; số câu/các tập do job ghi, UI không được ghi đè số cũ
            data = {**(prev.model_dump() if prev else {}), **raw, "name": name, "voice_id": voice}
            if prev is not None:
                data["lines_total"], data["episodes"] = prev.lines_total, prev.episodes
            data["aliases"] = [str(a).strip() for a in data.get("aliases") or [] if str(a).strip()]
            data["age_group"] = fit_age(data.get("age_group"), voice)
            if prev is not None and prev.voice_id.lower() != voice.lower():
                data["locked"] = True  # người dùng sửa giọng: máy không được đổi lại
            try:
                chars.append(SeriesCharacter.model_validate(data))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Nhân vật '{name}' không hợp lệ: {exc}") from exc
        cast = SeriesCast(series_id=series_id, title=req.title.strip() or (old.title if old else ""), characters=chars)
        return {"cast": (await asyncio.to_thread(store.save, cast)).model_dump()}

    @app.delete("/api/series-cast/{series_id}")
    async def api_delete_series_cast(series_id: str, engine: str = "v9"):
        if not _cast_store(engine).delete(_series_id(series_id)):
            raise HTTPException(status_code=404, detail="Chưa có giọng nhớ cho phim này.")
        return {"ok": True}

    @app.delete("/api/series-cast/{series_id}/characters/{name}")
    async def api_delete_series_character(series_id: str, name: str, engine: str = "v9"):
        store = _cast_store(engine)
        cast = store.get(_series_id(series_id))
        key = name.strip().lower()
        if cast is None or not any(c.name.strip().lower() == key for c in cast.characters):
            raise HTTPException(status_code=404, detail="Không tìm thấy nhân vật trong bộ nhớ.")
        cast.characters = [c for c in cast.characters if c.name.strip().lower() != key]
        return {"cast": (await asyncio.to_thread(store.save, cast)).model_dump()}

    colab_login = ColabLogin()

    @app.get("/api/colab/auth")
    async def api_colab_auth():
        return {"ok": await colab_auth_ok()}

    @app.get("/api/local-gpu/status")
    async def api_local_gpu_status(url: str = ""):
        target_url = url.strip() or store.config.local_gpu_worker_url
        return await asyncio.to_thread(check_local_gpu_worker, target_url)

    @app.get("/api/remote-tts/status")
    async def api_remote_tts_status(url: str = ""):
        return await asyncio.to_thread(
            check_remote_tts_api,
            store.config,
            override_url=url.strip() or None,
        )

    @app.post("/api/tts-studio/generate")
    async def api_tts_studio_generate(body: dict[str, Any]):
        text = str(body.get("text") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="Vui lòng nhập nội dung văn bản.")
        if len(text) > 5000:
            raise HTTPException(status_code=400, detail="Nội dung văn bản tối đa 5000 ký tự.")
        voice_id = str(body.get("voice_id") or "Hải Đăng").strip()
        fmt = "wav" if str(body.get("format") or "mp3").lower() == "wav" else "mp3"
        raw_speed = body.get("speed")
        raw_temp = body.get("temperature")
        raw_sil = body.get("silence_duration")
        try:
            speed = float(raw_speed) if raw_speed is not None and raw_speed != "" else 1.0
            temperature = float(raw_temp) if raw_temp is not None and raw_temp != "" else 0.8
            silence_duration = float(raw_sil) if raw_sil is not None and raw_sil != "" else 0.15
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Tham số số không hợp lệ: {exc}") from exc
        try:
            audio_bytes = await asyncio.to_thread(
                generate_tts_clip_remote,
                store.config,
                text,
                voice_id,
                speed=speed,
                fmt=fmt,
                temperature=temperature,
                silence_duration=silence_duration,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        media_type = "audio/wav" if fmt == "wav" else "audio/mpeg"
        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={"Content-Disposition": f'inline; filename="tts_studio.{fmt}"'},
        )

    @app.post("/api/colab/login")
    async def api_colab_login():
        """Xóa đăng nhập Colab cũ rồi lấy link đăng nhập Google mới."""
        if job_manager._tasks or job_manager._batch_tasks:
            raise HTTPException(status_code=409, detail="Đang có job chạy, đăng xuất Colab lúc này sẽ làm hỏng job.")
        try:
            await asyncio.to_thread(colab_logout)
            return {"url": await colab_login.start()}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Không bắt đầu được đăng nhập Colab: {exc}") from exc

    @app.post("/api/colab/login/code")
    async def api_colab_login_code(req: ColabCodeRequest):
        if not req.code.strip():
            raise HTTPException(status_code=400, detail="Chưa nhập mã xác thực.")
        try:
            await colab_login.finish(req.code)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True}

    @app.get("/api/library")
    async def api_library():
        return {"items": [it.model_dump() for it in store.list_library()]}

    @app.post("/api/library/{item_id}/remux")
    async def api_remux_library(item_id: str, req: RemuxRequest):
        try:
            item = await job_manager.remux_library_item(
                item_id,
                req.video_url,
                base_audio_index=req.base_audio_index,
                title=req.title,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"item": item.model_dump()}

    @app.delete("/api/library/{item_id}")
    async def api_delete_library(item_id: str):
        item = store.get_library_item(item_id)
        if not store.delete_library_item(item_id):
            raise HTTPException(status_code=404, detail="Không tìm thấy phim trong Kho phim.")
        if item is not None and item.kind == "story":
            _kept_cover(item_id.removeprefix("story-")).unlink(missing_ok=True)
            story = stories.get(item_id.removeprefix("story-"))
            if story is not None and story.library_item_id == item_id:
                story.library_item_id = ""
                stories.save(story)
        return {"ok": True}

    # ------------------------------------------------------------ Phòng thu truyện (tab 8)
    stories = job_manager.story_store

    def _kept_cover(story_id: str) -> Path:
        """Ảnh bìa của truyện đã xóa nhưng còn trong Kho phim (story_id đã được kiểm định dạng)."""
        return Path(store.config.library_dir) / "covers" / f"{story_id}.jpg"

    def _story_or_404(story_id: str) -> Story:
        story = stories.get(story_id) if valid_story_id(story_id) else None
        if story is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy truyện.")
        return story

    def _clips_map_sync(story: Story) -> dict[str, bool]:
        clips_dir = stories.dir(story.id) / "clips"
        have = {p.stem for p in clips_dir.glob("*.wav")} if clips_dir.is_dir() else set()
        # câu không có chữ để đọc ("[Nhạc nổi lên]", "...") không bao giờ có clip: coi như xong
        return {str(line.id): h in have or not is_speakable(cue.speak_text) for line, cue, h in build_cues(story)}

    async def _clips_map(story: Story) -> dict[str, bool]:
        return await asyncio.to_thread(_clips_map_sync, story)  # truyện dài: không chặn event loop

    def _check_llm_script(mode: str, text: str) -> None:
        """Kiểm trước khi chạy nền: lỗi cấu hình / văn bản quá dài báo ngay (400), không đợi job."""
        cfg = store.config
        if not cfg.llm_api_base_url.strip() or not cfg.llm_api_key.strip():
            raise HTTPException(status_code=400, detail="Chưa cấu hình LLM API (địa chỉ và khóa) trong tab Cấu hình")
        if mode == "llm" and len(text) > _LLM_SCRIPT_MAX_CHARS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Văn bản dài {len(text)} ký tự, phân vai bằng Gemini tối đa {_LLM_SCRIPT_MAX_CHARS} ký tự mỗi lần. "
                    "Hãy tách thành nhiều truyện (theo chương) hoặc dùng Đọc nhanh / Văn bản gắn thẻ."
                ),
            )
        if any(j.kind == "script" and j.status not in ("completed", "failed") for j in job_manager.list_jobs()):
            raise HTTPException(status_code=409, detail="Gemini đang phân vai một truyện khác, hãy chờ xong rồi thử lại.")

    def _make_script(mode: str, title: str, text: str, settings: StorySettings) -> Any:
        """Kịch bản không cần LLM (quick/tagged); llm/podcast dùng tạm quick rồi phân vai nền bằng job script."""
        try:
            if mode == "tagged":
                return tagged_script(title, text, settings)
            return quick_script(title, text, settings)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _start_script(story_id: str, mode: str, minutes: int) -> dict[str, Any]:
        try:
            return job_manager.start_script_job(story_id, mode, minutes).model_dump()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/story-scripting")
    async def api_story_scripting():
        """Tiến độ job phân vai đang chạy (giữ cho UI cũ): {active, done, total, message}."""
        cur = next(iter(job_manager.scripting.values()), None)
        return {"active": cur is not None, **(cur or {"done": 0, "total": 0, "message": ""})}

    @app.get("/api/stories")
    async def api_list_stories():
        return {"stories": stories.list()}

    @app.post("/api/stories")
    async def api_create_story(req: StoryCreateRequest):
        text = req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Chưa có nội dung truyện.")
        title = req.title.strip() or "Truyện mới"
        settings = req.settings or StorySettings()
        background = req.mode in ("llm", "podcast")
        if background:
            _check_llm_script(req.mode, text)
        characters, lines, chapters = await asyncio.to_thread(_make_script, req.mode, title, text, settings)
        if not lines:
            raise HTTPException(status_code=400, detail="Không tách được câu nào từ nội dung đã nhập.")
        story = Story(
            id=stories.new_id(),
            title=title,
            kind={"podcast": "podcast", "quick": "quick"}.get(req.mode, "story"),  # type: ignore[arg-type]
            chapters=chapters,
            source_text=text,
            characters=suggest_voices(characters, settings.narrator_voice),
            lines=lines,
            settings=settings,
        )
        story = stories.save(story)
        try:
            job = _start_script(story.id, req.mode, req.podcast_minutes) if background else None
        except HTTPException:
            stories.delete(story.id)  # job khác chen vào trong lúc tạo: không để lại truyện mồ côi
            raise
        return {"story": story.model_dump(), "job": job, "notes": []}

    @app.post("/api/stories/extract")
    async def api_story_extract(file: Annotated[UploadFile, File(...)]):
        data = await _read_limited(file, MAX_UPLOAD_BYTES)
        try:
            text, chapters = await asyncio.to_thread(extract_text, file.filename or "", data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"text": text, "chapters": chapters}

    @app.post("/api/stories/generate")
    async def api_story_generate(brief: StoryBrief):
        try:
            return await generate_story(store.config, brief)
        except RuntimeError as exc:
            raise _llm_error(exc) from exc

    @app.get("/api/story-options")
    async def api_story_options():
        return {
            "emotions": [{"id": k, "label": v} for k, v in _STORY_EMOTIONS.items()],
            "deliveries": sorted(_ACTING_DELIVERIES),
            "paces": _STORY_PACES,
            "voices": _story_voices(),
            "v8_voices": sorted(
                [
                    {
                        "id": v["id"],
                        "name": v["name"],
                        "gender": g,
                        "region": v.get("region", ""),
                        "style": v.get("style", ""),
                        "summary": v.get("summary", ""),
                        "is_native": bool(v.get("is_native", False)),
                    }
                    for g, vs in v8_voice_catalog().items()
                    for v in vs
                ],
                key=lambda x: (0 if x["is_native"] else 1),
            ),
            "narrator": NARRATOR,
        }

    @app.get("/api/stories/{story_id}")
    async def api_get_story(story_id: str):
        story = _story_or_404(story_id)
        out = {"story": story.model_dump(), "clips": await _clips_map(story)}
        if story_id in job_manager.scripting:
            out["scripting"] = dict(job_manager.scripting[story_id])
        return out

    @app.put("/api/stories/{story_id}")
    async def api_update_story(story_id: str, req: StoryUpdateRequest):
        story = _story_or_404(story_id)
        ids = [line.id for line in req.lines]
        if len(ids) != len(set(ids)):
            raise HTTPException(status_code=400, detail="Mã dòng (id) bị trùng.")
        n_chapters = max(1, len(req.chapters))
        bad = next((line.id for line in req.lines if not 0 <= line.chapter < n_chapters), None)
        if bad is not None:
            raise HTTPException(status_code=400, detail=f"Dòng {bad} trỏ tới chương không tồn tại.")
        if story_id in job_manager.scripting:
            raise HTTPException(status_code=409, detail="Truyện đang được Gemini phân vai, hãy chờ xong rồi sửa.")
        # Giọng v9 và v8 đều hợp lệ: đổi engine không được chặn lưu vì giọng đã chọn theo engine kia
        valid = {v["id"] for v in _story_voices()} | {v["id"] for vs in v8_voice_catalog().values() for v in vs}
        # giọng của tôi đã bị xóa: về tự chọn (như lúc đọc) thay vì chặn mọi lần lưu
        for c in req.characters:
            if c.voice_id not in valid and custom_voices.VOICE_ID_RE.fullmatch(c.voice_id or ""):
                c.voice_id = ""
        if req.settings.narrator_voice not in valid and custom_voices.VOICE_ID_RE.fullmatch(req.settings.narrator_voice):
            req.settings.narrator_voice = StorySettings().narrator_voice
        voices = [c.voice_id for c in req.characters if c.voice_id] + [req.settings.narrator_voice]
        unknown = next((v for v in voices if v not in valid), None)
        if unknown is not None:
            raise HTTPException(status_code=400, detail=f"Giọng `{unknown}` không có trong kho giọng.")
        story.title = req.title.strip() or story.title
        story.chapters = req.chapters
        # chốt giọng tự chọn ngay khi lưu: không để đổi nhân vật khác làm xoay vòng lại giọng (và hash clip)
        story.characters = suggest_voices(req.characters, req.settings.narrator_voice)
        story.lines = req.lines
        story.settings = req.settings
        story = stories.save(story)
        return {"story": story.model_dump(), "clips": await _clips_map(story)}

    @app.delete("/api/stories/{story_id}")
    async def api_delete_story(story_id: str):
        _story_or_404(story_id)
        if job_manager.find_active_job(f"story:{story_id}") is not None:
            raise HTTPException(status_code=409, detail="Truyện đang có job chạy, hãy hủy job trước khi xóa.")
        story = _story_or_404(story_id)
        if story.library_item_id and store.get_library_item(story.library_item_id) is not None:
            # Giữ mục Kho phim: chép ảnh bìa ra ngoài thư mục truyện để Nuvio vẫn hiện poster
            sdir = stories.dir(story_id)
            cover = next((p for p in (sdir / "cover.jpg", sdir / "cover_auto.jpg") if p.is_file()), None)
            if cover is not None:
                _kept_cover(story_id).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cover, _kept_cover(story_id))
        stories.delete(story_id)
        return {"ok": True}

    @app.post("/api/stories/{story_id}/script")
    async def api_story_rescript(story_id: str, req: StoryScriptRequest):
        story = _story_or_404(story_id)
        if not story.source_text.strip():
            raise HTTPException(status_code=400, detail="Truyện không có văn bản gốc để làm lại kịch bản.")
        if story_id in job_manager.scripting:
            raise HTTPException(status_code=409, detail="Truyện đang được Gemini phân vai, hãy chờ xong.")
        if job_manager.find_active_job(f"story:{story_id}") is not None:
            raise HTTPException(status_code=409, detail="Truyện đang có job đọc chạy, hãy chờ xong hoặc hủy job rồi làm lại kịch bản.")
        if req.mode in ("llm", "podcast"):
            _check_llm_script(req.mode, story.source_text)
            return {"story": story.model_dump(), "job": _start_script(story_id, req.mode, req.podcast_minutes), "notes": []}
        characters, lines, chapters = await asyncio.to_thread(
            _make_script, req.mode, story.title, story.source_text, story.settings
        )
        story.characters = suggest_voices(characters, story.settings.narrator_voice)
        story.lines = lines
        story.chapters = chapters
        story.kind = "quick" if req.mode == "quick" else "story"
        return {"story": stories.save(story).model_dump(), "job": None, "notes": []}

    @app.post("/api/stories/{story_id}/reread")
    async def api_story_reread(story_id: str, req: StoryRereadRequest):
        """Xóa clip đã đọc của các câu (câu khác dùng chung clip cũng đọc lại); lần "Tạo audio" sau ra bản khác."""
        story = _story_or_404(story_id)
        if job_manager.find_active_job(f"story:{story_id}") is not None:
            raise HTTPException(status_code=409, detail="Truyện đang có job đọc chạy, hãy chờ xong hoặc hủy job.")
        clips_dir = stories.dir(story_id) / "clips"
        for _line, _cue, h in await asyncio.to_thread(build_cues, story, set(req.line_ids)):
            (clips_dir / f"{h}.wav").unlink(missing_ok=True)
        return {"clips": await _clips_map(story)}

    @app.post("/api/stories/{story_id}/suggest-voices")
    async def api_story_suggest_voices(story_id: str):
        story = _story_or_404(story_id)
        story.characters = suggest_voices(story.characters, story.settings.narrator_voice)
        return {"story": stories.save(story).model_dump()}

    def _no_active_story_job(story_id: str) -> None:
        if job_manager.find_active_job(f"story:{story_id}") is not None:
            raise HTTPException(status_code=409, detail="Truyện đang có job chạy, hãy chờ xong rồi thay file.")

    @app.post("/api/stories/{story_id}/cover")
    async def api_story_cover(story_id: str, file: Annotated[UploadFile, File(...)]):
        _story_or_404(story_id)
        _no_active_story_job(story_id)
        ext = Path(file.filename or "").suffix.lower()
        if ext not in _COVER_EXTS:
            raise HTTPException(status_code=400, detail="Ảnh bìa chỉ nhận JPG, PNG hoặc WEBP.")
        data = await _read_limited(file, 10 * 1024 * 1024)
        sdir = stories.dir(story_id)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / f"upload{ext}"
            src.write_bytes(data)
            try:
                await asyncio.to_thread(_convert_cover, src, sdir / "cover.jpg")
            except (ValueError, subprocess.TimeoutExpired) as exc:
                raise HTTPException(status_code=400, detail="Ảnh bìa không hợp lệ hoặc không đọc được.") from exc
        story = _story_or_404(story_id)
        story.has_cover = True
        stories.save(story)
        return {"ok": True}

    @app.post("/api/stories/{story_id}/bgm")
    async def api_story_bgm(story_id: str, file: Annotated[UploadFile, File(...)]):
        _story_or_404(story_id)
        _no_active_story_job(story_id)
        ext = Path(file.filename or "").suffix.lower()
        if ext not in _BGM_EXTS:
            raise HTTPException(status_code=400, detail="Nhạc nền chỉ nhận MP3, WAV, FLAC, M4A hoặc OGG.")
        data = await _read_limited(file, 50 * 1024 * 1024)
        sdir = stories.dir(story_id)
        target = sdir / f"bgm{ext}"
        part = sdir / ".bgm.part"
        await asyncio.to_thread(part.write_bytes, data)
        for old in sdir.glob("bgm.*"):
            if old != target:
                old.unlink(missing_ok=True)
        os.replace(part, target)
        story = _story_or_404(story_id)
        story.has_bgm = True
        stories.save(story)
        return {"ok": True}

    @app.delete("/api/stories/{story_id}/bgm")
    async def api_story_delete_bgm(story_id: str):
        story = _story_or_404(story_id)
        _no_active_story_job(story_id)
        for old in stories.dir(story_id).glob("bgm.*"):
            old.unlink(missing_ok=True)
        story.has_bgm = False
        stories.save(story)
        return {"ok": True}

    @app.post("/api/stories/{story_id}/render")
    async def api_story_render(story_id: str, req: StoryRenderRequest | None = None):
        _story_or_404(story_id)
        try:
            job = job_manager.start_story_job(story_id, force=bool(req and req.force))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Không tìm thấy truyện.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"job": job.model_dump()}

    @app.get("/api/stories/{story_id}/files/{fmt}")
    async def api_story_file(story_id: str, fmt: str):
        story = _story_or_404(story_id)
        name = story.outputs.get(fmt, "") if fmt in _STORY_FILE_FMTS else ""
        path = stories.dir(story_id) / "out" / name
        if not name or Path(name).name != name or not path.is_file():
            raise HTTPException(status_code=404, detail="Chưa có file này, hãy tạo audio trước.")
        return FileResponse(path, filename=name)

    @app.get("/api/stories/{story_id}/lines/{line_id}/audio")
    async def api_story_line_audio(story_id: str, line_id: int):
        story = _story_or_404(story_id)
        built = await asyncio.to_thread(build_cues, story, {line_id})  # chỉ dựng đúng 1 dòng
        h = built[0][2] if built else None
        clip = stories.dir(story_id) / "clips" / f"{h}.wav"
        if h is None or not clip.is_file():
            raise HTTPException(status_code=404, detail="Câu này chưa được đọc.")
        return FileResponse(clip, media_type="audio/wav")

    @app.get("/stories/{story_id}/cover")
    async def public_story_cover(story_id: str):
        """Ảnh bìa công khai cho Nuvio TV (ảnh tải lên, hoặc ảnh tự tạo khi xuất bản)."""
        if not valid_story_id(story_id):
            raise HTTPException(status_code=404, detail="Không có ảnh bìa.")
        sdir = stories.dir(story_id)
        cover = next((p for p in (sdir / "cover.jpg", sdir / "cover_auto.jpg", _kept_cover(story_id)) if p.is_file()), None)
        if cover is None:
            raise HTTPException(status_code=404, detail="Không có ảnh bìa.")
        return FileResponse(cover, media_type="image/jpeg")

    return app


app = create_app()


def main() -> None:
    """CLI entrypoint (`uv run thuyet-minh`)."""
    store = app.state.store
    base = store.get_addon_base_url()
    print(f"\n[Thuyet Minh] Web UI: {base}/")
    print(f"[Thuyet Minh] Addon cho Nuvio TV: {base}/manifest.json\n")
    uvicorn.run(app, host=store.config.host, port=store.config.port)


if __name__ == "__main__":
    main()
