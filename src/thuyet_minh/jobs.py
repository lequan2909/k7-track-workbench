"""Background job orchestration tying subtitles, Colab TTS, and local/Colab muxing."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import re
import shutil
import tarfile
import threading
import time
import unicodedata
import uuid
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from thuyet_minh import custom_voices, story_audio
from thuyet_minh.actor_clone import build_actor_clone_profiles
from thuyet_minh.addon import base_meta_id, build_auto_job_request, pick_auto_stream
from thuyet_minh.agy_director import (
    apply_default_single_voice,
    direct_script_with_agy,
    translate_cues_with_agy_file,
)
from thuyet_minh.colab_runner import (
    BANK_EMOTIONS,
    ColabDubRunner,
    InvalidSourceVideoError,
    decide_pipeline,
    omnivoice_bank_clip,
    probe_and_validate_remote_video,
    stream_download_with_resume,
    validate_remote_video_response,
)
from thuyet_minh.config import LocalStore
from thuyet_minh.job_checkpoints import (
    checkpoint_dir_for_job,
    cleanup_stale_checkpoints,
    delete_checkpoint,
    inspect_checkpoint,
    load_script_checkpoint,
    migrate_checkpoint,
    prune_work_dir_for_checkpoint,
    save_script_checkpoint,
)
from thuyet_minh.languages import (
    QWEN3_VOICES,
    get_language,
    is_qwen3_voice,
    matches_lang,
    normalize_lang_code,
    resolve_qwen3_voice,
)
from thuyet_minh.local_gpu_client import (
    check_local_gpu_worker,
    run_pyannote_on_local_pc,
    run_vieneu_v8_on_local_pc,
)
from thuyet_minh.manual_cast import tag_sdh_text
from thuyet_minh.media_ffmpeg import (
    align_srt_with_ffsubsync,
    extract_embedded_subtitle,
    mux_mkv,
    mux_mkv_copy,
    probe_media,
    probe_subtitle_tracks,
)
from thuyet_minh.models import (
    AudioTrackInfo,
    EmbeddedSubTrack,
    JobCreateRequest,
    JobState,
    LibraryItem,
    SeriesCast,
    Story,
    SubtitleCandidate,
    SubtitleCue,
    SyncReport,
    VoiceProfile,
    utc_now_iso,
)
from thuyet_minh.pyannote_diarizer import (
    assign_pyannote_speakers_to_cues,
    extract_center_audio_16k,
    run_pyannote_on_colab,
)
from thuyet_minh.sdh_matcher import (
    SDHQuality,
    filter_singing_cues_from_reference,
    match_sdh_to_vietnamese_cues,
    parse_sdh_cues,
    score_sdh_quality,
)
from thuyet_minh.series_cast import (
    SeriesCastStore,
    apply_series_cast,
    build_cast_report,
    canonical_v8_voice,
    enforce_child_guard,
    engine_of,
    episode_key,
    match_series_character,
    series_key,
    update_series_cast,
    voice_names,
)
from thuyet_minh.srt_utils import (
    OMNIVOICE_CHILD_VOICES,
    apply_manual_casting,
    apply_narration_voices,
    build_movie_character_bible,
    compute_cue_slots,
    direct_narration_with_gemini,
    filter_junk_subtitles,
    measure_sync_quality,
    merge_rapid_dialogue_cues,
    narration_label,
    narrator_voice_catalog,
    parse_subtitles,
    serialize_srt,
    split_dialogue_turns,
    translate_cues_auto,
)
from thuyet_minh.story import (
    StoryStore,
    build_cues,
    is_speakable,
    llm_script,
    podcast_script,
    split_chapters,
    suggest_voices,
)
from thuyet_minh.story_director import direct_story_with_agy
from thuyet_minh.stremio_client import (
    _release_tokens,
    download_subtitle_text,
    fetch_meta,
    fetch_streams,
    fetch_subtitles,
    rank_subtitles_for_release,
)
from thuyet_minh.whisper_sync import anchor_sync_with_whisper

# Mã tập: <mã phim>:<mùa>:<tập>, mã phim là tt123 hoặc có tiền tố (tmdb:1396)
_EPISODE_ID_RE = re.compile(r"(tt\d+|[a-z]+:\d+):(\d+):(\d+)")
_LINK_RE = re.compile(r"https?://[^\s'\"\]]+")
_FINAL = ("completed", "failed")


class _BlindCastingBlockedError(RuntimeError):
    """Chặn job tiếp tục khi Pyannote lỗi và không có dữ liệu nhân vật SDH đáng tin cậy."""


async def _drain(fut: Awaitable[Any]) -> None:
    """Chờ fut (luồng run_job, colab stop) xong hẳn dù task bị hủy thêm lần nữa; bị hủy thì ném lại sau khi xong.

    `with suppress(BaseException): await fut` nuốt lần hủy thứ 2 và thoát sớm: _run_slot bị nhả khi VM còn chạy.
    """
    fut = asyncio.ensure_future(fut)
    cancelled = False
    while not fut.done():
        try:
            await asyncio.shield(fut)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:  # noqa: BLE001 - lỗi của fut do nơi gọi xử lý
            break
    if cancelled:
        raise asyncio.CancelledError
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_filename(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name).strip("._")
    return cleaned or "movie"


def ascii_filename(title: str, fallback: str = "truyen") -> str:
    """Tên file ASCII dễ đọc từ tiêu đề tiếng Việt ("Cậu bé" -> "Cau_be")."""
    folded = unicodedata.normalize("NFKD", title.replace("đ", "d").replace("Đ", "D"))
    folded = folded.encode("ascii", "ignore").decode("ascii")
    return sanitize_filename(folded) if re.search(r"[A-Za-z0-9]", folded) else fallback


def is_valid_sub(text: str, min_cues: int = 1) -> bool:
    """Phụ đề thật (không phải file báo lỗi/hết hạn mức của SubMaker, OpenSubtitles, SCS)."""
    if not text or len(text.strip()) < 10:
        return False
    lower = text.lower()
    if (
        "subtitle problem detected" in lower
        or "unexpected error occurred" in lower
        or "please try another subtitle" in lower
        or "daily download limit reached" in lower
        or "download limit reached" in lower
        or "quota will be renewed" in lower
        or "informational subtitle was generated" in lower
        or ("opensubtitles" in lower and "limit" in lower)
        or "is not connected" in lower
        or "reconnect in account settings" in lower
    ):
        return False
    try:
        parsed = parse_subtitles(text)
        return len(parsed) >= min_cues
    except Exception:  # noqa: BLE001
        return False


_STORY_BATCH = 600  # câu mỗi lần run_job: đa số truyện chỉ 1 lô = 1 lần nạp model
# Cấu hình Colab của job truyện: chế độ clip, không mang khóa LLM/R2 (hf_token giữ cho G-OmniVoice)
class JobCancelledError(RuntimeError):
    """Người dùng đã hủy job: ném từ log_cb để luồng runner Colab thoát sớm."""


_STORY_COLAB_CFG = {"timing": "clips", "llm_api_key": "", "r2_access_key_id": "", "r2_secret_access_key": ""}
_CLIP_NAME_RE = re.compile(r"clip_(\d+)\.wav")
_MAX_CLIP_BYTES = 64 * 1024 * 1024


def extract_story_clips(tar_path: Path, hashes: list[str], clips_dir: Path) -> int:
    """Giải nén an toàn tar clip của worker: chỉ nhận tên phẳng `clip_<n>.wav` và `manifest.json`.

    Clip ở vị trí idx (theo manifest) được lưu thành `clips_dir/<hashes[idx]>.wav`. Trả số clip đã lưu.
    """
    clips_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    with tarfile.open(tar_path, "r:*") as tf:
        members: dict[str, tarfile.TarInfo] = {}
        for m in tf.getmembers():
            name = m.name.removeprefix("./")
            if m.isfile() and (name == "manifest.json" or _CLIP_NAME_RE.fullmatch(name)) and m.size <= _MAX_CLIP_BYTES:
                members[name] = m
        if "manifest.json" in members:
            raw = json.loads(tf.extractfile(members["manifest.json"]).read().decode("utf-8"))  # type: ignore[union-attr]
            mapping = {int(k): str(v.get("file") or "") for k, v in raw.items() if str(k).isdigit() and isinstance(v, dict)}
        else:  # không có manifest: suy idx từ tên file
            mapping = {int(_CLIP_NAME_RE.fullmatch(n).group(1)): n for n in members if n != "manifest.json"}  # type: ignore[union-attr]
        for idx, fname in mapping.items():
            member = members.get(fname) if fname != "manifest.json" else None
            if member is None or not 0 <= idx < len(hashes):
                continue
            data = tf.extractfile(member).read()  # type: ignore[union-attr]
            if data[:4] != b"RIFF":
                continue
            part = clips_dir / f".{hashes[idx]}.part"
            part.write_bytes(data)
            os.replace(part, clips_dir / f"{hashes[idx]}.wav")
            saved += 1
    return saved


SCRIPT_NOTE_PREFIX = "Lưu ý: "  # dòng log job phân vai mà UI hiện lại cho người dùng khi xong
_DESIGN_COLAB_CFG = {"timing": "design", "llm_api_key": "", "r2_access_key_id": "", "r2_secret_access_key": ""}
_DESIGN_WAV_RE = re.compile(r"v(\d+)_c(\d+)\.wav")
_DESIGN_JOB_RE = re.compile(r"[0-9a-f]{10}")
DESIGN_KEEP_SEC = 7 * 24 * 3600
_TRANSCRIPT_KEY_RE = re.compile(r"([A-Za-z0-9_-]{1,64})/(" + "|".join(BANK_EMOTIONS) + r")")


def extract_design_clips(tar_path: Path, out_dir: Path) -> list[str]:
    """Giải nén an toàn tar Voice Design: chỉ nhận tên phẳng `v<n>_c<m>.wav` (RIFF). Trả các tên đã lưu."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            name = m.name.removeprefix("./")
            if not (m.isfile() and _DESIGN_WAV_RE.fullmatch(name) and m.size <= _MAX_CLIP_BYTES):
                continue  # manifest.json được phép nhưng không cần: tên file đã mang chỉ số
            data = tf.extractfile(m).read()  # type: ignore[union-attr]
            if data[:4] != b"RIFF":
                continue
            part = out_dir / f".{name}.part"
            part.write_bytes(data)
            os.replace(part, out_dir / name)
            saved.append(name)
    return saved


def save_bank_transcripts(transcripts: Any) -> int:
    """Ghi transcript worker nhận dạng (ASR) thành <emotion>.txt cạnh clip mẫu để lần sau khỏi nhận dạng lại.

    Khóa phải đúng dạng `<voice_id>/<emotion>`; không ghi đè transcript đã có (người dùng nhập được ưu tiên).
    """
    saved = 0
    for key, text in transcripts.items() if isinstance(transcripts, dict) else ():
        m = _TRANSCRIPT_KEY_RE.fullmatch(str(key))
        text = str(text or "").strip()
        wav = omnivoice_bank_clip(m[1], m[2]) if m and text else None
        if wav is None or wav.with_suffix(".txt").is_file():
            continue
        try:
            wav.with_suffix(".txt").write_text(text[:2000], encoding="utf-8")
            saved += 1
        except OSError:
            continue
    return saved


def merge_script_characters(old: list[Any], new: list[Any]) -> list[Any]:
    """Giữ voice_id người dùng đã chọn cho nhân vật trùng tên (không phân biệt hoa thường)."""
    chosen = {c.name.strip().lower(): c.voice_id for c in old if c.voice_id}
    out = [c.model_copy() for c in new]
    for c in out:
        c.voice_id = chosen.get(c.name.strip().lower(), c.voice_id)
    return out


class JobManager:
    """Manage dubbing jobs and run heavy IO/Colab tasks off the event loop."""

    def __init__(
        self,
        store: LocalStore,
        *,
        colab_runner_factory: Callable[..., Any] | None = None,
        video_downloader: Callable[..., Path] | None = None,
        media_prober: Callable[..., tuple[float, list[AudioTrackInfo]]] | None = None,
        muxer: Callable[..., Path] | None = None,
        sub_aligner: Callable[..., SyncReport] | None = None,
        sub_fetcher: Callable[..., Any] | None = None,
        sub_text_downloader: Callable[..., Any] | None = None,
        sub_prober: Callable[..., list[EmbeddedSubTrack]] | None = None,
        sub_extractor: Callable[..., Path] | None = None,
        muxer_copy: Callable[..., Path] | None = None,
    ):
        self.store = store
        self.jobs: dict[str, JobState] = {}
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._cancelled: set[str] = set()  # job đã bấm hủy: log_cb của runner Colab thấy là dừng
        self._colab_runner_factory = colab_runner_factory or ColabDubRunner
        self._video_downloader = video_downloader or stream_download_with_resume
        self._media_prober = media_prober or probe_media
        self._muxer = muxer or mux_mkv
        self._muxer_copy = muxer_copy or mux_mkv_copy
        self._sub_aligner = sub_aligner or align_srt_with_ffsubsync
        self._sub_fetcher = sub_fetcher or fetch_subtitles
        self._sub_text_downloader = sub_text_downloader or download_subtitle_text
        self._sub_prober = sub_prober or probe_subtitle_tracks
        self._sub_extractor = sub_extractor or extract_embedded_subtitle
        # Chạy lần lượt 1 job: tránh mở nhiều phiên Colab GPU cùng lúc
        self._run_slot = asyncio.Semaphore(1)
        self._batch_tasks: dict[str, asyncio.Task] = {}  # batch_id -> task chạy cả loạt tập series
        self._tasks: dict[str, asyncio.Task] = {}  # giữ tham chiếu: event loop chỉ giữ task yếu, có thể bị dọn giữa chừng
        self.story_store = StoryStore(Path(store.root_dir) / "data" / "stories")
        self.series_cast = SeriesCastStore(Path(store.root_dir) / "data" / "series_cast")
        self.series_cast_v8 = SeriesCastStore(Path(store.root_dir) / "data" / "series_cast" / "v8")
        self.scripting: dict[str, dict[str, Any]] = {}  # story_id -> {job_id, done, total, message} khi đang phân vai
        self._load_jobs_from_disk()
        self._cleanup_design_dirs()
        self._cleanup_stale_checkpoints()

    @property
    def config(self) -> Any:
        return self.store.config

    def list_jobs(self) -> list[JobState]:
        return sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get_job(self, job_id: str) -> JobState | None:
        return self.jobs.get(job_id)

    def _log(self, job: JobState, message: str, status: str | None = None, progress: int | None = None) -> None:
        if status:
            job.status = status  # type: ignore[assignment]
        if progress is not None:
            job.progress = progress
        job.updated_at = utc_now_iso()
        job.logs.append(message)

    def _log_dir(self) -> Path:
        return Path(self.store.root_dir) / "data" / "logs"

    def _load_jobs_from_disk(self, limit: int = 50) -> None:
        """Nạp lại lịch sử job sau khi daemon khởi động lại; job đang chạy dở coi như lỗi và tắt phiên Colab của nó."""
        jobs = (f for f in self._log_dir().glob("*.json") if not f.name.endswith(".cast.json"))  # bỏ báo cáo phân vai
        files = sorted(jobs, key=lambda f: f.stat().st_mtime, reverse=True)[:limit]
        stopped: set[str] = set()  # cả loạt dùng chung 1 phiên: chỉ tắt 1 lần
        for f in files:
            try:
                job = JobState.model_validate_json(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if job.status not in ("completed", "failed"):
                job.status = "failed"
                job.error = "Server khởi động lại khi job đang chạy."
                job.logs.append(job.error)
                self._save_job_logs_to_disk(job)
                if job.colab_session and job.colab_session not in stopped:
                    stopped.add(job.colab_session)
                    threading.Thread(target=self._stop_colab, args=(job,), daemon=True).start()
            self.jobs[job.id] = job

    async def shutdown(self) -> None:
        """Tắt server: tắt VM Colab của job/loạt đang chạy, không để GPU chạy không tới khi Google thu hồi."""
        running = {j.colab_session: j for j in self.jobs.values() if j.colab_session and j.status not in _FINAL}
        await asyncio.gather(*(asyncio.to_thread(self._stop_colab, j) for j in running.values()), return_exceptions=True)

    def _stop_colab(self, job: JobState) -> None:
        with contextlib.suppress(Exception):
            self._colab_runner_factory(self.store.config, Path(self.store.config.tmp_dir), job.colab_session).stop_session()

    def cancel_job(self, job_id: str) -> JobState | None:
        """Hủy job đang chờ/chạy: dừng task, tắt phiên Colab. Thư mục tmp được khối finally của execute_job dọn."""
        job = self.jobs.get(job_id)
        if job is None or job.status in ("completed", "failed"):
            return job
        job.error = "Đã hủy theo yêu cầu."
        self._log(job, job.error, status="failed")
        task = self._tasks.get(job_id)
        if task is not None:
            task.cancel()
        else:
            self._save_job_logs_to_disk(job)
        # Job phân vai không mở Colab; tập còn chờ trong loạt không được tắt VM dùng chung của tập đang chạy
        if job.colab_session and (not job.batch_id or task is not None):
            self._cancelled.add(job_id)
            # Tập trong loạt tự tắt VM đồng bộ trong execute_job: luồng nền chạy trễ có thể tắt nhầm phiên mới của tập sau
            if not job.batch_id:
                threading.Thread(target=self._stop_colab, args=(job,), daemon=True).start()
        return job

    def clear_finished_jobs(self) -> int:
        """Xóa job đã xong/lỗi khỏi danh sách. Giữ file .log để tra cứu, chỉ xóa .json để không nạp lại."""
        done = [j.id for j in self.jobs.values() if j.status in ("completed", "failed") and j.id not in self._tasks]
        tmp_dir = Path(self.store.config.tmp_dir)
        for job_id in done:
            del self.jobs[job_id]
            (self._log_dir() / f"{job_id}.json").unlink(missing_ok=True)
            (self._log_dir() / f"{job_id}.cast.json").unlink(missing_ok=True)
            delete_checkpoint(tmp_dir, job_id)
        return len(done)

    def delete_job(self, job_id: str) -> bool:
        """Xóa riêng một job đã kết thúc (completed/failed) khỏi danh sách, kèm dọn sạch checkpoint tạm."""
        job = self.jobs.get(job_id)
        if job is None:
            return False
        if job.status not in ("completed", "failed") or job_id in self._tasks:
            raise ValueError("Không thể xóa job đang chạy, hãy hủy trước.")
        del self.jobs[job_id]
        (self._log_dir() / f"{job_id}.json").unlink(missing_ok=True)
        (self._log_dir() / f"{job_id}.cast.json").unlink(missing_ok=True)
        delete_checkpoint(Path(self.store.config.tmp_dir), job_id)
        return True

    def get_job_checkpoint(self, job_id: str) -> dict[str, Any]:
        """Trả về thông tin checkpoint (dung lượng, các mốc đã xong) của 1 job."""
        job = self.jobs.get(job_id)
        if job is None or job.status != "failed" or job_id in self._tasks:
            return {"has_checkpoint": False, "size_bytes": 0, "stages": []}
        return inspect_checkpoint(Path(self.store.config.tmp_dir), job_id)

    def delete_job_checkpoint(self, job_id: str) -> int:
        """Xóa chủ động thư mục checkpoint tạm của 1 job đã dừng để giải phóng ổ cứng."""
        if job_id in self._tasks:
            raise ValueError("Không thể xóa bộ nhớ tạm của job đang chạy.")
        return delete_checkpoint(Path(self.store.config.tmp_dir), job_id)

    def cleanup_all_checkpoints(self) -> tuple[int, int]:
        """Xóa sạch mọi thư mục checkpoint tạm của tất cả job không đang chạy."""
        active_ids = {
            jid
            for jid, j in self.jobs.items()
            if j.status not in ("completed", "failed") or jid in self._tasks
        }
        return cleanup_stale_checkpoints(Path(self.store.config.tmp_dir), active_ids, max_age_hours=0.0)

    def _cleanup_stale_checkpoints(self, max_age_hours: float = 24.0) -> None:
        active_ids = {
            jid
            for jid, j in self.jobs.items()
            if j.status not in ("completed", "failed") or jid in self._tasks
        }
        cleanup_stale_checkpoints(Path(self.store.config.tmp_dir), active_ids, max_age_hours=max_age_hours)

    def _find_resumable_job_id(self, stremio_id: str, video_size_bytes: int, worker_version: str) -> str:
        """Tìm job failed gần nhất cùng stremio_id có checkpoint hợp lệ để tự động kế thừa."""
        if not stremio_id:
            return ""
        tmp_dir = Path(self.store.config.tmp_dir)
        for j in self.list_jobs():
            if j.status != "failed" or j.stremio_id != stremio_id or j.id in self._tasks:
                continue
            payload = j.request_payload or {}
            if payload.get("worker_version") and payload.get("worker_version") != worker_version:
                continue
            old_size = int(payload.get("video_size_bytes") or 0)
            if video_size_bytes > 0 and old_size > 0 and old_size != video_size_bytes:
                continue
            if inspect_checkpoint(tmp_dir, j.id)["has_checkpoint"]:
                return j.id
        return ""

    def retry_job(self, job_id: str) -> JobState:
        """Chạy lại một job đã thất bại từ đầu (xóa checkpoint cũ nếu có)."""
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.status not in ("completed", "failed") or job_id in self._tasks:
            raise ValueError("Job đang chạy, không thể làm lại.")
        if not job.request_payload:
            raise ValueError("Job này không lưu cấu hình gốc để làm lại.")
        delete_checkpoint(Path(self.store.config.tmp_dir), job_id)
        req = JobCreateRequest.model_validate(job.request_payload)
        return self.start_job(req, source=job.source, auto_resume=False)

    def resume_job(self, job_id: str, refreshed_video_url: str = "") -> JobState:
        """Tiếp tục một job bị lỗi từ các mốc checkpoint đã lưu (phụ đề, phân vai, video, TTS)."""
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.status != "failed" or job_id in self._tasks:
            raise ValueError("Chỉ có thể tiếp tục job đã thất bại.")
        if not job.request_payload:
            raise ValueError("Job này không lưu cấu hình gốc để tiếp tục.")
        payload = dict(job.request_payload)
        if refreshed_video_url:
            payload["video_url"] = refreshed_video_url
        req = JobCreateRequest.model_validate(payload)
        return self.start_job(req, source=job.source, resume_from_job_id=job_id)

    def create_job_record(self, req: JobCreateRequest) -> JobState:
        job_id = uuid.uuid4().hex[:10]
        session_name = f"tm-{job_id}"
        job = JobState(
            id=job_id,
            title=req.title,
            stremio_type=req.stremio_type,
            stremio_id=req.stremio_id,
            colab_session=session_name,
            request_payload=req.model_dump(mode="json"),
        )
        self.jobs[job_id] = job
        self._save_job_logs_to_disk(job)  # để còn thấy job nếu daemon tắt giữa chừng
        return job

    def find_active_job(self, stremio_id: str) -> JobState | None:
        return next(
            (j for j in self.jobs.values() if j.stremio_id == stremio_id and j.status not in ("completed", "failed")),
            None,
        )

    def start_job(
        self,
        req: JobCreateRequest,
        source: str = "web",
        *,
        resume_from_job_id: str = "",
        auto_resume: bool = True,
    ) -> JobState:
        # Bấm trùng (web hoặc Nuvio) cho tập đang chạy: trả lại job cũ thay vì tạo job thứ hai
        active = self.find_active_job(req.stremio_id)
        if active is not None:
            return active
        self._cleanup_stale_checkpoints()
        if not resume_from_job_id and auto_resume and source == "nuvio":
            resume_from_job_id = self._find_resumable_job_id(
                req.stremio_id, req.video_size_bytes, req.worker_version
            )
        job = self.create_job_record(req)
        job.source = source
        self._spawn(job, lambda: self.execute_job(job, req, resume_from_job_id=resume_from_job_id))
        return job

    def start_series_batch(
        self, template: JobCreateRequest, episode_ids: list[str], source: str = "web"
    ) -> tuple[str, list[JobState]]:
        """Tạo ngay 1 job/tập rồi chạy cả loạt tuần tự trong 1 lượt _run_slot, dùng chung phiên Colab `tm-b<batch_id>`."""
        if template.stremio_type != "series":
            raise ValueError("Chỉ phim bộ (series) mới chạy được nhiều tập.")
        if not 1 <= len(episode_ids) <= 50:
            raise ValueError("Cần chọn từ 1 đến 50 tập.")
        if len(set(episode_ids)) != len(episode_ids):
            raise ValueError("Danh sách tập bị trùng.")
        parsed = [_EPISODE_ID_RE.fullmatch(e) for e in episode_ids]
        if not all(parsed) or len({m.group(1) for m in parsed if m}) != 1:
            raise ValueError("Mã tập phải có dạng <id>:<mùa>:<tập> và cùng một bộ phim.")
        batch_id = uuid.uuid4().hex[:10]
        jobs: list[JobState] = []
        for m in parsed:
            assert m is not None
            job = JobState(
                id=uuid.uuid4().hex[:10],
                title=f"{template.title.strip() or m.group(1)} S{int(m.group(2))}E{int(m.group(3))}",
                stremio_type="series",
                stremio_id=m.group(0),
                colab_session=f"tm-b{batch_id}",
                batch_id=batch_id,
                source=source,  # type: ignore[arg-type]
            )
            self.jobs[job.id] = job
            self._save_job_logs_to_disk(job)
            jobs.append(job)
        task = asyncio.create_task(self._run_batch(jobs, template))
        self._batch_tasks[batch_id] = task
        task.add_done_callback(lambda _t: self._batch_tasks.pop(batch_id, None))
        return batch_id, jobs

    def cancel_batch(self, batch_id: str) -> int | None:
        """Hủy tập đang chạy và mọi tập chưa chạy; VM dùng chung tắt ở finally của _run_batch. None nếu không có loạt."""
        jobs = [j for j in self.jobs.values() if j.batch_id == batch_id]
        if not jobs:
            return None
        pending = [j for j in jobs if j.status not in _FINAL]
        for j in pending:
            self.cancel_job(j.id)
        task = self._batch_tasks.get(batch_id)
        if task is not None and not task.cancelling():  # bấm hủy 2 lần không được hủy chồng
            task.cancel()
        return len(pending)

    async def _run_batch(self, jobs: list[JobState], template: JobCreateRequest) -> None:
        try:
            async with self._run_slot:  # giữ slot suốt loạt: job khác không chen giữa, VM chỉ phục vụ loạt này
                for job in jobs:
                    if job.status in _FINAL:  # tập đã bị hủy lẻ khi còn chờ
                        continue
                    task = asyncio.create_task(self._run_batch_episode(job, template))
                    self._tasks[job.id] = task  # cancel_job(tập) chỉ hủy task này, loạt chạy tiếp
                    try:
                        await task
                    except asyncio.CancelledError:
                        current = asyncio.current_task()
                        if current is not None and current.cancelling():
                            raise  # cả loạt bị hủy
                    finally:
                        self._tasks.pop(job.id, None)
                        self._cancelled.discard(job.id)
        except asyncio.CancelledError:
            pass
        finally:
            for job in jobs:
                if job.status not in _FINAL:
                    job.error = "Đã hủy theo yêu cầu."
                    self._log(job, job.error, status="failed")
                    self._save_job_logs_to_disk(job)
            await _drain(asyncio.to_thread(self._stop_colab, jobs[0]))

    async def _run_batch_episode(self, job: JobState, template: JobCreateRequest) -> None:
        """1 tập của loạt: bỏ qua nếu đã có trong Kho, không thì lấy nguồn TorBox như luồng TV rồi chạy execute_job."""
        cfg = self.store.config
        try:
            have = self.store.find_library_by_stremio_id(job.stremio_id)
            if have:
                job.library_item_id = have[0].id
                self._log(job, "Tập này đã có trong Kho phim, bỏ qua.", status="completed", progress=100)
                return
            self._log(job, "Đang lấy thông tin tập và nguồn TorBox...", status="preparing_sub", progress=2)
            try:
                meta = await fetch_meta(cfg.aiometadata_url, "series", base_meta_id("series", job.stremio_id))
                streams = await fetch_streams(cfg.aiostreams_url, "series", job.stremio_id)
            except Exception as exc:  # noqa: BLE001
                job.error = "Không lấy được thông tin tập hoặc nguồn TorBox: " + _LINK_RE.sub("<link>", str(exc))
                self._log(job, f"Lỗi: {job.error}", status="failed")
                return
            stream = pick_auto_stream(streams, cfg.addon_resolution, cfg.addon_max_size_gb)
            if stream is None:
                job.error = "Không tìm thấy nguồn video TorBox phù hợp cho tập này."
                self._log(job, f"Lỗi: {job.error}", status="failed")
                return
            auto = build_auto_job_request(cfg, "series", job.stremio_id, meta, stream)
            # Giọng, chế độ đọc, ducking, định dạng audio theo Cài đặt Addon (tab 6), giống job tạo từ TV
            req = auto.model_copy(update={"title": template.title.strip() or auto.title})
            self._log(job, f"Nguồn: {stream.filename or stream.name} ({stream.size_bytes / 1024**3:.1f} GB)")
            await self.execute_job(job, req)
        finally:
            self._save_job_logs_to_disk(job)

    def _spawn(self, job: JobState, run: Callable[[], Awaitable[None]]) -> None:
        task = asyncio.create_task(self._run_in_turn(job, run))
        self._tasks[job.id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job.id, None))

    async def _run_in_turn(self, job: JobState, run: Callable[[], Awaitable[None]]) -> None:
        try:
            async with self._run_slot:
                await run()
        except asyncio.CancelledError:
            self._save_job_logs_to_disk(job)  # hủy khi còn chờ lượt: execute_job chưa chạy nên chưa lưu
        finally:
            self._cancelled.discard(job.id)

    def _colab_log(self, job: JobState) -> Callable[[str], None]:
        """log_cb cho runner Colab. Job đã hủy thì ném lỗi để run_job thoát và tự `colab stop` trong finally.

        Bịt khe hở: bấm hủy lúc `colab new` đang xin VM thì lệnh stop chưa thấy phiên, VM vẫn mở;
        log ngay sau `colab new` (và mỗi lần upload / tiến độ đọc) sẽ chặn lại tại đây.
        """

        def cb(msg: str) -> None:
            if job.id in self._cancelled:
                raise JobCancelledError("Job đã bị hủy, dừng Colab.")
            self._log(job, msg)

        return cb

    def _save_job_logs_to_disk(self, job: JobState) -> None:
        """Persist structured job logs and state to data/logs/ for post-run analysis."""
        try:
            log_dir = self._log_dir()
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"{job.id}.log").write_text("\n".join(job.logs) + "\n", encoding="utf-8")
            (log_dir / f"{job.id}.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
        except OSError:
            return

    def cast_store(self, engine: str) -> SeriesCastStore:
        """Kho bộ nhớ giọng theo engine: v8 ở data/series_cast/v8, v9 ở data/series_cast (giữ chỗ cũ)."""
        return self.series_cast_v8 if engine == "v8" else self.series_cast

    async def _finish_series_cast(
        self,
        job: JobState,
        req: JobCreateRequest,
        cues: list[SubtitleCue],
        bible: dict[str, Any] | None,
        series_id: str | None,
        series_cast: SeriesCast | None,
        episode: str,
        notes: list[str],
        engine: str = "v9",
    ) -> None:
        """Sau Voice Director: chặn giọng trẻ em cho vai chính, cập nhật bộ nhớ giọng, ghi báo cáo phân vai.

        Mọi lỗi chỉ log cảnh báo: không được làm hỏng job.
        """
        store = self.cast_store(engine)
        try:
            # Giọng trẻ em riêng chỉ có ở v9; preset trẻ em v8 thực chất là giọng người lớn
            _, guard_notes = enforce_child_guard(cues, bible, series_cast, req.speaker_map) if engine == "v9" else (cues, [])
            notes += guard_notes
            for n in guard_notes:
                self._log(job, n)
        except Exception as exc:  # noqa: BLE001
            self._log(job, f"⚠️ [Chặn giọng trẻ em] Lỗi ({exc}), giữ phân vai của Director.")
        before = series_cast.model_copy(deep=True) if series_cast else None
        if series_id:
            try:
                # Đọc lại bộ nhớ: người dùng có thể đã sửa/xóa trên web trong lúc Director chạy (vài phút)
                # shortcut: còn khe nhỏ giữa get và save không khóa chung; cần store.update(fn) nếu có nhiều nơi ghi đồng thời
                fresh = await asyncio.to_thread(store.get, series_id)
                cast = fresh or SeriesCast(series_id=series_id, title=req.title)
                n_before = len(cast.characters)
                cast.title = cast.title or req.title
                update_series_cast(cast, bible, cues, episode, req.speaker_map, lock_manual=req.save_cast_to_series)
                if engine == "v8":  # worker v8 và giao diện cần đúng chính tả ('Anh Khôi', không phải 'anh khôi')
                    for ch in cast.characters:
                        ch.voice_id = canonical_v8_voice(ch.voice_id) or ch.voice_id
                if cast.characters:
                    await asyncio.to_thread(store.save, cast)
                n_new = len(cast.characters) - n_before
                reused = sum(1 for n in {c.character for c in cues if c.character} if match_series_character(n, before))
                for n in notes:
                    if not n.startswith("🛡"):
                        self._log(job, f"🧠 [Giọng theo bộ phim] {n}")
                self._log(job, f"🧠 [Giọng theo bộ phim] Dùng lại {reused} nhân vật đã nhớ, thêm {n_new} nhân vật mới")
            except Exception as exc:  # noqa: BLE001
                self._log(job, f"⚠️ [Giọng theo bộ phim] Không lưu được bộ nhớ giọng ({exc}), bỏ qua.")
        try:
            report = build_cast_report(series_id, episode, cues, bible, before, req.speaker_map, notes, engine)
            log_dir = self._log_dir()
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"{job.id}.cast.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:  # noqa: BLE001
            self._log(job, f"⚠️ [Báo cáo phân vai] Không ghi được ({exc}).")

    def read_cast_report(self, job_id: str) -> dict[str, Any] | None:
        if not re.fullmatch(r"[0-9a-f]{10}", job_id or ""):
            return None
        path = self._log_dir() / f"{job_id}.cast.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    async def pick_best_sdh(
        self, req: JobCreateRequest, raw_candidates: list[SubtitleCandidate], log: Callable[[str], None]
    ) -> tuple[list[Any] | None, str, SubtitleCandidate | None, SDHQuality | None]:
        """Chọn bản phụ đề SDH tiếng Anh có nhiều tên nhân vật nhất (dùng cho job và tab phân vai thủ công)."""
        cfg = self.store.config
        eng_candidates = [c for c in raw_candidates if c.lang.lower() in {"eng", "en", "english"}]

        # Sắp xếp ưu tiên:
        # 1. Có từ khóa SDH / HI / CC trong tên hoặc nhãn
        # 2. Nguồn không bị giới hạn 20 sub/ngày (SubSource -> SubDL -> OpenSubtitles)
        # 3. Độ khớp với tên release phim
        release_tokens = _release_tokens(req.video_filename)

        def _sdh_rank_key(c: SubtitleCandidate) -> tuple[int, int, int]:
            comb = f"{c.label} {c.id} {c.url}".lower()
            has_hi = 1 if any(k in comb for k in ("-hi", ".hi.", "_hi.", "[hi]", "sdh", "hearing", "impaired", "cc")) else 0
            if "subsource" in comb:
                src_tier = 0
            elif "subdl" in comb:
                src_tier = 1
            else:
                src_tier = 2
            cand_tokens = _release_tokens(comb) if release_tokens else set()
            overlap = len(release_tokens & cand_tokens) if release_tokens else 0
            return (-has_hi, src_tier, -overlap)

        sdh_sorted = sorted(eng_candidates, key=_sdh_rank_key)
        if req.sdh_subtitle_url:
            # Bản SDH người dùng đã phân vai ở tab thủ công: chỉ dùng đúng bản đó để tên nhân vật khớp
            sdh_sorted = [SubtitleCandidate(id="sdh_phan_vai", lang="eng", url=req.sdh_subtitle_url, label="SDH đã phân vai")]

        # Cơ chế Lazy Check: Tối đa thử 3 ứng viên hàng đầu.
        # Nếu gặp file có >= 15 tag nhân vật (chuẩn SDH xịn) -> DỪNG NGAY!
        MAX_SDH_PROBES = 3
        best_candidate_cues = None
        best_candidate_text = ""
        best_candidate_obj = None
        best_quality: SDHQuality | None = None

        for cand in sdh_sorted[:MAX_SDH_PROBES]:
            try:
                sdh_text = await self._sub_text_downloader(cand.url)
                if not is_valid_sub(sdh_text, min_cues=1):
                    continue
                if req.sdh_subtitle_url and req.sdh_speaker_overrides:
                    # Người nói đã gán ở tab Phân vai thủ công (tay hoặc Gemini chắc chắn): ghi thẳng vào SDH
                    sdh_text = tag_sdh_text(sdh_text, req.sdh_speaker_overrides)
                parsed = parse_sdh_cues(sdh_text)
                quality = score_sdh_quality(parsed)
                if parsed and (best_quality is None or quality.score > best_quality.score):
                    best_candidate_cues = parsed
                    best_candidate_text = sdh_text
                    best_candidate_obj = cand
                    best_quality = quality
                if quality.is_excellent:
                    break
            except Exception as exc:  # noqa: BLE001
                log(f"⚠️ Lỗi kiểm tra SDH `{cand.label or cand.id}`: {exc}")

        # Fallback mở rộng: Nếu danh sách theo hash không có tên nhân vật, quét mở rộng kho SubMaker theo IMDb ID thuần túy
        if (best_quality is None or best_quality.tagged_cues == 0) and cfg.submaker_url.strip() and req.stremio_id:
            try:
                imdb_candidates = await self._sub_fetcher(
                    cfg.submaker_url,
                    req.stremio_type,
                    req.stremio_id,
                )
                probed_ids = {c.id for c in sdh_sorted[:MAX_SDH_PROBES]}
                imdb_eng = [
                    c for c in imdb_candidates
                    if c.lang.lower() in {"eng", "en", "english"} and c.id not in probed_ids
                ]
                imdb_sdh_sorted = sorted(imdb_eng, key=_sdh_rank_key)
                for cand in imdb_sdh_sorted[:MAX_SDH_PROBES]:
                    try:
                        sdh_text = await self._sub_text_downloader(cand.url)
                        if not is_valid_sub(sdh_text, min_cues=1):
                            continue
                        parsed = parse_sdh_cues(sdh_text)
                        quality = score_sdh_quality(parsed)
                        if parsed and (best_quality is None or quality.score > best_quality.score):
                            best_candidate_cues = parsed
                            best_candidate_text = sdh_text
                            best_candidate_obj = cand
                            best_quality = quality
                        if quality.is_excellent:
                            break
                    except Exception as exc:  # noqa: BLE001
                        log(f"⚠️ Lỗi kiểm tra SDH mở rộng `{cand.label or cand.id}`: {exc}")
            except Exception as exc:  # noqa: BLE001
                log(f"⚠️ Mở rộng tìm SDH thất bại: {exc}")

        return best_candidate_cues, best_candidate_text, best_candidate_obj, best_quality

    async def execute_job(
        self,
        job: JobState,
        req: JobCreateRequest,
        resume_from_job_id: str = "",
    ) -> None:
        cfg = self.store.config
        work_dir = Path(cfg.tmp_dir) / f"job_{job.id}"
        work_dir.mkdir(parents=True, exist_ok=True)
        loop = asyncio.get_running_loop()

        try:
            if resume_from_job_id:
                old_dir = checkpoint_dir_for_job(Path(cfg.tmp_dir), resume_from_job_id)
                moved = await asyncio.to_thread(migrate_checkpoint, old_dir, work_dir)
                if moved:
                    self._log(
                        job,
                        f"♻️ [Resume] Đã kế thừa {len(moved)} tệp checkpoint từ job `{resume_from_job_id}` (không nhân đôi dung lượng).",
                        progress=10,
                    )

            # Chuẩn hóa ngôn ngữ đích & tự định tuyến sang Qwen3-TTS (v10_qwen3) khi không phải Tiếng Việt
            target_lang = normalize_lang_code(getattr(req, "target_lang", "vi"))
            lang_spec = get_language(target_lang)
            if target_lang != "vi":
                updates: dict[str, Any] = {"target_lang": target_lang}
                if req.worker_version != "v10_qwen3":
                    updates["worker_version"] = "v10_qwen3"
                if not is_qwen3_voice(req.narrator_male):
                    updates["narrator_male"] = resolve_qwen3_voice("", "male", target_lang)
                if not is_qwen3_voice(req.narrator_female):
                    updates["narrator_female"] = resolve_qwen3_voice("", "female", target_lang)
                if not is_qwen3_voice(req.narrator_single):
                    updates["narrator_single"] = resolve_qwen3_voice("", "female", target_lang)
                req = req.model_copy(update=updates)
                self._log(
                    job,
                    f"🌐 [Multi-Lang] Ngôn ngữ đích: {lang_spec.label} ({lang_spec.iso3}) -> dùng Qwen3-TTS (v10_qwen3).",
                )

            mode = decide_pipeline(
                req.video_size_bytes,
                cfg.colab_full_limit_gb,
                req.force_pipeline,
            )
            job.pipeline = mode

            local_src = work_dir / "source_video.bin"
            local_video_ready = False
            if Path(req.video_url).is_file():
                local_src = Path(req.video_url)
                local_video_ready = True
            elif (
                local_src.is_file()
                and local_src.stat().st_size > 0
                and (req.video_size_bytes <= 0 or local_src.stat().st_size >= req.video_size_bytes)
            ):
                    local_video_ready = True
                    self._log(
                        job,
                        f"♻️ [Resume] Dùng lại video gốc đã tải sẵn ({local_src.stat().st_size / (1024**3):.2f} GB), bỏ qua bước tải phim.",
                    )

            sync_ref_source = str(local_src) if local_video_ready else req.video_url

            # Tải phim 1 LẦN DUY NHẤT, chỉ khi cần đọc nguyên file (trích sub nhúng, ffsubsync --reference-stream).
            # Bản tải này dùng lại cho bước mux cuối thay vì tải lần nữa.
            download_task: asyncio.Future | None = None
            early_download_failed = False

            def start_download() -> asyncio.Future:
                nonlocal download_task
                if download_task is None:
                    download_task = loop.run_in_executor(
                        self._executor,
                        lambda: self._video_downloader(
                            req.video_url,
                            local_src,
                            req.video_size_bytes,
                            log_cb=lambda msg: self._log(job, f"[Tải phim] {msg}"),
                        ),
                    )
                return download_task

            async def ensure_local_source(reason: str) -> bool:
                """Đảm bảo phim đã ở máy (chỉ luồng audio_only). Lỗi thì giữ đọc qua URL như cũ."""
                nonlocal local_video_ready, sync_ref_source, download_task, early_download_failed
                if local_video_ready:
                    return True
                if mode != "audio_only" or early_download_failed:
                    return False
                self._log(job, f"⏬ Tải phim về máy trước để {reason} (dùng lại khi đóng gói, không tải 2 lần)...")
                try:
                    await start_download()
                except InvalidSourceVideoError:
                    local_src.unlink(missing_ok=True)
                    raise
                except Exception as exc:  # noqa: BLE001
                    download_task = None  # bước mux sẽ thử tải lại đúng 1 lần
                    early_download_failed = True  # không thử lại ở các bước phụ đề tiếp theo
                    self._log(job, f"⚠️ Tải phim trước thất bại ({exc}), tạm đọc trực tiếp qua mạng.")
                    return False
                if local_src.is_file() and req.video_size_bytes > 0:
                    try:
                        validate_remote_video_response(
                            req.video_url,
                            actual_bytes=local_src.stat().st_size,
                            expected_bytes=req.video_size_bytes,
                        )
                    except InvalidSourceVideoError:
                        local_src.unlink(missing_ok=True)
                        raise
                local_video_ready = True
                sync_ref_source = str(local_src)
                return True
            # Timeline SDH có khớp phim không (sub nhúng, hoặc căn ngược theo sub Việt thành công).
            # Sai thời gian thì không gộp phân vai theo thẻ SDH (thẻ có thể lệch sang câu bên cạnh).
            sdh_timing_ok = True
            aligned_srt_path = work_dir / "aligned.srt"
            needs_translate = req.needs_translate

            loaded_cp = load_script_checkpoint(work_dir)
            if loaded_cp is not None:
                cp_cues, cp_meta = loaded_cp
                same_worker = (cp_meta.get("worker_version") or req.worker_version) == req.worker_version
                same_narration = (cp_meta.get("narration_mode") or req.narration_mode) == req.narration_mode
                same_lang = normalize_lang_code(cp_meta.get("target_lang") or "vi") == target_lang
                if same_worker and same_narration and same_lang:
                    self._log(
                        job,
                        f"♻️ [Resume] Dùng lại kịch bản đã căn khớp & phân vai ({len(cp_cues)} câu), bỏ qua bước phụ đề + AGY!",
                        progress=25,
                    )
                    await self._execute_tts_and_mux(
                        job=job,
                        req=req,
                        cfg=cfg,
                        work_dir=work_dir,
                        mode=mode,
                        cues=cp_cues,
                        engine_label=str(cp_meta.get("engine_label") or "VieNeu-TTS 48kHz"),
                        narration_name=str(cp_meta.get("narration_name") or ""),
                        local_src=local_src,
                        local_video_ready=local_video_ready,
                        sync_ref_source=sync_ref_source,
                        aligned_srt_path=aligned_srt_path,
                        start_download=start_download,
                        loop=loop,
                    )
                    return

            self._log(job, "Đang chuẩn bị phụ đề...", status="preparing_sub", progress=12)
            if (
                not local_video_ready
                and self._video_downloader is stream_download_with_resume
                and str(req.video_url).startswith(("http://", "https://"))
            ):
                await loop.run_in_executor(
                    self._executor,
                    lambda: probe_and_validate_remote_video(req.video_url, req.video_size_bytes),
                )
            sub_tracks = await loop.run_in_executor(
                self._executor,
                self._sub_prober,
                sync_ref_source,
            )
            # Ưu tiên track chữ (mốc chuẩn), PGS chỉ khi không có track chữ (PGS hay thiếu duration)
            ref_embedded = min(
                (t for t in sub_tracks if t.is_text or t.is_pgs),
                key=lambda t: (not t.is_text, t.language not in {"eng", "en", "jpn", "und"}),
                default=None,
            )

            sdh_cues: list[SubtitleCue] = []
            eng_cues: list[SubtitleCue] = []
            raw_srt_path = work_dir / "raw.srt"
            vie_loaded = False
            vie_is_embedded = False
            remaining_vie_candidates: list[Any] = []
            vie_embedded_t: Any = None
            ref_srt_file: Path | None = None
            ref_sdh_is_embedded = False
            eng_from_ext_sdh = False  # eng_cues đang là bản sao SDH tải ngoài

            _is_valid_sub = is_valid_sub

            if req.subtitle_mode == "auto":
                # Ưu tiên số 0: Sử dụng text phụ đề do người dùng chỉ định sẵn (nếu có)
                if req.subtitle_srt_text.strip():
                    raw_srt_path.write_text(req.subtitle_srt_text, encoding="utf-8")
                    needs_translate = False
                    vie_loaded = True
                    vie_is_embedded = False
                    self._log(job, "[Zero-Click] Sử dụng phụ đề Tiếng Việt được cung cấp sẵn.")

                # Lấy danh sách phụ đề SubMaker trước (rất nhẹ, chỉ mất 0.2s)
                raw_candidates = list(req.subtitle_candidates)
                if not raw_candidates and cfg.submaker_url.strip():
                    try:
                        fetcher_sig = inspect.signature(self._sub_fetcher)
                        fetcher_kwargs: dict[str, Any] = {
                            "video_hash": req.video_hash,
                            "video_size": req.video_size_bytes,
                            "filename": req.video_filename,
                        }
                        if "target_lang" in fetcher_sig.parameters or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in fetcher_sig.parameters.values()
                        ):
                            fetcher_kwargs["target_lang"] = target_lang
                        raw_candidates = await self._sub_fetcher(
                            cfg.submaker_url,
                            req.stremio_type,
                            req.stremio_id,
                            **fetcher_kwargs,
                        )
                    except Exception as exc:  # noqa: BLE001
                        self._log(job, f"⚠️ Không lấy được danh sách phụ đề từ SubMaker: {exc}")

                ranked = (
                    rank_subtitles_for_release(raw_candidates, req.video_filename, target_lang=target_lang)
                    if raw_candidates
                    else []
                )

                # TẢI NHANH TỪ SUBMAKER: Nếu nguồn là video từ xa (HTTP), ưu tiên tải ngay từ SubMaker (chỉ 0.5s)
                # để tuyệt đối tránh việc ffmpeg phải stream quét toàn bộ video 16GB qua mạng!
                if not vie_loaded:
                    vie_candidates = [c for c in ranked if matches_lang(c.lang, target_lang)]
                    for cand_idx, cand in enumerate(vie_candidates):
                        try:
                            txt = await self._sub_text_downloader(cand.url)
                            if _is_valid_sub(txt, min_cues=1):
                                raw_srt_path.write_text(txt, encoding="utf-8")
                                needs_translate = False
                                vie_loaded = True
                                vie_is_embedded = False
                                remaining_vie_candidates = vie_candidates[cand_idx + 1 :]
                                self._log(job, f"✨ [Zero-Click SubMaker] Đã tải phụ đề {lang_spec.label}: `{cand.label or cand.id}`")
                                break
                            sub_lang_tag = "Việt" if target_lang == "vi" else lang_spec.code.upper()
                            self._log(job, f"⚠️ Bỏ qua sub {sub_lang_tag} rác/hỏng từ SubMaker: `{cand.label or cand.id}`")
                        except Exception as exc:  # noqa: BLE001
                            sub_lang_tag = "Việt" if target_lang == "vi" else lang_spec.code.upper()
                            self._log(job, f"⚠️ Lỗi tải sub {sub_lang_tag} `{cand.label}`: {exc}")

                if not sdh_cues and raw_candidates:
                    best_candidate_cues, best_candidate_text, best_candidate_obj, best_quality = await self.pick_best_sdh(
                        req, raw_candidates, lambda m: self._log(job, m)
                    )

                    if best_candidate_cues and best_candidate_text:
                        sdh_cues = best_candidate_cues
                        ref_sdh_path = work_dir / "ref_sdh.srt"
                        ref_sdh_path.write_text(best_candidate_text, encoding="utf-8")
                        cand_name = best_candidate_obj.label or best_candidate_obj.id if best_candidate_obj else "unknown"
                        if best_quality is not None and best_quality.tagged_cues > 0:
                            self._log(
                                job,
                                f"🎯 [Zero-Click SubMaker] Đã tải phụ đề Khiếm thính SDH ({len(sdh_cues)} mốc, "
                                f"{best_quality.named_cues} mốc có tên nhân vật, {best_quality.distinct_names} tên): `{cand_name}`",
                            )
                        else:
                            self._log(job, f"🎯 [Zero-Click SubMaker] Đã tải phụ đề Khiếm thính SDH ({len(sdh_cues)} mốc): `{cand_name}`")

                        # Tự động đồng bộ luôn sang eng_cues đối chiếu để không cần tải thêm 1 file tiếng Anh trùng lặp
                        if not eng_cues:
                            eng_from_ext_sdh = True
                            eng_cues = [SubtitleCue(index=c.index, start_ms=c.start_ms, end_ms=c.end_ms, text=c.text) for c in sdh_cues]
                            ref_eng_path = work_dir / "ref_eng.srt"
                            ref_eng_path.write_text(best_candidate_text, encoding="utf-8")
                            self._log(job, f"✨ [Zero-Click SubMaker] Tự động đồng bộ phụ đề Tiếng Anh đối chiếu từ bản SDH ({len(eng_cues)} câu).")
                            if not vie_loaded:
                                raw_srt_path.write_text(best_candidate_text, encoding="utf-8")
                                needs_translate = target_lang != "en"
                                vie_loaded = True
                                vie_is_embedded = False

                if not eng_cues and raw_candidates:
                    eng_candidates = [c for c in raw_candidates if c.lang.lower() in {"eng", "en", "english"}]
                    for cand in eng_candidates:
                        try:
                            eng_text = await self._sub_text_downloader(cand.url)
                            if _is_valid_sub(eng_text, min_cues=1):
                                eng_cues = parse_subtitles(eng_text)
                                ref_eng_path = work_dir / "ref_eng.srt"
                                ref_eng_path.write_text(eng_text, encoding="utf-8")
                                self._log(job, f"✨ [Zero-Click SubMaker] Đã tải phụ đề Tiếng Anh đối chiếu ({len(eng_cues)} câu): `{cand.label or cand.id}`")
                                if not vie_loaded:
                                    raw_srt_path.write_text(eng_text, encoding="utf-8")
                                    needs_translate = target_lang != "en"
                                    vie_loaded = True
                                    vie_is_embedded = False
                                break
                            self._log(job, f"⚠️ Bỏ qua sub Anh rác/hỏng từ SubMaker: `{cand.label or cand.id}`")
                        except Exception as exc:  # noqa: BLE001
                            self._log(job, f"⚠️ Lỗi tải sub Tiếng Anh từ SubMaker: {exc}")

                vie_embedded_t = next((t for t in sub_tracks if t.is_text and matches_lang(t.language, target_lang)), None)
                sdh_embedded_t = next(
                    (t for t in sub_tracks if t.is_text and t.is_sdh and t.language in {"eng", "en", "english"}), None
                )
                eng_embedded_t = next(
                    (t for t in sub_tracks if t.is_text and not t.is_sdh and t.language in {"eng", "en", "english"}),
                    next((t for t in sub_tracks if t.is_text and t.language in {"eng", "en", "english"}), None),
                )
                will_extract = (
                    (not vie_loaded and vie_embedded_t is not None)
                    or (not sdh_cues and sdh_embedded_t is not None)
                    or (not eng_cues and eng_embedded_t is not None)
                )
                # SDH tải ngoài có thể lệch bản phát hành: SDH nhúng thì chắc chắn khớp. Chỉ so khi phim đã/sắp
                # phải tải về (ffsubsync cũng sẽ đọc nguyên file vì có track sub nhúng làm mốc).
                compare_embedded_sdh = bool(sdh_cues) and sdh_embedded_t is not None and not ref_sdh_is_embedded
                if will_extract or compare_embedded_sdh:
                    await ensure_local_source("trích phụ đề nhúng")

                if compare_embedded_sdh and local_video_ready:
                    try:
                        # Ghi ra file thử; chỉ đổi tên thành embedded_sdh.srt (mốc sub_to_sub) khi hợp lệ
                        probe_path = work_dir / "embedded_sdh_probe.srt"
                        emb_path = work_dir / "embedded_sdh.srt"
                        await loop.run_in_executor(
                            self._executor, self._sub_extractor, sync_ref_source, sdh_embedded_t.sub_index, probe_path
                        )
                        emb_text = probe_path.read_text(encoding="utf-8")
                        if not _is_valid_sub(emb_text, min_cues=1):
                            probe_path.unlink(missing_ok=True)
                        else:
                            probe_path.replace(emb_path)
                            emb_cues = parse_sdh_cues(emb_text)
                            emb_q = score_sdh_quality(emb_cues)
                            ext_score = best_quality.score if best_quality is not None else 0.0
                            if emb_cues and emb_q.score >= 0.8 * ext_score:
                                sdh_cues = emb_cues
                                ref_srt_file = emb_path
                                ref_sdh_is_embedded = True
                                if eng_from_ext_sdh:
                                    eng_cues = [
                                        SubtitleCue(index=c.index, start_ms=c.start_ms, end_ms=c.end_ms, text=c.text)
                                        for c in emb_cues
                                    ]
                                    (work_dir / "ref_eng.srt").write_text(emb_text, encoding="utf-8")
                                self._log(
                                    job,
                                    f"🎯 [Video Container] Dùng SDH nhúng (khớp thời gian bản phát hành, điểm {emb_q.score:.0f} "
                                    f"so với {ext_score:.0f} của bản tải ngoài): {emb_q.named_cues} mốc có tên, {emb_q.distinct_names} tên.",
                                )
                    except Exception as exc:  # noqa: BLE001
                        self._log(job, f"⚠️ So sánh SDH nhúng thất bại ({exc}), giữ SDH tải ngoài.")

                # CHỈ KHI NÀO thiếu sub từ SubMaker: mới cần quét trích xuất từ Video Container
                if not vie_loaded or not sdh_cues or not eng_cues:
                    # a. Phụ đề Tiếng Việt nhúng
                    if not vie_loaded:
                        vie_embedded = vie_embedded_t
                        if vie_embedded is not None:
                            self._log(job, f"✨ [Video Container] Phát hiện phụ đề Tiếng Việt nhúng sẵn (0:s:{vie_embedded.sub_index})...")
                            try:
                                await loop.run_in_executor(
                                    self._executor,
                                    self._sub_extractor,
                                    sync_ref_source,
                                    vie_embedded.sub_index,
                                    raw_srt_path,
                                )
                                txt = raw_srt_path.read_text(encoding="utf-8")
                                if _is_valid_sub(txt, min_cues=1):
                                    vie_loaded = True
                                    vie_is_embedded = True
                                    needs_translate = False
                                    self._log(job, f"✨ [Video Container] Đã trích xuất phụ đề Tiếng Việt nhúng sẵn ({len(parse_subtitles(txt))} câu).")
                            except Exception as exc:  # noqa: BLE001
                                self._log(job, f"⚠️ Trích xuất sub Việt nhúng thất bại ({exc}), sẽ tìm phương án thay thế.")

                    # b. Phụ đề Khiếm thính SDH nhúng
                    if not sdh_cues:
                        sdh_embedded = sdh_embedded_t
                        if sdh_embedded is not None:
                            try:
                                sdh_tmp = work_dir / "embedded_sdh.srt"
                                await loop.run_in_executor(
                                    self._executor,
                                    self._sub_extractor,
                                    sync_ref_source,
                                    sdh_embedded.sub_index,
                                    sdh_tmp,
                                )
                                txt = sdh_tmp.read_text(encoding="utf-8")
                                if _is_valid_sub(txt, min_cues=1):
                                    sdh_cues = parse_sdh_cues(txt)
                                    ref_srt_file = sdh_tmp
                                    ref_sdh_is_embedded = True
                                    self._log(job, f"🎯 [Video Container] Đã trích xuất phụ đề Khiếm thính SDH nhúng sẵn (0:s:{sdh_embedded.sub_index}, {len(sdh_cues)} mốc)")
                            except Exception as exc:  # noqa: BLE001
                                self._log(job, f"⚠️ Trích xuất SDH nhúng thất bại: {exc}")

                    # c. Phụ đề Tiếng Anh đối chiếu nhúng
                    if not eng_cues:
                        eng_embedded = eng_embedded_t
                        if eng_embedded is not None:
                            try:
                                eng_tmp = work_dir / "embedded_eng.srt"
                                await loop.run_in_executor(
                                    self._executor,
                                    self._sub_extractor,
                                    sync_ref_source,
                                    eng_embedded.sub_index,
                                    eng_tmp,
                                )
                                txt = eng_tmp.read_text(encoding="utf-8")
                                if _is_valid_sub(txt, min_cues=1):
                                    eng_cues = parse_subtitles(txt)
                                    ref_embedded = eng_embedded
                                    ref_srt_file = eng_tmp
                                    self._log(job, f"✨ [Video Container] Đã trích xuất phụ đề Tiếng Anh đối chiếu nhúng sẵn (0:s:{eng_embedded.sub_index}, {len(eng_cues)} câu)")
                            except Exception as exc:  # noqa: BLE001
                                self._log(job, f"⚠️ Trích xuất sub Tiếng Anh nhúng thất bại: {exc}")

                # Fallback tự động: nếu thiếu Sub Việt nhưng phim có sẵn Sub tiếng Anh/SDH, tự động dịch bằng Gemini
                if not vie_loaded:
                    fallback_sub = work_dir / "embedded_eng.srt"
                    if not fallback_sub.is_file() or fallback_sub.stat().st_size == 0:
                        fallback_sub = work_dir / "ref_eng.srt"
                    if not fallback_sub.is_file() or fallback_sub.stat().st_size == 0:
                        fallback_sub = work_dir / "embedded_sdh.srt"
                    if not fallback_sub.is_file() or fallback_sub.stat().st_size == 0:
                        fallback_sub = work_dir / "ref_sdh.srt"
                    if fallback_sub.is_file() and fallback_sub.stat().st_size > 0:
                        raw_srt_path.write_text(fallback_sub.read_text(encoding="utf-8"), encoding="utf-8")
                        needs_translate = target_lang != "en"
                        vie_loaded = True
                        vie_is_embedded = True
                        if needs_translate:
                            self._log(
                                job,
                                f"🌐 [Auto-Translate] Tự động lấy phụ đề tiếng Anh (`{fallback_sub.name}`) để dịch sang {lang_spec.label}...",
                            )
                        else:
                            self._log(job, f"✨ [English Direct] Dùng trực tiếp phụ đề tiếng Anh (`{fallback_sub.name}`).")

                if not vie_loaded:
                    raise ValueError("Không tìm thấy phụ đề Tiếng Việt hoặc Tiếng Anh nào từ video container và SubMaker.")
            else:
                if req.embedded_sub_index is not None:
                    await ensure_local_source("trích phụ đề nhúng")
                    self._log(job, f"Đang trích phụ đề nhúng 0:s:{req.embedded_sub_index}...")
                    await loop.run_in_executor(
                        self._executor,
                        self._sub_extractor,
                        sync_ref_source,
                        req.embedded_sub_index,
                        raw_srt_path,
                    )
                    vie_is_embedded = True
                else:
                    if req.subtitle_srt_text.strip():
                        raw_srt = req.subtitle_srt_text
                    elif req.subtitle_url.strip():
                        self._log(job, "Đang tải phụ đề từ SubMaker (có thể mất vài chục giây nếu đang dịch AI)...")
                        raw_srt = await self._sub_text_downloader(req.subtitle_url)
                    else:
                        raise ValueError("Chưa chọn phụ đề hoặc upload file .srt.")
                    raw_srt_path.write_text(raw_srt, encoding="utf-8")
                    vie_is_embedded = False

            # Lọc credit dịch giả / quảng cáo / lời bài hát TRƯỚC khi căn khớp và casting, để TTS không đọc chúng
            if raw_srt_path.is_file():
                cleaned_srt, junk = filter_junk_subtitles(raw_srt_path.read_text(encoding="utf-8"))
                if junk:
                    raw_srt_path.write_text(cleaned_srt, encoding="utf-8")
                    self._log(
                        job,
                        f"🧹 Đã lọc {len(junk)} dòng rác khỏi phụ đề (credit/quảng cáo/lời hát): " + "; ".join(junk[:3]),
                    )

            # 3. ƯU TIÊN SỐ 3: LUÔN LUÔN BẮT BUỘC CHẠY SUBSYNC (ffsubsync) CHO SUB BÊN NGOÀI
            must_sync = (not vie_is_embedded) or req.run_ffsubsync
            whisper_anchored_sdh: Path | None = None
            has_embedded_ref = ref_sdh_is_embedded or (
                ref_srt_file is not None and ref_srt_file.name in {"embedded_sdh.srt", "embedded_eng.srt"}
            )
            if must_sync:
                self._log(job, "🎯 Đang kiểm tra và căn khớp phụ đề với phim (ffsubsync)...", progress=16)
                if has_embedded_ref and ref_srt_file is not None:
                    self._log(
                        job,
                        f"🎯 [Embedded Anchor] Giữ nguyên phụ đề nhúng trong container (`{ref_srt_file.name}`) làm mốc chuẩn thời gian.",
                    )
                else:
                    # Chỉ chạy Whisper Anchor Sync khi KHÔNG có phụ đề nhúng từ container (mốc là bản tải ngoài)
                    en_anchor_src = (
                        work_dir / "ref_sdh.srt"
                        if (work_dir / "ref_sdh.srt").is_file()
                        else (work_dir / "ref_eng.srt" if (work_dir / "ref_eng.srt").is_file() else None)
                    )
                    if en_anchor_src is not None:
                        if str(sync_ref_source).startswith(("http://", "https://")):
                            await ensure_local_source("khóa neo phụ đề bằng giọng nói thật (Whisper)")
                        if not str(sync_ref_source).startswith(("http://", "https://")):
                            w_res = await loop.run_in_executor(
                                self._executor,
                                lambda: anchor_sync_with_whisper(
                                    sync_ref_source,
                                    en_anchor_src,
                                    work_dir / "whisper_anchored_en.srt",
                                    work_dir,
                                ),
                            )
                            if w_res is not None:
                                ref_srt_file = w_res.output_srt_path
                                if en_anchor_src.name == "ref_sdh.srt":
                                    whisper_anchored_sdh = w_res.output_srt_path
                                self._log(
                                    job,
                                    f"🎯 [Whisper Anchor Sync] Đã khóa neo giọng nói thật "
                                    f"({w_res.head_anchors} đầu, {w_res.tail_anchors} cuối): "
                                    f"offset={w_res.head_offset_sec:+.2f}s | scale={w_res.scale:.5f}",
                                )
                                if w_res.tail_anchors == 0:
                                    self._log(
                                        job,
                                        "⚠️ [Whisper Anchor Sync] Chưa khóa được neo cuối phim -> giữ nguyên tốc độ scale=1.00000.",
                                    )

                allow_embedded_sync = bool(getattr(self.config, "allow_embedded_sub_sync", False))
                # Chỉ dùng sub_to_sub khi đã có file phụ đề nhúng sẵn từ Video Container (nếu bật backup allow_embedded_sub_sync)
                if not ref_srt_file and allow_embedded_sync:
                    for candidate_ref in ["embedded_eng.srt", "embedded_sdh.srt"]:
                        p = work_dir / candidate_ref
                        if p.is_file() and p.stat().st_size > 0:
                            ref_srt_file = p
                            break

                active_embedded_track = ref_embedded if allow_embedded_sync else None
                if not ref_srt_file and active_embedded_track is not None:
                    # --reference-stream / --pgs-ref-stream đọc nguyên file: đọc từ bản tải local
                    await ensure_local_source("căn khớp phụ đề theo track nhúng")
                align_kwargs: dict[str, Any] = {"embedded_sub_track": active_embedded_track}
                sig = inspect.signature(self._sub_aligner)
                if "ref_srt_path" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                    align_kwargs["ref_srt_path"] = ref_srt_file

                report = await loop.run_in_executor(
                    self._executor,
                    lambda: self._sub_aligner(
                        sync_ref_source,
                        raw_srt_path,
                        aligned_srt_path,
                        work_dir,
                        **align_kwargs,
                    ),
                )
                self._log(job, self._format_sync_log("Sub Tiếng Việt", report))
                if not report.success:
                    # Sub Việt chưa khớp phim -> thẻ SDH (theo phim) có thể lệch sang câu bên cạnh
                    sdh_timing_ok = False
                # Kiểm tra độc lập độ khớp sau sync bằng phụ đề nhúng (chỉ ghi log, không đổi kết quả)
                if ref_srt_file is not None and ref_srt_file.is_file() and aligned_srt_path.is_file():
                    try:
                        q = measure_sync_quality(
                            parse_subtitles(aligned_srt_path.read_text(encoding="utf-8")),
                            parse_subtitles(ref_srt_file.read_text(encoding="utf-8")),
                        )
                        if q is not None:
                            icon = "🔎" if q.ok else "⚠️"
                            self._log(
                                job,
                                f"{icon} [Kiểm tra khớp] {q.matched_ratio:.0%} câu Việt có câu mốc trong ±1s "
                                f"(đầu phim {q.head_ratio:.0%}, cuối phim {q.tail_ratio:.0%}), lệch trung vị {q.median_abs_ms} ms"
                                + ("" if q.ok else " - phụ đề Việt có dấu hiệu lệch hoặc sai tập."),
                            )
                            if not q.ok and not needs_translate:
                                ref_cues_parsed = parse_subtitles(ref_srt_file.read_text(encoding="utf-8"))
                                recovered_vie = False

                                # Ưu tiên 1: Thử phụ đề Tiếng Việt nhúng sẵn trong container MKV (nếu có)
                                if vie_embedded_t is not None and local_video_ready:
                                    try:
                                        emb_vi_path = work_dir / "fallback_embedded_vie.srt"
                                        await loop.run_in_executor(
                                            self._executor,
                                            self._sub_extractor,
                                            sync_ref_source,
                                            vie_embedded_t.sub_index,
                                            emb_vi_path,
                                        )
                                        emb_vi_txt = emb_vi_path.read_text(encoding="utf-8")
                                        if _is_valid_sub(emb_vi_txt, min_cues=1):
                                            emb_vi_clean, _ = filter_junk_subtitles(emb_vi_txt)
                                            q_emb = measure_sync_quality(parse_subtitles(emb_vi_clean), ref_cues_parsed)
                                            if q_emb is not None and q_emb.ok:
                                                aligned_srt_path.write_text(emb_vi_clean, encoding="utf-8")
                                                recovered_vie = True
                                                self._log(
                                                    job,
                                                    f"🎯 [Auto-Fallback] Đã chuyển sang phụ đề Tiếng Việt nhúng trong phim "
                                                    f"(khớp {q_emb.matched_ratio:.0%}, lệch trung vị {q_emb.median_abs_ms} ms).",
                                                )
                                    except Exception as exc:  # noqa: BLE001
                                        self._log(job, f"⚠️ Không trích được sub Việt nhúng dự phòng: {exc}")

                                # Ưu tiên 2: Thử căn trực tiếp bản sub hiện tại + tối đa 4 ứng viên sub Tiếng Việt khác theo ref chuẩn (cho phép bẻ FPS)
                                if not recovered_vie and report.method != "sub_to_sub" and raw_srt_path.is_file():
                                    try:
                                        direct_out = work_dir / "direct_vie_sub_to_sub.srt"
                                        direct_kw: dict[str, Any] = {}
                                        if "ref_srt_path" in sig.parameters or any(
                                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                                        ):
                                            direct_kw["ref_srt_path"] = ref_srt_file
                                        direct_rep = await loop.run_in_executor(
                                            self._executor,
                                            lambda: self._sub_aligner(
                                                ref_srt_file,
                                                raw_srt_path,
                                                direct_out,
                                                work_dir,
                                                **direct_kw,
                                            ),
                                        )
                                        if direct_rep.success and direct_out.is_file():
                                            q_dir = measure_sync_quality(
                                                parse_subtitles(direct_out.read_text(encoding="utf-8")),
                                                ref_cues_parsed,
                                            )
                                            if q_dir is not None and q_dir.ok:
                                                aligned_srt_path.write_text(
                                                    direct_out.read_text(encoding="utf-8"), encoding="utf-8"
                                                )
                                                recovered_vie = True
                                                self._log(
                                                    job,
                                                    f"🎯 [Auto-Fallback] Đã đồng bộ lại bản sub Việt gốc theo mốc chuẩn "
                                                    f"({q_dir.matched_ratio:.0%}, lệch trung vị {q_dir.median_abs_ms} ms).",
                                                )
                                    except Exception as exc:  # noqa: BLE001
                                        self._log(job, f"⚠️ Không đồng bộ lại được sub Việt gốc theo mốc chuẩn: {exc}")

                                # Ưu tiên 2b: Thử tối đa 4 ứng viên sub Tiếng Việt khác từ SubMaker
                                if not recovered_vie and remaining_vie_candidates:
                                    self._log(
                                        job,
                                        f"🔍 [Auto-Fallback] Đang thử tối đa {min(4, len(remaining_vie_candidates))} "
                                        f"bản phụ đề Tiếng Việt khác...",
                                    )
                                    for alt_idx, alt_cand in enumerate(remaining_vie_candidates[:4]):
                                        alt_name = alt_cand.label or alt_cand.id
                                        try:
                                            alt_txt = await self._sub_text_downloader(alt_cand.url)
                                            if not _is_valid_sub(alt_txt, min_cues=1):
                                                continue
                                            alt_clean, _ = filter_junk_subtitles(alt_txt)
                                            alt_in = work_dir / f"alt_vie_{alt_idx}_in.srt"
                                            alt_out = work_dir / f"alt_vie_{alt_idx}_out.srt"
                                            alt_in.write_text(alt_clean, encoding="utf-8")
                                            alt_kwargs: dict[str, Any] = {}
                                            if "ref_srt_path" in sig.parameters or any(
                                                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                                            ):
                                                alt_kwargs["ref_srt_path"] = ref_srt_file
                                            alt_rep = await loop.run_in_executor(
                                                self._executor,
                                                lambda _in=alt_in, _out=alt_out, _kw=alt_kwargs: self._sub_aligner(
                                                    ref_srt_file,
                                                    _in,
                                                    _out,
                                                    work_dir,
                                                    **_kw,
                                                ),
                                            )
                                            if alt_rep.success and alt_out.is_file():
                                                q_alt = measure_sync_quality(
                                                    parse_subtitles(alt_out.read_text(encoding="utf-8")),
                                                    ref_cues_parsed,
                                                )
                                                if q_alt is not None and q_alt.ok:
                                                    aligned_srt_path.write_text(
                                                        alt_out.read_text(encoding="utf-8"), encoding="utf-8"
                                                    )
                                                    recovered_vie = True
                                                    self._log(
                                                        job,
                                                        f"✅ [Auto-Fallback] Đã tìm thấy phụ đề Tiếng Việt khớp phim: "
                                                        f"`{alt_name}` ({q_alt.matched_ratio:.0%}, lệch trung vị {q_alt.median_abs_ms} ms).",
                                                    )
                                                    break
                                        except Exception as exc:  # noqa: BLE001
                                            self._log(job, f"⚠️ Bỏ qua ứng viên sub Việt `{alt_name}`: {exc}")

                                # Ưu tiên 3: Không có bản sub Việt nào khớp -> tự dịch từ bản Anh chuẩn Whisper
                                if not recovered_vie:
                                    self._log(
                                        job,
                                        "🌐 [Auto-Fallback] Không có phụ đề Tiếng Việt nào khớp phim. "
                                        "Loại bỏ sub Việt lệch và tự động dịch từ phụ đề Tiếng Anh đã khóa chuẩn Whisper!",
                                    )
                                    aligned_srt_path.write_text(
                                        ref_srt_file.read_text(encoding="utf-8"), encoding="utf-8"
                                    )
                                    needs_translate = True
                    except Exception as exc:  # noqa: BLE001
                        self._log(job, f"⚠️ Không kiểm tra được độ khớp sau sync: {exc}")
            else:
                aligned_srt_path.write_text(raw_srt_path.read_text(encoding="utf-8"), encoding="utf-8")

            # Căn khớp ngược timeline SDH ngoài theo phụ đề Tiếng Việt đã chuẩn hóa (hoặc dùng thẳng kết quả Whisper nếu đã khóa chuẩn)
            if sdh_cues and whisper_anchored_sdh is not None and whisper_anchored_sdh.is_file():
                aligned_sdh_path = work_dir / "aligned_sdh.srt"
                aligned_sdh_path.write_text(whisper_anchored_sdh.read_text(encoding="utf-8"), encoding="utf-8")
                sdh_cues = parse_sdh_cues(aligned_sdh_path.read_text(encoding="utf-8"))
                sdh_timing_ok = True
                self._log(job, "🎯 [SDH Matcher] Dùng trực tiếp timeline SDH đã khóa chuẩn bởi Whisper.")
            elif sdh_cues and (work_dir / "ref_sdh.srt").is_file() and not ref_sdh_is_embedded and aligned_srt_path.is_file():
                aligned_sdh_path = work_dir / "aligned_sdh.srt"
                try:
                    sdh_align_kwargs = {}
                    sdh_sig = inspect.signature(self._sub_aligner)
                    if "ref_srt_path" in sdh_sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sdh_sig.parameters.values()):
                        sdh_align_kwargs["ref_srt_path"] = aligned_srt_path

                    sdh_report = await loop.run_in_executor(
                        self._executor,
                        lambda: self._sub_aligner(
                            aligned_srt_path,
                            work_dir / "ref_sdh.srt",
                            aligned_sdh_path,
                            work_dir,
                            **sdh_align_kwargs,
                        ),
                    )
                    sdh_timing_ok = bool(sdh_report.success and aligned_sdh_path.is_file())
                    if sdh_timing_ok:
                        sdh_cues = parse_sdh_cues(aligned_sdh_path.read_text(encoding="utf-8"))
                        off_s = f"{sdh_report.offset_seconds:+.2f}s" if sdh_report.offset_seconds is not None else "0.00s"
                        self._log(job, f"🎯 [SDH Matcher] Đã căn khớp timeline SDH theo phụ đề phim ({off_s}).")
                except Exception as exc:  # noqa: BLE001
                    sdh_timing_ok = False
                    self._log(job, f"⚠️ Căn khớp SDH phụ trợ thất bại ({exc}), giữ mốc gốc.")

            def _load_and_prep_cues() -> list[SubtitleCue]:
                parsed = parse_subtitles(aligned_srt_path.read_text(encoding="utf-8"))
                if not parsed:
                    return []
                return compute_cue_slots(split_dialogue_turns(parsed))

            cues = await asyncio.to_thread(_load_and_prep_cues)
            if not cues:
                raise ValueError("File phụ đề rỗng hoặc không đọc được.")

            # Kích hoạt tải phim chạy ngầm trong nền song song với phân vai / dịch thuật
            if not local_video_ready and mode == "audio_only" and not early_download_failed:
                self._log(job, "⏬ Đang kích hoạt tải phim ngầm song song với phân vai kịch bản...")
                start_download()

            if needs_translate:
                if target_lang == "vi":
                    translated_by_agy = False
                    if getattr(cfg, "use_agy_translator", True):
                        try:
                            self._log(job, f"🌐 Đang dịch {len(cues)} câu sang tiếng Việt bằng AGY Translator...", progress=20)
                            cues = await translate_cues_with_agy_file(
                                cues,
                                work_dir,
                                movie_title=req.title,
                                model=getattr(cfg, "agy_model", "") or "",
                                log_cb=lambda m: self._log(job, m),
                            )
                            cues = compute_cue_slots(cues)
                            translated_by_agy = True
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:  # noqa: BLE001
                            self._log(job, f"⚠️ [AGY Translator] Lỗi ({exc}), chuyển sang LLM API dự phòng...")
                    if not translated_by_agy:
                        llm_label = cfg.llm_model if cfg.llm_api_base_url else cfg.gemini_model
                        self._log(
                            job,
                            f"Đang dịch {len(cues)} câu sang tiếng Việt bằng LLM ({llm_label})...",
                            progress=20,
                        )
                        cues = await translate_cues_auto(cues, cfg, target_lang="vi")
                    (work_dir / "translated_vi.srt").write_text(serialize_srt(cues), encoding="utf-8")
                else:
                    llm_label = cfg.llm_model if cfg.llm_api_base_url else cfg.gemini_model
                    self._log(
                        job,
                        f"🌐 Đang dịch {len(cues)} câu sang {lang_spec.label} ({lang_spec.english_name}) bằng LLM ({llm_label})...",
                        progress=20,
                    )
                    cues = await translate_cues_auto(cues, cfg, target_lang=target_lang)
                    cues = compute_cue_slots(cues)
                    (work_dir / f"translated_{target_lang}.srt").write_text(serialize_srt(cues), encoding="utf-8")

            # Lọc bỏ lời bài hát trùng mốc với ký hiệu hát (♪/♫/[singing]) trong SDH/EN để giữ nhạc gốc
            ref_song_cues = list(sdh_cues) + list(eng_cues)
            if ref_song_cues and cues:
                cues, dropped_songs = filter_singing_cues_from_reference(cues, ref_song_cues)
                if dropped_songs > 0:
                    cues = compute_cue_slots(cues)
                    self._log(
                        job,
                        f"🎵 [Song Filter] Đã bỏ qua {dropped_songs} câu lời bài hát theo mốc SDH/EN để giữ nguyên nhạc gốc",
                    )

            # So khớp phụ đề khiếm thính SDH nếu có
            if req.multi_voice_mode != "single" and sdh_cues and any(c.character or c.gender for c in sdh_cues):
                cues = match_sdh_to_vietnamese_cues(cues, sdh_cues, default_lead_gender="male")
                n_male = sum(1 for c in cues if c.gender == "male")
                n_female = sum(1 for c in cues if c.gender == "female")
                self._log(
                    job,
                    f"🎯 [SDH Matcher] Đã so khớp phụ đề khiếm thính: Nam ({n_male} câu) | Nữ ({n_female} câu)",
                    progress=24,
                )

            # Nhãn engine dùng chung cho cả 2 nhánh (thuyết minh / lồng tiếng đa vai) và tên track âm thanh về sau
            target_engine = (
                "qwen3"
                if req.worker_version == "v10_qwen3"
                else (
                    "voxcpm2"
                    if req.worker_version == "v11_voxcpm2"
                    else (
                        "v8_dynamic"
                        if req.worker_version == "v8_dynamic"
                        else ("omnivoice" if req.worker_version == "v9_omnivoice" else "vieneu")
                    )
                )
            )
            engine_label = (
                f"Qwen3-TTS 48kHz ({lang_spec.english_name})"
                if target_engine == "qwen3"
                else (
                    "VoxCPM2 48kHz (Diffusion Cloning & Acting)"
                    if target_engine == "voxcpm2"
                    else (
                        "VieNeu-TTS Dynamic 48kHz (12 Diễn viên, 4 Cảm xúc)"
                        if target_engine == "v8_dynamic"
                        else ("OmniVoice v9 48kHz (Diffusion NAR)" if target_engine == "omnivoice" else "VieNeu-TTS 48kHz")
                    )
                )
            )

            # Chế độ THUYẾT MINH: 1 hoặc 2 giọng nam/nữ, không phân vai từng nhân vật
            narration_mode = req.narration_mode
            is_narration = narration_mode in ("dual", "single")
            narration_name = (
                narration_label(narration_mode, req.narrator_male, req.narrator_female, req.narrator_single)
                if is_narration
                else ""
            )
            if is_narration:
                if cfg.llm_api_base_url and cfg.llm_api_key:
                    self._log(
                        job,
                        f"🎙️ [{narration_name}] Đang biên tập lời thuyết minh (rút gọn cho vừa thời lượng"
                        + (", nhận giới tính người nói" if narration_mode == "dual" else "")
                        + f") bằng {cfg.llm_model}...",
                        progress=24,
                    )
                else:
                    self._log(
                        job,
                        "⚠️ [Thuyết minh] Chưa cấu hình LLM: đọc nguyên phụ đề, giới tính người nói chỉ lấy từ SDH (nếu có).",
                        progress=24,
                    )
                try:
                    if cfg.llm_api_base_url and cfg.llm_api_key:
                        cues = await direct_narration_with_gemini(
                            cues,
                            cfg.llm_api_base_url,
                            cfg.llm_api_key,
                            mode=narration_mode,
                            narrator_male=req.narrator_male,
                            narrator_female=req.narrator_female,
                            narrator_single=req.narrator_single,
                            model=getattr(cfg, "llm_model", "gemini-3.8-flash-high") or "gemini-3.8-flash-high",
                            english_cues=eng_cues,
                            sdh_cues=sdh_cues,
                            sdh_reliable=sdh_timing_ok,
                        )
                    else:
                        cues = apply_narration_voices(
                            cues, narration_mode, req.narrator_male, req.narrator_female, req.narrator_single
                        )
                except Exception as exc:  # noqa: BLE001
                    self._log(job, f"⚠️ [Thuyết minh] Biên tập lỗi ({exc}), đọc nguyên phụ đề.")
                    cues = apply_narration_voices(
                        cues, narration_mode, req.narrator_male, req.narrator_female, req.narrator_single
                    )
                (work_dir / "aligned.srt").write_text(serialize_srt(cues), encoding="utf-8")
                (work_dir / "translated_vi.srt").write_text(serialize_srt(cues), encoding="utf-8")
                n_male = sum(1 for c in cues if c.gender == "male")
                n_female = sum(1 for c in cues if c.gender == "female")
                if narration_mode == "dual" and (n_male == 0 or n_female == 0):
                    # Thực tế chỉ 1 giọng được dùng (phim toàn nam/nữ, hoặc thiếu nguồn giới tính): nhãn phải khớp
                    used = req.narrator_female if n_female else req.narrator_male
                    narration_name = narration_label("single", req.narrator_male, req.narrator_female, used)
                self._log(
                    job,
                    f"🎬 [{narration_name}] Xong: giọng nam {n_male} câu | giọng nữ {n_female} câu",
                    progress=25,
                )

            # Chỉ đạo kịch bản chuyên sâu với Gemini Voice Director v8/v9 (lồng tiếng đa vai)
            else:
                try:
                    # 1. Lập Hồ sơ nhân vật (Character Bible) toàn phim để khóa cứng giọng đọc
                    from collections import Counter
                    char_counts = Counter(
                        c.character for c in sdh_cues
                        if c.character and c.character not in {"Người dẫn truyện", "UNKNOWN"}
                    )
                    top_characters = [name for name, _ in char_counts.most_common(25)]
                    detected_names = top_characters or sorted({c.character for c in sdh_cues if c.character})
                    # Tạo tiêu đề chi tiết kèm Season / Episode và tên tập nếu là series
                    detailed_title = req.title  # job của loạt tập có thêm "S7E5" trong job.title: không lặp mã tập
                    if job.stremio_id and ":" in job.stremio_id:
                        parts = job.stremio_id.split(":")
                        if len(parts) >= 3:
                            s_num, e_num = parts[1], parts[2]
                            detailed_title = f"{req.title} (Season {s_num}, Episode {e_num})"

                    raw_fn = getattr(req, "filename", "") or ""
                    if not raw_fn and req.video_url:
                        raw_fn = req.video_url.split("/")[-1].split("?")[0]
                    if raw_fn:
                        clean_fn = re.sub(r"[\._]", " ", raw_fn)
                        ep_m = re.search(
                            r"S\d+E\d+\s+(?!(?:1080p|720p|2160p|4k|hdr|web|nf|smurf|bluray|x264|x265|dvd|multi)\b)"
                            r"([A-Za-z0-9\s\-]+?)(?:\s+(?:1080p|720p|2160p|4k|hdr|web|nf|smurf|bluray|x264|x265|dvd|multi)|\s*$)",
                            clean_fn,
                            re.IGNORECASE,
                        )
                        if ep_m:
                            ep_name = ep_m.group(1).strip()
                            if ep_name and len(ep_name) > 2 and ep_name.lower() not in detailed_title.lower():
                                detailed_title += f": {ep_name}"

                    if getattr(build_movie_character_bible, "__module__", "") != "thuyet_minh.srt_utils":
                        self._log(
                            job,
                            f"📖 [Character Bible] Đang tra cứu cốt truyện và lập Hồ sơ nhân vật cho '{detailed_title}'...",
                            progress=24,
                        )
                        character_bible = await build_movie_character_bible(
                            title=detailed_title,
                            api_base_url=cfg.llm_api_base_url,
                            api_key=cfg.llm_api_key,
                            model=getattr(cfg, "llm_model", "gemini-3.8-flash-high") or "gemini-3.8-flash-high",
                            imdb_id=job.stremio_id,
                            detected_characters=detected_names,
                            opening_cues=cues[:20],
                            target_engine=target_engine,
                        )
                    else:
                        character_bible = {"characters": []}
                    # Bộ nhớ giọng theo bộ phim, tách riêng v8 / v9 (ID giọng khác nhau); v8_dynamic chưa hỗ trợ
                    cast_engine = engine_of(target_engine)
                    series_id = series_key(job.stremio_id) if cast_engine else None
                    episode = episode_key(job.stremio_id)
                    series_cast = None
                    cast_notes: list[str] = []
                    if series_id:
                        try:
                            series_cast = self.cast_store(cast_engine).get(series_id)
                            character_bible, notes = apply_series_cast(character_bible, series_cast, cast_engine)
                            cast_notes += notes
                        except Exception as exc:  # noqa: BLE001 - bộ nhớ hỏng không được làm hỏng job
                            self._log(job, f"⚠️ [Giọng theo bộ phim] Không đọc được bộ nhớ giọng ({exc}), bỏ qua.")
                            series_id, series_cast = None, None
                    n_chars = len(character_bible.get("characters", [])) if character_bible else 0
                    if n_chars > 0:
                        vnames = voice_names(cast_engine or "v9")
                        char_summary = ", ".join(
                            f"{c.get('name', '?')} ({vnames.get(v, v)})"
                            for c in character_bible["characters"][:12]
                            for v in [str(c.get("voice_actor") or c.get("voice_preset_id") or "")]
                        )
                        self._log(
                            job,
                            f"📖 [Character Bible] Đã khóa giọng {n_chars} nhân vật: {char_summary}"
                            + ("..." if n_chars > 12 else ""),
                            progress=24,
                        )

                    if req.speaker_map:
                        character_bible = apply_manual_casting(character_bible, req.speaker_map)
                        self._log(
                            job,
                            f"🎙 [Phân vai thủ công] Khóa giọng {len(req.speaker_map)} nhân vật theo lựa chọn trên web: "
                            + ", ".join(f"{k} ({v})" for k, v in list(req.speaker_map.items())[:6]),
                            progress=24,
                        )

                    default_voice = req.narrator_male or "Hải Đăng"
                    if target_engine != "v8_vieneu" and req.voice_id:
                        default_voice = req.voice_id

                    # Quyết định dùng Local PC GPU Worker hay Google Colab (chế độ auto ưu tiên PC khi online)
                    effective_gpu_backend = req.gpu_backend or getattr(cfg, "default_gpu_backend", "auto") or "auto"
                    local_gpu_url = (getattr(cfg, "local_gpu_worker_url", "") or "").strip()
                    use_local_pc_gpu = False
                    if effective_gpu_backend == "local_pc":
                        pc_st = await loop.run_in_executor(self._executor, check_local_gpu_worker, local_gpu_url)
                        if not pc_st.get("online"):
                            raise RuntimeError(
                                f"Đã chọn PC Local nhưng không kết nối được tới `{local_gpu_url or '(chưa cấu hình)'}`: "
                                f"{pc_st.get('error', 'offline')}"
                            )
                        use_local_pc_gpu = True
                        self._log(
                            job,
                            f"🖥️ [Local PC GPU] Đang dùng máy PC Local ({pc_st.get('gpu_name', 'NVIDIA GPU')}, "
                            f"{pc_st.get('vram_free_mb', '?')} MB VRAM trống).",
                        )
                    elif effective_gpu_backend == "auto" and local_gpu_url:
                        pc_st = await loop.run_in_executor(self._executor, check_local_gpu_worker, local_gpu_url)
                        if pc_st.get("online"):
                            use_local_pc_gpu = True
                            self._log(
                                job,
                                f"🖥️ [Auto GPU] Phát hiện PC Local đang bật ({pc_st.get('gpu_name', 'NVIDIA GPU')}) "
                                "-> Ưu tiên chạy trên PC Local thay vì Colab.",
                            )
                        else:
                            self._log(job, "☁️ [Auto GPU] PC Local đang tắt -> tự động dùng Google Colab.")

                    # Hybrid Pyannote 3.1: tách speaker bằng giọng thật trên kênh Center (PC Local hoặc Colab)
                    pyannote_cue_speakers: dict[int, str] | None = None
                    pyannote_summaries: list[dict[str, Any]] | None = None
                    pyannote_diar_res: dict[str, Any] | None = None
                    py_aidx = 0
                    py_ach = 6
                    hf_token = (getattr(cfg, "hf_token", "") or "").strip()
                    if narration_mode == "clone_cast":
                        if not hf_token:
                            raise _BlindCastingBlockedError(
                                "Chế độ Clone giọng chính yêu cầu HF Token (Pyannote 3.1) để tách người nói."
                            )
                        if not local_video_ready and req.video_url:
                            await ensure_local_source("tách người nói & clone giọng chính")
                    if (
                        hf_token
                        and local_video_ready
                        and not str(sync_ref_source).startswith(("http://", "https://"))
                        and Path(str(sync_ref_source)).is_file()
                    ):
                        py_runner = None if use_local_pc_gpu else self._colab_runner_factory(cfg, work_dir, job.colab_session)
                        if use_local_pc_gpu or (py_runner is not None and hasattr(py_runner, "_run_colab")):
                            try:
                                _, py_tracks = await loop.run_in_executor(
                                    self._executor, self._media_prober, sync_ref_source
                                )
                                py_track = next((t for t in py_tracks if t.recommended), py_tracks[0]) if py_tracks else None
                                py_aidx = py_track.audio_index if py_track else 0
                                py_ach = py_track.channels if py_track else 6
                                center_wav = work_dir / "pyannote_center_16k.wav"
                                await loop.run_in_executor(
                                    self._executor,
                                    lambda: extract_center_audio_16k(
                                        sync_ref_source,
                                        center_wav,
                                        audio_index=py_aidx,
                                        channels=py_ach,
                                    ),
                                )
                                if use_local_pc_gpu:
                                    self._log(job, "🖥️ [Pyannote 3.1] Đang tách người nói trên PC Local GPU...")
                                    diar_res = await loop.run_in_executor(
                                        self._executor,
                                        lambda: run_pyannote_on_local_pc(
                                            local_gpu_url,
                                            center_wav,
                                            hf_token,
                                            log_cb=lambda msg: self._log(job, msg),
                                        ),
                                    )
                                else:
                                    diar_res = await loop.run_in_executor(
                                        self._executor,
                                        lambda: run_pyannote_on_colab(
                                            py_runner,
                                            center_wav,
                                            work_dir,
                                            hf_token,
                                            log_cb=lambda m: self._log(job, m),
                                            verify_with_whisper=(narration_mode == "clone_cast"),
                                        ),
                                    )
                                pyannote_diar_res = diar_res
                                pyannote_cue_speakers, pyannote_summaries = assign_pyannote_speakers_to_cues(
                                    cues,
                                    diar_res.get("segments") or [],
                                    diar_res.get("speaker_f0") or {},
                                )
                                if pyannote_summaries:
                                    self._log(
                                        job,
                                        f"🔊 [Pyannote 3.1] Đã tách xong {len(pyannote_summaries)} cụm speaker từ giọng thật -> chuyển AGY định danh & chọn giọng Tier S.",
                                        progress=24,
                                    )
                            except asyncio.CancelledError:
                                raise
                            except Exception as exc:
                                has_reliable_sdh_names = bool(sdh_timing_ok and detected_names)
                                if narration_mode == "clone_cast" or not has_reliable_sdh_names:
                                    raise _BlindCastingBlockedError(
                                        f"Pyannote 3.1 lỗi tách người nói ({exc}) - dừng job để tránh phân vai mù."
                                    ) from exc
                                self._log(
                                    job,
                                    f"⚠️ [Pyannote 3.1] Lỗi tách người nói ({exc}) -> dùng SDH khớp tên nhân vật ({len(detected_names)} tên).",
                                )
                                pyannote_cue_speakers = None
                                pyannote_summaries = None
                                pyannote_diar_res = None

                    self._log(
                        job,
                        f"🎭 [AGY Voice Director] Đang phân vai và tạo kịch bản cho {engine_label}...",
                        progress=24,
                    )
                    sdh_names = detected_names
                    sdh_reliable = sdh_timing_ok

                    director_kwargs: dict[str, Any] = {}
                    dir_params = inspect.signature(direct_script_with_agy).parameters
                    if "work_dir" in dir_params:
                        director_kwargs["work_dir"] = work_dir
                        director_kwargs["default_voice_id"] = default_voice
                    if "pyannote_cue_speakers" in dir_params and pyannote_cue_speakers and pyannote_summaries:
                        director_kwargs["pyannote_cue_speakers"] = pyannote_cue_speakers
                        director_kwargs["pyannote_summaries"] = pyannote_summaries
                    cues = await direct_script_with_agy(
                        cues=cues,
                        config=self.config,
                        english_cues=eng_cues,
                        sdh_cues=sdh_cues,
                        target_engine=target_engine,
                        character_bible=character_bible,
                        sdh_reliable=sdh_reliable,
                        movie_title=job.title or "",
                        detected_sdh_names=sdh_names,
                        movie_metadata={
                            "imdb_id": getattr(job, "imdb_id", None),
                            "media_type": getattr(job, "media_type", None),
                        },
                        log_cb=lambda msg: self._log(job, msg),
                        **director_kwargs,
                    )
                    if cast_engine:
                        await self._finish_series_cast(
                            job, req, cues, character_bible, series_id, series_cast, episode, cast_notes, cast_engine
                        )
                    if (
                        narration_mode == "clone_cast"
                        and pyannote_diar_res
                        and local_video_ready
                        and not str(sync_ref_source).startswith(("http://", "https://"))
                        and Path(str(sync_ref_source)).is_file()
                    ):
                        clone_min = int(getattr(req, "clone_min_lines", 12) or 12)
                        clone_max = int(getattr(req, "clone_max_actors", 6) or 6)
                        cues, cloned_profiles, clone_summary = await loop.run_in_executor(
                            self._executor,
                            lambda: build_actor_clone_profiles(
                                cues,
                                pyannote_diar_res,
                                sync_ref_source,
                                work_dir,
                                audio_index=py_aidx,
                                channels=py_ach,
                                min_lines=clone_min,
                                max_actors=clone_max,
                            ),
                        )
                        cloned_list = clone_summary.get("cloned") or []
                        kept_list = clone_summary.get("kept_preset") or []
                        if cloned_list:
                            cloned_desc = ", ".join(
                                f"{item['character']} ({item['lines']} câu, {item['clip_sec']}s)"
                                for item in cloned_list
                            )
                            self._log(
                                job,
                                f"🧬 [Whisper v3 + Clone] Đã trích mẫu 48kHz clone {len(cloned_list)} giọng chính: {cloned_desc} "
                                f"| Giữ giọng sẵn cho {len(kept_list)} vai ít thoại (< {clone_min} câu).",
                                progress=25,
                            )
                        else:
                            self._log(
                                job,
                                f"ℹ️ [Whisper v3 + Clone] Chưa đủ điều kiện clone (>= {clone_min} câu + đoạn solo sạch) "
                                f"-> giữ nguyên giọng preset sẵn.",
                                progress=25,
                            )
                    (work_dir / "aligned.srt").write_text(serialize_srt(cues), encoding="utf-8")
                    (work_dir / "translated_vi.srt").write_text(serialize_srt(cues), encoding="utf-8")
                    n_male = sum(1 for c in cues if c.gender == "male")
                    n_female = sum(1 for c in cues if c.gender == "female")
                    director_label = (
                        "Voice Director v11 VoxCPM2 (Controllable Acting)"
                        if target_engine == "voxcpm2"
                        else (
                            "Voice Director v8 Dynamic (12 Diễn viên, 4 Cảm xúc)"
                            if target_engine == "v8_dynamic"
                            else (
                                "Voice Director v9 OmniVoice (Full Acting Plan)"
                                if target_engine == "omnivoice"
                                else "Voice Director v8"
                            )
                        )
                    )
                    self._log(
                        job,
                        f"🎬 [{director_label}] Đã casting xong: Nam ({n_male} câu) | Nữ ({n_female} câu)",
                        progress=25,
                    )
                except _BlindCastingBlockedError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    fallback_voice = req.narrator_male or "Hải Đăng"
                    self._log(job, f"⚠️ [Voice Director] Lỗi ({exc}), chuyển về 1 giọng mặc định ({fallback_voice}).")
                    cues = apply_default_single_voice(cues, default_voice_id=fallback_voice)

            # -------------------------------------------------------------
            # Gom câu thoại ngắn liên tiếp của cùng diễn viên (Acoustic Merge)
            # Triệt tiêu hiện tượng rè mép câu và va chạm timeline trên Colab
            # -------------------------------------------------------------
            cues_before_merge = len(cues)
            cues = merge_rapid_dialogue_cues(cues, max_gap_ms=300, max_span_ms=8000)
            cues = compute_cue_slots(cues)
            if len(cues) < cues_before_merge:
                merged_count = cues_before_merge - len(cues)
                self._log(
                    job,
                    f"🧩 [Acoustic Preprocessing] Đã gom {merged_count} câu thoại ngắn liên tiếp cùng nhân vật (gap <= 300ms) -> còn {len(cues)} câu.",
                )
                # Cập nhật lại file phụ đề trên đĩa
                (work_dir / "aligned.srt").write_text(serialize_srt(cues), encoding="utf-8")
                (work_dir / "translated_vi.srt").write_text(serialize_srt(cues), encoding="utf-8")

            # Chuẩn hóa giọng đọc về danh mục QWEN3_VOICES khi dùng v10_qwen3
            if req.worker_version == "v10_qwen3":
                male_pool = [v["id"] for v in QWEN3_VOICES if v["gender"] == "male"]
                female_pool = [v["id"] for v in QWEN3_VOICES if v["gender"] == "female"]
                char_voice_map: dict[str, str] = {}
                male_idx = 0
                female_idx = 0
                for c in cues:
                    cur_voice = c.voice_preset_id or c.voice_actor
                    if is_qwen3_voice(cur_voice):
                        resolved = resolve_qwen3_voice(cur_voice, c.gender, target_lang)
                    elif is_narration:
                        resolved = resolve_qwen3_voice(
                            req.narrator_single
                            if narration_mode == "single"
                            else (req.narrator_female if c.gender == "female" else req.narrator_male),
                            c.gender,
                            target_lang,
                        )
                    else:
                        char_key = (c.character or c.speaker_id or "").strip().lower()
                        if char_key and char_key in char_voice_map:
                            resolved = char_voice_map[char_key]
                        elif char_key:
                            if c.gender == "female":
                                resolved = female_pool[female_idx % len(female_pool)]
                                female_idx += 1
                            else:
                                resolved = male_pool[male_idx % len(male_pool)]
                                male_idx += 1
                            char_voice_map[char_key] = resolved
                        else:
                            resolved = resolve_qwen3_voice("", c.gender, target_lang)
                    c.voice_preset_id = resolved
                    c.voice_actor = resolved

            # Lưu checkpoint sau khi hoàn tất phụ đề + phân vai để có thể Tiếp tục (Resume) nếu bước sau lỗi
            with contextlib.suppress(Exception):
                save_script_checkpoint(
                    work_dir,
                    cues,
                    {
                        "worker_version": req.worker_version,
                        "narration_mode": req.narration_mode,
                        "target_lang": target_lang,
                        "engine_label": engine_label,
                        "narration_name": narration_name,
                        "stremio_id": req.stremio_id,
                    },
                )

            await self._execute_tts_and_mux(
                job=job,
                req=req,
                cfg=cfg,
                work_dir=work_dir,
                mode=mode,
                cues=cues,
                engine_label=engine_label,
                narration_name=narration_name,
                local_src=local_src,
                local_video_ready=local_video_ready,
                sync_ref_source=sync_ref_source,
                aligned_srt_path=aligned_srt_path,
                start_download=start_download,
                loop=loop,
            )
        except Exception as exc:  # noqa: BLE001 - top-level background job boundary
            msg = _LINK_RE.sub("<link nguồn phim>", str(exc))  # link debrid dài và chứa token
            self._log(job, f"Lỗi: {msg}", status="failed")
            job.error = msg
        finally:
            # Tập trong loạt: VM dùng chung do _run_batch tắt khi hết loạt (run_job đã tự tắt nếu Colab lỗi)
            if job.status != "completed" and job.colab_session and not job.batch_id:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self._stop_colab, job)
            # Luồng tải trong executor không hủy được: chờ nó dừng trước khi xóa/dọn work_dir,
            # để không ghi lại file phim mồ côi vào thư mục đã xóa (job lỗi khi đang tải song song).
            pending_dl = locals().get("download_task")
            if pending_dl is not None and not pending_dl.done():
                with contextlib.suppress(Exception):
                    await pending_dl
            if job.status == "completed" or job.id in self._cancelled:
                await asyncio.to_thread(shutil.rmtree, work_dir, ignore_errors=True)
            else:
                cp_info = await asyncio.to_thread(prune_work_dir_for_checkpoint, work_dir)
                if cp_info.get("has_checkpoint"):
                    gb = cp_info["size_bytes"] / (1024**3)
                    size_str = f"{gb:.2f} GB" if gb >= 0.1 else f"{cp_info['size_bytes'] / (1024**2):.1f} MB"
                    stages_str = ", ".join(cp_info["stages"])
                    self._log(
                        job,
                        f"💾 [Checkpoint] Đã giữ tạm {size_str} ({stages_str}) để bấm 'Tiếp tục' (tự xóa sau 24h hoặc bấm 'Xóa tạm').",
                    )
            self._save_job_logs_to_disk(job)

    async def _execute_tts_and_mux(
        self,
        *,
        job: JobState,
        req: JobCreateRequest,
        cfg: Any,
        work_dir: Path,
        mode: str,
        cues: list[Any],
        engine_label: str,
        narration_name: str,
        local_src: Path,
        local_video_ready: bool,
        sync_ref_source: str,
        aligned_srt_path: Path,
        start_download: Callable[[], asyncio.Future],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
            self._log(job, "Đang kiểm tra track âm thanh gốc bằng ffprobe...", progress=25)
            duration_sec, tracks = await loop.run_in_executor(
                self._executor,
                self._media_prober,
                sync_ref_source,
            )
            if not tracks:
                raise InvalidSourceVideoError("Nguồn video không có track âm thanh nào để thuyết minh và hòa âm.")
            chosen_track: AudioTrackInfo | None = None
            if req.base_audio_index is not None:
                chosen_track = next(
                    (t for t in tracks if t.audio_index == req.base_audio_index),
                    None,
                )
            if chosen_track is None and tracks:
                chosen_track = next((t for t in tracks if t.recommended), tracks[0])

            base_idx = chosen_track.audio_index if chosen_track else 0
            base_channels = chosen_track.channels if chosen_track else 2
            base_lang = chosen_track.language if chosen_track else "und"
            video_total_ms = int(duration_sec * 1000) if duration_sec > 0 else 0

            self._log(
                job,
                f"Chọn luồng: {mode} | Track nền: #{base_idx} ({base_lang}, {base_channels}ch) | {len(cues)} câu thoại",
                status="running_colab",
                progress=30,
            )

            all_voices = self.store.list_voices()
            voice_profiles = {v.id: v for v in all_voices} if req.multi_voice_mode != "single" else None
            actor_clones_dir = work_dir / "actor_clones"
            if actor_clones_dir.is_dir():
                needed_clone_ids = {
                    (getattr(c, "voice_preset_id", "") or "").strip()
                    for c in cues
                    if (getattr(c, "voice_preset_id", "") or "").strip().startswith("clone_")
                }
                if needed_clone_ids:
                    if voice_profiles is None:
                        voice_profiles = {}
                    for cid in sorted(needed_clone_ids):
                        wav_p = actor_clones_dir / f"{cid}.wav"
                        if wav_p.is_file() and wav_p.stat().st_size > 1000:
                            voice_profiles[cid] = VoiceProfile(
                                id=cid,
                                name=cid,
                                mode="clone",
                                file_path=str(wav_p),
                                ref_text="",
                                instruct="",
                            )
            voice = self.store.get_voice(req.voice_id) if req.voice_id else (all_voices[0] if all_voices else None)

            safe_base = sanitize_filename(f"{req.title}_{req.stremio_id}_{job.id}")
            final_mkv = Path(cfg.library_dir) / f"{safe_base}.mkv"

            audio_out_fmt = getattr(req, "audio_output_format", "eac3_51")
            if audio_out_fmt == "eac3_51" and base_channels < 6:
                self._log(
                    job,
                    f"⚠️ Track âm thanh gốc là Stereo ({base_channels} kênh) < 5.1. Tự động chuyển định dạng đầu ra sang AAC 2.0.",
                )
                audio_out_fmt = "aac_20"

            audio_ext = ".eac3" if audio_out_fmt == "eac3_51" else ".m4a"
            saved_dub_m4a = Path(cfg.library_dir) / "audio" / f"{safe_base}{audio_ext}"
            saved_dub_m4a.parent.mkdir(parents=True, exist_ok=True)
            dub_audio_path = ""

            target_lang = normalize_lang_code(getattr(req, "target_lang", "vi"))
            lang_spec = get_language(target_lang)
            dub_lang_iso3 = lang_spec.iso3
            audio_layout_label = "Dolby 5.1" if audio_out_fmt == "eac3_51" else "Stereo"
            track_title = (
                f"Thuyết Minh ({engine_label} - {audio_layout_label})"
                if target_lang == "vi"
                else f"{lang_spec.english_name} Dub ({engine_label} - {audio_layout_label})"
            )

            runner = self._colab_runner_factory(cfg, work_dir, job.colab_session)
            runner_run_sig = inspect.signature(runner.run_job)
            runner_accepts_lang = "target_lang" in runner_run_sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in runner_run_sig.parameters.values()
            )
            extra_runner_kwargs: dict[str, Any] = {"target_lang": target_lang} if runner_accepts_lang else {}

            def on_tts_progress(done: int, total: int) -> None:
                if total > 0:
                    job.progress = min(82, 30 + int((done / total) * 50))
                    job.updated_at = utc_now_iso()

            if mode == "full_colab":
                fut = loop.run_in_executor(
                    self._executor,
                    lambda: runner.run_job(
                        mode="full_colab",
                        cues=cues,
                        voice=voice,
                        voice_instruct=req.voice_instruct,
                        voice_profiles=voice_profiles,
                        speaker_map=req.speaker_map,
                        multi_voice_mode=req.multi_voice_mode,
                        video_url=req.video_url,
                        expected_video_bytes=req.video_size_bytes,
                        base_audio_index=base_idx,
                        base_channels=base_channels,
                        base_lang=base_lang,
                        output_target=final_mkv,
                        log_cb=self._colab_log(job),
                        progress_cb=on_tts_progress,
                        worker_version=req.worker_version,
                        subtitle_mode=req.subtitle_mode,
                        total_ms=video_total_ms,
                        keep_session=bool(job.batch_id),
                        **extra_runner_kwargs,
                    ),
                )
                try:
                    res = await asyncio.shield(fut)
                except asyncio.CancelledError:
                    try:
                        if job.batch_id:  # loạt: tắt VM ngay tại đây (cancel_job không tắt) để exec dừng, tập sau mở phiên mới
                            await _drain(asyncio.to_thread(self._stop_colab, job))
                    finally:
                        await _drain(fut)  # giữ _run_slot và work_dir tới khi run_job dừng hẳn
                    raise
                pipeline_used = res["pipeline_used"]
                save_bank_transcripts((res.get("payload") or {}).get("transcripts"))
                is_mixed = bool(res.get("is_mixed", False))
                if pipeline_used == "local_mux":
                    # Colab fell back to audio_only because of free disk space; mux locally!
                    final_mkv.replace(saved_dub_m4a)
                    dub_audio_path = str(saved_dub_m4a)
                    await self._finish_local_mux(
                        job,
                        req,
                        work_dir,
                        saved_dub_m4a,
                        final_mkv,
                        base_idx,
                        base_channels,
                        base_lang,
                        loop,
                        is_mixed=is_mixed,
                        audio_output_format=audio_out_fmt,
                    )
            else:
                # Default split pipeline: Colab builds dub_vi.m4a while local machine downloads (if needed) & muxes.
                if not local_video_ready:
                    dl_future = start_download()  # tải song song với Colab (nếu chưa tải ở bước phụ đề)
                else:
                    dl_future = asyncio.sleep(0)

                single_voice_flac = work_dir / "dub_voice_all.flac"

                # Đo tốc độ nói thực từ phim (nếu đã tải video) + nhận diện ngữ điệu hành động gấp gáp trước khi TTS
                if getattr(cfg, "adaptive_dub_loudness", True) and cues and not (
                    single_voice_flac.is_file() and single_voice_flac.stat().st_size > 10_000
                ):
                    from thuyet_minh.adaptive_loudness import apply_adaptive_cue_pacing

                    pacing_src = str(local_src) if (local_video_ready and local_src.is_file()) else None
                    ap_report = await loop.run_in_executor(
                        self._executor,
                        lambda: apply_adaptive_cue_pacing(
                            cues,
                            video_source=pacing_src,
                            base_audio_index=base_idx,
                            base_channels=base_channels,
                        ),
                    )
                    if ap_report.applied:
                        self._log(
                            job,
                            f"⚡ [Adaptive Pacing ({ap_report.mode})] Đã căn nhịp nói tự nhiên "
                            f"(nhanh/hành động: {ap_report.cues_sped_up}, chậm: {ap_report.cues_slowed_down}, "
                            f"câu hô gấp: {ap_report.cues_urgent}, dải {ap_report.min_speed:.2f}x..{ap_report.max_speed:.2f}x).",
                        )

                def run_v8_single() -> dict:
                    if single_voice_flac.is_file() and single_voice_flac.stat().st_size > 10_000:
                        self._log(
                            job,
                            f"♻️ [Resume] Dùng lại tệp âm thanh thuyết minh đã tổng hợp ({single_voice_flac.stat().st_size / (1024**2):.1f} MB), bỏ qua bước GPU TTS!",
                            progress=78,
                        )
                        return {"pipeline_used": "local_mux", "is_mixed": False, "voice_track": single_voice_flac}

                    # Ưu tiên 1: VieNeu-TTS v8 48kHz trên PC Local nếu đang ở chế độ PC Local / Auto (online)
                    _eff_gpu = req.gpu_backend or getattr(cfg, "default_gpu_backend", "auto") or "auto"
                    _pc_url = (getattr(cfg, "local_gpu_worker_url", "") or "").strip()
                    if req.worker_version == "v8_vieneu" and _eff_gpu in ("local_pc", "auto") and _pc_url:
                        _pc_ok = check_local_gpu_worker(_pc_url).get("online", False)
                        if _pc_ok:
                            self._log(
                                job,
                                f"🖥️ [Local PC GPU] Bắt đầu tổng hợp {len(cues)} câu VieNeu-TTS 48 kHz trên PC Local...",
                                progress=35,
                            )
                            run_vieneu_v8_on_local_pc(
                                _pc_url,
                                cues,
                                video_total_ms,
                                single_voice_flac,
                                log_cb=lambda msg: self._log(job, msg),
                                progress_cb=on_tts_progress,
                                extra_voice_dirs=[actor_clones_dir] if actor_clones_dir.is_dir() else None,
                                clone_temperature=float(getattr(req, "clone_temperature", 0.70) or 0.70),
                            )
                            self._log(
                                job,
                                "🎉 [Local PC GPU] Hoàn tất tổng hợp VieNeu-TTS 48 kHz (PC đã giải phóng VRAM về 0 MB)!",
                                progress=78,
                            )
                            return {"pipeline_used": "local_mux", "is_mixed": False, "voice_track": single_voice_flac}
                        if _eff_gpu == "local_pc":
                            raise RuntimeError(f"Đã chọn PC Local nhưng `{_pc_url}` đang offline.")

                    if req.worker_version == "v11_voxcpm2":
                        v8_title = "Pipeline v11 VoxCPM2"
                    elif req.worker_version == "v10_qwen3":
                        v8_title = f"Pipeline v10 Qwen3-TTS ({lang_spec.english_name})"
                    elif req.worker_version == "v9_omnivoice":
                        v8_title = "Pipeline v9 OmniVoice"
                    elif req.worker_version == "v8_dynamic":
                        v8_title = "Pipeline v8 Dynamic VieNeu"
                    else:
                        v8_title = "Pipeline v8 VieNeu"
                    self._log(
                        job,
                        f"🚀 [{v8_title}] Bắt đầu tổng hợp toàn bộ {len(cues)} câu thoại trên 1 phiên Colab duy nhất...",
                    )
                    runner.run_job(
                        mode="audio_only",
                        cues=cues,
                        voice=voice,
                        voice_instruct=req.voice_instruct,
                        voice_profiles=voice_profiles,
                        speaker_map=req.speaker_map,
                        multi_voice_mode=req.multi_voice_mode,
                        video_url="",
                        expected_video_bytes=0,
                        base_audio_index=-1,
                        base_channels=base_channels,
                        base_lang=base_lang,
                        output_target=single_voice_flac,
                        log_cb=self._colab_log(job),
                        progress_cb=on_tts_progress,
                        worker_version=req.worker_version,
                        subtitle_mode=req.subtitle_mode,
                        total_ms=video_total_ms,
                        output_format="flac",
                        extra_cfg={"clone_temperature": float(getattr(req, "clone_temperature", 0.70) or 0.70)},
                        audio_output_format=audio_out_fmt,
                        audio_track_title=track_title,
                        keep_session=bool(job.batch_id),
                        **extra_runner_kwargs,
                    )
                    return {"pipeline_used": "local_mux", "is_mixed": False, "voice_track": single_voice_flac}

                colab_future = loop.run_in_executor(self._executor, run_v8_single)
                try:
                    _, colab_res = await asyncio.gather(dl_future, asyncio.shield(colab_future))
                except BaseException:
                    # Bị hủy hoặc tải phim lỗi: dừng Colab, chờ luồng run_job thoát hẳn rồi mới để finally
                    # xóa work_dir và nhả _run_slot (không để job sau mở phiên GPU thứ 2 cùng lúc).
                    if not colab_future.done():  # Colab tự lỗi thì run_job đã tự colab stop rồi
                        self._cancelled.add(job.id)
                        try:
                            await _drain(asyncio.to_thread(self._stop_colab, job))
                        finally:
                            await _drain(colab_future)
                    raise
                if local_src.is_file():
                    local_video_ready = True
                    sync_ref_source = str(local_src)
                dub_audio_path = str(saved_dub_m4a)
                is_mixed = bool(isinstance(colab_res, dict) and colab_res.get("is_mixed"))

                voice_track = None
                if isinstance(colab_res, dict) and colab_res.get("voice_track"):
                    voice_track = Path(colab_res["voice_track"])

                # Hòa âm Studio Mixing trên máy Local nếu có track giọng đọc thuần
                if voice_track and voice_track.is_file() and local_src and Path(local_src).is_file():
                    mix_input_track = voice_track
                    adaptive_applied = False
                    if getattr(cfg, "adaptive_dub_loudness", True) and cues:
                        from thuyet_minh.adaptive_loudness import (
                            apply_adaptive_dub_loudness,
                        )

                        adaptive_voice_path = work_dir / "single_voice_adaptive.flac"
                        self._log(
                            job,
                            "🎚️ [Adaptive Loudness] Đang đo âm lượng thoại gốc từng câu để cân bằng độ to/nhỏ theo ngữ cảnh...",
                            status="mixing",
                            progress=83,
                        )
                        al_report = await loop.run_in_executor(
                            self._executor,
                            lambda: apply_adaptive_dub_loudness(
                                video_source=str(local_src),
                                dub_path=voice_track,
                                output_path=adaptive_voice_path,
                                cues=cues,
                                base_audio_index=base_idx,
                                base_channels=base_channels,
                            ),
                        )
                        if al_report.applied and adaptive_voice_path.is_file():
                            mix_input_track = adaptive_voice_path
                            adaptive_applied = True
                            self._log(
                                job,
                                f"🎚️ [Adaptive Loudness ({al_report.mode})] Đã cân bằng {al_report.cues_measured} câu "
                                f"(dịu nhỏ: {al_report.cues_attenuated}, nổi to: {al_report.cues_boosted}, "
                                f"dải {al_report.min_gain_db:+.1f}dB .. {al_report.max_gain_db:+.1f}dB).",
                                status="mixing",
                                progress=84,
                            )
                        elif al_report.reason:
                            self._log(
                                job,
                                f"ℹ️ [Adaptive Loudness] Giữ mức âm lượng chuẩn ({al_report.reason}).",
                                status="mixing",
                                progress=84,
                            )

                    mix_label = "True 5.1 Center Ducking (-8dB)" if (audio_out_fmt == "eac3_51" and base_channels >= 6) else "Stereo 2.0 Ducking (-8dB)"
                    self._log(
                        job,
                        f"🎛️ [Studio Mixing Local] Đang hòa âm {mix_label} trên CPU Local trong 15 giây...",
                        status="mixing",
                        progress=85,
                    )
                    from thuyet_minh.media_ffmpeg import mix_dubbed_audio_local

                    await loop.run_in_executor(
                        self._executor,
                        lambda: mix_dubbed_audio_local(
                            video_source=str(local_src),
                            dub_wav=mix_input_track,
                            output_audio=saved_dub_m4a,
                            base_audio_index=base_idx,
                            base_channels=base_channels,
                            ducking_volume=getattr(req, "ducking_volume", 0.40),
                            audio_output_format=audio_out_fmt,
                            audio_track_title=track_title,
                            adaptive_loudness_applied=adaptive_applied,
                            dub_lang=dub_lang_iso3,
                        ),
                    )
                    is_mixed = True

                final_sub_srt = work_dir / ("translated_vi.srt" if target_lang == "vi" else f"translated_{target_lang}.srt")
                if not final_sub_srt.is_file() and aligned_srt_path.is_file() and aligned_srt_path.stat().st_size > 0:
                    final_sub_srt = aligned_srt_path

                if is_mixed:
                    self._log(
                        job,
                        "⚡ [Instant Mux] Đang ghép luồng trực tiếp (-c copy) trong 2 giây...",
                        status="muxing",
                        progress=88,
                    )
                    mux_copy_sig = inspect.signature(self._muxer_copy)
                    mux_copy_lang_kw: dict[str, Any] = (
                        {"dub_lang": dub_lang_iso3}
                        if "dub_lang" in mux_copy_sig.parameters
                        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in mux_copy_sig.parameters.values())
                        else {}
                    )
                    await loop.run_in_executor(
                        self._executor,
                        lambda: self._muxer_copy(
                            str(local_src),
                            saved_dub_m4a,
                            final_mkv,
                            base_audio_index=base_idx,
                            base_lang=base_lang,
                            sub_srt=final_sub_srt if final_sub_srt.is_file() else None,
                            audio_output_format=audio_out_fmt,
                            audio_track_title=track_title,
                            **mux_copy_lang_kw,
                        ),
                    )
                else:
                    self._log(
                        job,
                        "Đang ghép video gốc + track thuyết minh bằng ffmpeg local...",
                        status="muxing",
                        progress=88,
                    )
                    mux_sig = inspect.signature(self._muxer)
                    mux_lang_kw: dict[str, Any] = (
                        {"dub_lang": dub_lang_iso3}
                        if "dub_lang" in mux_sig.parameters
                        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in mux_sig.parameters.values())
                        else {}
                    )
                    await loop.run_in_executor(
                        self._executor,
                        lambda: self._muxer(
                            str(local_src),
                            saved_dub_m4a,
                            final_mkv,
                            base_audio_index=base_idx,
                            base_channels=base_channels,
                            base_lang=base_lang,
                            sub_srt=final_sub_srt if final_sub_srt.is_file() else None,
                            ducking_volume=getattr(req, "ducking_volume", 0.40),
                            audio_output_format=audio_out_fmt,
                            audio_track_title=track_title,
                            **mux_lang_kw,
                        ),
                    )
                pipeline_used = "local_mux"

            size_bytes = final_mkv.stat().st_size
            item = LibraryItem(
                id=job.id,
                stremio_type=req.stremio_type,
                stremio_id=req.stremio_id,
                imdb_id=req.imdb_id,
                alt_ids=req.alt_ids,
                title=req.title,
                poster=req.poster,
                filename=final_mkv.name,
                file_path=str(final_mkv),
                size_bytes=size_bytes,
                duration_sec=duration_sec,
                pipeline_used="colab_full" if pipeline_used == "colab_full" else "local_mux",
                mix_mode="5.1_center_duck" if (audio_out_fmt == "eac3_51" and base_channels >= 6) else "2.0_ducking",
                voice_name=narration_name or (voice.name if voice else "Voice Design"),
                dub_audio_path=dub_audio_path,
                audio_output_format=audio_out_fmt,
                target_lang=target_lang,
            )
            self.store.add_library_item(item)
            job.library_item_id = item.id
            self._log(
                job,
                f"Hoàn tất! Đã lưu `{final_mkv.name}` vào Kho phim ({size_bytes / (1024**3):.2f} GB).",
                status="completed",
                progress=100,
            )

    async def _finish_local_mux(
        self,
        job: JobState,
        req: JobCreateRequest,
        work_dir: Path,
        dub_m4a: Path,
        final_mkv: Path,
        base_idx: int,
        base_channels: int,
        base_lang: str,
        loop: asyncio.AbstractEventLoop,
        is_mixed: bool = False,
        audio_output_format: str = "eac3_51",
    ) -> None:
        local_src = work_dir / "source_video.bin"
        self._log(job, "Đang tải phim về máy để ghép local...", status="downloading", progress=75)
        await loop.run_in_executor(
            self._executor,
            lambda: self._video_downloader(req.video_url, local_src, req.video_size_bytes),
        )
        final_sub_srt = work_dir / "translated_vi.srt"
        aligned_srt = work_dir / "aligned.srt"
        if not final_sub_srt.is_file() and aligned_srt.is_file() and aligned_srt.stat().st_size > 0:
            final_sub_srt = aligned_srt

        if is_mixed:
            self._log(
                job,
                "⚡ [Instant Mux] Đang ghép luồng trực tiếp (-c copy) trong 2 giây...",
                status="muxing",
                progress=90,
            )
            await loop.run_in_executor(
                self._executor,
                lambda: self._muxer_copy(
                    str(local_src),
                    dub_m4a,
                    final_mkv,
                    base_audio_index=base_idx,
                    base_lang=base_lang,
                    sub_srt=final_sub_srt if final_sub_srt.is_file() else None,
                    audio_output_format=audio_output_format,
                ),
            )
        else:
            self._log(job, "Đang ghép file MKV trên máy local...", status="muxing", progress=90)
            await loop.run_in_executor(
                self._executor,
                lambda: self._muxer(
                    str(local_src),
                    dub_m4a,
                    final_mkv,
                    base_audio_index=base_idx,
                    base_channels=base_channels,
                    base_lang=base_lang,
                    sub_srt=final_sub_srt if final_sub_srt.is_file() else None,
                    ducking_volume=getattr(req, "ducking_volume", 0.40),
                    audio_output_format=audio_output_format,
                ),
            )


    def _format_sync_log(self, label: str, report: SyncReport) -> str:
        if report.success:
            off = report.offset_seconds or 0.0
            scale = report.framerate_scale or 1.0
            return (
                f"[Auto-Sync] Đã chọn `{label}` | method={report.method} "
                f"| offset={off:+.2f}s | scale={scale:.4f}"
            )
        return (
            f"[Auto-Sync] Cảnh báo `{label}` chưa đạt ngưỡng ({report.method}): "
            f"{_LINK_RE.sub('<link nguồn phim>', report.error) or 'giữ nguyên mốc gốc'}"
        )

    async def remux_library_item(
        self,
        item_id: str,
        video_url: str,
        *,
        base_audio_index: int | None = None,
        title: str | None = None,
    ) -> LibraryItem:
        """Remux an existing dubbed audio track onto a new video source locally (0 Colab)."""
        orig = self.store.get_library_item(item_id)
        if not orig:
            raise KeyError("Không tìm thấy phim trong Kho phim.")
        if not orig.dub_audio_path or not Path(orig.dub_audio_path).is_file():
            raise ValueError("Mục này chưa lưu track audio thuyết minh rời để ghép lại.")

        cfg = self.store.config
        new_id = uuid.uuid4().hex[:10]
        work_dir = Path(cfg.tmp_dir) / f"remux_{new_id}"
        work_dir.mkdir(parents=True, exist_ok=True)
        loop = asyncio.get_running_loop()

        try:
            src_candidate = Path(video_url)
            if src_candidate.is_file():
                local_src = src_candidate
            else:
                local_src = work_dir / "source_video.bin"
                await loop.run_in_executor(
                    self._executor,
                    lambda: self._video_downloader(video_url, local_src, 0),
                )

            duration_sec, tracks = await loop.run_in_executor(
                self._executor,
                self._media_prober,
                str(local_src),
            )
            chosen_track: AudioTrackInfo | None = None
            if base_audio_index is not None:
                chosen_track = next(
                    (t for t in tracks if t.audio_index == base_audio_index),
                    None,
                )
            if chosen_track is None and tracks:
                chosen_track = next((t for t in tracks if t.recommended), tracks[0])

            base_idx = chosen_track.audio_index if chosen_track else 0
            base_channels = chosen_track.channels if chosen_track else 2
            base_lang = chosen_track.language if chosen_track else "und"

            new_title = (title or orig.title).strip()
            safe_base = sanitize_filename(f"{new_title}_{orig.stremio_id}_{new_id}")
            final_mkv = Path(cfg.library_dir) / f"{safe_base}.mkv"

            await loop.run_in_executor(
                self._executor,
                lambda: self._muxer(
                    str(local_src),
                    Path(orig.dub_audio_path),
                    final_mkv,
                    base_audio_index=base_idx,
                    base_channels=base_channels,
                    base_lang=base_lang,
                ),
            )
            new_item = LibraryItem(
                id=new_id,
                stremio_type=orig.stremio_type,
                stremio_id=orig.stremio_id,
                imdb_id=orig.imdb_id,
                alt_ids=orig.alt_ids,
                title=new_title,
                poster=orig.poster,
                filename=final_mkv.name,
                file_path=str(final_mkv),
                size_bytes=final_mkv.stat().st_size,
                duration_sec=duration_sec,
                pipeline_used="local_mux",
                mix_mode="5.1_center_duck" if base_channels >= 6 else "2.0_ducking",
                voice_name=orig.voice_name,
                dub_audio_path=orig.dub_audio_path,
            )
            return self.store.add_library_item(new_item)
        finally:
            await asyncio.to_thread(shutil.rmtree, work_dir, ignore_errors=True)

    # ------------------------------------------------------------ Truyện nói (tab 8)

    def start_story_job(self, story_id: str, force: bool = False, source: str = "web") -> JobState:
        """Tạo job đọc truyện. KeyError nếu không có truyện, RuntimeError nếu truyện đang có job chưa xong."""
        story = self.story_store.get(story_id)
        if story is None:
            raise KeyError("Không tìm thấy truyện.")
        if not story.lines:
            raise ValueError("Truyện chưa có kịch bản để đọc.")
        if self.find_active_job(f"story:{story_id}") is not None:
            raise RuntimeError("Truyện này đang có job chạy, hãy chờ xong hoặc hủy job đó.")
        if story_id in self.scripting:
            raise RuntimeError("Truyện đang được Gemini phân vai, hãy chờ xong rồi tạo audio.")
        if force:  # kho giọng đổi: xóa cache để đọc lại tất cả
            shutil.rmtree(self.story_store.dir(story_id) / "clips", ignore_errors=True)
        job_id = uuid.uuid4().hex[:10]
        job = JobState(
            id=job_id,
            kind="story",
            story_id=story_id,
            title=f"[Truyện] {story.title}",
            stremio_type="movie",
            stremio_id=f"story:{story_id}",
            colab_session=f"tm-{job_id}",
            source=source,  # type: ignore[arg-type]
        )
        self.jobs[job_id] = job
        self._save_job_logs_to_disk(job)
        self._spawn(job, lambda: self.execute_story_job(job, story_id))
        return job

    def _update_story_results(self, story_id: str, **fields: Any) -> Story | None:
        """Nạp lại story.json mới nhất và chỉ ghi các trường kết quả (giữ chỉnh sửa của người dùng khi job chạy)."""
        latest = self.story_store.get(story_id)
        if latest is None:
            return None
        for key, value in fields.items():
            setattr(latest, key, value)
        return self.story_store.save(latest)

    async def execute_story_job(self, job: JobState, story_id: str) -> None:
        cfg = self.store.config
        work_dir = Path(cfg.tmp_dir) / f"job_{job.id}"
        work_dir.mkdir(parents=True, exist_ok=True)
        loop = asyncio.get_running_loop()

        def bg(fn: Callable[[], Any]) -> asyncio.Future:
            return loop.run_in_executor(self._executor, fn)

        try:
            self._log(job, "Đang chuẩn bị kịch bản truyện...", status="preparing_sub", progress=5)
            story = self.story_store.get(story_id)
            if story is None:
                raise RuntimeError("Không tìm thấy truyện.")
            sdir = self.story_store.dir(story_id)
            clips_dir = sdir / "clips"
            out_dir = sdir / "out"
            clips_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            cues_all = await bg(lambda: build_cues(story))
            entries = [e for e in cues_all if is_speakable(e[1].speak_text)]
            if not entries:
                raise RuntimeError("Truyện chưa có câu nào để đọc.")
            todo: dict[str, SubtitleCue] = {}  # hash -> cue; câu trùng hệt nhau chỉ đọc 1 lần
            for _line, cue, h in entries:
                if h not in todo and not (clips_dir / f"{h}.wav").is_file():
                    todo[h] = cue
            # Giọng trẻ em là Voice Design: mỗi phiên Colab ra 1 giọng ngẫu nhiên khác. Thiếu 1 câu thì đọc lại
            # mọi câu của giọng đó trong cùng phiên để nhân vật không đổi giọng giữa chừng.
            redo = {c.voice_preset_id for c in todo.values() if c.voice_preset_id in OMNIVOICE_CHILD_VOICES}
            for _line, cue, h in entries:
                if cue.voice_preset_id in redo and h not in todo:
                    todo[h] = cue
            need = sum(1 for _l, _c, h in entries if h in todo)
            self._log(job, f"Cần đọc {need}/{len(entries)} câu (đã có sẵn {len(entries) - need} câu).")

            if todo:
                # shortcut: câu giọng trẻ em xếp vào lô đầu; quá 600 câu trẻ em thì vẫn bị chia 2 phiên (2 giọng)
                items = sorted(todo.items(), key=lambda kv: kv[1].voice_preset_id not in OMNIVOICE_CHILD_VOICES)
                batches = [items[i : i + _STORY_BATCH] for i in range(0, len(items), _STORY_BATCH)]
                runner = self._colab_runner_factory(cfg, work_dir, job.colab_session)
                self._log(job, f"Đang đọc truyện trên Colab ({len(batches)} lô)...", status="running_colab", progress=10)
                for bi, batch in enumerate(batches):
                    tar_path = work_dir / f"story_clips_{bi + 1}.tar"

                    def on_progress(done: int, total: int, bi: int = bi) -> None:
                        if total > 0:
                            job.progress = 10 + int(65 * (bi + min(done, total) / total) / len(batches))
                            job.updated_at = utc_now_iso()

                    fut = bg(
                        lambda batch=batch, tar_path=tar_path, bi=bi, on_progress=on_progress: runner.run_job(
                            mode="audio_only",
                            cues=[cue for _h, cue in batch],
                            voice=None,
                            voice_instruct="",
                            video_url="",
                            expected_video_bytes=0,
                            base_audio_index=-1,
                            base_channels=2,
                            base_lang="vie",
                            output_target=tar_path,
                            log_cb=self._colab_log(job),
                            progress_cb=on_progress,
                            worker_version="v8_vieneu" if getattr(story.settings, "tts_engine", "vieneu_48k") == "vieneu_48k" else "v9_omnivoice",
                            chunk_index=bi + 1,
                            total_chunks=len(batches),
                            output_format="flac",
                            audio_output_format="aac_20",
                            extra_cfg={**_STORY_COLAB_CFG, "tts_engine": getattr(story.settings, "tts_engine", "vieneu_48k")},
                        )
                    )
                    try:
                        res = await asyncio.shield(fut)
                    except asyncio.CancelledError:
                        # Hủy job: giữ _run_slot và work_dir tới khi luồng run_job dừng hẳn (cancel_job đã
                        # gọi colab stop), tránh job kế tiếp mở phiên GPU thứ 2 cùng lúc.
                        await _drain(fut)
                        raise
                    if isinstance(res, dict):
                        save_bank_transcripts((res.get("payload") or {}).get("transcripts"))
                    got = await bg(lambda batch=batch, tar_path=tar_path: extract_story_clips(tar_path, [h for h, _c in batch], clips_dir))
                    tar_path.unlink(missing_ok=True)
                    self._log(job, f"Lô {bi + 1}/{len(batches)}: đã lưu {got}/{len(batch)} clip.", progress=10 + int(65 * (bi + 1) / len(batches)))

            segments: list[tuple[Path | None, int]] = []
            missing_ids: list[int] = []
            for line, _cue, h in entries:
                clip = clips_dir / f"{h}.wav"
                if not clip.is_file():
                    missing_ids.append(line.id)
                segments.append((clip if clip.is_file() else None, line.pause_after_ms))
            if len(missing_ids) == len(entries):
                raise RuntimeError("Không đọc được câu nào trên Colab.")
            if missing_ids:
                shown = ", ".join(str(i) for i in missing_ids[:20]) + (" ..." if len(missing_ids) > 20 else "")
                self._log(job, f"Cảnh báo: {len(missing_ids)} câu chưa đọc được (dòng {shown}), thay bằng khoảng lặng.")

            self._log(job, "Đang ghép giọng đọc và hòa âm...", status="mixing", progress=80)
            story_engine = getattr(story.settings, "tts_engine", "vieneu_48k")
            sample_rate = 48000 if story_engine == "vieneu_48k" else 24000
            voice_wav = out_dir / ("voice_48k.wav" if story_engine == "vieneu_48k" else "voice_24k.wav")
            master = out_dir / "_master.flac"  # sanitize_filename không bao giờ tạo tên bắt đầu bằng "_"
            times = await bg(lambda: story_audio.assemble_voice(segments, voice_wav, sample_rate=sample_rate))
            bgm = next(iter(sorted(sdir.glob("bgm.*"))), None) if story.has_bgm else None
            await bg(lambda: story_audio.master_audio(voice_wav, master, bgm, story.settings.bgm_volume))
            voice_wav.unlink(missing_ok=True)

            self._log(job, "Đang xuất file audio và phụ đề...", status="exporting", progress=88)
            timed = [(line, s, e) for (line, _c, _h), (s, e) in zip(entries, times, strict=True)]
            chapters: list[tuple[str, int, int]] = []
            for ch in sorted({line.chapter for line, _s, _e in timed}):
                spans = [(s, e) for line, s, e in timed if line.chapter == ch]
                name = story.chapters[ch] if 0 <= ch < len(story.chapters) else f"Chương {ch + 1}"
                chapters.append((name, min(s for s, _ in spans), max(e for _, e in spans)))
            safe = ascii_filename(story.title)
            outputs: dict[str, str] = {}
            cover_file = next(iter(sorted(sdir.glob("cover.*"))), None)
            for fmt in dict.fromkeys(story.settings.export_formats):
                target = out_dir / f"{safe}.{fmt}"
                await bg(
                    lambda fmt=fmt, target=target: story_audio.export_audio(
                        master, fmt, target, story.title, chapters, cover_image=cover_file
                    )
                )
                outputs[fmt] = target.name
            srt = await bg(lambda: story_audio.write_story_srt(timed, out_dir / f"{safe}.srt"))
            outputs["srt"] = srt.name
            duration = float(await bg(lambda: story_audio.audio_duration_sec(master)))
            latest = self.story_store.get(story_id)
            for old in (latest.outputs.values() if latest else []):
                if old not in outputs.values() and Path(old).name == old:
                    (out_dir / old).unlink(missing_ok=True)
            self._update_story_results(story_id, outputs=outputs, duration_sec=duration, last_job_id=job.id)

            if story.settings.publish_to_library:
                self._log(job, "Đang đóng gói MKV ảnh bìa vào Kho phim...", status="muxing", progress=94)
                cover = sdir / "cover.jpg"
                if not cover.is_file():
                    cover = sdir / "cover_auto.jpg"
                    await bg(lambda: story_audio.make_cover(story.title, cover))
                lib_dir = Path(cfg.library_dir)
                lib_dir.mkdir(parents=True, exist_ok=True)
                mkv = lib_dir / f"{safe}_story_{story_id}.mkv"
                await bg(lambda: story_audio.mux_story_mkv(cover, master, srt, mkv, story.title))
                item_id = f"story-{story_id}"
                old_item = self.store.get_library_item(item_id)
                if old_item and Path(old_item.file_path) != mkv:
                    Path(old_item.file_path).unlink(missing_ok=True)
                self.store.add_library_item(
                    LibraryItem(
                        id=item_id,
                        kind="story",
                        stremio_type="movie",
                        stremio_id=f"story:{story_id}",
                        title=story.title,
                        poster=f"/stories/{story_id}/cover",
                        filename=mkv.name,
                        file_path=str(mkv),
                        size_bytes=mkv.stat().st_size,
                        duration_sec=duration,
                        pipeline_used="local_mux",
                        mix_mode="story",
                        voice_name="Truyện nói",
                        dub_audio_path="",
                        audio_output_format="aac_20",
                    )
                )
                job.library_item_id = item_id
                self._update_story_results(story_id, library_item_id=item_id)

            self._log(job, f"Hoàn tất! Truyện dài {duration / 60:.1f} phút, đã xuất {', '.join(outputs)}.", status="completed", progress=100)
        except Exception as exc:  # noqa: BLE001 - top-level background job boundary
            msg = re.sub(r"https?://[^\s'\"\]]+", "<link>", str(exc))
            self._log(job, f"Lỗi: {msg}", status="failed")
            job.error = msg
        finally:
            if job.status != "completed" and job.colab_session:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self._stop_colab, job)
            await asyncio.to_thread(shutil.rmtree, work_dir, ignore_errors=True)
            self._save_job_logs_to_disk(job)

    # ------------------------------------------------------------ Tạo giọng từ mô tả (tab 4, spec 13.4)

    def design_dir(self, job_id: str) -> Path:
        if not _DESIGN_JOB_RE.fullmatch(str(job_id or "")):  # chống path traversal
            raise ValueError("Mã job tạo giọng không hợp lệ")
        return Path(self.store.root_dir) / "data" / "voice_design" / job_id

    def _cleanup_design_dirs(self) -> None:
        """Xóa ứng viên cũ hơn 7 ngày (job đang chạy thì giữ)."""
        root = Path(self.store.root_dir) / "data" / "voice_design"
        cutoff = time.time() - DESIGN_KEEP_SEC
        for d in root.iterdir() if root.is_dir() else []:
            job = self.jobs.get(d.name)
            if job is not None and job.status not in ("completed", "failed"):
                continue
            with contextlib.suppress(OSError):
                if d.is_dir() and d.stat().st_mtime < cutoff:
                    shutil.rmtree(d, ignore_errors=True)

    def discard_design(self, job_id: str) -> None:
        """Nút "Bỏ": xóa thư mục ứng viên. ValueError nếu mã sai, RuntimeError nếu job còn chạy."""
        d = self.design_dir(job_id)
        job = self.jobs.get(job_id)
        if job is not None and job.status not in ("completed", "failed"):
            raise RuntimeError("Job tạo giọng còn đang chạy, hãy chờ xong hoặc hủy job.")
        shutil.rmtree(d, ignore_errors=True)

    def read_design(self, job_id: str) -> dict[str, Any] | None:
        try:
            return json.loads((self.design_dir(job_id) / "design.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _write_design(self, job_id: str, design: dict[str, Any]) -> None:
        d = self.design_dir(job_id)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / ".design.json.tmp"
        tmp.write_text(json.dumps(design, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, d / "design.json")

    def start_design_job(self, voices: list[Any], candidates: int, text: str = "", source: str = "web") -> JobState:
        """Job kind="design": sinh `candidates` ứng viên cho mỗi giọng bằng instruct (chung hàng đợi GPU)."""
        from thuyet_minh.colab_worker_v9_omnivoice import (
            DESIGN_REFERENCE_TEXT,
            normalize_for_omnivoice,
        )

        specs = [custom_voices.coerce_spec(v) for v in voices]
        if not 1 <= len(specs) <= 6:
            raise ValueError("Số giọng cần tạo phải từ 1 đến 6.")
        candidates = max(1, min(4, int(candidates)))
        # .txt của giọng giữ lại phải đúng câu worker đọc (worker cũng chuẩn hóa và dùng câu mặc định khi rỗng)
        spoken = normalize_for_omnivoice(str(text or "").strip()[:300]) or DESIGN_REFERENCE_TEXT
        self._cleanup_design_dirs()
        job_id = uuid.uuid4().hex[:10]
        job = JobState(
            id=job_id,
            kind="design",
            title=f"[Tạo giọng] {', '.join(s.name or f'Giọng {i + 1}' for i, s in enumerate(specs))}"[:120],
            stremio_type="movie",
            stremio_id=f"design:{job_id}",
            colab_session=f"tm-{job_id}",
            source=source,  # type: ignore[arg-type]
        )
        design = {
            "job_id": job_id,
            "text": spoken,
            "candidates": candidates,
            "created_at": job.created_at,
            "voices": [
                {"index": v, "name": s.name or f"Giọng {v + 1}", "instruct": custom_voices.build_instruct(s),
                 "spec": s.model_dump(), "candidates": []}
                for v, s in enumerate(specs)
            ],
        }  # fmt: skip
        self._write_design(job_id, design)
        items = [
            {"key": f"v{v['index']}_c{c}", "instruct": v["instruct"], "text": spoken}
            for v in design["voices"]
            for c in range(candidates)
        ]
        self.jobs[job_id] = job
        self._save_job_logs_to_disk(job)
        self._spawn(job, lambda: self.execute_design_job(job, items))
        return job

    async def execute_design_job(self, job: JobState, items: list[dict[str, str]]) -> None:
        cfg = self.store.config
        work_dir = Path(cfg.tmp_dir) / f"job_{job.id}"
        work_dir.mkdir(parents=True, exist_ok=True)
        loop = asyncio.get_running_loop()
        try:
            self._log(job, f"Đang tạo {len(items)} ứng viên giọng trên Colab...", status="running_colab", progress=10)
            runner = self._colab_runner_factory(cfg, work_dir, job.colab_session)
            tar_path = work_dir / "voice_design.tar"

            def on_progress(done: int, total: int) -> None:
                if total > 0:
                    job.progress = 10 + int(75 * min(done, total) / total)
                    job.updated_at = utc_now_iso()

            fut = loop.run_in_executor(
                self._executor,
                lambda: runner.run_job(
                    mode="audio_only",
                    cues=[],
                    voice=None,
                    voice_instruct="",
                    video_url="",
                    expected_video_bytes=0,
                    base_audio_index=-1,
                    base_channels=2,
                    base_lang="vie",
                    output_target=tar_path,
                    log_cb=self._colab_log(job),
                    progress_cb=on_progress,
                    worker_version="v9_omnivoice",
                    output_format="flac",
                    audio_output_format="aac_20",
                    extra_cfg={**_DESIGN_COLAB_CFG, "design_items": items},
                ),
            )
            try:
                res = await asyncio.shield(fut)
            except asyncio.CancelledError:
                await _drain(fut)  # giữ _run_slot tới khi run_job dừng hẳn (như job truyện)
                raise
            if isinstance(res, dict):
                save_bank_transcripts((res.get("payload") or {}).get("transcripts"))
            saved = await loop.run_in_executor(self._executor, lambda: extract_design_clips(tar_path, self.design_dir(job.id)))
            if not saved:
                raise RuntimeError("Colab không tạo được ứng viên giọng nào.")
            design = self.read_design(job.id) or {"voices": []}
            got = {(int(m[1]), int(m[2])) for m in (_DESIGN_WAV_RE.fullmatch(n) for n in saved) if m}
            for v in design["voices"]:
                v["candidates"] = sorted(c for vi, c in got if vi == v["index"])
            self._write_design(job.id, design)
            msg = f"Hoàn tất! Đã tạo {len(got)}/{len(items)} ứng viên, nghe và giữ giọng ưng ý ở tab 4."
            self._log(job, msg, status="completed", progress=100)
        except Exception as exc:  # noqa: BLE001 - top-level background job boundary
            msg = re.sub(r"https?://[^\s'\"\]]+", "<link>", str(exc))
            self._log(job, f"Lỗi: {msg}", status="failed")
            job.error = msg
        finally:
            if job.status != "completed" and job.colab_session:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self._stop_colab, job)
            await asyncio.to_thread(shutil.rmtree, work_dir, ignore_errors=True)
            self._save_job_logs_to_disk(job)

    # ------------------------------------------------------------ Phân vai chạy nền (spec 13.5)

    def start_script_job(self, story_id: str, mode: str, minutes: int = 5, source: str = "web") -> JobState:
        """Job kind="script" (không GPU, không chờ _run_slot, tối đa 1 job cùng lúc).

        KeyError nếu không có truyện, RuntimeError nếu đang có job phân vai khác.
        """
        if mode not in ("llm", "podcast"):
            raise ValueError("Chỉ phân vai nền cho chế độ llm/podcast.")
        story = self.story_store.get(story_id)
        if story is None:
            raise KeyError("Không tìm thấy truyện.")
        if any(j.kind == "script" and j.status not in ("completed", "failed") for j in self.jobs.values()):
            raise RuntimeError("Gemini đang phân vai một truyện khác, hãy chờ xong rồi thử lại.")
        if self.find_active_job(f"story:{story_id}") is not None:  # không đổi kịch bản giữa lúc đang đọc
            raise RuntimeError("Truyện đang có job đọc chạy, hãy chờ xong hoặc hủy job rồi làm lại kịch bản.")
        job_id = uuid.uuid4().hex[:10]
        job = JobState(
            id=job_id,
            kind="script",
            story_id=story_id,
            title=f"[Phân vai] {story.title}",
            stremio_type="movie",
            stremio_id=f"script:{story_id}",
            source=source,  # type: ignore[arg-type]
        )
        self.jobs[job_id] = job
        self.scripting[story_id] = {"job_id": job_id, "done": 0, "total": 0, "message": ""}
        self._save_job_logs_to_disk(job)
        task = asyncio.create_task(self.execute_script_job(job, story_id, mode, minutes))
        self._tasks[job_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job_id, None))
        return job

    async def execute_script_job(self, job: JobState, story_id: str, mode: str, minutes: int = 5) -> None:
        state = self.scripting.setdefault(story_id, {"job_id": job.id, "done": 0, "total": 0, "message": ""})
        try:
            self._log(job, "Đang gửi văn bản cho Gemini phân vai...", status="preparing_sub", progress=2)
            story = self.story_store.get(story_id)
            if story is None:
                raise RuntimeError("Không tìm thấy truyện.")

            def progress(done: int, total: int, msg: str) -> None:
                state.update(done=done, total=total, message=msg)
                pct = 5 + int(90 * done / total) if total else job.progress
                if not msg.startswith("Đã phân vai"):  # khối đọc nhanh / cắt bớt: UI hiện lại khi job xong
                    self._log(job, f"{SCRIPT_NOTE_PREFIX}{msg}")
                self._log(job, f"Khối {done}/{total}: {msg}" if total else msg, progress=pct)

            if mode == "llm":
                from thuyet_minh import story as story_mod

                # Tương thích ngược: nếu llm_script bị monkeypatch trong test cũ
                if llm_script is not story_mod.llm_script and callable(llm_script):
                    result = await llm_script(self.store.config, story.title, story.source_text, story.settings, on_progress=progress)
                else:
                    def agy_progress(msg: str, pct: float) -> None:
                        state.update(message=msg)
                        if not msg.startswith("Đã phân vai"):
                            self._log(job, f"{SCRIPT_NOTE_PREFIX}{msg}")
                        self._log(job, msg, progress=int(pct))

                    target_engine = getattr(story.settings, "tts_engine", "vieneu_48k") or "vieneu_48k"
                    lines, characters = await direct_story_with_agy(
                        story,
                        tts_engine=target_engine,
                        progress_cb=agy_progress,
                        config=self.store.config,
                    )
                    chapters = [name for name, _ in split_chapters(story.source_text, story.title)]
                    result = (characters, lines, chapters)
            else:
                catalog = narrator_voice_catalog()
                male = catalog.get("male", [{"id": "charon"}])[0]["id"]
                female = catalog.get("female", [{"id": "ly"}])[0]["id"]
                result = await podcast_script(
                    self.store.config, story.title, story.source_text, minutes, male, female,
                    settings=story.settings, on_progress=progress,
                )  # fmt: skip
            characters, lines, chapters = result
            if not lines:
                raise RuntimeError("Gemini không tách được câu nào.")
            latest = self.story_store.get(story_id)  # nạp bản mới nhất: người dùng có thể đã đổi tùy chọn
            if latest is None:
                raise RuntimeError("Truyện đã bị xóa trong lúc phân vai.")
            merged = merge_script_characters(latest.characters, characters)
            latest.characters = suggest_voices(merged, latest.settings.narrator_voice)
            latest.lines = lines
            latest.chapters = chapters
            latest.kind = "podcast" if mode == "podcast" else "story"
            self.story_store.save(latest)
            msg = f"Hoàn tất! Kịch bản có {len(lines)} câu, {len(latest.characters)} nhân vật."
            self._log(job, msg, status="completed", progress=100)
        except Exception as exc:  # noqa: BLE001 - top-level background job boundary
            msg = re.sub(r"https?://[^\s'\"\]]+", "<link>", str(exc))
            self._log(job, f"Lỗi: {msg}", status="failed")
            job.error = msg
        finally:
            if self.scripting.get(story_id, {}).get("job_id") == job.id:
                self.scripting.pop(story_id, None)
            self._save_job_logs_to_disk(job)
