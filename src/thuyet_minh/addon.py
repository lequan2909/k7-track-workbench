"""Stremio/Nuvio Addon routes (`Thuyet Minh`) with HTTP 206 Range media streaming."""

from __future__ import annotations

import asyncio
import hashlib
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse

from thuyet_minh.config import LocalStore
from thuyet_minh.languages import normalize_lang_code
from thuyet_minh.media_ffmpeg import require_binary
from thuyet_minh.models import (
    DEFAULT_WORKER_VERSION,
    AppConfig,
    JobCreateRequest,
    StreamCandidate,
)
from thuyet_minh.stremio_client import fetch_meta, fetch_streams

if TYPE_CHECKING:
    from thuyet_minh.jobs import JobManager

_MAX_SOURCES = 15
_STATUS_VI = {
    "queued": "đang chờ lượt",
    "preparing_sub": "chuẩn bị phụ đề",
    "running_colab": "đang đọc thuyết minh",
    "downloading": "đang tải về",
    "muxing": "đang đóng gói",
}


def detect_video_badge(text: str) -> str:
    """Trích xuất huy hiệu định dạng màu sắc đưa lên đầu dòng hiển thị trên TV."""
    t = text.lower()
    has_hdr10p = bool(re.search(r"\bhdr10(\+|plus)\b", t))
    has_hdr = bool(re.search(r"\bhdr(10)?\b", t))
    has_dv = bool(re.search(r"\b(dovi|dv)\b|dolby\s*vision|[\.\-_]dv[\.\-_]", t))
    if has_dv and not (has_hdr or has_hdr10p):
        return "[🚫 PURE DV]"
    if has_dv and has_hdr10p:
        return "[DV + HDR10+]"
    if has_dv and has_hdr:
        return "[DV + HDR]"
    if has_hdr10p:
        return "[HDR10+]"
    if has_hdr:
        return "[HDR]"
    return "[SDR]"


def pick_auto_stream(streams: list[StreamCandidate], resolution: str, max_size_gb: float) -> StreamCandidate | None:
    """Chọn nguồn cho chế độ tự động: bỏ nguồn quá dung lượng; ưu tiên biết dung lượng > đúng độ phân giải > thứ tự AIOStreams."""
    limit = max_size_gb * 1024**3
    fits = [(i, s) for i, s in enumerate(streams) if s.size_bytes <= limit]

    def rank(item: tuple[int, StreamCandidate]) -> tuple[bool, bool, bool, int]:
        i, s = item
        text = f"{s.name} {s.title} {s.filename}".lower()
        has_res = resolution.lower() in text
        badge = detect_video_badge(text)
        is_pure_dv = badge == "[🚫 PURE DV]"
        return (s.size_bytes == 0, is_pure_dv, not has_res, i)

    return min(fits, key=rank, default=(0, None))[1]


def source_token(stream: StreamCandidate) -> str:
    """Mã ngắn định danh 1 nguồn TorBox. Không băm link: link debrid có thể đổi mỗi lần lấy."""
    key = f"{stream.filename}|{stream.size_bytes}|{stream.video_hash}|{stream.name}|{stream.title}"
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def _source_label(s: StreamCandidate) -> str:
    size = f"{s.size_bytes / 1024**3:.1f} GB" if s.size_bytes else "? GB"
    head = (s.name or "").replace("\n", " ").strip()
    badge = detect_video_badge(f"{s.name} {s.title} {s.filename}")
    return f"{badge} {head} | {size}\n{s.filename or (s.title.splitlines()[0] if s.title else '')}".strip()


_PREFIXED_META_SOURCES = {"kitsu", "mal", "anilist", "anidb", "tmdb", "tvdb", "imdb"}


def base_meta_id(media_type: str, item_id: str) -> str:
    """ID phim gốc để tra meta: bỏ ':mùa:tập' hoặc ':tập' của series (giữ tiền tố tmdb:/kitsu:)."""
    parts = item_id.split(":")
    if media_type != "series":
        return item_id
    if len(parts) >= 2 and parts[0].lower() in _PREFIXED_META_SOURCES:
        return ":".join(parts[:2])
    if len(parts) >= 3:
        return ":".join(parts[:-2])
    return item_id


def extract_season_episode(stremio_id: str) -> tuple[int, int]:
    """Tách (season, episode) chuẩn hóa cho cả định dạng tt:S:E, kitsu:id:E và tmdb:id:S:E."""
    parts = stremio_id.split(":")
    if len(parts) >= 4 and parts[0].lower() in _PREFIXED_META_SOURCES:
        return (
            int(parts[2]) if parts[2].isdigit() else 1,
            int(parts[3]) if parts[3].isdigit() else 1,
        )
    if len(parts) == 3 and parts[0].lower() in _PREFIXED_META_SOURCES:
        return (1, int(parts[2]) if parts[2].isdigit() else 1)
    return (
        int(parts[1]) if len(parts) >= 3 and parts[1].isdigit() else 1,
        int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1,
    )


def build_auto_job_request(
    cfg: AppConfig, media_type: str, item_id: str, meta: dict, stream: StreamCandidate
) -> JobCreateRequest:
    """Job tạo từ Nuvio: phụ đề, track âm thanh, sub nhúng do pipeline tự chọn; giọng lấy từ cài đặt Addon."""
    imdb_id = str(meta.get("resolved_imdb_id") or "")
    base_id = base_meta_id(media_type, item_id)
    alt_ids: list[str] = []
    if imdb_id and base_id != imdb_id:
        if media_type == "movie":
            alt_ids.append(base_id)
        elif media_type == "series":
            s_num, e_num = extract_season_episode(item_id)
            alt_ids.append(f"{imdb_id}:{s_num}:{e_num}")
    target_lang = normalize_lang_code(getattr(cfg, "addon_target_lang", "vi"))
    worker_ver = "v10_qwen3" if target_lang != "vi" else DEFAULT_WORKER_VERSION
    return JobCreateRequest(
        stremio_type=media_type,  # type: ignore[arg-type]
        stremio_id=item_id,
        imdb_id=imdb_id,
        alt_ids=alt_ids,
        title=str(meta.get("name") or item_id),
        poster=str(meta.get("poster") or ""),
        video_url=stream.url,
        video_size_bytes=stream.size_bytes,
        video_filename=stream.filename,
        video_hash=stream.video_hash,
        target_lang=target_lang,
        ducking_volume=cfg.addon_ducking_volume,
        audio_output_format=cfg.addon_audio_output_format,
        gpu_backend=cfg.addon_gpu_backend,
        narration_mode=cfg.addon_narration_mode,
        clone_min_lines=getattr(cfg, "addon_clone_min_lines", 12),
        clone_max_actors=getattr(cfg, "addon_clone_max_actors", 6),
        clone_temperature=getattr(cfg, "addon_clone_temperature", 0.70),
        narrator_male=cfg.addon_narrator_male,
        narrator_female=cfg.addon_narrator_female,
        narrator_single=cfg.addon_narrator_single,
        worker_version=worker_ver,
    )


def _notice_video(store: LocalStore) -> Path:
    """Video 6s báo đã nhận yêu cầu (H.264 + AAC để Tizen phát được). Tạo 1 lần rồi dùng lại."""
    out = Path(store.config.tmp_dir) / "addon_notice.mp4"
    if out.is_file() and out.stat().st_size > 0:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part.mp4")  # ghi xong mới đổi tên: 2 request cùng lúc không làm hỏng file
    lines = ["Đã nhận yêu cầu thuyết minh", "Quay lại trang phim để xem tiến độ"]
    text = ",".join(
        f"drawtext=font=DejaVu Sans:text={t.replace(' ', chr(92) + ' ')}:fontcolor=white:fontsize=44"
        f":x=(w-text_w)/2:y=(h/2)+{(i - 1) * 70}"
        for i, t in enumerate(lines)
    )
    base = [require_binary("ffmpeg"), "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=1280x720:d=6:r=25",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "6"]
    tail = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(part)]
    if subprocess.run([*base, "-vf", text, *tail], check=False).returncode != 0:
        subprocess.run([*base, *tail], check=True)  # ffmpeg thiếu font/drawtext: video đen không chữ
    part.replace(out)
    return out


def _display_name(item, series_name: str) -> str:
    return f"[Truyện Nói] {item.title}" if item.kind == "story" else f"[Thuyết Minh] {series_name}"


def _abs_poster(poster: str, base_url: str) -> str:
    """Ảnh bìa truyện lưu dạng đường dẫn tương đối (/stories/<id>/cover): TV cần link đầy đủ."""
    return f"{base_url}{poster}" if poster.startswith("/") else poster


def build_addon_router(store: LocalStore, job_manager: JobManager | None = None) -> APIRouter:
    """Create APIRouter implementing Stremio/Nuvio Addon protocol + HTTP Range playback."""
    router = APIRouter()
    pending: set[str] = set()  # đang lấy meta/nguồn: player gửi nhiều request Range cùng lúc
    source_cache: dict[str, dict[str, StreamCandidate]] = {}  # item_id -> {mã nguồn: nguồn TorBox đã liệt kê}
    meta_imdb_cache: dict[str, str] = {}  # base_meta_id -> resolved_imdb_id (đối chiếu 2 chiều Kitsu/TMDB <-> IMDb)

    @router.get("/manifest.json")
    async def manifest():
        return {
            "id": "com.local.thuyetminh",
            "version": "0.2.0",  # tăng khi đổi catalog để TV nạp lại manifest
            "name": "Thuyet Minh",
            "description": "Kho phim thuyet minh tieng Viet (VieNeu-TTS 48kHz) phat qua mang LAN cho Nuvio Tizen",
            "resources": [
                {"name": "catalog", "types": ["movie", "series"]},
                {"name": "meta", "types": ["movie", "series"], "idPrefixes": ["thuyetminh:"]},
                {"name": "stream", "types": ["movie", "series"]},
            ],
            "types": ["movie", "series"],
            "catalogs": [
                {
                    "type": "movie",
                    "id": "thuyetminh_movies",
                    "name": "Thuyet Minh (Phim Le)",
                },
                {
                    "type": "series",
                    "id": "thuyetminh_series",
                    "name": "Thuyet Minh (Phim Bo)",
                },
                {
                    "type": "movie",
                    "id": "thuyetminh_stories",
                    "name": "Truyện Nói",
                },
            ],
            "behaviorHints": {"configurable": False},
        }

    @router.get("/catalog/{media_type}/{catalog_id}.json")
    @router.get("/catalog/{media_type}/{catalog_id}/{extra}.json")
    async def catalog(media_type: str, catalog_id: str, request: Request, extra: str = ""):
        base_url = store.get_addon_base_url(request.headers.get("host"))
        want_story = catalog_id == "thuyetminh_stories"
        items = [
            it for it in store.list_library()
            if it.stremio_type == media_type and (it.kind == "story") == want_story
        ]
        if extra and "search=" in extra:
            for part in extra.split("&"):
                if part.startswith("search="):
                    q = part.split("=", 1)[1].lower()
                    items = [it for it in items if q in it.title.lower()]

        by_base: dict[str, list] = {}
        for it in items:
            base_id = (it.imdb_id if media_type == "series" and it.imdb_id else "") or base_meta_id(
                media_type, it.stremio_id
            )
            by_base.setdefault(base_id, []).append(it)

        metas = []
        for base_id, group in by_base.items():
            first = group[0]
            poster = next((it.poster for it in group if it.poster), "")
            series_name = first.title.split(" - S")[0] if media_type == "series" else first.title
            metas.append(
                {
                    "id": f"thuyetminh:{base_id}",
                    "type": media_type,
                    "name": _display_name(first, series_name),
                    "poster": _abs_poster(poster, base_url),
                }
            )
        return {"metas": metas}

    @router.get("/meta/{media_type}/{item_id}.json")
    async def meta(media_type: str, item_id: str, request: Request):
        clean_id = item_id.removeprefix("thuyetminh:")
        items = store.find_library_by_stremio_id(clean_id)
        if not items and media_type == "series":
            prefix = f"{clean_id}:"
            direct = [
                it
                for it in store.list_library()
                if it.stremio_id.startswith(prefix)
                or (it.imdb_id and it.imdb_id == clean_id)
            ]
            imdb_group = next((it.imdb_id for it in direct if it.imdb_id), "")
            if imdb_group:
                items = [
                    it
                    for it in store.list_library()
                    if it.stremio_type == "series"
                    and (it.imdb_id == imdb_group or it.stremio_id.startswith(prefix))
                ]
            else:
                items = direct
        if not items:
            raise HTTPException(status_code=404, detail="Khong tim thay phim trong Kho phim")
        first = items[0]
        poster = next((it.poster for it in items if it.poster), "")
        series_name = first.title.split(" - S")[0] if media_type == "series" else first.title
        result: dict = {
            "id": item_id,
            "type": media_type,
            "name": _display_name(first, series_name),
            "poster": _abs_poster(poster, store.get_addon_base_url(request.headers.get("host"))),
        }
        if media_type == "series":
            videos = []
            for it in items:
                season, ep = extract_season_episode(it.stremio_id)
                videos.append(
                    {
                        "id": it.stremio_id,
                        "title": it.title,
                        "season": season,
                        "episode": ep,
                    }
                )
            videos.sort(key=lambda v: (v["season"], v["episode"]))
            result["videos"] = videos
        return {"meta": result}

    async def _resolve_cross_id_matches(media_type: str, item_id: str) -> list:
        """Khớp 2 chiều giữa Kitsu/TMDB <-> IMDb cho phim đã lưu trong Kho phim."""
        if item_id.startswith("thuyetminh:"):
            return []
        lib_same_type = [it for it in store.list_library() if it.stremio_type == media_type and it.imdb_id]
        if not lib_same_type:
            return []

        base_id = base_meta_id(media_type, item_id)
        resolved_imdb = ""
        if base_id.startswith("tt"):
            resolved_imdb = base_id
        else:
            resolved_imdb = meta_imdb_cache.get(base_id, "")
            if not resolved_imdb and store.config.aiometadata_url.strip():
                try:
                    meta_obj = await asyncio.wait_for(
                        fetch_meta(store.config.aiometadata_url, media_type, base_id), timeout=4
                    )
                    resolved_imdb = str(meta_obj.get("resolved_imdb_id") or "")
                    if resolved_imdb:
                        if len(meta_imdb_cache) >= 500:
                            meta_imdb_cache.pop(next(iter(meta_imdb_cache)))
                        meta_imdb_cache[base_id] = resolved_imdb
                except Exception:  # noqa: BLE001
                    resolved_imdb = ""
        if not resolved_imdb:
            return []

        if media_type == "movie":
            return [it for it in lib_same_type if it.imdb_id == resolved_imdb]
        target_se = extract_season_episode(item_id)
        return [
            it
            for it in lib_same_type
            if it.imdb_id == resolved_imdb and extract_season_episode(it.stremio_id) == target_se
        ]

    @router.get("/stream/{media_type}/{item_id}.json")
    async def stream(media_type: str, item_id: str, request: Request):
        base_url = store.get_addon_base_url(request.headers.get("host"))
        matches = [
            it
            for it in store.find_library_by_stremio_id(item_id)
            if it.stremio_type == media_type
        ]
        if not matches:
            matches = await _resolve_cross_id_matches(media_type, item_id)
        print(f"[Addon] /stream/{media_type}/{item_id}.json -> {len(matches)} match(es)", flush=True)
        streams = []
        triggers = await _trigger_streams(media_type, item_id, base_url) if not matches else []
        for it in matches:
            size_gb = it.size_bytes / (1024**3)
            lang_code = normalize_lang_code(getattr(it, "target_lang", "vi")).upper()
            is_vi = lang_code == "VI"
            tag_prefix = "[VI Thuyet Minh]" if is_vi else f"[{lang_code} Dub]"
            streams.append(
                {
                    "name": f"Thuyet Minh\n{lang_code}",
                    "title": (
                        f"{tag_prefix} {it.title}\n"
                        f"Audio: {lang_code} | {it.voice_name} | {it.mix_mode} | {size_gb:.2f} GB"
                    ),
                    "url": f"{base_url}/media/{it.id}",
                    "behaviorHints": {
                        "notWebReady": False,
                        "filename": it.filename,
                        "videoSize": it.size_bytes,
                    },
                }
            )
        return {"streams": [*streams, *triggers]}

    def _trigger_entry(media_type: str, item_id: str, base_url: str, title: str, src: str = "") -> dict:
        return {
            "name": "Thuyet Minh\nTao moi",
            "title": title,
            "url": f"{base_url}/trigger/{media_type}/{quote(item_id, safe=':')}" + (f"?src={src}" if src else ""),
            # Nhóm riêng để Nuvio không tự chọn dòng này khi phát tập kế tiếp
            "behaviorHints": {"notWebReady": False, "bingeGroup": "thuyetminh-trigger"},
        }

    async def _trigger_streams(media_type: str, item_id: str, base_url: str) -> list[dict]:
        """Mỗi nguồn TorBox thành 1 link tạo thuyết minh (như danh sách nguồn trên web); đang chạy thì chỉ hiện tiến độ."""
        cfg = store.config
        if job_manager is None or not cfg.addon_trigger_enabled or item_id.startswith("thuyetminh:"):
            return []
        active = job_manager.find_active_job(item_id)
        if active is not None:
            status = _STATUS_VI.get(active.status, active.status)
            return [_trigger_entry(media_type, item_id, base_url, f"⏳ Đang thuyết minh {active.progress}% ({status})")]
        jobs = [j for j in job_manager.list_jobs() if j.stremio_id == item_id]
        note = f"\n⚠️ Lần trước lỗi: {jobs[0].error[:60]}" if jobs and jobs[0].status == "failed" else ""
        try:
            sources = await asyncio.wait_for(fetch_streams(cfg.aiostreams_url, media_type, item_id), timeout=8)
        except Exception as exc:  # noqa: BLE001
            print(f"[Addon] /stream {item_id}: không lấy được nguồn TorBox ({exc}), chỉ hiện nút tự chọn", flush=True)
            sources = []
        best = pick_auto_stream(sources, cfg.addon_resolution, cfg.addon_max_size_gb)
        entries = [_trigger_entry(media_type, item_id, base_url, f"🎙 Tạo thuyết minh (tự chọn nguồn){note}")]
        # Nguồn tự chọn lên đầu danh sách, sau đó theo thứ tự AIOStreams
        listed = sorted(sources, key=lambda x: x is not best)[:_MAX_SOURCES]
        source_cache.pop(item_id, None)
        source_cache[item_id] = {source_token(s): s for s in listed}  # theo từng tập: mã của tập này không dùng được cho tập khác
        while len(source_cache) > 100:
            source_cache.pop(next(iter(source_cache)))
        for s in listed:
            star = "⭐ " if s is best else ""
            entries.append(_trigger_entry(media_type, item_id, base_url, f"🎙 {star}Tạo TM: {_source_label(s)}", source_token(s)))
        return entries

    @router.api_route("/trigger/{media_type}/{item_id}", methods=["GET", "HEAD"])
    async def trigger(media_type: str, item_id: str, request: Request, src: str = ""):
        cfg = store.config
        if job_manager is None or not cfg.addon_trigger_enabled or media_type not in ("movie", "series"):
            raise HTTPException(status_code=404, detail="Chế độ tạo thuyết minh từ Nuvio đang tắt.")
        busy = item_id in pending or job_manager.find_active_job(item_id) is not None
        # HEAD chỉ là player dò header: không tạo job
        if request.method == "GET" and not busy and not store.find_library_by_stremio_id(item_id):
            pending.add(item_id)
            try:
                meta = await fetch_meta(cfg.aiometadata_url, media_type, base_meta_id(media_type, item_id))
                chosen = source_cache.get(item_id, {}).get(src)
                streams = [chosen] if chosen else await fetch_streams(cfg.aiostreams_url, media_type, item_id)
            except Exception as exc:
                print(f"[Addon] /trigger {item_id}: lỗi lấy meta/nguồn: {exc}", flush=True)
                raise HTTPException(status_code=502, detail="Không lấy được thông tin phim hoặc nguồn TorBox.") from exc
            finally:
                pending.discard(item_id)
            picked = next((s for s in streams if src and source_token(s) == src), None)
            if src and picked is None:
                # Không tự chọn thay nguồn bạn đã chọn: báo lỗi để mở lại trang phim
                print(f"[Addon] /trigger {item_id}: nguồn đã chọn không còn trên AIOStreams", flush=True)
                raise HTTPException(status_code=410, detail="Nguồn đã chọn không còn, mở lại trang phim.")
            stream = picked or pick_auto_stream(streams, cfg.addon_resolution, cfg.addon_max_size_gb)
            if stream is None:
                print(f"[Addon] /trigger {item_id}: không có nguồn TorBox nào", flush=True)
                raise HTTPException(status_code=404, detail="Không tìm thấy nguồn video TorBox.")
            job = job_manager.start_job(build_auto_job_request(cfg, media_type, item_id, meta, stream), source="nuvio")
            print(f"[Addon] /trigger {item_id} -> job {job.id} ({stream.filename or stream.name})", flush=True)
        return FileResponse(await asyncio.to_thread(_notice_video, store), media_type="video/mp4")

    def _iter_file_range(path: Path, start: int, length: int, chunk_size: int = 1024 * 1024) -> Iterator[bytes]:
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                data = f.read(min(chunk_size, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    @router.api_route("/media/{library_id}", methods=["GET", "HEAD"])
    async def media_stream(library_id: str, request: Request):
        item = store.get_library_item(library_id)
        if not item:
            raise HTTPException(status_code=404, detail="Khong tim thay file")
        path = Path(item.file_path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="File khong ton tai tren o cung")

        file_size = path.stat().st_size
        media_type = "video/mp4" if path.suffix.lower() == ".mp4" else "video/x-matroska"
        range_header = request.headers.get("range")

        start = 0
        end = file_size - 1
        status_code = 200

        if range_header and range_header.startswith("bytes="):
            spec = range_header.replace("bytes=", "").split(",")[0].strip()
            s_part, e_part = spec.split("-", 1)
            try:
                if s_part:
                    start = int(s_part)
                    end = int(e_part) if e_part else file_size - 1
                else:
                    # Suffix byte range: bytes=-500
                    suffix_len = int(e_part)
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
            except ValueError as exc:
                raise HTTPException(status_code=416, detail="Invalid Range header") from exc

            if start >= file_size or start > end:
                return Response(
                    status_code=416,
                    headers={"Content-Range": f"bytes */{file_size}"},
                )
            end = min(end, file_size - 1)
            status_code = 206

        length = end - start + 1
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(length),
            "Content-Type": media_type,
        }
        if status_code == 206:
            headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"

        if request.method == "HEAD":
            return Response(status_code=status_code, headers=headers)

        return StreamingResponse(
            _iter_file_range(path, start, length),
            status_code=status_code,
            headers=headers,
            media_type=media_type,
        )

    return router
