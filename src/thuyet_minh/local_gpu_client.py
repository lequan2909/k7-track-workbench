"""HTTP client gọi sang Local PC GPU Worker (ví dụ PC Worker chạy GTX 1080 trên mạng LAN)."""

from __future__ import annotations

import base64
import contextlib
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from thuyet_minh.models import SubtitleCue
from thuyet_minh.srt_utils import normalize_for_vieneu

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_NATIVE_VIENEU_VOICES: frozenset[str] = frozenset(
    {
        "Hải Đăng",
        "Xuân Vĩnh",
        "Quốc Tuấn",
        "Minh Đức",
        "Thanh Bình",
        "Thái Sơn",
        "Đức Trí",
        "Thiện Minh",
        "Phạm Tuyên",
        "Thiền Tâm Đức",
        "Adam",
        "Adam bựa",
        "Trúc Ly",
        "Ngọc Huyền",
        "Mỹ Duyên",
        "Đoan Trang",
        "Quỳnh Anh",
        "Ngọc Linh",
        "Kim Thanh",
        "Thùy Dung",
        "Mai Anh",
        "Bình",
        "Tuyên",
        "Vĩnh",
        "Đoan",
        "Ly",
        "Ngọc",
    }
)


def _find_ref_voice_wav(vid: str, search_dirs: list[Path]) -> Path | None:
    """Tìm file WAV mẫu 48kHz trên server Linux cho các giọng ngoài 23 giọng native (Bé Trai, Bé Gái, custom)."""
    clean = (vid or "").strip()
    if not clean or clean in _NATIVE_VIENEU_VOICES:
        return None
    # Chặn path traversal
    if "/" in clean or "\\" in clean or ".." in clean:
        return None
    for base in search_dirs:
        for cand in (
            base / f"{clean}.wav",
            base / clean / "normal.wav",
        ):
            if cand.is_file() and cand.stat().st_size > 1000:
                return cand
    return None


def collect_ref_voices_b64(
    cues: list[SubtitleCue],
    search_dirs: list[Path] | None = None,
    extra_dirs: list[Path] | None = None,
) -> dict[str, str]:
    """Đóng gói base64 các file WAV mẫu cần dùng (trẻ em / custom / actor_clones) để gửi kèm sang PC Local Worker."""
    base_dirs = search_dirs or [
        _PROJECT_ROOT / "voices" / "dynamic_bank_48k",
        _PROJECT_ROOT / "voices",
        _PROJECT_ROOT / "data" / "voices",
    ]
    dirs = [*(extra_dirs or []), *base_dirs]
    needed: set[str] = set()
    for c in cues:
        vid = (getattr(c, "voice_preset_id", "") or getattr(c, "voice_actor", "") or "").strip()
        if vid and vid not in _NATIVE_VIENEU_VOICES:
            needed.add(vid)
    out: dict[str, str] = {}
    for vid in sorted(needed):
        wav_path = _find_ref_voice_wav(vid, dirs)
        if wav_path is not None:
            out[vid] = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    return out


def normalize_worker_url(url: str) -> str:
    return (url or "").strip().rstrip("/")


def check_local_gpu_worker(url: str, timeout: float = 2.5) -> dict[str, Any]:
    """Kiểm tra nhanh trạng thái PC Worker (/health). Không ném ngoại lệ, trả online=False khi offline."""
    base = normalize_worker_url(url)
    if not base:
        return {"online": False, "configured": False, "error": "Chưa cấu hình Local GPU Worker URL."}
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{base}/health")
            resp.raise_for_status()
            data = resp.json()
            return {"online": bool(data.get("ok")), "configured": True, **data}
    except Exception as exc:  # noqa: BLE001
        return {"online": False, "configured": True, "error": str(exc)}


@contextlib.contextmanager
def _poll_worker_progress(
    base_url: str,
    *,
    log_cb: Callable[[str], None] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    interval_sec: float = 5.0,
):
    """Luồng phụ siêu nhẹ poll /health mỗi 5 giây trong lúc PC GPU đang chạy, dừng ngay khi xong."""
    if log_cb is None and progress_cb is None:
        yield
        return

    stop_event = threading.Event()

    def _loop() -> None:
        last_seq = 0
        last_done = 0
        with httpx.Client(timeout=3.0) as client:
            while not stop_event.wait(interval_sec):
                try:
                    resp = client.get(f"{base_url}/health")
                    if resp.status_code != 200:
                        continue
                    data = resp.json()
                except Exception:  # noqa: BLE001, S112
                    continue

                if not data.get("busy"):
                    continue

                done = int(data.get("progress_done") or 0)
                total = int(data.get("progress_total") or 0)
                if progress_cb and total > 0 and done > last_done:
                    last_done = done
                    with contextlib.suppress(Exception):
                        progress_cb(done, total)

                if log_cb:
                    gpu_suffix = ""
                    if data.get("gpu_available"):
                        util = int(data.get("gpu_util_pct") or 0)
                        used_gb = int(data.get("vram_used_mb") or 0) / 1024.0
                        total_gb = int(data.get("vram_total_mb") or 0) / 1024.0
                        if total_gb > 0:
                            gpu_suffix = f" · GPU {util}% · VRAM {used_gb:.1f}/{total_gb:.0f} GB"
                    recent = data.get("recent_logs") or []
                    for item in recent:
                        if not isinstance(item, list | tuple) or len(item) != 2:
                            continue
                        seq, msg = int(item[0]), str(item[1])
                        if seq <= last_seq:
                            continue
                        last_seq = seq
                        suffix = gpu_suffix if "Đã đọc " in msg else ""
                        with contextlib.suppress(Exception):
                            log_cb(f"🖥️ [PC Local] {msg}{suffix}")

    t = threading.Thread(target=_loop, daemon=True, name="pc-gpu-progress")
    t.start()
    try:
        yield
    finally:
        stop_event.set()
        t.join(timeout=1.5)


def run_pyannote_on_local_pc(
    url: str,
    center_wav: Path,
    hf_token: str,
    timeout: float = 1200.0,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Gửi track thoại Center 16 kHz sang PC Worker chạy pyannote/speaker-diarization-3.1."""
    base = normalize_worker_url(url)
    if not base:
        raise ValueError("Chưa cấu hình Local GPU Worker URL.")
    with (
        _poll_worker_progress(base, log_cb=log_cb, interval_sec=5.0),
        httpx.Client(timeout=timeout) as client,
    ):
        with center_wav.open("rb") as f:
            resp = client.post(
                f"{base}/api/pyannote",
                files={"audio": (center_wav.name, f, "audio/wav")},
                data={"hf_token": hf_token.strip()},
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"PC Worker /api/pyannote lỗi {resp.status_code}: {resp.text[:300]}")
        return resp.json()


def run_vieneu_v8_on_local_pc(
    url: str,
    cues: list[SubtitleCue],
    total_ms: int,
    output_flac: Path,
    timeout: float = 2400.0,
    log_cb: Callable[[str], None] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    extra_voice_dirs: list[Path] | None = None,
    clone_temperature: float = 0.70,
) -> Path:
    """Gửi kịch bản sang PC Worker tổng hợp VieNeu-TTS v3 Turbo 48 kHz và lưu FLAC về máy chủ."""
    base = normalize_worker_url(url)
    if not base:
        raise ValueError("Chưa cấu hình Local GPU Worker URL.")

    ref_voices = collect_ref_voices_b64(cues, extra_dirs=extra_voice_dirs)
    payload = {
        "total_ms": int(total_ms),
        "clone_temperature": max(0.40, min(1.0, float(clone_temperature))),
        "ref_voices": ref_voices,
        "cues": [
            {
                "index": c.index,
                "start_ms": c.start_ms,
                "end_ms": c.end_ms,
                "text": normalize_for_vieneu(getattr(c, "speak_text", "") or c.text),
                "character": getattr(c, "character", ""),
                "gender": getattr(c, "gender", ""),
                "voice_preset_id": getattr(c, "voice_preset_id", ""),
                "voice_actor": getattr(c, "voice_actor", "") or getattr(c, "voice_preset_id", ""),
                "slot_max_ms": getattr(c, "slot_max_ms", None),
                "speed": getattr(c, "speed", None),
                "tension": float(getattr(c, "tension", 0.5) or 0.5),
                "nonverbal_cue": getattr(c, "nonverbal_cue", None),
            }
            for c in cues
        ],
    }

    output_flac.parent.mkdir(parents=True, exist_ok=True)
    with (
        _poll_worker_progress(base, log_cb=log_cb, progress_cb=progress_cb, interval_sec=5.0),
        httpx.Client(timeout=timeout) as client,
        client.stream(
            "POST",
            f"{base}/api/tts-v8",
            json=payload,
        ) as resp,
    ):
        if resp.status_code >= 400:
            body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"PC Worker /api/tts-v8 lỗi {resp.status_code}: {body[:300]}")
        with output_flac.open("wb") as out_f:
            for chunk in resp.iter_bytes(chunk_size=65536):
                out_f.write(chunk)
    return output_flac
