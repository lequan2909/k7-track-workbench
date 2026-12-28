"""Nuvio Dub - Local PC GPU Worker (Windows 11 / Linux).

Thiết kế Subprocess Isolation đảm bảo:
- Process server chính KHÔNG import torch/CUDA/AI model -> khi idle chỉ tốn ~45 MB RAM, 0 MB VRAM, 0% CPU.
- Mỗi tác vụ GPU (/api/pyannote, /api/tts-v8) chạy trong subprocess riêng biệt; ngay khi xong, hệ điều hành
  thu hồi 100% RAM và 100% VRAM về 0 MB, không bao giờ gây rò rỉ bộ nhớ hay làm nặng máy Windows 11.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

APP_DIR = Path(__file__).resolve().parent
PYTHON_BIN = sys.executable
_IS_WIN = platform.system() == "Windows"
_CREATE_NO_WINDOW = 0x08000000 if _IS_WIN else 0

# Khi chạy ngầm bằng pythonw.exe trên Windows, sys.stdout/sys.stderr là None -> chuyển hướng ra file log
if sys.stdout is None:
    sys.stdout = open(APP_DIR / "worker.out.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
if sys.stderr is None:
    sys.stderr = open(APP_DIR / "worker.err.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115

app = FastAPI(title="Nuvio Dub Local PC GPU Worker", version="1.1.0")
_gpu_lock = asyncio.Lock()
_busy_task: str = ""
_busy_since: float = 0.0
_progress_done: int = 0
_progress_total: int = 0
_last_log: str = ""
_log_seq: int = 0
_recent_logs: deque[tuple[int, str]] = deque(maxlen=30)

_smi_cache_ts: float = 0.0
_smi_cache_data: dict[str, Any] = {"gpu_available": False}
_PROGRESS_RE = re.compile(r"^\[PROGRESS\]\s*(\d+)\s*/\s*(\d+)\s*\|\s*(.+)$")


def _push_log(line: str) -> None:
    global _last_log, _log_seq
    text = line.strip()
    if not text:
        return
    _log_seq += 1
    _last_log = text
    _recent_logs.append((_log_seq, text))


def _reset_task_progress(task_name: str) -> None:
    global _busy_task, _busy_since, _progress_done, _progress_total, _last_log
    _busy_task = task_name
    _busy_since = time.time()
    _progress_done = 0
    _progress_total = 0
    _last_log = ""
    _recent_logs.clear()


def _query_nvidia_smi() -> dict[str, Any]:
    """Đọc nhanh thông tin GPU qua nvidia-smi có cache 3 giây (không nạp CUDA driver vào Python)."""
    global _smi_cache_ts, _smi_cache_data
    now = time.monotonic()
    if now - _smi_cache_ts < 3.0:
        return dict(_smi_cache_data)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
            creationflags=_CREATE_NO_WINDOW,
        ).strip()
        if not out:
            data: dict[str, Any] = {"gpu_available": False}
        else:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            data = {
                "gpu_available": True,
                "gpu_name": parts[0] if len(parts) > 0 else "NVIDIA GPU",
                "vram_total_mb": int(float(parts[1])) if len(parts) > 1 else 0,
                "vram_used_mb": int(float(parts[2])) if len(parts) > 2 else 0,
                "vram_free_mb": int(float(parts[3])) if len(parts) > 3 else 0,
                "gpu_util_pct": int(float(parts[4])) if len(parts) > 4 else 0,
            }
    except Exception:  # noqa: BLE001
        data = {"gpu_available": False}
    _smi_cache_ts = now
    _smi_cache_data = data
    return dict(data)


@app.get("/health")
async def health():
    gpu = await asyncio.to_thread(_query_nvidia_smi)
    busy = _gpu_lock.locked()
    return {
        "ok": True,
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()}",
        "busy": busy,
        "busy_task": _busy_task if busy else "",
        "busy_seconds": round(time.time() - _busy_since, 1) if busy else 0.0,
        "progress_done": _progress_done if busy else 0,
        "progress_total": _progress_total if busy else 0,
        "last_log": _last_log if busy else "",
        "recent_logs": list(_recent_logs) if busy else [],
        **gpu,
    }


async def _run_isolated_worker(
    script_name: str,
    args: list[str],
    env_extra: dict[str, str] | None = None,
    timeout: float = 1800.0,
) -> tuple[int, str]:
    """Chạy worker trong subprocess cô lập, đọc từng dòng log real-time để cập nhật /health."""
    script_path = APP_DIR / script_name
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    if env_extra:
        env.update(env_extra)

    # Dùng python.exe (không phải pythonw.exe) kèm CREATE_NO_WINDOW để pipe stdout hoạt động chuẩn trên Windows
    py_exe = Path(PYTHON_BIN)
    if _IS_WIN and py_exe.name.lower() == "pythonw.exe":
        alt = py_exe.with_name("python.exe")
        if alt.is_file():
            py_exe = alt

    proc = await asyncio.create_subprocess_exec(
        str(py_exe),
        str(script_path),
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=str(APP_DIR),
        env=env,
        creationflags=_CREATE_NO_WINDOW,
    )

    tail_lines: deque[str] = deque(maxlen=60)

    async def _read_stream() -> None:
        global _progress_done, _progress_total
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            tail_lines.append(line)
            m = _PROGRESS_RE.match(line)
            if m:
                _progress_done = int(m.group(1))
                _progress_total = int(m.group(2))
                _push_log(m.group(3))
            elif line.startswith(("[pc_vieneu]", "[pc_pyannote]")):
                _push_log(line)

    try:
        await asyncio.wait_for(asyncio.gather(_read_stream(), proc.wait()), timeout=timeout)
    except (asyncio.CancelledError, TimeoutError):
        proc.kill()
        await proc.wait()
        raise

    return int(proc.returncode or 0), "\n".join(tail_lines)


@app.post("/api/pyannote")
async def api_pyannote(
    audio: Annotated[UploadFile, File(...)],
    hf_token: Annotated[str, Form(...)],
):
    """Nhận file audio 16 kHz mono, chạy pyannote/speaker-diarization-3.1 trong subprocess cô lập."""
    global _busy_task
    if not hf_token.strip():
        raise HTTPException(status_code=400, detail="Thiếu hf_token.")

    td = Path(tempfile.mkdtemp(prefix="pcw_pyannote_"))
    try:
        in_wav = td / "center_16k.wav"
        out_json = td / "diarization.json"
        in_wav.write_bytes(await audio.read())

        async with _gpu_lock:
            _reset_task_progress("pyannote_3.1")
            _push_log("[pc_pyannote] Đang khởi chạy Pyannote 3.1 trên GPU Local...")
            rc, out = await _run_isolated_worker(
                "worker_pyannote.py",
                [str(in_wav), str(out_json)],
                env_extra={"HF_TOKEN": hf_token.strip()},
                timeout=1200.0,
            )
            _busy_task = ""

        if rc != 0 or not out_json.is_file():
            detail = (out or "worker_pyannote thất bại")[-600:]
            raise HTTPException(status_code=500, detail=f"Pyannote worker lỗi (code {rc}): {detail}")
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(td, ignore_errors=True)


@app.post("/api/tts-v8")
async def api_tts_v8(request: Request):
    """Tổng hợp toàn bộ câu thoại bằng VieNeu-TTS v3 Turbo 48 kHz trong subprocess cô lập, trả về FLAC."""
    global _busy_task
    td = Path(tempfile.mkdtemp(prefix="pcw_vieneu_"))
    in_cfg = td / "job_config.json"
    out_flac = td / "dub_48k.flac"
    try:
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            raw_bytes = await request.body()
            config_json = raw_bytes.decode("utf-8")
        else:
            form = await request.form()
            config_json = str(form.get("config_json") or "")
        json.loads(config_json)
    except Exception as exc:
        shutil.rmtree(td, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"config_json không hợp lệ: {exc}") from exc

    in_cfg.write_text(config_json, encoding="utf-8")

    async with _gpu_lock:
        _reset_task_progress("vieneu_v8_48k")
        rc, out = await _run_isolated_worker(
            "worker_vieneu.py",
            [str(in_cfg), str(out_flac)],
            timeout=2400.0,
        )
        _busy_task = ""

    if rc != 0 or not out_flac.is_file():
        shutil.rmtree(td, ignore_errors=True)
        detail = (out or "worker_vieneu thất bại")[-600:]
        raise HTTPException(status_code=500, detail=f"VieNeu worker lỗi (code {rc}): {detail}")

    from starlette.background import BackgroundTask

    return FileResponse(
        path=str(out_flac),
        media_type="audio/flac",
        filename="dub_48k.flac",
        background=BackgroundTask(shutil.rmtree, td, True),
    )


def main() -> None:
    host = os.environ.get("PC_WORKER_HOST", "0.0.0.0")
    port = int(os.environ.get("PC_WORKER_PORT", "8790"))
    print(f"[Nuvio PC Worker] Listening on http://{host}:{port} (Idle VRAM = 0 MB)", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
