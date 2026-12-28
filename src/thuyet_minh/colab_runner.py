"""Local orchestrator driving `colab` CLI lifecycle (new -> upload -> exec -> pull -> stop)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlparse

import httpx

from thuyet_minh import custom_voices
from thuyet_minh.languages import get_language
from thuyet_minh.models import AppConfig, SubtitleCue, VoiceProfile
from thuyet_minh.srt_utils import normalize_for_vieneu

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


BANK_EMOTIONS = ("normal", "angry", "happy", "sad")


def omnivoice_bank_clip(speaker: str, emotion: str) -> Path | None:
    """Clip mẫu đang dùng thật cho 1 giọng x cảm xúc: giọng tự thêm (omnivoice_bank/) ghi đè voices/dynamic_bank/."""
    for root in (PROJECT_ROOT / "omnivoice_bank", PROJECT_ROOT / "voices" / "dynamic_bank"):
        wav = root / speaker / f"{emotion}.wav"
        if wav.is_file():
            return wav
    return None


def vieneu_bank_clip(speaker: str, emotion: str) -> Path | None:
    """Clip mẫu giọng v8 trên máy (12 diễn viên + preset_vi_*); giọng gốc VieNeu nằm sẵn trong mô hình nên không có."""
    folder = PROJECT_ROOT / "voices" / "dynamic_bank_48k" / speaker
    return next((w for w in (folder / f"{emotion}.wav", folder / "normal.wav") if w.is_file()), None)


def build_omnivoice_bank_archive(
    dest: Path,
    dynamic_bank_dir: Path | None = None,
    golden_json: Path | None = None,
    custom_bank_dir: Path | None = None,
) -> Path | None:
    """Đóng gói kho giọng OmniVoice v9: `<speaker>/<emotion>.wav` (+ `.txt` transcript khi khớp chính xác).

    - Nguồn chính: voices/dynamic_bank (12 diễn viên x angry/happy/sad/normal, 24kHz mono 5-7s).
    - Transcript lấy từ voices/golden_selection.json, CHỈ khi clip không bị cắt (orig_duration == duration).
      Clip đã cắt thì không kèm .txt để OmniVoice tự nhận dạng lại (tránh lời mẫu lệch audio làm hỏng giọng clone).
    - Giọng tự thêm trong omnivoice_bank/<speaker>/ được ưu tiên ghi đè.
    """
    import tarfile

    dynamic_bank_dir = dynamic_bank_dir or PROJECT_ROOT / "voices" / "dynamic_bank"
    golden_json = golden_json or PROJECT_ROOT / "voices" / "golden_selection.json"
    custom_bank_dir = custom_bank_dir or PROJECT_ROOT / "omnivoice_bank"

    transcripts: dict[tuple[str, str], str] = {}
    if golden_json.is_file():
        try:
            golden = json.loads(golden_json.read_text(encoding="utf-8"))
            for spk, emotions in golden.items():
                for emo, info in (emotions or {}).items():
                    orig = float(info.get("orig_duration") or 0)
                    dur = float(info.get("duration") or 0)
                    text = str(info.get("text") or "").strip()
                    if text and abs(orig - dur) < 0.05:
                        transcripts[(spk.lower(), emo.lower())] = text
        except (OSError, ValueError, AttributeError) as exc:
            logger.warning("Không đọc được golden_selection.json: %s", exc)

    entries: dict[str, Path | str] = {}  # arcname -> file path hoặc nội dung text
    if dynamic_bank_dir.is_dir():
        for wav in sorted(dynamic_bank_dir.glob("*/*.wav")):
            spk, emo = wav.parent.name.lower(), wav.stem.lower()
            entries[f"{spk}/{emo}.wav"] = wav
            if (spk, emo) in transcripts:
                entries[f"{spk}/{emo}.txt"] = transcripts[(spk, emo)]
    if custom_bank_dir.is_dir():
        # WAV trước (ghi đè thì bỏ transcript cũ không còn khớp), transcript tự thêm sau
        for f in sorted(custom_bank_dir.glob("*/*.wav")):
            key = f"{f.parent.name.lower()}/{f.stem.lower()}"
            entries.pop(f"{key}.txt", None)
            entries[f"{key}.wav"] = f
        for f in sorted(custom_bank_dir.glob("*/*.txt")):
            entries[f"{f.parent.name.lower()}/{f.stem.lower()}.txt"] = f

    if not any(k.endswith(".wav") for k in entries):
        return None

    import io

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tar:
        for arcname, src in sorted(entries.items()):
            if isinstance(src, Path):
                tar.add(str(src), arcname=arcname)
            else:
                data = src.encode("utf-8")
                info = tarfile.TarInfo(arcname)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return dest

logger = logging.getLogger(__name__)

_NOISY_COLAB_MARKERS = (
    "SyntaxWarning:",
    "Downloading bytes:",
    "Reconstructing (incomplete total",
    "Fetching ",
    "Loading weights:",
    "Error while fetching `HF_TOKEN`",
    "warnings.warn(",
    "unauthenticated requests to the HF Hub",
    "m = re.match(",
    "m2 = re.match(",
    "elif re.match(",
    "huggingface_hub/utils/_auth.py",
)


def _is_noisy_colab_line(line: str) -> bool:
    """Filter progress-bar / library warning noise while keeping real runtime messages."""
    return any(marker in line for marker in _NOISY_COLAB_MARKERS)


def find_colab_bin() -> str:
    """Locate the `colab` CLI binary on PATH or in ~/.local/bin."""
    found = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")
    if not Path(found).exists():
        raise RuntimeError(
            "Không tìm thấy lệnh `colab`. Vui lòng cài `uv tool install google-colab-cli`."
        )
    return found


# Nơi colab CLI cất token OAuth (colab_cli/auth.py): keyring + file cũ trước khi chuyển sang keyring
COLAB_KEYRING = ("google-colab-cli", "oauth_token")
COLAB_LEGACY_TOKEN = Path.home() / ".config" / "colab-cli" / "token.json"
_GOOGLE_AUTH_URL_RE = re.compile(r"https://accounts\.google\.com/\S+")
_COLAB_IPV4_DIR = str(Path(__file__).resolve().parent / "_colab_ipv4")


def _colab_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Biến môi trường cho subprocess `colab` CLI: ép urllib3 dùng IPv4 qua sitecustomize.py."""
    env = dict(os.environ if base_env is None else base_env)
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p and p != _COLAB_IPV4_DIR]
    env["PYTHONPATH"] = os.pathsep.join([_COLAB_IPV4_DIR, *parts])
    return env


def _colab_python() -> str:
    """Python của môi trường cài colab CLI (dòng shebang), để xóa token đúng backend keyring nó dùng."""
    first = Path(find_colab_bin()).read_text(encoding="utf-8", errors="ignore").splitlines()[:1]
    return first[0][2:].strip() if first and first[0].startswith("#!") else sys.executable


def colab_logout() -> None:
    """Xóa đăng nhập Colab cũ: lần gọi `colab` sau sẽ hỏi đăng nhập Google lại."""
    code = (
        "import keyring, keyring.errors\n"
        "try:\n"
        f"    keyring.delete_password({COLAB_KEYRING[0]!r}, {COLAB_KEYRING[1]!r})\n"
        "except keyring.errors.PasswordDeleteError:\n"
        "    pass\n"
    )
    subprocess.run([_colab_python(), "-c", code], check=True, capture_output=True, timeout=60)
    COLAB_LEGACY_TOKEN.unlink(missing_ok=True)


async def colab_auth_ok() -> bool:
    """Đã đăng nhập Colab chưa: `colab sessions` không có token sẽ đòi nhập mã và thoát lỗi (stdin rỗng)."""
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            find_colab_bin(), "sessions",
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            env=_colab_env(),
        )
        return await asyncio.wait_for(proc.wait(), 20) == 0
    except TimeoutError:
        if proc is not None and proc.returncode is None:
            proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
        return False
    except (RuntimeError, OSError):
        return False


class ColabLogin:
    """Đăng nhập lại colab CLI từ web: CLI in link Google, người dùng dán mã xác thực, ta chuyển vào stdin của CLI."""

    def __init__(self) -> None:
        self.proc: asyncio.subprocess.Process | None = None

    async def start(self) -> str:
        await self.cancel()
        self.proc = await asyncio.create_subprocess_exec(
            find_colab_bin(), "sessions",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            env=_colab_env(),
        )
        stdout = self.proc.stdout
        assert stdout is not None

        async def find_url() -> str | None:
            while line := await stdout.readline():
                if m := _GOOGLE_AUTH_URL_RE.search(line.decode(errors="ignore")):
                    return m.group(0)
            return None

        try:
            url = await asyncio.wait_for(find_url(), 60)
        except TimeoutError:
            url = None
        if not url:
            await self.cancel()
            raise RuntimeError("Colab không đưa ra link đăng nhập (có thể vẫn còn đăng nhập cũ).")
        return url

    async def finish(self, code: str) -> None:
        proc = self.proc
        if proc is None or proc.returncode is not None:
            raise RuntimeError("Phiên đăng nhập đã hết hạn, hãy bấm đăng nhập lại.")
        try:
            out, _ = await asyncio.wait_for(proc.communicate((code.strip() + "\n").encode()), 90)
        except TimeoutError:
            await self.cancel()
            raise RuntimeError("Colab không phản hồi khi xác nhận mã.") from None
        self.proc = None
        if proc.returncode != 0:
            tail = [ln for ln in out.decode(errors="ignore").splitlines() if ln.strip()][-2:]
            raise RuntimeError("Mã không hợp lệ hoặc đã hết hạn. " + " ".join(tail)[-300:])

    async def cancel(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None and proc.returncode is None:
            proc.kill()
            await proc.wait()


def decide_pipeline(
    video_size_bytes: int,
    colab_limit_gb: float,
    force_pipeline: str = "auto",
) -> str:
    """Choose Colab audio-only + local parallel mux by default to avoid tunnel throttling."""
    if force_pipeline == "colab_full":
        return "full_colab"
    return "audio_only"


_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "*/*",
}

_PLACEHOLDER_VIDEO_URL_RE = re.compile(
    r"/(?:videos?/)?(?:downloading(?:_v\d+)?|not_cached|uncached|torrent_downloading|caching)\.(?:mp4|mkv|webm|avi)$",
    re.IGNORECASE,
)


class InvalidSourceVideoError(RuntimeError):
    """Raised when the remote video URL points to a Debrid placeholder, HTML error, or truncated file."""


def validate_remote_video_response(
    final_url: str,
    *,
    actual_bytes: int = 0,
    expected_bytes: int = 0,
    content_type: str = "",
) -> None:
    """Validate that a remote video target is not a Debrid placeholder, non-media payload, or stub file."""
    url_path = urlparse(final_url or "").path
    if _PLACEHOLDER_VIDEO_URL_RE.search(url_path):
        raise InvalidSourceVideoError(
            f"Nguồn TorBox/Debrid chưa cache xong (trả về video chờ `{Path(url_path).name}`). Hãy chọn nguồn khác đã cache."
        )
    ctype = (content_type or "").split(";", 1)[0].strip().lower()
    if ctype and (ctype.startswith("text/") or ctype in {"application/json", "application/xml", "application/xhtml+xml"}):
        raise InvalidSourceVideoError(f"Link nguồn trả về `{ctype}` thay vì tệp video hợp lệ.")
    if expected_bytes >= 50 * 1024 * 1024 and actual_bytes > 0:
        min_acceptable = max(5 * 1024 * 1024, int(expected_bytes * 0.10))
        if actual_bytes < min_acceptable:
            actual_mb = actual_bytes / (1024**2)
            expected_gb = expected_bytes / (1024**3)
            raise InvalidSourceVideoError(
                f"File video trả về quá nhỏ ({actual_mb:.1f} MB so với {expected_gb:.2f} GB khai báo) - có thể là video chờ hoặc link lỗi."
            )


def _probe_range_support(url: str) -> tuple[str, int, str]:
    """Resolve redirects and detect total byte size + content-type if server supports HTTP 206/200."""
    probe_headers = dict(_BROWSER_HEADERS)
    probe_headers["Range"] = "bytes=0-0"
    try:
        with (
            httpx.Client(timeout=httpx.Timeout(20.0, read=20.0), follow_redirects=True, headers=_BROWSER_HEADERS) as client,
            client.stream("GET", url, headers=probe_headers) as resp,
        ):
            final_url = str(resp.url)
            if resp.status_code not in {200, 206}:
                return final_url, 0, ""
            ctype = resp.headers.get("content-type", "")
            if resp.status_code == 206:
                cr = resp.headers.get("content-range", "")
                if "/" in cr:
                    total_str = cr.split("/")[-1].strip()
                    if total_str.isdigit():
                        return final_url, int(total_str), ctype
            clen = resp.headers.get("content-length", "")
            if resp.status_code == 200 and clen.isdigit():
                return final_url, int(clen), ctype
            return final_url, 0, ctype
    except httpx.HTTPError:
        pass
    return url, 0, ""


def probe_and_validate_remote_video(url: str, expected_bytes: int = 0) -> None:
    """Fast pre-flight check against HTTP URL to catch Debrid downloading_v3.mp4 placeholders early."""
    if not str(url).startswith(("http://", "https://")):
        return
    final_url, probed_total, ctype = _probe_range_support(url)
    validate_remote_video_response(
        final_url,
        actual_bytes=probed_total,
        expected_bytes=expected_bytes,
        content_type=ctype,
    )


def _parallel_range_download(
    url: str,
    dest_path: Path,
    total_bytes: int,
    workers: int = 8,
    chunk_size: int = 16 * 1024 * 1024,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Download a large Range-capable HTTP file concurrently with chunk-level resume."""
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    meta_path = dest_path.with_suffix(dest_path.suffix + ".chunks.json")

    ranges = [
        (idx, start, min(total_bytes - 1, start + chunk_size - 1))
        for idx, start in enumerate(range(0, total_bytes, chunk_size))
    ]

    done_chunks: set[int] = set()
    if part_path.is_file() and part_path.stat().st_size == total_bytes and meta_path.is_file():
        try:
            saved = json.loads(meta_path.read_text(encoding="utf-8"))
            if saved.get("total_bytes") == total_bytes:
                done_chunks = set(saved.get("done", []))
        except (OSError, ValueError):
            done_chunks = set()

    fd = os.open(part_path, os.O_CREAT | os.O_RDWR, 0o664)
    try:
        os.ftruncate(fd, total_bytes)
        lock = threading.Lock()
        bytes_done = sum((ranges[i][2] - ranges[i][1] + 1) for i in done_chunks if i < len(ranges))
        last_pct_logged = -1
        t0 = time.monotonic()

        def download_chunk(item: tuple[int, int, int]) -> None:
            nonlocal bytes_done, last_pct_logged
            idx, start, end = item
            for attempt in range(1, 5):
                try:
                    chunk_headers = dict(_BROWSER_HEADERS)
                    chunk_headers["Range"] = f"bytes={start}-{end}"
                    with (
                        httpx.Client(
                            timeout=httpx.Timeout(30.0, read=60.0),
                            follow_redirects=True,
                            headers=_BROWSER_HEADERS,
                        ) as client,
                        client.stream("GET", url, headers=chunk_headers) as r,
                    ):
                        if r.status_code != 206:
                            raise OSError(f"Server trả status {r.status_code} thay vì 206 Range")
                        offset = start
                        for piece in r.iter_bytes(chunk_size=512 * 1024):
                            os.pwrite(fd, piece, offset)
                            offset += len(piece)
                    expected_len = end - start + 1
                    if offset - start != expected_len:
                        raise OSError(f"Chunk {idx} thiếu byte ({offset - start}/{expected_len})")
                    with lock:
                        done_chunks.add(idx)
                        bytes_done += expected_len
                        meta_path.write_text(
                            json.dumps({"total_bytes": total_bytes, "done": sorted(done_chunks)}),
                            encoding="utf-8",
                        )
                        pct = int(bytes_done * 100 / total_bytes)
                        if log_cb and (pct >= last_pct_logged + 10 or pct == 100):
                            last_pct_logged = pct
                            elapsed = max(0.1, time.monotonic() - t0)
                            speed_mb = bytes_done / elapsed / (1024**2)
                            log_cb(
                                f"Đã tải {pct}% ({bytes_done / (1024**3):.2f}/"
                                f"{total_bytes / (1024**3):.2f} GB) ~ {speed_mb:.1f} MB/s"
                            )
                    return
                except Exception as exc:
                    if attempt == 4:
                        raise OSError(f"Chunk {idx} thất bại sau 4 lần thử: {exc}") from exc
                    time.sleep(attempt)

        pending = [r for r in ranges if r[0] not in done_chunks]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(download_chunk, item) for item in pending]
            for fut in as_completed(futures):
                fut.result()
    finally:
        os.close(fd)

    meta_path.unlink(missing_ok=True)
    part_path.replace(dest_path)
    return dest_path


def stream_download_with_resume(
    url: str,
    dest_path: Path,
    expected_bytes: int = 0,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Download a file using multi-connection Range when available, else single-stream."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_url, probed_total, probed_ctype = url, 0, ""
    for probe_try in range(1, 4):
        resolved_url, probed_total, probed_ctype = _probe_range_support(url)
        validate_remote_video_response(
            resolved_url,
            actual_bytes=probed_total,
            expected_bytes=expected_bytes,
            content_type=probed_ctype,
        )
        if probed_total > 0:
            break
        if probe_try < 3:
            time.sleep(2 * probe_try)
    total_bytes = probed_total or expected_bytes
    if probed_total >= 16 * 1024 * 1024:
        return _parallel_range_download(
            resolved_url,
            dest_path,
            probed_total,
            log_cb=log_cb,
        )

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    max_attempts = 4

    for attempt in range(1, max_attempts + 1):
        downloaded = part_path.stat().st_size if part_path.is_file() else 0
        headers = dict(_BROWSER_HEADERS)
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"
        try:
            with (
                httpx.Client(
                    timeout=httpx.Timeout(30.0, read=120.0),
                    follow_redirects=True,
                    headers=_BROWSER_HEADERS,
                ) as client,
                client.stream("GET", resolved_url, headers=headers) as resp,
            ):
                clen_hdr = resp.headers.get("content-length", "")
                hdr_bytes = int(clen_hdr) if (resp.status_code == 200 and clen_hdr.isdigit()) else 0
                validate_remote_video_response(
                    str(resp.url),
                    actual_bytes=hdr_bytes,
                    expected_bytes=expected_bytes,
                    content_type=resp.headers.get("content-type", ""),
                )
                if resp.status_code == 200 and downloaded > 0:
                    downloaded = 0
                    mode = "wb"
                elif resp.status_code in {200, 206}:
                    mode = "ab" if downloaded > 0 else "wb"
                else:
                    resp.raise_for_status()
                    mode = "wb"

                with open(part_path, mode) as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)
                        downloaded += len(chunk)

            actual_size = part_path.stat().st_size
            validate_remote_video_response(
                resolved_url,
                actual_bytes=actual_size,
                expected_bytes=expected_bytes,
            )
            if total_bytes > 0 and actual_size < total_bytes:
                raise OSError(
                    f"Tải chưa đủ byte ({actual_size}/{total_bytes})"
                )
            part_path.replace(dest_path)
            return dest_path
        except InvalidSourceVideoError:
            part_path.unlink(missing_ok=True)
            dest_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            if log_cb:
                log_cb(f"Thử lại tải về ({attempt}/{max_attempts}): {exc}")
            if attempt == max_attempts:
                raise
            time.sleep(min(15, 2**attempt))
    return dest_path


class ColabDubRunner:
    """Manage a single ephemeral Colab T4 session with guaranteed `colab stop` cleanup."""

    # Phiên đã `colab new` thành công trong tiến trình này (loạt series dùng chung 1 phiên)
    _open_sessions: ClassVar[set[str]] = set()

    def __init__(self, config: AppConfig, work_dir: Path, session_name: str):
        self.config = config
        self.work_dir = work_dir
        self.session_name = session_name
        self.colab_bin = find_colab_bin()
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def _base_cmd(self) -> list[str]:
        return [self.colab_bin, "--auth", self.config.colab_auth]

    def _run_colab(
        self, args: list[str], check: bool = True, timeout: int = 180
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            [*self._base_cmd(), *args],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=check,
            env=_colab_env(),
        )

    def _get_r2_voice_bank_url(self) -> str:
        """Generate a presigned GET URL for voice_bank.tar.gz from Cloudflare R2."""
        r2_bucket = getattr(self.config, "r2_bucket", "")
        r2_endpoint = getattr(self.config, "r2_endpoint", "")
        r2_key = getattr(self.config, "r2_access_key_id", "")
        r2_secret = getattr(self.config, "r2_secret_access_key", "")
        if not (r2_bucket and r2_endpoint and r2_key and r2_secret):
            return ""
        try:
            import boto3
            from botocore.config import Config

            s3_client = boto3.client(
                "s3",
                endpoint_url=r2_endpoint,
                aws_access_key_id=r2_key,
                aws_secret_access_key=r2_secret,
                config=Config(signature_version="s3v4"),
                region_name="auto",
            )
            return str(
                s3_client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": r2_bucket, "Key": "voice_bank.tar.gz"},
                    ExpiresIn=7200,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Không thể tạo presigned R2 voice bank URL: %s", exc)
            return ""

    def _get_r2_dynamic_bank_url(self) -> str:
        """Generate a presigned GET URL for dynamic_voice_bank_12.tar.gz from Cloudflare R2."""
        r2_bucket = getattr(self.config, "r2_bucket", "")
        r2_endpoint = getattr(self.config, "r2_endpoint", "")
        r2_key = getattr(self.config, "r2_access_key_id", "")
        r2_secret = getattr(self.config, "r2_secret_access_key", "")
        if not (r2_bucket and r2_endpoint and r2_key and r2_secret):
            return ""
        try:
            import boto3
            from botocore.config import Config

            s3_client = boto3.client(
                "s3",
                endpoint_url=r2_endpoint,
                aws_access_key_id=r2_key,
                aws_secret_access_key=r2_secret,
                config=Config(signature_version="s3v4"),
                region_name="auto",
            )
            # Ưu tiên kiểm tra key kho giọng nâng cấp, fallback về bản 12 diễn viên
            bank_key = "dynamic_voice_bank_12.tar.gz"
            try:
                s3_client.head_object(Bucket=r2_bucket, Key="dynamic_voice_bank_upgrade.tar.gz")
                bank_key = "dynamic_voice_bank_upgrade.tar.gz"
            except Exception:  # noqa: BLE001, S110
                pass

            return str(
                s3_client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": r2_bucket, "Key": bank_key},
                    ExpiresIn=7200,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Không thể tạo presigned R2 dynamic voice bank URL: %s", exc)
            return ""

    def start_gpu_session(
        self,
        max_retries: int = 5,
        initial_delay: float = 8.0,
        log_cb: Callable[[str], None] | None = None,
    ) -> None:
        last_err = ""
        is_cpu = str(self.config.colab_gpu).upper() in ("CPU", "NONE", "")
        new_args = ["new", "-s", self.session_name]
        if not is_cpu:
            new_args.extend(["--gpu", self.config.colab_gpu])
        accel_label = "CPU" if is_cpu else f"GPU {self.config.colab_gpu}"

        for attempt in range(max_retries):
            proc = self._run_colab(
                new_args,
                check=False,
                timeout=420,
            )
            if proc.returncode == 0:
                ColabDubRunner._open_sessions.add(self.session_name)
                # Đợi 5 giây để kernel Jupyter trên Colab khởi động hoàn tất trước khi kết nối
                time.sleep(5.0)
                return
            last_err = proc.stderr.strip() or proc.stdout.strip()
            if attempt < max_retries - 1:
                delay = initial_delay * (1.5 ** attempt)
                if log_cb:
                    log_cb(
                        f"⏳ [Colab] Máy chủ {accel_label} đang bận (lần {attempt + 1}/{max_retries}). "
                        f"Tự động thử lại sau {int(delay)}s..."
                    )
                time.sleep(delay)
        raise RuntimeError(
            f"Không thể khởi tạo Colab ({accel_label}) sau {max_retries} lần thử: {last_err}"
        )

    def session_alive(self) -> bool:
        """Phiên do tiến trình này mở và VM còn trả lời `colab ls` (VM free có thể bị thu hồi)."""
        if self.session_name not in ColabDubRunner._open_sessions:
            return False
        try:
            return self._run_colab(["ls", "-s", self.session_name], check=False, timeout=60).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def stop_session(self) -> None:
        ColabDubRunner._open_sessions.discard(self.session_name)
        try:
            self._run_colab(["stop", "-s", self.session_name], check=False, timeout=60)
        except subprocess.TimeoutExpired:
            pass

    def _serialize_voice_entry(
        self,
        voice: VoiceProfile | None,
        fallback_instruct: str,
        uploaded_refs: dict[str, str],
        log_cb: Callable[[str], None],
    ) -> dict[str, str]:
        """Prepare a voice profile dict for `tm_config.json`, uploading clone audio once."""
        if voice and voice.mode == "clone" and voice.file_path and Path(voice.file_path).is_file():
            local_key = str(Path(voice.file_path).resolve())
            remote_path = uploaded_refs.get(local_key)
            if not remote_path:
                ext = Path(voice.file_path).suffix or ".wav"
                safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in voice.id)
                remote_rel = f"content/tm_ref_{safe_id}{ext}"
                self._run_colab(["upload", "-s", self.session_name, voice.file_path, remote_rel])
                remote_path = f"/{remote_rel}"
                uploaded_refs[local_key] = remote_path
                log_cb(f"Đã nạp giọng mẫu `{voice.name}` lên Colab")
            return {
                "name": voice.name,
                "mode": "clone",
                "ref_path": remote_path,
                "ref_text": voice.ref_text,
                "instruct": "",
            }
        return {
            "name": voice.name if voice else "Mặc định",
            "mode": "design",
            "ref_path": "",
            "ref_text": "",
            "instruct": (
                fallback_instruct.strip()
                or (voice.instruct if voice else "")
                or "female, young adult, moderate pitch"
            ),
        }

    def run_job(
        self,
        *,
        mode: str,
        cues: list[SubtitleCue],
        voice: VoiceProfile | None,
        voice_instruct: str,
        video_url: str,
        expected_video_bytes: int,
        base_audio_index: int,
        base_channels: int,
        base_lang: str,
        output_target: Path,
        log_cb: Callable[[str], None],
        progress_cb: Callable[[int, int], None] | None = None,
        voice_profiles: dict[str, VoiceProfile] | None = None,
        speaker_map: dict[str, str] | None = None,
        multi_voice_mode: str = "single",
        worker_version: str = "v8_vieneu",
        subtitle_mode: str = "manual",
        total_ms: int = 0,
        chunk_index: int = 1,
        total_chunks: int = 1,
        extract_start_sec: float = 0.0,
        extract_duration_sec: float = 0.0,
        output_format: str = "flac",
        audio_output_format: str = "eac3_51",
        audio_track_title: str = "",
        target_lang: str = "vi",
        extra_cfg: dict | None = None,
        keep_session: bool = False,
    ) -> dict:
        """Provision Colab T4, run VieNeu-TTS worker, pull output, and always stop VM.

        keep_session=True (loạt series): dùng lại phiên còn sống, chỉ tắt VM khi lần chạy lỗi/bị hủy
        (trạng thái kernel không rõ); chạy xong thì giữ VM cho tập sau, người gọi tự `colab stop`.
        """
        exec_proc: subprocess.Popen | None = None
        ok = False
        try:
            accel_label = "CPU" if str(self.config.colab_gpu).upper() in ("CPU", "NONE", "") else f"GPU {self.config.colab_gpu}"
            if self.session_alive():
                log_cb(f"♻️ Dùng lại phiên Colab `{self.session_name}` ({accel_label}) đang mở")
            else:
                if self.session_name in ColabDubRunner._open_sessions:
                    log_cb(f"⚠️ Phiên Colab `{self.session_name}` không còn trả lời, mở lại phiên mới...")
                    self.stop_session()
                log_cb(f"Đang khởi tạo Colab `{self.session_name}` ({accel_label})...")
                self.start_gpu_session(log_cb=log_cb)
                log_cb(f"Đã mở phiên Colab `{self.session_name}` ({accel_label})")

            uploaded_refs: dict[str, str] = {}
            default_voice_id = voice.id if voice else "default"
            default_entry = self._serialize_voice_entry(voice, voice_instruct, uploaded_refs, log_cb)
            voices_cfg: dict[str, dict[str, str]] = {default_voice_id: default_entry}
            for vid, profile in (voice_profiles or {}).items():
                if vid not in voices_cfg:
                    voices_cfg[vid] = self._serialize_voice_entry(profile, "", uploaded_refs, log_cb)

            job_cfg = {
                "mode": mode,
                "subtitle_mode": subtitle_mode,
                "video_url": video_url,
                "expected_video_bytes": expected_video_bytes,
                "base_audio_index": base_audio_index,
                "base_channels": base_channels,
                "base_lang": base_lang,
                "voice_mode": default_entry["mode"],
                "voice_ref_path": default_entry["ref_path"],
                "voice_ref_text": default_entry["ref_text"],
                "voice_instruct": default_entry["instruct"],
                "default_voice_id": default_voice_id,
                "voice_id": default_voice_id,
                "voices": voices_cfg,
                "speaker_map": dict(speaker_map or {}),
                "multi_voice_mode": multi_voice_mode,
                "hf_token": getattr(self.config, "hf_token", "") or os.environ.get("HF_TOKEN", ""),
                "llm_api_base_url": getattr(self.config, "llm_api_base_url", ""),
                "llm_api_key": getattr(self.config, "llm_api_key", ""),
                "llm_model": getattr(self.config, "llm_model", "gemini-3.8-flash-high"),
                "r2_bucket": getattr(self.config, "r2_bucket", ""),
                "r2_endpoint": getattr(self.config, "r2_endpoint", ""),
                "r2_access_key_id": getattr(self.config, "r2_access_key_id", ""),
                "r2_secret_access_key": getattr(self.config, "r2_secret_access_key", ""),
                "r2_public_url": getattr(self.config, "r2_public_url", ""),
                "r2_max_size_gb": getattr(self.config, "r2_max_size_gb", 9.0),
                "r2_voice_bank_url": self._get_r2_voice_bank_url(),
                "r2_dynamic_bank_url": self._get_r2_dynamic_bank_url(),
                "source_stream_url": video_url if str(video_url).startswith(("http://", "https://")) else "",
                "total_ms": total_ms,
                "chunk_index": chunk_index,
                "total_chunks": total_chunks,
                "extract_start_sec": extract_start_sec,
                "extract_duration_sec": extract_duration_sec,
                "output_format": output_format,
                "audio_output_format": audio_output_format,
                "audio_track_title": audio_track_title,
                "target_lang": target_lang,
                "qwen_language": get_language(target_lang).english_name,
                "qwen3_model_size": getattr(self.config, "qwen3_model_size", "auto"),
                "cues": [
                    {
                        "index": c.index,
                        "start_ms": c.start_ms,
                        "end_ms": c.end_ms,
                        "slot_max_ms": c.slot_max_ms or c.duration_ms,
                        "text": (
                            getattr(c, "speak_text", "") or c.text
                            if worker_version in ("v9_omnivoice", "v10_qwen3", "v11_voxcpm2")
                            else normalize_for_vieneu(getattr(c, "speak_text", "") or c.text)
                        ),
                        "display_text": c.text,
                        "speak_text": getattr(c, "speak_text", "") or c.text,
                        "speaker_id": c.speaker_id,
                        "character": getattr(c, "character", "") or c.speaker_id,
                        "gender": getattr(c, "gender", ""),
                        "style": getattr(c, "style", ""),
                        "voice_preset_id": getattr(c, "voice_preset_id", ""),
                        "emotion": getattr(c, "emotion", "") or getattr(c, "style", "") or "normal",
                        "emotion_intensity": getattr(c, "emotion_intensity", 0.5),
                        "attitude": getattr(c, "attitude", "neutral"),
                        "delivery": getattr(c, "delivery", "natural"),
                        "tension": getattr(c, "tension", 0.5),
                        "pace": getattr(c, "pace", "normal"),
                        "pause_before_ms": getattr(c, "pause_before_ms", 0),
                        "pause_after_ms": getattr(c, "pause_after_ms", 0),
                        "nonverbal_cue": getattr(c, "nonverbal_cue", None),
                        "voice_actor": getattr(c, "voice_actor", "") or getattr(c, "voice_preset_id", ""),
                        "bass_boost": getattr(c, "bass_boost", None),
                        "speed": getattr(c, "speed", None),
                    }
                    for c in cues
                ],
            }
            timing = (extra_cfg or {}).get("timing")
            tts_engine = (extra_cfg or {}).get("tts_engine")
            is_v11 = worker_version == "v11_voxcpm2"
            is_v10 = worker_version == "v10_qwen3"
            is_vieneu_story = timing == "clips" and (worker_version in ("v8_vieneu", "v8_dynamic") and tts_engine == "vieneu_48k")
            is_v9 = (not is_v10) and (not is_v11) and (worker_version == "v9_omnivoice" or timing in ("clips", "design")) and not is_vieneu_story
            design = timing == "design"
            if not design and not is_v10:
                job_cfg["custom_instructs"] = custom_voices.fallback_instructs()  # giọng của tôi lỗi clip: đọc bằng instruct riêng
            if extra_cfg:
                job_cfg.update(extra_cfg)  # vd. {"timing": "clips"} cho job truyện nói
            cfg_local = self.work_dir / "job_config.json"
            cfg_local.write_text(json.dumps(job_cfg, ensure_ascii=False), encoding="utf-8")
            self._run_colab(["upload", "-s", self.session_name, str(cfg_local), "content/tm_config.json"])

            if is_v10:
                pass  # Qwen3-TTS CustomVoice dùng sẵn 9 giọng tích hợp, không cần upload voice bank tiếng Việt
            elif is_v9:
                if not design:  # job tạo giọng không dùng bank: không gửi clip mẫu lên Colab
                    omni_tar = PROJECT_ROOT / "omnivoice_bank.tar.gz"
                    if not omni_tar.is_file():
                        # Đóng gói bank: 12 diễn viên (voices/dynamic_bank) + giọng tự thêm (omnivoice_bank/)
                        omni_tar = build_omnivoice_bank_archive(self.work_dir / "omnivoice_bank.tar.gz")
                    if omni_tar and omni_tar.is_file():
                        self._run_colab(["upload", "-s", self.session_name, str(omni_tar), "content/omnivoice_bank.tar.gz"], check=False)
            elif worker_version in ("v8_vieneu", "v8_dynamic", "v11_voxcpm2"):
                dynamic_tar = PROJECT_ROOT / "voices" / "dynamic_voice_bank_upgrade.tar.gz"
                if not dynamic_tar.is_file():
                    dynamic_tar = PROJECT_ROOT / "voices" / "dynamic_voice_bank_12.tar.gz"
                if dynamic_tar.is_file():
                    self._run_colab(["upload", "-s", self.session_name, str(dynamic_tar), f"content/{dynamic_tar.name}"], check=False)
                preset_tar = PROJECT_ROOT / "voices" / "voice_bank.tar.gz"
                if preset_tar.is_file():
                    self._run_colab(["upload", "-s", self.session_name, str(preset_tar), "content/voice_bank.tar.gz"], check=False)
                omni_tar = PROJECT_ROOT / "omnivoice_bank.tar.gz"
                if not omni_tar.is_file() and (PROJECT_ROOT / "omnivoice_bank").is_dir():
                    omni_tar = build_omnivoice_bank_archive(self.work_dir / "omnivoice_bank.tar.gz")
                if omni_tar and omni_tar.is_file():
                    self._run_colab(["upload", "-s", self.session_name, str(omni_tar), "content/omnivoice_bank.tar.gz"], check=False)

            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            if is_v11:
                worker_script = Path(__file__).with_name("colab_worker_v11_voxcpm2.py")
            elif is_v10:
                worker_script = Path(__file__).with_name("colab_worker_v10_qwen3.py")
            elif is_v9:
                worker_script = Path(__file__).with_name("colab_worker_v9_omnivoice.py")
            else:
                worker_script = Path(__file__).with_name("colab_worker_v8_vieneu.py")

            if worker_script.is_file():
                self._run_colab(["upload", "-s", self.session_name, str(worker_script), "content/tm_worker.py"])

            ready_payload: dict | None = None
            max_exec_attempts = 2
            for attempt in range(max_exec_attempts):
                if attempt > 0:
                    log_cb(f"Đang kết nối lại script AI trên Colab (lần {attempt + 1})...")
                else:
                    log_cb("Đang chạy script AI trên Colab...")

                exec_proc = subprocess.Popen(
                    [
                        *self._base_cmd(),
                        "exec",
                        "--timeout",
                        "0",
                        "-s",
                        self.session_name,
                        "-f",
                        str(worker_script),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=_colab_env(env),
                )

                assert exec_proc.stdout is not None
                got_any_event = False
                for raw_line in exec_proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("[THUYETMINH] "):
                        got_any_event = True
                        payload = json.loads(line[len("[THUYETMINH] ") :])
                        evt = payload.get("event")
                        if evt == "progress":
                            log_cb(payload.get("message", ""))
                        elif evt == "tts_progress":
                            done = int(payload["done"])
                            total = int(payload["total"])
                            if worker_version == "v11_voxcpm2":
                                engine_name = "VoxCPM2 48kHz"
                            elif worker_version == "v10_qwen3":
                                engine_name = "Qwen3-TTS 24kHz"
                            elif worker_version == "v9_omnivoice":
                                engine_name = "OmniVoice v9 24kHz"
                            elif worker_version == "v8_dynamic":
                                engine_name = "VieNeu-TTS Dynamic 48kHz"
                            else:
                                engine_name = "VieNeu-TTS 48kHz"
                            log_cb(f"{engine_name} đã đọc {done}/{total} câu")
                            if progress_cb:
                                progress_cb(done, total)
                        elif evt == "diarization_result":
                            summary = str(payload.get("summary") or "").strip()
                            if summary:
                                log_cb(summary)
                        elif evt == "fallback_audio_only":
                            log_cb(f"Tự chuyển sang ghép local: {payload.get('reason')}")
                        elif evt == "error":
                            raise RuntimeError(payload.get("message") or "Lỗi trên Colab worker")
                        elif evt in {"done_audio_only", "ready_to_download"}:
                            ready_payload = payload
                            if evt == "ready_to_download":
                                break
                    else:
                        if not _is_noisy_colab_line(line):
                            log_cb(f"[Colab] {line}")

                if ready_payload is not None:
                    break
                try:
                    ret = exec_proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    exec_proc.kill()
                    try:
                        ret = exec_proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        ret = -1
                if attempt < max_exec_attempts - 1 and not got_any_event:
                    log_cb("⚠️ Kết nối kernel bị gián đoạn, đang tự động kết nối lại Colab sau 3s...")
                    time.sleep(3.0)
                    continue
                raise RuntimeError(f"Colab worker kết thúc bất thường (exit={ret})")

            if ready_payload["event"] == "done_audio_only":
                try:
                    exec_proc.wait(timeout=120.0)
                except subprocess.TimeoutExpired:
                    exec_proc.kill()  # audio đã sẵn sàng trên Colab, không chờ tiến trình treo
                remote_audio = ready_payload["audio_remote_path"]
                log_cb("Đang tải track audio thuyết minh từ Colab về máy...")
                self._run_colab(
                    ["download", "-s", self.session_name, remote_audio, str(output_target)],
                    timeout=600,
                )
                ok = True
                return {
                    "pipeline_used": "local_mux",
                    "output": output_target,
                    "is_mixed": bool(ready_payload.get("is_mixed", False)),
                    "payload": ready_payload,  # failed / transcripts của worker (truyện, tạo giọng)
                }

            # full_colab: stream muxed MKV via Cloudflare tunnel directly into Kho phim
            dl_url = ready_payload["download_url"]
            done_url = ready_payload["done_url"]
            expected_size = int(ready_payload["size_bytes"])
            log_cb(
                f"Đang kéo file MKV thành phẩm ({expected_size / (1024**3):.2f} GB) "
                "từ Colab về Kho phim..."
            )
            stream_download_with_resume(dl_url, output_target, expected_size, log_cb=log_cb)
            try:
                httpx.get(done_url, timeout=10.0)
            except httpx.HTTPError as exc:
                log_cb(f"Thông báo đóng tunnel Colab trả về cảnh báo: {exc}")
            exec_proc.wait(timeout=30)
            ok = True
            return {"pipeline_used": "colab_full", "output": output_target}
        finally:
            if not (keep_session and ok):
                # log_cb có thể ném lỗi (job đã hủy): không được để nó chặn colab stop
                with contextlib.suppress(Exception):
                    log_cb(f"Đang tắt phiên Colab GPU `{self.session_name}` (`colab stop`)...")
                self.stop_session()
            if exec_proc is not None:
                with contextlib.suppress(Exception):  # dọn dẹp không được làm hỏng finally
                    if exec_proc.poll() is None:
                        exec_proc.kill()
            with contextlib.suppress(Exception):
                log_cb("Giữ phiên Colab cho tập sau." if keep_session and ok else "Đã tắt VM Colab an toàn.")
