"""Cân bằng âm lượng thuyết minh thích ứng theo thoại gốc (Adaptive Dialogue Loudness).

Đo mức âm lượng thực tế của thoại gốc theo từng câu phụ đề để điều chỉnh độ to/nhỏ của
track thuyết minh tiếng Việt cho phù hợp ngữ cảnh (cảnh thì thầm dịu xuống, cảnh hét/hành động
nổi rõ hơn) mà vẫn giữ trong biên độ an toàn: không quá to gây chói, không quá nhỏ gây khó nghe.

- Nguồn 5.1 / 7.1: đo trực tiếp trên kênh Center (FC) kết hợp bandpass giọng nói (200-3400 Hz).
- Nguồn Stereo 2.0: đo kênh Mid (0.5*(L+R)) có giảm trọng số khi Side (nhạc nền/âm trường) lớn.
"""

from __future__ import annotations

import logging
import re
import subprocess
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from thuyet_minh.media_ffmpeg import require_binary
from thuyet_minh.models import SubtitleCue

logger = logging.getLogger(__name__)

_ANALYZE_SR = 8000
_DUB_SR = 48000
_FRAME_MS = 50
_ENV_FRAME_MS = 20
_STREAM_CHUNK_SAMPLES = _DUB_SR * 10
_EPS = 1e-8

# Ngưỡng thiết kế: 70-75% hội thoại bình thường giữ vững 0dB, chỉ dịu/nổi khi thật sự thì thầm hoặc hét/hành động
_PROFILE_51 = {
    "mode": "5.1-center",
    "slope": 0.35,
    "quiet_slope": 0.48,
    "min_db": -6.0,
    "max_db": 2.5,
    "deadzone_db": 4.0,
    "max_step_db": 2.8,
    "whisper_floor_db": -4.8,
    "phone_floor_db": -3.2,
}
_PROFILE_20 = {
    "mode": "2.0-mid",
    "slope": 0.30,
    "quiet_slope": 0.42,
    "min_db": -5.2,
    "max_db": 2.2,
    "deadzone_db": 4.2,
    "max_step_db": 2.4,
    "whisper_floor_db": -4.2,
    "phone_floor_db": -2.8,
}


@dataclass(slots=True)
class AdaptiveLoudnessReport:
    applied: bool
    mode: str
    cues_measured: int = 0
    cues_boosted: int = 0
    cues_attenuated: int = 0
    ref_db: float = -24.0
    min_gain_db: float = 0.0
    max_gain_db: float = 0.0
    reason: str = ""


@dataclass(slots=True)
class AdaptivePacingReport:
    applied: bool
    mode: str
    cues_measured: int = 0
    cues_sped_up: int = 0
    cues_slowed_down: int = 0
    cues_urgent: int = 0
    ref_rate: float = 0.0
    min_speed: float = 1.0
    max_speed: float = 1.0
    reason: str = ""


_URGENT_EMOTIONS = frozenset({"angry", "anger", "fear", "panic", "urgent", "excited", "shouting", "tense"})
_URGENT_STRONG_KEYWORDS_RE = re.compile(
    r"\b("
    r"nhanh\s+nhanh|nhanh\s+lên|nhanh\s+nào|nhanh\s+đi|"
    r"chạy\s+đi|chạy\s+mau|chạy\s+ngay|chạy\s+lẹ|"
    r"mau\s+lên|mau\s+đi|coi\s+chừng|tránh\s+ra|"
    r"đứng\s+lại|dừng\s+lại|cứu\s+với|cứu\s+ta|cứu\s+tôi|cứu\s+con|"
    r"bắn\s+đi|cúi\s+xuống|mau\s+chạy|đừng\s+lại\s+gần"
    r")\b",
    re.IGNORECASE,
)
_URGENT_SOFT_KEYWORDS_RE = re.compile(
    r"\b(nguy\s+hiểm|cẩn\s+thận)\b",
    re.IGNORECASE,
)


def detect_urgent_action_cue(cue: SubtitleCue) -> tuple[bool, float]:
    """Nhận diện câu hô gấp / hành động từ cảm xúc, delivery, dấu ! và từ khóa hành động.

    Trả về (is_urgent, suggested_speed) với suggested_speed nằm trong [1.0, 1.16].
    """
    raw_text = (cue.speak_text or cue.text or "").strip()
    if not raw_text:
        return False, 1.0
    delivery = (cue.delivery or "").strip().lower()
    if delivery == "whisper":
        return False, 1.0

    text = unicodedata.normalize("NFC", raw_text)
    words = text.split()
    n_words = len(words)
    emo = (cue.emotion or "").strip().lower()
    pace = (cue.pace or "").strip().lower()

    has_excl = "!" in text
    has_strong_kw = bool(_URGENT_STRONG_KEYWORDS_RE.search(text))
    has_soft_kw = bool(_URGENT_SOFT_KEYWORDS_RE.search(text))
    has_urgent_kw = (has_strong_kw and (has_excl or n_words <= 8)) or (
        has_soft_kw and (has_excl or n_words <= 5)
    )
    has_urgent_meta = (
        emo in _URGENT_EMOTIONS
        or delivery == "shouting"
        or pace == "fast"
        or float(getattr(cue, "tension", 0.5) or 0.5) >= 0.78
    )

    if has_urgent_kw and has_excl:
        return True, 1.15
    if has_urgent_kw or (has_excl and has_urgent_meta):
        return True, 1.13
    if has_excl and n_words <= 10:
        return True, 1.11
    if has_urgent_meta and n_words <= 14:
        return True, 1.10
    return False, 1.0


def _read_pcm_f32(cmd: list[str], channels: int) -> np.ndarray:
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()[-300:]
        raise RuntimeError(f"FFmpeg trích âm thanh thất bại ({proc.returncode}): {err}")
    raw = proc.stdout
    usable = (len(raw) // (4 * channels)) * (4 * channels)
    if usable == 0:
        return np.zeros((0, channels), dtype=np.float32) if channels > 1 else np.zeros(0, dtype=np.float32)
    arr = np.frombuffer(raw[:usable], dtype=np.float32)
    if channels > 1:
        return arr.reshape(-1, channels)
    return arr


def _extract_reference_envelope_db(
    video_source: str,
    base_audio_index: int,
    base_channels: int,
    frame_ms: int = _FRAME_MS,
) -> tuple[np.ndarray, str]:
    """Trả về mảng năng lượng thoại gốc (dBFS) theo từng khung frame_ms ở 8 kHz."""
    ffmpeg = require_binary("ffmpeg")
    frame_samples = int(_ANALYZE_SR * frame_ms / 1000)

    if base_channels >= 6:
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(video_source),
            "-map",
            f"0:a:{base_audio_index}",
            "-vn",
            "-sn",
            "-af",
            "aformat=channel_layouts=5.1,pan=mono|c0=FC,highpass=f=200,lowpass=f=3400",
            "-ac",
            "1",
            "-ar",
            str(_ANALYZE_SR),
            "-f",
            "f32le",
            "pipe:1",
        ]
        mono = _read_pcm_f32(cmd, channels=1)
        n_frames = len(mono) // frame_samples
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32), "5.1-center"
        frames = mono[: n_frames * frame_samples].reshape(n_frames, frame_samples)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + _EPS)
        db = 20.0 * np.log10(np.maximum(rms, 1e-6))
        return db.astype(np.float32), "5.1-center"

    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(video_source),
        "-map",
        f"0:a:{base_audio_index}",
        "-vn",
        "-sn",
        "-af",
        "highpass=f=250,lowpass=f=3400",
        "-ac",
        "2",
        "-ar",
        str(_ANALYZE_SR),
        "-f",
        "f32le",
        "pipe:1",
    ]
    stereo = _read_pcm_f32(cmd, channels=2)
    n_frames = len(stereo) // frame_samples
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32), "2.0-mid"
    s_frames = stereo[: n_frames * frame_samples].reshape(n_frames, frame_samples, 2)
    mid = 0.5 * (s_frames[:, :, 0] + s_frames[:, :, 1])
    side = 0.5 * (s_frames[:, :, 0] - s_frames[:, :, 1])
    mid_rms = np.sqrt(np.mean(mid * mid, axis=1) + _EPS)
    side_rms = np.sqrt(np.mean(side * side, axis=1) + _EPS)
    # Giảm nhẹ trọng số khi năng lượng Side (nhạc rộng/âm trường) áp đảo Mid (thoại trung tâm)
    center_focus = np.clip(mid_rms / (mid_rms + 0.5 * side_rms + _EPS), 0.45, 1.0)
    eff_rms = mid_rms * center_focus
    db = 20.0 * np.log10(np.maximum(eff_rms, 1e-6))
    return db.astype(np.float32), "2.0-mid"


def compute_cue_gains_db(
    env_db: np.ndarray,
    cues: Sequence[SubtitleCue],
    is_surround: bool,
    frame_ms: int = _FRAME_MS,
) -> tuple[list[float], AdaptiveLoudnessReport]:
    """Tính mức bù âm lượng (dB) mượt và an toàn cho từng câu thoại."""
    profile = _PROFILE_51 if is_surround else _PROFILE_20
    mode = str(profile["mode"])
    if len(env_db) == 0 or len(cues) < 5:
        return [0.0] * len(cues), AdaptiveLoudnessReport(
            applied=False,
            mode=mode,
            reason="Quá ít câu thoại hoặc không có dữ liệu audio tham chiếu",
        )

    raw_cue_db: list[float | None] = []
    valid_vals: list[float] = []

    for cue in cues:
        f0 = max(0, int(cue.start_ms // frame_ms))
        f1 = min(len(env_db), int(cue.end_ms // frame_ms) + 1)
        if f1 <= f0:
            raw_cue_db.append(None)
            continue
        seg = env_db[f0:f1]
        active = seg[seg > -48.0]
        if len(active) < 2:
            raw_cue_db.append(None)
            continue
        # Phân vị 65: giữ đúng thân nguyên âm thực của thoại, đồng thời tránh 1 tiếng động đột ngột kéo đỉnh vọt lên
        val = float(np.percentile(active, 65))
        raw_cue_db.append(val)
        valid_vals.append(val)

    if len(valid_vals) < 5:
        return [0.0] * len(cues), AdaptiveLoudnessReport(
            applied=False,
            mode=mode,
            cues_measured=len(valid_vals),
            reason="Không đủ câu có tín hiệu thoại gốc hợp lệ",
        )

    ref_db = float(np.median(valid_vals))
    slope = float(profile["slope"])
    quiet_slope = float(profile["quiet_slope"])
    min_db = float(profile["min_db"])
    max_db = float(profile["max_db"])
    deadzone = float(profile["deadzone_db"])
    max_step = float(profile["max_step_db"])
    whisper_floor = float(profile["whisper_floor_db"])
    phone_floor = float(profile["phone_floor_db"])

    gains: list[float] = []
    prev_gain = 0.0
    prev_end_ms = -10_000

    for idx, val in enumerate(raw_cue_db):
        cue = cues[idx]
        delivery = (getattr(cue, "delivery", "") or "").strip().lower()
        if val is None:
            target = 0.0
        else:
            delta = val - ref_db
            if abs(delta) <= deadzone:
                target = 0.0
            else:
                eff_delta = np.sign(delta) * (abs(delta) - deadzone)
                eff_slope = quiet_slope if delta < 0 else slope
                target = float(np.clip(eff_delta * eff_slope, min_db, max_db))

        # Làm mượt giữa 2 câu sát nhau (< 1.5s) để không bị giật âm lượng đột ngột
        if idx > 0 and (cue.start_ms - prev_end_ms) < 1500:
            diff = target - prev_gain
            if abs(diff) > max_step:
                target = prev_gain + float(np.sign(diff)) * max_step

        # Ưu tiên giữ đúng sắc thái thì thầm / qua điện thoại ngay cả khi có tiếng động nền hoặc câu sát nhau
        if delivery == "whisper":
            target = min(target, whisper_floor)
        elif delivery == "phone":
            target = min(target, phone_floor)

        target = round(float(np.clip(target, min_db, max_db)), 2)
        gains.append(target)
        prev_gain = target
        prev_end_ms = cue.end_ms

    boosted = sum(1 for g in gains if g >= 0.8)
    attenuated = sum(1 for g in gains if g <= -0.8)
    return gains, AdaptiveLoudnessReport(
        applied=True,
        mode=mode,
        cues_measured=len(valid_vals),
        cues_boosted=boosted,
        cues_attenuated=attenuated,
        ref_db=round(ref_db, 1),
        min_gain_db=round(min(gains), 2),
        max_gain_db=round(max(gains), 2),
    )


def _normalize_active_rms(samples: np.ndarray, target_dbfs: float = -16.5) -> np.ndarray:
    """Chuẩn hóa mức trung bình các đoạn có tiếng nói về target_dbfs trước khi áp đường cong động."""
    frame_len = int(_DUB_SR * 0.05)
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return samples
    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + _EPS)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    active = db[db > -45.0]
    if len(active) < 5:
        return samples
    cur_db = float(np.median(active))
    # Giới hạn bù nền trong [-10 dB, +10 dB] để tránh khuếch đại nhiễu
    base_gain_db = float(np.clip(target_dbfs - cur_db, -10.0, 10.0))
    return samples * float(10.0 ** (base_gain_db / 20.0))


def _soft_limit_f32(out: np.ndarray, limit_knee: float = 0.90, ceiling: float = 0.96) -> np.ndarray:
    """Soft-limiter mượt trên ngưỡng limit_knee để giữ đỉnh dưới ceiling, không bao giờ clip."""
    over = np.abs(out) > limit_knee
    if np.any(over):
        sign = np.sign(out[over])
        excess = (np.abs(out[over]) - limit_knee) / (ceiling - limit_knee)
        out[over] = sign * (limit_knee + (ceiling - limit_knee) * np.tanh(excess))
    return out.astype(np.float32, copy=False)


def _build_gain_envelope_lin(
    n_samples: int,
    cues: Sequence[SubtitleCue],
    gains_db: Sequence[float],
    sr: int = _DUB_SR,
) -> tuple[np.ndarray, int]:
    """Tạo mảng hệ số gain tuyến tính (float64) theo khung 20ms, làm mượt ramp ~140ms."""
    env_step = int(sr * _ENV_FRAME_MS / 1000)
    n_env = max(1, (n_samples + env_step - 1) // env_step)
    env_db = np.zeros(n_env, dtype=np.float64)

    n_cues = len(cues)
    for idx, (cue, g_db) in enumerate(zip(cues, gains_db)):
        if abs(g_db) < 0.05:
            continue
        i0 = max(0, int((cue.start_ms - 60) // _ENV_FRAME_MS))
        min_end_ms = cue.end_ms + 220
        if idx + 1 < n_cues and (cues[idx + 1].start_ms - 60) > min_end_ms:
            hold_end_ms = min(cue.end_ms + 2200, cues[idx + 1].start_ms - 60)
        elif idx + 1 >= n_cues:
            hold_end_ms = cue.end_ms + 2200
        else:
            hold_end_ms = min_end_ms
        i1 = min(n_env, int(hold_end_ms // _ENV_FRAME_MS) + 1)
        if i1 > i0:
            env_db[i0:i1] = float(g_db)

    # Làm mượt chuyển tiếp (~140ms = 7 khung 20ms) để tuyệt đối không có tiếng click/khấc
    kernel_size = 7
    if n_env >= kernel_size:
        kernel = np.hanning(kernel_size + 2)[1:-1].astype(np.float64)
        kernel /= kernel.sum()
        env_db = np.convolve(
            np.pad(env_db, (kernel_size // 2, kernel_size // 2), mode="edge"),
            kernel,
            mode="valid",
        )

    env_lin = np.power(10.0, env_db / 20.0).astype(np.float64)
    return env_lin, env_step


def apply_gain_envelope(
    samples: np.ndarray,
    cues: Sequence[SubtitleCue],
    gains_db: Sequence[float],
    sr: int = _DUB_SR,
) -> np.ndarray:
    """Áp đường cong gain mượt (ramp ~140ms) và soft-limiter chống vỡ tiếng lên mảng PCM 48kHz."""
    n_samples = len(samples)
    if n_samples == 0 or not cues:
        return samples

    env_lin, env_step = _build_gain_envelope_lin(n_samples, cues, gains_db, sr=sr)
    env_x = np.arange(len(env_lin), dtype=np.float64) * float(env_step)
    sample_x = np.arange(n_samples, dtype=np.float64)
    gain_curve = np.interp(sample_x, env_x, env_lin).astype(np.float32)

    out = samples * gain_curve
    return _soft_limit_f32(out)


def _iter_pcm_f32_mono_chunks(
    cmd: list[str],
    chunk_samples: int = _STREAM_CHUNK_SAMPLES,
) -> Iterator[np.ndarray]:
    """Đọc PCM f32le mono từ FFmpeg theo từng khối cố định để tránh phình RAM (OOM)."""
    chunk_bytes = chunk_samples * 4
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    assert proc.stderr is not None
    rem = b""
    try:
        while True:
            buf = bytearray(rem)
            rem = b""
            while len(buf) < chunk_bytes:
                piece = proc.stdout.read(chunk_bytes - len(buf))
                if not piece:
                    break
                buf.extend(piece)
            if not buf:
                break
            usable = (len(buf) // 4) * 4
            if usable > 0:
                yield np.frombuffer(memoryview(buf)[:usable], dtype=np.float32).copy()
            if usable < len(buf):
                rem = bytes(buf[usable:])
            if len(buf) < chunk_bytes:
                break
        stderr_data = proc.stderr.read()
        ret = proc.wait()
        if ret != 0:
            err = stderr_data.decode("utf-8", errors="ignore").strip()[-300:]
            raise RuntimeError(f"FFmpeg trích âm thanh thất bại ({ret}): {err}")
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _measure_dub_base_gain_streaming(
    decode_cmd: list[str],
    target_dbfs: float = -16.5,
    chunk_samples: int = _STREAM_CHUNK_SAMPLES,
) -> tuple[int, float]:
    """Pass 1 streaming: chỉ đo RMS các khung 50ms để lấy tổng số mẫu và hệ số base_gain."""
    frame_len = int(_DUB_SR * 0.05)
    total_samples = 0
    active_dbs: list[np.ndarray] = []
    tail = np.zeros(0, dtype=np.float32)

    for chunk in _iter_pcm_f32_mono_chunks(decode_cmd, chunk_samples=chunk_samples):
        total_samples += len(chunk)
        work = np.concatenate((tail, chunk)) if len(tail) else chunk
        n_frames = len(work) // frame_len
        if n_frames > 0:
            used = n_frames * frame_len
            frames = work[:used].reshape(n_frames, frame_len)
            rms = np.sqrt(np.mean(frames * frames, axis=1) + _EPS)
            db = 20.0 * np.log10(np.maximum(rms, 1e-6))
            active = db[db > -45.0]
            if len(active) > 0:
                active_dbs.append(active.astype(np.float32, copy=False))
            tail = work[used:]
        else:
            tail = work

    if not active_dbs:
        return total_samples, 1.0
    all_active = np.concatenate(active_dbs)
    if len(all_active) < 5:
        return total_samples, 1.0
    cur_db = float(np.median(all_active))
    base_gain_db = float(np.clip(target_dbfs - cur_db, -10.0, 10.0))
    return total_samples, float(10.0 ** (base_gain_db / 20.0))


def apply_adaptive_dub_loudness(
    video_source: str,
    dub_path: Path,
    output_path: Path,
    cues: Sequence[SubtitleCue],
    base_audio_index: int = 0,
    base_channels: int = 6,
) -> AdaptiveLoudnessReport:
    """Tạo bản thuyết minh có âm lượng thích ứng theo thoại gốc (streaming 10s/khối chống OOM)."""
    try:
        env_db, mode = _extract_reference_envelope_db(video_source, base_audio_index, base_channels)
        gains_db, report = compute_cue_gains_db(env_db, cues, is_surround=(base_channels >= 6))
        if not report.applied:
            return report

        ffmpeg = require_binary("ffmpeg")
        decode_cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(dub_path),
            "-ac",
            "1",
            "-ar",
            str(_DUB_SR),
            "-f",
            "f32le",
            "pipe:1",
        ]

        # Pass 1: đo RMS 50ms theo luồng 10s -> tính tổng mẫu và base_gain mà không giữ audio trong RAM
        total_samples, base_gain = _measure_dub_base_gain_streaming(decode_cmd, target_dbfs=-16.5)
        if total_samples == 0:
            return AdaptiveLoudnessReport(applied=False, mode=mode, reason="File thuyết minh rỗng")

        env_lin, env_step = _build_gain_envelope_lin(total_samples, cues, gains_db, sr=_DUB_SR)
        n_env = len(env_lin)

        # Pass 2: xử lý từng khối 10s (480,000 mẫu), nội suy float64 cục bộ, ghi thẳng sang FFmpeg FLAC
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(_DUB_SR),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "flac",
            str(output_path),
        ]
        enc_proc = subprocess.Popen(
            write_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert enc_proc.stdin is not None
        assert enc_proc.stderr is not None
        sample_offset = 0
        try:
            for chunk in _iter_pcm_f32_mono_chunks(decode_cmd, chunk_samples=_STREAM_CHUNK_SAMPLES):
                n = len(chunk)
                if n == 0:
                    continue
                chunk_end = sample_offset + n
                e0 = max(0, sample_offset // env_step)
                e1 = min(n_env, (chunk_end // env_step) + 2)
                if e1 <= e0:
                    e0 = max(0, n_env - 1)
                    e1 = n_env
                local_env_x = (np.arange(e0, e1, dtype=np.float64) * float(env_step)) - float(sample_offset)
                local_sample_x = np.arange(n, dtype=np.float64)
                gain_curve = np.interp(local_sample_x, local_env_x, env_lin[e0:e1]).astype(np.float32)

                out = chunk * (np.float32(base_gain) * gain_curve)
                out = _soft_limit_f32(out)
                enc_proc.stdin.write(out.tobytes())
                sample_offset = chunk_end

            enc_proc.stdin.close()
            enc_stderr = enc_proc.stderr.read()
            enc_ret = enc_proc.wait()
            if enc_ret != 0 or not output_path.is_file() or output_path.stat().st_size == 0:
                err = enc_stderr.decode("utf-8", errors="ignore").strip()[-300:]
                raise RuntimeError(f"Ghi file adaptive FLAC lỗi ({enc_ret}): {err}")
        finally:
            if enc_proc.stdin and not enc_proc.stdin.closed:
                enc_proc.stdin.close()
            if enc_proc.stderr:
                enc_proc.stderr.close()
            if enc_proc.poll() is None:
                enc_proc.terminate()
                try:
                    enc_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    enc_proc.kill()
                    enc_proc.wait()

        return report
    except Exception as exc:  # noqa: BLE001
        logger.warning("Adaptive dub loudness fallback về bản gốc: %s", exc)
        return AdaptiveLoudnessReport(
            applied=False,
            mode="5.1-center" if base_channels >= 6 else "2.0-mid",
            reason=str(exc),
        )


def compute_cue_speeds(
    env_db: np.ndarray | None,
    cues: Sequence[SubtitleCue],
    frame_ms: int = 20,
) -> tuple[list[float], list[bool], AdaptivePacingReport]:
    """Tính tốc độ nói tự nhiên (0.94x - 1.18x) theo tốc độ nói thực của diễn viên + ngữ cảnh hành động.

    - Không dịch chuyển start_ms/end_ms -> tuyệt đối không làm mất khớp phim.
    - Chiều làm chậm (0.94x - 0.96x) CHỈ áp dụng khi khe thời gian dư >= 25% để không bao giờ tràn slot.
    """
    if not cues:
        return [], [], AdaptivePacingReport(applied=False, mode="none", reason="Không có câu thoại")

    # 1. Đo mật độ đỉnh âm tiết (syllable nuclei rate) nếu có audio tham chiếu
    rates: list[float | None] = [None] * len(cues)
    valid_rates: list[float] = []
    has_audio = env_db is not None and len(env_db) > 0

    if has_audio and env_db is not None:
        min_peak_dist = max(2, int(100 // frame_ms))  # >= 100ms giữa 2 âm tiết (tối đa ~10 âm tiết/s)
        for idx, cue in enumerate(cues):
            f0 = max(0, int(cue.start_ms // frame_ms))
            f1 = min(len(env_db), int(cue.end_ms // frame_ms) + 1)
            if f1 - f0 < 15:
                continue
            seg = env_db[f0:f1]
            active_mask = seg > -50.0
            active_sec = float(np.sum(active_mask)) * (frame_ms / 1000.0)
            if active_sec < 0.45:
                continue
            # Làm mượt nhẹ 3 khung (60ms) để đếm đỉnh âm tiết thay vì nhiễu cao tần
            smooth = np.convolve(np.pad(seg, (1, 1), mode="edge"), np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="valid")
            peaks = 0
            last_pk = -min_peak_dist
            for k in range(1, len(smooth) - 1):
                if not active_mask[k]:
                    continue
                if smooth[k] > smooth[k - 1] and smooth[k] >= smooth[k + 1]:
                    win_lo = max(0, k - min_peak_dist)
                    win_hi = min(len(smooth), k + min_peak_dist + 1)
                    prominence = float(smooth[k] - np.min(smooth[win_lo:win_hi]))
                    if prominence >= 2.5 and (k - last_pk) >= min_peak_dist:
                        peaks += 1
                        last_pk = k
            if peaks >= 2:
                rate = peaks / active_sec
                if 1.2 <= rate <= 11.0:
                    rates[idx] = rate
                    valid_rates.append(rate)

    ref_rate = float(np.median(valid_rates)) if len(valid_rates) >= 5 else 0.0
    mode = "audio+context" if ref_rate > 0 else "context-only"

    speeds: list[float] = []
    urgents: list[bool] = []
    for idx, cue in enumerate(cues):
        is_urgent, ctx_speed = detect_urgent_action_cue(cue)
        urgents.append(is_urgent)

        audio_speed = 1.0
        rate = rates[idx]
        if ref_rate > 0 and rate is not None:
            ratio = rate / ref_rate
            if ratio > 1.14:
                # Nói nhanh hơn trung vị -> đẩy tốc độ mượt lên [1.04, 1.16]
                audio_speed = min(1.16, 1.0 + (ratio - 1.10) * 0.32)
            elif ratio < 0.86 and not is_urgent:
                # Chỉ làm chậm nhẹ khi khe thời gian thực sự dư dả (>= 25% so với ước lượng đọc)
                words = len((cue.speak_text or cue.text or "").split())
                est_vi_ms = max(600, int(words * 285))
                slot_ms = cue.slot_max_ms or cue.duration_ms
                if slot_ms >= max(cue.duration_ms, est_vi_ms) * 1.25:
                    audio_speed = max(0.94, 1.0 - (0.90 - ratio) * 0.25)

        # Kết hợp tốc độ đo từ phim và ngữ cảnh hành động
        if is_urgent:
            eff = max(audio_speed, ctx_speed)
            if audio_speed > 1.06:
                eff = min(1.18, max(eff, audio_speed + 0.03))
        else:
            eff = audio_speed

        eff = round(float(np.clip(eff, 0.94, 1.18)), 2)
        if 0.98 <= eff <= 1.03:
            eff = 1.0
        speeds.append(eff)

    sped_up = sum(1 for s in speeds if s > 1.03)
    slowed = sum(1 for s in speeds if s < 0.98)
    urgent_cnt = sum(1 for u in urgents if u)
    return speeds, urgents, AdaptivePacingReport(
        applied=(sped_up > 0 or slowed > 0 or urgent_cnt > 0),
        mode=mode,
        cues_measured=len(valid_rates),
        cues_sped_up=sped_up,
        cues_slowed_down=slowed,
        cues_urgent=urgent_cnt,
        ref_rate=round(ref_rate, 2),
        min_speed=min(speeds),
        max_speed=max(speeds),
    )


def apply_adaptive_cue_pacing(
    cues: Sequence[SubtitleCue],
    video_source: str | None = None,
    base_audio_index: int = 0,
    base_channels: int = 6,
) -> AdaptivePacingReport:
    """Đo tốc độ nói thực từ phim (nếu có video local) + ngữ cảnh hành động rồi gán trực tiếp vào cue.speed."""
    env_db: np.ndarray | None = None
    if video_source and Path(video_source).is_file():
        try:
            env_db, _ = _extract_reference_envelope_db(
                video_source,
                base_audio_index=base_audio_index,
                base_channels=base_channels,
                frame_ms=20,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Adaptive cue pacing fallback sang context-only: %s", exc)
            env_db = None

    speeds, urgents, report = compute_cue_speeds(env_db, cues, frame_ms=20)
    if not report.applied:
        return report

    for cue, spd, is_urg in zip(cues, speeds, urgents):
        if cue.speed is None and spd != 1.0:
            cue.speed = spd
        if is_urg:
            cue.tension = max(float(getattr(cue, "tension", 0.5) or 0.5), 0.85)
    return report
