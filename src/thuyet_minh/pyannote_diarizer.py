"""Tách người nói bằng pyannote/speaker-diarization-3.1 trên Colab GPU.

Luồng Hybrid:
1. Tách riêng kênh Center (FC) 16 kHz mono từ video 5.1 để loại bỏ nhạc nền/hiệu ứng.
2. Chạy pyannote/speaker-diarization-3.1 trên chính phiên Colab GPU của job (`tm-<job_id>`).
3. Khớp mốc thời gian từng câu phụ đề với `SPEAKER_XX` + đo cao độ F0 làm gợi ý phụ cho AGY Voice Director.
4. Giữ nguyên phiên Colab đang mở để bước VieNeu-TTS 48 kHz phía sau tái sử dụng (chỉ 1 phiên Colab/job).
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from thuyet_minh.media_ffmpeg import require_binary
from thuyet_minh.models import SubtitleCue

logger = logging.getLogger(__name__)

_COLAB_PYANNOTE_SCRIPT = r'''
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# PyTorch >= 2.6 mặc định weights_only=True khiến checkpoint pyannote 3.1 lỗi khi nạp
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def _shim_torchaudio_for_pyannote() -> None:
    """Bù API đã bị gỡ ở torchaudio >= 2.9 trên Colab (AudioMetaData, list_audio_backends, info)."""
    import soundfile as sf
    import torchaudio

    if not hasattr(torchaudio, "AudioMetaData"):
        @dataclass
        class _AudioMetaData:
            sample_rate: int
            num_frames: int
            num_channels: int
            bits_per_sample: int = 16
            encoding: str = "PCM_S"

        torchaudio.AudioMetaData = _AudioMetaData

    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]

    if not hasattr(torchaudio, "info"):
        def _sf_info(filepath, *args, **kwargs):
            st = sf.info(str(filepath))
            return torchaudio.AudioMetaData(
                sample_rate=int(st.samplerate),
                num_frames=int(st.frames),
                num_channels=int(st.channels),
            )

        torchaudio.info = _sf_info


def _ensure_pyannote_deps() -> None:
    try:
        import librosa  # noqa: F401
        import soundfile  # noqa: F401
        ver = importlib.metadata.version("pyannote.audio")
        if ver.startswith("3."):
            return
    except Exception:
        pass

    print("[pyannote] Installing pyannote.audio==3.3.2 and audio deps...", flush=True)
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "pyannote.audio==3.3.2",
        "transformers<5",
        "huggingface_hub<1.0",
        "soundfile",
        "librosa",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tail = "\n".join(((res.stderr or "") + "\n" + (res.stdout or "")).strip().splitlines()[-20:])
        raise RuntimeError(f"pip install pyannote.audio==3.3.2 failed (exit {res.returncode}):\n{tail}")


_ensure_pyannote_deps()
_shim_torchaudio_for_pyannote()

import librosa
import numpy as np
import soundfile as sf
import torch
from pyannote.audio import Pipeline

HF_TOKEN = os.environ["HF_TOKEN"]
CENTER_WAV = "/content/pyannote_center_16k.wav"
OUT_JSON = "/content/pyannote_diarization.json"

t0 = time.time()
try:
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=HF_TOKEN)
except TypeError:
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=HF_TOKEN)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pipeline.to(device)
print(f"[pyannote] Loaded 3.1 on {device} in {time.time() - t0:.1f}s", flush=True)

t1 = time.time()
wav_16k, sr_16k = sf.read(CENTER_WAV, dtype="float32")
if wav_16k.ndim > 1:
    wav_16k = wav_16k.mean(axis=1)
waveform_tensor = torch.from_numpy(wav_16k).unsqueeze(0)
diar_out = pipeline({"waveform": waveform_tensor, "sample_rate": sr_16k})
annotation = getattr(diar_out, "speaker_diarization", diar_out)

segments = []
spk_segs = defaultdict(list)
for turn, _, spk in annotation.itertracks(yield_label=True):
    a, b, s = float(turn.start), float(turn.end), str(spk)
    segments.append({"start": round(a, 3), "end": round(b, 3), "speaker": s})
    if (b - a) >= 0.4:
        spk_segs[s].append((a, b))

print(
    f"[pyannote] Diarized {len(segments)} segments across {len(spk_segs)} speakers in {time.time() - t1:.1f}s",
    flush=True,
)

# Giải phóng VRAM & RAM để nhường máy cho TTS chạy tiếp trên cùng phiên Colab
del pipeline, diar_out, annotation, waveform_tensor
import gc
gc.collect()
torch.cuda.empty_cache()

# Đo median F0 (Hz) cho từng speaker làm gợi ý âm học phụ
speaker_f0 = {}
for spk, seg_list in spk_segs.items():
    f0_vals = []
    acc = 0.0
    for a, b in sorted(seg_list, key=lambda x: -(x[1] - x[0])):
        seg = wav_16k[max(0, int(a * sr_16k)) : min(len(wav_16k), int(b * sr_16k))]
        if len(seg) < int(0.3 * sr_16k):
            continue
        f0 = librosa.yin(seg, fmin=65, fmax=360, sr=sr_16k)
        rms = librosa.feature.rms(y=seg)[0]
        m = min(len(f0), len(rms))
        f0, rms = f0[:m], rms[:m]
        thr = float(np.percentile(rms, 40)) if m else 0.0
        valid = f0[(rms >= thr) & (f0 > 70) & (f0 < 350)]
        if len(valid):
            f0_vals.extend(valid.tolist())
        acc += (b - a)
        if acc >= 15.0:
            break
    speaker_f0[spk] = round(float(np.median(f0_vals)), 1) if f0_vals else 0.0

clean_clips = {}
if os.environ.get("VERIFY_WITH_WHISPER", "0") == "1":
    try:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            print("[whisper-v3] Installing faster-whisper...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "faster-whisper"])
        from faster_whisper import WhisperModel

        parsed_all = [(float(s["start"]), float(s["end"]), str(s["speaker"])) for s in segments]
        top_speakers = sorted(spk_segs.items(), key=lambda item: -sum(b - a for a, b in item[1]))[:8]
        candidates_by_spk = {}
        for spk, seg_list in top_speakers:
            others = [(oa, ob) for oa, ob, os_id in parsed_all if os_id != spk]
            cands = []
            for a, b in sorted(seg_list, key=lambda x: -(x[1] - x[0])):
                if (b - a) < 2.2:
                    continue
                if any(min(b + 0.15, ob) > max(a - 0.15, oa) for oa, ob in others):
                    continue
                clip_end = min(b, a + 7.0)
                seg_wav = wav_16k[max(0, int(a * sr_16k)) : min(len(wav_16k), int(clip_end * sr_16k))]
                if len(seg_wav) < int(2.0 * sr_16k):
                    continue
                rms_val = float(np.sqrt(np.mean(seg_wav * seg_wav) + 1e-9))
                peak_val = float(np.max(np.abs(seg_wav)))
                if rms_val < 0.012 or peak_val > 0.99:
                    continue
                cands.append((a, clip_end, seg_wav))
                if len(cands) >= 4:
                    break
            if cands:
                candidates_by_spk[spk] = cands

        if candidates_by_spk:
            tw0 = time.time()
            w_device = "cuda" if torch.cuda.is_available() else "cpu"
            w_ctype = "float16" if w_device == "cuda" else "int8"
            try:
                w_model = WhisperModel("large-v3", device=w_device, compute_type=w_ctype)
            except Exception as gpu_w_exc:
                print(f"[whisper-v3] CUDA unavailable ({gpu_w_exc}), fallback CPU int8...", flush=True)
                w_model = WhisperModel("large-v3", device="cpu", compute_type="int8")
            for spk, cands in candidates_by_spk.items():
                scored = []
                for a, b, seg_wav in cands:
                    w_segs, _ = w_model.transcribe(
                        seg_wav,
                        vad_filter=False,
                        condition_on_previous_text=False,
                    )
                    w_list = list(w_segs)
                    txt = " ".join((ws.text or "").strip() for ws in w_list).strip()
                    if not txt or len(txt.split()) < 2:
                        continue
                    avg_no_speech = float(np.mean([float(getattr(ws, "no_speech_prob", 0.5)) for ws in w_list]))
                    if avg_no_speech > 0.45:
                        continue
                    dur = b - a
                    len_bonus = 0.25 if 3.5 <= dur <= 7.0 else 0.0
                    score = round((1.0 - avg_no_speech) + len_bonus - 0.03 * abs(dur - 5.5), 4)
                    scored.append({"start": round(a, 3), "end": round(b, 3), "score": score, "text": txt[:120]})
                if scored:
                    scored.sort(key=lambda x: -x["score"])
                    clean_clips[spk] = scored
            del w_model
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[whisper-v3] Scored clean clone clips for {len(clean_clips)} speakers in {time.time() - tw0:.1f}s", flush=True)
    except Exception as w_exc:
        print(f"[whisper-v3] Warning: clean clip scoring skipped ({w_exc})", flush=True)

Path(OUT_JSON).write_text(
    json.dumps({"segments": segments, "speaker_f0": speaker_f0, "clean_clips": clean_clips}, ensure_ascii=False),
    encoding="utf-8",
)
print(f"[pyannote] Saved {OUT_JSON}", flush=True)
'''


def extract_center_audio_16k(
    video_source: str | Path,
    out_wav: Path,
    *,
    audio_index: int = 0,
    channels: int = 6,
) -> Path:
    """Trích kênh Center (FC) 16 kHz mono từ video 5.1 (hoặc downmix mono nếu stereo)."""
    ffmpeg = require_binary("ffmpeg")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    af = "pan=mono|c0=FC" if channels >= 6 else "aresample=16000"
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_source),
        "-map",
        f"0:a:{audio_index}",
        "-af",
        af,
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    return out_wav


def run_pyannote_on_colab(
    runner: Any,
    center_wav: Path,
    work_dir: Path,
    hf_token: str,
    log_cb: Callable[[str], None] | None = None,
    verify_with_whisper: bool = False,
) -> dict[str, Any]:
    """Chạy pyannote/speaker-diarization-3.1 trên phiên Colab GPU của job và giữ phiên mở."""
    if not hf_token.strip():
        raise ValueError("Thiếu hf_token cho pyannote/speaker-diarization-3.1")
    if not center_wav.is_file() or center_wav.stat().st_size == 0:
        raise FileNotFoundError(f"Không tìm thấy file audio Center: {center_wav}")

    if not runner.session_alive():
        if log_cb:
            log_cb(f"🔊 [Pyannote 3.1] Đang mở phiên Colab GPU `{runner.session_name}` để tách người nói...")
        runner.start_gpu_session(log_cb=log_cb)
    elif log_cb:
        log_cb(f"🔊 [Pyannote 3.1] Dùng lại phiên Colab `{runner.session_name}` đang mở...")

    if log_cb:
        size_mb = center_wav.stat().st_size / (1024 * 1024)
        log_cb(f"🔊 [Pyannote 3.1] Đang đẩy track thoại Center ({size_mb:.1f} MB) và chạy tách người nói...")

    script_path = work_dir / "run_pyannote_worker.py"
    script_path.write_text(_COLAB_PYANNOTE_SCRIPT, encoding="utf-8")

    exec_detail = ""
    try:
        runner._run_colab(
            ["upload", "-s", runner.session_name, str(center_wav), "/content/pyannote_center_16k.wav"],
            timeout=180,
        )
        exec_res = runner._run_colab(
            [
                "exec",
                "-s",
                runner.session_name,
                "--timeout",
                "900",
                "--env",
                f"HF_TOKEN={hf_token.strip()}",
                "--env",
                f"VERIFY_WITH_WHISPER={'1' if verify_with_whisper else '0'}",
                "-f",
                str(script_path),
            ],
            timeout=960,
        )
        exec_out = (getattr(exec_res, "stdout", "") or "").strip()
        exec_err = (getattr(exec_res, "stderr", "") or "").strip()
        exec_detail = (exec_err + "\n" + exec_out).strip()
        if log_cb and exec_out:
            for ln in exec_out.splitlines():
                if "[whisper-v3]" in ln:
                    log_cb(f"🎙️ {ln.strip()}")
        if exec_err and "[pyannote] Saved " not in exec_out:
            tail = " | ".join(exec_detail.splitlines()[-10:])
            raise RuntimeError(f"Colab Pyannote exec lỗi: {tail}")
    except subprocess.CalledProcessError as exc:
        detail = ((exc.stderr or "") + "\n" + (exc.stdout or "")).strip() or exec_detail
        tail = " | ".join(detail.splitlines()[-10:]) if detail else str(exc)
        raise RuntimeError(f"Colab Pyannote thất bại (exit {exc.returncode}): {tail}") from exc

    local_out = work_dir / "pyannote_diarization.json"
    try:
        runner._run_colab(
            ["download", "-s", runner.session_name, "/content/pyannote_diarization.json", str(local_out)],
            timeout=120,
        )
    except subprocess.CalledProcessError as exc:
        tail = " | ".join(exec_detail.splitlines()[-10:]) if exec_detail else str(exc)
        raise RuntimeError(f"Colab Pyannote không xuất được JSON ({tail})") from exc
    return json.loads(local_out.read_text(encoding="utf-8"))


def assign_pyannote_speakers_to_cues(
    cues: list[SubtitleCue],
    segments: list[dict[str, Any]],
    speaker_f0: dict[str, float] | None = None,
) -> tuple[dict[int, str], list[dict[str, Any]]]:
    """Khớp từng SubtitleCue với SPEAKER_XX có độ chồng lấn lớn nhất và lập bảng thống kê."""
    if not cues or not segments:
        return {}, []

    parsed_segs = [
        (float(s["start"]), float(s["end"]), str(s["speaker"]))
        for s in segments
        if s.get("speaker") and float(s.get("end", 0)) > float(s.get("start", 0))
    ]
    if not parsed_segs:
        return {}, []

    cue_speaker_map: dict[int, str] = {}
    for idx, c in enumerate(cues, 1):
        s0 = float(c.start_ms) / 1000.0
        s1 = float(c.end_ms) / 1000.0
        overlaps: Counter[str] = Counter()
        for a, b, spk in parsed_segs:
            ov = min(s1, b) - max(s0, a)
            if ov > 0:
                overlaps[spk] += ov
        if overlaps:
            chosen = overlaps.most_common(1)[0][0]
        else:
            mid = 0.5 * (s0 + s1)
            best_spk, best_dist = None, 2.0
            for a, b, spk in parsed_segs:
                dist = 0.0 if a <= mid <= b else min(abs(mid - a), abs(mid - b))
                if dist < best_dist:
                    best_dist, best_spk = dist, spk
            chosen = best_spk or parsed_segs[0][2]
        cue_speaker_map[idx] = chosen

    counts = Counter(cue_speaker_map.values())
    f0_map = speaker_f0 or {}
    summaries: list[dict[str, Any]] = []
    for spk, cnt in counts.most_common():
        samples = [c.text.strip() for i, c in enumerate(cues, 1) if cue_speaker_map.get(i) == spk and c.text.strip()][:5]
        summaries.append(
            {
                "speaker": spk,
                "lines": cnt,
                "median_f0_hz": round(float(f0_map.get(spk, 0.0)), 1),
                "samples": samples,
            }
        )
    return cue_speaker_map, summaries
