"""Subprocess worker cho pyannote/speaker-diarization-3.1 trên GPU Local.

Khi kết thúc tiến trình, Windows/Linux tự giải phóng 100% RAM và 100% VRAM.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from pyannote.audio import Pipeline


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: worker_pyannote.py <in_wav_16k> <out_json>")
    in_wav = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise SystemExit("Missing HF_TOKEN")

    t0 = time.time()
    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
    except TypeError:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline.to(device)
    print(f"[pc_pyannote] Loaded 3.1 on {device} in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    wav_16k, sr_16k = sf.read(str(in_wav), dtype="float32")
    if wav_16k.ndim > 1:
        wav_16k = wav_16k.mean(axis=1)
    waveform_tensor = torch.from_numpy(wav_16k).unsqueeze(0)
    diar_out = pipeline({"waveform": waveform_tensor, "sample_rate": sr_16k})
    annotation = getattr(diar_out, "speaker_diarization", diar_out)

    segments: list[dict] = []
    spk_segs: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for turn, _, spk in annotation.itertracks(yield_label=True):
        a, b, s = float(turn.start), float(turn.end), str(spk)
        segments.append({"start": round(a, 3), "end": round(b, 3), "speaker": s})
        if (b - a) >= 0.4:
            spk_segs[s].append((a, b))

    print(
        f"[pc_pyannote] Diarized {len(segments)} segments across {len(spk_segs)} speakers in {time.time() - t1:.1f}s",
        flush=True,
    )

    speaker_f0: dict[str, float] = {}
    for spk, seg_list in spk_segs.items():
        f0_vals: list[float] = []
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

    out_json.write_text(
        json.dumps({"segments": segments, "speaker_f0": speaker_f0}, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
