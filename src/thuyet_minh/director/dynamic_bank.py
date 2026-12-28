"""Dynamic Reference Bank: Management, validation, and retrieval of emotional audio prompts."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np


def validate_and_trim_audio(
    samples: np.ndarray,
    sample_rate: int,
    min_sec: float = 5.0,
    max_sec: float = 7.0,
) -> tuple[np.ndarray, int]:
    """Validate, trim, or extend audio samples to strictly fit within [min_sec, max_sec].

    - If duration < min_sec: Repeat and concatenate the audio until it reaches min_sec.
    - If duration > max_sec: Trim the audio strictly at max_sec.
    - If min_sec <= duration <= max_sec: Keep the audio intact.
    """
    total_samples = len(samples)
    duration_sec = total_samples / float(sample_rate)

    if duration_sec > max_sec:
        cutoff = int(max_sec * sample_rate)
        return samples[:cutoff], sample_rate

    if duration_sec < min_sec:
        # Repeat until at least min_sec
        repeat_count = int(np.ceil(min_sec / max_sec if duration_sec == 0 else min_sec / duration_sec))
        extended = np.tile(samples, max(2, repeat_count))
        # Ensure it doesn't overshoot max_sec
        cutoff = int(max_sec * sample_rate)
        if len(extended) > cutoff:
            extended = extended[:cutoff]
        return extended, sample_rate

    return samples, sample_rate


class DynamicReferenceBank:
    """Manages multi-speaker, multi-emotion reference audio files for TTS voice cloning."""

    DEFAULT_MALE_SPEAKER = "fenrir"
    DEFAULT_FEMALE_SPEAKER = "ly"

    EMOTION_FALLBACK_MAP: ClassVar[dict[str, list[str]]] = {
        "anger": ["angry", "normal"],
        "angry": ["normal"],
        "happiness": ["happy", "normal"],
        "happy": ["normal"],
        "sadness": ["sad", "normal"],
        "sad": ["normal"],
        "fear": ["sad", "angry", "normal"],
        "anxiety": ["sad", "angry", "normal"],
        "neutral": ["normal"],
        "normal": [],
    }

    def __init__(self, bank_dir: Path | str) -> None:
        self.bank_dir = Path(bank_dir)

    def get_clip(
        self,
        speaker: str,
        emotion: str = "normal",
        default_gender: str = "male",
    ) -> Path:
        """Retrieve the exact or fallback emotional audio clip path for a speaker."""
        spk_clean = speaker.strip().lower()
        emo_clean = emotion.strip().lower()

        spk_dir = self.bank_dir / spk_clean
        if not spk_dir.is_dir():
            # Fallback to default speaker by gender
            fallback_spk = (
                self.DEFAULT_FEMALE_SPEAKER
                if default_gender.strip().lower() == "female"
                else self.DEFAULT_MALE_SPEAKER
            )
            spk_dir = self.bank_dir / fallback_spk

        # 1. Exact match
        exact_wav = spk_dir / f"{emo_clean}.wav"
        if exact_wav.is_file():
            return exact_wav

        # 2. Check fallback emotions
        candidate_emotions = self.EMOTION_FALLBACK_MAP.get(emo_clean, ["normal"])
        for candidate in candidate_emotions:
            candidate_wav = spk_dir / f"{candidate}.wav"
            if candidate_wav.is_file():
                return candidate_wav

        # 3. Check normal.wav
        normal_wav = spk_dir / "normal.wav"
        if normal_wav.is_file():
            return normal_wav

        # 4. Fallback to any .wav in speaker directory
        wavs = list(spk_dir.glob("*.wav"))
        if wavs:
            return wavs[0]

        return spk_dir / f"{emo_clean}.wav"
