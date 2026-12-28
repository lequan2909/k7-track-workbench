"""Director module for cinematic acting direction and scene analysis."""

from thuyet_minh.director.dynamic_bank import (
    DynamicReferenceBank,
    validate_and_trim_audio,
)
from thuyet_minh.director.ensemble import (
    CharacterActor,
    CharacterEnsemble,
)

__all__ = [
    "CharacterActor",
    "CharacterEnsemble",
    "DynamicReferenceBank",
    "validate_and_trim_audio",
]
