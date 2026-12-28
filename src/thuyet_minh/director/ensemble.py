"""Character Ensemble and Voice Identity Lock management."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class CharacterActor(BaseModel):
    """Profile of a dedicated voice actor in the 12-character ensemble."""

    voice_id: str = Field(..., description="Unique speaker identifier matching dynamic bank directory")
    name: str = Field(..., description="Vietnamese localized screen name")
    gender: str = Field(..., description="'male' or 'female'")
    age_group: str = Field("adult", description="'young_adult', 'adult', or 'senior'")
    archetype: str = Field("standard", description="Acting archetype")
    timbre: str = Field("", description="Vocal timbre and acoustic texture")
    personality: str = Field("", description="Core personality traits")
    best_roles: list[str] = Field(default_factory=list, description="Keywords for automated role casting")
    identity_lock: bool = Field(True, description="Enforce consistent voice throughout the entire movie")


class CharacterEnsemble:
    """Manages the 12-character voice ensemble and handles role-based automated casting."""

    CONFIG_PATH = Path(__file__).parent.parent / "config" / "characters_ensemble.json"

    def __init__(self, actors: list[CharacterActor]) -> None:
        self.actors: list[CharacterActor] = actors

    @classmethod
    def default(cls) -> CharacterEnsemble:
        """Load the standard 12-character ensemble configuration."""
        if cls.CONFIG_PATH.is_file():
            data = json.loads(cls.CONFIG_PATH.read_text(encoding="utf-8"))
            raw_list = data.get("ensemble") or []
            actors = []
            for item in raw_list:
                item_dict = dict(item)
                if "id" in item_dict and "voice_id" not in item_dict:
                    item_dict["voice_id"] = item_dict.pop("id")
                actors.append(CharacterActor(**item_dict))
            return cls(actors)

        return cls([])
