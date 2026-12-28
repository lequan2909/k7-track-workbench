"""Tests for Character Ensemble and Voice Identity Lock (Slice 2)."""

from thuyet_minh.director.ensemble import (
    CharacterEnsemble,
)


def test_ensemble_loading():
    ensemble = CharacterEnsemble.default()
    assert len(ensemble.actors) == 12
    assert sum(a.gender == "male" for a in ensemble.actors) == 6
    assert sum(a.gender == "female" for a in ensemble.actors) == 6
