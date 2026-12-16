from __future__ import annotations

import random

from ..actions import Action
from ..decision import Decision
from .base import Agent


def expected_damage(move_feat: dict, tera: bool = False) -> float:
    """Mean of the calc's damage range, as a fraction of the target's max HP, times accuracy."""
    lo, hi = move_feat["tera_dmg"] if tera else move_feat["dmg"]
    acc = move_feat.get("accuracy")
    return (lo + hi) / 2 * (1.0 if acc is None else acc)


class MaxDamageAgent(Agent):
    """Always clicks the move with the highest expected damage (no Tera, no switching by choice)."""

    needs_features = True

    def choose(self, d: Decision, rng: random.Random) -> Action:
        moves = [a for a in d.legal if a.is_move and not a.is_tera]
        feats = d.features and d.features.get("moves")
        if not moves or not feats:
            return rng.choice(d.legal)  # forced switch, or nothing to compare against
        return max(moves, key=lambda a: (expected_damage(feats[a.move_slot]), -a.index))
