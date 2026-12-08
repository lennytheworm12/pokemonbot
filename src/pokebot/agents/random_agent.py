from __future__ import annotations

import random

from ..actions import Action
from ..decision import Decision
from .base import Agent


class RandomAgent(Agent):
    """Uniform over legal actions. The floor every other agent must beat."""

    def choose(self, d: Decision, rng: random.Random) -> Action:
        return rng.choice(d.legal)
