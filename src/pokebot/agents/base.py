from __future__ import annotations

import random

from ..actions import Action, team_order_choice
from ..decision import Decision


class Agent:
    """A policy: maps one decision to one Showdown choice string.

    Agents keep no per-battle state, so one instance can play thousands of battles at once.
    Randomness comes in as `rng` (owned by the runner, seeded per battle and side) so every
    battle can be replayed exactly from its seed.
    """

    #: Whether this agent needs damage-calc features (they cost sim throughput).
    needs_features: bool = False
    #: Whether this agent wants the belief over opponent sets (`obs["belief"]`); when the
    #: agent also uses features, they then average over the belief instead of one guess.
    needs_belief: bool = False

    def act(self, d: Decision, rng: random.Random) -> str:
        if d.is_team_preview:
            return team_order_choice(self.team_order(d, rng))
        assert d.legal, f"no legal actions for request {d.request}"
        action = self.choose(d, rng)
        assert action in d.legal, f"{type(self).__name__} chose illegal {action}"
        return action.to_choice()

    def team_order(self, d: Decision, rng: random.Random) -> list[int]:
        """Lead with the team as written."""
        return list(range(d.team_size))

    def choose(self, d: Decision, rng: random.Random) -> Action:
        raise NotImplementedError
