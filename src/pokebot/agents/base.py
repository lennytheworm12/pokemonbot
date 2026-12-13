from __future__ import annotations

import random
from typing import Any

from ..actions import Action, team_order_choice
from ..decision import Decision


class Agent:
    """A policy: maps one decision to one Showdown choice string.

    Rule-based agents keep no per-battle state, so one instance can play thousands of battles
    at once. Agents that remember the battle so far (the learned policy) key their memory on
    `Decision.battle` and drop it in `end_battle`.
    Randomness comes in as `rng` (owned by the runner, seeded per battle and side) so every
    battle can be replayed exactly from its seed.
    """

    #: Whether this agent needs damage-calc features (they cost sim throughput).
    needs_features: bool = False
    #: Whether this agent wants the belief over opponent sets (`obs["belief"]`); when the
    #: agent also uses features, they then average over the belief instead of one guess.
    needs_belief: bool = False
    #: Whether this agent reads the belief-only party features `opp_best_dmg_exp` and
    #: `p_outspeed` (costly; the learned policy's encoder doesn't use them).
    needs_feature_extras: bool = False
    #: How many of the likeliest complete sets each belief entry lists (`MonBelief.sets`).
    belief_sets: int = 8
    #: Whether this agent reads the raw Showdown protocol (`Decision.protocol`, and the final
    #: lines through `protocol_end`), like an external bot connected to a server would.
    needs_protocol: bool = False

    def worker_encoder(self) -> tuple[str, dict[str, Any]] | None:
        """(id, spec) of a state encoding the sim worker should compute for this agent's
        decisions (sim/src/encode.mjs); they then arrive as Decision.encoded, not obs."""
        return None

    def act(self, d: Decision, rng: random.Random) -> str:
        if d.is_team_preview:
            return team_order_choice(self.team_order(d, rng))
        assert d.legal, f"no legal actions for request {d.request}"
        action = self.choose(d, rng)
        assert action in d.legal, f"{type(self).__name__} chose illegal {action}"
        return action.to_choice()

    def act_many(self, items: list[tuple[Decision, random.Random]]) -> list[str]:
        """Several decisions at once (from different battles); learned agents batch them."""
        return [self.act(d, rng) for d, rng in items]

    def end_battle(self, battle: object) -> None:
        """The battle is over; forget anything kept about it."""

    def protocol_end(self, battle: object, side: str, lines: list[str]) -> None:
        """For needs_protocol agents: the protocol lines that ended the battle (including |win|)."""

    def team_order(self, d: Decision, rng: random.Random) -> list[int]:
        """Lead with the team as written."""
        return list(range(d.team_size))

    def choose(self, d: Decision, rng: random.Random) -> Action:
        raise NotImplementedError
