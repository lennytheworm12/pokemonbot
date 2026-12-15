"""Agent wrapper around `SearchEngine` for `play_battles` and `scripts/rate.py`."""
from __future__ import annotations

import random
from typing import Any

import torch

from ..actions import Action
from ..decision import Decision
from ..search.engine import SearchConfig, SearchEngine, SearchStats
from .base import Agent


class SearchAgent(Agent):
    needs_features = True
    needs_belief = True
    belief_sets = 8
    encode_in_worker = False

    def __init__(self, engine: SearchEngine) -> None:
        self.engine = engine

    @staticmethod
    def from_checkpoint(
        path: str,
        opp_ckpt: str | None = None,
        device: str | torch.device = "cpu",
        config: SearchConfig | None = None,
    ) -> "SearchAgent":
        from ..imitation.train import load_policy

        model, encoder, meta = load_policy(path, device)
        opp_model, opp_encoder = None, None
        if opp_ckpt is not None:
            opp_model, opp_encoder, _ = load_policy(opp_ckpt, device)
        window = int(meta.get("train", {}).get("window", 32))
        engine = SearchEngine(
            model=model,
            encoder=encoder,
            opp_model=opp_model,
            opp_encoder=opp_encoder,
            window=window,
            device=device,
            config=config or SearchConfig(),
        )
        return SearchAgent(engine)

    @property
    def stats(self) -> SearchStats:
        return self.engine.stats

    def end_battle(self, battle: object) -> None:
        self.engine.end_battle(battle)

    def choose(self, d: Decision, rng: random.Random) -> Action:
        return self.engine.choose(d, rng)
