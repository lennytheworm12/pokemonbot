"""Agent wrappers around `SearchEngine` and `MctsSearchEngine` for `play_battles` and `scripts/rate.py`."""
from __future__ import annotations

import random
from typing import Any

import torch

from ..actions import Action, team_order_choice
from ..decision import Decision
from ..search.engine import SearchConfig, SearchEngine, SearchStats
from ..search.mcts import MctsConfig, MctsSearchEngine, MctsStats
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


class MctsSearchAgent(Agent):
    """Batched wavefront SM-MCTS agent (`MctsSearchEngine`) for `play_battles` and `rate.py`."""

    needs_features = True
    needs_belief = True
    belief_sets = 8
    encode_in_worker = False

    def __init__(self, engine: MctsSearchEngine) -> None:
        self.engine = engine

    @staticmethod
    def from_checkpoint(
        path: str,
        opp_ckpt: str | None = None,
        device: str | torch.device = "cpu",
        config: MctsConfig | None = None,
    ) -> "MctsSearchAgent":
        from ..imitation.train import load_policy

        model, encoder, meta = load_policy(path, device)
        opp_model, opp_encoder = None, None
        if opp_ckpt is not None:
            opp_model, opp_encoder, _ = load_policy(opp_ckpt, device)
        window = int(meta.get("train", {}).get("window", 32))
        engine = MctsSearchEngine(
            model=model,
            encoder=encoder,
            opp_model=opp_model,
            opp_encoder=opp_encoder,
            window=window,
            device=device,
            config=config or MctsConfig(),
        )
        return MctsSearchAgent(engine)

    @property
    def stats(self) -> MctsStats:
        return self.engine.stats

    def end_battle(self, battle: object) -> None:
        self.engine.end_battle(battle)

    def close(self) -> None:
        self.engine.close()

    def choose(self, d: Decision, rng: random.Random) -> Action:
        return self.engine.choose(d, rng)

    def act_many(self, items: list[tuple[Decision, random.Random]]) -> list[str]:
        out: list[str] = [""] * len(items)
        live_idxs: list[int] = []
        live_items: list[tuple[Decision, random.Random]] = []
        for i, (d, rng) in enumerate(items):
            if d.is_team_preview:
                out[i] = team_order_choice(self.team_order(d, rng))
            else:
                assert d.legal, f"no legal actions for request {d.request}"
                live_idxs.append(i)
                live_items.append((d, rng))
        if live_items:
            actions = self.engine.choose_many(live_items)
            for idx, (d, _rng), act in zip(live_idxs, live_items, actions):
                assert act in d.legal, f"MctsSearchAgent chose illegal {act}"
                out[idx] = act.to_choice()
        return out
