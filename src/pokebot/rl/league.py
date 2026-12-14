"""Who the learner plays: a league of opponents, AlphaStar style.

Each battle draws one opponent bucket by fixed shares, then a member inside it:

    self       the current policy on both sides (both sides' decisions are trained on)
    past       frozen snapshots of the learner, picked by prioritized fictitious self-play
               (PFSP): weight (1 - win rate)^p, so the snapshots it still loses to come up
               most, and ones it beats every time almost never
    anchor     the frozen BC policies (bc2...): guards against forgetting how humans play
    baseline   rule-based bots (heuristic_belief, heuristic, maxdmg): cheap exploit checks
    exploiter  frozen exploiters: agents trained only to beat this learner (picked by PFSP)
    target     exploiter runs only: snapshots of the main agent being exploited (the newest
               `max_target`, by PFSP)

Win rates per member are exponential moving averages of the learner's results, so PFSP
follows the learner as it improves. The league is saved with the training state.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any


PFSP_KINDS = ("past", "exploiter", "target")  # picked by PFSP (anchors too with pfsp_anchors)


@dataclass
class Member:
    name: str
    kind: str                 # "past" | "anchor" | "baseline" | "exploiter" | "target"
    ckpt: str | None = None   # checkpoints only
    agent: str | None = None  # baseline name in pokebot.agents.AGENTS
    winrate: float = 0.5      # learner's EMA score against it
    games: int = 0
    added_iter: int = 0


@dataclass
class LeagueConfig:
    self_share: float = 0.35
    past_share: float = 0.30
    anchor_share: float = 0.20
    baseline_share: float = 0.15
    pfsp_power: float = 2.0
    ema: float = 0.05         # weight of each new game in a member's win rate
    max_past: int = 30        # oldest snapshots beyond this are dropped from sampling
    pfsp_anchors: bool = False  # also pick among several anchors by PFSP (default: uniformly)
    exploiter_share: float = 0.0
    target_share: float = 0.0
    max_target: int = 3       # exploiter runs: how many of the target's newest snapshots stay in play
    max_exploiters: int = 20  # oldest exploiters beyond this are dropped from sampling


@dataclass
class League:
    cfg: LeagueConfig = field(default_factory=LeagueConfig)
    members: dict[str, Member] = field(default_factory=dict)

    def add(self, m: Member) -> None:
        self.members[m.name] = m

    def of_kind(self, kind: str) -> list[Member]:
        ms = [m for m in self.members.values() if m.kind == kind]
        cap = {"past": self.cfg.max_past, "target": self.cfg.max_target,
               "exploiter": self.cfg.max_exploiters}.get(kind)
        if cap is not None:
            ms = sorted(ms, key=lambda m: m.added_iter)[-cap:] if cap > 0 else []
        return ms

    def newest(self, kind: str) -> Member | None:
        ms = self.of_kind(kind)
        return ms[-1] if ms else None

    def sample(self, rng: random.Random) -> str:
        """Name of the opponent for one battle; "self" for self-play."""
        buckets = [("self", self.cfg.self_share), ("past", self.cfg.past_share),
                   ("anchor", self.cfg.anchor_share), ("baseline", self.cfg.baseline_share),
                   ("exploiter", self.cfg.exploiter_share), ("target", self.cfg.target_share)]
        buckets = [(k, w) for k, w in buckets if w > 0 and (k == "self" or self.of_kind(k))]
        kind = rng.choices([k for k, _ in buckets], weights=[w for _, w in buckets])[0]
        if kind == "self":
            return "self"
        ms = self.of_kind(kind)
        if kind in PFSP_KINDS or (kind == "anchor" and self.cfg.pfsp_anchors):
            w = [max(1e-3, (1 - m.winrate)) ** self.cfg.pfsp_power for m in ms]
        else:
            w = [1.0] * len(ms)
        return rng.choices(ms, weights=w)[0].name

    def record(self, name: str, score: float) -> None:
        """score: the learner's result against `name` (1 win, 0.5 tie, 0 loss)."""
        m = self.members.get(name)
        if m is None:
            return
        m.games += 1
        m.winrate += self.cfg.ema * (score - m.winrate)

    def to_dict(self) -> dict[str, Any]:
        return {"cfg": asdict(self.cfg), "members": [asdict(m) for m in self.members.values()]}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "League":
        lg = League(LeagueConfig(**d["cfg"]))  # fields added later keep their defaults
        for m in d["members"]:
            lg.add(Member(**m))
        return lg
