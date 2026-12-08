"""Where battle teams come from.

Training will draw opponents from a `TeamSource`. Today the only source is a fixed pool of
hand-written meta teams. The plan is to add sources that mutate those teams (swap a member
for a likely teammate from Smogon usage stats, or for a similar Pokemon picked at random)
so the agent sees many plausible variants instead of memorising a handful of teams; any such
source only has to implement `sample`.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

TEAMS_DIR = Path(__file__).resolve().parents[2] / "teams"


@dataclass(frozen=True)
class Team:
    name: str
    text: str  # Showdown export format; the sim validates and packs it


class TeamSource(Protocol):
    def sample(self, rng: random.Random) -> Team: ...


@dataclass(frozen=True)
class FixedPool:
    teams: tuple[Team, ...]

    def __post_init__(self) -> None:
        assert self.teams, "empty team pool"

    def sample(self, rng: random.Random) -> Team:
        return rng.choice(self.teams)

    def names(self) -> list[str]:
        return [t.name for t in self.teams]

    def get(self, name: str) -> Team:
        return next(t for t in self.teams if t.name == name)


def load_dir(path: Path) -> FixedPool:
    files = sorted(path.glob("*.txt"))
    return FixedPool(tuple(Team(f.stem, f.read_text(encoding="utf-8")) for f in files))
