"""Smogon usage statistics: what the ladder actually plays.

Source: Smogon's monthly ladder stats, as processed by pkmn (https://github.com/pkmn/smogon,
format described in https://github.com/pkmn/stats/blob/main/stats/OUTPUT.md). Per species we
keep how often it's on a team and, given that it is, the share of its abilities, items, Tera
types, EV spreads, moves and teammates. `teammates[B]` for species A is P(B on team | A on team).

The stats lag the banlist (a Pokemon banned mid-month still shows up), so `prune_illegal`
asks the sim's validator which species, moves, items and abilities are actually allowed and
drops the rest. The stats themselves are public domain; they are downloaded into `data/usage/`
(not committed) by `fetch_stats`.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from .team_format import PokemonSet, export_set

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "usage"
SOURCES = (
    "https://raw.githubusercontent.com/pkmn/smogon/main/data/stats/{fmt}.json",
    "https://data.pkmn.cc/stats/{fmt}.json",
)

# A validator takes Showdown export texts and returns each one's list of errors ([] = legal).
Validate = Callable[[list[str]], list[list[str]]]


@dataclass(frozen=True)
class SpeciesUsage:
    name: str
    usage: float                 # share of teams with this species
    abilities: dict[str, float]
    items: dict[str, float]
    tera_types: dict[str, float]
    spreads: dict[str, float]    # "Nature:hp/atk/def/spa/spd/spe" -> share
    moves: dict[str, float]      # sums to ~4 (four moves per set)
    teammates: dict[str, float]  # P(teammate | this species)
    zero_atk_iv: bool = True     # False for event-only Pokemon with fixed IVs (Raging Bolt, Iron Crown)


@dataclass(frozen=True)
class UsageStats:
    format: str
    battles: int
    species: dict[str, SpeciesUsage] = field(repr=False)

    def __contains__(self, name: str) -> bool:
        return name in self.species

    def __getitem__(self, name: str) -> SpeciesUsage:
        return self.species[name]

    def usage(self, name: str) -> float:
        s = self.species.get(name)
        return s.usage if s else 0.0

    def lift(self, a: str, b: str, floor: float = 0.2) -> float:
        """How much more often b is on a team when a is: P(b | a) / P(b). 1 = unrelated.
        Pairs too rare to appear in the stats get `floor` (they're rarely played together)."""
        sa, ub = self.species.get(a), self.usage(b)
        if sa is None or ub <= 0:
            return 1.0
        p = sa.teammates.get(b)
        return max(p / ub, floor) if p else floor


def _top(d: dict[str, float] | None, min_share: float, drop=("", "Nothing", "nothing")) -> dict[str, float]:
    return {k: v for k, v in (d or {}).items() if v >= min_share and k not in drop}


def parse_stats(raw: dict, fmt: str, min_usage: float = 0.002, min_share: float = 0.01) -> UsageStats:
    """Keeps species on at least `min_usage` of teams, and options with at least `min_share`."""
    species = {}
    for name, d in raw["pokemon"].items():
        u = d["usage"]["weighted"]
        if u < min_usage:
            continue
        species[name] = SpeciesUsage(
            name=name,
            usage=u,
            abilities=_top(d.get("abilities"), min_share),
            items=_top(d.get("items"), min_share),
            tera_types=_top(d.get("teraTypes"), min_share),
            spreads=_top(d.get("spreads") or d.get("stats"), min_share),
            moves=_top(d.get("moves"), min_share),
            teammates=dict(d.get("teammates") or {}),
        )
    return UsageStats(fmt, raw.get("battles", 0), species)


def stats_path(fmt: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"{fmt}.json"


def fetch_stats(fmt: str, data_dir: Path = DATA_DIR, timeout_s: float = 60) -> Path:
    """Downloads the latest processed stats for `fmt` into `data_dir`; returns the path."""
    data_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in SOURCES:
        url = url.format(fmt=fmt)
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as r:
                body = r.read()
            json.loads(body)  # refuse to cache an error page
        except Exception as e:  # noqa: BLE001 - try the next mirror
            errors.append(f"{url}: {e}")
            continue
        path = stats_path(fmt, data_dir)
        path.write_bytes(body)
        return path
    raise RuntimeError("could not download usage stats:\n  " + "\n  ".join(errors))


def load_stats(fmt: str, data_dir: Path = DATA_DIR, fetch: bool = True, **kwargs) -> UsageStats:
    path = stats_path(fmt, data_dir)
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(f"{path} missing; run scripts/make_variants.py --fetch")
        fetch_stats(fmt, data_dir)
    return parse_stats(json.loads(path.read_text(encoding="utf-8")), fmt, **kwargs)


# --- legality ---------------------------------------------------------------------------------

def _probe(species: str, ability: str, move: str, item: str = "", ivs: dict | None = None) -> str:
    # 4 HP EVs: Showdown rejects sets with no EVs at all as a probable mistake.
    return export_set(PokemonSet(species=species, ability=ability, item=item, evs={"hp": 4},
                                 ivs=ivs or {}, moves=(move,) if move else ()))


def prune_illegal(stats: UsageStats, validate: Validate) -> tuple[UsageStats, dict[str, list[str]]]:
    """Drops every species, ability, item and move the format's validator rejects.

    Each option is checked on its own in a one-Pokemon probe team (species + one ability +
    one move + optionally one item), all in a single batch. Returns the pruned stats and a
    report of what was dropped.
    """
    probes: list[tuple[str, str, str]] = []  # (species, kind, option)
    texts: list[str] = []
    for sp in stats.species.values():
        if not sp.abilities or not sp.moves:
            continue
        ability = max(sp.abilities, key=sp.abilities.get)
        # Probe with and without the usual item: some formes need theirs (Ogerpon's masks).
        items = ("", max(sp.items, key=sp.items.get)) if sp.items else ("",)
        for it in items:
            for mv in sp.moves:
                probes.append((sp.name, "move", mv)); texts.append(_probe(sp.name, ability, mv, it))
            for ab in sp.abilities:
                for mv in sorted(sp.moves, key=sp.moves.get, reverse=True)[:3]:
                    probes.append((sp.name, "ability", ab)); texts.append(_probe(sp.name, ab, mv, it))
    ok: dict[tuple[str, str, str], bool] = {}
    for key, errs in zip(probes, validate(texts)):
        ok[key] = ok.get(key, False) or not errs
    # Items (and 0 Atk IVs) are probed with a move and ability already known to be legal.
    item_probes, item_texts = [], []
    for sp in stats.species.values():
        moves = [m for m in sp.moves if ok.get((sp.name, "move", m))]
        abilities = [a for a in sp.abilities if ok.get((sp.name, "ability", a))]
        if not moves or not abilities:
            continue
        top_item = max(sp.items, key=sp.items.get) if sp.items else ""
        item_probes.append((sp.name, "ivs", "0 atk"))
        item_texts.append(_probe(sp.name, abilities[0], moves[0], top_item, {"atk": 0}))
        for it in sp.items:
            item_probes.append((sp.name, "item", it))
            item_texts.append(_probe(sp.name, abilities[0], moves[0], it))
    for key, errs in zip(item_probes, validate(item_texts)):
        ok[key] = not errs

    dropped: dict[str, list[str]] = {"species": [], "options": []}
    kept = {}
    for sp in stats.species.values():
        keep = {kind: {k: v for k, v in getattr(sp, attr).items() if ok.get((sp.name, kind, k))}
                for kind, attr in (("move", "moves"), ("ability", "abilities"), ("item", "items"))}
        if len(keep["move"]) < 1 or not keep["ability"]:
            dropped["species"].append(sp.name)
            continue
        for kind, attr in (("move", "moves"), ("ability", "abilities"), ("item", "items")):
            dropped["options"] += [f"{sp.name}: {kind} {k}" for k in getattr(sp, attr) if k not in keep[kind]]
        kept[sp.name] = replace(sp, moves=keep["move"], abilities=keep["ability"], items=keep["item"],
                                zero_atk_iv=ok.get((sp.name, "ivs", "0 atk"), False))
    return replace(stats, species=kept), dropped


# --- dex facts the generator needs ------------------------------------------------------------

@dataclass(frozen=True)
class DexFacts:
    base_species: dict[str, str]   # "Ogerpon-Wellspring" -> "Ogerpon" (Species Clause)
    move_category: dict[str, str]  # "Trick" -> "Status"

    @staticmethod
    def from_sim(dex: Callable[..., dict], stats: UsageStats, extra_species=()) -> "DexFacts":
        """`dex` is `SimWorker.dex` or `WorkerPool.dex`."""
        names = sorted(set(stats.species) | set(extra_species))
        moves = sorted({m for s in stats.species.values() for m in s.moves})
        info = dex(species=names, moves=moves)
        return DexFacts(
            {k: v["baseSpecies"] for k, v in info["species"].items() if "baseSpecies" in v},
            {k: v["category"] for k, v in info["moves"].items() if "category" in v},
        )

    def base(self, species: str) -> str:
        return self.base_species.get(species, species)
