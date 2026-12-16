"""Opponent teams that look like the ladder: meta teams plus plausible variants of them.

No fixed pool covers every team the agent will meet, and an agent trained against a handful
of teams learns those teams rather than the game (VGC-Bench saw exactly this). So each
opponent team is drawn by taking a known meta team and changing it the way real players do:

* **Usage-weighted swap** - replace a member with what people actually pair with the rest
  of the team. A candidate's weight is

      usage(c) x geometric-mean lift(c, each remaining member) x similarity(c, replaced)^role_weight

  where lift = P(c on team | teammate on team) / P(c on team) from Smogon's teammate stats,
  and similarity (below) keeps the team's structure: a hazard remover tends to be replaced
  by another hazard remover rather than a random sweeper.
* **Similar-role swap** - replace a member with one of its `similar_k` most similar Pokemon,
  uniformly at random, ignoring popularity. This is the "swap a card for one that does a
  similar job" idea; it adds off-meta picks that usage weighting alone would rarely produce.
* **Set tweak** - keep the Pokemon but change one move, the item or the Tera type to another
  option people use on it.

Similarity is computed from the stats alone: cosine similarity of two Pokemon's move
distributions (what they do) averaged with that of their teammate distributions (which teams
they're used on).

New members get a full set sampled from their usage stats (ability, item, Tera type, EV
spread, four moves), with light coherence rules so the sets are ones a person might build:
no status moves under Choice items or Assault Vest (Trick aside), physical moves avoided on
special spreads and vice versa. Every team is then checked by the sim's validator; rejected
ones are regenerated.

Everything is driven by the `random.Random` passed in, so a seed reproduces the same teams.
`VariantSource` is a `TeamSource`, and `VariantSource.build_pool` freezes N variants into a
`FixedPool`, e.g. one opponent population per league generation.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Sequence

from .team_format import STATS, PokemonSet, export_team, parse_team
from .teams import FixedPool, Team
from .usage import DexFacts, UsageStats, Validate

CHOICE_ITEMS = {"Choice Band", "Choice Specs", "Choice Scarf"}
STATUS_OK_UNDER_CHOICE = {"Trick", "Switcheroo"}
PHYSICAL_NATURES = {"Adamant", "Jolly", "Impish", "Careful"}   # lower SpA
SPECIAL_NATURES = {"Modest", "Timid", "Bold", "Calm"}          # lower Atk


@dataclass(frozen=True)
class VariantConfig:
    keep_base: float = 0.15     # chance a sample is the meta team itself, unchanged
    swap_rate: float = 0.25     # per-member chance of being replaced
    max_swaps: int = 2          # never replace more than this many members
    similar_share: float = 0.3  # share of swaps that are similar-role (random) rather than usage-weighted
    similar_k: int = 8          # how many most-similar Pokemon a similar-role swap picks from
    role_weight: float = 2.0    # how much usage-weighted swaps favour Pokemon like the one replaced
    tweak_rate: float = 0.3     # per kept member chance of changing one move / the item / Tera type
    temperature: float = 1.0    # >1 flattens every usage distribution (more off-meta), <1 sharpens
    min_usage: float = 0.01     # a replacement must be on at least this share of teams
    max_attempts: int = 10      # regenerations allowed when the validator rejects a team

    def __post_init__(self) -> None:
        for name in ("keep_base", "swap_rate", "similar_share", "tweak_rate"):
            assert 0.0 <= getattr(self, name) <= 1.0, name
        assert self.temperature > 0 and self.max_attempts >= 1 and self.max_swaps >= 0


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _pick(rng: random.Random, weights: dict[str, float], temperature: float = 1.0) -> str | None:
    items = [(k, w ** (1.0 / temperature)) for k, w in weights.items() if w > 0]
    if not items:
        return None
    total = sum(w for _, w in items)
    r = rng.random() * total
    for k, w in items:
        r -= w
        if r <= 0:
            return k
    return items[-1][0]


def _parse_spread(spread: str) -> tuple[str, dict[str, int]]:
    nature, evs = spread.split(":")
    return nature, {s: int(v) for s, v in zip(STATS, evs.split("/")) if int(v)}


class VariantGenerator:
    """Mutates one team. Stateless apart from caches; all randomness comes from `rng`."""

    def __init__(self, stats: UsageStats, dex: DexFacts, config: VariantConfig = VariantConfig()):
        self.stats, self.dex, self.config = stats, dex, config
        self.candidates = sorted(n for n, s in stats.species.items() if s.usage >= config.min_usage)
        self._sim_cache: dict[str, dict[str, float]] = {}

    # --- similarity ---------------------------------------------------------------------------

    def similarity(self, a: str) -> dict[str, float]:
        """Similarity in [0, 1] of every candidate to `a` (empty if `a` has no stats)."""
        if a not in self._sim_cache:
            sa = self.stats.species.get(a)
            self._sim_cache[a] = {} if sa is None else {
                c: 0.5 * _cosine(sa.moves, self.stats[c].moves) + 0.5 * _cosine(sa.teammates, self.stats[c].teammates)
                for c in self.candidates if c != a
            }
        return self._sim_cache[a]

    def most_similar(self, a: str, k: int, exclude: set[str] = frozenset()) -> list[str]:
        sims = self.similarity(a)
        ranked = sorted((c for c in sims if self.dex.base(c) not in exclude), key=lambda c: (-sims[c], c))
        return ranked[:k]

    # --- swaps --------------------------------------------------------------------------------

    def swap_weights(self, replaced: str, rest: Sequence[str]) -> dict[str, float]:
        """Weight of each candidate to replace `replaced` on a team that keeps `rest`."""
        taken = {self.dex.base(s) for s in rest} | {self.dex.base(replaced)}
        sims = self.similarity(replaced)
        out = {}
        for c in self.candidates:
            if self.dex.base(c) in taken:
                continue
            log_lift = sum(math.log(self.stats.lift(m, c)) for m in rest) / max(len(rest), 1)
            role = (0.05 + sims.get(c, 0.0)) ** self.config.role_weight if sims else 1.0
            out[c] = self.stats.usage(c) * math.exp(log_lift) * role
        return out

    def pick_replacement(self, replaced: str, rest: Sequence[str], rng: random.Random) -> tuple[str | None, str]:
        cfg = self.config
        if rng.random() < cfg.similar_share and replaced in self.stats:
            taken = {self.dex.base(s) for s in rest} | {self.dex.base(replaced)}
            pool = self.most_similar(replaced, cfg.similar_k, taken)
            if pool:
                return rng.choice(pool), "similar"
        return _pick(rng, self.swap_weights(replaced, rest), cfg.temperature), "usage"

    # --- sets ---------------------------------------------------------------------------------

    def _move_weights(self, species: str, item: str, lean: str, exclude: Sequence[str]) -> dict[str, float]:
        out = {}
        has_trick = any(m in STATUS_OK_UNDER_CHOICE for m in exclude)
        for mv, w in self.stats[species].moves.items():
            if mv in exclude:
                continue
            cat = self.dex.move_category.get(mv, "")
            if cat == "Status":
                if item == "Assault Vest" or (item in CHOICE_ITEMS and mv not in STATUS_OK_UNDER_CHOICE):
                    continue
                if mv in STATUS_OK_UNDER_CHOICE and has_trick:
                    continue
            if (lean == "physical" and cat == "Special") or (lean == "special" and cat == "Physical"):
                w *= 0.05
            out[mv] = w
        return out

    @staticmethod
    def _lean(nature: str, evs: dict[str, int]) -> str:
        atk, spa = evs.get("atk", 0), evs.get("spa", 0)
        if atk > spa or (atk == spa and nature in PHYSICAL_NATURES):
            return "physical"
        if spa > atk or (atk == spa and nature in SPECIAL_NATURES):
            return "special"
        return ""

    def _lean_of(self, s: PokemonSet) -> str:
        return self._lean(s.nature, s.evs)

    def sample_set(self, species: str, rng: random.Random) -> PokemonSet:
        """A fresh set for `species`, drawn from its usage stats."""
        st, t = self.stats[species], self.config.temperature
        nature, evs = _parse_spread(_pick(rng, st.spreads, t) or "Serious:4/0/0/0/0/0")
        item = _pick(rng, st.items, t) or ""
        moves: list[str] = []
        lean = self._lean(nature, evs)
        while len(moves) < 4:
            mv = _pick(rng, self._move_weights(species, item, lean, moves), t)
            if mv is None:
                break
            moves.append(mv)
        if item in CHOICE_ITEMS and not any(self.dex.move_category.get(m) != "Status" for m in moves):
            item = ""  # a Choice item on an all-status set makes no sense
        ivs = {}
        if st.zero_atk_iv and not evs.get("atk") and not any(self.dex.move_category.get(m) == "Physical" for m in moves):
            ivs["atk"] = 0  # standard on special sets: less damage from Foul Play and confusion
        return PokemonSet(species=species, item=item, ability=_pick(rng, st.abilities, t) or "",
                          tera_type=_pick(rng, st.tera_types, t) or "", nature=nature, evs=evs,
                          ivs=ivs, moves=tuple(moves))

    def tweak_set(self, s: PokemonSet, rng: random.Random) -> tuple[PokemonSet, str | None]:
        """Changes one move, the item or the Tera type to another option people use."""
        st, t = self.stats.species.get(s.species), self.config.temperature
        if st is None:
            return s, None
        kind = _pick(rng, {"move": 0.6, "item": 0.2, "tera": 0.2})
        if kind == "move" and s.moves:
            i = rng.randrange(len(s.moves))
            keep = [m for j, m in enumerate(s.moves) if j != i]
            new = _pick(rng, self._move_weights(s.species, s.item, self._lean_of(s), list(s.moves)), t)
            if new and (new not in STATUS_OK_UNDER_CHOICE or not any(m in STATUS_OK_UNDER_CHOICE for m in keep)):
                moves = list(s.moves)
                moves[i] = new
                return s.with_(moves=tuple(moves)), f"{s.species}: {s.moves[i]} -> {new}"
        elif kind == "item":
            has_status = any(self.dex.move_category.get(m) == "Status" and m not in STATUS_OK_UNDER_CHOICE
                             for m in s.moves)
            opts = {k: v for k, v in st.items.items() if k != s.item
                    and not (has_status and (k in CHOICE_ITEMS or k == "Assault Vest"))}
            new = _pick(rng, opts, t)
            if new:
                return s.with_(item=new), f"{s.species}: item {s.item or 'none'} -> {new}"
        elif kind == "tera":
            new = _pick(rng, {k: v for k, v in st.tera_types.items() if k != s.tera_type}, t)
            if new:
                return s.with_(tera_type=new), f"{s.species}: tera {s.tera_type or 'none'} -> {new}"
        return s, None

    # --- whole team ---------------------------------------------------------------------------

    def mutate(self, sets: Sequence[PokemonSet], rng: random.Random) -> tuple[list[PokemonSet], list[str]]:
        cfg = self.config
        sets = list(sets)
        slots = [i for i in range(len(sets)) if rng.random() < cfg.swap_rate]
        rng.shuffle(slots)
        slots = sorted(slots[: cfg.max_swaps])
        changes = []
        for i in slots:
            rest = [s.species for j, s in enumerate(sets) if j != i]
            new, how = self.pick_replacement(sets[i].species, rest, rng)
            if new is None:
                continue
            changes.append(f"{sets[i].species} -> {new} ({how})")
            sets[i] = self.sample_set(new, rng)
        for i in range(len(sets)):
            if i not in slots and rng.random() < cfg.tweak_rate:
                sets[i], change = self.tweak_set(sets[i], rng)
                if change:
                    changes.append(change)
        return sets, changes


@dataclass
class VariantSource:
    """A `TeamSource` of meta teams and validated variants of them.

    `validate` is optional (unvalidated variants can still be illegal: only use that in
    tests). Counters in `stats` show how often the validator had to reject a variant.
    """
    base: FixedPool
    generator: VariantGenerator
    validate: Validate | None = None
    stats: dict[str, int] = field(default_factory=lambda: {"variants": 0, "rejected": 0, "fallbacks": 0})

    @property
    def config(self) -> VariantConfig:
        return self.generator.config

    def _candidate(self, rng: random.Random) -> Team:
        base = rng.choice(self.base.teams)
        if rng.random() < self.config.keep_base:
            return base
        sets, changes = self.generator.mutate(parse_team(base.text), rng)
        if not changes:
            return base
        return Team(f"{base.name}~{rng.getrandbits(32):08x}", export_team(sets), origin=base.name,
                    changes=tuple(changes))

    def sample_many(self, n: int, rng: random.Random) -> list[Team]:
        """n teams. Team i depends only on rng's i-th draw, so rejections elsewhere don't shift it."""
        rngs = [random.Random(rng.getrandbits(64)) for _ in range(n)]
        teams = [self._candidate(r) for r in rngs]
        todo = [i for i, t in enumerate(teams) if t.changes]
        for attempt in range(self.config.max_attempts):
            if not todo or self.validate is None:
                break
            errors = self.validate([teams[i].text for i in todo])
            bad = [i for i, e in zip(todo, errors) if e]
            self.stats["rejected"] += len(bad)
            for i in bad:
                teams[i] = self._candidate(rngs[i])
            todo = [i for i in bad if teams[i].changes]
        for i in todo:  # still invalid after max_attempts: fall back to its meta team
            self.stats["fallbacks"] += 1
            teams[i] = self.base.get(teams[i].origin)
        self.stats["variants"] += sum(1 for t in teams if t.changes)
        return teams

    def sample(self, rng: random.Random) -> Team:
        return self.sample_many(1, rng)[0]

    def build_pool(self, n: int, seed: int) -> FixedPool:
        """A frozen population of n teams, e.g. the opponents for one league generation."""
        return FixedPool(tuple(self.sample_many(n, random.Random(seed))))


def pool_validator(fmt: str, pool, packed_cache: dict[str, str] | None = None) -> Validate:
    """`Validate` backed by a sim `WorkerPool` (or `SimWorker`). It holds on to that pool, so a
    source whose pool is closed (e.g. processes recycled) needs a new one: `source.validate =
    pool_validator(fmt, new_pool)`."""
    def validate(texts: list[str]) -> list[list[str]]:
        res = pool.validate(fmt, texts)
        if packed_cache is not None:
            for text, r in zip(texts, res):
                if r.get("packed"):
                    packed_cache[text] = r["packed"]
        return [r["errors"] for r in res]
    return validate


def build_variant_source(fmt: str, pool, base: FixedPool, config: VariantConfig = VariantConfig(),
                         stats: UsageStats | None = None) -> tuple[VariantSource, dict[str, list[str]]]:
    """Wires stats, legality pruning, dex facts and validation to a sim `WorkerPool` (or
    `SimWorker`). Returns the source and what pruning dropped. Takes a few seconds."""
    from .usage import load_stats, prune_illegal

    validate = pool_validator(fmt, pool)
    stats, dropped = prune_illegal(stats or load_stats(fmt), validate)
    members = {s.species for t in base.teams for s in parse_team(t.text)}
    dex = DexFacts.from_sim(pool.dex, stats, members)
    return VariantSource(base, VariantGenerator(stats, dex, config), validate), dropped
