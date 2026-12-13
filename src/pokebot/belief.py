"""Python view of the belief over the opponent's hidden sets.

The belief itself is computed in the sim worker (sim/src/belief.mjs), next to the battle log
and the damage calculator it needs. Agents that set `needs_belief = True` get it in each
observation as `obs["belief"]`; this module wraps that dict in typed objects.

    b = decision.belief                      # OpponentBelief, or None if not requested
    mon = b.active(decision.obs)             # their Pokemon on the field
    mon.items["choicescarf"]                 # P(holding Choice Scarf)
    mon.moves.get("suckerpunch", 0.0)        # P(has Sucker Punch)
    mon.speed["p50"]                         # median Speed stat (before boosts and items)
    mon.sample(rng)                          # one complete set, drawn from the belief

`BeliefFeatures` turns it into a fixed-size vector per opposing Pokemon for learned models.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np

STATS = ("hp", "atk", "def", "spa", "spd", "spe")


@dataclass(frozen=True)
class SetGuess:
    moves: tuple[str, ...]
    item: str
    ability: str
    tera: str
    nature: str
    evs: dict[str, int]
    p: float


@dataclass(frozen=True)
class MonBelief:
    """What we believe about one opposing Pokemon. All ids are Showdown ids ("heavydutyboots")."""

    ident: str
    species: str
    known_stats: bool  # False: species missing from the usage stats, generic guess
    revealed_moves: tuple[str, ...]
    revealed_item: str  # "" while unrevealed
    revealed_ability: str
    revealed_tera: str
    moves: dict[str, float]  # P(set includes move)
    items: dict[str, float]
    abilities: dict[str, float]
    tera_types: dict[str, float]
    speed: dict[str, float]  # min/p10/p50/p90/max of the raw Speed stat, and p_scarf
    sets: tuple[SetGuess, ...]  # likeliest complete sets, most likely first (not exhaustive)
    ess: float  # effective number of distinct sets: low means the evidence has narrowed it down
    observations: int  # pieces of soft evidence so far

    @staticmethod
    def from_wire(d: dict[str, Any]) -> "MonBelief":
        rev = d["revealed"]
        return MonBelief(
            ident=d["ident"], species=d["species"], known_stats=d["known_stats"],
            revealed_moves=tuple(rev["moves"]), revealed_item=rev["item"],
            revealed_ability=rev["ability"], revealed_tera=rev["tera"],
            moves=d["moves"], items=d["items"], abilities=d["abilities"], tera_types=d["tera_types"],
            speed=d["speed"],
            sets=tuple(SetGuess(tuple(s["moves"]), s["item"], s["ability"], s["tera"], s["nature"],
                                s["evs"], s["p"]) for s in d["sets"]),
            ess=d["ess"], observations=d["observations"],
        )

    def most_likely_set(self) -> SetGuess | None:
        return self.sets[0] if self.sets else None

    def sample(self, rng: random.Random) -> SetGuess | None:
        """One set drawn from the listed sets in proportion to probability (for search or
        rollouts that need a fully specified opponent)."""
        if not self.sets:
            return None
        return rng.choices(self.sets, weights=[s.p for s in self.sets])[0]


@dataclass(frozen=True)
class OpponentBelief:
    mons: tuple[MonBelief, ...]  # same order as obs["opp"]["team"]

    @staticmethod
    def from_obs(obs: dict[str, Any]) -> "OpponentBelief | None":
        raw = obs.get("belief")
        return None if raw is None else OpponentBelief(tuple(MonBelief.from_wire(m) for m in raw))

    def active(self, obs: dict[str, Any]) -> MonBelief | None:
        for mon, view in zip(self.mons, obs["opp"]["team"]):
            if view["active"]:
                return mon
        return None

    def by_species(self, species: str) -> MonBelief | None:
        return next((m for m in self.mons if m.species == species), None)


# --- fixed-size features for learned models ------------------------------------------------

ITEM_SLOTS = (
    "choicescarf", "choiceband", "choicespecs", "heavydutyboots", "leftovers", "assaultvest",
    "boosterenergy", "rockyhelmet", "lifeorb", "focussash", "airballoon", "loadeddice",
)
TERA_TYPES = (
    "Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting", "Poison", "Ground", "Flying",
    "Psychic", "Bug", "Rock", "Ghost", "Dragon", "Dark", "Steel", "Fairy", "Stellar",
)
# Move roles worth knowing about before they're used. Tuples, not sets: the product in `row`
# then runs in a fixed order, so every process (and the sim worker's port) gets the same bits.
MOVE_ROLES = {
    "priority": ("suckerpunch", "extremespeed", "bulletpunch", "aquajet", "iceshard", "shadowsneak",
                 "machpunch", "grassyglide", "thunderclap", "firstimpression", "quickattack",
                 "vacuumwave", "jetpunch", "accelerock"),
    "setup": ("swordsdance", "dragondance", "nastyplot", "calmmind", "bulkup", "quiverdance",
              "shellsmash", "tailglow", "irondefense", "curse", "agility", "bellydrum", "tidyup",
              "clangoroussoul", "victorydance", "coil", "growth", "cosmicpower"),
    "recovery": ("recover", "roost", "slackoff", "softboiled", "moonlight", "morningsun",
                 "synthesis", "shoreup", "strengthsap", "rest", "wish", "junglehealing", "lunarblessing"),
    "hazards": ("stealthrock", "spikes", "toxicspikes", "stickyweb", "ceaselessedge", "stoneaxe"),
    "removal": ("rapidspin", "defog", "mortalspin", "courtchange", "tidyup"),
    "pivot": ("uturn", "voltswitch", "flipturn", "partingshot", "teleport", "chillyreception", "shedtail"),
    "status": ("willowisp", "thunderwave", "toxic", "spore", "sleeppowder", "stunspore", "nuzzle",
               "glare", "yawn"),
    "phazing": ("whirlwind", "roar", "dragontail", "circlethrow", "haze", "clearsmog"),
}


class BeliefFeatures:
    """Fixed-size summary of the belief, one row per opposing Pokemon in obs["opp"]["team"]
    order: item probabilities, Tera-type probabilities, the chance of each move role, the
    Speed distribution, and how certain the belief is. Rows are zero when the observation has
    no belief (agent didn't ask for one).

    Matches the encoder's belief hook: an int `dim` and `features(obs) -> [n_opp, dim]`.
    """

    SPEED_SCALE = 500.0

    _CACHE_MAX = 50_000

    def __init__(self) -> None:
        self.dim = len(ITEM_SLOTS) + 1 + len(TERA_TYPES) + len(MOVE_ROLES) + 5 + 2
        # Row per wire entry, by object identity: the runner hands back the same dict while an
        # opponent's belief is unchanged (see runner.resolve_belief). The entry is kept with its
        # row, so its id can't be reused while cached.
        self._rows: dict[int, tuple[dict[str, Any], np.ndarray]] = {}

    def worker_spec(self) -> dict[str, Any]:
        """The constants sim/src/encode.mjs needs to compute `row` in the sim worker."""
        return {"item_slots": list(ITEM_SLOTS), "tera_types": list(TERA_TYPES),
                "move_roles": [list(ids) for ids in MOVE_ROLES.values()], "speed_scale": self.SPEED_SCALE}

    def row(self, m: MonBelief) -> np.ndarray:
        items = [m.items.get(i, 0.0) for i in ITEM_SLOTS]
        other_item = max(0.0, 1.0 - sum(items))
        tera = [m.tera_types.get(t, 0.0) for t in TERA_TYPES]
        roles = []
        for ids in MOVE_ROLES.values():
            # P(at least one move of the role), treating moves as independent.
            p_none = 1.0
            for mid in ids:
                p_none *= 1.0 - m.moves.get(mid, 0.0)
            roles.append(1.0 - p_none)
        s = m.speed
        speed = [s["p10"] / self.SPEED_SCALE, s["p50"] / self.SPEED_SCALE, s["p90"] / self.SPEED_SCALE,
                 (s["max"] - s["min"]) / self.SPEED_SCALE, s["p_scarf"]]
        certainty = [m.sets[0].p if m.sets else 0.0, float(m.known_stats)]
        return np.asarray(items + [other_item] + tera + roles + speed + certainty, dtype=np.float32)

    def features(self, obs: dict[str, Any]) -> np.ndarray:
        n = len(obs["opp"]["team"])
        out = np.zeros((n, self.dim), dtype=np.float32)
        raw = obs.get("belief")
        if raw is not None:
            for i, d in enumerate(raw[:n]):
                hit = self._rows.get(id(d))
                if hit is None or hit[0] is not d:
                    if len(self._rows) >= self._CACHE_MAX:
                        self._rows.clear()
                    hit = self._rows[id(d)] = (d, self.row(MonBelief.from_wire(d)))
                out[i] = hit[1]
        return out


__all__ = ["SetGuess", "MonBelief", "OpponentBelief", "BeliefFeatures"]
