"""Turns one player's observation into fixed-shape arrays for a neural network.

Layout (one decision; `stack` adds a leading batch dimension):

    species      int64   [12]          embedding ids, see vocab.py for the reserved ids
    items        int64   [12]
    abilities    int64   [12]
    moves        int64   [12, 4]
    mon_feats    float32 [12, MON_DIM]      numbers per Pokemon (HP, status, boosts, types...)
    move_feats   float32 [12, 4, MOVE_DIM]  numbers per move slot (type, power, PP, damage calc...)
    global_feats float32 [GLOBAL_DIM]       field, hazards, Tera used, turn...
    belief       float32 [6, belief_dim]    per opponent slot; from a BeliefModel, 0-wide if none
    action_mask  bool    [13]               legal actions, same indices as actions.py

Pokemon slots 0-5 are ours in the request's order, so slot 0 is our active and slot k (k>=1)
is the target of switch action 7+k. Move slot i of slot 0 is move action i (and i+4 with Tera).
That alignment lets a policy head score each action from the matching slot's vector.
Slots 6-11 are the opponent's in the order the client lists them (team preview order in OU),
padded with PAD when fewer than six are known.

Why ids + numbers rather than only one-hots: the embedding ids let the network learn what
"Great Tusk" or "Knock Off" means from experience, and the numeric dex features (base stats,
move power, type) let it generalise to Pokemon it has rarely seen, which matters once the
opponent pool includes team variants.

Everything is scaled to roughly [0, 1] (boosts to [-1, 1]) so no input dominates early training.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Protocol, Sequence

import numpy as np

from ..actions import N_ACTIONS, legal_actions
from .vocab import PAD, UNKNOWN, Vocab, load_vocab, to_id

N_SLOTS = 6
N_MOVES = 4

STATUSES = ("brn", "par", "slp", "frz", "psn", "tox")
BOOSTS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
# Volatiles worth knowing about; anything else is ignored. Matched on Showdown ids.
VOLATILES = (
    "substitute", "confusion", "leechseed", "taunt", "encore", "torment", "disable", "yawn",
    "perish1", "perish2", "perish3", "focusenergy", "magnetrise", "aquaring", "ingrain", "curse",
    "saltcure", "partiallytrapped", "trapped", "mustrecharge", "lockedmove", "choicelock",
    "charge", "stockpile", "smackdown", "roost", "destinybond", "glaiverush", "slowstart",
    "flashfire", "unburden", "transform", "typechange", "itemremoved", "protect",
)
MOVE_FLAGS = ("pivot", "phaze", "heal", "recoil", "hazard", "removal", "status", "boost_self",
              "contact", "sound", "protect", "multihit")
CATEGORIES = ("Physical", "Special", "Status")
WEATHERS = ("sun", "rain", "sand", "snow", "hail", "harshsunshine", "heavyrain", "strongwinds")
_WEATHER_ALIASES = {"sunnyday": "sun", "raindance": "rain", "sandstorm": "sand", "snowscape": "snow",
                    "desolateland": "harshsunshine", "primordialsea": "heavyrain", "deltastream": "strongwinds"}
TERRAINS = ("electricterrain", "grassyterrain", "mistyterrain", "psychicterrain")
PSEUDO_WEATHERS = ("trickroom", "gravity", "magicroom", "wonderroom", "fairylock")
# (id, divisor) — layers are divided by their maximum.
SIDE_CONDITIONS = (("stealthrock", 1), ("spikes", 3), ("toxicspikes", 2), ("stickyweb", 1),
                   ("reflect", 1), ("lightscreen", 1), ("auroraveil", 1), ("tailwind", 1),
                   ("safeguard", 1), ("mist", 1), ("futuresight", 1), ("wish", 1), ("healingwish", 1))

STAT_SCALE = 500.0  # real stats; a few exceed it slightly (Blissey HP), which is fine
BASE_SCALE = 255.0


class Layout:
    """Named blocks of a feature vector, so code and humans can find a feature by name."""

    def __init__(self, blocks: Sequence[tuple[str, int | Sequence[str]]]):
        """Each block is (name, width) or (name, labels), one label per column."""
        self.slices: dict[str, slice] = {}
        self.names: list[str] = []
        at = 0
        for name, spec in blocks:
            width = spec if isinstance(spec, int) else len(spec)
            self.slices[name] = slice(at, at + width)
            if isinstance(spec, int):
                self.names += [name] if width == 1 else [f"{name}[{i}]" for i in range(width)]
            else:
                self.names += [f"{name}.{label}" for label in spec]
            at += width
        self.dim = at


def _mon_layout(vocab: Vocab) -> Layout:
    return Layout([
        ("is_mine", 1), ("present", 1), ("revealed", 1), ("active", 1), ("fainted", 1),
        ("hp", 1), ("level", 1),
        ("status", STATUSES), ("boosts", BOOSTS),
        ("types", vocab.types), ("tera_type", vocab.types), ("terastallized", 1),
        ("base_stats", STATS), ("stats_known", 1), ("stats", STATS),
        ("item_known", 1), ("ability_known", 1), ("moves_known", 1),
        ("volatiles", VOLATILES), ("booster_active", 1), ("fallen", 1),
        # damage-calc features (features.mjs); zero when absent
        ("calc_present", 1), ("calc_best_dmg", 1), ("calc_opp_best_dmg", 1),
        ("calc_opp_dmg_known", 1), ("calc_opp_stab_eff", 1), ("calc_speed", 1),
    ])


def _move_layout(vocab: Vocab) -> Layout:
    return Layout([
        ("present", 1), ("known", 1),
        ("type", vocab.types), ("category", CATEGORIES),
        ("power", 1), ("accuracy", 1), ("never_misses", 1), ("priority", 1),
        ("flags", MOVE_FLAGS), ("stab", 1),
        ("pp_known", 1), ("pp", 1), ("disabled", 1),
        ("calc_present", 1), ("dmg_lo", 1), ("dmg_hi", 1), ("tera_dmg_lo", 1), ("tera_dmg_hi", 1),
    ])


def _side_blocks(prefix: str) -> list[tuple[str, int]]:
    return [(f"{prefix}_{c}", 1) for c, _ in SIDE_CONDITIONS]


def _global_layout() -> Layout:
    return Layout([
        ("turn", 1), ("team_preview", 1), ("force_switch", 1), ("trapped", 1),
        ("can_tera", 1), ("my_tera_used", 1), ("opp_tera_used", 1),
        ("weather", WEATHERS), ("terrain", TERRAINS), ("pseudo_weather", PSEUDO_WEATHERS),
        *_side_blocks("my"), *_side_blocks("opp"),
        ("my_alive", 1), ("opp_alive", 1), ("opp_revealed", 1), ("opp_total", 1),
        ("calc_present", 1), ("calc_opp_speed", 1), ("belief_present", 1),
    ])


class BeliefModel(Protocol):
    """Hook for the opponent-set belief model (built separately).

    `features` gets the same observation dict the encoder does and returns one row per entry
    of `obs["opp"]["team"]`, in that order: shape [len(obs["opp"]["team"]), dim]. Rows can hold
    anything useful, e.g. probabilities over each Pokemon's likely sets, expected item, or
    expected speed. The encoder pads the rows to 6 and puts them in `belief`; the model
    concatenates each row onto that opponent's Pokemon vector.

    The observation already contains everything revealed so far, so a belief model can be a
    pure function of it; one that keeps per-battle state must key it on the battle itself.
    """

    dim: int

    def features(self, obs: dict[str, Any]) -> np.ndarray: ...


@dataclass
class EncodedState:
    species: np.ndarray
    items: np.ndarray
    abilities: np.ndarray
    moves: np.ndarray
    mon_feats: np.ndarray
    move_feats: np.ndarray
    global_feats: np.ndarray
    belief: np.ndarray
    action_mask: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def stack(states: Sequence[EncodedState]) -> dict[str, np.ndarray]:
    """Batch encoded states: every array gains a leading batch dimension."""
    return {f.name: np.stack([getattr(s, f.name) for s in states]) for f in fields(EncodedState)}


def _hp_from_condition(condition: str) -> tuple[int, int]:
    hp = condition.split(" ")[0]
    if hp == "0":
        return 0, 0
    cur, mx = hp.split("/")
    return int(cur), int(mx)


def _level(details: str) -> int:
    for part in details.split(", "):
        if part.startswith("L") and part[1:].isdigit():
            return int(part[1:])
    return 100


class StateEncoder:
    """Stateless; one instance can encode any number of battles (and both sides)."""

    def __init__(self, vocab: Vocab | None = None, belief: BeliefModel | None = None):
        self.vocab = vocab or load_vocab()
        self.belief = belief
        self.mon = _mon_layout(self.vocab)
        self.move = _move_layout(self.vocab)
        self.glob = _global_layout()
        self._mon_types = self.mon.slices["types"]
        self._move_cache: dict[str, tuple[int, np.ndarray, int]] = {}

    @property
    def belief_dim(self) -> int:
        return self.belief.dim if self.belief is not None else 0

    def feature_names(self) -> dict[str, list[str]]:
        return {"mon_feats": self.mon.names, "move_feats": self.move.names, "global_feats": self.glob.names}

    # ---- entry points ----------------------------------------------------------------------

    def encode_decision(self, d: Any) -> EncodedState:
        """Encode a `pokebot.decision.Decision`."""
        return self.encode(d.obs, d.features)

    def encode(self, obs: dict[str, Any], features: dict[str, Any] | None = None) -> EncodedState:
        v = self.vocab
        n = 2 * N_SLOTS
        out = EncodedState(
            species=np.zeros(n, np.int64),
            items=np.zeros(n, np.int64),
            abilities=np.zeros(n, np.int64),
            moves=np.zeros((n, N_MOVES), np.int64),
            mon_feats=np.zeros((n, self.mon.dim), np.float32),
            move_feats=np.zeros((n, N_MOVES, self.move.dim), np.float32),
            global_feats=np.zeros(self.glob.dim, np.float32),
            belief=np.zeros((N_SLOTS, self.belief_dim), np.float32),
            action_mask=np.zeros(N_ACTIONS, bool),
        )
        request = obs["request"]
        req_team = (request.get("side") or {}).get("pokemon") or []
        req_active = (request.get("active") or [None])[0]
        party_calc = (features or {}).get("party") or []
        move_calc = (features or {}).get("moves") or []

        for i, mon in enumerate(obs["me"]["team"][:N_SLOTS]):
            rp = req_team[i] if i < len(req_team) else {}
            calc = party_calc[i] if i < len(party_calc) else None
            active_req = req_active if (mon["active"] and i == 0) else None
            self._own_mon(out, i, mon, rp, calc, active_req, move_calc if active_req else [])

        for j, mon in enumerate(obs["opp"]["team"][:N_SLOTS]):
            self._opp_mon(out, N_SLOTS + j, mon)

        self._global(out.global_feats, obs, features)
        for a in legal_actions(request):
            out.action_mask[a.index] = True

        if self.belief is not None:
            rows = np.asarray(self.belief.features(obs), np.float32)
            k = min(len(obs["opp"]["team"]), N_SLOTS)
            expected = (len(obs["opp"]["team"]), self.belief_dim)
            if rows.shape != expected:
                raise ValueError(f"belief model returned {rows.shape}, expected {expected}")
            out.belief[:k] = rows[:k]
        return out

    # ---- per Pokemon -----------------------------------------------------------------------

    def _common(self, f: np.ndarray, mon: dict[str, Any], species_id: str) -> None:
        L, v = self.mon.slices, self.vocab
        f[L["present"]] = 1
        f[L["active"]] = float(mon.get("active", False))
        f[L["fainted"]] = float(mon.get("fainted", False))
        if mon.get("status") in STATUSES:
            f[L["status"]][STATUSES.index(mon["status"])] = 1
        for k, b in (mon.get("boosts") or {}).items():
            if k in BOOSTS:
                f[L["boosts"]][BOOSTS.index(k)] = b / 6
        data = v.species_data.get(species_id)
        types = mon.get("types") or (data["types"] if data else [])
        for t in types:
            ti = v.type_index(t)
            if ti >= 0:
                f[L["types"]][ti] = 1
        # STAB types for this Pokemon's moves. Terastallizing replaces its types with the Tera type
        # (what the types columns show), but Gen 9 keeps STAB on the original types too.
        self._stab = f[L["types"]].copy()
        if mon.get("tera"):
            f[L["terastallized"]] = 1
            for t in (data["types"] if data else []):
                ti = v.type_index(t)
                if ti >= 0:
                    self._stab[ti] = 1
        if data:
            f[L["base_stats"]] = np.asarray(data["base"], np.float32) / BASE_SCALE
        fallen = 0
        for vol in mon.get("volatiles") or ():
            vid = to_id(vol)
            if vid in VOLATILES:
                f[L["volatiles"]][VOLATILES.index(vid)] = 1
            elif vid.startswith(("protosynthesis", "quarkdrive")):
                f[L["booster_active"]] = 1
            elif vid.startswith("fallen") and vid[6:].isdigit():
                fallen = int(vid[6:])
        f[L["fallen"]] = fallen / 5

    def _own_mon(self, out: EncodedState, s: int, mon: dict[str, Any], rp: dict[str, Any],
                 calc: dict[str, Any] | None, active_req: dict[str, Any] | None,
                 move_calc: list[dict[str, Any]]) -> None:
        v, L = self.vocab, self.mon.slices
        f = out.mon_feats[s]
        sid = to_id(mon["species"])
        out.species[s] = v.species.index(sid)
        out.items[s] = v.items.index(mon.get("item"))  # ours: None really means no item
        out.abilities[s] = v.abilities.index(mon.get("ability"))
        self._common(f, mon, sid)
        f[L["is_mine"]] = 1
        f[L["revealed"]] = 1
        f[L["hp"]] = mon["hp"]
        f[L["level"]] = _level(rp.get("details", "")) / 100
        ti = v.type_index(mon.get("tera") or mon.get("tera_type"))
        if ti >= 0:
            f[L["tera_type"]][ti] = 1
        stats = mon.get("stats") or {}
        f[L["stats_known"]] = 1
        f[L["stats"]] = np.asarray([mon.get("maxhp", 0)] + [stats.get(k, 0) for k in STATS[1:]],
                                   np.float32) / STAT_SCALE
        f[L["item_known"]] = f[L["ability_known"]] = f[L["moves_known"]] = 1
        if calc:
            f[L["calc_present"]] = 1
            f[L["calc_best_dmg"]] = min(calc["best_dmg"], 1.0)
            if calc.get("opp_best_known_dmg") is not None:
                f[L["calc_opp_best_dmg"]] = min(calc["opp_best_known_dmg"], 1.0)
                f[L["calc_opp_dmg_known"]] = 1
            f[L["calc_opp_stab_eff"]] = calc["opp_stab_eff"] / 4
            f[L["calc_speed"]] = calc["speed"] / STAT_SCALE

        # Moves: the active's come from the request (order = move actions, with PP/disabled).
        req_moves = (active_req or {}).get("moves")
        ids = [m["id"] for m in req_moves] if req_moves else list(mon.get("moves") or [])
        for k, mid in enumerate(ids[:N_MOVES]):
            rm = req_moves[k] if req_moves else None
            mc = move_calc[k] if k < len(move_calc) else None
            self._move(out, s, k, mid, f, rm, mc)

    def _opp_mon(self, out: EncodedState, s: int, mon: dict[str, Any]) -> None:
        v, L = self.vocab, self.mon.slices
        f = out.mon_feats[s]
        sid = to_id(mon["species"])
        out.species[s] = v.species.index(sid)
        # Hidden info: empty means "not revealed", unless the item was visibly removed.
        # (`itemremoved` goes away when it switches out; `item_gone` stays.)
        removed = "itemremoved" in {to_id(x) for x in mon.get("volatiles") or ()} or bool(mon.get("item_gone"))
        item = mon.get("item")
        if item in (None, "", "(exists)"):
            out.items[s] = v.items.index(None) if removed else UNKNOWN
        else:
            out.items[s] = v.items.index(item)
        out.abilities[s] = v.abilities.index(mon.get("ability"), unknown=True)
        self._common(f, mon, sid)
        # The client reports HP 0 for team-preview Pokemon it hasn't seen yet; they are at full HP.
        seen = mon["hp"] > 0 or mon.get("fainted", False)
        f[L["revealed"]] = float(seen)
        f[L["hp"]] = mon["hp"] if seen else 1.0
        f[L["level"]] = mon.get("level", 100) / 100
        ti = v.type_index(mon.get("tera"))
        if ti >= 0:
            f[L["tera_type"]][ti] = 1
        f[L["item_known"]] = float(out.items[s] != UNKNOWN)
        f[L["ability_known"]] = float(out.abilities[s] != UNKNOWN)
        known = list(mon.get("moves") or [])
        f[L["moves_known"]] = min(len(known), N_MOVES) / N_MOVES
        for k in range(N_MOVES):
            if k < len(known):
                self._move(out, s, k, known[k], f, None, None)
            else:
                out.moves[s, k] = UNKNOWN  # a move is there, we just haven't seen it

    # ---- per move --------------------------------------------------------------------------

    def _move(self, out: EncodedState, s: int, k: int, move_id: str, mon_f: np.ndarray,
              req_move: dict[str, Any] | None, calc: dict[str, Any] | None) -> None:
        mid = to_id(move_id)
        idx, static, ti = self._move_static(mid)
        out.moves[s, k] = idx
        g = out.move_feats[s, k]
        g[:] = static
        L = self.move.slices
        if ti >= 0:
            g[L["stab"]] = self._stab[ti]
        if req_move is not None:
            g[L["pp_known"]] = 1
            g[L["pp"]] = req_move.get("pp", 0) / max(req_move.get("maxpp", 1), 1)
            g[L["disabled"]] = float(bool(req_move.get("disabled")))
        if calc is not None:
            g[L["calc_present"]] = 1
            g[L["dmg_lo"]], g[L["dmg_hi"]] = (min(x, 1.0) for x in calc["dmg"])
            if calc.get("tera_dmg"):
                g[L["tera_dmg_lo"]], g[L["tera_dmg_hi"]] = (min(x, 1.0) for x in calc["tera_dmg"])

    def _move_static(self, mid: str) -> tuple[int, np.ndarray, int]:
        """Embedding id, the move's dex features and its type index; cached per move."""
        hit = self._move_cache.get(mid)
        if hit is not None:
            return hit
        v, L = self.vocab, self.move.slices
        g = np.zeros(self.move.dim, np.float32)
        g[L["present"]] = g[L["known"]] = 1
        data = v.move_data.get(mid)
        ti = -1
        if data:
            ti = v.type_index(data["type"])
            if ti >= 0:
                g[L["type"]][ti] = 1
            g[L["category"]][CATEGORIES.index(data["category"])] = 1
            g[L["power"]] = min(data["bp"], 250) / 250
            g[L["never_misses"]] = float(data["acc"] > 100)
            g[L["accuracy"]] = min(data["acc"], 100) / 100
            g[L["priority"]] = data["priority"] / 7
            g[L["flags"]] = [float(data[fl]) for fl in MOVE_FLAGS]
        hit = (v.moves.index(mid) if mid else PAD, g, ti)
        self._move_cache[mid] = hit
        return hit

    # ---- field and side --------------------------------------------------------------------

    def _global(self, g: np.ndarray, obs: dict[str, Any], features: dict[str, Any] | None) -> None:
        L = self.glob.slices
        req = obs["request"]
        active = (req.get("active") or [{}])[0] or {}
        g[L["turn"]] = min(obs.get("turn") or 0, 100) / 100
        g[L["team_preview"]] = float(bool(req.get("teamPreview")))
        g[L["force_switch"]] = float(bool((req.get("forceSwitch") or [False])[0]))
        g[L["trapped"]] = float(bool(active.get("trapped") or active.get("maybeTrapped")))
        g[L["can_tera"]] = float(bool(active.get("canTerastallize")))
        g[L["my_tera_used"]] = float(any(m.get("tera") for m in obs["me"]["team"]))
        g[L["opp_tera_used"]] = float(any(m.get("tera") for m in obs["opp"]["team"]))

        field = obs["field"]
        w = to_id(field.get("weather"))
        w = _WEATHER_ALIASES.get(w, w)
        if w in WEATHERS:
            g[L["weather"]][WEATHERS.index(w)] = 1
        t = to_id(field.get("terrain"))
        t = t if t.endswith("terrain") else t + "terrain"
        if t in TERRAINS:
            g[L["terrain"]][TERRAINS.index(t)] = 1
        for pw in field.get("pseudo_weather") or ():
            if to_id(pw) in PSEUDO_WEATHERS:
                g[L["pseudo_weather"]][PSEUDO_WEATHERS.index(to_id(pw))] = 1
        for prefix, conds in (("my", obs["me"]["conditions"]), ("opp", obs["opp"]["conditions"])):
            conds = {to_id(k): val for k, val in conds.items()}
            for c, div in SIDE_CONDITIONS:
                g[L[f"{prefix}_{c}"]] = min(conds.get(c, 0), div) / div

        g[L["my_alive"]] = sum(not m["fainted"] for m in obs["me"]["team"]) / N_SLOTS
        total = obs["opp"].get("total") or N_SLOTS
        g[L["opp_alive"]] = (total - sum(m["fainted"] for m in obs["opp"]["team"])) / N_SLOTS
        g[L["opp_revealed"]] = sum(m["hp"] > 0 or m["fainted"] for m in obs["opp"]["team"]) / N_SLOTS
        g[L["opp_total"]] = total / N_SLOTS
        if features:
            g[L["calc_present"]] = 1
            g[L["calc_opp_speed"]] = features.get("opp_speed_est", 0) / STAT_SCALE
        g[L["belief_present"]] = float(self.belief is not None)
