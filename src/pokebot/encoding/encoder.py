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

import sys
from dataclasses import dataclass, fields
from typing import Any, Protocol, Sequence

import numpy as np

from ..actions import N_ACTIONS, legal_actions
from .vocab import DEX_PATH, N_RESERVED, NONE, OTHER, PAD, UNKNOWN, Vocab, load_vocab, to_id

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
        self._move_cache: dict[str, tuple[int, np.ndarray, int]] = {}
        # Integer positions of the one-column blocks, and the starts/slices of the wide ones.
        self._mi = {k: sl.start for k, sl in self.mon.slices.items() if sl.stop - sl.start == 1}
        self._vi = {k: sl.start for k, sl in self.move.slices.items() if sl.stop - sl.start == 1}
        ms = self.mon.slices
        self._types_sl, self._types0 = ms["types"], ms["types"].start
        self._tera0 = ms["tera_type"].start
        self._base_sl, self._stats_sl = ms["base_stats"], ms["stats"]
        self._status_pos = {x: ms["status"].start + i for i, x in enumerate(STATUSES)}
        self._boost_pos = {x: ms["boosts"].start + i for i, x in enumerate(BOOSTS)}
        self._vol_pos = {x: ms["volatiles"].start + i for i, x in enumerate(VOLATILES)}
        self._type_cache: dict[str | None, int] = {}
        self._species_cache: dict[str, tuple] = {}
        self._stats_cache: dict[tuple, np.ndarray] = {}
        self._wire: tuple | None = None

    @property
    def belief_dim(self) -> int:
        return self.belief.dim if self.belief is not None else 0

    def worker_spec(self) -> dict[str, Any] | None:
        """Everything sim/src/encode.mjs needs to make exactly this encoder's arrays in the sim
        worker (layouts, constant lists, vocab file), or None if this encoder can't be run
        there (a custom vocab or belief model). Python stays the reference: the worker port is
        checked against `encode` by tests/test_worker_encode.py."""
        from ..actions import MOVE0, SWITCH0, TERA0
        from ..belief import BeliefFeatures

        if self.vocab is not load_vocab():
            return None
        if self.belief is not None and type(self.belief) is not BeliefFeatures:
            return None
        blocks = lambda lay: {k: [sl.start, sl.stop - sl.start] for k, sl in lay.slices.items()}
        v = self.vocab
        spec: dict[str, Any] = {
            "dex_path": str(DEX_PATH), "n_reserved": N_RESERVED, "pad": PAD, "unknown": UNKNOWN,
            "none": NONE, "other": OTHER,
            "vocab_sizes": {k: len(getattr(v, k).ids) for k in ("species", "moves", "items", "abilities")},
            "types": list(v.types), "n_slots": N_SLOTS, "n_moves": N_MOVES, "n_actions": N_ACTIONS,
            "move0": MOVE0, "tera0": TERA0, "switch0": SWITCH0,
            "mon_dim": self.mon.dim, "move_dim": self.move.dim, "glob_dim": self.glob.dim,
            "belief_dim": self.belief_dim,
            "mon_blocks": blocks(self.mon), "move_blocks": blocks(self.move), "glob_blocks": blocks(self.glob),
            "statuses": list(STATUSES), "boosts": list(BOOSTS), "stats": list(STATS),
            "volatiles": list(VOLATILES), "move_flags": list(MOVE_FLAGS), "categories": list(CATEGORIES),
            "weathers": list(WEATHERS), "weather_aliases": dict(_WEATHER_ALIASES), "terrains": list(TERRAINS),
            "pseudo_weathers": list(PSEUDO_WEATHERS), "side_conditions": [list(x) for x in SIDE_CONDITIONS],
            "stat_scale": STAT_SCALE, "base_scale": BASE_SCALE,
            # sum() of floats is compensated from Python 3.12 on; the port copies whichever this is.
            "py_sum_neumaier": sys.version_info >= (3, 12),
        }
        if self.belief is not None:
            spec["belief"] = self.belief.worker_spec()
        return spec

    def _wire_layout(self) -> tuple[list[tuple[str, tuple[int, ...], Any, int, int]], int]:
        """(name, shape, wire dtype, byte offset, byte size) per EncodedState field, and the
        total size, of the bytes sim/src/encode.mjs sends."""
        if self._wire is None:
            n, m = 2 * N_SLOTS, N_MOVES
            fields_ = (("species", (n,), np.int32), ("items", (n,), np.int32), ("abilities", (n,), np.int32),
                       ("moves", (n, m), np.int32), ("mon_feats", (n, self.mon.dim), np.float32),
                       ("move_feats", (n, m, self.move.dim), np.float32),
                       ("global_feats", (self.glob.dim,), np.float32),
                       ("belief", (N_SLOTS, self.belief_dim), np.float32), ("action_mask", (N_ACTIONS,), np.uint8))
            out, at = [], 0
            for name, shape, dt in fields_:
                size = int(np.prod(shape)) * np.dtype(dt).itemsize
                out.append((name, shape, dt, at, size))
                at += size
            self._wire = (out, at)
        return self._wire

    def decode_worker_contiguous(
        self, raw_bytes: bytes | bytearray | memoryview, n: int
    ) -> dict[str, np.ndarray]:
        """Unpack `n` contiguous wire encodings into batched numpy arrays."""
        layout, total = self._wire_layout()
        if n == 0:
            return {
                name: np.empty(
                    (0,) + shape,
                    dtype=np.int64 if dt is np.int32 else bool if dt is np.uint8 else dt,
                )
                for name, shape, dt, _, _ in layout
            }
        raw = np.frombuffer(raw_bytes, np.uint8)
        if raw.size != total * n:
            raise ValueError(f"worker encodings have {raw.size} bytes, expected {n} x {total}")
        raw = raw.reshape(n, total)
        out = {}
        for name, shape, dt, at, size in layout:
            a = raw[:, at:at + size].copy().view(dt).reshape((n,) + shape)  # copy: writable, aligned
            out[name] = a.astype(np.int64) if dt is np.int32 else a.astype(bool) if dt is np.uint8 else a
        return out

    def decode_worker_batch(self, bufs: Sequence[bytes]) -> dict[str, np.ndarray]:
        """Many decisions' worker encodings (see decode_worker) straight into batched arrays,
        as `stack([decode_worker(b) for b in bufs])` would give."""
        return self.decode_worker_contiguous(b"".join(bufs), len(bufs))

    def decode_worker(self, buf: bytes) -> EncodedState:
        """The arrays sim/src/encode.mjs sent (each field's bytes in field order, ids as int32,
        the mask as bytes; base64-decoded by Decision.from_wire), as `encode` returns them."""
        return EncodedState(**{k: v[0] for k, v in self.decode_worker_batch([buf]).items()})

    def feature_names(self) -> dict[str, list[str]]:
        return {"mon_feats": self.mon.names, "move_feats": self.move.names, "global_feats": self.glob.names}

    # ---- entry points ----------------------------------------------------------------------

    def encode_decision(self, d: Any) -> EncodedState:
        """Encode a `pokebot.decision.Decision`."""
        return self.encode(d.obs, d.features)

    def encode(self, obs: dict[str, Any], features: dict[str, Any] | None = None) -> EncodedState:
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
        mask = out.action_mask
        for a in legal_actions(request):
            mask[a.index] = True

        if self.belief is not None:
            rows = np.asarray(self.belief.features(obs), np.float32)
            k = min(len(obs["opp"]["team"]), N_SLOTS)
            expected = (len(obs["opp"]["team"]), self.belief_dim)
            if rows.shape != expected:
                raise ValueError(f"belief model returned {rows.shape}, expected {expected}")
            out.belief[:k] = rows[:k]
        return out

    # ---- per Pokemon -----------------------------------------------------------------------
    #
    # These run for every Pokemon of every decision on the rollout's main thread, so columns
    # are addressed by precomputed integer positions (self._mi / self._vi) rather than slices,
    # and everything that depends only on the species or the move is computed once and cached.
    # The numbers are exactly what the slice-by-slice version wrote (tests/test_encoding.py and
    # the PR's parity run compare whole encoded states).

    def _type_idx(self, name: str | None) -> int:
        """vocab.type_index, memoised."""
        ti = self._type_cache.get(name)
        if ti is None:
            ti = self._type_cache[name] = self.vocab.type_index(name)
        return ti

    def _species_static(self, sid: str) -> tuple[int, Any, list[int], np.ndarray | None]:
        """(embedding id, dex entry, dex type positions in the types block, base stats/255)."""
        hit = self._species_cache.get(sid)
        if hit is None:
            v = self.vocab
            data = v.species_data.get(sid)
            dex_types = [ti for ti in map(self._type_idx, data["types"] if data else []) if ti >= 0]
            base = np.asarray(data["base"], np.float32) / BASE_SCALE if data else None
            hit = self._species_cache[sid] = (v.species.index(sid), data, dex_types, base)
        return hit

    def _common(self, f: np.ndarray, mon: dict[str, Any], species_id: str) -> None:
        I = self._mi
        f[I["present"]] = 1
        if mon.get("active", False):
            f[I["active"]] = 1
        if mon.get("fainted", False):
            f[I["fainted"]] = 1
        st = self._status_pos.get(mon.get("status"))
        if st is not None:
            f[st] = 1
        boosts = mon.get("boosts")
        if boosts:
            bp = self._boost_pos
            for k, b in boosts.items():
                pos = bp.get(k)
                if pos is not None:
                    f[pos] = b / 6
        _, data, dex_types, base = self._species_static(species_id)
        t0 = self._types0
        types = mon.get("types")
        if types:
            for t in types:
                ti = self._type_idx(t)
                if ti >= 0:
                    f[t0 + ti] = 1
        else:
            for ti in dex_types:
                f[t0 + ti] = 1
        # STAB types for this Pokemon's moves. Terastallizing replaces its types with the Tera type
        # (what the types columns show), but Gen 9 keeps STAB on the original types too.
        self._stab = f[self._types_sl].copy()
        if mon.get("tera"):
            f[I["terastallized"]] = 1
            for ti in dex_types:
                self._stab[ti] = 1
        if base is not None:
            f[self._base_sl] = base
        fallen = 0
        vols = mon.get("volatiles")
        if vols:
            vp = self._vol_pos
            for vol in vols:
                vid = to_id(vol)
                pos = vp.get(vid)
                if pos is not None:
                    f[pos] = 1
                elif vid.startswith(("protosynthesis", "quarkdrive")):
                    f[I["booster_active"]] = 1
                elif vid.startswith("fallen") and vid[6:].isdigit():
                    fallen = int(vid[6:])
        if fallen:
            f[I["fallen"]] = fallen / 5

    def _own_stats(self, key: tuple) -> np.ndarray:
        hit = self._stats_cache.get(key)
        if hit is None:
            if len(self._stats_cache) >= 50_000:
                self._stats_cache.clear()
            hit = self._stats_cache[key] = np.asarray(key, np.float32) / STAT_SCALE
        return hit

    def _own_mon(self, out: EncodedState, s: int, mon: dict[str, Any], rp: dict[str, Any],
                 calc: dict[str, Any] | None, active_req: dict[str, Any] | None,
                 move_calc: list[dict[str, Any]]) -> None:
        v, I = self.vocab, self._mi
        f = out.mon_feats[s]
        sid = to_id(mon["species"])
        out.species[s] = self._species_static(sid)[0]
        out.items[s] = v.items.index(mon.get("item"))  # ours: None really means no item
        out.abilities[s] = v.abilities.index(mon.get("ability"))
        self._common(f, mon, sid)
        f[I["is_mine"]] = 1
        f[I["revealed"]] = 1
        f[I["hp"]] = mon["hp"]
        f[I["level"]] = _level(rp.get("details", "")) / 100
        ti = self._type_idx(mon.get("tera") or mon.get("tera_type"))
        if ti >= 0:
            f[self._tera0 + ti] = 1
        stats = mon.get("stats") or {}
        f[I["stats_known"]] = 1
        f[self._stats_sl] = self._own_stats((mon.get("maxhp", 0),) + tuple(stats.get(k, 0) for k in STATS[1:]))
        f[I["item_known"]] = f[I["ability_known"]] = f[I["moves_known"]] = 1
        if calc:
            f[I["calc_present"]] = 1
            f[I["calc_best_dmg"]] = min(calc["best_dmg"], 1.0)
            if calc.get("opp_best_known_dmg") is not None:
                f[I["calc_opp_best_dmg"]] = min(calc["opp_best_known_dmg"], 1.0)
                f[I["calc_opp_dmg_known"]] = 1
            f[I["calc_opp_stab_eff"]] = calc["opp_stab_eff"] / 4
            f[I["calc_speed"]] = calc["speed"] / STAT_SCALE

        # Moves: the active's come from the request (order = move actions, with PP/disabled).
        req_moves = (active_req or {}).get("moves")
        ids = [m["id"] for m in req_moves] if req_moves else list(mon.get("moves") or [])
        for k, mid in enumerate(ids[:N_MOVES]):
            rm = req_moves[k] if req_moves else None
            mc = move_calc[k] if k < len(move_calc) else None
            self._move(out, s, k, mid, f, rm, mc)

    def _opp_mon(self, out: EncodedState, s: int, mon: dict[str, Any]) -> None:
        v, I = self.vocab, self._mi
        f = out.mon_feats[s]
        sid = to_id(mon["species"])
        out.species[s] = self._species_static(sid)[0]
        # Hidden info: empty means "not revealed", unless the item was visibly removed.
        # (`itemremoved` goes away when it switches out; `item_gone` stays.)
        item = mon.get("item")
        if item in (None, "", "(exists)"):
            removed = bool(mon.get("item_gone")) or any(to_id(x) == "itemremoved" for x in mon.get("volatiles") or ())
            out.items[s] = v.items.index(None) if removed else UNKNOWN
        else:
            out.items[s] = v.items.index(item)
        out.abilities[s] = v.abilities.index(mon.get("ability"), unknown=True)
        self._common(f, mon, sid)
        # The client reports HP 0 for team-preview Pokemon it hasn't seen yet; they are at full HP.
        seen = mon["hp"] > 0 or mon.get("fainted", False)
        if seen:
            f[I["revealed"]] = 1
        f[I["hp"]] = mon["hp"] if seen else 1.0
        f[I["level"]] = mon.get("level", 100) / 100
        ti = self._type_idx(mon.get("tera"))
        if ti >= 0:
            f[self._tera0 + ti] = 1
        if out.items[s] != UNKNOWN:
            f[I["item_known"]] = 1
        if out.abilities[s] != UNKNOWN:
            f[I["ability_known"]] = 1
        known = mon.get("moves") or ()
        f[I["moves_known"]] = min(len(known), N_MOVES) / N_MOVES
        for k in range(N_MOVES):
            if k < len(known):
                self._move(out, s, k, known[k], f, None, None)
            else:
                out.moves[s, k] = UNKNOWN  # a move is there, we just haven't seen it

    # ---- per move --------------------------------------------------------------------------

    def _move(self, out: EncodedState, s: int, k: int, move_id: str, mon_f: np.ndarray,
              req_move: dict[str, Any] | None, calc: dict[str, Any] | None) -> None:
        idx, static, ti = self._move_static(to_id(move_id))
        out.moves[s, k] = idx
        g = out.move_feats[s, k]
        g[:] = static
        J = self._vi
        if ti >= 0:
            g[J["stab"]] = self._stab[ti]
        if req_move is not None:
            g[J["pp_known"]] = 1
            g[J["pp"]] = req_move.get("pp", 0) / max(req_move.get("maxpp", 1), 1)
            if req_move.get("disabled"):
                g[J["disabled"]] = 1
        if calc is not None:
            g[J["calc_present"]] = 1
            lo, hi = calc["dmg"]
            g[J["dmg_lo"]] = min(lo, 1.0)
            g[J["dmg_hi"]] = min(hi, 1.0)
            if calc.get("tera_dmg"):
                lo, hi = calc["tera_dmg"]
                g[J["tera_dmg_lo"]] = min(lo, 1.0)
                g[J["tera_dmg_hi"]] = min(hi, 1.0)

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
