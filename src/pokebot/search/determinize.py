"""Determinize `obs` + `OpponentBelief` into concrete `BattleSnapshot` worlds + `OppRevealMask`s."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..belief import MonBelief, OpponentBelief, SetGuess

_DEFAULT_EVS = {"hp": 84, "atk": 84, "def": 84, "spa": 84, "spd": 84, "spe": 84}
_TO_ID = re.compile(r"[^a-z0-9]+")
_MOVE_LOCK_VOLS = frozenset({
    "choicelock", "encore", "disable", "torment", "mustrecharge",
    "twoturnmove", "lockedmove", "bide", "uproar", "rollout", "iceball", "imprison",
})
_TRAP_VOLS = frozenset({
    "partiallytrapped", "trapped", "cantescape", "jawlock", "octolock", "ingrain", "noretreat",
})


def _to_id(text: str | None) -> str:
    if not text:
        return ""
    return _TO_ID.sub("", text.lower())


def _level_from_details(details: str) -> int:
    for part in details.split(", "):
        if part.startswith("L") and part[1:].isdigit():
            return int(part[1:])
    return 100


def _stats_dict(d: dict[str, int] | None, hp_val: int = 0) -> dict[str, int] | None:
    if not d:
        return None
    return {
        "hp": int(d.get("hp", hp_val)),
        "atk": int(d.get("atk", 0)),
        "def": int(d.get("def", 0)),
        "spa": int(d.get("spa", 0)),
        "spd": int(d.get("spd", 0)),
        "spe": int(d.get("spe", 0)),
    }


def _booster_and_fallen(volatiles: list[str] | tuple[str, ...] | None) -> tuple[str | None, int | None]:
    booster: str | None = None
    fallen: int | None = None
    for v in volatiles or ():
        vid = _to_id(v)
        for prefix in ("protosynthesis", "quarkdrive"):
            if vid.startswith(prefix) and len(vid) > len(prefix):
                booster = vid[len(prefix) :]
        if vid.startswith("fallen") and vid[6:].isdigit():
            fallen = int(vid[6:])
    return booster, fallen


def _build_own_side(obs: dict[str, Any]) -> dict[str, Any]:
    req = obs["request"]
    req_team = (req.get("side") or {}).get("pokemon") or []
    req_active = (req.get("active") or [None])[0]
    my_team = obs["me"]["team"]
    tera_used = any(bool(m.get("tera")) for m in my_team)
    force_switch = bool((req.get("forceSwitch") or [False])[0])

    active_slot = 0
    for i, m in enumerate(my_team):
        if m.get("active"):
            active_slot = i
            break

    mons = []
    for i, mon in enumerate(my_team):
        rp = req_team[i] if i < len(req_team) else {}
        lvl = _level_from_details(rp.get("details", ""))
        maxhp = int(mon.get("maxhp") or 1)
        hp_abs = 0 if mon.get("fainted") else int(mon.get("hp_abs") or round(float(mon.get("hp", 0.0)) * maxhp))
        vols = list(mon.get("volatiles") or ())
        booster_stat, fallen = _booster_and_fallen(vols)

        moves = list(mon.get("moves") or ())
        pp = None
        disabled_moves: list[str] = []
        trapped = False
        locked_move = None
        if i == active_slot and req_active:
            rmoves = req_active.get("moves") or []
            vol_ids = {_to_id(v) for v in vols}
            if rmoves:
                moves = [m.get("id") or m.get("move") for m in rmoves]
                pp = [
                    max(1, int(m.get("pp") or 1))  # Struggle's request entry has no "pp"
                    if m.get("id") == "struggle"
                    else (int(m["pp"]) if m.get("pp") is not None else 1)
                    for m in rmoves
                ]
                disabled_moves = [m.get("id", "") for m in rmoves if m.get("disabled")]
                enabled = [
                    m.get("id")
                    for m in rmoves
                    if not m.get("disabled")
                    and (m.get("pp") is None or int(m["pp"]) > 0 or m.get("id") == "struggle")
                ]
                if ("choicelock" in vol_ids or "encore" in vol_ids) and len(enabled) == 1:
                    locked_move = enabled[0]
            trapped = bool(req_active.get("trapped") or req_active.get("maybeTrapped"))
            keep_vols: list[str] = []
            for v in vols:
                vid = _to_id(v)
                if vid in _MOVE_LOCK_VOLS:
                    if vid in ("choicelock", "encore") and locked_move is not None:
                        keep_vols.append(v)
                    continue
                if not trapped and vid in _TRAP_VOLS:
                    continue
                keep_vols.append(v)
            vols = keep_vols

        if not moves:
            moves = ["tackle"]

        mons.append({
            "species": mon["species"],
            "level": lvl,
            "item": mon.get("item") or "",
            "ability": mon.get("ability") or "",
            "moves": moves[:4],
            "nature": "Serious",
            "evs": None,
            "ivs": None,
            "tera_type": mon.get("tera_type") or (mon.get("types") or ["Normal"])[0],
            "hp": 0 if mon.get("fainted") else max(1, min(hp_abs, maxhp)),
            "maxhp": maxhp,
            "hp_frac": None,
            "stats": _stats_dict(mon.get("stats"), hp_val=maxhp),
            "fainted": bool(mon.get("fainted", False)),
            "status": mon.get("status") or "",
            "boosts": dict(mon.get("boosts") or {}),
            "volatiles": vols,
            "booster_stat": booster_stat,
            "locked_move": locked_move,
            "terastallized": mon.get("tera"),
            "item_gone": mon.get("item") in (None, ""),
            "pp": pp,
            "disabled_moves": disabled_moves,
            "trapped": trapped,
            "fallen": fallen,
        })

    conds = [[k, int(v)] for k, v in (obs["me"].get("conditions") or {}).items()]
    return {
        "name": obs["side"],
        "active_slot": active_slot,
        "side_conditions": conds,
        "tera_used": tera_used,
        "force_switch": force_switch,
        "pokemon": mons,
    }


def _build_opp_mon(mon_view: dict[str, Any], guess: SetGuess | None) -> dict[str, Any]:
    moves = list(mon_view.get("moves") or ())
    if guess is not None:
        seen = {_to_id(m) for m in moves}
        for gm in guess.moves:
            gid = _to_id(gm)
            if gid and gid not in seen and len(moves) < 4:
                moves.append(gm)
                seen.add(gid)
    if not moves:
        moves = ["tackle"]

    item_gone = bool(mon_view.get("item_gone"))
    if item_gone:
        item = ""
    elif mon_view.get("item"):
        item = str(mon_view["item"])
    elif guess is not None and guess.item:
        item = guess.item
    else:
        item = ""

    if mon_view.get("ability"):
        ability = str(mon_view["ability"])
    elif guess is not None and guess.ability:
        ability = guess.ability
    else:
        ability = ""

    tera = mon_view.get("tera")
    if tera:
        tera_type = str(tera)
    elif guess is not None and guess.tera:
        tera_type = guess.tera
    else:
        types = mon_view.get("types") or ["Normal"]
        tera_type = str(types[0]) if types else "Normal"

    seen_on_field = float(mon_view.get("hp", 0.0)) > 0.0 or bool(mon_view.get("fainted", False))
    hp_frac = 0.0 if mon_view.get("fainted") else (float(mon_view["hp"]) if seen_on_field else 1.0)
    vols = list(mon_view.get("volatiles") or ())
    booster_stat, fallen = _booster_and_fallen(vols)

    return {
        "species": mon_view["species"],
        "level": int(mon_view.get("level") or 100),
        "item": item,
        "ability": ability,
        "moves": moves[:4],
        "nature": guess.nature if (guess is not None and guess.nature) else "Serious",
        "evs": _stats_dict(guess.evs if (guess is not None and guess.evs) else _DEFAULT_EVS),
        "ivs": None,
        "tera_type": tera_type,
        "hp": None,
        "maxhp": None,
        "hp_frac": hp_frac,
        "stats": None,
        "fainted": bool(mon_view.get("fainted", False)),
        "status": mon_view.get("status") or "",
        "boosts": dict(mon_view.get("boosts") or {}),
        "volatiles": vols,
        "booster_stat": booster_stat,
        "locked_move": None,
        "terastallized": tera,
        "item_gone": item_gone,
        "pp": None,
        "disabled_moves": [],
        "trapped": False,
        "fallen": fallen,
    }


def _sanitize_opp_team(
    opp_team: list[dict[str, Any]], opp_guesses: list[SetGuess | None] | None
) -> tuple[list[dict[str, Any]], list[SetGuess | None]]:
    """Trim `@pkmn/client` Illusion duplicates so `len(team) <= 6` while preserving order and active mon."""
    guesses = list(opp_guesses) if opp_guesses is not None else [None] * len(opp_team)
    if len(guesses) < len(opp_team):
        guesses.extend([None] * (len(opp_team) - len(guesses)))
    if len(opp_team) <= 6:
        return opp_team, guesses[: len(opp_team)]

    entries: list[tuple[int, dict[str, Any], SetGuess | None]] = [
        (i, opp_team[i], guesses[i]) for i in range(len(opp_team))
    ]

    # First drop excess duplicate-species non-active entries (unrevealed illusions / fewest moves first).
    while len(entries) > 6:
        counts: dict[str, int] = {}
        for _, m, _ in entries:
            sid = _to_id(m.get("species"))
            counts[sid] = counts.get(sid, 0) + 1
        dup_candidates = [
            pos
            for pos, (_, m, _) in enumerate(entries)
            if not m.get("active") and counts.get(_to_id(m.get("species")), 0) > 1
        ]
        if not dup_candidates:
            break
        def _drop_key(pos: int) -> tuple[int, int, int]:
            orig_i, m, _ = entries[pos]
            unrevealed = 1 if (float(m.get("hp", 0.0)) == 0.0 and not m.get("fainted")) else 0
            n_moves = len(m.get("moves") or ())
            return (unrevealed, -n_moves, orig_i)

        victim = max(dup_candidates, key=_drop_key)
        entries.pop(victim)

    # Fallback: trim trailing non-active entries if a malformed team still exceeds 6.
    while len(entries) > 6:
        victim = next((pos for pos in range(len(entries) - 1, -1, -1) if not entries[pos][1].get("active")), len(entries) - 1)
        entries.pop(victim)

    return [m for _, m, _ in entries], [g for _, _, g in entries]


def _build_opp_side(
    obs: dict[str, Any],
    opp_mons_patch: list[dict[str, Any]],
    opp_team: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    opp = obs["opp"]
    team = opp_team if opp_team is not None else opp["team"]
    active_slot = next((i for i, m in enumerate(team) if m.get("active")), None)
    if active_slot is None:
        active_slot = next((i for i, m in enumerate(team) if not m.get("fainted")), 0)
    act_fainted = bool(opp_mons_patch[active_slot].get("fainted", False))
    other_alive = any(not m.get("fainted", False) for i, m in enumerate(opp_mons_patch) if i != active_slot)
    force_switch = act_fainted and other_alive
    tera_used = any(bool(m.get("tera")) for m in team)
    conds = [[k, int(v)] for k, v in (opp.get("conditions") or {}).items()]
    opp_name = "p2" if obs["side"] == "p1" else "p1"
    return {
        "name": opp_name,
        "active_slot": active_slot,
        "side_conditions": conds,
        "tera_used": tera_used,
        "force_switch": force_switch,
        "pokemon": opp_mons_patch,
    }


def build_opp_reveal_mask(
    obs: dict[str, Any],
    opp_mons_patch: list[dict[str, Any]] | None = None,
    opp_team: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build `OppRevealMask` from `obs["opp"]["team"]` so branch leaves don't leak hidden sets."""
    team = opp_team if opp_team is not None else obs["opp"]["team"]
    revealed = []
    revealed_moves = []
    revealed_item = []
    revealed_ability = []
    revealed_tera = []
    initial_item = []
    initial_ability = []
    revealed_tera_type = []

    for i, mon in enumerate(team):
        seen = float(mon.get("hp", 0.0)) > 0.0 or bool(mon.get("fainted", False))
        revealed.append(seen)
        revealed_moves.append(list(mon.get("moves") or ()))
        has_item = mon.get("item") not in (None, "", "(exists)") or bool(mon.get("item_gone"))
        revealed_item.append(has_item)
        revealed_ability.append(mon.get("ability") not in (None, ""))
        revealed_tera.append(mon.get("tera") not in (None, ""))
        revealed_tera_type.append(mon.get("tera"))
        if opp_mons_patch and i < len(opp_mons_patch):
            initial_item.append(_to_id(opp_mons_patch[i].get("item")))
            initial_ability.append(_to_id(opp_mons_patch[i].get("ability")))
        else:
            initial_item.append(_to_id(mon.get("item")))
            initial_ability.append(_to_id(mon.get("ability")))

    return {
        "revealed": revealed,
        "revealed_moves": revealed_moves,
        "revealed_item": revealed_item,
        "revealed_ability": revealed_ability,
        "revealed_tera": revealed_tera,
        "initial_item": initial_item,
        "initial_ability": initial_ability,
        "revealed_tera_type": revealed_tera_type,
    }


def snapshot_from_obs(
    obs: dict[str, Any],
    opp_guesses: list[SetGuess | None] | None = None,
    seed: str = "1,2,3,4",
    format_id: str = "gen9ou",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a `(BattleSnapshot_dict, OppRevealMask_dict)` pair ordered `[p1, p2]`."""
    opp_team, guesses = _sanitize_opp_team(obs["opp"]["team"], opp_guesses)
    opp_mons = [_build_opp_mon(m, guesses[i]) for i, m in enumerate(opp_team)]

    me_side = _build_own_side(obs)
    opp_side = _build_opp_side(obs, opp_mons, opp_team=opp_team)
    sides = [me_side, opp_side] if obs["side"] == "p1" else [opp_side, me_side]

    field = obs.get("field") or {}
    pw = [[str(p), None] for p in (field.get("pseudo_weather") or ())]
    snap = {
        "format_id": format_id,
        "turn": max(1, int(obs.get("turn") or 1)),
        "seed": seed,
        "field": {
            "weather": field.get("weather"),
            "weather_duration": None,
            "terrain": field.get("terrain"),
            "terrain_duration": None,
            "pseudo_weather": pw,
        },
        "sides": sides,
    }
    mask = build_opp_reveal_mask(obs, opp_mons, opp_team=opp_team)
    return snap, mask


@dataclass(frozen=True)
class DeterminizedWorld:
    weight: float
    snapshot_json: str
    reveal_mask_json: str
    opp_active_set: SetGuess | None


def _active_candidates(mon_belief: MonBelief | None, max_worlds: int, min_prob: float) -> list[tuple[SetGuess | None, float]]:
    if mon_belief is None or not mon_belief.sets:
        return [(None, 1.0)]
    kept = [s for s in mon_belief.sets if s.p >= min_prob][:max_worlds]
    if not kept:
        kept = [mon_belief.sets[0]]
    total = sum(s.p for s in kept)
    if total <= 0.0:
        w = 1.0 / len(kept)
        return [(s, w) for s in kept]
    return [(s, s.p / total) for s in kept]


def build_worlds(
    obs: dict[str, Any],
    belief: OpponentBelief | None,
    max_worlds: int = 4,
    min_prob: float = 0.03,
    format_id: str = "gen9ou",
) -> list[DeterminizedWorld]:
    """Determinize the opponent's hidden state into `<= max_worlds` belief-weighted snapshots."""
    assert max_worlds >= 1, max_worlds
    opp_team = obs["opp"]["team"]
    active_idx = next((i for i, m in enumerate(opp_team) if m.get("active")), 0)

    base_guesses: list[SetGuess | None] = []
    for i in range(len(opp_team)):
        mb = belief.mons[i] if (belief is not None and i < len(belief.mons)) else None
        base_guesses.append(mb.most_likely_set() if mb is not None else None)

    active_mb = belief.mons[active_idx] if (belief is not None and active_idx < len(belief.mons)) else None
    candidates = _active_candidates(active_mb, max_worlds=max_worlds, min_prob=min_prob)

    worlds: list[DeterminizedWorld] = []
    for guess, weight in candidates:
        guesses = list(base_guesses)
        if active_idx < len(guesses):
            guesses[active_idx] = guess
        snap, mask = snapshot_from_obs(obs, opp_guesses=guesses, format_id=format_id)
        worlds.append(DeterminizedWorld(
            weight=float(weight),
            snapshot_json=json.dumps(snap, separators=(",", ":")),
            reveal_mask_json=json.dumps(mask, separators=(",", ":")),
            opp_active_set=guess,
        ))
    return worlds
