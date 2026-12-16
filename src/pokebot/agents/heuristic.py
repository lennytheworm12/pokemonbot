"""A hand-written player in the style of a decent beginner: take KOs, avoid bad matchups,
set up or lay hazards when safe, heal when low, otherwise hit hard.

Its numbers come from the damage calc in `features`. `HeuristicAgent` assumes one average
spread for the opponent; `HeuristicBeliefAgent` averages over the belief model's likely sets
(sim/src/belief.mjs), which also tells it the opponent's unrevealed moves and likely Speed. It is a sparring partner and a sanity check for the
learned agents, not something to tune for long.
"""
from __future__ import annotations

import random

from ..actions import Action
from ..decision import Decision
from .base import Agent
from .max_damage import expected_damage

SETUP_STAT = {
    "swordsdance": "atk", "dragondance": "atk", "bulkup": "atk", "curse": "atk",
    "nastyplot": "spa", "calmmind": "spa", "quiverdance": "spa",
    "irondefense": "def", "agility": "spe",
}
RECOVERY = {"recover", "roost", "moonlight", "morningsun", "slackoff", "softboiled", "synthesis", "shoreup"}
HAZARDS = {"stealthrock": 1, "spikes": 3, "stickyweb": 1}

# Without seeing their moves, assume a STAB hit does about this much to a neutral target.
UNSEEN_STAB_DMG = 0.28
SWITCH_MARGIN = 0.2


class HeuristicAgent(Agent):
    needs_features = True
    needs_feature_extras = True

    def choose(self, d: Decision, rng: random.Random) -> Action:
        f = d.features
        if not f:
            return rng.choice(d.legal)
        switches = [a for a in d.legal if not a.is_move]
        moves = [a for a in d.legal if a.is_move]
        if not moves:
            return max(switches, key=lambda a: (self._matchup(d, a.party_pos), -a.index))
        return self._choose_with_active(d, moves, switches)

    # --- scoring helpers -------------------------------------------------------------------

    def _opp(self, d: Decision) -> dict:
        return next(p for p in d.obs["opp"]["team"] if p["active"])

    def _threat(self, d: Decision, pos: int) -> float:
        """How much of `pos`'s max HP the opposing active can probably take in one hit."""
        p = d.features["party"][pos]
        known = p["opp_best_known_dmg"]
        expected = p.get("opp_best_dmg_exp")  # only with a belief model
        if expected is not None:
            return max(expected, known or 0.0)
        guess = UNSEEN_STAB_DMG * p["opp_stab_eff"]
        return guess if known is None else max(known, guess)

    def _faster(self, d: Decision, pos: int) -> bool:
        p = d.features["party"][pos]
        if "p_outspeed" in p:  # only with a belief model
            return p["p_outspeed"] > 0.5
        return p["speed"] > d.features["opp_speed_est"]

    def _matchup(self, d: Decision, pos: int) -> float:
        p = d.features["party"][pos]
        if p is None:
            return float("-inf")
        hp = d.obs["me"]["team"][pos]["hp"]
        opp_hp = self._opp(d)["hp"]
        dealt = min(p["best_dmg"], opp_hp)
        taken = min(self._threat(d, pos), hp)
        # Switching in also eats the hit aimed at the previous mon, so value bulk.
        return dealt - taken + (0.1 if self._faster(d, pos) else 0.0)

    # --- the decision ----------------------------------------------------------------------

    def _choose_with_active(self, d: Decision, moves: list[Action], switches: list[Action]) -> Action:
        feats = d.features["moves"]
        me = d.obs["me"]["team"][0]
        my_hp = me["hp"]
        opp = self._opp(d)
        threat = self._threat(d, 0)
        faster = self._faster(d, 0)
        plain = [a for a in moves if not a.is_tera]
        if not feats:
            return rng_free_best(plain or moves)

        def exp(a: Action) -> float:
            return expected_damage(feats[a.move_slot], tera=a.is_tera)

        def kos(a: Action) -> bool:
            m = feats[a.move_slot]
            lo = (m["tera_dmg"] if a.is_tera else m["dmg"])[0]
            acc = m.get("accuracy")
            return lo >= opp["hp"] and (acc is None or acc >= 0.9)

        # 1. Take a guaranteed KO. If they outspeed and could KO us first, prefer priority.
        killers = [a for a in moves if kos(a)]
        if killers:
            in_danger = not faster and threat >= my_hp
            return max(killers, key=lambda a: (
                in_danger and feats[a.move_slot]["priority"] > 0, not a.is_tera, exp(a), -a.index))

        best_attack = max(plain, key=lambda a: (exp(a), -a.index), default=None)
        best_exp = exp(best_attack) if best_attack else 0.0

        # 2. Get out of a losing matchup if someone on the bench does clearly better.
        if switches:
            stay = self._matchup(d, 0)
            best_sw = max(switches, key=lambda a: (self._matchup(d, a.party_pos), -a.index))
            losing = threat >= my_hp and not faster and best_exp < opp["hp"]
            walled = best_exp < 0.12
            if (losing or walled) and self._matchup(d, best_sw.party_pos) > stay + SWITCH_MARGIN:
                return best_sw

        by_id = {feats[a.move_slot]["id"]: a for a in plain}
        safe = threat < 0.35

        # 3. Set up when they can't punish it.
        for mid, stat in SETUP_STAT.items():
            if mid in by_id and safe and my_hp >= 0.7 and me["boosts"].get(stat, 0) < 2:
                return by_id[mid]

        # 4. Heal when low and the heal won't just be undone next turn.
        if my_hp < 0.45 and threat < 0.5:
            for mid in RECOVERY:
                if mid in by_id:
                    return by_id[mid]

        # 5. Lay hazards early while several opponents are left to take them.
        opp_alive = d.obs["opp"]["total"] - sum(p["fainted"] for p in d.obs["opp"]["team"])
        if safe and opp_alive >= 3:
            for mid, max_layers in HAZARDS.items():
                if mid in by_id and d.obs["opp"]["conditions"].get(mid, 0) < max_layers:
                    return by_id[mid]

        # 6. Hit as hard as possible; Terastallize only if it turns a non-KO into a likely KO.
        teras = [a for a in moves if a.is_tera]
        if teras and best_attack is not None:
            best_tera = max(teras, key=lambda a: (exp(a), -a.index))
            if exp(best_tera) >= opp["hp"] > best_exp:
                return best_tera
        if best_attack is not None and best_exp > 0:
            return best_attack
        return rng_free_best(plain or moves)


def rng_free_best(actions: list[Action]) -> Action:
    """Deterministic fallback: the first legal action."""
    return min(actions, key=lambda a: a.index)


class HeuristicBeliefAgent(HeuristicAgent):
    """The same rules, fed by the belief over opponent sets instead of one average guess."""

    needs_belief = True
