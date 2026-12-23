"""Collecting PPO experience: a learned player that samples its moves and records, for every
decision, exactly what the update step needs to recompute that decision later.

Per decision we keep the encoded state, the previous action (an input of the network), the
action taken, its log-probability and the value estimate at the time, and a "potential"
(material balance) for optional reward shaping. Both sides of a self-play battle can be the
same `RolloutAgent`; its memory is keyed by (battle, side).

Rewards are attached after the battle (`finish`), when the winner is known.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..actions import Action
from ..decision import Decision
from ..encoding import EncodedState
from ..agents.learned import PolicyAgent

STATE_FIELDS = tuple(f for f in EncodedState.__dataclass_fields__)  # species ... action_mask


def material(obs: dict[str, Any]) -> float:
    """Our total HP fraction minus theirs, over 6 Pokemon each, in [-1, 1]. Unrevealed
    opposing Pokemon count as full HP. Used as a shaping potential."""
    mine = sum(m["hp"] for m in obs["me"]["team"] if not m["fainted"])
    opp_team = obs["opp"]["team"]
    # Team preview lists all six; one not sent out yet has hp 0 but isn't fainted: count it as full.
    theirs = sum(p["hp"] if p["hp"] > 0 else 1.0 for p in opp_team if not p["fainted"]) \
        + max(0, obs["opp"].get("total", 6) - len(opp_team))
    return (mine - theirs) / 6.0


@dataclass
class Trajectory:
    """One player's decisions in one battle, as arrays with a leading [T] dimension."""

    battle: int          # BattleSpec.id
    side: str
    states: dict[str, np.ndarray]
    prev: np.ndarray     # int64 [T]
    action: np.ndarray   # int64 [T]
    logp: np.ndarray     # float32 [T]
    value: np.ndarray    # float32 [T], value-head logit (P(win)) at play time
    potential: np.ndarray  # float32 [T]
    opponent: str = ""
    outcome: float = 0.0  # +1 win, -1 loss, 0 tie

    def __len__(self) -> int:
        return len(self.action)


class RolloutAgent(PolicyAgent):
    """Samples from the policy and records every decision it makes. With temperature T the
    policy is softmax(logits / T); the PPO update uses the same T, so the recorded
    log-probabilities stay exact."""

    def __init__(self, *args: Any, **kw: Any):
        kw.setdefault("greedy", False)
        super().__init__(*args, **kw)
        self._open: dict[Any, list[dict[str, Any]]] = {}
        self.finished: dict[tuple[int, str], dict[str, Any]] = {}

    def end_battle(self, battle: object) -> None:
        super().end_battle(battle)
        for side in ("p1", "p2"):
            steps = self._open.pop((battle, side), None)
            if steps:
                # battle is (run_key, spec.id); trajectories are looked up by spec id.
                self.finished[(battle[1], side)] = self._arrays(steps)  # type: ignore[index]

    def _arrays(self, steps: list[dict[str, Any]]) -> dict[str, Any]:
        """A finished battle's steps as arrays, made right away so that only one copy of the
        round's states (about 17 KB per decision) is ever in memory."""
        if all(s["wire"] is not None for s in steps):
            states = self.encoder.decode_worker_batch([s["wire"] for s in steps])
        else:
            rows = [s["state"] or vars(self.encoder.decode_worker(s["wire"])) for s in steps]
            states = {k: np.stack([r[k] for r in rows]) for k in STATE_FIELDS}
        return dict(
            states={k: states[k] for k in STATE_FIELDS},
            prev=np.asarray([s["prev"] for s in steps], np.int64),
            action=np.asarray([s["action"] for s in steps], np.int64),
            logp=np.asarray([s["logp"] for s in steps], np.float32),
            value=np.asarray([s["value"] for s in steps], np.float32),
            potential=np.asarray([s["potential"] for s in steps], np.float32),
        )

    @torch.no_grad()
    def _choose(self, items: list[tuple[Decision, random.Random]]) -> list[Action]:
        logits, value, batch, mems = self._forward(items)
        logp_all = torch.log_softmax(logits.float() / self.temperature, -1).cpu().numpy()
        value = value.float().cpu().numpy()
        out = []
        # Encoded by the sim workers: the bytes are the state. Slices of `batch` would keep the
        # whole batch in memory until its last battle ends.
        for i, (d, rng) in enumerate(items):
            p = np.exp(logp_all[i].astype(np.float64))
            a = int(rng.choices(range(len(p)), weights=p)[0])
            if Action(a) not in d.legal:  # mask and request legality should agree
                a = d.legal[0].index
            self._open.setdefault((d.battle, d.side), []).append({
                "wire": d.encoded,
                "state": {k: batch[k][i] for k in STATE_FIELDS} if d.encoded is None else None,
                "prev": mems[i]["prev"],
                "action": a,
                "logp": float(logp_all[i][a]),
                "value": float(value[i]),
                "potential": d.potential if d.potential is not None else material(d.obs),
            })
            mems[i]["prev"] = a
            out.append(Action(a))
        return out

    def take(self, battle_id: int, side: str) -> Trajectory | None:
        steps = self.finished.pop((battle_id, side), None)
        if not steps:
            return None
        return Trajectory(battle=battle_id, side=side, **steps)

    def clear(self) -> None:
        self._open.clear()
        self.finished.clear()
        self.memory.clear()
        self.history.clear()
