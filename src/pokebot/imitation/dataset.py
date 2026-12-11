"""Replay trajectories as training data: encoding, sharded storage, and window sampling.

Storage: one compressed .npz per shard (a few thousand trajectories). Steps of all the
trajectories in a shard are concatenated; `traj_start` marks where each one begins.

    species, items, abilities  int16 [N, 12]        embedding ids (encoding/encoder.py)
    moves                      int16 [N, 12, 4]
    mon_feats                  f16   [N, 12, MON]
    move_feats                 f16   [N, 12, 4, MOVE]
    global_feats               f16   [N, GLOBAL]
    belief                     f16   [N, 6, BELIEF]
    action_mask                bool  [N, 13]
    action                     int8  [N]   -1 = we couldn't see what they chose (no loss)
    kind                       int8  [N]   0 = start-of-turn choice, 1 = forced switch
    turn                       int16 [N]
    traj_start                 int64 [T+1]
    traj_won, traj_rating, traj_side    per trajectory
    traj_id                    str   [T]   replay id

The model sees a trajectory as a sequence (the history transformer), so training samples
windows of consecutive steps of one trajectory, not single steps.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from ..encoding import StateEncoder

STATE_KEYS = ("species", "items", "abilities", "moves", "mon_feats", "move_feats", "global_feats",
              "belief", "action_mask")
_DTYPES = {"species": np.int16, "items": np.int16, "abilities": np.int16, "moves": np.int16,
           "mon_feats": np.float16, "move_feats": np.float16, "global_feats": np.float16,
           "belief": np.float16, "action_mask": np.bool_}
KIND = {"move": 0, "force": 1}


def encode_trajectory(encoder: StateEncoder, steps: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Encode one player's steps (from the `convert` worker op) into stacked arrays."""
    states = [encoder.encode(s["obs"], s.get("features")) for s in steps]
    out = {k: np.stack([getattr(st, k) for st in states]).astype(_DTYPES[k]) for k in STATE_KEYS}
    out["action"] = np.asarray([s["action"] for s in steps], np.int8)
    out["kind"] = np.asarray([KIND[s["kind"]] for s in steps], np.int8)
    out["turn"] = np.asarray([s["turn"] or 0 for s in steps], np.int16)
    return out


class ShardWriter:
    """Collects encoded trajectories and writes a shard every `per_shard` of them."""

    def __init__(self, out_dir: Path, prefix: str = "shard", per_shard: int = 4000):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.per_shard = per_shard
        self.trajs: list[tuple[dict[str, np.ndarray], dict[str, Any]]] = []
        self.written: list[Path] = []
        self._n = len(list(self.out_dir.glob(f"{prefix}-*.npz")))

    def add(self, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
        self.trajs.append((arrays, meta))
        if len(self.trajs) >= self.per_shard:
            self.flush()

    def flush(self) -> Path | None:
        if not self.trajs:
            return None
        lengths = [len(a["action"]) for a, _ in self.trajs]
        data = {k: np.concatenate([a[k] for a, _ in self.trajs]) for k in self.trajs[0][0]}
        data["traj_start"] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        data["traj_won"] = np.asarray([m["won"] for _, m in self.trajs], np.bool_)
        data["traj_rating"] = np.asarray([m.get("rating") or 0 for _, m in self.trajs], np.int16)
        data["traj_side"] = np.asarray([m["side"] == "p2" for _, m in self.trajs], np.int8)
        data["traj_id"] = np.asarray([m["id"] for _, m in self.trajs])
        path = self.out_dir / f"{self.prefix}-{self._n:04d}.npz"
        np.savez_compressed(path, **data)
        self._n += 1
        self.written.append(path)
        self.trajs = []
        return path


@dataclass
class Shard:
    """One shard loaded into memory."""

    data: dict[str, np.ndarray]

    @staticmethod
    def load(path: Path) -> "Shard":
        with np.load(path) as z:
            return Shard({k: z[k] for k in z.files})

    @property
    def n_traj(self) -> int:
        return len(self.data["traj_start"]) - 1

    @property
    def n_steps(self) -> int:
        return int(self.data["traj_start"][-1])

    def bounds(self, t: int) -> tuple[int, int]:
        s = self.data["traj_start"]
        return int(s[t]), int(s[t + 1])


def select_trajectories(shard: Shard, min_rating: int = 0, winners_only: bool = False) -> np.ndarray:
    keep = shard.data["traj_rating"] >= min_rating
    if winners_only:
        keep &= shard.data["traj_won"]
    return np.flatnonzero(keep)


def windows(shard: Shard, trajs: np.ndarray, length: int, rng: random.Random) -> list[tuple[int, int]]:
    """Cover each trajectory with windows of `length` steps (the last one may be shorter),
    starting at a random offset so the model sees every amount of history."""
    out = []
    for t in trajs:
        lo, hi = shard.bounds(int(t))
        start = lo - rng.randrange(length) if hi - lo > length else lo
        for a in range(start, hi, length):
            out.append((max(a, lo), min(a + length, hi)))
    return out


def batch_windows(shard: Shard, wins: Sequence[tuple[int, int]], length: int) -> dict[str, np.ndarray]:
    """Stack windows into [B, length, ...] arrays, right-padded; `valid` marks real steps.
    Also adds `prev_action` (our previous action in the trajectory, 13 = none/unknown) and
    `won` per window."""
    d = shard.data
    B = len(wins)
    out: dict[str, np.ndarray] = {}
    for k in STATE_KEYS + ("action", "kind"):
        src = d[k]
        arr = np.zeros((B, length) + src.shape[1:], src.dtype)
        for i, (a, b) in enumerate(wins):
            arr[i, : b - a] = src[a:b]
        out[k] = arr
    out["valid"] = np.zeros((B, length), np.bool_)
    out["prev_action"] = np.full((B, length), 13, np.int64)
    out["won"] = np.zeros(B, np.float32)
    traj_of = np.searchsorted(d["traj_start"], [a for a, _ in wins], side="right") - 1
    for i, (a, b) in enumerate(wins):
        out["valid"][i, : b - a] = True
        lo = int(d["traj_start"][traj_of[i]])
        prev = d["action"][max(a - 1, lo): b - 1].astype(np.int64)
        prev[prev < 0] = 13
        if a == lo:
            out["prev_action"][i, 1: b - a] = prev
        else:
            out["prev_action"][i, : b - a] = prev
        out["won"][i] = float(d["traj_won"][traj_of[i]])
    out["action"] = out["action"].astype(np.int64)
    out["action"][~out["valid"]] = -1
    # Unlabelled steps and steps with no legal action can't be trained on.
    out["action"][~out["action_mask"].any(-1)] = -1
    out["action_mask"][~out["action_mask"].any(-1)] = True  # avoid all -inf rows
    return out


def iterate_batches(paths: Sequence[Path], batch_size: int, length: int, rng: random.Random,
                    min_rating: int = 0, winners_only: bool = False) -> Iterator[dict[str, np.ndarray]]:
    """One pass over the shards in random order, batches of windows shuffled within a shard."""
    paths = list(paths)
    rng.shuffle(paths)
    for p in paths:
        shard = Shard.load(p)
        wins = windows(shard, select_trajectories(shard, min_rating, winners_only), length, rng)
        rng.shuffle(wins)
        for i in range(0, len(wins) - batch_size + 1, batch_size):
            yield batch_windows(shard, wins[i: i + batch_size], length)
