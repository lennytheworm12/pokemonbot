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
    reward                     f32   [N]   optional per-step shaped reward (+200 on terminal win)
    traj_start                 int64 [T+1]
    traj_won, traj_rating, traj_side    per trajectory
    traj_id                    str   [T]   replay id

The model sees a trajectory as a sequence (the history transformer), so training samples
windows of consecutive steps of one trajectory, not single steps.
"""
from __future__ import annotations

import itertools
import os
import queue
import random
import re
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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

# Potential-based AggressiveShapedReward:
#   r_t = 1.0 * (damage_done + hp_gain) + 2.0 * (removed_pokemon - lost_pokemon)  for t < T-1
#   r_{T-1} = +200.0 if won else 0.0
# Using full-team HP & alive counts makes shaping exact telescoping (bounded in [-18, +18]),
# immune to switch/pivot reward farming while matching Metamon's win/loss scale.
SHAPED_REWARD_HP_WEIGHT = 1.0
SHAPED_REWARD_KO_WEIGHT = 2.0
SHAPED_REWARD_WIN = 200.0


def compute_shaped_rewards(mon_feats: np.ndarray, won: bool, encoder: StateEncoder) -> np.ndarray:
    """Compute per-step shaped rewards from stacked `mon_feats` [T, 12, MON_DIM]."""
    T = len(mon_feats)
    rewards = np.zeros(T, dtype=np.float32)
    if T == 0:
        return rewards
    slices = encoder.mon.slices
    present_i = slices["present"].start
    fainted_i = slices["fainted"].start
    hp_i = slices["hp"].start

    present = mon_feats[:, :, present_i] > 0.5
    hp = np.where(present, np.clip(mon_feats[:, :, hp_i].astype(np.float32), 0.0, 1.0), 0.0)
    alive = present & ~(mon_feats[:, :, fainted_i] > 0.5)

    if T > 1:
        my_hp = hp[:, :6].sum(axis=1)
        opp_hp = hp[:, 6:].sum(axis=1)
        my_alive = alive[:, :6].sum(axis=1).astype(np.float32)
        opp_alive = alive[:, 6:].sum(axis=1).astype(np.float32)

        hp_gain = my_hp[1:] - my_hp[:-1]
        damage_done = opp_hp[:-1] - opp_hp[1:]
        removed = opp_alive[:-1] - opp_alive[1:]
        lost = my_alive[:-1] - my_alive[1:]
        rewards[:-1] = (
            SHAPED_REWARD_HP_WEIGHT * (damage_done + hp_gain)
            + SHAPED_REWARD_KO_WEIGHT * (removed - lost)
        )
    if won:
        rewards[-1] += SHAPED_REWARD_WIN
    return rewards


def encode_trajectory(encoder: StateEncoder, steps: Sequence[dict[str, Any]],
                      won: bool | None = None) -> dict[str, np.ndarray]:
    """Encode one player's steps (from the `convert` worker op) into stacked arrays."""
    states = [encoder.encode(s["obs"], s.get("features")) for s in steps]
    mon_f32 = np.stack([st.mon_feats for st in states]) if states else np.zeros((0, 12, encoder.mon.dim), np.float32)
    out = {k: np.stack([getattr(st, k) for st in states]).astype(_DTYPES[k]) for k in STATE_KEYS}
    out["action"] = np.asarray([s["action"] for s in steps], np.int8)
    out["kind"] = np.asarray([KIND[s["kind"]] for s in steps], np.int8)
    out["turn"] = np.asarray([s["turn"] or 0 for s in steps], np.int16)
    if won is not None:
        out["reward"] = compute_shaped_rewards(mon_f32, bool(won), encoder)
    return out


def played_trajectory(states: dict[str, np.ndarray], action: np.ndarray, won: bool,
                      encoder: StateEncoder) -> dict[str, np.ndarray]:
    """Shard arrays for one side of a battle our own agent played, from its stacked encoded states
    ([T, ...] at full precision: the rewards come from HP changes) and actions."""
    glob = states["global_feats"]
    out = {k: states[k].astype(_DTYPES[k]) for k in STATE_KEYS}
    out["action"] = np.asarray(action, np.int8)
    out["kind"] = (glob[:, encoder.glob.slices["force_switch"].start] > 0.5).astype(np.int8)
    out["turn"] = np.rint(glob[:, encoder.glob.slices["turn"].start].astype(np.float64) * 100).astype(np.int16)
    out["reward"] = compute_shaped_rewards(states["mon_feats"].astype(np.float32), won, encoder)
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
        pat = re.compile(rf"^{re.escape(prefix)}-(\d+)\.npz$")
        existing = [int(m.group(1)) for p in self.out_dir.iterdir() if (m := pat.match(p.name))]
        self._n = (max(existing) + 1) if existing else 0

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
        data["traj_source"] = np.asarray([int(m.get("source", 0)) for _, m in self.trajs], np.int8)
        data["traj_id"] = np.asarray([m["id"] for _, m in self.trajs])
        path = self.out_dir / f"{self.prefix}-{self._n:04d}.npz"
        tmp = path.with_name(f"{path.stem}.tmp.npz")
        np.savez_compressed(tmp, **data)
        os.replace(tmp, path)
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
    out["done"] = np.zeros((B, length), np.bool_)
    out["prev_action"] = np.full((B, length), 13, np.int64)
    out["won"] = np.zeros(B, np.float32)
    out["rating"] = np.zeros(B, np.int16)
    has_reward = "reward" in d
    if has_reward:
        out["reward"] = np.zeros((B, length), np.float32)
    traj_of = np.searchsorted(d["traj_start"], [a for a, _ in wins], side="right") - 1
    for i, (a, b) in enumerate(wins):
        n = b - a
        out["valid"][i, :n] = True
        ti = int(traj_of[i])
        lo = int(d["traj_start"][ti])
        hi = int(d["traj_start"][ti + 1])
        won_i = float(d["traj_won"][ti])
        if n > 0 and b == hi:
            out["done"][i, n - 1] = True
        if has_reward:
            out["reward"][i, :n] = d["reward"][a:b]
        prev = d["action"][max(a - 1, lo): b - 1].astype(np.int64)
        prev[prev < 0] = 13
        if a == lo:
            out["prev_action"][i, 1:n] = prev
        else:
            out["prev_action"][i, :n] = prev
        out["won"][i] = won_i
        out["rating"][i] = int(d["traj_rating"][ti])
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


# Where a training stream is: (epoch, shard number within the epoch, batch number within the shard).
StreamPos = tuple[int, int, int]


def stream_batches(paths: Sequence[Path], batch_size: int, length: int, seed: int = 0, epochs: int | None = 1,
                   min_rating: int = 0, winners_only: bool = False, start: StreamPos = (0, 0, 0),
                   loaders: int = 2, queue_size: int = 4) -> Iterator[tuple[StreamPos, dict[str, np.ndarray]]]:
    """Training batches, prepared in background threads, as (position after this batch, batch).

    Passing a yielded position back as `start` continues with exactly the batches that would have
    come next. That works because each epoch's shard order and each shard's windows come from their
    own generator, seeded by (seed, epoch, shard name), not from one running generator.
    `epochs=None` repeats forever. Up to `loaders` + 1 unpacked shards are in memory at once."""
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("no shards to train on")
    out: queue.Queue = queue.Queue(maxsize=max(1, queue_size))
    stop = threading.Event()

    def load(epoch: int, path: Path) -> tuple[Shard, list[tuple[int, int]]]:
        rng = random.Random(f"{seed}/{epoch}/{path.name}")
        shard = Shard.load(path)
        wins = windows(shard, select_trajectories(shard, min_rating, winners_only), length, rng)
        rng.shuffle(wins)
        return shard, wins

    def plan() -> Iterator[tuple[int, int, Path]]:
        for epoch in itertools.count(start[0]) if epochs is None else range(start[0], epochs):
            order = list(paths)
            random.Random(f"{seed}/{epoch}").shuffle(order)
            for i in range(start[1] if epoch == start[0] else 0, len(order)):
                yield epoch, i, order[i]

    def put(item: Any) -> bool:
        while not stop.is_set():
            try:
                out.put(item, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def produce() -> None:
        pool = ThreadPoolExecutor(max(1, loaders), thread_name_prefix="shard-load")
        try:
            todo, pending = plan(), deque()
            empty_shards = 0

            def top_up() -> None:
                for epoch, i, path in itertools.islice(todo, max(1, loaders) - len(pending)):
                    pending.append((epoch, i, pool.submit(load, epoch, path)))

            while not stop.is_set():
                top_up()
                if not pending:
                    break
                epoch, i, fut = pending.popleft()
                top_up()  # the next shards unpack while this one is used
                shard, wins = fut.result()
                del fut
                n = len(wins) // batch_size
                empty_shards = 0 if n else empty_shards + 1
                if empty_shards >= len(paths):
                    raise ValueError(f"no shard has {batch_size} windows to fill a batch "
                                     f"(min_rating={min_rating}, winners_only={winners_only})")
                for b in range(start[2] if (epoch, i) == start[:2] else 0, n):
                    batch = batch_windows(shard, wins[b * batch_size: (b + 1) * batch_size], length)
                    if not put(((epoch, i, b + 1), batch)):
                        return
            put(None)
        except BaseException as e:  # hand it to the training thread
            put(e)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    thread = threading.Thread(target=produce, name="batch-stream", daemon=True)
    thread.start()
    try:
        while True:
            item = out.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        thread.join(timeout=30)
