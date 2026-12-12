"""Measure RL rollout speed (decisions per second) under different runner settings, and check
that the games come out the same.

    python scripts/bench_rollout.py --ckpt runs/bc2/best.pt --device cuda --games 128 \
        --configs "6x24:nobatch,6x24,6x64,12x48"

A config is WORKERSxPER_WORKER, with ":nobatch" for the old one-worker-at-a-time loop. The
learner (sampling, T=0.5, like training) plays half its games against itself and half
against heuristic_belief, same seeds in every config. "same" = share of games whose winner
and length match the first config (GPU batching can change float rounding, very rarely a
sampled move).
"""
from __future__ import annotations

import argparse
import random
import time

from pokebot.agents import AGENTS
from pokebot.imitation.train import load_policy
from pokebot.rl.rollout import RolloutAgent
from pokebot.sim import BattleSpec, RunStats, WorkerPool, play_battles
from pokebot.teams import TEAMS_DIR, load_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--configs", default="6x24:nobatch,6x24,6x64")
    args = ap.parse_args()
    teams = load_dir(TEAMS_DIR / "gen9ou").teams
    model, enc, meta = load_policy(args.ckpt, args.device)
    window = meta.get("train", {}).get("window", 32)
    ref = None
    for cfg in args.configs.split(","):
        shape, _, flag = cfg.partition(":")
        workers, per = map(int, shape.split("x"))
        learner = RolloutAgent(model, enc, window=window, device=args.device, temperature=0.5)
        with WorkerPool(workers) as pool:
            packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams])]
            rng = random.Random(0)
            specs = [BattleSpec(i, packed[rng.randrange(len(packed))], packed[rng.randrange(len(packed))],
                                rng.getrandbits(64), "a", "a" if i % 2 else "h") for i in range(args.games)]
            st = RunStats()
            t0 = time.perf_counter()
            res = play_battles(specs, {"a": learner, "h": AGENTS["heuristic_belief"]()}, pool, per, stats=st,
                               batch_workers=flag != "nobatch")
            wall = time.perf_counter() - t0
        out = [(r.winner, r.turns) for r in res]
        same = 1.0 if ref is None else sum(a == b for a, b in zip(out, ref)) / len(out)
        ref = ref or out
        print(f"{cfg:<14} {st.decisions / wall:7.0f} decisions/s  {wall:6.1f}s  sim busy {st.host_s / workers / wall:4.0%}"
              f"  same {same:.0%}", flush=True)


if __name__ == "__main__":
    main()
