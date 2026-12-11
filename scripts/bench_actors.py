"""Measure one RL rollout collection (games_per_iter battles, league opponents) with different
numbers of actor processes, e.g. on the training machine before choosing --actors/--workers:

    python scripts/bench_actors.py --ckpt runs/bc2/best.pt --device cuda --games 192 --configs "1x6,2x3,3x3,4x2,4x3,6x2"

A config is ACTORSxWORKERS (sim workers per actor). Each config replays the same battles.
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path


def main() -> None:
    from pokebot.rl.actors import ActorPool
    from pokebot.rl.train import RLConfig, Trainer
    from pokebot.sim import WorkerPool

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--games", type=int, default=192)
    ap.add_argument("--per-worker", type=int, default=24)
    ap.add_argument("--configs", default="1x6,2x3,3x2,4x2")
    args = ap.parse_args()
    ref = None
    for c in args.configs.split(","):
        actors, workers = map(int, c.split("x"))
        cfg = RLConfig(games_per_iter=args.games, workers=workers, per_worker=args.per_worker, actors=actors,
                       device=args.device, baselines="heuristic_belief,heuristic,maxdmg")
        tr = Trainer(Path(tempfile.mkdtemp()), cfg, args.ckpt, {"bc2": args.ckpt}, log=lambda m: None)
        if actors > 1:
            tr.actors = ActorPool(actors, workers, args.device)
        try:
            with WorkerPool(1 if actors > 1 else workers) as pool:
                if actors > 1:  # start the processes and load the networks before timing
                    tr.actors.play([], {}, tr.model.state_dict(), args.ckpt, tr.window, 0.5, 1, 1)
                t = time.perf_counter()
                trajs, _ = tr.collect(pool)
                wall = time.perf_counter() - t
        finally:
            if tr.actors is not None:
                tr.actors.close()
        n = sum(len(t) for t in trajs)
        sig = [(t.battle, t.side, t.outcome, len(t)) for t in trajs]
        same = 1.0 if ref is None else sum(a == b for a, b in zip(sig, ref)) / max(1, len(sig))
        ref = ref or sig
        print(f"{c:<6} {n:6d} learner decisions  {wall:6.1f}s  {n / wall:6.0f}/s  same {same:.0%}", flush=True)


if __name__ == "__main__":
    main()
