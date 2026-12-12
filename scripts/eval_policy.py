"""Play a trained policy against the baselines in our sim and report win rates.

    python scripts/eval_policy.py --ckpt runs/bc1/best.pt --vs random,maxdmg,heuristic,heuristic_belief --games 200

Same paired-games setup as scripts/round_robin.py (each team pairing and seed played from both
sides), teams from teams/gen9ou/. The policy plays greedily (its most likely action) unless
--sample is given.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round_robin import a_score, paired_specs, wilson  # noqa: E402

from pokebot.agents import AGENTS  # noqa: E402
from pokebot.agents.learned import PolicyAgent  # noqa: E402
from pokebot.sim import RunStats, WorkerPool, play_battles  # noqa: E402
from pokebot.teams import TEAMS_DIR, load_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vs", default="random,maxdmg,heuristic,heuristic_belief")
    ap.add_argument("--games", type=int, default=200, help="games per opponent (rounded down to even)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--per-worker", type=int, default=16)
    ap.add_argument("--sample", action="store_true", help="sample actions instead of taking the most likely")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    agent = PolicyAgent.from_checkpoint(args.ckpt, device=args.device, greedy=not args.sample,
                                        temperature=args.temperature)
    teams = load_dir(TEAMS_DIR / "gen9ou")
    rng = random.Random(args.seed)
    report = []
    with WorkerPool(args.workers) as pool:
        packed = {t.name: r["packed"] for t, r in zip(teams.teams, pool.validate("gen9ou", [t.text for t in teams.teams]))}
        next_id = 0
        for opp in args.vs.split(","):
            specs = paired_specs(packed, "policy", opp, args.games // 2, rng, "gen9ou", next_id)
            next_id += len(specs)
            st = RunStats()
            results = play_battles(specs, {"A:policy": agent, f"B:{opp}": AGENTS[opp]()}, pool, args.per_worker, stats=st)
            score, ties = a_score(results)
            n = len(results)
            lo, hi = wilson(score, n)
            turns = sum(r.turns for r in results) / n
            print(f"policy vs {opp:<16} {score / n:6.1%}  [{max(lo, 0):.0%}-{hi:.0%}]  n={n} ties={ties}  "
                  f"avg {turns:.0f} turns  {st.decisions_per_s:.0f} decisions/s", flush=True)
            report.append({"opponent": opp, "n": n, "score": score, "ties": ties, "ci95": [lo, hi], "avg_turns": turns})
    if args.out:
        args.out.write_text(json.dumps({"ckpt": args.ckpt, "results": report}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
