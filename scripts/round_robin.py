"""Round-robin between the baseline agents on the Gen 9 OU team pool, plus sim throughput.

Games are played in pairs with the same two teams and seed, once each way round (agent A
on p1 with team X, then agent A on p2 with team X), so team strength and side advantage
largely cancel and the score reflects the agents.

    python scripts/round_robin.py --games 400 --workers 8
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
from pathlib import Path

from pokebot.agents import AGENTS
from pokebot.sim import BattleSpec, RunStats, WorkerPool, play_battles
from pokebot.teams import TEAMS_DIR, load_dir


def wilson(score: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a win rate."""
    if n == 0:
        return (0.0, 1.0)
    p = score / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def paired_specs(packed: dict[str, str], a: str, b: str, n_pairs: int, rng: random.Random,
                 fmt: str, id0: int) -> list[BattleSpec]:
    names = sorted(packed)
    specs = []
    for i in range(n_pairs):
        ta, tb = rng.choice(names), rng.choice(names)
        seed = rng.getrandbits(128)
        specs.append(BattleSpec(id0 + 2 * i, packed[ta], packed[tb], seed, f"A:{a}", f"B:{b}", fmt, (a, b, ta, tb)))
        specs.append(BattleSpec(id0 + 2 * i + 1, packed[tb], packed[ta], seed, f"B:{b}", f"A:{a}", fmt, (a, b, ta, tb)))
    return specs


def a_score(results) -> tuple[float, int]:
    score, ties = 0.0, 0
    for r in results:
        if r.winner is None:
            score, ties = score + 0.5, ties + 1
        elif (r.winner == "p1") == r.spec.p1_agent.startswith("A:"):
            score += 1
    return score, ties


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=400, help="games per pairing (rounded down to even)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--per-worker", type=int, default=16, help="concurrent battles per worker")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--format", default="gen9ou")
    ap.add_argument("--agents", default="random,maxdmg,heuristic")
    ap.add_argument("--out", type=Path, default=None, help="write JSON results here")
    args = ap.parse_args()

    teams = load_dir(TEAMS_DIR / args.format)
    rng = random.Random(args.seed)
    pool = WorkerPool(args.workers)
    try:
        packed = {}
        for team, res in zip(teams.teams, pool.validate(args.format, [t.text for t in teams.teams])):
            if res["errors"]:
                print(f"team {team.name} is not legal in {args.format}: {res['errors']}", file=sys.stderr)
                return 1
            packed[team.name] = res["packed"]
        print(f"{len(packed)} legal teams: {', '.join(packed)}\n")

        names = args.agents.split(",")
        report = {"args": {k: str(v) for k, v in vars(args).items()}, "pairings": []}
        next_id = 0
        for a, b in list(itertools.combinations(names, 2)) + [(n, n) for n in names]:
            specs = paired_specs(packed, a, b, args.games // 2, rng, args.format, next_id)
            next_id += len(specs)
            agents = {f"A:{a}": AGENTS[a](), f"B:{b}": AGENTS[b]()}
            st = RunStats()
            results = play_battles(specs, agents, pool, args.per_worker, stats=st)
            score, ties = a_score(results)
            n = len(results)
            lo, hi = wilson(score, n)
            turns = sum(r.turns for r in results) / n
            print(f"{a:>9} vs {b:<9} {score / n:6.1%}  [{max(lo, 0):.0%}-{hi:.0%}]  n={n} ties={ties}"
                  f"  avg {turns:.0f} turns  | {st.battles_per_s:6.1f} battles/s"
                  f" {st.decisions_per_s:7.0f} decisions/s", flush=True)
            report["pairings"].append({
                "a": a, "b": b, "n": n, "a_score": score, "ties": ties, "ci95": [lo, hi],
                "avg_turns": turns, "battles_per_s": st.battles_per_s,
                "decisions_per_s": st.decisions_per_s, "wall_s": st.wall_s,
            })
        if args.out:
            args.out.write_text(json.dumps(report, indent=2))
    finally:
        pool.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
