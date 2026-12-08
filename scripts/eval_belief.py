"""How well does the belief model know the opponent's hidden sets?

Plays battles with the belief tracker on, and at every decision compares the belief about
each opposing Pokemon with its real set (which the script knows, the player doesn't):

- item:  probability given to the true item, while the item is still unrevealed
- moves: mean probability given to each true move that hasn't been used yet
- speed: how often the true Speed stat is inside the belief's 10-90% range, and the mean
         absolute error of the median

Run it twice to see what the in-battle evidence adds over the usage-stats prior:

    python scripts/eval_belief.py --games 100
    POKEBOT_BELIEF_SOFT=0 python scripts/eval_belief.py --games 100   # prior + reveals only
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from collections import defaultdict

from pokebot.agents import AGENTS
from pokebot.belief import OpponentBelief
from pokebot.sim import BattleSpec, RunStats, WorkerPool, play_battles
from pokebot.teams import TEAMS_DIR, load_dir

STATS = ["hp", "atk", "def", "spa", "spd", "spe"]


def to_id(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())


def unpack_team(packed: str) -> dict[str, dict]:
    """Showdown's packed team format -> {species id: {item, ability, moves, nature, evs}}."""
    out = {}
    for mon in packed.split("]"):
        f = mon.split("|")
        species = f[1] or f[0]
        evs = [int(x) if x else 0 for x in f[6].split(",")] if f[6] else [0] * 6
        out[to_id(species)] = {
            "item": to_id(f[2]), "ability": to_id(f[3]), "moves": [to_id(m) for m in f[4].split(",")],
            "nature": f[5] or "Serious", "evs": dict(zip(STATS, evs)),
        }
    return out


def match(truth: dict[str, dict], species: str) -> dict | None:
    sid = to_id(species)
    for k, v in truth.items():  # formes: "ogerponwellspringtera" starts with "ogerponwellspring"
        if sid == k or sid.startswith(k):
            return v
    return None


class Scorer:
    def __init__(self) -> None:
        self.sums: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)

    def add(self, key: str, value: float) -> None:
        self.sums[key] += value
        self.counts[key] += 1

    def mean(self, key: str) -> float:
        return self.sums[key] / self.counts[key] if self.counts[key] else float("nan")


def make_spy(base: type, truth: dict[str, dict], scorer: Scorer):
    class Spy(base):
        def act(self, d, rng):
            if d.belief is not None and not d.is_team_preview:
                self.score(d.belief)
            return super().act(d, rng)

        def score(self, belief: OpponentBelief) -> None:
            for mon in belief.mons:
                t = match(truth, mon.species)
                if t is None:
                    continue
                if not mon.revealed_item and t["item"]:
                    scorer.add("item", mon.items.get(t["item"], 0.0))
                    scorer.add("item_top1", float(max(mon.items, key=mon.items.get, default="") == t["item"]))
                for m in t["moves"]:
                    if m not in mon.revealed_moves:
                        scorer.add("moves", mon.moves.get(m, 0.0))
                spe = t.get("spe")
                if spe is not None:
                    scorer.add("speed_in_p10_p90", float(mon.speed["p10"] <= spe <= mon.speed["p90"]))
                    scorer.add("speed_abs_err", abs(mon.speed["p50"] - spe))
                if mon.observations:
                    scorer.add("with_evidence", 1)
    return Spy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    teams = load_dir(TEAMS_DIR / "gen9ou")
    rng = random.Random(args.seed)
    scorer = Scorer()
    with WorkerPool(args.workers) as pool:
        packed = {t.name: r["packed"] for t, r in zip(teams.teams, pool.validate("gen9ou", [t.text for t in teams.teams]))}
        pool.send(0, {"op": "stats", "teams": list(packed.values())})
        speeds = dict(zip(packed, pool.recv_any()[1]["results"]))  # team -> {species: stats}
        specs, agents = [], {}
        names = sorted(packed)
        for i in range(args.games):
            ta, tb = rng.choice(names), rng.choice(names)
            for side, (mine, theirs) in (("p1", (ta, tb)), ("p2", (tb, ta))):
                truth = unpack_team(packed[theirs])
                for species, stats in speeds[theirs].items():
                    truth[to_id(species)]["spe"] = stats["spe"]
                agents[f"{side}:{i}"] = make_spy(AGENTS["heuristic_belief"], truth, scorer)()
            specs.append(BattleSpec(i, packed[ta], packed[tb], rng.getrandbits(64), f"p1:{i}", f"p2:{i}"))
        st = RunStats()
        play_battles(specs, agents, pool, stats=st)

    soft = os.environ.get("POKEBOT_BELIEF_SOFT", "1") != "0"
    print(f"{args.games} battles, soft evidence {'on' if soft else 'off'}, "
          f"{st.decisions_per_s:.0f} decisions/s")
    print(f"  P(true item | unrevealed)      {scorer.mean('item'):.3f}   top-1 accuracy {scorer.mean('item_top1'):.3f}")
    print(f"  P(true move | unrevealed)      {scorer.mean('moves'):.3f}")
    print(f"  true Speed in belief's 10-90%  {scorer.mean('speed_in_p10_p90'):.3f}"
          f"   median abs error {scorer.mean('speed_abs_err'):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
