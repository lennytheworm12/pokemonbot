"""Play a few battles and save them as Showdown replay pages you can open in a browser.

    python scripts/save_replays.py --p1 heuristic --p2 maxdmg --games 3
"""
from __future__ import annotations

import argparse
import html
import random
from pathlib import Path

from pokebot.agents import AGENTS
from pokebot.sim import BattleSpec, WorkerPool, play_battles
from pokebot.teams import TEAMS_DIR, load_dir

# Showdown's own replay viewer, fed the battle log.
PAGE = """<!DOCTYPE html>
<meta charset="utf-8" />
<title>{title}</title>
<div class="wrapper replay-wrapper" style="max-width:1180px;margin:0 auto">
<div class="battle"></div><div class="battle-log"></div><div class="replay-controls"></div><div class="replay-controls-2"></div>
<h1 style="font-weight:normal;text-align:center"><strong>{title}</strong></h1>
<script type="text/plain" class="battle-log-data">{log}</script>
</div>
<script src="https://play.pokemonshowdown.com/js/replay-embed.js"></script>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", default="heuristic")
    ap.add_argument("--p2", default="maxdmg")
    ap.add_argument("--p1-team", default="ours_balance")
    ap.add_argument("--p2-team", default=None, help="default: a random team from the pool")
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--format", default="gen9ou")
    ap.add_argument("--out", type=Path, default=Path("results/replays"))
    args = ap.parse_args()

    teams = load_dir(TEAMS_DIR / args.format)
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with WorkerPool(1) as pool:
        packed = {t.name: r["packed"] for t, r in zip(teams.teams, pool.validate(args.format, [t.text for t in teams.teams]))}
        specs = []
        for i in range(args.games):
            opp = args.p2_team or rng.choice(teams.names())
            specs.append(BattleSpec(i, packed[args.p1_team], packed[opp], rng.getrandbits(128),
                                    "p1", "p2", args.format, (args.p1_team, opp)))
        results = play_battles(specs, {"p1": AGENTS[args.p1](), "p2": AGENTS[args.p2]()}, pool, keep_logs=True)
    for r in results:
        title = f"{args.p1} ({r.spec.tag[0]}) vs {args.p2} ({r.spec.tag[1]}): {r.winner} wins in {r.turns} turns"
        path = args.out / f"{args.p1}-vs-{args.p2}-{r.spec.id}.html"
        path.write_text(PAGE.format(title=html.escape(title), log=r.log.replace("</", r"<\/")), encoding="utf-8")
        print(path, "|", title)


if __name__ == "__main__":
    main()
