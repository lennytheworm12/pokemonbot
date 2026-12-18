"""Internal Elo-scale ladder for our bots and checkpoints (see src/pokebot/rating.py for how it works).

Play every pairing of the listed players up to --games games each (pairings that already have
enough games in the store are skipped), then refit and print the ladder:

    python scripts/rate.py play --players random,maxdmg,heuristic,heuristic_belief,bc1=runs/bc1/best.pt,bc2=runs/bc2/best.pt --games 200

Add a new checkpoint later: list it with the others and only its games get played. Results are saved
every --chunk games, so if a run is interrupted (PC asleep, crash), rerun the same command to resume.

    python scripts/rate.py play --players random,maxdmg,heuristic,heuristic_belief,bc1,bc2,bc3=runs/bc3/best.pt

Show the ladder, or import results from scripts/round_robin.py / scripts/eval_policy.py:

    python scripts/rate.py table [--matrix]
    python scripts/rate.py import results/round_robin.json
    python scripts/rate.py import runs/bc2/eval.json --as bc2

Players are baseline names (random, maxdmg, heuristic, heuristic_belief), name=path/to/ckpt.pt
(a checkpoint already in the store can be given by name alone), or foulplay (the open-source
search bot, run through src/pokebot/agents/foulplay.py; needs --foulplay-dir):

    python scripts/rate.py play --players random,maxdmg,heuristic,heuristic_belief,bc1,bc2,foulplay \
        --foulplay-dir ../foul-play --foulplay-python ../foul-play/.venv/Scripts/python.exe Games use the same paired setup
as round_robin.py (each team pairing and seed played from both sides).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pokebot.agents import AGENTS  # noqa: E402
from pokebot.rating import (DEFAULT_ANCHOR, DEFAULT_ANCHOR_RATING, PRIORS, RatingStore, Result,  # noqa: E402
                            file_sha256, fit_ratings, format_table)

DEFAULT_STORE = Path("results/ratings")


def parse_players(text: str, store: RatingStore, fp_search_ms: int = 100) -> dict[str, dict]:
    known = store.players()
    out = {}
    for tok in filter(None, (t.strip() for t in text.split(","))):
        if tok == "foulplay":
            out[tok] = {"agent": "foulplay", "search_time_ms": fp_search_ms}
        elif tok == "metamon" or tok.startswith("metamon:"):  # metamon (= Kakuna) or metamon:<Model>
            out[tok] = {"agent": "metamon", "model": tok.partition(":")[2] or "Kakuna", "temperature": 1.0}
        elif "=" in tok:
            name, path = tok.split("=", 1)
            if path.startswith("search:"):
                ckpt_path = path[len("search:"):]
                if not Path(ckpt_path).exists():
                    raise SystemExit(f"{name}: no checkpoint at {ckpt_path}")
                out[name] = {"agent": "search", "ckpt": ckpt_path, "sha256": file_sha256(ckpt_path)}
            elif path.startswith("mcts:"):
                ckpt_path = path[len("mcts:"):]
                if not Path(ckpt_path).exists():
                    raise SystemExit(f"{name}: no checkpoint at {ckpt_path}")
                out[name] = {"agent": "mcts", "ckpt": ckpt_path, "sha256": file_sha256(ckpt_path)}
            else:
                if not Path(path).exists():
                    raise SystemExit(f"{name}: no checkpoint at {path}")
                out[name] = {"ckpt": path, "sha256": file_sha256(path)}
        elif tok in known:
            spec = dict(known[tok])
            if "ckpt" in spec:
                if not Path(spec["ckpt"]).exists() or file_sha256(spec["ckpt"]) != spec["sha256"]:
                    raise SystemExit(f"{tok}: {spec['ckpt']} is missing or no longer the file that was rated")
            out[tok] = spec
        elif tok in AGENTS:
            out[tok] = {"agent": tok}
        else:
            raise SystemExit(f"unknown player {tok!r}: use a baseline ({', '.join(AGENTS)}) or name=path.pt")
    return out


def make_agent(spec: dict, args, teams: list[str]):
    if spec.get("agent") == "foulplay":
        from pokebot.agents.foulplay import FoulPlayAgent

        if not args.foulplay_dir:
            raise SystemExit("foulplay needs --foulplay-dir (a checkout of github.com/pmariglia/foul-play)")
        return FoulPlayAgent(args.foulplay_dir, teams, python=args.foulplay_python, n_clients=args.foulplay_clients,
                             search_time_ms=spec["search_time_ms"], fmt=args.format,
                             wsl=args.foulplay_wsl, connect_host=args.foulplay_connect_host)
    if spec.get("agent") == "metamon":
        if not args.metamon_python:
            raise SystemExit("metamon needs --metamon-python (the Python of a Metamon install)")
        if not args.metamon_bridge:
            from pokebot.agents.metamon_direct import MetamonDirectAgent

            return MetamonDirectAgent(args.metamon_python, model=spec["model"], temperature=spec["temperature"],
                                      slots=args.workers * args.per_worker, device=args.metamon_device,
                                      fmt=args.format, wsl=args.metamon_wsl)
        from pokebot.agents.metamon_bridge import MetamonAgent

        return MetamonAgent(args.metamon_python, model=spec["model"], temperature=spec["temperature"],
                            n_clients=args.metamon_clients, device=args.metamon_device, fmt=args.format,
                            wsl=args.metamon_wsl, connect_host=args.metamon_connect_host)
    if spec.get("agent") == "search":
        from pokebot.agents.search import SearchAgent
        from pokebot.search import SearchConfig

        cfg = SearchConfig(
            max_worlds=args.search_worlds,
            max_our_actions=args.search_our_actions,
            max_opp_actions=args.search_opp_actions,
            prior_weight=args.search_prior_weight,
            lam_me=args.search_lam_me,
            lam_opp=args.search_lam_opp,
            mix_actions=args.search_mix,
            skip_prob_threshold=args.search_skip_prob,
            depth=args.search_depth,
            d2_max_nodes=args.search_d2_nodes,
            d2_trigger_prob=args.search_d2_trigger,
            format_id=args.format,
        )
        return SearchAgent.from_checkpoint(spec["ckpt"], opp_ckpt=args.search_opp_ckpt,
                                         device=args.device, config=cfg)
    if spec.get("agent") == "mcts":
        from pokebot.agents.search import MctsSearchAgent
        from pokebot.search import MctsConfig

        w2, w3 = (int(x) for x in args.mcts_chance_widen.split(",", 1))
        cfg = MctsConfig(
            max_sims=args.mcts_sims,
            wave_size=args.mcts_wave,
            max_depth=args.mcts_depth,
            max_ms=args.mcts_max_ms,
            max_worlds=args.search_worlds,
            max_our_actions=args.search_our_actions,
            max_opp_actions=args.search_opp_actions,
            internal_our_actions=args.mcts_internal_actions,
            internal_opp_actions=args.mcts_internal_actions,
            deep_our_actions=args.mcts_deep_actions,
            deep_opp_actions=args.mcts_deep_actions,
            frontier_block=not args.mcts_puct_mode,
            root_chance_samples=args.mcts_root_chance,
            c_puct=args.mcts_c_puct,
            chance_widen_2=w2,
            chance_widen_3=w3,
            prior_weight=args.search_prior_weight,
            lam_me=args.search_lam_me,
            lam_opp=args.search_lam_opp,
            mix_actions=args.search_mix,
            skip_prob_threshold=args.search_skip_prob,
            rust_threads=args.mcts_threads,
            format_id=args.format,
        )
        return MctsSearchAgent.from_checkpoint(spec["ckpt"], opp_ckpt=args.search_opp_ckpt,
                                               device=args.device, config=cfg)
    if "agent" in spec:
        return AGENTS[spec["agent"]]()
    from pokebot.agents.learned import PolicyAgent

    return PolicyAgent.from_checkpoint(spec["ckpt"], device=args.device)


def cmd_play(args) -> int:
    from round_robin import a_score, paired_specs, wilson
    from pokebot.sim import RunStats, WorkerPool, play_battles
    from pokebot.teams import TEAMS_DIR, load_dir

    store = RatingStore(args.store)
    players = parse_players(args.players, store, args.foulplay_search_ms)
    for name, spec in players.items():
        store.register(name, spec)

    todo = []
    for a, b in itertools.combinations(sorted(players), 2):
        have = store.games_between(a, b)
        need = (args.games - have) // 2 * 2
        if need > 0:
            todo.append((a, b, have, need))
    print(f"{len(todo)} pairings to play, {sum(t[3] for t in todo)} games", flush=True)

    if todo:
        teams = load_dir(args.teams or (TEAMS_DIR / args.format))
        agents: dict[str, object] = {}
        fp_pool = None  # Foul Play battles run on their own single worker (see agents/foulplay.py)
        try:
            with WorkerPool(args.workers) as pool:
                packed = {t.name: r["packed"] for t, r in zip(teams.teams, pool.validate(args.format, [t.text for t in teams.teams]))}
                bad = [n for n, p in packed.items() if p is None]
                if bad:
                    print(f"teams not legal in {args.format}: {bad}", file=sys.stderr)
                    return 1
                next_id = 0
                for a, b, have, need in todo:
                    for name in (a, b):
                        if name not in agents:
                            agents[name] = make_agent(players[name], args, [t.text for t in teams.teams])
                    run_pool, per_worker = pool, args.per_worker
                    bridged = {players[a].get("agent"), players[b].get("agent")} & (
                        {"foulplay", "metamon"} if args.metamon_bridge else {"foulplay"})
                    if bridged:  # external bots (agents/showdown_bridge.py): one live battle per client process
                        fp_pool = fp_pool or WorkerPool(1)
                        run_pool = fp_pool
                        per_worker = min(args.foulplay_clients if k == "foulplay" else args.metamon_clients for k in bridged)
                    # Played and saved in chunks, so an interrupted run loses at most one chunk; rerunning the
                    # same command picks up where it stopped. Each chunk is seeded by the pairing and how many
                    # games it already has, so topping up always plays new games.
                    st = RunStats()
                    score, ties, n = 0.0, 0, 0
                    meta = {"format": args.format, "source": "rate.py"}
                    if args.teams is not None:
                        meta["teams"] = str(args.teams)
                    while n < need:
                        k = max(2, min(args.chunk, need - n))  # paired: 2 games at a time at least
                        rng = random.Random(f"{args.seed}|{a}|{b}|{have + n}")
                        specs = paired_specs(packed, a, b, k // 2, rng, args.format, next_id)
                        next_id += len(specs)
                        results = play_battles(specs, {f"A:{a}": agents[a], f"B:{b}": agents[b]}, run_pool, per_worker, stats=st)
                        c_score, c_ties = a_score(results)
                        store.add([Result(a, b, len(results), c_score, c_ties, meta)])
                        score, ties, n = score + c_score, ties + c_ties, n + len(results)
                        if n < need:
                            print(f"  {a} vs {b}: {n}/{need} games saved", flush=True)
                    lo, hi = wilson(score, n)
                    print(f"{a:>16} vs {b:<16} {score / n:6.1%}  [{max(lo, 0):.0%}-{hi:.0%}]  n={n}  "
                          f"{st.battles_per_s:.2f} battles/s, {st.wall_s / 60:.1f} min", flush=True)
                    for pname in (a, b):
                        ag = agents.get(pname)
                        if hasattr(ag, "stats") and ag.stats.decisions:
                            extra = ""
                            if hasattr(ag.stats, "total_sims"):
                                extra = (
                                    f", {ag.stats.total_sims} sims, avg_depth={ag.stats.avg_depth:.2f}, "
                                    f"widens={ag.stats.chance_widens}"
                                )
                            print(f"  search stats ({pname}): {ag.stats.ms_per_decision:.1f} ms/decision "
                                  f"({ag.stats.searched_decisions}/{ag.stats.decisions} searched, "
                                  f"{ag.stats.total_leaves} leaves{extra})", flush=True)
        finally:
            if fp_pool:
                fp_pool.close()
            for agent in agents.values():
                if hasattr(agent, "close"):
                    agent.close()
    print()
    return show_table(store, args.anchor, list(players), False, None, args.anchor_rating)


def show_table(store: RatingStore, anchor: str, players: list[str] | None, matrix: bool,
               out: Path | None = None, anchor_rating: float = DEFAULT_ANCHOR_RATING) -> int:
    results = store.results()
    if not results:
        print("no results yet", file=sys.stderr)
        return 1
    ratings = fit_ratings(results, anchor=anchor, anchor_rating=anchor_rating, players=players)
    rated = {r.name for r in ratings}
    guesses = "".join(f", {n} starts from {m:.0f} ± {s:.0f}" for n, (m, s) in PRIORS.items() if n in rated)
    print(f"{anchor} pinned at {anchor_rating:.0f}{guesses}\n")
    print(format_table(ratings, anchor))
    if matrix:
        names = [r.name for r in ratings]
        pts = {(a, b): [0.0, 0] for a in names for b in names}
        for r in results:
            if (r.a, r.b) in pts and r.a != r.b:
                pts[r.a, r.b][0] += r.a_score
                pts[r.a, r.b][1] += r.n
                pts[r.b, r.a][0] += r.n - r.a_score
                pts[r.b, r.a][1] += r.n
        w = max(len(n) for n in names)
        cw = max(w, 7)
        print(f"\nrow's score vs column\n{'':<{w}}  " + "  ".join(f"{n:>{cw}}" for n in names))
        for a in names:
            cells = [f"{pts[a, b][0] / pts[a, b][1]:>{cw}.1%}" if pts[a, b][1] else f"{'-':>{cw}}" for b in names]
            print(f"{a:<{w}}  " + "  ".join(cells))
    if out:
        out.write_text(json.dumps([r.__dict__ for r in ratings], indent=2))
    return 0


def cmd_table(args) -> int:
    store = RatingStore(args.store)
    players = args.players.split(",") if args.players else None
    return show_table(store, args.anchor, players, args.matrix, args.json, args.anchor_rating)


def cmd_import(args) -> int:
    store = RatingStore(args.store)
    data = json.loads(Path(args.file).read_text())
    meta = {"source": str(args.file)}
    new = []
    if "pairings" in data:  # scripts/round_robin.py
        meta["format"] = data.get("args", {}).get("format", "gen9ou")
        for p in data["pairings"]:
            if p["a"] != p["b"]:
                new.append(Result(p["a"], p["b"], p["n"], p["a_score"], p.get("ties", 0), meta))
        for name in {n for r in new for n in (r.a, r.b)}:
            if name not in AGENTS:
                raise SystemExit(f"{name} is not a baseline agent; can't import it from a round robin")
            store.register(name, {"agent": name})
    elif "results" in data and "ckpt" in data:  # scripts/eval_policy.py
        if not args.as_name:
            raise SystemExit("give the checkpoint a name with --as")
        ckpt = data["ckpt"]
        if not Path(ckpt).exists():
            raise SystemExit(f"{ckpt} not found (run from the repo root on the machine that has it)")
        store.register(args.as_name, {"ckpt": ckpt, "sha256": file_sha256(ckpt)})
        for p in data["results"]:
            store.register(p["opponent"], {"agent": p["opponent"]})
            new.append(Result(args.as_name, p["opponent"], p["n"], p["score"], p.get("ties", 0), meta))
    else:
        raise SystemExit("unrecognised file: expected round_robin.py or eval_policy.py JSON output")
    store.add(new)
    print(f"imported {len(new)} pairings, {sum(r.n for r in new)} games")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE)
    ap.add_argument("--anchor", default=DEFAULT_ANCHOR, help="player whose rating is pinned")
    ap.add_argument("--anchor-rating", type=float, default=DEFAULT_ANCHOR_RATING)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("play", help="play missing games between players, then print the ladder")
    p.add_argument("--players", required=True)
    p.add_argument("--games", type=int, default=200, help="target games per pairing (even)")
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    p.add_argument("--per-worker", type=int, default=16)
    p.add_argument("--device", default="cpu", help="for checkpoints: cpu or cuda")
    p.add_argument("--format", default="gen9ou")
    p.add_argument("--teams", type=Path, default=None,
                   help="directory of .txt Showdown teams; defaults to teams/<format>")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--chunk", type=int, default=20, help="games per saved batch (an interruption loses at most this many)")
    p.add_argument("--foulplay-dir", help="Foul Play checkout, for the player 'foulplay'")
    p.add_argument("--foulplay-python", help="Python with Foul Play's requirements (default: this one)")
    p.add_argument("--foulplay-clients", type=int, default=6, help="Foul Play processes = its parallel battles")
    p.add_argument("--foulplay-search-ms", type=int, default=100, help="Foul Play search time per decision")
    p.add_argument("--foulplay-wsl", action="store_true",
                   help="run Foul Play inside WSL (much faster on Windows); dir/python are then WSL paths")
    p.add_argument("--foulplay-connect-host", help="with --foulplay-wsl: address WSL uses to reach Windows "
                   "(default: WSL's default gateway; use 127.0.0.1 with mirrored networking)")
    p.add_argument("--metamon-python", help="Python of a Metamon install, for players 'metamon' / 'metamon:<Model>'")
    p.add_argument("--metamon-bridge", action="store_true",
                   help="play Metamon through Showdown-protocol client processes (scripts/metamon_client.py) instead "
                   "of the batched in-process server (scripts/metamon_server.py); much slower, same play")
    p.add_argument("--metamon-clients", type=int, default=3, help="with --metamon-bridge: Metamon processes = its "
                   "parallel battles (each loads its own model)")
    p.add_argument("--metamon-device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--metamon-wsl", action="store_true",
                   help="run Metamon inside WSL (it is Linux-only); --metamon-python is then a WSL path")
    p.add_argument("--metamon-connect-host", help="with --metamon-wsl --metamon-bridge: address WSL uses to reach Windows")
    p.add_argument("--search-opp-ckpt", default=None, help="opponent-prior checkpoint for search: players (e.g. runs/bc2/best.pt)")
    p.add_argument("--search-worlds", type=int, default=4, help="max belief determinizations for search: players")
    p.add_argument("--search-depth", type=int, default=1, help="search horizon in plies (1 or 2)")
    p.add_argument("--search-our-actions", type=int, default=6, help="max root actions pruned for search")
    p.add_argument("--search-opp-actions", type=int, default=6, help="max opponent actions pruned per world")
    p.add_argument("--search-d2-nodes", type=int, default=8, help="max depth-1 nodes expanded to depth 2")
    p.add_argument("--search-d2-trigger", type=float, default=0.85, help="deepen to depth 2 only when top 1-ply policy prob < trigger")
    p.add_argument("--search-skip-prob", type=float, default=1.0, help="skip search when top prior probability >= threshold")
    p.add_argument("--search-prior-weight", type=float, default=0.25, help="opponent prior anchoring in [0, 1] when lam=0")
    p.add_argument("--search-lam-me", type=float, default=0.05, help="piKL KL regularization weight for our policy (0=RM+)")
    p.add_argument("--search-lam-opp", type=float, default=0.08, help="piKL KL regularization weight for opponent (0=RM+)")
    p.add_argument("--search-mix", action="store_true", help="sample from equilibrium distribution instead of argmax")
    p.add_argument("--mcts-sims", type=int, default=256, help="MCTS simulations per decision for mcts: players")
    p.add_argument("--mcts-wave", type=int, default=32, help="MCTS leaves per GPU wave per decision")
    p.add_argument("--mcts-depth", type=int, default=6, help="MCTS max search depth in plies")
    p.add_argument("--mcts-c-puct", type=float, default=0.65, help="MCTS PUCT exploration constant (scaled for [0,1] values)")
    p.add_argument("--mcts-max-ms", type=float, default=0.0, help="MCTS wall-clock time cap per decision/batch in ms (0=off)")
    p.add_argument("--mcts-threads", type=int, default=0, help="Rust worker threads for MctsPool (0=auto)")
    p.add_argument("--mcts-chance-widen", default="16,40", help="progressive chance-widening visit thresholds w2,w3 (PUCT mode)")
    p.add_argument("--mcts-internal-actions", type=int, default=3, help="max pruned actions per side at depth-1 MCTS nodes")
    p.add_argument("--mcts-deep-actions", type=int, default=2, help="max pruned actions per side at depth>=2 MCTS nodes")
    p.add_argument("--mcts-root-chance", type=int, default=2, help="chance samples on top high-reach root cells in frontier mode")
    p.add_argument("--mcts-puct-mode", action="store_true", help="use single-leaf PUCT instead of equilibrium complete-subgame frontier expansion")
    p.set_defaults(fn=cmd_play)

    p = sub.add_parser("table", help="refit and print the ladder")
    p.add_argument("--players", help="only rate these (comma separated)")
    p.add_argument("--matrix", action="store_true", help="also print the head-to-head score matrix")
    p.add_argument("--json", type=Path, help="write the ratings here")
    p.set_defaults(fn=cmd_table)

    p = sub.add_parser("import", help="add results from round_robin.py or eval_policy.py JSON")
    p.add_argument("file", type=Path)
    p.add_argument("--as", dest="as_name", help="name for the checkpoint in an eval_policy.py file")
    p.set_defaults(fn=cmd_import)

    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # the ± sign, also when redirected to a file on Windows
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
