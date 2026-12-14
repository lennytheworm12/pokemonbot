"""PPO self-play / league training from a BC checkpoint (see src/pokebot/rl/train.py).

    python scripts/train_rl.py --init runs/bc2/best.pt --anchor bc2=runs/bc2/best.pt --out runs/rl1 --device cuda

Rerunning the same command resumes from runs/rl1/state.pt (its saved settings win over the
flags, except --device, --iters, --hours, --micro-batch, --actors, --workers, --per-worker, --engine, --eval-every,
--[no-]eval-ema, --snapshot-cache, --recycle-every and the --import/--target/--export-dir paths). Create runs/rl1/STOP to stop cleanly after the iteration.
Exploiters (AlphaStar-style main exploiters): a second run trains only against the main run's
newest snapshots and freezes a copy into --export-dir whenever it beats them often enough; the
main run picks those up from --import-dir (scripts/sync_league.py moves them between machines):

    python scripts/train_rl.py --init runs/bc2/best.pt --out runs/rl3x --target-dir runs/rl3/snapshots \
        --export-dir runs/rl3/exploiters --self-share 0 --past-share 0 --anchor-share 0 --baseline-share 0 \
        --target-share 1 --gate "" --eval-vs target
    python scripts/train_rl.py ... --out runs/rl3 --import-dir runs/rl3/exploiters --exploiter-share 0.15

Smoke test (tiny, a few minutes on CPU):

    python scripts/train_rl.py --init runs/bc2/best.pt --anchor bc2=runs/bc2/best.pt --out runs/rl_smoke \
        --iters 4 --games 16 --snapshot-every 2 --eval-every 2 --eval-games 8 --workers 2
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from pokebot.rl.league import LeagueConfig
from pokebot.rl.ppo import PPOConfig
from pokebot.rl.train import RLConfig, Trainer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="BC checkpoint to start from (also the KL reference)")
    ap.add_argument("--ref", help="KL reference checkpoint (default: --init). Lets a run start from an RL "
                    "checkpoint while staying near the BC policy")
    ap.add_argument("--anchor", action="append", default=[], help="name=path of a frozen opponent, repeatable")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=None, help="default 1000; can be changed when resuming")
    ap.add_argument("--hours", type=float)
    ap.add_argument("--games", type=int, default=256, help="games per iteration")
    ap.add_argument("--workers", type=int, default=None, help="sim processes (default 6; can be changed when resuming)")
    ap.add_argument("--per-worker", type=int, default=None, help="battles per sim process (default 24; can be changed when resuming)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--variants", action="store_true", help="opponents play usage-based variants (needs data/usage)")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--actors", type=int, default=None,
                    help="rollout processes, each with --workers sim workers (default 1; same games; can be "
                         "changed when resuming)")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="split each minibatch into pieces of this many decisions (gradient accumulation; "
                         "same result, less GPU memory; default off). Can be changed when resuming; omitted, a resumed "
                         "run keeps its saved value.")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--beta-start", type=float, default=0.10)
    ap.add_argument("--beta-end", type=float, default=0.01)
    ap.add_argument("--beta-iters", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.5, help="sampling temperature of the learner while training")
    ap.add_argument("--shaping", type=float, default=0.0)
    ap.add_argument("--value-warmup", type=int, default=3,
                    help="iterations that train only the value head first (0 when starting from an RL checkpoint)")
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=None,
                    help="gate eval every N iterations (default 10; can be changed when resuming)")
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--eval-vs", default="bc2,heuristic_belief")
    ap.add_argument("--gate", default="bc2")
    ap.add_argument("--gate-min", type=float, default=0.45)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="also keep an exponential moving average of the weights (e.g. 0.99), saved as ema.pt "
                         "and snapshots/emaNNNNN.pt")
    ap.add_argument("--snapshot-cache", type=int, default=None,
                    help="opponent networks each process keeps loaded between iterations (default 12; each "
                         "is ~22 MB of GPU memory plus working space; can be changed when resuming)")
    ap.add_argument("--recycle-every", type=int, default=None,
                    help="restart actor/sim processes every N iterations to free memory they build up "
                         "(0 = never; can be changed when resuming)")
    ap.add_argument("--eval-ema", action=argparse.BooleanOptionalAction, default=None,
                    help="also run the gate evals with the EMA weights (can be turned off when resuming)")
    ap.add_argument("--baselines", default="heuristic_belief,heuristic,maxdmg")
    ap.add_argument("--self-share", type=float, default=0.35)
    ap.add_argument("--past-share", type=float, default=0.30)
    ap.add_argument("--anchor-share", type=float, default=0.20)
    ap.add_argument("--baseline-share", type=float, default=0.15)
    ap.add_argument("--pfsp-power", type=float, default=2.0)
    ap.add_argument("--pfsp-anchors", action="store_true", help="pick among several anchors by PFSP too")
    ap.add_argument("--league-ema", type=float, default=0.05, help="weight of each game in a member's win rate")
    ap.add_argument("--max-past", type=int, default=30)
    ap.add_argument("--exploiter-share", type=float, default=0.0,
                    help="share of games against frozen exploiters from --import-dir (picked by PFSP)")
    ap.add_argument("--target-share", type=float, default=0.0,
                    help="exploiter runs: share of games against the target's newest snapshots (PFSP)")
    ap.add_argument("--max-target", type=int, default=3, help="target snapshots kept in play")
    ap.add_argument("--max-exploiters", type=int, default=20, help="exploiters kept in play (newest)")
    ap.add_argument("--import-dir", default=None,
                    help="main run: directory where frozen exploiters (*.pt) appear; they join the league. "
                         "Can be changed when resuming")
    ap.add_argument("--target-dir", default=None,
                    help="exploiter run: the main run's snapshots directory; its newest itNNNNN.pt joins as a "
                         "target each iteration. Can be changed when resuming")
    ap.add_argument("--export-dir", default=None,
                    help="exploiter run: where frozen exploiters are written (the main's --import-dir). "
                         "Can be changed when resuming")
    ap.add_argument("--export-at", type=float, default=0.7,
                    help="export once the training score vs the newest target reaches this")
    ap.add_argument("--export-min-games", type=int, default=300)
    ap.add_argument("--export-timeout", type=int, default=0,
                    help="also export after this many iterations without reaching --export-at (0 = never)")
    ap.add_argument("--no-reset-on-export", action="store_true",
                    help="keep training the same exploiter after an export (default: restart from --init)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engine", choices=["js", "native"], default=None,
                    help="battle simulator for the sim workers: js (@pkmn/sim) or native (Rust engine, build with "
                         "node engine/node/build.mjs). Same battles and features either way; can change on resume")
    args = ap.parse_args()
    if args.engine:  # read by every sim worker (sim/src/native.mjs); actor processes inherit it
        os.environ["POKESIM_ENGINE"] = args.engine

    anchors = dict(a.split("=", 1) for a in args.anchor)
    cfg = RLConfig(iters=args.iters or 1000, games_per_iter=args.games, workers=args.workers or 6, per_worker=args.per_worker or 24,
                   device=args.device, variants=args.variants, beta_start=args.beta_start, beta_end=args.beta_end,
                   beta_iters=args.beta_iters, shaping_start=args.shaping, snapshot_every=args.snapshot_every,
                   eval_every=args.eval_every or 10, eval_games=args.eval_games, eval_vs=args.eval_vs, gate=args.gate,
                   baselines=args.baselines, seed=args.seed, gate_min=args.gate_min, anchors=",".join(anchors),
                   ema_decay=args.ema_decay, eval_ema=bool(args.eval_ema), value_warmup_iters=args.value_warmup,
                   import_dir=args.import_dir or "", target_dir=args.target_dir or "",
                   export_dir=args.export_dir or "", export_at=args.export_at,
                   export_min_games=args.export_min_games, export_timeout=args.export_timeout,
                   reset_on_export=not args.no_reset_on_export,
                   ppo=PPOConfig(lr=args.lr, temperature=args.temperature, micro_steps=args.micro_batch or 0,
                                 epochs=args.epochs, minibatch_steps=args.minibatch, grad_clip=args.grad_clip,
                                 ent_coef=args.ent_coef),
                   league=LeagueConfig(self_share=args.self_share, past_share=args.past_share,
                                       anchor_share=args.anchor_share, baseline_share=args.baseline_share,
                                       pfsp_power=args.pfsp_power, pfsp_anchors=args.pfsp_anchors,
                                       ema=args.league_ema, max_past=args.max_past,
                                       exploiter_share=args.exploiter_share, target_share=args.target_share,
                                       max_target=args.max_target, max_exploiters=args.max_exploiters))
    args.out.mkdir(parents=True, exist_ok=True)
    log_f = open(args.out / "run.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    tr = Trainer(args.out, cfg, args.init, anchors, log=log, ref_ckpt=args.ref)
    # Settings a resumed run takes from the command line: length, and micro-batching (which
    # changes memory use, not results).
    if args.iters is not None:
        tr.cfg.iters = args.iters
    if args.micro_batch is not None:
        tr.cfg.ppo.micro_steps = args.micro_batch
    if args.actors:
        tr.cfg.actors = args.actors
    if args.workers:
        tr.cfg.workers = args.workers  # throughput only, not results
    if args.per_worker:
        tr.cfg.per_worker = args.per_worker
    if args.eval_every:  # evals cost wall time, not results
        tr.cfg.eval_every = args.eval_every
    if args.eval_ema is not None:
        tr.cfg.eval_ema = args.eval_ema
    if args.snapshot_cache is not None:
        tr.cfg.snapshot_cache = args.snapshot_cache
    if args.recycle_every is not None:
        tr.cfg.recycle_every = args.recycle_every
    for k in ("import_dir", "target_dir", "export_dir"):  # paths differ per machine
        if getattr(args, k) is not None:
            setattr(tr.cfg, k, getattr(args, k))
    tr.run(hours=args.hours)
    log(f"done at iteration {tr.iter}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
