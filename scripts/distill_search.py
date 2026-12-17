"""CLI for Search Layer v2 distillation: collect pivotal positions, label with Search, and fine-tune.

    python scripts/distill_search.py run --ckpt runs/rl3/snapshots/ema00300.pt --teams data/teams/gen9ou_train \
        --out-dir runs/distill_v1 --out-ckpt runs/distill_v1/best.pt --games 200 --device cuda
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from pokebot.search import SearchConfig
from pokebot.search.distill import (
    CollectConfig,
    DistillTrainConfig,
    LabelConfig,
    collect_positions,
    distill_train,
    label_positions,
    label_positions_chunked,
    load_positions,
    save_labeled_shard,
    save_positions,
)


def _parse_opp_mix(raw: str) -> tuple[tuple[str, float], ...]:
    if not raw.strip():
        return ()
    out: list[tuple[str, float]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            spec, w_s = item.rsplit("=", 1)
            out.append((spec.strip(), float(w_s)))
        else:
            out.append((item, 1.0))
    return tuple(out)


def _add_collect_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--opp-ckpt", default=None)
    ap.add_argument("--teams", type=Path, required=True)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--max-prior-prob", type=float, default=0.88)
    ap.add_argument("--max-per-battle", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--per-worker", type=int, default=16)
    ap.add_argument("--variants", action="store_true")
    ap.add_argument("--opp-mix", default="", help="comma-separated spec=weight pairs (e.g. self=0.5,runs/rl3/...=0.25,heuristic_belief=0.25)")
    ap.add_argument("--format", default="gen9ou")


def _add_label_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--search-depth", type=int, default=2)
    ap.add_argument("--search-worlds", type=int, default=4)
    ap.add_argument("--search-our-actions", type=int, default=6)
    ap.add_argument("--search-opp-actions", type=int, default=6)
    ap.add_argument("--search-d2-nodes", type=int, default=8)
    ap.add_argument("--search-d2-trigger", type=float, default=0.85)
    ap.add_argument("--search-lam-me", type=float, default=0.05)
    ap.add_argument("--search-lam-opp", type=float, default=0.08)
    ap.add_argument("--no-patch-belief", action="store_true")
    ap.add_argument("--label-batch", type=int, default=32)
    ap.add_argument("--rust-threads", type=int, default=0)
    ap.add_argument("--chunk-size", type=int, default=2000)
    ap.add_argument("--no-resume", action="store_true")


def _add_train_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--train-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--value-blend", type=float, default=0.5)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--ema-decay", type=float, default=0.985)


def _search_cfg_from_args(args) -> SearchConfig:
    return SearchConfig(
        max_worlds=args.search_worlds,
        max_our_actions=args.search_our_actions,
        max_opp_actions=args.search_opp_actions,
        lam_me=args.search_lam_me,
        lam_opp=args.search_lam_opp,
        depth=args.search_depth,
        d2_max_nodes=args.search_d2_nodes,
        d2_trigger_prob=args.search_d2_trigger,
        patch_leaf_belief=not args.no_patch_belief,
        format_id=args.format,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect", help="roll out games and save pivotal positions")
    _add_collect_args(pc)
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--device", default="cpu")
    pc.add_argument("--seed", type=int, default=11)

    pl = sub.add_parser("label", help="label saved positions with batched Search v2")
    pl.add_argument("--ckpt", required=True)
    pl.add_argument("--opp-ckpt", default=None)
    pl.add_argument("--positions", type=Path, required=True)
    pl.add_argument("--out", type=Path, required=True)
    pl.add_argument("--format", default="gen9ou")
    _add_label_args(pl)
    pl.add_argument("--device", default="cpu")
    pl.add_argument("--seed", type=int, default=17)

    pt = sub.add_parser("train", help="distill labeled Search v2 shards into a checkpoint")
    pt.add_argument("--init", required=True)
    pt.add_argument("--shards", type=Path, nargs="+", required=True)
    pt.add_argument("--out", type=Path, required=True)
    _add_train_args(pt)
    pt.add_argument("--device", default="cpu")
    pt.add_argument("--seed", type=int, default=0)

    pr = sub.add_parser("run", help="collect -> label -> train end-to-end")
    _add_collect_args(pr)
    _add_label_args(pr)
    _add_train_args(pr)
    pr.add_argument("--out-dir", type=Path, required=True)
    pr.add_argument("--out-ckpt", type=Path, required=True)
    pr.add_argument("--device", default="cpu")
    pr.add_argument("--seed", type=int, default=11)

    args = ap.parse_args()
    t0 = time.perf_counter()

    if args.cmd == "collect":
        ccfg = CollectConfig(
            games=args.games, temperature=args.temperature, max_prior_prob=args.max_prior_prob,
            max_per_battle=args.max_per_battle, workers=args.workers, per_worker=args.per_worker,
            seed=args.seed, format_id=args.format, variants=args.variants,
            opp_mix=_parse_opp_mix(args.opp_mix),
        )
        pos = collect_positions(args.ckpt, args.teams, ccfg, device=args.device, opp_ckpt=args.opp_ckpt)
        save_positions(args.out, pos)
        print(f"collected {len(pos)} positions in {time.perf_counter() - t0:.1f}s -> {args.out}")
        return 0

    if args.cmd == "label":
        pos = load_positions(args.positions)
        scfg = _search_cfg_from_args(args)
        lcfg = LabelConfig(batch_size=args.label_batch, rust_threads=args.rust_threads, seed=args.seed)
        if args.out.suffix == ".pt":
            lstats: dict = {}
            labeled = label_positions(pos, args.ckpt, scfg, lcfg, opp_ckpt=args.opp_ckpt, device=args.device, stats=lstats)
            save_labeled_shard(args.out, labeled)
            dt = time.perf_counter() - t0
            print(
                f"labeled {len(labeled)}/{len(pos)} positions (dropped {lstats.get('dropped', 0)}: "
                f"{lstats.get('drop_reasons', {})}) in {dt:.1f}s ({len(pos)/max(dt, 1e-6):.1f} pos/s) -> {args.out}"
            )
        else:
            shards, lstats = label_positions_chunked(
                pos,
                args.ckpt,
                args.out,
                scfg,
                lcfg,
                chunk_size=args.chunk_size,
                opp_ckpt=args.opp_ckpt,
                device=args.device,
                resume=not args.no_resume,
            )
            dt = time.perf_counter() - t0
            print(
                f"labeled {lstats.get('labeled', 0)}/{len(pos)} new positions across {len(shards)} shards "
                f"(resumed {lstats.get('resumed', 0)}, dropped {lstats.get('dropped', 0)}: "
                f"{lstats.get('drop_reasons', {})}) in {dt:.1f}s -> {args.out}"
            )
        return 0

    if args.cmd == "train":
        tcfg = DistillTrainConfig(
            epochs=args.epochs, batch_size=args.train_batch, lr=args.lr,
            value_blend=args.value_blend, value_weight=args.value_weight,
            ema_decay=args.ema_decay, seed=args.seed,
        )
        st = distill_train(args.init, args.shards, args.out, tcfg, device=args.device)
        print(f"distilled checkpoint saved -> {args.out} ({st})")
        return 0

    if args.cmd == "run":
        ccfg = CollectConfig(
            games=args.games, temperature=args.temperature, max_prior_prob=args.max_prior_prob,
            max_per_battle=args.max_per_battle, workers=args.workers, per_worker=args.per_worker,
            seed=args.seed, format_id=args.format, variants=args.variants,
            opp_mix=_parse_opp_mix(args.opp_mix),
        )
        pos_path = args.out_dir / "positions.pt"
        if not args.no_resume and pos_path.exists():
            pos = load_positions(pos_path)
            print(f"resumed {len(pos)} positions from {pos_path}", flush=True)
        else:
            pos = collect_positions(args.ckpt, args.teams, ccfg, device=args.device, opp_ckpt=args.opp_ckpt)
            save_positions(pos_path, pos)
            print(f"collected {len(pos)} positions in {time.perf_counter() - t0:.1f}s", flush=True)

        t1 = time.perf_counter()
        scfg = _search_cfg_from_args(args)
        lcfg = LabelConfig(batch_size=args.label_batch, rust_threads=args.rust_threads, seed=args.seed + 1)
        shard_dir = args.out_dir / "shards"
        shards, lstats = label_positions_chunked(
            pos,
            args.ckpt,
            shard_dir,
            scfg,
            lcfg,
            chunk_size=args.chunk_size,
            opp_ckpt=args.opp_ckpt,
            device=args.device,
            resume=not args.no_resume,
        )
        dt1 = time.perf_counter() - t1
        print(
            f"labeled {lstats.get('labeled', 0)}/{len(pos)} new positions across {len(shards)} shards "
            f"(resumed {lstats.get('resumed', 0)}, dropped {lstats.get('dropped', 0)}: "
            f"{lstats.get('drop_reasons', {})}) in {dt1:.1f}s",
            flush=True,
        )

        tcfg = DistillTrainConfig(
            epochs=args.epochs, batch_size=args.train_batch, lr=args.lr,
            value_blend=args.value_blend, value_weight=args.value_weight,
            ema_decay=args.ema_decay, seed=args.seed,
        )
        st = distill_train(args.ckpt, shards, args.out_ckpt, tcfg, device=args.device)
        print(f"distilled -> {args.out_ckpt}: {st}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
