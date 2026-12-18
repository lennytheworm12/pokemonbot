"""CLI for Search Layer v2 distillation: collect pivotal positions, label with Search, and fine-tune.

    python scripts/distill_search.py run --ckpt runs/rl3/snapshots/ema00300.pt --teams data/teams/gen9ou_train \
        --out-dir runs/distill_v1 --out-ckpt runs/distill_v1/best.pt --games 200 --device cuda
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import math
import sys
import time
from pathlib import Path

from pokebot.imitation.train import load_policy
from pokebot.search import MctsConfig, MctsSearchEngine, SearchConfig
from pokebot.search.distill import (
    CollectConfig,
    DistillTrainConfig,
    LabelConfig,
    _load_label_ctx,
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


def _expand_shard_paths(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out.extend(sorted(p.rglob("*.pt")))
        elif p.exists():
            out.append(p)
        else:
            raise FileNotFoundError(f"shard path not found: {p}")
    return out


def _add_collect_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--opp-ckpt", default=None)
    ap.add_argument("--teams", type=Path, required=True)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--max-prior-prob", type=float, default=0.88)
    ap.add_argument("--confident-keep-prob", type=float, default=0.0, help="fraction of pmax >= max-prior-prob turns still kept for blunder/calibration coverage")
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
    ap.add_argument("--mcts", action="store_true", help="label positions with Rust wavefront SM-MCTS instead of Depth-2 grid search")
    ap.add_argument("--mcts-sims", type=int, default=256)
    ap.add_argument("--mcts-wave", type=int, default=32)
    ap.add_argument("--mcts-depth", type=int, default=6)
    ap.add_argument("--mcts-internal-actions", type=int, default=3)
    ap.add_argument("--mcts-deep-actions", type=int, default=2)
    ap.add_argument("--mcts-root-chance", type=int, default=2)
    ap.add_argument("--mcts-puct-mode", action="store_true")


def _add_train_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--train-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--value-blend", type=float, default=0.5)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--ema-decay", type=float, default=0.985)
    ap.add_argument("--target-temp", type=float, default=1.0, help="temperature applied to pi_search targets during CE training (<1 sharpens)")
    ap.add_argument("--extra-shards", type=Path, nargs="*", default=[], help="extra labeled .pt files or shard dirs mixed in as a replay buffer")


def _mcts_cfg_from_args(args) -> MctsConfig:
    return MctsConfig(
        max_sims=args.mcts_sims,
        wave_size=args.mcts_wave,
        max_depth=args.mcts_depth,
        max_worlds=args.search_worlds,
        max_our_actions=args.search_our_actions,
        max_opp_actions=args.search_opp_actions,
        internal_our_actions=args.mcts_internal_actions,
        internal_opp_actions=args.mcts_internal_actions,
        deep_our_actions=args.mcts_deep_actions,
        deep_opp_actions=args.mcts_deep_actions,
        frontier_block=not args.mcts_puct_mode,
        root_chance_samples=args.mcts_root_chance,
        lam_me=args.search_lam_me,
        lam_opp=args.search_lam_opp,
        patch_leaf_belief=not args.no_patch_belief,
        rust_threads=args.rust_threads,
        max_batch_roots=max(1, min(8, args.label_batch)),
        format_id=args.format,
    )


def _make_mcts_engine(args) -> MctsSearchEngine:
    model, encoder, meta = load_policy(args.ckpt, args.device)
    opp_model, opp_encoder = None, None
    if args.opp_ckpt is not None:
        opp_model, opp_encoder, _ = load_policy(args.opp_ckpt, args.device)
    window = int(meta.get("train", {}).get("window", 32))
    return MctsSearchEngine(
        model=model,
        encoder=encoder,
        opp_model=opp_model,
        opp_encoder=opp_encoder,
        window=window,
        device=args.device,
        config=_mcts_cfg_from_args(args),
    )


def _label_chunk_mcts(
    positions, engine: MctsSearchEngine, out_dir: Path, chunk_size: int, seed: int, resume: bool
) -> tuple[list[Path], dict]:
    import random

    out_dir.mkdir(parents=True, exist_ok=True)
    c_size = max(1, int(chunk_size))
    n_tot = len(positions)
    n_chunks = max(1, math.ceil(n_tot / c_size)) if n_tot > 0 else 0
    shards: list[Path] = []
    agg: dict = {"total": 0, "labeled": 0, "dropped": 0, "drop_reasons": {}, "resumed": 0}
    for ci in range(n_chunks):
        sp = out_dir / f"shard_{ci:04d}.pt"
        shards.append(sp)
        if resume and sp.exists():
            agg["resumed"] += 1
            continue
        sub = positions[ci * c_size : min(n_tot, (ci + 1) * c_size)]
        st: dict = {}
        labeled = engine.label_search_positions(sub, random.Random(seed + ci), stats=st)
        tmp = out_dir / f".{sp.name}.tmp"
        save_labeled_shard(tmp, labeled)
        tmp.replace(sp)
        for k in ("total", "labeled", "dropped"):
            agg[k] += st.get(k, 0)
        for rk, rv in st.get("drop_reasons", {}).items():
            agg["drop_reasons"][rk] = agg["drop_reasons"].get(rk, 0) + rv
        gc.collect()
    return shards, agg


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
    pr.add_argument(
        "--round-games", type=int, default=1000,
        help="games collected per round; each round is written to chunk files before the next starts",
    )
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
            confident_keep_prob=args.confident_keep_prob,
        )
        pos = collect_positions(args.ckpt, args.teams, ccfg, device=args.device, opp_ckpt=args.opp_ckpt)
        save_positions(args.out, pos)
        print(f"collected {len(pos)} positions in {time.perf_counter() - t0:.1f}s -> {args.out}")
        return 0

    if args.cmd == "label":
        pos = load_positions(args.positions)
        if args.mcts:
            import random
            eng = _make_mcts_engine(args)
            try:
                if args.out.suffix == ".pt":
                    lstats: dict = {}
                    labeled = eng.label_search_positions(pos, random.Random(args.seed), stats=lstats)
                    save_labeled_shard(args.out, labeled)
                    dt = time.perf_counter() - t0
                    print(
                        f"labeled {len(labeled)}/{len(pos)} positions via MCTS (dropped {lstats.get('dropped', 0)}: "
                        f"{lstats.get('drop_reasons', {})}) in {dt:.1f}s ({len(pos)/max(dt, 1e-6):.1f} pos/s) -> {args.out}"
                    )
                else:
                    shards, lstats = _label_chunk_mcts(
                        pos, eng, args.out, args.chunk_size, args.seed, not args.no_resume
                    )
                    dt = time.perf_counter() - t0
                    print(
                        f"labeled {lstats.get('labeled', 0)}/{len(pos)} new positions via MCTS across {len(shards)} shards "
                        f"(resumed {lstats.get('resumed', 0)}, dropped {lstats.get('dropped', 0)}: "
                        f"{lstats.get('drop_reasons', {})}) in {dt:.1f}s -> {args.out}"
                    )
            finally:
                eng.close()
            return 0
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
            ema_decay=args.ema_decay, target_temp=args.target_temp, seed=args.seed,
        )
        all_shards = _expand_shard_paths(list(args.shards) + list(args.extra_shards))
        st = distill_train(args.init, all_shards, args.out, tcfg, device=args.device)
        print(f"distilled checkpoint saved -> {args.out} ({st})")
        return 0

    if args.cmd == "run":
        ccfg = CollectConfig(
            games=args.games, temperature=args.temperature, max_prior_prob=args.max_prior_prob,
            max_per_battle=args.max_per_battle, workers=args.workers, per_worker=args.per_worker,
            seed=args.seed, format_id=args.format, variants=args.variants,
            opp_mix=_parse_opp_mix(args.opp_mix),
            confident_keep_prob=args.confident_keep_prob,
        )
        scfg = _search_cfg_from_args(args)
        resume = not args.no_resume
        c_size = max(1, args.chunk_size)
        pos_dir = args.out_dir / "positions"
        shard_dir = args.out_dir / "shards"
        legacy = args.out_dir / "positions.pt"

        # Collect in rounds of --round-games and write each round straight to chunk files of
        # --chunk-size positions. Holding every position of a big run in one process runs out of
        # RAM on a 15 GB machine (4,500 games reached ~23 GB), and even when it fits, keeping ~20k
        # positions alive slows labeling ~10-20x.
        if resume and legacy.exists() and not pos_dir.exists():
            pos = load_positions(legacy)
            for ci in range(0, len(pos), c_size):
                save_positions(pos_dir / f"chunk_000_{ci // c_size:04d}.pt", pos[ci : ci + c_size])
            (pos_dir / "round_000.done").touch()
            print(f"split {legacy} ({len(pos)} positions) into chunk files", flush=True)
            del pos
        round_games = max(1, args.round_games)
        n_rounds = max(1, math.ceil(args.games / round_games))
        for r in range(n_rounds):
            done_marker = pos_dir / f"round_{r:03d}.done"
            if resume and done_marker.exists():
                continue
            t_r = time.perf_counter()
            r_games = min(round_games, args.games - r * round_games)
            rcfg = dataclasses.replace(ccfg, games=r_games, seed=args.seed + 7919 * r)
            pos = collect_positions(args.ckpt, args.teams, rcfg, device=args.device, opp_ckpt=args.opp_ckpt)
            for ci in range(0, len(pos), c_size):
                save_positions(pos_dir / f"chunk_{r:03d}_{ci // c_size:04d}.pt", pos[ci : ci + c_size])
            done_marker.touch()
            print(
                f"[round {r + 1}/{n_rounds}] collected {len(pos)} positions from {r_games} games "
                f"in {time.perf_counter() - t_r:.1f}s",
                flush=True,
            )
            del pos
            gc.collect()

        # Label one chunk file at a time so only ~chunk-size positions are in memory at once.
        t1 = time.perf_counter()
        agg: dict = {"total": 0, "labeled": 0, "dropped": 0, "drop_reasons": {}, "resumed": 0}
        shards: list[Path] = []
        chunk_files = sorted(pos_dir.glob("chunk_*.pt"))
        label_ctx = None
        mcts_eng = None
        try:
            for k, cf in enumerate(chunk_files):
                lcfg = LabelConfig(batch_size=args.label_batch, rust_threads=args.rust_threads, seed=args.seed + 1 + k)
                out_chunk_dir = shard_dir / cf.stem
                if resume and (out_chunk_dir / "shard_0000.pt").exists():
                    sub_shards = sorted(out_chunk_dir.glob("shard_*.pt"))
                    shards.extend(sub_shards)
                    agg["resumed"] += len(sub_shards)
                    continue
                t_c = time.perf_counter()
                chunk = load_positions(cf)
                if args.mcts:
                    if mcts_eng is None:
                        mcts_eng = _make_mcts_engine(args)
                    sub_shards, st = _label_chunk_mcts(
                        chunk, mcts_eng, out_chunk_dir, c_size, lcfg.seed, resume
                    )
                else:
                    if label_ctx is None:
                        label_ctx = _load_label_ctx(args.ckpt, args.opp_ckpt, args.device)
                    sub_shards, st = label_positions_chunked(
                        chunk, args.ckpt, out_chunk_dir, scfg, lcfg,
                        chunk_size=c_size, opp_ckpt=args.opp_ckpt, device=args.device, resume=resume, progress=False, ctx=label_ctx,
                    )
                shards.extend(sub_shards)
                for key in ("total", "labeled", "dropped", "resumed"):
                    agg[key] += st.get(key, 0)
                for rk, rv in st.get("drop_reasons", {}).items():
                    agg["drop_reasons"][rk] = agg["drop_reasons"].get(rk, 0) + rv
                if st.get("resumed", 0) == 0:
                    dt = time.perf_counter() - t_c
                    print(
                        f"[chunk {k + 1}/{len(chunk_files)}] {cf.stem}: labeled {st.get('labeled', 0)}/{len(chunk)} "
                        f"(dropped {st.get('dropped', 0)}) in {dt:.1f}s ({len(chunk) / max(dt, 1e-6):.1f} pos/s)",
                        flush=True,
                    )
                del chunk
                gc.collect()
        finally:
            if mcts_eng is not None:
                mcts_eng.close()
                del mcts_eng
            if label_ctx is not None:
                del label_ctx
            gc.collect()
            if str(args.device).startswith("cuda"):
                import torch
                torch.cuda.empty_cache()
        print(
            f"labeled {agg['labeled']} new positions across {len(shards)} shards "
            f"(resumed {agg['resumed']}, dropped {agg['dropped']}: {agg['drop_reasons']}) "
            f"in {time.perf_counter() - t1:.1f}s",
            flush=True,
        )

        extra = _expand_shard_paths(list(args.extra_shards))
        all_shards = shards + extra
        if extra:
            print(f"training on {len(shards)} new shards + {len(extra)} replay shards", flush=True)
        tcfg = DistillTrainConfig(
            epochs=args.epochs, batch_size=args.train_batch, lr=args.lr,
            value_blend=args.value_blend, value_weight=args.value_weight,
            ema_decay=args.ema_decay, target_temp=args.target_temp, seed=args.seed,
        )
        st = distill_train(args.ckpt, all_shards, args.out_ckpt, tcfg, device=args.device)
        print(f"distilled -> {args.out_ckpt}: {st}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
