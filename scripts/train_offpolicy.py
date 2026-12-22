"""Train a PokePolicyV2 checkpoint with off-policy AMAGO/AWR RL on human + self-play shards.

    python scripts/train_offpolicy.py \
        --init runs/bc3_25m/best.pt \
        --human-shards "data/replays/shards/*.npz" \
        --buffer-shards "runs/offrl_buffer/**/*.npz" \
        --val "data/replays/val/*.npz" \
        --out runs/offrl_v1 --steps 20000 --batch 128 --micro-batch 32 --window 64 --device cuda
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

from pokebot.rl.offpolicy import OffPolicyConfig, train_offpolicy


def _expand_globs(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            out.extend(sorted(p.rglob("*.npz")))
        else:
            out.extend(Path(m) for m in sorted(glob.glob(pat, recursive=True)))
    # Filter out any unfinished atomic tmp files.
    return [p for p in out if not p.name.endswith(".tmp.npz")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", type=Path, required=True, help="starting BC or prior off-policy checkpoint")
    ap.add_argument("--human-shards", nargs="*", default=[], help="glob(s) or dir(s) of human replay shards")
    ap.add_argument("--buffer-shards", nargs="*", default=[], help="glob(s) or dir(s) of self-play buffer shards")
    ap.add_argument("--val", nargs="*", default=[], help="glob(s) or dir(s) of validation shards")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=0, help="gradient accumulation steps (overrides --micro-batch if > 1)")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True, help="use bfloat16 autocast on CUDA")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--human-frac", type=float, default=0.30)
    ap.add_argument("--human-min-rating", type=int, default=0)
    ap.add_argument("--critic-weight", type=float, default=10.0)
    ap.add_argument("--critic-trunk-grad", type=float, default=1.0,
                    help="scale of the critics' gradient into the shared layers (0 = critics only train themselves)")
    ap.add_argument("--critic-warmup", type=int, default=0,
                    help="extra steps first with only the critics training and everything else frozen")
    ap.add_argument("--offline-coeff", type=float, default=1.0)
    ap.add_argument("--bc-anchor-coeff", type=float, default=0.10, help="pure-BC anchor weight to stabilize early RL")
    ap.add_argument("--online-coeff", type=float, default=0.25)
    ap.add_argument("--entropy-coeff", type=float, default=0.003)
    ap.add_argument("--value-bce-weight", type=float, default=0.25)
    ap.add_argument("--online-scale", choices=["returns", "advantage"], default="returns",
                    help="unit of the --online-coeff push: the spread of returns (Metamon), or of advantages "
                         "(far stronger; runs before this option used it)")
    ap.add_argument("--adv-mode", choices=["binary", "leaky_relu", "awr"], default="binary",
                    help="weight of the logged moves: binary = keep or drop (Metamon); leaky_relu (used before "
                         "binary existed) and awr grow with the critic's score")
    ap.add_argument("--adv-clip", type=float, default=15.0)
    ap.add_argument("--td-n", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--reward-scale", type=float, default=10.0)
    ap.add_argument("--target-tau", type=float, default=0.005)
    ap.add_argument("--target-q-reduction", choices=["auto", "subset_min", "min", "mean"], default="auto",
                    help="auto = subset_min with --online-coeff > 0, else mean (earlier runs: subset_min)")
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    human = _expand_globs(args.human_shards)
    buf = _expand_globs(args.buffer_shards)
    val = _expand_globs(args.val)
    assert human or buf, "provide at least one --human-shards or --buffer-shards"

    micro_batch = max(1, args.batch // args.grad_accum) if args.grad_accum > 1 else args.micro_batch
    cfg = OffPolicyConfig(
        total_steps=args.steps,
        batch_size=args.batch,
        micro_batch=micro_batch,
        window=args.window,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup=args.warmup,
        human_frac=args.human_frac,
        human_min_rating=args.human_min_rating,
        critic_weight=args.critic_weight,
        critic_trunk_grad=args.critic_trunk_grad,
        critic_warmup=args.critic_warmup,
        offline_coeff=args.offline_coeff,
        bc_anchor_coeff=args.bc_anchor_coeff,
        online_coeff=args.online_coeff,
        entropy_coeff=args.entropy_coeff,
        value_bce_weight=args.value_bce_weight,
        online_scale=args.online_scale,
        adv_mode=args.adv_mode,
        adv_clip=args.adv_clip,
        td_n=args.td_n,
        gamma=args.gamma,
        reward_scale=args.reward_scale,
        target_tau=args.target_tau,
        target_q_reduction=args.target_q_reduction,
        ema_decay=args.ema_decay,
        bf16=args.bf16,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        seed=args.seed,
    )
    best = train_offpolicy(
        init_ckpt=args.init,
        human_shards=human,
        buffer_shards=buf,
        val_shards=val,
        out_dir=args.out,
        cfg=cfg,
        device=args.device,
        resume=not args.no_resume,
    )
    print(f"done: {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
