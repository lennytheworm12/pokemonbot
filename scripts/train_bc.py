"""Train the policy by behavior cloning on replay shards (scripts/build_dataset.py).

    python scripts/train_bc.py --shards "data/replays/shards/*.npz" --val "data/replays/val/*.npz" \
        --epochs 3 --out runs/bc1

On Colab, see notebooks/train_net_v2_colab.ipynb. Checkpoints: <out>/best.pt (lowest validation
loss) and <out>/last.pt; play them with `python scripts/eval_policy.py --ckpt <out>/best.pt`.

If the run is cut off, run the same command again: it continues from the training state in <out>
(same step, learning rate, optimizer and next batch). --no-resume starts over.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

from pokebot.imitation.train import TrainConfig, train
from pokebot.model.embed import EmbedConfig
from pokebot.model.policy import PolicyConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True, help="glob of training shards")
    ap.add_argument("--val", default=None, help="glob of validation shards")
    ap.add_argument("--out", default="runs/bc")
    ap.add_argument("--preset", "--arch", dest="preset", choices=["default", "net-v2"], default="default",
                    help="net-v2 sets the ~26.6M Gen 9 OU specialist + 4-critic two-hot Q-head defaults")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--micro-batch", type=int, default=0, help="split batch with grad accumulation (0=off)")
    ap.add_argument("--grad-accum", type=int, default=0, help="gradient accumulation steps (alternative to --micro-batch)")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True, help="use bfloat16 autocast on CUDA")
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--min-rating", type=int, default=0)
    ap.add_argument("--winners-only", action="store_true")
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--entity-layers", type=int, default=None)
    ap.add_argument("--history-layers", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--ff-mult", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--activation", choices=["relu", "gelu"], default=None)
    ap.add_argument("--species-dim", type=int, default=None)
    ap.add_argument("--move-dim", type=int, default=None)
    ap.add_argument("--item-dim", type=int, default=None)
    ap.add_argument("--ability-dim", type=int, default=None)
    ap.add_argument("--num-critics", type=int, default=None)
    ap.add_argument("--num-bins", type=int, default=96)
    ap.add_argument("--critic-weight", type=float, default=None)
    ap.add_argument("--td-n", type=int, default=3)
    ap.add_argument("--ema-decay", type=float, default=None)
    ap.add_argument("--rating-upweight", type=float, default=None)
    ap.add_argument("--rating-upweight-threshold", type=int, default=1700)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--no-belief", action="store_true", help="shards were built with --no-belief")
    ap.add_argument("--device", default=None)
    ap.add_argument("--init", default=None, help="checkpoint whose weights a new run starts from")
    ap.add_argument("--no-resume", action="store_true", help="start over even if --out holds an unfinished run")
    ap.add_argument("--save-every", type=int, default=500, help="steps between saved training states")
    ap.add_argument("--loaders", type=int, default=2, help="shards unpacked in the background (~0.8 GB RAM each)")
    args = ap.parse_args()

    v2 = args.preset == "net-v2"
    batch_size = args.batch if args.batch is not None else (256 if v2 else 64)
    micro_batch = args.micro_batch
    if micro_batch <= 0 and args.grad_accum > 1:
        micro_batch = max(1, batch_size // args.grad_accum)
    window = args.window if args.window is not None else (64 if v2 else 32)
    min_lr = args.min_lr if args.min_lr is not None else (3e-5 if v2 else 0.0)
    warmup = args.warmup if args.warmup is not None else (2000 if v2 else 500)
    d_model = args.d_model if args.d_model is not None else (384 if v2 else 128)
    entity_layers = args.entity_layers if args.entity_layers is not None else (6 if v2 else 3)
    history_layers = args.history_layers if args.history_layers is not None else (6 if v2 else 3)
    heads = args.heads if args.heads is not None else (6 if v2 else 4)
    ff_mult = args.ff_mult if args.ff_mult is not None else (4 if v2 else 2)
    dropout = args.dropout if args.dropout is not None else (0.08 if v2 else 0.1)
    activation = args.activation if args.activation is not None else ("gelu" if v2 else "relu")
    species_dim = args.species_dim if args.species_dim is not None else (96 if v2 else 64)
    move_dim = args.move_dim if args.move_dim is not None else (48 if v2 else 32)
    item_dim = args.item_dim if args.item_dim is not None else (24 if v2 else 16)
    ability_dim = args.ability_dim if args.ability_dim is not None else (24 if v2 else 16)
    num_critics = args.num_critics if args.num_critics is not None else (4 if v2 else 0)
    critic_weight = args.critic_weight if args.critic_weight is not None else (5.0 if v2 else 0.0)
    ema_decay = args.ema_decay if args.ema_decay is not None else (0.995 if v2 else 0.0)
    rating_upweight = args.rating_upweight if args.rating_upweight is not None else (1.5 if v2 else 1.0)

    shards = [Path(p) for p in sorted(glob.glob(args.shards))]
    val = [Path(p) for p in sorted(glob.glob(args.val))] if args.val else []
    assert shards, f"no shards match {args.shards}"
    cfg = TrainConfig(
        epochs=args.epochs, batch_size=batch_size, micro_batch=micro_batch, window=window,
        lr=args.lr, min_lr=min_lr, warmup=warmup, min_rating=args.min_rating,
        winners_only=args.winners_only, max_steps=args.max_steps,
        eval_every=args.eval_every, log_every=args.log_every,
        critic_weight=critic_weight, td_n=args.td_n, ema_decay=ema_decay, bf16=args.bf16,
        rating_upweight=rating_upweight, rating_upweight_threshold=args.rating_upweight_threshold,
        save_every=args.save_every, loaders=args.loaders,
    )
    pcfg = PolicyConfig(
        embed=EmbedConfig(
            d_model=d_model, species_dim=species_dim, move_dim=move_dim,
            item_dim=item_dim, ability_dim=ability_dim, activation=activation,
        ),
        entity_layers=entity_layers, history_layers=history_layers,
        heads=heads, ff_mult=ff_mult, dropout=dropout, max_len=max(64, window),
        activation=activation, num_critics=num_critics, num_bins=args.num_bins,
    )
    best = train(shards, val, Path(args.out), cfg, pcfg, belief=not args.no_belief, device=args.device,
                 init=Path(args.init) if args.init else None, resume=not args.no_resume)
    print(f"done: {best}")


if __name__ == "__main__":
    main()
