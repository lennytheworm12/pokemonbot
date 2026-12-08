"""Train the policy by behavior cloning on replay shards (scripts/build_dataset.py).

    python scripts/train_bc.py --shards "data/replays/shards/*.npz" --val "data/replays/val/*.npz" \
        --epochs 3 --out runs/bc1

On Colab, see notebooks/train_bc_colab.ipynb. Checkpoints: <out>/best.pt (lowest validation
loss) and <out>/last.pt; play them with `python scripts/eval_policy.py --ckpt <out>/best.pt`.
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
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-rating", type=int, default=0)
    ap.add_argument("--winners-only", action="store_true")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--entity-layers", type=int, default=3)
    ap.add_argument("--history-layers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--no-belief", action="store_true", help="shards were built with --no-belief")
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint to start from")
    args = ap.parse_args()

    shards = [Path(p) for p in sorted(glob.glob(args.shards))]
    val = [Path(p) for p in sorted(glob.glob(args.val))] if args.val else []
    assert shards, f"no shards match {args.shards}"
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch, window=args.window, lr=args.lr,
                      min_rating=args.min_rating, winners_only=args.winners_only, max_steps=args.max_steps,
                      eval_every=args.eval_every, log_every=args.log_every)
    pcfg = PolicyConfig(embed=EmbedConfig(d_model=args.d_model), entity_layers=args.entity_layers,
                        history_layers=args.history_layers, max_len=max(64, args.window))
    best = train(shards, val, Path(args.out), cfg, pcfg, belief=not args.no_belief, device=args.device,
                 resume=Path(args.resume) if args.resume else None)
    print(f"done: {best}")


if __name__ == "__main__":
    main()
