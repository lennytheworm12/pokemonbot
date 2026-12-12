"""Behavior cloning: teach the policy to pick what strong human players picked.

Loss per labelled step = cross-entropy of the human's action under the masked policy, plus a
small value loss (did this player win?) so the value head is warm when RL starts.

    python scripts/train_bc.py --shards "data/replays/shards/*.npz" --val "data/replays/val/*.npz"

Runs on CPU for smoke tests and on a Colab GPU for real (mixed precision on CUDA).
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..belief import BeliefFeatures
from ..encoding import StateEncoder
from ..model.policy import PokePolicy, PolicyConfig, n_params
from .dataset import iterate_batches


@dataclass
class TrainConfig:
    epochs: int = 1
    batch_size: int = 64     # windows per batch
    window: int = 32         # steps per window
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 500
    value_weight: float = 0.25
    min_rating: int = 0
    winners_only: bool = False
    grad_clip: float = 1.0
    log_every: int = 100
    eval_every: int = 2000
    max_steps: int | None = None
    seed: int = 0


def make_encoder(belief: bool = True) -> StateEncoder:
    return StateEncoder(belief=BeliefFeatures() if belief else None)


def to_device(batch: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch.items()}


def losses(model: PokePolicy, batch: dict[str, torch.Tensor], value_weight: float) -> tuple[torch.Tensor, dict[str, float]]:
    out = model(batch)
    action = batch["action"]
    labelled = action >= 0
    logits = out.logits[labelled].float()
    target = action[labelled]
    ce = F.cross_entropy(logits, target)
    valid = batch["valid"]
    won = batch["won"].unsqueeze(1).expand_as(valid)
    vloss = F.binary_cross_entropy_with_logits(out.value[valid].float(), won[valid])
    loss = ce + value_weight * vloss
    with torch.no_grad():
        pred = logits.argmax(-1)
        right = pred == target
        is_switch = target >= 8
        kind = batch["kind"][labelled]
        stats = {
            "loss": loss.item(), "ce": ce.item(), "value_bce": vloss.item(),
            "acc": right.float().mean().item(),
            "acc_move_choice": right[(kind == 0) & ~is_switch].float().mean().item() if ((kind == 0) & ~is_switch).any() else math.nan,
            "acc_switch_choice": right[(kind == 0) & is_switch].float().mean().item() if ((kind == 0) & is_switch).any() else math.nan,
            "acc_forced": right[kind == 1].float().mean().item() if (kind == 1).any() else math.nan,
            "n": int(labelled.sum().item()),
        }
    return loss, stats


def evaluate(model: PokePolicy, paths: Sequence[Path], cfg: TrainConfig, device: torch.device,
             max_batches: int = 200) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    weight = 0
    rng = random.Random(1234)
    with torch.no_grad():
        for i, batch in enumerate(iterate_batches(paths, cfg.batch_size, cfg.window, rng, cfg.min_rating)):
            if i >= max_batches:
                break
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, st = losses(model, to_device(batch, device), cfg.value_weight)
            n = st.pop("n")
            for k, v in st.items():
                if not math.isnan(v):
                    totals[k] = totals.get(k, 0.0) + v * n
            weight += n
    model.train()
    return {k: v / max(weight, 1) for k, v in totals.items()}


def save_checkpoint(path: Path, model: PokePolicy, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "policy_config": model.cfg.to_dict(), "meta": meta}, path)


def load_policy(path: str | Path, device: str | torch.device = "cpu") -> tuple[PokePolicy, StateEncoder, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    meta = ck["meta"]
    encoder = make_encoder(belief=meta.get("belief", True))
    model = PokePolicy(encoder, PolicyConfig.from_dict(ck["policy_config"]))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, encoder, meta


def train(shards: Sequence[Path], val: Sequence[Path], out_dir: Path, cfg: TrainConfig,
          policy_cfg: PolicyConfig = PolicyConfig(), belief: bool = True, device: str | None = None,
          resume: Path | None = None) -> Path:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    encoder = make_encoder(belief)
    model = PokePolicy(encoder, policy_cfg).to(dev)
    if resume:
        model.load_state_dict(torch.load(resume, map_location=dev, weights_only=False)["state_dict"])
    print(f"model: {n_params(model) / 1e6:.2f}M parameters on {dev}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Count steps per epoch once (cheap: trajectory counts only) for the LR schedule.
    total_windows = 0
    for p in shards:
        with np.load(p) as z:
            starts, rating = z["traj_start"], z["traj_rating"]
            lens = np.diff(starts)[rating >= cfg.min_rating]
            total_windows += int(np.ceil(lens / cfg.window).sum())
    total_steps = cfg.max_steps or max(1, cfg.epochs * total_windows // cfg.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    print(f"~{total_windows} windows per epoch, {total_steps} optimiser steps", flush=True)

    meta = {"belief": belief, "features": True, "train": cfg.__dict__, "history": []}
    out_dir.mkdir(parents=True, exist_ok=True)
    step, t0 = 0, time.time()
    run: dict[str, float] = {}
    best = math.inf
    last = out_dir / "last.pt"

    def batches() -> Iterator[dict[str, np.ndarray]]:
        for _ in range(cfg.epochs if not cfg.max_steps else 10 ** 6):
            yield from iterate_batches(shards, cfg.batch_size, cfg.window, rng, cfg.min_rating, cfg.winners_only)

    model.train()
    for batch in batches():
        if step >= total_steps:
            break
        tb = to_device(batch, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss, st = losses(model, tb, cfg.value_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        step += 1
        for k, v in st.items():
            if not math.isnan(v):
                run[k] = 0.98 * run.get(k, v) + 0.02 * v
        if step % cfg.log_every == 0:
            print(f"step {step}/{total_steps}  loss {run['loss']:.3f}  acc {run['acc']:.3f}  "
                  f"(moves {run.get('acc_move_choice', math.nan):.3f}, switches {run.get('acc_switch_choice', math.nan):.3f}, "
                  f"forced {run.get('acc_forced', math.nan):.3f})  value {run['value_bce']:.3f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)
        if val and (step % cfg.eval_every == 0 or step == total_steps):
            ev = evaluate(model, val, cfg, dev)
            meta["history"].append({"step": step, **ev})
            print(f"  val: " + "  ".join(f"{k} {v:.3f}" for k, v in ev.items()), flush=True)
            if ev["ce"] < best:
                best = ev["ce"]
                save_checkpoint(out_dir / "best.pt", model, meta)
            save_checkpoint(last, model, meta)
    save_checkpoint(last, model, meta)
    if val:
        ev = evaluate(model, val, cfg, dev)
        meta["history"].append({"step": step, **ev})
        print("final val: " + "  ".join(f"{k} {v:.3f}" for k, v in ev.items()), flush=True)
        if ev["ce"] < best:
            save_checkpoint(out_dir / "best.pt", model, meta)
    (out_dir / "history.json").write_text(json.dumps(meta["history"], indent=2))
    return out_dir / "best.pt" if (out_dir / "best.pt").exists() else last
