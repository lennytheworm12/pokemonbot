"""Behavior cloning: teach the policy to pick what strong human players picked.

Loss per labelled step = cross-entropy of the human's action under the masked policy, plus a
small value loss (did this player win?) so the value head is warm when RL starts.

    python scripts/train_bc.py --shards "data/replays/shards/*.npz" --val "data/replays/val/*.npz"

Runs on CPU for smoke tests and on a Colab GPU for real (mixed precision on CUDA).
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..belief import BeliefFeatures
from ..encoding import StateEncoder
from ..model.policy import PokePolicy, PolicyConfig, n_params
from .dataset import StreamPos, iterate_batches, stream_batches


@dataclass
class TrainConfig:
    epochs: int = 1
    batch_size: int = 64     # windows per batch
    micro_batch: int = 0     # 0 = no grad accumulation; >0 splits batch_size for small GPUs
    window: int = 32         # steps per window
    lr: float = 3e-4
    min_lr: float = 0.0
    weight_decay: float = 0.01
    warmup: int = 500
    value_weight: float = 0.25
    # Optional PokePolicyV2 joint Q-critic warmup & rating upweighting:
    critic_weight: float = 0.0
    td_n: int = 3
    gamma: float = 0.999
    reward_scale: float = 10.0
    target_tau: float = 0.005
    ema_decay: float = 0.0
    bf16: bool = True
    rating_upweight_threshold: int = 1700
    rating_upweight: float = 1.0
    min_rating: int = 0
    winners_only: bool = False
    grad_clip: float = 1.0
    log_every: int = 100
    eval_every: int = 2000
    max_steps: int | None = None
    seed: int = 0
    save_every: int = 500    # steps between full training states (what a restarted run continues from)
    loaders: int = 2         # shards unpacked in the background at once (~0.8 GB of RAM each)


def make_encoder(belief: bool = True) -> StateEncoder:
    return StateEncoder(belief=BeliefFeatures() if belief else None)


def to_device(batch: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch.items()}


def losses(
    model: PokePolicy,
    batch: dict[str, torch.Tensor],
    value_weight: float,
    target_model: PokePolicy | None = None,
    cfg: TrainConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    use_q = (
        model.critics is not None
        and cfg is not None
        and cfg.critic_weight > 0.0
        and target_model is not None
    )
    if use_q:
        out = model.forward_with_q(batch)
    else:
        out = model(batch)
    action = batch["action"]
    labelled = action >= 0
    logits = out.logits[labelled].float()
    target = action[labelled]
    if (
        cfg is not None
        and cfg.rating_upweight > 1.0
        and "rating" in batch
        and bool(labelled.any())
    ):
        ce_vec = F.cross_entropy(logits, target, reduction="none")
        rating_w = torch.where(
            batch["rating"] >= cfg.rating_upweight_threshold,
            torch.full_like(batch["won"], cfg.rating_upweight, dtype=torch.float32),
            torch.ones_like(batch["won"], dtype=torch.float32),
        )
        step_w = rating_w.unsqueeze(1).expand_as(labelled)[labelled]
        ce = (ce_vec * step_w).sum() / step_w.sum().clamp(min=1e-6)
    else:
        ce = F.cross_entropy(logits, target)

    valid = batch["valid"]
    won = batch["won"].unsqueeze(1).expand_as(valid)
    vloss = F.binary_cross_entropy_with_logits(out.value[valid].float(), won[valid])
    loss = ce + value_weight * vloss

    critic_ce_val = math.nan
    q_mae_val = math.nan
    if use_q and cfg is not None and target_model is not None:
        from ..rl.offpolicy import td_n_targets, two_hot_critic_loss
        from .dataset import SHAPED_REWARD_WIN

        act_mask = batch["action_mask"].bool()
        with torch.no_grad():
            t_out = target_model.forward_with_q(batch)
            pi_t = torch.softmax(t_out.logits.float(), dim=-1)
            q_t = t_out.q_vals.mean(dim=2)
            v_t = (pi_t * q_t).masked_fill(~act_mask, 0.0).sum(-1)
            if "reward" in batch:
                raw_r = batch["reward"].float()
            else:
                raw_r = batch["done"].float() * batch["won"].unsqueeze(1).float() * SHAPED_REWARD_WIN
            scaled_r = raw_r * cfg.reward_scale
            td_targets, td_valid = td_n_targets(
                scaled_r, batch["done"], valid, v_t, gamma=cfg.gamma, n=cfg.td_n
            )
        c_loss, q_mae_val = two_hot_critic_loss(model, out.q_logits, action, td_targets, labelled & td_valid)
        loss = loss + cfg.critic_weight * c_loss
        critic_ce_val = float(c_loss.item())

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
        if not math.isnan(critic_ce_val):
            stats["critic_ce"] = critic_ce_val
            stats["q_mae"] = q_mae_val
    return loss, stats


def evaluate(
    model: PokePolicy,
    paths: Sequence[Path],
    cfg: TrainConfig,
    device: torch.device,
    max_batches: int = 200,
    target_model: PokePolicy | None = None,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    weight = 0
    rng = random.Random(1234)
    eval_bs = cfg.micro_batch if cfg.micro_batch > 0 else cfg.batch_size
    with torch.no_grad():
        for i, batch in enumerate(iterate_batches(paths, eval_bs, cfg.window, rng, cfg.min_rating)):
            if i >= max_batches:
                break
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16 and device.type == "cuda"):
                _, st = losses(model, to_device(batch, device), cfg.value_weight, target_model=target_model, cfg=cfg)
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


# Two files written in turn, in place: if a disconnect cuts one write short, the other is intact.
# (Replacing a file through a temporary one would move a full copy to the trash on Google Drive.)
STATE_FILES = ("state-a.pt", "state-b.pt")
# Settings that decide which batches come next and the learning rate at each step.
_RESUME_KEYS = ("epochs", "batch_size", "window", "lr", "min_lr", "weight_decay", "warmup", "value_weight",
                "critic_weight", "td_n", "gamma", "reward_scale", "target_tau", "ema_decay",
                "rating_upweight_threshold", "rating_upweight", "min_rating", "winners_only", "grad_clip",
                "max_steps", "seed")


def resume_settings(cfg: TrainConfig, policy_cfg: PolicyConfig, shards: Sequence[Path], belief: bool) -> dict[str, Any]:
    """What must match for a saved state to continue the same run. The GPU-dependent settings
    (micro_batch, bf16) and the logging ones may change between sessions."""
    return {**{k: getattr(cfg, k) for k in _RESUME_KEYS}, "belief": belief,
            "model": policy_cfg.to_dict(), "shards": [Path(p).name for p in shards]}


def load_state(out_dir: Path) -> tuple[dict[str, Any] | None, int]:
    """The newest readable training state in `out_dir` (None if there is none) and the slot to
    write next. Raises if states exist but none can be read, rather than silently starting over."""
    found: list[tuple[dict[str, Any], int]] = []
    broken = []
    for i, name in enumerate(STATE_FILES):
        p = Path(out_dir) / name
        if not p.exists():
            continue
        try:
            found.append((torch.load(p, map_location="cpu", weights_only=False), i))
        except Exception as e:  # cut-off write: torch raises several different types
            broken.append(f"{p}: {type(e).__name__}: {e}")
            print(f"skipping unreadable training state {broken[-1]}", flush=True)
    if not found:
        if len(broken) > 1:
            raise RuntimeError("no readable training state; use --no-resume to start over\n" + "\n".join(broken))
        return None, 0
    state, i = max(found, key=lambda f: f[0]["step"])
    return state, 1 - i


def train(shards: Sequence[Path], val: Sequence[Path], out_dir: Path, cfg: TrainConfig,
          policy_cfg: PolicyConfig = PolicyConfig(), belief: bool = True, device: str | None = None,
          init: Path | None = None, resume: bool = True) -> Path:
    """Train and return the best checkpoint. With `resume`, a run that was cut off continues from
    the training state in `out_dir`: same step, learning rate, optimizer and next batch. `init`
    only sets the starting weights of a new run."""
    out_dir = Path(out_dir)
    state, slot = load_state(out_dir) if resume else (None, 0)
    settings = resume_settings(cfg, policy_cfg, shards, belief)
    if state is not None and state["settings"] != settings:
        old = state["settings"]
        diff = [k if k in ("shards", "model") else f"{k} (was {old.get(k)}, now {v})"
                for k, v in settings.items() if old.get(k) != v]
        raise ValueError(f"{out_dir} holds a run with different settings: {', '.join(diff)}. "
                         f"Use the same settings, another --out, or --no-resume to start over.")
    if not resume:
        for name in STATE_FILES:  # or a later resume could pick up the old run
            (out_dir / name).unlink(missing_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    encoder = make_encoder(belief)
    model = PokePolicy(encoder, policy_cfg).to(dev)
    if init and state is None:
        model.load_state_dict(torch.load(init, map_location=dev, weights_only=False)["state_dict"])
    print(f"model: {n_params(model) / 1e6:.2f}M parameters on {dev}", flush=True)
    use_q = model.critics is not None and cfg.critic_weight > 0.0
    target_model = copy.deepcopy(model).to(dev).eval() if use_q else None
    if target_model is not None:
        for p in target_model.parameters():
            p.requires_grad_(False)
    ema_model = copy.deepcopy(model).to(dev).eval() if cfg.ema_decay > 0.0 else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)
    if use_q or ema_model is not None:
        from ..rl.offpolicy import ema_update

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Count steps per epoch once (cheap: trajectory counts only) for the LR schedule.
    total_windows = 0
    for p in shards:
        with np.load(p) as z:
            starts, rating = z["traj_start"], z["traj_rating"]
            lens = np.diff(starts)[rating >= cfg.min_rating]
            total_windows += int(np.ceil(lens / cfg.window).sum())
    total_steps = cfg.max_steps or max(1, cfg.epochs * total_windows // cfg.batch_size)
    min_ratio = cfg.min_lr / max(cfg.lr, 1e-12)

    def lr_lambda(s: int) -> float:
        warm = min(1.0, (s + 1) / max(1, cfg.warmup))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / max(1, total_steps)))
        return warm * (min_ratio + (1.0 - min_ratio) * cos_f)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    print(f"~{total_windows} windows per epoch, {total_steps} optimiser steps", flush=True)

    meta = {"belief": belief, "features": True, "train": cfg.__dict__, "history": []}
    out_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    run: dict[str, float] = {}
    best = math.inf
    pos: StreamPos = (0, 0, 0)
    if state is not None:
        model.load_state_dict(state["model"])
        if target_model is not None:
            target_model.load_state_dict(state["target_model"])
        if ema_model is not None:
            ema_model.load_state_dict(state["ema_model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step, best, run, pos = state["step"], state["best"], state["run"], tuple(state["pos"])
        meta["history"] = state["history"]
        torch.set_rng_state(state["rng"])
        if dev.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], dev)
        del state
        print(f"resumed at step {step}/{total_steps} (epoch {pos[0] + 1}, shard {pos[1] + 1}/{len(shards)})", flush=True)
    saved_step = step
    last = out_dir / "last.pt"
    mb = cfg.micro_batch if cfg.micro_batch > 0 else cfg.batch_size

    def save_state() -> None:
        nonlocal slot, saved_step
        torch.save({
            "step": step, "pos": pos, "best": best, "run": run, "history": meta["history"], "settings": settings,
            "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "target_model": target_model.state_dict() if target_model is not None else None,
            "ema_model": ema_model.state_dict() if ema_model is not None else None,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
        }, out_dir / STATE_FILES[slot])
        slot, saved_step = 1 - slot, step

    batches = stream_batches(shards, cfg.batch_size, cfg.window, cfg.seed, None if cfg.max_steps else cfg.epochs,
                             cfg.min_rating, cfg.winners_only, start=pos, loaders=cfg.loaders)
    model.train()
    t0 = t_log = time.time()
    n_log, wait = 0, 0.0
    while step < total_steps:
        t_wait = time.time()
        item = next(batches, None)
        wait += time.time() - t_wait
        if item is None:
            break
        pos, batch = item
        opt.zero_grad(set_to_none=True)
        n_chunks = max(1, math.ceil(cfg.batch_size / mb))
        agg_st: dict[str, float] = {}
        for ci in range(n_chunks):
            lo, hi = ci * mb, min(cfg.batch_size, (ci + 1) * mb)
            sub = {k: v[lo:hi] for k, v in batch.items()}
            if len(sub["won"]) == 0:
                continue
            tb = to_device(sub, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cfg.bf16 and dev.type == "cuda"):
                loss, st = losses(model, tb, cfg.value_weight, target_model=target_model, cfg=cfg)
            (loss / n_chunks).backward()
            for k, v in st.items():
                if not math.isnan(v):
                    agg_st[k] = agg_st.get(k, 0.0) + v / n_chunks
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        if target_model is not None:
            ema_update(target_model, model, 1.0 - cfg.target_tau)
        if ema_model is not None:
            ema_update(ema_model, model, cfg.ema_decay)
        step += 1
        n_log += 1
        for k, v in agg_st.items():
            if not math.isnan(v):
                run[k] = 0.98 * run.get(k, v) + 0.02 * v
        if step % cfg.log_every == 0:
            q_str = f"  q_ce {run['critic_ce']:.3f}  q_mae {run['q_mae']:.1f}" if "critic_ce" in run else ""
            dt = max(time.time() - t_log, 1e-9)
            speed = f"{n_log / dt:.2f} steps/s (waiting for data {wait / dt:.0%})"
            if dev.type == "cuda":
                speed += f"  vram {torch.cuda.max_memory_allocated(dev) / 2 ** 30:.1f} GB"
            print(f"step {step}/{total_steps}  loss {run['loss']:.3f}  ce {run['ce']:.3f}  acc {run['acc']:.3f}  "
                  f"(moves {run.get('acc_move_choice', math.nan):.3f}, switches {run.get('acc_switch_choice', math.nan):.3f}, "
                  f"forced {run.get('acc_forced', math.nan):.3f})  value {run['value_bce']:.3f}{q_str}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {speed}  {time.time() - t0:.0f}s", flush=True)
            t_log, n_log, wait = time.time(), 0, 0.0
        if val and (step % cfg.eval_every == 0 or step == total_steps):
            eval_net = ema_model if ema_model is not None else model
            ev = evaluate(eval_net, val, cfg, dev, target_model=target_model)
            meta["history"].append({"step": step, **ev})
            print(f"  val: " + "  ".join(f"{k} {v:.3f}" for k, v in ev.items()), flush=True)
            if ev["ce"] < best:
                best = ev["ce"]
                save_checkpoint(out_dir / "best.pt", eval_net, meta)
            save_checkpoint(last, model, meta)
            if ema_model is not None:
                save_checkpoint(out_dir / "ema.pt", ema_model, meta)
            (out_dir / "history.json").write_text(json.dumps(meta["history"], indent=2))
            t_log, n_log, wait = time.time(), 0, 0.0
        # After the validation above, so a checkpoint cut off mid-write is written again on resume.
        if step % cfg.save_every == 0:
            t_save = time.time()
            save_state()
            t_log += time.time() - t_save
    batches.close()
    if step != saved_step:
        save_state()
    save_checkpoint(last, model, meta)
    if ema_model is not None:
        save_checkpoint(out_dir / "ema.pt", ema_model, meta)
    if val and not (meta["history"] and meta["history"][-1]["step"] == step):
        eval_net = ema_model if ema_model is not None else model
        ev = evaluate(eval_net, val, cfg, dev, target_model=target_model)
        meta["history"].append({"step": step, **ev})
        print("final val: " + "  ".join(f"{k} {v:.3f}" for k, v in ev.items()), flush=True)
        if ev["ce"] < best:
            save_checkpoint(out_dir / "best.pt", eval_net, meta)
    (out_dir / "history.json").write_text(json.dumps(meta["history"], indent=2))
    return out_dir / "best.pt" if (out_dir / "best.pt").exists() else last
