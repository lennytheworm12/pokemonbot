"""Off-policy advantage-filtered RL (AMAGO / AWR style) with distributional multi-critic Q-heads.

Shares the exact `.npz` shard IR with `pokebot.imitation.dataset`, mixing human replay shards
and persistent high-entropy self-play buffer shards (`human_frac` / `1 - human_frac`).
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..imitation.dataset import SHAPED_REWARD_WIN, Shard, batch_windows, iterate_batches, select_trajectories, windows
from ..imitation.train import load_policy, make_encoder, save_checkpoint, to_device
from ..model.policy import PokePolicy, PolicyConfig, n_params


@dataclass
class OffPolicyConfig:
    total_steps: int = 20_000
    batch_size: int = 128
    micro_batch: int = 32
    window: int = 64
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup: int = 1000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    human_frac: float = 0.30
    human_min_rating: int = 0
    # Loss weights (mirroring AMAGO / Kakuna hybrid offline + online objective)
    critic_weight: float = 10.0
    critic_trunk_grad: float = 1.0  # scales the critics' gradient into the shared layers (0 = none)
    critic_warmup: int = 0  # extra steps before the rest: only the critics train, everything else is frozen
    offline_coeff: float = 1.0
    bc_anchor_coeff: float = 0.10  # small pure-BC anchor prevents collapse while critics warm up
    online_coeff: float = 0.25
    entropy_coeff: float = 0.003
    value_bce_weight: float = 0.25
    # What the critic's push (online_coeff) is measured in: "returns" (the spread of the returns, as
    # in Metamon) or "advantage" (the much smaller spread of the advantages, so a far stronger push).
    online_scale: str = "returns"
    # Which logged moves the policy copies: "binary" keeps every move the critic rates above the
    # policy's average at the same weight and drops the rest (Metamon); "leaky_relu" and "awr" grow
    # the weight with the size of the advantage.
    adv_mode: str = "binary"
    adv_neg_slope: float = 0.05
    awr_beta: float = 1.0
    adv_clip: float = 15.0
    # Distributional TD(n) settings (reward_scale=10.0 maps SHAPED_REWARD_WIN=200 -> 2000 in [-100, 2100])
    td_n: int = 3
    gamma: float = 0.999
    reward_scale: float = 10.0
    target_tau: float = 0.005
    # "subset_min" (REDQ/AMAGO min of 2), "min", "mean", or "auto": subset_min while the policy is
    # pushed towards the critic's top move (online_coeff > 0), which the minimum guards against
    # overrating, and mean otherwise, where the minimum only underestimates.
    target_q_reduction: str = "auto"
    ema_decay: float = 0.995
    bf16: bool = True
    # Logging & checkpointing
    log_every: int = 50
    eval_every: int = 1000
    save_every: int = 2000
    val_batches: int = 100
    seed: int = 0


@torch.no_grad()
def ema_update(dst: torch.nn.Module, src: torch.nn.Module, decay: float) -> None:
    """In-place exponential moving average update `dst = decay * dst + (1 - decay) * src`."""
    one_minus = 1.0 - decay
    for dp, sp in zip(dst.parameters(), src.parameters()):
        dp.data.mul_(decay).add_(sp.data, alpha=one_minus)
    for db, sb in zip(dst.buffers(), src.buffers()):
        if db.is_floating_point():
            db.data.mul_(decay).add_(sb.data, alpha=one_minus)
        else:
            db.data.copy_(sb.data)


@torch.no_grad()
def td_n_targets(
    rewards: torch.Tensor,
    done: torch.Tensor,
    valid: torch.Tensor,
    next_v: torch.Tensor,
    gamma: float = 0.999,
    n: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact vectorized TD(n) Bellman targets `[B, T]` and validity mask `[B, T]`.

    - Sums discounted rewards up to `n` steps, stopping immediately on `done` (true battle end).
    - On terminal steps (`done`), no bootstrap value is added.
    - On truncated non-terminal windows, steps near the end use the remaining horizon up to the
      last valid step `last_v`; step `last_v` itself is marked `td_valid = False` when not `done`
      so a state is never bootstrapped onto itself.
    """
    B, T = rewards.shape
    dev = rewards.device
    n_steps = max(1, int(n))
    targets = torch.zeros((B, T), device=dev, dtype=torch.float32)
    td_valid = torch.zeros((B, T), device=dev, dtype=torch.bool)

    r_f = rewards.float()
    v_f = next_v.float()
    done_b = done.bool()
    valid_b = valid.bool()
    # Last valid step index per sequence in the batch.
    lens = valid_b.long().sum(dim=1)  # [B]
    last_v_idx = (lens - 1).clamp(min=0)  # [B]

    for t in range(T):
        is_val = valid_b[:, t]
        if not bool(is_val.any()):
            continue
        acc = torch.zeros(B, device=dev, dtype=torch.float32)
        alive = is_val.clone()
        steps_used = torch.zeros(B, device=dev, dtype=torch.long)
        boot_idx = torch.full((B,), t, device=dev, dtype=torch.long)
        can_boot = torch.zeros(B, device=dev, dtype=torch.bool)

        for k in range(n_steps):
            idx = t + k
            if idx >= T:
                break
            step_ok = alive & valid_b[:, idx]
            if not bool(step_ok.any()):
                break
            # Check if this step is a truncated final step (valid, not done, no next valid step).
            has_next = (idx + 1 < T) and bool((step_ok & valid_b[:, idx + 1]).any())
            next_is_valid = valid_b[:, idx + 1] if (idx + 1 < T) else torch.zeros(B, device=dev, dtype=torch.bool)
            # Only consume reward at `idx` if `done[idx]` OR `next_is_valid[idx]` (so we can advance to idx+1).
            consumable = step_ok & (done_b[:, idx] | next_is_valid)
            acc = acc + consumable.float() * (gamma ** k) * r_f[:, idx]
            steps_used = torch.where(consumable, torch.full_like(steps_used, k + 1), steps_used)
            hit_done = consumable & done_b[:, idx]
            # If we advanced to idx+1 cleanly and k == n_steps - 1 (or idx+1 is last valid non-done):
            next_boot = consumable & ~done_b[:, idx]
            boot_idx = torch.where(next_boot, torch.full_like(boot_idx, idx + 1), boot_idx)
            can_boot = torch.where(hit_done, torch.zeros_like(can_boot), torch.where(next_boot, torch.ones_like(can_boot), can_boot))
            alive = next_boot
            if not has_next and not bool(alive.any()):
                break

        # Add bootstrap value gamma^m * V(s_{boot_idx}) for non-terminal chains that moved >= 1 step.
        disc = torch.pow(torch.full((B,), gamma, device=dev, dtype=torch.float32), steps_used.float())
        boot_v = v_f.gather(1, boot_idx.clamp(max=T - 1).unsqueeze(1)).squeeze(1)
        acc = acc + (can_boot.float() * disc * boot_v)

        # Valid target iff step t is valid AND either done[t] OR we consumed >= 1 transition (t < last_v_idx).
        ok_t = is_val & (done_b[:, t] | (t < last_v_idx))
        targets[:, t] = torch.where(ok_t, acc, torch.zeros_like(acc))
        td_valid[:, t] = ok_t

    return targets, td_valid


def two_hot_critic_loss(
    model: PokePolicy,
    q_logits: torch.Tensor,
    action: torch.Tensor,
    td_targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Cross-entropy loss of `C` distributional two-hot critics on taken actions where `mask` is True."""
    assert model.critics is not None
    if not bool(mask.any()):
        return q_logits.sum() * 0.0, 0.0
    # q_logits: [B, T, C, 13, num_bins]
    sel_logits = q_logits[mask]  # [M, C, 13, num_bins]
    sel_act = action[mask].long()  # [M]
    M, C, _, nb = sel_logits.shape
    gather_idx = sel_act.view(M, 1, 1, 1).expand(M, C, 1, nb)
    taken_logits = sel_logits.gather(2, gather_idx).squeeze(2)  # [M, C, num_bins]
    two_hot = model.critics.to_two_hot(td_targets[mask])  # [M, num_bins]
    log_p = F.log_softmax(taken_logits.float(), dim=-1)
    loss = -(two_hot.unsqueeze(1) * log_p).sum(-1).mean()
    with torch.no_grad():
        pred_q = model.critics.expected_value(taken_logits).mean(-1)
        mae = float((pred_q - td_targets[mask].float()).abs().mean().item())
    return loss, mae


def advantage_weights(adv: torch.Tensor, adv_norm: Any, cfg: OffPolicyConfig) -> torch.Tensor:
    """Behavior-cloning weight of each logged move, given its raw advantage `Q(s, a) - V(s)`."""
    if cfg.adv_mode == "binary":
        return (adv > 0.0).float()
    adv_n = adv_norm.normalize(adv)
    if cfg.adv_mode == "awr":
        w = torch.exp((adv_n / max(cfg.awr_beta, 1e-3)).clamp(max=10.0))
    elif cfg.adv_mode == "leaky_relu":
        w = F.leaky_relu(adv_n, negative_slope=cfg.adv_neg_slope)
    else:
        raise ValueError(f"unknown adv_mode {cfg.adv_mode!r}")
    return w.clamp(min=1e-3, max=cfg.adv_clip)


def returns_scale(td_targets: torch.Tensor, td_valid: torch.Tensor, cfg: OffPolicyConfig) -> torch.Tensor:
    """Spread (standard deviation) of the batch's return targets, at least 10% of a win, so a batch
    of near-identical positions can't blow up what is divided by it."""
    floor = 0.1 * SHAPED_REWARD_WIN * cfg.reward_scale
    x = td_targets[td_valid].float()
    std = x.std(unbiased=False) if x.numel() > 1 else td_targets.new_tensor(0.0)
    return std.clamp(min=floor)


def offpolicy_loss(
    model: PokePolicy,
    target_model: PokePolicy,
    batch: dict[str, torch.Tensor],
    cfg: OffPolicyConfig,
    update_norm: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute joint distributional critic + advantage-filtered offline BC + online Q-max actor loss."""
    assert model.critics is not None and model.adv_norm is not None
    out = model.forward_with_q(batch, critic_trunk_grad=cfg.critic_trunk_grad)
    action = batch["action"]
    valid = batch["valid"].bool()
    act_mask = batch["action_mask"].bool()
    labelled = action >= 0

    with torch.no_grad():
        t_out = target_model.forward_with_q(batch)
        pi_t = torch.softmax(t_out.logits.float().masked_fill(~act_mask, -1e9), dim=-1)
        c_n = t_out.q_vals.shape[2]
        reduction = cfg.target_q_reduction
        if reduction == "auto":
            reduction = "subset_min" if cfg.online_coeff > 0.0 else "mean"
        if reduction == "min" or (reduction == "subset_min" and (not model.training or c_n <= 2)):
            q_t = t_out.q_vals.min(dim=2).values
        elif reduction == "subset_min" and c_n > 2:
            sub_idx = torch.randperm(c_n, device=t_out.q_vals.device)[:2]
            q_t = t_out.q_vals.index_select(2, sub_idx).min(dim=2).values
        else:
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

    # 1. Distributional two-hot critic loss on taken actions.
    critic_mask = labelled & td_valid
    critic_loss, q_mae = two_hot_critic_loss(model, out.q_logits, action, td_targets, critic_mask)

    # 2. Offline advantage-filtered BC loss.
    logits_f = out.logits.float()
    pi_cur = torch.softmax(logits_f, dim=-1)
    log_pi_cur = torch.log_softmax(logits_f, dim=-1)

    with torch.no_grad():
        q_mean = out.q_vals.detach().mean(dim=2)  # [B, T, 13]
        v_cur = (pi_cur.detach() * q_mean).masked_fill(~act_mask, 0.0).sum(-1)  # [B, T]
        q_taken = q_mean.gather(-1, action.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        adv_all = q_taken - v_cur

    if bool(labelled.any()):
        with torch.no_grad():
            adv_lab = adv_all[labelled]
            if update_norm and model.training:
                model.adv_norm.update(adv_lab)
            w = advantage_weights(adv_lab, model.adv_norm, cfg)
            pos_frac = float((adv_lab > 0.0).float().mean().item())
            w_mean = float(w.mean().item())
        ce_vec = F.cross_entropy(logits_f[labelled], action[labelled], reduction="none")
        offline_loss = (w * ce_vec).mean()
        bc_anchor_loss = ce_vec.mean()
        raw_ce = float(bc_anchor_loss.detach().item())
        acc = float((logits_f[labelled].argmax(-1) == action[labelled]).float().mean().item())
    else:
        offline_loss = logits_f.sum() * 0.0
        bc_anchor_loss = logits_f.sum() * 0.0
        raw_ce = 0.0
        acc = 0.0
        pos_frac = 0.0
        w_mean = 0.0

    # 3. Online conservative critic maximization + entropy bonus.
    if bool(valid.any()) and (cfg.online_coeff > 0.0 or cfg.entropy_coeff > 0.0):
        q_cons = out.q_vals.detach().min(dim=2).values  # [B, T, 13]
        q_adv = q_cons - v_cur.detach().unsqueeze(-1)
        if cfg.online_scale == "returns":
            q_adv_norm = q_adv / returns_scale(td_targets, td_valid, cfg)
        elif cfg.online_scale == "advantage":
            q_adv_norm = model.adv_norm.normalize(q_adv)
        else:
            raise ValueError(f"unknown online_scale {cfg.online_scale!r}")
        online_loss = -(pi_cur * q_adv_norm).masked_fill(~act_mask, 0.0).sum(-1)[valid].mean()
        entropy = -(pi_cur * log_pi_cur).masked_fill(~act_mask, 0.0).sum(-1)[valid].mean()
    else:
        online_loss = logits_f.sum() * 0.0
        entropy = logits_f.sum() * 0.0

    # 4. Auxiliary scalar P(win) BCE head (keeps search value_head calibrated).
    if bool(valid.any()) and cfg.value_bce_weight > 0.0:
        won = batch["won"].unsqueeze(1).expand_as(valid)
        value_bce = F.binary_cross_entropy_with_logits(out.value[valid].float(), won[valid])
    else:
        value_bce = out.value.sum() * 0.0

    loss = (
        cfg.critic_weight * critic_loss
        + cfg.offline_coeff * offline_loss
        + cfg.bc_anchor_coeff * bc_anchor_loss
        + cfg.online_coeff * online_loss
        - cfg.entropy_coeff * entropy
        + cfg.value_bce_weight * value_bce
    )
    stats = {
        "loss": float(loss.item()),
        "critic_ce": float(critic_loss.item()),
        "q_mae": q_mae,
        "offline_loss": float(offline_loss.item()),
        "online_loss": float(online_loss.item()),
        "raw_ce": raw_ce,
        "acc": acc,
        "entropy": float(entropy.item()),
        "value_bce": float(value_bce.item()),
        "adv_pos_frac": pos_frac,
        "adv_w_mean": w_mean,
        "adv_scale": float(model.adv_norm.scale().item()),
        "n": int(labelled.sum().item()),
    }
    return loss, stats


def _infinite_shard_batches(
    paths: Sequence[Path],
    batch_size: int,
    length: int,
    rng: random.Random,
    min_rating: int = 0,
) -> Iterator[dict[str, np.ndarray]]:
    paths_list = list(paths)
    assert paths_list, "empty shard list"
    while True:
        rng.shuffle(paths_list)
        for p in paths_list:
            shard = Shard.load(p)
            trajs = select_trajectories(shard, min_rating=min_rating)
            if len(trajs) == 0:
                continue
            wins = windows(shard, trajs, length, rng)
            if not wins:
                continue
            rng.shuffle(wins)
            for i in range(0, len(wins), batch_size):
                sub = wins[i : i + batch_size]
                if len(sub) < batch_size:
                    if len(wins) >= batch_size:
                        continue
                    # Tiny smoke-test shard smaller than batch_size: wrap cleanly.
                    sub = [wins[j % len(wins)] for j in range(batch_size)]
                yield batch_windows(shard, sub, length)


def iterate_mixed_batches(
    human_shards: Sequence[Path],
    buffer_shards: Sequence[Path],
    batch_size: int,
    length: int,
    rng: random.Random,
    human_frac: float = 0.30,
    human_min_rating: int = 0,
) -> Iterator[dict[str, np.ndarray]]:
    """Yield mixed batches of size `batch_size` combining human replays and self-play buffer."""
    has_h = len(human_shards) > 0
    has_b = len(buffer_shards) > 0
    assert has_h or has_b, "need at least one human or buffer shard"
    if not has_b or human_frac >= 1.0:
        yield from _infinite_shard_batches(human_shards, batch_size, length, rng, human_min_rating)
        return
    if not has_h or human_frac <= 0.0:
        yield from _infinite_shard_batches(buffer_shards, batch_size, length, rng, 0)
        return

    n_h = max(1, min(batch_size - 1, int(round(batch_size * human_frac))))
    n_b = batch_size - n_h
    h_it = _infinite_shard_batches(human_shards, n_h, length, rng, human_min_rating)
    b_it = _infinite_shard_batches(buffer_shards, n_b, length, rng, 0)
    while True:
        bh = next(h_it)
        bb = next(b_it)
        merged = {k: np.concatenate([bh[k], bb[k]], axis=0) for k in bh if k in bb}
        yield merged


def _slice_batch(batch: dict[str, np.ndarray], lo: int, hi: int) -> dict[str, np.ndarray]:
    return {k: v[lo:hi] for k, v in batch.items()}


def _load_or_upgrade_model(
    init_ckpt: Path, device: torch.device, num_critics: int = 4, num_bins: int = 96
) -> tuple[PokePolicy, Any, dict[str, Any]]:
    model, encoder, meta = load_policy(init_ckpt, device)
    if model.critics is None:
        # Attach fresh distributional critics onto a legacy checkpoint if requested.
        old_cfg = model.cfg.to_dict()
        old_cfg["num_critics"] = max(1, num_critics)
        old_cfg["num_bins"] = num_bins
        new_cfg = PolicyConfig.from_dict(old_cfg)
        upgraded = PokePolicy(encoder, new_cfg).to(device)
        upgraded.load_state_dict(model.state_dict(), strict=False)
        model = upgraded
    return model, encoder, meta


@torch.no_grad()
def evaluate_offpolicy(
    model: PokePolicy,
    target_model: PokePolicy,
    val_shards: Sequence[Path],
    cfg: OffPolicyConfig,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    target_model.eval()
    totals: dict[str, float] = {}
    weight = 0
    rng = random.Random(1234)
    eval_bs = cfg.micro_batch if cfg.micro_batch > 0 else cfg.batch_size
    for i, batch in enumerate(iterate_batches(val_shards, eval_bs, cfg.window, rng)):
        if i >= cfg.val_batches:
            break
        tb = to_device(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16 and device.type == "cuda"):
            _, st = offpolicy_loss(model, target_model, tb, cfg, update_norm=False)
        n = max(1, st.pop("n"))
        for k, v in st.items():
            if not math.isnan(v):
                totals[k] = totals.get(k, 0.0) + v * n
        weight += n
    model.train()
    return {k: v / max(weight, 1) for k, v in totals.items()}


def set_critics_only(model: PokePolicy, on: bool) -> None:
    """Critic warm-up: freeze everything except the critics (`on`), or unfreeze it all."""
    for n, p in model.named_parameters():
        p.requires_grad_(not on or n.startswith("critics."))


def clip_grads(model: PokePolicy, cfg: OffPolicyConfig) -> None:
    """Clip gradients. When the critics' pull on the shared layers is scaled, they are clipped on
    their own, so large critic gradients don't shrink the policy's step."""
    if cfg.critic_trunk_grad == 1.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        return
    heads = list(model.critics.parameters())
    ids = {id(p) for p in heads}
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if id(p) not in ids], cfg.grad_clip)
    torch.nn.utils.clip_grad_norm_(heads, cfg.grad_clip)


def train_offpolicy(
    init_ckpt: Path,
    human_shards: Sequence[Path],
    buffer_shards: Sequence[Path],
    val_shards: Sequence[Path],
    out_dir: Path,
    cfg: OffPolicyConfig = OffPolicyConfig(),
    device: str | None = None,
    resume: bool = True,
) -> Path:
    """Run off-policy AMAGO/AWR RL training from `init_ckpt`, saving checkpoints to `out_dir`."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    model, encoder, init_meta = _load_or_upgrade_model(init_ckpt, dev)
    target_model = copy.deepcopy(model).to(dev).eval()
    ema_model = copy.deepcopy(model).to(dev).eval()
    for p in target_model.parameters():
        p.requires_grad_(False)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    end = cfg.critic_warmup + cfg.total_steps

    def lr_lambda(s: int) -> float:
        if s < cfg.critic_warmup:
            return 1.0
        s -= cfg.critic_warmup
        if s < cfg.warmup:
            return float(s + 1) / float(max(1, cfg.warmup))
        prog = min(1.0, float(s - cfg.warmup) / float(max(1, cfg.total_steps - cfg.warmup)))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
        min_ratio = cfg.min_lr / max(cfg.lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cos_f

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    start_step = 0
    best_val = math.inf
    history: list[dict[str, Any]] = []
    state_path = out_dir / "state.pt"
    if resume and state_path.exists():
        st_ck = torch.load(state_path, map_location=dev, weights_only=False)
        model.load_state_dict(st_ck["model"])
        target_model.load_state_dict(st_ck["target_model"])
        ema_model.load_state_dict(st_ck["ema_model"])
        opt.load_state_dict(st_ck["opt"])
        sched.load_state_dict(st_ck["sched"])
        start_step = int(st_ck["step"])
        best_val = float(st_ck.get("best_val", math.inf))
        history = list(st_ck.get("history", []))
        print(f"resumed off-policy RL at step {start_step}/{end}", flush=True)

    print(
        f"offpolicy model: {n_params(model) / 1e6:.2f}M params on {dev} "
        f"(human={len(human_shards)} shards, buffer={len(buffer_shards)} shards, human_frac={cfg.human_frac:.2f})",
        flush=True,
    )

    meta_base: dict[str, Any] = {
        "belief": init_meta.get("belief", encoder.belief is not None),
        "features": True,
        "train": {"window": cfg.window},
        "offpolicy": asdict(cfg),
        "init_ckpt": str(init_ckpt),
    }

    mb = cfg.micro_batch if cfg.micro_batch > 0 else cfg.batch_size
    batch_iter = iterate_mixed_batches(
        human_shards,
        buffer_shards,
        cfg.batch_size,
        cfg.window,
        rng,
        human_frac=cfg.human_frac,
        human_min_rating=cfg.human_min_rating,
    )

    run: dict[str, float] = {}
    t0 = time.time()
    model.train()

    for step in range(start_step + 1, end + 1):
        warming = step <= cfg.critic_warmup
        if step == start_step + 1 or step == cfg.critic_warmup + 1:
            set_critics_only(model, warming)
            run.clear()
            if cfg.critic_warmup:
                print("critic warm-up: everything else frozen" if warming else "warm-up over: training everything", flush=True)
        batch = next(batch_iter)
        opt.zero_grad(set_to_none=True)
        n_chunks = max(1, math.ceil(cfg.batch_size / mb))
        agg_st: dict[str, float] = {}
        for ci in range(n_chunks):
            sub = _slice_batch(batch, ci * mb, min(cfg.batch_size, (ci + 1) * mb))
            if len(sub["won"]) == 0:
                continue
            tb = to_device(sub, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cfg.bf16 and dev.type == "cuda"):
                loss, st = offpolicy_loss(model, target_model, tb, cfg, update_norm=True)
            (loss / n_chunks).backward()
            for k, v in st.items():
                if not math.isnan(v):
                    agg_st[k] = agg_st.get(k, 0.0) + v / n_chunks

        clip_grads(model, cfg)
        opt.step()
        sched.step()
        ema_update(target_model, model, 1.0 - cfg.target_tau)
        if cfg.ema_decay > 0.0:
            ema_update(ema_model, model, cfg.ema_decay)

        for k, v in agg_st.items():
            run[k] = 0.95 * run.get(k, v) + 0.05 * v

        if step % cfg.log_every == 0 or step == end:
            print(
                f"step {step}/{end}  loss {run.get('loss', 0.0):.3f}  "
                f"critic_ce {run.get('critic_ce', 0.0):.3f}  q_mae {run.get('q_mae', 0.0):.1f}  "
                f"raw_ce {run.get('raw_ce', 0.0):.3f}  acc {run.get('acc', 0.0):.3f}  "
                f"ent {run.get('entropy', 0.0):.3f}  vbce {run.get('value_bce', 0.0):.3f}  "
                f"adv+ {run.get('adv_pos_frac', 0.0):.2f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s",
                flush=True,
            )

        if val_shards and (step % cfg.eval_every == 0 or step == end):
            eval_net = ema_model if cfg.ema_decay > 0.0 else model
            ev = evaluate_offpolicy(eval_net, target_model, val_shards, cfg, dev)
            history.append({"step": step, **ev})
            print("  val: " + "  ".join(f"{k} {v:.3f}" for k, v in ev.items()), flush=True)
            score = ev.get("critic_ce", 0.0) + ev.get("raw_ce", 0.0)
            if score < best_val:
                best_val = score
                save_checkpoint(out_dir / "best.pt", eval_net, {**meta_base, "step": step, "val": ev})

        if step % cfg.save_every == 0 or step == end:
            eval_net = ema_model if cfg.ema_decay > 0.0 else model
            save_checkpoint(out_dir / "last.pt", model, {**meta_base, "step": step})
            save_checkpoint(out_dir / "ema.pt", eval_net, {**meta_base, "step": step})
            save_checkpoint(snap_dir / f"step{step:06d}.pt", eval_net, {**meta_base, "step": step})
            tmp_state = out_dir / ".state.pt.tmp"
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "target_model": target_model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "best_val": best_val,
                    "history": history,
                },
                tmp_state,
            )
            tmp_state.replace(state_path)
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    if not (out_dir / "best.pt").exists():
        eval_net = ema_model if cfg.ema_decay > 0.0 else model
        save_checkpoint(out_dir / "best.pt", eval_net, {**meta_base, "step": cfg.total_steps})
    return out_dir / "best.pt"
