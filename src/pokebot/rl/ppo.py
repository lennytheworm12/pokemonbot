"""The PPO update for the entity + history transformer policy.

Returns and advantages
    Reward is the battle's outcome (+1 win, -1 loss, 0 tie) on the last decision, plus optional
    potential-based shaping c * (gamma * phi(s') - phi(s)) with phi = material balance, which
    cannot change which policy is optimal and is annealed to 0 anyway. Advantages use GAE.
    The value head is the BC model's P(win) logit; as a value in [-1, 1] it is 2 * sigmoid - 1,
    and it is trained with BCE against (return + 1) / 2, so it keeps its BC meaning.

Recomputing a decision exactly as it was played
    At play time the agent looks at the last `window` step vectors of the battle (positions
    0..k). The update rebuilds exactly that window for every decision (a gather over the
    trajectory's step vectors), so with unchanged weights the new log-probability equals the
    recorded one and the PPO ratio starts at 1. Training BC-style on fixed chunks instead would
    give each decision a different history than it was played with. The network runs in eval
    mode (no dropout) for the same reason.

Loss per decision
    -min(ratio * A, clip(ratio) * A)            clipped policy objective
    + vf_coef * BCE(value, (G + 1) / 2)          value
    + beta * KL(pi || pi_BC)                     stay near the human prior early on (annealed)
    - ent_coef * entropy
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..model.policy import PokePolicy, STEP_KEYS
from .rollout import STATE_FIELDS, Trajectory


@dataclass
class PPOConfig:
    gamma: float = 1.0
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.003
    epochs: int = 3
    minibatch_steps: int = 4096   # decisions per gradient step (grouped by trajectory)
    micro_steps: int = 0          # >0: run each minibatch in pieces of this many decisions,
                                  # accumulating gradients (same result, less GPU memory)
    lr: float = 3e-5
    grad_clip: float = 1.0
    target_kl: float = 0.03       # stop the epoch loop early if the policy moved this far
    window: int = 32
    temperature: float = 0.5      # the RL policy is softmax(logits / T), in play and in the update
    value_peer_only: bool = False  # train value_head only on peer (self / past) games


def returns_and_advantages(traj: Trajectory, cfg: PPOConfig, shaping: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """GAE over one trajectory. Values are mapped from logits to [-1, 1]."""
    T = len(traj)
    v = 2.0 / (1.0 + np.exp(-traj.value.astype(np.float64))) - 1.0
    r = np.zeros(T)
    r[-1] = traj.outcome
    if shaping:
        phi = traj.potential.astype(np.float64)
        phi_next = np.append(phi[1:], 0.0)  # phi(terminal) = 0 keeps shaping policy-invariant
        r += shaping * (cfg.gamma * phi_next - phi)
    adv = np.zeros(T)
    last = 0.0
    for t in reversed(range(T)):
        v_next = v[t + 1] if t + 1 < T else 0.0
        delta = r[t] + cfg.gamma * v_next - v[t]
        last = delta + cfg.gamma * cfg.lam * last
        adv[t] = last
    ret = adv + v
    return ret.astype(np.float32), adv.astype(np.float32)


def history_index(lengths: Sequence[int], window: int) -> tuple[np.ndarray, np.ndarray]:
    """For decisions laid out trajectory after trajectory, the flat indices of each one's
    play-time history window ([N, W], left-aligned, -1 = padding) and its last position."""
    idx, last = [], []
    start = 0
    for T in lengths:
        for t in range(T):
            lo = max(0, t - window + 1)
            row = list(range(start + lo, start + t + 1))
            last.append(len(row) - 1)
            idx.append(row + [-1] * (window - len(row)))
        start += T
    return np.asarray(idx, np.int64).reshape(-1, window), np.asarray(last, np.int64)


def evaluate_trajectories(model: PokePolicy, trajs: Sequence[Trajectory], window: int,
                          device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Masked logits [N,13], value logits [N] and action masks [N,13] for every decision of
    `trajs`, each scored with the same history it was played with."""
    lengths = [len(t) for t in trajs]
    flat = {k: torch.from_numpy(np.concatenate([t.states[k] for t in trajs])).to(device) for k in STATE_FIELDS}
    prev = torch.from_numpy(np.concatenate([t.prev for t in trajs])).to(device)
    step, tokens, moves = model.encode_steps({k: flat[k] for k in STEP_KEYS}, prev)
    idx, last = history_index(lengths, window)
    idx_t = torch.from_numpy(idx).to(device)
    valid = idx_t >= 0
    padded = torch.cat([step, step.new_zeros(1, step.shape[-1])])  # index -1 -> zero row
    x = padded[idx_t]
    h = model.run_history(x, valid)
    h_t = h[torch.arange(len(idx), device=device), torch.from_numpy(last).to(device)]
    logits = model.score(h_t, tokens, moves)
    mask = flat["action_mask"].bool()
    logits = logits.masked_fill(~mask, -1e9)
    value = model.value_head(h_t).squeeze(-1)
    return logits, value, mask


def _minibatches(trajs: Sequence[Trajectory], steps: int, rng: random.Random) -> list[list[int]]:
    order = list(range(len(trajs)))
    rng.shuffle(order)
    out, cur, n = [], [], 0
    for i in order:
        cur.append(i)
        n += len(trajs[i])
        if n >= steps:
            out.append(cur)
            cur, n = [], 0
    if cur:
        out.append(cur)
    return out


def _masked_kl(logp: torch.Tensor, logq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = logp.exp()
    return (p * (logp - logq)).masked_fill(~mask, 0.0).sum(-1)


def _chunks(lengths: Sequence[int], max_steps: int) -> list[list[int]]:
    """Split trajectories (by position) into consecutive groups of at most max_steps decisions
    (a trajectory is never split; a longer one gets a group of its own)."""
    out, cur, n = [], [], 0
    for j, T in enumerate(lengths):
        if cur and max_steps and n + T > max_steps:
            out.append(cur)
            cur, n = [], 0
        cur.append(j)
        n += T
    if cur:
        out.append(cur)
    return out


def ppo_update(model: PokePolicy, ref: PokePolicy | None, opt: torch.optim.Optimizer,
               trajs: Sequence[Trajectory], cfg: PPOConfig, device: torch.device, rng: random.Random,
               beta: float = 0.0, shaping: float = 0.0, train_policy: bool = True,
               peer_opponents: set[str] | None = None) -> dict[str, float]:
    """One PPO update over a batch of trajectories. With train_policy=False only the value
    head's loss is used (value warm-up).

    Each minibatch can be run in micro-batches of at most `cfg.micro_steps` decisions with
    gradients accumulated, to fit a small GPU. Losses are summed per decision and divided by
    the minibatch's totals, and advantages are normalised over the whole minibatch, so the
    gradient is the same as one pass over the minibatch (up to float rounding)."""
    gae = [returns_and_advantages(t, cfg, shaping) for t in trajs]
    stats: dict[str, list[float]] = {}
    model.eval()  # no dropout: log-probs must match the ones recorded at play time
    stop = False
    first = True
    filter_val = cfg.value_peer_only and peer_opponents is not None
    for epoch in range(cfg.epochs):
        for mb in _minibatches(trajs, cfg.minibatch_steps, rng):
            sub = [trajs[i] for i in mb]
            # Minibatch-wide totals, from the recorded action masks.
            choice_np = np.concatenate([t.states["action_mask"].sum(-1) > 1 for t in sub])
            adv_np = np.concatenate([gae[i][1] for i in mb])
            n_choice = int(choice_np.sum())
            is_peer_traj = [t.opponent in peer_opponents for t in sub] if filter_val else [True] * len(sub)
            n_val = sum(len(t) for t, keep in zip(sub, is_peer_traj) if keep)
            if not train_policy and n_val == 0:
                continue
            a_sel = adv_np[choice_np]
            a_mean = float(a_sel.mean()) if n_choice else 0.0
            a_std = float(a_sel.std(ddof=1)) if n_choice > 1 else 1.0
            opt.zero_grad(set_to_none=True)
            sums = {"pg": 0.0, "v": 0.0, "ent": 0.0, "kl_ref": 0.0, "akl": 0.0, "clip": 0.0, "ratio_dev": 0.0}
            targets, preds = [], []
            for chunk in _chunks([len(t) for t in sub], cfg.micro_steps):
                csub = [sub[j] for j in chunk]
                cmb = [mb[j] for j in chunk]
                ret = torch.from_numpy(np.concatenate([gae[i][0] for i in cmb])).to(device)
                adv = torch.from_numpy(np.concatenate([gae[i][1] for i in cmb])).to(device)
                act = torch.from_numpy(np.concatenate([t.action for t in csub])).to(device)
                old_logp = torch.from_numpy(np.concatenate([t.logp for t in csub])).to(device)
                logits, value, mask = evaluate_trajectories(model, csub, cfg.window, device)
                logp_all = torch.log_softmax(logits.float() / cfg.temperature, -1)
                logp = logp_all.gather(1, act[:, None]).squeeze(1)
                log_ratio = logp - old_logp
                ratio = log_ratio.exp()
                # Decisions with one legal action carry no policy signal.
                choice = mask.sum(-1) > 1
                zero = logits.new_zeros(())
                a = (adv[choice] - a_mean) / (a_std + 1e-8)
                r = ratio[choice]
                pg = -torch.min(r * a, r.clamp(1 - cfg.clip, 1 + cfg.clip) * a).sum() if a.numel() else zero
                target = ((ret + 1) / 2).clamp(0, 1)
                v_mask_np = np.concatenate([np.full(len(sub[j]), is_peer_traj[j], dtype=bool) for j in chunk])
                v_mask = torch.from_numpy(v_mask_np).to(device)
                vloss = (
                    F.binary_cross_entropy_with_logits(value.float()[v_mask], target[v_mask], reduction="sum")
                    if v_mask.any()
                    else zero
                )
                p_all = logp_all.exp()
                ent = -(p_all * logp_all).masked_fill(~mask, 0.0).sum(-1)[choice].sum() if choice.any() else zero
                kl_ref = zero
                if ref is not None and train_policy and beta > 0.0:
                    with torch.no_grad():
                        ref_logits, _, _ = evaluate_trajectories(ref, csub, cfg.window, device)
                        ref_logp = torch.log_softmax(ref_logits.float() / cfg.temperature, -1)
                    kl_ref = _masked_kl(logp_all, ref_logp, mask)[choice].sum() if choice.any() else zero
                nc = max(n_choice, 1)
                v_term = (cfg.vf_coef * vloss / n_val) if n_val > 0 else zero
                if train_policy:
                    loss = (pg + beta * kl_ref - cfg.ent_coef * ent) / nc + v_term
                else:
                    loss = v_term
                # A micro-batch can contribute nothing (e.g. value-only warm-up on a chunk with no
                # peer trajectories, or no choice decisions and no peer values): skip its backward.
                if loss.requires_grad:
                    loss.backward()
                with torch.no_grad():
                    sums["pg"] += pg.item()
                    sums["v"] += vloss.item()
                    sums["ent"] += ent.item()
                    sums["kl_ref"] += kl_ref.item()
                    sums["akl"] += ((ratio - 1) - log_ratio)[choice].sum().item()
                    sums["clip"] += ((r - 1).abs() > cfg.clip).float().sum().item()
                    sums["ratio_dev"] = max(sums["ratio_dev"], (ratio - 1).abs().max().item())
                    if v_mask.any():
                        targets.append(target[v_mask])
                        preds.append(torch.sigmoid(value.float()[v_mask]))
            if not train_policy:
                # Value warm-up must not move the policy: the trunk is shared, so only the
                # value head may learn here.
                for name, p in model.named_parameters():
                    if not name.startswith("value_head."):
                        p.grad = None
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            nc = max(n_choice, 1)
            approx_kl = sums["akl"] / nc
            if targets:
                with torch.no_grad():
                    tg, pr = torch.cat(targets), torch.cat(preds)
                    ev = (1 - torch.var(tg - pr) / (torch.var(tg) + 1e-8)).item() if tg.numel() > 1 else 0.0
                vbce = sums["v"] / n_val
            else:
                ev = math.nan
                vbce = math.nan
            for k, v in {"pg_loss": sums["pg"] / nc, "value_bce": vbce, "entropy": sums["ent"] / nc,
                         "kl_ref": sums["kl_ref"] / nc, "approx_kl": approx_kl, "clipfrac": sums["clip"] / nc,
                         "explained_var": ev, "grad_norm": float(gn),
                         # before any update the ratio must be exactly 1 (replay = play)
                         "ratio_dev_first": sums["ratio_dev"] if first else math.nan}.items():
                if not math.isnan(v):
                    stats.setdefault(k, []).append(v)
            first = False
            if train_policy and approx_kl > cfg.target_kl:
                stop = True
                break
        if stop:
            break
    out = {k: float(np.mean(v)) for k, v in stats.items()}
    out["epochs_done"] = epoch + 1
    out["early_stop"] = float(stop)
    return out
