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
    lr: float = 3e-5
    grad_clip: float = 1.0
    target_kl: float = 0.03       # stop the epoch loop early if the policy moved this far
    window: int = 32
    temperature: float = 0.5      # the RL policy is softmax(logits / T), in play and in the update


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


def ppo_update(model: PokePolicy, ref: PokePolicy | None, opt: torch.optim.Optimizer,
               trajs: Sequence[Trajectory], cfg: PPOConfig, device: torch.device, rng: random.Random,
               beta: float = 0.0, shaping: float = 0.0, train_policy: bool = True) -> dict[str, float]:
    """One PPO update over a batch of trajectories. With train_policy=False only the value
    head's loss is used (value warm-up)."""
    gae = [returns_and_advantages(t, cfg, shaping) for t in trajs]
    stats: dict[str, list[float]] = {}
    model.eval()  # no dropout: log-probs must match the ones recorded at play time
    stop = False
    first = True
    for epoch in range(cfg.epochs):
        for mb in _minibatches(trajs, cfg.minibatch_steps, rng):
            sub = [trajs[i] for i in mb]
            ret = torch.from_numpy(np.concatenate([gae[i][0] for i in mb])).to(device)
            adv = torch.from_numpy(np.concatenate([gae[i][1] for i in mb])).to(device)
            act = torch.from_numpy(np.concatenate([t.action for t in sub])).to(device)
            old_logp = torch.from_numpy(np.concatenate([t.logp for t in sub])).to(device)
            logits, value, mask = evaluate_trajectories(model, sub, cfg.window, device)
            logp_all = torch.log_softmax(logits.float() / cfg.temperature, -1)
            logp = logp_all.gather(1, act[:, None]).squeeze(1)
            log_ratio = logp - old_logp
            ratio = log_ratio.exp()
            # Decisions with one legal action carry no policy signal.
            choice = mask.sum(-1) > 1
            a = adv[choice]
            a = (a - a.mean()) / (a.std() + 1e-8) if a.numel() > 1 else a
            pg = -torch.min(ratio[choice] * a, ratio[choice].clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean() \
                if a.numel() else logits.new_zeros(())
            target = ((ret + 1) / 2).clamp(0, 1)
            vloss = F.binary_cross_entropy_with_logits(value.float(), target)
            p_all = logp_all.exp()
            ent = -(p_all * logp_all).masked_fill(~mask, 0.0).sum(-1)[choice].mean() if choice.any() else logits.new_zeros(())
            kl_ref = logits.new_zeros(())
            if ref is not None:
                with torch.no_grad():
                    ref_logits, _, _ = evaluate_trajectories(ref, sub, cfg.window, device)
                    ref_logp = torch.log_softmax(ref_logits.float() / cfg.temperature, -1)
                kl_ref = _masked_kl(logp_all, ref_logp, mask)[choice].mean() if choice.any() else kl_ref
            if train_policy:
                loss = pg + cfg.vf_coef * vloss + beta * kl_ref - cfg.ent_coef * ent
            else:
                loss = cfg.vf_coef * vloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not train_policy:
                # Value warm-up must not move the policy: the trunk is shared, so only the
                # value head may learn here.
                for name, p in model.named_parameters():
                    if not name.startswith("value_head."):
                        p.grad = None
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio)[choice].mean().item() if choice.any() else 0.0
                clipfrac = ((ratio[choice] - 1).abs() > cfg.clip).float().mean().item() if choice.any() else 0.0
                ev = 1 - torch.var(target - torch.sigmoid(value.float())) / (torch.var(target) + 1e-8)
            for k, v in {"pg_loss": pg.item(), "value_bce": vloss.item(), "entropy": ent.item(),
                         "kl_ref": kl_ref.item(), "approx_kl": approx_kl, "clipfrac": clipfrac,
                         "explained_var": ev.item(), "grad_norm": float(gn),
                         # before any update the ratio must be exactly 1 (replay = play)
                         "ratio_dev_first": (ratio - 1).abs().max().item() if first else math.nan}.items():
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
