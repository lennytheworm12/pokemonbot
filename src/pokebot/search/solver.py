"""Bayesian simultaneous-move normal-form game solver (Regret Matching+ and piKL)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SolveResult:
    policy: np.ndarray              # [A] equilibrium mixed strategy for us
    value: float                    # scalar expected win probability under equilibrium
    action_values: np.ndarray       # [A] expected value of each of our actions vs equilibrium opp
    opp_policies: list[np.ndarray]  # len W, each [B_w] opponent strategy in world w


def _normalize_or_uniform(vec: np.ndarray) -> np.ndarray:
    s = float(vec.sum())
    if s > 0.0 and np.isfinite(s):
        return vec / s
    return np.full(vec.shape, 1.0 / vec.shape[0], dtype=np.float64)


def _pikl_best_response(avg_util: np.ndarray, lam: float, log_prior: np.ndarray) -> np.ndarray:
    x = avg_util / lam + log_prior
    x -= float(np.max(x))
    ex = np.exp(x)
    return ex / float(np.sum(ex))


def solve_bayesian_game(
    world_weights: np.ndarray,
    payoffs: list[np.ndarray],
    opp_priors: list[np.ndarray] | None = None,
    prior_weight: float = 0.25,
    iters: int = 200,
    our_prior: np.ndarray | None = None,
    lam_me: float = 0.0,
    lam_opp: float = 0.0,
) -> SolveResult:
    """Solve a zero-sum Bayesian normal-form game over determinized worlds.

    When `lam_me > 0` or `lam_opp > 0`, runs Bayesian piKL (KL-regularized equilibrium
    anchored toward `our_prior` and `opp_priors`). When both are `0.0`, runs Regret Matching+
    with optional linear `prior_weight` anchoring for the opponent.
    """
    assert 1 <= iters <= 1000, f"iters out of bounds: {iters}"
    assert 0.0 <= prior_weight <= 1.0, f"prior_weight must be in [0, 1], got {prior_weight}"
    assert lam_me >= 0.0 and lam_opp >= 0.0, (lam_me, lam_opp)

    w_probs = np.asarray(world_weights, dtype=np.float64)
    n_worlds = len(payoffs)
    assert n_worlds >= 1 and w_probs.shape == (n_worlds,), (w_probs.shape, n_worlds)
    assert np.all(np.isfinite(w_probs)) and np.all(w_probs >= 0.0)
    w_probs = _normalize_or_uniform(w_probs)

    mats = [np.asarray(m, dtype=np.float64) for m in payoffs]
    n_ours = mats[0].shape[0]
    assert n_ours >= 1, "must have at least 1 action"
    for idx, m in enumerate(mats):
        assert m.ndim == 2 and m.shape[0] == n_ours and m.shape[1] >= 1, (idx, m.shape)
        assert np.all(np.isfinite(m)), f"non-finite payoff in world {idx}"

    if our_prior is not None:
        pi_a = np.asarray(our_prior, dtype=np.float64)
        assert pi_a.shape == (n_ours,) and np.all(np.isfinite(pi_a)) and np.all(pi_a >= 0.0)
        pi_me = _normalize_or_uniform(pi_a)
    else:
        pi_me = np.full(n_ours, 1.0 / n_ours, dtype=np.float64)

    if opp_priors is not None:
        assert len(opp_priors) == n_worlds
        priors = []
        for idx, q in enumerate(opp_priors):
            qa = np.asarray(q, dtype=np.float64)
            assert qa.shape == (mats[idx].shape[1],)
            assert np.all(np.isfinite(qa)) and np.all(qa >= 0.0)
            priors.append(_normalize_or_uniform(qa))
    else:
        priors = [np.full((m.shape[1],), 1.0 / m.shape[1], dtype=np.float64) for m in mats]

    use_pikl = lam_me > 0.0 or lam_opp > 0.0

    # Pure prior best-response shortcut when trivial or prior_weight == 1 without piKL.
    if n_ours == 1 or (not use_pikl and prior_weight >= 1.0):
        ev = np.zeros(n_ours, dtype=np.float64)
        for w, (m, q) in enumerate(zip(mats, priors)):
            ev += w_probs[w] * (m @ q)
        best = int(np.argmax(ev))
        pol = np.zeros(n_ours, dtype=np.float64)
        pol[best] = 1.0
        return SolveResult(policy=pol, value=float(ev[best]), action_values=ev, opp_policies=priors)

    r_our = np.zeros(n_ours, dtype=np.float64)
    r_opp = [np.zeros(m.shape[1], dtype=np.float64) for m in mats]
    sigma_sum = np.zeros(n_ours, dtype=np.float64)
    tau_sums = [np.zeros(m.shape[1], dtype=np.float64) for m in mats]

    if use_pikl:
        log_me = np.log(np.maximum(pi_me, 1e-12))
        log_opps = [np.log(np.maximum(q, 1e-12)) for q in priors]
        sigma = np.array(pi_me, copy=True)
        taus = [np.array(q, copy=True) for q in priors]
        u_acc = np.zeros(n_ours, dtype=np.float64)
        l_accs = [np.zeros(m.shape[1], dtype=np.float64) for m in mats]
        total_weight = 0.0

        for t in range(1, iters + 1):
            u_our = np.zeros(n_ours, dtype=np.float64)
            for w in range(n_worlds):
                u_our += w_probs[w] * (mats[w] @ taus[w])
                loss_opp = sigma @ mats[w]
                l_accs[w] += loss_opp
                if lam_opp > 0.0:
                    taus[w] = _pikl_best_response(-(l_accs[w] / t), lam_opp, log_opps[w])
                else:
                    v_w = float(taus[w] @ loss_opp)
                    r_opp[w] = np.maximum(0.0, r_opp[w] + (v_w - loss_opp))
                    taus[w] = (1.0 - prior_weight) * _normalize_or_uniform(r_opp[w]) + prior_weight * priors[w]

            u_acc += u_our
            if lam_me > 0.0:
                sigma = _pikl_best_response(u_acc / t, lam_me, log_me)
            else:
                v_our = float(sigma @ u_our)
                r_our = np.maximum(0.0, r_our + (u_our - v_our))
                sigma = _normalize_or_uniform(r_our)

            wt = float(t)
            sigma_sum += wt * sigma
            for w in range(n_worlds):
                tau_sums[w] += wt * taus[w]
            total_weight += wt
    else:
        sigma = np.full(n_ours, 1.0 / n_ours, dtype=np.float64)
        taus = [np.array(q, copy=True) for q in priors]
        total_weight = 0.0
        for t in range(iters):
            sigma = _normalize_or_uniform(r_our) if t > 0 else sigma
            for w in range(n_worlds):
                if t > 0:
                    tau_nash = _normalize_or_uniform(r_opp[w])
                    taus[w] = (1.0 - prior_weight) * tau_nash + prior_weight * priors[w]

            wt = float(t + 1)
            sigma_sum += wt * sigma
            for w in range(n_worlds):
                tau_sums[w] += wt * taus[w]
            total_weight += wt

            u_our = np.zeros(n_ours, dtype=np.float64)
            for w in range(n_worlds):
                u_our += w_probs[w] * (mats[w] @ taus[w])
                loss_opp = sigma @ mats[w]
                v_w = float(taus[w] @ loss_opp)
                r_opp[w] = np.maximum(0.0, r_opp[w] + (v_w - loss_opp))

            v_our = float(sigma @ u_our)
            r_our = np.maximum(0.0, r_our + (u_our - v_our))

    policy = _normalize_or_uniform(sigma_sum / total_weight)
    opp_policies = [_normalize_or_uniform(ts / total_weight) for ts in tau_sums]
    action_values = np.zeros(n_ours, dtype=np.float64)
    for w in range(n_worlds):
        action_values += w_probs[w] * (mats[w] @ opp_policies[w])
    value = float(policy @ action_values)
    return SolveResult(policy=policy, value=value, action_values=action_values, opp_policies=opp_policies)
