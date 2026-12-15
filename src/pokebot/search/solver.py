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


def _batch_pikl_br(
    avg_util: np.ndarray, lam: float, log_prior: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    x = np.where(mask, avg_util / lam + log_prior, -1e9)
    x -= np.max(x, axis=1, keepdims=True)
    ex = np.where(mask, np.exp(x), 0.0)
    return ex / np.sum(ex, axis=1, keepdims=True)


def solve_pikl_batch(
    payoffs: list[np.ndarray],
    our_priors: list[np.ndarray],
    opp_priors: list[np.ndarray],
    lam_me: float,
    lam_opp: float,
    iters: int = 80,
) -> np.ndarray:
    """Solve `K` independent single-world zero-sum piKL games in one vectorized NumPy loop,
    returning expected equilibrium values `[K]`."""
    k_n = len(payoffs)
    if k_n == 0:
        return np.empty(0, dtype=np.float64)
    assert 1 <= iters <= 1000, f"iters out of bounds: {iters}"
    if lam_me <= 0.0 or lam_opp <= 0.0:
        return np.array(
            [
                solve_bayesian_game(
                    world_weights=np.array([1.0], dtype=np.float64),
                    payoffs=[m],
                    opp_priors=[q],
                    iters=iters,
                    our_prior=p,
                    lam_me=lam_me,
                    lam_opp=lam_opp,
                ).value
                for m, p, q in zip(payoffs, our_priors, opp_priors)
            ],
            dtype=np.float64,
        )

    max_a = max(m.shape[0] for m in payoffs)
    max_b = max(m.shape[1] for m in payoffs)
    mats = np.zeros((k_n, max_a, max_b), dtype=np.float64)
    me_mask = np.zeros((k_n, max_a), dtype=bool)
    opp_mask = np.zeros((k_n, max_b), dtype=bool)
    pi_me = np.zeros((k_n, max_a), dtype=np.float64)
    pi_opp = np.zeros((k_n, max_b), dtype=np.float64)

    for idx, (m, p, q) in enumerate(zip(payoffs, our_priors, opp_priors)):
        ma = np.asarray(m, dtype=np.float64)
        a_k, b_k = ma.shape
        mats[idx, :a_k, :b_k] = ma
        me_mask[idx, :a_k] = True
        opp_mask[idx, :b_k] = True
        pi_me[idx, :a_k] = _normalize_or_uniform(np.asarray(p, dtype=np.float64))
        pi_opp[idx, :b_k] = _normalize_or_uniform(np.asarray(q, dtype=np.float64))

    log_me = np.where(me_mask, np.log(np.maximum(pi_me, 1e-12)), -1e9)
    log_opp = np.where(opp_mask, np.log(np.maximum(pi_opp, 1e-12)), -1e9)
    sigma = pi_me.copy()
    tau = pi_opp.copy()
    u_acc = np.zeros((k_n, max_a), dtype=np.float64)
    l_acc = np.zeros((k_n, max_b), dtype=np.float64)
    sigma_sum = np.zeros((k_n, max_a), dtype=np.float64)
    tau_sum = np.zeros((k_n, max_b), dtype=np.float64)
    total_weight = 0.0

    for t in range(1, iters + 1):
        u_our = np.einsum("kab,kb->ka", mats, tau)
        loss_opp = np.einsum("ka,kab->kb", sigma, mats)
        l_acc += loss_opp
        tau = _batch_pikl_br(-(l_acc / t), lam_opp, log_opp, opp_mask)
        u_acc += u_our
        sigma = _batch_pikl_br(u_acc / t, lam_me, log_me, me_mask)

        wt = float(t)
        sigma_sum += wt * sigma
        tau_sum += wt * tau
        total_weight += wt

    policy = sigma_sum / total_weight
    opp_policy = tau_sum / total_weight
    return np.einsum("ka,kab,kb->k", policy, mats, opp_policy)
