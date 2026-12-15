"""Tests for Bayesian simultaneous-move search, snapshot parity, and SearchAgent."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from pokebot.agents.heuristic import HeuristicAgent, HeuristicBeliefAgent
from pokebot.agents.search import SearchAgent
from pokebot.belief import BeliefFeatures
from pokebot.encoding import StateEncoder
from pokebot.model.embed import EmbedConfig
from pokebot.model.policy import PolicyConfig, PokePolicy
from pokebot.search import SearchConfig, SearchEngine, build_worlds, snapshot_from_obs, solve_bayesian_game
from pokebot.sim import BattleSpec, WorkerPool, play_battles
from pokebot.teams import TEAMS_DIR, load_dir


def test_solver_exact_games() -> None:
    # 1. Rock-Paper-Scissors: symmetric game -> ~1/3 each, value 0.5.
    rps = np.array([[0.5, 0.0, 1.0], [1.0, 0.5, 0.0], [0.0, 1.0, 0.5]])
    res = solve_bayesian_game(np.array([1.0]), [rps], prior_weight=0.0, iters=400)
    assert np.allclose(res.policy, [1 / 3, 1 / 3, 1 / 3], atol=0.03)
    assert abs(res.value - 0.5) < 0.02

    # 2. Matching Pennies -> 0.5 / 0.5.
    pennies = np.array([[1.0, 0.0], [0.0, 1.0]])
    res_p = solve_bayesian_game(np.array([1.0]), [pennies], prior_weight=0.0, iters=400)
    assert np.allclose(res_p.policy, [0.5, 0.5], atol=0.03)
    assert abs(res_p.value - 0.5) < 0.02

    # 3. Strict dominance -> row 0 gets ~100% mass.
    dom = np.array([[0.9, 0.8], [0.2, 0.1]])
    res_d = solve_bayesian_game(np.array([1.0]), [dom], prior_weight=0.0, iters=200)
    assert res_d.policy[0] > 0.99

    # 4. Bayesian hidden-set safe move test:
    # World 0 favors Action 0 (0.9 vs 0.65); World 1 favors Action 1 (0.9 vs 0.65).
    # Naive per-world optimization picks Action 0 or 1 (~0.45 avg), whereas joint Bayesian
    # solver identifies Action 2 (safe across hidden sets) at value 0.65.
    w0 = np.array([[0.90, 0.90], [0.00, 0.00], [0.65, 0.65]])
    w1 = np.array([[0.00, 0.00], [0.90, 0.90], [0.65, 0.65]])
    res_b = solve_bayesian_game(np.array([0.5, 0.5]), [w0, w1], prior_weight=0.0, iters=400)
    assert res_b.policy[2] > 0.95
    assert abs(res_b.value - 0.65) < 0.02

    # 5. Pure prior best-response (prior_weight=1.0).
    pay = np.array([[0.9, 0.1], [0.4, 0.6]])
    res_pr = solve_bayesian_game(
        np.array([1.0]),
        [pay],
        opp_priors=[np.array([0.1, 0.9])],
        prior_weight=1.0,
    )
    assert np.allclose(res_pr.policy, [0.0, 1.0])
    assert abs(res_pr.value - (0.4 * 0.1 + 0.6 * 0.9)) < 1e-9


def test_pikl_regularization() -> None:
    # 1. Small value-head noise (+0.02) must NOT override a strong policy prior (0.65 vs 0.03).
    pi_me = np.array([0.65, 0.32, 0.03])
    pi_opp = np.array([0.70, 0.25, 0.05])
    noisy_mat = np.array([
        [0.54, 0.55, 0.42],
        [0.50, 0.50, 0.44],
        [0.53, 0.53, 0.49],  # slightly higher worst-case column but tiny 0.03 prior
    ])
    res_noisy = solve_bayesian_game(
        np.array([1.0]), [noisy_mat], opp_priors=[pi_opp], our_prior=pi_me, lam_me=0.05, lam_opp=0.08, iters=200
    )
    assert int(np.argmax(res_noisy.policy)) == 0

    # 2. Genuine large blunder (-0.35 drop if opp counters, vs safe alternative) SHOULD override prior.
    blunder_mat = np.array([
        [0.20, 0.20, 0.15],  # prior favorite walks into a counter / KO
        [0.60, 0.60, 0.58],  # genuinely much higher value
        [0.45, 0.45, 0.45],
    ])
    res_blunder = solve_bayesian_game(
        np.array([1.0]), [blunder_mat], opp_priors=[pi_opp], our_prior=pi_me, lam_me=0.05, lam_opp=0.08, iters=200
    )
    assert int(np.argmax(res_blunder.policy)) == 1


def test_snapshot_obs_and_features_parity() -> None:
    import pokesim_native as ps

    pool_dir = TEAMS_DIR / "gen9ou"
    teams = load_dir(pool_dir).teams
    captured = []

    class CapturingHeuristic(HeuristicAgent):
        def choose(self, d, rng):
            if not d.is_team_preview and not d.request.get("forceSwitch") and d.obs["turn"] >= 2:
                if len(captured) < 4:
                    captured.append((d.obs, d.features))
            return super().choose(d, rng)

    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams[:2]])]
        assert all(packed)
        spec = BattleSpec(0, packed[0], packed[1], seed=42, p1_agent="cap", p2_agent="h")
        play_battles([spec], {"cap": CapturingHeuristic(), "h": HeuristicBeliefAgent()}, pool, per_worker=1)

    assert captured, "failed to capture mid-battle non-forceSwitch decision"
    obs, feat = captured[-1]
    snap, mask = snapshot_from_obs(obs, opp_guesses=None)
    battle = ps.Battle.from_snapshot(json.dumps(snap))
    calc = ps.FeatureCalc()
    obs2_s, feat2_s = battle.extract_obs_and_features(obs["side"], calc, json.dumps(mask), True)
    obs2 = json.loads(obs2_s)
    feat2 = json.loads(feat2_s)

    enc = StateEncoder(belief=BeliefFeatures())
    e1 = enc.encode(obs, feat)
    e2 = enc.encode(obs2, feat2)
    assert np.array_equal(e1.action_mask, e2.action_mask)
    assert np.array_equal(e1.species, e2.species)

    assert len(feat2["moves"]) == len(feat["moves"])
    for m1, m2 in zip(feat["moves"], feat2["moves"]):
        assert np.allclose(m1["dmg"], m2["dmg"], atol=1e-3), (m1, m2)
    assert abs(feat["opp_speed_est"] - feat2["opp_speed_est"]) < 1e-6


def test_search_agent_end_to_end() -> None:
    enc = StateEncoder(belief=BeliefFeatures())
    cfg = PolicyConfig(
        embed=EmbedConfig(d_model=32, species_dim=16, move_dim=16, item_dim=8, ability_dim=8),
        entity_layers=1,
        history_layers=1,
        heads=4,
    )
    model = PokePolicy(enc, cfg).eval()
    engine = SearchEngine(
        model=model,
        encoder=enc,
        window=16,
        device="cpu",
        config=SearchConfig(max_worlds=2, max_our_actions=4, max_opp_actions=3, luck_samples=1, solver_iters=50),
    )
    agent = SearchAgent(engine)
    opp = HeuristicBeliefAgent()

    teams = load_dir(TEAMS_DIR / "gen9ou").teams
    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams[:2]])]
        specs = [
            BattleSpec(i, packed[i % 2], packed[(i + 1) % 2], seed=100 + i, p1_agent="search", p2_agent="opp")
            for i in range(4)
        ]
        results = play_battles(specs, {"search": agent, "opp": opp}, pool, per_worker=2)

    assert len(results) == 4
    assert all(r.turns >= 1 for r in results)
    assert agent.stats.decisions > 0
    assert agent.stats.total_leaves > 0
    assert agent.engine.memory == {}
