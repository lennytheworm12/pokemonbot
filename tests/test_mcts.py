"""Tests for Rust wavefront SM-MCTS (`MctsPool`, `MctsSearchEngine`, `MctsSearchAgent`)."""
from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from pokebot.agents.heuristic import HeuristicAgent, HeuristicBeliefAgent
from pokebot.agents.search import MctsSearchAgent
from pokebot.belief import BeliefFeatures
from pokebot.encoding import StateEncoder
from pokebot.model.embed import EmbedConfig
from pokebot.model.policy import PolicyConfig, PokePolicy
from pokebot.search import MctsConfig, MctsSearchEngine
from pokebot.sim import BattleSpec, WorkerPool, play_battles
from pokebot.teams import TEAMS_DIR, load_dir


def _tiny_model(seed: int = 0) -> tuple[PokePolicy, StateEncoder]:
    torch.manual_seed(seed)
    enc = StateEncoder(belief=BeliefFeatures())
    cfg = PolicyConfig(
        embed=EmbedConfig(d_model=32, species_dim=16, move_dim=16, item_dim=8, ability_dim=8),
        entity_layers=1,
        history_layers=1,
        heads=4,
    )
    return PokePolicy(enc, cfg).eval(), enc


def _capture_decisions(n_target: int = 3):
    teams = load_dir(TEAMS_DIR / "gen9ou").teams
    captured = []

    class CapturingHeuristic(HeuristicAgent):
        needs_features = True
        needs_belief = True

        def choose(self, d, rng):
            if (
                not d.is_team_preview
                and not (d.request.get("forceSwitch") or [False])[0]
                and len(d.legal) >= 3
                and d.obs["turn"] >= 2
                and len(captured) < n_target
            ):
                captured.append(d)
            return super().choose(d, rng)

    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams[:3]])]
        assert all(packed)
        specs = [
            BattleSpec(0, packed[0], packed[1], seed=101, p1_agent="cap", p2_agent="h"),
            BattleSpec(1, packed[1], packed[2], seed=202, p1_agent="cap", p2_agent="h"),
        ]
        play_battles(specs, {"cap": CapturingHeuristic(), "h": HeuristicBeliefAgent()}, pool, per_worker=2)

    assert len(captured) >= n_target
    return captured[:n_target]


def test_mcts_determinism_and_thread_parity() -> None:
    model, enc = _tiny_model(seed=7)
    d = _capture_decisions(1)[0]

    cfg1 = MctsConfig(
        max_sims=96,
        wave_size=16,
        max_depth=4,
        max_worlds=3,
        max_our_actions=4,
        max_opp_actions=4,
        internal_our_actions=3,
        internal_opp_actions=3,
        chance_widen_2=6,
        chance_widen_3=14,
        solver_iters=80,
        rust_threads=1,
    )
    cfg4 = MctsConfig(**{**cfg1.__dict__, "rust_threads": 4})

    eng1a = MctsSearchEngine(model=model, encoder=enc, window=16, device="cpu", config=cfg1)
    eng1b = MctsSearchEngine(model=model, encoder=enc, window=16, device="cpu", config=cfg1)
    eng4 = MctsSearchEngine(model=model, encoder=enc, window=16, device="cpu", config=cfg4)
    try:
        r1a = eng1a.search_decision(d, random.Random(1234))
        r1b = eng1b.search_decision(d, random.Random(1234))
        r4 = eng4.search_decision(d, random.Random(1234))

        assert r1a.action == r1b.action == r4.action
        assert r1a.action in d.legal
        assert np.allclose(r1a.pi_root, r1b.pi_root, atol=1e-6)
        assert np.allclose(r1a.pi_root, r4.pi_root, atol=1e-5)
        assert abs(r1a.v_root - r1b.v_root) < 1e-6
        assert abs(r1a.v_root - r4.v_root) < 1e-5
        assert abs(float(r1a.pi_root.sum()) - 1.0) < 1e-5
        assert r1a.sims >= 48
        assert r1a.sims == r1b.sims == r4.sims
        assert r1a.nodes == r1b.nodes == r4.nodes
        assert r1a.max_depth >= 2
        assert eng1a.stats.step_errors == 0
        assert eng4.stats.step_errors == 0
    finally:
        eng1a.close()
        eng1b.close()
        eng4.close()


def test_mcts_deep_lookahead_and_chance_widening() -> None:
    model, enc = _tiny_model(seed=13)
    d = _capture_decisions(1)[0]

    # 1. Default equilibrium complete-subgame frontier mode (deep + root chance widening).
    cfg_f = MctsConfig(
        max_sims=240,
        wave_size=16,
        max_depth=5,
        max_worlds=2,
        max_our_actions=3,
        max_opp_actions=3,
        internal_our_actions=2,
        internal_opp_actions=2,
        deep_our_actions=2,
        deep_opp_actions=2,
        frontier_block=True,
        root_chance_samples=2,
        root_chance_min_reach=0.10,
        solver_iters=80,
        rust_threads=2,
    )
    eng_f = MctsSearchEngine(model=model, encoder=enc, window=16, device="cpu", config=cfg_f)
    try:
        res_f = eng_f.search_decision(d, random.Random(99))
        assert res_f.action in d.legal
        assert res_f.sims >= 100
        assert res_f.max_depth >= 3, f"expected depth >= 3, got {res_f.max_depth}"
        assert res_f.chance_widens > 0, "expected root chance widening in frontier mode"
        assert eng_f.stats.step_errors == 0
    finally:
        eng_f.close()

    # 2. PUCT mode with progressive widening.
    cfg_p = MctsConfig(
        max_sims=160,
        wave_size=16,
        max_depth=5,
        max_worlds=2,
        max_our_actions=3,
        max_opp_actions=3,
        internal_our_actions=2,
        internal_opp_actions=2,
        frontier_block=False,
        chance_widen_2=6,
        chance_widen_3=14,
        max_chance=3,
        solver_iters=80,
        rust_threads=2,
    )
    eng_p = MctsSearchEngine(model=model, encoder=enc, window=16, device="cpu", config=cfg_p)
    try:
        res_p = eng_p.search_decision(d, random.Random(99))
        assert res_p.action in d.legal
        assert res_p.sims >= 160
        assert res_p.max_depth >= 3, f"expected depth >= 3 in PUCT mode, got {res_p.max_depth}"
        assert res_p.chance_widens > 0, "expected progressive chance widening in PUCT mode"
        assert eng_p.stats.step_errors == 0
    finally:
        eng_p.close()


def test_mcts_label_search_positions() -> None:
    from pokebot.model.policy import NO_ACTION
    from pokebot.search.distill import SearchPosition, _encode_wire_fallback

    model, enc = _tiny_model(seed=21)
    decs = _capture_decisions(2)
    positions = [
        SearchPosition(
            history_wire=[_encode_wire_fallback(enc, d.obs, d.features)],
            prev_actions=[NO_ACTION],
            obs=d.obs,
            side=d.side,
            turn=int(d.obs.get("turn", 1)),
            outcome=1.0,
        )
        for d in decs
    ]
    cfg = MctsConfig(
        max_sims=64,
        wave_size=16,
        max_depth=3,
        max_worlds=2,
        max_our_actions=4,
        max_opp_actions=3,
        internal_our_actions=2,
        internal_opp_actions=2,
        solver_iters=50,
        rust_threads=2,
    )
    eng = MctsSearchEngine(model=model, encoder=enc, window=16, device="cpu", config=cfg)
    try:
        stats: dict = {}
        labeled = eng.label_search_positions(positions, random.Random(7), stats=stats)
        assert len(labeled) == 2
        assert stats["labeled"] == 2
        assert stats["dropped"] == 0
        for item in labeled:
            assert abs(float(item.pi_search.sum()) - 1.0) < 1e-4
            assert 0.0 <= item.v_search <= 1.0
            assert float(item.pi_search[~item.action_mask].sum()) == 0.0
    finally:
        eng.close()


def test_mcts_separate_opp_model_and_time_cap() -> None:
    model, enc = _tiny_model(seed=1)
    opp_model, opp_enc = _tiny_model(seed=2)
    d = _capture_decisions(1)[0]

    cfg = MctsConfig(
        max_sims=256,
        wave_size=16,
        max_depth=4,
        max_worlds=2,
        max_ms=1.0,  # stops after wave 1
        solver_iters=50,
        rust_threads=2,
    )
    eng = MctsSearchEngine(
        model=model,
        encoder=enc,
        opp_model=opp_model,
        opp_encoder=opp_enc,
        window=16,
        device="cpu",
        config=cfg,
    )
    try:
        res = eng.search_decision(d, random.Random(42))
        assert res.action in d.legal
        assert res.sims >= 1
        assert res.sims < 256  # time cap stopped early
        assert eng.stats.step_errors == 0
    finally:
        eng.close()


def test_mcts_batch_matches_sequential() -> None:
    model, enc = _tiny_model(seed=5)
    decs = _capture_decisions(2)
    # Give them distinct battle keys so history memory doesn't collide.
    cfg = MctsConfig(
        max_sims=32,
        wave_size=16,
        max_depth=3,
        max_worlds=2,
        max_our_actions=4,
        max_opp_actions=3,
        internal_our_actions=3,
        internal_opp_actions=3,
        solver_iters=60,
        rust_threads=2,
    )
    eng_seq = MctsSearchEngine(model=model, encoder=enc, window=16, device="cpu", config=cfg)
    eng_bat = MctsSearchEngine(model=model, encoder=enc, window=16, device="cpu", config=cfg)
    try:
        r_seq = [
            eng_seq.search_decision(decs[0], random.Random(10)),
            eng_seq.search_decision(decs[1], random.Random(20)),
        ]
        r_bat = eng_bat.search_batch(decs, [random.Random(10), random.Random(20)])
        assert len(r_bat) == 2
        for rs, rb in zip(r_seq, r_bat):
            assert rs.action == rb.action
            assert np.allclose(rs.pi_root, rb.pi_root, atol=1e-4)
            assert abs(rs.v_root - rb.v_root) < 1e-4
    finally:
        eng_seq.close()
        eng_bat.close()


def test_mcts_agent_end_to_end_batched_battles() -> None:
    model, enc = _tiny_model(seed=3)
    cfg = MctsConfig(
        max_sims=32,
        wave_size=16,
        max_depth=4,
        max_worlds=2,
        max_our_actions=4,
        max_opp_actions=3,
        internal_our_actions=3,
        internal_opp_actions=3,
        solver_iters=50,
        rust_threads=2,
    )
    eng = MctsSearchEngine(model=model, encoder=enc, window=16, device="cpu", config=cfg)
    agent = MctsSearchAgent(eng)
    opp = HeuristicBeliefAgent()

    teams = load_dir(TEAMS_DIR / "gen9ou").teams
    try:
        with WorkerPool(1) as pool:
            packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams[:3]])]
            assert all(packed)
            specs = [
                BattleSpec(0, packed[0], packed[1], seed=701, p1_agent="mcts", p2_agent="opp"),
                BattleSpec(1, packed[1], packed[2], seed=702, p1_agent="opp", p2_agent="mcts"),
                BattleSpec(2, packed[2], packed[0], seed=703, p1_agent="mcts", p2_agent="opp"),
                BattleSpec(3, packed[0], packed[2], seed=704, p1_agent="opp", p2_agent="mcts"),
            ]
            res = play_battles(specs, {"mcts": agent, "opp": opp}, pool, per_worker=4)
        assert len(res) == 4
        assert all(r.turns > 0 for r in res)
        assert agent.stats.decisions > 20
        assert agent.stats.searched_decisions > 10
        assert agent.stats.total_sims > 100
        assert agent.stats.avg_depth >= 1.5
        assert agent.stats.step_errors == 0
    finally:
        agent.close()
