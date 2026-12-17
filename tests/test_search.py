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
from pokebot.search.solver import solve_pikl_batch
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


def test_solve_pikl_batch_parity() -> None:
    rng = np.random.default_rng(7)
    mats = [rng.uniform(0.1, 0.9, size=sh) for sh in ((2, 3), (3, 2), (3, 3))]
    ours = [rng.dirichlet(np.ones(m.shape[0])) for m in mats]
    opps = [rng.dirichlet(np.ones(m.shape[1])) for m in mats]

    batched = solve_pikl_batch(mats, ours, opps, lam_me=0.05, lam_opp=0.08, iters=80)
    seq = np.array([
        solve_bayesian_game(
            world_weights=np.array([1.0]),
            payoffs=[m],
            opp_priors=[q],
            iters=80,
            our_prior=p,
            lam_me=0.05,
            lam_opp=0.08,
        ).value
        for m, p, q in zip(mats, ours, opps)
    ])
    assert batched.shape == (3,)
    assert np.allclose(batched, seq, atol=1e-6), (batched, seq)


def test_native_encoder_parity() -> None:

    import pokesim_native as ps

    pool_dir = TEAMS_DIR / "gen9ou"
    teams = load_dir(pool_dir).teams
    captured = []

    class CapturingHeuristic(HeuristicBeliefAgent):
        def choose(self, d, rng):
            if not d.is_team_preview and d.obs["turn"] >= 2 and len(captured) < 8:
                captured.append((d.obs, d.features))
            return super().choose(d, rng)

    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams[:2]])]
        assert all(packed)
        spec = BattleSpec(0, packed[0], packed[1], seed=77, p1_agent="cap", p2_agent="h")
        play_battles([spec], {"cap": CapturingHeuristic(), "h": HeuristicBeliefAgent()}, pool, per_worker=1)

    assert len(captured) >= 4
    enc = StateEncoder(belief=BeliefFeatures())
    native_enc = ps.NativeEncoder(json.dumps(enc.worker_spec()))
    calc = ps.FeatureCalc()
    rng_np = np.random.default_rng(123)

    for obs, _feat in captured:
        snap, mask = snapshot_from_obs(obs, opp_guesses=None)
        battle = ps.Battle.from_snapshot(json.dumps(snap))
        for revealed_only in (False, True):
            obs2_s, feat2_s = battle.extract_obs_and_features(
                obs["side"], calc, json.dumps(mask), revealed_only
            )
            obs2 = json.loads(obs2_s)
            feat2 = json.loads(feat2_s) if feat2_s is not None else None

            # Parity without belief bytes.
            e_py0 = enc.encode(obs2, feat2)
            raw0 = battle.encode_state(obs["side"], native_enc, calc, json.dumps(mask), revealed_only, None)
            e_rs0 = enc.decode_worker(raw0)
            for k in ("species", "items", "abilities", "moves", "action_mask", "belief"):
                assert np.array_equal(getattr(e_py0, k), getattr(e_rs0, k)), f"mismatch on {k}"
            for k in ("mon_feats", "move_feats", "global_feats"):
                assert np.allclose(getattr(e_py0, k), getattr(e_rs0, k), atol=1e-5), f"mismatch on {k}"

        # Parity with non-zero belief bytes carried from root obs.
        belief_arr = rng_np.random((6, enc.belief.dim), dtype=np.float32)
        obs2_b = dict(obs2)
        obs2_b_arr = enc.encode(obs2, feat2)
        obs2_b_arr.belief[:] = belief_arr
        raw_b = battle.encode_state(
            obs["side"], native_enc, calc, json.dumps(mask), True, belief_arr.tobytes()
        )
        e_rs_b = enc.decode_worker(raw_b)
        assert np.array_equal(e_rs_b.belief, obs2_b_arr.belief)


def test_revenge_switch_prefers_threat() -> None:
    import pokesim_native as ps

    snap = {
        "format_id": "gen9ou",
        "turn": 5,
        "seed": "1,2,3,4",
        "field": {},
        "sides": [
            {
                "name": "p1",
                "active_slot": 0,
                "pokemon": [
                    {
                        "species": "Gholdengo",
                        "item": "leftovers",
                        "ability": "goodasgold",
                        "moves": ["shadowball", "makeitrain", "nastyplot", "recover"],
                        "hp": 315,
                        "maxhp": 315,
                    },
                    {
                        "species": "Great Tusk",
                        "item": "leftovers",
                        "ability": "protosynthesis",
                        "moves": ["headlongrush", "icespinner", "rapidspin", "stealthrock"],
                        "hp": 371,
                        "maxhp": 371,
                    },
                ],
            },
            {
                "name": "p2",
                "active_slot": 0,
                "pokemon": [
                    {
                        "species": "Dragapult",
                        "item": "choicespecs",
                        "ability": "infiltrator",
                        "moves": ["shadowball", "dracometeor", "uturn", "flamethrower"],
                        "hp": 1,
                        "maxhp": 317,
                    },
                    {
                        "species": "Blissey",
                        "item": "heavydutyboots",
                        "ability": "naturalcure",
                        "moves": ["seismictoss", "softboiled", "thunderwave", "calmminD".lower()],
                        "hp": 651,
                        "maxhp": 651,
                    },
                    {
                        "species": "Cinderace",
                        "item": "heavydutyboots",
                        "ability": "libero",
                        "moves": ["pyroball", "uturn", "highjumpkick", "suckerpunch"],
                        "hp": 240,
                        "maxhp": 301,
                    },
                ],
            },
        ],
    }
    battle = ps.Battle.from_snapshot(json.dumps(snap))
    calc = ps.FeatureCalc()
    # Gholdengo (204 Spe) KOs 1-HP Dragapult using Shadow Ball after Dragapult moves,
    # or even if Dragapult moves first / uses uturn; let's force a clean KO with move 1 vs slow move 3.
    # Give Blissey 100% HP and Cinderace ~80% HP + faster OHKO Pyro Ball.
    battle.step_resolve("p1", "move 1", "move 2", 4, calc)
    obs_after = json.loads(battle.extract_obs("p1", None))
    opp_active = [m for m in obs_after["opp"]["team"] if m["active"]]
    assert len(opp_active) == 1
    assert opp_active[0]["species"] == "Cinderace", opp_active[0]


def test_depth2_search_end_to_end() -> None:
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
        config=SearchConfig(
            max_worlds=2,
            max_our_actions=4,
            max_opp_actions=4,
            luck_samples=1,
            depth=2,
            d2_our_actions=2,
            d2_opp_actions=2,
            d2_branch_ours=2,
            d2_branch_opps=2,
            d2_max_nodes=8,
            solver_iters=50,
        ),
    )
    agent = SearchAgent(engine)
    opp = HeuristicBeliefAgent()

    teams = load_dir(TEAMS_DIR / "gen9ou").teams
    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams[:2]])]
        specs = [
            BattleSpec(i, packed[i % 2], packed[(i + 1) % 2], seed=200 + i, p1_agent="search", p2_agent="opp")
            for i in range(4)
        ]
        results = play_battles(specs, {"search": agent, "opp": opp}, pool, per_worker=2)

    assert len(results) == 4
    assert all(r.turns >= 1 for r in results)
    assert agent.stats.decisions > 0
    assert agent.stats.total_leaves > 0
    assert agent.engine.memory == {}


def test_solve_pikl_batch_parity() -> None:
    rng = np.random.default_rng(7)
    mats = [rng.uniform(0.1, 0.9, size=sh) for sh in ((2, 3), (3, 2), (3, 3))]
    ours = [rng.dirichlet(np.ones(m.shape[0])) for m in mats]
    opps = [rng.dirichlet(np.ones(m.shape[1])) for m in mats]

    batched = solve_pikl_batch(mats, ours, opps, lam_me=0.05, lam_opp=0.08, iters=80)
    seq = np.array([
        solve_bayesian_game(
            world_weights=np.array([1.0]),
            payoffs=[m],
            opp_priors=[q],
            iters=80,
            our_prior=p,
            lam_me=0.05,
            lam_opp=0.08,
        ).value
        for m, p, q in zip(mats, ours, opps)
    ])
    assert batched.shape == (3,)
    assert np.allclose(batched, seq, atol=1e-6), (batched, seq)


def test_leaf_belief_patching() -> None:
    import pokesim_native as ps

    enc = StateEncoder(belief=BeliefFeatures())
    spec = enc.worker_spec()["belief"]
    item_slots = spec["item_slots"]
    tera_types = spec["tera_types"]
    move_roles = spec["move_roles"]
    other_col = len(item_slots)
    tera_off = len(item_slots) + 1
    role_off = tera_off + len(tera_types)
    p_scarf_col = role_off + len(move_roles) + 4

    snap = {
        "format_id": "gen9ou",
        "turn": 3,
        "seed": "1,2,3,4",
        "field": {},
        "sides": [
            {
                "name": "p1",
                "active_slot": 0,
                "pokemon": [
                    {
                        "species": "Blissey",
                        "item": "heavydutyboots",
                        "ability": "naturalcure",
                        "moves": ["seismictoss", "softboiled", "knockoff", "stealthrock"],
                        "hp": 651,
                        "maxhp": 651,
                    }
                ],
            },
            {
                "name": "p2",
                "active_slot": 0,
                "pokemon": [
                    {
                        "species": "Gholdengo",
                        "item": "choicescarf",
                        "ability": "goodasgold",
                        "tera_type": "Ghost",
                        "moves": ["shadowball", "recover", "nastyplot", "trick"],
                        "hp": 315,
                        "maxhp": 315,
                    }
                ],
            },
        ],
    }
    mask_scarf = {
        "revealed": [True],
        "revealed_moves": [["shadowball"]],
        "revealed_item": [True],
        "revealed_ability": [False],
        "revealed_tera": [True],
        "initial_item": ["choicescarf"],
        "initial_ability": [""],
        "revealed_tera_type": ["Ghost"],
    }
    # Simulate a Terastallized state so tera_type is active on the field as well.
    snap_tera = json.loads(json.dumps(snap))
    snap_tera["sides"][1]["pokemon"][0]["terastallized"] = "Ghost"

    native_enc = ps.NativeEncoder(json.dumps(enc.worker_spec()))
    calc = ps.FeatureCalc()
    belief_zero = np.zeros((6, enc.belief.dim), dtype=np.float32)

    b_scarf = ps.Battle.from_snapshot(json.dumps(snap_tera))
    raw_unpatched = b_scarf.encode_state(
        "p1", native_enc, calc, json.dumps(mask_scarf), True, belief_zero.tobytes(), False
    )
    e_unpatched = enc.decode_worker(raw_unpatched)
    assert np.array_equal(e_unpatched.belief, belief_zero)

    raw_patched = b_scarf.encode_state(
        "p1", native_enc, calc, json.dumps(mask_scarf), True, belief_zero.tobytes(), True
    )
    e_patched = enc.decode_worker(raw_patched)
    scarf_idx = item_slots.index("choicescarf")
    ghost_idx = tera_types.index("Ghost")
    assert e_patched.belief[0, scarf_idx] == pytest.approx(1.0)
    assert e_patched.belief[0, p_scarf_col] == pytest.approx(1.0)
    assert e_patched.belief[0, tera_off + ghost_idx] == pytest.approx(1.0)

    # Now run a live expand_grid step where Blissey uses Knock Off on Scarf Gholdengo,
    # while Gholdengo uses Recover + Terastallize Ghost from an unrevealed mask.
    belief_prior = np.zeros((6, enc.belief.dim), dtype=np.float32)
    belief_prior[0, scarf_idx] = 1.0
    belief_prior[0, p_scarf_col] = 1.0
    mask_hidden = {
        "revealed": [True],
        "revealed_moves": [[]],
        "revealed_item": [False],
        "revealed_ability": [False],
        "revealed_tera": [False],
        "initial_item": ["choicescarf"],
        "initial_ability": ["goodasgold"],
        "revealed_tera_type": [None],
    }
    b_live = ps.Battle.from_snapshot(json.dumps(snap))
    _ended, _win, _fs, _leaf_idx, raw_grid, _kept = b_live.expand_grid(
        "p1",
        ["move 3"],  # knockoff removes Gholdengo's Scarf -> item_gone
        ["move 2 terastallize"],  # recover + Ghost Tera
        ["1,2,3,4"],
        native_enc,
        calc,
        json.dumps(mask_hidden),
        belief_prior.tobytes(),
        4,
        False,
        True,
    )
    e_leaf = enc.decode_worker(raw_grid)
    rec_idx = next(i for i, ids in enumerate(move_roles) if "recover" in ids)
    assert e_leaf.belief[0, scarf_idx] == pytest.approx(0.0)
    assert e_leaf.belief[0, other_col] == pytest.approx(1.0)
    assert e_leaf.belief[0, p_scarf_col] == pytest.approx(0.0)
    assert e_leaf.belief[0, tera_off + ghost_idx] == pytest.approx(1.0)
    assert e_leaf.belief[0, role_off + rec_idx] == pytest.approx(1.0)


def test_expand_snapshots_parallel_parity() -> None:
    import pokesim_native as ps

    pool_dir = TEAMS_DIR / "gen9ou"
    teams = load_dir(pool_dir).teams
    captured = []

    class CapturingHeuristic(HeuristicBeliefAgent):
        def choose(self, d, rng):
            if not d.is_team_preview and not d.request.get("forceSwitch") and d.obs["turn"] >= 2:
                if len(captured) < 2:
                    captured.append((d.obs, d.belief))
            return super().choose(d, rng)

    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams[:2]])]
        assert all(packed)
        spec = BattleSpec(0, packed[0], packed[1], seed=88, p1_agent="cap", p2_agent="h")
        play_battles([spec], {"cap": CapturingHeuristic(), "h": HeuristicBeliefAgent()}, pool, per_worker=1)

    assert captured
    obs, _belief = captured[-1]
    snap, mask = snapshot_from_obs(obs, opp_guesses=None)
    snap_json = json.dumps(snap, separators=(",", ":"))
    mask_json = json.dumps(mask, separators=(",", ":"))
    side = obs["side"]

    enc = StateEncoder(belief=BeliefFeatures())
    native_enc = ps.NativeEncoder(json.dumps(enc.worker_spec()))
    calc = ps.FeatureCalc()
    belief_arr = np.full((6, enc.belief.dim), 0.125, dtype=np.float32)
    belief_bytes = belief_arr.tobytes()

    opp_side = "p2" if side == "p1" else "p1"
    b_seq = ps.Battle.from_snapshot(snap_json)
    req_me = json.loads(b_seq.extract_obs(side, None)).get("request") or {}
    req_opp = json.loads(b_seq.extract_obs(opp_side, None)).get("request") or {}

    def _first_choices(req: dict) -> list[str]:
        out: list[str] = []
        active = (req.get("active") or [None])[0]
        if active and not (req.get("forceSwitch") or [False])[0]:
            for idx, mv in enumerate(active.get("moves") or (), start=1):
                if not mv.get("disabled"):
                    out.append(f"move {idx}")
                    if len(out) == 2:
                        return out
        for idx, p in enumerate((req.get("side") or {}).get("pokemon") or (), start=1):
            if not p.get("active") and not str(p.get("condition", "")).startswith("0"):
                out.append(f"switch {idx}")
                if len(out) == 2:
                    break
        return out or ["move 1"]

    our_choices = _first_choices(req_me)
    opp_choices = _first_choices(req_opp)
    seeds = ["1,2,3,4", "2,3,4,5"]

    seq_res = b_seq.expand_grid(
        side, our_choices, opp_choices, seeds, native_enc, calc, mask_json, belief_bytes, 4, False, True
    )
    seq_ended, seq_win, seq_fs, seq_leaf_idx, seq_bytes, _kept = seq_res

    tasks = [
        (snap_json, [], side, our_choices, opp_choices, seeds, mask_json, belief_bytes, 4, True),
        (snap_json, [], side, our_choices, opp_choices, seeds, mask_json, belief_bytes, 4, True),
    ]
    par_res = ps.expand_snapshots_parallel(tasks, native_enc, 2)
    assert len(par_res) == 2
    for ended, win, my_fs, leaf_idx, py_bytes in par_res:
        assert ended == seq_ended
        assert win == seq_win
        assert my_fs == seq_fs
        assert leaf_idx == seq_leaf_idx
        assert py_bytes == seq_bytes


def test_illusion_duplicate_opp_team_snapshot() -> None:
    import pokesim_native as ps

    base_me = [
        {
            "species": "Blissey",
            "item": "heavydutyboots",
            "ability": "naturalcure",
            "moves": ["seismictoss", "softboiled", "flamethrower", "stealthrock"],
            "tera_type": "Water",
            "hp": 1.0,
            "hp_abs": 651,
            "maxhp": 651,
            "active": True,
            "fainted": False,
        },
        {
            "species": "Great Tusk",
            "item": "leftovers",
            "ability": "protosynthesis",
            "moves": ["headlongrush", "rapidspin", "icespinner", "knockoff"],
            "tera_type": "Steel",
            "hp": 1.0,
            "hp_abs": 371,
            "maxhp": 371,
            "active": False,
            "fainted": False,
        },
    ]
    req_me = {
        "active": [{
            "moves": [
                {"id": "seismictoss", "pp": 20, "disabled": False},
                {"id": "softboiled", "pp": 8, "disabled": False},
                {"id": "flamethrower", "pp": 15, "disabled": False},
                {"id": "stealthrock", "pp": 20, "disabled": False},
            ]
        }],
        "side": {
            "pokemon": [
                {"ident": "p1: Blissey", "details": "Blissey, L100", "condition": "651/651", "active": True},
                {"ident": "p1: Great Tusk", "details": "Great Tusk, L100", "condition": "371/371", "active": False},
            ]
        },
    }

    def _opp_mon(species: str, active: bool = False, hp: float = 1.0, moves: list[str] | None = None) -> dict:
        return {
            "species": species,
            "level": 100,
            "hp": hp,
            "status": None,
            "fainted": False,
            "active": active,
            "types": ["Ghost", "Steel"] if species == "Gholdengo" else ["Dark"],
            "tera": None,
            "item": None,
            "item_gone": False,
            "ability": None,
            "moves": moves if moves is not None else [],
            "boosts": {},
            "volatiles": [],
        }

    # Case 1: 7-entry Illusion team (> 6) with duplicate species -> trimmed cleanly to 6 keeping active.
    obs7 = {
        "turn": 4,
        "side": "p1",
        "request": req_me,
        "field": {},
        "me": {"conditions": {}, "team": base_me},
        "opp": {
            "conditions": {},
            "total": 6,
            "team": [
                _opp_mon("Gholdengo", active=True, hp=0.9, moves=["shadowball"]),
                _opp_mon("Gholdengo", active=False, hp=0.0, moves=[]),
                _opp_mon("Kingambit"),
                _opp_mon("Dragapult"),
                _opp_mon("Ting-Lu"),
                _opp_mon("Zamazenta"),
                _opp_mon("Zoroark-Hisui"),
            ],
        },
    }
    snap7, mask7 = snapshot_from_obs(obs7)
    assert len(snap7["sides"][1]["pokemon"]) == 6
    assert len(mask7["revealed"]) == 6
    assert snap7["sides"][1]["pokemon"][snap7["sides"][1]["active_slot"]]["species"] == "Gholdengo"

    enc = StateEncoder(belief=BeliefFeatures())
    native_enc = ps.NativeEncoder(json.dumps(enc.worker_spec()))
    calc = ps.FeatureCalc()
    b7 = ps.Battle.from_snapshot(json.dumps(snap7))
    ended, _w, _fs, _li, _bytes, _k = b7.expand_grid(
        "p1", ["move 3"], ["move 1"], ["1,2,3,4"], native_enc, calc, json.dumps(mask7), None, 4, False, False
    )
    assert len(ended) == 1

    # Case 2: 6-entry team with duplicate species -> distinct idents in Rust without collision.
    obs6 = json.loads(json.dumps(obs7))
    obs6["opp"]["team"] = obs7["opp"]["team"][:6]
    snap6, mask6 = snapshot_from_obs(obs6)
    assert len(snap6["sides"][1]["pokemon"]) == 6
    b6 = ps.Battle.from_snapshot(json.dumps(snap6))
    ended6, _w6, _fs6, _li6, _b6, _k6 = b6.expand_grid(
        "p1", ["move 3"], ["move 1"], ["1,2,3,4"], native_enc, calc, json.dumps(mask6), None, 4, False, False
    )
    assert len(ended6) == 1


def test_encore_choicelock_and_trapped_snapshot_choices() -> None:
    import pokesim_native as ps

    def _obs_with_vols(vols: list[str], disabled_slots: set[int]) -> dict:
        return {
            "turn": 6,
            "side": "p1",
            "request": {
                "active": [{
                    "trapped": False,
                    "moves": [
                        {"id": "seismictoss", "pp": 20, "disabled": 0 in disabled_slots},
                        {"id": "flamethrower", "pp": 15, "disabled": 1 in disabled_slots},
                        {"id": "softboiled", "pp": None if 2 not in disabled_slots else 0, "disabled": 2 in disabled_slots},
                        {"id": "stealthrock", "pp": 20, "disabled": 3 in disabled_slots},
                    ],
                }],
                "side": {
                    "pokemon": [
                        {"ident": "p1: Blissey", "details": "Blissey, L100", "condition": "651/651", "active": True},
                        {"ident": "p1: Great Tusk", "details": "Great Tusk, L100", "condition": "371/371", "active": False},
                    ]
                },
            },
            "field": {},
            "me": {
                "conditions": {},
                "team": [
                    {
                        "species": "Blissey",
                        "item": "choicescarf" if "choicelock" in vols else "heavydutyboots",
                        "ability": "naturalcure",
                        "moves": ["seismictoss", "flamethrower", "softboiled", "stealthrock"],
                        "tera_type": "Water",
                        "hp": 1.0,
                        "hp_abs": 651,
                        "maxhp": 651,
                        "active": True,
                        "fainted": False,
                        "volatiles": vols,
                    },
                    {
                        "species": "Great Tusk",
                        "item": "leftovers",
                        "ability": "protosynthesis",
                        "moves": ["headlongrush", "rapidspin", "icespinner", "knockoff"],
                        "tera_type": "Steel",
                        "hp": 1.0,
                        "hp_abs": 371,
                        "maxhp": 371,
                        "active": False,
                        "fainted": False,
                    },
                ],
            },
            "opp": {
                "conditions": {},
                "total": 1,
                "team": [{
                    "species": "Gholdengo",
                    "level": 100,
                    "hp": 1.0,
                    "status": None,
                    "fainted": False,
                    "active": True,
                    "types": ["Steel", "Ghost"],
                    "tera": None,
                    "item": "leftovers",
                    "item_gone": False,
                    "ability": "goodasgold",
                    "moves": ["shadowball"],
                    "boosts": {},
                    "volatiles": [],
                }],
            },
        }

    enc = StateEncoder(belief=BeliefFeatures())
    native_enc = ps.NativeEncoder(json.dumps(enc.worker_spec()))
    calc = ps.FeatureCalc()

    # Case A: multi-enabled encore + stale partiallytrapped when trapped=False -> all enabled moves & switch accepted.
    snap_a, mask_a = snapshot_from_obs(_obs_with_vols(["encore", "partiallytrapped"], {2, 3}))
    ba = ps.Battle.from_snapshot(json.dumps(snap_a))
    ended_a, *_ = ba.expand_grid(
        "p1", ["move 1", "move 2", "switch 2"], ["move 1"], ["1,2,3,4"], native_enc, calc, json.dumps(mask_a), None, 4, False, False
    )
    assert len(ended_a) == 3

    # Case B: choicelock with single enabled move -> move 1 & switch 2 accepted.
    snap_b, mask_b = snapshot_from_obs(_obs_with_vols(["choicelock"], {1, 2, 3}))
    bb = ps.Battle.from_snapshot(json.dumps(snap_b))
    ended_b, *_ = bb.expand_grid(
        "p1", ["move 1", "switch 2"], ["move 1"], ["1,2,3,4"], native_enc, calc, json.dumps(mask_b), None, 4, False, False
    )
    assert len(ended_b) == 2


