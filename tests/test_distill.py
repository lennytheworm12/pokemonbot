"""End-to-end CPU tests for batched Search-v2 distillation (`collect` -> `label` -> `train`)."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pokebot.agents.heuristic import HeuristicBeliefAgent  # noqa: E402
from pokebot.agents.learned import PolicyAgent  # noqa: E402
from pokebot.imitation.train import make_encoder, save_checkpoint  # noqa: E402
from pokebot.model.embed import EmbedConfig  # noqa: E402
from pokebot.model.policy import PolicyConfig, PokePolicy  # noqa: E402
from pokebot.search import (  # noqa: E402
    CollectConfig,
    DistillTrainConfig,
    LabelConfig,
    SearchConfig,
    SearchPosition,
    collect_positions,
    distill_train,
    label_positions,
    label_positions_chunked,
)
from pokebot.search.distill import _sharpen_targets, load_labeled_shards  # noqa: E402
from pokebot.sim import BattleSpec, WorkerPool, play_battles  # noqa: E402
from pokebot.sim.worker import SIM_DIR  # noqa: E402
from pokebot.teams import TEAMS_DIR, load_dir  # noqa: E402

needs_node = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM_DIR / "node_modules" / "@pkmn" / "sim").exists(),
    reason="needs Node and `npm install` in sim/",
)

SMALL = PolicyConfig(
    embed=EmbedConfig(d_model=32, species_dim=16, move_dim=16, item_dim=8, ability_dim=8),
    entity_layers=1,
    history_layers=1,
    heads=4,
)


@needs_node
def test_distill_end_to_end_cpu(tmp_path: Path) -> None:
    torch.manual_seed(0)
    enc = make_encoder(belief=True)
    model = PokePolicy(enc, SMALL)
    init_ckpt = tmp_path / "init.pt"
    out_ckpt = tmp_path / "distilled.pt"
    save_checkpoint(init_ckpt, model, {"belief": True, "features": True, "train": {"window": 8}})

    positions = collect_positions(
        init_ckpt,
        TEAMS_DIR / "gen9ou",
        CollectConfig(games=2, max_prior_prob=1.0, max_per_battle=4, workers=1, per_worker=2),
        device="cpu",
    )
    assert len(positions) > 0

    labeled = label_positions(
        positions,
        init_ckpt,
        SearchConfig(
            depth=2,
            max_worlds=2,
            max_our_actions=3,
            max_opp_actions=3,
            d2_max_nodes=4,
            solver_iters=40,
        ),
        LabelConfig(batch_size=4, rust_threads=2),
        device="cpu",
    )
    assert len(labeled) == len(positions)
    for lp in labeled:
        assert 0.0 <= lp.v_search <= 1.0
        assert abs(float(lp.pi_search.sum()) - 1.0) < 1e-4
        assert np.all(lp.pi_search[~lp.action_mask] == 0.0)

    metrics = distill_train(
        init_ckpt,
        labeled,
        out_ckpt,
        DistillTrainConfig(epochs=3, batch_size=4, ema_decay=0.9),
        device="cpu",
    )
    assert out_ckpt.exists()
    assert all(np.isfinite(float(v)) for v in metrics.values())

    agent = PolicyAgent.from_checkpoint(str(out_ckpt), device="cpu")
    teams = load_dir(TEAMS_DIR / "gen9ou").teams
    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams[:2]])]
        specs = [
            BattleSpec(0, packed[0], packed[1], seed=321, p1_agent="distill", p2_agent="opp"),
            BattleSpec(1, packed[1], packed[0], seed=322, p1_agent="distill", p2_agent="opp"),
        ]
        results = play_battles(specs, {"distill": agent, "opp": HeuristicBeliefAgent()}, pool, per_worker=1)
    assert len(results) == 2
    assert all(r.turns >= 1 for r in results)


@needs_node
def test_distill_resilient_chunked_and_opp_mix(tmp_path: Path) -> None:
    torch.manual_seed(1)
    enc = make_encoder(belief=True)
    model = PokePolicy(enc, SMALL)
    init_ckpt = tmp_path / "init.pt"
    save_checkpoint(init_ckpt, model, {"belief": True, "features": True, "train": {"window": 8}})

    positions = collect_positions(
        init_ckpt,
        TEAMS_DIR / "gen9ou",
        CollectConfig(
            games=2,
            max_prior_prob=1.0,
            max_per_battle=4,
            workers=1,
            per_worker=2,
            opp_mix=(("self", 0.5), ("heuristic_belief", 0.5)),
        ),
        device="cpu",
    )
    assert len(positions) >= 2

    bad_pos = SearchPosition(
        history_wire=positions[0].history_wire,
        prev_actions=positions[0].prev_actions,
        obs={},
        side=positions[0].side,
        turn=1,
        outcome=0.5,
    )
    mixed = [positions[0], bad_pos, positions[1]]
    stats: dict = {}
    labeled = label_positions(
        mixed,
        init_ckpt,
        SearchConfig(depth=1, max_worlds=2, max_our_actions=3, max_opp_actions=3, solver_iters=30),
        LabelConfig(batch_size=4, rust_threads=2),
        device="cpu",
        stats=stats,
    )
    assert len(labeled) == 2
    assert stats["dropped"] == 1
    assert stats["drop_reasons"].get("bad_obs") == 1

    shard_dir = tmp_path / "shards"
    sub = positions[:3]
    shards1, cstats1 = label_positions_chunked(
        sub,
        init_ckpt,
        shard_dir,
        SearchConfig(depth=1, max_worlds=2, max_our_actions=3, max_opp_actions=3, solver_iters=30),
        LabelConfig(batch_size=2, rust_threads=2),
        chunk_size=2,
        device="cpu",
        resume=True,
        progress=False,
    )
    assert len(shards1) == 2
    assert cstats1["resumed"] == 0
    assert cstats1["labeled"] == len(sub)

    shards2, cstats2 = label_positions_chunked(
        sub,
        init_ckpt,
        shard_dir,
        SearchConfig(depth=1, max_worlds=2, max_our_actions=3, max_opp_actions=3, solver_iters=30),
        LabelConfig(batch_size=2, rust_threads=2),
        chunk_size=2,
        device="cpu",
        resume=True,
        progress=False,
    )
    assert shards2 == shards1
    assert cstats2["resumed"] == 2
    assert cstats2["labeled"] == 0
    reloaded = load_labeled_shards(shards2)
    assert len(reloaded) == len(sub)


@needs_node
def test_distill_option2_features(tmp_path: Path) -> None:
    # 1. Target sharpening preserves uniform distributions and sharpens skewed ones cleanly.
    pi = torch.tensor([[0.5, 0.5, 0.0], [0.7, 0.2, 0.1]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    sharp = _sharpen_targets(pi, mask, 0.75)
    assert torch.allclose(sharp[0], pi[0], atol=1e-6)
    assert sharp[1, 0] > pi[1, 0] and sharp[1, 2] < pi[1, 2]
    assert torch.allclose(sharp.sum(-1), torch.ones(2), atol=1e-6)

    # 2. confident_keep_prob=1.0 still captures positions even when max_prior_prob=0.0.
    torch.manual_seed(2)
    enc = make_encoder(belief=True)
    model = PokePolicy(enc, SMALL)
    init_ckpt = tmp_path / "init.pt"
    out_ckpt = tmp_path / "opt2.pt"
    save_checkpoint(init_ckpt, model, {"belief": True, "features": True, "train": {"window": 8}})

    positions = collect_positions(
        init_ckpt,
        TEAMS_DIR / "gen9ou",
        CollectConfig(
            games=2,
            max_prior_prob=0.0,
            confident_keep_prob=1.0,
            max_per_battle=4,
            workers=1,
            per_worker=2,
        ),
        device="cpu",
    )
    assert len(positions) > 0

    shards, _ = label_positions_chunked(
        positions[:4],
        init_ckpt,
        tmp_path / "shards",
        SearchConfig(depth=1, max_worlds=2, max_our_actions=3, max_opp_actions=3, solver_iters=30),
        LabelConfig(batch_size=4, rust_threads=2),
        chunk_size=2,
        device="cpu",
        progress=False,
    )
    metrics = distill_train(
        init_ckpt,
        shards,
        out_ckpt,
        DistillTrainConfig(epochs=2, batch_size=2, value_blend=0.85, target_temp=0.75, ema_decay=0.9),
        device="cpu",
    )
    assert out_ckpt.exists()
    assert all(np.isfinite(float(v)) for v in metrics.values())


