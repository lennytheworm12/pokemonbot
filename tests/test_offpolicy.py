"""Verification tests for net-v2: MultiCriticTwoHot, TD(n) targets, PokePolicyV2,
joint BC+Q warmup, off-policy AMAGO/AWR RL, buffer collection, and checkpoint compatibility."""
from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from pokebot.agents.heuristic import HeuristicAgent
from pokebot.agents.learned import PolicyAgent
from pokebot.belief import BeliefFeatures
from pokebot.encoding import StateEncoder
from pokebot.imitation.dataset import (
    SHAPED_REWARD_WIN,
    STATE_KEYS,
    _DTYPES,
    Shard,
    ShardWriter,
    batch_windows,
    compute_shaped_rewards,
)
from pokebot.imitation.train import TrainConfig, load_policy, save_checkpoint, to_device, train as train_bc
from pokebot.model.embed import EmbedConfig
from pokebot.model.policy import MultiCriticTwoHot, PokePolicy, PolicyConfig, n_params
from pokebot.rl.offpolicy import (
    OffPolicyConfig,
    advantage_weights,
    ema_update,
    offpolicy_loss,
    returns_scale,
    td_n_targets,
    train_offpolicy,
)
from pokebot.sim import BattleSpec, WorkerPool, play_battles
from pokebot.teams import TEAMS_DIR, load_dir


def _tiny_v2_cfg(num_critics: int = 4, num_bins: int = 96) -> PolicyConfig:
    return PolicyConfig(
        embed=EmbedConfig(d_model=32, species_dim=16, move_dim=16, item_dim=8, ability_dim=8, activation="gelu"),
        entity_layers=1,
        history_layers=1,
        heads=4,
        ff_mult=2,
        dropout=0.0,
        max_len=64,
        activation="gelu",
        num_critics=num_critics,
        num_bins=num_bins,
        v_min=-100.0,
        v_max=2100.0,
    )


def _synthetic_shard(out_dir: Path, encoder: StateEncoder, n_traj: int = 8, steps_per: int = 12,
                     include_reward: bool = True, prefix: str = "shard") -> Path:
    rng = np.random.default_rng(7)
    writer = ShardWriter(out_dir, prefix=prefix, per_shard=n_traj + 10)
    slices = encoder.mon.slices
    present_i = slices["present"].start
    fainted_i = slices["fainted"].start
    hp_i = slices["hp"].start

    for ti in range(n_traj):
        won = (ti % 2 == 0)
        mon_f32 = np.zeros((steps_per, 12, encoder.mon.dim), dtype=np.float32)
        mon_f32[:, :6, present_i] = 1.0
        mon_f32[:, 6:, present_i] = 1.0
        mon_f32[:, :6, hp_i] = 1.0
        mon_f32[:, 6:, hp_i] = np.linspace(1.0, 0.2 if won else 0.9, steps_per)[:, None]
        if won:
            mon_f32[steps_per // 2 :, 6, hp_i] = 0.0
            mon_f32[steps_per // 2 :, 6, fainted_i] = 1.0
        else:
            mon_f32[steps_per // 2 :, 0, hp_i] = 0.0
            mon_f32[steps_per // 2 :, 0, fainted_i] = 1.0

        arr: dict[str, np.ndarray] = {
            "species": rng.integers(1, 50, size=(steps_per, 12), dtype=np.int16),
            "items": rng.integers(1, 20, size=(steps_per, 12), dtype=np.int16),
            "abilities": rng.integers(1, 20, size=(steps_per, 12), dtype=np.int16),
            "moves": rng.integers(1, 50, size=(steps_per, 12, 4), dtype=np.int16),
            "mon_feats": mon_f32.astype(_DTYPES["mon_feats"]),
            "move_feats": np.zeros((steps_per, 12, 4, encoder.move.dim), dtype=_DTYPES["move_feats"]),
            "global_feats": np.zeros((steps_per, encoder.glob.dim), dtype=_DTYPES["global_feats"]),
            "belief": np.zeros((steps_per, 6, encoder.belief_dim), dtype=_DTYPES["belief"]),
            "action_mask": np.ones((steps_per, 13), dtype=np.bool_),
            "action": rng.integers(0, 13, size=(steps_per,), dtype=np.int8),
            "kind": np.zeros((steps_per,), dtype=np.int8),
            "turn": np.arange(1, steps_per + 1, dtype=np.int16),
        }
        if include_reward:
            arr["reward"] = compute_shaped_rewards(mon_f32, won, encoder)
        writer.add(arr, {"id": f"t_{ti}", "side": "p1", "won": won, "rating": 1800 if won else 1550})
    path = writer.flush()
    assert path is not None
    return path


def test_multi_critic_two_hot_roundtrip_and_shapes() -> None:
    mc = MultiCriticTwoHot(d_model=32, num_critics=4, num_bins=96, v_min=-100.0, v_max=2100.0)
    # Test exact two-hot round-trip across the entire support including endpoints and midpoints.
    xs = torch.linspace(-100.0, 2100.0, 501)
    probs = mc.to_two_hot(xs)
    assert probs.shape == (501, 96)
    assert torch.allclose(probs.sum(-1), torch.ones_like(xs), atol=1e-5)
    recovered = (probs * mc.bins).sum(-1)
    assert float((recovered - xs).abs().max().item()) < 1e-3

    # Clamping outside support stays finite and bounded.
    oob = mc.to_two_hot(torch.tensor([-500.0, 5000.0]))
    rec_oob = (oob * mc.bins).sum(-1)
    assert torch.allclose(rec_oob, torch.tensor([-100.0, 2100.0]), atol=1e-3)

    # Forward shapes: h [N, d], tokens [N, 13, d], moves [N, 4, d]
    h = torch.randn(7, 32)
    tokens = torch.randn(7, 13, 32)
    moves = torch.randn(7, 4, 32)
    q_logits, q_vals = mc(h, tokens, moves)
    assert q_logits.shape == (7, 4, 13, 96)
    assert q_vals.shape == (7, 4, 13)
    assert torch.all(q_vals >= -100.01) and torch.all(q_vals <= 2100.01)

    # Reward/bin scale alignment: SHAPED_REWARD_WIN (200) * reward_scale (10) = 2000 -> win_prob = 1.0.
    win_ret = SHAPED_REWARD_WIN * OffPolicyConfig().reward_scale
    assert win_ret == pytest.approx(2000.0)
    probs_mapped = mc.q_to_win_prob(torch.tensor([-50.0, 0.0, 1000.0, win_ret, 2100.0]), win_return=win_ret)
    assert torch.allclose(probs_mapped, torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0]), atol=1e-5)


def test_legacy_checkpoint_config_and_parity(tmp_path: Path) -> None:
    enc = StateEncoder(belief=BeliefFeatures())
    # Pre-net-v2 config dict (no activation / num_critics / num_bins / v_min / v_max / critic_hidden).
    legacy_dict = {
        "embed": {"d_model": 32, "species_dim": 16, "move_dim": 16, "item_dim": 8, "ability_dim": 8},
        "entity_layers": 1,
        "history_layers": 1,
        "heads": 4,
        "ff_mult": 2,
        "dropout": 0.0,
        "max_len": 64,
    }
    pcfg = PolicyConfig.from_dict(legacy_dict)
    assert pcfg.num_critics == 0 and pcfg.activation == "relu" and pcfg.embed.activation == "relu"
    m = PokePolicy(enc, pcfg).eval()
    assert m.critics is None and m.adv_norm is None

    sh_path = _synthetic_shard(tmp_path / "leg", enc, n_traj=2, steps_per=6, include_reward=False)
    bw = batch_windows(Shard.load(sh_path), [(0, 6)], length=6)
    tb = {k: torch.from_numpy(v) for k, v in bw.items()}
    with torch.no_grad():
        out = m(tb)
        # value_prob falls back to sigmoid(value_head) on legacy num_critics=0 models.
        flat = {k: tb[k].reshape(6, *tb[k].shape[2:]) for k in ("species", "items", "abilities", "moves", "mon_feats", "move_feats", "global_feats", "belief")}
        step, tokens, moves = m.encode_steps(flat, tb["prev_action"].reshape(6))
        h = m.run_history(step.view(1, 6, -1), tb["valid"]).reshape(6, -1)
        vp = m.value_prob(h, tokens, moves)
        assert torch.allclose(vp, torch.sigmoid(out.value.reshape(6)), atol=1e-6)

    # Also verify real 5.5M shipped checkpoint loads cleanly when present on disk.
    real_ckpt = Path(__file__).resolve().parents[1] / "runs" / "distill_v2" / "best.pt"
    if real_ckpt.exists():
        m_real, _, _ = load_policy(real_ckpt, "cpu")
        assert m_real.cfg.num_critics == 0 and m_real.critics is None
        with torch.no_grad():
            out_real = m_real(tb)
        assert torch.isfinite(out_real.value).all()
        assert torch.isfinite(out_real.logits[tb["action_mask"]]).all()


def test_net_v2_full_model_forward_backward_td_and_agent_reload(tmp_path: Path) -> None:
    enc = StateEncoder(belief=BeliefFeatures())
    cfg_v2 = PolicyConfig.net_v2()
    m = PokePolicy(enc, cfg_v2)
    target = copy.deepcopy(m).eval()
    for p in target.parameters():
        p.requires_grad_(False)

    sh_path = _synthetic_shard(tmp_path / "v2s", enc, n_traj=2, steps_per=4, include_reward=True)
    bw = batch_windows(Shard.load(sh_path), [(0, 4)], length=4)
    tb = {k: torch.from_numpy(v) for k, v in bw.items()}

    rl_cfg = OffPolicyConfig(
        target_q_reduction="subset_min",
        bc_anchor_coeff=0.10,
        reward_scale=10.0,
        td_n=2,
    )
    loss, st = offpolicy_loss(m, target, tb, rl_cfg, update_norm=True)
    assert torch.isfinite(loss) and st["n"] > 0
    loss.backward()
    assert m.critics is not None
    assert m.critics.move_q.w1.grad is not None and torch.isfinite(m.critics.move_q.w1.grad).all()
    assert m.move_head[0].weight.grad is not None and torch.isfinite(m.move_head[0].weight.grad).all()

    # Confirm EMA target network updates smoothly.
    before = target.move_head[0].weight.detach().clone()
    with torch.no_grad():
        m.move_head[0].weight.add_(0.1)
    ema_update(target, m, 1.0 - rl_cfg.target_tau)
    assert float((target.move_head[0].weight - before).abs().max().item()) > 1e-5

    # Confirm PolicyAgent.from_checkpoint reloads a real PolicyConfig.net_v2 checkpoint and value_prob works.
    ck_path = tmp_path / "net_v2_test.pt"
    save_checkpoint(ck_path, m.eval(), {"belief": True, "features": True, "train": {"window": 64}})
    agent = PolicyAgent.from_checkpoint(str(ck_path), device="cpu")
    assert agent.window == 64 and agent.model.cfg.num_critics == 4
    with torch.no_grad():
        flat = {k: tb[k].reshape(4, *tb[k].shape[2:]) for k in ("species", "items", "abilities", "moves", "mon_feats", "move_feats", "global_feats", "belief")}
        step, tokens, moves = agent.model.encode_steps(flat, tb["prev_action"].reshape(4))
        h = agent.model.run_history(step.view(1, 4, -1), tb["valid"]).reshape(4, -1)
        vp = agent.model.value_prob(h, tokens, moves, action_mask=tb["action_mask"].reshape(4, 13))
        assert vp.shape == (4,) and torch.all((vp >= 0.0) & (vp <= 1.0))


def test_td_n_targets_exact_terminal_and_truncated() -> None:
    # Sequence 0: ends at t=3 (done[0, 3]=True), padded at t=4.
    # Sequence 1: truncated mid-battle (no done), all 5 steps valid.
    rewards = torch.tensor([
        [10.0, 20.0, -5.0, 2000.0, 999.0],
        [1.0,  2.0,   3.0,    4.0,   5.0],
    ], dtype=torch.float32)
    done = torch.tensor([
        [False, False, False, True, False],
        [False, False, False, False, False],
    ], dtype=torch.bool)
    valid = torch.tensor([
        [True, True, True, True, False],
        [True, True, True, True, True],
    ], dtype=torch.bool)
    next_v = torch.tensor([
        [100.0, 200.0, 300.0, 400.0, 500.0],
        [10.0,  20.0,  30.0,  40.0,  50.0],
    ], dtype=torch.float32)

    g = 0.9
    targets, td_valid = td_n_targets(rewards, done, valid, next_v, gamma=g, n=3)

    # Seq 0 (terminal at t=3):
    # t=0: r0 + g*r1 + g^2*r2 + g^3*v3
    assert td_valid[0].tolist() == [True, True, True, True, False]
    assert abs(float(targets[0, 0]) - (10.0 + g * 20.0 + g**2 * (-5.0) + g**3 * 400.0)) < 1e-3
    # t=1: hits done at t=3 -> r1 + g*r2 + g^2*r3 (NO bootstrap!)
    assert abs(float(targets[0, 1]) - (20.0 + g * (-5.0) + g**2 * 2000.0)) < 1e-3
    # t=2: r2 + g*r3
    assert abs(float(targets[0, 2]) - (-5.0 + g * 2000.0)) < 1e-3
    # t=3: terminal r3 only
    assert abs(float(targets[0, 3]) - 2000.0) < 1e-3

    # Seq 1 (truncated non-terminal):
    # t=4 has no next state and is not done -> td_valid=False
    assert td_valid[1].tolist() == [True, True, True, True, False]
    assert abs(float(targets[1, 0]) - (1.0 + g * 2.0 + g**2 * 3.0 + g**3 * 40.0)) < 1e-3
    assert abs(float(targets[1, 1]) - (2.0 + g * 3.0 + g**2 * 4.0 + g**3 * 50.0)) < 1e-3
    assert abs(float(targets[1, 2]) - (3.0 + g * 4.0 + g**2 * 50.0)) < 1e-3
    assert abs(float(targets[1, 3]) - (4.0 + g * 50.0)) < 1e-3


def test_net_v2_preset_param_budget_and_legacy_fallback(tmp_path: Path) -> None:
    enc = StateEncoder(belief=BeliefFeatures())
    m = PokePolicy(enc, PolicyConfig.net_v2())
    total_m = n_params(m) / 1e6
    assert 20.0 <= total_m <= 30.0, f"unexpected net_v2 param count: {total_m:.2f}M"

    # Legacy shard without `reward` column omits `reward` in batch_windows, and offpolicy_loss
    # synthesizes terminal rewards cleanly.
    old_shard_path = _synthetic_shard(tmp_path / "old", enc, n_traj=4, steps_per=8, include_reward=False)
    sh = Shard.load(old_shard_path)
    assert "reward" not in sh.data
    bw = batch_windows(sh, [(0, 8), (8, 16)], length=8)
    assert "reward" not in bw and "done" in bw and "rating" in bw
    tiny_m = PokePolicy(enc, _tiny_v2_cfg())
    tb = {k: torch.from_numpy(v) for k, v in bw.items()}
    loss_leg, st_leg = offpolicy_loss(tiny_m, copy.deepcopy(tiny_m).eval(), tb, OffPolicyConfig())
    assert torch.isfinite(loss_leg) and st_leg["n"] > 0


def test_bc_with_q_warmup_and_offpolicy_smoke_and_play(tmp_path: Path) -> None:
    enc = StateEncoder(belief=BeliefFeatures())
    human_p = _synthetic_shard(tmp_path / "human", enc, n_traj=8, steps_per=10, include_reward=True, prefix="h")
    buf_p = _synthetic_shard(tmp_path / "buf", enc, n_traj=8, steps_per=10, include_reward=True, prefix="b")
    val_p = _synthetic_shard(tmp_path / "val", enc, n_traj=4, steps_per=10, include_reward=True, prefix="v")

    # Stage 1: BC + distributional Q-critic warmup with micro-batch + EMA + rating upweight.
    bc_dir = tmp_path / "bc_v2"
    bc_cfg = TrainConfig(
        epochs=1,
        batch_size=4,
        micro_batch=2,
        window=8,
        lr=1e-3,
        warmup=2,
        max_steps=4,
        critic_weight=5.0,
        td_n=3,
        ema_decay=0.95,
        rating_upweight=1.5,
        eval_every=4,
        log_every=2,
    )
    bc_best = train_bc([human_p], [val_p], bc_dir, bc_cfg, policy_cfg=_tiny_v2_cfg(), belief=True, device="cpu")
    assert bc_best.exists()
    assert (bc_dir / "ema.pt").exists()

    # Stage 2: Off-policy AMAGO/AWR RL from bc_best on mixed human + buffer shards (all adv modes).
    for mode in ("binary", "leaky_relu", "awr"):
        rl_dir = tmp_path / f"offrl_{mode}"
        rl_cfg = OffPolicyConfig(
            total_steps=4,
            batch_size=4,
            micro_batch=2,
            window=8,
            lr=5e-4,
            warmup=2,
            human_frac=0.5,
            adv_mode=mode,
            log_every=2,
            eval_every=4,
            save_every=4,
            val_batches=2,
        )
        rl_best = train_offpolicy(bc_best, [human_p], [buf_p], [val_p], rl_dir, rl_cfg, device="cpu", resume=False)
        assert rl_best.exists()
        assert (rl_dir / "state.pt").exists()
        assert (rl_dir / "ema.pt").exists()

    # Verify resume works cleanly and PolicyAgent loads & plays real battles!
    rl_dir = tmp_path / "offrl_leaky_relu"
    resumed_best = train_offpolicy(
        bc_best, [human_p], [buf_p], [val_p], rl_dir,
        OffPolicyConfig(total_steps=6, batch_size=4, micro_batch=2, window=8, warmup=2, eval_every=6, save_every=6),
        device="cpu", resume=True,
    )
    agent = PolicyAgent.from_checkpoint(str(resumed_best), device="cpu")
    teams = load_dir(TEAMS_DIR / "gen9ou").teams
    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams[:2]])]
        assert all(packed)
        spec = BattleSpec(0, packed[0], packed[1], seed=321, p1_agent="p", p2_agent="h")
        res = play_battles([spec], {"p": agent, "h": HeuristicAgent()}, pool, per_worker=1)
    assert len(res) == 1 and res[0].turns > 0


def test_critic_warmup_and_trunk_grad(tmp_path: Path) -> None:
    enc = StateEncoder(belief=BeliefFeatures())
    path = _synthetic_shard(tmp_path, enc, n_traj=4, steps_per=8, include_reward=True, prefix="g")
    shard = Shard.load(path)
    starts = shard.data["traj_start"]
    batch = to_device(batch_windows(shard, [(int(starts[i]), int(starts[i + 1])) for i in range(4)], 8),
                      torch.device("cpu"))
    torch.manual_seed(0)
    model = PokePolicy(enc, _tiny_v2_cfg()).eval()

    # critic_trunk_grad changes what the critics train, not what they output.
    norm, outs = {}, {}
    for g in (0.0, 0.5, 1.0):
        model.zero_grad(set_to_none=True)
        out = model.forward_with_q(batch, critic_trunk_grad=g)
        out.q_logits.float().pow(2).mean().backward()
        outs[g] = out.q_logits.detach()
        assert any(float(p.grad.abs().sum()) > 0 for p in model.critics.parameters())
        norm[g] = sum(float(p.grad.pow(2).sum()) for n, p in model.named_parameters()
                      if not n.startswith("critics.") and p.grad is not None) ** 0.5
    assert torch.allclose(outs[0.0], outs[1.0]) and torch.allclose(outs[0.5], outs[1.0], atol=1e-5)
    assert norm[0.0] == 0 and norm[1.0] > 0 and abs(norm[0.5] / norm[1.0] - 0.5) < 1e-3

    # Warm-up steps change only the critics; the steps after them train everything.
    ckpt = tmp_path / "init.pt"
    save_checkpoint(ckpt, model, {"belief": True, "features": True, "train": {"window": 8}})
    init = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = OffPolicyConfig(total_steps=2, critic_warmup=3, critic_trunk_grad=0.0, online_coeff=0.0, batch_size=4,
                          micro_batch=2, window=8, warmup=1, ema_decay=0.0, eval_every=5, save_every=3)
    out_dir = tmp_path / "rl"
    train_offpolicy(ckpt, [path], [], [path], out_dir, cfg, device="cpu")

    def changed(step: int) -> set[str]:
        sd = load_policy(out_dir / "snapshots" / f"step{step:06d}.pt")[0].state_dict()
        return {k for k, v in sd.items() if not k.startswith("adv_norm") and not torch.equal(v, init[k])}

    warm, end = changed(3), changed(5)
    assert warm and all(k.startswith("critics.") for k in warm)
    assert any(k.startswith("critics.") for k in end) and any(k.startswith("move") or "history" in k for k in end)


def _loss_setup(tmp_path: Path):
    enc = StateEncoder(belief=BeliefFeatures())
    path = _synthetic_shard(tmp_path, enc, n_traj=6, steps_per=8, prefix="w")
    shard = Shard.load(path)
    starts = shard.data["traj_start"]
    batch = to_device(batch_windows(shard, [(int(starts[i]), int(starts[i + 1])) for i in range(6)], 8),
                      torch.device("cpu"))
    torch.manual_seed(0)
    model = PokePolicy(enc, _tiny_v2_cfg()).eval()
    torch.manual_seed(1)
    target = PokePolicy(enc, _tiny_v2_cfg()).eval()
    return model, target, batch


def test_advantage_weights_keep_or_drop_vs_scaled() -> None:
    from pokebot.model.policy import RunningScale

    adv = torch.tensor([-300.0, -1.0, 0.0, 1.0, 300.0])
    norm = RunningScale()
    norm.update(adv)
    assert advantage_weights(adv, norm, OffPolicyConfig(adv_mode="binary")).tolist() == [0, 0, 0, 1, 1]
    # The earlier rule: weight follows the size of the advantage, with a small floor.
    w = advantage_weights(adv, norm, OffPolicyConfig(adv_mode="leaky_relu"))
    scale = float(norm.scale())
    assert w[:3].tolist() == pytest.approx([1e-3] * 3)
    assert w[3:].tolist() == pytest.approx([1 / scale, 300 / scale])
    with pytest.raises(ValueError):
        advantage_weights(adv, norm, OffPolicyConfig(adv_mode="nope"))


def test_online_push_is_measured_against_the_spread_of_returns(tmp_path: Path) -> None:
    targets = torch.tensor([[0.0, 2000.0, 9e9]])
    ok = torch.tensor([[True, True, False]])
    assert float(returns_scale(targets, ok, OffPolicyConfig())) == pytest.approx(1000.0)
    same = torch.full((1, 3), 700.0)
    assert float(returns_scale(same, ok, OffPolicyConfig())) == pytest.approx(200.0)  # floor: 10% of a win
    assert float(returns_scale(same, torch.zeros_like(ok), OffPolicyConfig())) == pytest.approx(200.0)

    # Same critics and batch: the pushes differ exactly by the ratio of the two scales.
    model, target, batch = _loss_setup(tmp_path)
    model.adv_norm.ema_sq.fill_(20.0 ** 2)

    def push(scale: str) -> float:
        cfg = OffPolicyConfig(online_scale=scale, target_q_reduction="mean")
        return offpolicy_loss(model, target, batch, cfg, update_norm=False)[1]["online_loss"]

    ratio = push("advantage") / push("returns")
    assert ratio >= 10.0 - 1e-3  # returns spread is at least 200, advantages here 20


def test_auto_target_reduction_follows_online_coeff(tmp_path: Path) -> None:
    model, target, batch = _loss_setup(tmp_path)

    def critic(reduction: str, online: float) -> float:
        cfg = OffPolicyConfig(target_q_reduction=reduction, online_coeff=online)
        return offpolicy_loss(model, target, batch, cfg, update_norm=False)[1]["critic_ce"]

    assert critic("mean", 0.0) != critic("subset_min", 0.0)
    assert critic("auto", 0.0) == critic("mean", 0.0)
    assert critic("auto", 0.25) == critic("subset_min", 0.25)


def test_collect_buffer_round_end_to_end(tmp_path: Path) -> None:
    # Smoke-test `scripts/collect_buffer.py` writing real battles to `.npz` shards with shaped rewards.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from collect_buffer import collect_buffer_round

    enc = StateEncoder(belief=BeliefFeatures())
    m = PokePolicy(enc, _tiny_v2_cfg()).eval()
    ckpt = tmp_path / "init.pt"
    save_checkpoint(ckpt, m, {"belief": True, "features": True, "train": {"window": 16}})

    buf_dir = tmp_path / "buf_round"
    shards, summary = collect_buffer_round(
        ckpt=ckpt,
        teams_dir=TEAMS_DIR / "gen9ou",
        out_dir=buf_dir,
        games=4,
        temps=[0.5, 1.0],
        opp_mix=[("self", 0.5), ("heuristic_belief", 0.5)],
        workers=1,
        per_worker=4,
        per_shard=100,
        batch_games=4,
        device="cpu",
        seed=17,
    )
    assert summary["games"] == 4
    assert summary["trajectories"] >= 4
    assert len(shards) == 1
    sh = Shard.load(shards[0])
    assert "reward" in sh.data and "traj_source" in sh.data
    assert sh.data["reward"].dtype == np.float32
    assert np.all(np.isfinite(sh.data["reward"]))
