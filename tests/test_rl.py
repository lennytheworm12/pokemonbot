"""RL: replaying recorded decisions reproduces play exactly (PPO ratio starts at 1), GAE, the
league, and a tiny end-to-end training run with resume. Skips without Node or PyTorch."""
import json
import random
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pokebot.imitation.train import make_encoder, save_checkpoint  # noqa: E402
from pokebot.model.embed import EmbedConfig  # noqa: E402
from pokebot.model.policy import PokePolicy, PolicyConfig  # noqa: E402
from pokebot.rl.league import League, LeagueConfig, Member  # noqa: E402
from pokebot.rl.ppo import (  # noqa: E402
    PPOConfig, evaluate_trajectories, history_index, history_states, ppo_update, reference_logp, returns_and_advantages)
from pokebot.rl.rollout import RolloutAgent, Trajectory  # noqa: E402
from pokebot.sim import BattleSpec, WorkerPool, play_battles  # noqa: E402
from pokebot.sim.worker import SIM_DIR  # noqa: E402
from pokebot.teams import TEAMS_DIR, load_dir  # noqa: E402

needs_node = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM_DIR / "node_modules" / "@pkmn" / "sim").exists(),
    reason="needs Node and `npm install` in sim/",
)
SMALL = PolicyConfig(embed=EmbedConfig(d_model=32, species_dim=16, move_dim=8, item_dim=8, ability_dim=8),
                     entity_layers=1, history_layers=1, heads=2)


def _traj(values, outcome, potential=None):
    T = len(values)
    return Trajectory(0, "p1", {}, np.zeros(T, np.int64), np.zeros(T, np.int64), np.zeros(T, np.float32),
                      np.asarray(values, np.float32),
                      np.asarray(potential if potential is not None else [0.0] * T, np.float32), outcome=outcome)


def test_gae_terminal_reward():
    cfg = PPOConfig(gamma=1.0, lam=1.0)
    ret, adv = returns_and_advantages(_traj([0.0, 0.0, 0.0], 1.0), cfg)
    assert np.allclose(ret, 1.0) and np.allclose(adv, 1.0)  # lambda=1: Monte Carlo return
    cfg = PPOConfig(gamma=1.0, lam=0.0)
    big = 5.0  # value logit ~ certain win -> v ~ 1
    ret, adv = returns_and_advantages(_traj([big, big], -1.0), cfg)
    assert adv[-1] < -1.9 and abs(adv[0]) < 0.02  # TD(0): only the last step sees the loss


def test_shaping_telescopes():
    cfg = PPOConfig(gamma=1.0, lam=1.0)
    plain, _ = returns_and_advantages(_traj([0, 0, 0], 1.0), cfg)
    shaped, _ = returns_and_advantages(_traj([0, 0, 0], 1.0, [0.2, 0.5, -0.1]), cfg, shaping=1.0)
    # potential-based: the return from each step only shifts by -phi(s_t)
    assert np.allclose(shaped - plain, -np.array([0.2, 0.5, -0.1]), atol=1e-6)


def test_history_index_matches_play_windows():
    idx, last = history_index([3, 5], window=2)
    assert idx.tolist() == [[0, -1], [0, 1], [1, 2], [3, -1], [3, 4], [4, 5], [5, 6], [6, 7]]
    assert last.tolist() == [0, 1, 1, 0, 1, 1, 1, 1]


@pytest.mark.parametrize("lengths", [[3, 5], [1, 4, 9], [12], [4, 4]])
def test_history_states_match_one_window_per_decision(lengths, monkeypatch):
    """One pass per trajectory (plus slid windows, in pieces) gives what a separate window per decision gives."""
    monkeypatch.setattr("pokebot.rl.ppo.TAIL_WINDOWS", 3)
    torch.manual_seed(0)
    model = PokePolicy(make_encoder(belief=True), PolicyConfig(**{**SMALL.__dict__, "history_layers": 2})).double().eval()
    window, n = 4, sum(lengths)
    step = torch.randn(n, 32, dtype=torch.double, requires_grad=True)
    idx, last = (torch.from_numpy(a) for a in history_index(lengths, window))
    padded = torch.cat([step, step.new_zeros(1, 32)])
    want = model.run_history(padded[idx], idx >= 0)[torch.arange(n), last]
    got = history_states(model, step, lengths, window)
    assert torch.allclose(got, want, atol=1e-10)
    w = torch.randn_like(want)
    g_want, = torch.autograd.grad((want * w).sum(), step)
    g_got, = torch.autograd.grad((got * w).sum(), step)
    assert torch.allclose(g_got, g_want, atol=1e-10)


def test_league_pfsp_prefers_hard_opponents():
    lg = League(LeagueConfig(self_share=0, past_share=1, anchor_share=0, baseline_share=0))
    lg.add(Member("easy", "past", ckpt="x", winrate=0.95, added_iter=1))
    lg.add(Member("hard", "past", ckpt="y", winrate=0.30, added_iter=2))
    rng = random.Random(0)
    picks = [lg.sample(rng) for _ in range(2000)]
    assert picks.count("hard") > 20 * picks.count("easy")
    lg.record("hard", 1.0)
    assert lg.members["hard"].winrate > 0.30 and lg.members["hard"].games == 1
    assert League.from_dict(json.loads(json.dumps(lg.to_dict()))).members["hard"].winrate == lg.members["hard"].winrate


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    torch.manual_seed(0)
    enc = make_encoder(belief=True)
    model = PokePolicy(enc, SMALL)
    path = tmp_path_factory.mktemp("ck") / "tiny.pt"
    save_checkpoint(path, model, {"belief": True, "features": True, "train": {"window": 4}})
    return path


@needs_node
def test_replay_reproduces_play_and_update_runs(tiny_ckpt):
    from pokebot.agents import AGENTS
    from pokebot.imitation.train import load_policy

    model, enc, _ = load_policy(tiny_ckpt)
    agent = RolloutAgent(model, enc, window=4, temperature=0.5)
    teams = load_dir(TEAMS_DIR / "gen9ou")
    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams.teams])]
        specs = [BattleSpec(0, packed[0], packed[1], 5, "a", "a"), BattleSpec(1, packed[2], packed[3], 6, "a", "h")]
        results = play_battles(specs, {"a": agent, "h": AGENTS["heuristic"]()}, pool)
    trajs = []
    for r in results:
        for side in ("p1", "p2"):
            t = agent.take(r.spec.id, side)
            if t is not None:
                t.outcome = 0.0 if r.winner is None else (1.0 if r.winner == side else -1.0)
                trajs.append(t)
    assert len(trajs) == 3  # self-play gives two, vs heuristic one
    # Battles are longer than the window, so this checks the sliding window too.
    assert max(len(t) for t in trajs) > 4
    logits, value, mask = evaluate_trajectories(model, trajs, 4, torch.device("cpu"))
    logp = torch.log_softmax(logits / 0.5, -1).gather(1, torch.from_numpy(np.concatenate([t.action for t in trajs]))[:, None]).squeeze(1)
    assert torch.allclose(logp, torch.from_numpy(np.concatenate([t.logp for t in trajs])), atol=1e-4)
    assert torch.allclose(value, torch.from_numpy(np.concatenate([t.value for t in trajs])), atol=1e-4)

    ref, _, _ = load_policy(tiny_ckpt)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    st = ppo_update(model, ref, opt, trajs, PPOConfig(epochs=2, minibatch_steps=64, window=4, target_kl=10, temperature=0.5),
                    torch.device("cpu"), random.Random(0), beta=0.1)
    assert st["ratio_dev_first"] < 1e-3
    assert st["kl_ref"] > 0 and np.isfinite(st["pg_loss"])

    # Gradient accumulation in micro-batches gives the same update as one big minibatch.
    import copy
    a, b = copy.deepcopy(model), copy.deepcopy(model)
    cfg = PPOConfig(epochs=1, minibatch_steps=10 ** 6, window=4, target_kl=10, temperature=0.5)
    sa = ppo_update(a, ref, torch.optim.SGD(a.parameters(), lr=0.1), trajs, cfg, torch.device("cpu"), random.Random(1), beta=0.1)
    cfg.micro_steps = 20
    sb = ppo_update(b, ref, torch.optim.SGD(b.parameters(), lr=0.1), trajs, cfg, torch.device("cpu"), random.Random(1), beta=0.1)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa, pb, atol=1e-5)
    assert abs(sa["pg_loss"] - sb["pg_loss"]) < 1e-4 and abs(sa["grad_norm"] - sb["grad_norm"]) < 1e-4


@needs_node
def test_training_loop_runs_and_resumes(tiny_ckpt, tmp_path):
    from pokebot.rl.train import RLConfig, Trainer

    cfg = RLConfig(iters=2, games_per_iter=4, workers=1, per_worker=8, value_warmup_iters=1,
                   snapshot_every=1, eval_every=2, eval_games=4, eval_vs="bc,heuristic", gate="bc", gate_min=0.0,
                   baselines="heuristic", save_games=True, ppo=PPOConfig(epochs=1, minibatch_steps=256))
    out = tmp_path / "rl"
    tr = Trainer(out, cfg, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=lambda m: None)
    tr.run()
    assert tr.iter == 2
    assert sorted(f.name for f in (out / "games").iterdir()) == ["it00001-0000.npz", "it00002-0000.npz"]
    assert (out / "snapshots" / "it00002.pt").exists() and (out / "best.pt").exists()
    lines = (out / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["value_only"] and not json.loads(lines[1])["value_only"]
    assert "bc" in json.loads((out / "eval.jsonl").read_text().splitlines()[0])
    # Rerunning resumes from state.pt with the league and counters intact.
    tr2 = Trainer(out, cfg, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=lambda m: None)
    assert tr2.iter == 2 and "it00002" in tr2.league.members
    tr2.cfg.iters = 3
    tr2.run()
    assert tr2.iter == 3


@needs_node
def test_save_games_writes_training_shards(tiny_ckpt, tmp_path):
    from pokebot.imitation.dataset import SHAPED_REWARD_WIN, STATE_KEYS, Shard, batch_windows
    from pokebot.rl.train import RLConfig, Trainer

    cfg = RLConfig(iters=1, games_per_iter=6, workers=1, per_worker=8, baselines="heuristic", save_games=True,
                   ppo=PPOConfig(epochs=1, minibatch_steps=256))
    tr = Trainer(tmp_path / "rl", cfg, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=lambda m: None)
    with WorkerPool(1) as pool:
        trajs, _ = tr.collect(pool)
    tr._save_games(trajs, 1)
    tr._save_games(trajs, 1)  # a retried iteration replaces its shard instead of adding the games twice
    files = list((tmp_path / "rl" / "games").glob("*.npz"))
    assert [f.name for f in files] == ["it00001-0000.npz"]

    sh = Shard.load(files[0])
    assert sh.n_traj == len(trajs) and sh.n_steps == sum(map(len, trajs))
    glob = tr.encoder.glob.slices
    for i, t in enumerate(trajs):
        lo, hi = sh.bounds(i)
        assert sh.data["action"][lo:hi].tolist() == t.action.tolist()
        assert bool(sh.data["traj_won"][i]) == (t.outcome > 0)
        assert (sh.data["reward"][hi - 1] >= SHAPED_REWARD_WIN - 1) == (t.outcome > 0)
        for k in STATE_KEYS:
            np.testing.assert_array_equal(sh.data[k][lo:hi], t.states[k].astype(sh.data[k].dtype))
        turn = t.states["global_feats"][:, glob["turn"].start]
        np.testing.assert_allclose(sh.data["turn"][lo:hi], turn * 100, atol=0.5)
        # The previous actions the loader rebuilds are the ones the policy saw while playing.
        b = batch_windows(sh, [(lo, hi)], hi - lo)
        np.testing.assert_array_equal(b["prev_action"][0], t.prev)
    assert {int(x) for x in sh.data["traj_source"]} <= {1, 2}


@needs_node
def test_actor_processes_play_the_same_games(tiny_ckpt, tmp_path):
    from pokebot.rl.train import RLConfig, Trainer

    outs = []
    for actors in (1, 2):
        cfg = RLConfig(iters=1, games_per_iter=6, workers=1, per_worker=4, actors=actors, baselines="heuristic",
                       ppo=PPOConfig(epochs=1, minibatch_steps=256))
        tr = Trainer(tmp_path / f"a{actors}", cfg, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=lambda m: None)
        if actors > 1:
            from pokebot.rl.actors import ActorPool
            tr.actors = ActorPool(actors, 1, "cpu", 1)
        try:
            with WorkerPool(1) as pool:
                trajs, info = tr.collect(pool)
        finally:
            if tr.actors is not None:
                tr.actors.close()
        outs.append(trajs)
    a, b = outs
    assert len(a) >= 6
    assert [(t.battle, t.side, t.outcome, t.action.tolist()) for t in a] == \
        [(t.battle, t.side, t.outcome, t.action.tolist()) for t in b]
    # The actors batch different decisions together (and use 1 torch thread), so float32 log-probs
    # differ by ~1e-7. Compare with a tolerance: rounding both to 4 decimals and requiring equality
    # failed whenever a value sat on a rounding boundary.
    for ta, tb in zip(a, b):
        np.testing.assert_allclose(ta.logp, tb.logp, rtol=0, atol=1e-5, err_msg=f"battle {ta.battle} {ta.side}")


def test_league_pfsp_anchors_flag():
    lg = League(LeagueConfig(self_share=0, past_share=0, anchor_share=1, baseline_share=0, pfsp_anchors=True))
    lg.add(Member("easy", "anchor", ckpt="x", winrate=0.95))
    lg.add(Member("hard", "anchor", ckpt="y", winrate=0.30))
    rng = random.Random(0)
    picks = [lg.sample(rng) for _ in range(2000)]
    assert picks.count("hard") > 20 * picks.count("easy")
    lg.cfg.pfsp_anchors = False
    picks = [lg.sample(rng) for _ in range(2000)]
    assert 800 < picks.count("hard") < 1200
    # Leagues saved before the flag existed still load (rl1's state.pt).
    d = lg.to_dict()
    del d["cfg"]["pfsp_anchors"]
    assert League.from_dict(d).cfg.pfsp_anchors is False


def test_average_checkpoints(tiny_ckpt, tmp_path):
    import importlib.util
    from pathlib import Path

    from pokebot.imitation.train import load_policy

    spec = importlib.util.spec_from_file_location(
        "average_checkpoints", Path(__file__).resolve().parents[1] / "scripts" / "average_checkpoints.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m1, _, meta = load_policy(tiny_ckpt)
    m2, _, _ = load_policy(tiny_ckpt)
    with torch.no_grad():
        for p in m2.parameters():
            p.add_(1.0)
    p2 = tmp_path / "b.pt"
    save_checkpoint(p2, m2, meta)
    out = tmp_path / "avg.pt"
    torch.save(mod.average([tiny_ckpt, p2]), out)
    avg, _, _ = load_policy(out)
    for a, b, c in zip(m1.parameters(), m2.parameters(), avg.parameters()):
        assert torch.allclose(c, (a + b) / 2, atol=1e-6)


@needs_node
def test_training_with_ref_and_ema(tiny_ckpt, tmp_path):
    from pokebot.imitation.train import load_policy
    from pokebot.rl.train import RLConfig, Trainer

    # Start from a different checkpoint than the KL reference.
    m2, _, meta = load_policy(tiny_ckpt)
    with torch.no_grad():
        for p in m2.parameters():
            p.mul_(0.9)
    start = tmp_path / "start.pt"
    save_checkpoint(start, m2, meta)
    cfg = RLConfig(iters=2, games_per_iter=4, workers=1, per_worker=8, value_warmup_iters=1,
                   snapshot_every=2, eval_every=2, eval_games=4, eval_vs="bc", gate="bc", eval_ema=True,
                   ema_decay=0.5, baselines="heuristic", ppo=PPOConfig(epochs=1, minibatch_steps=256))
    out = tmp_path / "rl"
    tr = Trainer(out, cfg, str(start), {"bc": str(tiny_ckpt)}, log=lambda m: None, ref_ckpt=str(tiny_ckpt))
    ref, _, _ = load_policy(tiny_ckpt)
    for a, b in zip(tr.ref.parameters(), ref.parameters()):
        assert torch.equal(a, b)
    tr.run()
    assert (out / "ema.pt").exists() and (out / "snapshots" / "ema00002.pt").exists()
    ev = json.loads((out / "eval.jsonl").read_text().splitlines()[0])
    assert "bc" in ev and "ema/bc" in ev
    # EMA lies between its previous value and the live weights, so it differs from both ends.
    assert any(not torch.equal(a, b) for a, b in zip(tr.ema.parameters(), tr.model.parameters()))
    tr2 = Trainer(out, cfg, "ignored.pt", {}, log=lambda m: None)
    assert tr2.ref_ckpt == str(tiny_ckpt) and tr2.init_ckpt == str(start)
    for a, b in zip(tr2.ema.parameters(), tr.ema.parameters()):
        assert torch.equal(a, b)


@needs_node
def test_resume_state_from_before_ref_and_ema(tiny_ckpt, tmp_path):
    """A state.pt written before --ref/EMA/pfsp_anchors existed (rl1's) still resumes."""
    from pokebot.rl.train import RLConfig, Trainer

    cfg = RLConfig(iters=1, games_per_iter=4, workers=1, per_worker=8, value_warmup_iters=0,
                   snapshot_every=1, eval_every=10, baselines="heuristic", ppo=PPOConfig(epochs=1, minibatch_steps=256))
    out = tmp_path / "rl"
    Trainer(out, cfg, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=lambda m: None).run()
    st = torch.load(out / "state.pt", weights_only=False)
    for k in ("ref_ckpt", "ema"):
        del st[k]
    for k in ("ema_decay", "eval_ema"):
        del st["cfg"][k]
    del st["league"]["cfg"]["pfsp_anchors"]
    torch.save(st, out / "state.pt")
    tr = Trainer(out, cfg, "ignored.pt", {}, log=lambda m: None)
    assert tr.iter == 1 and tr.ref_ckpt == str(tiny_ckpt) and tr.ema is None
    tr.cfg.iters = 2
    tr.run()
    assert tr.iter == 2


@needs_node
def test_gate_rolls_back_to_the_initial_policy_and_keeps_failures_out_of_the_league(tiny_ckpt, tmp_path):
    """Two failing evals at the start roll back to the init weights (not the failing ones), and
    the rolled-back iteration's policy is not snapshotted into the league."""
    from pokebot.rl.train import RLConfig, Trainer

    cfg = RLConfig(iters=4, games_per_iter=4, workers=1, per_worker=8, value_warmup_iters=0,
                   snapshot_every=1, eval_every=1, eval_games=4, eval_vs="bc", gate="bc", gate_min=0.42,
                   baselines="heuristic", ppo=PPOConfig(epochs=1, minibatch_steps=256, lr=1e-2))
    out = tmp_path / "rl"
    tr = Trainer(out, cfg, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=lambda m: None)
    init = {k: v.clone() for k, v in tr.model.state_dict().items()}
    scores = iter([0.35, 0.38, 0.60, 0.30])
    tr.evaluate = lambda pool, model=None: {"bc": next(scores)}
    with WorkerPool(1) as pool:
        tr.step(pool)  # 0.35: fail 1; still a snapshot
        assert "it00001" in tr.league.members and tr.gate_fails == 1 and tr.best["iter"] is None
        tr.step(pool)  # 0.38: fail 2 -> rollback to the initial weights, no snapshot
        assert tr.gate_fails == 0 and tr.lr_scale == 0.5
        assert all(torch.equal(v, init[k]) for k, v in tr.model.state_dict().items())
        assert "it00002" not in tr.league.members and not (out / "snapshots" / "it00002.pt").exists()
        assert not (out / "best.pt").exists()
        tr.step(pool)  # 0.60 passes: new rollback target
        assert tr.best == {"score": 0.60, "iter": 3} and (out / "best.pt").exists()
        assert "it00003" in tr.league.members


def test_resume_takes_the_device_from_the_command_line(tiny_ckpt, tmp_path):
    from pokebot.rl.train import RLConfig, Trainer

    cfg = RLConfig(iters=1, device="cpu", baselines="heuristic")
    out = tmp_path / "rl"
    tr = Trainer(out, cfg, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=lambda m: None)
    assert (out / "best_weights.pt").exists()  # rollback target seeded from the init checkpoint
    tr._save_state()
    st = torch.load(out / "state.pt", weights_only=False)
    st["cfg"]["device"] = "cuda"  # as if the run had started on a GPU machine
    torch.save(st, out / "state.pt")
    tr2 = Trainer(out, RLConfig(device="cpu"), str(tiny_ckpt), {}, log=lambda m: None)
    assert tr2.cfg.device == "cpu" and next(tr2.model.parameters()).device.type == "cpu"


def test_material_counts_unrevealed_preview_opponents_as_full_hp():
    from pokebot.rl.rollout import material

    me = [{"hp": 1.0, "fainted": False}] * 6
    # Gen 9 team preview: all six listed, only the lead seen (hp 0 = not sent out yet).
    opp = [{"hp": 1.0, "fainted": False}] + [{"hp": 0, "fainted": False}] * 5
    assert material({"me": {"team": me}, "opp": {"team": opp, "total": 6}}) == 0.0
    opp[1] = {"hp": 0, "fainted": True}
    assert abs(material({"me": {"team": me}, "opp": {"team": opp, "total": 6}}) - 1 / 6) < 1e-9


@needs_node
def test_recycle_and_retry_after_worker_death(tiny_ckpt, tmp_path, monkeypatch):
    """Processes are recycled every N iterations, and an iteration whose sim process dies is
    retried on fresh processes from the last saved state."""
    from pokebot.rl import train as train_mod
    from pokebot.rl.train import RLConfig, Trainer
    from pokebot.sim import SimError

    # variants on: the variant source validates teams on the sim pool, which each segment replaces
    cfg = RLConfig(iters=3, games_per_iter=4, workers=1, per_worker=8, value_warmup_iters=0, recycle_every=1,
                   variants=True, snapshot_every=10, eval_every=10, baselines="heuristic", ppo=PPOConfig(epochs=1, minibatch_steps=256))
    out = tmp_path / "rl"
    logs = []
    tr = Trainer(out, cfg, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=logs.append)
    real_collect = Trainer.collect
    calls = {"n": 0}

    def flaky(self, pool):
        calls["n"] += 1
        if calls["n"] == 2:  # second iteration: the worker "dies" mid-play
            raise SimError("worker_died", "sim worker sent a cut-off reply")
        return real_collect(self, pool)

    monkeypatch.setattr(Trainer, "collect", flaky)
    tr._save_state()  # a state.pt to retry from before the first iteration
    tr.run()
    assert tr.iter == 3
    assert sum("recycling" in m for m in logs) >= 1
    assert sum("retrying on fresh processes" in m for m in logs) == 1
    assert len((out / "metrics.jsonl").read_text().splitlines()) == 3


def test_trainer_custom_teams_eval_teams_and_ours_share(tiny_ckpt, tmp_path):
    """--teams, --eval-teams, --ours-teams and --ours-share configure generalist vs specialist pools,
    and old state.pt files missing those fields still resume."""
    from pokebot.rl.train import RLConfig, Trainer
    from pokebot.teams import TEAMS_DIR, Team

    base = TEAMS_DIR / "gen9ou"
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"
    train_dir.mkdir(); eval_dir.mkdir()
    (train_dir / "t1.txt").write_text((base / "opp_balance.txt").read_text(encoding="utf-8"), encoding="utf-8")
    (train_dir / "t2.txt").write_text((base / "opp_stall.txt").read_text(encoding="utf-8"), encoding="utf-8")
    (eval_dir / "e1.txt").write_text((base / "opp_hyper_offense.txt").read_text(encoding="utf-8"), encoding="utf-8")
    ours_file = tmp_path / "my_team.txt"
    ours_file.write_text((base / "ours_balance.txt").read_text(encoding="utf-8"), encoding="utf-8")

    # Pure generalist: ours_share=0.0 draws from train_dir (never ours_file), eval_teams uses eval_dir
    cfg = RLConfig(teams_dir=str(train_dir), eval_teams_dir=str(eval_dir), ours_dir=str(ours_file),
                   ours_share=0.0, baselines="heuristic")
    tr = Trainer(tmp_path / "gen", cfg, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=lambda m: None)
    assert tr.meta_teams.names() == ["t1", "t2"]
    assert tr.eval_teams.names() == ["e1"]
    assert {tr._learner_team().name for _ in range(20)} <= {"t1", "t2"}

    # Specialist: ours_share=1.0 with ours_dir pointing to a single .txt file always picks that team
    cfg_spec = RLConfig(teams_dir=str(train_dir), eval_teams_dir=str(eval_dir), ours_dir=str(ours_file),
                        ours_share=1.0, baselines="heuristic")
    tr_spec = Trainer(tmp_path / "spec", cfg_spec, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=lambda m: None)
    assert {tr_spec._learner_team().name for _ in range(10)} == {"my_team"}

    # Backward-compatible resume when state.pt predates the new RLConfig fields
    tr._save_state()
    st = torch.load(tmp_path / "gen" / "state.pt", weights_only=False)
    for k in ("teams_dir", "eval_teams_dir", "ours_dir",
              "variant_swap_rate", "variant_max_swaps", "variant_tweak_rate", "variant_keep_base"):
        del st["cfg"][k]
    torch.save(st, tmp_path / "gen" / "state.pt")
    tr_resumed = Trainer(tmp_path / "gen", RLConfig(), "ignored.pt", {}, log=lambda m: None)
    assert tr_resumed.cfg.teams_dir == "" and tr_resumed.cfg.variant_swap_rate == 0.25


def test_pack_cache_is_bounded(tiny_ckpt, tmp_path):
    from pokebot.rl.train import RLConfig, Trainer
    from pokebot.teams import Team

    class FakePool:
        def validate(self, fmt, texts):
            return [{"packed": f"packed:{i}"} for i, _ in enumerate(texts)]

    tr = Trainer(tmp_path / "rl", RLConfig(baselines="heuristic"), str(tiny_ckpt), {}, log=lambda m: None)
    teams = [Team(f"t{i}", f"text_{i}") for i in range(10)]
    out = tr._pack(FakePool(), teams[:4], max_cache=5)
    assert len(out) == 4 and len(tr._packed) == 4
    tr._pack(FakePool(), teams[4:8], max_cache=5)
    assert len(tr._packed) == 5
    # Batch larger than max_cache still returns every team in the batch cleanly without evicting itself
    out_big = tr._pack(FakePool(), teams, max_cache=5)
    assert len(out_big) == 10 and len(tr._packed) == 10

def test_ppo_value_peer_only_excludes_non_peers(tiny_ckpt):
    import copy
    from pokebot.encoding.encoder import N_MOVES, N_SLOTS
    from pokebot.imitation.train import load_policy

    model_a, enc, _ = load_policy(tiny_ckpt)
    model_b = copy.deepcopy(model_a)
    model_c = copy.deepcopy(model_a)

    T = 3
    n = 2 * N_SLOTS
    states = {
        "species": np.zeros((T, n), np.int64),
        "items": np.zeros((T, n), np.int64),
        "abilities": np.zeros((T, n), np.int64),
        "moves": np.zeros((T, n, N_MOVES), np.int64),
        "mon_feats": np.zeros((T, n, enc.mon.dim), np.float32),
        "move_feats": np.zeros((T, n, N_MOVES, enc.move.dim), np.float32),
        "global_feats": np.zeros((T, enc.glob.dim), np.float32),
        "belief": np.zeros((T, N_SLOTS, enc.belief_dim), np.float32),
        "action_mask": np.zeros((T, 13), bool),
    }
    states["action_mask"][:, :2] = True

    def make_traj(opp: str, outcome: float, val_bias: float) -> Trajectory:
        return Trajectory(
            battle=0,
            side="p1",
            states={k: v.copy() for k, v in states.items()},
            prev=np.full(T, 13, np.int64),
            action=np.zeros(T, np.int64),
            logp=np.full(T, np.log(0.5), np.float32),
            value=np.full(T, val_bias, np.float32),
            potential=np.zeros(T, np.float32),
            opponent=opp,
            outcome=outcome,
        )

    t_self = make_traj("self", 1.0, 0.0)
    t_heur = make_traj("heuristic_belief", -1.0, 2.0)

    cfg = PPOConfig(epochs=1, minibatch_steps=10 ** 6, window=4, target_kl=10.0, temperature=0.85, value_peer_only=True)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3)
    st_a = ppo_update(model_a, None, opt_a, [t_self, t_heur], cfg, torch.device("cpu"),
                      random.Random(0), train_policy=False, peer_opponents={"self"})

    opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3)
    st_b = ppo_update(model_b, None, opt_b, [t_self], cfg, torch.device("cpu"),
                      random.Random(0), train_policy=False, peer_opponents={"self"})

    assert abs(st_a["value_bce"] - st_b["value_bce"]) < 1e-5
    for pa, pb in zip(model_a.value_head.parameters(), model_b.value_head.parameters()):
        assert torch.allclose(pa, pb, atol=1e-5)

    # Full policy update + minibatch with zero peer trajectories stays finite and skips value_bce cleanly.
    opt_c = torch.optim.AdamW(model_c.parameters(), lr=1e-3)
    st_c = ppo_update(model_c, None, opt_c, [t_heur], cfg, torch.device("cpu"),
                      random.Random(0), train_policy=True, peer_opponents={"self"})
    assert "value_bce" not in st_c and np.isfinite(st_c["pg_loss"])


def test_pack_keeps_cached_batch_teams_when_evicting(tiny_ckpt, tmp_path):
    """Regression: a team cached in an earlier batch, and now the oldest entry, must not be evicted
    by the batch that reuses it (rl3 raised KeyError on the team text about once an hour)."""
    from pokebot.rl.train import RLConfig, Trainer
    from pokebot.teams import Team

    class FakePool:
        def validate(self, fmt, texts):
            return [{"packed": f"packed:{t}"} for t in texts]

    tr = Trainer(tmp_path / "rl", RLConfig(baselines="heuristic"), str(tiny_ckpt), {}, log=lambda m: None)
    a, b, c = (Team(n, f"text_{n}") for n in "abc")
    assert tr._pack(FakePool(), [a, b], max_cache=2) == ["packed:text_a", "packed:text_b"]
    assert tr._pack(FakePool(), [a, c], max_cache=2) == ["packed:text_a", "packed:text_c"]
    assert list(tr._packed) == ["text_a", "text_c"]


def test_league_past_per_iter_and_milestones():
    lg = League(LeagueConfig(self_share=0, past_share=1, anchor_share=0, baseline_share=0,
                             max_past=2, past_per_iter=2, milestone_every=10))
    for it in (10, 20, 25, 30, 35):
        lg.add(Member(f"it{it:05d}", "past", ckpt=f"c{it}", winrate=0.5, added_iter=it))

    past = lg.of_kind("past")
    assert [m.added_iter for m in past] == [10, 20, 30, 35]

    rng = random.Random(42)
    active = lg.sample_active_past(rng)
    assert active is not None and len(active) == 2
    assert len({m.name for m in active}) == 2
    active_names = {m.name for m in active}
    draws = {lg.sample(rng, active_past=active) for _ in range(50)}
    assert draws <= active_names


def test_ppo_skips_ref_when_beta_zero(tiny_ckpt):
    from pokebot.encoding.encoder import N_MOVES, N_SLOTS
    from pokebot.imitation.train import load_policy

    model, enc, _ = load_policy(tiny_ckpt)
    ref, _, _ = load_policy(tiny_ckpt)
    calls = {"n": 0}
    handle = ref.history.register_forward_hook(lambda *_a: calls.__setitem__("n", calls["n"] + 1))

    T = 3
    n = 2 * N_SLOTS
    states = {
        "species": np.zeros((T, n), np.int64),
        "items": np.zeros((T, n), np.int64),
        "abilities": np.zeros((T, n), np.int64),
        "moves": np.zeros((T, n, N_MOVES), np.int64),
        "mon_feats": np.zeros((T, n, enc.mon.dim), np.float32),
        "move_feats": np.zeros((T, n, N_MOVES, enc.move.dim), np.float32),
        "global_feats": np.zeros((T, enc.glob.dim), np.float32),
        "belief": np.zeros((T, N_SLOTS, enc.belief_dim), np.float32),
        "action_mask": np.zeros((T, 13), bool),
    }
    states["action_mask"][:, :2] = True
    traj = Trajectory(
        battle=0, side="p1", states=states, prev=np.full(T, 13, np.int64),
        action=np.zeros(T, np.int64), logp=np.full(T, np.log(0.5), np.float32),
        value=np.zeros(T, np.float32), potential=np.zeros(T, np.float32), opponent="self", outcome=1.0,
    )
    cfg = PPOConfig(epochs=1, minibatch_steps=10 ** 6, window=4, target_kl=10.0, temperature=0.65)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    ppo_update(model, ref, opt, [traj], cfg, torch.device("cpu"), random.Random(0), beta=0.0, train_policy=True)
    assert calls["n"] == 0

    ppo_update(model, ref, opt, [traj], cfg, torch.device("cpu"), random.Random(0), beta=0.1, train_policy=False)
    assert calls["n"] == 0

    ppo_update(model, ref, opt, [traj], cfg, torch.device("cpu"), random.Random(0), beta=0.1, train_policy=True)
    assert calls["n"] > 0
    handle.remove()


def test_reload_state_missing_file_is_safe(tiny_ckpt, tmp_path):
    from pokebot.rl.train import RLConfig, Trainer

    tr = Trainer(tmp_path / "fresh", RLConfig(baselines="heuristic"), str(tiny_ckpt), {}, log=lambda m: None)
    assert not (tmp_path / "fresh" / "state.pt").exists()
    tr._reload_state()
    assert tr.iter == 0
