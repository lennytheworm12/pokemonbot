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
from pokebot.rl.ppo import PPOConfig, evaluate_trajectories, history_index, ppo_update, returns_and_advantages  # noqa: E402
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
                   baselines="heuristic", ppo=PPOConfig(epochs=1, minibatch_steps=256))
    out = tmp_path / "rl"
    tr = Trainer(out, cfg, str(tiny_ckpt), {"bc": str(tiny_ckpt)}, log=lambda m: None)
    tr.run()
    assert tr.iter == 2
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
        outs.append([(t.battle, t.side, t.outcome, t.action.tolist(), np.round(t.logp, 4).tolist()) for t in trajs])
    assert outs[0] == outs[1] and len(outs[0]) >= 6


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


def test_league_exploiter_and_target_buckets():
    cfg = LeagueConfig(self_share=0, past_share=0, anchor_share=0, baseline_share=0, exploiter_share=0.5,
                       target_share=0.5, max_target=2)
    lg = League(cfg)
    for i, w in [(10, 0.9), (20, 0.9), (30, 0.2)]:
        lg.add(Member(f"t:it{i:05d}", "target", ckpt="t", winrate=w, added_iter=i))
    lg.add(Member("x:a", "exploiter", ckpt="a", winrate=0.95))
    lg.add(Member("x:b", "exploiter", ckpt="b", winrate=0.25))
    assert [m.name for m in lg.of_kind("target")] == ["t:it00020", "t:it00030"]  # newest max_target
    assert lg.newest("target").name == "t:it00030"
    rng = random.Random(1)
    picks = [lg.sample(rng) for _ in range(4000)]
    assert "t:it00010" not in picks
    assert picks.count("t:it00030") > 20 * picks.count("t:it00020")  # PFSP inside each bucket
    assert picks.count("x:b") > 20 * picks.count("x:a")
    # A league saved before these buckets existed loads with them off.
    d = League(LeagueConfig()).to_dict()
    for k in ("exploiter_share", "target_share", "max_target", "max_exploiters"):
        del d["cfg"][k]
    assert League.from_dict(d).cfg.exploiter_share == 0.0


def test_new_buckets_at_zero_share_leave_old_sampling_unchanged():
    """Runs resumed on this code draw exactly the same opponents as before."""
    lg = League(LeagueConfig())
    lg.add(Member("bc2", "anchor", ckpt="a"))
    lg.add(Member("heuristic", "baseline", agent="heuristic"))
    for i in range(5):
        lg.add(Member(f"it{i}", "past", ckpt="p", winrate=0.2 * i, added_iter=i))
    rng = random.Random(3)
    got = [lg.sample(rng) for _ in range(300)]
    rng = random.Random(3)  # the pre-change sampler, inlined
    want = []
    for _ in range(300):
        kind = rng.choices(["self", "past", "anchor", "baseline"], weights=[0.35, 0.30, 0.20, 0.15])[0]
        if kind == "self":
            want.append("self")
            continue
        ms = lg.of_kind(kind)
        w = [max(1e-3, 1 - m.winrate) ** 2.0 for m in ms] if kind == "past" else [1.0] * len(ms)
        want.append(rng.choices(ms, weights=w)[0].name)
    assert got == want


def test_play_style():
    from pokebot.rl.train import play_style

    def traj(actions, masks):
        T = len(actions)
        t = Trajectory(0, "p1", {"action_mask": np.asarray(masks, np.uint8)}, np.zeros(T, np.int64),
                       np.asarray(actions, np.int64), np.zeros(T, np.float32), np.zeros(T, np.float32),
                       np.zeros(T, np.float32))
        return t

    all_ok = [1] * 13
    forced = [0] * 8 + [1] * 5
    a = traj([0, 9, 5, 8], [all_ok, all_ok, all_ok, forced])  # switch by choice once, Tera at decision 3
    b = traj([1, 2], [all_ok, all_ok])
    s = play_style([a, b])
    assert s["switch_rate"] == round(1 / 5, 4)  # the forced switch doesn't count
    assert s["tera_games"] == 0.5 and s["tera_decision"] == 3
    assert s["decisions_per_game"] == 3


@needs_node
def test_exploiter_exports_into_the_main_league(tiny_ckpt, tmp_path):
    """An exploiter run plays only the main run's newest snapshot, freezes a copy into the
    export dir once it scores enough, restarts from init; the main run then picks it up."""
    from pokebot.rl.train import RLConfig, Trainer

    main_snaps = tmp_path / "main" / "snapshots"
    main_snaps.mkdir(parents=True)
    shutil.copy(tiny_ckpt, main_snaps / "it00010.pt")
    exports = tmp_path / "exports"
    lg = LeagueConfig(self_share=0, past_share=0, anchor_share=0, baseline_share=0, target_share=1)
    cfg = RLConfig(iters=2, games_per_iter=4, workers=1, per_worker=8, value_warmup_iters=0, snapshot_every=10,
                   eval_every=2, eval_games=4, eval_vs="target", gate="", baselines="", anchors="",
                   target_dir=str(main_snaps), export_dir=str(exports), export_at=0.0, export_min_games=1,
                   league=lg, ppo=PPOConfig(epochs=1, minibatch_steps=256))
    logs = []
    tr = Trainer(tmp_path / "x1", cfg, str(tiny_ckpt), {}, log=logs.append)
    tr.run()
    assert "t:it00010" in tr.league.members and set(tr.league.members) == {"t:it00010"}
    exported = sorted(p.name for p in exports.glob("*.pt"))
    assert exported == ["x1_it00001.pt", "x1_it00002.pt"] and not list(exports.glob("*.tmp"))
    assert tr.since_reset == 0 and any("reset to the init checkpoint" in m for m in logs)
    assert json.loads((tmp_path / "x1" / "eval.jsonl").read_text().splitlines()[0]).get("t:it00010") is not None
    rec = json.loads((tmp_path / "x1" / "metrics.jsonl").read_text().splitlines()[0])
    assert set(rec["style"]) == {"switch_rate", "tera_games", "tera_decision", "decisions_per_game"}

    main_cfg = RLConfig(iters=1, games_per_iter=4, workers=1, per_worker=8, value_warmup_iters=0, eval_every=10,
                        baselines="", import_dir=str(exports),
                        league=LeagueConfig(self_share=0.5, past_share=0, anchor_share=0, baseline_share=0,
                                            exploiter_share=0.5),
                        ppo=PPOConfig(epochs=1, minibatch_steps=256))
    main = Trainer(tmp_path / "main", main_cfg, str(tiny_ckpt), {}, log=lambda m: None)
    main.run()
    assert {"x:x1_it00001", "x:x1_it00002"} <= set(main.league.members)
    assert sum(m.games for m in main.league.of_kind("exploiter")) > 0


def test_sync_league_push_and_pull(tmp_path):
    import importlib.util
    import subprocess
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("sync_league", Path(__file__).parents[1] / "scripts" / "sync_league.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    releases: dict[str, dict[str, bytes]] = {}
    private = {"v": "true"}

    def fake(args):  # a tiny stand-in for the gh CLI
        if args[0] == "api":
            return private["v"] + "\n"
        op, tag = args[1], args[2]
        if op == "view":
            if tag not in releases:
                raise subprocess.CalledProcessError(1, ["gh", *args])
            return json.dumps({"assets": [{"name": n} for n in releases[tag]]})
        if op == "create":
            releases[tag] = {}
        elif op == "upload":
            p = Path(args[3])
            releases[tag][p.name] = p.read_bytes()
        elif op == "download":
            name, dst = args[args.index("-p") + 1], Path(args[args.index("-D") + 1])
            (dst / name).write_bytes(releases[tag][name])
        return ""

    src = tmp_path / "snaps"
    src.mkdir()
    for n in ("it00010.pt", "it00020.pt", "it00030.pt.tmp"):
        (src / n).write_bytes(n.encode())
    s = mod.Syncer("me/private", run=fake, log=lambda m: None)
    s.check_private()
    assert s.push(src, "it*.pt", "main", latest=1) == ["it00020.pt"]
    assert s.push(src, "it*.pt", "main", latest=1) == []  # already there
    dst = tmp_path / "pulled"
    assert s.pull("main", dst) == ["it00020.pt"] and (dst / "it00020.pt").read_bytes() == b"it00020.pt"
    assert s.pull("main", dst) == [] and s.pull("missing", dst) == []
    private["v"] = "false"
    with pytest.raises(SystemExit):
        s.check_private()
