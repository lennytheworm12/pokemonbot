"""Imitation learning pipeline: replay conversion (Node tests), shards, window batches, the
policy network, and the learned agent playing in the sim. Skips without Node or PyTorch."""
import random
import shutil
import subprocess

import numpy as np
import pytest

from pokebot.sim.worker import SIM_DIR

torch = pytest.importorskip("torch")

from pokebot.agents import AGENTS  # noqa: E402
from pokebot.agents.learned import PolicyAgent  # noqa: E402
from pokebot.imitation.dataset import (  # noqa: E402
    SHAPED_REWARD_WIN,
    Shard,
    ShardWriter,
    batch_windows,
    compute_shaped_rewards,
    encode_trajectory,
    iterate_batches,
    windows,
)
from pokebot.imitation.train import losses, make_encoder, save_checkpoint, to_device  # noqa: E402
from pokebot.model.policy import PokePolicy, PolicyConfig  # noqa: E402
from pokebot.model.embed import EmbedConfig  # noqa: E402
from pokebot.sim import BattleSpec, WorkerPool, play_battles  # noqa: E402
from pokebot.sim.worker import SimWorker  # noqa: E402
from pokebot.teams import TEAMS_DIR, load_dir  # noqa: E402

needs_node = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM_DIR / "node_modules" / "@pkmn" / "sim").exists(),
    reason="needs Node and `npm install` in sim/",
)
SMALL = PolicyConfig(embed=EmbedConfig(d_model=32, species_dim=16, move_dim=8, item_dim=8, ability_dim=8),
                     entity_layers=1, history_layers=1, heads=2)


@needs_node
def test_node_replay_tests():
    r = subprocess.run(["node", "--test", "test/replay.test.mjs", "test/illusion.test.mjs"], cwd=SIM_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]


@pytest.fixture(scope="module")
def shard_path(tmp_path_factory):
    """Two heuristic battles from our sim, converted from their spectator logs like replays."""
    if shutil.which("node") is None:
        pytest.skip("needs Node")
    teams = load_dir(TEAMS_DIR / "gen9ou")
    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams.teams])]
        specs = [BattleSpec(i, packed[i], packed[i + 1], 100 + i, "a", "b") for i in range(2)]
        results = play_battles(specs, {"a": AGENTS["heuristic"](), "b": AGENTS["maxdmg"]()}, pool, keep_logs=True)
    enc = make_encoder(belief=True)
    out = tmp_path_factory.mktemp("shards")
    writer = ShardWriter(out, per_shard=100)
    with SimWorker() as w:
        reply = w.request({"op": "convert", "replays": [{"id": f"r{r.spec.id}", "log": r.log} for r in results]})
    for res in reply["results"]:
        assert res["ok"], res
        for side, s in res["sides"].items():
            writer.add(encode_trajectory(enc, s["steps"], won=s["won"]),
                       {"id": res["id"], "side": side, "won": s["won"], "rating": 1600})
    return writer.flush()


def test_compute_shaped_rewards_table():
    enc = make_encoder(belief=False)
    sl = enc.mon.slices
    p_i, f_i, hp_i = sl["present"].start, sl["fainted"].start, sl["hp"].start

    def frame(my_hp, opp_hp):
        m = np.zeros((12, enc.mon.dim), np.float32)
        for idx, val in enumerate(my_hp):
            m[idx, p_i] = 1.0
            m[idx, hp_i] = val
            m[idx, f_i] = 1.0 if val <= 0.0 else 0.0
        for idx, val in enumerate(opp_hp):
            m[6 + idx, p_i] = 1.0
            m[6 + idx, hp_i] = val
            m[6 + idx, f_i] = 1.0 if val <= 0.0 else 0.0
        return m

    # Empty and single-step edge cases
    assert compute_shaped_rewards(np.zeros((0, 12, enc.mon.dim), np.float32), True, enc).shape == (0,)
    f0 = frame([1.0] * 6, [1.0] * 6)
    np.testing.assert_allclose(compute_shaped_rewards(f0[None], True, enc), [SHAPED_REWARD_WIN])
    np.testing.assert_allclose(compute_shaped_rewards(f0[None], False, enc), [0.0])

    # Multi-step: opp takes 0.5 dmg (step 0->1), opp faints + we lose 0.4 hp (step 1->2), we heal 0.25 + lose a mon (step 2->3)
    seq = np.stack([
        frame([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        frame([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [0.5, 1.0, 1.0, 1.0, 1.0, 1.0]),
        frame([0.6, 1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        frame([0.0, 1.0, 0.85, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    ])
    r_win = compute_shaped_rewards(seq, True, enc)
    r_loss = compute_shaped_rewards(seq, False, enc)
    expected_steps = [
        0.5,                       # opp -0.5 hp
        0.5 - 0.4 + 2.0,           # opp -0.5 hp & KO (+2.0), we -0.4 hp
        (-0.6 - 0.15) - 2.0,       # we -0.75 hp & lost mon (-2.0)
    ]
    np.testing.assert_allclose(r_win, expected_steps + [SHAPED_REWARD_WIN], atol=1e-5)
    np.testing.assert_allclose(r_loss, expected_steps + [0.0], atol=1e-5)
    # Potential-based telescoping: shaping sum depends only on start and end HP/alive.
    telescoped = (6.0 - 5.0) + (4.85 - 6.0) + 2.0 * ((6 - 5) - (6 - 5))
    assert np.isclose(r_loss[:-1].sum(), telescoped, atol=1e-5)


def test_shard_round_trip_and_windows(shard_path):
    shard = Shard.load(shard_path)
    assert shard.n_traj == 4
    assert shard.n_steps == len(shard.data["action"])
    assert "reward" in shard.data and shard.data["reward"].dtype == np.float32
    assert len(shard.data["reward"]) == shard.n_steps
    for t in range(shard.n_traj):
        _, hi = shard.bounds(t)
        want_terminal = SHAPED_REWARD_WIN if shard.data["traj_won"][t] else 0.0
        assert shard.data["reward"][hi - 1] == pytest.approx(want_terminal)
    labelled = shard.data["action"] >= 0
    assert labelled.mean() > 0.7
    # Every label is legal under the stored mask.
    idx = np.flatnonzero(labelled)
    assert shard.data["action_mask"][idx, shard.data["action"][idx]].all()
    wins = windows(shard, np.arange(shard.n_traj), 8, random.Random(0))
    assert sum(b - a for a, b in wins) == shard.n_steps  # windows tile each trajectory exactly
    b = batch_windows(shard, wins, 8)
    assert b["species"].shape == (len(wins), 8, 12)
    assert b["reward"].shape == (len(wins), 8) and b["reward"].dtype == np.float32
    assert b["done"].shape == (len(wins), 8) and b["done"].dtype == np.bool_
    assert int(b["done"].sum()) == shard.n_traj  # exactly one terminal marker per trajectory
    assert (b["reward"][~b["valid"]] == 0.0).all()
    assert (~b["done"][~b["valid"]]).all()
    assert (b["action"][~b["valid"]] == -1).all()
    # Backward compatibility: shards saved before `reward` existed still load and batch cleanly.
    legacy = Shard({k: v for k, v in shard.data.items() if k != "reward"})
    b_legacy = batch_windows(legacy, wins[:3], 8)
    assert "reward" not in b_legacy and "done" in b_legacy
    # prev_action is the previous step's action within the trajectory.
    a, e = wins[1]
    lo = shard.bounds(int(np.searchsorted(shard.data["traj_start"], a, side="right") - 1))[0]
    if a > lo:
        want = shard.data["action"][a - 1]
        assert b["prev_action"][1, 0] == (want if want >= 0 else 13)


def test_shard_writer_atomic_and_resume_ids(tmp_path):
    from scripts.build_dataset import existing_replay_ids, read_replays
    import gzip
    import json

    enc = make_encoder(belief=False)
    arr = {
        "species": np.zeros((2, 12), np.int16), "items": np.zeros((2, 12), np.int16),
        "abilities": np.zeros((2, 12), np.int16), "moves": np.zeros((2, 12, 4), np.int16),
        "mon_feats": np.zeros((2, 12, enc.mon.dim), np.float16),
        "move_feats": np.zeros((2, 12, 4, enc.move.dim), np.float16),
        "global_feats": np.zeros((2, enc.glob.dim), np.float16),
        "belief": np.zeros((2, 6, 0), np.float16),
        "action_mask": np.ones((2, 13), np.bool_),
        "action": np.zeros(2, np.int8), "kind": np.zeros(2, np.int8),
        "turn": np.array([1, 2], np.int16), "reward": np.array([0.5, 200.0], np.float32),
    }
    w1 = ShardWriter(tmp_path / "shards", per_shard=10)
    w1.add(arr, {"id": "rep-1", "side": "p1", "won": True, "rating": 1600})
    p0 = w1.flush()
    assert p0 is not None and p0.name == "shard-0000.npz"
    assert not list((tmp_path / "shards").glob("*.tmp.npz"))
    # A new writer continues numbering after max existing shard without overwriting.
    w2 = ShardWriter(tmp_path / "shards", per_shard=10)
    w2.add(arr, {"id": "rep-2", "side": "p1", "won": False, "rating": 1500})
    p1 = w2.flush()
    assert p1 is not None and p1.name == "shard-0001.npz"

    seen = existing_replay_ids([tmp_path / "shards"])
    assert seen == {"rep-1", "rep-2"}

    raw = tmp_path / "raw.jsonl.gz"
    with gzip.open(raw, "wt", encoding="utf-8") as fh:
        for rid in ("rep-1", "rep-2", "rep-3"):
            fh.write(json.dumps({"id": rid, "rating": 1600, "uploadtime": 100, "log": ""}) + "\n")
    remaining = [r["id"] for r in read_replays([str(raw)], 0, 0, None, skip_ids=seen)]
    assert remaining == ["rep-3"]


def test_policy_trains_and_masks(shard_path):
    torch.manual_seed(0)
    model = PokePolicy(make_encoder(True), SMALL)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    batch = next(iterate_batches([shard_path], 4, 16, random.Random(0)))
    tb = to_device(batch, torch.device("cpu"))
    first = None
    for _ in range(30):
        loss, st = losses(model, tb, 0.25)
        first = first if first is not None else st["ce"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert st["ce"] < first * 0.7, (first, st["ce"])  # can overfit one batch
    with torch.no_grad():
        out = model(tb)
    probs = torch.softmax(out.logits, -1)
    assert (probs[~tb["action_mask"]] < 1e-6).all()


def test_history_is_causal(shard_path):
    model = PokePolicy(make_encoder(True), SMALL).eval()
    batch = next(iterate_batches([shard_path], 2, 12, random.Random(1)))
    tb = to_device(batch, torch.device("cpu"))
    with torch.no_grad():
        full = model(tb).logits
        cut = {k: (v.clone() if v.dim() >= 2 else v) for k, v in tb.items()}
        for k, v in cut.items():
            if v.dim() >= 2 and v.shape[1] == 12:
                v[:, 6:] = 0 if v.dtype != torch.bool else False
        part = model(cut).logits
    assert torch.allclose(full[:, :6], part[:, :6], atol=1e-4)


@needs_node
def test_policy_agent_plays_legal_games(tmp_path):
    model = PokePolicy(make_encoder(True), SMALL)
    ck = tmp_path / "p.pt"
    save_checkpoint(ck, model, {"belief": True, "train": {"window": 8}})
    agent = PolicyAgent.from_checkpoint(str(ck), greedy=False)
    teams = load_dir(TEAMS_DIR / "gen9ou")
    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams.teams])]
        specs = [BattleSpec(i, packed[i], packed[-1 - i], 5 + i, "bc", "rnd") for i in range(2)]
        results = play_battles(specs, {"bc": agent, "rnd": AGENTS["random"]()}, pool)
    assert len(results) == 2 and all(r.turns > 0 for r in results)
    assert not agent.memory  # forgotten at the end of each battle


def test_build_dataset_counts_nested_stats():
    """Zoroark games report a nested "illusion" group, which the running totals must flatten."""
    import importlib.util
    from collections import Counter
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "build_dataset.py"
    spec = importlib.util.spec_from_file_location("build_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    total: Counter = Counter()
    for stats in ({"labelled": 3, "illusion": {"broken": 1}}, {"labelled": 2}, {"labelled": 1, "illusion": {"broken": 2}}):
        total.update(mod._flat_counts(stats))
    assert total == {"labelled": 6, "illusion_broken": 3}
