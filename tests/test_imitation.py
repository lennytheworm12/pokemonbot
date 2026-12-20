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
from pokebot.imitation.dataset import Shard, ShardWriter, batch_windows, encode_trajectory, iterate_batches, windows  # noqa: E402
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
            writer.add(encode_trajectory(enc, s["steps"]), {"id": res["id"], "side": side, "won": s["won"], "rating": 1600})
    return writer.flush()


def test_shard_round_trip_and_windows(shard_path):
    shard = Shard.load(shard_path)
    assert shard.n_traj == 4
    assert shard.n_steps == len(shard.data["action"])
    labelled = shard.data["action"] >= 0
    assert labelled.mean() > 0.7
    # Every label is legal under the stored mask.
    idx = np.flatnonzero(labelled)
    assert shard.data["action_mask"][idx, shard.data["action"][idx]].all()
    wins = windows(shard, np.arange(shard.n_traj), 8, random.Random(0))
    assert sum(b - a for a, b in wins) == shard.n_steps  # windows tile each trajectory exactly
    b = batch_windows(shard, wins[:5], 8)
    assert b["species"].shape == (5, 8, 12)
    assert (b["action"][~b["valid"]] == -1).all()
    # prev_action is the previous step's action within the trajectory.
    a, e = wins[1]
    lo = shard.bounds(int(np.searchsorted(shard.data["traj_start"], a, side="right") - 1))[0]
    if a > lo:
        want = shard.data["action"][a - 1]
        assert b["prev_action"][1, 0] == (want if want >= 0 else 13)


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
