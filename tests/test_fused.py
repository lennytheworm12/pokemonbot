"""Same-shaped networks scored in one call play exactly the games they play on their own."""
import random
import shutil

import pytest

torch = pytest.importorskip("torch")

from pokebot.agents.fused import fuse_agents  # noqa: E402
from pokebot.agents.learned import PolicyAgent  # noqa: E402
from pokebot.imitation.train import make_encoder  # noqa: E402
from pokebot.model.embed import EmbedConfig  # noqa: E402
from pokebot.model.fused import FusedPolicies  # noqa: E402
from pokebot.model.policy import STEP_KEYS, PokePolicy, PolicyConfig  # noqa: E402
from pokebot.sim import BattleSpec, WorkerPool, play_battles  # noqa: E402
from pokebot.sim.worker import SIM_DIR  # noqa: E402
from pokebot.teams import TEAMS_DIR, load_dir  # noqa: E402

needs_node = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM_DIR / "node_modules" / "@pkmn" / "sim").exists(),
    reason="needs Node and `npm install` in sim/",
)
D = 32


def _model(seed, activation="gelu", num_critics=0):
    torch.manual_seed(seed)
    emb = EmbedConfig(d_model=D, species_dim=16, move_dim=8, item_dim=8, ability_dim=8, activation=activation)
    return PokePolicy(make_encoder(belief=True), PolicyConfig(
        embed=emb, entity_layers=2, history_layers=2, heads=4, activation=activation, num_critics=num_critics)).eval()


@pytest.mark.parametrize("activation,num_critics", [("relu", 0), ("gelu", 2)])
def test_network_matches_each_model(activation, num_critics):
    K, N, T = 3, 5, 7
    models = [_model(i, activation, num_critics).double() for i in range(K)]
    net = FusedPolicies(models)
    enc = models[0].embedder
    g = torch.Generator().manual_seed(0)

    def ids(size, *shape):
        return torch.randint(0, size, (K, N, *shape), generator=g)  # 0 = empty slot

    def feats(*shape):
        return torch.randn(K, N, *shape, generator=g, dtype=torch.double).float()

    move_in = enc.move_mlp[0].in_features - enc.cfg.move_dim
    mon_in = enc.mon_mlp[0].in_features - enc.cfg.species_dim - enc.cfg.item_dim - enc.cfg.ability_dim - D - enc.belief_dim
    flat = {"species": ids(9, 12), "items": ids(9, 12), "abilities": ids(9, 12), "moves": ids(9, 12, 4),
            "mon_feats": feats(12, mon_in), "move_feats": feats(12, 4, move_in),
            "global_feats": feats(enc.global_mlp[0].in_features), "belief": feats(6, enc.belief_dim)}
    assert set(flat) == set(STEP_KEYS)
    prev = torch.randint(0, 14, (K, N), generator=g)
    # PokePolicy.encode_steps casts its inputs to float32; feed doubles so both sides use doubles.
    for m in models:
        m.embedder.register_forward_pre_hook(
            lambda _m, a: ({k: v.double() if v.is_floating_point() else v for k, v in a[0].items()},))
    with torch.no_grad():
        step, tokens, moves = net.encode_steps(flat, prev)
        windows = torch.randn(K, N, T, D, dtype=torch.double, generator=g)
        h = net.full_windows(windows)
        logits = net.score(h, tokens, moves)
        for k, m in enumerate(models):
            s, t, mv = m.encode_steps({q: v[k] for q, v in flat.items()}, prev[k])
            assert torch.allclose(step[k], s, atol=1e-10) and torch.allclose(moves[k], mv, atol=1e-10)
            real = torch.cat([flat["species"][k] != 0, torch.ones(N, 1, dtype=torch.bool)], 1)
            assert torch.allclose(tokens[k][real], t[real], atol=1e-10)  # nothing reads empty slots
            want = m.run_history(windows[k], torch.ones(N, T, dtype=torch.bool))[:, -1]
            assert torch.allclose(h[k], want, atol=1e-10)
            assert torch.allclose(logits[k], m.score(want, tokens[k], mv), atol=1e-10)


def test_only_plain_agents_of_one_shape_are_grouped():
    from pokebot.rl.rollout import RolloutAgent

    enc = make_encoder(belief=True)
    agents = {"a": PolicyAgent(_model(0), enc), "b": PolicyAgent(_model(1), enc),
              "other shape": PolicyAgent(_model(2, num_critics=0, activation="relu"), enc),
              "other window": PolicyAgent(_model(3), enc, window=8), "learner": RolloutAgent(_model(4), enc)}
    groups = fuse_agents(agents)
    assert set(groups) == {"a", "b"} and groups["a"] is groups["b"]


@needs_node
def test_same_games_as_separate_calls():
    """Greedy and sampling agents, battles longer than the window, uneven numbers of decisions."""
    teams = load_dir(TEAMS_DIR / "gen9ou")
    enc = make_encoder(belief=True)
    outs = []
    with WorkerPool(2) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams.teams])]
        rng = random.Random(0)
        names = ["a", "b", "c", "a", "b", "a"]
        specs = [BattleSpec(i, rng.choice(packed), rng.choice(packed), i, names[i % 6], names[(i * 5 + 1) % 6])
                 for i in range(10)]
        for fuse in (False, True):
            agents = {"a": PolicyAgent(_model(0), enc, window=12, greedy=False, temperature=0.5),
                      "b": PolicyAgent(_model(1), enc, window=12),
                      "c": PolicyAgent(_model(2), enc, window=12, greedy=False, temperature=1.5)}
            res = play_battles(specs, agents, pool, per_worker=4, keep_logs=True, fuse=fuse)
            logs = ["\n".join(x for x in r.log.split("\n") if not x.startswith("|t:|")) for r in res]  # clock time
            outs.append([(r.winner, r.turns, r.decisions, log) for r, log in zip(res, logs)])
            assert all(not a.memory and not a.history.kv for a in agents.values())
    assert max(o[1] for o in outs[0]) > 12
    assert outs[0] == outs[1]
