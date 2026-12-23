"""Playing with kept attention keys/values gives what re-running the whole window gives."""
import random

import pytest

torch = pytest.importorskip("torch")

from pokebot.agents.learned import PolicyAgent  # noqa: E402
from pokebot.imitation.train import make_encoder  # noqa: E402
from pokebot.model.embed import EmbedConfig  # noqa: E402
from pokebot.model.history_cache import PAGE  # noqa: E402
from pokebot.model.policy import PokePolicy, PolicyConfig  # noqa: E402

D = 32


def _agent(window, activation="gelu"):
    torch.manual_seed(0)
    cfg = PolicyConfig(embed=EmbedConfig(d_model=D, species_dim=16, move_dim=8, item_dim=8, ability_dim=8),
                       entity_layers=1, history_layers=3, heads=4, activation=activation)
    return PolicyAgent(PokePolicy(make_encoder(belief=True), cfg).double(), make_encoder(belief=True), window=window)


@pytest.mark.parametrize("window,activation", [(3 * PAGE + 1, "gelu"), (4, "relu"), (PAGE, "gelu")])
def test_matches_full_window(window, activation):
    """Battles of different ages in random batches, across page and window boundaries, with
    battles ending and their pages being reused."""
    agent = _agent(window, activation)
    m, rng = agent.model, random.Random(0)
    mems, seen, new_id = {}, {}, 0
    longest = 0
    for _ in range(400):
        while len(mems) < 90:  # more than the first table holds, so it has to grow
            mems[new_id], seen[new_id] = {"steps": []}, []
            new_id += 1
        ids = rng.sample(sorted(mems), rng.randint(1, 60))
        step = torch.randn(len(ids), D, dtype=torch.double)
        for i, s in zip(ids, step):
            seen[i].append(s)
        got = agent._history([mems[i] for i in ids], step)
        for i, g in rng.sample(list(zip(ids, got)), min(8, len(ids))):
            x = torch.stack(seen[i][-window:]).unsqueeze(0)
            want = m.run_history(x, torch.ones(x.shape[:2], dtype=torch.bool))[0, -1]
            assert torch.allclose(g, want, atol=1e-10)
            longest = max(longest, len(seen[i]))
        for i in ids:
            if rng.random() < 0.02:
                agent.memory[("b", "p1")] = mems.pop(i)
                agent.end_battle("b")
    assert longest > window and new_id > 90
    held = sum(len(mem.get("pages", ())) for mem in mems.values())
    assert held + len(agent.history._free) == agent.history._pages  # no page lost or shared
    for mem in mems.values():
        agent.history.release(mem.get("pages", []))
    assert agent.history._pages == 0 and not agent.history._kv  # nothing kept once all battles are over
