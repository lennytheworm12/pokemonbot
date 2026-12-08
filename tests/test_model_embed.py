import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from pokebot.encoding import StateEncoder, stack  # noqa: E402
from pokebot.model import EmbedConfig, StateEmbedder, to_torch  # noqa: E402

OBS = json.loads((Path(__file__).parent / "data" / "observations.json").read_text())


class Belief:
    dim = 3

    def features(self, obs):
        import numpy as np
        return np.ones((len(obs["opp"]["team"]), 3), np.float32)


@pytest.mark.parametrize("belief", [None, Belief()])
def test_forward_shapes_and_gradients(belief):
    enc = StateEncoder(belief=belief)
    model = StateEmbedder(enc, EmbedConfig(d_model=32))
    batch = to_torch(stack([enc.encode(x["obs"], x["features"]) for x in OBS.values()]))
    out = model(batch)
    assert out.tokens.shape == (3, 13, 32)
    assert out.token_mask.shape == (3, 13) and out.token_mask.all()  # six-a-side teams
    assert out.active_moves.shape == (3, 4, 32)
    out.tokens.sum().backward()
    assert model.species.weight.grad is not None
    assert model.species.weight.grad[0].abs().sum() == 0  # PAD row never learns
