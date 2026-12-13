"""The sim worker's port of the state encoder (sim/src/encode.mjs) must give exactly the arrays
the Python encoder makes from the same decisions: same bytes, every field."""
from __future__ import annotations

import random

import numpy as np
import pytest

from pokebot.agents import AGENTS
from pokebot.agents.base import Agent
from pokebot.decision import Decision
from pokebot.encoding import EncodedState
from pokebot.imitation.train import make_encoder
from pokebot.sim import BattleSpec, WorkerPool, play_battles
from pokebot.teams import TEAMS_DIR, load_dir


class _Both(Agent):
    """Asks the worker for the encoding AND (through a second side) records full decisions:
    plays the heuristic's moves so games look like real ones."""

    needs_features = True
    needs_belief = True
    belief_sets = 1

    def __init__(self, encoder, worker: bool):
        self.encoder = encoder
        self.worker = worker
        self.inner = AGENTS["heuristic_belief"]()
        self.seen: list[Decision] = []

    def worker_encoder(self):
        return ("test-" + str(id(self.encoder)), self.encoder.worker_spec()) if self.worker else None

    def act_many(self, items):
        self.seen += [d for d, _ in items if not d.is_team_preview]
        # Same choices either way: a fixed function of the legal actions and the rng.
        return [self.act(d, rng) for d, rng in items]

    def choose(self, d, rng):
        return d.legal[rng.randrange(len(d.legal))]


def _games(worker: bool, belief: bool, n: int = 12):
    enc = make_encoder(belief)
    teams = load_dir(TEAMS_DIR / "gen9ou").teams
    a = _Both(enc, worker)
    with WorkerPool(2) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams])]
        rng = random.Random(3)
        specs = [BattleSpec(i, packed[rng.randrange(len(packed))], packed[rng.randrange(len(packed))],
                            rng.getrandbits(64), "a", "a") for i in range(n)]
        play_battles(specs, {"a": a}, pool, 4, batch_workers=False)
    a.seen.sort(key=lambda d: (d.battle[1], d.side, len(a.seen)))
    return enc, a.seen


@pytest.mark.parametrize("belief", [True, False])
def test_worker_encoding_matches_python(belief):
    enc, full = _games(False, belief)
    enc2, worker = _games(True, belief)
    assert len(full) == len(worker) > 100
    for d, w in zip(full, worker):
        assert w.encoded is not None and d.encoded is None
        a = enc.encode(d.obs, d.features)
        b = enc2.decode_worker(w.encoded)
        for f in EncodedState.__dataclass_fields__:
            x, y = getattr(a, f), getattr(b, f)
            assert x.dtype == y.dtype and x.shape == y.shape, f
            assert x.tobytes() == y.tobytes(), (f, np.argwhere(x != y)[:5])
        assert w.legal == d.legal
        from pokebot.rl.rollout import material
        assert w.potential == material(d.obs)
