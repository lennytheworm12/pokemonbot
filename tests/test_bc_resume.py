"""Behavior cloning survives a disconnect: the background batch stream can start anywhere, and a
run that was cut off ends with exactly the weights of one that wasn't."""
import itertools
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pokebot.imitation import train as bc  # noqa: E402
from pokebot.imitation.dataset import ShardWriter, stream_batches  # noqa: E402
from pokebot.model.embed import EmbedConfig  # noqa: E402
from pokebot.model.policy import PolicyConfig  # noqa: E402

TINY = PolicyConfig(  # dropout on, so resuming must restore torch's random state too
    embed=EmbedConfig(d_model=16, species_dim=8, move_dim=8, item_dim=4, ability_dim=4),
    entity_layers=1, history_layers=1, heads=2, dropout=0.1, num_critics=2, num_bins=16)


@pytest.fixture(scope="module")
def shards(tmp_path_factory) -> list[Path]:
    """Three shards of random steps; trajectories of 5 to 25 steps, so some take several windows."""
    enc = bc.make_encoder(belief=True)
    rng = np.random.default_rng(0)
    writer = ShardWriter(tmp_path_factory.mktemp("bc") / "shards", per_shard=12)
    for t in range(36):
        n = int(rng.integers(5, 26))
        writer.add({
            "species": rng.integers(1, 50, (n, 12)).astype(np.int16),
            "items": rng.integers(1, 20, (n, 12)).astype(np.int16),
            "abilities": rng.integers(1, 20, (n, 12)).astype(np.int16),
            "moves": rng.integers(1, 50, (n, 12, 4)).astype(np.int16),
            "mon_feats": rng.random((n, 12, enc.mon.dim)).astype(np.float16),
            "move_feats": rng.random((n, 12, 4, enc.move.dim)).astype(np.float16),
            "global_feats": rng.random((n, enc.glob.dim)).astype(np.float16),
            "belief": rng.random((n, 6, enc.belief_dim)).astype(np.float16),
            "action_mask": np.ones((n, 13), np.bool_),
            "action": rng.integers(0, 13, n).astype(np.int8),
            "kind": np.zeros(n, np.int8),
            "turn": np.arange(n, dtype=np.int16),
            "reward": rng.random(n).astype(np.float32),
        }, {"id": f"g{t}", "side": "p1", "won": bool(t % 2), "rating": 1500 + 10 * t})
    return writer.written


def _same(a, b) -> bool:
    return a[0] == b[0] and all(np.array_equal(a[1][k], b[1][k]) for k in a[1])


def test_stream_continues_from_any_position(shards):
    full = list(stream_batches(shards, 4, 8, seed=3, epochs=2))
    assert len(full) > 12 and {p[0] for p, _ in full} == {0, 1}
    for cut in (1, len(full) // 2, len(full) - 1):
        rest = list(stream_batches(shards, 4, 8, seed=3, epochs=2, start=full[cut - 1][0], loaders=1 + cut % 3))
        assert len(rest) == len(full) - cut
        assert all(_same(a, b) for a, b in zip(full[cut:], rest))


def test_stream_reports_errors_and_stops(shards, tmp_path):
    bad = tmp_path / "broken.npz"
    bad.write_bytes(b"not a shard")
    with pytest.raises(Exception):
        list(stream_batches([bad], 4, 8))
    with pytest.raises(ValueError, match="no shard has"):  # would otherwise loop forever
        list(stream_batches(shards, 10_000, 8, epochs=None))
    endless = stream_batches(shards, 4, 8, epochs=None, queue_size=1)
    assert len(list(itertools.islice(endless, 40))) == 40
    endless.close()


def _cfg(**kw) -> bc.TrainConfig:
    return bc.TrainConfig(**{**dict(epochs=2, batch_size=4, micro_batch=2, window=8, warmup=3, critic_weight=1.0,
                                    ema_decay=0.9, eval_every=4, save_every=3, log_every=5), **kw})


def _run(shards, out, cfg=None, **kw):
    bc.train(shards[:2], shards[2:], out, cfg or _cfg(), TINY, device="cpu", **kw)
    return bc.load_state(out)[0]


def _cut_off_after(monkeypatch, n: int) -> None:
    def stream(*a, **kw):
        for i, item in enumerate(stream_batches(*a, **kw)):
            if i == n:
                raise ConnectionError("runtime disconnected")
            yield item
    monkeypatch.setattr(bc, "stream_batches", stream)


def test_resumed_run_matches_uninterrupted(shards, tmp_path, monkeypatch, capsys):
    want = _run(shards, tmp_path / "whole")
    assert want["step"] > 10
    out = tmp_path / "cut"
    for n in (8, 4):  # two disconnects, neither right after a save
        with monkeypatch.context() as m:
            _cut_off_after(m, n)
            with pytest.raises(ConnectionError):
                _run(shards, out)
    got = _run(shards, out)
    assert "resumed at step 9/" in capsys.readouterr().out
    assert got["step"] == want["step"] and got["sched"] == want["sched"] and got["history"] == want["history"]
    for part in ("model", "ema_model", "target_model"):
        assert all(torch.equal(want[part][k], got[part][k]) for k in want[part]), part
    for name in ("best.pt", "last.pt", "ema.pt"):
        a, b = (torch.load(tmp_path / d / name, weights_only=False)["state_dict"] for d in ("whole", "cut"))
        assert all(torch.equal(a[k], b[k]) for k in a), name


def test_cut_off_state_write_falls_back(shards, tmp_path):
    out = tmp_path / "run"
    state = _run(shards, out)
    newest = max((out / n for n in bc.STATE_FILES),
                 key=lambda p: torch.load(p, map_location="cpu", weights_only=False)["step"])
    newest.write_bytes(newest.read_bytes()[:1000])
    older, slot = bc.load_state(out)
    assert 0 < older["step"] < state["step"] and out / bc.STATE_FILES[slot] == newest
    for n in bc.STATE_FILES:
        (out / n).write_bytes(b"")
    with pytest.raises(RuntimeError, match="no readable training state"):
        bc.load_state(out)


def test_resume_refuses_other_settings(shards, tmp_path):
    out = tmp_path / "run"
    _run(shards, out, _cfg(max_steps=3))
    with pytest.raises(ValueError, match=r"window \(was 8, now 4\)"):
        _run(shards, out, _cfg(max_steps=3, window=4))
    _run(shards, out, _cfg(max_steps=3, micro_batch=4))  # another GPU may need another micro-batch
    assert _run(shards, out, _cfg(max_steps=2, window=4), resume=False)["step"] == 2
