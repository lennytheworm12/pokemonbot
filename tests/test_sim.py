"""End-to-end tests against the real Showdown engine. Skipped when Node or the sim's npm
packages are missing."""
import pickle
import random
import shutil

import pytest

from pokebot.agents import AGENTS
from pokebot.sim import BattleSpec, SimError, SimWorker, WorkerPool, play_battles
from pokebot.sim.worker import SIM_DIR
from pokebot.teams import TEAMS_DIR, load_dir

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM_DIR / "node_modules" / "@pkmn" / "sim").exists(),
    reason="needs Node and `npm install` in sim/",
)

FORMAT = "gen9ou"


@pytest.fixture(scope="module")
def pool():
    with WorkerPool(2) as p:
        yield p


@pytest.fixture(scope="module")
def packed(pool):
    teams = load_dir(TEAMS_DIR / FORMAT)
    results = pool.validate(FORMAT, [t.text for t in teams.teams])
    return {t.name: r["packed"] for t, r in zip(teams.teams, results)}


def specs(packed, n, seed=0, p1="a", p2="b"):
    rng = random.Random(seed)
    names = sorted(packed)
    return [BattleSpec(i, packed[rng.choice(names)], packed[rng.choice(names)], rng.getrandbits(128), p1, p2)
            for i in range(n)]


def test_all_pool_teams_are_legal(pool):
    teams = load_dir(TEAMS_DIR / FORMAT)
    for team, res in zip(teams.teams, pool.validate(FORMAT, [t.text for t in teams.teams])):
        assert res["errors"] == [], team.name


def test_validator_rejects_banned_pokemon(pool):
    banned = "Roaring Moon @ Booster Energy\nAbility: Protosynthesis\n- Knock Off\n"
    [res] = pool.validate(FORMAT, [banned + "\n" + banned.replace("Roaring Moon", "Great Tusk")])
    assert res["packed"] is None
    assert any("Roaring Moon" in e for e in res["errors"])


@pytest.mark.parametrize("a,b", [("random", "random"), ("maxdmg", "heuristic")])
def test_battles_finish_with_only_legal_choices(pool, packed, a, b):
    # Random play reaches odd corners (Tera, forced switches, Struggle); any illegal choice raises.
    agents = {"a": AGENTS[a](), "b": AGENTS[b]()}
    results = play_battles(specs(packed, 24, seed=7), agents, pool, per_worker=6)
    assert len(results) == 24
    assert all(r.winner in ("p1", "p2", None) and r.turns > 0 for r in results)


def logs(results):
    # Timestamps ("|t:|...") are the only wall-clock input to a battle log.
    return ["\n".join(l for l in r.log.split("\n") if not l.startswith("|t:|")) for r in results]


def test_same_seed_replays_exactly(pool, packed):
    agents = {"a": AGENTS["random"](), "b": AGENTS["heuristic"]()}
    run1 = play_battles(specs(packed, 4, seed=3), agents, pool, keep_logs=True)
    run2 = play_battles(specs(packed, 4, seed=3), agents, pool, keep_logs=True)
    assert logs(run1) == logs(run2)
    run3 = play_battles(specs(packed, 4, seed=4), agents, pool, keep_logs=True)
    assert logs(run1) != logs(run3)


def test_observation_hides_unrevealed_opponent_info(packed):
    with SimWorker() as w:
        reply = w.request({"op": "advance", "start": [{
            "id": 1, "format": FORMAT, "seed": "sodium," + "0" * 31 + "1",
            "p1": packed["ours_balance"], "p2": packed["opp_stall"], "features": False}]})
        [res] = reply["results"]
        d = next(d for d in res["decisions"] if d["side"] == "p1")
        assert d["obs"]["request"]["teamPreview"]
        # Team preview shows species only: no moves, items or abilities yet.
        assert len(d["obs"]["opp"]["team"]) == 6
        for p in d["obs"]["opp"]["team"]:
            assert p["moves"] == [] and p["item"] is None and p["ability"] is None
        # Our own side is fully known.
        assert all(len(p["moves"]) == 4 and p["item"] for p in d["obs"]["me"]["team"])


def test_invalid_choice_is_an_error_and_worker_survives(packed):
    with SimWorker() as w:
        start = {"id": 9, "format": FORMAT, "seed": "sodium," + "0" * 31 + "2",
                 "p1": packed["ours_balance"], "p2": packed["opp_balance"]}
        w.request({"op": "advance", "start": [start]})
        with pytest.raises(SimError) as e:
            w.request({"op": "advance", "step": [{"id": 9, "choices": {"p1": "move 7"}}]})
        assert e.value.kind == "invalid_choice"
        with pytest.raises(SimError) as e:
            w.request({"op": "advance", "step": [{"id": 12345, "choices": {"p1": "move 1"}}]})
        assert e.value.kind == "unknown_id"
        assert w.request({"op": "ping"})["pong"]


def test_unknown_op_is_reported():
    with SimWorker() as w:
        with pytest.raises(SimError) as e:
            w.request({"op": "nope"})
        assert e.value.kind == "bad_op"


class _Recorder:
    """Wraps an agent and keeps every observation and features dict it was shown."""

    def __init__(self, inner):
        self.inner = inner
        self.needs_features = True
        self.needs_belief = True
        self.needs_protocol = False
        self.seen = {}

    def act_many(self, items):
        for d, _ in items:
            self.seen.setdefault((d.battle[1], d.side), []).append((d.obs, d.features))
        return self.inner.act_many(items)

    def end_battle(self, battle):
        pass

    def protocol_end(self, battle, side, lines):
        pass


def test_belief_dedup_gives_identical_observations_and_encodings(pool, packed):
    # The worker sends unchanged belief entries as {"same": ident}; the runner must rebuild the
    # exact observation, and the encoder (whose belief rows are cached by entry) must not change.
    import json

    import numpy as np

    from pokebot.belief import BeliefFeatures
    from pokebot.encoding.encoder import StateEncoder

    runs = {}
    for dedup in (False, True):
        rec = _Recorder(AGENTS["heuristic"]())
        play_battles(specs(packed, 6, seed=3, p1="r", p2="r"), {"r": rec}, pool, per_worker=3, dedup_belief=dedup)
        runs[dedup] = rec.seen
    assert runs[False].keys() == runs[True].keys()
    enc_plain, enc_cached = StateEncoder(belief=BeliefFeatures()), StateEncoder(belief=BeliefFeatures())
    n = 0
    for key in runs[False]:
        a, b = runs[False][key], runs[True][key]
        assert len(a) == len(b)
        for (oa, fa), (ob, fb) in zip(a, b):
            assert json.dumps(oa) == json.dumps(ob) and json.dumps(fa) == json.dumps(fb)
            ea = enc_plain.encode(json.loads(json.dumps(oa)), fa).as_dict()  # fresh dicts: no cache hits
            eb = enc_cached.encode(ob, fb).as_dict()
            for k in ea:
                assert ea[k].dtype == eb[k].dtype and ea[k].tobytes() == eb[k].tobytes(), k
            n += 1
    assert n > 100


def test_sim_error_survives_pickling():
    """Actor processes send errors back pickled; a SimError that can't be unpickled breaks the pool."""
    e = pickle.loads(pickle.dumps(SimError("internal", "bad handle")))
    assert (e.kind, e.message, str(e)) == ("internal", "bad handle", "[internal] bad handle")


def test_cut_off_reply_reports_worker_death():
    """A reply line cut off mid-JSON (worker died while writing) becomes SimError("worker_died")
    with the exit code and stderr, not a bare JSONDecodeError."""
    import subprocess
    import sys
    import tempfile

    from pokebot.sim.worker import SimError, SimWorker

    w = object.__new__(SimWorker)
    w._stderr = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
    w._stderr.write("FATAL: something broke\n")
    w._proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"])
    w._proc.wait()
    with pytest.raises(SimError) as e:
        w.decode('{"results": [{"id": 1, "decisions": "abc')
    assert e.value.kind == "worker_died"
    assert "exit code 3" in e.value.message and "something broke" in e.value.message
    w._stderr.close()
