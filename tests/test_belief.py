"""Belief over opponent sets: the Python wrapper, its features, the heuristic's use of it, and
end-to-end runs against the real engine (those skip without Node). The model's own unit tests
are in sim/test/belief.test.mjs; `test_node_belief_tests` runs them."""
import random
import shutil
import subprocess

import numpy as np
import pytest

from pokebot.actions import Action
from pokebot.agents import AGENTS, HeuristicAgent, HeuristicBeliefAgent
from pokebot.belief import BeliefFeatures, OpponentBelief
from pokebot.decision import Decision
from pokebot.sim import BattleSpec, WorkerPool, play_battles
from pokebot.sim.worker import SIM_DIR
from pokebot.teams import TEAMS_DIR, load_dir

needs_node = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM_DIR / "node_modules" / "@pkmn" / "sim").exists(),
    reason="needs Node and `npm install` in sim/",
)


def wire_mon(species="Kingambit", revealed_moves=(), item="", active=False):
    return {
        "ident": f"p2:{species}", "species": species, "known_stats": True,
        "revealed": {"moves": list(revealed_moves), "item": item, "ability": "", "tera": ""},
        "moves": {"suckerpunch": 0.99, "swordsdance": 0.98, "kowtowcleave": 0.6, "ironhead": 0.9, "lowkick": 0.45},
        "items": {"leftovers": 0.4, "blackglasses": 0.3, "airballoon": 0.3},
        "abilities": {"supremeoverlord": 1.0},
        "tera_types": {"Dark": 0.5, "Flying": 0.5},
        "speed": {"min": 136, "p10": 136, "p50": 136, "p90": 199, "max": 199, "p_scarf": 0.0},
        "sets": [
            {"moves": ["suckerpunch", "swordsdance", "kowtowcleave", "ironhead"], "item": "leftovers",
             "ability": "supremeoverlord", "tera": "Dark", "nature": "Adamant",
             "evs": {"hp": 248, "atk": 252, "def": 8, "spa": 0, "spd": 0, "spe": 0}, "p": 0.7},
            {"moves": ["suckerpunch", "swordsdance", "lowkick", "ironhead"], "item": "blackglasses",
             "ability": "supremeoverlord", "tera": "Flying", "nature": "Jolly",
             "evs": {"hp": 0, "atk": 252, "def": 4, "spa": 0, "spd": 0, "spe": 252}, "p": 0.3},
        ],
        "ess": 2.0, "observations": 3,
    }


def obs_with(belief):
    team = [{"species": m["species"], "active": i == 0} for i, m in enumerate(belief or [wire_mon()])]
    obs = {"opp": {"team": team}}
    if belief is not None:
        obs["belief"] = belief
    return obs


def test_wrapper_parses_and_samples():
    b = OpponentBelief.from_obs(obs_with([wire_mon(), wire_mon("Great Tusk")]))
    assert b is not None and len(b.mons) == 2
    mon = b.active(obs_with([wire_mon(), wire_mon("Great Tusk")]))
    assert mon.species == "Kingambit"
    assert mon.most_likely_set().item == "leftovers"
    assert b.by_species("Great Tusk") is b.mons[1]
    rng = random.Random(0)
    draws = [mon.sample(rng).item for _ in range(2000)]
    assert 0.65 < draws.count("leftovers") / len(draws) < 0.75
    assert OpponentBelief.from_obs({"opp": {"team": []}}) is None


def test_belief_features_shape_and_content():
    bf = BeliefFeatures()
    out = bf.features(obs_with([wire_mon(), wire_mon("Great Tusk")]))
    assert out.shape == (2, bf.dim) and out.dtype == np.float32
    assert np.isfinite(out).all()
    row = out[0]
    assert abs(row[:13].sum() - 1.0) < 1e-6  # item slots + "other" sum to 1
    # No belief in the observation: zero rows of the right shape.
    empty = bf.features({"opp": {"team": [{}, {}, {}]}})
    assert empty.shape == (3, bf.dim) and not empty.any()


def heuristic_decision(party_extra, speed=(300, 200)):
    moves = [{"id": "earthquake", "dmg": [0.3, 0.35], "tera_dmg": None, "accuracy": 1.0, "priority": 0, "category": "Physical"}]
    party = [{"best_dmg": 0.35, "opp_best_known_dmg": None, "opp_stab_eff": 1.0, "speed": speed[0], **party_extra}]
    obs = {"request": {}, "me": {"team": [{"hp": 1.0, "boosts": {}}], "conditions": {}},
           "opp": {"team": [{"active": True, "hp": 1.0, "fainted": False}], "total": 6, "conditions": {}}}
    return Decision("p1", obs, {"moves": moves, "party": party, "opp_speed_est": speed[1]}, [Action(0)])


def test_heuristic_reads_belief_fields_when_present():
    h = HeuristicBeliefAgent()
    # Without belief fields: the unseen-STAB guess and the raw speed comparison.
    d = heuristic_decision({})
    assert h._threat(d, 0) == pytest.approx(0.28)
    assert h._faster(d, 0)
    # With them: expected damage of their likely moves, and the probability we outspeed.
    d = heuristic_decision({"opp_best_dmg_exp": 0.62, "p_outspeed": 0.3})
    assert h._threat(d, 0) == pytest.approx(0.62)
    assert not h._faster(d, 0)
    assert HeuristicBeliefAgent.needs_belief and not HeuristicAgent.needs_belief


@needs_node
def test_node_belief_tests():
    r = subprocess.run(["node", "--test", "test/belief.test.mjs"], cwd=SIM_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]


@pytest.fixture(scope="module")
def pool():
    with WorkerPool(2) as p:
        yield p


@pytest.fixture(scope="module")
def packed(pool):
    teams = load_dir(TEAMS_DIR / "gen9ou")
    return {t.name: r["packed"] for t, r in zip(teams.teams, pool.validate("gen9ou", [t.text for t in teams.teams]))}


class Recorder(HeuristicBeliefAgent):
    def __init__(self):
        self.seen = []

    def act(self, d, rng):
        self.seen.append(d)
        return super().act(d, rng)


class PlainRecorder(HeuristicAgent):
    def __init__(self):
        self.seen = []

    def act(self, d, rng):
        self.seen.append(d)
        return super().act(d, rng)


@needs_node
def test_belief_end_to_end(pool, packed):
    rng = random.Random(3)
    names = sorted(packed)
    specs = [BattleSpec(i, packed[rng.choice(names)], packed[rng.choice(names)], rng.getrandbits(64), "b", "h")
             for i in range(6)]
    b, h = Recorder(), PlainRecorder()
    play_battles(specs, {"b": b, "h": h}, pool, per_worker=3)

    # Only the side that asked for a belief gets one.
    assert all("belief" not in d.obs for d in h.seen)
    later = [d for d in b.seen if not d.is_team_preview and d.obs["turn"] >= 5]
    assert later
    for d in later:
        belief = d.belief
        assert len(belief.mons) == len(d.obs["opp"]["team"])
        for mon in belief.mons:
            assert abs(sum(mon.items.values()) - 1.0) < 0.01 or not mon.items
            for m in mon.revealed_moves:
                assert mon.moves[m] == pytest.approx(1.0)
            if mon.revealed_item:
                assert mon.items == {mon.revealed_item: 1.0}
            assert mon.speed["min"] <= mon.speed["p50"] <= mon.speed["max"]
            assert sum(s.p for s in mon.sets) <= 1.0001
        # Features averaged over the belief carry the two extra fields.
        if d.features and not d.request.get("forceSwitch"):
            alive = [p for p in d.features["party"] if p is not None]
            assert all("p_outspeed" in p and "opp_best_dmg_exp" in p for p in alive)
    assert any(m.observations for d in later for m in d.belief.mons), "no soft evidence was collected"
    assert BeliefFeatures().features(later[-1].obs).shape[0] == len(later[-1].obs["opp"]["team"])


def test_compact_usage_stats_format():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "compact_usage_stats.py"
    spec = importlib.util.spec_from_file_location("compact_usage_stats", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    chaos = {"data": {
        "Great Tusk": {
            "usage": 0.27985, "Abilities": {"Protosynthesis": 200.0},
            "Items": {"Heavy-Duty Boots": 100.0, "Booster Energy": 99.0, "nothing": 1.0},
            "Moves": {"Headlong Rush": 190.0, "Rapid Spin": 181.0, "": 5.0, "Ice Spinner": 3.0},
            "Tera Types": {"steel": 55.0, "ice": 145.0},
            "Spreads": {"Jolly:0/252/4/0/0/252": 120.0, "Jolly:0/252/0/0/4/252": 79.0, "Adamant:0/252/0/0/4/252": 1.0},
        },
        "Rare Mon": {"usage": 0.001, "Abilities": {}, "Items": {}, "Moves": {}, "Tera Types": {}, "Spreads": {}},
    }}
    [line] = mod.compact(chaos)
    assert line == ("Great Tusk|2799|protosynthesis:1000|heavydutyboots:500 boosterenergy:495|"
                    "headlongrush:950 rapidspin:905|ice:725 steel:275|"
                    "Jol:0/252/4/0/0/252=600 Jol:0/252/0/0/4/252=395")
