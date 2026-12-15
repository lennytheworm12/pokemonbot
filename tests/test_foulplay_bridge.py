"""The Foul Play bridge's translation pieces (no Foul Play install needed), plus the sim's raw
protocol output that the bridge relays."""
import random
import shutil

import pytest

from pokebot.agents import AGENTS
from pokebot.agents.base import Agent
from pokebot.agents.foulplay import FoulPlayAgent, _Battle, request_species, team_species
from pokebot.decision import Decision
from pokebot.teams import TEAMS_DIR, load_dir

REQ = {
    "active": [{"moves": [
        {"move": "Headlong Rush", "id": "headlongrush", "pp": 8, "maxpp": 8, "disabled": False},
        {"move": "Rapid Spin", "id": "rapidspin", "pp": 64, "maxpp": 64, "disabled": False},
        {"move": "Ice Spinner", "id": "icespinner", "pp": 24, "maxpp": 24, "disabled": False},
        {"move": "Stealth Rock", "id": "stealthrock", "pp": 32, "maxpp": 32, "disabled": False},
    ], "canTerastallize": "Steel"}],
    "side": {"name": "p1", "id": "p1", "pokemon": [
        {"ident": "p1: Great Tusk", "details": "Great Tusk", "condition": "100/100", "active": True},
        {"ident": "p1: Gholdengo", "details": "Gholdengo", "condition": "100/100", "active": False},
    ]},
}


def decision(req=REQ):
    return Decision.from_wire({"side": "p1", "obs": {"request": req}})


def agent():
    a = FoulPlayAgent.__new__(FoulPlayAgent)  # no processes: only the translation helpers
    a.decisions = a.fallbacks = 0
    return a


def test_team_species_matches_request_species():
    for team in load_dir(TEAMS_DIR / "gen9ou").teams:
        assert len(team_species(team.text)) == 6, team.name
    text = "Tusky (Great Tusk) @ Booster Energy\nAbility: Protosynthesis\n\nGholdengo @ Choice Scarf\n"
    assert team_species(text) == request_species(REQ) == {"greattusk", "gholdengo"}
    crlf = text.replace("\n", "\r\n")
    assert team_species(crlf) == {"greattusk", "gholdengo"}


def test_team_for_matches_showdown_forme_expansion():
    a = agent()
    t1 = "Keldeo @ Choice Specs\nAbility: Justified\n- Secret Sword\n\nGreat Tusk @ Booster Energy\n"
    t2 = "Gholdengo @ Air Balloon\nAbility: Good as Gold\n\nKingambit @ Leftovers\n"
    a.teams = {team_species(t): t for t in (t1, t2)}
    req = {"active": REQ["active"], "side": {"name": "p1", "id": "p1", "pokemon": [
        {"ident": "p1: Keldeo", "details": "Keldeo-Resolute", "condition": "100/100", "active": True},
        {"ident": "p1: Great Tusk", "details": "Great Tusk", "condition": "100/100", "active": False},
    ]}}
    out = a.team_for(decision(req))
    assert "Keldeo-Resolute @ Choice Specs" in out


@pytest.mark.parametrize("cmd,choice", [
    ("/choose move headlongrush|7", "move 1"),
    ("/choose move icespinner terastallize|7", "move 3 terastallize"),
    ("/switch 2|7", "switch 2"),
    ("/team 213456|1", "team 213456"),
])
def test_choices_translate(cmd, choice):
    assert agent()._to_choice(decision(), cmd) == choice


def test_struggle_with_tera_drops_the_tera():
    req = {"active": [{"moves": [{"move": "Struggle", "id": "struggle", "target": "randomNormal"}]}],
           "side": REQ["side"]}
    a = agent()
    assert a._to_choice(decision(req), "/choose move struggle terastallize|4") == "move 1"
    assert a.fallbacks == 0


def test_unknown_choice_falls_back_to_a_legal_one():
    a = agent()
    d = decision()
    assert a._to_choice(d, "/choose move hyperbeam|3") == d.legal[0].to_choice()
    assert a.fallbacks == 1


def test_names_are_rewritten_for_foul_play():
    b = _Battle(client=None, tag="battle-gen9ou-1", side="p2", names={"p2": "fp0", "p1": "pokebot"})
    lines = ["|player|p1|p1||", "|player|p2|p2||", "|move|p1a: Great Tusk|Rapid Spin|p2a: Kingambit", "|win|p2"]
    assert FoulPlayAgent._rename(b, lines) == [
        "|player|p1|pokebot||", "|player|p2|fp0||", lines[2], "|win|fp0"]


class _Recorder(Agent):
    needs_protocol = True

    def __init__(self):
        self.seen, self.ends = [], []
        self.inner = AGENTS["random"]()

    def act(self, d, rng):
        self.seen.append(d.protocol)
        return self.inner.act(d, rng)

    def protocol_end(self, battle, side, lines):
        self.ends.append(lines)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node and `npm install` in sim/")
def test_sim_sends_raw_protocol_to_agents_that_ask():
    from pokebot.sim import BattleSpec, WorkerPool, play_battles
    from pokebot.sim.worker import SIM_DIR

    if not (SIM_DIR / "node_modules" / "@pkmn" / "sim").exists():
        pytest.skip("needs `npm install` in sim/")
    teams = load_dir(TEAMS_DIR / "gen9ou").teams
    rec = _Recorder()
    with WorkerPool(1) as pool:
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams])]
        spec = BattleSpec(0, packed[0], packed[1], random.Random(3).getrandbits(128), "rec", "rnd")
        [res] = play_battles([spec], {"rec": rec, "rnd": AGENTS["random"]()}, pool)
    first = rec.seen[0]
    assert first["request"].startswith("|request|") and "teamPreview" in first["request"]
    assert any(ln.startswith("|player|p1|") for ln in first["lines"]) and any("clearpoke" in ln for ln in first["lines"])
    assert any(ln.startswith("|turn|") for p in rec.seen[1:] for ln in p["lines"])
    assert len(rec.ends) == 1 and any(ln.startswith(("|win|", "|tie")) for ln in rec.ends[0])
