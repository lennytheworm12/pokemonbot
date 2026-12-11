"""The Showdown bridge's handling of poke-env clients (Metamon): login, team, choice formats."""
import pytest

from pokebot.agents.metamon_bridge import CLIENT_SCRIPT, MetamonAgent
from pokebot.agents.showdown_bridge import ShowdownBridgeAgent, _Client, wsl_path
from pokebot.decision import Decision

REQ = {
    "active": [{"moves": [
        {"move": "Headlong Rush", "id": "headlongrush", "pp": 8, "maxpp": 8, "disabled": False},
        {"move": "Rapid Spin", "id": "rapidspin", "pp": 64, "maxpp": 64, "disabled": False},
    ], "canTerastallize": "Steel"}],
    "side": {"name": "p1", "id": "p1", "pokemon": [
        {"ident": "p1: Great Tusk", "details": "Great Tusk", "condition": "100/100", "active": True},
        {"ident": "p1: Goldy", "details": "Gholdengo", "condition": "100/100", "active": False},
        {"ident": "p1: Ogerpon", "details": "Ogerpon-Wellspring, F", "condition": "100/100", "active": False},
    ]},
}


def decision():
    return Decision.from_wire({"side": "p1", "obs": {"request": REQ}})


def agent():
    a = MetamonAgent.__new__(MetamonAgent)  # no processes: only the translation helpers
    a.decisions = a.fallbacks = 0
    a.label = "mmbridge"
    return a


@pytest.mark.parametrize("cmd,choice", [
    ("/choose move headlongrush", "move 1"),
    ("/choose move rapidspin terastallize", "move 2 terastallize"),
    ("/choose switch gholdengo", "switch 2"),      # poke-env names the species...
    ("/choose switch Goldy", "switch 2"),          # ...a nickname works too
    ("/choose switch ogerponwellspring", "switch 3"),
    ("/team 213", "team 213"),
    ("/choose team 312", "team 312"),
])
def test_poke_env_choices_translate(cmd, choice):
    a = agent()
    assert a._to_choice(decision(), cmd) == choice
    assert a.fallbacks == 0


def test_choose_default_falls_back():
    a = agent()
    d = decision()
    assert a._to_choice(d, "/choose default") == d.legal[0].to_choice()
    assert a.fallbacks == 1


def test_login_is_confirmed_and_team_offer_is_filed():
    c = _Client(0, "mm0", team_file=None)
    reply = ShowdownBridgeAgent._on_message(c, "|/trn mm0,0,")
    assert reply == "|updateuser| mm0|1|1|{}"  # poke-env matches " " + username
    assert c.logins.qsize() == 1
    assert ShowdownBridgeAgent._on_message(c, "|/utm Great Tusk||...") is None
    assert ShowdownBridgeAgent._on_message(c, "|/accept pokebot") is None
    assert c.utm.qsize() == 1 and c.accepted.get_nowait() == "pokebot"
    ShowdownBridgeAgent._on_message(c, "battle-gen9ou-1|/choose move rapidspin|3")
    assert c.choices.get_nowait() == ("battle-gen9ou-1", "/choose move rapidspin|3")


def test_client_command_runs_the_client_script_in_wsl():
    a = MetamonAgent("/home/x/metamon/.venv/bin/python", checkpoint=30, wsl=True, team_preview=False)
    cmd = a.client_command(1, "ws://127.0.0.1:5/c1", "mm1", "/unused")
    assert cmd[0] == "/home/x/metamon/.venv/bin/python"
    assert cmd[2] == wsl_path(CLIENT_SCRIPT)  # /mnt/c/... only when the checkout is on a Windows drive
    assert cmd[cmd.index("--checkpoint") + 1] == "30" and "--no-team-preview" in cmd
