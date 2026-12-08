import pytest

from pokebot.actions import N_ACTIONS, Action, legal_actions, team_order_choice


def mon(cond="100/100", active=False, **kw):
    return {"ident": "p1: X", "condition": cond, "active": active, **kw}


def move(id_="tackle", pp=10, disabled=False):
    return {"id": id_, "move": id_, "pp": pp, "maxpp": 10, "disabled": disabled}


PARTY = [mon(active=True), mon(), mon("0 fnt"), mon(), mon("30/100 par"), mon()]


def req(moves=None, party=PARTY, **active_kw):
    return {"active": [{"moves": moves or [move() for _ in range(4)], **active_kw}],
            "side": {"pokemon": party}}


CASES = [
    ("four moves and four live switches", req(), [0, 1, 2, 3, 8, 10, 11, 12]),
    ("tera doubles the moves", req(canTerastallize="Fairy"), [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]),
    ("disabled and out-of-pp moves are skipped",
     req(moves=[move(disabled=True), move(pp=0), move(), move()]), [2, 3, 8, 10, 11, 12]),
    ("struggle is always usable", req(moves=[move("struggle", pp=0)]), [0, 8, 10, 11, 12]),
    ("trapped means no switches", req(trapped=True), [0, 1, 2, 3]),
    ("maybe-trapped is treated as trapped", req(maybeTrapped=True), [0, 1, 2, 3]),
    ("forced switch skips the fainted", {"forceSwitch": [True], "side": {"pokemon": PARTY}}, [8, 10, 11, 12]),
    ("revival blessing picks among the fainted",
     {"forceSwitch": [True], "side": {"pokemon": [mon(active=True, reviving=True)] + PARTY[1:]}}, [9]),
    ("forced switch for the other side only", {"forceSwitch": [False], "side": {"pokemon": PARTY}}, []),
    ("waiting", {"wait": True, "side": {"pokemon": PARTY}}, []),
    ("team preview is not in the action space", {"teamPreview": True, "side": {"pokemon": PARTY}}, []),
    ("one mon left, no switches", req(party=[mon(active=True)] + [mon("0 fnt")] * 5), [0, 1, 2, 3]),
]


@pytest.mark.parametrize("name,request_,expected", CASES, ids=[c[0] for c in CASES])
def test_legal_actions(name, request_, expected):
    assert [a.index for a in legal_actions(request_)] == expected


@pytest.mark.parametrize("index,choice", [
    (0, "move 1"), (3, "move 4"), (4, "move 1 terastallize"), (7, "move 4 terastallize"),
    (8, "switch 2"), (12, "switch 6"),
])
def test_choice_strings(index, choice):
    assert Action(index).to_choice() == choice


def test_action_space_is_covered():
    choices = {Action(i).to_choice() for i in range(N_ACTIONS)}
    assert len(choices) == N_ACTIONS


def test_team_order():
    assert team_order_choice([2, 0, 1, 3, 4, 5]) == "team 312456"
    with pytest.raises(AssertionError):
        team_order_choice([0, 0, 1])
