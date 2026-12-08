import random

from pokebot.actions import Action
from pokebot.agents import HeuristicAgent, MaxDamageAgent, RandomAgent
from pokebot.decision import Decision


def decision(moves, opp_hp=1.0, my_hp=1.0, threat_known=None, stab_eff=1.0, speed=(300, 200),
             bench=(), legal=None, boosts=None):
    party = [{"best_dmg": max((m["dmg"][1] for m in moves), default=0), "opp_best_known_dmg": threat_known,
              "opp_stab_eff": stab_eff, "speed": speed[0]}, *bench]
    me_team = [{"hp": my_hp, "boosts": boosts or {}}] + [{"hp": 1.0, "boosts": {}} for _ in bench]
    obs = {
        "request": {},
        "me": {"team": me_team, "conditions": {}},
        "opp": {"team": [{"active": True, "hp": opp_hp, "fainted": False}], "total": 6, "conditions": {}},
    }
    feats = {"moves": moves, "party": party, "opp_speed_est": speed[1]}
    if legal is None:
        legal = [Action(i) for i in range(len(moves))] + [Action(8 + i) for i in range(len(bench))]
    return Decision("p1", obs, feats, legal)


def mv(id_, lo, hi, acc=1.0, prio=0, cat="Physical", tera=None):
    return {"id": id_, "dmg": [lo, hi], "tera_dmg": tera, "accuracy": acc, "priority": prio, "category": cat}


RNG = random.Random(0)


def test_maxdmg_picks_highest_expected():
    d = decision([mv("a", 0.2, 0.3), mv("b", 0.5, 0.6, acc=0.5), mv("c", 0.35, 0.4)])
    assert MaxDamageAgent().choose(d, RNG) == Action(2)  # 0.375 beats 0.275 once accuracy counts


def test_heuristic_takes_the_sure_ko():
    # "big" also KOs but can miss; the heuristic takes the certain one.
    d = decision([mv("big", 0.6, 0.7, acc=0.8), mv("finisher", 0.3, 0.35)], opp_hp=0.3)
    assert HeuristicAgent().choose(d, RNG) == Action(1)


def test_heuristic_prefers_priority_when_outsped_and_in_danger():
    d = decision([mv("strong", 0.5, 0.6), mv("sucker", 0.3, 0.35, prio=1)], opp_hp=0.3, my_hp=0.2,
                 threat_known=0.5, speed=(100, 200))
    assert HeuristicAgent().choose(d, RNG) == Action(1)


def test_heuristic_switches_out_of_a_losing_matchup():
    switch_in = {"best_dmg": 0.6, "opp_best_known_dmg": 0.1, "opp_stab_eff": 0.5, "speed": 400}
    d = decision([mv("weak", 0.05, 0.08)], my_hp=0.4, threat_known=0.8, speed=(100, 200), bench=[switch_in])
    assert HeuristicAgent().choose(d, RNG) == Action(8)


def test_heuristic_sets_up_when_safe():
    moves = [mv("hit", 0.2, 0.25), mv("swordsdance", 0, 0, cat="Status")]
    assert HeuristicAgent().choose(decision(moves, threat_known=0.1), RNG) == Action(1)
    maxed = decision(moves, threat_known=0.1, boosts={"atk": 2})
    assert HeuristicAgent().choose(maxed, RNG) == Action(0)


def test_heuristic_only_teras_for_a_ko():
    moves = [mv("hit", 0.4, 0.5, tera=[0.7, 0.8])]
    legal = [Action(0), Action(4)]
    assert HeuristicAgent().choose(decision(moves, opp_hp=0.6, legal=legal, threat_known=0.6), RNG) == Action(4)
    assert HeuristicAgent().choose(decision(moves, opp_hp=1.0, legal=legal, threat_known=0.6), RNG) == Action(0)


def test_random_is_seeded():
    d = decision([mv("a", 0, 0), mv("b", 0, 0), mv("c", 0, 0)])
    picks = {RandomAgent().choose(d, random.Random(5)) for _ in range(3)}
    assert len(picks) == 1
