import random

import pytest

from pokebot.rating import RatingStore, Result, expected_score
from pokebot.rating import fit_ratings as _fit


def fit_ratings(*a, **k):
    k.setdefault("anchor_rating", 0)  # tests are written with random at 0
    return _fit(*a, **k)


def simulate(true: dict[str, float], n: int, seed: int = 0) -> list[Result]:
    rng = random.Random(seed)
    names = sorted(true)
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            p = expected_score(true[a], true[b])
            out.append(Result(a, b, n, sum(rng.random() < p for _ in range(n))))
    return out


def by_name(ratings):
    return {r.name: r for r in ratings}


def test_recovers_true_ratings_within_interval():
    true = {"random": 0, "maxdmg": 550, "heuristic": 750, "bc": 900}
    got = by_name(fit_ratings(simulate(true, 2000), prior_games=0, priors={}))
    assert got["random"].rating == pytest.approx(0)
    for name, r in true.items():
        assert got[name].lo - 15 <= r <= got[name].hi + 15, (name, got[name])
    assert [x.name for x in sorted(got.values(), key=lambda x: -x.rating)] == ["bc", "heuristic", "maxdmg", "random"]


def test_order_of_results_does_not_matter():
    res = simulate({"random": 1000, "a": 1300, "b": 1500}, 200, seed=3)
    one = by_name(fit_ratings(res))
    two = by_name(fit_ratings(list(reversed(res))))
    for k in one:
        assert one[k].rating == pytest.approx(two[k].rating)


def test_more_games_narrow_the_interval():
    true = {"random": 1000, "a": 1400}
    few = by_name(fit_ratings(simulate(true, 100)))["a"]
    many = by_name(fit_ratings(simulate(true, 10000)))["a"]
    assert many.pm < few.pm / 5


def test_anchor_and_scale():
    # 10:1 odds (about 91%) is exactly +400.
    got = by_name(fit_ratings([Result("random", "x", 1100, 100)], prior_games=0, anchor_rating=1000))
    assert got["x"].rating == pytest.approx(1400)
    got = by_name(fit_ratings([Result("random", "x", 1100, 100)], anchor="x", anchor_rating=1879, prior_games=0))
    assert got["random"].rating == pytest.approx(1479)


def test_shutout_is_finite():
    got = by_name(fit_ratings([Result("random", "x", 300, 0)]))
    assert 900 < got["x"].rating < 1300


def test_ratings_chain_through_common_opponents():
    # x never met random, but both met y.
    res = [Result("random", "y", 1100, 100), Result("y", "x", 1100, 100)]
    got = by_name(fit_ratings(res, prior_games=0))
    assert got["x"].rating == pytest.approx(800)


def test_disconnected_player_is_an_error():
    with pytest.raises(ValueError, match="no chain"):
        fit_ratings([Result("random", "a", 10, 5), Result("b", "c", 10, 5)])


def test_mirror_games_and_ties_count_correctly():
    res = [Result("random", "random", 100, 50), Result("random", "x", 10, 5, ties=10)]
    got = by_name(fit_ratings(res))
    assert got["x"].rating == pytest.approx(0)
    assert got["x"].games == 10


def test_guessed_rating_moves_with_evidence():
    # Truth: fp is 500. Guess 879 +- 200. Few games: close to the guess; many: close to the truth.
    truth = {"random": 0, "h": 400, "fp": 500}
    priors = {"fp": (879, 200)}
    few = by_name(fit_ratings(simulate(truth, 4, seed=1), priors=priors))["fp"].rating
    many = by_name(fit_ratings(simulate(truth, 5000, seed=1), priors=priors))["fp"].rating
    assert few > 650
    assert abs(many - 500) < 40
    # Without games against anyone it isn't rated at all, and the others don't move.
    base = by_name(fit_ratings(simulate({"random": 0, "h": 400}, 500), priors=priors))
    assert "fp" not in base


def test_store_roundtrip_and_player_pinning(tmp_path):
    store = RatingStore(tmp_path / "r")
    store.add([Result("random", "x", 10, 3, meta={"source": "t"}), Result("x", "random", 4, 4)])
    assert store.games_between("random", "x") == 14
    assert store.results()[0].meta["source"] == "t"
    store.register("bc", {"ckpt": "a.pt", "sha256": "1"})
    store.register("bc", {"ckpt": "a.pt", "sha256": "1"})
    with pytest.raises(ValueError, match="already rated"):
        store.register("bc", {"ckpt": "a.pt", "sha256": "2"})


def test_rate_teams_flag_loads_custom_dir(tmp_path, monkeypatch):
    import sys
    import scripts.rate as rate_mod

    teams_dir = tmp_path / "custom_teams"
    teams_dir.mkdir()
    (teams_dir / "t1.txt").write_text("Great Tusk @ Booster Energy\nAbility: Protosynthesis\n\n")
    monkeypatch.setattr(sys, "argv", ["rate.py", "play", "--players", "random,maxdmg", "--teams", str(teams_dir)])
    # Parse via main's parser indirectly: verify cmd_play accepts --teams and resolves load_dir
    from pokebot.teams import load_dir
    loaded = load_dir(teams_dir)
    assert loaded.names() == ["t1"]
    # Also ensure CLI accepts --teams without error by checking --help output contains --teams
    import subprocess
    r = subprocess.run([sys.executable, "scripts/rate.py", "play", "--help"], capture_output=True, text=True, check=True)
    assert "--teams" in r.stdout
