"""Internal Elo-scale ratings for our bots, fitted from every head-to-head result at once.

Classic Elo updates ratings one game at a time: everyone starts at some number, the winner
takes points off the loser, and with enough games the ratings settle. That works for humans
whose skill keeps changing, but for frozen bots it has two problems: the result depends on
the order games were played in, and the ratings never stop jittering.

Here we use the model Elo is built on (Bradley-Terry): each player has a rating R, and

    P(A beats B) = 1 / (1 + 10 ** ((R_B - R_A) / 400))

which is the usual Elo expected score (+400 points = 10:1 odds, ~91% expected score). Instead
of nudging ratings game by game, we find the ratings that best explain *all* the results we
have (maximum likelihood), so the answer doesn't depend on game order and adding games only
makes it sharper. Only rating *differences* matter, so one player (the random bot) is pinned
at 400 (our guess at a random player's true strength; Showdown's ladder floors at 1000, so the
ladder itself can't tell us) and everyone else is measured against it. The ± range on each rating is a 95%
interval from the curvature of the likelihood: more games, narrower range.

The results live in a small store (one JSON line per batch of games between two players), so
a new checkpoint only has to play its own games and the whole table is refitted.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

ELO_SCALE = 400 / math.log(10)  # rating points per unit of log-odds
DEFAULT_ANCHOR = "random"
DEFAULT_ANCHOR_RATING = 400.0  # a guess at a random player's true strength (the ladder floors at 1000)

# Starting guesses for players whose public Showdown rating we know: (rating, how unsure).
# They start there and move as games come in: with few games the guess dominates, with many the
# results do. Foul Play: peak 1879 on the gen9ou ladder (80% GXE), from
# https://pmariglia.github.io/posts/foul-play. That was a peak, with its own team and search
# time, hence the wide +-200. Decided with the project owner: use the ladder number as is on our
# scale (random = 0), trusting the external rating over our own pool; it pulls our bots up
# toward ladder-like numbers (on the ladder a random player would sit near 1000, not 0).
PRIORS: dict[str, tuple[float, float]] = {"foulplay": (1879.0, 200.0)}


def expected_score(r_a: float, r_b: float) -> float:
    """Elo expected score of A against B (draws count half)."""
    return 1 / (1 + 10 ** ((r_b - r_a) / 400))


@dataclass(frozen=True)
class Result:
    """A batch of games between two players: A scored `a_score` points out of `n` (win 1, tie 0.5)."""

    a: str
    b: str
    n: int
    a_score: float
    ties: int = 0
    meta: dict = field(default_factory=dict, compare=False)

    def to_json(self) -> dict:
        return {"a": self.a, "b": self.b, "n": self.n, "a_score": self.a_score, "ties": self.ties, **self.meta}

    @staticmethod
    def from_json(d: dict) -> "Result":
        d = dict(d)
        return Result(d.pop("a"), d.pop("b"), int(d.pop("n")), float(d.pop("a_score")), int(d.pop("ties", 0)), d)


@dataclass(frozen=True)
class Rating:
    name: str
    rating: float
    lo: float  # 95% interval, relative to the anchor
    hi: float
    games: int
    score: float  # points scored / games, against whoever it played

    @property
    def pm(self) -> float:
        return (self.hi - self.lo) / 2


def fit_ratings(results: Iterable[Result], anchor: str = DEFAULT_ANCHOR,
                anchor_rating: float = DEFAULT_ANCHOR_RATING, prior_games: float = 1.0,
                players: Iterable[str] | None = None,
                priors: dict[str, tuple[float, float]] | None = None) -> list[Rating]:
    """Maximum-likelihood Elo-scale ratings from head-to-head results, best first.

    prior_games: each pair that has met gets this many extra virtual games scored as a draw.
    It keeps a 100%-0% record finite (300-0 is about +1100) and barely moves anything else.
    players: only rate these (default: everyone in the results). Mirror games (A vs A) are ignored.
    priors: name -> (guessed rating, sd). That player starts at the guess and is pulled toward it
    as if by a Gaussian prior; its games move it away as evidence piles up. Default PRIORS.
    """
    priors = PRIORS if priors is None else priors
    results = [r for r in results if r.a != r.b and r.n > 0]
    names = sorted(set(players) if players is not None else {p for r in results for p in (r.a, r.b)})
    if players is not None:
        results = [r for r in results if r.a in names and r.b in names]
    if anchor not in names:
        raise ValueError(f"anchor {anchor!r} has no games among the rated players")
    idx = {n: i for i, n in enumerate(names)}
    k = len(names)
    wins = np.zeros((k, k))  # wins[i, j] = points i scored against j
    games = np.zeros((k, k))
    for r in results:
        i, j = idx[r.a], idx[r.b]
        wins[i, j] += r.a_score
        wins[j, i] += r.n - r.a_score
        games[i, j] += r.n
        games[j, i] += r.n
    real_games, real_wins = games.sum(1), wins.sum(1)
    met = games > 0
    games = games + prior_games * met
    wins = wins + prior_games / 2 * met

    # Everyone must be linked to the anchor through a chain of games, or their rating is undefined.
    seen, todo = {idx[anchor]}, [idx[anchor]]
    while todo:
        i = todo.pop()
        for j in np.flatnonzero(met[i]):
            if j not in seen:
                seen.add(int(j))
                todo.append(int(j))
    if len(seen) < k:
        lost = [names[i] for i in range(k) if i not in seen]
        raise ValueError(f"no chain of games links {lost} to the anchor {anchor!r}; play them against a rated bot")

    # Newton's method on the log-likelihood, in natural log-odds units, anchor held at 0.
    free = np.array([i for i in range(k) if i != idx[anchor]], dtype=int)
    prior_mean, prior_prec = np.zeros(k), np.zeros(k)  # in log-odds units, relative to the anchor
    for name, (mean, sd) in priors.items():
        if name in idx and name != anchor:
            prior_mean[idx[name]] = (mean - anchor_rating) / ELO_SCALE
            prior_prec[idx[name]] = (ELO_SCALE / sd) ** 2
    theta = np.where(prior_prec > 0, prior_mean, 0.0)
    hess = np.zeros((k, k))
    for _ in range(200):
        p = 1 / (1 + np.exp(theta[None, :] - theta[:, None]))  # p[i, j] = P(i beats j)
        grad = (wins - games * p).sum(1) - prior_prec * (theta - prior_mean)
        w = games * p * p.T
        hess = w - np.diag(w.sum(1) + prior_prec)  # negative definite on the free players
        if len(free) == 0:
            break
        step = np.linalg.solve(-hess[np.ix_(free, free)], grad[free])
        step = np.clip(step, -2, 2)  # damp the first steps when ratings are far apart
        theta[free] += step
        if np.max(np.abs(step)) < 1e-10:
            break

    sd = np.zeros(k)
    if len(free):
        cov = np.linalg.inv(-hess[np.ix_(free, free)])
        sd[free] = np.sqrt(np.clip(np.diag(cov), 0, None))
    out = []
    for i, name in enumerate(names):
        r = anchor_rating + ELO_SCALE * theta[i]
        h = 1.96 * ELO_SCALE * sd[i]
        g = int(round(real_games[i]))
        out.append(Rating(name, r, r - h, r + h, g, real_wins[i] / g if g else float("nan")))
    return sorted(out, key=lambda x: -x.rating)


def format_table(ratings: list[Rating], anchor: str = DEFAULT_ANCHOR) -> str:
    w = max([len(r.name) for r in ratings] + [6])
    lines = [f"{'#':>2}  {'player':<{w}}  {'rating':>6}  {'95% range':>11}  {'games':>6}  {'score':>6}"]
    for n, r in enumerate(ratings, 1):
        rng = "(anchor)" if r.name == anchor else f"±{r.pm:.0f}"
        lines.append(f"{n:>2}  {r.name:<{w}}  {r.rating:6.0f}  {rng:>11}  {r.games:>6}  {r.score:6.1%}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- results store

def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RatingStore:
    """Results and player definitions on disk, in a directory (default results/ratings/):

    results.jsonl  one line per batch of games: {"a", "b", "n", "a_score", "ties", ...}
    players.json   name -> {"agent": "heuristic"} or {"ckpt": "runs/bc2/best.pt", "sha256": ...}

    A checkpoint is pinned by its file hash, so overwriting runs/x/best.pt and reusing the name
    is caught instead of silently mixing two different bots' results.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.results_path = self.root / "results.jsonl"
        self.players_path = self.root / "players.json"

    def players(self) -> dict[str, dict]:
        if not self.players_path.exists():
            return {}
        return json.loads(self.players_path.read_text())

    def register(self, name: str, spec: dict) -> None:
        """Add a player, or check that a known one still means the same bot."""
        players = self.players()
        old = players.get(name)
        if old is not None:
            if old != spec:
                raise ValueError(f"player {name!r} is already rated as {old}, not {spec}; pick a new name")
            return
        players[name] = spec
        self.root.mkdir(parents=True, exist_ok=True)
        self.players_path.write_text(json.dumps(players, indent=2) + "\n")

    def results(self) -> list[Result]:
        if not self.results_path.exists():
            return []
        with open(self.results_path) as f:
            return [Result.from_json(json.loads(line)) for line in f if line.strip()]

    def add(self, results: Iterable[Result]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.results_path, "a") as f:
            for r in results:
                d = r.to_json()
                d.setdefault("time", time.strftime("%Y-%m-%dT%H:%M:%S"))
                f.write(json.dumps(d) + "\n")

    def games_between(self, a: str, b: str) -> int:
        return sum(r.n for r in self.results() if {r.a, r.b} == {a, b})
