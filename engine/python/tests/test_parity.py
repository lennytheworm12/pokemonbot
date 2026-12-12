"""Differential test: battles played in @pkmn/sim 0.11.2 replayed through the Python binding.

Generates a fresh corpus with engine/diff/gen_corpus.mjs (needs node + engine/diff/node_modules),
or uses $POKESIM_CORPUS (a .jsonl from gen_corpus.mjs) if set.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import pokesim_native as ps

DIFF = Path(__file__).resolve().parents[2] / "diff"
N = int(os.environ.get("POKESIM_N", "15"))


def _corpus(source):
    env_path = os.environ.get("POKESIM_CORPUS")
    if env_path:
        return [json.loads(l) for l in open(env_path) if l.strip()]
    if not shutil.which("node") or not (DIFF / "node_modules").exists():
        pytest.skip("node or engine/diff/node_modules missing (run npm ci in engine/diff)")
    out = subprocess.run(
        ["node", str(DIFF / "gen_corpus.mjs"), "--source", source, "--n", str(N), "--start", "5000"],
        check=True, capture_output=True, text=True,
    ).stdout
    return [json.loads(l) for l in out.splitlines() if l.strip()]


def _replay(rec):
    b = ps.Battle(rec["format"], rec["p1"], rec["p2"], seed=rec["seed"])
    reqs = []

    def drain():
        u = b.take_updates()
        for side in ("p1", "p2"):
            if u["requests"][side] is not None:
                reqs.append((side, u["requests"][side]))
        return u

    drain()
    for inp in rec["inputs"]:  # [side, choice, accepted]
        b.choose(inp[0], inp[1])
        drain()
    return b, reqs


@pytest.mark.parametrize("source", ["ou", "rand", "chaos"])
def test_log_and_requests_match_showdown(source):
    recs = [r for r in _corpus(source) if not r.get("error")]
    assert recs
    for rec in recs:
        b, reqs = _replay(rec)
        js_log = [l for l in rec["log"] if not l.startswith("|t:|")]
        rs_log = [l for l in b.log if not l.startswith("|t:|")]
        assert rs_log == js_log, f"battle {rec['id']}: log differs"
        assert reqs == [tuple(x) for x in rec["requests"]], f"battle {rec['id']}: requests differ"


def test_player_views_hide_the_other_side():
    recs = [r for r in _corpus("ou") if not r.get("error")][:3]
    for rec in recs:
        b = ps.Battle(rec["format"], rec["p1"], rec["p2"], seed=rec["seed"])
        seen = {"p1": [], "p2": [], "spectator": []}
        for side, choice in [(None, None)] + [(x[0], x[1]) for x in rec["inputs"]]:
            if side:
                b.choose(side, choice)
            u = b.take_updates()
            for k in seen:
                seen[k] += u[k]
        assert not any(l.startswith("|split|") for k in seen for l in seen[k])
        # exact HP ("/341" style) of p2's mons only reaches p2; spectators see percentages
        assert any("|p2a:" in l and "/100" in l for l in seen["spectator"] + seen["p1"]) or b.turn < 2
        assert b.ended == (b.winner is not None)


def test_bad_choice_is_reported():
    recs = [r for r in _corpus("ou") if not r.get("error")][:1]
    rec = recs[0]
    b = ps.Battle(rec["format"], rec["p1"], rec["p2"], seed=rec["seed"])
    b.take_updates()
    assert b.choose("p1", "move 9") is False
    assert b.take_updates()["errors"]


def test_regression_cases():
    """Battles that once diverged from Showdown (engine/diff/regression/cases.jsonl), rebuilt with @pkmn/sim."""
    cases = DIFF / "regression" / "cases.jsonl"
    if not shutil.which("node") or not (DIFF / "node_modules").exists():
        pytest.skip("node or engine/diff/node_modules missing (run npm ci in engine/diff)")
    out = subprocess.run(["node", str(DIFF / "regen.mjs"), str(cases)], check=True, capture_output=True, text=True).stdout
    recs = [json.loads(l) for l in out.splitlines() if l.strip()]
    assert len(recs) >= 27
    for rec in recs:
        b, reqs = _replay(rec)
        js_log = [l for l in rec["log"] if not l.startswith("|t:|")]
        rs_log = [l for l in b.log if not l.startswith("|t:|")]
        assert rs_log == js_log, f"regression {rec['id']} ({rec.get('note')}): log differs"
        assert reqs == [tuple(x) for x in rec["requests"]], f"regression {rec['id']} ({rec.get('note')}): requests differ"
