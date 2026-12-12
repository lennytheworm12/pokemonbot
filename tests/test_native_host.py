"""The sim workers give identical output with POKESIM_ENGINE=native (Rust engine) and js.

Skipped unless Node, the sim's npm packages and the built addon (node engine/node/build.mjs)
are present."""
import os
import random
import re
import shutil
import subprocess

import pytest

from pokebot.agents import AGENTS
from pokebot.sim import BattleSpec, WorkerPool, play_battles
from pokebot.sim.worker import SIM_DIR
from pokebot.teams import TEAMS_DIR, load_dir

ADDON = SIM_DIR.parent / "engine" / "node" / "pokesim_node.node"
pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM_DIR / "node_modules" / "@pkmn" / "sim").exists() or not ADDON.exists(),
    reason="needs Node, `npm install` in sim/ and the native addon (node engine/node/build.mjs)",
)


def _run_compare(engine: str, n: int) -> str:
    env = {**os.environ, "POKESIM_ENGINE": engine}
    out = subprocess.run(["node", "scripts/compare_engines.mjs", "--n", str(n)], cwd=SIM_DIR, env=env,
                         capture_output=True, text=True, check=True)
    return out.stdout


def test_host_output_identical():
    # Every decision's observation, belief and features, plus logs and results, hashed per battle.
    assert _run_compare("js", 20) == _run_compare("native", 20)


def _play(engine: str, monkeypatch) -> list:
    monkeypatch.setenv("POKESIM_ENGINE", engine)
    with WorkerPool(2) as pool:
        teams = load_dir(TEAMS_DIR / "gen9ou")
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams.teams])]
        rng = random.Random(7)
        specs = [BattleSpec(i, rng.choice(packed), rng.choice(packed), rng.getrandbits(128), "a", "b") for i in range(12)]
        agents = {"a": AGENTS["heuristic_belief"](), "b": AGENTS["heuristic"]()}
        res = play_battles(specs, agents, pool, per_worker=6, keep_logs=True)
    return sorted((r.spec.id, r.winner, r.turns, r.decisions, re.sub(r"\|t:\|\d+", "|t:|", r.log)) for r in res)


def test_play_battles_identical(monkeypatch):
    assert _play("js", monkeypatch) == _play("native", monkeypatch)
