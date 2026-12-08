"""Variants against the real Showdown validator and engine. Skipped without Node / npm packages."""
import json
import random
import shutil
from pathlib import Path

import pytest

from pokebot.agents import AGENTS
from pokebot.sim import BattleSpec, WorkerPool, play_battles
from pokebot.sim.worker import SIM_DIR
from pokebot.teams import TEAMS_DIR, FixedPool, load_dir
from pokebot.usage import parse_stats
from pokebot.variants import VariantConfig, build_variant_source

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM_DIR / "node_modules" / "@pkmn" / "sim").exists(),
    reason="needs Node and `npm install` in sim/",
)
FORMAT = "gen9ou"
SAMPLE = Path(__file__).parent / "data" / "gen9ou_stats_sample.json"


@pytest.fixture(scope="module")
def pool():
    with WorkerPool(2) as p:
        yield p


@pytest.fixture(scope="module")
def built(pool):
    base = FixedPool(tuple(t for t in load_dir(TEAMS_DIR / FORMAT).teams if t.name.startswith("opp_")))
    stats = parse_stats(json.loads(SAMPLE.read_text()), FORMAT)
    return build_variant_source(FORMAT, pool, base, VariantConfig(keep_base=0.0, swap_rate=0.4), stats)


def test_dex_lookup(pool):
    info = pool.dex(species=["Ogerpon-Wellspring", "Nope"], moves=["Trick"])
    assert info["species"]["Ogerpon-Wellspring"]["baseSpecies"] == "Ogerpon"
    assert info["species"]["Nope"] == {"exists": False}
    assert info["moves"]["Trick"]["category"] == "Status"


def test_pruning_drops_banned_species_and_keeps_masked_ogerpon(built):
    src, dropped = built
    assert "Roaring Moon" in dropped["species"]
    assert "Roaring Moon" not in src.generator.stats
    assert "Ogerpon-Wellspring" in src.generator.stats  # legal only with its mask; probes must allow that
    assert not src.generator.stats["Raging Bolt"].zero_atk_iv  # event-only: fixed IVs


def test_every_sampled_variant_is_legal(built, pool):
    src, _ = built
    teams = src.sample_many(150, random.Random(11))
    assert sum(1 for t in teams if t.changes) > 100
    results = pool.validate(FORMAT, [t.text for t in teams])
    assert [r["errors"] for r in results if r["errors"]] == []
    assert src.stats["fallbacks"] == 0 and src.stats["rejected"] == 0


def test_variants_play_full_battles(built, pool):
    src, _ = built
    ours = load_dir(TEAMS_DIR / FORMAT).get("ours_balance")
    opp = src.build_pool(8, seed=5)
    packed = [r["packed"] for r in pool.validate(FORMAT, [ours.text] + [t.text for t in opp.teams])]
    specs = [BattleSpec(i, packed[0], packed[1 + i], 1000 + i, "a", "b") for i in range(8)]
    results = play_battles(specs, {"a": AGENTS["heuristic"](), "b": AGENTS["heuristic"]()}, pool, per_worker=4)
    assert len(results) == 8 and all(r.turns > 0 for r in results)
