"""Variant generator logic on a sample of real Gen 9 OU usage stats; no simulator needed."""
import json
import random
from pathlib import Path

import pytest

from pokebot.team_format import parse_team
from pokebot.teams import TEAMS_DIR, FixedPool, load_dir
from pokebot.usage import DexFacts, parse_stats
from pokebot.variants import CHOICE_ITEMS, STATUS_OK_UNDER_CHOICE, VariantConfig, VariantGenerator, VariantSource

SAMPLE = Path(__file__).parent / "data" / "gen9ou_stats_sample.json"
STATUS = {"Protect", "Toxic", "Will-O-Wisp", "Stealth Rock", "Spikes", "Toxic Spikes", "Recover", "Roost",
          "Swords Dance", "Dragon Dance", "Bulk Up", "Calm Mind", "Nasty Plot", "Trick", "Encore", "Taunt",
          "Substitute", "Defog", "Thunder Wave", "Slack Off", "Whirlwind", "Haze", "Wish", "Teleport",
          "Chilly Reception", "Sticky Web", "Memento", "Shore Up", "Spore", "Quiver Dance", "Moonlight",
          "Glare", "Parting Shot", "Agility", "Tidy Up", "Leech Seed", "Destiny Bond", "Healing Wish",
          "Switcheroo", "Shed Tail", "Strength Sap", "Synthesis", "Rest", "Sleep Talk", "Trick Room",
          "Coil", "Iron Defense", "Hone Claws", "Victory Dance", "Dragon Dance", "Torment"}
SPECIAL = {"Make It Rain", "Shadow Ball", "Psyshock", "Moonblast", "Surf", "Freeze-Dry", "Earth Power",
           "Hydro Pump", "Thunderbolt", "Volt Switch", "Draco Meteor", "Flamethrower", "Fire Blast",
           "Sludge Bomb", "Focus Blast", "Dark Pulse", "Psychic Noise", "Ice Beam", "Air Slash"}


def _category(move: str) -> str:
    return "Status" if move in STATUS else "Special" if move in SPECIAL else "Physical"


@pytest.fixture(scope="module")
def stats():
    return parse_stats(json.loads(SAMPLE.read_text()), "gen9ou")


@pytest.fixture(scope="module")
def dex(stats):
    # The real run asks the sim; here a hand-made table is enough to exercise the rules.
    bases = {n: n.split("-")[0] if n.startswith("Ogerpon") else n for n in stats.species}
    moves = {m for s in stats.species.values() for m in s.moves}
    return DexFacts(bases, {m: _category(m) for m in moves})


@pytest.fixture(scope="module")
def base():
    return FixedPool(tuple(t for t in load_dir(TEAMS_DIR / "gen9ou").teams if t.name.startswith("opp_")))


def source(stats, dex, base, **cfg):
    return VariantSource(base, VariantGenerator(stats, dex, VariantConfig(**cfg)))


def test_same_seed_same_teams(stats, dex, base):
    a = [t.text for t in source(stats, dex, base).sample_many(50, random.Random(3))]
    b = [t.text for t in source(stats, dex, base).sample_many(50, random.Random(3))]
    c = [t.text for t in source(stats, dex, base).sample_many(50, random.Random(4))]
    assert a == b and a != c


def test_variants_are_six_distinct_species_with_at_most_max_swaps(stats, dex, base):
    src = source(stats, dex, base, swap_rate=0.6, max_swaps=2, tweak_rate=0.0)
    for team in src.sample_many(200, random.Random(0)):
        sets = parse_team(team.text)
        assert len(sets) == 6
        assert len({dex.base(s.species) for s in sets}) == 6
        if team.changes:
            original = {s.species for s in parse_team(base.get(team.origin).text)}
            assert 1 <= len({s.species for s in sets} - original) <= 2
            assert all(1 <= len(s.moves) <= 4 and len(set(s.moves)) == len(s.moves) for s in sets)


def test_keep_base_and_no_mutation_return_meta_teams(stats, dex, base):
    texts = {t.text for t in base.teams}
    for cfg in ({"keep_base": 1.0}, {"swap_rate": 0.0, "tweak_rate": 0.0}):
        teams = source(stats, dex, base, **cfg).sample_many(30, random.Random(1))
        assert all(t.text in texts and not t.changes for t in teams)


def test_tweaks_only_change_sets_not_members(stats, dex, base):
    src = source(stats, dex, base, swap_rate=0.0, tweak_rate=1.0, keep_base=0.0)
    for team in src.sample_many(50, random.Random(2)):
        before = parse_team(base.get(team.origin or team.name).text)
        after = parse_team(team.text)
        assert [s.species for s in before] == [s.species for s in after]
        assert all("->" in c for c in team.changes)


def test_sampled_sets_are_coherent(stats, dex):
    gen = VariantGenerator(stats, dex)
    rng = random.Random(5)
    for species in gen.candidates:
        for _ in range(20):
            s = gen.sample_set(species, rng)
            assert s.ability and s.nature and s.moves and sum(s.evs.values()) <= 510
            status = [m for m in s.moves if dex.move_category[m] == "Status"]
            if s.item in CHOICE_ITEMS:
                assert set(status) <= STATUS_OK_UNDER_CHOICE
            if s.item == "Assault Vest":
                assert not status
            assert sum(m in STATUS_OK_UNDER_CHOICE for m in s.moves) <= 1


def test_similar_swaps_follow_role(stats, dex):
    gen = VariantGenerator(stats, dex)
    sims = gen.similarity("Great Tusk")
    assert "Great Tusk" not in sims and all(0 <= v <= 1 for v in sims.values())
    # Other ground-type hazard setters/removers should rank above a pure special attacker.
    ranked = gen.most_similar("Great Tusk", len(sims))
    assert ranked.index("Iron Treads") < ranked.index("Gholdengo")


def test_usage_swaps_prefer_common_teammates(stats, dex, base):
    gen = VariantGenerator(stats, dex, VariantConfig(role_weight=0.0))
    stall = [s.species for s in parse_team(base.get("opp_stall").text)]
    rest = [m for m in stall if m != "Dondozo"]
    w = gen.swap_weights("Dondozo", rest)
    assert not {dex.base(m) for m in stall} & set(w)
    # Relative to plain popularity, a stall team should favour a fellow wall over a fast attacker.
    assert w["Alomomola"] / stats.usage("Alomomola") > w["Iron Valiant"] / stats.usage("Iron Valiant")


def test_temperature_flattens_choices(stats, dex):
    def distinct(t):
        gen = VariantGenerator(stats, dex, VariantConfig(temperature=t))
        rng = random.Random(0)
        return len({gen.sample_set("Gholdengo", rng).item for _ in range(300)})
    assert distinct(3.0) >= distinct(0.3)
