from pokebot.team_format import PokemonSet, export_team, parse_set, parse_team
from pokebot.teams import TEAMS_DIR, load_dir


def test_pool_teams_round_trip():
    for team in load_dir(TEAMS_DIR / "gen9ou").teams:
        sets = parse_team(team.text)
        assert len(sets) == 6
        assert parse_team(export_team(sets)) == sets


def test_parses_nickname_gender_item_and_extras():
    s = parse_set("Bob (Great Tusk) (M) @ Booster Energy\nAbility: Protosynthesis\nShiny: Yes\n"
                  "EVs: 252 Atk / 4 SpD / 252 Spe\nJolly Nature\nIVs: 0 SpA\n- Rapid Spin\n")
    assert (s.nickname, s.species, s.gender, s.item) == ("Bob", "Great Tusk", "M", "Booster Energy")
    assert s.evs == {"atk": 252, "spd": 4, "spe": 252} and s.ivs == {"spa": 0}
    assert s.extra == ("Shiny: Yes",) and s.moves == ("Rapid Spin",)
    assert parse_team(export_team([s])) == [s]


def test_species_with_parentheses_free_hyphens():
    s = parse_set("Ogerpon-Wellspring @ Wellspring Mask\nAbility: Water Absorb\n- Ivy Cudgel")
    assert s.species == "Ogerpon-Wellspring" and s.nickname == ""
    assert PokemonSet("Ho-Oh").species == "Ho-Oh"
