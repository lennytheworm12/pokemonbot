"""State encoder: shapes, hidden-info handling, action alignment, belief hook, real battles."""
import copy
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

from pokebot.actions import N_ACTIONS, legal_actions
from pokebot.encoding import NONE, OTHER, PAD, UNKNOWN, StateEncoder, load_vocab, stack, to_id
from pokebot.encoding.vocab import N_RESERVED

OBS = json.loads((Path(__file__).parent / "data" / "observations.json").read_text())


@pytest.fixture(scope="module")
def enc():
    return StateEncoder()


def encode(enc, name, mutate=None):
    x = copy.deepcopy(OBS[name])
    if mutate:
        mutate(x["obs"])
    return enc.encode(x["obs"], x["features"])


def mon_feat(enc, st, slot, name):
    return st.mon_feats[slot][enc.mon.slices[name]]


# ---- vocab --------------------------------------------------------------------------------

def test_vocab_ids_are_offset_past_reserved():
    v = load_vocab()
    assert v.species.index(v.species.ids[0]) == N_RESERVED
    assert v.species.index("Ting-Lu") == v.species.index("tinglu") >= N_RESERVED
    assert v.species.index("Zamazenta-*") == v.species.index("zamazenta")  # preview wildcard formes
    assert v.items.index(None) == NONE and v.items.index(None, unknown=True) == UNKNOWN
    assert v.moves.index("notarealmove") == OTHER
    assert len(set(v.species.ids)) == len(v.species.ids)


def test_vocab_covers_every_pool_team_and_has_dex_data():
    from pokebot.teams import TEAMS_DIR
    v = load_vocab()
    for f in (TEAMS_DIR / "gen9ou").glob("*.txt"):
        for line in f.read_text().splitlines():
            if line.startswith("- "):
                assert v.moves.index(line[2:]) >= N_RESERVED, line
                assert to_id(line[2:]) in v.move_data, line
    assert v.species_data["greattusk"]["types"] == ["Ground", "Fighting"]


# ---- encoder ------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(OBS))
def test_shapes_and_ranges(enc, name):
    st = encode(enc, name)
    assert st.species.shape == (12,) and st.moves.shape == (12, 4)
    assert st.mon_feats.shape == (12, enc.mon.dim)
    assert st.move_feats.shape == (12, 4, enc.move.dim)
    assert st.global_feats.shape == (enc.glob.dim,)
    assert st.belief.shape == (6, 0)
    assert st.action_mask.shape == (N_ACTIONS,) and st.action_mask.dtype == bool
    for k, arr in st.as_dict().items():
        if arr.dtype.kind == "f":
            assert np.isfinite(arr).all() and (arr.size == 0 or np.abs(arr).max() <= 1.5), k
    assert len(enc.feature_names()["mon_feats"]) == enc.mon.dim


@pytest.mark.parametrize("name", sorted(OBS))
def test_action_mask_matches_legal_actions(enc, name):
    st = encode(enc, name)
    legal = {a.index for a in legal_actions(OBS[name]["obs"]["request"])}
    assert set(np.flatnonzero(st.action_mask)) == legal


def test_own_slots_follow_request_order(enc):
    st = encode(enc, "midgame")
    req = OBS["midgame"]["obs"]["request"]
    v = enc.vocab
    for i, rp in enumerate(req["side"]["pokemon"]):
        assert st.species[i] == v.species.index(rp["details"].split(",")[0])
    # active's move slot i is move action i: ids, PP and damage calc come from the request
    for i, m in enumerate(req["active"][0]["moves"]):
        assert st.moves[0, i] == v.moves.index(m["id"])
        L = enc.move.slices
        assert st.move_feats[0, i, L["pp"]] == pytest.approx(m["pp"] / m["maxpp"])
        assert st.move_feats[0, i, L["calc_present"]] == 1
    # benched mons have moves but no PP/calc info
    assert st.moves[1].min() >= N_RESERVED
    assert st.move_feats[1, :, enc.move.slices["pp_known"]].sum() == 0


def test_opponent_hidden_info_is_unknown_not_none(enc):
    st = encode(enc, "midgame")
    opp = OBS["midgame"]["obs"]["opp"]["team"]
    corv = 6 + next(i for i, m in enumerate(opp) if m["species"] == "Corviknight")
    assert st.items[corv] == UNKNOWN
    assert st.abilities[corv] == enc.vocab.abilities.index(opp[corv - 6]["ability"])  # Pressure announces itself
    unseen = 6 + next(i for i, m in enumerate(opp) if m["species"] == "Toxapex")
    assert st.abilities[unseen] == UNKNOWN and st.items[unseen] == UNKNOWN
    assert mon_feat(enc, st, corv, "item_known") == 0
    # two revealed moves, the rest unknown
    assert (st.moves[corv, :2] >= N_RESERVED).all() and (st.moves[corv, 2:] == UNKNOWN).all()
    assert mon_feat(enc, st, corv, "moves_known") == 0.5
    clef = 6 + next(i for i, m in enumerate(opp) if m["species"] == "Clefable")
    assert st.items[clef] == enc.vocab.items.index("leftovers")


def test_knocked_off_item_is_none(enc):
    def knock(obs):
        obs["opp"]["team"][0]["item"] = ""
        obs["opp"]["team"][0]["volatiles"] = ["itemremoved"]
    st = encode(enc, "midgame", knock)
    assert st.items[6] == NONE
    assert mon_feat(enc, st, 6, "item_known") == 1


def test_unseen_preview_mons_are_full_hp_and_unrevealed(enc):
    st = encode(enc, "team_preview")
    for s in range(6, 12):
        assert mon_feat(enc, st, s, "hp") == 1 and mon_feat(enc, st, s, "revealed") == 0
        assert st.species[s] >= N_RESERVED
    assert st.global_feats[enc.glob.slices["team_preview"]] == 1
    assert not st.action_mask.any()


def test_fewer_than_six_opponents_pads(enc):
    st = encode(enc, "midgame", lambda o: o["opp"]["team"].__delitem__(slice(3, None)))
    assert (st.species[9:] == PAD).all() and (st.moves[9:] == PAD).all()
    assert (st.mon_feats[9:] == 0).all()


def test_field_and_hazards(enc):
    def setup(obs):
        obs["field"] = {"weather": "Rain", "terrain": "Electric Terrain", "pseudo_weather": ["trickroom"]}
        obs["opp"]["conditions"] = {"spikes": 2, "stealthrock": 1}
        obs["opp"]["team"][0]["tera"] = "Water"
    st = encode(enc, "midgame", setup)
    g, L = st.global_feats, enc.glob.slices
    names = enc.feature_names()["global_feats"]
    on = {names[i] for i in np.flatnonzero(g)}
    assert {"weather.rain", "terrain.electricterrain", "pseudo_weather.trickroom",
            "opp_stealthrock", "opp_spikes", "opp_tera_used"} <= on
    assert g[L["opp_spikes"]] == pytest.approx(2 / 3)
    assert mon_feat(enc, st, 6, "terastallized") == 1


def test_works_without_damage_features(enc):
    x = OBS["midgame"]
    st = enc.encode(x["obs"], None)
    assert st.move_feats[..., enc.move.slices["calc_present"]].sum() == 0
    assert st.global_feats[enc.glob.slices["calc_present"]] == 0


def test_stack_batches(enc):
    batch = stack([encode(enc, n) for n in sorted(OBS)])
    assert batch["species"].shape == (3, 12) and batch["move_feats"].shape[:3] == (3, 12, 4)


# ---- belief hook --------------------------------------------------------------------------

class FakeBelief:
    dim = 5

    def features(self, obs):
        n = len(obs["opp"]["team"])
        return np.arange(n * self.dim, dtype=np.float32).reshape(n, self.dim) / 100


def test_belief_rows_land_in_opponent_order():
    enc = StateEncoder(belief=FakeBelief())
    st = encode(enc, "midgame")
    assert st.belief.shape == (6, 5)
    assert st.belief[1, 0] == pytest.approx(0.05)
    assert st.global_feats[enc.glob.slices["belief_present"]] == 1


def test_belief_wrong_shape_is_an_error():
    class Bad(FakeBelief):
        def features(self, obs):
            return np.zeros((2, self.dim))
    with pytest.raises(ValueError, match="belief model returned"):
        encode(StateEncoder(belief=Bad()), "midgame")


# ---- real battles -------------------------------------------------------------------------

from pokebot.sim.worker import SIM_DIR  # noqa: E402

needs_sim = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM_DIR / "node_modules" / "@pkmn" / "sim").exists(),
    reason="needs Node and `npm install` in sim/",
)


@needs_sim
def test_encodes_every_decision_of_real_battles(enc):
    from pokebot.agents import AGENTS
    from pokebot.agents.base import Agent
    from pokebot.sim import BattleSpec, WorkerPool, play_battles
    from pokebot.teams import TEAMS_DIR, load_dir

    encoded = []

    class Recorder(Agent):
        needs_features = True

        def __init__(self, inner):
            self.inner = inner

        def act(self, d, rng):
            st = enc.encode_decision(d)
            assert set(np.flatnonzero(st.action_mask)) == {a.index for a in d.legal}
            encoded.append(st)
            return self.inner.act(d, rng)

    with WorkerPool(1) as pool:
        teams = load_dir(TEAMS_DIR / "gen9ou").teams
        packed = [r["packed"] for r in pool.validate("gen9ou", [t.text for t in teams])]
        rng = random.Random(3)
        specs = [BattleSpec(i, rng.choice(packed), rng.choice(packed), rng.getrandbits(64), "a", "b")
                 for i in range(6)]
        play_battles(specs, {"a": Recorder(AGENTS["random"]()), "b": Recorder(AGENTS["heuristic"]())}, pool)

    assert len(encoded) > 100
    batch = stack(encoded)
    for k, arr in batch.items():
        if arr.dtype.kind == "f":
            assert np.isfinite(arr).all() and (arr.size == 0 or np.abs(arr).max() <= 1.5), k
    for k in ("species", "moves", "items", "abilities"):
        assert (batch[k] != OTHER).all(), f"{k} id missing from the vocab"


def test_stab_keeps_original_types_after_tera(enc):
    """Terastallized Gliscor (Tera Normal) shows only Normal as its type, but Earthquake (its
    original Ground type) keeps STAB in Gen 9."""
    def tera(o):
        g = o["me"]["team"][0]
        g["tera"], g["types"] = "Normal", ["Normal"]
    st = encode(enc, "midgame", tera)
    L = enc.move.slices
    eq = [m["id"] for m in OBS["midgame"]["obs"]["request"]["active"][0]["moves"]].index("earthquake")
    assert st.move_feats[0, eq][L["stab"]] == 1
    assert mon_feat(enc, st, 0, "types")[enc.vocab.type_index("Ground")] == 0
    assert encode(enc, "midgame").move_feats[0, eq][L["stab"]] == 1


def test_removed_opponent_item_stays_known_after_switching_out(enc):
    def gone(o):
        o["opp"]["team"][1]["item_gone"] = True  # knocked off earlier, no itemremoved volatile any more
    st = encode(enc, "midgame", gone)
    slot = 6 + 1
    assert st.items[slot] == enc.vocab.items.index(None) and mon_feat(enc, st, slot, "item_known")[0] == 1
    assert encode(enc, "midgame").items[slot] == UNKNOWN
