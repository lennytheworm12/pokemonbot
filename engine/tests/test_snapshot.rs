use std::collections::HashMap;

use pokemon_showdown::battle::BattleRequestState;
use pokemon_showdown::dex_data::SideID;
use pokemon_showdown::{
    Battle, BattleSnapshot, FieldSnapshot, OppRevealMask, PokemonSnapshot, SideSnapshot,
    StatsSnapshot,
};

fn base_snapshot() -> BattleSnapshot {
    let mut garchomp_boosts = HashMap::new();
    garchomp_boosts.insert("atk".to_string(), 2);

    let p1 = SideSnapshot {
        name: "me".to_string(),
        active_slot: 0,
        side_conditions: vec![("stealthrock".to_string(), 1)],
        tera_used: false,
        force_switch: false,
        pokemon: vec![
            PokemonSnapshot {
                species: "Garchomp".to_string(),
                level: 100,
                item: "Rocky Helmet".to_string(),
                ability: "Rough Skin".to_string(),
                moves: vec![
                    "Earthquake".to_string(),
                    "Dragon Claw".to_string(),
                    "Swords Dance".to_string(),
                    "Stealth Rock".to_string(),
                ],
                nature: "Jolly".to_string(),
                tera_type: Some("Steel".to_string()),
                hp: Some(300),
                maxhp: Some(357),
                stats: Some(StatsSnapshot {
                    hp: 357,
                    atk: 359,
                    def: 226,
                    spa: 176,
                    spd: 206,
                    spe: 333,
                }),
                boosts: garchomp_boosts,
                pp: Some(vec![15, 24, 31, 31]),
                ..Default::default()
            },
            PokemonSnapshot {
                species: "Landorus-Therian".to_string(),
                level: 100,
                item: "Leftovers".to_string(),
                ability: "Intimidate".to_string(),
                moves: vec!["Earthquake".to_string(), "U-turn".to_string()],
                nature: "Impish".to_string(),
                tera_type: Some("Water".to_string()),
                hp: Some(382),
                maxhp: Some(382),
                ..Default::default()
            },
        ],
    };

    let p2 = SideSnapshot {
        name: "opp".to_string(),
        active_slot: 1,
        side_conditions: vec![("spikes".to_string(), 2)],
        tera_used: false,
        force_switch: false,
        pokemon: vec![
            PokemonSnapshot {
                species: "Great Tusk".to_string(),
                level: 100,
                item: "Booster Energy".to_string(),
                ability: "Protosynthesis".to_string(),
                moves: vec![
                    "Headlong Rush".to_string(),
                    "Close Combat".to_string(),
                    "Rapid Spin".to_string(),
                    "Knock Off".to_string(),
                ],
                nature: "Jolly".to_string(),
                tera_type: Some("Ground".to_string()),
                hp_frac: Some(1.0),
                ..Default::default()
            },
            PokemonSnapshot {
                species: "Kingambit".to_string(),
                level: 100,
                item: "Black Glasses".to_string(),
                ability: "Supreme Overlord".to_string(),
                moves: vec![
                    "Kowtow Cleave".to_string(),
                    "Sucker Punch".to_string(),
                    "Iron Head".to_string(),
                    "Swords Dance".to_string(),
                ],
                nature: "Adamant".to_string(),
                tera_type: Some("Dark".to_string()),
                hp_frac: Some(0.8),
                fallen: Some(2),
                ..Default::default()
            },
        ],
    };

    BattleSnapshot {
        format_id: "gen9ou".to_string(),
        turn: 7,
        seed: Some("1,2,3,4".to_string()),
        field: FieldSnapshot {
            weather: Some("sun".to_string()),
            weather_duration: Some(3),
            terrain: Some("grassyterrain".to_string()),
            terrain_duration: Some(4),
            pseudo_weather: vec![],
        },
        sides: [p1, p2],
    }
}

#[test]
fn snapshot_verify_rejects_invalid() {
    let mut bad_empty = base_snapshot();
    bad_empty.sides[0].pokemon.clear();
    assert!(bad_empty.verify().is_err());

    let mut bad_boost = base_snapshot();
    bad_boost.sides[0].pokemon[0]
        .boosts
        .insert("atk".to_string(), 9);
    assert!(bad_boost.verify().is_err());
}

#[test]
fn snapshot_roundtrip_mid_battle_no_entry_retrigger() {
    let mut snap = base_snapshot();
    // Put Intimidate Lando active to verify loading snapshot does NOT re-trigger Intimidate.
    snap.sides[0].active_slot = 1;
    let b = Battle::from_snapshot(&snap).expect("from_snapshot");
    assert!(b.search_mode);
    assert_eq!(b.turn, 7);
    assert_eq!(b.request_state, BattleRequestState::Move);
    // Kingambit atk boost must remain 0 (Intimidate did not trigger on load).
    assert_eq!(b.sides[1].pokemon[1].boosts.atk, 0);
    // Weather & terrain canonicalized and patched.
    assert_eq!(b.field.weather.as_str(), "sunnyday");
    assert_eq!(b.field.terrain.as_str(), "grassyterrain");

    // Extract obs back out and verify schema fields.
    let mask = OppRevealMask {
        revealed: vec![false, true],
        revealed_moves: vec![vec![], vec!["kowtowcleave".to_string()]],
        revealed_item: vec![false, false],
        revealed_ability: vec![false, false],
        revealed_tera: vec![false, false],
        initial_item: vec!["boosterenergy".to_string(), "blackglasses".to_string()],
        initial_ability: vec!["protosynthesis".to_string(), "supremeoverlord".to_string()],
        revealed_tera_type: vec![None, None],
    };
    let obs = b.extract_obs(SideID::P1, Some(&mask));
    assert_eq!(obs["turn"], 7);
    assert_eq!(obs["side"], "p1");
    assert_eq!(obs["opp"]["team"][0]["hp"], 0.0);
    assert!(obs["opp"]["team"][0]["item"].is_null());
    assert_eq!(obs["opp"]["team"][1]["active"], true);
    assert_eq!(
        obs["opp"]["team"][1]["moves"],
        serde_json::json!(["kowtowcleave"])
    );
    assert!(obs["opp"]["team"][1]["item"].is_null());
    assert!(obs["opp"]["team"][1]["ability"].is_null());
}

#[test]
fn snapshot_force_switch_and_fork_branches() {
    let mut snap = base_snapshot();
    snap.sides[0].force_switch = true;
    snap.sides[0].pokemon[0].fainted = true;
    snap.sides[0].pokemon[0].hp = Some(0);
    let mut fs_battle = Battle::from_snapshot(&snap).expect("force_switch battle");
    assert_eq!(fs_battle.request_state, BattleRequestState::Switch);
    assert!(fs_battle.mid_turn);
    assert!(fs_battle.choose(SideID::P1, "switch 2"));
    assert_eq!(fs_battle.request_state, BattleRequestState::Move);
    assert_eq!(fs_battle.turn, 8);

    // Multi-branch fork from Move snapshot: one branch reveals opp move used, another switches.
    let root = Battle::from_snapshot(&base_snapshot()).expect("move root");
    let mask = OppRevealMask {
        revealed: vec![false, true],
        revealed_moves: vec![vec![], vec!["kowtowcleave".to_string()]],
        revealed_item: vec![false, false],
        revealed_ability: vec![false, false],
        revealed_tera: vec![false, false],
        initial_item: vec!["boosterenergy".to_string(), "blackglasses".to_string()],
        initial_ability: vec!["protosynthesis".to_string(), "supremeoverlord".to_string()],
        revealed_tera_type: vec![None, None],
    };

    let mut b1 = root.deep_clone_for_search();
    assert!(b1.choose(SideID::P1, "move 1"));
    assert!(b1.choose(SideID::P2, "move 2")); // Sucker Punch on Kingambit -> newly revealed if executed
    let obs1 = b1.extract_obs(SideID::P1, Some(&mask));
    let opp_moves1 = obs1["opp"]["team"][1]["moves"].as_array().unwrap();
    assert!(opp_moves1.iter().any(|m| m == "suckerpunch"));

    let mut b2 = root.deep_clone_for_search();
    assert!(b2.choose(SideID::P1, "switch 2")); // Garchomp switches out -> must keep exact stats (359 atk)
    assert!(b2.choose(SideID::P2, "switch 2")); // Kingambit (pos 0) -> Great Tusk (pos 1 / opp array idx 0)
    assert_eq!(b2.sides[0].pokemon[0].base_stored_stats.atk, 359);
    assert_eq!(b2.sides[0].pokemon[0].base_stored_stats.spe, 333);
    let obs2 = b2.extract_obs(SideID::P1, Some(&mask));
    assert_eq!(obs2["opp"]["team"][0]["active"], true);
    assert!(obs2["opp"]["team"][0]["hp"].as_f64().unwrap() > 0.0);
    // Root stayed untouched.
    assert_eq!(root.turn, 7);
}
