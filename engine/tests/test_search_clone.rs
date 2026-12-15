use std::collections::HashSet;

use pokemon_showdown::battle::{Battle, BattleOptions, PlayerOptions, TeamFormat};
use pokemon_showdown::dex_data::SideID;
use pokemon_showdown::prng::PRNGSeed;

const OURS_BALANCE: &str = "Great Tusk||HeavyDutyBoots|Protosynthesis|HeadlongRush,RapidSpin,IceSpinner,KnockOff|Jolly|,252,,,4,252|N||||,Fighting,,,,Steel]Gholdengo||AirBalloon|GoodasGold|MakeItRain,ShadowBall,NastyPlot,Recover|Timid|,,,252,4,252|N|,0,,,,|||,,,,,Fairy]Kingambit||Leftovers|SupremeOverlord|SwordsDance,SuckerPunch,KowtowCleave,IronHead|Adamant|248,252,8,,,|||||,,,,,Dark]Ogerpon|OgerponWellspring|WellspringMask|WaterAbsorb|IvyCudgel,PowerWhip,SwordsDance,KnockOff|Jolly|,252,,,4,252|F||||,Poison,,,,Water]Dragonite||HeavyDutyBoots|Multiscale|DragonDance,ExtremeSpeed,Earthquake,Roost|Jolly|,252,,,4,252|||||,,,,,Normal]Slowking|SlowkingGalar|HeavyDutyBoots|Regenerator|SludgeBomb,ChillyReception,FutureSight,Flamethrower|Sassy|248,,8,,252,||,0,,,,0|||,,,,,Water";
const OPP_BALANCE: &str = "Gliscor||ToxicOrb|PoisonHeal|Protect,KnockOff,Earthquake,Toxic|Jolly|244,,12,,,252|||||,,,,,Dark]Kyurem||Leftovers|Pressure|FreezeDry,EarthPower,Substitute,Protect|Timid|,,,252,4,252|N|,0,,,,|||,,,,,Ground]Cinderace||HeavyDutyBoots|Libero|PyroBall,Uturn,CourtChange,WillOWisp|Jolly|224,32,,,,252|||||,,,,,Fire]Gholdengo||ChoiceScarf|GoodasGold|MakeItRain,ShadowBall,Trick,Psyshock|Timid|,,,252,4,252|N|,0,,,,|||,,,,,Steel]Primarina||AssaultVest|LiquidVoice|Moonblast,PsychicNoise,FlipTurn,Surf|Modest|168,,,252,,88||,0,,,,|||,,,,,Poison]Great Tusk||BoosterEnergy|Protosynthesis|BulkUp,HeadlongRush,IceSpinner,RapidSpin|Jolly|,252,,,4,252|N||||,Fighting,,,,Ice";
const OPP_HYPER_OFFENSE: &str = "Glimmora||FocusSash|ToxicDebris|StealthRock,MortalSpin,EarthPower,PowerGem|Timid|,,,252,4,252||,0,,,,|||,,,,,Ghost]Iron Valiant||BoosterEnergy|QuarkDrive|CalmMind,Moonblast,ShadowBall,Thunderbolt|Timid|,,,252,4,252|N|,0,,,,|||,,,,,Ghost]Raging Bolt||BoosterEnergy|Protosynthesis|CalmMind,Thunderclap,Thunderbolt,DragonPulse|Modest|,,4,252,,252|N|,20,,,,|||,Fighting,,,,Fairy]Kingambit||BlackGlasses|SupremeOverlord|SwordsDance,SuckerPunch,KowtowCleave,LowKick|Adamant|248,252,8,,,|||||,,,,,Ghost]Zamazenta||LifeOrb|DauntlessShield|CloseCombat,Crunch,StoneEdge,HeavySlam|Adamant|,252,,,4,252|N||||,,,,,Fire]Dragonite||LoadedDice|Multiscale|DragonDance,ScaleShot,ExtremeSpeed,Earthquake|Jolly|,252,,,4,252|||||,,,,,Normal";
const OPP_STALL: &str = "Clefable||Leftovers|MagicGuard|Moonblast,Moonlight,KnockOff,StealthRock|Bold|252,,252,,4,||,0,,,,|||,,,,,Water]Ting-Lu||Leftovers|VesselofRuin|Earthquake,Ruination,Spikes,Whirlwind|Impish|252,,16,,240,|N||||,,,,,Water]Corviknight||RockyHelmet|Pressure|Roost,BraveBird,Defog,Uturn|Careful|252,,4,,252,|||||,,,,,Dragon]Toxapex||Leftovers|Regenerator|Recover,BanefulBunker,Toxic,Haze|Impish|252,,244,,12,|||||,,,,,Steel]Dondozo||Leftovers|Unaware|Rest,Curse,SleepTalk,Crunch|Impish|248,,252,,8,|||||,,,,,Dark]Pecharunt||HeavyDutyBoots|PoisonPuppeteer|Recover,MalignantChain,ShadowBall,PartingShot|Bold|216,,252,,,40|N|,0,,,,|||,,,,,Ghost";

fn new_battle(p1_team: &str, p2_team: &str, seed_str: &str) -> Battle {
    let p = |name: &str, team: &str| {
        Some(PlayerOptions {
            name: name.to_string(),
            team: TeamFormat::Packed(team.to_string()),
            avatar: None,
            rating: None,
            seed: None,
        })
    };
    let mut b = Battle::new(BattleOptions {
        format_id: pokemon_showdown::ID::new("gen9ou"),
        seed: Some(PRNGSeed::from_string(seed_str).unwrap()),
        p1: p("p1", p1_team),
        p2: p("p2", p2_team),
        ..Default::default()
    });
    b.send_updates();
    b
}

fn legal_choices(b: &mut Battle, side_idx: usize) -> Vec<String> {
    let pts = b.rule_table.as_ref().and_then(|rt| rt.picked_team_size);
    if b.ended
        || b.sides[side_idx].request_state == pokemon_showdown::side::RequestState::None
        || b.sides[side_idx].is_choice_done(pts)
    {
        return vec![];
    }
    let req = match &b.sides[side_idx].active_request_json {
        Some(v) => v,
        None => return vec![],
    };
    if req.get("wait").and_then(|v| v.as_bool()).unwrap_or(false) {
        return vec![];
    }
    if req.get("teamPreview").and_then(|v| v.as_bool()).unwrap_or(false) {
        return vec!["default".to_string()];
    }
    let mut out = Vec::new();
    let force_switch = req
        .get("forceSwitch")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    if !force_switch {
        if let Some(active0) = req.get("active").and_then(|v| v.as_array()).and_then(|a| a.first()) {
            let can_tera = active0
                .get("canTerastallize")
                .and_then(|v| v.as_str())
                .map(|s| !s.is_empty() && s != "false")
                .unwrap_or(false);
            if let Some(moves) = active0.get("moves").and_then(|v| v.as_array()) {
                for (i, mv) in moves.iter().enumerate() {
                    let disabled = mv.get("disabled").and_then(|v| v.as_bool()).unwrap_or(false);
                    if !disabled {
                        out.push(format!("move {}", i + 1));
                        if can_tera {
                            out.push(format!("move {} terastallize", i + 1));
                        }
                    }
                }
            }
        }
    }
    let trapped = req
        .get("active")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .map(|a| {
            a.get("trapped").and_then(|v| v.as_bool()).unwrap_or(false)
                || a.get("maybeTrapped").and_then(|v| v.as_bool()).unwrap_or(false)
        })
        .unwrap_or(false);
    if force_switch || !trapped {
        if let Some(pokes) = req
            .get("side")
            .and_then(|s| s.get("pokemon"))
            .and_then(|v| v.as_array())
        {
            for (i, pk) in pokes.iter().enumerate() {
                let active = pk.get("active").and_then(|v| v.as_bool()).unwrap_or(false);
                let cond = pk.get("condition").and_then(|v| v.as_str()).unwrap_or("");
                let fainted = cond == "0 fnt" || cond.ends_with(" fnt");
                if !active && !fainted {
                    out.push(format!("switch {}", i + 1));
                }
            }
        }
    }
    if out.is_empty() {
        out.push("default".to_string());
    }
    out
}

fn step_with_picker<F>(b: &mut Battle, mut pick: F, log_out: &mut Vec<(SideID, String)>) -> bool
where
    F: FnMut(usize, &[String]) -> usize,
{
    if b.ended {
        return false;
    }
    let mut progressed = false;
    for (idx, sid) in [(0, SideID::P1), (1, SideID::P2)] {
        if b.ended {
            break;
        }
        let choices = legal_choices(b, idx);
        if !choices.is_empty() {
            let chosen = &choices[pick(idx, &choices) % choices.len()];
            let ok = b.choose(sid, chosen);
            if ok {
                log_out.push((sid, chosen.clone()));
                progressed = true;
            } else {
                // Fallback to default if a tentative switch/tera was rejected (e.g. trapped)
                assert!(b.choose(sid, "default"), "default choice failed on side {idx}");
                log_out.push((sid, "default".to_string()));
                progressed = true;
            }
        }
    }
    b.send_updates();
    progressed
}

#[derive(Debug, PartialEq)]
struct StateDigest {
    turn: i32,
    ended: bool,
    winner: Option<String>,
    prng_seed: PRNGSeed,
    weather: String,
    terrain: String,
    pseudo_weather: Vec<String>,
    sides: Vec<SideDigest>,
}

#[derive(Debug, PartialEq)]
struct SideDigest {
    pokemon_left: usize,
    active: Vec<Option<usize>>,
    side_conditions: Vec<(String, Option<i32>, Option<i32>)>,
    pokemon: Vec<PokeDigest>,
}

#[derive(Debug, PartialEq)]
struct PokeDigest {
    species: String,
    hp: i32,
    maxhp: i32,
    fainted: bool,
    status: String,
    boosts: [i8; 7],
    types: Vec<String>,
    terastallized: Option<String>,
    item: String,
    ability: String,
    volatiles: Vec<(String, Option<i32>, Option<i32>)>,
}

fn digest(b: &Battle) -> StateDigest {
    StateDigest {
        turn: b.turn,
        ended: b.ended,
        winner: b.winner.clone(),
        prng_seed: b.prng.get_seed(),
        weather: b.field.weather.as_str().to_string(),
        terrain: b.field.terrain.as_str().to_string(),
        pseudo_weather: b.field.pseudo_weather.keys().map(|k| k.as_str().to_string()).collect(),
        sides: b
            .sides
            .iter()
            .map(|s| SideDigest {
                pokemon_left: s.pokemon_left,
                active: s.active.clone(),
                side_conditions: s
                    .side_conditions
                    .iter()
                    .map(|(k, v)| {
                        let st = v.borrow();
                        (k.as_str().to_string(), st.duration, st.layers)
                    })
                    .collect(),
                pokemon: s
                    .pokemon
                    .iter()
                    .map(|p| PokeDigest {
                        species: p.species_id.as_str().to_string(),
                        hp: p.hp,
                        maxhp: p.maxhp,
                        fainted: p.fainted,
                        status: p.status.as_str().to_string(),
                        boosts: [
                            p.boosts.atk,
                            p.boosts.def,
                            p.boosts.spa,
                            p.boosts.spd,
                            p.boosts.spe,
                            p.boosts.accuracy,
                            p.boosts.evasion,
                        ],
                        types: p.types.clone(),
                        terastallized: p.terastallized.clone(),
                        item: p.item.as_str().to_string(),
                        ability: p.ability.as_str().to_string(),
                        volatiles: p
                            .volatiles
                            .iter()
                            .map(|(k, v)| {
                                let st = v.borrow();
                                (k.as_str().to_string(), st.duration, st.time)
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect(),
    }
}

fn collect_effect_ptrs(b: &Battle) -> HashSet<usize> {
    let mut ptrs = HashSet::new();
    ptrs.insert(b.format_data.ptr_id());
    ptrs.insert(b.effect_state.ptr_id());
    ptrs.insert(b.field.weather_state.ptr_id());
    ptrs.insert(b.field.terrain_state.ptr_id());
    for v in b.field.pseudo_weather.values() {
        ptrs.insert(v.ptr_id());
    }
    for s in &b.sides {
        for v in s.side_conditions.values() {
            ptrs.insert(v.ptr_id());
        }
        for slot in &s.slot_conditions {
            for v in slot.values() {
                ptrs.insert(v.ptr_id());
            }
        }
        for p in &s.pokemon {
            ptrs.insert(p.species_state.ptr_id());
            ptrs.insert(p.ability_state.ptr_id());
            ptrs.insert(p.item_state.ptr_id());
            ptrs.insert(p.status_state.ptr_id());
            for v in p.volatiles.values() {
                ptrs.insert(v.ptr_id());
            }
        }
    }
    ptrs
}

#[test]
fn deep_clone_independence_and_exact_parity() {
    let matchups = [
        (OURS_BALANCE, OPP_BALANCE),
        (OPP_HYPER_OFFENSE, OPP_STALL),
        (OURS_BALANCE, OPP_HYPER_OFFENSE),
    ];
    let branch_turns = [2i32, 6, 12];

    for seed_idx in 0u32..36 {
        let (t1, t2) = matchups[(seed_idx as usize) % matchups.len()];
        let branch_turn = branch_turns[(seed_idx as usize) % branch_turns.len()];
        let seed_str = format!("100,{},{},{}", seed_idx + 1, seed_idx * 7 + 3, seed_idx * 13 + 5);

        let mut parent = new_battle(t1, t2, &seed_str);
        let mut prefix_inputs = Vec::new();
        let mut step_no = 0usize;
        while !parent.ended && parent.turn < branch_turn && step_no < 40 {
            let cur_step = step_no;
            step_with_picker(
                &mut parent,
                |side, opts| (seed_idx as usize * 31 + cur_step * 7 + side * 3) % opts.len(),
                &mut prefix_inputs,
            );
            step_no += 1;
        }

        let parent_digest_before = digest(&parent);
        let parent_ptrs = collect_effect_ptrs(&parent);

        let mut branch_a = parent.deep_clone();
        let mut branch_b = parent.deep_clone_for_search();

        let a_ptrs = collect_effect_ptrs(&branch_a);
        let b_ptrs = collect_effect_ptrs(&branch_b);
        assert!(
            parent_ptrs.is_disjoint(&a_ptrs),
            "branch_a shares Rc allocations with parent"
        );
        assert!(
            parent_ptrs.is_disjoint(&b_ptrs),
            "branch_b shares Rc allocations with parent"
        );
        assert!(
            a_ptrs.is_disjoint(&b_ptrs),
            "branch_a and branch_b share Rc allocations"
        );
        assert!(branch_b.search_mode && branch_b.log.is_empty() && branch_b.input_log.is_empty());

        let mut choices_a = Vec::new();
        let mut choices_b = Vec::new();
        for s in 0..8 {
            if !branch_a.ended {
                step_with_picker(
                    &mut branch_a,
                    |side, opts| (s * 5 + side + 1) % opts.len(),
                    &mut choices_a,
                );
            }
            if !branch_b.ended {
                step_with_picker(
                    &mut branch_b,
                    |side, opts| (s * 11 + side + 2 + opts.len() / 2) % opts.len(),
                    &mut choices_b,
                );
            }
        }

        // Parent must be completely untouched by branch_a / branch_b mutations.
        assert_eq!(digest(&parent), parent_digest_before);

        // Fresh battle replaying prefix + choices_a must match branch_a identically.
        let mut reference = new_battle(t1, t2, &seed_str);
        for (sid, ch) in prefix_inputs.iter().chain(choices_a.iter()) {
            assert!(reference.choose(*sid, ch), "ref choose failed: {ch}");
            reference.send_updates();
        }
        assert_eq!(digest(&branch_a), digest(&reference));
    }
}

#[test]
fn search_mode_mechanics_invariance() {
    let matchups = [
        (OURS_BALANCE, OPP_BALANCE),
        (OPP_HYPER_OFFENSE, OPP_STALL),
        (OURS_BALANCE, OPP_HYPER_OFFENSE),
    ];

    for seed_idx in 0u32..30 {
        let (t1, t2) = matchups[(seed_idx as usize) % matchups.len()];
        let seed_str = format!("200,{},{},{}", seed_idx + 1, seed_idx * 17 + 9, seed_idx * 29 + 11);

        let mut normal = new_battle(t1, t2, &seed_str);
        let mut search = normal.deep_clone_for_search();
        assert!(search.search_mode);
        assert!(search.log.is_empty());

        for step in 0..60 {
            if normal.ended {
                break;
            }
            let mut chosen = Vec::new();
            step_with_picker(
                &mut normal,
                |side, opts| (seed_idx as usize * 13 + step * 5 + side * 2) % opts.len(),
                &mut chosen,
            );
            for (sid, ch) in chosen {
                assert!(search.choose(sid, &ch));
            }
            search.send_updates();
        }

        assert!(search.log.is_empty(), "search_mode emitted log lines");
        assert!(search.input_log.is_empty(), "search_mode emitted input_log lines");
        assert_eq!(digest(&search), digest(&normal));
    }
}

#[test]
fn reseed_determinism_and_divergence() {
    let mut base = new_battle(OURS_BALANCE, OPP_HYPER_OFFENSE, "1,2,3,4");
    let mut tmp = Vec::new();
    for step in 0..4 {
        step_with_picker(&mut base, |side, opts| (step + side) % opts.len(), &mut tmp);
    }

    let seed_x = PRNGSeed::from_string("9,8,7,6").unwrap();
    let seed_y = PRNGSeed::from_string("42,43,44,45").unwrap();

    let mut b1 = base.deep_clone_for_search();
    b1.reseed(seed_x.clone());
    let mut b2 = base.deep_clone_for_search();
    b2.reseed(seed_x);
    let mut b3 = base.deep_clone_for_search();
    b3.reseed(seed_y);

    for step in 0..6 {
        let mut c1 = Vec::new();
        let mut c2 = Vec::new();
        let mut c3 = Vec::new();
        if !b1.ended {
            step_with_picker(&mut b1, |side, opts| (step * 3 + side) % opts.len(), &mut c1);
        }
        if !b2.ended {
            step_with_picker(&mut b2, |side, opts| (step * 3 + side) % opts.len(), &mut c2);
        }
        if !b3.ended {
            step_with_picker(&mut b3, |side, opts| (step * 3 + side) % opts.len(), &mut c3);
        }
    }

    assert_eq!(digest(&b1), digest(&b2));
    assert_ne!(b1.prng.get_seed(), b3.prng.get_seed());
}
