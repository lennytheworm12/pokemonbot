//! Microbenchmark for search-tree cloning and 1-ply belief-matrix rollouts.
//!
//! Run: `cargo run --release --manifest-path engine/Cargo.toml --example bench_search`

use std::time::Instant;

use pokemon_showdown::battle::{Battle, BattleOptions, PlayerOptions, TeamFormat};
use pokemon_showdown::dex_data::SideID;
use pokemon_showdown::prng::PRNGSeed;

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

const OURS_BALANCE: &str = "Great Tusk||HeavyDutyBoots|Protosynthesis|HeadlongRush,RapidSpin,IceSpinner,KnockOff|Jolly|,252,,,4,252|N||||,Fighting,,,,Steel]Gholdengo||AirBalloon|GoodasGold|MakeItRain,ShadowBall,NastyPlot,Recover|Timid|,,,252,4,252|N|,0,,,,|||,,,,,Fairy]Kingambit||Leftovers|SupremeOverlord|SwordsDance,SuckerPunch,KowtowCleave,IronHead|Adamant|248,252,8,,,|||||,,,,,Dark]Ogerpon|OgerponWellspring|WellspringMask|WaterAbsorb|IvyCudgel,PowerWhip,SwordsDance,KnockOff|Jolly|,252,,,4,252|F||||,Poison,,,,Water]Dragonite||HeavyDutyBoots|Multiscale|DragonDance,ExtremeSpeed,Earthquake,Roost|Jolly|,252,,,4,252|||||,,,,,Normal]Slowking|SlowkingGalar|HeavyDutyBoots|Regenerator|SludgeBomb,ChillyReception,FutureSight,Flamethrower|Sassy|248,,8,,252,||,0,,,,0|||,,,,,Water";
const OPP_HYPER_OFFENSE: &str = "Glimmora||FocusSash|ToxicDebris|StealthRock,MortalSpin,EarthPower,PowerGem|Timid|,,,252,4,252||,0,,,,|||,,,,,Ghost]Iron Valiant||BoosterEnergy|QuarkDrive|CalmMind,Moonblast,ShadowBall,Thunderbolt|Timid|,,,252,4,252|N|,0,,,,|||,,,,,Ghost]Raging Bolt||BoosterEnergy|Protosynthesis|CalmMind,Thunderclap,Thunderbolt,DragonPulse|Modest|,,4,252,,252|N|,20,,,,|||,Fighting,,,,Fairy]Kingambit||BlackGlasses|SupremeOverlord|SwordsDance,SuckerPunch,KowtowCleave,LowKick|Adamant|248,252,8,,,|||||,,,,,Ghost]Zamazenta||LifeOrb|DauntlessShield|CloseCombat,Crunch,StoneEdge,HeavySlam|Adamant|,252,,,4,252|N||||,,,,,Fire]Dragonite||LoadedDice|Multiscale|DragonDance,ScaleShot,ExtremeSpeed,Earthquake|Jolly|,252,,,4,252|||||,,,,,Normal";

fn first_legal_moves(b: &Battle, side_idx: usize) -> Vec<String> {
    let req = b.sides[side_idx].active_request_json.as_ref().unwrap();
    let mut out = Vec::new();
    if let Some(moves) = req
        .get("active")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|a| a.get("moves"))
        .and_then(|v| v.as_array())
    {
        for (i, mv) in moves.iter().enumerate() {
            if !mv.get("disabled").and_then(|v| v.as_bool()).unwrap_or(false) {
                out.push(format!("move {}", i + 1));
            }
        }
    }
    if out.is_empty() {
        out.push("default".to_string());
    }
    out
}

fn setup_midgame() -> Battle {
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
        seed: Some(PRNGSeed::from_string("11,22,33,44").unwrap()),
        p1: p("p1", OURS_BALANCE),
        p2: p("p2", OPP_HYPER_OFFENSE),
        ..Default::default()
    });
    b.send_updates();
    b.choose(SideID::P1, "default");
    b.choose(SideID::P2, "default");
    b.send_updates();
    for turn in 0..5 {
        if b.ended {
            break;
        }
        let m1 = first_legal_moves(&b, 0);
        let m2 = first_legal_moves(&b, 1);
        b.choose(SideID::P1, &m1[turn % m1.len()]);
        b.choose(SideID::P2, &m2[(turn + 1) % m2.len()]);
        b.send_updates();
    }
    b
}

fn main() {
    let base = setup_midgame();
    let p1_moves = first_legal_moves(&base, 0);
    let p2_moves = first_legal_moves(&base, 1);

    // 1. Measure clone latency
    let n_clone = 2000usize;
    let t0 = Instant::now();
    let mut acc = 0i32;
    for _ in 0..n_clone {
        let c = base.deep_clone_for_search();
        acc = acc.wrapping_add(c.turn);
    }
    let clone_us = t0.elapsed().as_secs_f64() * 1e6 / n_clone as f64;
    println!(
        "deep_clone_for_search (turn {}): {:.2} us/clone (acc={})",
        base.turn, clone_us, acc
    );

    // 2. Measure 1-ply matrix expansion: 16 joint action pairs x 8 worlds = 128 1-turn steps
    let rounds = 20usize;
    for search_mode in [true, false] {
        let t1 = Instant::now();
        let mut total_hp = 0i32;
        for r in 0..rounds {
            for w in 0..8usize {
                for j in 0..16usize {
                    let mut child = if search_mode {
                        base.deep_clone_for_search()
                    } else {
                        base.deep_clone()
                    };
                    let s = (r * 1000 + w * 32 + j) as u32;
                    child.reseed(PRNGSeed::Gen5([s, s ^ 0x1357, s ^ 0x2468, s ^ 0x9bdf]));
                    let c1 = &p1_moves[j % p1_moves.len()];
                    let c2 = &p2_moves[(j / 4) % p2_moves.len()];
                    let _ = child.choose(SideID::P1, c1);
                    let _ = child.choose(SideID::P2, c2);
                    child.send_updates();
                    total_hp = total_hp.wrapping_add(child.sides[0].pokemon[0].hp);
                }
            }
        }
        let elapsed = t1.elapsed().as_secs_f64();
        let total_steps = rounds * 128;
        let ms_per_128 = elapsed * 1e3 / rounds as f64;
        let us_per_step = elapsed * 1e6 / total_steps as f64;
        println!(
            "1-ply 128-branch expansion (search_mode={}): {:.2} ms per 128 branches ({:.1} us/step, hp_sum={})",
            search_mode, ms_per_128, us_per_step, total_hp
        );
    }
}
