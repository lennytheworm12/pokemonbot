//! Times replaying a corpus (Battle::new + all choices + request generation), excluding JSON parsing.
use pokemon_showdown::{Battle, BattleOptions, PlayerOptions, PRNGSeed, ID};
use pokemon_showdown::battle::TeamFormat;
use pokemon_showdown::dex_data::SideID;
use std::io::BufRead;
use std::time::Instant;

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

struct Rec { format: String, seed: String, p1: String, p2: String, inputs: Vec<(SideID, String)> }

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let recs: Vec<Rec> = std::io::BufReader::new(std::fs::File::open(path).unwrap()).lines().filter_map(|l| {
        let r: serde_json::Value = serde_json::from_str(&l.unwrap()).unwrap();
        if !r["error"].is_null() { return None; }
        Some(Rec {
            format: r["format"].as_str().unwrap().into(), seed: r["seed"].as_str().unwrap().into(),
            p1: r["p1"].as_str().unwrap().into(), p2: r["p2"].as_str().unwrap().into(),
            inputs: r["inputs"].as_array().unwrap().iter().map(|i| (if i[0] == "p1" { SideID::P1 } else { SideID::P2 }, i[1].as_str().unwrap().to_string())).collect(),
        })
    }).collect();
    let (mut t_new, mut t_play, mut decisions) = (0f64, 0f64, 0usize);
    for r in &recs {
        let p = |n: &str, t: &str| Some(PlayerOptions { name: n.into(), team: TeamFormat::Packed(t.into()), avatar: None, rating: None, seed: None });
        let t0 = Instant::now();
        let mut b = Battle::new(BattleOptions { format_id: ID::new(&r.format), seed: Some(PRNGSeed::from_string(&r.seed).unwrap()), p1: p("p1", &r.p1), p2: p("p2", &r.p2), ..Default::default() });
        b.send = Some(Box::new(|_t: &str, _d: &str| {}));
        b.send_updates();
        let t1 = Instant::now();
        for (s, c) in &r.inputs { b.choose(*s, c); b.send_updates(); decisions += 1; }
        let t2 = Instant::now();
        t_new += (t1 - t0).as_secs_f64(); t_play += (t2 - t1).as_secs_f64();
    }
    let n = recs.len() as f64;
    println!("rust battles {} new {:.2} ms play {:.2} ms total {:.2} ms/battle ({} decisions, {:.1} us/decision)", recs.len(), t_new*1e3/n, t_play*1e3/n, (t_new+t_play)*1e3/n, decisions, t_play*1e6/decisions as f64);
}
