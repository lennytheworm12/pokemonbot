use pokemon_showdown::{Battle, BattleOptions, PlayerOptions, PRNGSeed, ID};
use pokemon_showdown::battle::TeamFormat;
use pokemon_showdown::dex_data::SideID;
use std::io::BufRead;
use std::sync::{Arc, Mutex};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let verbose = std::env::args().nth(2).is_some();
    let dump = std::env::var("DUMP").ok();
    let mut dumpf = dump.map(|d| std::fs::File::create(d).unwrap());
    let f = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let (mut n, mut pass, mut logpass, mut panics) = (0, 0, 0, 0);
    let t0 = std::time::Instant::now();
    for line in f.lines() {
        let line = line.unwrap();
        let r: serde_json::Value = serde_json::from_str(&line).unwrap();
        if !r["error"].is_null() { continue; }
        if let Ok(o) = std::env::var("ONLY") { if r["id"].as_i64().unwrap().to_string() != o { continue; } }
        n += 1;
        let id = r["id"].as_i64().unwrap();
        let res = std::panic::catch_unwind(|| run(&r));
        match res {
            Err(_) => { panics += 1; if verbose { println!("{} PANIC", id); } }
            Ok((log, reqs)) => {
                let jl: Vec<String> = r["log"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).filter(|l| !l.starts_with("|t:|")).collect();
                let jr: Vec<(String,String)> = r["requests"].as_array().unwrap().iter().map(|x| (x[0].as_str().unwrap().to_string(), x[1].as_str().unwrap().to_string())).collect();
                if let Some(f) = dumpf.as_mut() { use std::io::Write; writeln!(f, "{}", serde_json::json!({"id": id, "log": log, "reqs": reqs})).unwrap(); }
                let log_ok = log == jl;
                let req_ok = reqs == jr;
                if log_ok { logpass += 1; }
                if log_ok && req_ok { pass += 1; }
                if verbose && !log_ok {
                    let i = (0..jl.len().max(log.len())).find(|&i| jl.get(i) != log.get(i)).unwrap();
                    println!("{} LOGDIFF at line {}/{}:\n  ctx: {:?}\n  js:  {:?}\n  rs:  {:?}", id, i, jl.len(), jl.get(i.saturating_sub(2)..i), jl.get(i), log.get(i));
                } else if verbose && !req_ok {
                    let i = (0..jr.len().max(reqs.len())).find(|&i| jr.get(i) != reqs.get(i)).unwrap();
                    let path = match (jr.get(i), reqs.get(i)) {
                        (Some(a), Some(b)) => {
                            let va: serde_json::Value = serde_json::from_str(&a.1).unwrap_or(serde_json::Value::String(a.1.clone()));
                            let vb: serde_json::Value = serde_json::from_str(&b.1).unwrap_or(serde_json::Value::String(b.1.clone()));
                            first_diff(&va, &vb, String::new()).unwrap_or_default()
                        }
                        _ => "missing request".to_string(),
                    };
                    println!("{} REQDIFF at {}: {}\n  js: {:?}\n  rs: {:?}", id, i, path, jr.get(i).map(|x| &x.1[..x.1.len().min(600)]), reqs.get(i).map(|x| &x.1[..x.1.len().min(600)]));
                }
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("battles {} full-pass {} log-pass {} panics {}  ({:.1} ms/battle)", n, pass, logpass, panics, dt * 1000.0 / n as f64);
}

fn run(r: &serde_json::Value) -> (Vec<String>, Vec<(String, String)>) {
    let reqs: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(vec![]));
    let rq = reqs.clone();
    let p = |s: &str| Some(PlayerOptions { name: s.to_string(), team: TeamFormat::Packed(r[s].as_str().unwrap().to_string()), avatar: None, rating: None, seed: None });
    let mut b = Battle::new(BattleOptions {
        format_id: ID::new(r["format"].as_str().unwrap()),
        seed: Some(PRNGSeed::from_string(r["seed"].as_str().unwrap()).unwrap()),
        p1: p("p1"), p2: p("p2"), ..Default::default()
    });
    b.send = Some(Box::new(move |t: &str, d: &str| {
        if t == "sideupdate" {
            let (side, line) = d.split_once('\n').unwrap();
            if let Some(j) = line.strip_prefix("|request|") { rq.lock().unwrap().push((side.to_string(), j.to_string())); }
        }
    }));
    b.send_updates();
    for inp in r["inputs"].as_array().unwrap() {
        let side = if inp[0] == "p1" { SideID::P1 } else { SideID::P2 };
        let _ok = b.choose(side, inp[1].as_str().unwrap());
        b.send_updates();
    }
    let out = reqs.lock().unwrap().clone();
    (b.log.iter().filter(|l| !l.starts_with("|t:|")).cloned().collect(), out)
}

fn first_diff(a: &serde_json::Value, b: &serde_json::Value, path: String) -> Option<String> {
    use serde_json::Value;
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let mut keys: Vec<&String> = x.keys().chain(y.keys()).collect();
            keys.dedup();
            for k in x.keys().chain(y.keys()) {
                match (x.get(k), y.get(k)) {
                    (Some(u), Some(v)) => if let Some(d) = first_diff(u, v, format!("{}.{}", path, k)) { return Some(d); },
                    (u, v) => return Some(format!("{}.{}: js={} rs={}", path, k, u.map(|z| z.to_string()).unwrap_or("-".into()), v.map(|z| z.to_string()).unwrap_or("-".into()))),
                }
            }
            if x.keys().collect::<Vec<_>>() != y.keys().collect::<Vec<_>>() { return Some(format!("{}: key order", path)); }
            None
        }
        (Value::Array(x), Value::Array(y)) => {
            for (j, (u, v)) in x.iter().zip(y.iter()).enumerate() {
                if let Some(d) = first_diff(u, v, format!("{}[{}]", path, j)) { return Some(d); }
            }
            if x.len() != y.len() { return Some(format!("{}: len js={} rs={}", path, x.len(), y.len())); }
            None
        }
        _ => if a != b { let (sa, sb) = (a.to_string(), b.to_string()); Some(format!("{}: js={} rs={}", path, &sa[..sa.len().min(150)], &sb[..sb.len().min(150)])) } else { None },
    }
}
