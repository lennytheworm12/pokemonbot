//! Direct Rust port of `sim/src/encode.mjs` / `src/pokebot/encoding/encoder.py`.
//!
//! Serializes observations + `FeatureCalc` outputs directly into the wire byte layout decoded by
//! `StateEncoder.decode_worker_contiguous`, eliminating per-leaf JSON serialization and Python
//! encoding overhead during search.

use std::collections::HashMap;
use std::fs;

use pokemon_showdown::battle::{Battle as RsBattle, OppMonView, OppRevealMask, volatiles_list};
use pokemon_showdown::dex_data::{BoostsTable, SideID, to_id};
use serde_json::Value;

use crate::features::{ComputedFeatures, FeatureCalc, MoveCalcFeat, PartyCalcFeat};

#[inline]
fn z32(x: f32) -> f32 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

fn parse_level(details: &str) -> u32 {
    for part in details.split(", ") {
        if let Some(rest) = part.strip_prefix('L') {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(lvl) = rest.parse::<u32>() {
                    return lvl;
                }
            }
        }
    }
    100
}

fn json_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map_or(false, |x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
    }
}

fn cond_fainted(cond: &str) -> bool {
    cond.ends_with(" fnt") || cond.starts_with('0')
}

struct WorkerSpec {
    dex_path: String,
    n_reserved: i32,
    pad: i32,
    unknown: i32,
    none: i32,
    other: i32,
    vocab_sizes: HashMap<String, usize>,
    types: Vec<String>,
    n_slots: usize,
    n_moves: usize,
    n_actions: usize,
    move0: usize,
    tera0: usize,
    switch0: usize,
    mon_dim: usize,
    move_dim: usize,
    glob_dim: usize,
    belief_dim: usize,
    mon_blocks: HashMap<String, [usize; 2]>,
    move_blocks: HashMap<String, [usize; 2]>,
    glob_blocks: HashMap<String, [usize; 2]>,
    statuses: Vec<String>,
    boosts: Vec<String>,
    stats: Vec<String>,
    volatiles: Vec<String>,
    move_flags: Vec<String>,
    categories: Vec<String>,
    weathers: Vec<String>,
    weather_aliases: HashMap<String, String>,
    terrains: Vec<String>,
    pseudo_weathers: Vec<String>,
    side_conditions: Vec<(String, i32)>,
    stat_scale: f64,
    base_scale: f64,
}

fn parse_worker_spec(v: &Value) -> Result<WorkerSpec, String> {
    let get_str = |k: &str| -> Result<String, String> {
        v.get(k)
            .and_then(|x| x.as_str())
            .map(str::to_string)
            .ok_or_else(|| format!("spec missing string {k}"))
    };
    let get_i32 = |k: &str| -> Result<i32, String> {
        v.get(k)
            .and_then(|x| x.as_i64())
            .map(|n| n as i32)
            .ok_or_else(|| format!("spec missing int {k}"))
    };
    let get_usize = |k: &str| -> Result<usize, String> {
        v.get(k)
            .and_then(|x| x.as_u64())
            .map(|n| n as usize)
            .ok_or_else(|| format!("spec missing usize {k}"))
    };
    let get_f64 = |k: &str| -> Result<f64, String> {
        v.get(k)
            .and_then(|x| x.as_f64())
            .ok_or_else(|| format!("spec missing float {k}"))
    };
    let get_str_vec = |k: &str| -> Result<Vec<String>, String> {
        v.get(k)
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|e| e.as_str().map(str::to_string))
                    .collect()
            })
            .ok_or_else(|| format!("spec missing string list {k}"))
    };
    let get_blocks = |k: &str| -> Result<HashMap<String, [usize; 2]>, String> {
        let obj = v
            .get(k)
            .and_then(|x| x.as_object())
            .ok_or_else(|| format!("spec missing blocks {k}"))?;
        let mut out = HashMap::with_capacity(obj.len());
        for (bk, bv) in obj {
            let a = bv
                .as_array()
                .ok_or_else(|| format!("spec block {k}.{bk} not array"))?;
            if a.len() < 2 {
                return Err(format!("spec block {k}.{bk} short"));
            }
            out.insert(
                bk.clone(),
                [
                    a[0].as_u64().ok_or("bad block start")? as usize,
                    a[1].as_u64().ok_or("bad block width")? as usize,
                ],
            );
        }
        Ok(out)
    };

    let vocab_obj = v
        .get("vocab_sizes")
        .and_then(|x| x.as_object())
        .ok_or("spec missing vocab_sizes")?;
    let mut vocab_sizes = HashMap::new();
    for (k, val) in vocab_obj {
        vocab_sizes.insert(k.clone(), val.as_u64().ok_or("bad vocab size")? as usize);
    }

    let wa_obj = v
        .get("weather_aliases")
        .and_then(|x| x.as_object())
        .ok_or("spec missing weather_aliases")?;
    let mut weather_aliases = HashMap::new();
    for (k, val) in wa_obj {
        if let Some(s) = val.as_str() {
            weather_aliases.insert(k.clone(), s.to_string());
        }
    }

    let sc_arr = v
        .get("side_conditions")
        .and_then(|x| x.as_array())
        .ok_or("spec missing side_conditions")?;
    let mut side_conditions = Vec::with_capacity(sc_arr.len());
    for pair in sc_arr {
        let a = pair.as_array().ok_or("bad side_conditions entry")?;
        let name = a.first().and_then(|x| x.as_str()).ok_or("bad sc name")?.to_string();
        let div = a.get(1).and_then(|x| x.as_i64()).ok_or("bad sc div")? as i32;
        side_conditions.push((name, div));
    }

    Ok(WorkerSpec {
        dex_path: get_str("dex_path")?,
        n_reserved: get_i32("n_reserved")?,
        pad: get_i32("pad")?,
        unknown: get_i32("unknown")?,
        none: get_i32("none")?,
        other: get_i32("other")?,
        vocab_sizes,
        types: get_str_vec("types")?,
        n_slots: get_usize("n_slots")?,
        n_moves: get_usize("n_moves")?,
        n_actions: get_usize("n_actions")?,
        move0: get_usize("move0")?,
        tera0: get_usize("tera0")?,
        switch0: get_usize("switch0")?,
        mon_dim: get_usize("mon_dim")?,
        move_dim: get_usize("move_dim")?,
        glob_dim: get_usize("glob_dim")?,
        belief_dim: get_usize("belief_dim")?,
        mon_blocks: get_blocks("mon_blocks")?,
        move_blocks: get_blocks("move_blocks")?,
        glob_blocks: get_blocks("glob_blocks")?,
        statuses: get_str_vec("statuses")?,
        boosts: get_str_vec("boosts")?,
        stats: get_str_vec("stats")?,
        volatiles: get_str_vec("volatiles")?,
        move_flags: get_str_vec("move_flags")?,
        categories: get_str_vec("categories")?,
        weathers: get_str_vec("weathers")?,
        weather_aliases,
        terrains: get_str_vec("terrains")?,
        pseudo_weathers: get_str_vec("pseudo_weathers")?,
        side_conditions,
        stat_scale: get_f64("stat_scale")?,
        base_scale: get_f64("base_scale")?,
    })
}

struct MonLayoutIdx {
    is_mine: usize,
    present: usize,
    revealed: usize,
    active: usize,
    fainted: usize,
    hp: usize,
    level: usize,
    status: usize,
    boosts: usize,
    types: usize,
    types_len: usize,
    tera_type: usize,
    terastallized: usize,
    base_stats: usize,
    stats_known: usize,
    stats: usize,
    item_known: usize,
    ability_known: usize,
    moves_known: usize,
    volatiles: usize,
    booster_active: usize,
    fallen: usize,
    calc_present: usize,
    calc_best_dmg: usize,
    calc_opp_best_dmg: usize,
    calc_opp_dmg_known: usize,
    calc_opp_stab_eff: usize,
    calc_speed: usize,
}

struct MoveLayoutIdx {
    present: usize,
    known: usize,
    r#type: usize,
    category: usize,
    power: usize,
    accuracy: usize,
    never_misses: usize,
    priority: usize,
    flags: usize,
    stab: usize,
    pp_known: usize,
    pp: usize,
    disabled: usize,
    calc_present: usize,
    dmg_lo: usize,
    dmg_hi: usize,
    tera_dmg_lo: usize,
    tera_dmg_hi: usize,
}

struct GlobLayoutIdx {
    turn: usize,
    team_preview: usize,
    force_switch: usize,
    trapped: usize,
    can_tera: usize,
    my_tera_used: usize,
    opp_tera_used: usize,
    weather: usize,
    terrain: usize,
    pseudo_weather: usize,
    my_side_cols: Vec<(String, i32, usize)>,
    opp_side_cols: Vec<(String, i32, usize)>,
    my_alive: usize,
    opp_alive: usize,
    opp_revealed: usize,
    opp_total: usize,
    calc_present: usize,
    calc_opp_speed: usize,
    belief_present: usize,
}

#[allow(dead_code)]
#[derive(Clone)]
struct SpeciesStatic {
    vocab_id: i32,
    dex_types: Vec<usize>,
    base_scaled: [f32; 6],
}

#[derive(Clone)]
struct MoveStatic {
    vocab_id: i32,
    feats: Vec<f32>,
    type_idx: Option<usize>,
}

struct BeliefPatchSpec {
    item_slot_idx: HashMap<String, usize>,
    other_col: usize,
    tera0: usize,
    tera_idx: HashMap<String, usize>,
    roles0: usize,
    move_to_roles: HashMap<String, Vec<usize>>,
    p_scarf_col: usize,
    min_dim: usize,
}

fn parse_belief_patch_spec(v: Option<&Value>) -> Option<BeliefPatchSpec> {
    let b = v.filter(|x| x.is_object())?;
    let item_slots: Vec<String> = b
        .get("item_slots")
        .and_then(|x| x.as_array())?
        .iter()
        .filter_map(|e| e.as_str().map(to_id))
        .collect();
    let tera_types: Vec<String> = b
        .get("tera_types")
        .and_then(|x| x.as_array())?
        .iter()
        .filter_map(|e| e.as_str().map(str::to_string))
        .collect();
    let roles_arr = b.get("move_roles").and_then(|x| x.as_array())?;

    let mut item_slot_idx = HashMap::with_capacity(item_slots.len());
    for (i, id) in item_slots.iter().enumerate() {
        item_slot_idx.insert(id.clone(), i);
    }
    let other_col = item_slots.len();
    let tera0 = other_col + 1;

    let mut tera_idx = HashMap::with_capacity(tera_types.len());
    for (i, t) in tera_types.iter().enumerate() {
        tera_idx.insert(t.clone(), i);
    }
    let roles0 = tera0 + tera_types.len();

    let mut move_to_roles: HashMap<String, Vec<usize>> = HashMap::new();
    for (ri, rval) in roles_arr.iter().enumerate() {
        if let Some(mvs) = rval.as_array() {
            for m in mvs {
                if let Some(ms) = m.as_str() {
                    move_to_roles.entry(to_id(ms)).or_default().push(ri);
                }
            }
        }
    }
    let speed0 = roles0 + roles_arr.len();
    let p_scarf_col = speed0 + 4;
    let min_dim = speed0 + 5;

    Some(BeliefPatchSpec {
        item_slot_idx,
        other_col,
        tera0,
        tera_idx,
        roles0,
        move_to_roles,
        p_scarf_col,
        min_dim,
    })
}

fn req_block(map: &HashMap<String, [usize; 2]>, key: &str) -> Result<[usize; 2], String> {
    map.get(key)
        .copied()
        .ok_or_else(|| format!("missing layout block {key:?}"))
}

#[allow(dead_code)]
pub struct NativeEncoderInner {
    pad: i32,
    unknown: i32,
    none: i32,
    other: i32,
    n_slots: usize,
    n_moves: usize,
    n_actions: usize,
    move0: usize,
    tera0: usize,
    switch0: usize,
    mon_dim: usize,
    move_dim: usize,
    glob_dim: usize,
    belief_dim: usize,
    stat_scale: f64,
    base_scale: f64,
    wire_bytes: usize,
    species: HashMap<String, i32>,
    items: HashMap<String, i32>,
    abilities: HashMap<String, i32>,
    moves: HashMap<String, i32>,
    type_idx: HashMap<String, usize>,
    status_idx: HashMap<String, usize>,
    boost_idx: HashMap<String, usize>,
    stat_order: Vec<String>,
    vol_idx: HashMap<String, usize>,
    weather_idx: HashMap<String, usize>,
    weather_aliases: HashMap<String, String>,
    terrain_idx: HashMap<String, usize>,
    pseudo_idx: HashMap<String, usize>,
    mi: MonLayoutIdx,
    vi: MoveLayoutIdx,
    gi: GlobLayoutIdx,
    species_static: HashMap<String, SpeciesStatic>,
    move_static: HashMap<String, MoveStatic>,
    empty_move_feats: Vec<f32>,
    belief_patch: Option<BeliefPatchSpec>,
}

impl NativeEncoderInner {
    pub fn from_spec_json(spec_json: &str) -> Result<Self, String> {
        let spec_val: Value =
            serde_json::from_str(spec_json).map_err(|e| format!("bad worker_spec json: {e}"))?;
        let spec = parse_worker_spec(&spec_val)?;
        let belief_patch = parse_belief_patch_spec(spec_val.get("belief"));
        let dex_str = fs::read_to_string(&spec.dex_path)
            .map_err(|e| format!("failed to read dex_path {}: {e}", spec.dex_path))?;
        let dex: Value =
            serde_json::from_str(&dex_str).map_err(|e| format!("bad dex json: {e}"))?;

        let order = dex
            .get("order")
            .and_then(|v| v.as_object())
            .ok_or("dex.json missing 'order'")?;

        let build_table = |key: &str| -> Result<HashMap<String, i32>, String> {
            let arr = order
                .get(key)
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("dex.order missing {key}"))?;
            let expected = spec.vocab_sizes.get(key).copied().unwrap_or(0);
            if arr.len() != expected {
                return Err(format!("encoder vocab {key}: {} != {expected}", arr.len()));
            }
            let mut m = HashMap::with_capacity(arr.len());
            for (i, v) in arr.iter().enumerate() {
                if let Some(id) = v.as_str() {
                    m.insert(id.to_string(), spec.n_reserved + i as i32);
                }
            }
            Ok(m)
        };

        let species = build_table("species")?;
        let moves = build_table("moves")?;
        let items = build_table("items")?;
        let abilities = build_table("abilities")?;

        let mut type_idx = HashMap::with_capacity(spec.types.len());
        for (i, t) in spec.types.iter().enumerate() {
            type_idx.insert(t.clone(), i);
        }
        let mut status_idx = HashMap::with_capacity(spec.statuses.len());
        for (i, s) in spec.statuses.iter().enumerate() {
            status_idx.insert(s.clone(), i);
        }
        let mut boost_idx = HashMap::with_capacity(spec.boosts.len());
        for (i, b) in spec.boosts.iter().enumerate() {
            boost_idx.insert(b.clone(), i);
        }
        let mut vol_idx = HashMap::with_capacity(spec.volatiles.len());
        for (i, v) in spec.volatiles.iter().enumerate() {
            vol_idx.insert(v.clone(), i);
        }
        let mut weather_idx = HashMap::with_capacity(spec.weathers.len());
        for (i, w) in spec.weathers.iter().enumerate() {
            weather_idx.insert(w.clone(), i);
        }
        let mut terrain_idx = HashMap::with_capacity(spec.terrains.len());
        for (i, t) in spec.terrains.iter().enumerate() {
            terrain_idx.insert(t.clone(), i);
        }
        let mut pseudo_idx = HashMap::with_capacity(spec.pseudo_weathers.len());
        for (i, pw) in spec.pseudo_weathers.iter().enumerate() {
            pseudo_idx.insert(pw.clone(), i);
        }

        let mb = &spec.mon_blocks;
        let types_blk = req_block(mb, "types")?;
        let mi = MonLayoutIdx {
            is_mine: req_block(mb, "is_mine")?[0],
            present: req_block(mb, "present")?[0],
            revealed: req_block(mb, "revealed")?[0],
            active: req_block(mb, "active")?[0],
            fainted: req_block(mb, "fainted")?[0],
            hp: req_block(mb, "hp")?[0],
            level: req_block(mb, "level")?[0],
            status: req_block(mb, "status")?[0],
            boosts: req_block(mb, "boosts")?[0],
            types: types_blk[0],
            types_len: types_blk[1],
            tera_type: req_block(mb, "tera_type")?[0],
            terastallized: req_block(mb, "terastallized")?[0],
            base_stats: req_block(mb, "base_stats")?[0],
            stats_known: req_block(mb, "stats_known")?[0],
            stats: req_block(mb, "stats")?[0],
            item_known: req_block(mb, "item_known")?[0],
            ability_known: req_block(mb, "ability_known")?[0],
            moves_known: req_block(mb, "moves_known")?[0],
            volatiles: req_block(mb, "volatiles")?[0],
            booster_active: req_block(mb, "booster_active")?[0],
            fallen: req_block(mb, "fallen")?[0],
            calc_present: req_block(mb, "calc_present")?[0],
            calc_best_dmg: req_block(mb, "calc_best_dmg")?[0],
            calc_opp_best_dmg: req_block(mb, "calc_opp_best_dmg")?[0],
            calc_opp_dmg_known: req_block(mb, "calc_opp_dmg_known")?[0],
            calc_opp_stab_eff: req_block(mb, "calc_opp_stab_eff")?[0],
            calc_speed: req_block(mb, "calc_speed")?[0],
        };

        let vb = &spec.move_blocks;
        let vi = MoveLayoutIdx {
            present: req_block(vb, "present")?[0],
            known: req_block(vb, "known")?[0],
            r#type: req_block(vb, "type")?[0],
            category: req_block(vb, "category")?[0],
            power: req_block(vb, "power")?[0],
            accuracy: req_block(vb, "accuracy")?[0],
            never_misses: req_block(vb, "never_misses")?[0],
            priority: req_block(vb, "priority")?[0],
            flags: req_block(vb, "flags")?[0],
            stab: req_block(vb, "stab")?[0],
            pp_known: req_block(vb, "pp_known")?[0],
            pp: req_block(vb, "pp")?[0],
            disabled: req_block(vb, "disabled")?[0],
            calc_present: req_block(vb, "calc_present")?[0],
            dmg_lo: req_block(vb, "dmg_lo")?[0],
            dmg_hi: req_block(vb, "dmg_hi")?[0],
            tera_dmg_lo: req_block(vb, "tera_dmg_lo")?[0],
            tera_dmg_hi: req_block(vb, "tera_dmg_hi")?[0],
        };

        let gb = &spec.glob_blocks;
        let mut my_side_cols = Vec::with_capacity(spec.side_conditions.len());
        let mut opp_side_cols = Vec::with_capacity(spec.side_conditions.len());
        for (cname, div) in &spec.side_conditions {
            let my_col = req_block(gb, &format!("my_{cname}"))?[0];
            let opp_col = req_block(gb, &format!("opp_{cname}"))?[0];
            my_side_cols.push((cname.clone(), *div, my_col));
            opp_side_cols.push((cname.clone(), *div, opp_col));
        }
        let gi = GlobLayoutIdx {
            turn: req_block(gb, "turn")?[0],
            team_preview: req_block(gb, "team_preview")?[0],
            force_switch: req_block(gb, "force_switch")?[0],
            trapped: req_block(gb, "trapped")?[0],
            can_tera: req_block(gb, "can_tera")?[0],
            my_tera_used: req_block(gb, "my_tera_used")?[0],
            opp_tera_used: req_block(gb, "opp_tera_used")?[0],
            weather: req_block(gb, "weather")?[0],
            terrain: req_block(gb, "terrain")?[0],
            pseudo_weather: req_block(gb, "pseudo_weather")?[0],
            my_side_cols,
            opp_side_cols,
            my_alive: req_block(gb, "my_alive")?[0],
            opp_alive: req_block(gb, "opp_alive")?[0],
            opp_revealed: req_block(gb, "opp_revealed")?[0],
            opp_total: req_block(gb, "opp_total")?[0],
            calc_present: req_block(gb, "calc_present")?[0],
            calc_opp_speed: req_block(gb, "calc_opp_speed")?[0],
            belief_present: req_block(gb, "belief_present")?[0],
        };

        // Precompute static per-species dex lookup.
        let mut species_static = HashMap::new();
        if let Some(sp_obj) = dex.get("species").and_then(|v| v.as_object()) {
            for (sid, data) in sp_obj {
                let vocab_id = species.get(sid).copied().unwrap_or(spec.other);
                let mut dex_types = Vec::new();
                if let Some(ts) = data.get("types").and_then(|v| v.as_array()) {
                    for t in ts {
                        if let Some(ts_str) = t.as_str() {
                            if let Some(&ti) = type_idx.get(ts_str) {
                                dex_types.push(ti);
                            }
                        }
                    }
                }
                let mut base_scaled = [0.0_f32; 6];
                if let Some(bs) = data.get("base").and_then(|v| v.as_array()) {
                    for (k, val) in bs.iter().take(6).enumerate() {
                        let raw = val.as_f64().unwrap_or(0.0) as f32;
                        base_scaled[k] = raw / (spec.base_scale as f32);
                    }
                }
                species_static.insert(
                    sid.clone(),
                    SpeciesStatic {
                        vocab_id,
                        dex_types,
                        base_scaled,
                    },
                );
            }
        }

        // Precompute static per-move dex lookup.
        let mut cat_idx = HashMap::new();
        for (i, c) in spec.categories.iter().enumerate() {
            cat_idx.insert(c.as_str(), i);
        }
        let mut move_static = HashMap::new();
        if let Some(mv_obj) = dex.get("moves").and_then(|v| v.as_object()) {
            for (mid, data) in mv_obj {
                let mut g = vec![0.0_f32; spec.move_dim];
                g[vi.present] = 1.0;
                g[vi.known] = 1.0;
                let ti = data
                    .get("type")
                    .and_then(|v| v.as_str())
                    .and_then(|t| type_idx.get(t).copied());
                if let Some(t) = ti {
                    g[vi.r#type + t] = 1.0;
                }
                if let Some(ci) = data
                    .get("category")
                    .and_then(|v| v.as_str())
                    .and_then(|c| cat_idx.get(c).copied())
                {
                    g[vi.category + ci] = 1.0;
                }
                let bp = data.get("bp").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let acc = data.get("acc").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let prio = data.get("priority").and_then(|v| v.as_f64()).unwrap_or(0.0);
                g[vi.power] = (bp.min(250.0) / 250.0) as f32;
                g[vi.never_misses] = if acc > 100.0 { 1.0 } else { 0.0 };
                g[vi.accuracy] = (acc.min(100.0) / 100.0) as f32;
                g[vi.priority] = (prio / 7.0) as f32;
                for (fi, fl) in spec.move_flags.iter().enumerate() {
                    if json_truthy(data.get(fl)) {
                        g[vi.flags + fi] = 1.0;
                    }
                }
                let vocab_id = if mid.is_empty() {
                    spec.pad
                } else {
                    moves.get(mid).copied().unwrap_or(spec.other)
                };
                move_static.insert(
                    mid.clone(),
                    MoveStatic {
                        vocab_id,
                        feats: g,
                        type_idx: ti,
                    },
                );
            }
        }
        let mut empty_move_feats = vec![0.0_f32; spec.move_dim];
        empty_move_feats[vi.present] = 1.0;
        empty_move_feats[vi.known] = 1.0;

        let n = 2 * spec.n_slots;
        let m = spec.n_moves;
        let wire_bytes = (n * 4)
            + (n * 4)
            + (n * 4)
            + (n * m * 4)
            + (n * spec.mon_dim * 4)
            + (n * m * spec.move_dim * 4)
            + (spec.glob_dim * 4)
            + (spec.n_slots * spec.belief_dim * 4)
            + spec.n_actions;

        Ok(Self {
            pad: spec.pad,
            unknown: spec.unknown,
            none: spec.none,
            other: spec.other,
            n_slots: spec.n_slots,
            n_moves: spec.n_moves,
            n_actions: spec.n_actions,
            move0: spec.move0,
            tera0: spec.tera0,
            switch0: spec.switch0,
            mon_dim: spec.mon_dim,
            move_dim: spec.move_dim,
            glob_dim: spec.glob_dim,
            belief_dim: spec.belief_dim,
            stat_scale: spec.stat_scale,
            base_scale: spec.base_scale,
            wire_bytes,
            species,
            items,
            abilities,
            moves,
            type_idx,
            status_idx,
            boost_idx,
            stat_order: spec.stats,
            vol_idx,
            weather_idx,
            weather_aliases: spec.weather_aliases,
            terrain_idx,
            pseudo_idx,
            mi,
            vi,
            gi,
            species_static,
            move_static,
            empty_move_feats,
            belief_patch,
        })
    }

    pub fn wire_bytes(&self) -> usize {
        self.wire_bytes
    }

    fn table_index(&self, tbl: &HashMap<String, i32>, name: &str, unknown: bool) -> i32 {
        let key = to_id(name);
        if key.is_empty() {
            if unknown {
                self.unknown
            } else {
                self.none
            }
        } else {
            tbl.get(&key).copied().unwrap_or(self.other)
        }
    }

    fn encode_move(
        &self,
        moves_ids: &mut [i32],
        move_feats: &mut [f32],
        s: usize,
        k: usize,
        move_id: &str,
        stab: &[f32],
        req_move: Option<&Value>,
        calc: Option<&MoveCalcFeat>,
    ) {
        let mid = to_id(move_id);
        let slot_idx = s * self.n_moves + k;
        let o = slot_idx * self.move_dim;
        let (idx, stat_slice, ti) = if let Some(ms) = self.move_static.get(&mid) {
            (ms.vocab_id, ms.feats.as_slice(), ms.type_idx)
        } else {
            let idx = if mid.is_empty() {
                self.pad
            } else {
                self.moves.get(&mid).copied().unwrap_or(self.other)
            };
            (idx, self.empty_move_feats.as_slice(), None)
        };
        moves_ids[slot_idx] = idx;
        move_feats[o..o + self.move_dim].copy_from_slice(stat_slice);
        if let Some(t) = ti {
            move_feats[o + self.vi.stab] = stab[t];
        }
        if let Some(rm) = req_move {
            move_feats[o + self.vi.pp_known] = 1.0;
            let pp = rm.get("pp").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let maxpp = rm.get("maxpp").and_then(|v| v.as_f64()).unwrap_or(1.0).max(1.0);
            move_feats[o + self.vi.pp] = z32((pp / maxpp) as f32);
            move_feats[o + self.vi.disabled] = if json_truthy(rm.get("disabled")) {
                1.0
            } else {
                0.0
            };
        }
        if let Some(mc) = calc {
            move_feats[o + self.vi.calc_present] = 1.0;
            move_feats[o + self.vi.dmg_lo] = z32(mc.dmg[0].min(1.0) as f32);
            move_feats[o + self.vi.dmg_hi] = z32(mc.dmg[1].min(1.0) as f32);
            if let Some(td) = mc.tera_dmg {
                move_feats[o + self.vi.tera_dmg_lo] = z32(td[0].min(1.0) as f32);
                move_feats[o + self.vi.tera_dmg_hi] = z32(td[1].min(1.0) as f32);
            }
        }
    }

    fn write_common(
        &self,
        mon_f: &mut [f32],
        sid: &str,
        active: bool,
        fainted: bool,
        status: &str,
        boosts: &BoostsTable,
        types: &[String],
        tera: Option<&str>,
        volatiles: &[String],
        stab_out: &mut [f32],
    ) {
        let m = &self.mi;
        mon_f[m.present] = 1.0;
        mon_f[m.active] = if active { 1.0 } else { 0.0 };
        mon_f[m.fainted] = if fainted { 1.0 } else { 0.0 };
        if !status.is_empty() {
            if let Some(&si) = self.status_idx.get(status) {
                mon_f[m.status + si] = 1.0;
            }
        }
        for (bname, bval) in [
            ("atk", boosts.atk),
            ("def", boosts.def),
            ("spa", boosts.spa),
            ("spd", boosts.spd),
            ("spe", boosts.spe),
            ("accuracy", boosts.accuracy),
            ("evasion", boosts.evasion),
        ] {
            if bval != 0 {
                if let Some(&bi) = self.boost_idx.get(bname) {
                    mon_f[m.boosts + bi] = z32((bval as f64 / 6.0) as f32);
                }
            }
        }

        let sp = self.species_static.get(sid);
        if !types.is_empty() {
            for t in types {
                if let Some(&ti) = self.type_idx.get(t) {
                    mon_f[m.types + ti] = 1.0;
                }
            }
        } else if let Some(sp_s) = sp {
            for &ti in &sp_s.dex_types {
                mon_f[m.types + ti] = 1.0;
            }
        }
        stab_out.copy_from_slice(&mon_f[m.types..m.types + m.types_len]);
        if tera.map_or(false, |t| !t.is_empty()) {
            mon_f[m.terastallized] = 1.0;
            if let Some(sp_s) = sp {
                for &ti in &sp_s.dex_types {
                    stab_out[ti] = 1.0;
                }
            }
        }
        if let Some(sp_s) = sp {
            mon_f[m.base_stats..m.base_stats + 6].copy_from_slice(&sp_s.base_scaled);
        }
        let mut fallen = 0_u32;
        for vol in volatiles {
            let vid = to_id(vol);
            if let Some(&vi) = self.vol_idx.get(&vid) {
                mon_f[m.volatiles + vi] = 1.0;
            } else if vid.starts_with("protosynthesis") || vid.starts_with("quarkdrive") {
                mon_f[m.booster_active] = 1.0;
            } else if let Some(rest) = vid.strip_prefix("fallen") {
                if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(n) = rest.parse::<u32>() {
                        fallen = n;
                    }
                }
            }
        }
        mon_f[m.fallen] = (fallen as f32) / 5.0;
    }

    pub fn encode_into(
        &self,
        battle: &RsBattle,
        side: SideID,
        calc: &mut FeatureCalc,
        mask: Option<&OppRevealMask>,
        revealed_only: bool,
        belief_bytes: Option<&[u8]>,
        patch_belief: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        let expected_belief_bytes = self.n_slots * self.belief_dim * 4;
        if let Some(bb) = belief_bytes {
            if bb.len() != expected_belief_bytes {
                return Err(format!(
                    "belief_bytes length {} != expected {}",
                    bb.len(),
                    expected_belief_bytes
                ));
            }
        }

        let cf: Option<ComputedFeatures> =
            calc.build_features_typed(battle, side, mask, revealed_only);

        let si = side.index();
        let opp_si = battle.sides[si].foe_index.unwrap_or(1 - si);
        let me = &battle.sides[si];
        let opp = &battle.sides[opp_si];

        let n = 2 * self.n_slots;
        let mut species_ids = vec![0_i32; n];
        let mut items_ids = vec![0_i32; n];
        let mut abilities_ids = vec![0_i32; n];
        let mut moves_ids = vec![0_i32; n * self.n_moves];
        let mut mon_feats = vec![0.0_f32; n * self.mon_dim];
        let mut move_feats = vec![0.0_f32; n * self.n_moves * self.move_dim];
        let mut glob_feats = vec![0.0_f32; self.glob_dim];
        let mut mask_bytes = vec![0_u8; self.n_actions];

        let default_wait = serde_json::json!({"wait": true});
        let req = me.active_request_json.as_ref().unwrap_or(&default_wait);
        let req_team = req
            .get("side")
            .and_then(|s| s.get("pokemon"))
            .and_then(|v| v.as_array());
        let req_active = req
            .get("active")
            .and_then(|a| a.as_array())
            .and_then(|a| a.first())
            .filter(|v| !v.is_null());
        let req_active_moves = req_active
            .and_then(|a| a.get("moves"))
            .and_then(|m| m.as_array())
            .filter(|a| !a.is_empty());

        let empty_boosts = BoostsTable::default();
        let empty_vols: Vec<String> = Vec::new();
        let mut stab_buf = vec![0.0_f32; self.mi.types_len];

        // Own party in request order (sorted by p.position).
        let mut by_pos: Vec<usize> = (0..me.pokemon.len()).collect();
        by_pos.sort_by_key(|&i| me.pokemon[i].position);
        let my_count = by_pos.len().min(self.n_slots);

        let mut my_fainted_count = 0_usize;
        let mut my_tera_used = false;
        let stat_scale32 = self.stat_scale as f32;

        for (i, &p_idx) in by_pos.iter().take(my_count).enumerate() {
            let p = &me.pokemon[p_idx];
            if p.fainted {
                my_fainted_count += 1;
            }
            if p.terastallized.as_deref().map_or(false, |t| !t.is_empty()) {
                my_tera_used = true;
            }
            let rp = req_team.and_then(|rt| rt.get(i));
            let details = rp
                .and_then(|v| v.get("details"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let sp_from_details = details.split(',').next().filter(|s| !s.is_empty());
            let sp_name = sp_from_details.unwrap_or_else(|| {
                battle
                    .dex
                    .species()
                    .get_by_id(&p.species_id)
                    .map(|s| s.name.as_str())
                    .unwrap_or_else(|| p.species_id.as_str())
            });
            let sid = to_id(sp_name);
            species_ids[i] = self.table_index(&self.species, &sid, false);
            items_ids[i] = self.table_index(&self.items, p.item.as_str(), false);
            abilities_ids[i] = self.table_index(&self.abilities, p.ability.as_str(), false);

            let active_flag = rp
                .and_then(|v| v.get("active"))
                .and_then(|v| v.as_bool())
                .unwrap_or(p.is_active);
            let boosts = if p.is_active { &p.boosts } else { &empty_boosts };
            let vols = if p.is_active {
                volatiles_list(p)
            } else {
                empty_vols.clone()
            };
            let o = i * self.mon_dim;
            let mon_slice = &mut mon_feats[o..o + self.mon_dim];
            self.write_common(
                mon_slice,
                &sid,
                active_flag,
                p.fainted,
                p.status.as_str(),
                boosts,
                &p.types,
                p.terastallized.as_deref(),
                &vols,
                &mut stab_buf,
            );
            let hp_frac = if p.fainted || p.maxhp <= 0 {
                0.0
            } else {
                p.hp as f64 / p.maxhp as f64
            };
            mon_slice[self.mi.is_mine] = 1.0;
            mon_slice[self.mi.revealed] = 1.0;
            mon_slice[self.mi.hp] = z32(hp_frac as f32);
            mon_slice[self.mi.level] = (parse_level(details) as f32) / 100.0;
            let tera_src = p
                .terastallized
                .as_deref()
                .filter(|s| !s.is_empty())
                .or(p.tera_type.as_deref())
                .unwrap_or("");
            if let Some(&ti) = self.type_idx.get(tera_src) {
                mon_slice[self.mi.tera_type + ti] = 1.0;
            }
            mon_slice[self.mi.stats_known] = 1.0;
            for (k, sk) in self.stat_order.iter().take(6).enumerate() {
                let raw_v = match sk.as_str() {
                    "hp" => p.maxhp,
                    "atk" => p.base_stored_stats.atk,
                    "def" => p.base_stored_stats.def,
                    "spa" => p.base_stored_stats.spa,
                    "spd" => p.base_stored_stats.spd,
                    "spe" => p.base_stored_stats.spe,
                    _ => 0,
                };
                mon_slice[self.mi.stats + k] = (raw_v as f32) / stat_scale32;
            }
            mon_slice[self.mi.item_known] = 1.0;
            mon_slice[self.mi.ability_known] = 1.0;
            mon_slice[self.mi.moves_known] = 1.0;

            let party_calc: Option<&PartyCalcFeat> = cf
                .as_ref()
                .and_then(|c| c.party.get(i))
                .and_then(|x| x.as_ref());
            if let Some(pc) = party_calc {
                mon_slice[self.mi.calc_present] = 1.0;
                mon_slice[self.mi.calc_best_dmg] = z32(pc.best_dmg.min(1.0) as f32);
                if let Some(obd) = pc.opp_best_known_dmg {
                    mon_slice[self.mi.calc_opp_best_dmg] = z32(obd.min(1.0) as f32);
                    mon_slice[self.mi.calc_opp_dmg_known] = 1.0;
                }
                mon_slice[self.mi.calc_opp_stab_eff] = z32((pc.opp_stab_eff / 4.0) as f32);
                mon_slice[self.mi.calc_speed] = z32((pc.speed / self.stat_scale) as f32);
            }

            let is_active_req = active_flag && i == 0 && req_active.is_some();
            if is_active_req {
                if let Some(rms) = req_active_moves {
                    let mv_calcs = cf.as_ref().and_then(|c| c.moves.as_deref());
                    for (k, rm) in rms.iter().take(self.n_moves).enumerate() {
                        let mid = rm.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        let mc = mv_calcs.and_then(|ms| ms.get(k));
                        self.encode_move(
                            &mut moves_ids,
                            &mut move_feats,
                            i,
                            k,
                            mid,
                            &stab_buf,
                            Some(rm),
                            mc,
                        );
                    }
                    continue;
                }
            }
            let mv_calcs = if is_active_req {
                cf.as_ref().and_then(|c| c.moves.as_deref())
            } else {
                None
            };
            for (k, slot) in p.move_slots.iter().take(self.n_moves).enumerate() {
                let mc = mv_calcs.and_then(|ms| ms.get(k));
                self.encode_move(
                    &mut moves_ids,
                    &mut move_feats,
                    i,
                    k,
                    slot.id.as_str(),
                    &stab_buf,
                    None,
                    mc,
                );
            }
        }
        // Any remaining own mons beyond n_slots still wouldn't occur in 6v6, count fainted just in case.
        for &p_idx in by_pos.iter().skip(my_count) {
            let p = &me.pokemon[p_idx];
            if p.fainted {
                my_fainted_count += 1;
            }
            if p.terastallized.as_deref().map_or(false, |t| !t.is_empty()) {
                my_tera_used = true;
            }
        }

        // Opponent party in opp.pokemon array order.
        let mut opp_views: Vec<OppMonView> = Vec::with_capacity(opp.pokemon.len());
        for (j, p) in opp.pokemon.iter().enumerate() {
            opp_views.push(battle.view_opp_mon(p, j, mask));
        }

        let mut opp_fainted_count = 0_usize;
        let mut opp_seen_count = 0_usize;
        let mut opp_tera_used = false;
        for v in &opp_views {
            if v.fainted {
                opp_fainted_count += 1;
            }
            if v.hp > 0.0 || v.fainted {
                opp_seen_count += 1;
            }
            if v.tera.as_deref().map_or(false, |t| !t.is_empty()) {
                opp_tera_used = true;
            }
        }

        for (j, v) in opp_views.iter().take(self.n_slots).enumerate() {
            let s = self.n_slots + j;
            let sid = to_id(&v.species);
            species_ids[s] = self.table_index(&self.species, &sid, false);
            let item_str = v.item.as_deref().unwrap_or("");
            if item_str.is_empty() || item_str == "(exists)" {
                let removed = v.item_gone || v.volatiles.iter().any(|x| to_id(x) == "itemremoved");
                items_ids[s] = if removed { self.none } else { self.unknown };
            } else {
                items_ids[s] = self.table_index(&self.items, item_str, false);
            }
            abilities_ids[s] =
                self.table_index(&self.abilities, v.ability.as_deref().unwrap_or(""), true);

            let o = s * self.mon_dim;
            let mon_slice = &mut mon_feats[o..o + self.mon_dim];
            self.write_common(
                mon_slice,
                &sid,
                v.active,
                v.fainted,
                v.status.as_deref().unwrap_or(""),
                &v.boosts,
                &v.types,
                v.tera.as_deref(),
                &v.volatiles,
                &mut stab_buf,
            );
            let seen = v.hp > 0.0 || v.fainted;
            mon_slice[self.mi.revealed] = if seen { 1.0 } else { 0.0 };
            mon_slice[self.mi.hp] = if seen { z32(v.hp as f32) } else { 1.0 };
            mon_slice[self.mi.level] = (v.level as f32) / 100.0;
            if let Some(ref tera) = v.tera {
                if let Some(&ti) = self.type_idx.get(tera) {
                    mon_slice[self.mi.tera_type + ti] = 1.0;
                }
            }
            mon_slice[self.mi.item_known] = if items_ids[s] != self.unknown { 1.0 } else { 0.0 };
            mon_slice[self.mi.ability_known] =
                if abilities_ids[s] != self.unknown { 1.0 } else { 0.0 };
            let known_n = v.moves.len().min(self.n_moves);
            mon_slice[self.mi.moves_known] = (known_n as f32) / (self.n_moves as f32);
            for k in 0..self.n_moves {
                if k < v.moves.len() {
                    self.encode_move(
                        &mut moves_ids,
                        &mut move_feats,
                        s,
                        k,
                        &v.moves[k],
                        &stab_buf,
                        None,
                        None,
                    );
                } else {
                    moves_ids[s * self.n_moves + k] = self.unknown;
                }
            }
        }

        // Global features.
        let g = &mut glob_feats;
        let gi = &self.gi;
        g[gi.turn] = (battle.turn.max(0).min(100) as f32) / 100.0;
        g[gi.team_preview] = if json_truthy(req.get("teamPreview")) { 1.0 } else { 0.0 };
        let fs0 = req
            .get("forceSwitch")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first());
        g[gi.force_switch] = if json_truthy(fs0) { 1.0 } else { 0.0 };
        let trapped = req_active
            .map(|ar| {
                json_truthy(ar.get("trapped")) || json_truthy(ar.get("maybeTrapped"))
            })
            .unwrap_or(false);
        g[gi.trapped] = if trapped { 1.0 } else { 0.0 };
        let can_tera = req_active
            .map(|ar| json_truthy(ar.get("canTerastallize")))
            .unwrap_or(false);
        g[gi.can_tera] = if can_tera { 1.0 } else { 0.0 };
        g[gi.my_tera_used] = if my_tera_used { 1.0 } else { 0.0 };
        g[gi.opp_tera_used] = if opp_tera_used { 1.0 } else { 0.0 };

        let mut w = to_id(battle.field.weather.as_str());
        if let Some(alias) = self.weather_aliases.get(&w) {
            w = alias.clone();
        }
        if let Some(&wi) = self.weather_idx.get(&w) {
            g[gi.weather + wi] = 1.0;
        }
        let mut t = to_id(battle.field.terrain.as_str());
        if !t.ends_with("terrain") {
            t.push_str("terrain");
        }
        if let Some(&ti) = self.terrain_idx.get(&t) {
            g[gi.terrain + ti] = 1.0;
        }
        for pw in battle.field.pseudo_weather.keys() {
            if let Some(&pi) = self.pseudo_idx.get(&to_id(pw.as_str())) {
                g[gi.pseudo_weather + pi] = 1.0;
            }
        }
        for (cname, div, col) in &gi.my_side_cols {
            let mut best_v = 0_i32;
            for (k, st) in &me.side_conditions {
                if to_id(k.as_str()) == *cname {
                    best_v = st.borrow().layers.unwrap_or(1).max(1);
                    break;
                }
            }
            if best_v > 0 {
                g[*col] = (best_v.min(*div) as f32) / (*div as f32);
            }
        }
        for (cname, div, col) in &gi.opp_side_cols {
            let mut best_v = 0_i32;
            for (k, st) in &opp.side_conditions {
                if to_id(k.as_str()) == *cname {
                    best_v = st.borrow().layers.unwrap_or(1).max(1);
                    break;
                }
            }
            if best_v > 0 {
                g[*col] = (best_v.min(*div) as f32) / (*div as f32);
            }
        }
        let n_slots_f = self.n_slots as f32;
        let my_alive = me.pokemon.len().saturating_sub(my_fainted_count);
        let opp_total = if opp.pokemon.is_empty() {
            self.n_slots
        } else {
            opp.pokemon.len()
        };
        g[gi.my_alive] = (my_alive as f32) / n_slots_f;
        g[gi.opp_alive] = (opp_total.saturating_sub(opp_fainted_count) as f32) / n_slots_f;
        g[gi.opp_revealed] = (opp_seen_count as f32) / n_slots_f;
        g[gi.opp_total] = (opp_total as f32) / n_slots_f;
        if let Some(ref c) = cf {
            g[gi.calc_present] = 1.0;
            g[gi.calc_opp_speed] = z32((c.opp_speed_est / self.stat_scale) as f32);
        }
        g[gi.belief_present] = if self.belief_dim > 0 { 1.0 } else { 0.0 };

        // Action mask (exact match to sim/src/encode.mjs legalMask).
        if !json_truthy(req.get("wait")) && !json_truthy(req.get("teamPreview")) {
            if let Some(party) = req_team {
                if json_truthy(req.get("forceSwitch")) {
                    if json_truthy(fs0) && !party.is_empty() {
                        let reviving = json_truthy(party[0].get("reviving"));
                        for (pos, p) in party.iter().enumerate().skip(1) {
                            let cond = p.get("condition").and_then(|v| v.as_str()).unwrap_or("");
                            if cond_fainted(cond) == reviving {
                                mask_bytes[self.switch0 + pos - 1] = 1;
                            }
                        }
                    }
                } else if let Some(ar) = req_active {
                    let mut move_indices = Vec::with_capacity(self.n_moves);
                    if let Some(mvs) = ar.get("moves").and_then(|v| v.as_array()) {
                        for (slot, m) in mvs.iter().enumerate() {
                            let disabled = json_truthy(m.get("disabled"));
                            let pp = m.get("pp").and_then(|v| v.as_i64()).unwrap_or(1);
                            let mid = m.get("id").and_then(|v| v.as_str()).unwrap_or("");
                            if disabled || (pp == 0 && mid != "struggle") {
                                continue;
                            }
                            move_indices.push(self.move0 + slot);
                        }
                    }
                    for &idx in &move_indices {
                        mask_bytes[idx] = 1;
                    }
                    if json_truthy(ar.get("canTerastallize")) {
                        for &idx in &move_indices {
                            mask_bytes[self.tera0 + idx] = 1;
                        }
                    }
                    let is_trapped =
                        json_truthy(ar.get("trapped")) || json_truthy(ar.get("maybeTrapped"));
                    if !is_trapped {
                        for (pos, p) in party.iter().enumerate().skip(1) {
                            let is_act = json_truthy(p.get("active"));
                            let cond = p.get("condition").and_then(|v| v.as_str()).unwrap_or("");
                            if !is_act && !cond_fainted(cond) {
                                mask_bytes[self.switch0 + pos - 1] = 1;
                            }
                        }
                    }
                }
            }
        }

        // Write contiguous wire bytes in StateEncoder._wire_layout order.
        out.reserve(self.wire_bytes);
        for &v in &species_ids {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &items_ids {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &abilities_ids {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &moves_ids {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &mon_feats {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &move_feats {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &glob_feats {
            out.extend_from_slice(&v.to_le_bytes());
        }
        if expected_belief_bytes > 0 {
            if let Some(bb) = belief_bytes {
                if patch_belief {
                    if let Some(ref bp) = self.belief_patch {
                        if self.belief_dim >= bp.min_dim {
                            let mut b_floats: Vec<f32> = bb
                                .chunks_exact(4)
                                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect();
                            for (j, v) in opp_views.iter().take(self.n_slots).enumerate() {
                                let row = &mut b_floats[j * self.belief_dim..(j + 1) * self.belief_dim];
                                let item_s = v.item.as_deref().unwrap_or("");
                                if !item_s.is_empty() && item_s != "(exists)" {
                                    let iid = to_id(item_s);
                                    for c in &mut row[..=bp.other_col] {
                                        *c = 0.0;
                                    }
                                    if let Some(&col) = bp.item_slot_idx.get(&iid) {
                                        row[col] = 1.0;
                                    } else {
                                        row[bp.other_col] = 1.0;
                                    }
                                    row[bp.p_scarf_col] = if iid == "choicescarf" { 1.0 } else { 0.0 };
                                } else if v.item_gone
                                    || v.volatiles.iter().any(|x| to_id(x) == "itemremoved")
                                {
                                    for c in &mut row[..bp.other_col] {
                                        *c = 0.0;
                                    }
                                    row[bp.other_col] = 1.0;
                                    row[bp.p_scarf_col] = 0.0;
                                }

                                if let Some(ref t) = v.tera {
                                    if !t.is_empty() {
                                        if let Some(&ti) = bp.tera_idx.get(t) {
                                            for c in &mut row[bp.tera0..bp.roles0] {
                                                *c = 0.0;
                                            }
                                            row[bp.tera0 + ti] = 1.0;
                                        }
                                    }
                                }

                                for mv in &v.moves {
                                    if let Some(roles) = bp.move_to_roles.get(&to_id(mv)) {
                                        for &ri in roles {
                                            row[bp.roles0 + ri] = 1.0;
                                        }
                                    }
                                }
                            }
                            for &v in &b_floats {
                                out.extend_from_slice(&v.to_le_bytes());
                            }
                        } else {
                            out.extend_from_slice(bb);
                        }
                    } else {
                        out.extend_from_slice(bb);
                    }
                } else {
                    out.extend_from_slice(bb);
                }
            } else {
                out.resize(out.len() + expected_belief_bytes, 0);
            }
        }
        out.extend_from_slice(&mask_bytes);

        Ok(())
    }
}
