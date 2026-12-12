//! Gen 9 data tables of @smogon/calc 0.12.0, exported by tools/export_data.mjs.
//! All strings are interned as `&'static str` so mechanics copy and compare them cheaply.
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

pub type S = &'static str;

/// JS `undefined` where a string is expected and `undefined === undefined` matters (move types,
/// item lookups that return undefined). toID of it is "undefined", which no table holds.
pub const UNDEF: S = "undefined";

static INTERN: OnceLock<Mutex<HashSet<S>>> = OnceLock::new();

pub fn intern(s: &str) -> S {
    let mut set = INTERN
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .unwrap();
    if let Some(&x) = set.get(s) {
        return x;
    }
    let x: S = Box::leak(s.to_string().into_boxed_str());
    set.insert(x);
    x
}

/// @smogon/calc's toID.
pub fn to_id(text: &str) -> String {
    let l = text.to_lowercase();
    if l == "flabébé" {
        return "flabebe".into();
    }
    l.chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect()
}

pub const STATS: [&str; 6] = ["hp", "atk", "def", "spa", "spd", "spe"];
pub fn stat_index(s: &str) -> Option<usize> {
    STATS.iter().position(|x| *x == s)
}

pub struct Species {
    pub name: S,
    pub types: [S; 2], // "" when absent
    pub base_stats: [f64; 6],
    pub weightkg: f64,
    pub gender: S, // "" when absent
    pub ability0: S,
    pub nfe: bool,
}

pub mod flag {
    pub const CONTACT: u16 = 1;
    pub const PUNCH: u16 = 2;
    pub const BITE: u16 = 4;
    pub const PULSE: u16 = 8;
    pub const SOUND: u16 = 16;
    pub const BULLET: u16 = 32;
    pub const SLICING: u16 = 64;
    pub const WIND: u16 = 128;
}

pub struct MoveData {
    pub name: S,
    pub id: S,
    pub mtype: S,
    pub category: S, // "" when absent
    pub base_power: f64,
    pub flags: u16,
    pub multihit: Option<(f64, f64)>, // (n, n) when a fixed number
    pub multihit_fixed: bool,
    pub multiaccuracy: bool,
    pub self_boosts: [f64; 6],
    pub secondaries: bool,
    pub target: S,
    pub recoil: bool,
    pub has_crash_damage: bool,
    pub will_crit: bool,
    pub drain: bool,
    pub priority: f64,
    pub ignore_defensive: bool,
    pub override_defensive_stat: S,
    pub breaks_protect: bool,
    pub is_z: bool,
    pub is_max: bool,
}

pub struct ItemData {
    pub mega_stone: Vec<S>,
    pub natural_gift: Option<(S, f64)>,
}

pub struct Nature {
    pub plus: S,
    pub minus: S,
}

pub struct TypeData {
    pub effectiveness: HashMap<S, f64>,
}

pub struct Data {
    pub calc_version: String,
    pub species: HashMap<String, Species>,
    pub moves: HashMap<String, MoveData>,
    pub items: HashMap<String, ItemData>,
    pub natures: HashMap<String, Nature>,
    pub types: HashMap<String, TypeData>,
    pub fling: HashMap<S, f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawSpecies {
    name: String,
    types: Vec<String>,
    base_stats: HashMap<String, f64>,
    weightkg: f64,
    gender: Option<String>,
    ability0: Option<String>,
    nfe: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MultiHit {
    N(f64),
    Range(Vec<f64>),
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawMove {
    name: String,
    #[serde(rename = "type")]
    mtype: String,
    category: Option<String>,
    base_power: f64,
    flags: HashMap<String, f64>,
    multihit: Option<MultiHit>,
    multiaccuracy: bool,
    self_boosts: Option<HashMap<String, f64>>,
    secondaries: bool,
    target: Option<String>,
    recoil: bool,
    has_crash_damage: bool,
    will_crit: bool,
    drain: bool,
    priority: f64,
    ignore_defensive: bool,
    override_defensive_stat: Option<String>,
    breaks_protect: bool,
    is_z: bool,
    is_max: bool,
}

#[derive(Deserialize)]
struct RawGift {
    #[serde(rename = "type")]
    t: String,
    #[serde(rename = "basePower")]
    p: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawItem {
    mega_stone: Vec<String>,
    natural_gift: Option<RawGift>,
}

#[derive(Deserialize)]
struct RawNature {
    plus: Option<String>,
    minus: Option<String>,
}

#[derive(Deserialize)]
struct RawType {
    effectiveness: HashMap<String, f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawData {
    calc_version: String,
    species: HashMap<String, RawSpecies>,
    moves: HashMap<String, RawMove>,
    items: HashMap<String, RawItem>,
    natures: HashMap<String, RawNature>,
    types: HashMap<String, RawType>,
    fling: HashMap<String, f64>,
}

fn opt(s: &Option<String>) -> S {
    s.as_deref().map(intern).unwrap_or("")
}

fn stats6(m: &HashMap<String, f64>) -> [f64; 6] {
    let mut out = [0.0; 6];
    for (k, v) in m {
        if let Some(i) = stat_index(k) {
            out[i] = *v;
        }
    }
    out
}

impl Data {
    pub fn parse(json: &str) -> Data {
        let raw: RawData = serde_json::from_str(json).expect("calc data");
        let species = raw
            .species
            .into_iter()
            .map(|(id, s)| {
                let mut types = ["", ""];
                for (i, t) in s.types.iter().take(2).enumerate() {
                    types[i] = intern(t);
                }
                (
                    id,
                    Species {
                        name: intern(&s.name),
                        types,
                        base_stats: stats6(&s.base_stats),
                        weightkg: s.weightkg,
                        gender: opt(&s.gender),
                        ability0: opt(&s.ability0),
                        nfe: s.nfe,
                    },
                )
            })
            .collect();
        let moves = raw
            .moves
            .into_iter()
            .map(|(id, m)| {
                let mut flags = 0u16;
                for (k, v) in &m.flags {
                    if *v == 0.0 {
                        continue;
                    }
                    flags |= match k.as_str() {
                        "contact" => flag::CONTACT,
                        "punch" => flag::PUNCH,
                        "bite" => flag::BITE,
                        "pulse" => flag::PULSE,
                        "sound" => flag::SOUND,
                        "bullet" => flag::BULLET,
                        "slicing" => flag::SLICING,
                        "wind" => flag::WIND,
                        _ => 0,
                    };
                }
                let (multihit, multihit_fixed) = match &m.multihit {
                    None => (None, false),
                    Some(MultiHit::N(n)) => (Some((*n, *n)), true),
                    Some(MultiHit::Range(v)) => (Some((v[0], v[1])), false),
                };
                let mv = MoveData {
                    name: intern(&m.name),
                    id: intern(&id),
                    mtype: intern(&m.mtype),
                    category: opt(&m.category),
                    base_power: m.base_power,
                    flags,
                    multihit,
                    multihit_fixed,
                    multiaccuracy: m.multiaccuracy,
                    self_boosts: m.self_boosts.as_ref().map(stats6).unwrap_or([0.0; 6]),
                    secondaries: m.secondaries,
                    target: opt(&m.target),
                    recoil: m.recoil,
                    has_crash_damage: m.has_crash_damage,
                    will_crit: m.will_crit,
                    drain: m.drain,
                    priority: m.priority,
                    ignore_defensive: m.ignore_defensive,
                    override_defensive_stat: opt(&m.override_defensive_stat),
                    breaks_protect: m.breaks_protect,
                    is_z: m.is_z,
                    is_max: m.is_max,
                };
                (id, mv)
            })
            .collect();
        let items = raw
            .items
            .into_iter()
            .map(|(id, i)| {
                (
                    id,
                    ItemData {
                        mega_stone: i.mega_stone.iter().map(|s| intern(s)).collect(),
                        natural_gift: i.natural_gift.map(|g| (intern(&g.t), g.p)),
                    },
                )
            })
            .collect();
        let natures = raw
            .natures
            .into_iter()
            .map(|(id, n)| {
                (
                    id,
                    Nature {
                        plus: opt(&n.plus),
                        minus: opt(&n.minus),
                    },
                )
            })
            .collect();
        let types = raw
            .types
            .into_iter()
            .map(|(id, t)| {
                (
                    id,
                    TypeData {
                        effectiveness: t
                            .effectiveness
                            .iter()
                            .map(|(k, v)| (intern(k), *v))
                            .collect(),
                    },
                )
            })
            .collect();
        let fling = raw.fling.iter().map(|(k, v)| (intern(k), *v)).collect();
        Data {
            calc_version: raw.calc_version,
            species,
            moves,
            items,
            natures,
            types,
            fling,
        }
    }

    pub fn get() -> &'static Data {
        static DATA: OnceLock<Data> = OnceLock::new();
        DATA.get_or_init(|| Data::parse(include_str!("../data/gen9.json")))
    }
}
