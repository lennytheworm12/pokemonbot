//! Pokemon, Move and Field as @smogon/calc builds them (pokemon.js, move.js, field.js).
use crate::data::{intern, stat_index, to_id, Data, MoveData, Species, S, STATS, UNDEF};
use serde::Deserialize;

#[derive(Clone)]
pub struct Mon {
    pub species: &'static Species,
    pub name: S,
    pub types: [S; 2],
    pub level: f64,
    pub gender: S,
    pub ability: S,
    pub ability_on: bool,
    pub is_dynamaxed: bool,
    pub dynamax_level: f64,
    pub weightkg: f64,
    pub allies_fainted: f64, // 0 when undefined
    pub boosted_stat: S,
    pub tera_type: S,
    pub item: S,
    pub disabled_item: S,
    pub nature: S,
    pub nature_ok: bool, // gen.natures.get(nature) exists; desc text throws otherwise
    pub ivs: [f64; 6],
    pub evs: [f64; 6],
    pub boosts: [f64; 6],
    pub raw_stats: [f64; 6],
    pub stats: [f64; 6],
    pub original_cur_hp: f64,
    pub status: S,
}

/// What a spec says (pokemon.js constructor options); "" / None for undefined.
#[derive(Clone, Default)]
pub struct MonOptions {
    pub level: f64,
    pub gender: S,
    pub ability: S,
    pub ability_on: bool,
    pub is_dynamaxed: bool,
    pub dynamax_level: Option<f64>,
    pub allies_fainted: f64,
    pub boosted_stat: S,
    pub tera_type: S,
    pub item: S,
    pub nature: S,
    pub ivs: [Option<f64>; 6],
    pub evs: [Option<f64>; 6],
    pub boosts: [Option<f64>; 6],
    pub raw_stats: [Option<f64>; 6],
    pub original_cur_hp: f64,
    pub status: S,
}

fn with_default(v: &[Option<f64>; 6], d: f64) -> [f64; 6] {
    let mut out = [d; 6];
    for i in 0..6 {
        if let Some(x) = v[i] {
            out[i] = x;
        }
    }
    out
}

pub fn calc_stat(
    data: &Data,
    stat: usize,
    base: f64,
    iv: f64,
    ev: f64,
    level: f64,
    nature: S,
) -> f64 {
    if stat == 0 {
        return if base == 1.0 {
            base
        } else {
            (((base * 2.0 + iv + (ev / 4.0).floor()) * level) / 100.0).floor() + level + 10.0
        };
    }
    let (plus, minus) = if !nature.is_empty() {
        match data.natures.get(&to_id(nature)) {
            Some(n) => (n.plus, n.minus),
            None => ("", ""),
        }
    } else {
        ("", "")
    };
    let s = STATS[stat];
    let n = if plus == s && minus == s {
        1.0
    } else if plus == s {
        1.1
    } else if minus == s {
        0.9
    } else {
        1.0
    };
    (((((base * 2.0 + iv + (ev / 4.0).floor()) * level) / 100.0).floor() + 5.0) * n).floor()
}

impl Mon {
    pub fn new(data: &'static Data, name: S, o: &MonOptions) -> Result<Mon, String> {
        let species = data
            .species
            .get(&to_id(name))
            .ok_or_else(|| format!("unknown species {name}"))?;
        Ok(Mon::build(data, species, name, o))
    }

    pub fn build(data: &Data, species: &'static Species, name: S, o: &MonOptions) -> Mon {
        let level = if o.level != 0.0 && !o.level.is_nan() {
            o.level
        } else {
            100.0
        };
        let gender = if !o.gender.is_empty() {
            o.gender
        } else if !species.gender.is_empty() {
            species.gender
        } else {
            "M"
        };
        let ability = if !o.ability.is_empty() {
            o.ability
        } else {
            species.ability0
        };
        let nature = if o.nature.is_empty() {
            "Serious"
        } else {
            o.nature
        };
        let ivs = with_default(&o.ivs, 31.0);
        let evs = with_default(&o.evs, 0.0);
        let boosts = with_default(&o.boosts, 0.0);
        let mut raw = [0.0; 6];
        for i in 0..6 {
            raw[i] = o.raw_stats[i].unwrap_or_else(|| {
                calc_stat(
                    data,
                    i,
                    species.base_stats[i],
                    ivs[i],
                    evs[i],
                    level,
                    nature,
                )
            });
        }
        let cur = o.original_cur_hp;
        let original_cur_hp = if cur != 0.0 && !cur.is_nan() && cur <= raw[0] {
            cur
        } else {
            raw[0]
        };
        Mon {
            species,
            name,
            types: species.types,
            level,
            gender,
            ability,
            ability_on: o.ability_on,
            is_dynamaxed: o.is_dynamaxed,
            dynamax_level: if o.is_dynamaxed {
                o.dynamax_level.unwrap_or(10.0)
            } else {
                0.0
            },
            weightkg: if o.is_dynamaxed {
                0.0
            } else {
                species.weightkg
            },
            allies_fainted: o.allies_fainted,
            boosted_stat: o.boosted_stat,
            tera_type: o.tera_type,
            item: o.item,
            disabled_item: "",
            nature,
            nature_ok: data.natures.contains_key(&to_id(nature)),
            ivs,
            evs,
            boosts,
            raw_stats: raw,
            stats: raw,
            original_cur_hp,
            status: o.status,
        }
    }

    /// pokemon.clone(): a fresh construction from the current options (stats recomputed).
    pub fn clone_js(&self, data: &Data) -> Mon {
        let o = MonOptions {
            level: self.level,
            gender: self.gender,
            ability: self.ability,
            ability_on: self.ability_on,
            is_dynamaxed: self.is_dynamaxed,
            dynamax_level: if self.is_dynamaxed {
                Some(self.dynamax_level)
            } else {
                None
            },
            allies_fainted: self.allies_fainted,
            boosted_stat: self.boosted_stat,
            tera_type: self.tera_type,
            item: self.item,
            nature: self.nature,
            ivs: self.ivs.map(Some),
            evs: self.evs.map(Some),
            boosts: self.boosts.map(Some),
            raw_stats: self.raw_stats.map(Some),
            original_cur_hp: self.original_cur_hp,
            status: self.status,
        };
        Mon::build(data, self.species, self.name, &o)
    }

    pub fn max_hp(&self) -> f64 {
        if self.is_dynamaxed && self.species.base_stats[0] != 1.0 {
            return ((self.raw_stats[0] * (150.0 + 5.0 * self.dynamax_level)) / 100.0).floor();
        }
        self.raw_stats[0]
    }
    pub fn cur_hp(&self) -> f64 {
        if self.is_dynamaxed && self.species.base_stats[0] != 1.0 {
            return ((self.original_cur_hp * (150.0 + 5.0 * self.dynamax_level)) / 100.0).ceil();
        }
        self.original_cur_hp
    }
    #[inline]
    pub fn has_ability(&self, xs: &[&str]) -> bool {
        !self.ability.is_empty() && xs.contains(&self.ability)
    }
    #[inline]
    pub fn has_item(&self, xs: &[&str]) -> bool {
        !self.item.is_empty() && xs.contains(&self.item)
    }
    #[inline]
    pub fn has_status(&self, xs: &[&str]) -> bool {
        !self.status.is_empty() && xs.contains(&self.status)
    }
    pub fn types_include(&self, t: &str) -> bool {
        (!self.types[0].is_empty() && self.types[0] == t)
            || (!self.types[1].is_empty() && self.types[1] == t)
    }
    pub fn has_type(&self, xs: &[&str]) -> bool {
        for t in xs {
            let hit = if !self.tera_type.is_empty() && self.tera_type != "Stellar" {
                self.tera_type == *t
            } else {
                self.types_include(t)
            };
            if hit {
                return true;
            }
        }
        false
    }
    pub fn has_original_type(&self, xs: &[&str]) -> bool {
        xs.iter().any(|t| self.types_include(t))
    }
    #[inline]
    pub fn named(&self, xs: &[&str]) -> bool {
        xs.contains(&self.name)
    }
}

// --- Move ----------------------------------------------------------------------------------

#[derive(Clone)]
pub struct Move {
    pub name: S,
    pub original_name: S,
    pub id: S,
    pub bp: f64,
    pub mtype: S,
    pub category: S,
    pub flags: u16,
    pub hits: f64,
    pub multiaccuracy: bool,
    pub drops_stats: f64,
    pub times_used: f64,
    pub secondaries: bool,
    pub target: S,
    pub recoil: bool,
    pub has_crash_damage: bool,
    pub is_crit: bool,
    pub is_stellar_first_use: bool,
    pub drain: bool,
    pub priority: f64,
    pub ignore_defensive: bool,
    pub override_defensive_stat: S,
    pub breaks_protect: bool,
    pub is_z: bool,
    pub is_max: bool,
    pub times_used_with_metronome: f64, // NaN when undefined
}

impl Move {
    /// new Move(gen, name).clone(), as the feature code builds it (no options).
    pub fn new(data: &'static Data, name: &str) -> Move {
        let name_s = intern(name);
        let d: Option<&'static MoveData> = data.moves.get(&to_id(name));
        let Some(d) = d else {
            // Unknown move: {name} only. Category falls back to Status.
            return Move {
                name: name_s,
                original_name: name_s,
                id: "",
                bp: f64::NAN,
                mtype: UNDEF,
                category: "Status",
                flags: 0,
                hits: 1.0,
                multiaccuracy: false,
                drops_stats: 0.0,
                times_used: 1.0,
                secondaries: false,
                target: "any",
                recoil: false,
                has_crash_damage: false,
                is_crit: false,
                is_stellar_first_use: false,
                drain: false,
                priority: 0.0,
                ignore_defensive: false,
                override_defensive_stat: "",
                breaks_protect: false,
                is_z: false,
                is_max: false,
                times_used_with_metronome: f64::NAN,
            };
        };
        let hits = match d.multihit {
            None => 1.0,
            Some((n, _)) if d.multihit_fixed => n,
            Some((lo, _)) => lo + 1.0,
        };
        let typeless = d.id == "struggle";
        let category = if d.category.is_empty() {
            "Status"
        } else {
            d.category
        };
        let stat = if category == "Special" { 3 } else { 1 };
        let b = d.self_boosts[stat];
        let drops_stats = if b != 0.0 && b < 0.0 { b.abs() } else { 0.0 };
        let mut bp = d.base_power;
        if bp == 0.0 && ["return", "frustration", "pikapapow", "veeveevolley"].contains(&d.id) {
            bp = 102.0;
        }
        Move {
            name: d.name,
            original_name: name_s,
            id: d.id,
            bp,
            mtype: if typeless { "???" } else { d.mtype },
            category,
            flags: d.flags,
            hits,
            multiaccuracy: d.multiaccuracy,
            drops_stats,
            times_used: 1.0,
            secondaries: d.secondaries,
            target: if d.target.is_empty() { "any" } else { d.target },
            recoil: d.recoil,
            has_crash_damage: d.has_crash_damage,
            is_crit: d.will_crit,
            is_stellar_first_use: false,
            drain: d.drain,
            priority: d.priority,
            ignore_defensive: d.ignore_defensive,
            override_defensive_stat: d.override_defensive_stat,
            breaks_protect: d.breaks_protect,
            is_z: d.is_z,
            is_max: d.is_max,
            times_used_with_metronome: f64::NAN,
        }
    }
    #[inline]
    pub fn named(&self, xs: &[&str]) -> bool {
        xs.contains(&self.name)
    }
    #[inline]
    pub fn has_type(&self, xs: &[&str]) -> bool {
        xs.contains(&self.mtype)
    }
    #[inline]
    pub fn flag(&self, f: u16) -> bool {
        self.flags & f != 0
    }
}

// --- Field ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
pub struct Side {
    pub spikes: f64,
    pub is_sr: bool,
    pub is_reflect: bool,
    pub is_light_screen: bool,
    pub is_protected: bool,
    pub is_foresight: bool,
    pub is_charge: bool,
    pub is_tailwind: bool,
    pub is_helping_hand: bool,
    pub is_flower_gift: bool,
    pub is_power_trick: bool,
    pub is_friend_guard: bool,
    pub is_aurora_veil: bool,
    pub is_battery: bool,
    pub is_power_spot: bool,
    pub is_steely_spirit: bool,
    pub is_switching: S,
}

#[derive(Clone, Copy)]
pub struct Field {
    pub game_type: S,
    pub weather: S, // "" when undefined
    pub terrain: S,
    pub is_magic_room: bool,
    pub is_wonder_room: bool,
    pub is_gravity: bool,
    pub is_aura_break: bool,
    pub is_fairy_aura: bool,
    pub is_dark_aura: bool,
    pub is_beads_of_ruin: bool,
    pub is_sword_of_ruin: bool,
    pub is_tablets_of_ruin: bool,
    pub is_vessel_of_ruin: bool,
    pub attacker_side: Side,
    pub defender_side: Side,
}

impl Field {
    #[inline]
    pub fn has_weather(&self, xs: &[&str]) -> bool {
        !self.weather.is_empty() && xs.contains(&self.weather)
    }
    #[inline]
    pub fn has_terrain(&self, xs: &[&str]) -> bool {
        !self.terrain.is_empty() && xs.contains(&self.terrain)
    }
}

// --- JSON input (the feature code's spec / field objects) ----------------------------------

/// JS truthiness of a JSON value.
fn truthy(v: &serde_json::Value) -> bool {
    use serde_json::Value::*;
    match v {
        Null => false,
        Bool(b) => *b,
        Number(n) => n.as_f64().map(|x| x != 0.0 && !x.is_nan()).unwrap_or(false),
        String(s) => !s.is_empty(),
        Array(_) | Object(_) => true,
    }
}

fn get_str(o: &serde_json::Map<String, serde_json::Value>, k: &str) -> S {
    match o.get(k) {
        Some(serde_json::Value::String(s)) => intern(s),
        _ => "",
    }
}
fn get_num(o: &serde_json::Map<String, serde_json::Value>, k: &str) -> f64 {
    match o.get(k) {
        Some(serde_json::Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        _ => 0.0,
    }
}
fn get_stats(o: &serde_json::Map<String, serde_json::Value>, k: &str) -> [Option<f64>; 6] {
    let mut out = [None; 6];
    if let Some(serde_json::Value::Object(m)) = o.get(k) {
        for (s, v) in m {
            if let (Some(i), Some(x)) = (stat_index(s), v.as_f64()) {
                out[i] = Some(x);
            }
        }
    }
    out
}

#[derive(Deserialize)]
pub struct SpecIn {
    pub species: String,
    #[serde(default)]
    pub opts: serde_json::Map<String, serde_json::Value>,
    #[serde(rename = "hpFrac", default)]
    pub hp_frac: Option<f64>,
}

/// makeMon(spec) in sim/src/features.mjs: boosts outside +-6 clamped, then
/// originalCurHP = max(1, round(maxHP * hpFrac)).
pub fn mon_from_spec(data: &'static Data, spec: &SpecIn) -> Result<Mon, String> {
    let o = &spec.opts;
    let mut boosts = get_stats(o, "boosts");
    // makeMon clamps every boost entry when any is outside [-6, 6] (non-numbers become 0).
    if let Some(serde_json::Value::Object(m)) = o.get("boosts") {
        let bad = m
            .values()
            .any(|v| !matches!(v.as_f64(), Some(b) if (-6.0..=6.0).contains(&b)));
        if bad {
            for (s, v) in m {
                if let Some(i) = stat_index(s) {
                    let b = v
                        .as_f64()
                        .filter(|x| *x != 0.0 && !x.is_nan())
                        .unwrap_or(0.0);
                    boosts[i] = Some(b.clamp(-6.0, 6.0));
                }
            }
        }
    }
    let opts = MonOptions {
        level: get_num(o, "level"),
        gender: get_str(o, "gender"),
        ability: get_str(o, "ability"),
        ability_on: o.get("abilityOn").map(truthy).unwrap_or(false),
        is_dynamaxed: false,
        dynamax_level: None,
        allies_fainted: get_num(o, "alliesFainted"),
        boosted_stat: get_str(o, "boostedStat"),
        tera_type: get_str(o, "teraType"),
        item: get_str(o, "item"),
        nature: get_str(o, "nature"),
        ivs: get_stats(o, "ivs"),
        evs: get_stats(o, "evs"),
        boosts,
        raw_stats: get_stats(o, "rawStats"),
        original_cur_hp: 0.0,
        status: get_str(o, "status"),
    };
    let name = intern(&spec.species);
    let mut mon = Mon::new(data, name, &opts)?;
    let f = spec.hp_frac.unwrap_or(f64::NAN);
    mon.original_cur_hp = crate::mech::js_max(1.0, (mon.max_hp() * f).round());
    Ok(mon)
}

fn side_from(v: Option<&serde_json::Value>) -> Side {
    let mut s = Side::default();
    let Some(serde_json::Value::Object(o)) = v else {
        return s;
    };
    let b = |k: &str| o.get(k).map(truthy).unwrap_or(false);
    s.spikes = match o.get("spikes") {
        Some(serde_json::Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        _ => 0.0,
    };
    s.is_sr = b("isSR");
    s.is_reflect = b("isReflect");
    s.is_light_screen = b("isLightScreen");
    s.is_protected = b("isProtected");
    s.is_foresight = b("isForesight");
    s.is_charge = b("isCharge");
    s.is_tailwind = b("isTailwind");
    s.is_helping_hand = b("isHelpingHand");
    s.is_flower_gift = b("isFlowerGift");
    s.is_power_trick = b("isPowerTrick");
    s.is_friend_guard = b("isFriendGuard");
    s.is_aurora_veil = b("isAuroraVeil");
    s.is_battery = b("isBattery");
    s.is_power_spot = b("isPowerSpot");
    s.is_steely_spirit = b("isSteelySpirit");
    s.is_switching = get_str(o, "isSwitching");
    s
}

pub fn field_from_json(v: &serde_json::Value) -> Field {
    let empty = serde_json::Map::new();
    let o = v.as_object().unwrap_or(&empty);
    let b = |k: &str| o.get(k).map(truthy).unwrap_or(false);
    let gt = get_str(o, "gameType");
    Field {
        game_type: if gt.is_empty() { "Singles" } else { gt },
        weather: get_str(o, "weather"),
        terrain: get_str(o, "terrain"),
        is_magic_room: b("isMagicRoom"),
        is_wonder_room: b("isWonderRoom"),
        is_gravity: b("isGravity"),
        is_aura_break: b("isAuraBreak"),
        is_fairy_aura: b("isFairyAura"),
        is_dark_aura: b("isDarkAura"),
        is_beads_of_ruin: b("isBeadsOfRuin"),
        is_sword_of_ruin: b("isSwordOfRuin"),
        is_tablets_of_ruin: b("isTabletsOfRuin"),
        is_vessel_of_ruin: b("isVesselOfRuin"),
        attacker_side: side_from(o.get("attackerSide")),
        defender_side: side_from(o.get("defenderSide")),
    }
}
