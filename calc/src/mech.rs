//! Port of @smogon/calc 0.12.0 dist/mechanics/gen789.js (calculateSMSSSV) and the parts of
//! mechanics/util.js and items.js it uses, for Gen 9. Line-for-line where it matters for the
//! numbers; `desc` bookkeeping is dropped, except where building it would throw in JS (an
//! unknown nature), which is kept as an error.
//!
//! All arithmetic is in f64, like JS numbers, so every rounding step matches.
#![allow(clippy::if_same_then_else, clippy::collapsible_if, clippy::needless_range_loop, clippy::manual_clamp, clippy::manual_range_contains)]
use crate::data::{flag, to_id, Data, S, UNDEF};
use crate::model::{Field, Mon, Move, Side};

pub type R<T> = Result<T, String>;

#[derive(Clone, Debug, PartialEq)]
pub enum Damage {
    Num(f64),
    /// [x, x] (Parental Bond with fixed damage): range() sums a list shorter than 16.
    Pair(f64),
    List([f64; 16]),
    Matrix(Vec<[f64; 16]>),
}

// --- numeric helpers (mechanics/util.js) ---------------------------------------------------

#[inline]
pub fn js_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else {
        b
    }
}
#[inline]
pub fn js_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else {
        b
    }
}
#[inline]
fn to_int32(x: f64) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    let m = x.trunc().rem_euclid(4294967296.0);
    (if m >= 2147483648.0 {
        m - 4294967296.0
    } else {
        m
    }) as i32
}
#[inline]
pub fn poke_round(n: f64) -> f64 {
    if n % 1.0 > 0.5 {
        n.ceil()
    } else {
        n.floor()
    }
}
#[inline]
pub fn of16(n: f64) -> f64 {
    if n > 65535.0 {
        n % 65536.0
    } else {
        n
    }
}
#[inline]
pub fn of32(n: f64) -> f64 {
    if n > 4294967295.0 {
        n % 4294967296.0
    } else {
        n
    }
}

/// A short list of modifiers (bpMods, atMods, ...), kept in push order like the JS arrays.
struct Mods {
    v: [f64; 24],
    n: usize,
}
impl Mods {
    fn new() -> Mods {
        Mods { v: [0.0; 24], n: 0 }
    }
    #[inline]
    fn push(&mut self, x: f64) {
        if self.n < 24 {
            self.v[self.n] = x;
            self.n += 1;
        }
    }
    fn chain(&self, lower: f64, upper: f64) -> f64 {
        let mut m = 4096.0;
        for &x in &self.v[..self.n] {
            if x != 4096.0 {
                m = (to_int32(m * x + 2048.0) >> 12) as f64;
            }
        }
        js_max(js_min(m, upper), lower)
    }
}

const ATK: usize = 1;
const DEF: usize = 2;
const SPA: usize = 3;
const SPD: usize = 4;
const SPE: usize = 5;

const EV_ITEMS: [&str; 7] = [
    "Macho Brace",
    "Power Anklet",
    "Power Band",
    "Power Belt",
    "Power Bracer",
    "Power Lens",
    "Power Weight",
];

pub fn is_grounded(p: &Mon, f: &Field) -> bool {
    f.is_gravity
        || p.has_item(&["Iron Ball"])
        || (!p.has_type(&["Flying"])
            && !p.has_ability(&["Levitate", "Eelevate"])
            && !p.has_item(&["Air Balloon"]))
}

pub fn get_modified_stat(stat: f64, m: f64) -> f64 {
    const T: [[f64; 2]; 13] = [
        [2.0, 8.0],
        [2.0, 7.0],
        [2.0, 6.0],
        [2.0, 5.0],
        [2.0, 4.0],
        [2.0, 3.0],
        [2.0, 2.0],
        [3.0, 2.0],
        [4.0, 2.0],
        [5.0, 2.0],
        [6.0, 2.0],
        [7.0, 2.0],
        [8.0, 2.0],
    ];
    let i = 6.0 + m;
    if !(i >= 0.0 && i <= 12.0 && i.fract() == 0.0) {
        return f64::NAN;
    }
    let row = T[i as usize];
    let s = of16(stat * row[0]);
    (s / row[1]).floor()
}

fn compute_final_stats(a: &mut Mon, d: &mut Mon, f: &Field, stats: &[usize]) {
    for (p, side) in [(a, &f.attacker_side), (d, &f.defender_side)] {
        for &s in stats {
            if s == SPE {
                p.stats[SPE] = get_final_speed(p, f, side);
            } else {
                p.stats[s] = get_modified_stat(p.raw_stats[s], p.boosts[s]);
            }
        }
    }
}

pub fn get_final_speed(p: &Mon, f: &Field, side: &Side) -> f64 {
    let weather = f.weather;
    let terrain = f.terrain;
    let mut speed = get_modified_stat(p.raw_stats[SPE], p.boosts[SPE]);
    let mut mods = Mods::new();
    if side.is_tailwind {
        mods.push(8192.0);
    }
    let unburden = p.has_ability(&["Unburden"]) && p.ability_on;
    if unburden
        || (p.has_ability(&["Chlorophyll"]) && weather.contains("Sun"))
        || (p.has_ability(&["Sand Rush"]) && weather == "Sand")
        || (p.has_ability(&["Swift Swim"]) && weather.contains("Rain"))
        || (p.has_ability(&["Slush Rush"]) && (weather == "Hail" || weather == "Snow"))
        || (p.has_ability(&["Surge Surfer"]) && terrain == "Electric")
    {
        mods.push(8192.0);
    } else if p.has_ability(&["Quick Feet"]) && !p.status.is_empty() {
        mods.push(6144.0);
    } else if p.has_ability(&["Slow Start"]) && p.ability_on {
        mods.push(2048.0);
    } else if is_qp_active(p, f) && get_qp_boosted_stat(p) == "spe" {
        mods.push(6144.0);
    }
    if !unburden {
        if p.has_item(&["Choice Scarf"]) {
            mods.push(6144.0);
        } else if p.has_item(&["Iron Ball"]) || p.has_item(&EV_ITEMS) {
            mods.push(2048.0);
        } else if p.has_item(&["Quick Powder"]) && p.named(&["Ditto"]) {
            mods.push(8192.0);
        }
    }
    speed = of32(poke_round((speed * mods.chain(410.0, 131172.0)) / 4096.0));
    if p.has_status(&["par"]) && !p.has_ability(&["Quick Feet"]) {
        speed = (of32(speed * 50.0) / 100.0).floor();
    }
    speed = js_min(10000.0, speed);
    js_max(0.0, speed)
}

fn type_eff(data: &Data, mtype: &str, def_type: &str) -> R<f64> {
    let t = data
        .types
        .get(&to_id(mtype))
        .ok_or_else(|| format!("unknown type {mtype}"))?;
    Ok(t.effectiveness.get(def_type).copied().unwrap_or(f64::NAN))
}

fn get_move_effectiveness(
    data: &Data,
    mv: &Move,
    t: &str,
    ghost_revealed: bool,
    gravity: bool,
    ring_target: bool,
) -> R<f64> {
    if ghost_revealed && t == "Ghost" && mv.has_type(&["Normal", "Fighting"]) {
        Ok(1.0)
    } else if gravity && t == "Flying" && mv.has_type(&["Ground"]) {
        Ok(1.0)
    } else if mv.named(&["Freeze-Dry"]) && t == "Water" {
        Ok(2.0)
    } else if mv.named(&["Nihil Light"]) && t == "Fairy" {
        Ok(1.0)
    } else {
        let mut e = type_eff(data, mv.mtype, t)?;
        if e == 0.0 && ring_target {
            e = 1.0;
        }
        if mv.named(&["Flying Press"]) {
            e *= type_eff(data, "flying", t)?;
        }
        Ok(e)
    }
}

fn check_air_lock(p: &Mon, f: &mut Field) {
    if p.has_ability(&["Air Lock", "Cloud Nine"]) {
        f.weather = "";
    }
}
fn check_teraform_zero(p: &Mon, f: &mut Field) {
    if p.has_ability(&["Teraform Zero"]) && p.ability_on {
        f.weather = "";
        f.terrain = "";
    }
}
fn check_forecast(p: &mut Mon, weather: S) {
    if p.has_ability(&["Forecast"]) && p.named(&["Castform"]) {
        p.types = match weather {
            "Sun" | "Harsh Sunshine" => ["Fire", ""],
            "Rain" | "Heavy Rain" => ["Water", ""],
            "Hail" | "Snow" => ["Ice", ""],
            _ => ["Normal", ""],
        };
    }
}
fn check_item(p: &mut Mon, magic_room: bool) {
    if (p.has_ability(&["Klutz"]) && !EV_ITEMS.contains(&p.item)) || magic_room {
        p.disabled_item = p.item;
        p.item = "";
    }
}
fn check_raw_stat_changes(p: &mut Mon, power_trick: bool, wonder_room: bool) {
    if power_trick {
        p.raw_stats.swap(ATK, DEF);
    }
    if wonder_room {
        p.raw_stats.swap(DEF, SPD);
    }
}
fn check_intimidate(source: &Mon, target: &mut Mon) {
    let blocked = target.has_ability(&[
        "Clear Body",
        "White Smoke",
        "Hyper Cutter",
        "Full Metal Body",
    ]) || target.has_ability(&["Inner Focus", "Own Tempo", "Oblivious", "Scrappy"])
        || target.has_item(&["Clear Amulet"]);
    if source.has_ability(&["Intimidate"]) && source.ability_on && !blocked {
        if target.has_ability(&["Contrary", "Defiant", "Guard Dog"]) {
            target.boosts[ATK] = js_min(6.0, target.boosts[ATK] + 1.0);
        } else if target.has_ability(&["Simple"]) {
            target.boosts[ATK] = js_max(-6.0, target.boosts[ATK] - 2.0);
        } else {
            target.boosts[ATK] = js_max(-6.0, target.boosts[ATK] - 1.0);
        }
        if target.has_ability(&["Competitive"]) {
            target.boosts[SPA] = js_min(6.0, target.boosts[SPA] + 2.0);
        }
    }
}
fn check_download(source: &mut Mon, target: &Mon, wonder_room: bool) {
    if source.has_ability(&["Download"]) {
        let (mut def, mut spd) = (target.stats[DEF], target.stats[SPD]);
        if wonder_room {
            std::mem::swap(&mut def, &mut spd);
        }
        if spd <= def {
            source.boosts[SPA] = js_min(6.0, source.boosts[SPA] + 1.0);
        } else {
            source.boosts[ATK] = js_min(6.0, source.boosts[ATK] + 1.0);
        }
    }
}
fn check_intrepid_sword(p: &mut Mon) {
    if p.has_ability(&["Intrepid Sword"]) && p.ability_on {
        p.boosts[ATK] = js_min(6.0, p.boosts[ATK] + 1.0);
    }
}
fn check_dauntless_shield(p: &mut Mon) {
    if p.has_ability(&["Dauntless Shield"]) && p.ability_on {
        p.boosts[DEF] = js_min(6.0, p.boosts[DEF] + 1.0);
    }
}
fn check_wind_rider(p: &mut Mon, side: &Side) {
    if p.has_ability(&["Wind Rider"]) && side.is_tailwind {
        p.boosts[ATK] = js_min(6.0, p.boosts[ATK] + 1.0);
    }
}
fn check_embody(p: &mut Mon) {
    let s = match p.ability {
        "Embody Aspect (Cornerstone)" => DEF,
        "Embody Aspect (Hearthflame)" => ATK,
        "Embody Aspect (Teal)" => SPE,
        "Embody Aspect (Wellspring)" => SPD,
        _ => return,
    };
    p.boosts[s] = js_min(6.0, p.boosts[s] + 1.0);
}
fn check_infiltrator(p: &Mon, side: &mut Side) {
    if p.has_ability(&["Infiltrator"]) {
        side.is_reflect = false;
        side.is_light_screen = false;
        side.is_aurora_veil = false;
    }
}
/// item.substring(0, item.indexOf(' ')) (empty when there is no space).
fn first_word(s: &str) -> &str {
    match s.find(' ') {
        Some(i) => &s[..i],
        None => "",
    }
}
fn check_seed_boost(p: &mut Mon, f: &Field) {
    if p.item.is_empty() {
        return;
    }
    if !f.terrain.is_empty() && p.item.contains("Seed") {
        let seed = first_word(p.item);
        if f.has_terrain(&[seed]) {
            let contrary = p.has_ability(&["Contrary"]);
            let s = if seed == "Grassy" || seed == "Electric" {
                DEF
            } else {
                SPD
            };
            p.boosts[s] = if contrary {
                js_max(-6.0, p.boosts[s] - 1.0)
            } else {
                js_min(6.0, p.boosts[s] + 1.0)
            };
            p.item = "";
        }
    }
}

fn get_qp_boosted_stat(p: &Mon) -> &'static str {
    if !p.boosted_stat.is_empty() && p.boosted_stat != "auto" {
        return p.boosted_stat;
    }
    let mut best = ATK;
    for s in [DEF, SPA, SPD, SPE] {
        if get_modified_stat(p.raw_stats[s], p.boosts[s])
            > get_modified_stat(p.raw_stats[best], p.boosts[best])
        {
            best = s;
        }
    }
    crate::data::STATS[best]
}

fn is_qp_active(p: &Mon, f: &Field) -> bool {
    if p.boosted_stat.is_empty() {
        return false;
    }
    (p.has_ability(&["Protosynthesis"])
        && (f.weather.contains("Sun") || p.has_item(&["Booster Energy"])))
        || (p.has_ability(&["Quark Drive"])
            && (f.terrain == "Electric" || p.has_item(&["Booster Energy"])))
        || p.boosted_stat != "auto"
}

fn get_final_damage(
    base: f64,
    i: f64,
    eff: f64,
    burned: bool,
    stab: f64,
    final_mod: f64,
    protect: bool,
) -> f64 {
    let mut d = (of32(base * (85.0 + i)) / 100.0).floor();
    if stab != 4096.0 {
        d = of32(d * stab) / 4096.0;
    }
    d = of32(poke_round(d) * eff).floor();
    if burned {
        d = (d / 2.0).floor();
    }
    if protect {
        d = poke_round(of32(d * 1024.0) / 4096.0);
    }
    of16(poke_round(js_max(1.0, of32(d * final_mod) / 4096.0)))
}

fn get_shell_side_arm_category(s: &Mon, t: &Mon, wonder_room: bool) -> &'static str {
    let (mut phys, mut spec) = (s.stats[ATK] / t.stats[DEF], s.stats[SPA] / t.stats[SPD]);
    if wonder_room {
        phys = s.stats[ATK] / t.stats[SPD];
        spec = s.stats[SPA] / t.stats[DEF];
    }
    if phys > spec {
        "Physical"
    } else {
        "Special"
    }
}

fn get_weight(p: &Mon) -> f64 {
    let mut w = p.weightkg * 10.0;
    let f = if p.has_ability(&["Heavy Metal"]) {
        2.0
    } else if p.has_ability(&["Light Metal"]) {
        0.5
    } else {
        1.0
    };
    if f != 1.0 {
        w = js_max((w * f).trunc(), 1.0);
    }
    if p.has_item(&["Float Stone"]) {
        w = js_max((w * 0.5).trunc(), 1.0);
    }
    w / 10.0
}

fn get_stab_mod(p: &Mon, mv: &Move) -> f64 {
    let mut stab = 4096.0;
    if p.has_original_type(&[mv.mtype]) {
        stab += 2048.0;
    } else if p.has_ability(&["Protean", "Libero"]) && p.tera_type.is_empty() {
        stab += 2048.0;
    }
    let tera = p.tera_type;
    if tera == mv.mtype && tera != "Stellar" {
        stab += 2048.0;
    }
    if p.has_ability(&["Adaptability"]) && p.has_type(&[mv.mtype]) {
        stab += if !tera.is_empty() && p.has_original_type(&[tera]) {
            1024.0
        } else {
            2048.0
        };
    }
    stab
}

fn get_stellar_stab_mod(p: &Mon, mv: &Move, mut stab: f64, turns: f64) -> f64 {
    let boosted = p.tera_type == "Stellar"
        && ((mv.is_stellar_first_use && turns == 0.0) || p.named(&["Terapagos-Stellar"]));
    if boosted {
        if p.has_original_type(&[mv.mtype]) {
            stab += 2048.0;
        } else {
            stab = 4915.0;
        }
    }
    stab
}

fn count_boosts(b: &[f64; 6]) -> f64 {
    let mut sum = 0.0;
    for s in [ATK, DEF, SPA, SPD, SPE] {
        if b[s] != 0.0 && b[s] > 0.0 {
            sum += b[s];
        }
    }
    sum
}

fn handle_fixed_damage_moves(a: &Mon, mv: &Move) -> f64 {
    if mv.named(&["Seismic Toss", "Night Shade"]) {
        a.level
    } else if mv.named(&["Dragon Rage"]) {
        40.0
    } else if mv.named(&["Sonic Boom"]) {
        20.0
    } else {
        0.0
    }
}

// --- items.js ------------------------------------------------------------------------------

fn get_item_boost_type(item: &str) -> S {
    match item {
        "Draco Plate" | "Dragon Fang" => "Dragon",
        "Dread Plate" | "Black Glasses" => "Dark",
        "Earth Plate" | "Soft Sand" => "Ground",
        "Fist Plate" | "Black Belt" => "Fighting",
        "Flame Plate" | "Charcoal" => "Fire",
        "Icicle Plate" | "Never-Melt Ice" => "Ice",
        "Insect Plate" | "Silver Powder" => "Bug",
        "Iron Plate" | "Metal Coat" => "Steel",
        "Meadow Plate" | "Rose Incense" | "Miracle Seed" => "Grass",
        "Mind Plate" | "Odd Incense" | "Twisted Spoon" => "Psychic",
        "Fairy Feather" | "Pixie Plate" => "Fairy",
        "Sky Plate" | "Sharp Beak" => "Flying",
        "Splash Plate" | "Sea Incense" | "Wave Incense" | "Mystic Water" => "Water",
        "Spooky Plate" | "Spell Tag" => "Ghost",
        "Stone Plate" | "Rock Incense" | "Hard Stone" => "Rock",
        "Toxic Plate" | "Poison Barb" => "Poison",
        "Zap Plate" | "Magnet" => "Electric",
        "Silk Scarf" | "Pink Bow" | "Polkadot Bow" => "Normal",
        _ => UNDEF,
    }
}

fn get_berry_resist_type(berry: &str) -> S {
    match berry {
        "Chilan Berry" => "Normal",
        "Occa Berry" => "Fire",
        "Passho Berry" => "Water",
        "Wacan Berry" => "Electric",
        "Rindo Berry" => "Grass",
        "Yache Berry" => "Ice",
        "Chople Berry" => "Fighting",
        "Kebia Berry" => "Poison",
        "Shuca Berry" => "Ground",
        "Coba Berry" => "Flying",
        "Payapa Berry" => "Psychic",
        "Tanga Berry" => "Bug",
        "Charti Berry" => "Rock",
        "Kasib Berry" => "Ghost",
        "Haban Berry" => "Dragon",
        "Colbur Berry" => "Dark",
        "Babiri Berry" => "Steel",
        "Roseli Berry" => "Fairy",
        _ => UNDEF,
    }
}

fn get_fling_power(data: &Data, item: &str) -> f64 {
    if item.is_empty() {
        return 0.0;
    }
    if let Some(p) = data.fling.get(item) {
        return *p;
    }
    // Names outside the exported table: only the substring rules can apply.
    if item.contains("Plate") {
        90.0
    } else if item.contains("Berry") {
        10.0
    } else {
        0.0
    }
}

fn get_natural_gift(data: &Data, item: &str) -> (S, f64) {
    match data.items.get(&to_id(item)).and_then(|i| i.natural_gift) {
        Some((t, p)) => (t, p),
        None => ("Normal", 1.0),
    }
}

fn get_techno_blast(item: &str) -> S {
    match item {
        "Burn Drive" => "Fire",
        "Chill Drive" => "Ice",
        "Douse Drive" => "Water",
        "Shock Drive" => "Electric",
        _ => UNDEF,
    }
}

fn get_multi_attack(item: &str) -> S {
    if item.contains("Memory") {
        crate::data::intern(first_word(item))
    } else {
        UNDEF
    }
}

// --- calculateSMSSSV -----------------------------------------------------------------------

const DEFENDER_ABILITY_IGNORED: [&str; 79] = [
    "Armor Tail",
    "Aroma Veil",
    "Aura Break",
    "Battle Armor",
    "Big Pecks",
    "Bulletproof",
    "Clear Body",
    "Contrary",
    "Damp",
    "Dazzling",
    "Disguise",
    "Dry Skin",
    "Earth Eater",
    "Eelevate",
    "Filter",
    "Flash Fire",
    "Flower Gift",
    "Flower Veil",
    "Fluffy",
    "Friend Guard",
    "Fur Coat",
    "Good as Gold",
    "Grass Pelt",
    "Guard Dog",
    "Heatproof",
    "Heavy Metal",
    "Hyper Cutter",
    "Ice Face",
    "Ice Scales",
    "Illuminate",
    "Immunity",
    "Inner Focus",
    "Insomnia",
    "Keen Eye",
    "Leaf Guard",
    "Levitate",
    "Light Metal",
    "Lightning Rod",
    "Limber",
    "Magic Bounce",
    "Magma Armor",
    "Marvel Scale",
    "Mind's Eye",
    "Mirror Armor",
    "Motor Drive",
    "Multiscale",
    "Oblivious",
    "Overcoat",
    "Own Tempo",
    "Pastel Veil",
    "Punk Rock",
    "Purifying Salt",
    "Queenly Majesty",
    "Sand Veil",
    "Sap Sipper",
    "Shell Armor",
    "Shield Dust",
    "Simple",
    "Snow Cloak",
    "Solid Rock",
    "Soundproof",
    "Sticky Hold",
    "Storm Drain",
    "Sturdy",
    "Suction Cups",
    "Sweet Veil",
    "Tangled Feet",
    "Telepathy",
    "Tera Shell",
    "Thermal Exchange",
    "Thick Fat",
    "Unaware",
    "Vital Spirit",
    "Volt Absorb",
    "Water Absorb",
    "Water Bubble",
    "Water Veil",
    "Well-Baked Body",
    "White Smoke",
];
const DEFENDER_ABILITY_IGNORED_2: [&str; 3] = ["Wind Rider", "Wonder Guard", "Wonder Skin"];

const IGNORES_NEUTRALIZING_GAS: [&str; 17] = [
    "As One (Glastrier)",
    "As One (Spectrier)",
    "Battle Bond",
    "Comatose",
    "Disguise",
    "Gulp Missile",
    "Ice Face",
    "Multitype",
    "Neutralizing Gas",
    "Power Construct",
    "RKS System",
    "Schooling",
    "Shields Down",
    "Stance Change",
    "Tera Shift",
    "Zen Mode",
    "Zero to Hero",
];

fn nature_check(p: &Mon) -> R<()> {
    if p.nature_ok {
        Ok(())
    } else {
        Err(format!("unknown nature {}", p.nature))
    }
}

pub fn calculate(data: &Data, a: &mut Mon, d: &mut Mon, mv: &mut Move, f: &mut Field) -> R<Damage> {
    let zero = Damage::Num(0.0);
    check_air_lock(a, f);
    check_air_lock(d, f);
    check_teraform_zero(a, f);
    check_teraform_zero(d, f);
    check_forecast(a, f.weather);
    check_forecast(d, f.weather);
    check_item(a, f.is_magic_room);
    check_item(d, f.is_magic_room);
    check_raw_stat_changes(a, f.attacker_side.is_power_trick, f.is_wonder_room);
    check_raw_stat_changes(d, f.defender_side.is_power_trick, f.is_wonder_room);
    check_seed_boost(a, f);
    check_seed_boost(d, f);
    check_dauntless_shield(a);
    check_dauntless_shield(d);
    check_embody(a);
    check_embody(d);
    compute_final_stats(a, d, f, &[DEF, SPD, SPE]);
    check_intimidate(a, d);
    check_intimidate(d, a);
    check_download(a, d, f.is_wonder_room);
    check_download(d, a, f.is_wonder_room);
    check_intrepid_sword(a);
    check_intrepid_sword(d);
    let (asd, dsd) = (f.attacker_side, f.defender_side);
    check_wind_rider(a, &asd);
    check_wind_rider(d, &dsd);
    if mv.named(&["Meteor Beam", "Electro Shot"]) {
        a.boosts[SPA] += if a.has_ability(&["Simple"]) {
            2.0
        } else if a.has_ability(&["Contrary"]) {
            -1.0
        } else {
            1.0
        };
        a.boosts[SPA] = js_min(6.0, js_max(-6.0, a.boosts[SPA]));
    }
    compute_final_stats(a, d, f, &[ATK, SPA]);
    check_infiltrator(a, &mut f.defender_side);
    check_infiltrator(d, &mut f.attacker_side);

    if mv.named(&["Photon Geyser", "Light That Burns the Sky"])
        || (mv.named(&["Tera Blast"]) && !a.tera_type.is_empty())
        || (mv.named(&["Tera Starstorm"])
            && !a.tera_type.is_empty()
            && a.named(&["Terapagos-Stellar"]))
    {
        mv.category = if a.stats[ATK] > a.stats[SPA] {
            "Physical"
        } else {
            "Special"
        };
    }
    if mv.category == "Status" && !mv.named(&["Nature Power"]) {
        return Ok(zero);
    }
    if mv.flag(flag::PUNCH) && a.has_item(&["Punching Glove"]) {
        mv.flags &= !flag::CONTACT;
    }
    if mv.named(&["Shell Side Arm"])
        && get_shell_side_arm_category(a, d, f.is_wonder_room) == "Physical"
    {
        mv.category = "Physical";
        mv.flags |= flag::CONTACT;
    }
    let breaks_protect = (!d.is_dynamaxed
        && (mv.breaks_protect
            || mv.is_z
            || a.is_dynamaxed
            || (a.has_ability(&["Unseen Fist", "Piercing Drill"]) && mv.flag(flag::CONTACT))))
        || mv.name == "G-Max One Blow"
        || mv.name == "G-Max Rapid Flow";
    if f.defender_side.is_protected && !breaks_protect {
        return Ok(zero);
    }
    if mv.name == "Pain Split" {
        let average = ((a.cur_hp() + d.cur_hp()) / 2.0).floor();
        return Ok(Damage::Num(js_max(0.0, d.cur_hp() - average)));
    }
    let defender_ability_ignored =
        d.has_ability(&DEFENDER_ABILITY_IGNORED) || d.has_ability(&DEFENDER_ABILITY_IGNORED_2);
    let attacker_ignores_ability = a.has_ability(&["Mold Breaker", "Teravolt", "Turboblaze"]);
    let move_ignores_ability = mv.named(&[
        "G-Max Drum Solo",
        "G-Max Fire Ball",
        "G-Max Hydrosnipe",
        "Light That Burns the Sky",
        "Menacing Moonraze Maelstrom",
        "Moongeist Beam",
        "Photon Geyser",
        "Searing Sunraze Smash",
        "Sunsteel Strike",
    ]);
    if defender_ability_ignored
        && (attacker_ignores_ability || move_ignores_ability)
        && !d.has_item(&["Ability Shield"])
    {
        d.ability = "";
    }
    if a.has_ability(&["Neutralizing Gas"]) && !IGNORES_NEUTRALIZING_GAS.contains(&d.ability) {
        if !d.has_item(&["Ability Shield"]) {
            d.ability = "";
        }
    }
    if d.has_ability(&["Neutralizing Gas"]) && !IGNORES_NEUTRALIZING_GAS.contains(&a.ability) {
        if !a.has_item(&["Ability Shield"]) {
            a.ability = "";
        }
    }
    let is_critical = !d.has_ability(&["Battle Armor", "Shell Armor"])
        && (mv.is_crit || (a.has_ability(&["Merciless"]) && d.has_status(&["psn", "tox"])))
        && mv.times_used == 1.0;

    let mut mtype = mv.mtype;
    if mv.original_name == "Weather Ball" {
        let umbrella = a.has_item(&["Utility Umbrella"]);
        let mega_sol = a.has_ability(&["Mega Sol"]);
        mtype = if (f.has_weather(&["Sun", "Harsh Sunshine"]) || mega_sol) && !umbrella {
            "Fire"
        } else if f.has_weather(&["Rain", "Heavy Rain"]) && !umbrella {
            "Water"
        } else if f.has_weather(&["Sand"]) {
            "Rock"
        } else if f.has_weather(&["Hail", "Snow"]) {
            "Ice"
        } else {
            "Normal"
        };
    } else if mv.named(&["Judgment"]) && !a.item.is_empty() && a.item.contains("Plate") {
        mtype = get_item_boost_type(a.item);
    } else if mv.original_name == "Techno Blast" && !a.item.is_empty() && a.item.contains("Drive") {
        mtype = get_techno_blast(a.item);
    } else if mv.original_name == "Multi-Attack" && !a.item.is_empty() && a.item.contains("Memory")
    {
        mtype = get_multi_attack(a.item);
    } else if mv.named(&["Natural Gift"]) && a.item.ends_with("Berry") {
        mtype = get_natural_gift(data, a.item).0;
    } else if mv.named(&["Nature Power"])
        || (mv.original_name == "Terrain Pulse" && is_grounded(a, f))
    {
        mtype = if f.has_terrain(&["Electric"]) {
            "Electric"
        } else if f.has_terrain(&["Grassy"]) {
            "Grass"
        } else if f.has_terrain(&["Misty"]) {
            "Fairy"
        } else if f.has_terrain(&["Psychic"]) {
            "Psychic"
        } else {
            "Normal"
        };
    } else if mv.original_name == "Revelation Dance" {
        mtype = if !a.tera_type.is_empty() {
            a.tera_type
        } else if a.types[0] == "???" && !a.types[1].is_empty() {
            a.types[1]
        } else if a.types[0].is_empty() {
            UNDEF
        } else {
            a.types[0]
        };
    } else if mv.named(&["Aura Wheel"]) && a.named(&["Morpeko-Hangry"]) {
        mtype = "Dark";
    } else if mv.named(&["Raging Bull"]) {
        if a.named(&["Tauros"]) {
            mtype = "Normal";
        } else if a.named(&["Tauros-Paldea-Aqua"]) {
            mtype = "Water";
        } else if a.named(&["Tauros-Paldea-Blaze"]) {
            mtype = "Fire";
        } else if a.named(&["Tauros-Paldea-Combat"]) {
            mtype = "Fighting";
        }
        f.defender_side.is_reflect = false;
        f.defender_side.is_light_screen = false;
        f.defender_side.is_aurora_veil = false;
    } else if mv.named(&["Ivy Cudgel"]) {
        if a.named(&["Ogerpon"]) || a.name.contains("Ogerpon-Teal") {
            mtype = "Grass";
        } else if a.name.contains("Ogerpon-Cornerstone") {
            mtype = "Rock";
        } else if a.name.contains("Ogerpon-Hearthflame") {
            mtype = "Fire";
        } else if a.name.contains("Ogerpon-Wellspring") {
            mtype = "Water";
        }
    } else if mv.named(&["Tera Starstorm"]) && a.name == "Terapagos-Stellar" {
        mv.target = "allAdjacentFoes";
        mtype = "Stellar";
    } else if mv.named(&["Brick Break", "Psychic Fangs"]) {
        f.defender_side.is_reflect = false;
        f.defender_side.is_light_screen = false;
        f.defender_side.is_aurora_veil = false;
    }
    if a.has_ability(&["Electromorphosis"]) && a.ability_on {
        f.attacker_side.is_charge = true;
    }
    let mut has_ate = false;
    let no_type_change = mv.named(&[
        "Revelation Dance",
        "Judgment",
        "Nature Power",
        "Techno Blast",
        "Multi-Attack",
        "Natural Gift",
        "Weather Ball",
        "Terrain Pulse",
        "Struggle",
    ]) || (mv.named(&["Tera Blast"]) && !a.tera_type.is_empty());
    if !mv.is_z && !no_type_change {
        let normal = mtype == "Normal";
        if a.has_ability(&["Aerilate"]) && normal {
            mtype = "Flying";
            has_ate = true;
        } else if a.has_ability(&["Galvanize"]) && normal {
            mtype = "Electric";
            has_ate = true;
        } else if a.has_ability(&["Liquid Voice"]) && mv.flag(flag::SOUND) {
            mtype = "Water";
        } else if a.has_ability(&["Pixilate"]) && normal {
            mtype = "Fairy";
            has_ate = true;
        } else if a.has_ability(&["Refrigerate"]) && normal {
            mtype = "Ice";
            has_ate = true;
        } else if a.has_ability(&["Normalize"]) {
            mtype = "Normal";
            has_ate = true;
        } else if a.has_ability(&["Dragonize"]) && normal {
            mtype = "Dragon";
            has_ate = true;
        }
    }
    if mv.named(&["Tera Blast"]) && !a.tera_type.is_empty() {
        mtype = a.tera_type;
    }
    mv.mtype = mtype;

    let ghost_revealed = a.has_ability(&["Scrappy"])
        || a.has_ability(&["Mind's Eye"])
        || f.defender_side.is_foresight;
    let ring_target = d.has_item(&["Ring Target"]) && !d.has_ability(&["Klutz"]);
    let t1 = get_move_effectiveness(
        data,
        mv,
        d.types[0],
        ghost_revealed,
        f.is_gravity,
        ring_target,
    )?;
    let t2 = if !d.types[1].is_empty() {
        get_move_effectiveness(
            data,
            mv,
            d.types[1],
            ghost_revealed,
            f.is_gravity,
            ring_target,
        )?
    } else {
        1.0
    };
    let mut type_eff_v = t1 * t2;
    if !d.tera_type.is_empty() && d.tera_type != "Stellar" {
        type_eff_v = get_move_effectiveness(
            data,
            mv,
            d.tera_type,
            ghost_revealed,
            f.is_gravity,
            ring_target,
        )?;
    }
    if type_eff_v == 0.0
        && mv.has_type(&["Ground"])
        && d.has_item(&["Iron Ball"])
        && !d.has_ability(&["Klutz"])
    {
        type_eff_v = 1.0;
    }
    if type_eff_v == 0.0 && mv.named(&["Thousand Arrows"]) {
        type_eff_v = 1.0;
    }
    if type_eff_v == 0.0 {
        return Ok(zero);
    }
    if (mv.named(&["Sky Drop"]) && (d.has_type(&["Flying"]) || d.weightkg >= 200.0 || f.is_gravity))
        || (mv.named(&["Synchronoise"])
            && !d.has_type(&[a.types[0]])
            && (a.types[1].is_empty() || !d.has_type(&[a.types[1]])))
        || (mv.named(&["Dream Eater"]) && !(d.has_status(&["slp"]) || d.has_ability(&["Comatose"])))
        || (mv.named(&["Steel Roller"]) && f.terrain.is_empty())
        || (mv.named(&["Poltergeist"])
            && (d.item.is_empty() || (is_qp_active(d, f) && d.has_item(&["Booster Energy"]))))
    {
        return Ok(zero);
    }
    if (f.has_weather(&["Harsh Sunshine"]) && mv.has_type(&["Water"]))
        || (f.has_weather(&["Heavy Rain"]) && mv.has_type(&["Fire"]))
    {
        return Ok(zero);
    }
    if f.has_weather(&["Strong Winds"])
        && d.has_type(&["Flying"])
        && type_eff(data, mv.mtype, "Flying")? > 1.0
    {
        type_eff_v /= 2.0;
    }
    if mv.mtype == "Stellar" {
        type_eff_v = if d.tera_type.is_empty() { 1.0 } else { 2.0 };
    }
    let turn2_type_eff = type_eff_v;
    if d.has_ability(&["Tera Shell"])
        && d.cur_hp() == d.max_hp()
        && ((!f.defender_side.is_sr && (f.defender_side.spikes == 0.0 || d.has_type(&["Flying"])))
            || d.has_item(&["Heavy-Duty Boots"]))
    {
        type_eff_v = 0.5;
    }
    if (d.has_ability(&["Wonder Guard"]) && type_eff_v <= 1.0)
        || (mv.has_type(&["Grass"]) && d.has_ability(&["Sap Sipper"]))
        || (mv.has_type(&["Fire"]) && d.has_ability(&["Flash Fire", "Well-Baked Body"]))
        || (mv.has_type(&["Water"]) && d.has_ability(&["Dry Skin", "Storm Drain", "Water Absorb"]))
        || (mv.has_type(&["Electric"])
            && d.has_ability(&["Lightning Rod", "Motor Drive", "Volt Absorb"]))
        || (mv.has_type(&["Ground"])
            && !f.is_gravity
            && !mv.named(&["Thousand Arrows"])
            && !d.has_item(&["Iron Ball"])
            && d.has_ability(&["Levitate", "Eelevate"]))
        || (mv.flag(flag::BULLET) && d.has_ability(&["Bulletproof"]))
        || (mv.flag(flag::SOUND)
            && !mv.named(&["Clangorous Soul"])
            && d.has_ability(&["Soundproof"]))
        || (mv.priority > 0.0 && d.has_ability(&["Queenly Majesty", "Dazzling", "Armor Tail"]))
        || (mv.has_type(&["Ground"]) && d.has_ability(&["Earth Eater"]))
        || (mv.flag(flag::WIND) && d.has_ability(&["Wind Rider"]))
    {
        return Ok(zero);
    }
    if mv.has_type(&["Ground"])
        && !mv.named(&["Thousand Arrows"])
        && !f.is_gravity
        && d.has_item(&["Air Balloon"])
    {
        return Ok(zero);
    }
    if mv.priority > 0.0 && f.has_terrain(&["Psychic"]) && is_grounded(d, f) {
        return Ok(zero);
    }
    let weight_based = mv.named(&["Heat Crash", "Heavy Slam", "Low Kick", "Grass Knot"]);
    if d.is_dynamaxed && weight_based {
        return Ok(zero);
    }
    let fixed = handle_fixed_damage_moves(a, mv);
    if fixed != 0.0 && !fixed.is_nan() {
        if a.has_ability(&["Parental Bond"]) {
            return Ok(Damage::Pair(fixed));
        }
        return Ok(Damage::Num(fixed));
    }
    if mv.named(&["Final Gambit"]) {
        return Ok(Damage::Num(a.cur_hp()));
    }
    if mv.named(&["Guardian of Alola"]) {
        let mut z = ((d.cur_hp() * 3.0) / 4.0).floor();
        if f.defender_side.is_protected && !a.item.is_empty() && a.item.contains(" Z") {
            z = (z / 4.0 - 0.5).ceil();
        }
        return Ok(Damage::Num(z));
    }
    if mv.named(&["Nature's Madness"]) {
        let lost = if f.defender_side.is_protected {
            0.0
        } else {
            (d.cur_hp() / 2.0).floor()
        };
        return Ok(Damage::Num(lost));
    }
    if mv.named(&["Spectral Thief"]) {
        for s in 0..6 {
            if d.boosts[s] > 0.0 {
                a.boosts[s] += if a.has_ability(&["Contrary"]) {
                    -d.boosts[s]
                } else {
                    d.boosts[s]
                };
                if a.boosts[s] > 6.0 {
                    a.boosts[s] = 6.0;
                }
                if a.boosts[s] < -6.0 {
                    a.boosts[s] = -6.0;
                }
                a.stats[s] = get_modified_stat(a.raw_stats[s], a.boosts[s]);
                d.boosts[s] = 0.0;
                d.stats[s] = d.raw_stats[s];
            }
        }
    }
    let base_power = calculate_base_power(data, a, d, mv, f, has_ate, 1.0);
    if base_power == 0.0 {
        return Ok(zero);
    }
    let attack = calculate_attack(a, d, mv, f, is_critical)?;
    let defense = calculate_defense(a, d, mv, f, is_critical)?;
    let base_damage = calculate_base_damage(a, d, base_power, attack, defense, mv, f, is_critical);
    if (a.has_ability(&["Triage"]) && mv.drain)
        || (a.has_ability(&["Gale Wings"]) && mv.has_type(&["Flying"]) && a.cur_hp() == a.max_hp())
    {
        mv.priority = 1.0;
    }
    let pre_stellar = get_stab_mod(a, mv);
    let mut stab = get_stellar_stab_mod(a, mv, pre_stellar, 0.0);
    let apply_burn = a.has_status(&["brn"])
        && mv.category == "Physical"
        && !a.has_ability(&["Guts"])
        && !mv.named(&["Facade"]);
    let final_mods = calculate_final_mods(a, d, mv, f, is_critical, type_eff_v, 0.0);
    let mut protect = false;
    if f.defender_side.is_protected
        && ((a.is_dynamaxed && !(mv.name == "G-Max One Blow" || mv.name == "G-Max Rapid Flow"))
            || (!a.is_dynamaxed
                && (a.has_ability(&["Unseen Fist", "Piercing Drill"])
                    || (mv.is_z && !a.item.is_empty() && a.item.contains(" Z")))))
    {
        protect = true;
    }
    let final_mod = final_mods.chain(41.0, 131072.0);
    let is_spread =
        f.game_type != "Singles" && (mv.target == "allAdjacent" || mv.target == "allAdjacentFoes");
    let mut child_damage: Option<Damage> = None;
    if a.has_ability(&["Parental Bond"]) && mv.hits == 1.0 && !is_spread {
        let mut child = a.clone_js(data);
        child.ability = "Parental Bond (Child)";
        check_multihit_boost(&mut child, d, mv, f, false, false);
        let cd = calculate(data, &mut child, d, mv, f)?;
        match cd {
            Damage::Num(x) if x == 0.0 || x.is_nan() => {}
            other => child_damage = Some(other),
        }
    }
    let mut damage = [0.0; 16];
    for i in 0..16 {
        damage[i] = get_final_damage(
            base_damage,
            i as f64,
            type_eff_v,
            apply_burn,
            stab,
            final_mod,
            protect,
        );
    }
    let mut result = match child_damage {
        None => Damage::List(damage),
        Some(Damage::List(c)) => Damage::Matrix(vec![damage, c]),
        Some(_) => return Err("unsupported: Parental Bond child damage shape".into()),
    };
    if mv.times_used > 1.0 || mv.hits > 1.0 {
        let num_attacks = if mv.times_used > 1.0 {
            mv.times_used
        } else {
            mv.hits
        };
        let mut used = (false, false);
        let mut matrix = vec![damage];
        let mut times = 1.0;
        while times < num_attacks {
            used = check_multihit_boost(a, d, mv, f, used.0, used.1);
            let new_attack = calculate_attack(a, d, mv, f, is_critical)?;
            let new_defense = calculate_defense(a, d, mv, f, is_critical)?;
            has_ate = has_ate
                && a.has_ability(&[
                    "Aerilate",
                    "Galvanize",
                    "Pixilate",
                    "Refrigerate",
                    "Normalize",
                    "Dragonize",
                ]);
            if mv.times_used > 1.0 {
                let pre = get_stab_mod(a, mv);
                type_eff_v = turn2_type_eff;
                stab = get_stellar_stab_mod(a, mv, pre, times);
            }
            let new_bp = calculate_base_power(data, a, d, mv, f, has_ate, times + 1.0);
            let new_base =
                calculate_base_damage(a, d, new_bp, new_attack, new_defense, mv, f, is_critical);
            let new_final = calculate_final_mods(a, d, mv, f, is_critical, type_eff_v, times)
                .chain(41.0, 131072.0);
            let mut row = [0.0; 16];
            for i in 0..16 {
                row[i] = get_final_damage(
                    new_base, i as f64, type_eff_v, apply_burn, stab, new_final, protect,
                );
            }
            matrix.push(row);
            times += 1.0;
        }
        result = Damage::Matrix(matrix);
    }
    Ok(result)
}

fn calculate_base_power(
    data: &Data,
    a: &Mon,
    d: &Mon,
    mv: &mut Move,
    f: &Field,
    has_ate: bool,
    hit: f64,
) -> f64 {
    let turn_first = a.stats[SPE] > d.stats[SPE];
    let mut bp: f64 = match mv.name {
        "Payback" => mv.bp * if !turn_first { 2.0 } else { 1.0 },
        "Bolt Beak" | "Fishious Rend" => mv.bp * if turn_first { 2.0 } else { 1.0 },
        "Pursuit" => {
            mv.bp
                * if f.defender_side.is_switching == "out" {
                    2.0
                } else {
                    1.0
                }
        }
        "Electro Ball" => {
            let r = (a.stats[SPE] / d.stats[SPE]).floor();
            let mut b = if r >= 4.0 {
                150.0
            } else if r >= 3.0 {
                120.0
            } else if r >= 2.0 {
                80.0
            } else if r >= 1.0 {
                60.0
            } else {
                40.0
            };
            if d.stats[SPE] == 0.0 {
                b = 40.0;
            }
            b
        }
        "Gyro Ball" => {
            let mut b = js_min(150.0, ((25.0 * d.stats[SPE]) / a.stats[SPE]).floor() + 1.0);
            if a.stats[SPE] == 0.0 {
                b = 1.0;
            }
            b
        }
        "Punishment" => js_min(200.0, 60.0 + 20.0 * count_boosts(&d.boosts)),
        "Low Kick" | "Grass Knot" => {
            let w = get_weight(d);
            if w >= 200.0 {
                120.0
            } else if w >= 100.0 {
                100.0
            } else if w >= 50.0 {
                80.0
            } else if w >= 25.0 {
                60.0
            } else if w >= 10.0 {
                40.0
            } else {
                20.0
            }
        }
        "Hex" | "Infernal Parade" => {
            mv.bp
                * if !d.status.is_empty() || d.has_ability(&["Comatose"]) {
                    2.0
                } else {
                    1.0
                }
        }
        "Barb Barrage" => {
            mv.bp
                * if d.has_status(&["psn", "tox"]) {
                    2.0
                } else {
                    1.0
                }
        }
        "Heavy Slam" | "Heat Crash" => {
            let wr = get_weight(a) / get_weight(d);
            if wr >= 5.0 {
                120.0
            } else if wr >= 4.0 {
                100.0
            } else if wr >= 3.0 {
                80.0
            } else if wr >= 2.0 {
                60.0
            } else {
                40.0
            }
        }
        "Stored Power" | "Power Trip" => 20.0 + 20.0 * count_boosts(&a.boosts),
        "Acrobatics" => {
            let doubled = a.has_item(&["Flying Gem"])
                || (a.item.is_empty() || (is_qp_active(a, f) && a.has_item(&["Booster Energy"])));
            mv.bp * if doubled { 2.0 } else { 1.0 }
        }
        "Assurance" => {
            mv.bp
                * if d.has_ability(&["Parental Bond (Child)"]) {
                    2.0
                } else {
                    1.0
                }
        }
        "Wake-Up Slap" => {
            mv.bp
                * if d.has_status(&["slp"]) || d.has_ability(&["Comatose"]) {
                    2.0
                } else {
                    1.0
                }
        }
        "Smelling Salts" => mv.bp * if d.has_status(&["par"]) { 2.0 } else { 1.0 },
        "Weather Ball" => {
            let strong_winds = f.has_weather(&["Strong Winds"]);
            let mega_sol = a.has_ability(&["Mega Sol"]);
            let mut b = mv.bp
                * if (!f.weather.is_empty() && !strong_winds) || mega_sol {
                    2.0
                } else {
                    1.0
                };
            if f.has_weather(&["Sun", "Harsh Sunshine", "Rain", "Heavy Rain"])
                && a.has_item(&["Utility Umbrella"])
                && !mega_sol
            {
                b = mv.bp;
            }
            b
        }
        "Terrain Pulse" => {
            mv.bp
                * if is_grounded(a, f) && !f.terrain.is_empty() {
                    2.0
                } else {
                    1.0
                }
        }
        "Rising Voltage" => {
            mv.bp
                * if is_grounded(d, f) && f.has_terrain(&["Electric"]) {
                    2.0
                } else {
                    1.0
                }
        }
        "Psyblade" => {
            mv.bp
                * if f.has_terrain(&["Electric"]) {
                    1.5
                } else {
                    1.0
                }
        }
        "Fling" => get_fling_power(data, a.item),
        "Dragon Energy" | "Eruption" | "Water Spout" => {
            js_max(1.0, ((150.0 * a.cur_hp()) / a.max_hp()).floor())
        }
        "Flail" | "Reversal" => {
            let p = ((48.0 * a.cur_hp()) / a.max_hp()).floor();
            if p <= 1.0 {
                200.0
            } else if p <= 4.0 {
                150.0
            } else if p <= 9.0 {
                100.0
            } else if p <= 16.0 {
                80.0
            } else if p <= 32.0 {
                40.0
            } else {
                20.0
            }
        }
        "Natural Gift" => {
            if a.item.ends_with("Berry") {
                get_natural_gift(data, a.item).1
            } else {
                mv.bp
            }
        }
        "Nature Power" => {
            mv.category = "Special";
            mv.secondaries = true;
            if a.has_ability(&["Prankster"]) && d.types_include("Dark") {
                0.0
            } else {
                match f.terrain {
                    "Electric" => 90.0,
                    "Grassy" => 90.0,
                    "Misty" => 95.0,
                    "Psychic" => {
                        if a.has_ability(&["Prankster"]) && is_grounded(d, f) {
                            0.0
                        } else {
                            90.0
                        }
                    }
                    _ => 80.0,
                }
            }
        }
        "Water Shuriken" => {
            if a.named(&["Greninja-Ash"]) && a.has_ability(&["Battle Bond"]) {
                20.0
            } else {
                15.0
            }
        }
        "Triple Axel" => hit * 20.0,
        "Triple Kick" => hit * 10.0,
        "Crush Grip" | "Wring Out" => {
            let b = 100.0 * ((d.cur_hp() * 4096.0) / d.max_hp()).floor();
            or1((((120.0 * b + 2048.0 - 1.0) / 4096.0).floor() / 100.0).floor())
        }
        "Hard Press" => {
            let b = 100.0 * ((d.cur_hp() * 4096.0) / d.max_hp()).floor();
            or1((((100.0 * b + 2048.0 - 1.0) / 4096.0).floor() / 100.0).floor())
        }
        "Tera Blast" => {
            if a.tera_type == "Stellar" {
                100.0
            } else {
                80.0
            }
        }
        _ => mv.bp,
    };
    if bp == 0.0 {
        return 0.0;
    }
    let mods = calculate_bp_mods(data, a, d, mv, f, bp, has_ate, turn_first, hit);
    bp = of16(js_max(
        1.0,
        poke_round((bp * mods.chain(41.0, 2097152.0)) / 4096.0),
    ));
    if !a.tera_type.is_empty()
        && ((mv.mtype == a.tera_type && a.has_type(&[a.tera_type]))
            || (a.tera_type == "Stellar" && mv.is_stellar_first_use))
        && mv.hits == 1.0
        && !mv.multiaccuracy
        && mv.priority <= 0.0
        && mv.bp > 0.0
        && !mv.named(&["Dragon Energy", "Eruption", "Water Spout"])
        && bp < 60.0
    {
        bp = 60.0;
    }
    bp
}

/// `x || 1`
fn or1(x: f64) -> f64 {
    if x == 0.0 || x.is_nan() {
        1.0
    } else {
        x
    }
}

#[allow(clippy::too_many_arguments)]
fn calculate_bp_mods(
    data: &Data,
    a: &Mon,
    d: &Mon,
    mv: &mut Move,
    f: &Field,
    _bp: f64,
    has_ate: bool,
    turn_first: bool,
    hit: f64,
) -> Mods {
    let mut mods = Mods::new();
    let def_item = if !d.item.is_empty() {
        d.item
    } else {
        d.disabled_item
    };
    let mut resisted_ko = (def_item.is_empty()
        || (is_qp_active(d, f) && def_item == "Booster Energy"))
        || (d.named(&["Dialga-Origin"]) && def_item == "Adamant Crystal")
        || (d.named(&["Palkia-Origin"]) && def_item == "Lustrous Globe")
        || (d.name.contains("Giratina-Origin") && def_item.contains("Griseous"))
        || (d.name.contains("Arceus") && def_item.contains("Plate"))
        || (d.name.contains("Genesect") && def_item.contains("Drive"))
        || (d.named(&["Groudon", "Groudon-Primal"]) && def_item == "Red Orb")
        || (d.named(&["Kyogre", "Kyogre-Primal"]) && def_item == "Blue Orb")
        || (d.name.contains("Silvally") && def_item.contains("Memory"))
        || def_item.contains(" Z")
        || (d.name.contains("Zacian") && def_item == "Rusted Sword")
        || (d.name.contains("Zamazenta") && def_item == "Rusted Shield")
        || (d.name.contains("Ogerpon-Cornerstone") && def_item == "Cornerstone Mask")
        || (d.name.contains("Ogerpon-Hearthflame") && def_item == "Hearthflame Mask")
        || (d.name.contains("Ogerpon-Wellspring") && def_item == "Wellspring Mask")
        || (d.named(&["Venomicon-Epilogue"]) && def_item == "Vile Vial");
    if !resisted_ko && !def_item.is_empty() {
        if let Some(item) = data.items.get(&to_id(def_item)) {
            resisted_ko = item.mega_stone.contains(&d.name);
        }
    }
    if !resisted_ko && hit > 1.0 && !d.has_ability(&["Sticky Hold"]) {
        resisted_ko = true;
    }
    if (mv.named(&["Facade"]) && a.has_status(&["brn", "par", "psn", "tox"]))
        || (mv.named(&["Brine"]) && d.cur_hp() <= d.max_hp() / 2.0)
        || (mv.named(&["Venoshock"]) && d.has_status(&["psn", "tox"]))
        || (mv.named(&["Lash Out"]) && count_boosts(&a.boosts) < 0.0)
    {
        mods.push(8192.0);
    } else if mv.named(&["Expanding Force"]) && is_grounded(a, f) && f.has_terrain(&["Psychic"]) {
        mv.target = "allAdjacentFoes";
        mods.push(6144.0);
    } else if (mv.named(&["Knock Off"]) && !resisted_ko)
        || (mv.named(&["Misty Explosion"]) && is_grounded(a, f) && f.has_terrain(&["Misty"]))
        || (mv.named(&["Grav Apple"]) && f.is_gravity)
    {
        mods.push(6144.0);
    } else if mv.named(&["Solar Beam", "Solar Blade"])
        && f.has_weather(&["Rain", "Heavy Rain", "Sand", "Hail", "Snow"])
    {
        mods.push(2048.0);
    } else if mv.named(&["Collision Course", "Electro Drift"]) {
        let ghost_revealed = a.has_ability(&["Scrappy"])
            || a.has_ability(&["Mind's Eye"])
            || f.defender_side.is_foresight;
        let ring_target = d.has_item(&["Ring Target"]) && !d.has_ability(&["Klutz"]);
        let types: [S; 2] = if !d.tera_type.is_empty() && d.tera_type != "Stellar" {
            [d.tera_type, ""]
        } else {
            d.types
        };
        // Errors here would already have been raised by the main effectiveness check.
        let e1 = get_move_effectiveness(
            data,
            mv,
            types[0],
            ghost_revealed,
            f.is_gravity,
            ring_target,
        )
        .unwrap_or(f64::NAN);
        let e2 = if !types[1].is_empty() {
            get_move_effectiveness(
                data,
                mv,
                types[1],
                ghost_revealed,
                f.is_gravity,
                ring_target,
            )
            .unwrap_or(f64::NAN)
        } else {
            1.0
        };
        if e1 * e2 >= 2.0 {
            mods.push(5461.0);
        }
    }
    if f.attacker_side.is_helping_hand {
        mods.push(6144.0);
    }
    if is_grounded(a, f)
        && ((f.has_terrain(&["Electric"]) && mv.has_type(&["Electric"]))
            || (f.has_terrain(&["Grassy"]) && mv.has_type(&["Grass"]))
            || (f.has_terrain(&["Psychic"]) && mv.has_type(&["Psychic"])))
    {
        mods.push(5325.0);
    }
    if is_grounded(d, f)
        && ((f.has_terrain(&["Misty"]) && mv.has_type(&["Dragon"]))
            || (f.has_terrain(&["Grassy"]) && mv.named(&["Bulldoze", "Earthquake"])))
    {
        mods.push(2048.0);
    }
    if (a.has_ability(&["Technician"]) && _bp <= 60.0)
        || (a.has_ability(&["Flare Boost"]) && a.has_status(&["brn"]) && mv.category == "Special")
        || (a.has_ability(&["Toxic Boost"])
            && a.has_status(&["psn", "tox"])
            && mv.category == "Physical")
        || (a.has_ability(&["Mega Launcher"]) && mv.flag(flag::PULSE))
        || (a.has_ability(&["Strong Jaw"]) && mv.flag(flag::BITE))
        || (a.has_ability(&["Steely Spirit"]) && mv.has_type(&["Steel"]))
        || (a.has_ability(&["Sharpness"]) && mv.flag(flag::SLICING))
    {
        mods.push(6144.0);
    }
    if f.attacker_side.is_charge && mv.has_type(&["Electric"]) {
        mods.push(8192.0);
    }
    let is_aura = |p: &Mon| -> bool {
        // hasAbility(`${move.type} Aura`)
        let ab = p.ability;
        !ab.is_empty()
            && ab.len() == mv.mtype.len() + 5
            && ab.starts_with(mv.mtype)
            && ab.ends_with(" Aura")
    };
    let att_aura = is_aura(a);
    let def_aura = is_aura(d);
    let user_aura_break = a.has_ability(&["Aura Break"]) || d.has_ability(&["Aura Break"]);
    let field_fairy = f.is_fairy_aura && mv.mtype == "Fairy";
    let field_dark = f.is_dark_aura && mv.mtype == "Dark";
    if att_aura || def_aura || field_fairy || field_dark {
        if f.is_aura_break || user_aura_break {
            mods.push(3072.0);
        } else {
            mods.push(5448.0);
        }
    }
    if (a.has_ability(&["Sheer Force"])
        && (mv.secondaries || mv.named(&["Electro Shot", "Order Up"]))
        && !mv.is_max)
        || (a.has_ability(&["Sand Force"])
            && f.has_weather(&["Sand"])
            && mv.has_type(&["Rock", "Ground", "Steel"]))
        || (a.has_ability(&["Analytic"])
            && (!turn_first || f.defender_side.is_switching == "out" || a.ability_on))
        || (a.has_ability(&["Tough Claws"]) && mv.flag(flag::CONTACT))
        || (a.has_ability(&["Punk Rock"]) && mv.flag(flag::SOUND))
    {
        mods.push(5325.0);
    }
    if f.attacker_side.is_battery && mv.category == "Special" {
        mods.push(5325.0);
    }
    if f.attacker_side.is_power_spot {
        mods.push(5325.0);
    }
    if a.has_ability(&["Rivalry"]) && a.gender != "N" && d.gender != "N" {
        mods.push(if a.gender == d.gender { 5120.0 } else { 3072.0 });
    }
    if !mv.is_max && has_ate {
        mods.push(4915.0);
    }
    if (a.has_ability(&["Reckless"]) && (mv.recoil || mv.has_crash_damage))
        || (a.has_ability(&["Iron Fist"]) && mv.flag(flag::PUNCH))
    {
        mods.push(4915.0);
    }
    if d.has_ability(&["Dry Skin"]) && mv.has_type(&["Fire"]) {
        mods.push(5120.0);
    }
    if a.has_ability(&["Supreme Overlord"]) && a.allies_fainted != 0.0 && !a.allies_fainted.is_nan()
    {
        const POW: [f64; 6] = [4096.0, 4506.0, 4915.0, 5325.0, 5734.0, 6144.0];
        let i = js_min(5.0, a.allies_fainted);
        mods.push(if i >= 0.0 && i.fract() == 0.0 {
            POW[i as usize]
        } else {
            f64::NAN
        });
    }
    // hasItem(`${move.type} Gem`)
    let gem = !a.item.is_empty()
        && a.item.len() == mv.mtype.len() + 4
        && a.item.starts_with(mv.mtype)
        && a.item.ends_with(" Gem");
    if gem {
        mods.push(5325.0);
    } else if (((a.has_item(&["Adamant Crystal"]) && a.named(&["Dialga-Origin"]))
        || (a.has_item(&["Adamant Orb"]) && a.named(&["Dialga"])))
        && mv.has_type(&["Steel", "Dragon"]))
        || (((a.has_item(&["Lustrous Orb"]) && a.named(&["Palkia"]))
            || (a.has_item(&["Lustrous Globe"]) && a.named(&["Palkia-Origin"])))
            && mv.has_type(&["Water", "Dragon"]))
        || (((a.has_item(&["Griseous Orb"]) || a.has_item(&["Griseous Core"]))
            && (a.named(&["Giratina-Origin"]) || a.named(&["Giratina"])))
            && mv.has_type(&["Ghost", "Dragon"]))
        || (a.has_item(&["Vile Vial"])
            && a.named(&["Venomicon-Epilogue"])
            && mv.has_type(&["Poison", "Flying"]))
        || (a.has_item(&["Soul Dew"])
            && a.named(&["Latios", "Latias", "Latios-Mega", "Latias-Mega"])
            && mv.has_type(&["Psychic", "Dragon"]))
        || (!a.item.is_empty() && mv.has_type(&[get_item_boost_type(a.item)]))
        || (a.name.contains("Ogerpon-Cornerstone") && a.has_item(&["Cornerstone Mask"]))
        || (a.name.contains("Ogerpon-Hearthflame") && a.has_item(&["Hearthflame Mask"]))
        || (a.name.contains("Ogerpon-Wellspring") && a.has_item(&["Wellspring Mask"]))
    {
        mods.push(4915.0);
    } else if (a.has_item(&["Muscle Band"]) && mv.category == "Physical")
        || (a.has_item(&["Wise Glasses"]) && mv.category == "Special")
    {
        mods.push(4505.0);
    } else if a.has_item(&["Punching Glove"]) && mv.flag(flag::PUNCH) {
        mods.push(4506.0);
    }
    mods
}

fn calculate_attack(a: &Mon, d: &Mon, mv: &Move, f: &Field, is_critical: bool) -> R<f64> {
    let foul_play = mv.named(&["Foul Play"]);
    let source = if foul_play { d } else { a };
    let stat = if mv.named(&["Body Press"]) {
        if f.is_wonder_room {
            SPD
        } else {
            DEF
        }
    } else if mv.category == "Special" {
        SPA
    } else {
        ATK
    };
    nature_check(source)?; // desc.attackEVs
    let boosts = source.boosts[stat];
    let mut attack = if boosts == 0.0 || (is_critical && boosts < 0.0) {
        source.raw_stats[stat]
    } else if d.has_ability(&["Unaware"]) {
        source.raw_stats[stat]
    } else {
        get_modified_stat(source.raw_stats[stat], boosts)
    };
    if a.has_ability(&["Hustle"]) && mv.category == "Physical" {
        attack = poke_round((attack * 3.0) / 2.0);
    }
    let mods = calculate_at_mods(a, d, mv, f);
    Ok(of16(js_max(
        1.0,
        poke_round((attack * mods.chain(410.0, 131072.0)) / 4096.0),
    )))
}

fn calculate_at_mods(a: &Mon, d: &Mon, mv: &Move, f: &Field) -> Mods {
    let mut mods = Mods::new();
    let phys = mv.category == "Physical";
    let spec = mv.category == "Special";
    let sun = f.has_weather(&["Sun", "Harsh Sunshine"]);
    if (a.has_ability(&["Slow Start"]) && a.ability_on && (phys || (spec && mv.is_z)))
        || (a.has_ability(&["Defeatist"]) && a.cur_hp() <= a.max_hp() / 2.0)
    {
        mods.push(2048.0);
    } else if (a.has_ability(&["Solar Power"]) && sun && spec)
        || (a.named(&["Cherrim"]) && a.has_ability(&["Flower Gift"]) && sun && phys)
    {
        mods.push(6144.0);
    } else if a.has_ability(&["Gorilla Tactics"]) && phys && !a.is_dynamaxed {
        mods.push(6144.0);
    } else if (a.has_ability(&["Guts"]) && !a.status.is_empty() && phys)
        || (a.cur_hp() <= a.max_hp() / 3.0
            && ((a.has_ability(&["Overgrow"]) && mv.has_type(&["Grass"]))
                || (a.has_ability(&["Blaze"]) && mv.has_type(&["Fire"]))
                || (a.has_ability(&["Torrent"]) && mv.has_type(&["Water"]))
                || (a.has_ability(&["Swarm"]) && mv.has_type(&["Bug"]))))
        || (spec && a.ability_on && a.has_ability(&["Plus", "Minus"]))
    {
        mods.push(6144.0);
    } else if a.has_ability(&["Flash Fire"]) && a.ability_on && mv.has_type(&["Fire"]) {
        mods.push(6144.0);
    } else if (a.has_ability(&["Steelworker"]) && mv.has_type(&["Steel"]))
        || (a.has_ability(&["Dragon's Maw"]) && mv.has_type(&["Dragon"]))
        || (a.has_ability(&["Rocky Payload"]) && mv.has_type(&["Rock"]))
        || (a.has_ability(&["Fire Mane"]) && mv.has_type(&["Fire"]))
    {
        mods.push(6144.0);
    } else if a.has_ability(&["Transistor"]) && mv.has_type(&["Electric"]) {
        mods.push(5325.0);
    } else if a.has_ability(&["Stakeout"]) && a.ability_on {
        mods.push(8192.0);
    } else if (a.has_ability(&["Water Bubble"]) && mv.has_type(&["Water"]))
        || (a.has_ability(&["Huge Power", "Pure Power"]) && phys)
    {
        mods.push(8192.0);
    }
    if f.attacker_side.is_flower_gift && !a.has_ability(&["Flower Gift"]) && sun && phys {
        mods.push(6144.0);
    }
    if f.attacker_side.is_steely_spirit && mv.has_type(&["Steel"]) {
        mods.push(6144.0);
    }
    if (d.has_ability(&["Thick Fat"]) && mv.has_type(&["Fire", "Ice"]))
        || (d.has_ability(&["Water Bubble"]) && mv.has_type(&["Fire"]))
        || (d.has_ability(&["Purifying Salt"]) && mv.has_type(&["Ghost"]))
    {
        mods.push(2048.0);
    }
    if d.has_ability(&["Heatproof"]) && mv.has_type(&["Fire"]) {
        mods.push(2048.0);
    }
    let tablets = (d.has_ability(&["Tablets of Ruin"]) || f.is_tablets_of_ruin)
        && !a.has_ability(&["Tablets of Ruin"]);
    let vessel = (d.has_ability(&["Vessel of Ruin"]) || f.is_vessel_of_ruin)
        && !a.has_ability(&["Vessel of Ruin"]);
    if (tablets && phys) || (vessel && spec) {
        mods.push(3072.0);
    }
    if is_qp_active(a, f) {
        let s = get_qp_boosted_stat(a);
        if (phys && s == "atk") || (spec && s == "spa") {
            mods.push(5325.0);
        }
    }
    if (a.has_ability(&["Hadron Engine"]) && spec && f.has_terrain(&["Electric"]))
        || (a.has_ability(&["Orichalcum Pulse"])
            && phys
            && sun
            && !a.has_item(&["Utility Umbrella"]))
    {
        mods.push(5461.0);
    }
    if (a.has_item(&["Thick Club"])
        && a.named(&["Cubone", "Marowak", "Marowak-Alola", "Marowak-Alola-Totem"])
        && phys)
        || (a.has_item(&["Deep Sea Tooth"]) && a.named(&["Clamperl"]) && spec)
        || (a.has_item(&["Light Ball"]) && a.name.contains("Pikachu") && !mv.is_z)
    {
        mods.push(8192.0);
    } else if !mv.is_z
        && !mv.is_max
        && ((a.has_item(&["Choice Band"]) && phys) || (a.has_item(&["Choice Specs"]) && spec))
    {
        mods.push(6144.0);
    }
    mods
}

fn calculate_defense(a: &Mon, d: &Mon, mv: &Move, f: &Field, is_critical: bool) -> R<f64> {
    let hits_physical = mv.override_defensive_stat == "def" || mv.category == "Physical";
    let stat = if hits_physical { DEF } else { SPD };
    nature_check(d)?; // desc.defenseEVs
    let boosts = d.boosts[stat];
    let mut defense = if boosts == 0.0 || (is_critical && boosts > 0.0) || mv.ignore_defensive {
        d.raw_stats[stat]
    } else if a.has_ability(&["Unaware"]) || mv.name == "Nihil Light" {
        d.raw_stats[stat]
    } else {
        get_modified_stat(d.raw_stats[stat], boosts)
    };
    if f.has_weather(&["Sand"]) && d.has_type(&["Rock"]) && !hits_physical {
        defense = poke_round((defense * 3.0) / 2.0);
    }
    if f.has_weather(&["Snow"]) && d.has_type(&["Ice"]) && hits_physical {
        defense = poke_round((defense * 3.0) / 2.0);
    }
    let mods = calculate_df_mods(a, d, f, hits_physical);
    Ok(of16(js_max(
        1.0,
        poke_round((defense * mods.chain(410.0, 131072.0)) / 4096.0),
    )))
}

fn calculate_df_mods(a: &Mon, d: &Mon, f: &Field, hits_physical: bool) -> Mods {
    let mut mods = Mods::new();
    let sun = f.has_weather(&["Sun", "Harsh Sunshine"]);
    if d.has_ability(&["Marvel Scale"]) && !d.status.is_empty() && hits_physical {
        mods.push(6144.0);
    } else if d.named(&["Cherrim"]) && d.has_ability(&["Flower Gift"]) && sun && !hits_physical {
        mods.push(6144.0);
    } else if f.defender_side.is_flower_gift && sun && !hits_physical {
        mods.push(6144.0);
    } else if d.has_ability(&["Grass Pelt"]) && f.has_terrain(&["Grassy"]) && hits_physical {
        mods.push(6144.0);
    } else if d.has_ability(&["Fur Coat"]) && hits_physical {
        mods.push(8192.0);
    }
    let sword = (a.has_ability(&["Sword of Ruin"]) || f.is_sword_of_ruin)
        && !d.has_ability(&["Sword of Ruin"]);
    let beads = (a.has_ability(&["Beads of Ruin"]) || f.is_beads_of_ruin)
        && !d.has_ability(&["Beads of Ruin"]);
    if (sword && hits_physical) || (beads && !hits_physical) {
        mods.push(3072.0);
    }
    if is_qp_active(d, f) {
        let s = get_qp_boosted_stat(d);
        if (hits_physical && s == "def") || (!hits_physical && s == "spd") {
            mods.push(5324.0);
        }
    }
    if (d.has_item(&["Eviolite"]) && (d.name == "Dipplin" || d.species.nfe))
        || (!hits_physical && d.has_item(&["Assault Vest"]))
    {
        mods.push(6144.0);
    } else if (d.has_item(&["Metal Powder"]) && d.named(&["Ditto"]) && hits_physical)
        || (d.has_item(&["Deep Sea Scale"]) && d.named(&["Clamperl"]) && !hits_physical)
    {
        mods.push(8192.0);
    }
    mods
}

#[allow(clippy::too_many_arguments)]
fn calculate_base_damage(
    a: &Mon,
    d: &Mon,
    bp: f64,
    attack: f64,
    defense: f64,
    mv: &Move,
    f: &Field,
    is_critical: bool,
) -> f64 {
    let mut base = get_base_damage(a.level, bp, attack, defense);
    let is_spread =
        f.game_type != "Singles" && (mv.target == "allAdjacent" || mv.target == "allAdjacentFoes");
    if is_spread {
        base = poke_round(of32(base * 3072.0) / 4096.0);
    }
    if a.has_ability(&["Parental Bond (Child)"]) {
        base = poke_round(of32(base * 1024.0) / 4096.0);
    }
    let mega_sol = a.has_ability(&["Mega Sol"]);
    if (f.has_weather(&["Sun"]) || mega_sol)
        && mv.named(&["Hydro Steam"])
        && !a.has_item(&["Utility Umbrella"])
    {
        base = poke_round(of32(base * 6144.0) / 4096.0);
    } else if !d.has_item(&["Utility Umbrella"]) {
        if ((f.has_weather(&["Sun", "Harsh Sunshine"]) || mega_sol) && mv.has_type(&["Fire"]))
            || ((f.has_weather(&["Rain", "Heavy Rain"]) && !mega_sol) && mv.has_type(&["Water"]))
        {
            base = poke_round(of32(base * 6144.0) / 4096.0);
        } else if ((f.has_weather(&["Sun"]) || mega_sol) && mv.has_type(&["Water"]))
            || (f.has_weather(&["Rain"]) && mv.has_type(&["Fire"]))
        {
            base = poke_round(of32(base * 2048.0) / 4096.0);
        }
    }
    if is_critical {
        base = of32(base * 1.5).floor();
    }
    base
}

fn get_base_damage(level: f64, bp: f64, attack: f64, defense: f64) -> f64 {
    (of32((of32(of32(((2.0 * level) / 5.0 + 2.0).floor() * bp) * attack) / defense).floor()) / 50.0
        + 2.0)
        .floor()
}

#[allow(clippy::too_many_arguments)]
fn calculate_final_mods(
    a: &Mon,
    d: &Mon,
    mv: &Move,
    f: &Field,
    is_critical: bool,
    type_eff: f64,
    hit_count: f64,
) -> Mods {
    let mut mods = Mods::new();
    let ds = &f.defender_side;
    let screen = if f.game_type != "Singles" {
        2732.0
    } else {
        2048.0
    };
    if ds.is_reflect && mv.category == "Physical" && !is_critical && !ds.is_aurora_veil {
        mods.push(screen);
    } else if ds.is_light_screen && mv.category == "Special" && !is_critical && !ds.is_aurora_veil {
        mods.push(screen);
    }
    if ds.is_aurora_veil && !is_critical {
        mods.push(screen);
    }
    if a.has_ability(&["Neuroforce"]) && type_eff > 1.0 {
        mods.push(5120.0);
    } else if a.has_ability(&["Sniper"]) && is_critical {
        mods.push(6144.0);
    } else if a.has_ability(&["Tinted Lens"]) && type_eff < 1.0 {
        mods.push(8192.0);
    }
    if d.is_dynamaxed && mv.named(&["Dynamax Cannon", "Behemoth Blade", "Behemoth Bash"]) {
        mods.push(8192.0);
    }
    if d.has_ability(&["Multiscale", "Shadow Shield"])
        && d.cur_hp() == d.max_hp()
        && hit_count == 0.0
        && ((!ds.is_sr && (ds.spikes == 0.0 || d.has_type(&["Flying"])))
            || d.has_item(&["Heavy-Duty Boots"]))
        && !a.has_ability(&["Parental Bond (Child)"])
    {
        mods.push(2048.0);
    }
    let halve_contact = d.has_ability(&["Fluffy"]) || d.has_ability(&["Aura Guard"]);
    if halve_contact && mv.flag(flag::CONTACT) && !a.has_ability(&["Long Reach"]) {
        mods.push(2048.0);
    } else if (d.has_ability(&["Punk Rock"]) && mv.flag(flag::SOUND))
        || (d.has_ability(&["Ice Scales"]) && mv.category == "Special")
    {
        mods.push(2048.0);
    }
    if d.has_ability(&["Solid Rock", "Filter", "Prism Armor"]) && type_eff > 1.0 {
        mods.push(3072.0);
    }
    if ds.is_friend_guard {
        mods.push(3072.0);
    }
    if d.has_ability(&["Fluffy"]) && mv.has_type(&["Fire"]) {
        mods.push(8192.0);
    }
    if a.has_item(&["Expert Belt"]) && type_eff > 1.0 && !mv.is_z {
        mods.push(4915.0);
    } else if a.has_item(&["Life Orb"]) {
        mods.push(5324.0);
    } else if a.has_item(&["Metronome"]) && mv.times_used_with_metronome >= 1.0 {
        let t = mv.times_used_with_metronome.floor();
        mods.push(if t <= 4.0 { 4096.0 + t * 819.0 } else { 8192.0 });
    }
    if mv.has_type(&[get_berry_resist_type(d.item)])
        && (type_eff > 1.0 || mv.has_type(&["Normal"]))
        && hit_count == 0.0
        && !a.has_ability(&["Unnerve", "As One (Glastrier)", "As One (Spectrier)"])
    {
        mods.push(if d.has_ability(&["Ripen"]) {
            1024.0
        } else {
            2048.0
        });
    }
    mods
}

/// checkMultihitBoost (mechanics/util.js); returns [attackerUsedItem, defenderUsedItem].
#[allow(unused_assignments)]
fn check_multihit_boost(
    a: &mut Mon,
    d: &mut Mon,
    mv: &Move,
    f: &mut Field,
    mut a_used: bool,
    mut d_used: bool,
) -> (bool, bool) {
    if mv.named(&["Gyro Ball", "Electro Ball"]) && d.has_ability(&["Gooey", "Tangling Hair"]) {
        if a.has_item(&["White Herb"]) && !a_used {
            a_used = true;
        } else {
            a.boosts[SPE] = js_max(a.boosts[SPE] - 1.0, -6.0);
            let side = f.attacker_side;
            a.stats[SPE] = get_final_speed(a, f, &side);
        }
    } else if mv.named(&["Power-Up Punch"]) {
        a.boosts[ATK] = js_min(a.boosts[ATK] + 1.0, 6.0);
        a.stats[ATK] = get_modified_stat(a.raw_stats[ATK], a.boosts[ATK]);
    }
    let atk_simple = if a.has_ability(&["Simple"]) { 2.0 } else { 1.0 };
    let def_simple = if d.has_ability(&["Simple"]) { 2.0 } else { 1.0 };
    if (!d_used && (d.has_item(&["Luminous Moss"]) && mv.has_type(&["Water"])))
        || (d.has_item(&["Maranga Berry"]) && mv.category == "Special")
        || (d.has_item(&["Kee Berry"]) && mv.category == "Physical")
    {
        let def_stat = if d.has_item(&["Kee Berry"]) { DEF } else { SPD };
        if !a.has_ability(&["Unaware"]) {
            if d.has_ability(&["Contrary"]) {
                if d.has_item(&["White Herb"]) && !d_used {
                    d_used = true;
                } else {
                    d.boosts[def_stat] = js_max(-6.0, d.boosts[def_stat] - def_simple);
                }
            } else {
                d.boosts[def_stat] = js_min(6.0, d.boosts[def_stat] + def_simple);
            }
            d.stats[def_stat] = get_modified_stat(d.raw_stats[def_stat], d.boosts[def_stat]);
            d_used = true;
        }
    }
    if d.has_ability(&["Seed Sower"]) {
        f.terrain = "Grassy";
    }
    if d.has_ability(&["Sand Spit"]) {
        f.weather = "Sand";
    }
    if d.has_ability(&["Stamina"]) {
        if !a.has_ability(&["Unaware"]) {
            d.boosts[DEF] = js_min(d.boosts[DEF] + 1.0, 6.0);
            d.stats[DEF] = get_modified_stat(d.raw_stats[DEF], d.boosts[DEF]);
        }
    } else if d.has_ability(&["Water Compaction"]) && mv.has_type(&["Water"]) {
        if !a.has_ability(&["Unaware"]) {
            d.boosts[DEF] = js_min(d.boosts[DEF] + 2.0, 6.0);
            d.stats[DEF] = get_modified_stat(d.raw_stats[DEF], d.boosts[DEF]);
        }
    } else if d.has_ability(&["Weak Armor"]) {
        if !a.has_ability(&["Unaware"]) {
            if d.has_item(&["White Herb"]) && !d_used && d.boosts[DEF] == 0.0 {
                d_used = true;
            } else {
                d.boosts[DEF] = js_max(d.boosts[DEF] - 1.0, -6.0);
                d.stats[DEF] = get_modified_stat(d.raw_stats[DEF], d.boosts[DEF]);
            }
        }
        d.boosts[SPE] = js_min(d.boosts[SPE] + 2.0, 6.0);
        let side = f.defender_side;
        d.stats[SPE] = get_final_speed(d, f, &side);
    }
    if mv.drops_stats != 0.0 && !mv.drops_stats.is_nan() && !a.has_ability(&["Unaware"]) {
        let stat = if mv.category == "Special" { SPA } else { ATK };
        let mut boosts = a.boosts[stat];
        if a.has_ability(&["Contrary"]) {
            boosts = js_min(6.0, boosts + mv.drops_stats);
        } else {
            boosts = js_max(-6.0, boosts - mv.drops_stats * atk_simple);
        }
        if a.has_item(&["White Herb"]) && a.boosts[stat] < 0.0 && !a_used {
            boosts += mv.drops_stats * atk_simple;
            a_used = true;
        }
        a.boosts[stat] = boosts;
        // Upstream reads the defender's boost here; kept for identical numbers.
        a.stats[stat] = get_modified_stat(a.raw_stats[stat], d.boosts[stat]);
    }
    if d.has_ability(&["Mummy", "Wandering Spirit", "Lingering Aroma"]) && mv.flag(flag::CONTACT) {
        let old = a.ability;
        a.ability = d.ability;
        if d.has_ability(&["Wandering Spirit"]) {
            d.ability = old;
        }
    }
    (a_used, d_used)
}

/// Result.range() (desc.js damageRange) of a damage value.
pub fn damage_range(d: &Damage) -> (f64, f64) {
    match d {
        Damage::Num(x) => (*x, *x),
        Damage::Pair(x) => (*x + *x, *x + *x),
        Damage::List(l) => (l[0], l[15]),
        Damage::Matrix(m) => {
            let (mut lo, mut hi) = (0.0, 0.0);
            for r in m {
                lo += r[0];
                hi += r[15];
            }
            (lo, hi)
        }
    }
}
