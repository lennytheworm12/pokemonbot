//! Explicit mid-battle snapshot IR (`BattleSnapshot`), verifier, constructor (`Battle::from_snapshot`),
//! and client-view observation extractor (`Battle::extract_obs`) for search.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::battle::{Battle, BattleOptions, BattleRequestState, PlayerOptions, TeamFormat};
use crate::dex_data::{BoostsTable, Gender, SideID, StatsTable, ID, to_id};
use crate::event_system::{EffectState, SharedEffectState};
use crate::pokemon::{MoveSlot, Pokemon, PokemonSet, TrappedState};
use crate::prng::PRNGSeed;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StatsSnapshot {
    pub hp: i32,
    pub atk: i32,
    pub def: i32,
    pub spa: i32,
    pub spd: i32,
    pub spe: i32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PokemonSnapshot {
    pub species: String,
    #[serde(default = "default_level")]
    pub level: u8,
    #[serde(default)]
    pub item: String,
    #[serde(default)]
    pub ability: String,
    #[serde(default)]
    pub moves: Vec<String>,
    #[serde(default)]
    pub nature: String,
    #[serde(default)]
    pub evs: Option<StatsSnapshot>,
    #[serde(default)]
    pub ivs: Option<StatsSnapshot>,
    #[serde(default)]
    pub tera_type: Option<String>,
    #[serde(default)]
    pub hp: Option<i32>,
    #[serde(default)]
    pub maxhp: Option<i32>,
    #[serde(default)]
    pub hp_frac: Option<f64>,
    #[serde(default)]
    pub stats: Option<StatsSnapshot>,
    #[serde(default)]
    pub fainted: bool,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub boosts: HashMap<String, i8>,
    #[serde(default)]
    pub volatiles: Vec<String>,
    #[serde(default)]
    pub booster_stat: Option<String>,
    #[serde(default)]
    pub locked_move: Option<String>,
    #[serde(default)]
    pub terastallized: Option<String>,
    #[serde(default)]
    pub item_gone: bool,
    #[serde(default)]
    pub pp: Option<Vec<u8>>,
    #[serde(default)]
    pub disabled_moves: Vec<String>,
    #[serde(default)]
    pub trapped: bool,
    #[serde(default)]
    pub fallen: Option<i32>,
}

fn default_level() -> u8 {
    100
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SideSnapshot {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub active_slot: usize,
    #[serde(default)]
    pub side_conditions: Vec<(String, i32)>,
    #[serde(default)]
    pub tera_used: bool,
    #[serde(default)]
    pub force_switch: bool,
    pub pokemon: Vec<PokemonSnapshot>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FieldSnapshot {
    #[serde(default)]
    pub weather: Option<String>,
    #[serde(default)]
    pub weather_duration: Option<i32>,
    #[serde(default)]
    pub terrain: Option<String>,
    #[serde(default)]
    pub terrain_duration: Option<i32>,
    #[serde(default)]
    pub pseudo_weather: Vec<(String, Option<i32>)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BattleSnapshot {
    #[serde(default = "default_format")]
    pub format_id: String,
    #[serde(default = "default_turn")]
    pub turn: i32,
    #[serde(default)]
    pub seed: Option<String>,
    #[serde(default)]
    pub field: FieldSnapshot,
    pub sides: [SideSnapshot; 2],
}

fn default_format() -> String {
    "gen9ou".to_string()
}

fn default_turn() -> i32 {
    1
}

/// Tracks what the searching player legally knew about the opponent's slots at the snapshot root,
/// so simulated leaf observations never leak unrevealed sampled sets.
#[derive(Debug, Clone)]
pub struct OppMonView {
    pub species: String,
    pub level: u8,
    pub hp: f64,
    pub status: Option<String>,
    pub fainted: bool,
    pub active: bool,
    pub types: Vec<String>,
    pub tera: Option<String>,
    pub item: Option<String>,
    pub item_gone: bool,
    pub ability: Option<String>,
    pub moves: Vec<String>,
    pub boosts: BoostsTable,
    pub volatiles: Vec<String>,
    pub revealed: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OppRevealMask {
    pub revealed: Vec<bool>,
    pub revealed_moves: Vec<Vec<String>>,
    pub revealed_item: Vec<bool>,
    pub revealed_ability: Vec<bool>,
    pub revealed_tera: Vec<bool>,
    #[serde(default)]
    pub initial_item: Vec<String>,
    #[serde(default)]
    pub initial_ability: Vec<String>,
    #[serde(default)]
    pub revealed_tera_type: Vec<Option<String>>,
}

impl BattleSnapshot {
    /// Validate invariants before constructing a `Battle`.
    pub fn verify(&self) -> Result<(), String> {
        if self.turn < 0 {
            return Err(format!("turn must be non-negative, got {}", self.turn));
        }
        for (si, side) in self.sides.iter().enumerate() {
            if side.pokemon.is_empty() {
                return Err(format!("side {si} has empty pokemon list"));
            }
            if side.active_slot >= side.pokemon.len() {
                return Err(format!(
                    "side {si} active_slot {} >= pokemon.len() {}",
                    side.active_slot,
                    side.pokemon.len()
                ));
            }
            let active = &side.pokemon[side.active_slot];
            let any_alive = side.pokemon.iter().enumerate().any(|(i, p)| {
                let is_dead = p.fainted || p.hp == Some(0);
                !is_dead && (i != side.active_slot || !side.force_switch)
            });
            if (active.fainted || active.hp == Some(0)) && !side.force_switch && any_alive {
                return Err(format!(
                    "side {si} active slot {} is fainted without force_switch",
                    side.active_slot
                ));
            }
            for (pi, mon) in side.pokemon.iter().enumerate() {
                if mon.species.trim().is_empty() {
                    return Err(format!("side {si} slot {pi} has empty species"));
                }
                if mon.moves.is_empty() {
                    return Err(format!("side {si} slot {pi} ({}) has no moves", mon.species));
                }
                if let (Some(hp), Some(maxhp)) = (mon.hp, mon.maxhp) {
                    if maxhp <= 0 || hp < 0 || hp > maxhp {
                        return Err(format!(
                            "side {si} slot {pi} ({}) invalid hp {hp}/{maxhp}",
                            mon.species
                        ));
                    }
                }
                if let Some(frac) = mon.hp_frac {
                    if !frac.is_finite() || !(0.0..=1.0).contains(&frac) {
                        return Err(format!(
                            "side {si} slot {pi} ({}) invalid hp_frac {frac}",
                            mon.species
                        ));
                    }
                }
                for (stat, &val) in &mon.boosts {
                    if !(-6..=6).contains(&val) {
                        return Err(format!(
                            "side {si} slot {pi} ({}) boost {stat}={val} out of -6..=6",
                            mon.species
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

fn to_stats_table(s: &StatsSnapshot, default_hp: i32) -> StatsTable {
    StatsTable::new(
        if s.hp > 0 { s.hp } else { default_hp },
        s.atk,
        s.def,
        s.spa,
        s.spd,
        s.spe,
    )
}

fn build_pokemon_set(p: &PokemonSnapshot) -> PokemonSet {
    let evs = p
        .evs
        .as_ref()
        .map(|s| to_stats_table(s, s.hp))
        .unwrap_or_default();
    let ivs = p
        .ivs
        .as_ref()
        .map(|s| to_stats_table(s, 31))
        .unwrap_or_else(|| StatsTable::new(31, 31, 31, 31, 31, 31));
    let moves = if p.moves.is_empty() {
        vec!["tackle".to_string()]
    } else {
        p.moves.clone()
    };
    PokemonSet {
        name: p.species.clone(),
        species: p.species.clone(),
        item: if p.item_gone { String::new() } else { p.item.clone() },
        ability: p.ability.clone(),
        moves,
        nature: if p.nature.is_empty() {
            "Serious".to_string()
        } else {
            p.nature.clone()
        },
        gender: Gender::None,
        evs,
        ivs,
        level: p.level.max(1),
        shiny: false,
        happiness: 255,
        pokeball: String::new(),
        hptype: None,
        dynamax_level: 10,
        gigantamax: false,
        tera_type: p.tera_type.clone(),
        gender_raw: String::new(),
    }
}

fn apply_side_condition(battle: &mut Battle, side_idx: usize, cond_name: &str, level: i32) {
    let cid = ID::new(cond_name);
    let mut state = EffectState::new(cid.clone());
    state.side = Some(side_idx);
    state.created_turn = Some(battle.turn);
    state.effect_order = battle.effect_order;
    battle.effect_order += 1;
    if let Some(Some(act_idx)) = battle.sides[side_idx].active.first().copied() {
        state.target = Some((side_idx, act_idx));
    }
    if let Some(cond) = battle.dex.conditions().get_by_id(&cid) {
        state.duration = cond.duration;
    }
    let cid_str = cid.as_str();
    if matches!(cid_str, "spikes" | "toxicspikes") {
        state.layers = Some(level.clamp(1, if cid_str == "spikes" { 3 } else { 2 }));
    } else if state.duration.is_none() && matches!(cid_str, "reflect" | "lightscreen" | "auroraveil" | "tailwind" | "safeguard" | "mist") {
        state.duration = Some(if cid_str == "tailwind" { 4 } else { 5 });
    }
    battle.sides[side_idx]
        .side_conditions
        .insert(cid, SharedEffectState::new(state));
}

fn apply_field_patches(battle: &mut Battle, field: &FieldSnapshot) {
    if let Some(ref w) = field.weather {
        let wid = ID::new(w);
        if !wid.is_empty() {
            battle.field.weather = wid.clone();
            let mut st = EffectState::new(wid.clone());
            st.duration = field.weather_duration.or_else(|| {
                battle
                    .dex
                    .conditions()
                    .get_by_id(&wid)
                    .and_then(|c| c.duration)
                    .or(Some(5))
            });
            battle.field.weather_state = SharedEffectState::new(st);
        }
    }
    if let Some(ref t) = field.terrain {
        let tid = ID::new(t);
        if !tid.is_empty() {
            battle.field.terrain = tid.clone();
            let mut st = EffectState::new(tid.clone());
            st.duration = field.terrain_duration.or_else(|| {
                battle
                    .dex
                    .conditions()
                    .get_by_id(&tid)
                    .and_then(|c| c.duration)
                    .or(Some(5))
            });
            battle.field.terrain_state = SharedEffectState::new(st);
        }
    }
    for (pw, dur) in &field.pseudo_weather {
        let pid = ID::new(pw);
        if pid.is_empty() {
            continue;
        }
        let mut st = EffectState::new(pid.clone());
        st.effect_order = battle.effect_order;
        battle.effect_order += 1;
        st.duration = (*dur).or_else(|| {
            battle
                .dex
                .conditions()
                .get_by_id(&pid)
                .and_then(|c| c.duration)
                .or(Some(5))
        });
        battle.field.pseudo_weather.insert(pid, SharedEffectState::new(st));
    }
}

fn canonical_condition_id(raw: &str) -> String {
    match to_id(raw).as_str() {
        "sun" | "sunnyday" => "sunnyday".to_string(),
        "rain" | "raindance" => "raindance".to_string(),
        "sand" | "sandstorm" => "sandstorm".to_string(),
        "snow" | "snowscape" => "snowscape".to_string(),
        "harshsunshine" | "desolateland" => "desolateland".to_string(),
        "heavyrain" | "primordialsea" => "primordialsea".to_string(),
        "strongwinds" | "deltastream" => "deltastream".to_string(),
        other => other.to_string(),
    }
}

fn canonical_terrain_id(raw: &str) -> String {
    let id = to_id(raw);
    if id.is_empty() || id.ends_with("terrain") {
        id
    } else {
        format!("{id}terrain")
    }
}

fn apply_pokemon_patch(
    battle: &mut Battle,
    side_idx: usize,
    poke_idx: usize,
    snap: &PokemonSnapshot,
    tera_used: bool,
    is_active: bool,
) {
    let disabled_ids: Vec<String> = snap.disabled_moves.iter().map(|m| to_id(m)).collect();
    let dex_types: Option<Vec<String>> = {
        let sid = &battle.sides[side_idx].pokemon[poke_idx].species_id;
        battle
            .dex
            .species()
            .get_by_id(sid)
            .map(|sp| sp.types.clone())
    };
    let mut active_vols: Vec<(ID, EffectState)> = Vec::new();
    let maxhp_est: i32;
    {
        let p = &mut battle.sides[side_idx].pokemon[poke_idx];
        p.is_active = is_active;
        p.is_started = is_active;
        p.newly_switched = false;
        p.previously_switched_in = if is_active { 1 } else { 0 };

        if let Some(ref st) = snap.stats {
            let hp_val = if st.hp > 0 { st.hp } else { p.maxhp.max(1) };
            let stored = StatsTable {
                hp: 0,
                atk: st.atk,
                def: st.def,
                spa: st.spa,
                spd: st.spd,
                spe: st.spe,
            };
            p.base_stored_stats = stored.clone();
            p.stored_stats = stored.clone();
            p.fixed_stats = Some(stored);
            p.maxhp = snap.maxhp.unwrap_or(hp_val);
            p.base_maxhp = p.maxhp;
        } else if let Some(mh) = snap.maxhp {
            p.maxhp = mh;
            p.base_maxhp = mh;
        }
        maxhp_est = p.maxhp.max(1);

        if snap.fainted || snap.hp == Some(0) {
            p.hp = 0;
            p.fainted = true;
            p.is_active = false;
            p.status = ID::empty();
        } else if let Some(hp) = snap.hp {
            p.hp = hp.clamp(1, maxhp_est);
            p.fainted = false;
        } else if let Some(frac) = snap.hp_frac {
            if frac <= 0.0 {
                p.hp = 0;
                p.fainted = true;
                p.is_active = false;
            } else {
                p.hp = ((frac * maxhp_est as f64).round() as i32).clamp(1, maxhp_est);
                p.fainted = false;
            }
        } else {
            p.hp = maxhp_est;
            p.fainted = false;
        }

        if !p.fainted && !snap.status.is_empty() {
            let st_id = ID::new(&snap.status);
            p.status = st_id.clone();
            let mut st_state = EffectState::new(st_id.clone());
            st_state.target = Some((side_idx, poke_idx));
            if st_id.as_str() == "tox" {
                st_state.stage = Some(1);
            } else if st_id.as_str() == "slp" {
                st_state.start_time = Some(3);
                st_state.time = Some(2);
            }
            p.status_state = SharedEffectState::new(st_state);
        }

        if snap.item_gone {
            p.item = ID::empty();
            p.item_knocked_off = true;
            if p.last_item.is_empty() && !snap.item.is_empty() {
                p.last_item = ID::new(&snap.item);
            }
        } else if !snap.item.is_empty() {
            p.item = ID::new(&snap.item);
            p.last_item = p.item.clone();
        }
        if !snap.ability.is_empty() {
            let aid = ID::new(&snap.ability);
            p.ability = aid.clone();
            p.base_ability = aid.clone();
            p.ability_state.borrow_mut().id = aid;
        }

        let mut boosts = BoostsTable::default();
        for (k, &v) in &snap.boosts {
            match k.as_str() {
                "atk" => boosts.atk = v.clamp(-6, 6),
                "def" => boosts.def = v.clamp(-6, 6),
                "spa" => boosts.spa = v.clamp(-6, 6),
                "spd" => boosts.spd = v.clamp(-6, 6),
                "spe" => boosts.spe = v.clamp(-6, 6),
                "accuracy" => boosts.accuracy = v.clamp(-6, 6),
                "evasion" => boosts.evasion = v.clamp(-6, 6),
                _ => {}
            }
        }
        p.boosts = boosts;

        if tera_used {
            p.can_terastallize = None;
        } else if p.can_terastallize.is_none() {
            p.can_terastallize = snap.tera_type.clone().or_else(|| p.tera_type.clone());
        }
        if let Some(ref t) = snap.terastallized {
            if !t.is_empty() {
                p.terastallized = Some(t.clone());
                p.can_terastallize = None;
                p.apparent_type = t.clone();
                if t != "Stellar" {
                    p.types = vec![t.clone()];
                } else if let Some(ref dt) = dex_types {
                    p.types = dt.clone();
                }
            }
        }

        for (i, slot) in p.move_slots.iter_mut().enumerate() {
            slot.used = false;
            if let Some(ref pps) = snap.pp {
                if let Some(&pp) = pps.get(i) {
                    slot.pp = pp.min(slot.maxpp);
                }
            }
            if disabled_ids.iter().any(|d| d == slot.id.as_str()) {
                slot.disabled = true;
            }
        }
        for (i, slot) in p.base_move_slots.iter_mut().enumerate() {
            slot.used = false;
            if let Some(ref pps) = snap.pp {
                if let Some(&pp) = pps.get(i) {
                    slot.pp = pp.min(slot.maxpp);
                }
            }
        }

        if snap.trapped {
            p.trapped = TrappedState::Visible;
        }

        for v in &snap.volatiles {
            let mut vid_str = to_id(v);
            if vid_str.is_empty() {
                continue;
            }
            if vid_str.starts_with("protosynthesis") && vid_str != "protosynthesis" {
                let stat = vid_str["protosynthesis".len()..].to_string();
                vid_str = "protosynthesis".to_string();
                let vid = ID::from(vid_str.as_str());
                let mut st = EffectState::new(vid.clone());
                st.target = Some((side_idx, poke_idx));
                st.best_stat = snap.booster_stat.clone().or(Some(stat));
                st.from_booster = Some(true);
                active_vols.push((vid, st));
                continue;
            }
            if vid_str.starts_with("quarkdrive") && vid_str != "quarkdrive" {
                let stat = vid_str["quarkdrive".len()..].to_string();
                vid_str = "quarkdrive".to_string();
                let vid = ID::from(vid_str.as_str());
                let mut st = EffectState::new(vid.clone());
                st.target = Some((side_idx, poke_idx));
                st.best_stat = snap.booster_stat.clone().or(Some(stat));
                st.from_booster = Some(true);
                active_vols.push((vid, st));
                continue;
            }
            let vid = ID::from(vid_str.as_str());
            let mut st = EffectState::new(vid.clone());
            st.target = Some((side_idx, poke_idx));
            match vid_str.as_str() {
                "substitute" => {
                    st.hp = Some((maxhp_est / 4).max(1));
                }
                "confusion" => {
                    st.time = Some(2);
                }
                "choicelock" | "encore" => {
                    if let Some(ref locked) = snap.locked_move {
                        st.move_id = Some(locked.clone());
                    } else {
                        continue;
                    }
                }
                "protosynthesis" | "quarkdrive" => {
                    st.best_stat = snap.booster_stat.clone();
                    st.from_booster = Some(true);
                }
                _ => {}
            }
            active_vols.push((vid, st));
        }
        if let Some(ref locked) = snap.locked_move {
            let cid = ID::from("choicelock");
            if !active_vols.iter().any(|(id, _)| id == &cid) {
                let mut st = EffectState::new(cid.clone());
                st.target = Some((side_idx, poke_idx));
                st.move_id = Some(locked.clone());
                active_vols.push((cid, st));
            }
        }
        if let Some(fallen) = snap.fallen {
            if fallen > 0 {
                p.ability_state.borrow_mut().fallen = Some(fallen);
                let fid = ID::from(format!("fallen{fallen}").as_str());
                let mut st = EffectState::new(fid.clone());
                st.target = Some((side_idx, poke_idx));
                active_vols.push((fid, st));
            }
        }
        for (vid, st) in active_vols {
            p.volatiles.insert(vid, SharedEffectState::new(st));
        }
    }
}

impl Battle {
    /// Construct a `search_mode = true` `Battle` at any mid-battle state from a verified snapshot.
    /// Does not invoke `Battle::start()` or switch-in entry abilities.
    pub fn from_snapshot(snap: &BattleSnapshot) -> Result<Battle, String> {
        snap.verify()?;
        let seed = match &snap.seed {
            Some(s) => Some(PRNGSeed::from_string(s).map_err(|e| format!("bad seed {s:?}: {e:?}"))?),
            None => None,
        };
        let fid = ID::new(&snap.format_id);
        let mut battle = Battle::new(BattleOptions {
            format_id: fid,
            seed,
            p1: None,
            p2: None,
            ..Default::default()
        });
        battle.search_mode = true;
        // Mark started BEFORE calling set_player so set_player doesn't auto-call Battle::start().
        battle.started = true;

        for (si, side_snap) in snap.sides.iter().enumerate() {
            let sid = if si == 0 { SideID::P1 } else { SideID::P2 };
            let name = if side_snap.name.is_empty() {
                sid.to_str().to_string()
            } else {
                side_snap.name.clone()
            };
            let mut seen_species: std::collections::HashSet<String> =
                std::collections::HashSet::with_capacity(side_snap.pokemon.len());
            let sets: Vec<PokemonSet> = side_snap
                .pokemon
                .iter()
                .enumerate()
                .map(|(pi, p_snap)| {
                    let mut set = build_pokemon_set(p_snap);
                    let sid_lc = to_id(&set.species);
                    if !seen_species.insert(sid_lc) {
                        set.name = format!("{}#{}", set.species, pi + 1);
                    }
                    set
                })
                .collect();
            battle.set_player(
                sid,
                PlayerOptions {
                    name,
                    team: TeamFormat::Sets(sets),
                    avatar: None,
                    rating: None,
                    seed: None,
                },
            );
        }

        battle.sides[0].foe_index = Some(1);
        battle.sides[1].foe_index = Some(0);
        battle.turn = snap.turn;

        let mut norm_field = snap.field.clone();
        norm_field.weather = norm_field
            .weather
            .as_deref()
            .map(canonical_condition_id)
            .filter(|s| !s.is_empty());
        norm_field.terrain = norm_field
            .terrain
            .as_deref()
            .map(canonical_terrain_id)
            .filter(|s| !s.is_empty());
        apply_field_patches(&mut battle, &norm_field);

        for (si, side_snap) in snap.sides.iter().enumerate() {
            let active_idx = side_snap.active_slot;
            let n = battle.sides[si].pokemon.len();
            // Place active_slot at Showdown position 0 (preserving array index order for opp client view).
            for idx in 0..n {
                battle.sides[si].pokemon[idx].position = if idx == active_idx {
                    0
                } else if idx == 0 {
                    active_idx
                } else {
                    idx
                };
            }
            let active_fainted = side_snap.pokemon[active_idx].fainted
                || side_snap.pokemon[active_idx].hp == Some(0);
            battle.sides[si].active = vec![if active_fainted && !side_snap.force_switch {
                None
            } else {
                Some(active_idx)
            }];

            for (pi, p_snap) in side_snap.pokemon.iter().enumerate() {
                let is_act = pi == active_idx && (!active_fainted || side_snap.force_switch);
                apply_pokemon_patch(&mut battle, si, pi, p_snap, side_snap.tera_used, is_act);
            }

            if side_snap.force_switch {
                if let Some(act_p) = battle.sides[si].pokemon.get_mut(active_idx) {
                    act_p.switch_flag = Some("true".to_string());
                }
            }

            let alive = battle.sides[si]
                .pokemon
                .iter()
                .filter(|p| !p.fainted && p.hp > 0)
                .count();
            battle.sides[si].pokemon_left = alive;
            battle.sides[si].total_fainted = n.saturating_sub(alive);

            for (cond, level) in &side_snap.side_conditions {
                apply_side_condition(&mut battle, si, cond, *level);
            }
        }

        let any_force_switch = snap.sides.iter().any(|s| s.force_switch);
        battle.mid_turn = any_force_switch;
        let req_state = if any_force_switch {
            BattleRequestState::Switch
        } else {
            BattleRequestState::Move
        };
        battle.make_request(Some(req_state));
        Ok(battle)
    }

    /// Build the player's online observation matching `sim/src/observation.mjs` schema.
    pub fn extract_obs(&self, side: SideID, mask: Option<&OppRevealMask>) -> Value {
        let si = side.index();
        let opp_si = self.sides[si].foe_index.unwrap_or(1 - si);
        let me = &self.sides[si];
        let opp = &self.sides[opp_si];

        let req = me
            .active_request_json
            .clone()
            .unwrap_or_else(|| json!({"wait": true}));
        let req_team = req
            .get("side")
            .and_then(|s| s.get("pokemon"))
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        // Map `me` in request.side.pokemon order (sorted by p.position, slot 0 active).
        let mut by_pos: Vec<usize> = (0..me.pokemon.len()).collect();
        by_pos.sort_by_key(|&i| me.pokemon[i].position);
        let mut my_team = Vec::with_capacity(by_pos.len());
        for (req_i, &p_idx) in by_pos.iter().enumerate() {
            let p = &me.pokemon[p_idx];
            let rp = req_team.get(req_i);
            let hp_frac = if p.fainted || p.maxhp <= 0 {
                0.0
            } else {
                p.hp as f64 / p.maxhp as f64
            };
            let species = rp
                .and_then(|v| v.get("details"))
                .and_then(|v| v.as_str())
                .and_then(|d| d.split(',').next())
                .map(|s| s.to_string())
                .unwrap_or_else(|| {
                    self.dex
                        .species()
                        .get_by_id(&p.species_id)
                        .map(|s| s.name.clone())
                        .unwrap_or_else(|| p.species_id.as_str().to_string())
                });
            let active_flag = rp
                .and_then(|v| v.get("active"))
                .and_then(|v| v.as_bool())
                .unwrap_or(p.is_active);
            let boosts = if p.is_active {
                boosts_json(&p.boosts)
            } else {
                json!({})
            };
            let volatiles: Vec<String> = if p.is_active {
                volatiles_list(p)
            } else {
                Vec::new()
            };
            let moves: Vec<String> = p.move_slots.iter().map(|m| m.id.as_str().to_string()).collect();
            my_team.push(json!({
                "species": species,
                "hp": hp_frac,
                "hp_abs": p.hp,
                "maxhp": p.maxhp,
                "status": if p.status.is_empty() { Value::Null } else { json!(p.status.as_str()) },
                "fainted": p.fainted,
                "active": active_flag,
                "stats": {
                    "atk": p.base_stored_stats.atk,
                    "def": p.base_stored_stats.def,
                    "spa": p.base_stored_stats.spa,
                    "spd": p.base_stored_stats.spd,
                    "spe": p.base_stored_stats.spe,
                },
                "item": if p.item.is_empty() { Value::Null } else { json!(p.item.as_str()) },
                "ability": p.ability.as_str(),
                "moves": moves,
                "tera_type": p.tera_type.as_deref().unwrap_or(""),
                "tera": p.terastallized.as_deref().map(|t| json!(t)).unwrap_or(Value::Null),
                "types": p.types,
                "boosts": boosts,
                "volatiles": volatiles,
            }));
        }

        // Map `opp` in side.pokemon array order (matching client team preview order), masked to
        // legally observable knowledge.
        let mut opp_team = Vec::with_capacity(opp.pokemon.len());
        for (i, p) in opp.pokemon.iter().enumerate() {
            opp_team.push(self.view_opp_pokemon(p, i, mask));
        }

        let pw: Vec<&str> = self
            .field
            .pseudo_weather
            .keys()
            .map(|id| id.as_str())
            .collect();

        json!({
            "turn": self.turn,
            "side": side.to_str(),
            "request": req,
            "field": {
                "weather": if self.field.weather.is_empty() { Value::Null } else { json!(self.field.weather.as_str()) },
                "terrain": if self.field.terrain.is_empty() { Value::Null } else { json!(self.field.terrain.as_str()) },
                "pseudo_weather": pw,
            },
            "me": {
                "conditions": side_conditions_json(me),
                "team": my_team,
            },
            "opp": {
                "conditions": side_conditions_json(opp),
                "total": opp.pokemon.len(),
                "team": opp_team,
            },
        })
    }

    pub fn view_opp_mon(&self, p: &Pokemon, idx: usize, mask: Option<&OppRevealMask>) -> OppMonView {
        let species_name = self
            .dex
            .species()
            .get_by_id(&p.species_id)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| p.species_id.as_str().to_string());
        let dex_types: Vec<String> = self
            .dex
            .species()
            .get_by_id(&p.species_id)
            .map(|s| s.types.clone())
            .unwrap_or_else(|| p.types.clone());

        let m = mask;
        let initially_revealed = m.and_then(|mk| mk.revealed.get(idx).copied()).unwrap_or(true);
        let used_any_move = p.move_slots.iter().any(|s| s.used) || p.base_move_slots.iter().any(|s| s.used);
        let revealed = initially_revealed
            || p.is_active
            || p.fainted
            || p.hp < p.maxhp
            || !p.status.is_empty()
            || p.terastallized.is_some()
            || used_any_move;

        if !revealed {
            return OppMonView {
                species: species_name,
                level: p.level,
                hp: 0.0,
                status: None,
                fainted: false,
                active: false,
                types: dex_types,
                tera: None,
                item: None,
                item_gone: false,
                ability: None,
                moves: Vec::new(),
                boosts: BoostsTable::default(),
                volatiles: Vec::new(),
                revealed: false,
            };
        }

        let init_rev_item = m.and_then(|mk| mk.revealed_item.get(idx).copied()).unwrap_or(true);
        let init_item = m.and_then(|mk| mk.initial_item.get(idx)).map(|s| s.as_str()).unwrap_or("");
        let item_changed = !init_item.is_empty() && p.item.as_str() != init_item;
        let item_revealed = init_rev_item || p.item_knocked_off || p.used_item_this_turn || p.ate_berry || item_changed;
        let (item_val, item_gone) = if !item_revealed {
            (None, false)
        } else if p.item.is_empty() {
            (None, !p.last_item.is_empty() || p.item_knocked_off)
        } else {
            (Some(p.item.as_str().to_string()), false)
        };

        let init_rev_ability = m.and_then(|mk| mk.revealed_ability.get(idx).copied()).unwrap_or(true);
        let init_ab = m.and_then(|mk| mk.initial_ability.get(idx)).map(|s| s.as_str()).unwrap_or("");
        let ability_revealed = init_rev_ability || (!init_ab.is_empty() && p.ability.as_str() != init_ab);
        let ability_val = if ability_revealed && !p.ability.is_empty() {
            Some(p.ability.as_str().to_string())
        } else {
            None
        };

        let init_rev_tera = m.and_then(|mk| mk.revealed_tera.get(idx).copied()).unwrap_or(false);
        let saved_tera = m.and_then(|mk| mk.revealed_tera_type.get(idx)).and_then(|o| o.as_deref());
        let tera_val = if let Some(ref t) = p.terastallized {
            Some(t.clone())
        } else if init_rev_tera {
            saved_tera.map(|t| t.to_string())
        } else {
            None
        };

        let mut moves: Vec<String> = Vec::new();
        if let Some(mk) = m {
            if let Some(known) = mk.revealed_moves.get(idx) {
                for km in known {
                    let kid = to_id(km);
                    if !kid.is_empty() && !moves.contains(&kid) {
                        moves.push(kid);
                    }
                }
            }
            for slot in p.move_slots.iter().chain(p.base_move_slots.iter()) {
                if slot.used {
                    let mid = slot.id.as_str().to_string();
                    if !moves.contains(&mid) {
                        moves.push(mid);
                    }
                }
            }
        } else {
            for slot in &p.move_slots {
                moves.push(slot.id.as_str().to_string());
            }
        }

        let hp_frac = if p.fainted || p.maxhp <= 0 {
            0.0
        } else {
            p.hp as f64 / p.maxhp as f64
        };

        OppMonView {
            species: species_name,
            level: p.level,
            hp: hp_frac,
            status: if p.status.is_empty() { None } else { Some(p.status.as_str().to_string()) },
            fainted: p.fainted,
            active: p.is_active,
            types: p.types.clone(),
            tera: tera_val,
            item: item_val,
            item_gone,
            ability: ability_val,
            moves,
            boosts: p.boosts.clone(),
            volatiles: volatiles_list(p),
            revealed: true,
        }
    }

    fn view_opp_pokemon(&self, p: &Pokemon, idx: usize, mask: Option<&OppRevealMask>) -> Value {
        let v = self.view_opp_mon(p, idx, mask);
        json!({
            "species": v.species,
            "level": v.level,
            "hp": v.hp,
            "status": v.status,
            "fainted": v.fainted,
            "active": v.active,
            "types": v.types,
            "tera": v.tera,
            "item": v.item,
            "item_gone": v.item_gone,
            "ability": v.ability,
            "moves": v.moves,
            "boosts": boosts_json(&v.boosts),
            "volatiles": v.volatiles,
        })
    }
}

fn boosts_json(b: &BoostsTable) -> Value {
    let mut m = Map::new();
    for (k, v) in [
        ("atk", b.atk),
        ("def", b.def),
        ("spa", b.spa),
        ("spd", b.spd),
        ("spe", b.spe),
        ("accuracy", b.accuracy),
        ("evasion", b.evasion),
    ] {
        if v != 0 {
            m.insert(k.to_string(), json!(v));
        }
    }
    Value::Object(m)
}

pub fn volatiles_list(p: &Pokemon) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(p.volatiles.len());
    for (k, v) in &p.volatiles {
        let s = k.as_str();
        if s == "protosynthesis" || s == "quarkdrive" {
            if let Some(ref bs) = v.borrow().best_stat {
                out.push(format!("{s}{bs}"));
                continue;
            }
        }
        out.push(s.to_string());
    }
    out
}

fn side_conditions_json(side: &crate::side::Side) -> Value {
    let mut m = Map::new();
    for (k, st) in &side.side_conditions {
        let lvl = st.borrow().layers.unwrap_or(1).max(1);
        m.insert(k.as_str().to_string(), json!(lvl));
    }
    Value::Object(m)
}

/// Inspect a MoveSlot for callers that need current PP/disabled status cleanly.
#[allow(dead_code)]
fn _slot_is_usable(s: &MoveSlot) -> bool {
    !s.disabled && s.pp > 0
}
