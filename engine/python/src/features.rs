//! Direct Rust-to-feature calculation using `pokecalc` (port of `@smogon/calc` 0.12.0),
//! producing the exact `features` JSON schema consumed by `StateEncoder` (`src/pokebot/encoding/encoder.py`).

use std::collections::HashMap;

use pokecalc::data::{intern, to_id as calc_to_id, Data, S};
use pokecalc::mech::{calculate, damage_range};
use pokecalc::model::{
    Field as CalcField, Mon as CalcMon, MonOptions, Move as CalcMove, Side as CalcSide,
};
use pokemon_showdown::battle::{Battle as RsBattle, BattleRequestState, OppRevealMask};
use pokemon_showdown::dex_data::{SideID, ID};
use pokemon_showdown::pokemon::Pokemon;
use pokemon_showdown::side::Side as RsSide;
use serde_json::{json, Value};

const MEMO_MAX: usize = 50_000;

fn hp_bucket(frac: f64) -> f64 {
    if frac >= 1.0 {
        return 1.0;
    }
    let mut q = (frac * 20.0).floor() / 20.0;
    if frac > 0.5 && q <= 0.5 {
        q = 0.51;
    } else if frac > (1.0 / 3.0) && q <= (1.0 / 3.0) {
        q = 0.34;
    }
    q.max(0.01)
}

fn calc_weather(w: &str) -> S {
    match w {
        "sunnyday" | "sun" => "Sun",
        "raindance" | "rain" => "Rain",
        "sandstorm" | "sand" => "Sand",
        "snowscape" | "snow" => "Snow",
        "hail" => "Hail",
        "desolateland" | "harshsunshine" => "Harsh Sunshine",
        "primordialsea" | "heavyrain" => "Heavy Rain",
        "deltastream" | "strongwinds" => "Strong Winds",
        _ => "",
    }
}

fn calc_terrain(t: &str) -> S {
    match t {
        "electricterrain" | "electric" => "Electric",
        "grassyterrain" | "grassy" => "Grassy",
        "mistyterrain" | "misty" => "Misty",
        "psychicterrain" | "psychic" => "Psychic",
        _ => "",
    }
}

fn calc_side(side: &RsSide, on_field: bool) -> CalcSide {
    let has = |id: &str| side.side_conditions.contains_key(&ID::new(id));
    let layers = |id: &str| {
        side.side_conditions
            .get(&ID::new(id))
            .map(|st| st.borrow().layers.unwrap_or(1) as f64)
            .unwrap_or(0.0)
    };
    CalcSide {
        is_reflect: has("reflect"),
        is_light_screen: has("lightscreen"),
        is_aurora_veil: has("auroraveil"),
        is_sr: !on_field && has("stealthrock"),
        spikes: if on_field { 0.0 } else { layers("spikes") },
        ..CalcSide::default()
    }
}

fn calc_field(battle: &RsBattle, att_side: &RsSide, def_side: &RsSide, on_field: bool) -> CalcField {
    CalcField {
        game_type: "Singles",
        weather: calc_weather(battle.field.weather.as_str()),
        terrain: calc_terrain(battle.field.terrain.as_str()),
        is_magic_room: false,
        is_wonder_room: false,
        is_gravity: battle.field.pseudo_weather.contains_key(&ID::new("gravity")),
        is_aura_break: false,
        is_fairy_aura: false,
        is_dark_aura: false,
        is_beads_of_ruin: false,
        is_sword_of_ruin: false,
        is_tablets_of_ruin: false,
        is_vessel_of_ruin: false,
        attacker_side: calc_side(att_side, false),
        defender_side: calc_side(def_side, on_field),
    }
}

fn boosts_array(p: &Pokemon, use_boosts: bool) -> [Option<f64>; 6] {
    if !use_boosts {
        return [None; 6];
    }
    [
        None,
        Some(p.boosts.atk as f64),
        Some(p.boosts.def as f64),
        Some(p.boosts.spa as f64),
        Some(p.boosts.spd as f64),
        Some(p.boosts.spe as f64),
    ]
}

fn boosted_stat_of(p: &Pokemon) -> S {
    for id in ["protosynthesis", "quarkdrive"] {
        if let Some(st) = p.volatiles.get(&ID::from(id)) {
            if let Some(ref bs) = st.borrow().best_stat {
                return intern(bs);
            }
        }
    }
    ""
}

fn allies_fainted_of(p: &Pokemon) -> f64 {
    if let Some(f) = p.ability_state.borrow().fallen {
        return f as f64;
    }
    for k in p.volatiles.keys() {
        let s = k.as_str();
        if let Some(rest) = s.strip_prefix("fallen") {
            if let Ok(n) = rest.parse::<f64>() {
                return n;
            }
        }
    }
    0.0
}

#[derive(Debug, Clone)]
pub struct MoveCalcFeat {
    pub id: String,
    pub dmg: [f64; 2],
    pub tera_dmg: Option<[f64; 2]>,
}

#[derive(Debug, Clone)]
pub struct PartyCalcFeat {
    pub best_dmg: f64,
    pub opp_best_known_dmg: Option<f64>,
    pub opp_stab_eff: f64,
    pub speed: f64,
}

#[derive(Debug, Clone)]
pub struct ComputedFeatures {
    pub moves: Option<Vec<MoveCalcFeat>>,
    pub party: Vec<Option<PartyCalcFeat>>,
    pub opp_speed_est: f64,
}

pub struct FeatureCalc {
    pub data: &'static Data,
    moves: HashMap<String, CalcMove>,
    memo: HashMap<String, (f64, f64)>,
    memo_old: HashMap<String, (f64, f64)>,
}

impl Default for FeatureCalc {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureCalc {
    pub fn new() -> Self {
        Self {
            data: Data::get(),
            moves: HashMap::new(),
            memo: HashMap::new(),
            memo_old: HashMap::new(),
        }
    }

    fn get_move(&mut self, id: &str, name: &str) -> CalcMove {
        if let Some(m) = self.moves.get(id) {
            return m.clone();
        }
        let m = CalcMove::new(self.data, name);
        if self.moves.len() < 2048 {
            self.moves.insert(id.to_string(), m.clone());
        }
        m
    }

    fn dex_species_name(&self, battle: &RsBattle, p: &Pokemon) -> S {
        let name = battle
            .dex
            .species()
            .get_by_id(&p.species_id)
            .map(|s| s.name.as_str())
            .unwrap_or_else(|| p.species_id.as_str());
        intern(name)
    }

    fn dex_item_name(&self, battle: &RsBattle, id: &ID) -> S {
        if id.is_empty() {
            return "";
        }
        let name = battle
            .dex
            .items
            .get(id)
            .map(|i| i.name.as_str())
            .unwrap_or_else(|| id.as_str());
        intern(name)
    }

    fn dex_ability_name(&self, battle: &RsBattle, id: &ID) -> S {
        if id.is_empty() {
            return "";
        }
        let name = battle
            .dex
            .abilities()
            .get_by_id(id)
            .map(|a| a.name.as_str())
            .unwrap_or_else(|| id.as_str());
        intern(name)
    }

    fn dex_move_info(&self, battle: &RsBattle, id: &str) -> (S, bool) {
        if let Some(md) = battle.dex.moves().get(id) {
            let is_status = md.category.eq_ignore_ascii_case("Status");
            (intern(&md.name), is_status)
        } else {
            (intern(id), true)
        }
    }

    fn build_own_mon(
        &self,
        battle: &RsBattle,
        p: &Pokemon,
        tera: bool,
        use_boosts: bool,
        on_field: bool,
    ) -> CalcMon {
        let species = self.dex_species_name(battle, p);
        let hp_frac = if p.maxhp > 0 {
            hp_bucket(p.hp as f64 / p.maxhp as f64)
        } else {
            0.01
        };
        let tera_type = if tera {
            intern(p.tera_type.as_deref().unwrap_or(""))
        } else {
            intern(p.terastallized.as_deref().unwrap_or(""))
        };
        let raw_stats = [
            Some(p.maxhp.max(1) as f64),
            Some(p.base_stored_stats.atk as f64),
            Some(p.base_stored_stats.def as f64),
            Some(p.base_stored_stats.spa as f64),
            Some(p.base_stored_stats.spd as f64),
            Some(p.base_stored_stats.spe as f64),
        ];
        let opts = MonOptions {
            level: p.level as f64,
            item: self.dex_item_name(battle, &p.item),
            ability: self.dex_ability_name(battle, &p.ability),
            nature: intern(&p.set.nature),
            raw_stats,
            boosts: boosts_array(p, use_boosts),
            status: if p.status.is_empty() { "" } else { intern(p.status.as_str()) },
            tera_type,
            boosted_stat: if on_field { boosted_stat_of(p) } else { "" },
            allies_fainted: if on_field { allies_fainted_of(p) } else { 0.0 },
            ..MonOptions::default()
        };
        let mut mon = CalcMon::new(self.data, species, &opts)
            .unwrap_or_else(|_| CalcMon::new(self.data, "Bulbasaur", &opts).unwrap());
        mon.original_cur_hp = pokecalc::mech::js_max(1.0, (mon.max_hp() * hp_frac).round());
        mon
    }

    fn build_opp_mon(
        &self,
        battle: &RsBattle,
        p: &Pokemon,
        mask: Option<&OppRevealMask>,
        opp_idx: usize,
        revealed_only: bool,
    ) -> CalcMon {
        let species = self.dex_species_name(battle, p);
        let hp_frac = if p.maxhp > 0 {
            hp_bucket(p.hp as f64 / p.maxhp as f64)
        } else {
            1.0
        };
        let (item, ability, raw_stats, nature, evs) = if revealed_only {
            let rev_item = mask.and_then(|mk| mk.revealed_item.get(opp_idx).copied()).unwrap_or(false)
                || p.item_knocked_off
                || p.used_item_this_turn
                || p.ate_berry;
            let rev_ab = mask.and_then(|mk| mk.revealed_ability.get(opp_idx).copied()).unwrap_or(false);
            (
                if rev_item { self.dex_item_name(battle, &p.item) } else { "" },
                if rev_ab { self.dex_ability_name(battle, &p.ability) } else { "" },
                [None; 6],
                "Serious",
                [Some(84.0); 6],
            )
        } else {
            let rs = [
                if p.maxhp > 0 { Some(p.maxhp as f64) } else { None },
                if p.base_stored_stats.atk > 0 { Some(p.base_stored_stats.atk as f64) } else { None },
                if p.base_stored_stats.def > 0 { Some(p.base_stored_stats.def as f64) } else { None },
                if p.base_stored_stats.spa > 0 { Some(p.base_stored_stats.spa as f64) } else { None },
                if p.base_stored_stats.spd > 0 { Some(p.base_stored_stats.spd as f64) } else { None },
                if p.base_stored_stats.spe > 0 { Some(p.base_stored_stats.spe as f64) } else { None },
            ];
            (
                self.dex_item_name(battle, &p.item),
                self.dex_ability_name(battle, &p.ability),
                rs,
                intern(&p.set.nature),
                [None; 6],
            )
        };
        let opts = MonOptions {
            level: p.level as f64,
            item,
            ability,
            nature,
            evs,
            raw_stats,
            boosts: boosts_array(p, true),
            status: if p.status.is_empty() { "" } else { intern(p.status.as_str()) },
            tera_type: intern(p.terastallized.as_deref().unwrap_or("")),
            boosted_stat: boosted_stat_of(p),
            allies_fainted: allies_fainted_of(p),
            ..MonOptions::default()
        };
        let mut mon = CalcMon::new(self.data, species, &opts)
            .unwrap_or_else(|_| CalcMon::new(self.data, "Bulbasaur", &opts).unwrap());
        mon.original_cur_hp = pokecalc::mech::js_max(1.0, (mon.max_hp() * hp_frac).round());
        mon
    }

    fn mon_key(m: &CalcMon) -> String {
        format!(
            "{}|{:.0}|{}|{}|{}|{}|{:.0},{:.0},{:.0},{:.0},{:.0},{:.0}|{},{},{},{},{}|{}|{:.0}",
            m.species.name,
            m.level,
            m.item,
            m.ability,
            m.status,
            m.tera_type,
            m.raw_stats[0],
            m.raw_stats[1],
            m.raw_stats[2],
            m.raw_stats[3],
            m.raw_stats[4],
            m.raw_stats[5],
            m.boosts[1] as i32,
            m.boosts[2] as i32,
            m.boosts[3] as i32,
            m.boosts[4] as i32,
            m.boosts[5] as i32,
            m.boosted_stat,
            m.allies_fainted,
        )
    }

    fn field_key(f: &CalcField) -> String {
        format!(
            "{}|{}|{}|{}{}{}{}{}|{}{}{}{}{}",
            f.weather,
            f.terrain,
            f.is_gravity as u8,
            f.attacker_side.is_reflect as u8,
            f.attacker_side.is_light_screen as u8,
            f.attacker_side.is_aurora_veil as u8,
            f.attacker_side.is_sr as u8,
            f.attacker_side.spikes as u8,
            f.defender_side.is_reflect as u8,
            f.defender_side.is_light_screen as u8,
            f.defender_side.is_aurora_veil as u8,
            f.defender_side.is_sr as u8,
            f.defender_side.spikes as u8,
        )
    }

    fn percent(
        &mut self,
        battle: &RsBattle,
        att: &CalcMon,
        def: &CalcMon,
        move_id: &str,
        field: &CalcField,
    ) -> (f64, f64) {
        let (mv_name, is_status) = self.dex_move_info(battle, move_id);
        if is_status {
            return (0.0, 0.0);
        }
        let key = format!(
            "{}|{}|{}|{}",
            Self::mon_key(att),
            Self::mon_key(def),
            move_id,
            Self::field_key(field)
        );
        if let Some(&v) = self.memo.get(&key).or_else(|| self.memo_old.get(&key)) {
            return v;
        }
        let mut a = att.clone();
        let mut d = def.clone();
        let mut m = self.get_move(move_id, mv_name);
        let mut f = *field;
        let v = match calculate(self.data, &mut a, &mut d, &mut m, &mut f) {
            Ok(dmg) => {
                let (lo, hi) = damage_range(&dmg);
                let mx = d.max_hp().max(1.0);
                (lo / mx, hi / mx)
            }
            Err(_) => (0.0, 0.0),
        };
        if self.memo.len() >= MEMO_MAX / 2 {
            self.memo_old = std::mem::take(&mut self.memo);
        }
        self.memo.insert(key, v);
        v
    }

    fn type_eff(&self, attack_type: &str, defend_types: &[&str]) -> f64 {
        let Some(td) = self.data.types.get(&calc_to_id(attack_type)) else {
            return 1.0;
        };
        let mut mult = 1.0;
        for &dt in defend_types {
            if !dt.is_empty() {
                mult *= td.effectiveness.get(dt).copied().unwrap_or(1.0);
            }
        }
        mult
    }

    /// Compute typed `{moves, party, opp_speed_est}` matching `sim/src/features.mjs`.
    pub fn build_features_typed(
        &mut self,
        battle: &RsBattle,
        side: SideID,
        mask: Option<&OppRevealMask>,
        revealed_only: bool,
    ) -> Option<ComputedFeatures> {
        if battle.ended || battle.request_state == BattleRequestState::TeamPreview {
            return None;
        }
        let si = side.index();
        let opp_si = battle.sides[si].foe_index.unwrap_or(1 - si);
        let me = &battle.sides[si];
        let foe = &battle.sides[opp_si];

        let opp_idx = foe.active.first().copied().flatten()?;
        let opp_p = &foe.pokemon[opp_idx];
        if opp_p.fainted {
            return None;
        }

        let our_field = calc_field(battle, me, foe, true);
        let their_field = calc_field(battle, foe, me, false);
        let their_field_on_us = calc_field(battle, foe, me, true);

        let opp_spec = self.build_opp_mon(battle, opp_p, mask, opp_idx, revealed_only);
        let opp_speed_est = opp_spec.stats[5];

        // Determine our active request moves (handles Struggle / disabled / Tera just like request).
        let req_active = me
            .active_request_json
            .as_ref()
            .and_then(|r| r.get("active"))
            .and_then(|a| a.get(0));
        let my_act_idx = me.active.first().copied().flatten();
        let can_tera_str = req_active
            .and_then(|a| a.get("canTerastallize"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());

        let mut moves_out: Option<Vec<MoveCalcFeat>> = None;
        if let (Some(act_idx), Some(act_json)) = (my_act_idx, req_active) {
            let p = &me.pokemon[act_idx];
            if !p.fainted {
                let base_spec = self.build_own_mon(battle, p, false, true, true);
                let tera_spec = can_tera_str
                    .map(|_| self.build_own_mon(battle, p, true, true, true));
                let mut m_out = Vec::new();
                if let Some(req_moves) = act_json.get("moves").and_then(|m| m.as_array()) {
                    for rm in req_moves {
                        let mid = rm.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let dmg = self.percent(battle, &base_spec, &opp_spec, &mid, &our_field);
                        let tera_dmg = tera_spec.as_ref().map(|ts| {
                            let td = self.percent(battle, ts, &opp_spec, &mid, &our_field);
                            [td.0, td.1]
                        });
                        m_out.push(MoveCalcFeat {
                            id: mid,
                            dmg: [dmg.0, dmg.1],
                            tera_dmg,
                        });
                    }
                }
                moves_out = Some(m_out);
            }
        }

        // Opponent revealed damaging moves.
        let mut opp_damaging: Vec<String> = Vec::new();
        if let Some(mk) = mask {
            if let Some(known) = mk.revealed_moves.get(opp_idx) {
                for km in known {
                    let kid = pokemon_showdown::dex_data::to_id(km);
                    if !self.dex_move_info(battle, &kid).1 && !opp_damaging.contains(&kid) {
                        opp_damaging.push(kid);
                    }
                }
            }
            for slot in opp_p.move_slots.iter().chain(opp_p.base_move_slots.iter()) {
                if slot.used {
                    let mid = slot.id.as_str().to_string();
                    if !self.dex_move_info(battle, &mid).1 && !opp_damaging.contains(&mid) {
                        opp_damaging.push(mid);
                    }
                }
            }
        } else {
            for slot in &opp_p.move_slots {
                let mid = slot.id.as_str().to_string();
                if !self.dex_move_info(battle, &mid).1 {
                    opp_damaging.push(mid);
                }
            }
        }

        // Opponent STAB types (dex types + terastallized if revealed).
        let mut opp_stab: Vec<String> = battle
            .dex
            .species()
            .get_by_id(&opp_p.species_id)
            .map(|s| s.types.clone())
            .unwrap_or_else(|| opp_p.types.clone());
        for t in &opp_p.types {
            if !opp_stab.contains(t) {
                opp_stab.push(t.clone());
            }
        }
        if let Some(ref tera) = opp_p.terastallized {
            if !opp_stab.contains(tera) {
                opp_stab.push(tera.clone());
            }
        }

        // Party features in `me` request order (sorted by p.position).
        let mut by_pos: Vec<usize> = (0..me.pokemon.len()).collect();
        by_pos.sort_by_key(|&i| me.pokemon[i].position);
        let mut party_out: Vec<Option<PartyCalcFeat>> = Vec::with_capacity(by_pos.len());
        for p_idx in by_pos {
            let p = &me.pokemon[p_idx];
            if p.fainted || p.hp <= 0 {
                party_out.push(None);
                continue;
            }
            let mon = self.build_own_mon(battle, p, false, p.is_active, p.is_active);
            let field_vs_mon = if p.is_active { &their_field_on_us } else { &their_field };

            let mut best_dmg = 0.0_f64;
            for slot in &p.move_slots {
                let (_, hi) = self.percent(battle, &mon, &opp_spec, slot.id.as_str(), &our_field);
                if hi > best_dmg {
                    best_dmg = hi;
                }
            }

            let opp_best_known_dmg = if opp_damaging.is_empty() {
                None
            } else {
                let mut mx = 0.0_f64;
                for mid in &opp_damaging {
                    let (_, hi) = self.percent(battle, &opp_spec, &mon, mid, field_vs_mon);
                    if hi > mx {
                        mx = hi;
                    }
                }
                Some(mx)
            };

            let my_def_types: Vec<&str> = match p.terastallized.as_deref() {
                Some(t) if t != "Stellar" && !t.is_empty() => vec![t],
                _ => mon.types.iter().copied().filter(|t| !t.is_empty()).collect(),
            };
            let mut stab_eff = if opp_stab.is_empty() { 1.0 } else { 0.0 };
            for t in &opp_stab {
                let e = self.type_eff(t, &my_def_types);
                if e > stab_eff {
                    stab_eff = e;
                }
            }

            party_out.push(Some(PartyCalcFeat {
                best_dmg,
                opp_best_known_dmg,
                opp_stab_eff: stab_eff,
                speed: mon.stats[5],
            }));
        }

        Some(ComputedFeatures {
            moves: moves_out,
            party: party_out,
            opp_speed_est,
        })
    }

    /// Compute `{moves, party, opp_speed_est}` JSON matching `sim/src/features.mjs`.
    pub fn build_features(
        &mut self,
        battle: &RsBattle,
        side: SideID,
        mask: Option<&OppRevealMask>,
        revealed_only: bool,
    ) -> Option<Value> {
        let cf = self.build_features_typed(battle, side, mask, revealed_only)?;
        let moves_val = match cf.moves {
            Some(ms) => Value::Array(
                ms.into_iter()
                    .map(|m| {
                        json!({
                            "id": m.id,
                            "dmg": [m.dmg[0], m.dmg[1]],
                            "tera_dmg": m.tera_dmg.map(|td| json!([td[0], td[1]])).unwrap_or(Value::Null),
                        })
                    })
                    .collect(),
            ),
            None => Value::Null,
        };
        let party_val = Value::Array(
            cf.party
                .into_iter()
                .map(|entry| match entry {
                    None => Value::Null,
                    Some(pf) => json!({
                        "best_dmg": pf.best_dmg,
                        "opp_best_known_dmg": pf.opp_best_known_dmg,
                        "opp_stab_eff": pf.opp_stab_eff,
                        "speed": pf.speed,
                    }),
                })
                .collect(),
        );
        Some(json!({
            "moves": moves_val,
            "party": party_val,
            "opp_speed_est": cf.opp_speed_est,
        }))
    }

    /// Pick a threat-aware revenge switch for `opp_sid` facing `my_sid`'s active mon.
    pub fn best_revenge_switch(
        &mut self,
        battle: &RsBattle,
        opp_sid: SideID,
        my_sid: SideID,
    ) -> Option<String> {
        let opp_s = &battle.sides[opp_sid.index()];
        let my_s = &battle.sides[my_sid.index()];
        let active_len = opp_s.active.len();
        let candidates: Vec<usize> = (0..opp_s.pokemon.len())
            .filter(|&idx| {
                let p = &opp_s.pokemon[idx];
                p.position >= active_len && !p.fainted && p.hp > 0
            })
            .collect();
        if candidates.is_empty() {
            return None;
        }

        let my_active = my_s
            .active
            .first()
            .copied()
            .flatten()
            .map(|idx| &my_s.pokemon[idx])
            .filter(|p| !p.fainted && p.hp > 0);

        let mut best_pos = opp_s.pokemon[candidates[0]].position;
        let mut best_score = f64::NEG_INFINITY;

        if let Some(my_p) = my_active {
            let my_spec = self.build_own_mon(battle, my_p, false, true, true);
            let opp_field = calc_field(battle, opp_s, my_s, true);
            let my_field = calc_field(battle, my_s, opp_s, false);

            for idx in candidates {
                let p = &opp_s.pokemon[idx];
                let opp_mon = self.build_own_mon(battle, p, false, false, false);

                let mut opp_best_dmg = 0.0_f64;
                for slot in &p.move_slots {
                    let (_, hi) = self.percent(battle, &opp_mon, &my_spec, slot.id.as_str(), &opp_field);
                    if hi > opp_best_dmg {
                        opp_best_dmg = hi;
                    }
                }

                let mut my_best_dmg = 0.0_f64;
                for slot in &my_p.move_slots {
                    let (_, hi) = self.percent(battle, &my_spec, &opp_mon, slot.id.as_str(), &my_field);
                    if hi > my_best_dmg {
                        my_best_dmg = hi;
                    }
                }

                let speed_bonus = if opp_mon.stats[5] > my_spec.stats[5] {
                    0.35
                } else {
                    0.0
                };
                let hp_frac = p.hp as f64 / p.maxhp.max(1) as f64;
                let score = opp_best_dmg.min(1.2) + speed_bonus - 0.5 * my_best_dmg.min(1.0) + 0.15 * hp_frac;
                if score > best_score {
                    best_score = score;
                    best_pos = p.position;
                }
            }
        } else {
            for idx in candidates {
                let p = &opp_s.pokemon[idx];
                let hp_frac = p.hp as f64 / p.maxhp.max(1) as f64;
                if hp_frac > best_score {
                    best_score = hp_frac;
                    best_pos = p.position;
                }
            }
        }

        Some(format!("switch {}", best_pos + 1))
    }
}
