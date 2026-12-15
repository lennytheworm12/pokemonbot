//! Port of @smogon/calc 0.12.0's Gen 9 damage calculation (calculateSMSSSV), giving the same
//! numbers, for the feature pipeline (sim/src/features.mjs, belief.mjs).
//!
//! Pokemon specs, fields and moves are registered once and referred to by handle, so a calc is
//! a call with four integers. Built to WebAssembly for Node (see `wasm` below and
//! calc/build_wasm.sh); usable from Rust directly through `Calc`.
pub mod data;
pub mod mech;
pub mod model;

use data::Data;
use mech::{calculate, Damage};
use model::{field_from_json, mon_from_spec, Field, Mon, Move, SpecIn};
use std::collections::HashMap;

pub struct Calc {
    pub data: &'static Data,
    pub mons: Vec<Mon>,
    pub fields: Vec<Field>,
    pub moves: Vec<Move>,
    move_ids: HashMap<String, u32>,
}

impl Default for Calc {
    fn default() -> Self {
        Self::new()
    }
}

impl Calc {
    pub fn new() -> Calc {
        Calc {
            data: Data::get(),
            mons: vec![],
            fields: vec![],
            moves: vec![],
            move_ids: HashMap::new(),
        }
    }

    /// Drops every registered spec and field (handles become invalid); moves are kept.
    pub fn clear(&mut self) {
        self.mons.clear();
        self.fields.clear();
    }

    /// Registers a feature-code spec ({species, opts, hpFrac}, as JSON) built as makeMon does.
    pub fn add_mon_json(&mut self, json: &str) -> Result<u32, String> {
        let spec: SpecIn = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let mon = mon_from_spec(self.data, &spec)?;
        self.mons.push(mon);
        Ok(self.mons.len() as u32 - 1)
    }

    /// Registers a calc Field description (JSON), as `new Field(obj)`.
    pub fn add_field_json(&mut self, json: &str) -> Result<u32, String> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        self.fields.push(field_from_json(&v));
        Ok(self.fields.len() as u32 - 1)
    }

    pub fn move_handle(&mut self, name: &str) -> u32 {
        if let Some(&h) = self.move_ids.get(name) {
            return h;
        }
        self.moves.push(Move::new(self.data, name));
        let h = self.moves.len() as u32 - 1;
        self.move_ids.insert(name.to_string(), h);
        h
    }

    /// calculate(gen, attacker, defender, move, field) on fresh copies; also the defender's max HP.
    pub fn calc(&self, att: u32, def: u32, mv: u32, field: u32) -> Result<(Damage, f64), String> {
        let (Some(a), Some(d), Some(m), Some(f)) = (
            self.mons.get(att as usize),
            self.mons.get(def as usize),
            self.moves.get(mv as usize),
            self.fields.get(field as usize),
        ) else {
            return Err("bad handle".into());
        };
        let max_hp = d.max_hp();
        let (mut a, mut d, mut m, mut f) = (a.clone(), d.clone(), m.clone(), *f);
        let dmg = calculate(self.data, &mut a, &mut d, &mut m, &mut f)?;
        Ok((dmg, max_hp))
    }
}

#[cfg(target_arch = "wasm32")]
pub mod wasm;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earthquake_into_gholdengo() {
        let mut c = Calc::new();
        let a = c
            .add_mon_json(r#"{"species":"Garchomp","opts":{"nature":"Jolly","evs":{"atk":252,"spe":252}},"hpFrac":1}"#)
            .unwrap();
        let d = c
            .add_mon_json(r#"{"species":"Gholdengo","opts":{"evs":{"hp":84,"atk":84,"def":84,"spa":84,"spd":84,"spe":84}},"hpFrac":1}"#)
            .unwrap();
        let f = c.add_field_json("{}").unwrap();
        let m = c.move_handle("Earthquake");
        let (dmg, max_hp) = c.calc(a, d, m, f).unwrap();
        assert_eq!(max_hp, 336.0);
        assert_eq!(mech::damage_range(&dmg), (314.0, 372.0));
    }

    #[test]
    fn raw_stats_override() {
        let mut c = Calc::new();
        let a = c
            .add_mon_json(r#"{"species":"Garchomp","opts":{"rawStats":{"hp":357,"atk":359,"def":226,"spa":176,"spd":206,"spe":333}},"hpFrac":1}"#)
            .unwrap();
        assert_eq!(c.mons[a as usize].raw_stats, [357.0, 359.0, 226.0, 176.0, 206.0, 333.0]);
        assert_eq!(c.mons[a as usize].max_hp(), 357.0);
    }
}
