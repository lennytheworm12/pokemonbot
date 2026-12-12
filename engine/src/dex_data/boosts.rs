//! Boost types - BoostID and BoostsTable

use serde::{Deserialize, Serialize};

/// Boost IDs (stats that can be boosted, plus accuracy/evasion)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
/// JavaScript equivalent: BoostID (sim/global-types.ts)
pub enum BoostID {
    Atk,
    Def,
    SpA,
    SpD,
    Spe,
    Accuracy,
    Evasion,
}

impl BoostID {
    pub fn all() -> &'static [BoostID] {
        &[
            BoostID::Atk,
            BoostID::Def,
            BoostID::SpA,
            BoostID::SpD,
            BoostID::Spe,
            BoostID::Accuracy,
            BoostID::Evasion,
        ]
    }

    pub fn stats_only() -> &'static [BoostID] {
        &[
            BoostID::Atk,
            BoostID::Def,
            BoostID::SpA,
            BoostID::SpD,
            BoostID::Spe,
        ]
    }
}

/// Boosts table
#[derive(Debug, Clone, Copy, Default, Serialize)]
/// JavaScript equivalent: BoostsTable (sim/global-types.ts)
/// 7 fields in JavaScript
pub struct BoostsTable {
    /// Attack boost (-6 to +6)
    /// JavaScript: atk: number
    pub atk: i8,
    /// Defense boost (-6 to +6)
    /// JavaScript: def: number
    pub def: i8,
    /// Special Attack boost (-6 to +6)
    /// JavaScript: spa: number
    pub spa: i8,
    /// Special Defense boost (-6 to +6)
    /// JavaScript: spd: number
    pub spd: i8,
    /// Speed boost (-6 to +6)
    /// JavaScript: spe: number
    pub spe: i8,
    /// Accuracy boost (-6 to +6)
    /// JavaScript: accuracy: number
    pub accuracy: i8,
    /// Evasion boost (-6 to +6)
    /// JavaScript: evasion: number
    pub evasion: i8,
    /// Key order as written in the data (JS objects iterate in insertion order, and Showdown
    /// logs boosts in that order, e.g. Curse: spe, atk, def). 3 bits per key (stat index + 1),
    /// first key in the lowest bits; 0 = no recorded order.
    #[serde(skip)]
    pub order: u32,
}

impl PartialEq for BoostsTable {
    fn eq(&self, o: &Self) -> bool {
        self.atk == o.atk && self.def == o.def && self.spa == o.spa && self.spd == o.spd
            && self.spe == o.spe && self.accuracy == o.accuracy && self.evasion == o.evasion
    }
}
impl Eq for BoostsTable {}

const BOOST_NAMES: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];

impl<'de> Deserialize<'de> for BoostsTable {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let m: indexmap::IndexMap<String, f64> = indexmap::IndexMap::deserialize(d)?;
        let mut t = BoostsTable::default();
        for (k, v) in m {
            if let Some(i) = BOOST_NAMES.iter().position(|n| *n == k) {
                t.set_index(i, v as i8);
                t.push_order(i);
            }
        }
        Ok(t)
    }
}

impl BoostsTable {
    pub fn set_index(&mut self, i: usize, v: i8) {
        match i { 0 => self.atk = v, 1 => self.def = v, 2 => self.spa = v, 3 => self.spd = v, 4 => self.spe = v, 5 => self.accuracy = v, _ => self.evasion = v }
    }
    pub fn get_index(&self, i: usize) -> i8 {
        match i { 0 => self.atk, 1 => self.def, 2 => self.spa, 3 => self.spd, 4 => self.spe, 5 => self.accuracy, _ => self.evasion }
    }
    pub fn push_order(&mut self, i: usize) {
        for slot in 0..7 {
            let cur = (self.order >> (slot * 3)) & 7;
            if cur == (i as u32 + 1) { return; }
            if cur == 0 {
                self.order |= (i as u32 + 1) << (slot * 3);
                return;
            }
        }
    }
    /// Non-zero entries in data order (recorded keys first, then the rest in canonical order).
    pub fn ordered_pairs(&self) -> Vec<(&'static str, i8)> {
        let mut out = Vec::with_capacity(7);
        let mut seen = [false; 7];
        for slot in 0..7 {
            let cur = (self.order >> (slot * 3)) & 7;
            if cur == 0 { break; }
            let i = (cur - 1) as usize;
            seen[i] = true;
            let v = self.get_index(i);
            if v != 0 { out.push((BOOST_NAMES[i], v)); }
        }
        for i in 0..7 {
            if !seen[i] {
                let v = self.get_index(i);
                if v != 0 { out.push((BOOST_NAMES[i], v)); }
            }
        }
        out
    }
}

impl BoostsTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, boost: BoostID) -> i8 {
        match boost {
            BoostID::Atk => self.atk,
            BoostID::Def => self.def,
            BoostID::SpA => self.spa,
            BoostID::SpD => self.spd,
            BoostID::Spe => self.spe,
            BoostID::Accuracy => self.accuracy,
            BoostID::Evasion => self.evasion,
        }
    }

    pub fn set(&mut self, boost: BoostID, value: i8) {
        let clamped = value.clamp(-6, 6);
        match boost {
            BoostID::Atk => self.atk = clamped,
            BoostID::Def => self.def = clamped,
            BoostID::SpA => self.spa = clamped,
            BoostID::SpD => self.spd = clamped,
            BoostID::Spe => self.spe = clamped,
            BoostID::Accuracy => self.accuracy = clamped,
            BoostID::Evasion => self.evasion = clamped,
        }
    }

    pub fn boost(&mut self, boost: BoostID, amount: i8) -> i8 {
        let old = self.get(boost);
        let new = (old + amount).clamp(-6, 6);
        self.set(boost, new);
        new - old // Return actual change
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}
