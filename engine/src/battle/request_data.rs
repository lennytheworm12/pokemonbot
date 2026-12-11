//! Side#getRequestData and Pokemon#getSwitchRequestData, with the exact key order and values
//! Showdown puts in `|request|` JSON.

use crate::*;
use serde_json::{json, Map, Value};

impl Battle {
    pub fn switch_request_data(&self, pos: (usize, usize), for_ally: bool) -> Value {
        let side = &self.sides[pos.0];
        let p = &side.pokemon[pos.1];
        let mut e = Map::new();
        e.insert("ident".into(), json!(format!("{}: {}", side.id_str(), p.name)));
        e.insert("details".into(), json!(p.details));
        e.insert("condition".into(), json!(self.health_split(pos).secret));
        e.insert("active".into(), json!(p.position < side.active.len()));
        e.insert("stats".into(), json!({
            "atk": p.base_stored_stats.atk, "def": p.base_stored_stats.def,
            "spa": p.base_stored_stats.spa, "spd": p.base_stored_stats.spd, "spe": p.base_stored_stats.spe,
        }));
        let slots = if for_ally { &p.base_move_slots } else { &p.move_slots };
        let moves: Vec<String> = slots.iter().map(|s| {
            let id = s.id.as_str();
            match id {
                "hiddenpower" => {
                    let t: String = p.hp_type.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect();
                    if self.gen < 6 { format!("hiddenpower{}", t) } else { format!("hiddenpower{}{}", t, p.hp_power) }
                }
                "return" => format!("return{}", ((p.happiness as i32 * 10) / 25).max(1)),
                "frustration" => format!("frustration{}", (((255 - p.happiness as i32) * 10) / 25).max(1)),
                _ => id.to_string(),
            }
        }).collect();
        e.insert("moves".into(), json!(moves));
        e.insert("baseAbility".into(), json!(p.base_ability.as_str()));
        e.insert("item".into(), json!(p.item.as_str()));
        e.insert("pokeball".into(), json!(p.pokeball.as_str()));
        if self.gen > 6 {
            e.insert("ability".into(), json!(p.ability.as_str()));
        }
        if self.gen >= 9 {
            e.insert("commanding".into(), json!(p.volatiles.contains_key(&ID::new("commanding")) && !p.fainted));
            let reviving = p.is_active && side.slot_conditions.get(p.position)
                .map(|m| m.contains_key(&ID::new("revivalblessing"))).unwrap_or(false);
            e.insert("reviving".into(), json!(reviving));
        }
        if self.gen == 9 {
            e.insert("teraType".into(), json!(p.tera_type.as_deref().unwrap_or("")));
            e.insert("terastallized".into(), json!(p.terastallized.as_deref().unwrap_or("")));
        }
        Value::Object(e)
    }

    pub fn side_request_data(&self, side_idx: usize, for_ally: bool) -> Value {
        let side = &self.sides[side_idx];
        let mut order: Vec<usize> = (0..side.pokemon.len()).collect();
        order.sort_by_key(|&i| side.pokemon[i].position);
        let pokemon: Vec<Value> = order.into_iter().map(|i| self.switch_request_data((side_idx, i), for_ally)).collect();
        json!({ "name": side.name, "id": side.id_str(), "pokemon": pokemon })
    }
}
