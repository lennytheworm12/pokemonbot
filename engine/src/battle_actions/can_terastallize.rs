//! BattleActions::canTerastallize - Check if Pokemon can Terastallize
//!
//! 1:1 port of canTerastallize from battle-actions.ts

use crate::*;

/// Check if Pokemon can Terastallize
/// Equivalent to canTerastallize() in battle-actions.ts
///
/// JavaScript (battle-actions.ts):
///   canTerastallize(pokemon: Pokemon) {
///     if (pokemon.getItem().zMove || pokemon.canMegaEvo || this.dex.gen !== 9) {
///       return null;
///     }
///     return pokemon.teraType;
///   }
pub fn can_terastallize(
    battle: &Battle,
    pokemon_pos: (usize, usize),
) -> Option<String> {
    // Extract pokemon data
    let (item_id, tera_type, gen) = {
        let pokemon = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
            Some(p) => p,
            None => return None,
        };

        (pokemon.item.clone(), pokemon.tera_type.clone(), battle.gen)
    };

    // if (pokemon.getItem().zMove || pokemon.canMegaEvo || this.dex.gen !== 9) {
    //   return null;
    // }

    // Check if item is a Z-move
    let item_is_z_move = if !item_id.is_empty() {
        if let Some(item_data) = battle.dex.items.get(&item_id) {
            // Check if item has zMove property
            item_data.z_move.as_ref().map_or(false, |v| !v.is_null() && v != &serde_json::Value::Bool(false))
        } else {
            false
        }
    } else {
        false
    };

    // Check if pokemon can Mega Evolve
    let can_mega_evo = crate::battle_actions::can_mega_evo(battle, pokemon_pos.0, pokemon_pos.1).is_some();

    // Check generation and other conditions
    // JS: (pokemon.baseSpecies.id === 'terapagos' && this.battle.ruleTable.has('terapagosterastallizationclause'))
    let terapagos_clause = battle.pokemon_at(pokemon_pos.0, pokemon_pos.1).map_or(false, |p| crate::dex_data::to_id(p.base_species.as_str()) == "terapagos")
        && battle.rule_table.as_ref().map_or(false, |rt| rt.has("terapagosterastallizationclause"));
    if item_is_z_move || can_mega_evo || gen != 9 || terapagos_clause {
        return None;
    }

    // return pokemon.teraType;
    tera_type
}
