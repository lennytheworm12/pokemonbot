//! Doodle Move
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/moves.ts

use crate::battle::Battle;
use crate::event::EventResult;
use crate::Pokemon;

/// onHit(target, source, move) {
///     let success: boolean | null = false;
///     if (!target.getAbility().flags['failroleplay']) {
///         for (const pokemon of source.alliesAndSelf()) {
///             if (pokemon.ability === target.ability || pokemon.getAbility().flags['cantsuppress']) continue;
///             const oldAbility = pokemon.setAbility(target.ability, null, move);
///             if (oldAbility) {
///                 success = true;
///             } else if (!success && oldAbility === null) {
///                 success = null;
///             }
///         }
///     }
///     if (!success) {
///         if (success === false) {
///             this.add('-fail', source);
///         }
///         this.attrLastMove('[still]');
///         return this.NOT_FAIL;
///     }
/// }
pub fn on_hit(
    battle: &mut Battle,
    target_pos: (usize, usize),  // First param is target
    source_pos: Option<(usize, usize)>,  // Second param is source
) -> EventResult {
    // Get source and target
    let target = target_pos;
    let source = match source_pos {
        Some(pos) => pos,
        None => return EventResult::Continue,
    };

    // let success: boolean | null = false;
    // Using Option<bool> where None represents null, Some(false) represents false, Some(true) represents true
    let mut success: Option<bool> = Some(false);

    // if (!target.getAbility().flags['failroleplay']) {
    let target_ability_id = {
        let target_pokemon = match battle.pokemon_at(target.0, target.1) {
            Some(p) => p,
            None => return EventResult::Continue,
        };
        target_pokemon.ability.clone()
    };

    let target_ability = match battle.dex.abilities().get(target_ability_id.as_str()) {
        Some(a) => a,
        None => return EventResult::Continue,
    };

    let target_cantsuppress = target_ability.flags.contains_key("cantsuppress");
    if !target_ability.flags.contains_key("failroleplay") {
        // for (const pokemon of source.alliesAndSelf()) {
        let allies_and_self = {
            let source_pokemon = match battle.pokemon_at(source.0, source.1) {
                Some(p) => p,
                None => return EventResult::Continue,
            };
            source_pokemon.allies_and_self(battle, false)
        };

        for ally_pos in allies_and_self {
            // if (pokemon.ability === target.ability || pokemon.getAbility().flags['cantsuppress']) continue;
            let ally_ability_id = {
                let ally_pokemon = match battle.pokemon_at(ally_pos.0, ally_pos.1) {
                    Some(p) => p,
                    None => continue,
                };
                ally_pokemon.ability.clone()
            };

            let cant_suppress = {
                match battle.dex.abilities().get(ally_ability_id.as_str()) {
                    Some(ability_data) => ability_data.flags.contains_key("cantsuppress"),
                    None => false,
                }
            };

            if ally_ability_id == target_ability_id || cant_suppress {
                continue;
            }

            // const oldAbility = pokemon.setAbility(target.ability, null, move);
            // setAbility returns ID - the old ability
            let old_ability = Pokemon::set_ability(battle, ally_pos, target_ability_id.clone(), None, None, false, false);

            // if (oldAbility) {
            //     success = true;
            // } else if (!success && oldAbility === null) {
            //     success = null;
            // }
            // Rust set_ability returns "" for both JS false and null. It returns false when the
            // holder has no HP or the new ability is cantsuppress (ally's own was checked above).
            let returned_false = old_ability.is_empty()
                && (target_cantsuppress
                    || battle.pokemon_at(ally_pos.0, ally_pos.1).map_or(true, |p| p.hp == 0));
            if !old_ability.is_empty() {
                success = Some(true);
            } else if success == Some(false) && !returned_false {
                // oldAbility === null case
                success = None;
            }
        }
    }

    // if (!success) {
    //     if (success === false) {
    //         this.add('-fail', source);
    //     }
    //     this.attrLastMove('[still]');
    //     return this.NOT_FAIL;
    // }
    if success != Some(true) {
        // if (success === false)
        if success == Some(false) {
            // this.add('-fail', source);
            let source_ident = {
                let source_pokemon = match battle.pokemon_at(source.0, source.1) {
                    Some(p) => p,
                    None => return EventResult::Continue,
                };
                source_pokemon.to_string()
            };
            battle.add("-fail", &[source_ident.as_str().into()]);
        }

        // this.attrLastMove('[still]');
        battle.attr_last_move(&["[still]"]);

        // return this.NOT_FAIL;
        return EventResult::Boolean(true);
    }

    EventResult::Continue
}
