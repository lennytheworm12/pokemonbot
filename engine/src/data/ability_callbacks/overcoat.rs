//! Overcoat Ability
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/abilities.ts

use crate::battle::Battle;
use crate::event::EventResult;

/// onImmunity(type, pokemon) {
///     if (type === 'sandstorm' || type === 'hail' || type === 'powder') return false;
/// }
pub fn on_immunity(_battle: &mut Battle, type_or_status: &str, _pokemon_pos: (usize, usize)) -> EventResult {
    if type_or_status == "sandstorm" || type_or_status == "hail" || type_or_status == "powder" {
        return EventResult::Boolean(false);
    }
    EventResult::Continue
}

/// onTryHit(target, source, move) {
///     if (move.flags['powder'] && target !== source && this.dex.getImmunity('powder', target)) {
///         this.add('-immune', target, '[from] ability: Overcoat');
///         return null;
///     }
/// }
pub fn on_try_hit(battle: &mut Battle, target_pos: (usize, usize), source_pos: (usize, usize), active_move: Option<&crate::battle_actions::ActiveMove>) -> EventResult { let move_id = active_move.as_ref().map(|m| m.id.to_string()).unwrap_or_default();
    // if (target !== source)
    if target_pos == source_pos {
        return EventResult::Continue;
    }

    // if (move.flags['powder'])
    if let Some(move_data) = battle.dex.moves().get(&move_id) {
        if move_data.flags.contains_key("powder") {
            // this.dex.getImmunity('powder', target)  (Grass types are naturally immune)
            let immune_ok = match battle.pokemon_at(target_pos.0, target_pos.1) {
                Some(t) => { let types = t.get_types(battle, false); battle.dex.get_immunity("powder", &types) }
                None => return EventResult::Continue,
            };
            if !immune_ok {
                return EventResult::Continue;
            }

            // this.add('-immune', target, '[from] ability: Overcoat');
            let target_slot = {
                let target = match battle.pokemon_at(target_pos.0, target_pos.1) {
                    Some(p) => p,
                    None => return EventResult::Continue,
                };
                target.to_string()
            };

            battle.add(
                "-immune",
                &[
                    crate::battle::Arg::from(target_slot),
                    crate::battle::Arg::from("[from] ability: Overcoat"),
                ],
            );

            // return null;
            return EventResult::Null;
        }
    }

    EventResult::Continue
}

