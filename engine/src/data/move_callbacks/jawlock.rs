//! Jaw Lock Move
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/moves.ts

use crate::battle::Battle;
use crate::dex_data::ID;
use crate::event::EventResult;
use crate::pokemon::Pokemon;

/// onHit(target, source, move) {
///     if (!source.runTrappingImmunity() || !target.runTrappingImmunity() ||
///         source.volatiles['trapped'] || target.volatiles['trapped'])
///         return false;
///     source.addVolatile('trapped', target, move, 'trapper');
///     target.addVolatile('trapped', source, move, 'trapper');
/// }
pub fn on_hit(
    battle: &mut Battle,
    target_pos: (usize, usize),  // First param is target
    source_pos: Option<(usize, usize)>,  // Second param is source
) -> EventResult {
    let target = target_pos;
    let source = match source_pos {
        Some(pos) => pos,
        None => return EventResult::Continue,
    };

    // source.addVolatile('trapped', target, move, 'trapper');
    // JavaScript: source.addVolatile('trapped', target, move, 'trapper')
    // ✅ NOW PASSING: source_pos = Some(target), source_effect = Some("jawlock"), linked_status = Some("trapper")
    // JS: if (!source.runTrappingImmunity() || !target.runTrappingImmunity() ||
    //         source.volatiles['trapped'] || target.volatiles['trapped']) return false;
    if !Pokemon::run_trapping_immunity(battle, source, false) || !Pokemon::run_trapping_immunity(battle, target, false) {
        return EventResult::Boolean(false);
    }
    let either_trapped = [source, target].iter().any(|&p| battle.pokemon_at(p.0, p.1).map_or(false, |pk| pk.volatiles.contains_key(&ID::from("trapped"))));
    if either_trapped {
        return EventResult::Boolean(false);
    }
    let move_effect = battle.make_move_effect(&ID::from("jawlock"));
    Pokemon::add_volatile(
            battle,
            source,
            ID::from("trapped"),
            Some(target),
            Some(&move_effect),
            Some(ID::from("trapper")),
            None,
        );

    // target.addVolatile('trapped', source, move, 'trapper');
    // JavaScript: target.addVolatile('trapped', source, move, 'trapper')
    // ✅ NOW PASSING: source_pos = Some(source), source_effect = Some("jawlock"), linked_status = Some("trapper")
    Pokemon::add_volatile(
            battle,
            target,
            ID::from("trapped"),
            Some(source),
            Some(&move_effect),
            Some(ID::from("trapper")),
            None,
        );

    EventResult::Continue
}
