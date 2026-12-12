//! Psychic Fangs Move
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/moves.ts

use crate::battle::Battle;
use crate::event::EventResult;

/// onTryHit(pokemon) {
///     // will shatter screens through sub, before you hit
///     pokemon.side.removeSideCondition('reflect');
///     pokemon.side.removeSideCondition('lightscreen');
///     pokemon.side.removeSideCondition('auroraveil');
/// }
pub fn on_try_hit(
    battle: &mut Battle,
    target_pos: (usize, usize),
    _source_pos: (usize, usize),
) -> EventResult {
    use crate::dex_data::ID;

    let pokemon_pos = target_pos;
    let side_idx = pokemon_pos.0;

    // pokemon.side.removeSideCondition('reflect');
    // pokemon.side.removeSideCondition('lightscreen');
    // pokemon.side.removeSideCondition('auroraveil');
    if side_idx < battle.sides.len() {
        battle.remove_side_condition(side_idx, &ID::from("reflect"));
        battle.remove_side_condition(side_idx, &ID::from("lightscreen"));
        battle.remove_side_condition(side_idx, &ID::from("auroraveil"));
    }

    EventResult::Continue
}
