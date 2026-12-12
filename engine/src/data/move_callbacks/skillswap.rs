//! Skill Swap Move
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/moves.ts

use crate::battle::Battle;
use crate::event::EventResult;


/// onHit(target, source, move) {
///     return this.skillSwap(source, target);
/// }
pub fn on_hit(
    battle: &mut Battle,
    target_pos: (usize, usize),
    source_pos: Option<(usize, usize)>,
) -> EventResult {
    let source = match source_pos {
        Some(p) => p,
        None => return EventResult::Continue,
    };
    battle.skill_swap(source, target_pos)
}
