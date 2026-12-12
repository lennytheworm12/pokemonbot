//! Wandering Spirit Ability
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/abilities.ts

use crate::battle::Battle;
use crate::event::EventResult;

/// onDamagingHit(damage, target, source, move) {
///     if (this.checkMoveMakesContact(move, source, target))
///         this.skillSwap(source, target);
/// }
pub fn on_damaging_hit(battle: &mut Battle, _damage: i32, target_pos: Option<(usize, usize)>, source_pos: Option<(usize, usize)>, active_move: Option<&crate::battle_actions::ActiveMove>) -> EventResult {
    let (target, source) = match (target_pos, source_pos) {
        (Some(t), Some(s)) => (t, s),
        _ => return EventResult::Continue,
    };
    if battle.check_move_makes_contact_with_active_move(active_move, source, target, false) {
        battle.skill_swap(source, target);
    }
    EventResult::Continue
}
