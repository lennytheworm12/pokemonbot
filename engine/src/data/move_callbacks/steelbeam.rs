//! Steel Beam Move
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/moves.ts

use crate::battle::Battle;
use crate::battle_actions::ActiveMove;
use crate::event::EventResult;

/// onMoveFail(target, source, move) {
///     if (move.multihit) return;
///     this.damage(Math.round(source.maxhp / 2), source, source, this.dex.conditions.get('Steel Beam'));
/// }
pub fn on_move_fail(
    battle: &mut Battle,
    _target_pos: Option<(usize, usize)>,
    source_pos: Option<(usize, usize)>,
    active_move: Option<&ActiveMove>,
) -> EventResult {
    use crate::dex_data::ID;
    if active_move.map_or(false, |m| m.multi_hit.is_some()) {
        return EventResult::Continue;
    }
    let source = match source_pos {
        Some(p) => p,
        None => return EventResult::Continue,
    };
    let max_hp = match battle.pokemon_at(source.0, source.1) {
        Some(p) => p.maxhp,
        None => return EventResult::Continue,
    };
    let eff = battle.make_condition_effect(&ID::from("steelbeam"));
    battle.damage((max_hp as f64 / 2.0).round() as i32, Some(source), Some(source), Some(&eff), false);
    EventResult::Continue
}
