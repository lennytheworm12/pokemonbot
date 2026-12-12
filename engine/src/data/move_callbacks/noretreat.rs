//! No Retreat Move
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/moves.ts

use crate::battle::Battle;
use crate::event::EventResult;
use crate::Pokemon;

/// onTry(source, target, move) {
///     if (source.volatiles['noretreat']) return false;
///     if (source.volatiles['trapped']) {
///         delete move.volatileStatus;
///     }
/// }
pub fn on_try(
    battle: &mut Battle,
    source_pos: (usize, usize),
    _target_pos: Option<(usize, usize)>,
) -> EventResult {
    use crate::dex_data::ID;

    let source = source_pos;

    // if (source.volatiles['noretreat']) return false;
    let has_noretreat = {
        let source_pokemon = match battle.pokemon_at(source.0, source.1) {
            Some(p) => p,
            None => return EventResult::Continue,
        };
        let has_it = source_pokemon
            .volatiles
            .contains_key(&ID::from("noretreat"));
        debug_elog!("[NORETREAT_ON_TRY] turn={}, pokemon={}, has_noretreat={}",
            battle.turn, source_pokemon.name, has_it);
        has_it
    };

    if has_noretreat {
        debug_elog!("[NORETREAT_ON_TRY] Blocking No Retreat - already used!");
        return EventResult::Boolean(false);
    }

    // if (source.volatiles['trapped']) {
    EventResult::Continue
}

pub mod condition {
    use super::*;
    use crate::dex_data::ID;

    /// onStart(pokemon) {
    ///     if (!pokemon.addVolatile('trapped')) return false;
    ///     this.add('-start', pokemon, 'move: No Retreat');
    /// }
    pub fn on_start(
        battle: &mut Battle,
        pokemon_pos: (usize, usize),
        _source_pos: Option<(usize, usize)>,
        _effect: Option<&crate::battle::Effect>,
    ) -> EventResult {
        let added = Pokemon::add_volatile(battle, pokemon_pos, ID::from("trapped"), None, None, None, None);
        if added != Some(true) {
            return EventResult::Boolean(false);
        }
        let ident = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
            Some(p) => p.to_string(),
            None => return EventResult::Continue,
        };
        battle.add("-start", &[ident.into(), "move: No Retreat".into()]);
        EventResult::Continue
    }
}
