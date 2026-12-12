//! Psn Condition
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! JavaScript source: data/conditions.ts

use crate::battle::Battle;
use crate::battle::Effect;
use crate::battle::Arg;
use crate::event::EventResult;

/// onStart
/// JavaScript source (data/conditions.ts):
/// ```js
/// onStart(target, source, sourceEffect) {
///     if (sourceEffect && sourceEffect.effectType === 'Ability') {
///         this.add('-status', target, 'psn', '[from] ability: ' + sourceEffect.name, `[of] ${source}`);
///     } else {
///         this.add('-status', target, 'psn');
///     }
/// }
/// ```
pub fn on_start(
    battle: &mut Battle,
    pokemon_pos: (usize, usize),
    _source_pos: Option<(usize, usize)>,
    _effect: Option<&Effect>,
) -> EventResult {
    // Get target ident
    let target_ident = {
        let pokemon = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
            Some(p) => p,
            None => return EventResult::Continue,
        };
        pokemon.to_string()
    };

    battle.status_start_log(pokemon_pos, "psn", _source_pos, _effect, None, false);

    EventResult::Continue
}

/// onResidual
/// JavaScript source (data/conditions.ts):
/// ```js
/// onResidualOrder: 9,
/// onResidual(pokemon) {
///     this.damage(pokemon.baseMaxhp / 8);
/// }
/// ```
pub fn on_residual(
    battle: &mut Battle,
    pokemon_pos: (usize, usize),
    _source_pos: Option<(usize, usize)>,
    _effect: Option<&Effect>,
) -> EventResult {
    // this.damage(pokemon.baseMaxhp / 8);
    // JavaScript uses float division: 1/8 = 0.125, then clampIntRange(0.125, 1) = 1
    // Rust integer division: 1/8 = 0, which wouldn't get clamped
    // Fix: ensure minimum damage of 1 when base_maxhp > 0
    let base_maxhp = {
        let pokemon = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
            Some(p) => p,
            None => return EventResult::Continue,
        };
        pokemon.base_maxhp
    };

    let damage = if base_maxhp > 0 {
        (base_maxhp / 8).max(1)
    } else {
        0
    };

    battle.damage(damage, Some(pokemon_pos), None, None, false);

    EventResult::Continue
}

