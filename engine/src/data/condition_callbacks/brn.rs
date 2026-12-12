//! Brn Condition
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
///     if (sourceEffect && sourceEffect.id === 'flameorb') {
///         this.add('-status', target, 'brn', '[from] item: Flame Orb');
///     } else if (sourceEffect && sourceEffect.effectType === 'Ability') {
///         this.add('-status', target, 'brn', '[from] ability: ' + sourceEffect.name, `[of] ${source}`);
///     } else {
///         this.add('-status', target, 'brn');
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

    // if (sourceEffect && sourceEffect.id === 'flameorb')
    battle.status_start_log(pokemon_pos, "brn", _source_pos, _effect, Some(("flameorb", "[from] item: Flame Orb")), false);

    EventResult::Continue
}

/// onResidual
/// JavaScript source (data/conditions.ts):
/// ```js
/// onResidualOrder: 10,
/// onResidual(pokemon) {
///     this.damage(pokemon.baseMaxhp / 16);
/// }
/// ```
pub fn on_residual(
    battle: &mut Battle,
    pokemon_pos: (usize, usize),
    _source_pos: Option<(usize, usize)>,
    _effect: Option<&Effect>,
) -> EventResult {
    // this.damage(pokemon.baseMaxhp / 16);
    let base_maxhp = {
        let pokemon = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
            Some(p) => p,
            None => return EventResult::Continue,
        };
        pokemon.base_maxhp
    };

    // JavaScript uses floating point division, then spreadDamage clamps to at least 1
    let damage = (base_maxhp / 16).max(1);

    battle.damage(damage, Some(pokemon_pos), None, None, false);

    EventResult::Continue
}

