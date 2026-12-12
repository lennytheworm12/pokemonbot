//! Custap Berry Item
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/items.ts

use crate::battle::Battle;
use crate::event::EventResult;
use crate::Pokemon;

/// onFractionalPriority(priority, pokemon, target, move) {
///     if (move.category === 'Status' && pokemon.hasAbility('myceliummight'))
///         return;
///     if (priority <= 0 &&
///         (pokemon.hp <= pokemon.maxhp / 4 || (pokemon.hp <= pokemon.maxhp / 2 &&
///             pokemon.hasAbility('gluttony') && pokemon.abilityState.gluttony))) {
///         if (pokemon.eatItem()) {
///             this.add('-activate', pokemon, 'item: Custap Berry', '[consumed]');
///             return 0.1;
///         }
///     }
/// }
pub fn on_fractional_priority(
    battle: &mut Battle,
    pokemon_pos: (usize, usize),
    priority: f64,
) -> EventResult {
    // if (move.category === 'Status' && pokemon.hasAbility('myceliummight')) return;
    if battle.fractional_priority_move_is_status()
        && battle.pokemon_at(pokemon_pos.0, pokemon_pos.1).map_or(false, |p| p.has_ability(battle, &["myceliummight"])) {
        return EventResult::Continue;
    }
    // if (priority <= 0 && ...)
    if priority > 0.0 {
        return EventResult::Continue;
    }

    // Check HP thresholds
    let (hp, maxhp, has_gluttony) = {
        let pokemon = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
            Some(p) => p,
            None => return EventResult::Continue,
        };
        (pokemon.hp, pokemon.maxhp, pokemon.has_ability(battle, &["gluttony"]))
    };

    // pokemon.hp <= pokemon.maxhp / 4 || (pokemon.hp <= pokemon.maxhp / 2 && pokemon.hasAbility('gluttony') ...)
    let should_activate = hp <= maxhp / 4 || (hp <= maxhp / 2 && has_gluttony);

    if should_activate {
        // if (pokemon.eatItem())
        let ate_item = {
            let _pokemon_mut = match battle.pokemon_at_mut(pokemon_pos.0, pokemon_pos.1) {
                Some(p) => p,
                None => return EventResult::Continue,
            };
            Pokemon::eat_item(battle, pokemon_pos, false, None, None).is_some()
        };

        if ate_item {
            // this.add('-activate', pokemon, 'item: Custap Berry', '[consumed]');
            let pokemon_slot = {
                let pokemon = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
                    Some(p) => p,
                    None => return EventResult::Continue,
                };
                pokemon.to_string()
            };

            battle.add(
                "-activate",
                &[
                    crate::battle::Arg::from(pokemon_slot),
                    crate::battle::Arg::from("item: Custap Berry"),
                    crate::battle::Arg::from("[consumed]"),
                ],
            );

            // return 0.1;
            return EventResult::Float(0.1);
        }
    }

    EventResult::Continue
}

/// onEat() {
///     num: 210,
///     gen: 4,
/// }
pub fn on_eat(_battle: &mut Battle, _pokemon_pos: (usize, usize)) -> EventResult {
    // onEat is just metadata in JS (num, gen) - no actual logic
    EventResult::Continue
}
