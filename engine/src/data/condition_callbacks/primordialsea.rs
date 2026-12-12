//! Primordialsea Condition
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! JavaScript source: data/conditions.ts

use crate::battle::Battle;
use crate::battle::Arg;
use crate::event::EventResult;

/// onTryMove
/// JavaScript source (data/conditions.ts):
/// ```js
/// onTryMovePriority: 1,
/// onTryMove(attacker, defender, move) {
///     if (move.type === 'Fire' && move.category !== 'Status') {
///         this.debug('Primordial Sea fire suppress');
///         this.add('-fail', attacker, move, '[from] Primordial Sea');
///         this.attrLastMove('[still]');
///         return null;
///     }
/// }
/// ```
pub fn on_try_move(
    battle: &mut Battle,
    pokemon_pos: (usize, usize),
    _target_pos: Option<(usize, usize)>,
    active_move: Option<&crate::battle_actions::ActiveMove>,
) -> EventResult {
    // Get active_move from parameter
    let active_move_ref = match active_move {
        Some(m) => m,
        None => return EventResult::Continue,
    };

    // if (move.type === 'Fire' && move.category !== 'Status')
    if active_move_ref.move_type == "Fire" && active_move_ref.category != "Status" {
        // this.debug('Primordial Sea fire suppress');
        // this.add('-fail', attacker, move, '[from] Primordial Sea');
        let attacker_ident = {
            let pokemon = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
                Some(p) => p,
                None => return EventResult::Continue,
            };
            pokemon.to_string()
        };

        let move_name = active_move_ref.name.clone();

        battle.add(
            "-fail",
            &[
                Arg::String(attacker_ident),
                Arg::String(move_name),
                Arg::Str("[from] Primordial Sea"),
            ],
        );

        // this.attrLastMove('[still]');
        battle.attr_last_move(&["[still]"]);

        // return null;
        return EventResult::Null;
    }

    EventResult::Continue
}

/// onWeatherModifyDamage
/// JavaScript source (data/conditions.ts):
/// ```js
/// onWeatherModifyDamage(damage, attacker, defender, move) {
///     if (defender.effectiveWeather() !== 'primordialsea')
///         return;
///     if (move.type === 'Water') {
///         this.debug('Rain water boost');
///         return this.chainModify(1.5);
///     }
/// }
/// ```
pub fn on_weather_modify_damage(
    battle: &mut Battle,
    _damage: i32,
    _attacker_pos: Option<(usize, usize)>,
    _defender_pos: Option<(usize, usize)>,
    active_move: Option<&crate::battle_actions::ActiveMove>,
) -> EventResult {
    // Get active_move from parameter
    let active_move_ref = match active_move {
        Some(m) => m,
        None => return EventResult::Continue,
    };

    // Get defender position
    let defender_pos = match battle.active_target {
        Some(pos) => pos,
        None => return EventResult::Continue,
    };

    // if (defender.hasItem('utilityumbrella')) return;
    let defender_has_umbrella = {
        let defender = match battle.pokemon_at(defender_pos.0, defender_pos.1) {
            Some(p) => p,
            None => return EventResult::Continue,
        };
        defender.has_item(battle, &["utilityumbrella"])
    };

    if defender_has_umbrella {
        return EventResult::Continue;
    }

    // if (move.type === 'Water')
    if active_move_ref.move_type == "Water" {
        // this.debug('Rain water boost');
        // return this.chainModify(1.5);
        // JavaScript's chainModify modifies event.modifier and returns void
        battle.chain_modify(1.5);
        return EventResult::Continue;
    }

    EventResult::Continue
}

/// onFieldStart
/// JavaScript source (data/conditions.ts):
/// ```js
/// onFieldStart(field, source, effect) {
///     this.add('-weather', 'PrimordialSea', '[from] ability: ' + effect.name, `[of] ${source}`);
/// }
/// ```
pub fn on_field_start(
    battle: &mut Battle,
    _pokemon_pos: (usize, usize),
) -> EventResult {
    // this.add('-weather', 'PrimordialSea', '[from] ability: ' + effect.name, `[of] ${source}`);
    let ability_name = battle.event.as_ref().and_then(|ev| ev.effect.as_ref()).map(|e| &e.id)
        .and_then(|eff_id| battle.dex.abilities().get(eff_id.as_str()))
        .map(|ab| ab.name.clone())
        .unwrap_or_else(|| "Unknown".to_string());

    // Get source Pokemon ident
    let source_ident = battle.event.as_ref().and_then(|ev| ev.source)
        .and_then(|(side_idx, poke_idx)| battle.pokemon_at(side_idx, poke_idx))
        .map(|p| p.to_string())
        .unwrap_or_else(|| String::new());

    battle.add(
        "-weather",
        &[
            Arg::Str("PrimordialSea"),
            Arg::String(format!("[from] ability: {}", ability_name)),
            Arg::String(format!("[of] {}", source_ident)),
        ],
    );

    EventResult::Continue
}

/// onFieldResidual
/// JavaScript source (data/conditions.ts):
/// ```js
/// onFieldResidual() {
///     this.add('-weather', 'PrimordialSea', '[upkeep]');
///     this.eachEvent('Weather');
/// }
/// ```
pub fn on_field_residual(
    battle: &mut Battle,
    _pokemon_pos: (usize, usize),
) -> EventResult {
    // this.add('-weather', 'PrimordialSea', '[upkeep]');
    battle.add("-weather", &[Arg::Str("PrimordialSea"), Arg::Str("[upkeep]")]);

    // this.eachEvent('Weather');
    battle.each_event("Weather", None, None);

    EventResult::Continue
}

/// onFieldEnd
/// JavaScript source (data/conditions.ts):
/// ```js
/// onFieldEnd() {
///     this.add('-weather', 'none');
/// }
/// ```
pub fn on_field_end(
    battle: &mut Battle,
    _pokemon_pos: (usize, usize),
) -> EventResult {
    // this.add('-weather', 'none');
    battle.add("-weather", &[Arg::Str("none")]);

    EventResult::Continue
}

