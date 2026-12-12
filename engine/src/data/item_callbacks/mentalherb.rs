//! Mental Herb Item
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/items.ts

use crate::battle::Battle;
use crate::event::EventResult;
use crate::Pokemon;

/// onUpdate(pokemon) {
///     const conditions = ['attract', 'taunt', 'encore', 'torment', 'disable', 'healblock'];
///     for (const firstCondition of conditions) {
///         if (pokemon.volatiles[firstCondition]) {
///             if (!pokemon.useItem()) return;
///             for (const secondCondition of conditions) {
///                 pokemon.removeVolatile(secondCondition);
///                 if (firstCondition === 'attract' && secondCondition === 'attract') {
///                     this.add('-end', pokemon, 'move: Attract', '[from] item: Mental Herb');
///                 }
///             }
///             return;
///         }
///     }
/// }
pub fn on_update(battle: &mut Battle, pokemon_pos: (usize, usize)) -> EventResult {
    // const conditions = ['attract', 'taunt', 'encore', 'torment', 'disable', 'healblock'];
    let conditions = ["attract", "taunt", "encore", "torment", "disable", "healblock"];

    // for (const firstCondition of conditions) {
    //     if (pokemon.volatiles[firstCondition]) {
    let first_condition_found = {
        let pokemon = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
            Some(p) => p,
            None => return EventResult::Continue,
        };

        conditions.iter().find(|&&cond| pokemon.has_volatile(&crate::dex_data::ID::new(cond))).copied()
    };

    if let Some(first_condition) = first_condition_found {
        // if (!pokemon.useItem()) return;
        let used_item = Pokemon::use_item(battle, pokemon_pos, None, None).is_some();

        if !used_item {
            return EventResult::Continue;
        }

        cure(battle, pokemon_pos, first_condition);
        return EventResult::Continue;
    }

    EventResult::Continue
}

/// Shared tail of onUpdate and fling.effect:
/// for (const secondCondition of conditions) {
///     pokemon.removeVolatile(secondCondition);
///     if (firstCondition === 'attract' && secondCondition === 'attract') {
///         this.add('-end', pokemon, 'move: Attract', '[from] item: Mental Herb');
///     }
/// }
pub fn cure(battle: &mut Battle, pokemon_pos: (usize, usize), first_condition: &str) {
    let conditions = ["attract", "taunt", "encore", "torment", "disable", "healblock"];
    for &condition in &conditions {
        Pokemon::remove_volatile(battle, pokemon_pos, &crate::dex_data::ID::new(condition));
        if first_condition == "attract" && condition == "attract" {
            let slot = battle.sides[pokemon_pos.0].pokemon[pokemon_pos.1].to_string();
            battle.add("-end", &[slot.into(), "move: Attract".into(), "[from] item: Mental Herb".into()]);
        }
    }
}

/// fling.effect(pokemon): same as onUpdate without useItem
pub fn fling_effect(battle: &mut Battle, pokemon_pos: (usize, usize)) {
    let conditions = ["attract", "taunt", "encore", "torment", "disable", "healblock"];
    let first = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
        Some(p) => conditions.iter().find(|&&c| p.has_volatile(&crate::dex_data::ID::new(c))).copied(),
        None => None,
    };
    if let Some(f) = first { cure(battle, pokemon_pos, f); }
}
