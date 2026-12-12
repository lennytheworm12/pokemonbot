//! Ability Shield Item
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/items.ts

use crate::battle::Battle;
use crate::battle::Effect;
use crate::event::EventResult;

/// onSetAbility(ability, target, source, effect) {
///     if (effect && effect.effectType === 'Ability' && effect.name !== 'Trace') {
///         this.add('-ability', source, effect);
///     }
///     this.add('-block', target, 'item: Ability Shield');
///     return null;
/// }
pub fn on_set_ability(battle: &mut Battle, target_pos: Option<(usize, usize)>, source_pos: Option<(usize, usize)>, _effect: Option<&Effect>) -> EventResult {
    use crate::battle::Arg;
    use crate::battle::EffectType;

    // if (effect && effect.effectType === 'Ability' && effect.name !== 'Trace') {
    //     this.add('-ability', source, effect);
    // }
    // JS: if (effect?.effectType === 'Ability' && effect.name !== 'Trace') this.add('-ability', source, effect);
    // (effect is the SetAbility sourceEffect, e.g. Lingering Aroma, not the item itself)
    if let Some(effect) = _effect {
        if effect.effect_type == EffectType::Ability && &*effect.name != "Trace" {
            let source_str = source_pos
                .and_then(|p| battle.pokemon_at(p.0, p.1))
                .map(|s| s.to_string())
                .unwrap_or_default();
            let effect_name = effect.name.to_string();
            battle.add("-ability", &[Arg::String(source_str), Arg::String(effect_name)]);
        }
    }

    if let Some(target_pos) = target_pos {
        let target_str = if let Some(target) = battle.pokemon_at(target_pos.0, target_pos.1) {
            target.to_string()
        } else {
            String::new()
        };

        if !target_str.is_empty() {
            battle.add("-block", &[
                Arg::String(target_str),
                Arg::Str("item: Ability Shield"),
            ]);
        }
    }

    // return null;
    // EventResult::Null prevents the ability from being changed
    EventResult::Null
}
