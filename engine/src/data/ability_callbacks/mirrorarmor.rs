//! Mirror Armor Ability
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/abilities.ts

use crate::battle::Battle;
use crate::battle::Effect;
use crate::event::EventResult;

/// onTryBoost(boost, target, source, effect) {
///     // Don't bounce self stat changes, or boosts that have already bounced
///     if (!source || target === source || !boost || effect.name === 'Mirror Armor') return;
///     let b: BoostID;
///     for (b in boost) {
///         if (boost[b]! < 0) {
///             if (target.boosts[b] === -6) continue;
///             const negativeBoost: SparseBoostsTable = {};
///             negativeBoost[b] = boost[b];
///             delete boost[b];
///             if (source.hp) {
///                 this.add('-ability', target, 'Mirror Armor');
///                 this.boost(negativeBoost, source, target, null, true);
///             }
///         }
///     }
/// }
pub fn on_try_boost(
    battle: &mut Battle,
    boost: Option<&mut crate::dex_data::BoostsTable>, target_pos: (usize, usize), source_pos: Option<(usize, usize)>, _effect: Option<&Effect>,
) -> EventResult {
    // if (!source || target === source) return;
    if source_pos.is_none() {
        return EventResult::Continue;
    }
    let source_pos = source_pos.unwrap();
    if source_pos == target_pos {
        return EventResult::Continue;
    }

    // if (!boost) return;
    let boost = match boost {
        Some(b) => b,
        None => return EventResult::Continue,
    };

    // if (effect.name === 'Mirror Armor') return;
    let is_mirror_armor = _effect.map(|e| e.id.as_str() == "mirrorarmor")
        .or_else(|| battle.event.as_ref().and_then(|e| e.effect.as_ref()).map(|e| e.id.as_str() == "mirrorarmor"))
        .unwrap_or(false);

    if is_mirror_armor {
        return EventResult::Continue;
    }

    // for (b in boost) { if (boost[b] < 0) { if (target.boosts[b] === -6) continue;
    //     const negativeBoost = {}; negativeBoost[b] = boost[b]; delete boost[b];
    //     if (source.hp) { this.add('-ability', target, 'Mirror Armor'); this.boost(negativeBoost, source, target, null, true); } } }
    const NAMES: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];
    for (name, val) in boost.ordered_pairs() {
        if val >= 0 { continue; }
        let Some(i) = NAMES.iter().position(|n| *n == name) else { continue };
        let target_boost = match battle.pokemon_at(target_pos.0, target_pos.1) {
            Some(p) => p.boosts.get_index(i),
            None => continue,
        };
        if target_boost == -6 { continue; }
        boost.set_index(i, 0); // delete boost[b] (regardless of the source's HP)
        let source_hp = battle.pokemon_at(source_pos.0, source_pos.1).map(|p| p.hp).unwrap_or(0);
        if source_hp > 0 {
            let target_slot = match battle.pokemon_at(target_pos.0, target_pos.1) {
                Some(p) => p.to_string(),
                None => continue,
            };
            battle.add("-ability", &[crate::battle::Arg::from(target_slot), crate::battle::Arg::from("Mirror Armor")]);
            battle.boost(&[(name, val)], source_pos, Some(target_pos), None, true, false);
        }
    }
    EventResult::Continue
}

