//! Lingering Aroma Ability
//!
//! Pokemon Showdown - http://pokemonshowdown.com/
//!
//! Generated from data/abilities.ts

use crate::battle::Battle;
use crate::event::EventResult;

/// onDamagingHit(damage, target, source, move) {
///     const sourceAbility = source.getAbility();
///     if (sourceAbility.flags['cantsuppress'] || sourceAbility.id === 'lingeringaroma') {
///         return;
///     }
///     if (this.checkMoveMakesContact(move, source, target, !source.isAlly(target))) {
///         const oldAbility = source.setAbility('lingeringaroma', target);
///         if (oldAbility) {
///             this.add('-activate', target, 'ability: Lingering Aroma', this.dex.abilities.get(oldAbility).name, `[of] ${source}`);
///         }
///     }
/// }
pub fn on_damaging_hit(battle: &mut Battle, _damage: i32, target_pos: Option<(usize, usize)>, source_pos: Option<(usize, usize)>, active_move: Option<&crate::battle_actions::ActiveMove>) -> EventResult {
    use crate::battle::Arg;
    use crate::dex_data::ID;
    use crate::Pokemon;

    // Get target and source positions
    let target_pos = match target_pos {
        Some(pos) => pos,
        None => return EventResult::Continue,
    };
    let source_pos = match source_pos {
        Some(pos) => pos,
        None => return EventResult::Continue,
    };

    // const sourceAbility = source.getAbility();
    let (source_ability_id, source_ability_cantsuppress) = {
        let source = match battle.pokemon_at(source_pos.0, source_pos.1) {
            Some(p) => p,
            None => return EventResult::Continue,
        };

        let ability_id = source.ability.clone();

        // Check if source ability has cantsuppress flag
        let cantsuppress = battle.dex.abilities()
            .get_by_id(&ability_id)
            .and_then(|ability| ability.flags.get("cantsuppress"))
            .map(|v| *v != 0)
            .unwrap_or(false);

        (ability_id, cantsuppress)
    };

    // if (sourceAbility.flags['cantsuppress'] || sourceAbility.id === 'lingeringaroma')
    if source_ability_cantsuppress || source_ability_id.as_str() == "lingeringaroma" {
        return EventResult::Continue;
    }

    // if (this.checkMoveMakesContact(move, source, target, !source.isAlly(target)))
    let is_ally = battle.is_ally(source_pos, target_pos);
    // IMPORTANT: Use the ActiveMove directly to get the correct flags (including inherited flags for G-Max moves)
    let makes_contact = battle.check_move_makes_contact_with_active_move(active_move, source_pos, target_pos, !is_ally);

    if makes_contact {
        // const oldAbility = source.setAbility('lingeringaroma', target);
        let old_ability = Pokemon::set_ability(
            battle,
            source_pos,
            ID::from("lingeringaroma"),
            Some(target_pos),
            None,
            false,
            false,
        );

        // if (oldAbility)
        // JS: setAbility logs the -activate itself (mummy/lingeringaroma case).
        let _ = old_ability;
    }

    EventResult::Continue
}

