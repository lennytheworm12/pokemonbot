use crate::*;
use crate::event::EventResult;

// applyRecoilDamage(damageDealt, move, pokemon) {
//     let recoilDamage = null;
//     if (move.struggleRecoil) recoilDamage = clampIntRange(Math.round(pokemon.baseMaxhp / 4), 1);
//     else if (move.mindBlownRecoil || move.chloroblastRecoil) recoilDamage = Math.round(pokemon.maxhp / 2);
//     else if (move.recoil) recoilDamage = clampIntRange(Math.round(damageDealt * move.recoil[0] / move.recoil[1]), 1);
//     else return null;
//     const hpBeforeRecoil = pokemon.hp;
//     if (move.struggleRecoil) this.battle.directDamage(recoilDamage, pokemon, pokemon, { id: 'strugglerecoil' });
//     else {
//         const effect = move.mindBlownRecoil ? this.dex.conditions.get(move.name) : 'recoil';
//         this.battle.damage(recoilDamage, pokemon, pokemon, effect);
//     }
//     this.battle.runEvent('EmergencyExit', pokemon, pokemon, undefined, hpBeforeRecoil);
//     return recoilDamage;
// }
pub fn apply_recoil_damage(
    battle: &mut Battle,
    damage_dealt: i32,
    active_move: &crate::battle_actions::ActiveMove,
    pokemon_pos: (usize, usize),
) -> Option<i32> {
    let (hp, maxhp, base_maxhp) = {
        let p = battle.pokemon_at(pokemon_pos.0, pokemon_pos.1)?;
        (p.hp, p.maxhp, p.base_maxhp)
    };
    let chloroblast = active_move.id.as_str() == "chloroblast";
    let recoil_damage = if active_move.struggle_recoil {
        ((base_maxhp as f64 / 4.0).round() as i32).max(1)
    } else if active_move.mindblown_recoil || chloroblast {
        (maxhp as f64 / 2.0).round() as i32
    } else if let Some((num, denom)) = active_move.recoil {
        ((damage_dealt as f64 * num as f64 / denom as f64).round() as i32).max(1)
    } else {
        return None;
    };
    let hp_before_recoil = hp;
    if active_move.struggle_recoil {
        let eff = battle.make_condition_effect(&ID::from("strugglerecoil"));
        battle.direct_damage(recoil_damage, Some(pokemon_pos), Some(pokemon_pos), Some(&eff));
    } else {
        let eff = if active_move.mindblown_recoil {
            battle.make_condition_effect(&active_move.id)
        } else {
            battle.make_condition_effect(&ID::from("recoil"))
        };
        battle.damage(recoil_damage, Some(pokemon_pos), Some(pokemon_pos), Some(&eff), false);
    }
    battle.run_event(
        "EmergencyExit",
        Some(crate::event::EventTarget::Pokemon(pokemon_pos)),
        Some(pokemon_pos),
        None,
        EventResult::Number(hp_before_recoil),
        false,
        false,
    );
    Some(recoil_damage)
}
