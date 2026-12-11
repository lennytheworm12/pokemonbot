//! BattleActions::terastallize - Handle Terastallization
//!
//! 1:1 port of terastallize from battle-actions.ts

// JS Source:
// 	terastallize(pokemon: Pokemon) {
// 		if (pokemon.species.baseSpecies === 'Ogerpon' && !['Fire', 'Grass', 'Rock', 'Water'].includes(pokemon.teraType) &&
// 			(!pokemon.illusion || pokemon.illusion.species.baseSpecies === 'Ogerpon')) {
// 			this.battle.hint("If Ogerpon Terastallizes into a type other than Fire, Grass, Rock, or Water, the game softlocks.");
// 			return;
// 		}
//
// 		if (pokemon.illusion && ['Ogerpon', 'Terapagos'].includes(pokemon.illusion.species.baseSpecies)) {
// 			this.battle.singleEvent('End', this.dex.abilities.get('Illusion'), pokemon.abilityState, pokemon);
// 		}
//
// 		const type = pokemon.teraType;
// 		this.battle.add('-terastallize', pokemon, type);
// 		pokemon.terastallized = type;
// 		for (const ally of pokemon.side.pokemon) {
// 			ally.canTerastallize = null;
// 		}
// 		pokemon.addedType = '';
// 		pokemon.knownType = true;
// 		pokemon.apparentType = type;
// 		if (pokemon.species.baseSpecies === 'Ogerpon') {
// 			let ogerponSpecies = toID(pokemon.species.battleOnly || pokemon.species.id);
// 			ogerponSpecies += ogerponSpecies === 'ogerpon' ? 'tealtera' : 'tera';
// 			pokemon.formeChange(ogerponSpecies, null, true);
// 		}
// 		if (pokemon.species.name === 'Terapagos-Terastal') {
// 			pokemon.formeChange('Terapagos-Stellar', null, true);
// 		}
// 		if (pokemon.species.baseSpecies === 'Morpeko' && !pokemon.transformed &&
// 			pokemon.baseSpecies.id !== pokemon.species.id
// 		) {
// 			pokemon.formeRegression = true;
// 			pokemon.baseSpecies = pokemon.species;
// 			pokemon.details = pokemon.getUpdatedDetails();
// 		}
// 		this.battle.runEvent('AfterTerastallization', pokemon);
// 	}

use crate::*;
use crate::event::EventResult;

/// Handle Terastallization
/// Equivalent to terastallize() in battle-actions.ts
///
/// JavaScript signature:
/// terastallize(pokemon: Pokemon)
pub fn terastallize(
    battle: &mut Battle,
    pokemon_pos: (usize, usize),
) {
    let (side_index, _) = pokemon_pos;
    // species.baseSpecies / species.name / species.battleOnly of the current species
    let species_info = |battle: &Battle, pos: (usize, usize)| {
        let p = &battle.sides[pos.0].pokemon[pos.1];
        let sp = battle.dex.species().get_by_id(&p.species_id);
        let name = sp.map(|s| s.name.clone()).unwrap_or_default();
        let base = sp.and_then(|s| s.base_species.clone()).unwrap_or_else(|| name.clone());
        let battle_only = sp.and_then(|s| match &s.battle_only {
            crate::dex::StringOrVec::Single(x) if !x.is_empty() => Some(x.clone()),
            crate::dex::StringOrVec::Multiple(v) if !v.is_empty() => Some(v[0].clone()),
            _ => None,
        });
        (name, base, battle_only, p.species_id.clone())
    };
    let (_, base, _, _) = species_info(battle, pokemon_pos);
    let tera_type = battle.sides[pokemon_pos.0].pokemon[pokemon_pos.1].tera_type.clone().unwrap_or_default();
    let illusion = battle.sides[pokemon_pos.0].pokemon[pokemon_pos.1].illusion;
    let illusion_base = illusion.map(|i| species_info(battle, (side_index, i)).1);

    if base == "Ogerpon" && !["Fire", "Grass", "Rock", "Water"].contains(&tera_type.as_str())
        && (illusion.is_none() || illusion_base.as_deref() == Some("Ogerpon")) {
        battle.hint("If Ogerpon Terastallizes into a type other than Fire, Grass, Rock, or Water, the game crashes.", false, Some(SideID::parse(&format!("p{}", side_index + 1)).unwrap()));
        return;
    }
    if matches!(illusion_base.as_deref(), Some("Ogerpon") | Some("Terapagos")) {
        let illusion_effect = battle.make_ability_effect(&ID::new("illusion"));
        battle.single_event("End", &illusion_effect, None, Some(pokemon_pos), None, None, None);
    }
    let ident = battle.ident(pokemon_pos);
    battle.add("-terastallize", &[ident.into(), tera_type.clone().into()]);
    battle.sides[pokemon_pos.0].pokemon[pokemon_pos.1].terastallized = Some(tera_type.clone());
    for p in battle.sides[side_index].pokemon.iter_mut() {
        p.can_terastallize = None;
    }
    {
        let p = &mut battle.sides[pokemon_pos.0].pokemon[pokemon_pos.1];
        p.added_type = String::new();
        p.known_type = true;
        p.apparent_type = tera_type.clone();
    }
    let (_, base, battle_only, species_id) = species_info(battle, pokemon_pos);
    if base == "Ogerpon" {
        let mut forme = battle_only.map(|b| crate::dex_data::to_id(&b).as_str().to_string()).unwrap_or_else(|| species_id.as_str().to_string());
        forme.push_str(if forme == "ogerpon" { "tealtera" } else { "tera" });
        Pokemon::forme_change(battle, pokemon_pos, ID::new(&forme), None, true, "0", None);
    }
    let (name, base, _, species_id) = species_info(battle, pokemon_pos);
    if name == "Terapagos-Terastal" {
        Pokemon::forme_change(battle, pokemon_pos, ID::new("terapagosstellar"), None, true, "0", None);
    }
    let _ = name;
    {
        let p = &mut battle.sides[pokemon_pos.0].pokemon[pokemon_pos.1];
        if base == "Morpeko" && !p.transformed && p.base_species != species_id {
            p.forme_regression = true;
            p.base_species = p.species_id.clone();
            p.details = p.get_updated_details();
        }
    }
    battle.run_event("AfterTerastallization", Some(crate::event::EventTarget::Pokemon(pokemon_pos)), None, None, EventResult::Continue, false, false);
}
