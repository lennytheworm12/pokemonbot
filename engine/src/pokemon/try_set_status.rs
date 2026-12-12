use crate::*;
use crate::battle::Effect;

impl Pokemon {

    /// Try to set status with immunity checks
    /// Equivalent to trySetStatus in pokemon.ts
    //
    // 	trySetStatus(status: string | Condition, source: Pokemon | null = null, sourceEffect: Effect | null = null) {
    // 		return this.setStatus(this.status || status, source, sourceEffect);
    // 	}
    //
    pub fn try_set_status(
        battle: &mut Battle,
        pokemon_pos: (usize, usize),
        status_id: ID,
        source_pos: Option<(usize, usize)>,
        source_effect: Option<&Effect>
    ) -> bool {
        // JS: return this.setStatus(this.status || status, source, sourceEffect);
        let current = match battle.pokemon_at(pokemon_pos.0, pokemon_pos.1) {
            Some(p) => p.status.clone(),
            None => return false,
        };
        let s = if current.is_empty() { status_id } else { current };
        Pokemon::set_status(battle, pokemon_pos, s, source_pos, source_effect, false)
    }
}
