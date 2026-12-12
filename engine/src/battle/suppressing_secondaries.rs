use crate::*;

impl Battle {
    // suppressingSecondaries() {
    //     return this.activeMove?.hasSheerForce && this.activePokemon?.hasAbility('sheerforce');
    // }
    pub fn suppressing_secondaries(&self) -> bool {
        let sf = match &self.active_move {
            Some(m) => m.borrow().has_sheer_force,
            None => return false,
        };
        if !sf {
            return false;
        }
        match self.active_pokemon {
            Some(pos) => self.pokemon_at(pos.0, pos.1).map_or(false, |p| p.has_ability(self, &["sheerforce"])),
            None => false,
        }
    }
}
