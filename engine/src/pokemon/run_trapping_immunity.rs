use crate::*;

impl Pokemon {
    // runTrappingImmunity(message = false) {
    //     if (this.battle.gen >= 6 && this.hasType('Ghost')) {
    //         if (message) this.battle.add('-immune', this);
    //         return false;
    //     }
    //     return true;
    // }
    pub fn run_trapping_immunity(battle: &mut Battle, pos: (usize, usize), message: bool) -> bool {
        let ghost = battle.pokemon_at(pos.0, pos.1).map_or(false, |p| p.has_type(battle, "Ghost"));
        if battle.gen >= 6 && ghost {
            if message {
                let ident = battle.ident(pos);
                battle.add("-immune", &[ident.as_str().into()]);
            }
            return false;
        }
        true
    }
}
