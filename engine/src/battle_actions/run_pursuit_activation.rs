use crate::*;
use crate::event::EventResult;

impl Battle {
    // runPursuitActivation(pokemon) {
    //     if (pokemon.skipPursuit) return;
    //     this.battle.runEvent('BeforeSwitchOut', pokemon);
    //     this.battle.clearActiveMove();
    //     if (this.battle.gen >= 5) this.battle.eachEvent('Update');
    //     if (pokemon.pursuitActivated) this.battle.resolveFaints({ checkWin: this.battle.gen >= 5 });
    //     if (pokemon.hp && !pokemon.switchFlag) {
    //         pokemon.pursuitActivated = false; pokemon.skipPursuit = false;
    //     } else {
    //         pokemon.skipPursuit = true;
    //     }
    // }
    // Pursuit is not in Gen 9, so pursuitActivated is always false here.
    pub fn run_pursuit_activation(&mut self, pos: (usize, usize)) {
        if self.sides[pos.0].pokemon[pos.1].skip_pursuit {
            return;
        }
        self.run_event("BeforeSwitchOut", Some(crate::event::EventTarget::Pokemon(pos)), None, None, EventResult::Continue, false, false);
        self.clear_active_move(false);
        if self.gen >= 5 {
            self.each_event("Update", None, None);
        }
        let p = &mut self.sides[pos.0].pokemon[pos.1];
        if p.hp > 0 && p.switch_flag.is_none() {
            p.skip_pursuit = false;
        } else {
            p.skip_pursuit = true;
        }
    }
}
