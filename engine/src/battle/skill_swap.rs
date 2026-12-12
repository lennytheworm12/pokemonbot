use crate::*;
use crate::event::EventResult;
use crate::event_system::EffectState;

impl Battle {
    /// JS Battle.skillSwap(source, target) (sim/battle.ts)
    pub fn skill_swap(&mut self, source: (usize, usize), target: (usize, usize)) -> EventResult {
        let (s_fainted, s_dmax, s_ab) = {
            let p = &self.sides[source.0].pokemon[source.1];
            (p.fainted, p.has_volatile(&ID::new("dynamax")), p.ability.clone())
        };
        let (t_fainted, t_dmax, t_ab) = {
            let p = &self.sides[target.0].pokemon[target.1];
            (p.fainted, p.has_volatile(&ID::new("dynamax")), p.ability.clone())
        };
        if s_fainted || t_fainted {
            return EventResult::Boolean(false);
        }
        if s_dmax || t_dmax {
            return EventResult::Boolean(false);
        }
        let flag = |b: &Battle, id: &ID, f: &str| -> bool {
            b.dex.abilities().get(id.as_str()).map_or(false, |a| a.flags.get(f).copied().unwrap_or(0) != 0)
        };
        if flag(self, &s_ab, "failskillswap") || flag(self, &t_ab, "failskillswap") {
            return EventResult::Boolean(false);
        }
        if self.gen <= 5 && s_ab == t_ab {
            return EventResult::Boolean(false);
        }
        let source_effect = self.make_condition_effect(&ID::new("skillswap"));
        let r = self.run_event("SetAbility", Some(crate::event::EventTarget::Pokemon(target)), Some(source), Some(&source_effect), EventResult::Continue, false, false);
        if matches!(r, EventResult::Number(0) | EventResult::Null | EventResult::Boolean(false)) {
            return if matches!(r, EventResult::Null) { EventResult::Null } else { EventResult::Boolean(false) };
        }
        let r = self.run_event("SetAbility", Some(crate::event::EventTarget::Pokemon(source)), Some(source), Some(&source_effect), EventResult::Continue, false, false);
        if matches!(r, EventResult::Number(0) | EventResult::Null | EventResult::Boolean(false)) {
            return if matches!(r, EventResult::Null) { EventResult::Null } else { EventResult::Boolean(false) };
        }
        let name = |b: &Battle, id: &ID| -> String {
            b.dex.abilities().get(id.as_str()).map(|a| a.name.clone()).unwrap_or_else(|| id.to_string())
        };
        let s_ident = self.sides[source.0].pokemon[source.1].to_string();
        let t_ident = self.sides[target.0].pokemon[target.1].to_string();
        let allies = self.is_ally(source, target);
        if self.gen <= 4 || allies {
            self.add("-activate", &[s_ident.as_str().into(), "Skill Swap".into(), "".into(), "".into(), format!("[of] {}", t_ident).into()]);
            if self.gen > 4 {
                self.hint("Skill Swap does not announce the abilities of the Pokémon when used between allies.", false, None);
            }
        } else {
            let tn = name(self, &t_ab);
            let sn = name(self, &s_ab);
            self.add("-activate", &[s_ident.as_str().into(), "Skill Swap".into(), tn.into(), sn.into(), format!("[of] {}", t_ident).into()]);
        }
        let s_eff = self.make_ability_effect(&s_ab);
        let t_eff = self.make_ability_effect(&t_ab);
        self.single_event("End", &s_eff, None, Some(source), None, None, None);
        self.single_event("End", &t_eff, None, Some(target), None, None, None);
        let mut st = EffectState::new(t_ab.clone());
        st.target = Some(source);
        let st = self.init_effect_state(st, None);
        let mut tt = EffectState::new(s_ab.clone());
        tt.target = Some(target);
        let tt = self.init_effect_state(tt, None);
        {
            let p = &mut self.sides[source.0].pokemon[source.1];
            p.ability = t_ab.clone();
            p.ability_state = st;
            p.volatile_staleness = None;
        }
        {
            let p = &mut self.sides[target.0].pokemon[target.1];
            p.ability = s_ab.clone();
            p.ability_state = tt;
            if !allies {
                p.volatile_staleness = Some("external".to_string());
            }
        }
        if self.gen > 3 {
            self.single_event("Start", &s_eff, None, Some(target), None, None, None);
            self.single_event("Start", &t_eff, None, Some(source), None, None, None);
        }
        EventResult::Continue
    }
}
