use crate::*;
use crate::event::EventResult;
use crate::battle::{Effect, EffectType};

impl Battle {

    /// Helper to create an Effect from an effect string
    /// Determines the effect type by looking it up in the dex
    fn create_effect_from_str(&self, effect_str: &str) -> Effect {
        let id = ID::new(effect_str);
        let effect_type_str = self.get_effect_type(&id);

        let effect_type = match effect_type_str {
            "Ability" => EffectType::Ability,
            "Item" => EffectType::Item,
            "Move" => EffectType::Move,
            "Status" => EffectType::Status,
            "Weather" => EffectType::Weather,
            "Terrain" => EffectType::Terrain,
            "SideCondition" => EffectType::SideCondition,
            "SlotCondition" => EffectType::SlotCondition,
            "FieldCondition" => EffectType::FieldCondition,
            _ => EffectType::Condition, // Default to Condition for unknown types
        };

        Effect::new(id, effect_type)
    }

    /// Apply stat boosts to a Pokemon
    /// Equivalent to battle.ts boost() (battle.ts:1974-2043)
    ///
    //
    // 	boost(
    // 		boost: SparseBoostsTable, target: Pokemon | null = null, source: Pokemon | null = null,
    // 		effect: Effect | null = null, isSecondary = false, isSelf = false
    // 	) {
    // 		if (this.event) {
    // 			target ||= this.event.target;
    // 			source ||= this.event.source;
    // 			effect ||= this.effect;
    // 		}
    // 		if (!target?.hp) return 0;
    // 		if (!target.isActive) return false;
    // 		if (this.gen > 5 && !target.side.foePokemonLeft()) return false;
    // 		boost = this.runEvent('ChangeBoost', target, source, effect, { ...boost });
    // 		boost = target.getCappedBoost(boost);
    // 		boost = this.runEvent('TryBoost', target, source, effect, { ...boost });
    // 		let success = null;
    // 		let boosted = isSecondary;
    // 		let boostName: BoostID;
    // 		for (boostName in boost) {
    // 			const currentBoost: SparseBoostsTable = {
    // 				[boostName]: boost[boostName],
    // 			};
    // 			let boostBy = target.boostBy(currentBoost);
    // 			let msg = '-boost';
    // 			if (boost[boostName]! < 0 || target.boosts[boostName] === -6) {
    // 				msg = '-unboost';
    // 				boostBy = -boostBy;
    // 			}
    // 			if (boostBy) {
    // 				success = true;
    // 				switch (effect?.id) {
    // 				case 'bellydrum': case 'angerpoint':
    // 					this.add('-setboost', target, 'atk', target.boosts['atk'], '[from] ' + effect.fullname);
    // 					break;
    // 				case 'bellydrum2':
    // 					this.add(msg, target, boostName, boostBy, '[silent]');
    // 					this.hint("In Gen 2, Belly Drum boosts by 2 when it fails.");
    // 					break;
    // 				case 'zpower':
    // 					this.add(msg, target, boostName, boostBy, '[zeffect]');
    // 					break;
    // 				default:
    // 					if (!effect) break;
    // 					if (effect.effectType === 'Move') {
    // 						this.add(msg, target, boostName, boostBy);
    // 					} else if (effect.effectType === 'Item') {
    // 						this.add(msg, target, boostName, boostBy, '[from] item: ' + effect.name);
    // 					} else {
    // 						if (effect.effectType === 'Ability' && !boosted) {
    // 							this.add('-ability', target, effect.name, 'boost');
    // 							boosted = true;
    // 						}
    // 						this.add(msg, target, boostName, boostBy);
    // 					}
    // 					break;
    // 				}
    // 				this.runEvent('AfterEachBoost', target, source, effect, currentBoost);
    // 			} else if (effect?.effectType === 'Ability') {
    // 				if (isSecondary || isSelf) this.add(msg, target, boostName, boostBy);
    // 			} else if (!isSecondary && !isSelf) {
    // 				this.add(msg, target, boostName, boostBy);
    // 			}
    // 		}
    // 		this.runEvent('AfterBoost', target, source, effect, boost);
    // 		if (success) {
    // 			if (Object.values(boost).some(x => x > 0)) target.statsRaisedThisTurn = true;
    // 			if (Object.values(boost).some(x => x < 0)) target.statsLoweredThisTurn = true;
    // 		}
    // 		return success;
    // 	}
    //
    /// JS boost() returns false (early exit), null (nothing changed) or true.
    pub fn boost(
        &mut self,
        boosts: &[(&str, i8)],
        target: (usize, usize),
        source: Option<(usize, usize)>,
        effect: Option<&str>,
        is_secondary: bool,
        is_self: bool,
    ) -> bool {
        self.boost_ex(boosts, target, source, effect, is_secondary, is_self).unwrap_or(false)
    }

    pub fn boost_ex(
        &mut self,
        boosts: &[(&str, i8)],
        target: (usize, usize),
        source: Option<(usize, usize)>,
        effect: Option<&str>,
        is_secondary: bool,
        is_self: bool,
    ) -> Option<bool> {
        // JS: if (this.event) { target ||= event.target; source ||= event.source; effect ||= this.effect; }
        let mut source = source;
        let effect_obj: Option<Effect> = if let Some(e) = effect {
            Some(self.create_effect_from_str(e))
        } else if self.event.is_some() {
            self.effect.clone()
        } else {
            None
        };
        if source.is_none() {
            if let Some(ev) = &self.event { source = ev.source; }
        }
        let (ts, ti) = target;
        {
            let Some(p) = self.sides.get(ts).and_then(|s| s.pokemon.get(ti)) else { return Some(false) };
            if p.hp == 0 || !p.is_active { return Some(false); }
        }
        if self.gen > 5 {
            let foe_left: usize = self.sides.iter().enumerate().filter(|(i, _)| *i != ts).map(|(_, s)| s.pokemon_left).sum();
            if foe_left == 0 { return Some(false); }
        }

        const NAMES: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];
        let idx = |n: &str| NAMES.iter().position(|x| *x == n);
        // Input key order (JS object insertion order)
        let mut key_order: Vec<usize> = Vec::new();
        let mut boost_table = crate::dex_data::BoostsTable::new();
        for (stat, value) in boosts.iter() {
            if let Some(i) = idx(stat) {
                boost_table.set_index(i, *value);
                boost_table.push_order(i);
                if !key_order.contains(&i) { key_order.push(i); }
            }
        }

        // JS: boost = this.runEvent('ChangeBoost', ...)
        let changed = match self.run_event(
            "ChangeBoost", Some(crate::event::EventTarget::Pokemon(target)), source, effect_obj.as_ref(),
            EventResult::Boost(boost_table.clone()), false, false,
        ) {
            EventResult::Boost(b) => b,
            _ => boost_table.clone(),
        };
        let get = |t: &crate::dex_data::BoostsTable, i: usize| -> i8 {
            match i { 0 => t.atk, 1 => t.def, 2 => t.spa, 3 => t.spd, 4 => t.spe, 5 => t.accuracy, _ => t.evasion }
        };
        // JS: boost = target.getCappedBoost(boost); (zero deltas dropped, capped-to-zero kept)
        let mut capped = crate::dex_data::BoostsTable::new();
        capped.order = boost_table.order;
        let mut present = [false; 7];
        {
            let p = &self.sides[ts].pokemon[ti];
            for i in 0..7 {
                let delta = get(&changed, i) as i32;
                if delta == 0 { continue; }
                let cur = get(&p.boosts, i) as i32;
                let c = (cur + delta).clamp(-6, 6) - cur;
                capped.set_index(i, c as i8);
                present[i] = true;
                if !key_order.contains(&i) { key_order.push(i); }
            }
        }
        // JS: boost = this.runEvent('TryBoost', ...)
        let tried = match self.run_event(
            "TryBoost", Some(crate::event::EventTarget::Pokemon(target)), source, effect_obj.as_ref(),
            EventResult::Boost(capped.clone()), false, false,
        ) {
            EventResult::Boost(b) => b,
            EventResult::Null => return None,
            _ => capped.clone(),
        };
        for i in 0..7 {
            if get(&tried, i) != 0 && !present[i] { present[i] = true; if !key_order.contains(&i) { key_order.push(i); } }
            // a key deleted by a TryBoost handler (set to 0 from a non-zero capped value)
            if present[i] && get(&tried, i) == 0 && get(&capped, i) != 0 { present[i] = false; }
        }

        let ident = self.sides[ts].pokemon[ti].to_string();
        let eff_type = effect_obj.as_ref().map(|e| e.effect_type);
        let eff_id = effect_obj.as_ref().map(|e| e.id.as_str().to_string()).unwrap_or_default();
        let eff_name = effect_obj.as_ref().map(|e| self.effect_name(e)).unwrap_or_default();
        let eff_full = effect_obj.as_ref().map(|e| self.effect_fullname(e)).unwrap_or_default();

        let mut success = false;
        let mut boosted = is_secondary;
        for &i in key_order.iter() {
            if !present[i] { continue; }
            let stat = NAMES[i];
            let amount = get(&tried, i);
            let (mut boost_by, now) = {
                let p = &mut self.sides[ts].pokemon[ti];
                let cur = get(&p.boosts, i);
                let nv = (cur as i32 + amount as i32).clamp(-6, 6) as i8;
                p.boosts.set_index(i, nv);
                (nv - cur, nv)
            };
            let mut msg = "-boost";
            if amount < 0 || now == -6 {
                msg = "-unboost";
                boost_by = -boost_by;
            }
            let by = boost_by.to_string();
            if boost_by != 0 {
                success = true;
                match eff_id.as_str() {
                    "bellydrum" | "angerpoint" => {
                        let atk = self.sides[ts].pokemon[ti].boosts.atk.to_string();
                        self.add("-setboost", &[ident.as_str().into(), "atk".into(), atk.into(), format!("[from] {}", eff_full).into()]);
                    }
                    "zpower" => {
                        self.add(msg, &[ident.as_str().into(), stat.into(), by.as_str().into(), "[zeffect]".into()]);
                    }
                    _ => match eff_type {
                        // JS: this.event/this.effect are never null (top level is {id: ''}), so a
                        // boost without an effect still logs a plain message.
                        None => {
                            self.add(msg, &[ident.as_str().into(), stat.into(), by.as_str().into()]);
                        }
                        Some(EffectType::Move) | Some(EffectType::MoveSelf) | Some(EffectType::ZMove) => {
                            self.add(msg, &[ident.as_str().into(), stat.into(), by.as_str().into()]);
                        }
                        Some(EffectType::Item) => {
                            self.add(msg, &[ident.as_str().into(), stat.into(), by.as_str().into(), format!("[from] item: {}", eff_name).into()]);
                        }
                        Some(t) => {
                            if t == EffectType::Ability && !boosted {
                                self.add("-ability", &[ident.as_str().into(), eff_name.as_str().into(), "boost".into()]);
                                boosted = true;
                            }
                            self.add(msg, &[ident.as_str().into(), stat.into(), by.as_str().into()]);
                        }
                    },
                }
                let mut current = crate::dex_data::BoostsTable::new();
                current.set_index(i, amount);
                self.run_event("AfterEachBoost", Some(crate::event::EventTarget::Pokemon(target)), source, effect_obj.as_ref(), EventResult::Boost(current), false, false);
            } else if eff_type == Some(EffectType::Ability) {
                if is_secondary || is_self {
                    self.add(msg, &[ident.as_str().into(), stat.into(), by.as_str().into()]);
                }
            } else if !is_secondary && !is_self {
                self.add(msg, &[ident.as_str().into(), stat.into(), by.as_str().into()]);
            }
        }
        self.run_event("AfterBoost", Some(crate::event::EventTarget::Pokemon(target)), source, effect_obj.as_ref(), EventResult::Boost(tried.clone()), false, false);
        if success {
            let raised = (0..7).any(|i| present[i] && get(&tried, i) > 0);
            let lowered = (0..7).any(|i| present[i] && get(&tried, i) < 0);
            if let Some(p) = self.sides.get_mut(ts).and_then(|s| s.pokemon.get_mut(ti)) {
                if raised { p.stats_raised_this_turn = true; }
                if lowered { p.stats_lowered_this_turn = true; }
            }
        }
        if success { Some(true) } else { None }
    }
}
