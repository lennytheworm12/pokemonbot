use crate::*;

impl Pokemon {

    /// Get move request data for protocol
    /// Equivalent to getMoveRequestData in pokemon.ts
    //
    // 	getMoveRequestData() {
    // 		let lockedMove = this.maybeLocked ? null : this.getLockedMove();
    //
    // 		// Information should be restricted for the last active Pokémon
    // 		const isLastActive = this.isLastActive();
    // 		const canSwitchIn = this.battle.canSwitch(this.side) > 0;
    // 		let moves = this.getMoves(lockedMove, isLastActive);
    //
    // 		if (!moves.length) {
    // 			moves = [{ move: 'Struggle', id: 'struggle' as ID, target: 'randomNormal', disabled: false }];
    // 			lockedMove = 'struggle' as ID;
    // 		}
    //
    // 		const data: PokemonMoveRequestData = {
    // 			moves,
    // 		};
    //
    // 		if (isLastActive) {
    // 			this.maybeDisabled = this.maybeDisabled && !lockedMove;
    // 			this.maybeLocked = this.maybeLocked || this.maybeDisabled;
    // 			if (this.maybeDisabled) {
    // 				data.maybeDisabled = this.maybeDisabled;
    // 			}
    // 			if (this.maybeLocked) {
    // 				data.maybeLocked = this.maybeLocked;
    // 			}
    // 			if (canSwitchIn) {
    // 				if (this.trapped === true) {
    // 					data.trapped = true;
    // 				} else if (this.maybeTrapped) {
    // 					data.maybeTrapped = true;
    // 				}
    // 			}
    // 		} else {
    // 			this.maybeDisabled = false;
    // 			this.maybeLocked = false;
    // 			if (canSwitchIn) {
    // 				// Discovered by selecting a valid Pokémon as a switch target and cancelling.
    // 				if (this.trapped) data.trapped = true;
    // 			}
    // 			this.maybeTrapped = false;
    // 		}
    //
    // 		if (!lockedMove) {
    // 			if (this.canMegaEvo) data.canMegaEvo = true;
    // 			if (this.canMegaEvoX) data.canMegaEvoX = true;
    // 			if (this.canMegaEvoY) data.canMegaEvoY = true;
    // 			if (this.canUltraBurst) data.canUltraBurst = true;
    // 			const canZMove = this.battle.actions.canZMove(this);
    // 			if (canZMove) data.canZMove = canZMove;
    //
    // 			if (this.getDynamaxRequest()) data.canDynamax = true;
    // 			if (data.canDynamax || this.volatiles['dynamax']) data.maxMoves = this.getDynamaxRequest(true);
    // 			if (this.canTerastallize) data.canTerastallize = this.canTerastallize;
    // 		}
    //
    // 		return data;
    // 	}
    //
    pub fn get_move_request_data(
        battle: &mut Battle,
        pokemon_pos: (usize, usize),
    ) -> serde_json::Value {
        let (side_idx, poke_idx) = pokemon_pos;
        if battle.pokemon_at(side_idx, poke_idx).is_none() { return serde_json::Value::Null; }
        // JS: let lockedMove = this.getLockedMove(); const hardLocked = !!lockedMove;
        let mut locked_move: Option<ID> = Pokemon::get_locked_move(battle, pokemon_pos);
        let hard_locked = locked_move.is_some();
        if hard_locked {
            battle.sides[side_idx].pokemon[poke_idx].trapped = TrappedState::Visible;
        } else {
            // lockedMove = this.maybeLocked ? null : this.getSemiLockedMove(true);
            // SemiLockMove only has handlers in Gens 1-4.
            locked_move = None;
        }
        let is_last_active = Pokemon::is_last_active(battle, pokemon_pos);
        let can_switch_in = battle.can_switch(side_idx) > 0;
        let mut moves = {
            let trapped_before = battle.sides[side_idx].pokemon[poke_idx].trapped;
            let p = &mut battle.sides[side_idx].pokemon[poke_idx];
            let m = p.get_moves(locked_move.as_ref(), is_last_active);
            p.trapped = trapped_before;
            m
        };
        // JS: return [{ move: this.battle.dex.moves.get(lockedMove).name, id: lockedMove }];
        // get_moves has no dex access, so fix the name of a locked move not in a move slot here.
        if moves.len() == 1 && moves[0].get("pp").is_none() {
            if let Some(id) = moves[0].get("id").and_then(|v| v.as_str()).map(|s| s.to_string()) {
                if moves[0].get("move").and_then(|v| v.as_str()) == Some(id.as_str()) {
                    if let Some(md) = battle.dex.moves().get(id.as_str()) {
                        moves[0]["move"] = serde_json::Value::String(md.name.clone());
                    }
                }
            }
        }
        if moves.is_empty() {
            moves = vec![serde_json::json!({"move": "Struggle", "id": "struggle", "target": "randomNormal", "disabled": false})];
            locked_move = Some(ID::from("struggle"));
        }
        let mut data = serde_json::json!({ "moves": moves });
        {
            let p = &mut battle.sides[side_idx].pokemon[poke_idx];
            if hard_locked || !is_last_active {
                p.maybe_disabled = false;
                p.maybe_locked = Some(false);
                p.maybe_trapped = false;
                if (hard_locked || can_switch_in) && p.trapped.is_trapped() {
                    data["trapped"] = serde_json::json!(true);
                }
            } else {
                let ml = p.maybe_locked.unwrap_or(false) || p.maybe_disabled;
                p.maybe_locked = Some(ml);
                if p.maybe_disabled { data["maybeDisabled"] = serde_json::json!(true); }
                if ml { data["maybeLocked"] = serde_json::json!(true); }
                if can_switch_in {
                    if p.trapped == TrappedState::Visible {
                        data["trapped"] = serde_json::json!(true);
                    } else if p.maybe_trapped {
                        data["maybeTrapped"] = serde_json::json!(true);
                    }
                }
            }
        }
        if locked_move.is_none() {
            let (cme, cmx, cmy, cub, ctera, dyn_vol) = {
                let p = &battle.sides[side_idx].pokemon[poke_idx];
                (p.can_mega_evo.clone(), p.can_mega_evo_x.clone(), p.can_mega_evo_y.clone(), p.can_ultra_burst.clone(), p.can_terastallize.clone().filter(|t| t != "false"), p.has_volatile(&ID::from("dynamax")))
            };
            if cme.is_some() { data["canMegaEvo"] = serde_json::json!(true); }
            if cmx.is_some() { data["canMegaEvoX"] = serde_json::json!(true); }
            if cmy.is_some() { data["canMegaEvoY"] = serde_json::json!(true); }
            if cub.is_some() { data["canUltraBurst"] = serde_json::json!(true); }
            if let Some(z) = crate::battle_actions::can_z_move(battle, side_idx, poke_idx) {
                data["canZMove"] = serde_json::to_value(z).unwrap();
            }
            let dynamax_request = battle.sides[side_idx].pokemon[poke_idx].get_dynamax_request(false);
            if dynamax_request.is_some() { data["canDynamax"] = serde_json::json!(true); }
            if dynamax_request.is_some() || dyn_vol {
                if let Some(mm) = battle.sides[side_idx].pokemon[poke_idx].get_dynamax_request(true) { data["maxMoves"] = mm; }
            }
            if let Some(t) = ctera {
                if t != "false" { data["canTerastallize"] = serde_json::json!(t); }
            }
        }
        data
    }
}
