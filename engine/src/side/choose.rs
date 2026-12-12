//! Side#choose and the parts of chooseMove / chooseSwitch / chooseTeam that parse and validate
//! a player's choice string, ported from sim/side.ts so that the same strings are accepted or
//! rejected (with the same error text) as in Showdown.

use crate::side::*;
use crate::Battle;
use crate::dex_data::ID;
use crate::pokemon::Pokemon;

fn to_id(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect()
}

impl Side {
    /// Side#emitChoiceError: records the error and sends `|error|[Invalid choice] ...`.
    pub fn choice_error(&mut self, battle: &Battle, message: &str) -> bool {
        self.choice.error = message.to_string();
        if let Some(send) = &battle.send {
            send("sideupdate", &format!("{}\n|error|[Invalid choice] {}", self.id.to_str(), message));
        }
        false
    }

    /// emitChoiceError with an update that changed the request: `[Unavailable choice]`, then the
    /// updated request is re-sent with `update: true`.
    pub fn choice_error_unavailable(&mut self, battle: &Battle, message: &str, pokemon_position: usize, mutate: impl FnOnce(&mut serde_json::Value) -> bool) -> bool {
        self.choice.error = message.to_string();
        let mut updated = false;
        let mut req_json = self.active_request_json.clone();
        if let Some(req) = req_json.as_mut() {
            if let Some(active) = req.get_mut("active").and_then(|a| a.get_mut(pokemon_position)) {
                updated = mutate(active);
            }
        }
        let kind = if updated { "Unavailable" } else { "Invalid" };
        if let Some(send) = &battle.send {
            send("sideupdate", &format!("{}\n|error|[{} choice] {}", self.id.to_str(), kind, message));
        }
        if updated {
            if let Some(mut req) = req_json {
                req["update"] = serde_json::Value::Bool(true);
                if let Some(send) = &battle.send {
                    send("sideupdate", &format!("{}\n|request|{}", self.id.to_str(), serde_json::to_string(&req).unwrap_or_default()));
                }
                self.active_request_json = Some(req);
            }
        }
        false
    }

    pub fn choose(&mut self, battle: &mut Battle, input: &str) -> Result<bool, String> {
        if matches!(self.request_state, RequestState::None) {
            let msg = if battle.ended { "Can't do anything: The game is over" } else { "Can't do anything: It's not your turn" };
            return Ok(self.choice_error(battle, msg));
        }
        if self.choice.cant_undo {
            return Ok(self.choice_error(battle, "Can't undo: A trapping/disabling effect would cause undo to leak information"));
        }
        self.clear_choice(battle.request_state);

        let choice_strings: Vec<&str> = if input.starts_with("team ") { vec![input] } else { input.split(',').collect() };
        if choice_strings.len() > self.active.len() {
            let game_type = match battle.game_type {
                crate::dex_data::GameType::Doubles => "doubles",
                crate::dex_data::GameType::Triples => "triples",
                crate::dex_data::GameType::Multi => "multi",
                crate::dex_data::GameType::FreeForAll => "freeforall",
                _ => "singles",
            };
            let msg = format!("Can't make choices: You sent choices for {} Pokémon, but this is a {} game!", choice_strings.len(), game_type);
            return Ok(self.choice_error(battle, &msg));
        }

        for choice_string in choice_strings {
            let cs = choice_string.trim();
            let (mut choice_type, mut data) = match cs.find(' ') {
                Some(i) => (&cs[..i], cs[i + 1..].trim().to_string()),
                None => (cs, String::new()),
            };
            if choice_type == "testfight" {
                choice_type = "move";
                data = "testfight".to_string();
            }
            match choice_type {
                "move" => {
                    let original = data.clone();
                    let mut target_loc: Option<i8> = None;
                    let mut event = "";
                    loop {
                        let bytes = data.as_bytes();
                        let n = bytes.len();
                        let ends_with_target = n >= 2
                            && (b'1'..=b'3').contains(&bytes[n - 1])
                            && (bytes[n - 2] == b' ' || ((bytes[n - 2] == b'-' || bytes[n - 2] == b'+') && n >= 3 && bytes[n - 3] == b' '))
                            && to_id(&data) != "conversion2";
                        if ends_with_target {
                            if target_loc.is_some() {
                                return Ok(self.choice_error(battle, &format!("Conflicting arguments for \"move\": {}", original)));
                            }
                            // JS: parseInt(data.slice(-2)); data = data.slice(0, -2).trim()
                            let tail = &data[n - 2..];
                            target_loc = Some(tail.trim().parse::<i8>().unwrap_or(0));
                            data = data[..n - 2].trim().to_string();
                            continue;
                        }
                        let mut matched = None;
                        for (suffix, ev) in [(" mega", "mega"), (" megax", "megax"), (" megay", "megay"), (" zmove", "zmove"),
                            (" ultra", "ultra"), (" dynamax", "dynamax"), (" gigantamax", "dynamax"), (" max", "dynamax"),
                            (" terastal", "terastallize"), (" terastallize", "terastallize")] {
                            if data.ends_with(suffix) {
                                matched = Some((suffix.len(), ev));
                                break;
                            }
                        }
                        match matched {
                            Some((len, ev)) => {
                                if !event.is_empty() {
                                    return Ok(self.choice_error(battle, &format!("Conflicting arguments for \"move\": {}", original)));
                                }
                                event = ev;
                                let keep = data.len() - len;
                                data.truncate(keep);
                            }
                            None => break,
                        }
                    }
                    if !self.choose_move_text(battle, &data, target_loc.unwrap_or(0), event) {
                        return Ok(false);
                    }
                }
                "switch" => {
                    if !self.choose_switch_text(battle, &data) {
                        return Ok(false);
                    }
                }
                "shift" => {
                    if !data.is_empty() {
                        return Ok(self.choice_error(battle, &format!("Unrecognized data after \"shift\": {}", data)));
                    }
                    if let Err(e) = self.choose_shift() {
                        return Ok(self.choice_error(battle, &e));
                    }
                }
                "team" => {
                    if !self.choose_team_text(battle, &data) {
                        return Ok(false);
                    }
                }
                "pass" | "skip" => {
                    if !data.is_empty() {
                        return Ok(self.choice_error(battle, &format!("Unrecognized data after \"pass\": {}", data)));
                    }
                    if !self.choose_pass() {
                        return Ok(false);
                    }
                }
                "auto" | "default" => {
                    if !self.auto_choose(battle) {
                        return Ok(false);
                    }
                }
                _ => {
                    self.choice_error(battle, &format!("Unrecognized choice: {}", choice_string));
                }
            }
        }
        Ok(self.choice.error.is_empty())
    }

    /// Side#chooseMove (singles/doubles subset used in Gen 9: no Z-moves, Mega or Dynamax there).
    pub fn choose_move_text(&mut self, battle: &mut Battle, move_text: &str, target_loc: i8, event: &str) -> bool {
        if self.request_state != RequestState::Move {
            let rs = self.request_state_str();
            return self.choice_error(battle, &format!("Can't move: You need a {} response", rs));
        }
        let index = self.get_choice_index(false);
        if index >= self.active.len() {
            return self.choice_error(battle, "Can't move: You sent more choices than unfainted Pokémon.");
        }
        let poke_idx = match self.active[index] { Some(i) => i, None => return self.choice_error(battle, "Can't move: no active Pokémon") };
        let pos = (self.n, poke_idx);
        let auto_choose = move_text.is_empty();
        let name = self.pokemon[poke_idx].name.clone();

        // Parse moveText (name or index) against the move request.
        let request = Pokemon::get_move_request_data(battle, pos);
        let req_moves: Vec<serde_json::Value> = request.get("moves").and_then(|m| m.as_array()).cloned().unwrap_or_default();
        let mut move_slot: Option<usize> = None;
        let mut moveid = String::new();
        let mut target_type = String::new();
        let text = if auto_choose { "1".to_string() } else { move_text.to_string() };
        if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) {
            let move_index = text.parse::<i64>().unwrap_or(0) - 1;
            if move_index < 0 || move_index as usize >= req_moves.len() {
                return self.choice_error(battle, &format!("Can't move: Your {} doesn't have a move {}", name, move_index + 1));
            }
            let m = &req_moves[move_index as usize];
            move_slot = Some(move_index as usize);
            moveid = m.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
            target_type = m.get("target").and_then(|v| v.as_str()).unwrap_or("").to_string();
        } else {
            moveid = to_id(&text);
            if moveid.starts_with("hiddenpower") {
                moveid = "hiddenpower".to_string();
            }
            for (i, m) in req_moves.iter().enumerate() {
                if m.get("id").and_then(|v| v.as_str()) != Some(moveid.as_str()) {
                    continue;
                }
                move_slot = Some(i);
                target_type = m.get("target").and_then(|v| v.as_str()).unwrap_or("normal").to_string();
                break;
            }
            if target_type.is_empty() && moveid != "testfight" {
                return self.choice_error(battle, &format!("Can't move: Your {} doesn't have a move matching {}", name, moveid));
            }
        }
        let _ = (move_slot, target_type);

        let moves = self.pokemon[poke_idx].get_moves(None, false);
        if auto_choose {
            for (i, m) in req_moves.iter().enumerate() {
                if m.get("disabled").map_or(false, |d| d.as_bool().unwrap_or(true)) {
                    continue;
                }
                let mid = m.get("id").and_then(|v| v.as_str()).unwrap_or("");
                if i < moves.len() && moves[i].get("id").and_then(|v| v.as_str()) == Some(mid)
                    && moves[i].get("disabled").map_or(false, |d| d.as_bool().unwrap_or(true)) {
                    continue;
                }
                moveid = mid.to_string();
                break;
            }
        }
        let move_name = battle.dex.moves().get(&moveid).map(|m| m.name.clone()).unwrap_or_else(|| moveid.clone());

        // Targeting (singles: only "You can't choose a target" matters for non-target moves).
        // Showdown validates targetLoc against the target type; in singles a target is optional.

        let locked = Pokemon::get_locked_move(battle, pos);
        if let Some(locked_id) = locked {
            let mut loc = self.pokemon[poke_idx].last_move_target_loc.unwrap_or(0);
            if let Some(st) = self.pokemon[poke_idx].volatiles.get(&locked_id) {
                if let Some(tl) = st.borrow().target_loc {
                    if tl != 0 { loc = tl as i8; }
                }
            }
            if self.pokemon[poke_idx].maybe_locked.unwrap_or(false) {
                self.choice.cant_undo = true;
            }
            self.push_move_action(index, locked_id, Some(loc), None);
            return true;
        }
        if moves.is_empty() {
            if self.pokemon[poke_idx].maybe_locked.unwrap_or(false) {
                self.choice.cant_undo = true;
            }
            self.push_move_action(index, ID::new("struggle"), None, None);
            return true;
        }
        if moveid == "testfight" {
            return self.choice_error(battle, &format!("Can't move: {}'s Fight button is known to be safe", name));
        }

        // Check for disabled moves
        let mut is_enabled = false;
        let mut disabled_source = String::new();
        for m in &moves {
            if m.get("id").and_then(|v| v.as_str()) != Some(moveid.as_str()) {
                continue;
            }
            let disabled = m.get("disabled").map_or(false, |d| d.as_bool().unwrap_or(true));
            if !disabled {
                is_enabled = true;
                break;
            } else if let Some(src) = m.get("disabledSource").and_then(|v| v.as_str()) {
                disabled_source = src.to_string();
            }
        }
        if !is_enabled {
            let position = self.pokemon[poke_idx].position;
            let maybe_locked = self.pokemon[poke_idx].maybe_locked.unwrap_or(false);
            if maybe_locked {
                self.pokemon[poke_idx].maybe_locked = Some(false);
            }
            let mid = moveid.clone();
            return self.choice_error_unavailable(battle, &format!("Can't move: {}'s {} is disabled", name, move_name), position, move |req| {
                let mut updated = false;
                if maybe_locked {
                    if let Some(o) = req.as_object_mut() { o.shift_remove("maybeLocked"); }
                    updated = true;
                }
                if let Some(ms) = req.get_mut("moves").and_then(|m| m.as_array_mut()) {
                    for m in ms.iter_mut() {
                        if m.get("id").and_then(|v| v.as_str()) == Some(mid.as_str()) {
                            if !m.get("disabled").map_or(false, |d| d.as_bool().unwrap_or(true)) {
                                m["disabled"] = serde_json::Value::Bool(true);
                                updated = true;
                            }
                            // JS: if (m.disabledSource !== disabledSource) — a missing key (undefined) differs from ''
                            let cur = m.get("disabledSource").and_then(|v| v.as_str()).map(|x| x.to_string());
                            if cur.as_deref() != Some(disabled_source.as_str()) {
                                m["disabledSource"] = serde_json::Value::String(disabled_source.clone());
                                updated = true;
                            }
                            break;
                        }
                    }
                }
                updated
            });
        }

        let terastallize = event == "terastallize";
        if terastallize && self.pokemon[poke_idx].can_terastallize.as_deref().map_or(true, |t| t == "false") {
            return self.choice_error(battle, &format!("Can't move: {} can't Terastallize.", name));
        }
        if terastallize && self.choice.terastallize {
            return self.choice_error(battle, "Can't move: You can only Terastallize once per battle.");
        }
        if terastallize && battle.gen != 9 {
            return self.choice_error(battle, "Can't move: You can only Terastallize in Gen 9.");
        }
        if matches!(event, "mega" | "megax" | "megay") {
            return self.choice_error(battle, &format!("Can't move: {} can't mega evolve", name));
        }
        if event == "ultra" {
            return self.choice_error(battle, &format!("Can't move: {} can't ultra burst", name));
        }
        if event == "zmove" {
            return self.choice_error(battle, &format!("Can't move: {} can't use {} as a Z-move", name, move_name));
        }
        if event == "dynamax" {
            return self.choice_error(battle, &format!("Can't move: {} can't use {} as a Max Move", name, move_name));
        }

        let tera = if terastallize { self.pokemon[poke_idx].tera_type.clone() } else { None };
        self.push_move_action(index, ID::new(&moveid), Some(target_loc), tera.clone());
        if terastallize {
            self.choice.terastallize = true;
        }
        true
    }

    fn push_move_action(&mut self, index: usize, move_id: ID, target_loc: Option<i8>, terastallize: Option<String>) {
        self.choice.actions.push(ChosenAction {
            choice: ChoiceType::Move,
            pokemon_index: index,
            target_loc,
            move_id: Some(move_id),
            move_action: None,
            switch_index: None,
            mega: false,
            megax: None,
            megay: None,
            zmove: None,
            max_move: None,
            terastallize,
            priority: None,
        });
    }

    fn request_state_str(&self) -> &'static str {
        match self.request_state {
            RequestState::Move => "move",
            RequestState::Switch => "switch",
            RequestState::TeamPreview => "teampreview",
            RequestState::None => "",
        }
    }

    /// Index into `self.pokemon` of the Pokemon at Showdown team position `slot`.
    fn index_at_position(&self, slot: usize) -> Option<usize> {
        self.pokemon.iter().position(|p| p.position == slot)
    }

    /// Side#chooseSwitch.
    pub fn choose_switch_text(&mut self, battle: &mut Battle, slot_text: &str) -> bool {
        if self.request_state != RequestState::Move && self.request_state != RequestState::Switch {
            let rs = self.request_state_str();
            return self.choice_error(battle, &format!("Can't switch: You need a {} response", rs));
        }
        let index = self.get_choice_index(false);
        if index >= self.active.len() {
            if self.request_state == RequestState::Switch {
                return self.choice_error(battle, "Can't switch: You sent more switches than Pokémon that need to switch");
            }
            return self.choice_error(battle, "Can't switch: You sent more choices than unfainted Pokémon");
        }
        let poke_idx = match self.active[index] { Some(i) => i, None => return self.choice_error(battle, "Can't switch: no active Pokémon") };
        let position = self.pokemon[poke_idx].position;
        let revival = self.slot_conditions.get(position).map_or(false, |c| c.contains_key(&ID::new("revivalblessing")));

        let slot: usize;
        if slot_text.is_empty() {
            if self.request_state != RequestState::Switch {
                return self.choice_error(battle, "Can't switch: You need to select a Pokémon to switch in");
            }
            if revival {
                let mut s = 0;
                while s < self.pokemon.len() && !self.index_at_position(s).map_or(false, |i| self.pokemon[i].fainted) { s += 1; }
                slot = s;
            } else {
                if self.choice.forced_switches_left == 0 {
                    return self.choose_pass();
                }
                let mut s = self.active.len();
                while s < self.pokemon.len()
                    && (self.choice.switch_ins.iter().any(|&si| self.pokemon[si].position == s)
                        || self.index_at_position(s).map_or(false, |i| self.pokemon[i].fainted)) {
                    s += 1;
                }
                slot = s;
            }
        } else {
            match slot_text.parse::<i64>() {
                Ok(n) if n >= 1 => slot = (n - 1) as usize,
                _ => {
                    let lower = slot_text.to_lowercase();
                    let id = to_id(slot_text);
                    let mut found = None;
                    for p in 0..self.pokemon.len() {
                        if let Some(i) = self.index_at_position(p) {
                            let mon = &self.pokemon[i];
                            if lower == mon.name.to_lowercase() || id == mon.species_id.as_str() {
                                found = Some(p);
                                break;
                            }
                        }
                    }
                    match found {
                        Some(p) => slot = p,
                        None => return self.choice_error(battle, &format!("Can't switch: You do not have a Pokémon named \"{}\" to switch to", slot_text)),
                    }
                }
            }
        }
        if slot >= self.pokemon.len() {
            return self.choice_error(battle, &format!("Can't switch: You do not have a Pokémon in slot {} to switch to", slot + 1));
        } else if slot < self.active.len() && !revival {
            return self.choice_error(battle, "Can't switch: You can't switch to an active Pokémon");
        }
        let target_idx = match self.index_at_position(slot) { Some(i) => i, None => return self.choice_error(battle, "Can't switch: bad slot") };
        if self.choice.switch_ins.contains(&target_idx) {
            return self.choice_error(battle, &format!("Can't switch: The Pokémon in slot {} can only switch in once", slot + 1));
        }
        if revival {
            if !self.pokemon[target_idx].fainted {
                return self.choice_error(battle, "Can't switch: You have to pass to a fainted Pokémon");
            }
            self.choice.forced_switches_left = self.choice.forced_switches_left.saturating_sub(1);
            self.pokemon[poke_idx].switch_flag = None;
            self.push_switch_action(ChoiceType::RevivalBlessing, index, target_idx);
            return true;
        }
        if self.pokemon[target_idx].fainted {
            return self.choice_error(battle, "Can't switch: You can't switch to a fainted Pokémon");
        }
        if self.request_state == RequestState::Move {
            let trapped = !matches!(self.pokemon[poke_idx].trapped, crate::pokemon::TrappedState::None);
            if trapped {
                return self.choice_error_unavailable(battle, "Can't switch: The active Pokémon is trapped", position, |req| {
                    let mut updated = false;
                    if req.get("maybeTrapped").is_some() {
                        if let Some(o) = req.as_object_mut() { o.shift_remove("maybeTrapped"); }
                        updated = true;
                    }
                    if !req.get("trapped").map_or(false, |t| t.as_bool().unwrap_or(false)) {
                        req["trapped"] = serde_json::Value::Bool(true);
                        updated = true;
                    }
                    updated
                });
            } else if self.pokemon[poke_idx].maybe_trapped {
                self.choice.cant_undo = true;
            }
        } else if self.request_state == RequestState::Switch {
            if self.choice.forced_switches_left == 0 {
                panic!("Player somehow switched too many Pokemon");
            }
            self.choice.forced_switches_left -= 1;
        }
        self.choice.switch_ins.push(target_idx);
        let ct = if self.request_state == RequestState::Switch { ChoiceType::InstaSwitch } else { ChoiceType::Switch };
        self.push_switch_action(ct, index, target_idx);
        true
    }

    fn push_switch_action(&mut self, choice: ChoiceType, index: usize, target_idx: usize) {
        self.choice.actions.push(ChosenAction {
            choice,
            pokemon_index: index,
            target_loc: None,
            move_id: None,
            move_action: None,
            switch_index: Some(target_idx),
            mega: false,
            megax: None,
            megay: None,
            zmove: None,
            max_move: None,
            terastallize: None,
            priority: None,
        });
    }

    /// Side#chooseTeam.
    pub fn choose_team_text(&mut self, battle: &mut Battle, data: &str) -> bool {
        if self.request_state != RequestState::TeamPreview {
            return self.choice_error(battle, "Can't choose for Team Preview: You're not in a Team Preview phase");
        }
        let parts: Vec<String> = if data.contains(',') {
            data.split(',').map(|s| s.to_string()).collect()
        } else {
            data.chars().map(|c| c.to_string()).collect()
        };
        // parseInt(datum) - 1; NaN is kept as an invalid marker
        let mut positions: Vec<Option<i64>> = parts.iter().map(|d| {
            let t = d.trim_start();
            let digits: String = t.chars().take_while(|c| c.is_ascii_digit()).collect();
            if digits.is_empty() { None } else { digits.parse::<i64>().ok().map(|n| n - 1) }
        }).collect();
        let picked = self.picked_team_size(battle.rule_table.as_ref().and_then(|rt| rt.picked_team_size));
        positions.truncate(picked);
        if positions.is_empty() {
            for i in 0..picked { positions.push(Some(i as i64)); }
        } else if positions.len() < picked {
            for i in 0..picked as i64 {
                if !positions.contains(&Some(i)) {
                    positions.push(Some(i));
                }
                if positions.len() >= picked { break; }
            }
        }
        for (index, pos) in positions.iter().enumerate() {
            match pos {
                Some(p) if *p >= 0 && (*p as usize) < self.pokemon.len() => {}
                _ => return self.choice_error(battle, "Can't choose for Team Preview: You do not have a Pokémon in that slot"),
            }
            if positions.iter().position(|x| x == pos) != Some(index) {
                return self.choice_error(battle, &format!("Can't choose for Team Preview: The Pokémon in slot {} can only switch in once", pos.unwrap() + 1));
            }
        }
        for (index, pos) in positions.iter().enumerate() {
            let p = pos.unwrap() as usize;
            let poke_idx = self.index_at_position(p).unwrap_or(p);
            self.choice.switch_ins.push(poke_idx);
            self.choice.actions.push(ChosenAction {
                choice: ChoiceType::Team,
                pokemon_index: poke_idx,
                target_loc: None,
                move_id: None,
                move_action: None,
                switch_index: Some(index),
                mega: false,
                megax: None,
                megay: None,
                zmove: None,
                max_move: None,
                terastallize: None,
                priority: None,
            });
        }
        true
    }
}
