//! Deep-cloning and search-branching helpers for `Battle`.
//!
//! `SharedEffectState` and `SharedActiveMove` wrap `Rc<RefCell<...>>` so intra-battle handlers
//! share state like JS objects. A naive shallow clone would alias sibling search branches.
//! `DeepCloneCtx` memoizes cloned `Rc` pointers per `Battle` so intra-battle sharing is preserved
//! while completely isolating the cloned `Battle` from its parent.

use std::collections::{HashMap, HashSet};

use rustc_hash::FxHashMap;

use crate::battle::Battle;
use crate::battle_actions::SharedActiveMove;
use crate::event_system::SharedEffectState;
use crate::field::Field;
use crate::pokemon::Pokemon;
use crate::prng::{PRNGSeed, PRNG};
use crate::side::Side;

#[derive(Default)]
pub struct DeepCloneCtx {
    pub effects: FxHashMap<usize, SharedEffectState>,
    pub moves: FxHashMap<usize, SharedActiveMove>,
}

impl DeepCloneCtx {
    pub fn effect(&mut self, src: &SharedEffectState) -> SharedEffectState {
        src.deep_clone(&mut self.effects)
    }

    pub fn active_move(&mut self, src: &SharedActiveMove) -> SharedActiveMove {
        src.deep_clone(&mut self.moves)
    }
}

impl Field {
    /// Deep-clone the field and all its `SharedEffectState` handles.
    pub fn deep_clone(&self, ctx: &mut DeepCloneCtx) -> Self {
        let mut cloned = self.clone();
        cloned.weather_state = ctx.effect(&self.weather_state);
        cloned.terrain_state = ctx.effect(&self.terrain_state);
        for state in cloned.pseudo_weather.values_mut() {
            *state = ctx.effect(state);
        }
        cloned
    }
}

impl Pokemon {
    /// Deep-clone a Pokemon and all its `SharedEffectState` handles.
    pub fn deep_clone(&self, ctx: &mut DeepCloneCtx) -> Self {
        let mut cloned = self.clone();
        cloned.species_state = ctx.effect(&self.species_state);
        cloned.ability_state = ctx.effect(&self.ability_state);
        cloned.item_state = ctx.effect(&self.item_state);
        cloned.status_state = ctx.effect(&self.status_state);
        for state in cloned.volatiles.values_mut() {
            *state = ctx.effect(state);
        }
        cloned
    }
}

impl Side {
    /// Deep-clone a Side, its conditions, and every Pokemon on the side.
    pub fn deep_clone(&self, ctx: &mut DeepCloneCtx) -> Self {
        let mut cloned = self.clone();
        for state in cloned.side_conditions.values_mut() {
            *state = ctx.effect(state);
        }
        for slot in &mut cloned.slot_conditions {
            for state in slot.values_mut() {
                *state = ctx.effect(state);
            }
        }
        cloned.pokemon = self.pokemon.iter().map(|p| p.deep_clone(ctx)).collect();
        cloned
    }
}

impl Battle {
    /// Full independent deep-clone of the battle state (`team_generator`, `send`, `events` are cleared).
    pub fn deep_clone(&self) -> Self {
        let mut ctx = DeepCloneCtx::default();
        Battle {
            id: self.id.clone(),
            format_id: self.format_id.clone(),
            format_name: self.format_name.clone(),
            format: self.format.clone(),
            format_data: ctx.effect(&self.format_data),
            game_type: self.game_type,
            gen: self.gen,
            active_per_half: self.active_per_half,
            dex: self.dex.clone(),
            rule_table: self.rule_table.clone(),
            field: self.field.deep_clone(&mut ctx),
            sides: self.sides.iter().map(|s| s.deep_clone(&mut ctx)).collect(),
            queue: self.queue.clone(),
            speed_order: self.speed_order.clone(),
            prng: self.prng.clone(),
            prng_seed: self.prng_seed.clone(),
            log: self.log.clone(),
            input_log: self.input_log.clone(),
            message_log: self.message_log.clone(),
            report_exact_hp: self.report_exact_hp,
            report_percentages: self.report_percentages,
            request_state: self.request_state,
            sent_requests: self.sent_requests,
            turn: self.turn,
            mid_turn: self.mid_turn,
            started: self.started,
            ended: self.ended,
            deserialized: self.deserialized,
            winner: self.winner.clone(),
            last_move: self.last_move.as_ref().map(|m| ctx.active_move(m)),
            last_successful_move_this_turn: self.last_successful_move_this_turn.clone(),
            use_move_inner_null: self.use_move_inner_null,
            pending_action_priority: self.pending_action_priority,
            forced_move_priority: self.forced_move_priority,
            last_set_status_null: self.last_set_status_null,
            last_move_line: self.last_move_line,
            last_damage: self.last_damage,
            quick_claw_roll: self.quick_claw_roll,
            active_move: self.active_move.as_ref().map(|m| ctx.active_move(m)),
            executing_future_move: self.executing_future_move,
            active_pokemon: self.active_pokemon,
            active_target: self.active_target,
            effect_order: self.effect_order,
            effect: self.effect.clone(),
            effect_state: ctx.effect(&self.effect_state),
            event: self.event.clone(),
            event_depth: self.event_depth,
            sent_log_pos: self.sent_log_pos,
            sent_end: self.sent_end,
            team_generator: None,
            send: None,
            debug_mode: self.debug_mode,
            rated: self.rated.clone(),
            strict_choices: self.strict_choices,
            support_cancel: self.support_cancel,
            force_random_chance: self.force_random_chance,
            hints: self.hints.clone(),
            events: HashMap::new(),
            faint_queue: self.faint_queue.clone(),
            residual_pokemon: self.residual_pokemon.clone(),
            set_ability_null: self.set_ability_null,
            search_mode: self.search_mode,
        }
    }

    /// Deep-clone ready for fast tree search: enables `search_mode` and drops accumulated logs.
    pub fn deep_clone_for_search(&self) -> Self {
        let mut cloned = self.deep_clone();
        cloned.search_mode = true;
        cloned.log = Vec::new();
        cloned.input_log = Vec::new();
        cloned.message_log = Vec::new();
        cloned.hints = HashSet::new();
        cloned.sent_log_pos = 0;
        cloned.last_move_line = -1;
        cloned
    }

    /// Replace the live PRNG state with `seed` (for sampling distinct chance branches in search).
    pub fn reseed(&mut self, seed: PRNGSeed) {
        self.prng = PRNG::new(Some(seed.clone()));
        self.prng_seed = seed;
    }
}
