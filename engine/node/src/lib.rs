//! Node bindings: a Battle that hands back exactly what @pkmn/sim's `send` callback receives.
//!
//! sim/src/host.mjs wraps this in NativeSim (sim/src/native.mjs), which replays the queued
//! (type, data) pairs through the same onSend handler the JS sim uses, so everything
//! downstream (client views, belief, features) sees identical input.
use napi::bindgen_prelude::*;
use napi_derive::napi;
use pokemon_showdown::battle::TeamFormat;
use pokemon_showdown::dex_data::SideID;
use pokemon_showdown::{Battle as RsBattle, BattleOptions, PlayerOptions, PRNGSeed, ID};
use std::sync::{Arc, Mutex};

type Queue = Arc<Mutex<Vec<String>>>;

fn side_id(side: &str) -> Result<SideID> {
    match side {
        "p1" => Ok(SideID::P1),
        "p2" => Ok(SideID::P2),
        _ => Err(Error::from_reason(format!("side must be 'p1' or 'p2', got {side:?}"))),
    }
}

#[napi]
pub struct NativeBattle {
    inner: RsBattle,
    queue: Queue,
}

#[napi]
impl NativeBattle {
    /// new NativeBattle(format, p1Team, p2Team, seed, p1Name, p2Name). Teams are packed.
    #[napi(constructor)]
    pub fn new(format: String, p1_team: String, p2_team: String, seed: Option<String>, p1_name: Option<String>, p2_name: Option<String>) -> Result<Self> {
        let seed = match seed {
            Some(s) => Some(PRNGSeed::from_string(&s).map_err(|e| Error::from_reason(format!("bad seed {s:?}: {e:?}")))?),
            None => None,
        };
        let player = |name: Option<String>, def: &str, team: String| Some(PlayerOptions { name: name.unwrap_or_else(|| def.to_string()), team: TeamFormat::Packed(team), avatar: None, rating: None, seed: None });
        let p1 = player(p1_name, "p1", p1_team);
        let p2 = player(p2_name, "p2", p2_team);
        let fid = ID::new(&format);
        let mut inner = std::panic::catch_unwind(move || RsBattle::new(BattleOptions { format_id: fid, seed, p1, p2, ..Default::default() }))
            .map_err(|_| Error::from_reason("engine panicked while creating the battle"))?;
        let queue: Queue = Arc::new(Mutex::new(Vec::new()));
        let q = queue.clone();
        inner.send = Some(Box::new(move |kind: &str, data: &str| {
            let mut q = q.lock().unwrap();
            q.push(kind.to_string());
            q.push(data.to_string());
        }));
        Ok(NativeBattle { inner, queue })
    }

    /// Like Battle.choose in JS: false if the choice was rejected (an |error| sideupdate is queued).
    #[napi]
    pub fn choose(&mut self, side: String, choice: String) -> Result<bool> {
        let sid = side_id(&side)?;
        let inner = &mut self.inner;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| inner.choose(sid, &choice)))
            .map_err(|_| Error::from_reason(format!("engine panicked on {side} \"{choice}\"")))
    }

    /// Flushes pending output and returns it as a flat [type, data, type, data, ...] list.
    #[napi]
    pub fn take_sends(&mut self) -> Result<Vec<String>> {
        let inner = &mut self.inner;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| inner.send_updates()))
            .map_err(|_| Error::from_reason("engine panicked while sending updates"))?;
        Ok(std::mem::take(&mut *self.queue.lock().unwrap()))
    }

    #[napi]
    pub fn is_choice_done(&mut self, side: String) -> Result<bool> {
        let sid = side_id(&side)?;
        let pts = self.inner.rule_table.as_ref().and_then(|rt| rt.picked_team_size);
        let idx = sid as usize;
        Ok(self.inner.sides[idx].is_choice_done(pts))
    }

    #[napi(getter)]
    pub fn ended(&self) -> bool {
        self.inner.ended
    }

    /// Winner's player name, "" for a tie, undefined while running (JS sim.winner).
    #[napi(getter)]
    pub fn winner(&self) -> Option<String> {
        if self.inner.ended { Some(self.inner.winner.clone().unwrap_or_default()) } else { None }
    }

    #[napi(getter)]
    pub fn turn(&self) -> i32 {
        self.inner.turn as i32
    }

    /// Input log, replayable in @pkmn/sim.
    #[napi(getter)]
    pub fn input_log(&self) -> Vec<String> {
        self.inner.input_log.clone()
    }
}
