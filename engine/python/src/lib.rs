//! Python bindings: a Battle that speaks the same protocol as @pkmn/sim's Battle.
//!
//! Output mirrors sim/src/host.mjs: after each call, `take_updates()` returns the new
//! protocol lines split into what p1, p2 and a spectator see (|split| resolved), plus the
//! latest |request| JSON per side and any |error| lines from rejected choices.
use pokemon_showdown::battle::{Battle as RsBattle, BattleSnapshot, OppRevealMask, TeamFormat};
use pokemon_showdown::dex_data::SideID;
use pokemon_showdown::side::RequestState;
use pokemon_showdown::{BattleOptions, PlayerOptions, PRNGSeed, ID};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

mod encode;
mod features;
mod mcts;

#[derive(Default)]
struct Outbox {
    p1: Vec<String>,
    p2: Vec<String>,
    spectator: Vec<String>,
    req_p1: Option<String>,
    req_p2: Option<String>,
    errors: Vec<(String, String)>,
}

fn split_update(out: &mut Outbox, chunk: &str) {
    let lines: Vec<&str> = chunk.split('\n').collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if let Some(owner) = line.strip_prefix("|split|") {
            let secret = lines.get(i + 1).copied().unwrap_or("");
            let public = lines.get(i + 2).copied().unwrap_or("");
            out.p1.push(if owner == "p1" { secret } else { public }.to_string());
            out.p2.push(if owner == "p2" { secret } else { public }.to_string());
            out.spectator.push(public.to_string());
            i += 3;
        } else {
            out.p1.push(line.to_string());
            out.p2.push(line.to_string());
            out.spectator.push(line.to_string());
            i += 1;
        }
    }
}

fn side_id(side: &str) -> PyResult<SideID> {
    match side {
        "p1" => Ok(SideID::P1),
        "p2" => Ok(SideID::P2),
        _ => Err(PyValueError::new_err(format!("side must be 'p1' or 'p2', got {side:?}"))),
    }
}

fn attach_outbox(inner: &mut RsBattle) -> Arc<Mutex<Outbox>> {
    let outbox = Arc::new(Mutex::new(Outbox::default()));
    let ob = outbox.clone();
    inner.send = Some(Box::new(move |kind: &str, data: &str| {
        let mut o = ob.lock().unwrap();
        match kind {
            "update" => split_update(&mut o, data),
            "sideupdate" => {
                let (side, line) = data.split_once('\n').unwrap_or((data, ""));
                if let Some(j) = line.strip_prefix("|request|") {
                    let j = Some(j.to_string());
                    if side == "p1" { o.req_p1 = j } else { o.req_p2 = j }
                } else if let Some(e) = line.strip_prefix("|error|") {
                    o.errors.push((side.to_string(), e.to_string()));
                }
            }
            _ => {}
        }
    }));
    outbox
}

#[pyclass(unsendable)]
struct FeatureCalc {
    inner: features::FeatureCalc,
}

#[pymethods]
impl FeatureCalc {
    #[new]
    fn new() -> Self {
        Self {
            inner: features::FeatureCalc::new(),
        }
    }
}

#[pyclass(unsendable)]
pub(crate) struct NativeEncoder {
    pub(crate) inner: Arc<encode::NativeEncoderInner>,
}

#[pymethods]
impl NativeEncoder {
    #[new]
    fn new(spec_json: &str) -> PyResult<Self> {
        let inner = encode::NativeEncoderInner::from_spec_json(spec_json)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    fn wire_bytes(&self) -> usize {
        self.inner.wire_bytes()
    }
}

pub(crate) fn step_resolve_inner(
    inner: &mut RsBattle,
    my_sid: SideID,
    my_choice: &str,
    opp_choice: &str,
    max_switches: usize,
    mut calc: Option<&mut features::FeatureCalc>,
) -> Result<(), String> {
    let opp_sid = if my_sid == SideID::P1 {
        SideID::P2
    } else {
        SideID::P1
    };
    let opp_needed = inner.sides[opp_sid.index()].request_state != RequestState::None;
    if !inner.choose(my_sid, my_choice) {
        return Err(format!("my choice rejected: {my_choice}"));
    }
    if !inner.ended
        && opp_needed
        && inner.sides[opp_sid.index()].request_state != RequestState::None
    {
        if !inner.choose(opp_sid, opp_choice) {
            return Err(format!("opp choice rejected: {opp_choice}"));
        }
    }
    for _ in 0..max_switches {
        if inner.ended {
            break;
        }
        let my_rs = inner.sides[my_sid.index()].request_state;
        let opp_rs = inner.sides[opp_sid.index()].request_state;
        if my_rs == RequestState::Move && opp_rs == RequestState::Move {
            break;
        }
        if opp_rs == RequestState::Switch {
            let best = calc
                .as_deref_mut()
                .and_then(|c| c.best_revenge_switch(inner, opp_sid, my_sid))
                .unwrap_or_else(|| {
                    let opp_s = &inner.sides[opp_sid.index()];
                    let active_len = opp_s.active.len();
                    opp_s
                        .pokemon
                        .iter()
                        .filter(|p| p.position >= active_len && !p.fainted && p.hp > 0)
                        .max_by(|a, b| {
                            let fa = a.hp as f64 / a.maxhp.max(1) as f64;
                            let fb = b.hp as f64 / b.maxhp.max(1) as f64;
                            fa.partial_cmp(&fb).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .map(|p| format!("switch {}", p.position + 1))
                        .unwrap_or_else(|| "default".to_string())
                });
            if !inner.choose(opp_sid, &best) {
                if !inner.choose(opp_sid, "default") {
                    break;
                }
            }
            continue;
        }
        if my_rs != RequestState::None {
            break;
        }
        break;
    }
    Ok(())
}

/// A Gen 9 singles battle. Same seed + same choices give the same log as @pkmn/sim 0.11.2.
#[pyclass(unsendable)]
struct Battle {
    inner: RsBattle,
    outbox: Arc<Mutex<Outbox>>,
}

#[pymethods]
impl Battle {
    /// Battle(format, p1_team, p2_team, seed=None, p1_name="p1", p2_name="p2")
    ///
    /// Teams are packed Showdown teams (empty string for random-battle formats).
    /// seed is a Showdown seed string such as "sodium,<64 hex>" or "1,2,3,4".
    #[new]
    #[pyo3(signature = (format, p1_team, p2_team, seed=None, p1_name="p1", p2_name="p2"))]
    fn new(format: &str, p1_team: &str, p2_team: &str, seed: Option<&str>, p1_name: &str, p2_name: &str) -> PyResult<Self> {
        let seed = match seed {
            Some(s) => Some(PRNGSeed::from_string(s).map_err(|e| PyValueError::new_err(format!("bad seed {s:?}: {e:?}")))?),
            None => None,
        };
        let player = |name: &str, team: &str| Some(PlayerOptions { name: name.to_string(), team: TeamFormat::Packed(team.to_string()), avatar: None, rating: None, seed: None });
        let p1 = player(p1_name, p1_team);
        let p2 = player(p2_name, p2_team);
        let fid = ID::new(format);
        let mut inner = std::panic::catch_unwind(move || RsBattle::new(BattleOptions { format_id: fid, seed, p1, p2, ..Default::default() }))
            .map_err(|_| PyRuntimeError::new_err("engine panicked while creating the battle"))?;
        let outbox = attach_outbox(&mut inner);
        inner.send_updates();
        Ok(Battle { inner, outbox })
    }

    /// Construct a search_mode Battle directly from a BattleSnapshot JSON string.
    #[staticmethod]
    fn from_snapshot(snapshot_json: &str) -> PyResult<Self> {
        let snap: BattleSnapshot = serde_json::from_str(snapshot_json)
            .map_err(|e| PyValueError::new_err(format!("bad snapshot json: {e}")))?;
        let inner = std::panic::catch_unwind(move || RsBattle::from_snapshot(&snap))
            .map_err(|_| PyRuntimeError::new_err("engine panicked while loading snapshot"))?
            .map_err(PyValueError::new_err)?;
        Ok(Battle {
            inner,
            outbox: Arc::new(Mutex::new(Outbox::default())),
        })
    }

    /// Extract online client observation JSON matching `sim/src/observation.mjs`.
    #[pyo3(signature = (side, reveal_mask_json=None))]
    fn extract_obs(&self, side: &str, reveal_mask_json: Option<&str>) -> PyResult<String> {
        let sid = side_id(side)?;
        let mask: Option<OppRevealMask> = match reveal_mask_json {
            Some(j) => Some(
                serde_json::from_str(j)
                    .map_err(|e| PyValueError::new_err(format!("bad reveal mask json: {e}")))?,
            ),
            None => None,
        };
        let obs = self.inner.extract_obs(sid, mask.as_ref());
        serde_json::to_string(&obs)
            .map_err(|e| PyRuntimeError::new_err(format!("obs serialize error: {e}")))
    }

    /// Extract `(obs_json, features_json | None)` in one call using a persistent `FeatureCalc`.
    #[pyo3(signature = (side, calc, reveal_mask_json=None, revealed_only=false))]
    fn extract_obs_and_features(
        &self,
        side: &str,
        calc: &mut FeatureCalc,
        reveal_mask_json: Option<&str>,
        revealed_only: bool,
    ) -> PyResult<(String, Option<String>)> {
        let sid = side_id(side)?;
        let mask: Option<OppRevealMask> = match reveal_mask_json {
            Some(j) => Some(
                serde_json::from_str(j)
                    .map_err(|e| PyValueError::new_err(format!("bad reveal mask json: {e}")))?,
            ),
            None => None,
        };
        let obs = self.inner.extract_obs(sid, mask.as_ref());
        let obs_s = serde_json::to_string(&obs)
            .map_err(|e| PyRuntimeError::new_err(format!("obs serialize error: {e}")))?;
        let feat = calc
            .inner
            .build_features(&self.inner, sid, mask.as_ref(), revealed_only)
            .map(|v| serde_json::to_string(&v))
            .transpose()
            .map_err(|e| PyRuntimeError::new_err(format!("features serialize error: {e}")))?;
        Ok((obs_s, feat))
    }

    /// Apply `(my_choice, opp_choice)` and resolve any opponent-only `forceSwitch` until `ended`
    /// or `my_side` has a legal action (`Move` or `Switch`).
    #[pyo3(signature = (my_side, my_choice, opp_choice, max_switches=4, calc=None))]
    fn step_resolve(
        &mut self,
        my_side: &str,
        my_choice: &str,
        opp_choice: &str,
        max_switches: usize,
        calc: Option<&mut FeatureCalc>,
    ) -> PyResult<()> {
        let my_sid = side_id(my_side)?;
        let inner = &mut self.inner;
        let calc_inner = calc.map(|c| &mut c.inner);
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            step_resolve_inner(inner, my_sid, my_choice, opp_choice, max_switches, calc_inner)
        }))
        .map_err(|_| PyRuntimeError::new_err("engine panicked during step_resolve"))?;
        ok.map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Encode this battle's observation directly into wire bytes matching `StateEncoder.decode_worker`.
    #[pyo3(signature = (side, encoder, calc, reveal_mask_json=None, revealed_only=false, belief_bytes=None, patch_belief=false))]
    fn encode_state<'py>(
        &self,
        py: Python<'py>,
        side: &str,
        encoder: &NativeEncoder,
        calc: &mut FeatureCalc,
        reveal_mask_json: Option<&str>,
        revealed_only: bool,
        belief_bytes: Option<&[u8]>,
        patch_belief: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let sid = side_id(side)?;
        let mask: Option<OppRevealMask> = match reveal_mask_json {
            Some(j) => Some(
                serde_json::from_str(j)
                    .map_err(|e| PyValueError::new_err(format!("bad reveal mask json: {e}")))?,
            ),
            None => None,
        };
        let mut out = Vec::with_capacity(encoder.inner.wire_bytes());
        encoder
            .inner
            .encode_into(
                &self.inner,
                sid,
                &mut calc.inner,
                mask.as_ref(),
                revealed_only,
                belief_bytes,
                patch_belief,
                &mut out,
            )
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &out))
    }

    /// Expand a full `(my_choices x opp_choices x seeds)` grid in Rust, returning terminal flags,
    /// winners, `my_fs` flags, indices of non-terminal leaves, packed wire bytes, and optional
    /// kept child `Battle`s aligned 1-to-1 with `leaf_indices`.
    #[pyo3(signature = (my_side, my_choices, opp_choices, seeds, encoder, calc, reveal_mask_json=None, belief_bytes=None, max_switches=4, keep_branches=false, patch_belief=true))]
    #[allow(clippy::too_many_arguments)]
    fn expand_grid<'py>(
        &self,
        py: Python<'py>,
        my_side: &str,
        my_choices: Vec<String>,
        opp_choices: Vec<String>,
        seeds: Vec<String>,
        encoder: &NativeEncoder,
        calc: &mut FeatureCalc,
        reveal_mask_json: Option<&str>,
        belief_bytes: Option<&[u8]>,
        max_switches: usize,
        keep_branches: bool,
        patch_belief: bool,
    ) -> PyResult<(
        Vec<bool>,
        Vec<Option<String>>,
        Vec<bool>,
        Vec<usize>,
        Bound<'py, PyBytes>,
        Vec<Py<Battle>>,
    )> {
        let my_sid = side_id(my_side)?;
        let mask: Option<OppRevealMask> = match reveal_mask_json {
            Some(j) => Some(
                serde_json::from_str(j)
                    .map_err(|e| PyValueError::new_err(format!("bad reveal mask json: {e}")))?,
            ),
            None => None,
        };
        let mut parsed_seeds = Vec::with_capacity(seeds.len());
        for s in &seeds {
            let parsed = PRNGSeed::from_string(s)
                .map_err(|e| PyValueError::new_err(format!("bad seed {s:?}: {e:?}")))?;
            parsed_seeds.push(parsed);
        }

        let total = my_choices.len() * opp_choices.len() * parsed_seeds.len();
        let mut ended = Vec::with_capacity(total);
        let mut winners = Vec::with_capacity(total);
        let mut my_fs = Vec::with_capacity(total);
        let mut leaf_indices = Vec::with_capacity(total);
        let mut raw_bytes = Vec::with_capacity(total * encoder.inner.wire_bytes());
        let mut kept_branches = if keep_branches {
            Vec::with_capacity(total)
        } else {
            Vec::new()
        };

        let mut cell_idx = 0_usize;
        for a_choice in &my_choices {
            for b_choice in &opp_choices {
                for seed in &parsed_seeds {
                    let mut child = self.inner.deep_clone_for_search();
                    child.reseed(seed.clone());
                    let step_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        step_resolve_inner(
                            &mut child,
                            my_sid,
                            a_choice,
                            b_choice,
                            max_switches,
                            Some(&mut calc.inner),
                        )
                    }))
                    .map_err(|_| PyRuntimeError::new_err("engine panicked during expand_grid"))?;
                    step_res.map_err(PyValueError::new_err)?;

                    let is_ended = child.ended;
                    let win = if is_ended {
                        Some(child.winner.clone().unwrap_or_default())
                    } else {
                        None
                    };
                    let is_fs =
                        !is_ended && child.sides[my_sid.index()].request_state == RequestState::Switch;
                    ended.push(is_ended);
                    winners.push(win);
                    my_fs.push(is_fs);

                    if !is_ended {
                        leaf_indices.push(cell_idx);
                        encoder
                            .inner
                            .encode_into(
                                &child,
                                my_sid,
                                &mut calc.inner,
                                mask.as_ref(),
                                false,
                                belief_bytes,
                                patch_belief,
                                &mut raw_bytes,
                            )
                            .map_err(PyValueError::new_err)?;
                        if keep_branches {
                            kept_branches.push(Py::new(
                                py,
                                Battle {
                                    inner: child,
                                    outbox: Arc::new(Mutex::new(Outbox::default())),
                                },
                            )?);
                        }
                    }
                    cell_idx += 1;
                }
            }
        }

        let py_bytes = PyBytes::new(py, &raw_bytes);
        Ok((ended, winners, my_fs, leaf_indices, py_bytes, kept_branches))
    }

    /// Deep-clone this battle into an independent branch (with optional search_mode and reseed).
    #[pyo3(signature = (search_mode=true, seed=None))]
    fn fork(&self, search_mode: bool, seed: Option<&str>) -> PyResult<Self> {
        let mut inner = if search_mode {
            self.inner.deep_clone_for_search()
        } else {
            self.inner.deep_clone()
        };
        if let Some(s) = seed {
            let parsed = PRNGSeed::from_string(s)
                .map_err(|e| PyValueError::new_err(format!("bad seed {s:?}: {e:?}")))?;
            inner.reseed(parsed);
        }
        let outbox = if search_mode {
            Arc::new(Mutex::new(Outbox::default()))
        } else {
            attach_outbox(&mut inner)
        };
        Ok(Battle { inner, outbox })
    }

    fn set_search_mode(&mut self, enabled: bool) {
        self.inner.search_mode = enabled;
    }

    fn reseed(&mut self, seed: &str) -> PyResult<()> {
        let parsed = PRNGSeed::from_string(seed)
            .map_err(|e| PyValueError::new_err(format!("bad seed {seed:?}: {e:?}")))?;
        self.inner.reseed(parsed);
        Ok(())
    }

    /// Current active request JSON for `side`, directly from battle state (works in search_mode).
    fn get_request(&self, side: &str) -> PyResult<Option<String>> {
        let sid = side_id(side)?;
        let s = &self.inner.sides[sid.index()];
        if self.inner.ended || s.request_state == pokemon_showdown::side::RequestState::None {
            return Ok(None);
        }
        Ok(s.active_request_json.as_ref().map(|v| serde_json::to_string(v).unwrap_or_default()))
    }

    /// Submit a choice ("move 1", "switch 3", "move 2 terastallize", "team 123456", "default").
    /// Returns False if the engine rejected it (the reason is in take_updates()["errors"]).
    fn choose(&mut self, side: &str, choice: &str) -> PyResult<bool> {
        let sid = side_id(side)?;
        let inner = &mut self.inner;
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let ok = inner.choose(sid, choice);
            inner.send_updates();
            ok
        }))
        .map_err(|_| PyRuntimeError::new_err("engine panicked while applying a choice"))?;
        Ok(ok)
    }

    /// New output since the last call: {"p1": [...], "p2": [...], "spectator": [...],
    /// "requests": {"p1": json|None, "p2": json|None}, "errors": [(side, msg), ...]}.
    /// A request is only present if a new one was sent since the last call.
    fn take_updates<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let o = std::mem::take(&mut *self.outbox.lock().unwrap());
        let d = PyDict::new(py);
        d.set_item("p1", o.p1)?;
        d.set_item("p2", o.p2)?;
        d.set_item("spectator", o.spectator)?;
        let r = PyDict::new(py);
        r.set_item("p1", o.req_p1)?;
        r.set_item("p2", o.req_p2)?;
        d.set_item("requests", r)?;
        d.set_item("errors", o.errors)?;
        Ok(d)
    }

    /// Full omniscient log so far (with |split| blocks, like battle.log in JS).
    #[getter]
    fn log(&self) -> Vec<String> {
        self.inner.log.clone()
    }

    #[getter]
    fn ended(&self) -> bool {
        self.inner.ended
    }

    /// Winner's player name, "" for a tie, None while running.
    #[getter]
    fn winner(&self) -> Option<String> {
        if self.inner.ended { Some(self.inner.winner.clone().unwrap_or_default()) } else { None }
    }

    #[getter]
    fn turn(&self) -> i32 {
        self.inner.turn as i32
    }

    /// The input log, replayable in @pkmn/sim (">start", ">player", ">p1 move 1", ...).
    #[getter]
    fn input_log(&self) -> Vec<String> {
        self.inner.input_log.clone()
    }
}

/// Runs `n` battles of `format` with both sides picking "default" every time, for timing.
#[pyfunction]
#[pyo3(signature = (format, p1_team, p2_team, seed_base=0))]
fn smoke(format: &str, p1_team: &str, p2_team: &str, seed_base: u32) -> PyResult<(i32, String)> {
    let seed = format!("{},{},{},{}", seed_base, seed_base + 1, seed_base + 2, seed_base + 3);
    let mut b = Battle::new(format, p1_team, p2_team, Some(&seed), "p1", "p2")?;
    let mut guard = 0;
    while !b.inner.ended && guard < 2000 {
        for s in ["p1", "p2"] { b.choose(s, "default")?; }
        guard += 1;
    }
    Ok((b.inner.turn as i32, b.inner.winner.clone().unwrap_or_default()))
}

pub(crate) fn side_id_pure(side: &str) -> Result<SideID, String> {
    match side {
        "p1" => Ok(SideID::P1),
        "p2" => Ok(SideID::P2),
        _ => Err(format!("side must be 'p1' or 'p2', got {side:?}")),
    }
}

fn replay_prefix(
    battle: &mut RsBattle,
    my_sid: SideID,
    prefix_steps: &[(String, String, String)],
    calc: &mut features::FeatureCalc,
) -> Result<(), String> {
    for (a_choice, b_choice, seed_s) in prefix_steps {
        let parsed = PRNGSeed::from_string(seed_s)
            .map_err(|e| format!("bad prefix seed {seed_s:?}: {e:?}"))?;
        battle.reseed(parsed);
        step_resolve_inner(battle, my_sid, a_choice, b_choice, 4, Some(calc))?;
        if battle.ended {
            break;
        }
    }
    Ok(())
}

type PrepareTask = (String, Vec<(String, String, String)>, String, String, bool);
type PrepareResult = (Option<String>, Option<String>, Option<Vec<u8>>, bool, Option<String>, bool);

fn run_prepare_task(
    task: &PrepareTask,
    enc: &encode::NativeEncoderInner,
    calc: &mut features::FeatureCalc,
) -> Result<PrepareResult, String> {
    let (snapshot_json, prefix_steps, my_side, opp_side, encode_opp) = task;
    let my_sid = side_id_pure(my_side)?;
    let opp_sid = side_id_pure(opp_side)?;
    let snap: BattleSnapshot =
        serde_json::from_str(snapshot_json).map_err(|e| format!("bad snapshot json: {e}"))?;
    let mut battle = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        RsBattle::from_snapshot(&snap)
    }))
    .map_err(|_| "engine panicked while loading snapshot".to_string())??;

    if !prefix_steps.is_empty() {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            replay_prefix(&mut battle, my_sid, prefix_steps, calc)
        }))
        .map_err(|_| "engine panicked during prefix replay".to_string())??;
    }

    let ended = battle.ended;
    let winner = if ended {
        Some(battle.winner.clone().unwrap_or_default())
    } else {
        None
    };
    let my_fs = !ended && battle.sides[my_sid.index()].request_state == RequestState::Switch;
    let req_json = |sid: SideID| -> Option<String> {
        let s = &battle.sides[sid.index()];
        if ended || s.request_state == RequestState::None {
            return None;
        }
        s.active_request_json
            .as_ref()
            .map(|v| serde_json::to_string(v).unwrap_or_default())
    };
    let my_req = req_json(my_sid);
    let opp_req = req_json(opp_sid);
    let opp_encoded = if *encode_opp && !ended && opp_req.is_some() {
        let mut buf = Vec::with_capacity(enc.wire_bytes());
        enc.encode_into(&battle, opp_sid, calc, None, false, None, false, &mut buf)?;
        Some(buf)
    } else {
        None
    };
    Ok((my_req, opp_req, opp_encoded, ended, winner, my_fs))
}

fn run_parallel<T: Sync, R: Send, F>(
    items: &[T],
    n_threads: usize,
    work: F,
) -> Result<Vec<R>, String>
where
    F: Fn(&T, &mut features::FeatureCalc) -> Result<R, String> + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let hw = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let n_eff = (if n_threads == 0 { hw } else { n_threads })
        .min(items.len())
        .max(1);
    if n_eff == 1 {
        let mut calc = features::FeatureCalc::new();
        return items.iter().map(|t| work(t, &mut calc)).collect();
    }
    let next_idx = AtomicUsize::new(0);
    let mut per_thread: Vec<Vec<(usize, R)>> = (0..n_eff).map(|_| Vec::new()).collect();
    let err_slot: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for slot in &mut per_thread {
            let next_ref = &next_idx;
            let err_ref = &err_slot;
            let work_ref = &work;
            scope.spawn(move || {
                let mut calc = features::FeatureCalc::new();
                loop {
                    if err_ref.lock().unwrap().is_some() {
                        break;
                    }
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    match work_ref(&items[idx], &mut calc) {
                        Ok(res) => slot.push((idx, res)),
                        Err(e) => {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = err_slot.into_inner().unwrap() {
        return Err(e);
    }
    let mut flat: Vec<(usize, R)> = per_thread.into_iter().flatten().collect();
    flat.sort_by_key(|(idx, _)| *idx);
    Ok(flat.into_iter().map(|(_, r)| r).collect())
}

#[pyfunction]
#[pyo3(signature = (tasks, encoder, n_threads=0))]
fn prepare_worlds_parallel<'py>(
    py: Python<'py>,
    tasks: Vec<PrepareTask>,
    encoder: &NativeEncoder,
    n_threads: usize,
) -> PyResult<Vec<(Option<String>, Option<String>, Option<Bound<'py, PyBytes>>, bool, Option<String>, bool)>> {
    let enc_ref: &encode::NativeEncoderInner = &encoder.inner;
    let items = py
        .allow_threads(|| run_parallel(&tasks, n_threads, |t, calc| run_prepare_task(t, enc_ref, calc)))
        .map_err(PyValueError::new_err)?;
    Ok(items
        .into_iter()
        .map(|(my_req, opp_req, opp_bytes, ended, winner, my_fs)| {
            (my_req, opp_req, opp_bytes.map(|b| PyBytes::new(py, &b)), ended, winner, my_fs)
        })
        .collect())
}

type ExpandTask = (
    String,
    Vec<(String, String, String)>,
    String,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Option<String>,
    Option<Vec<u8>>,
    usize,
    bool,
);
type ExpandResult = (Vec<bool>, Vec<Option<String>>, Vec<bool>, Vec<usize>, Vec<u8>);

fn run_expand_task(
    task: &ExpandTask,
    enc: &encode::NativeEncoderInner,
    calc: &mut features::FeatureCalc,
) -> Result<ExpandResult, String> {
    let (
        snapshot_json,
        prefix_steps,
        my_side,
        my_choices,
        opp_choices,
        seeds,
        reveal_mask_json,
        belief_bytes,
        max_switches,
        patch_belief,
    ) = task;
    let my_sid = side_id_pure(my_side)?;
    let mask: Option<OppRevealMask> = match reveal_mask_json {
        Some(j) => Some(serde_json::from_str(j).map_err(|e| format!("bad reveal mask json: {e}"))?),
        None => None,
    };
    let mut parsed_seeds = Vec::with_capacity(seeds.len());
    for s in seeds {
        let parsed = PRNGSeed::from_string(s).map_err(|e| format!("bad seed {s:?}: {e:?}"))?;
        parsed_seeds.push(parsed);
    }
    let snap: BattleSnapshot =
        serde_json::from_str(snapshot_json).map_err(|e| format!("bad snapshot json: {e}"))?;
    let mut root_battle = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        RsBattle::from_snapshot(&snap)
    }))
    .map_err(|_| "engine panicked while loading snapshot".to_string())??;

    if !prefix_steps.is_empty() {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            replay_prefix(&mut root_battle, my_sid, prefix_steps, calc)
        }))
        .map_err(|_| "engine panicked during prefix replay".to_string())??;
    }

    let total = my_choices.len() * opp_choices.len() * parsed_seeds.len();
    let mut ended = Vec::with_capacity(total);
    let mut winners = Vec::with_capacity(total);
    let mut my_fs = Vec::with_capacity(total);
    let mut leaf_indices = Vec::with_capacity(total);
    let mut raw_bytes = Vec::with_capacity(total * enc.wire_bytes());
    let belief_slice = belief_bytes.as_deref();

    let mut cell_idx = 0_usize;
    for a_choice in my_choices {
        for b_choice in opp_choices {
            for seed in &parsed_seeds {
                let mut child = root_battle.deep_clone_for_search();
                child.reseed(seed.clone());
                let step_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    step_resolve_inner(
                        &mut child,
                        my_sid,
                        a_choice,
                        b_choice,
                        *max_switches,
                        Some(calc),
                    )
                }))
                .map_err(|_| "engine panicked during expand_snapshots_parallel".to_string())?;
                step_res?;

                let is_ended = child.ended;
                let win = if is_ended {
                    Some(child.winner.clone().unwrap_or_default())
                } else {
                    None
                };
                let is_fs =
                    !is_ended && child.sides[my_sid.index()].request_state == RequestState::Switch;
                ended.push(is_ended);
                winners.push(win);
                my_fs.push(is_fs);
                if !is_ended {
                    leaf_indices.push(cell_idx);
                    enc.encode_into(
                        &child,
                        my_sid,
                        calc,
                        mask.as_ref(),
                        false,
                        belief_slice,
                        *patch_belief,
                        &mut raw_bytes,
                    )?;
                }
                cell_idx += 1;
            }
        }
    }
    Ok((ended, winners, my_fs, leaf_indices, raw_bytes))
}

#[pyfunction]
#[pyo3(signature = (tasks, encoder, n_threads=0))]
fn expand_snapshots_parallel<'py>(
    py: Python<'py>,
    tasks: Vec<ExpandTask>,
    encoder: &NativeEncoder,
    n_threads: usize,
) -> PyResult<Vec<(Vec<bool>, Vec<Option<String>>, Vec<bool>, Vec<usize>, Bound<'py, PyBytes>)>> {
    let enc_ref: &encode::NativeEncoderInner = &encoder.inner;
    let items = py
        .allow_threads(|| run_parallel(&tasks, n_threads, |t, calc| run_expand_task(t, enc_ref, calc)))
        .map_err(PyValueError::new_err)?;
    Ok(items
        .into_iter()
        .map(|(ended, winners, my_fs, leaf_indices, raw_bytes)| {
            (ended, winners, my_fs, leaf_indices, PyBytes::new(py, &raw_bytes))
        })
        .collect())
}

#[pymodule]
fn pokesim_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Battle>()?;
    m.add_class::<FeatureCalc>()?;
    m.add_class::<NativeEncoder>()?;
    m.add_class::<mcts::MctsPool>()?;
    m.add_function(wrap_pyfunction!(smoke, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_worlds_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(expand_snapshots_parallel, m)?)?;
    m.add("SHOWDOWN_VERSION", "@pkmn/sim 0.11.2")?;
    Ok(())
}
