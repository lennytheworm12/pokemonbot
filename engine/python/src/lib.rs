//! Python bindings: a Battle that speaks the same protocol as @pkmn/sim's Battle.
//!
//! Output mirrors sim/src/host.mjs: after each call, `take_updates()` returns the new
//! protocol lines split into what p1, p2 and a spectator see (|split| resolved), plus the
//! latest |request| JSON per side and any |error| lines from rejected choices.
use pokemon_showdown::battle::TeamFormat;
use pokemon_showdown::dex_data::SideID;
use pokemon_showdown::{Battle as RsBattle, BattleOptions, PlayerOptions, PRNGSeed, ID};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::{Arc, Mutex};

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

#[pymodule]
fn pokesim_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Battle>()?;
    m.add_function(wrap_pyfunction!(smoke, m)?)?;
    m.add("SHOWDOWN_VERSION", "@pkmn/sim 0.11.2")?;
    Ok(())
}
