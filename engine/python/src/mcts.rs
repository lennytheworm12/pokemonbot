//! Wavefront Simultaneous-Move MCTS (Decoupled PUCT + Virtual Loss + Progressive Chance Widening)
//! living entirely in Rust with a persistent thread pool so `!Send` `RsBattle` instances never cross
//! thread boundaries (zero `unsafe`) and `FeatureCalc` caches stay warm across waves and decisions.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use pokemon_showdown::battle::{Battle as RsBattle, BattleSnapshot, OppRevealMask};
use pokemon_showdown::dex_data::SideID;
use pokemon_showdown::side::RequestState;
use pokemon_showdown::PRNGSeed;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::Value;

use crate::encode::NativeEncoderInner;
use crate::features::FeatureCalc;
use crate::{side_id_pure, step_resolve_inner, NativeEncoder};

pub const N_ACTIONS: usize = 13;
pub const OPP_PASS_ACTION: u8 = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeKind {
    Normal,
    MyForceSwitch,
    Terminal,
}

#[inline]
fn json_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map_or(false, |x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
    }
}

#[inline]
fn cond_fainted(cond: &str) -> bool {
    cond.ends_with(" fnt") || cond.starts_with('0')
}

/// Extract legal action indices `0..13` directly from a side's active request JSON, matching
/// `src/pokebot/actions.py::legal_actions` and `encode.rs`.
pub(crate) fn legal_action_indices(battle: &RsBattle, sid: SideID) -> Vec<u8> {
    let s = &battle.sides[sid.index()];
    if battle.ended || s.request_state == RequestState::None {
        return Vec::new();
    }
    let Some(ref req) = s.active_request_json else {
        return Vec::new();
    };
    if json_truthy(req.get("wait")) || json_truthy(req.get("teamPreview")) {
        return Vec::new();
    }
    let Some(party) = req
        .get("side")
        .and_then(|sv| sv.get("pokemon"))
        .and_then(|pv| pv.as_array())
    else {
        return Vec::new();
    };

    let mut mask = [false; N_ACTIONS];
    if json_truthy(req.get("forceSwitch")) {
        let fs0 = req
            .get("forceSwitch")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first());
        if json_truthy(fs0) && !party.is_empty() {
            let reviving = json_truthy(party[0].get("reviving"));
            for (pos, p) in party.iter().enumerate().skip(1) {
                let idx = 8 + pos - 1;
                if idx >= N_ACTIONS {
                    break;
                }
                let cond = p.get("condition").and_then(|v| v.as_str()).unwrap_or("");
                if cond_fainted(cond) == reviving {
                    mask[idx] = true;
                }
            }
        }
    } else if let Some(ar) = req
        .get("active")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
    {
        let mut move_indices = Vec::with_capacity(4);
        let mut special_lock = false;
        if let Some(mvs) = ar.get("moves").and_then(|v| v.as_array()) {
            for (slot, m) in mvs.iter().enumerate() {
                if slot >= 4 {
                    break;
                }
                let disabled = json_truthy(m.get("disabled"));
                let pp = m.get("pp").and_then(|v| v.as_i64()).unwrap_or(1);
                let mid = m.get("id").and_then(|v| v.as_str()).unwrap_or("");
                if mid == "struggle" || mid == "recharge" {
                    special_lock = true;
                }
                if disabled || (pp == 0 && mid != "struggle") {
                    continue;
                }
                move_indices.push(slot);
                mask[slot] = true;
            }
        }
        if json_truthy(ar.get("canTerastallize")) && !special_lock {
            for &idx in &move_indices {
                mask[4 + idx] = true;
            }
        }
        let is_trapped =
            json_truthy(ar.get("trapped")) || json_truthy(ar.get("maybeTrapped"));
        if !is_trapped {
            for (pos, p) in party.iter().enumerate().skip(1) {
                let idx = 8 + pos - 1;
                if idx >= N_ACTIONS {
                    break;
                }
                let is_act = json_truthy(p.get("active"));
                let cond = p.get("condition").and_then(|v| v.as_str()).unwrap_or("");
                if !is_act && !cond_fainted(cond) {
                    mask[idx] = true;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(N_ACTIONS);
    for (i, &ok) in mask.iter().enumerate() {
        if ok {
            out.push(i as u8);
        }
    }
    out
}

#[inline]
fn action_to_choice(action: u8, is_force_switch: bool) -> &'static str {
    match action {
        0 => "move 1",
        1 => "move 2",
        2 => "move 3",
        3 => "move 4",
        4 => "move 1 terastallize",
        5 => "move 2 terastallize",
        6 => "move 3 terastallize",
        7 => "move 4 terastallize",
        8 => "switch 2",
        9 => "switch 3",
        10 => "switch 4",
        11 => "switch 5",
        12 => "switch 6",
        OPP_PASS_ACTION => {
            if is_force_switch {
                "default"
            } else {
                "pass"
            }
        }
        _ => "default",
    }
}

#[inline]
fn terminal_payoff(battle: &RsBattle, my_sid: SideID) -> f64 {
    let my_name = if my_sid == SideID::P1 { "p1" } else { "p2" };
    match battle.winner.as_deref() {
        Some(w) if w == my_name => 1.0,
        Some("") | None => 0.5,
        _ => 0.0,
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic Common-Random-Numbers PRNG seed for `(world_seed, parent_node_id, bucket)`.
/// Sharing `(parent_node_id, bucket)` across sibling `(ai, bi)` actions cancels crit/damage-roll
/// variance when comparing moves from the same state, while distinct buckets average out RNG.
#[inline]
fn child_prng_seed(world_seed: u64, parent_node: u32, bucket: usize) -> PRNGSeed {
    let h1 = splitmix64(
        world_seed
            ^ ((parent_node as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((bucket as u64).wrapping_mul(0x517c_c1b7_2722_0a95)),
    );
    let h2 = splitmix64(h1 ^ 0xd1b5_4a32_d192_ed03);
    let s0 = (h1 & 0xffff) as u32;
    let s1 = ((h1 >> 16) & 0xffff) as u32;
    let s2 = (h2 & 0xffff) as u32;
    let s3 = ((h2 >> 16) & 0xffff) as u32;
    let s0 = if (s0 | s1 | s2 | s3) == 0 { 1 } else { s0 };
    PRNGSeed::Gen5([s0, s1, s2, s3])
}

/// Masked softmax + top-p / top-k pruning on a 13-element logit row.
fn prune_logits_to_priors(
    logits: &[f32],
    legal: &[u8],
    max_k: usize,
    cum_prob: f64,
    min_k: usize,
) -> (Vec<u8>, Vec<f32>) {
    if legal.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut max_l = f64::NEG_INFINITY;
    for &a in legal {
        let v = logits.get(a as usize).copied().unwrap_or(-1e9) as f64;
        if v > max_l {
            max_l = v;
        }
    }
    let mut scored: Vec<(u8, f64)> = Vec::with_capacity(legal.len());
    let mut sum_ex = 0.0_f64;
    for &a in legal {
        let v = logits.get(a as usize).copied().unwrap_or(-1e9) as f64;
        let ex = (v - max_l).exp();
        scored.push((a, ex));
        sum_ex += ex;
    }
    if sum_ex <= 0.0 || !sum_ex.is_finite() {
        let u = 1.0 / (legal.len() as f64);
        for item in &mut scored {
            item.1 = u;
        }
    } else {
        for item in &mut scored {
            item.1 /= sum_ex;
        }
    }
    // Deterministic descending sort (tie-break by action index ascending).
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let limit = scored.len().min(max_k.max(1));
    let floor = limit.min(min_k.max(1));
    let keep = if cum_prob >= 1.0 || limit <= floor {
        limit
    } else {
        let mut csum = 0.0_f64;
        let mut k = limit;
        for (idx, &(_, p)) in scored.iter().take(limit).enumerate() {
            csum += p;
            if csum >= cum_prob {
                k = (idx + 1).max(floor);
                break;
            }
        }
        k.min(limit)
    };

    let mut actions = Vec::with_capacity(keep);
    let mut priors = Vec::with_capacity(keep);
    let mut kept_sum = 0.0_f64;
    for &(a, p) in scored.iter().take(keep) {
        actions.push(a);
        kept_sum += p;
    }
    if kept_sum <= 0.0 || !kept_sum.is_finite() {
        let u = 1.0_f32 / (keep as f32);
        priors.resize(keep, u);
    } else {
        for &(_, p) in scored.iter().take(keep) {
            priors.push((p / kept_sum) as f32);
        }
    }
    (actions, priors)
}

struct MctsNode {
    parent: Option<u32>,
    depth: u16,
    kind: NodeKind,
    expanded: bool,
    pending_eval: bool,
    pending_eval_slot: usize,
    battle: Option<RsBattle>,
    terminal_value: f64,
    init_value: f64,
    // Legal actions detected at node creation (used when expanding on ApplyWave).
    raw_my_legal: Vec<u8>,
    raw_opp_legal: Vec<u8>,
    // Pruned actions & priors once expanded.
    my_actions: Vec<u8>,
    opp_actions: Vec<u8>,
    my_prior: Vec<f32>,
    opp_prior: Vec<f32>,
    // Decoupled PUCT stats.
    my_n: Vec<u32>,
    my_w: Vec<f64>,
    my_vl: Vec<u32>,
    opp_n: Vec<u32>,
    opp_w: Vec<f64>,
    opp_vl: Vec<u32>,
    total_n: u32,
    total_vl: u32,
    // Pair-level virtual loss (avoids decoupled diagonal bias `(0,0),(1,1),(2,2)` within a wave).
    pair_n: Vec<u32>,
    pair_w: Vec<f64>,
    pair_vl: Vec<u32>,
    pair_children: Vec<Vec<u32>>,
}

impl MctsNode {
    fn new_terminal(parent: Option<u32>, depth: u16, value: f64) -> Self {
        Self {
            parent,
            depth,
            kind: NodeKind::Terminal,
            expanded: true,
            pending_eval: false,
            pending_eval_slot: 0,
            battle: None,
            terminal_value: value,
            init_value: value,
            raw_my_legal: Vec::new(),
            raw_opp_legal: Vec::new(),
            my_actions: Vec::new(),
            opp_actions: Vec::new(),
            my_prior: Vec::new(),
            opp_prior: Vec::new(),
            my_n: Vec::new(),
            my_w: Vec::new(),
            my_vl: Vec::new(),
            opp_n: Vec::new(),
            opp_w: Vec::new(),
            opp_vl: Vec::new(),
            total_n: 0,
            total_vl: 0,
            pair_n: Vec::new(),
            pair_w: Vec::new(),
            pair_vl: Vec::new(),
            pair_children: Vec::new(),
        }
    }

    fn new_unexpanded(
        parent: Option<u32>,
        depth: u16,
        kind: NodeKind,
        battle: RsBattle,
        raw_my_legal: Vec<u8>,
        raw_opp_legal: Vec<u8>,
    ) -> Self {
        Self {
            parent,
            depth,
            kind,
            expanded: false,
            pending_eval: false,
            pending_eval_slot: 0,
            battle: Some(battle),
            terminal_value: 0.5,
            init_value: 0.5,
            raw_my_legal,
            raw_opp_legal,
            my_actions: Vec::new(),
            opp_actions: Vec::new(),
            my_prior: Vec::new(),
            opp_prior: Vec::new(),
            my_n: Vec::new(),
            my_w: Vec::new(),
            my_vl: Vec::new(),
            opp_n: Vec::new(),
            opp_w: Vec::new(),
            opp_vl: Vec::new(),
            total_n: 0,
            total_vl: 0,
            pair_n: Vec::new(),
            pair_w: Vec::new(),
            pair_vl: Vec::new(),
            pair_children: Vec::new(),
        }
    }

    fn expand_with_priors(
        &mut self,
        my_actions: Vec<u8>,
        my_prior: Vec<f32>,
        opp_actions: Vec<u8>,
        opp_prior: Vec<f32>,
        init_value: f64,
    ) {
        let a = my_actions.len();
        let b = opp_actions.len();
        self.my_actions = my_actions;
        self.my_prior = my_prior;
        self.opp_actions = opp_actions;
        self.opp_prior = opp_prior;
        self.init_value = init_value.clamp(0.0, 1.0);
        self.my_n = vec![0; a];
        self.my_w = vec![0.0; a];
        self.my_vl = vec![0; a];
        self.opp_n = vec![0; b];
        self.opp_w = vec![0.0; b];
        self.opp_vl = vec![0; b];
        self.pair_n = vec![0; a * b];
        self.pair_w = vec![0.0; a * b];
        self.pair_vl = vec![0; a * b];
        self.pair_children = vec![Vec::new(); a * b];
        self.expanded = true;
        self.pending_eval = false;
    }

    /// Select simultaneous action pair `(ai, bi)` using joint Nash-support PUCT with pair-level
    /// virtual loss, avoiding the diagonal pairing bias `(0,0),(1,1),(2,2)` of decoupled VL.
    fn select_pair(&self, c_puct: f64, fpu_reduction: f64) -> (usize, usize) {
        let a_len = self.my_actions.len();
        let b_len = self.opp_actions.len();
        if a_len == 0 || b_len == 0 {
            return (0, 0);
        }
        let n_eff = (self.total_n + self.total_vl).max(1) as f64;
        let sqrt_n = n_eff.sqrt();

        let my_v_mean = if self.total_n > 0 {
            let sum_w: f64 = self.my_w.iter().sum();
            let sum_n: u32 = self.my_n.iter().sum();
            if sum_n > 0 {
                sum_w / (sum_n as f64)
            } else {
                self.init_value
            }
        } else {
            self.init_value
        };
        let fpu_me = (my_v_mean - fpu_reduction).clamp(0.0, 1.0);

        if self.kind != NodeKind::Normal || b_len <= 1 {
            let mut best_i = 0_usize;
            let mut best_score = f64::NEG_INFINITY;
            for i in 0..a_len {
                let n_a = self.my_n[i] + self.pair_vl[i];
                let q = if self.my_n[i] == 0 {
                    fpu_me
                } else {
                    self.my_w[i] / (self.my_n[i] as f64)
                };
                let u = c_puct * (self.my_prior[i] as f64) * sqrt_n / (1.0 + n_a as f64);
                let vl_pen = 0.25 * (self.pair_vl[i] as f64);
                let s = q + u - vl_pen;
                if s > best_score {
                    best_score = s;
                    best_i = i;
                }
            }
            return (best_i, 0);
        }

        let opp_v_mean = if self.total_n > 0 {
            let sum_w: f64 = self.opp_w.iter().sum();
            let sum_n: u32 = self.opp_n.iter().sum();
            if sum_n > 0 {
                sum_w / (sum_n as f64)
            } else {
                1.0 - self.init_value
            }
        } else {
            1.0 - self.init_value
        };
        let fpu_opp = (opp_v_mean - fpu_reduction).clamp(0.0, 1.0);

        let mut q_me_arr = [0.0_f64; N_ACTIONS];
        for i in 0..a_len {
            q_me_arr[i] = if self.my_n[i] > 0 {
                self.my_w[i] / (self.my_n[i] as f64)
            } else {
                fpu_me
            };
        }
        let mut q_opp_arr = [0.0_f64; N_ACTIONS];
        for j in 0..b_len {
            q_opp_arr[j] = if self.opp_n[j] > 0 {
                self.opp_w[j] / (self.opp_n[j] as f64)
            } else {
                fpu_opp
            };
        }

        let mut best_i = 0_usize;
        let mut best_j = 0_usize;
        let mut best_score = f64::NEG_INFINITY;
        for i in 0..a_len {
            let pm = self.my_prior[i] as f64;
            let qm = q_me_arr[i];
            let row_off = i * b_len;
            for j in 0..b_len {
                let pidx = row_off + j;
                let po = self.opp_prior[j] as f64;
                let n_ab = (self.pair_n[pidx] + self.pair_vl[pidx]) as f64;
                let prior_ab = (pm * po).sqrt();
                let u = c_puct * prior_ab * sqrt_n / (1.0 + n_ab);
                let vl_pen = 0.25 * (self.pair_vl[pidx] as f64);
                let s = qm + q_opp_arr[j] + u - vl_pen;
                if s > best_score {
                    best_score = s;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        (best_i, best_j)
    }
}

/// Fast single-node piKL equilibrium solver returning `(value, pi_me, pi_opp)` matching `solver.py`.
fn pikl_node_solve(
    q_mat: &[f64],
    a: usize,
    b: usize,
    my_prior: &[f32],
    opp_prior: &[f32],
    lam_me: f64,
    lam_opp: f64,
    iters: usize,
) -> (f64, [f64; N_ACTIONS], [f64; N_ACTIONS]) {
    let mut pi_me = [0.0_f64; N_ACTIONS];
    let mut pi_opp = [0.0_f64; N_ACTIONS];
    if a == 0 || b == 0 {
        return (0.5, pi_me, pi_opp);
    }
    if a == 1 && b == 1 {
        pi_me[0] = 1.0;
        pi_opp[0] = 1.0;
        return (q_mat[0].clamp(0.0, 1.0), pi_me, pi_opp);
    }
    if b == 1 {
        pi_opp[0] = 1.0;
        if lam_me > 0.0 {
            let mut max_x = f64::NEG_INFINITY;
            let mut xs = [0.0_f64; N_ACTIONS];
            for i in 0..a {
                let lp = (my_prior[i].max(1e-12) as f64).ln();
                let x = q_mat[i] / lam_me + lp;
                xs[i] = x;
                if x > max_x {
                    max_x = x;
                }
            }
            let mut sum = 0.0_f64;
            let mut val = 0.0_f64;
            for i in 0..a {
                let e = (xs[i] - max_x).exp();
                pi_me[i] = e;
                sum += e;
                val += e * q_mat[i];
            }
            let inv = 1.0 / sum.max(1e-12);
            for i in 0..a {
                pi_me[i] *= inv;
            }
            return ((val * inv).clamp(0.0, 1.0), pi_me, pi_opp);
        }
        let mut best_i = 0_usize;
        let mut best = f64::NEG_INFINITY;
        for i in 0..a {
            if q_mat[i] > best {
                best = q_mat[i];
                best_i = i;
            }
        }
        pi_me[best_i] = 1.0;
        return (best.clamp(0.0, 1.0), pi_me, pi_opp);
    }
    if a == 1 {
        pi_me[0] = 1.0;
        if lam_opp > 0.0 {
            let mut max_x = f64::NEG_INFINITY;
            let mut xs = [0.0_f64; N_ACTIONS];
            for j in 0..b {
                let lp = (opp_prior[j].max(1e-12) as f64).ln();
                let x = (-q_mat[j]) / lam_opp + lp;
                xs[j] = x;
                if x > max_x {
                    max_x = x;
                }
            }
            let mut sum = 0.0_f64;
            let mut val = 0.0_f64;
            for j in 0..b {
                let e = (xs[j] - max_x).exp();
                pi_opp[j] = e;
                sum += e;
                val += e * q_mat[j];
            }
            let inv = 1.0 / sum.max(1e-12);
            for j in 0..b {
                pi_opp[j] *= inv;
            }
            return ((val * inv).clamp(0.0, 1.0), pi_me, pi_opp);
        }
        let mut worst_j = 0_usize;
        let mut worst = f64::INFINITY;
        for j in 0..b {
            if q_mat[j] < worst {
                worst = q_mat[j];
                worst_j = j;
            }
        }
        pi_opp[worst_j] = 1.0;
        return (worst.clamp(0.0, 1.0), pi_me, pi_opp);
    }

    let lm = lam_me.max(1e-4);
    let lo = lam_opp.max(1e-4);
    let n_it = iters.max(1);

    let mut log_me = [0.0_f64; N_ACTIONS];
    let mut log_opp = [0.0_f64; N_ACTIONS];
    let mut sigma = [0.0_f64; N_ACTIONS];
    let mut tau = [0.0_f64; N_ACTIONS];
    for i in 0..a {
        let p = my_prior[i].max(1e-12) as f64;
        sigma[i] = p;
        log_me[i] = p.ln();
    }
    for j in 0..b {
        let q = opp_prior[j].max(1e-12) as f64;
        tau[j] = q;
        log_opp[j] = q.ln();
    }

    let mut u_acc = [0.0_f64; N_ACTIONS];
    let mut l_acc = [0.0_f64; N_ACTIONS];
    let mut sigma_sum = [0.0_f64; N_ACTIONS];
    let mut tau_sum = [0.0_f64; N_ACTIONS];
    let mut total_w = 0.0_f64;

    for t in 1..=n_it {
        let tf = t as f64;
        let mut max_o = f64::NEG_INFINITY;
        let mut xo = [0.0_f64; N_ACTIONS];
        for j in 0..b {
            let mut loss = 0.0_f64;
            for i in 0..a {
                loss += sigma[i] * q_mat[i * b + j];
            }
            l_acc[j] += loss;
            let x = -(l_acc[j] / tf) / lo + log_opp[j];
            xo[j] = x;
            if x > max_o {
                max_o = x;
            }
        }
        let mut sum_o = 0.0_f64;
        for j in 0..b {
            tau[j] = (xo[j] - max_o).exp();
            sum_o += tau[j];
        }
        for j in 0..b {
            tau[j] /= sum_o.max(1e-12);
        }

        let mut max_m = f64::NEG_INFINITY;
        let mut xm = [0.0_f64; N_ACTIONS];
        for i in 0..a {
            let mut u = 0.0_f64;
            for j in 0..b {
                u += q_mat[i * b + j] * tau[j];
            }
            u_acc[i] += u;
            let x = (u_acc[i] / tf) / lm + log_me[i];
            xm[i] = x;
            if x > max_m {
                max_m = x;
            }
        }
        let mut sum_m = 0.0_f64;
        for i in 0..a {
            sigma[i] = (xm[i] - max_m).exp();
            sum_m += sigma[i];
        }
        for i in 0..a {
            sigma[i] /= sum_m.max(1e-12);
        }

        for i in 0..a {
            sigma_sum[i] += tf * sigma[i];
        }
        for j in 0..b {
            tau_sum[j] += tf * tau[j];
        }
        total_w += tf;
    }

    for i in 0..a {
        pi_me[i] = sigma_sum[i] / total_w;
    }
    for j in 0..b {
        pi_opp[j] = tau_sum[j] / total_w;
    }
    let mut ev = 0.0_f64;
    for i in 0..a {
        for j in 0..b {
            ev += pi_me[i] * pi_opp[j] * q_mat[i * b + j];
        }
    }
    (ev.clamp(0.0, 1.0), pi_me, pi_opp)
}

#[inline]
fn pikl_node_value(
    q_mat: &[f64],
    a: usize,
    b: usize,
    my_prior: &[f32],
    opp_prior: &[f32],
    lam_me: f64,
    lam_opp: f64,
    iters: usize,
) -> f64 {
    pikl_node_solve(q_mat, a, b, my_prior, opp_prior, lam_me, lam_opp, iters).0
}

struct PendingLeafLocal {
    tree_local_idx: usize,
    node_id: u32,
    needs_opp: bool,
    opp_eval_pos: Option<usize>,
}

struct PendingRootCellLocal {
    tree_local_idx: usize,
    eval_slot: usize,
    ai: usize,
    bi: usize,
}

struct PendingDescentLocal {
    tree_local_idx: usize,
    eval_slot: usize,
    path: Vec<(u32, usize, usize)>,
}

struct WorldTree {
    global_idx: usize,
    my_sid: SideID,
    opp_sid: SideID,
    reveal_mask: Option<OppRevealMask>,
    belief_bytes: Option<Vec<u8>>,
    patch_belief: bool,
    world_seed: u64,
    sim_budget: u32,
    sims_done: u32,
    max_depth_reached: u16,
    chance_widens: u32,
    nodes: Vec<MctsNode>,
}

impl WorldTree {
    fn is_active(&self) -> bool {
        self.sims_done < self.sim_budget
            && !self.nodes.is_empty()
            && self.nodes[0].kind != NodeKind::Terminal
    }

    /// Compute exact bottom-up piKL values & top-down equilibrium reach probabilities across all
    /// complete subgame nodes. Every expanded internal node has all its `(a, b)` cells populated,
    /// eliminating sparse-matrix optimism bias.
    fn compute_equilibrium_reaches(
        &self,
        lam_me: f64,
        lam_opp: f64,
        backup_iters: usize,
        prior_mix: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<[f64; N_ACTIONS]>, Vec<[f64; N_ACTIONS]>) {
        let n_nodes = self.nodes.len();
        let mut node_vals = vec![0.5_f64; n_nodes];
        let mut pi_me_all = vec![[0.0_f64; N_ACTIONS]; n_nodes];
        let mut pi_opp_all = vec![[0.0_f64; N_ACTIONS]; n_nodes];
        let mut q_scratch = Vec::with_capacity(N_ACTIONS * N_ACTIONS);

        for nid in (0..n_nodes).rev() {
            let node = &self.nodes[nid];
            if node.kind == NodeKind::Terminal {
                node_vals[nid] = node.terminal_value;
                continue;
            }
            let has_child = node.expanded && node.pair_children.iter().any(|c| !c.is_empty());
            if !has_child {
                node_vals[nid] = node.init_value;
                continue;
            }
            let na = node.my_actions.len();
            let nb = node.opp_actions.len();
            q_scratch.clear();
            q_scratch.resize(na * nb, node.init_value);
            for pidx in 0..(na * nb) {
                let kids = &node.pair_children[pidx];
                if !kids.is_empty() {
                    let mut s = 0.0_f64;
                    for &cid in kids {
                        s += node_vals[cid as usize];
                    }
                    q_scratch[pidx] = s / (kids.len() as f64);
                }
            }
            let (ev, pm, po) = pikl_node_solve(
                &q_scratch,
                na,
                nb,
                &node.my_prior,
                &node.opp_prior,
                lam_me,
                lam_opp,
                backup_iters,
            );
            node_vals[nid] = ev;
            pi_me_all[nid] = pm;
            pi_opp_all[nid] = po;
        }

        // Top-down reach propagation (topological order: parent_id < child_id always).
        let mut reach = vec![0.0_f64; n_nodes];
        if n_nodes > 0 {
            reach[0] = 1.0;
        }
        let pmix = prior_mix.clamp(0.0, 1.0);
        let emix = 1.0 - pmix;
        for nid in 0..n_nodes {
            let r = reach[nid];
            if r <= 0.0 {
                continue;
            }
            let node = &self.nodes[nid];
            if !node.expanded || node.kind == NodeKind::Terminal {
                continue;
            }
            let na = node.my_actions.len();
            let nb = node.opp_actions.len();
            for ai in 0..na {
                let pa = emix * pi_me_all[nid][ai] + pmix * (node.my_prior[ai] as f64);
                if pa <= 0.0 {
                    continue;
                }
                for bi in 0..nb {
                    let pb = emix * pi_opp_all[nid][bi] + pmix * (node.opp_prior[bi] as f64);
                    if pb <= 0.0 {
                        continue;
                    }
                    let kids = &node.pair_children[ai * nb + bi];
                    if !kids.is_empty() {
                        let share = r * pa * pb / (kids.len() as f64);
                        for &cid in kids {
                            reach[cid as usize] += share;
                        }
                    }
                }
            }
        }
        (node_vals, reach, pi_me_all, pi_opp_all)
    }

    fn ancestors_excluding_root(&self, parent_node_id: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cur = parent_node_id;
        while cur != 0 {
            out.push(cur);
            match self.nodes[cur as usize].parent {
                Some(p) => cur = p,
                None => break,
            }
        }
        out.reverse();
        out
    }

    fn backup_path(&mut self, path: &[(u32, usize, usize)], value: f64, remove_vl: bool) {
        let v = value.clamp(0.0, 1.0);
        let opp_v = 1.0 - v;
        for &(nid, ai, bi) in path {
            let node = &mut self.nodes[nid as usize];
            let b_len = node.opp_actions.len();
            let pidx = ai * b_len + bi;
            if remove_vl {
                node.total_vl = node.total_vl.saturating_sub(1);
                node.my_vl[ai] = node.my_vl[ai].saturating_sub(1);
                node.opp_vl[bi] = node.opp_vl[bi].saturating_sub(1);
                node.pair_vl[pidx] = node.pair_vl[pidx].saturating_sub(1);
            }
            node.total_n += 1;
            node.my_n[ai] += 1;
            node.my_w[ai] += v;
            node.opp_n[bi] += 1;
            node.opp_w[bi] += opp_v;
            node.pair_n[pidx] += 1;
            node.pair_w[pidx] += v;
        }
    }

    fn extract_root(
        &self,
        fpu_reduction: f64,
        lam_me: f64,
        lam_opp: f64,
        backup_iters: usize,
        pikl_backup: bool,
    ) -> RootExtractData {
        if self.nodes.is_empty() {
            return RootExtractData {
                global_idx: self.global_idx,
                my_actions: Vec::new(),
                opp_actions: Vec::new(),
                q_matrix: Vec::new(),
                pair_n: Vec::new(),
                my_n: Vec::new(),
                opp_n: Vec::new(),
                sims_done: self.sims_done,
                nodes_created: 0,
                max_depth_reached: 0,
                chance_widens: 0,
            };
        }
        let root = &self.nodes[0];
        let a_len = root.my_actions.len();
        let b_len = root.opp_actions.len();
        let mut q_matrix = vec![0.5_f64; a_len * b_len];
        if root.kind == NodeKind::Terminal {
            for q in &mut q_matrix {
                *q = root.terminal_value;
            }
        } else if pikl_backup {
            // Bottom-up exact piKL equilibrium backup across the entire tree.
            // Because children are always appended after parents, reverse index order is topological.
            let n_nodes = self.nodes.len();
            let mut node_vals = vec![0.5_f64; n_nodes];
            let mut q_scratch = Vec::with_capacity(N_ACTIONS * N_ACTIONS);
            for nid in (1..n_nodes).rev() {
                let node = &self.nodes[nid];
                if node.kind == NodeKind::Terminal {
                    node_vals[nid] = node.terminal_value;
                    continue;
                }
                let has_child = node.expanded && node.pair_children.iter().any(|c| !c.is_empty());
                if !has_child {
                    node_vals[nid] = node.init_value;
                    continue;
                }
                let na = node.my_actions.len();
                let nb = node.opp_actions.len();
                q_scratch.clear();
                q_scratch.resize(na * nb, node.init_value);
                for pidx in 0..(na * nb) {
                    let kids = &node.pair_children[pidx];
                    if !kids.is_empty() {
                        let mut s = 0.0_f64;
                        for &cid in kids {
                            s += node_vals[cid as usize];
                        }
                        q_scratch[pidx] = s / (kids.len() as f64);
                    }
                }
                node_vals[nid] = pikl_node_value(
                    &q_scratch,
                    na,
                    nb,
                    &node.my_prior,
                    &node.opp_prior,
                    lam_me,
                    lam_opp,
                    backup_iters,
                );
            }

            let fallback_unvisited = (root.init_value - fpu_reduction).clamp(0.0, 1.0);
            for ai in 0..a_len {
                let my_q = if root.my_n[ai] > 0 {
                    Some(root.my_w[ai] / (root.my_n[ai] as f64))
                } else {
                    None
                };
                for bi in 0..b_len {
                    let pidx = ai * b_len + bi;
                    let kids = &root.pair_children[pidx];
                    let q = if !kids.is_empty() {
                        let mut s = 0.0_f64;
                        for &cid in kids {
                            s += node_vals[cid as usize];
                        }
                        s / (kids.len() as f64)
                    } else if root.pair_n[pidx] > 0 {
                        root.pair_w[pidx] / (root.pair_n[pidx] as f64)
                    } else {
                        let opp_q_me = if root.opp_n[bi] > 0 {
                            Some(1.0 - root.opp_w[bi] / (root.opp_n[bi] as f64))
                        } else {
                            None
                        };
                        match (my_q, opp_q_me) {
                            (Some(mq), Some(oq)) => 0.5 * (mq + oq),
                            (Some(mq), None) => mq,
                            (None, _) => fallback_unvisited,
                        }
                    };
                    q_matrix[pidx] = q.clamp(0.0, 1.0);
                }
            }
        } else {
            let fallback_unvisited = (root.init_value - fpu_reduction).clamp(0.0, 1.0);
            for ai in 0..a_len {
                let my_q = if root.my_n[ai] > 0 {
                    Some(root.my_w[ai] / (root.my_n[ai] as f64))
                } else {
                    None
                };
                for bi in 0..b_len {
                    let pidx = ai * b_len + bi;
                    let q = if root.pair_n[pidx] > 0 {
                        root.pair_w[pidx] / (root.pair_n[pidx] as f64)
                    } else {
                        let opp_q_me = if root.opp_n[bi] > 0 {
                            Some(1.0 - root.opp_w[bi] / (root.opp_n[bi] as f64))
                        } else {
                            None
                        };
                        match (my_q, opp_q_me) {
                            (Some(mq), Some(oq)) => 0.5 * (mq + oq),
                            (Some(mq), None) => mq,
                            (None, _) => fallback_unvisited,
                        }
                    };
                    q_matrix[pidx] = q.clamp(0.0, 1.0);
                }
            }
        }
        RootExtractData {
            global_idx: self.global_idx,
            my_actions: root.my_actions.clone(),
            opp_actions: root.opp_actions.clone(),
            q_matrix,
            pair_n: root.pair_n.clone(),
            my_n: root.my_n.clone(),
            opp_n: root.opp_n.clone(),
            sims_done: self.sims_done,
            nodes_created: self.nodes.len() as u32,
            max_depth_reached: self.max_depth_reached,
            chance_widens: self.chance_widens,
        }
    }
}

struct InitTaskMsg {
    global_idx: usize,
    snapshot_json: String,
    my_side: String,
    reveal_mask_json: Option<String>,
    belief_bytes: Option<Vec<u8>>,
    seed: u64,
    sim_budget: u32,
    patch_belief: bool,
}

struct InitResultMsg {
    global_idx: usize,
    my_legal: Vec<u8>,
    opp_legal: Vec<u8>,
    opp_wire: Option<Vec<u8>>,
    ended: bool,
    winner: Option<String>,
    my_fs: bool,
}

struct RootPriorMsg {
    global_idx: usize,
    my_actions: Vec<u8>,
    my_prior: Vec<f32>,
    opp_actions: Vec<u8>,
    opp_prior: Vec<f32>,
    root_value: f64,
}

#[derive(Clone, Copy)]
struct StepWaveCfg {
    max_depth: u16,
    c_puct: f64,
    fpu_reduction: f64,
    root_fpu_reduction: f64,
    widen_2: u32,
    widen_3: u32,
    max_chance: usize,
    max_switches: usize,
    is_final_wave: bool,
}

struct WorkerWaveOut {
    tree_ids: Vec<usize>,
    node_ids: Vec<u32>,
    prev_actions: Vec<u8>,
    ancestor_ids: Vec<Vec<u32>>,
    my_wire: Vec<u8>,
    opp_eval_local_indices: Vec<usize>,
    opp_wire: Vec<u8>,
    active_trees: usize,
    terminal_hits: usize,
    step_errors: usize,
}

struct WorkerApplyIn {
    values: Vec<f64>,
    my_logits: Vec<f32>,
    opp_logits: Vec<f32>,
    internal_our_actions: usize,
    internal_opp_actions: usize,
    internal_cum_prob: f64,
}

struct RootExtractData {
    global_idx: usize,
    my_actions: Vec<u8>,
    opp_actions: Vec<u8>,
    q_matrix: Vec<f64>,
    pair_n: Vec<u32>,
    my_n: Vec<u32>,
    opp_n: Vec<u32>,
    sims_done: u32,
    nodes_created: u32,
    max_depth_reached: u16,
    chance_widens: u32,
}

#[derive(Clone, Copy)]
struct FrontierWaveCfg {
    max_depth: u16,
    d1_branch_ours: usize,
    d1_branch_opps: usize,
    deep_branch_ours: usize,
    deep_branch_opps: usize,
    lam_me: f64,
    lam_opp: f64,
    backup_iters: usize,
    prior_mix: f64,
    depth_decay: f64,
    root_chance_samples: usize,
    root_chance_min_reach: f64,
    max_switches: usize,
    is_final_wave: bool,
}

#[derive(Clone, Copy)]
struct ExtractCfg {
    fpu_reduction: f64,
    lam_me: f64,
    lam_opp: f64,
    backup_iters: usize,
    pikl_backup: bool,
}

struct WorkerState {
    enc: Arc<NativeEncoderInner>,
    opp_enc: Arc<NativeEncoderInner>,
    calc: FeatureCalc,
    trees: Vec<WorldTree>,
    pending_leaves: Vec<PendingLeafLocal>,
    pending_descents: Vec<PendingDescentLocal>,
    pending_root_cells: Vec<PendingRootCellLocal>,
    seeded_tree_locals: Vec<usize>,
    frontier_mode_pending: bool,
    debug_log: bool,
}

impl WorkerState {
    fn new(enc: Arc<NativeEncoderInner>, opp_enc: Arc<NativeEncoderInner>) -> Self {
        Self {
            enc,
            opp_enc,
            calc: FeatureCalc::new(),
            trees: Vec::new(),
            pending_leaves: Vec::new(),
            pending_descents: Vec::new(),
            pending_root_cells: Vec::new(),
            seeded_tree_locals: Vec::new(),
            frontier_mode_pending: false,
            debug_log: std::env::var_os("POKEBOT_MCTS_DEBUG").is_some(),
        }
    }

    fn init_trees(&mut self, tasks: Vec<InitTaskMsg>) -> Result<Vec<InitResultMsg>, String> {
        self.trees.clear();
        self.pending_leaves.clear();
        self.pending_descents.clear();
        self.pending_root_cells.clear();
        self.seeded_tree_locals.clear();
        self.frontier_mode_pending = false;
        let mut results = Vec::with_capacity(tasks.len());

        for t in tasks {
            let my_sid = side_id_pure(&t.my_side)?;
            let opp_sid = if my_sid == SideID::P1 {
                SideID::P2
            } else {
                SideID::P1
            };
            let mask: Option<OppRevealMask> = match t.reveal_mask_json {
                Some(ref j) => {
                    Some(serde_json::from_str(j).map_err(|e| format!("bad reveal mask json: {e}"))?)
                }
                None => None,
            };
            let snap: BattleSnapshot = serde_json::from_str(&t.snapshot_json)
                .map_err(|e| format!("bad snapshot json: {e}"))?;
            let battle = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                RsBattle::from_snapshot(&snap)
            }))
            .map_err(|_| "engine panicked while loading snapshot".to_string())??;

            let ended = battle.ended;
            let winner = if ended {
                Some(battle.winner.clone().unwrap_or_default())
            } else {
                None
            };
            let my_fs = !ended && battle.sides[my_sid.index()].request_state == RequestState::Switch;
            let my_legal = if ended {
                Vec::new()
            } else {
                legal_action_indices(&battle, my_sid)
            };
            let opp_legal = if ended || my_fs {
                Vec::new()
            } else {
                legal_action_indices(&battle, opp_sid)
            };

            let opp_wire = if !ended && !my_fs && !opp_legal.is_empty() {
                let mut buf = Vec::with_capacity(self.opp_enc.wire_bytes());
                self.opp_enc.encode_into(
                    &battle,
                    opp_sid,
                    &mut self.calc,
                    None,
                    false,
                    None,
                    false,
                    &mut buf,
                )?;
                Some(buf)
            } else {
                None
            };

            let root_node = if ended || my_legal.is_empty() {
                let tv = if ended {
                    terminal_payoff(&battle, my_sid)
                } else {
                    0.5
                };
                MctsNode::new_terminal(None, 0, tv)
            } else {
                let kind = if my_fs || opp_legal.is_empty() {
                    NodeKind::MyForceSwitch
                } else {
                    NodeKind::Normal
                };
                MctsNode::new_unexpanded(
                    None,
                    0,
                    kind,
                    battle,
                    my_legal.clone(),
                    opp_legal.clone(),
                )
            };

            let sim_budget = if root_node.kind == NodeKind::Terminal {
                0
            } else {
                t.sim_budget
            };
            self.trees.push(WorldTree {
                global_idx: t.global_idx,
                my_sid,
                opp_sid,
                reveal_mask: mask,
                belief_bytes: t.belief_bytes,
                patch_belief: t.patch_belief,
                world_seed: t.seed,
                sim_budget,
                sims_done: 0,
                max_depth_reached: 0,
                chance_widens: 0,
                nodes: vec![root_node],
            });

            results.push(InitResultMsg {
                global_idx: t.global_idx,
                my_legal,
                opp_legal,
                opp_wire,
                ended,
                winner,
                my_fs,
            });
        }
        Ok(results)
    }

    fn set_root_priors(&mut self, priors: Vec<RootPriorMsg>) {
        for p in priors {
            if let Some(tree) = self.trees.iter_mut().find(|tr| tr.global_idx == p.global_idx) {
                if let Some(root) = tree.nodes.get_mut(0) {
                    if root.kind == NodeKind::Terminal {
                        root.my_actions = p.my_actions;
                        root.opp_actions = if p.opp_actions.is_empty() {
                            vec![OPP_PASS_ACTION]
                        } else {
                            p.opp_actions
                        };
                        continue;
                    }
                    let (opp_acts, opp_pr) =
                        if root.kind == NodeKind::MyForceSwitch || p.opp_actions.is_empty() {
                            (vec![OPP_PASS_ACTION], vec![1.0_f32])
                        } else {
                            (p.opp_actions, p.opp_prior)
                        };
                    root.expand_with_priors(p.my_actions, p.my_prior, opp_acts, opp_pr, p.root_value);
                }
            }
        }
    }

    /// Wave 0: expand the full 1-ply `(my_actions x opp_actions)` grid at root (`node 0`) for
    /// every active tree using Common Random Numbers (`bucket = 0`), ensuring 100% root coverage.
    fn seed_root_grid(&mut self, max_depth: u16, max_switches: usize) -> Result<WorkerWaveOut, String> {
        self.pending_leaves.clear();
        self.pending_descents.clear();
        self.pending_root_cells.clear();
        self.seeded_tree_locals.clear();

        let my_wb = self.enc.wire_bytes();
        let opp_wb = self.opp_enc.wire_bytes();
        let est_cells: usize = self
            .trees
            .iter()
            .map(|t| {
                t.nodes
                    .first()
                    .map_or(0, |r| r.my_actions.len() * r.opp_actions.len())
            })
            .sum();

        let mut tree_ids = Vec::with_capacity(est_cells);
        let mut node_ids = Vec::with_capacity(est_cells);
        let mut prev_actions = Vec::with_capacity(est_cells);
        let mut ancestor_ids = Vec::with_capacity(est_cells);
        let mut my_wire = Vec::with_capacity(est_cells * my_wb);
        let mut opp_eval_local_indices = Vec::with_capacity(est_cells);
        let mut opp_wire = Vec::with_capacity(est_cells * opp_wb);
        let mut terminal_hits = 0_usize;
        let mut step_errors = 0_usize;

        for local_idx in 0..self.trees.len() {
            let tree = &mut self.trees[local_idx];
            if !tree.is_active() || !tree.nodes[0].expanded || tree.nodes[0].my_actions.is_empty() {
                continue;
            }
            let a_len = tree.nodes[0].my_actions.len();
            let b_len = tree.nodes[0].opp_actions.len();
            let total_cells = (a_len * b_len) as u32;
            let root_kind = tree.nodes[0].kind;
            let is_fs = root_kind == NodeKind::MyForceSwitch;
            let can_deepen = max_depth > 1 && tree.sim_budget > total_cells;
            let seed = child_prng_seed(tree.world_seed, 0, 0);

            self.seeded_tree_locals.push(local_idx);

            for ai in 0..a_len {
                let my_act = tree.nodes[0].my_actions[ai];
                let my_choice = action_to_choice(my_act, is_fs);
                for bi in 0..b_len {
                    let opp_act = tree.nodes[0].opp_actions[bi];
                    let opp_choice = action_to_choice(opp_act, is_fs);
                    let pidx = ai * b_len + bi;

                    let mut child_battle = match tree.nodes[0].battle.as_ref() {
                        Some(b) => b.deep_clone_for_search(),
                        None => {
                            step_errors += 1;
                            continue;
                        }
                    };
                    child_battle.reseed(seed.clone());

                    let step_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        step_resolve_inner(
                            &mut child_battle,
                            tree.my_sid,
                            my_choice,
                            opp_choice,
                            max_switches,
                            Some(&mut self.calc),
                        )
                    }));
                    let step_ok = matches!(step_res, Ok(Ok(())));

                    if !step_ok {
                        let fv = tree.nodes[0].init_value;
                        let cid = tree.nodes.len() as u32;
                        tree.nodes.push(MctsNode::new_terminal(Some(0), 1, fv));
                        tree.nodes[0].pair_children[pidx].push(cid);
                        tree.nodes[0].pair_n[pidx] = 1;
                        tree.nodes[0].pair_w[pidx] = fv;
                        tree.sims_done += 1;
                        step_errors += 1;
                        continue;
                    }

                    if tree.max_depth_reached < 1 {
                        tree.max_depth_reached = 1;
                    }

                    if child_battle.ended {
                        let tv = terminal_payoff(&child_battle, tree.my_sid);
                        let cid = tree.nodes.len() as u32;
                        tree.nodes.push(MctsNode::new_terminal(Some(0), 1, tv));
                        tree.nodes[0].pair_children[pidx].push(cid);
                        tree.nodes[0].pair_n[pidx] = 1;
                        tree.nodes[0].pair_w[pidx] = tv;
                        tree.sims_done += 1;
                        terminal_hits += 1;
                        continue;
                    }

                    let child_my_fs =
                        child_battle.sides[tree.my_sid.index()].request_state == RequestState::Switch;
                    let child_my_legal = legal_action_indices(&child_battle, tree.my_sid);
                    if child_my_legal.is_empty() {
                        let cid = tree.nodes.len() as u32;
                        tree.nodes.push(MctsNode::new_terminal(Some(0), 1, 0.5));
                        tree.nodes[0].pair_children[pidx].push(cid);
                        tree.nodes[0].pair_n[pidx] = 1;
                        tree.nodes[0].pair_w[pidx] = 0.5;
                        tree.sims_done += 1;
                        step_errors += 1;
                        continue;
                    }
                    let child_opp_legal = if child_my_fs {
                        Vec::new()
                    } else {
                        legal_action_indices(&child_battle, tree.opp_sid)
                    };
                    let child_kind = if child_my_fs || child_opp_legal.is_empty() {
                        NodeKind::MyForceSwitch
                    } else {
                        NodeKind::Normal
                    };

                    self.enc.encode_into(
                        &child_battle,
                        tree.my_sid,
                        &mut self.calc,
                        tree.reveal_mask.as_ref(),
                        false,
                        tree.belief_bytes.as_deref(),
                        tree.patch_belief,
                        &mut my_wire,
                    )?;

                    let needs_opp = can_deepen && child_kind == NodeKind::Normal;
                    let eval_slot = self.pending_leaves.len();
                    let opp_eval_pos = if needs_opp {
                        self.opp_enc.encode_into(
                            &child_battle,
                            tree.opp_sid,
                            &mut self.calc,
                            None,
                            false,
                            None,
                            false,
                            &mut opp_wire,
                        )?;
                        let pos = opp_eval_local_indices.len();
                        opp_eval_local_indices.push(eval_slot);
                        Some(pos)
                    } else {
                        None
                    };

                    let cid = tree.nodes.len() as u32;
                    let mut child_node = MctsNode::new_unexpanded(
                        Some(0),
                        1,
                        child_kind,
                        child_battle,
                        child_my_legal,
                        child_opp_legal,
                    );
                    if !can_deepen {
                        child_node.battle = None;
                    }
                    child_node.pending_eval = true;
                    child_node.pending_eval_slot = eval_slot;
                    tree.nodes.push(child_node);
                    tree.nodes[0].pair_children[pidx].push(cid);

                    tree_ids.push(tree.global_idx);
                    node_ids.push(cid);
                    prev_actions.push(my_act);
                    ancestor_ids.push(Vec::new());

                    self.pending_leaves.push(PendingLeafLocal {
                        tree_local_idx: local_idx,
                        node_id: cid,
                        needs_opp,
                        opp_eval_pos,
                    });
                    self.pending_root_cells.push(PendingRootCellLocal {
                        tree_local_idx: local_idx,
                        eval_slot,
                        ai,
                        bi,
                    });
                }
            }
        }

        // If all cells for a seeded tree were terminal (zero pending GPU leaves), init root stats now.
        if self.pending_root_cells.is_empty() && !self.seeded_tree_locals.is_empty() {
            self.finalize_seeded_roots();
        }

        let active_trees = self.trees.iter().filter(|t| t.is_active()).count();
        Ok(WorkerWaveOut {
            tree_ids,
            node_ids,
            prev_actions,
            ancestor_ids,
            my_wire,
            opp_eval_local_indices,
            opp_wire,
            active_trees,
            terminal_hits,
            step_errors,
        })
    }

    /// Initialize root `my_n/my_w` and `opp_n/opp_w` from prior-weighted 1-ply root `pair_w`
    /// so Waves 1..K start PUCT from exact 1-ply Q-values without rare-action bias.
    fn finalize_seeded_roots(&mut self) {
        for &local_idx in &self.seeded_tree_locals {
            let tree = &mut self.trees[local_idx];
            if tree.nodes.is_empty() {
                continue;
            }
            let root = &mut tree.nodes[0];
            let a_len = root.my_actions.len();
            let b_len = root.opp_actions.len();
            if a_len == 0 || b_len == 0 {
                continue;
            }
            for ai in 0..a_len {
                let mut ev = 0.0_f64;
                for bi in 0..b_len {
                    let pidx = ai * b_len + bi;
                    let q = if root.pair_n[pidx] > 0 {
                        root.pair_w[pidx] / (root.pair_n[pidx] as f64)
                    } else {
                        root.init_value
                    };
                    ev += (root.opp_prior[bi] as f64) * q;
                }
                root.my_n[ai] = 1;
                root.my_w[ai] = ev.clamp(0.0, 1.0);
            }
            for bi in 0..b_len {
                let mut opp_ev = 0.0_f64;
                for ai in 0..a_len {
                    let pidx = ai * b_len + bi;
                    let q = if root.pair_n[pidx] > 0 {
                        root.pair_w[pidx] / (root.pair_n[pidx] as f64)
                    } else {
                        root.init_value
                    };
                    opp_ev += (root.my_prior[ai] as f64) * (1.0 - q);
                }
                root.opp_n[bi] = 1;
                root.opp_w[bi] = opp_ev.clamp(0.0, 1.0);
            }
            root.total_n = a_len.max(b_len) as u32;
        }
        self.seeded_tree_locals.clear();
    }

    /// Equilibrium-guided selective multi-ply expansion: selects the highest-reach unexpanded
    /// frontier leaves per tree and expands each as a COMPLETE `k_me x k_opp` simultaneous subgame
    /// (`3x3` at depth 1, `2x2` at depth >= 2), guaranteeing exact bottom-up piKL at every ply.
    fn expand_frontier_wave(
        &mut self,
        budgets: Vec<(usize, u32)>,
        cfg: FrontierWaveCfg,
    ) -> Result<WorkerWaveOut, String> {
        self.pending_leaves.clear();
        self.pending_descents.clear();
        self.pending_root_cells.clear();
        self.frontier_mode_pending = true;

        let my_wb = self.enc.wire_bytes();
        let opp_wb = self.opp_enc.wire_bytes();
        let est_leaves: usize = budgets.iter().map(|&(_, b)| b as usize).sum();

        let mut tree_ids = Vec::with_capacity(est_leaves);
        let mut node_ids = Vec::with_capacity(est_leaves);
        let mut prev_actions = Vec::with_capacity(est_leaves);
        let mut ancestor_ids = Vec::with_capacity(est_leaves);
        let mut my_wire = Vec::with_capacity(est_leaves * my_wb);
        let mut opp_eval_local_indices = Vec::with_capacity(est_leaves);
        let mut opp_wire = Vec::with_capacity(est_leaves * opp_wb);
        let mut terminal_hits = 0_usize;
        let mut step_errors = 0_usize;

        for (global_idx, wave_budget) in budgets {
            let Some(local_idx) = self.trees.iter().position(|t| t.global_idx == global_idx) else {
                continue;
            };
            let tree = &mut self.trees[local_idx];
            if !tree.is_active() || wave_budget == 0 {
                continue;
            }
            let remaining = tree.sim_budget.saturating_sub(tree.sims_done);
            let target_leaves = wave_budget.min(remaining);
            if target_leaves == 0 {
                continue;
            }

            let (_vals, reach, pi_me_all, pi_opp_all) = tree.compute_equilibrium_reaches(
                cfg.lam_me,
                cfg.lam_opp,
                cfg.backup_iters,
                cfg.prior_mix,
            );

            let mut queued_for_tree = 0_u32;
            let tree_final_wave =
                cfg.is_final_wave || (tree.sims_done + target_leaves >= tree.sim_budget);

            // Optional root PV chance widening: add a 2nd RNG bucket to the top critical root
            // `(ai, bi)` cells (`reach >= root_chance_min_reach`) so crits/misses average out.
            if cfg.root_chance_samples >= 2
                && tree.nodes[0].kind == NodeKind::Normal
                && tree.nodes[0].battle.is_some()
            {
                let na = tree.nodes[0].my_actions.len();
                let nb = tree.nodes[0].opp_actions.len();
                let mut root_cands: Vec<(f64, usize, usize)> = Vec::new();
                for ai in 0..na {
                    let pa = pi_me_all[0][ai];
                    for bi in 0..nb {
                        let pb = pi_opp_all[0][bi];
                        let r_ab = pa * pb;
                        let pidx = ai * nb + bi;
                        if r_ab >= cfg.root_chance_min_reach
                            && tree.nodes[0].pair_children[pidx].len() < cfg.root_chance_samples
                        {
                            root_cands.push((r_ab, ai, bi));
                        }
                    }
                }
                root_cands.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
                for (_r_ab, ai, bi) in root_cands.into_iter().take(2) {
                    if queued_for_tree >= target_leaves
                        || tree.sims_done + queued_for_tree >= tree.sim_budget
                    {
                        break;
                    }
                    let pidx = ai * nb + bi;
                    let bucket = tree.nodes[0].pair_children[pidx].len();
                    let my_act = tree.nodes[0].my_actions[ai];
                    let opp_act = tree.nodes[0].opp_actions[bi];
                    let my_choice = action_to_choice(my_act, false);
                    let opp_choice = action_to_choice(opp_act, false);
                    let Some(mut child_battle) =
                        tree.nodes[0].battle.as_ref().map(|b| b.deep_clone_for_search())
                    else {
                        break;
                    };
                    child_battle.reseed(child_prng_seed(tree.world_seed, 0, bucket));
                    let step_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        step_resolve_inner(
                            &mut child_battle,
                            tree.my_sid,
                            my_choice,
                            opp_choice,
                            cfg.max_switches,
                            Some(&mut self.calc),
                        )
                    }));
                    match step_res {
                        Ok(Ok(())) => {
                            tree.chance_widens += 1;
                            if child_battle.ended {
                                let tv = terminal_payoff(&child_battle, tree.my_sid);
                                let cid = tree.nodes.len() as u32;
                                tree.nodes.push(MctsNode::new_terminal(Some(0), 1, tv));
                                tree.nodes[0].pair_children[pidx].push(cid);
                                tree.sims_done += 1;
                                terminal_hits += 1;
                            } else {
                                let child_my_fs = child_battle.sides[tree.my_sid.index()]
                                    .request_state
                                    == RequestState::Switch;
                                let child_my_legal = legal_action_indices(&child_battle, tree.my_sid);
                                if child_my_legal.is_empty() {
                                    step_errors += 1;
                                    continue;
                                }
                                let child_opp_legal = if child_my_fs {
                                    Vec::new()
                                } else {
                                    legal_action_indices(&child_battle, tree.opp_sid)
                                };
                                let child_kind = if child_my_fs || child_opp_legal.is_empty() {
                                    NodeKind::MyForceSwitch
                                } else {
                                    NodeKind::Normal
                                };
                                self.enc.encode_into(
                                    &child_battle,
                                    tree.my_sid,
                                    &mut self.calc,
                                    tree.reveal_mask.as_ref(),
                                    false,
                                    tree.belief_bytes.as_deref(),
                                    tree.patch_belief,
                                    &mut my_wire,
                                )?;
                                let needs_opp =
                                    !tree_final_wave && child_kind == NodeKind::Normal && 1 < cfg.max_depth;
                                let eval_slot = self.pending_leaves.len();
                                let opp_eval_pos = if needs_opp {
                                    self.opp_enc.encode_into(
                                        &child_battle,
                                        tree.opp_sid,
                                        &mut self.calc,
                                        None,
                                        false,
                                        None,
                                        false,
                                        &mut opp_wire,
                                    )?;
                                    let pos = opp_eval_local_indices.len();
                                    opp_eval_local_indices.push(eval_slot);
                                    Some(pos)
                                } else {
                                    None
                                };
                                let cid = tree.nodes.len() as u32;
                                let mut cnode = MctsNode::new_unexpanded(
                                    Some(0),
                                    1,
                                    child_kind,
                                    child_battle,
                                    child_my_legal,
                                    child_opp_legal,
                                );
                                if 1 >= cfg.max_depth || tree_final_wave {
                                    cnode.battle = None;
                                }
                                cnode.pending_eval = true;
                                cnode.pending_eval_slot = eval_slot;
                                tree.nodes.push(cnode);
                                tree.nodes[0].pair_children[pidx].push(cid);
                                tree_ids.push(tree.global_idx);
                                node_ids.push(cid);
                                prev_actions.push(my_act);
                                ancestor_ids.push(Vec::new());
                                self.pending_leaves.push(PendingLeafLocal {
                                    tree_local_idx: local_idx,
                                    node_id: cid,
                                    needs_opp,
                                    opp_eval_pos,
                                });
                                queued_for_tree += 1;
                            }
                        }
                        Ok(Err(e)) => {
                            if self.debug_log {
                                eprintln!("[mcts debug] root widen err: {e}");
                            }
                            step_errors += 1;
                        }
                        Err(_) => {
                            step_errors += 1;
                        }
                    }
                }
            }

            // Collect all unexpanded frontier leaves eligible for full subgame expansion.
            let mut frontier: Vec<(f64, u32)> = Vec::new();
            for (nid, node) in tree.nodes.iter().enumerate().skip(1) {
                if node.kind == NodeKind::Terminal
                    || !node.expanded
                    || node.pending_eval
                    || node.depth >= cfg.max_depth
                    || node.battle.is_none()
                    || node.my_actions.is_empty()
                {
                    continue;
                }
                let already_expanded = node.pair_children.iter().any(|c| !c.is_empty());
                if already_expanded {
                    continue;
                }
                let prio = reach[nid] * cfg.depth_decay.powi((node.depth as i32) - 1);
                if prio > 0.0 {
                    frontier.push((prio, nid as u32));
                }
            }
            frontier.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });

            if frontier.is_empty() {
                // No more expandable frontier nodes within max_depth -> finish tree cleanly.
                tree.sims_done = tree.sim_budget;
                continue;
            }

            for (_prio, parent_id) in frontier {
                if queued_for_tree >= target_leaves
                    || tree.sims_done + queued_for_tree >= tree.sim_budget
                {
                    break;
                }
                let p_depth = tree.nodes[parent_id as usize].depth;
                let p_kind = tree.nodes[parent_id as usize].kind;
                let is_fs = p_kind == NodeKind::MyForceSwitch;

                // Trim parent node's action grid cleanly to complete subgame size before expanding:
                // depth 1 -> d1_branch (default 3x3), depth >= 2 -> deep_branch (default 2x2).
                let max_a = if p_depth <= 1 {
                    cfg.d1_branch_ours
                } else {
                    cfg.deep_branch_ours
                };
                let max_b = if is_fs {
                    1
                } else if p_depth <= 1 {
                    cfg.d1_branch_opps
                } else {
                    cfg.deep_branch_opps
                };

                {
                    let pnode = &mut tree.nodes[parent_id as usize];
                    if pnode.my_actions.len() > max_a {
                        pnode.my_actions.truncate(max_a);
                        pnode.my_prior.truncate(max_a);
                        let s: f32 = pnode.my_prior.iter().sum();
                        if s > 0.0 {
                            for p in &mut pnode.my_prior {
                                *p /= s;
                            }
                        }
                    }
                    if pnode.opp_actions.len() > max_b {
                        pnode.opp_actions.truncate(max_b);
                        pnode.opp_prior.truncate(max_b);
                        let s: f32 = pnode.opp_prior.iter().sum();
                        if s > 0.0 {
                            for p in &mut pnode.opp_prior {
                                *p /= s;
                            }
                        }
                    }
                    let na = pnode.my_actions.len();
                    let nb = pnode.opp_actions.len();
                    pnode.my_n.resize(na, 0);
                    pnode.my_w.resize(na, 0.0);
                    pnode.my_vl.resize(na, 0);
                    pnode.opp_n.resize(nb, 0);
                    pnode.opp_w.resize(nb, 0.0);
                    pnode.opp_vl.resize(nb, 0);
                    pnode.pair_n = vec![0; na * nb];
                    pnode.pair_w = vec![0.0; na * nb];
                    pnode.pair_vl = vec![0; na * nb];
                    pnode.pair_children = vec![Vec::new(); na * nb];
                }

                let a_len = tree.nodes[parent_id as usize].my_actions.len();
                let b_len = tree.nodes[parent_id as usize].opp_actions.len();
                let child_depth = p_depth + 1;
                let seed = child_prng_seed(tree.world_seed, parent_id, 0);
                let ancs = tree.ancestors_excluding_root(parent_id);

                // Take parent's RsBattle out (frees it once all a_len * b_len children are spawned!).
                let Some(parent_battle) = tree.nodes[parent_id as usize].battle.take() else {
                    continue;
                };
                if child_depth > tree.max_depth_reached {
                    tree.max_depth_reached = child_depth;
                }

                let my_acts_copy = tree.nodes[parent_id as usize].my_actions.clone();
                let opp_acts_copy = tree.nodes[parent_id as usize].opp_actions.clone();
                let parent_init_v = tree.nodes[parent_id as usize].init_value;

                for ai in 0..a_len {
                    let my_act = my_acts_copy[ai];
                    let my_choice = action_to_choice(my_act, is_fs);
                    for bi in 0..b_len {
                        let opp_act = opp_acts_copy[bi];
                        let opp_choice = action_to_choice(opp_act, is_fs);
                        let pidx = ai * b_len + bi;

                        let mut child_battle = parent_battle.deep_clone_for_search();
                        child_battle.reseed(seed.clone());
                        let step_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            step_resolve_inner(
                                &mut child_battle,
                                tree.my_sid,
                                my_choice,
                                opp_choice,
                                cfg.max_switches,
                                Some(&mut self.calc),
                            )
                        }));
                        let step_ok = match step_res {
                            Ok(Ok(())) => true,
                            Ok(Err(e)) => {
                                if self.debug_log {
                                    eprintln!(
                                        "[mcts debug] frontier err depth={child_depth} my={my_choice} opp={opp_choice}: {e}"
                                    );
                                }
                                false
                            }
                            Err(_) => false,
                        };
                        if !step_ok {
                            let cid = tree.nodes.len() as u32;
                            tree.nodes.push(MctsNode::new_terminal(
                                Some(parent_id),
                                child_depth,
                                parent_init_v,
                            ));
                            tree.nodes[parent_id as usize].pair_children[pidx].push(cid);
                            tree.sims_done += 1;
                            step_errors += 1;
                            continue;
                        }
                        if child_battle.ended {
                            let tv = terminal_payoff(&child_battle, tree.my_sid);
                            let cid = tree.nodes.len() as u32;
                            tree.nodes.push(MctsNode::new_terminal(
                                Some(parent_id),
                                child_depth,
                                tv,
                            ));
                            tree.nodes[parent_id as usize].pair_children[pidx].push(cid);
                            tree.sims_done += 1;
                            terminal_hits += 1;
                            continue;
                        }

                        let child_my_fs = child_battle.sides[tree.my_sid.index()].request_state
                            == RequestState::Switch;
                        let child_my_legal = legal_action_indices(&child_battle, tree.my_sid);
                        if child_my_legal.is_empty() {
                            let cid = tree.nodes.len() as u32;
                            tree.nodes.push(MctsNode::new_terminal(Some(parent_id), child_depth, 0.5));
                            tree.nodes[parent_id as usize].pair_children[pidx].push(cid);
                            tree.sims_done += 1;
                            step_errors += 1;
                            continue;
                        }
                        let child_opp_legal = if child_my_fs {
                            Vec::new()
                        } else {
                            legal_action_indices(&child_battle, tree.opp_sid)
                        };
                        let child_kind = if child_my_fs || child_opp_legal.is_empty() {
                            NodeKind::MyForceSwitch
                        } else {
                            NodeKind::Normal
                        };

                        self.enc.encode_into(
                            &child_battle,
                            tree.my_sid,
                            &mut self.calc,
                            tree.reveal_mask.as_ref(),
                            false,
                            tree.belief_bytes.as_deref(),
                            tree.patch_belief,
                            &mut my_wire,
                        )?;

                        let needs_opp = !tree_final_wave
                            && child_kind == NodeKind::Normal
                            && child_depth < cfg.max_depth;
                        let eval_slot = self.pending_leaves.len();
                        let opp_eval_pos = if needs_opp {
                            self.opp_enc.encode_into(
                                &child_battle,
                                tree.opp_sid,
                                &mut self.calc,
                                None,
                                false,
                                None,
                                false,
                                &mut opp_wire,
                            )?;
                            let pos = opp_eval_local_indices.len();
                            opp_eval_local_indices.push(eval_slot);
                            Some(pos)
                        } else {
                            None
                        };

                        let cid = tree.nodes.len() as u32;
                        let mut cnode = MctsNode::new_unexpanded(
                            Some(parent_id),
                            child_depth,
                            child_kind,
                            child_battle,
                            child_my_legal,
                            child_opp_legal,
                        );
                        if child_depth >= cfg.max_depth || tree_final_wave {
                            cnode.battle = None;
                        }
                        cnode.pending_eval = true;
                        cnode.pending_eval_slot = eval_slot;
                        tree.nodes.push(cnode);
                        tree.nodes[parent_id as usize].pair_children[pidx].push(cid);

                        tree_ids.push(tree.global_idx);
                        node_ids.push(cid);
                        prev_actions.push(my_act);
                        ancestor_ids.push(ancs.clone());
                        self.pending_leaves.push(PendingLeafLocal {
                            tree_local_idx: local_idx,
                            node_id: cid,
                            needs_opp,
                            opp_eval_pos,
                        });
                        queued_for_tree += 1;
                    }
                }
            }
        }

        let active_trees = self.trees.iter().filter(|t| t.is_active()).count();
        Ok(WorkerWaveOut {
            tree_ids,
            node_ids,
            prev_actions,
            ancestor_ids,
            my_wire,
            opp_eval_local_indices,
            opp_wire,
            active_trees,
            terminal_hits,
            step_errors,
        })
    }

    fn step_wave(&mut self, budgets: Vec<(usize, u32)>, cfg: StepWaveCfg) -> Result<WorkerWaveOut, String> {
        self.pending_leaves.clear();
        self.pending_descents.clear();

        let my_wb = self.enc.wire_bytes();
        let opp_wb = self.opp_enc.wire_bytes();
        let est_leaves: usize = budgets.iter().map(|&(_, b)| b as usize).sum();

        let mut tree_ids = Vec::with_capacity(est_leaves);
        let mut node_ids = Vec::with_capacity(est_leaves);
        let mut prev_actions = Vec::with_capacity(est_leaves);
        let mut ancestor_ids = Vec::with_capacity(est_leaves);
        let mut my_wire = Vec::with_capacity(est_leaves * my_wb);
        let mut opp_eval_local_indices = Vec::with_capacity(est_leaves);
        let mut opp_wire = Vec::with_capacity(est_leaves * opp_wb);
        let mut terminal_hits = 0_usize;
        let mut step_errors = 0_usize;

        for (global_idx, wave_budget) in budgets {
            let Some(local_idx) = self.trees.iter().position(|t| t.global_idx == global_idx) else {
                continue;
            };
            let tree = &mut self.trees[local_idx];
            if !tree.is_active() || wave_budget == 0 {
                continue;
            }
            let remaining = tree.sim_budget.saturating_sub(tree.sims_done);
            let n_descents = wave_budget.min(remaining);

            let mut queued_for_tree = 0_u32;
            for _ in 0..n_descents {
                if tree.sims_done + queued_for_tree >= tree.sim_budget {
                    break;
                }
                let mut cur: u32 = 0;
                let mut path: Vec<(u32, usize, usize)> = Vec::with_capacity(cfg.max_depth as usize + 1);
                let max_hops = (cfg.max_depth as usize) + 2;

                for _hop in 0..max_hops {
                    let node_kind = tree.nodes[cur as usize].kind;
                    if node_kind == NodeKind::Terminal {
                        let tv = tree.nodes[cur as usize].terminal_value;
                        tree.backup_path(&path, tv, true);
                        tree.sims_done += 1;
                        terminal_hits += 1;
                        break;
                    }
                    if tree.nodes[cur as usize].pending_eval {
                        let slot = tree.nodes[cur as usize].pending_eval_slot;
                        self.pending_descents.push(PendingDescentLocal {
                            tree_local_idx: local_idx,
                            eval_slot: slot,
                            path,
                        });
                        queued_for_tree += 1;
                        break;
                    }
                    if tree.nodes[cur as usize].depth >= cfg.max_depth {
                        let iv = tree.nodes[cur as usize].init_value;
                        tree.backup_path(&path, iv, true);
                        tree.sims_done += 1;
                        terminal_hits += 1;
                        break;
                    }
                    if !tree.nodes[cur as usize].expanded
                        || tree.nodes[cur as usize].my_actions.is_empty()
                    {
                        let iv = tree.nodes[cur as usize].init_value;
                        tree.backup_path(&path, iv, true);
                        tree.sims_done += 1;
                        terminal_hits += 1;
                        break;
                    }

                    // Select simultaneous action pair via joint Nash-support PUCT + pair VL.
                    let fpu_red = if cur == 0 {
                        cfg.root_fpu_reduction
                    } else {
                        cfg.fpu_reduction
                    };
                    let (ai, bi) = tree.nodes[cur as usize].select_pair(cfg.c_puct, fpu_red);

                    // Apply virtual loss (pair-level prevents diagonal bias within a wave).
                    let b_len = tree.nodes[cur as usize].opp_actions.len();
                    let pidx = ai * b_len + bi;
                    {
                        let n = &mut tree.nodes[cur as usize];
                        n.total_vl += 1;
                        n.my_vl[ai] += 1;
                        n.opp_vl[bi] += 1;
                        n.pair_vl[pidx] += 1;
                    }
                    path.push((cur, ai, bi));
                    let existing_len = tree.nodes[cur as usize].pair_children[pidx].len();
                    let pair_n = tree.nodes[cur as usize].pair_n[pidx];
                    let allow_widen = node_kind == NodeKind::Normal;
                    let spawn_new = existing_len == 0
                        || (allow_widen
                            && cfg.max_chance >= 2
                            && existing_len == 1
                            && pair_n >= cfg.widen_2)
                        || (allow_widen
                            && cfg.max_chance >= 3
                            && existing_len == 2
                            && pair_n >= cfg.widen_3);

                    if !spawn_new {
                        // Pick existing chance bucket with lowest (total_n + total_vl).
                        let children = &tree.nodes[cur as usize].pair_children[pidx];
                        let mut best_child = children[0];
                        let mut best_load = u32::MAX;
                        for &cid in children {
                            let cnode = &tree.nodes[cid as usize];
                            let load = cnode.total_n + cnode.total_vl;
                            if load < best_load {
                                best_load = load;
                                best_child = cid;
                            }
                        }
                        cur = best_child;
                        continue;
                    }

                    // Spawn a new child battle state and step it!
                    let bucket = existing_len;
                    if bucket > 0 {
                        tree.chance_widens += 1;
                    }
                    let parent_depth = tree.nodes[cur as usize].depth;
                    let child_depth = parent_depth + 1;
                    if child_depth > tree.max_depth_reached {
                        tree.max_depth_reached = child_depth;
                    }
                    let my_act = tree.nodes[cur as usize].my_actions[ai];
                    let opp_act = tree.nodes[cur as usize].opp_actions[bi];
                    let is_fs = node_kind == NodeKind::MyForceSwitch;
                    let my_choice = action_to_choice(my_act, is_fs);
                    let opp_choice = action_to_choice(opp_act, is_fs);

                    let mut child_battle = match tree.nodes[cur as usize].battle.as_ref() {
                        Some(b) => b.deep_clone_for_search(),
                        None => {
                            let iv = tree.nodes[cur as usize].init_value;
                            tree.backup_path(&path, iv, true);
                            tree.sims_done += 1;
                            step_errors += 1;
                            break;
                        }
                    };
                    let seed = child_prng_seed(tree.world_seed, cur, bucket);
                    child_battle.reseed(seed);

                    let step_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        step_resolve_inner(
                            &mut child_battle,
                            tree.my_sid,
                            my_choice,
                            opp_choice,
                            cfg.max_switches,
                            Some(&mut self.calc),
                        )
                    }));
                    let step_ok = match step_res {
                        Ok(Ok(())) => true,
                        _ => false,
                    };

                    if !step_ok {
                        let fallback_v = tree.nodes[cur as usize].init_value;
                        let child_id = tree.nodes.len() as u32;
                        tree.nodes.push(MctsNode::new_terminal(
                            Some(cur),
                            child_depth,
                            fallback_v,
                        ));
                        tree.nodes[cur as usize].pair_children[pidx].push(child_id);
                        tree.backup_path(&path, fallback_v, true);
                        tree.sims_done += 1;
                        step_errors += 1;
                        break;
                    }

                    if child_battle.ended {
                        let tv = terminal_payoff(&child_battle, tree.my_sid);
                        let child_id = tree.nodes.len() as u32;
                        tree.nodes.push(MctsNode::new_terminal(
                            Some(cur),
                            child_depth,
                            tv,
                        ));
                        tree.nodes[cur as usize].pair_children[pidx].push(child_id);
                        tree.backup_path(&path, tv, true);
                        tree.sims_done += 1;
                        terminal_hits += 1;
                        break;
                    }

                    let child_my_fs =
                        child_battle.sides[tree.my_sid.index()].request_state == RequestState::Switch;
                    let child_my_legal = legal_action_indices(&child_battle, tree.my_sid);
                    if child_my_legal.is_empty() {
                        let fallback_v = 0.5;
                        let child_id = tree.nodes.len() as u32;
                        tree.nodes.push(MctsNode::new_terminal(
                            Some(cur),
                            child_depth,
                            fallback_v,
                        ));
                        tree.nodes[cur as usize].pair_children[pidx].push(child_id);
                        tree.backup_path(&path, fallback_v, true);
                        tree.sims_done += 1;
                        step_errors += 1;
                        break;
                    }
                    let child_opp_legal = if child_my_fs {
                        Vec::new()
                    } else {
                        legal_action_indices(&child_battle, tree.opp_sid)
                    };
                    let child_kind = if child_my_fs || child_opp_legal.is_empty() {
                        NodeKind::MyForceSwitch
                    } else {
                        NodeKind::Normal
                    };

                    // Encode `my_side` leaf state directly into `my_wire`.
                    self.enc.encode_into(
                        &child_battle,
                        tree.my_sid,
                        &mut self.calc,
                        tree.reveal_mask.as_ref(),
                        false,
                        tree.belief_bytes.as_deref(),
                        tree.patch_belief,
                        &mut my_wire,
                    )?;

                    let tree_final_wave =
                        cfg.is_final_wave || (tree.sims_done + n_descents >= tree.sim_budget);
                    let needs_opp =
                        !tree_final_wave && child_kind == NodeKind::Normal && child_depth < cfg.max_depth;
                    let eval_slot = self.pending_leaves.len();
                    let opp_eval_pos = if needs_opp {
                        self.opp_enc.encode_into(
                            &child_battle,
                            tree.opp_sid,
                            &mut self.calc,
                            None,
                            false,
                            None,
                            false,
                            &mut opp_wire,
                        )?;
                        let pos = opp_eval_local_indices.len();
                        opp_eval_local_indices.push(eval_slot);
                        Some(pos)
                    } else {
                        None
                    };

                    let ancs = tree.ancestors_excluding_root(cur);
                    let child_id = tree.nodes.len() as u32;
                    let mut child_node = MctsNode::new_unexpanded(
                        Some(cur),
                        child_depth,
                        child_kind,
                        child_battle,
                        child_my_legal,
                        child_opp_legal,
                    );
                    if child_depth >= cfg.max_depth || tree_final_wave {
                        // Never expanded further; drop RsBattle immediately.
                        child_node.battle = None;
                    }
                    child_node.pending_eval = true;
                    child_node.pending_eval_slot = eval_slot;
                    tree.nodes.push(child_node);
                    tree.nodes[cur as usize].pair_children[pidx].push(child_id);

                    tree_ids.push(tree.global_idx);
                    node_ids.push(child_id);
                    prev_actions.push(my_act);
                    ancestor_ids.push(ancs);

                    self.pending_leaves.push(PendingLeafLocal {
                        tree_local_idx: local_idx,
                        node_id: child_id,
                        needs_opp,
                        opp_eval_pos,
                    });
                    self.pending_descents.push(PendingDescentLocal {
                        tree_local_idx: local_idx,
                        eval_slot,
                        path,
                    });
                    queued_for_tree += 1;
                    break;
                }
            }
        }

        let active_trees = self.trees.iter().filter(|t| t.is_active()).count();
        Ok(WorkerWaveOut {
            tree_ids,
            node_ids,
            prev_actions,
            ancestor_ids,
            my_wire,
            opp_eval_local_indices,
            opp_wire,
            active_trees,
            terminal_hits,
            step_errors,
        })
    }

    fn apply_wave(&mut self, inp: WorkerApplyIn) -> usize {
        // 1. Expand every pending leaf node.
        for (slot, leaf) in self.pending_leaves.iter().enumerate() {
            let v = inp.values.get(slot).copied().unwrap_or(0.5);
            let my_row_start = slot * N_ACTIONS;
            let my_row_end = my_row_start + N_ACTIONS;
            let my_row = if my_row_end <= inp.my_logits.len() {
                &inp.my_logits[my_row_start..my_row_end]
            } else {
                &[]
            };

            let tree = &mut self.trees[leaf.tree_local_idx];
            let node = &mut tree.nodes[leaf.node_id as usize];
            if node.battle.is_none() {
                node.init_value = v.clamp(0.0, 1.0);
                node.expanded = true;
                node.pending_eval = false;
                continue;
            }
            let (my_acts, my_pr) = prune_logits_to_priors(
                my_row,
                &node.raw_my_legal,
                inp.internal_our_actions,
                inp.internal_cum_prob,
                2,
            );
            let (opp_acts, opp_pr) = if leaf.needs_opp {
                if let Some(op_pos) = leaf.opp_eval_pos {
                    let s = op_pos * N_ACTIONS;
                    let e = s + N_ACTIONS;
                    let opp_row = if e <= inp.opp_logits.len() {
                        &inp.opp_logits[s..e]
                    } else {
                        &[]
                    };
                    let (oa, op) = prune_logits_to_priors(
                        opp_row,
                        &node.raw_opp_legal,
                        inp.internal_opp_actions,
                        inp.internal_cum_prob,
                        2,
                    );
                    if oa.is_empty() {
                        (vec![OPP_PASS_ACTION], vec![1.0_f32])
                    } else {
                        (oa, op)
                    }
                } else {
                    (vec![OPP_PASS_ACTION], vec![1.0_f32])
                }
            } else {
                (vec![OPP_PASS_ACTION], vec![1.0_f32])
            };

            node.expand_with_priors(my_acts, my_pr, opp_acts, opp_pr, v);
        }

        // 2. Back up either Wave-0 root grid cells, frontier leaves, or standard virtual-loss descents.
        if !self.pending_root_cells.is_empty() {
            for rc in &self.pending_root_cells {
                let v = inp.values.get(rc.eval_slot).copied().unwrap_or(0.5).clamp(0.0, 1.0);
                let tree = &mut self.trees[rc.tree_local_idx];
                let b_len = tree.nodes[0].opp_actions.len();
                let pidx = rc.ai * b_len + rc.bi;
                tree.nodes[0].pair_n[pidx] = 1;
                tree.nodes[0].pair_w[pidx] = v;
                tree.sims_done += 1;
            }
            self.pending_root_cells.clear();
            self.finalize_seeded_roots();
        } else if self.frontier_mode_pending {
            for leaf in &self.pending_leaves {
                let tree = &mut self.trees[leaf.tree_local_idx];
                tree.sims_done += 1;
            }
            self.frontier_mode_pending = false;
        }
        for desc in &self.pending_descents {
            let v = inp.values.get(desc.eval_slot).copied().unwrap_or(0.5);
            let tree = &mut self.trees[desc.tree_local_idx];
            tree.backup_path(&desc.path, v, true);
            tree.sims_done += 1;
        }

        self.pending_leaves.clear();
        self.pending_descents.clear();
        self.trees.iter().filter(|t| t.is_active()).count()
    }

    fn extract_roots(&mut self, cfg: ExtractCfg) -> Vec<RootExtractData> {
        let out = self
            .trees
            .iter()
            .map(|t| {
                t.extract_root(
                    cfg.fpu_reduction,
                    cfg.lam_me,
                    cfg.lam_opp,
                    cfg.backup_iters,
                    cfg.pikl_backup,
                )
            })
            .collect();
        self.trees.clear();
        self.pending_leaves.clear();
        self.pending_descents.clear();
        self.pending_root_cells.clear();
        self.seeded_tree_locals.clear();
        out
    }
}

enum WorkerCmd {
    Init(Vec<InitTaskMsg>),
    SetRootPriors(Vec<RootPriorMsg>),
    SeedRootGrid(u16, usize),
    ExpandFrontier(Vec<(usize, u32)>, FrontierWaveCfg),
    StepWave(Vec<(usize, u32)>, StepWaveCfg),
    ApplyWave(WorkerApplyIn),
    ExtractRoots(ExtractCfg),
    Shutdown,
}

enum WorkerReply {
    Init(Result<Vec<InitResultMsg>, String>),
    SetRootPriors,
    StepWave(Result<WorkerWaveOut, String>),
    ApplyWave(usize),
    ExtractRoots(Vec<RootExtractData>),
}

struct WorkerHandle {
    tx: Sender<WorkerCmd>,
    rx: Receiver<WorkerReply>,
    join: Option<JoinHandle<()>>,
}

enum PoolBackend {
    Inline(WorkerState),
    Threaded(Vec<WorkerHandle>),
}

type PyInitTask = (
    String,
    String,
    Option<String>,
    Option<Vec<u8>>,
    u64,
    u32,
    bool,
);

type PyInitResult = (
    Vec<u8>,
    Vec<u8>,
    Option<Vec<u8>>,
    bool,
    Option<String>,
    bool,
);

type PyRootPrior = (Vec<u8>, Vec<f32>, Vec<u8>, Vec<f32>, f64);

type PyRootExtract = (
    Vec<u8>,
    Vec<u8>,
    Vec<f64>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    u32,
    u32,
    u16,
    u32,
);

/// Persistent multi-threaded Rust SM-MCTS worker pool.
#[pyclass(unsendable)]
pub struct MctsPool {
    backend: PoolBackend,
    n_workers: usize,
    // Remember last wave slice layout per worker so `apply_wave` scatters GPU results back cleanly.
    last_wave_counts: Vec<(usize, usize)>, // (n_leaves, n_opp_leaves) per worker
    tree_owner: Vec<usize>,                // global_idx -> worker_idx
}

impl MctsPool {
    fn shutdown_threads(&mut self) {
        if let PoolBackend::Threaded(ref mut workers) = self.backend {
            for w in workers.iter_mut() {
                let _ = w.tx.send(WorkerCmd::Shutdown);
                if let Some(j) = w.join.take() {
                    let _ = j.join();
                }
            }
        }
    }
}

impl Drop for MctsPool {
    fn drop(&mut self) {
        self.shutdown_threads();
    }
}

#[pymethods]
impl MctsPool {
    #[new]
    #[pyo3(signature = (encoder, opp_encoder=None, n_threads=0))]
    fn new(
        encoder: &NativeEncoder,
        opp_encoder: Option<&NativeEncoder>,
        n_threads: usize,
    ) -> PyResult<Self> {
        let enc = Arc::clone(&encoder.inner);
        let opp_enc = match opp_encoder {
            Some(oe) => Arc::clone(&oe.inner),
            None => Arc::clone(&encoder.inner),
        };
        let hw = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let n_eff = if n_threads == 0 {
            hw.clamp(1, 8)
        } else {
            n_threads.max(1)
        };

        let backend = if n_eff == 1 {
            PoolBackend::Inline(WorkerState::new(enc, opp_enc))
        } else {
            let mut workers = Vec::with_capacity(n_eff);
            for _ in 0..n_eff {
                let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
                let (rep_tx, rep_rx) = mpsc::channel::<WorkerReply>();
                let e_c = Arc::clone(&enc);
                let oe_c = Arc::clone(&opp_enc);
                let join = thread::spawn(move || {
                    let mut st = WorkerState::new(e_c, oe_c);
                    while let Ok(cmd) = cmd_rx.recv() {
                        match cmd {
                            WorkerCmd::Init(tasks) => {
                                let res = st.init_trees(tasks);
                                if rep_tx.send(WorkerReply::Init(res)).is_err() {
                                    break;
                                }
                            }
                            WorkerCmd::SetRootPriors(priors) => {
                                st.set_root_priors(priors);
                                if rep_tx.send(WorkerReply::SetRootPriors).is_err() {
                                    break;
                                }
                            }
                            WorkerCmd::SeedRootGrid(max_depth, max_switches) => {
                                let res = st.seed_root_grid(max_depth, max_switches);
                                if rep_tx.send(WorkerReply::StepWave(res)).is_err() {
                                    break;
                                }
                            }
                            WorkerCmd::ExpandFrontier(budgets, cfg) => {
                                let res = st.expand_frontier_wave(budgets, cfg);
                                if rep_tx.send(WorkerReply::StepWave(res)).is_err() {
                                    break;
                                }
                            }
                            WorkerCmd::StepWave(budgets, cfg) => {
                                let res = st.step_wave(budgets, cfg);
                                if rep_tx.send(WorkerReply::StepWave(res)).is_err() {
                                    break;
                                }
                            }
                            WorkerCmd::ApplyWave(inp) => {
                                let rem = st.apply_wave(inp);
                                if rep_tx.send(WorkerReply::ApplyWave(rem)).is_err() {
                                    break;
                                }
                            }
                            WorkerCmd::ExtractRoots(ecfg) => {
                                let out = st.extract_roots(ecfg);
                                if rep_tx.send(WorkerReply::ExtractRoots(out)).is_err() {
                                    break;
                                }
                            }
                            WorkerCmd::Shutdown => break,
                        }
                    }
                });
                workers.push(WorkerHandle {
                    tx: cmd_tx,
                    rx: rep_rx,
                    join: Some(join),
                });
            }
            PoolBackend::Threaded(workers)
        };

        Ok(Self {
            backend,
            n_workers: n_eff,
            last_wave_counts: Vec::new(),
            tree_owner: Vec::new(),
        })
    }

    #[getter]
    fn n_threads(&self) -> usize {
        self.n_workers
    }

    fn close(&mut self) {
        self.shutdown_threads();
    }

    /// Parse all snapshots into world trees across the pool, returning per-tree
    /// `(my_legal, opp_legal, opp_wire_bytes_or_none, ended, winner, my_fs)`.
    fn init_trees<'py>(
        &mut self,
        py: Python<'py>,
        tasks: Vec<PyInitTask>,
    ) -> PyResult<Vec<(Vec<u8>, Vec<u8>, Option<Bound<'py, PyBytes>>, bool, Option<String>, bool)>> {
        let n_trees = tasks.len();
        self.last_wave_counts.clear();
        self.tree_owner = vec![0; n_trees];

        let raw_results: Vec<PyInitResult> = match &mut self.backend {
            PoolBackend::Inline(st) => {
                let msgs: Vec<InitTaskMsg> = tasks
                    .into_iter()
                    .enumerate()
                    .map(|(idx, (snap, side, mask, bel, seed, budget, patch))| InitTaskMsg {
                        global_idx: idx,
                        snapshot_json: snap,
                        my_side: side,
                        reveal_mask_json: mask,
                        belief_bytes: bel,
                        seed,
                        sim_budget: budget,
                        patch_belief: patch,
                    })
                    .collect();
                let res = st.init_trees(msgs).map_err(PyValueError::new_err)?;
                res.into_iter()
                    .map(|r| (r.my_legal, r.opp_legal, r.opp_wire, r.ended, r.winner, r.my_fs))
                    .collect()
            }
            PoolBackend::Threaded(workers) => {
                let nw = workers.len();
                let mut buckets: Vec<Vec<InitTaskMsg>> = (0..nw).map(|_| Vec::new()).collect();
                for (idx, (snap, side, mask, bel, seed, budget, patch)) in
                    tasks.into_iter().enumerate()
                {
                    let owner = idx % nw;
                    self.tree_owner[idx] = owner;
                    buckets[owner].push(InitTaskMsg {
                        global_idx: idx,
                        snapshot_json: snap,
                        my_side: side,
                        reveal_mask_json: mask,
                        belief_bytes: bel,
                        seed,
                        sim_budget: budget,
                        patch_belief: patch,
                    });
                }

                let mut flat_res: Vec<InitResultMsg> = py
                    .allow_threads(|| -> Result<Vec<InitResultMsg>, String> {
                        for (w, b) in workers.iter_mut().zip(buckets.into_iter()) {
                            w.tx.send(WorkerCmd::Init(b))
                                .map_err(|_| "MctsPool worker closed".to_string())?;
                        }
                        let mut out = Vec::with_capacity(n_trees);
                        let mut first_err: Option<String> = None;
                        for w in workers.iter_mut() {
                            match w.rx.recv() {
                                Ok(WorkerReply::Init(Ok(mut v))) => out.append(&mut v),
                                Ok(WorkerReply::Init(Err(e))) => {
                                    if first_err.is_none() {
                                        first_err = Some(e);
                                    }
                                }
                                _ => {
                                    if first_err.is_none() {
                                        first_err = Some("MctsPool worker died during init".to_string());
                                    }
                                }
                            }
                        }
                        if let Some(e) = first_err {
                            return Err(e);
                        }
                        Ok(out)
                    })
                    .map_err(PyValueError::new_err)?;

                flat_res.sort_by_key(|r| r.global_idx);
                flat_res
                    .into_iter()
                    .map(|r| (r.my_legal, r.opp_legal, r.opp_wire, r.ended, r.winner, r.my_fs))
                    .collect()
            }
        };

        Ok(raw_results
            .into_iter()
            .map(|(ml, ol, ow, ended, win, mfs)| {
                (ml, ol, ow.map(|b| PyBytes::new(py, &b)), ended, win, mfs)
            })
            .collect())
    }

    /// Set pruned root actions, priors, and root value on every initialized tree.
    fn set_root_priors(&mut self, py: Python<'_>, priors: Vec<PyRootPrior>) -> PyResult<()> {
        match &mut self.backend {
            PoolBackend::Inline(st) => {
                let msgs = priors
                    .into_iter()
                    .enumerate()
                    .map(|(idx, (ma, mp, oa, op, rv))| RootPriorMsg {
                        global_idx: idx,
                        my_actions: ma,
                        my_prior: mp,
                        opp_actions: oa,
                        opp_prior: op,
                        root_value: rv,
                    })
                    .collect();
                st.set_root_priors(msgs);
            }
            PoolBackend::Threaded(workers) => {
                let nw = workers.len();
                let mut buckets: Vec<Vec<RootPriorMsg>> = (0..nw).map(|_| Vec::new()).collect();
                for (idx, (ma, mp, oa, op, rv)) in priors.into_iter().enumerate() {
                    let owner = self.tree_owner.get(idx).copied().unwrap_or(0);
                    buckets[owner].push(RootPriorMsg {
                        global_idx: idx,
                        my_actions: ma,
                        my_prior: mp,
                        opp_actions: oa,
                        opp_prior: op,
                        root_value: rv,
                    });
                }
                py.allow_threads(|| -> Result<(), String> {
                    for (w, b) in workers.iter_mut().zip(buckets.into_iter()) {
                        w.tx.send(WorkerCmd::SetRootPriors(b))
                            .map_err(|_| "MctsPool worker closed".to_string())?;
                    }
                    for w in workers.iter_mut() {
                        match w.rx.recv() {
                            Ok(WorkerReply::SetRootPriors) => {}
                            _ => return Err("MctsPool worker died during set_root_priors".to_string()),
                        }
                    }
                    Ok(())
                })
                .map_err(PyRuntimeError::new_err)?;
            }
        }
        Ok(())
    }

    /// Wave 0: expand the full 1-ply root payoff matrix for every active tree using CRN.
    #[pyo3(signature = (max_depth=6, max_switches=4))]
    fn seed_root_grid<'py>(
        &mut self,
        py: Python<'py>,
        max_depth: u16,
        max_switches: usize,
    ) -> PyResult<(
        Vec<usize>,
        Vec<u32>,
        Vec<u8>,
        Vec<Vec<u32>>,
        Bound<'py, PyBytes>,
        Vec<usize>,
        Bound<'py, PyBytes>,
        usize,
        usize,
        usize,
    )> {
        let merged: WorkerWaveOut = match &mut self.backend {
            PoolBackend::Inline(st) => {
                let out = st
                    .seed_root_grid(max_depth, max_switches)
                    .map_err(PyValueError::new_err)?;
                self.last_wave_counts = vec![(out.tree_ids.len(), out.opp_eval_local_indices.len())];
                out
            }
            PoolBackend::Threaded(workers) => {
                let nw = workers.len();
                let per_w: Vec<WorkerWaveOut> = py
                    .allow_threads(|| -> Result<Vec<WorkerWaveOut>, String> {
                        for w in workers.iter_mut() {
                            w.tx.send(WorkerCmd::SeedRootGrid(max_depth, max_switches))
                                .map_err(|_| "MctsPool worker closed".to_string())?;
                        }
                        let mut outs = Vec::with_capacity(nw);
                        let mut first_err: Option<String> = None;
                        for w in workers.iter_mut() {
                            match w.rx.recv() {
                                Ok(WorkerReply::StepWave(Ok(o))) => outs.push(o),
                                Ok(WorkerReply::StepWave(Err(e))) => {
                                    if first_err.is_none() {
                                        first_err = Some(e);
                                    }
                                }
                                _ => {
                                    if first_err.is_none() {
                                        first_err =
                                            Some("MctsPool worker died during seed_root_grid".to_string());
                                    }
                                }
                            }
                        }
                        if let Some(e) = first_err {
                            return Err(e);
                        }
                        Ok(outs)
                    })
                    .map_err(PyValueError::new_err)?;

                self.last_wave_counts.clear();
                let tot_leaves: usize = per_w.iter().map(|o| o.tree_ids.len()).sum();
                let tot_opp: usize = per_w.iter().map(|o| o.opp_eval_local_indices.len()).sum();
                let tot_my_bytes: usize = per_w.iter().map(|o| o.my_wire.len()).sum();
                let tot_opp_bytes: usize = per_w.iter().map(|o| o.opp_wire.len()).sum();

                let mut tree_ids = Vec::with_capacity(tot_leaves);
                let mut node_ids = Vec::with_capacity(tot_leaves);
                let mut prev_actions = Vec::with_capacity(tot_leaves);
                let mut ancestor_ids = Vec::with_capacity(tot_leaves);
                let mut my_wire = Vec::with_capacity(tot_my_bytes);
                let mut opp_eval_indices = Vec::with_capacity(tot_opp);
                let mut opp_wire = Vec::with_capacity(tot_opp_bytes);
                let mut active_trees = 0_usize;
                let mut terminal_hits = 0_usize;
                let mut step_errors = 0_usize;

                let mut leaf_offset = 0_usize;
                for mut o in per_w {
                    let nl = o.tree_ids.len();
                    let no = o.opp_eval_local_indices.len();
                    self.last_wave_counts.push((nl, no));
                    tree_ids.append(&mut o.tree_ids);
                    node_ids.append(&mut o.node_ids);
                    prev_actions.append(&mut o.prev_actions);
                    ancestor_ids.append(&mut o.ancestor_ids);
                    my_wire.extend_from_slice(&o.my_wire);
                    for local_i in o.opp_eval_local_indices {
                        opp_eval_indices.push(leaf_offset + local_i);
                    }
                    opp_wire.extend_from_slice(&o.opp_wire);
                    active_trees += o.active_trees;
                    terminal_hits += o.terminal_hits;
                    step_errors += o.step_errors;
                    leaf_offset += nl;
                }

                WorkerWaveOut {
                    tree_ids,
                    node_ids,
                    prev_actions,
                    ancestor_ids,
                    my_wire,
                    opp_eval_local_indices: opp_eval_indices,
                    opp_wire,
                    active_trees,
                    terminal_hits,
                    step_errors,
                }
            }
        };

        Ok((
            merged.tree_ids,
            merged.node_ids,
            merged.prev_actions,
            merged.ancestor_ids,
            PyBytes::new(py, &merged.my_wire),
            merged.opp_eval_local_indices,
            PyBytes::new(py, &merged.opp_wire),
            merged.active_trees,
            merged.terminal_hits,
            merged.step_errors,
        ))
    }

    /// Equilibrium-guided selective multi-ply expansion of complete simultaneous subgames.
    #[pyo3(signature = (wave_per_tree, max_depth=6, d1_branch_ours=3, d1_branch_opps=3, deep_branch_ours=2, deep_branch_opps=2, lam_me=0.05, lam_opp=0.08, backup_iters=40, prior_mix=0.15, depth_decay=0.95, root_chance_samples=1, root_chance_min_reach=0.25, max_switches=4, is_final_wave=false))]
    #[allow(clippy::too_many_arguments)]
    fn expand_frontier_wave<'py>(
        &mut self,
        py: Python<'py>,
        wave_per_tree: Vec<u32>,
        max_depth: u16,
        d1_branch_ours: usize,
        d1_branch_opps: usize,
        deep_branch_ours: usize,
        deep_branch_opps: usize,
        lam_me: f64,
        lam_opp: f64,
        backup_iters: usize,
        prior_mix: f64,
        depth_decay: f64,
        root_chance_samples: usize,
        root_chance_min_reach: f64,
        max_switches: usize,
        is_final_wave: bool,
    ) -> PyResult<(
        Vec<usize>,
        Vec<u32>,
        Vec<u8>,
        Vec<Vec<u32>>,
        Bound<'py, PyBytes>,
        Vec<usize>,
        Bound<'py, PyBytes>,
        usize,
        usize,
        usize,
    )> {
        let cfg = FrontierWaveCfg {
            max_depth,
            d1_branch_ours,
            d1_branch_opps,
            deep_branch_ours,
            deep_branch_opps,
            lam_me,
            lam_opp,
            backup_iters,
            prior_mix,
            depth_decay,
            root_chance_samples,
            root_chance_min_reach,
            max_switches,
            is_final_wave,
        };
        let merged: WorkerWaveOut = match &mut self.backend {
            PoolBackend::Inline(st) => {
                let budgets: Vec<(usize, u32)> = wave_per_tree.into_iter().enumerate().collect();
                let out = st
                    .expand_frontier_wave(budgets, cfg)
                    .map_err(PyValueError::new_err)?;
                self.last_wave_counts = vec![(out.tree_ids.len(), out.opp_eval_local_indices.len())];
                out
            }
            PoolBackend::Threaded(workers) => {
                let nw = workers.len();
                let mut buckets: Vec<Vec<(usize, u32)>> = (0..nw).map(|_| Vec::new()).collect();
                for (idx, b) in wave_per_tree.into_iter().enumerate() {
                    let owner = self.tree_owner.get(idx).copied().unwrap_or(0);
                    buckets[owner].push((idx, b));
                }
                let per_w: Vec<WorkerWaveOut> = py
                    .allow_threads(|| -> Result<Vec<WorkerWaveOut>, String> {
                        for (w, b) in workers.iter_mut().zip(buckets.into_iter()) {
                            w.tx.send(WorkerCmd::ExpandFrontier(b, cfg))
                                .map_err(|_| "MctsPool worker closed".to_string())?;
                        }
                        let mut outs = Vec::with_capacity(nw);
                        let mut first_err: Option<String> = None;
                        for w in workers.iter_mut() {
                            match w.rx.recv() {
                                Ok(WorkerReply::StepWave(Ok(o))) => outs.push(o),
                                Ok(WorkerReply::StepWave(Err(e))) => {
                                    if first_err.is_none() {
                                        first_err = Some(e);
                                    }
                                }
                                _ => {
                                    if first_err.is_none() {
                                        first_err = Some(
                                            "MctsPool worker died during expand_frontier_wave"
                                                .to_string(),
                                        );
                                    }
                                }
                            }
                        }
                        if let Some(e) = first_err {
                            return Err(e);
                        }
                        Ok(outs)
                    })
                    .map_err(PyValueError::new_err)?;

                self.last_wave_counts.clear();
                let tot_leaves: usize = per_w.iter().map(|o| o.tree_ids.len()).sum();
                let tot_opp: usize = per_w.iter().map(|o| o.opp_eval_local_indices.len()).sum();
                let tot_my_bytes: usize = per_w.iter().map(|o| o.my_wire.len()).sum();
                let tot_opp_bytes: usize = per_w.iter().map(|o| o.opp_wire.len()).sum();

                let mut tree_ids = Vec::with_capacity(tot_leaves);
                let mut node_ids = Vec::with_capacity(tot_leaves);
                let mut prev_actions = Vec::with_capacity(tot_leaves);
                let mut ancestor_ids = Vec::with_capacity(tot_leaves);
                let mut my_wire = Vec::with_capacity(tot_my_bytes);
                let mut opp_eval_indices = Vec::with_capacity(tot_opp);
                let mut opp_wire = Vec::with_capacity(tot_opp_bytes);
                let mut active_trees = 0_usize;
                let mut terminal_hits = 0_usize;
                let mut step_errors = 0_usize;

                let mut leaf_offset = 0_usize;
                for mut o in per_w {
                    let nl = o.tree_ids.len();
                    let no = o.opp_eval_local_indices.len();
                    self.last_wave_counts.push((nl, no));
                    tree_ids.append(&mut o.tree_ids);
                    node_ids.append(&mut o.node_ids);
                    prev_actions.append(&mut o.prev_actions);
                    ancestor_ids.append(&mut o.ancestor_ids);
                    my_wire.extend_from_slice(&o.my_wire);
                    for local_i in o.opp_eval_local_indices {
                        opp_eval_indices.push(leaf_offset + local_i);
                    }
                    opp_wire.extend_from_slice(&o.opp_wire);
                    active_trees += o.active_trees;
                    terminal_hits += o.terminal_hits;
                    step_errors += o.step_errors;
                    leaf_offset += nl;
                }

                WorkerWaveOut {
                    tree_ids,
                    node_ids,
                    prev_actions,
                    ancestor_ids,
                    my_wire,
                    opp_eval_local_indices: opp_eval_indices,
                    opp_wire,
                    active_trees,
                    terminal_hits,
                    step_errors,
                }
            }
        };

        Ok((
            merged.tree_ids,
            merged.node_ids,
            merged.prev_actions,
            merged.ancestor_ids,
            PyBytes::new(py, &merged.my_wire),
            merged.opp_eval_local_indices,
            PyBytes::new(py, &merged.opp_wire),
            merged.active_trees,
            merged.terminal_hits,
            merged.step_errors,
        ))
    }

    /// Run one virtual-loss descent wave across all active trees in parallel, returning packed leaf
    /// batches ready for a single batched GPU forward pass.
    #[pyo3(signature = (wave_per_tree, max_depth=6, c_puct=1.25, fpu_reduction=0.08, root_fpu_reduction=0.0, widen_2=6, widen_3=18, max_chance=3, max_switches=4, is_final_wave=false))]
    #[allow(clippy::too_many_arguments)]
    fn step_wave<'py>(
        &mut self,
        py: Python<'py>,
        wave_per_tree: Vec<u32>,
        max_depth: u16,
        c_puct: f64,
        fpu_reduction: f64,
        root_fpu_reduction: f64,
        widen_2: u32,
        widen_3: u32,
        max_chance: usize,
        max_switches: usize,
        is_final_wave: bool,
    ) -> PyResult<(
        Vec<usize>,
        Vec<u32>,
        Vec<u8>,
        Vec<Vec<u32>>,
        Bound<'py, PyBytes>,
        Vec<usize>,
        Bound<'py, PyBytes>,
        usize,
        usize,
        usize,
    )> {
        let cfg = StepWaveCfg {
            max_depth,
            c_puct,
            fpu_reduction,
            root_fpu_reduction,
            widen_2,
            widen_3,
            max_chance,
            max_switches,
            is_final_wave,
        };

        let merged: WorkerWaveOut = match &mut self.backend {
            PoolBackend::Inline(st) => {
                let budgets: Vec<(usize, u32)> = wave_per_tree.into_iter().enumerate().collect();
                let out = st.step_wave(budgets, cfg).map_err(PyValueError::new_err)?;
                self.last_wave_counts = vec![(out.tree_ids.len(), out.opp_eval_local_indices.len())];
                out
            }
            PoolBackend::Threaded(workers) => {
                let nw = workers.len();
                let mut buckets: Vec<Vec<(usize, u32)>> = (0..nw).map(|_| Vec::new()).collect();
                for (idx, b) in wave_per_tree.into_iter().enumerate() {
                    let owner = self.tree_owner.get(idx).copied().unwrap_or(0);
                    buckets[owner].push((idx, b));
                }

                let per_w: Vec<WorkerWaveOut> = py
                    .allow_threads(|| -> Result<Vec<WorkerWaveOut>, String> {
                        for (w, b) in workers.iter_mut().zip(buckets.into_iter()) {
                            w.tx.send(WorkerCmd::StepWave(b, cfg))
                                .map_err(|_| "MctsPool worker closed".to_string())?;
                        }
                        let mut outs = Vec::with_capacity(nw);
                        let mut first_err: Option<String> = None;
                        for w in workers.iter_mut() {
                            match w.rx.recv() {
                                Ok(WorkerReply::StepWave(Ok(o))) => outs.push(o),
                                Ok(WorkerReply::StepWave(Err(e))) => {
                                    if first_err.is_none() {
                                        first_err = Some(e);
                                    }
                                }
                                _ => {
                                    if first_err.is_none() {
                                        first_err = Some("MctsPool worker died during step_wave".to_string());
                                    }
                                }
                            }
                        }
                        if let Some(e) = first_err {
                            return Err(e);
                        }
                        Ok(outs)
                    })
                    .map_err(PyValueError::new_err)?;

                self.last_wave_counts.clear();
                let tot_leaves: usize = per_w.iter().map(|o| o.tree_ids.len()).sum();
                let tot_opp: usize = per_w.iter().map(|o| o.opp_eval_local_indices.len()).sum();
                let tot_my_bytes: usize = per_w.iter().map(|o| o.my_wire.len()).sum();
                let tot_opp_bytes: usize = per_w.iter().map(|o| o.opp_wire.len()).sum();

                let mut tree_ids = Vec::with_capacity(tot_leaves);
                let mut node_ids = Vec::with_capacity(tot_leaves);
                let mut prev_actions = Vec::with_capacity(tot_leaves);
                let mut ancestor_ids = Vec::with_capacity(tot_leaves);
                let mut my_wire = Vec::with_capacity(tot_my_bytes);
                let mut opp_eval_indices = Vec::with_capacity(tot_opp);
                let mut opp_wire = Vec::with_capacity(tot_opp_bytes);
                let mut active_trees = 0_usize;
                let mut terminal_hits = 0_usize;
                let mut step_errors = 0_usize;

                let mut leaf_offset = 0_usize;
                for mut o in per_w {
                    let nl = o.tree_ids.len();
                    let no = o.opp_eval_local_indices.len();
                    self.last_wave_counts.push((nl, no));
                    tree_ids.append(&mut o.tree_ids);
                    node_ids.append(&mut o.node_ids);
                    prev_actions.append(&mut o.prev_actions);
                    ancestor_ids.append(&mut o.ancestor_ids);
                    my_wire.extend_from_slice(&o.my_wire);
                    for local_i in o.opp_eval_local_indices {
                        opp_eval_indices.push(leaf_offset + local_i);
                    }
                    opp_wire.extend_from_slice(&o.opp_wire);
                    active_trees += o.active_trees;
                    terminal_hits += o.terminal_hits;
                    step_errors += o.step_errors;
                    leaf_offset += nl;
                }

                WorkerWaveOut {
                    tree_ids,
                    node_ids,
                    prev_actions,
                    ancestor_ids,
                    my_wire,
                    opp_eval_local_indices: opp_eval_indices,
                    opp_wire,
                    active_trees,
                    terminal_hits,
                    step_errors,
                }
            }
        };

        Ok((
            merged.tree_ids,
            merged.node_ids,
            merged.prev_actions,
            merged.ancestor_ids,
            PyBytes::new(py, &merged.my_wire),
            merged.opp_eval_local_indices,
            PyBytes::new(py, &merged.opp_wire),
            merged.active_trees,
            merged.terminal_hits,
            merged.step_errors,
        ))
    }

    /// Apply GPU leaf evaluations `(values, my_logits_flat, opp_logits_flat)` to expand pending
    /// leaves and back up all pending descents, returning the number of still-active trees.
    #[pyo3(signature = (values, my_logits, opp_logits, internal_our_actions=4, internal_opp_actions=4, internal_cum_prob=0.95))]
    fn apply_wave(
        &mut self,
        py: Python<'_>,
        values: Vec<f64>,
        my_logits: Vec<f32>,
        opp_logits: Vec<f32>,
        internal_our_actions: usize,
        internal_opp_actions: usize,
        internal_cum_prob: f64,
    ) -> PyResult<usize> {
        match &mut self.backend {
            PoolBackend::Inline(st) => Ok(st.apply_wave(WorkerApplyIn {
                values,
                my_logits,
                opp_logits,
                internal_our_actions,
                internal_opp_actions,
                internal_cum_prob,
            })),
            PoolBackend::Threaded(workers) => {
                let mut inputs = Vec::with_capacity(workers.len());
                let mut l_off = 0_usize;
                let mut o_off = 0_usize;
                for &(nl, no) in &self.last_wave_counts {
                    let v_slice = values
                        .get(l_off..l_off + nl)
                        .unwrap_or(&[])
                        .to_vec();
                    let ml_slice = my_logits
                        .get(l_off * N_ACTIONS..(l_off + nl) * N_ACTIONS)
                        .unwrap_or(&[])
                        .to_vec();
                    let ol_slice = opp_logits
                        .get(o_off * N_ACTIONS..(o_off + no) * N_ACTIONS)
                        .unwrap_or(&[])
                        .to_vec();
                    l_off += nl;
                    o_off += no;
                    inputs.push(WorkerApplyIn {
                        values: v_slice,
                        my_logits: ml_slice,
                        opp_logits: ol_slice,
                        internal_our_actions,
                        internal_opp_actions,
                        internal_cum_prob,
                    });
                }
                while inputs.len() < workers.len() {
                    inputs.push(WorkerApplyIn {
                        values: Vec::new(),
                        my_logits: Vec::new(),
                        opp_logits: Vec::new(),
                        internal_our_actions,
                        internal_opp_actions,
                        internal_cum_prob,
                    });
                }

                py.allow_threads(|| -> Result<usize, String> {
                    for (w, inp) in workers.iter_mut().zip(inputs.into_iter()) {
                        w.tx.send(WorkerCmd::ApplyWave(inp))
                            .map_err(|_| "MctsPool worker closed".to_string())?;
                    }
                    let mut rem_total = 0_usize;
                    for w in workers.iter_mut() {
                        match w.rx.recv() {
                            Ok(WorkerReply::ApplyWave(rem)) => rem_total += rem,
                            _ => return Err("MctsPool worker died during apply_wave".to_string()),
                        }
                    }
                    Ok(rem_total)
                })
                .map_err(PyRuntimeError::new_err)
            }
        }
    }

    /// Extract per-tree root payoff matrices & stats and clear all trees to release memory.
    #[pyo3(signature = (fpu_reduction=0.08, lam_me=0.05, lam_opp=0.08, backup_iters=40, pikl_backup=true))]
    fn extract_roots(
        &mut self,
        py: Python<'_>,
        fpu_reduction: f64,
        lam_me: f64,
        lam_opp: f64,
        backup_iters: usize,
        pikl_backup: bool,
    ) -> PyResult<Vec<PyRootExtract>> {
        let ecfg = ExtractCfg {
            fpu_reduction,
            lam_me,
            lam_opp,
            backup_iters,
            pikl_backup,
        };
        let mut flat: Vec<RootExtractData> = match &mut self.backend {
            PoolBackend::Inline(st) => st.extract_roots(ecfg),
            PoolBackend::Threaded(workers) => {
                let cap = self.tree_owner.len();
                py.allow_threads(|| -> Result<Vec<RootExtractData>, String> {
                    for w in workers.iter_mut() {
                        w.tx.send(WorkerCmd::ExtractRoots(ecfg))
                            .map_err(|_| "MctsPool worker closed".to_string())?;
                    }
                    let mut out = Vec::with_capacity(cap);
                    for w in workers.iter_mut() {
                        match w.rx.recv() {
                            Ok(WorkerReply::ExtractRoots(mut v)) => out.append(&mut v),
                            _ => return Err("MctsPool worker died during extract_roots".to_string()),
                        }
                    }
                    Ok(out)
                })
                .map_err(PyRuntimeError::new_err)?
            }
        };
        flat.sort_by_key(|r| r.global_idx);
        self.last_wave_counts.clear();
        self.tree_owner.clear();

        Ok(flat
            .into_iter()
            .map(|r| {
                (
                    r.my_actions,
                    r.opp_actions,
                    r.q_matrix,
                    r.pair_n,
                    r.my_n,
                    r.opp_n,
                    r.sims_done,
                    r.nodes_created,
                    r.max_depth_reached,
                    r.chance_widens,
                )
            })
            .collect())
    }
}
