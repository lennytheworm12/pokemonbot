// The learned policy's state encoding, computed in the sim worker instead of the Python actor.
//
// This is a port of src/pokebot/encoding/encoder.py (StateEncoder.encode), BeliefFeatures.row
// (src/pokebot/belief.py), legal_actions (src/pokebot/actions.py) and material()
// (src/pokebot/rl/rollout.py). The Python actor runs one thread for many battles, and turning
// observations into arrays (and parsing the JSON they arrive in) was most of that thread's work;
// here it runs in the sim workers, in parallel, and the actor receives finished arrays.
//
// The output must be exactly what the Python encoder makes from the same decision, byte for
// byte: tests/test_worker_encode.py checks it on thousands of decisions. Layouts and constant
// lists come from Python (StateEncoder.worker_spec()), so only the logic is duplicated here.
//
// The Python encoder sees the decision after a JSON round trip, so a few JavaScript details are
// mapped to what it would see: missing fields are None, -0 arrives as 0, and Python truthiness
// ([] and '' are false) decides the `x or y` fallbacks.
import {readFileSync} from 'node:fs';

const SPECS = new Map();

/** Registers an encoder layout from Python; returns its id. */
export function registerEncoder(id, spec) {
  SPECS.set(id, compile(spec));
  return id;
}

export function hasEncoder(id) {
  return SPECS.has(id);
}

const truthy = x => !(x === undefined || x === null || x === false || x === 0 || x === '' ||
  (Array.isArray(x) && x.length === 0) || (typeof x === 'object' && !Array.isArray(x) && Object.keys(x).length === 0));
// Python's toID as encoding/vocab.py writes it (lowercase, then drop all but a-z0-9).
const ID_CACHE = new Map();
function toId(name) {
  if (!name) return '';
  let v = ID_CACHE.get(name);
  if (v === undefined) {
    v = String(name).toLowerCase().replace(/[^a-z0-9]/g, '');
    if (ID_CACHE.size > 100_000) ID_CACHE.clear();
    ID_CACHE.set(name, v);
  }
  return v;
}

function compile(spec) {
  const dex = JSON.parse(readFileSync(spec.dex_path, 'utf8'));
  const table = ids => {
    const m = new Map();
    ids.forEach((id, i) => m.set(id, spec.n_reserved + i));
    return m;
  };
  const order = dex.order;
  for (const k of ['species', 'moves', 'items', 'abilities']) {
    if (order[k].length !== spec.vocab_sizes[k]) throw new Error(`encoder vocab ${k}: ${order[k].length} != ${spec.vocab_sizes[k]}`);
  }
  const c = {
    ...spec,
    species: table(order.species), moves: table(order.moves), items: table(order.items), abilities: table(order.abilities),
    speciesData: dex.species, moveData: dex.moves,
    typeIdx: new Map(spec.types.map((t, i) => [t, i])),
    moveCache: new Map(),
  };
  c.mi = spec.mon_blocks; c.vi = spec.move_blocks; c.gi = spec.glob_blocks;
  return c;
}

function tableIndex(c, tbl, name, unknown = false) {
  const key = toId(name);
  if (!key) return unknown ? c.unknown : c.none;
  return tbl.get(key) ?? c.other;
}

function typeIndex(c, name) {
  if (!name) return -1;
  return c.typeIdx.get(name) ?? -1;
}

/** Python's sum() of numbers that came through JSON, where an integral value is a Python int
 * unless `isFloat(i)` says the Python code wrote a float literal there. Python 3.12+ adds
 * floats with Neumaier compensation (ints plainly); older Pythons add left to right. */
function pySum(c, xs, isFloat = () => false) {
  if (!c.py_sum_neumaier) {
    let a = 0;
    for (const x of xs) a += x;
    return a;
  }
  let i = 0;
  let ir = 0;
  for (; i < xs.length && Number.isInteger(xs[i]) && !isFloat(i); i++) ir += xs[i];
  if (i === xs.length) return ir;
  let f = ir + xs[i++];
  let comp = 0;
  for (; i < xs.length; i++) {
    const x = xs[i];
    if (Number.isInteger(x) && !isFloat(i)) {
      f += x;
      continue;
    }
    const t = f + x;
    if (Math.abs(f) >= Math.abs(x)) comp += (f - t) + x;
    else comp += (x - t) + f;
    f = t;
  }
  if (comp && Number.isFinite(comp)) f += comp;
  return f;
}

// float32 store of a value Python would have read back from JSON (where -0 is 0).
const z = x => (x === 0 ? 0 : x);

function level(details) {
  for (const part of String(details).split(', ')) {
    if (part.startsWith('L') && /^[0-9]+$/.test(part.slice(1))) return Number(part.slice(1));
  }
  return 100;
}

/** Static features of one move (embedding id, its row, type index), cached per move id. */
function moveStatic(c, mid) {
  let hit = c.moveCache.get(mid);
  if (hit) return hit;
  const V = c.vi;
  const g = new Float32Array(c.move_dim);
  g[V.present[0]] = 1;
  g[V.known[0]] = 1;
  const data = Object.hasOwn(c.moveData, mid) ? c.moveData[mid] : undefined;
  let ti = -1;
  if (data) {
    ti = typeIndex(c, data.type);
    if (ti >= 0) g[V.type[0] + ti] = 1;
    g[V.category[0] + c.categories.indexOf(data.category)] = 1;
    g[V.power[0]] = Math.min(data.bp, 250) / 250;
    g[V.never_misses[0]] = data.acc > 100 ? 1 : 0;
    g[V.accuracy[0]] = Math.min(data.acc, 100) / 100;
    g[V.priority[0]] = data.priority / 7;
    c.move_flags.forEach((fl, i) => { g[V.flags[0] + i] = data[fl] ? 1 : 0; });
  }
  hit = {idx: mid ? (c.moves.get(mid) ?? c.other) : c.pad, g, ti};
  c.moveCache.set(mid, hit);
  return hit;
}

class Out {
  constructor(c) {
    const n = 2 * c.n_slots;
    this.c = c;
    this.species = new Int32Array(n);
    this.items = new Int32Array(n);
    this.abilities = new Int32Array(n);
    this.moves = new Int32Array(n * c.n_moves);
    this.mon = new Float32Array(n * c.mon_dim);
    this.move = new Float32Array(n * c.n_moves * c.move_dim);
    this.glob = new Float32Array(c.glob_dim);
    this.belief = new Float32Array(c.n_slots * c.belief_dim);
    this.mask = new Uint8Array(c.n_actions);
  }
}

function common(c, out, s, mon, sid, st) {
  const M = c.mi;
  const f = out.mon;
  const o = s * c.mon_dim;
  f[o + M.present[0]] = 1;
  f[o + M.active[0]] = truthy(mon.active) ? 1 : 0;
  f[o + M.fainted[0]] = truthy(mon.fainted) ? 1 : 0;
  const si = c.statuses.indexOf(mon.status);
  if (si >= 0) f[o + M.status[0] + si] = 1;
  for (const [k, b] of Object.entries(mon.boosts || {})) {
    const bi = c.boosts.indexOf(k);
    if (bi >= 0) f[o + M.boosts[0] + bi] = z(b / 6);
  }
  const data = Object.hasOwn(c.speciesData, sid) ? c.speciesData[sid] : undefined;
  const types = truthy(mon.types) ? mon.types : (data ? data.types : []);
  for (const t of types) {
    const ti = typeIndex(c, t);
    if (ti >= 0) f[o + M.types[0] + ti] = 1;
  }
  // STAB types for this Pokemon's moves: its type columns, plus its original types once
  // Terastallized (encoder.py _common).
  st.stab = f.slice(o + M.types[0], o + M.types[0] + M.types[1]);
  if (truthy(mon.tera)) {
    f[o + M.terastallized[0]] = 1;
    for (const t of (data ? data.types : [])) {
      const ti = typeIndex(c, t);
      if (ti >= 0) st.stab[ti] = 1;
    }
  }
  if (data) {
    for (let i = 0; i < 6; i++) f[o + M.base_stats[0] + i] = Math.fround(data.base[i]) / c.base_scale;
  }
  let fallen = 0;
  for (const vol of mon.volatiles || []) {
    const vid = toId(vol);
    const vi = c.volatiles.indexOf(vid);
    if (vi >= 0) f[o + M.volatiles[0] + vi] = 1;
    else if (vid.startsWith('protosynthesis') || vid.startsWith('quarkdrive')) f[o + M.booster_active[0]] = 1;
    else if (vid.startsWith('fallen') && /^[0-9]+$/.test(vid.slice(6))) fallen = Number(vid.slice(6));
  }
  f[o + M.fallen[0]] = fallen / 5;
}

function encodeMove(c, out, s, k, moveId, st, reqMove, calc) {
  const mid = toId(moveId);
  const {idx, g: stat, ti} = moveStatic(c, mid);
  out.moves[s * c.n_moves + k] = idx;
  const o = (s * c.n_moves + k) * c.move_dim;
  const g = out.move;
  g.set(stat, o);
  const V = c.vi;
  if (ti >= 0) g[o + V.stab[0]] = st.stab[ti];
  if (reqMove !== null && reqMove !== undefined) {
    g[o + V.pp_known[0]] = 1;
    g[o + V.pp[0]] = z((reqMove.pp ?? 0) / Math.max(reqMove.maxpp ?? 1, 1));
    g[o + V.disabled[0]] = truthy(reqMove.disabled) ? 1 : 0;
  }
  if (calc !== null && calc !== undefined) {
    g[o + V.calc_present[0]] = 1;
    g[o + V.dmg_lo[0]] = z(Math.min(calc.dmg[0], 1));
    g[o + V.dmg_hi[0]] = z(Math.min(calc.dmg[1], 1));
    if (truthy(calc.tera_dmg)) {
      g[o + V.tera_dmg_lo[0]] = z(Math.min(calc.tera_dmg[0], 1));
      g[o + V.tera_dmg_hi[0]] = z(Math.min(calc.tera_dmg[1], 1));
    }
  }
}

function ownMon(c, out, s, mon, rp, calc, activeReq, moveCalc) {
  const M = c.mi;
  const f = out.mon;
  const o = s * c.mon_dim;
  const sid = toId(mon.species);
  out.species[s] = tableIndex(c, c.species, sid);
  out.items[s] = tableIndex(c, c.items, mon.item);
  out.abilities[s] = tableIndex(c, c.abilities, mon.ability);
  const st = {};
  common(c, out, s, mon, sid, st);
  f[o + M.is_mine[0]] = 1;
  f[o + M.revealed[0]] = 1;
  f[o + M.hp[0]] = z(mon.hp);
  f[o + M.level[0]] = level(rp.details ?? '') / 100;
  const ti = typeIndex(c, truthy(mon.tera) ? mon.tera : mon.tera_type);
  if (ti >= 0) f[o + M.tera_type[0] + ti] = 1;
  const stats = truthy(mon.stats) ? mon.stats : {};
  f[o + M.stats_known[0]] = 1;
  const vals = [mon.maxhp ?? 0, ...c.stats.slice(1).map(k => stats[k] ?? 0)];
  for (let i = 0; i < 6; i++) f[o + M.stats[0] + i] = Math.fround(vals[i]) / c.stat_scale;
  f[o + M.item_known[0]] = f[o + M.ability_known[0]] = f[o + M.moves_known[0]] = 1;
  if (truthy(calc)) {
    f[o + M.calc_present[0]] = 1;
    f[o + M.calc_best_dmg[0]] = z(Math.min(calc.best_dmg, 1));
    if (calc.opp_best_known_dmg !== null && calc.opp_best_known_dmg !== undefined) {
      f[o + M.calc_opp_best_dmg[0]] = z(Math.min(calc.opp_best_known_dmg, 1));
      f[o + M.calc_opp_dmg_known[0]] = 1;
    }
    f[o + M.calc_opp_stab_eff[0]] = z(calc.opp_stab_eff / 4);
    f[o + M.calc_speed[0]] = z(calc.speed / c.stat_scale);
  }
  const reqMoves = activeReq ? activeReq.moves : undefined;
  const ids = truthy(reqMoves) ? reqMoves.map(m => m.id) : [...(mon.moves || [])];
  for (let k = 0; k < Math.min(ids.length, c.n_moves); k++) {
    const rm = truthy(reqMoves) ? reqMoves[k] : null;
    const mc = k < moveCalc.length ? moveCalc[k] : null;
    encodeMove(c, out, s, k, ids[k], st, rm, mc);
  }
}

function oppMon(c, out, s, mon) {
  const M = c.mi;
  const f = out.mon;
  const o = s * c.mon_dim;
  const sid = toId(mon.species);
  out.species[s] = tableIndex(c, c.species, sid);
  const removed = (mon.volatiles || []).some(x => toId(x) === 'itemremoved') || truthy(mon.item_gone);
  const item = mon.item;
  if (item === null || item === undefined || item === '' || item === '(exists)') {
    out.items[s] = removed ? tableIndex(c, c.items, null) : c.unknown;
  } else {
    out.items[s] = tableIndex(c, c.items, item);
  }
  out.abilities[s] = tableIndex(c, c.abilities, mon.ability, true);
  const st = {};
  common(c, out, s, mon, sid, st);
  const seen = mon.hp > 0 || truthy(mon.fainted);
  f[o + M.revealed[0]] = seen ? 1 : 0;
  f[o + M.hp[0]] = seen ? z(mon.hp) : 1;
  f[o + M.level[0]] = (mon.level ?? 100) / 100;
  const ti = typeIndex(c, mon.tera);
  if (ti >= 0) f[o + M.tera_type[0] + ti] = 1;
  f[o + M.item_known[0]] = out.items[s] !== c.unknown ? 1 : 0;
  f[o + M.ability_known[0]] = out.abilities[s] !== c.unknown ? 1 : 0;
  const known = mon.moves || [];
  f[o + M.moves_known[0]] = Math.min(known.length, c.n_moves) / c.n_moves;
  for (let k = 0; k < c.n_moves; k++) {
    if (k < known.length) encodeMove(c, out, s, k, known[k], st, null, null);
    else out.moves[s * c.n_moves + k] = c.unknown;
  }
}

function globalFeats(c, out, obs, features) {
  const G = c.gi;
  const g = out.glob;
  const req = obs.request;
  const active = (truthy(req.active) ? req.active : [{}])[0] || {};
  g[G.turn[0]] = Math.min(obs.turn || 0, 100) / 100;
  g[G.team_preview[0]] = truthy(req.teamPreview) ? 1 : 0;
  g[G.force_switch[0]] = truthy((truthy(req.forceSwitch) ? req.forceSwitch : [false])[0]) ? 1 : 0;
  g[G.trapped[0]] = truthy(active.trapped) || truthy(active.maybeTrapped) ? 1 : 0;
  g[G.can_tera[0]] = truthy(active.canTerastallize) ? 1 : 0;
  g[G.my_tera_used[0]] = obs.me.team.some(m => truthy(m.tera)) ? 1 : 0;
  g[G.opp_tera_used[0]] = obs.opp.team.some(m => truthy(m.tera)) ? 1 : 0;
  const field = obs.field;
  let w = toId(field.weather);
  if (Object.hasOwn(c.weather_aliases, w)) w = c.weather_aliases[w];
  const wi = c.weathers.indexOf(w);
  if (wi >= 0) g[G.weather[0] + wi] = 1;
  let t = toId(field.terrain);
  t = t.endsWith('terrain') ? t : t + 'terrain';
  const ti = c.terrains.indexOf(t);
  if (ti >= 0) g[G.terrain[0] + ti] = 1;
  for (const pw of field.pseudo_weather || []) {
    const pi = c.pseudo_weathers.indexOf(toId(pw));
    if (pi >= 0) g[G.pseudo_weather[0] + pi] = 1;
  }
  for (const [prefix, condsRaw] of [['my', obs.me.conditions], ['opp', obs.opp.conditions]]) {
    const conds = new Map();
    for (const [k, v] of Object.entries(condsRaw)) conds.set(toId(k), v);
    for (const [cname, div] of c.side_conditions) {
      g[G[`${prefix}_${cname}`][0]] = Math.min(conds.get(cname) ?? 0, div) / div;
    }
  }
  const N = c.n_slots;
  g[G.my_alive[0]] = obs.me.team.filter(m => !truthy(m.fainted)).length / N;
  const total = truthy(obs.opp.total) ? obs.opp.total : N;
  g[G.opp_alive[0]] = (total - obs.opp.team.filter(m => truthy(m.fainted)).length) / N;
  g[G.opp_revealed[0]] = obs.opp.team.filter(m => m.hp > 0 || truthy(m.fainted)).length / N;
  g[G.opp_total[0]] = total / N;
  if (truthy(features)) {
    g[G.calc_present[0]] = 1;
    g[G.calc_opp_speed[0]] = z((features.opp_speed_est ?? 0) / c.stat_scale);
  }
  g[G.belief_present[0]] = c.belief_dim > 0 ? 1 : 0;
}

/** BeliefFeatures.row (belief.py) of one belief summary entry. Cached on the entry, which the
 * tracker reuses while the belief is unchanged. */
const ROWS = new WeakMap();
function beliefRow(c, e) {
  let r = ROWS.get(e);
  if (r) return r;
  const B = c.belief;
  // items.get(i, 0.0): a missing slot is the float 0.0.
  const has = B.item_slots.map(i => Object.hasOwn(e.items, i));
  const items = B.item_slots.map((i, k) => (has[k] ? e.items[i] : 0));
  const other = Math.max(0, 1 - pySum(c, items, k => !has[k]));
  const tera = B.tera_types.map(t => e.tera_types[t] ?? 0);
  const roles = B.move_roles.map(ids => {
    let pNone = 1;
    for (const mid of ids) pNone *= 1 - (e.moves[mid] ?? 0);
    return 1 - pNone;
  });
  const s = e.speed;
  const sc = B.speed_scale;
  const speed = [s.p10 / sc, s.p50 / sc, s.p90 / sc, (s.max - s.min) / sc, s.p_scarf];
  const certainty = [e.sets.length ? e.sets[0].p : 0, e.known_stats ? 1 : 0];
  r = Float32Array.from([...items, other, ...tera, ...roles, ...speed, ...certainty].map(z));
  ROWS.set(e, r);
  return r;
}

function fainted(mon) {
  return mon.condition.endsWith(' fnt') || mon.condition.startsWith('0');
}

/** legal_actions (actions.py) as a mask. */
function legalMask(c, request, mask) {
  if (truthy(request.wait) || truthy(request.teamPreview)) return;
  const party = request.side.pokemon;
  const {move0, tera0, switch0} = c;
  if (truthy(request.forceSwitch)) {
    if (!truthy(request.forceSwitch[0])) return;
    const reviving = party[0].reviving ?? false;
    for (let pos = 1; pos < party.length; pos++) if (fainted(party[pos]) === reviving) mask[switch0 + pos - 1] = 1;
    return;
  }
  const active = request.active[0];
  const moves = [];
  active.moves.forEach((m, slot) => {
    if (truthy(m.disabled) || ((m.pp ?? 1) === 0 && m.id !== 'struggle')) return;
    moves.push(move0 + slot);
  });
  for (const i of moves) mask[i] = 1;
  if (truthy(active.canTerastallize)) for (const i of moves) mask[tera0 + i] = 1;
  if (!(truthy(active.trapped) || truthy(active.maybeTrapped))) {
    for (let pos = 1; pos < party.length; pos++) {
      if (!truthy(party[pos].active) && !fainted(party[pos])) mask[switch0 + pos - 1] = 1;
    }
  }
}

/** material() (rl/rollout.py): our HP minus theirs over 6, unrevealed opponents at full. */
export function material(id, obs) {
  const c = SPECS.get(id);
  const mine = pySum(c, obs.me.team.filter(m => !truthy(m.fainted)).map(m => m.hp));
  const oppTeam = obs.opp.team;
  // `p["hp"] if p["hp"] > 0 else 1.0`: the 1.0 is a float literal.
  const vals = oppTeam.filter(p => !truthy(p.fainted)).map(p => (p.hp > 0 ? [p.hp, false] : [1, true]));
  const theirs = pySum(c, vals.map(v => v[0]), k => vals[k][1]) + Math.max(0, (obs.opp.total ?? 6) - oppTeam.length);
  return (mine - theirs) / 6.0;
}

/** One decision as the bytes of the Python EncodedState arrays, in field order (ids as int32;
 * see StateEncoder.worker_spec for the layout), base64. */
export function encodeObservation(id, obs, features) {
  const c = SPECS.get(id);
  if (!c) throw new Error(`unknown encoder ${id}`);
  const out = new Out(c);
  const request = obs.request;
  const reqTeam = request.side?.pokemon || [];
  const reqActive = (truthy(request.active) ? request.active : [null])[0];
  const partyCalc = (truthy(features) && truthy(features.party)) ? features.party : [];
  const moveCalc = (truthy(features) && truthy(features.moves)) ? features.moves : [];
  obs.me.team.slice(0, c.n_slots).forEach((mon, i) => {
    const rp = i < reqTeam.length ? reqTeam[i] : {};
    const calc = i < partyCalc.length ? partyCalc[i] : null;
    const activeReq = truthy(mon.active) && i === 0 ? reqActive : null;
    ownMon(c, out, i, mon, rp, calc, activeReq, activeReq ? moveCalc : []);
  });
  obs.opp.team.slice(0, c.n_slots).forEach((mon, j) => oppMon(c, out, c.n_slots + j, mon));
  globalFeats(c, out, obs, features);
  legalMask(c, request, out.mask);
  if (c.belief_dim > 0) {
    const raw = obs.belief;
    if (raw) {
      const k = Math.min(obs.opp.team.length, raw.length, c.n_slots);
      for (let i = 0; i < k; i++) out.belief.set(beliefRow(c, raw[i]), i * c.belief_dim);
    }
  }
  const parts = [out.species, out.items, out.abilities, out.moves, out.mon, out.move, out.glob, out.belief, out.mask];
  let n = 0;
  for (const p of parts) n += p.byteLength;
  const buf = Buffer.allocUnsafe(n);
  let at = 0;
  for (const p of parts) {
    buf.set(new Uint8Array(p.buffer, p.byteOffset, p.byteLength), at);
    at += p.byteLength;
  }
  return buf.toString('base64');
}
