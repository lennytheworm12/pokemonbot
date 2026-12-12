// The Rust port of @smogon/calc's Gen 9 damage calc (calc/ in the repo), loaded as WebAssembly.
// Same numbers as calculate(); checked by sim/scripts/check_fastcalc.mjs. Specs, fields and moves
// are registered once (JSON in) and referred to by integer handles afterwards.
import {readFileSync} from 'node:fs';

const WASM_URL = new URL('../calc/pokecalc.wasm', import.meta.url);
const w = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(WASM_URL)), {}).exports;
w.init();

const enc = new TextEncoder();
const dec = new TextDecoder();
let out = null;
function outView() {
  if (!out || out.buffer !== w.memory.buffer) out = new Float64Array(w.memory.buffer, w.out_ptr(), 4 + 16 * 16);
  return out;
}

function withText(text, fn) {
  const bytes = enc.encode(text);
  const p = w.alloc(bytes.length);
  new Uint8Array(w.memory.buffer, p, bytes.length).set(bytes);
  try {
    return fn(p, bytes.length);
  } finally {
    w.dealloc(p, bytes.length);
  }
}

function text() {
  return dec.decode(new Uint8Array(w.memory.buffer, w.err_ptr(), w.err_len()));
}

function check(h) {
  if (h < 0) throw new Error(`pokecalc: ${text()}`);
  return h;
}

/** Version of @smogon/calc the port's data and mechanics were taken from. */
export function portedVersion() {
  w.data_version();
  return text();
}

/** Registers a calc spec ({species, opts, hpFrac}); returns {h, maxHP, spe}. */
export function addMon(spec) {
  const h = check(withText(JSON.stringify(spec), (p, n) => w.add_mon(p, n)));
  const o = outView();
  return {h, maxHP: o[0], spe: o[1]};
}

export function monTypes(h) {
  check(w.mon_types(h));
  const t = text();
  return t ? t.split(',') : [];
}

export function addField(field) {
  return check(withText(JSON.stringify(field), (p, n) => w.add_field(p, n)));
}

export function addMove(name) {
  return check(withText(name, (p, n) => w.add_move(p, n)));
}

/** Drops every registered spec and field (their handles become invalid). */
export function clear() {
  w.clear();
}

/** Result.range() and the defender's max HP: [lo, hi, maxHP]. */
export function range(att, def, move, field) {
  check(w.calc(att, def, move, field));
  const o = outView();
  return [o[1], o[2], o[0]];
}

/** result.damage in @smogon/calc's shape (number, 16 rolls, or per-hit rows), and max HP. */
export function damage(att, def, move, field) {
  check(w.calc(att, def, move, field));
  const o = outView();
  const kind = o[3];
  let d;
  if (kind === 0) d = o[4];
  else if (kind === 1) d = Array.from(o.subarray(4, 20));
  else if (kind === 3) d = [o[4], o[4]];
  else {
    d = [];
    for (let i = 0; i < o[4]; i++) d.push(Array.from(o.subarray(5 + 16 * i, 21 + 16 * i)));
  }
  return {damage: d, maxHP: o[0]};
}
