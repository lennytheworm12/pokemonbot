// Damage estimates from @smogon/calc, for heuristic agents and as model input features.
//
// The opponent's spread and unrevealed item/ability are unknown, so their side is modelled
// with 84 EVs in every stat, a neutral nature, and only what has been revealed. A belief
// model over opponent sets should replace this guess later.
//
// All damage numbers are fractions of the target's max HP.
import {Pokemon, Move, Field, Generations} from '@smogon/calc';
import gen789 from '@smogon/calc/dist/mechanics/gen789.js';
import {Dex} from '@pkmn/dex';
import {createRequire} from 'node:module';
import * as fastcalc from './fastcalc.mjs';

export const GEN = Generations.get(9);
const UNKNOWN_EVS = {hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84};

// Most calcs repeat turn to turn (same matchup, same field), and the calc is the main cost of
// a decision, so results are memoised on the full description of their inputs.
// Stale entries are evicted, not the whole memo: two generations of up to MEMO_MAX / 2 entries
// each; a hit in the old one copies the entry into the new one, and when the new one is full the
// old one (everything not used since) is dropped. So recently used calcs always survive and the
// memo never holds more than MEMO_MAX. Measured (bench_features, 1000 ou games): hit rate 86.03%
// at 100k vs 86.06% for the earlier clear-all memo at 200k, same ms/decision, ~0.13 GB less RSS
// per worker. POKEBOT_MEMO_MAX overrides it.
const MEMO_MAX = Number(process.env.POKEBOT_MEMO_MAX) || 100_000;
let memo = new Map();
let memoOld = new Map();

export function remember(key, compute) {
  let v = memo.get(key);
  if (v === undefined) {
    v = memoOld.get(key);
    if (v === undefined) v = compute();
    if (memo.size >= MEMO_MAX / 2) {
      memoOld = memo;
      memo = new Map();
    }
    memo.set(key, v);
  }
  return v;
}

export function nameOf(kind, id) {
  if (!id) return undefined;
  const e = Dex[kind].get(id);
  return e.exists ? e.name : undefined;
}

// Called millions of times per run, so it has its own table instead of a memo string key.
const MOVE_INFO = new Map();
export function moveInfo(id) {
  let v = MOVE_INFO.get(id);
  if (v === undefined) {
    const m = Dex.moves.get(id);
    let accuracy = m.accuracy === true ? 1 : m.accuracy / 100;
    if (!Number.isFinite(accuracy)) {
      // An unknown id (or one with no numeric accuracy) would become NaN, which JSON sends as null.
      console.error(`moveInfo: no accuracy for move '${id}' (exists=${m.exists}); using 1`);
      accuracy = 1;
    }
    MOVE_INFO.set(id, v = {
      name: m.exists ? m.name : id,
      category: m.category,
      priority: m.priority,
      accuracy,
    });
  }
  return v;
}

/**
 * The calc's view of one side. The calc only uses hazards to decide whether a defender at full
 * HP would keep Multiscale / Shadow Shield / Tera Shell after switching in, so a Pokemon that is
 * already on the field (`onField`) must not see them, or those abilities are ignored (2x damage).
 */
export function sideState(conditions, {onField = false} = {}) {
  return {
    isReflect: !!conditions.reflect,
    isLightScreen: !!conditions.lightscreen,
    isAuroraVeil: !!conditions.auroraveil,
    isSR: !onField && !!conditions.stealthrock,
    spikes: !onField && conditions.spikes ? conditions.spikes.level : 0,
  };
}

/** Booster Energy / sun / terrain boost: which stat (the client keeps it on the volatile). */
export function boostedStatOf(p) {
  return (p?.volatiles?.protosynthesis || p?.volatiles?.quarkdrive)?.stat || undefined;
}

/** Supreme Overlord: fainted allies, which the client shows as a "fallenN" volatile. */
export function alliesFaintedOf(p) {
  return Number(Object.keys(p?.volatiles || {}).find(v => /^fallen\d$/.test(v))?.slice(6)) || undefined;
}

/**
 * HP fraction rounded down to 5% steps (full HP stays exact, and 1/2 and 1/3 stay on the right
 * side), so repeated calcs hit the memo. Damage as a fraction of max HP only depends on current
 * HP through a few abilities and moves (Multiscale, Torrent, Eruption...), which this keeps.
 */
export function hpBucket(frac) {
  if (frac >= 1) return 1;
  let q = Math.floor(frac * 20) / 20;
  if (frac > 1 / 2 && q <= 1 / 2) q = 0.51;
  else if (frac > 1 / 3 && q <= 1 / 3) q = 0.34;
  return Math.max(q, 0.01);
}

/** Plain description of a calc Pokemon; its JSON is the memo key. hpFrac stands in for curHP. */
function foeSpec(p) {
  return {
    species: p.speciesForme,
    opts: {
      level: p.level,
      item: nameOf('items', p.item),
      ability: nameOf('abilities', p.ability),
      evs: UNKNOWN_EVS,
      boosts: p.boosts,
      status: p.status || '',
      teraType: p.terastallized || undefined,
    },
    hpFrac: hpBucket(p.maxhp ? p.hp / p.maxhp : 1),
  };
}

/** Species and level as the request states them ("Slowking-Galar, L100, M"). */
function details(reqMon) {
  const parts = reqMon.details.split(', ');
  const lv = parts.find(x => /^L\d+$/.test(x));
  return {species: parts[0], level: lv ? Number(lv.slice(1)) : 100};
}

export function setFor(sets, reqMon) {
  // Nicknames default to the base species ("Slowking") and formes change mid-battle
  // ("Ogerpon-Wellspring-Tera"), so match on base species; Species Clause makes it unique.
  const base = Dex.species.get(details(reqMon).species).baseSpecies;
  const set = sets.find(s => Dex.species.get(s.species).baseSpecies === base);
  if (!set) throw new Error(`no set in own team for ${reqMon.ident} (${reqMon.details})`);
  return set;
}

function ownSpec(reqMon, set, {tera = false, boosts = {}, view = null} = {}) {
  const [hpPart, status] = reqMon.condition.split(' ');
  const [hp, maxhp] = hpPart.split('/').map(Number);
  const {species, level} = details(reqMon);
  return {
    species,
    opts: {
      level,
      item: nameOf('items', reqMon.item),
      ability: nameOf('abilities', reqMon.ability),
      nature: set.nature || 'Serious',
      evs: set.evs,
      ivs: set.ivs,
      boosts,
      status: status && status !== 'fnt' ? status : '',
      teraType: tera ? reqMon.teraType : (reqMon.terastallized || undefined),
      // Only the Pokemon on the field has these (from its client view).
      boostedStat: boostedStatOf(view),
      alliesFainted: alliesFaintedOf(view),
    },
    hpFrac: hpBucket(maxhp ? hp / maxhp : 0),
  };
}

// The calc doesn't list cosmetic formes (Minior-Blue, Florges-Blue, Gastrodon-East, Alcremie-*,
// Sawsbuck-Summer...) and crashed on them; they share the base species' stats and typing.
const calcNames = new Map();
function calcSpecies(name) {
  let out = calcNames.get(name);
  if (out === undefined) {
    out = name;
    if (!GEN.species.get(toCalcID(name))) {
      const base = Dex.species.get(name);
      if (base.exists && GEN.species.get(toCalcID(base.baseSpecies))) out = base.baseSpecies;
    }
    calcNames.set(name, out);
  }
  return out;
}
const toCalcID = s => ('' + s).toLowerCase().replace(/[^a-z0-9]+/g, '');

export function makeMon(spec) {
  // The client can report boosts past +-6 (e.g. a boost line it applies twice); the calc
  // indexes a table with them and crashes, so clamp.
  const boosts = spec.opts.boosts;
  let opts = spec.opts;
  if (boosts && Object.values(boosts).some(b => !(b >= -6 && b <= 6))) {
    opts = {...opts, boosts: Object.fromEntries(Object.entries(boosts).map(([k, b]) => [k, Math.max(-6, Math.min(6, b || 0))]))};
  }
  const mon = new Pokemon(GEN, calcSpecies(spec.species), opts);
  mon.originalCurHP = Math.max(1, Math.round(mon.maxHP() * spec.hpFrac));
  return mon;
}

// Memo keys. A spec's JSON fully describes it, but JSON keys run to hundreds of characters and
// hashing them dominated the memo, so each distinct JSON gets a short id (e.g. "3f;") once and
// keys are built from ids. A spec object is used for many calcs in one decision, so its id is
// also remembered per object. Ids are never reused, so dropping the table only costs misses.
const INTERN_MAX = 200_000;
let SPEC_IDS = new Map();
let nextSpecId = 0;
const KEYS = new WeakMap();
export function keyOf(obj) {
  let k = KEYS.get(obj);
  if (k === undefined) {
    const json = JSON.stringify(obj);
    k = SPEC_IDS.get(json);
    if (k === undefined) {
      if (SPEC_IDS.size >= INTERN_MAX) SPEC_IDS = new Map();
      SPEC_IDS.set(json, k = (nextSpecId++).toString(36) + ';');
    }
    KEYS.set(obj, k);
  }
  return k;
}

// --- fast path into @smogon/calc ---------------------------------------------------------
//
// calculate() clones both Pokemon, the move and the field before running the mechanics, and
// a Pokemon clone re-runs the constructor, which deep-copies the species entry and recomputes
// stats: together most of the cost of a calc. Here each spec is built once (by id) and kept as
// a pristine template that the mechanics never see; each calc gets a cheap copy of it whose
// mutable parts (boosts, stats, ...) are fresh. The mechanics reassign `types` and never
// change the species entry, so copies share it. Results are identical to calculate(); the
// check is sim/scripts/bench_features.mjs over thousands of battles.
const {calculateSMSSSV} = gen789;
const TEMPLATE_MAX = 100_000;
let MONS = new Map();
let FIELDS = new Map();
const MOVES = new Map();

function templateOf(spec) {
  const k = keyOf(spec);
  let m = MONS.get(k);
  if (m === undefined) {
    if (MONS.size >= TEMPLATE_MAX) MONS = new Map();
    MONS.set(k, m = makeMon(spec));
  }
  return m;
}

// The mechanics write to boosts, stats and rawStats (and reassign ability, item, types), never
// to ivs, evs, moves or the species entry, so only the first three are copied.
const MON_FIELDS = ['species', 'gen', 'name', 'types', 'level', 'gender', 'ability', 'abilityOn', 'isDynamaxed',
  'dynamaxLevel', 'weightkg', 'alliesFainted', 'boostedStat', 'teraType', 'item', 'nature', 'ivs', 'evs', 'boosts',
  'rawStats', 'stats', 'originalCurHP', 'status', 'toxicCounter', 'moves'];
const PROTO = Object.getPrototypeOf(new Pokemon(GEN, 'Pikachu'));
// Field by field, in constructor order, so copies share one hidden class (Object.assign onto
// Object.create() was several times slower). Guarded: a calc version with other fields falls
// back to the generic copy.
const FIELDS_OK = Object.keys(new Pokemon(GEN, 'Pikachu')).join() === MON_FIELDS.join();
function copyMon(t) {
  if (!FIELDS_OK) {
    const p = Object.assign(Object.create(Object.getPrototypeOf(t)), t);
    p.boosts = {...t.boosts};
    p.rawStats = {...t.rawStats};
    p.stats = {...t.stats};
    return p;
  }
  const p = Object.create(PROTO);
  p.species = t.species;
  p.gen = t.gen;
  p.name = t.name;
  p.types = t.types;
  p.level = t.level;
  p.gender = t.gender;
  p.ability = t.ability;
  p.abilityOn = t.abilityOn;
  p.isDynamaxed = t.isDynamaxed;
  p.dynamaxLevel = t.dynamaxLevel;
  p.weightkg = t.weightkg;
  p.alliesFainted = t.alliesFainted;
  p.boostedStat = t.boostedStat;
  p.teraType = t.teraType;
  p.item = t.item;
  p.nature = t.nature;
  p.ivs = t.ivs;
  p.evs = t.evs;
  p.boosts = {...t.boosts};
  p.rawStats = {...t.rawStats};
  p.stats = {...t.stats};
  p.originalCurHP = t.originalCurHP;
  p.status = t.status;
  p.toxicCounter = t.toxicCounter;
  p.moves = t.moves;
  return p;
}

function fieldOf(field) {
  const k = keyOf(field);
  let f = FIELDS.get(k);
  if (f === undefined) {
    if (FIELDS.size >= TEMPLATE_MAX) FIELDS = new Map();
    FIELDS.set(k, f = new Field(field));
  }
  return f;
}

function moveOf(name) {
  let m = MOVES.get(name);
  if (m === undefined) MOVES.set(name, m = new Move(GEN, name));
  return m;
}

/** Same result as calculate(GEN, makeMon(attacker), makeMon(defender), new Move(GEN, moveName),
 * new Field(field)); also returns the defender template, for its max HP. */
export function calcSpecs(attacker, defender, moveName, field) {
  const def = templateOf(defender);
  const r = calculateSMSSSV(GEN, copyMon(templateOf(attacker)), copyMon(def), moveOf(moveName).clone(), fieldOf(field).clone());
  return {r, def};
}

// --- Rust port (calc/, loaded as WebAssembly) -------------------------------------------
//
// The same calc compiled from Rust, several times faster; sim/scripts/check_fastcalc.mjs checks
// it against @smogon/calc on random matchups, and bench_features.mjs --src checks that features
// come out byte-identical. POKEBOT_CALC=js switches back to @smogon/calc.
// The port follows one @smogon/calc version; if package.json moves to another, use the JS calc
// until the port is updated (calc/README.md).
const CALC_VERSION = createRequire(import.meta.url)('@smogon/calc/package.json').version;
export const USE_WASM = process.env.POKEBOT_CALC !== 'js' && fastcalc.portedVersion() === CALC_VERSION;
if (process.env.POKEBOT_CALC !== 'js' && !USE_WASM) {
  console.error(`pokecalc was ported from @smogon/calc ${fastcalc.portedVersion()}, installed is ${CALC_VERSION}: using the JS calc`);
}
let WMONS = new Map();
let WFIELDS = new Map();
const WMOVES = new Map();

/** Drops all specs and fields once a table is nearly full. Dropping makes every handle invalid,
 * so this runs before a calc looks up its handles, never between them; the slack leaves room
 * for the two specs and one field a calc can add. */
function wmakeRoom() {
  if (WMONS.size >= TEMPLATE_MAX - 2 || WFIELDS.size >= TEMPLATE_MAX - 2) {
    fastcalc.clear();
    WMONS = new Map();
    WFIELDS = new Map();
  }
}

/** Registered spec: {h, maxHP, spe}. Call wmakeRoom() first. */
function wmonOf(spec) {
  const k = keyOf(spec);
  let m = WMONS.get(k);
  if (m === undefined) {
    const species = calcSpecies(spec.species);
    WMONS.set(k, m = fastcalc.addMon(species === spec.species ? spec : {...spec, species}));
  }
  return m;
}

function wfieldOf(field) {
  const k = keyOf(field);
  let f = WFIELDS.get(k);
  if (f === undefined) WFIELDS.set(k, f = fastcalc.addField(field));
  return f;
}

function wmoveOf(name) {
  let m = WMOVES.get(name);
  if (m === undefined) WMOVES.set(name, m = fastcalc.addMove(name));
  return m;
}

/** [lo, hi] of calcSpecs(...).r.range(), and the defender's max HP. */
export function calcRange(attacker, defender, moveName, field) {
  if (!USE_WASM) {
    const {r, def} = calcSpecs(attacker, defender, moveName, field);
    const [lo, hi] = r.range();
    return [lo, hi, def.maxHP()];
  }
  wmakeRoom();
  const d = wmonOf(defender);
  const a = wmonOf(attacker);
  return fastcalc.range(a.h, d.h, wmoveOf(moveName), wfieldOf(field));
}

/** calcSpecs(...).r.damage, and the defender's max HP. */
export function calcDamage(attacker, defender, moveName, field) {
  if (!USE_WASM) {
    const {r, def} = calcSpecs(attacker, defender, moveName, field);
    return {damage: r.damage, maxHP: def.maxHP()};
  }
  wmakeRoom();
  const d = wmonOf(defender);
  const a = wmonOf(attacker);
  return fastcalc.damage(a.h, d.h, wmoveOf(moveName), wfieldOf(field));
}

/** Damage table for one attacker, defender and field: moveId -> [lo, hi] (fractions of max HP),
 * filled as moves are asked for. A decision asks for every move of several attackers against
 * the same few defenders, so this builds one memo key per pair instead of one per move. */
export function pairTable(attacker, defender, field) {
  return remember('P|' + keyOf(attacker) + keyOf(defender) + keyOf(field), () => new Map());
}

/** percent() with the pair's table already looked up. */
export function percentIn(table, attacker, defender, moveId, field) {
  let v = table.get(moveId);
  if (v === undefined) {
    const info = moveInfo(moveId);
    if (info.category === 'Status') {
      v = [0, 0];
    } else {
      const [lo, hi, max] = calcRange(attacker, defender, info.name, field);
      v = [lo / max, hi / max];
    }
    table.set(moveId, v);
  }
  return v;
}

/** [lo, hi] damage of one move as fractions of the defender's max HP. */
export function percent(attacker, defender, moveId, field) {
  return percentIn(pairTable(attacker, defender, field), attacker, defender, moveId, field);
}

/** Highest [i] (0 lo, 1 hi) over `moveIds` for one pair, 0 when there are none: the same as
 * Math.max(...moveIds.map(id => percent(...)[i])) without the intermediate arrays. */
function bestOf(attacker, defender, moveIds, field, i) {
  if (!moveIds.length) return 0;
  const t = pairTable(attacker, defender, field);
  let best = -Infinity;
  for (const id of moveIds) best = Math.max(best, percentIn(t, attacker, defender, id, field)[i]);
  return best;
}

export function speedOf(spec) {
  return remember('s|' + keyOf(spec), () => (USE_WASM ? (wmakeRoom(), wmonOf(spec).spe) : templateOf(spec).stats.spe));
}

function typesOf(spec) {
  return remember('t|' + keyOf(spec), () => (USE_WASM ? (wmakeRoom(), fastcalc.monTypes(wmonOf(spec).h)) : templateOf(spec).types));
}

function typeEff(attackType, defTypes) {
  let m = 1;
  for (const t of defTypes) {
    // damageTaken codes: 0 neutral, 1 weak, 2 resist, 3 immune
    const e = Dex.types.get(t).damageTaken[attackType];
    m *= e === 1 ? 2 : e === 2 ? 0.5 : e === 3 ? 0 : 1;
  }
  return m;
}

/**
 * Damage and speed features for one decision.
 *
 * Without a belief tracker, the opponent is one guess: 84 EVs everywhere, neutral nature,
 * only what has been revealed. With one (see belief.mjs), every number is an average over
 * the tracker's likeliest sets for their active, weighted by probability, and two more
 * fields appear per party member: `opp_best_dmg_exp` (expected damage of their best move,
 * revealed or not) and `p_outspeed` (probability we move first at equal priority).
 */
export function buildFeatures(view, sideId, request, ownSets, tracker = null, {extras = true} = {}) {
  const me = view[sideId];
  const foe = me.foe;
  const oppView = foe.active[0];
  const myView = me.active[0];
  if (!request.side || !oppView || oppView.fainted || request.teamPreview) return null;
  const weather = view.field.weather;
  const terrain = view.field.terrain;
  // Their active is on the field; of ours, the active is too, but a benched Pokemon would take
  // hazards switching in.
  const ourField = {weather, terrain, attackerSide: sideState(me.sideConditions), defenderSide: sideState(foe.sideConditions, {onField: true})};
  const theirField = {weather, terrain, attackerSide: sideState(foe.sideConditions), defenderSide: sideState(me.sideConditions)};
  const theirFieldOnUs = {...theirField, defenderSide: sideState(me.sideConditions, {onField: true})};
  // The opponent as a weighted mixture of candidate sets (one plain guess without a tracker).
  const mix = tracker ? tracker.mixture(oppView) : [{spec: foeSpec(oppView), set: null, w: 1}];
  const avg = f => mix.reduce((a, m) => a + m.w * f(m), 0);
  const reqTeam = request.side.pokemon;
  const activeBoosts = myView ? {...myView.boosts} : {};

  // Our active's moves, as the request lists them (same order as "move N").
  let moves = null;
  const active = request.active?.[0];
  const activeReq = reqTeam.find(rp => rp.active);
  if (active && activeReq) {
    const set = setFor(ownSets, activeReq);
    const base = ownSpec(activeReq, set, {boosts: activeBoosts, view: myView});
    const tera = active.canTerastallize ? ownSpec(activeReq, set, {tera: true, boosts: activeBoosts, view: myView}) : null;
    // Both ends in one pass; each is the same left-to-right weighted sum avg() makes.
    const range = (att, tables, id) => {
      let lo = 0;
      let hi = 0;
      for (let i = 0; i < mix.length; i++) {
        const v = percentIn(tables[i], att, mix[i].spec, id, ourField);
        lo += mix[i].w * v[0];
        hi += mix[i].w * v[1];
      }
      return [lo, hi];
    };
    const baseT = mix.map(m => pairTable(base, m.spec, ourField));
    const teraT = tera ? mix.map(m => pairTable(tera, m.spec, ourField)) : null;
    moves = active.moves.map(m => {
      const info = moveInfo(m.id);
      return {
        id: m.id,
        category: info.category,
        priority: info.priority,
        accuracy: info.accuracy,
        dmg: range(base, baseT, m.id),
        tera_dmg: tera ? range(tera, teraT, m.id) : null,
      };
    });
  }

  // Every party member (request order): our best hit on their active, their best revealed
  // hit on us, how well their types hit us, and speed. null for fainted members.
  const oppMoves = oppView.moveSlots.map(m => m.id).filter(id => moveInfo(id).category !== 'Status');
  // Their STAB types: after Terastallizing, the Tera type and the original ones.
  const oppTypes = [...new Set([...oppView.types, ...oppView.getTypes(true)])].filter(t => Dex.types.get(t).exists);
  const maxOf = xs => (xs.length ? Math.max(...xs) : 0);
  const party = reqTeam.map(rp => {
    if (rp.condition.endsWith(' fnt') || rp.condition.startsWith('0')) return null;
    const mon = ownSpec(rp, setFor(ownSets, rp), {boosts: rp.active ? activeBoosts : {}, view: rp.active ? myView : null});
    // Defending types: a Terastallized Pokemon has only its Tera type (Stellar keeps its own).
    const myTypes = rp.terastallized && rp.terastallized !== 'Stellar' ? [rp.terastallized] : typesOf(mon);
    const field = rp.active ? theirFieldOnUs : theirField;
    const out = {
      best_dmg: avg(m => bestOf(mon, m.spec, rp.moves, ourField, 1)),
      opp_best_known_dmg: oppMoves.length ? avg(m => bestOf(m.spec, mon, oppMoves, field, 1)) : null,
      opp_stab_eff: oppTypes.length ? Math.max(...oppTypes.map(t => typeEff(t, myTypes))) : 1,
      speed: speedOf(mon),
    };
    if (tracker && extras) {
      const known = mix.some(m => m.set.moves.some(id => moveInfo(id).category !== 'Status'));
      out.opp_best_dmg_exp = known
        ? avg(m => maxOf(m.set.moves.filter(id => moveInfo(id).category !== 'Status').map(id => percent(m.spec, mon, id, field)[1])))
        : null;
      out.p_outspeed = tracker.outspeedProb(view, rp, rp.active ? myView : null, out.speed, mix);
    }
    return out;
  });
  return {moves, party, opp_speed_est: avg(m => speedOf(m.spec))};
}
