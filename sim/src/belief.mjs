// Belief over the opponent's hidden sets: for each opposing Pokemon, a probability
// distribution over its moves, item, ability, Tera type and EV spread.
//
// How it works (a particle filter, in plain terms):
//
// 1. Prior. Smogon usage stats (data/stats/) say, per species, how often each move, item,
//    ability, Tera type and spread is used. We draw N complete candidate sets ("particles")
//    from those frequencies, and down-weight incoherent combinations (Choice Specs with three
//    status moves, a -Atk nature on a physical attacker, ...), since the stats only give
//    each attribute separately, not how they go together.
// 2. Hard evidence. Anything the battle has revealed (moves used, an item or ability shown,
//    the Tera type) is fixed in every particle: the particles are redrawn conditioned on it.
// 3. Soft evidence. Every observation that some sets explain better than others multiplies
//    each particle's weight by how likely that observation was under it (Bayes' rule):
//      - damage they did to us (our HP is exact), and damage we did to them (in %),
//        compared with @smogon/calc's 16 damage rolls for that particle's spread/item/ability;
//      - who moved first when both used a move of the same priority (their Speed vs ours);
//      - things that did not happen: no Leftovers heal, no Life Orb recoil, hazard damage
//        (so no Heavy-Duty Boots), two different moves in a row (so no Choice item), a status
//        move (so no Assault Vest).
//    Every likelihood keeps a small floor, so one mis-modelled event can't zero out the truth.
//
// The tracker sees exactly the protocol lines its player would see online, so it can run
// against the real ladder unchanged.
import {readFileSync, readdirSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {Dex} from '@pkmn/dex';

import {teraOf} from './clientfix.mjs';
import {calcDamage, hpBucket, keyOf, makeMon, moveInfo, nameOf, remember, sideState} from './features.mjs';

export const N_PARTICLES = 128;
// Sets that damage features average over (each costs a damage calc per move).
export const MIXTURE_K = 5;
// POKEBOT_BELIEF_SOFT=0 turns off soft evidence (prior + revealed facts only): for evaluation.
const SOFT = process.env.POKEBOT_BELIEF_SOFT !== '0';
const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const STATS_DIR = fileURLToPath(new URL('../../data/stats/', import.meta.url));

// Likelihood floors: how much we distrust each kind of observation.
const EPS_DAMAGE = 0.03;
const EPS_SPEED = 0.05;
const EPS_NOT_ITEM = 0.05;

const CHOICE = ['choiceband', 'choicespecs', 'choicescarf'];
const CHOICE_OK_STATUS = new Set(['trick', 'switcheroo']);
// Damage the calc can't predict from the set (fixed, counter-style, or history-dependent).
const UNMODELLED = new Set([
  'counter', 'mirrorcoat', 'metalburst', 'comeuppance', 'bide', 'endeavor', 'finalgambit',
  'superfang', 'ruination', 'naturesmadness', 'psywave', 'present', 'magnitude', 'beatup',
  'fling', 'spitup', 'lastrespects', 'ragefist', 'futuresight', 'doomdesire', 'foulplay',
]);

const CHANGES_TYPE = new Set(['protean', 'libero']);

// --- priors ------------------------------------------------------------------------------

const NATURE_BY_ABBR = {};
for (const n of Dex.natures.all()) {
  const abbr = n.name.slice(0, 3);
  if (!(abbr in NATURE_BY_ABBR) || n.name === 'Quiet') NATURE_BY_ABBR[abbr] = n.name;
}

function pairs(field) {
  if (!field) return [];
  return field.split(' ').map(kv => {
    const i = kv.lastIndexOf(':');
    return [kv.slice(0, i), Number(kv.slice(i + 1)) / 1000];
  });
}

/** Parses the compact stats format described at the top of data/stats/*.txt. */
export function parsePriors(text) {
  const out = new Map();
  for (const line of text.split('\n')) {
    if (!line.trim() || line.startsWith('#')) continue;
    const [species, usage, abilities, items, moves, tera, spreads] = line.split('|');
    out.set(species, {
      species,
      usage: Number(usage) / 1e4,
      abilities: pairs(abilities),
      items: pairs(items),
      moves: pairs(moves),
      tera: pairs(tera).map(([t, p]) => [Dex.types.get(t).name, p]),
      spreads: (spreads ? spreads.split(' ') : []).map(s => {
        const [abbr, rest] = s.split(':');
        const [evs, p] = rest.split('=');
        const v = evs.split('/').map(Number);
        return {nature: NATURE_BY_ABBR[abbr], evs: Object.fromEntries(STATS.map((k, i) => [k, v[i]])), p: Number(p) / 1000};
      }),
    });
  }
  return out;
}

let PRIORS = null;

/** The newest gen9ou stats file, or the file named by POKEBOT_PRIORS. */
export function priors() {
  if (!PRIORS) {
    let file = process.env.POKEBOT_PRIORS;
    if (!file) {
      const names = readdirSync(STATS_DIR).filter(f => /^gen9ou-.*\.txt$/.test(f)).sort();
      if (!names.length) throw new Error(`no gen9ou stats in ${STATS_DIR}`);
      file = STATS_DIR + names[names.length - 1];
    }
    PRIORS = parsePriors(readFileSync(file, 'utf8'));
  }
  return PRIORS;
}

/** Stats are keyed by the out-of-battle forme ("Ogerpon-Wellspring", not "...-Tera"). */
export function priorKey(speciesForme) {
  const s = Dex.species.get(speciesForme);
  if (!s.exists) return speciesForme;
  const base = Array.isArray(s.battleOnly) ? s.battleOnly[0] : s.battleOnly;
  return base || s.name;
}

/** For species missing from the stats: one offensive and one defensive guess, no moves. */
function genericPrior(key) {
  const s = Dex.species.get(key);
  const bs = s.exists ? s.baseStats : {hp: 80, atk: 80, def: 80, spa: 80, spd: 80, spe: 80};
  const phys = bs.atk >= bs.spa;
  const fast = bs.spe >= 80;
  const offense = {hp: 4, atk: 0, def: 0, spa: 0, spd: 0, spe: 252, [phys ? 'atk' : 'spa']: 252};
  const abilities = s.exists ? Object.values(s.abilities) : [];
  return {
    species: key,
    usage: 0,
    abilities: abilities.map(a => [Dex.abilities.get(a).id, 1 / abilities.length]),
    items: [],
    moves: [],
    tera: s.exists ? [[s.types[0], 1]] : [],
    spreads: [
      {nature: phys ? (fast ? 'Jolly' : 'Adamant') : (fast ? 'Timid' : 'Modest'), evs: offense, p: 0.5},
      {nature: bs.def >= bs.spd ? 'Impish' : 'Careful', evs: {hp: 252, atk: 0, def: 128, spa: 0, spd: 128, spe: 0}, p: 0.5},
    ],
    generic: true,
  };
}

export function priorFor(speciesForme) {
  const key = priorKey(speciesForme);
  return priors().get(key) || genericPrior(key);
}

// --- particles ---------------------------------------------------------------------------

const NATURES = new Map();
function natureOf(name) {
  let n = NATURES.get(name);
  if (n === undefined) NATURES.set(name, n = Dex.natures.get(name));
  return n;
}

function hashString(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** Small seeded PRNG (mulberry32): the same evidence always yields the same particles. */
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Per prior: move ids with their draw weights, and the totals pick() would sum, computed once
// (the same additions in the same order, so the same numbers) instead of once per particle.
const DRAW_CACHE = new WeakMap();
function drawCache(prior) {
  let c = DRAW_CACHE.get(prior);
  if (c === undefined) {
    const total = (list, weightOf) => {
      let t = 0;
      for (const x of list) t += weightOf(x);
      return t;
    };
    DRAW_CACHE.set(prior, c = {
      moveIds: prior.moves.map(([m]) => m),
      odds: prior.moves.map(([, p]) => Math.min(p, 0.99) / (1 - Math.min(p, 0.99))),
      spreads: total(prior.spreads, x => x.p),
      items: total(prior.items, x => x[1]),
      abilities: total(prior.abilities, x => x[1]),
      tera: total(prior.tera, x => x[1]),
    });
  }
  return c;
}

/** pick() with the list's total weight already known. */
function pickWithTotal(r, list, total, weightOf) {
  if (total <= 0) return null;
  let u = r() * total;
  for (const x of list) {
    u -= weightOf(x);
    if (u <= 0) return x;
  }
  return list[list.length - 1];
}

/** Fills up to four moves. Weights are odds p/(1-p), which keeps each move's inclusion rate
 * close to its usage rate when drawing several without replacement. (Same draws as picking
 * from a pool that drops each chosen move, without building the pools.) */
function drawMoves(r, prior, fixed) {
  const chosen = fixed.slice(0, 4);
  const {moveIds: ids, odds} = drawCache(prior);
  while (chosen.length < 4) {
    let total = 0;
    let left = 0;
    for (let i = 0; i < ids.length; i++) {
      if (chosen.includes(ids[i])) continue;
      total += odds[i];
      left++;
    }
    if (!left) break;
    if (total <= 0) throw new TypeError(`no move to draw for ${prior.species}`);
    let u = r() * total;
    let at = -1;
    for (let i = 0; i < ids.length; i++) {
      if (chosen.includes(ids[i])) continue;
      at = i;
      u -= odds[i];
      if (u <= 0) break;
    }
    chosen.push(ids[at]);
  }
  return chosen;
}

function isAttack(id) {
  return moveInfo(id).category !== 'Status';
}

/** How plausible a combination is, given that usage stats only give each part separately. */
export function coherence(set) {
  let f = 1;
  const status = set.moves.filter(m => !isAttack(m));
  const phys = set.moves.filter(m => moveInfo(m).category === 'Physical' && m !== 'bodypress' && m !== 'foulplay');
  const spec = set.moves.filter(m => moveInfo(m).category === 'Special');
  if (CHOICE.includes(set.item)) f *= 0.05 ** status.filter(m => !CHOICE_OK_STATUS.has(m)).length;
  if (set.item === 'assaultvest') f *= 0.02 ** status.length;
  if (set.item === 'choiceband' && phys.length < spec.length) f *= 0.1;
  if (set.item === 'choicespecs' && spec.length < phys.length) f *= 0.1;
  if (set.item === 'loadeddice' && !set.moves.some(m => Dex.moves.get(m).multihit)) f *= 0.05;
  const nature = Dex.natures.get(set.nature);
  if (nature.minus === 'atk' && phys.length >= 2) f *= 0.2;
  if (nature.minus === 'spa' && spec.length >= 2) f *= 0.2;
  if (set.evs.atk >= 128 && !phys.length && set.moves.length >= 4) f *= 0.3;
  if (set.evs.spa >= 128 && !spec.length && set.moves.length >= 4) f *= 0.3;
  return f;
}

/** N particles for one species, drawn from the prior with the hard evidence fixed. */
export function drawParticles(speciesForme, hard, n = N_PARTICLES) {
  const prior = priorFor(speciesForme);
  const r = rng(hashString(prior.species + JSON.stringify(hard)));
  const out = [];
  const tot = drawCache(prior);
  const second = x => x[1];
  for (let i = 0; i < n; i++) {
    const spread = pickWithTotal(r, prior.spreads, tot.spreads, s => s.p) || prior.spreads[0] || {nature: 'Serious', evs: {hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84}};
    const set = {
      moves: drawMoves(r, prior, hard.moves),
      item: hard.item || (pickWithTotal(r, prior.items, tot.items, second) || [''])[0],
      ability: hard.ability || (pickWithTotal(r, prior.abilities, tot.abilities, second) || [''])[0],
      tera: hard.tera || (pickWithTotal(r, prior.tera, tot.tera, second) || [''])[0],
      nature: spread.nature,
      evs: spread.evs,
    };
    // Usage stats don't record IVs; special and defensive sets with a -Atk nature and no Atk
    // EVs nearly always run 0 Atk IVs (less Foul Play and confusion damage).
    if (natureOf(set.nature).minus === 'atk' && !set.evs.atk) set.ivs = {atk: 0};
    out.push(set);
  }
  return out;
}

// --- snapshots of battle state, for scoring observations later ---------------------------

/** Stable key for a Pokemon: side plus base species (Species Clause makes it unique). Unlike
 * the client's ident, it is the same at team preview and once the Pokemon is on the field. */
export function monKey(p) {
  const s = Dex.species.get(p.speciesForme);
  return 'p' + (p.side.n + 1) + ':' + (s.exists ? s.baseSpecies : p.speciesForme);
}

function snapMon(p) {
  return {
    ident: monKey(p),
    species: p.speciesForme,
    level: p.level,
    boosts: {...p.boosts},
    status: p.status || '',
    hp: p.hp,
    maxhp: p.maxhp,
    tera: teraOf(p) || '',
    item: p.item || '',
    itemGone: !p.item && !!p.lastItem,
    ability: p.ability || '',
    volatiles: Object.keys(p.volatiles || {}),
    // Booster Energy / sun / terrain boost: which stat (the client records it on the volatile).
    boostedStat: (p.volatiles?.protosynthesis || p.volatiles?.quarkdrive)?.stat || undefined,
    // Supreme Overlord counts fainted allies; the client shows it as a "fallenN" volatile.
    alliesFainted: Number(Object.keys(p.volatiles || {}).find(v => /^fallen\d$/.test(v))?.slice(6)) || undefined,
    // Item unchanged since the start (not tricked, knocked off, eaten, ...).
    itemOriginal: !p.lastItem && ['', 'found', 'frisked'].includes(p.itemEffect || ''),
  };
}

function snapField(view, me, foe) {
  return {
    weather: view.field.weather,
    terrain: view.field.terrain,
    trickRoom: !!view.field.pseudoWeather.trickroom,
    // Every hit the belief explains lands on a Pokemon already on the field.
    me: sideState(me.sideConditions, {onField: true}),
    foe: sideState(foe.sideConditions, {onField: true}),
    meTailwind: !!me.sideConditions.tailwind,
    foeTailwind: !!foe.sideConditions.tailwind,
  };
}

function ownSet(sets, speciesForme) {
  const base = Dex.species.get(speciesForme).baseSpecies;
  return sets.find(s => Dex.species.get(s.species).baseSpecies === base);
}

/** A calc description of our own Pokemon: everything is known. */
function ownCalcSpec(snap, set) {
  return {
    species: snap.species,
    opts: {
      level: snap.level,
      item: nameOf('items', snap.item),
      ability: nameOf('abilities', snap.ability) || set.ability,
      nature: set.nature || 'Serious',
      evs: set.evs,
      ivs: set.ivs,
      boosts: snap.boosts,
      status: snap.status,
      teraType: snap.tera || undefined,
      boostedStat: snap.boostedStat,
      alliesFainted: snap.alliesFainted,
    },
    hpFrac: snap.maxhp ? snap.hp / snap.maxhp : 1,
  };
}

/** A calc description of their Pokemon at the snapshot, if it holds `set`. */
export function foeCalcSpec(snap, set) {
  const item = snap.itemGone ? undefined : (snap.item || set.item);
  return {
    species: snap.species,
    opts: {
      level: snap.level,
      item: nameOf('items', item),
      ability: nameOf('abilities', set.ability),
      nature: set.nature,
      evs: set.evs,
      ivs: set.ivs,
      boosts: snap.boosts,
      status: snap.status,
      teraType: snap.tera || undefined,
      boostedStat: snap.boostedStat,
      alliesFainted: snap.alliesFainted,
    },
    hpFrac: snap.maxhp ? snap.hp / snap.maxhp : 1,
  };
}

function rolls(attacker, defender, moveId, field) {
  const key = 'r|' + moveId + '|' + keyOf(attacker) + keyOf(defender) + keyOf(field);
  return remember(key, () => {
    const {damage: d, maxHP} = calcDamage(attacker, defender, moveInfo(moveId).name, field);
    if (typeof d === 'number') return {rolls: [d], maxHP};
    if (Array.isArray(d[0])) return null; // multi-hit: per-hit rolls, not worth modelling
    return {rolls: d, maxHP};
  });
}

const BOOST_MULT = b => (b >= 0 ? (2 + b) / 2 : 2 / (2 - b));

// @pkmn/client names weather and terrain like this ('Rain', 'Electric'), not by Showdown id.
const RAIN = ['Rain', 'Heavy Rain'];
const SUN = ['Sun', 'Harsh Sunshine'];

/** Speed as the turn order sees it, from the raw stat and the battle state. */
export function effectiveSpeed(stat, mon, item, ability, field, tailwind) {
  let s = Math.floor(stat * BOOST_MULT(mon.boosts.spe || 0));
  // Utility Umbrella hides sun and rain from its holder (Pokemon.effectiveWeather).
  const w = item === 'utilityumbrella' && (RAIN.includes(field.weather) || SUN.includes(field.weather)) ? '' : field.weather;
  if (item === 'choicescarf') s = Math.floor(s * 1.5);
  if (item === 'ironball' || item === 'machobrace') s = Math.floor(s / 2);
  if ((ability === 'swiftswim' && RAIN.includes(w)) || (ability === 'chlorophyll' && SUN.includes(w)) ||
      (ability === 'sandrush' && w === 'Sand') || (ability === 'slushrush' && (w === 'Snow' || w === 'Hail')) ||
      (ability === 'surgesurfer' && field.terrain === 'Electric') ||
      (ability === 'unburden' && mon.volatiles.includes('itemremoved'))) s *= 2; // the client's name for it
  if (mon.boostedStat === 'spe') s = Math.floor(s * 1.5);
  // Quick Feet: x1.5 with any status, and paralysis doesn't halve.
  if (mon.status && ability === 'quickfeet') s = Math.floor(s * 1.5);
  else if (mon.status === 'par') s = Math.floor(s / 2);
  if (tailwind) s *= 2;
  return s;
}

export function priorityOf(moveId, mon, ability, field) {
  const m = Dex.moves.get(moveId);
  let p = m.priority;
  if (ability === 'prankster' && m.category === 'Status') p += 1;
  if (ability === 'galewings' && m.type === 'Flying' && mon.hp === mon.maxhp) p += 1;
  if (ability === 'triage' && m.flags.heal) p += 3;
  if (moveId === 'grassyglide' && field.terrain === 'Grassy') p += 1;
  return p;
}

function rawSpeed(snap, set) {
  // keyOf(set.evs): particles share their spread's EV object, so this is usually one lookup.
  const key = 'spe|' + snap.species + '|' + snap.level + '|' + set.nature + '|' + keyOf(set.evs);
  return remember(key, () => makeMon({species: snap.species, opts: {level: snap.level, nature: set.nature, evs: set.evs}, hpFrac: 1}).stats.spe);
}

// --- likelihood of one observation under one candidate set -------------------------------

export function likelihood(obs, set) {
  // Damage and Speed depend only on part of the set, and many particles share it.
  if (obs.kind === 'not_item') return likelihood1(obs, set);
  const k = relevantKey(obs, set);
  obs.cache ||= new Map();
  let v = obs.cache.get(k);
  if (v === undefined) obs.cache.set(k, v = likelihood1(obs, set));
  return v;
}

function likelihood1(obs, set) {
  switch (obs.kind) {
    case 'hit_by': { // they hit us; our HP loss is exact
      if (CHANGES_TYPE.has(set.ability)) return 1; // the calc doesn't model Protean/Libero
      const r = rolls(foeCalcSpec(obs.foe, set), obs.own, obs.move, obs.field);
      if (!r) return 1;
      const n = obs.ko ? r.rolls.filter(d => d >= obs.lost).length : r.rolls.filter(d => Math.abs(d - obs.lost) <= 1).length;
      return EPS_DAMAGE + (1 - EPS_DAMAGE) * n / r.rolls.length;
    }
    case 'hit': { // we hit them; their HP loss is in whole percent
      const r = rolls(obs.own, foeCalcSpec(obs.foe, set), obs.move, obs.field);
      if (!r) return 1;
      const pct = r.rolls.map(d => 100 * d / r.maxHP);
      const n = obs.ko ? pct.filter(x => x >= obs.lost - 1).length : pct.filter(x => Math.abs(x - obs.lost) <= 1).length;
      return EPS_DAMAGE + (1 - EPS_DAMAGE) * n / pct.length;
    }
    case 'order': { // both used a move this turn; did they go first?
      const ability = set.ability;
      const item = obs.foe.itemGone ? '' : (obs.foe.item || set.item);
      const foePri = priorityOf(obs.foeMove, obs.foe, ability, obs.field);
      let pFirst;
      if (foePri !== obs.ownPri) pFirst = foePri > obs.ownPri ? 1 : 0;
      else if (item === 'laggingtail') pFirst = 0;
      else {
        const foeSpe = effectiveSpeed(rawSpeed(obs.foe, set), obs.foe, item, ability, obs.field, obs.field.foeTailwind);
        pFirst = foeSpe === obs.ownSpe ? 0.5 : (foeSpe > obs.ownSpe) !== obs.field.trickRoom ? 1 : 0;
      }
      const p = obs.foeFirst ? pFirst : 1 - pFirst;
      return EPS_SPEED + (1 - 2 * EPS_SPEED) * p;
    }
    case 'not_item':
      return obs.items.includes(set.item) && !(obs.unlessAbility || []).includes(set.ability) ? EPS_NOT_ITEM : 1;
    default:
      return 1;
  }
}

// --- per-Pokemon belief ------------------------------------------------------------------

class MonBelief {
  constructor(ident) {
    this.ident = ident;
    this.obs = [];
    this.origItem = '';
    this.itemTainted = false; // item changed hands: what we see now may not be the original
    this.hardKey = null;
    this.particles = [];
    this.logw = [];
    this.scored = 0; // observations already folded into logw
  }

  noteItem(p) {
    if (['tricked', 'stolen', 'bestowed', 'shared', 'harvested'].includes(p.itemEffect)) this.itemTainted = true;
    if (this.origItem || this.itemTainted) return;
    if (p.item && ['', 'found', 'frisked'].includes(p.itemEffect)) this.origItem = p.item;
    else if (p.lastItem && p.lastItemEffect !== 'given away') this.origItem = p.lastItem;
  }

  hard(p) {
    return {
      moves: p.moveSlots.filter(m => !m.virtual && m.id !== 'struggle').map(m => m.id),
      item: this.origItem,
      ability: p.baseAbility || '',
      tera: teraOf(p) || '',
    };
  }

  /** Brings particles and weights up to date with everything observed so far. Returns
   * whether anything changed. */
  update(p, n) {
    const hard = this.hard(p);
    const key = p.speciesForme + JSON.stringify(hard);
    let changed = false;
    if (key !== this.hardKey) {
      this.hardKey = key;
      // Identical draws are merged into one particle that carries their count.
      const by = new Map();
      for (const s of drawParticles(p.speciesForme, hard, n)) {
        const k = setKey(s);
        const e = by.get(k);
        if (e) e.count++;
        else by.set(k, {set: s, count: 1});
      }
      this.particles = [...by.values()].map(e => e.set);
      this.logw = [...by.values()].map(e => Math.log(e.count * coherence(e.set)));
      this.scored = 0;
      changed = true;
    }
    for (; SOFT && this.scored < this.obs.length; this.scored++) {
      const o = this.obs[this.scored];
      for (let i = 0; i < this.particles.length; i++) this.logw[i] += Math.log(likelihood(o, this.particles[i]));
      changed = true;
    }
    if (changed) this.cachedSets = null;
    return changed;
  }

  weights() {
    const m = Math.max(...this.logw);
    const w = this.logw.map(l => Math.exp(l - m));
    const z = w.reduce((a, b) => a + b, 0);
    return w.map(x => x / z);
  }

  /** Distinct sets with their probability, most likely first. */
  sets() {
    if (!this.cachedSets) {
      const w = this.weights();
      this.cachedSets = this.particles.map((s, i) => ({...s, p: w[i]})).sort((a, b) => b.p - a.p);
    }
    return this.cachedSets;
  }
}

function setKey(s) {
  return [...s.moves].sort().join(',') + '|' + s.item + '|' + s.ability + '|' + s.tera + '|' + s.nature + '|' +
    STATS.map(k => s.evs[k] || 0).join('/') + '|' + (s.ivs ? s.ivs.atk : '');
}

function natureMult(nature, stat) {
  const n = natureOf(nature);
  return n.plus === stat ? 'p' : n.minus === stat ? 'm' : 'n';
}

// Per particle (sets are kept until the next redraw and scored against every observation):
// the key's head and each stat's part, built once.
const KEY_PARTS = new WeakMap();
function keyParts(s) {
  let k = KEY_PARTS.get(s);
  if (k === undefined) {
    k = {head: s.item + '|' + s.ability + '|'};
    for (const st of STATS) k[st] = (s.evs[st] || 0) + natureMult(s.nature, st) + (s.ivs?.[st] ?? 31);
    KEY_PARTS.set(s, k);
  }
  return k;
}

/** The only parts of a set an observation depends on: the item, the ability, and the one or
 * two stats involved. Sets that agree on these have the same likelihood, so it is computed
 * once per distinct key instead of once per particle. */
function relevantKey(obs, s) {
  const stat = k => (s.evs[k] || 0) + natureMult(s.nature, k) + (s.ivs?.[k] ?? 31);
  const p = keyParts(s);
  switch (obs.kind) {
    case 'hit_by': return p.head + (p[obs.attackStat] ?? stat(obs.attackStat));
    case 'hit': return p.head + p.hp + '|' + (p[obs.defenseStat] ?? stat(obs.defenseStat));
    case 'order': return p.head + p.spe;
    default: return p.head;
  }
}

const r4 = x => Math.round(x * 1e4) / 1e4;

/** {value: probability}, most likely first (ties in first-seen order). A Map keeps the same
 * insertion order a plain object would for these keys (ids and type names, never integers). */
function marginal(sets, get) {
  const out = new Map();
  const add = (v, p) => {
    if (v) out.set(v, (out.get(v) || 0) + p);
  };
  for (const s of sets) {
    const v = get(s);
    if (Array.isArray(v)) for (const x of v) add(x, s.p);
    else add(v, s.p);
  }
  const res = {};
  for (const [k, v] of [...out].sort((a, b) => b[1] - a[1])) res[k] = r4(v);
  return res;
}

function quantile(pairs, q) { // pairs sorted by value: [value, prob]
  let acc = 0;
  for (const [v, p] of pairs) {
    acc += p;
    if (acc >= q - 1e-9) return v;
  }
  return pairs.length ? pairs[pairs.length - 1][0] : 0;
}

// --- the tracker: one per player, fed that player's protocol lines -----------------------

export class BeliefTracker {
  constructor(sideId, ownSets, {particles = N_PARTICLES} = {}) {
    this.sideId = sideId;
    this.ownSets = ownSets;
    this.n = particles;
    this.foeSide = sideId === 'p1' ? 'p2' : 'p1';
    this.mons = new Map(); // monKey -> MonBelief
    this.turn = this.newTurn();
    this.pending = null; // the move whose damage we're waiting to see
    this.stint = null; // {ident, lastMove}: the opposing active since it came in
  }

  newTurn() {
    return {switched: new Set(), first: null, quick: false, healed: false};
  }

  mon(p) {
    const key = monKey(p);
    let b = this.mons.get(key);
    if (!b) this.mons.set(key, b = new MonBelief(key));
    return b;
  }

  /** Call with each protocol line BEFORE the view applies it, so the view shows the state
   * the line starts from. */
  add(line, view) {
    if (!line.startsWith('|')) return;
    const parts = line.split('|');
    const cmd = parts[1];
    const me = view[this.sideId];
    if (!me || !me.foe) return;
    const foe = me.foe;
    const kw = parts.slice(2).filter(x => x.startsWith('['));
    const sideOf = ident => (ident || '').slice(0, 2);
    const isFoe = ident => sideOf(ident) === this.foeSide;

    switch (cmd) {
      case 'turn':
        this.closePending(view);
        this.turn = this.newTurn();
        return;
      case 'upkeep':
        this.closePending(view);
        this.checkLeftovers(foe);
        return;
      case 'switch': case 'drag': case 'replace':
        this.closePending(view);
        this.turn.switched.add(sideOf(parts[2]));
        if (isFoe(parts[2])) this.stint = null;
        return;
      case 'cant': case 'faint': case 'win': case 'tie':
        this.closePending(view);
        return;
      case 'move':
        this.closePending(view);
        this.onMove(parts, kw, view, me, foe);
        return;
      case '-crit':
        if (this.pending) this.pending.crit = true;
        return;
      case '-activate': case '-enditem': case '-item': case '-block': case '-immune': case '-fail':
      case '-miss': case '-endability': case '-ability': case '-singleturn':
        if (/Quick Claw|Custap Berry|Quick Draw/.test(line)) this.turn.quick = true;
        if (this.pending && !this.pending.seen) this.pending.taint = true;
        return;
      case '-damage':
        this.onDamage(parts, kw, view, me, foe);
        return;
      case '-heal':
        if (isFoe(parts[2]) && /item: (Leftovers|Black Sludge)/.test(line)) this.turn.healed = true;
        return;
      default:
    }
  }

  onMove(parts, kw, view, me, foe) {
    const ident = parts[2];
    const side = ident.slice(0, 2);
    const moveId = Dex.moves.get(parts[3]).id;
    const direct = !kw.some(k => k.startsWith('[from]'));
    const mover = side === this.foeSide ? foe.active[0] : me.active[0];
    if (!mover || !direct) return;
    const target = side === this.foeSide ? me.active[0] : foe.active[0];

    if (side === this.foeSide) {
      const b = this.mon(mover);
      const snap = snapMon(mover);
      // Two different moves in one stint: not locked by a Choice item.
      if (this.stint && this.stint.ident === monKey(mover) && this.stint.lastMove &&
          this.stint.lastMove !== moveId && snap.itemOriginal && moveId !== 'struggle') {
        b.obs.push({kind: 'not_item', items: CHOICE});
      }
      this.stint = {ident: monKey(mover), lastMove: moveId};
      if (!isAttack(moveId) && moveId !== 'mefirst' && snap.itemOriginal) b.obs.push({kind: 'not_item', items: ['assaultvest']});
    }

    // Turn order: the first move each side makes this turn, if neither side switched first.
    const t = this.turn;
    if (!t.first) {
      if (!t.switched.size && me.active[0] && foe.active[0]) {
        t.first = {side, moveId, field: snapField(view, me, foe), mine: snapMon(me.active[0]), theirs: snapMon(foe.active[0])};
      } else {
        t.first = {side: null};
      }
    } else if (t.first.side && t.first.side !== side && !t.quick && !t.done) {
      t.done = true;
      const f = t.first;
      if (monKey(mover) === (side === this.foeSide ? f.theirs.ident : f.mine.ident)) {
        const ownMove = side === this.foeSide ? f.moveId : moveId;
        const foeMove = side === this.foeSide ? moveId : f.moveId;
        this.addOrder(f, ownMove, foeMove, f.side === this.foeSide);
      }
    }

    // Damage: remember what was used so the next -damage line can be scored.
    const moverAbility = side === this.foeSide ? '' : (mover.ability || '');
    if (target && isAttack(moveId) && !UNMODELLED.has(moveId) && !CHANGES_TYPE.has(moverAbility) && !Dex.moves.get(moveId).damage &&
        !Dex.moves.get(moveId).multihit && !Dex.moves.get(moveId).ohko &&
        !kw.some(k => ['[miss]', '[still]', '[notarget]'].includes(k))) {
      this.pending = {
        bySide: side, move: moveId, foeIsAttacker: side === this.foeSide,
        attacker: snapMon(mover), defender: snapMon(target), field: snapField(view, me, foe),
        crit: false, taint: false, seen: false, recoil: false,
      };
    }
  }

  addOrder(first, ownMove, foeMove, foeFirst) {
    const set = ownSet(this.ownSets, first.mine.species);
    if (!set) return;
    const own = makeMon(ownCalcSpec(first.mine, set));
    const ownAbility = Dex.abilities.get(first.mine.ability || set.ability).id;
    const ownItem = first.mine.item;
    if (ownItem === 'quickclaw' || ownItem === 'laggingtail' || ownItem === 'custapberry') return;
    if (['stall', 'myceliummight', 'quickdraw'].includes(ownAbility)) return;
    const ownSpe = effectiveSpeed(own.stats.spe, first.mine, ownItem, ownAbility, first.field, first.field.meTailwind);
    const ownPri = priorityOf(ownMove, first.mine, ownAbility, first.field);
    this.mons.get(first.theirs.ident)?.obs.push({
      kind: 'order', foe: first.theirs, foeMove, ownSpe, ownPri, field: first.field, foeFirst,
    });
  }

  onDamage(parts, kw, view, me, foe) {
    const ident = parts[2];
    const target = ident.slice(0, 2) === this.foeSide ? foe.active[0] : me.active[0];
    if (!target) return;
    const from = kw.find(k => k.startsWith('[from]')) || '';
    const isFoe = ident.slice(0, 2) === this.foeSide;
    if (isFoe && /Stealth Rock|Spikes/.test(from)) {
      // Only says something about the item it started with (not after Knock Off, Trick...).
      if (snapMon(target).itemOriginal) this.mon(target).obs.push({kind: 'not_item', items: ['heavydutyboots']});
      return;
    }
    const pd = this.pending;
    if (!pd) return;
    if (isFoe && pd.foeIsAttacker && /item: Life Orb/.test(from)) {
      pd.recoil = true;
      return;
    }
    if (from || pd.seen) return;
    if (monKey(target) !== pd.defender.ident) return;
    pd.seen = true;
    if (pd.crit || pd.taint) return;
    const after = parseHp(parts[3]);
    if (after === null) return;
    const set = ownSet(this.ownSets, (pd.foeIsAttacker ? pd.defender : pd.attacker).species);
    if (!set) return;
    if (pd.foeIsAttacker) {
      const lost = pd.defender.hp - after;
      if (lost <= 0) return;
      this.mon(foe.active[0]).obs.push({
        kind: 'hit_by', move: pd.move, attackStat: attackStat(pd.move), foe: pd.attacker, own: ownCalcSpec(pd.defender, set),
        field: calcField(pd.field, false), lost: after === 0 ? pd.defender.hp : lost, ko: after === 0,
      });
      pd.hitUs = true;
    } else {
      // Their HP is shown out of 100 (maxhp 100), so these are whole percents.
      const before = 100 * pd.defender.hp / (pd.defender.maxhp || 100);
      const afterPct = 100 * after / (pd.defender.maxhp || 100);
      const lost = before - afterPct;
      if (lost <= 0) return;
      this.mon(target).obs.push({
        kind: 'hit', move: pd.move, defenseStat: defenseStat(pd.move), foe: pd.defender, own: ownCalcSpec(pd.attacker, set),
        field: calcField(pd.field, true), lost: after === 0 ? before : lost, ko: after === 0,
      });
    }
  }

  closePending(view) {
    const pd = this.pending;
    this.pending = null;
    // They hit us and took no Life Orb recoil: no Life Orb (unless recoil is blocked).
    if (pd && pd.hitUs && !pd.recoil && !pd.attacker.itemGone && !pd.attacker.item) {
      this.mons.get(pd.attacker.ident)?.obs.push({kind: 'not_item', items: ['lifeorb'], unlessAbility: ['magicguard', 'sheerforce']});
    }
  }

  /** End of turn, damaged, no Leftovers heal: no Leftovers (or Black Sludge). */
  checkLeftovers(foe) {
    const p = foe.active[0];
    if (!p || p.fainted || p.hp >= p.maxhp || this.turn.healed || p.item || (!p.item && p.lastItem)) return;
    if (['psn', 'tox', 'brn'].includes(p.status) || p.volatiles?.healblock) return;
    this.mon(p).obs.push({kind: 'not_item', items: ['leftovers', 'blacksludge']});
  }

  /** The belief over every opposing Pokemon seen so far, in the order of view[foe].team. */
  summary(view, {topSets = 8} = {}) {
    const foe = view[this.sideId].foe;
    return foe.team.map(p => {
      const b = this.mon(p);
      b.noteItem(p);
      const changed = b.update(p, this.n);
      const snap = snapMon(p);
      const key = p.speciesForme + '|' + snap.itemGone + '|' + topSets;
      if (!changed && b.summaryKey === key) return b.cachedSummary;
      b.summaryKey = key;
      return b.cachedSummary = this.summarise(b, p, snap, topSets);
    });
  }

  /** The wire form of one MonBelief (see src/pokebot/belief.py for the fields). */
  summarise(b, p, snap, topSets) {
    const sets = b.sets();
    const w = b.weights();
    const ess = 1 / w.reduce((a, x) => a + x * x, 0);
    const speeds = sets.map(s => [rawSpeed(snap, s), s.p]).sort((a, c) => a[0] - c[0]);
    const hard = b.hard(p);
    return {
      ident: monKey(p),
      species: p.speciesForme,
      known_stats: !priorFor(p.speciesForme).generic,
      revealed: hard,
      moves: marginal(sets, s => s.moves),
      items: marginal(sets, s => s.item),
      abilities: marginal(sets, s => s.ability),
      tera_types: marginal(sets, s => s.tera),
      speed: {
        min: speeds[0]?.[0] ?? 0,
        p10: quantile(speeds, 0.1), p50: quantile(speeds, 0.5), p90: quantile(speeds, 0.9),
        max: speeds[speeds.length - 1]?.[0] ?? 0,
        p_scarf: r4(sets.filter(s => s.item === 'choicescarf' && !snap.itemGone).reduce((a, s) => a + s.p, 0)),
      },
      sets: sets.slice(0, topSets).map(s => ({
        moves: s.moves, item: s.item, ability: s.ability, tera: s.tera, nature: s.nature, evs: s.evs, p: r4(s.p),
      })),
      ess: r4(ess),
      observations: b.obs.length,
    };
  }

  /** K sets standing in for the whole belief about one opposing Pokemon, as calc specs in its
   * current state, with weights summing to 1: what damage features average over. Picked by
   * systematic resampling (K evenly spaced points on the cumulative probability), so a set
   * holding 40% of the belief gets about 40% of the weight, and a flat belief stays flat. */
  mixture(p, k = MIXTURE_K) {
    const b = this.mon(p);
    b.noteItem(p);
    if (b.update(p, this.n)) b.cachedSummary = null, b.summaryKey = null;
    const snap = snapMon(p);
    const sets = b.sets();
    const picked = new Map();
    let acc = 0;
    let j = 0;
    for (let i = 0; i < k; i++) {
      const u = (i + 0.5) / k;
      while (j < sets.length - 1 && acc + sets[j].p < u) acc += sets[j++].p;
      picked.set(sets[j], (picked.get(sets[j]) || 0) + 1 / k);
    }
    const hpFrac = hpBucket(snap.maxhp ? snap.hp / snap.maxhp : 1);
    return [...picked].map(([s, w]) => ({spec: {...foeCalcSpec(snap, s), hpFrac}, set: s, w}));
  }

  /** Probability that our Pokemon `rp` (request entry; `active` its view if on the field)
   * moves before their active at equal priority, over the sets in `mix`. */
  outspeedProb(view, rp, active, ourStat, mix) {
    const me = view[this.sideId];
    const foe = me.foe;
    const field = snapField(view, me, foe);
    const status = rp.condition.split(' ')[1] || '';
    const ours = active ? snapMon(active) : {boosts: {}, volatiles: []};
    ours.status = status;
    const ourSpe = effectiveSpeed(ourStat, ours, rp.item, rp.ability, field, field.meTailwind);
    const snap = snapMon(foe.active[0]);
    let p = 0;
    for (const m of mix) {
      const item = snap.itemGone ? '' : (snap.item || m.set.item);
      const theirs = effectiveSpeed(rawSpeed(snap, m.set), snap, item, m.set.ability, field, field.foeTailwind);
      const faster = ourSpe === theirs ? 0.5 : (ourSpe > theirs) !== field.trickRoom ? 1 : 0;
      p += m.w * faster;
    }
    return r4(p);
  }
}

/** The attacker's stat a move scales with (Foul Play, which uses the target's, is excluded). */
function attackStat(moveId) {
  const m = Dex.moves.get(moveId);
  if (m.overrideOffensiveStat) return m.overrideOffensiveStat;
  return m.category === 'Physical' ? 'atk' : 'spa';
}

/** The defender's stat a move hits (Psyshock and friends are special but hit Defense). */
function defenseStat(moveId) {
  const m = Dex.moves.get(moveId);
  if (m.overrideDefensiveStat) return m.overrideDefensiveStat;
  return m.category === 'Physical' ? 'def' : 'spd';
}

function parseHp(cond) {
  if (!cond) return null;
  const [hp] = cond.split(' ');
  if (hp === '0') return 0;
  const n = Number(hp.split('/')[0]);
  return Number.isFinite(n) ? n : null;
}

/** Field for @smogon/calc from a snapshot; `weAttack` picks which side is the attacker. */
function calcField(f, weAttack) {
  return {
    weather: f.weather,
    terrain: f.terrain,
    attackerSide: weAttack ? f.me : f.foe,
    defenderSide: weAttack ? f.foe : f.me,
  };
}
