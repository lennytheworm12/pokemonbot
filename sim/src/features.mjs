// Damage estimates from @smogon/calc, for heuristic agents and as model input features.
//
// The opponent's spread and unrevealed item/ability are unknown, so their side is modelled
// with 84 EVs in every stat, a neutral nature, and only what has been revealed. A belief
// model over opponent sets should replace this guess later.
//
// All damage numbers are fractions of the target's max HP.
import {calculate, Pokemon, Move, Field, Generations} from '@smogon/calc';
import {Dex} from '@pkmn/dex';

export const GEN = Generations.get(9);
const UNKNOWN_EVS = {hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84};

// Most calcs repeat turn to turn (same matchup, same field), and the calc is the main cost of
// a decision, so results are memoised on the full description of their inputs.
const MEMO_MAX = 200_000;
const memo = new Map();

export function remember(key, compute) {
  let v = memo.get(key);
  if (v === undefined) {
    if (memo.size >= MEMO_MAX) memo.clear();
    v = compute();
    memo.set(key, v);
  }
  return v;
}

export function nameOf(kind, id) {
  if (!id) return undefined;
  const e = Dex[kind].get(id);
  return e.exists ? e.name : undefined;
}

export function moveInfo(id) {
  return remember('m|' + id, () => {
    const m = Dex.moves.get(id);
    return {
      name: m.exists ? m.name : id,
      category: m.category,
      priority: m.priority,
      accuracy: m.accuracy === true ? 1 : m.accuracy / 100,
    };
  });
}

export function sideState(conditions) {
  return {
    isReflect: !!conditions.reflect,
    isLightScreen: !!conditions.lightscreen,
    isAuroraVeil: !!conditions.auroraveil,
    isSR: !!conditions.stealthrock,
    spikes: conditions.spikes ? conditions.spikes.level : 0,
  };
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

function ownSpec(reqMon, set, {tera = false, boosts = {}} = {}) {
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
    },
    hpFrac: hpBucket(maxhp ? hp / maxhp : 0),
  };
}

export function makeMon(spec) {
  // The client can report boosts past +-6 (e.g. a boost line it applies twice); the calc
  // indexes a table with them and crashes, so clamp.
  const boosts = spec.opts.boosts;
  let opts = spec.opts;
  if (boosts && Object.values(boosts).some(b => !(b >= -6 && b <= 6))) {
    opts = {...opts, boosts: Object.fromEntries(Object.entries(boosts).map(([k, b]) => [k, Math.max(-6, Math.min(6, b || 0))]))};
  }
  const mon = new Pokemon(GEN, spec.species, opts);
  mon.originalCurHP = Math.max(1, Math.round(mon.maxHP() * spec.hpFrac));
  return mon;
}

// A spec is used for many calcs in one decision; serialise it once.
const KEYS = new WeakMap();
export function keyOf(obj) {
  let k = KEYS.get(obj);
  if (k === undefined) KEYS.set(obj, k = JSON.stringify(obj));
  return k;
}

export function percent(attacker, defender, moveId, field) {
  const info = moveInfo(moveId);
  if (info.category === 'Status') return [0, 0];
  const key = 'd|' + moveId + '|' + keyOf(attacker) + keyOf(defender) + keyOf(field);
  return remember(key, () => {
    const def = makeMon(defender);
    const r = calculate(GEN, makeMon(attacker), def, new Move(GEN, info.name), new Field(field));
    const [lo, hi] = r.range();
    const max = def.maxHP();
    return [lo / max, hi / max];
  });
}

export function speedOf(spec) {
  return remember('s|' + keyOf(spec), () => makeMon(spec).stats.spe);
}

function typesOf(spec) {
  return remember('t|' + keyOf(spec), () => makeMon(spec).types);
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
export function buildFeatures(view, sideId, request, ownSets, tracker = null) {
  const me = view[sideId];
  const foe = me.foe;
  const oppView = foe.active[0];
  const myView = me.active[0];
  if (!request.side || !oppView || oppView.fainted || request.teamPreview) return null;
  const weather = view.field.weather;
  const terrain = view.field.terrain;
  const ourField = {weather, terrain, attackerSide: sideState(me.sideConditions), defenderSide: sideState(foe.sideConditions)};
  const theirField = {weather, terrain, attackerSide: sideState(foe.sideConditions), defenderSide: sideState(me.sideConditions)};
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
    const base = ownSpec(activeReq, set, {boosts: activeBoosts});
    const tera = active.canTerastallize ? ownSpec(activeReq, set, {tera: true, boosts: activeBoosts}) : null;
    const range = (att, id) => [avg(m => percent(att, m.spec, id, ourField)[0]), avg(m => percent(att, m.spec, id, ourField)[1])];
    moves = active.moves.map(m => {
      const info = moveInfo(m.id);
      return {
        id: m.id,
        category: info.category,
        priority: info.priority,
        accuracy: info.accuracy,
        dmg: range(base, m.id),
        tera_dmg: tera ? range(tera, m.id) : null,
      };
    });
  }

  // Every party member (request order): our best hit on their active, their best revealed
  // hit on us, how well their types hit us, and speed. null for fainted members.
  const oppMoves = oppView.moveSlots.map(m => m.id).filter(id => moveInfo(id).category !== 'Status');
  const oppTypes = oppView.types.filter(t => Dex.types.get(t).exists);
  const maxOf = xs => (xs.length ? Math.max(...xs) : 0);
  const party = reqTeam.map(rp => {
    if (rp.condition.endsWith(' fnt') || rp.condition.startsWith('0')) return null;
    const mon = ownSpec(rp, setFor(ownSets, rp), {boosts: rp.active ? activeBoosts : {}});
    const myTypes = typesOf(mon);
    const out = {
      best_dmg: avg(m => maxOf(rp.moves.map(id => percent(mon, m.spec, id, ourField)[1]))),
      opp_best_known_dmg: oppMoves.length ? avg(m => maxOf(oppMoves.map(id => percent(m.spec, mon, id, theirField)[1]))) : null,
      opp_stab_eff: oppTypes.length ? Math.max(...oppTypes.map(t => typeEff(t, myTypes))) : 1,
      speed: speedOf(mon),
    };
    if (tracker) {
      const known = mix.some(m => m.set.moves.some(id => moveInfo(id).category !== 'Status'));
      out.opp_best_dmg_exp = known
        ? avg(m => maxOf(m.set.moves.filter(id => moveInfo(id).category !== 'Status').map(id => percent(m.spec, mon, id, theirField)[1])))
        : null;
      out.p_outspeed = tracker.outspeedProb(view, rp, rp.active ? myView : null, out.speed, mix);
    }
    return out;
  });
  return {moves, party, opp_speed_est: avg(m => speedOf(m.spec))};
}
