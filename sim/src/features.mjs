// Damage estimates from @smogon/calc, for heuristic agents and as model input features.
//
// The opponent's spread and unrevealed item/ability are unknown, so their side is modelled
// with 84 EVs in every stat, a neutral nature, and only what has been revealed. A belief
// model over opponent sets should replace this guess later.
//
// All damage numbers are fractions of the target's max HP.
import {calculate, Pokemon, Move, Field, Generations} from '@smogon/calc';
import {Dex} from '@pkmn/dex';

const GEN = Generations.get(9);
const UNKNOWN_EVS = {hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84};

// Most calcs repeat turn to turn (same matchup, same field), and the calc is the main cost of
// a decision, so results are memoised on the full description of their inputs.
const MEMO_MAX = 200_000;
const memo = new Map();

function remember(key, compute) {
  let v = memo.get(key);
  if (v === undefined) {
    if (memo.size >= MEMO_MAX) memo.clear();
    v = compute();
    memo.set(key, v);
  }
  return v;
}

function nameOf(kind, id) {
  if (!id) return undefined;
  const e = Dex[kind].get(id);
  return e.exists ? e.name : undefined;
}

function moveInfo(id) {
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

function sideState(conditions) {
  return {
    isReflect: !!conditions.reflect,
    isLightScreen: !!conditions.lightscreen,
    isAuroraVeil: !!conditions.auroraveil,
    isSR: !!conditions.stealthrock,
    spikes: conditions.spikes ? conditions.spikes.level : 0,
  };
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
    hpFrac: p.maxhp ? p.hp / p.maxhp : 1,
  };
}

/** Species and level as the request states them ("Slowking-Galar, L100, M"). */
function details(reqMon) {
  const parts = reqMon.details.split(', ');
  const lv = parts.find(x => /^L\d+$/.test(x));
  return {species: parts[0], level: lv ? Number(lv.slice(1)) : 100};
}

function setFor(sets, reqMon) {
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
    hpFrac: maxhp ? hp / maxhp : 0,
  };
}

function makeMon(spec) {
  const mon = new Pokemon(GEN, spec.species, spec.opts);
  mon.originalCurHP = Math.max(1, Math.round(mon.maxHP() * spec.hpFrac));
  return mon;
}

function percent(attacker, defender, moveId, field) {
  const info = moveInfo(moveId);
  if (info.category === 'Status') return [0, 0];
  const key = 'd|' + moveId + '|' + JSON.stringify([attacker, defender, field]);
  return remember(key, () => {
    const def = makeMon(defender);
    const r = calculate(GEN, makeMon(attacker), def, new Move(GEN, info.name), new Field(field));
    const [lo, hi] = r.range();
    const max = def.maxHP();
    return [lo / max, hi / max];
  });
}

function speedOf(spec) {
  return remember('s|' + JSON.stringify(spec), () => makeMon(spec).stats.spe);
}

function typesOf(spec) {
  return remember('t|' + JSON.stringify(spec), () => makeMon(spec).types);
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

export function buildFeatures(view, sideId, request, ownSets) {
  const me = view[sideId];
  const foe = me.foe;
  const oppView = foe.active[0];
  const myView = me.active[0];
  if (!request.side || !oppView || oppView.fainted || request.teamPreview) return null;
  const weather = view.field.weather;
  const terrain = view.field.terrain;
  const ourField = {weather, terrain, attackerSide: sideState(me.sideConditions), defenderSide: sideState(foe.sideConditions)};
  const theirField = {weather, terrain, attackerSide: sideState(foe.sideConditions), defenderSide: sideState(me.sideConditions)};
  const opp = foeSpec(oppView);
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
    moves = active.moves.map(m => {
      const info = moveInfo(m.id);
      return {
        id: m.id,
        category: info.category,
        priority: info.priority,
        accuracy: info.accuracy,
        dmg: percent(base, opp, m.id, ourField),
        tera_dmg: tera ? percent(tera, opp, m.id, ourField) : null,
      };
    });
  }

  // Every party member (request order): our best hit on their active, their best revealed
  // hit on us, how well their types hit us, and speed. null for fainted members.
  const oppMoves = oppView.moveSlots.map(m => m.id).filter(id => moveInfo(id).category !== 'Status');
  const oppTypes = oppView.types.filter(t => Dex.types.get(t).exists);
  const party = reqTeam.map(rp => {
    if (rp.condition.endsWith(' fnt') || rp.condition.startsWith('0')) return null;
    const mon = ownSpec(rp, setFor(ownSets, rp), {boosts: rp.active ? activeBoosts : {}});
    const ours = rp.moves.map(id => percent(mon, opp, id, ourField)[1]);
    const theirs = oppMoves.map(id => percent(opp, mon, id, theirField)[1]);
    const myTypes = typesOf(mon);
    return {
      best_dmg: ours.length ? Math.max(...ours) : 0,
      opp_best_known_dmg: theirs.length ? Math.max(...theirs) : null,
      opp_stab_eff: oppTypes.length ? Math.max(...oppTypes.map(t => typeEff(t, myTypes))) : 1,
      speed: speedOf(mon),
    };
  });
  return {moves, party, opp_speed_est: speedOf(opp)};
}
