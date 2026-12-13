// Builds the observation for one player: the contract between the simulator and any agent.
//
// Everything here is what that player could know online. Our own team comes from the request
// (exact HP, stats, moves, items). The opponent comes from the client view: only what has been
// revealed so far, with HP as a percentage like the real client shows it.
import {teraOf} from './clientfix.mjs';

function boosts(p) {
  const out = {};
  for (const [k, v] of Object.entries(p.boosts || {})) if (v) out[k] = v;
  return out;
}

function viewPokemon(p, active) {
  return {
    species: p.speciesForme,
    level: p.level,
    hp: p.maxhp ? p.hp / p.maxhp : 0,
    status: p.status || null,
    fainted: !!p.fainted,
    active,
    types: p.types,
    tera: teraOf(p),
    item: p.item || null,
    // Knocked off / eaten / used: the client clears `itemremoved` on switch-out but keeps lastItem.
    item_gone: !p.item && !!p.lastItem,
    ability: p.ability || null,
    moves: p.moveSlots.map(m => m.id),
    boosts: boosts(p),
    volatiles: Object.keys(p.volatiles || {}),
  };
}

function sideConditions(side) {
  const out = {};
  for (const [id, c] of Object.entries(side.sideConditions)) out[id] = c.level || 1;
  return out;
}

function parseCondition(condition) {
  // "123/341 par", "0 fnt"
  const [hpPart, status] = condition.split(' ');
  if (hpPart === '0') return {hp: 0, maxhp: 0, status: status || null};
  const [hp, maxhp] = hpPart.split('/').map(Number);
  return {hp, maxhp, status: status && status !== 'fnt' ? status : null};
}

export function buildObservation(view, sideId, request) {
  const me = view[sideId];
  const foe = me.foe;
  const activeView = me.active[0];
  const myTeam = (request.side?.pokemon || []).map(rp => {
    const cond = parseCondition(rp.condition);
    const viewMon = me.team.find(p => p.originalIdent === rp.ident || p.ident === rp.ident);
    return {
      species: rp.details.split(',')[0],
      hp: cond.maxhp ? cond.hp / cond.maxhp : 0,
      hp_abs: cond.hp,
      maxhp: cond.maxhp,
      status: cond.status,
      fainted: cond.hp === 0,
      active: !!rp.active,
      stats: rp.stats,
      item: rp.item || null,
      ability: rp.ability,
      moves: rp.moves,
      tera_type: rp.teraType,
      tera: rp.terastallized || null,
      types: viewMon ? viewMon.types : null,
      boosts: rp.active && activeView ? boosts(activeView) : {},
      volatiles: rp.active && activeView ? Object.keys(activeView.volatiles || {}) : [],
    };
  });
  const oppActive = foe.active[0];
  return {
    turn: view.turn,
    side: sideId,
    request,
    field: {
      weather: view.field.weather || null,
      terrain: view.field.terrain || null,
      pseudo_weather: Object.keys(view.field.pseudoWeather),
    },
    me: {conditions: sideConditions(me), team: myTeam},
    opp: {
      conditions: sideConditions(foe),
      total: foe.totalPokemon,
      team: foe.team.map(p => viewPokemon(p, p === oppActive)),
    },
  };
}
