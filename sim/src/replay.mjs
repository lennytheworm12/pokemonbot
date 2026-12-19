// Turns a Showdown replay (the public battle log) into one trajectory per player: at each
// decision point, the observation that player had and the action they took. These are the
// training examples for imitation learning, so they must look exactly like what the live
// sim gives an agent (sim/src/host.mjs): same observation builder, same damage features,
// same belief tracker, same 13-slot action space.
//
// The catch: a replay is the spectator's view. It never shows a player's own team sheet or
// the requests Showdown sent them. We rebuild both:
//
// 1. Own team. Everything the whole battle revealed about each of the player's Pokemon
//    (moves used, item, ability, Tera type) is fixed, and the rest is filled in with the most
//    likely completion under the usage stats (the belief model's prior, drawParticles). The
//    player knew their full set; we know the revealed part exactly and guess the rest well.
// 2. Requests. Rebuilt from the state at each decision: party order (Showdown swaps the
//    incoming Pokemon into slot 1 on every switch, and we do the same), HP converted from the
//    public percentage to the rebuilt max HP, PP from moves used, Tera availability, and the
//    usual move locks (Choice, Encore, Taunt, Assault Vest).
//
// Decision points and labels:
// - Start of each turn ("|turn|N"): both players choose. The label is that side's first own
//   action in the turn: a "|move|" without [from] (Tera if "-terastallize" came first), or a
//   "|switch|" before it moved. Actions we can't see (fully paralysed, asleep, KO'd before
//   moving) give no label; the step is kept as history with action -1.
// - Mid-turn switches (U-turn, Volt Switch, Eject Button...): a forced-switch decision just
//   before the "|switch|" line.
// - Faint replacements: forced-switch decisions at "|upkeep|", so neither side sees the other's
//   replacement first (they choose simultaneously online).
// Forced continuations (Outrage's later turns, recharge, Struggle) are not choices: no label.
//
// Illusion (Zoroark): the log names a disguised Zoroark after the Pokemon it copies. We work out
// which switch-ins were really Zoroark (src/illusion.mjs) and give each player a log where their
// own disguises carry the real name, since they knew; the opponent keeps the disguised lines, as
// they saw them. Team sheets are rebuilt from the fully resolved log.
// Transform (Ditto's Imposter): while transformed, the active's moves are the target's (5 PP
// each), taken from the target's rebuilt set; labels index into those moves.
import {Battle as ClientBattle} from '@pkmn/client';
import {Generations} from '@pkmn/data';
import {Dex as DataDex} from '@pkmn/dex';
import {Dex} from '@pkmn/dex';

import {teraOf} from './clientfix.mjs';
import {buildObservation} from './observation.mjs';
import {buildFeatures} from './features.mjs';
import {BeliefTracker, drawParticles, coherence, priorKey} from './belief.mjs';
import {resolveIllusion} from './illusion.mjs';

const GENS = new Generations(DataDex);
const GEN = GENS.get(9);
const SIDES = ['p1', 'p2'];
const N_ACTIONS = 13;
const MOVE0 = 0, TERA0 = 4, SWITCH0 = 8;

// Lines that never affect battle state (chat, timers, join/leave, html).
const NOISE = new Set(['c', 'c:', 'chat', 'j', 'J', 'l', 'L', 'n', 'N', 'raw', 'html', 'uhtml', 'uhtmlchange',
  't:', 'inactive', 'inactiveoff', 'debug', 'bigerror', 'badge', 'unlink', 'hidelines', 'seed', 'timestamp']);
// Ways a Pokemon leaves the field that make its player pick a replacement mid-turn, without
// a "|move|" by that Pokemon first.
const EJECT = /Eject Button|Eject Pack|Emergency Exit|Wimp Out/;
const HP_LINES = {switch: 4, drag: 4, '-damage': 3, '-heal': 3, '-sethp': 3};

export class ReplayError extends Error {
  constructor(kind, message) {
    super(message);
    this.kind = kind;
  }
}

const toID = s => ('' + (s || '')).toLowerCase().replace(/[^a-z0-9]+/g, '');
const sideOf = ident => (ident || '').slice(0, 2);
const baseSpecies = forme => {
  const s = Dex.species.get(forme);
  return s.exists ? s.baseSpecies : forme;
};
const keyOf = (side, forme) => side + ':' + baseSpecies(forme);

function speciesFromDetails(details) {
  // Team preview hides some formes ("Urshifu-*"); the base species is the best we know then.
  return details.split(', ')[0].replace(/-\*$/, '');
}

export function cleanLog(log) {
  const out = [];
  for (const raw of log.split('\n')) {
    const line = raw.replace(/\r$/, '');
    if (!line.startsWith('|')) continue;
    const cmd = line.split('|')[1];
    if (cmd === '' || NOISE.has(cmd)) continue;
    out.push(line);
  }
  return out;
}

// --- pass 1: what each player's team really was ------------------------------------------

/** Original item as revealed over the battle (same rules as the belief tracker). */
function noteItem(info, p) {
  if (['tricked', 'stolen', 'bestowed', 'shared', 'harvested'].includes(p.itemEffect)) info.tainted = true;
  if (info.item || info.tainted) return;
  if (p.item && ['', 'found', 'frisked'].includes(p.itemEffect)) info.item = p.item;
  else if (p.lastItem && p.lastItemEffect !== 'given away') info.item = p.lastItem;
}

function likeliestSet(forme, hard) {
  const counts = new Map();
  for (const s of drawParticles(forme, hard, 128)) {
    const k = JSON.stringify(s);
    const e = counts.get(k);
    if (e) e.n++;
    else counts.set(k, {s, n: 1});
  }
  let best = null;
  for (const e of counts.values()) {
    const score = e.n * coherence(e.s);
    if (!best || score > best.score) best = {s: e.s, score};
  }
  return best.s;
}

function statsOf(forme, set) {
  const species = GEN.species.get(forme) || GEN.species.get(set.species);
  const nature = GEN.natures.get(set.nature || 'Serious');
  const out = {};
  for (const stat of ['hp', 'atk', 'def', 'spa', 'spd', 'spe']) {
    out[stat] = GEN.stats.calc(stat, species.baseStats[stat], set.ivs?.[stat] ?? 31, set.evs?.[stat] ?? 0, 100, nature);
  }
  return out;
}

/** Rebuilds both teams from the whole log: {p1: [set...], p2: [...]}, plus preview order. */
export function reconstructTeams(lines) {
  const view = new ClientBattle(GENS);
  const info = new Map(); // key -> {item, tainted}
  const preview = {p1: [], p2: []};
  const nick = new Map(); // key -> nickname seen on the field
  for (const line of lines) {
    if (line === null) continue; // dropped by resolveIllusion
    const parts = line.split('|');
    if (parts[1] === 'poke') preview[parts[2]].push(speciesFromDetails(parts[3]));
    if (parts[1] === 'switch' || parts[1] === 'drag') {
      const side = sideOf(parts[2]);
      nick.set(keyOf(side, speciesFromDetails(parts[3])), parts[2].slice(parts[2].indexOf(': ') + 2));
    }
    view.add(line);
    for (const side of SIDES) {
      for (const p of view[side].team) {
        const k = keyOf(side, p.speciesForme);
        if (!info.has(k)) info.set(k, {item: '', tainted: false});
        noteItem(info.get(k), p);
      }
    }
  }
  const teams = {};
  for (const side of SIDES) {
    if (preview[side].length !== 6) throw new ReplayError('no_preview', `${side} has ${preview[side].length} Pokemon at team preview`);
    teams[side] = preview[side].map(previewForme => {
      const k = keyOf(side, previewForme);
      const p = view[side].team.find(q => keyOf(side, q.speciesForme) === k);
      const forme = priorKey(p ? p.speciesForme : previewForme);
      const hard = {
        moves: p ? p.moveSlots.filter(m => !m.virtual && m.id !== 'struggle').map(m => m.id) : [],
        item: info.get(k)?.item || '',
        ability: p ? (p.baseAbility || '') : '',
        tera: p ? (teraOf(p) || '') : '',
      };
      if (hard.moves.length > 4) throw new ReplayError('too_many_moves', `${k} revealed ${hard.moves.length} moves`);
      const s = likeliestSet(forme, hard);
      const set = {
        name: nick.get(k) || baseSpecies(forme),
        species: forme,
        item: s.item, ability: s.ability, moves: s.moves, teraType: s.tera,
        nature: s.nature, evs: s.evs, ivs: s.ivs, level: 100,
        revealed: {moves: hard.moves.length, item: !!hard.item, ability: !!hard.ability, tera: !!hard.tera},
      };
      set.key = k;
      set.maxhp = statsOf(forme, set).hp;
      return set;
    });
  }
  return teams;
}

// --- pass 2: each player's decisions -------------------------------------------------------

const CHOICE = new Set(['choiceband', 'choicespecs', 'choicescarf']);

class PlayerTrack {
  constructor(side, team, {features, belief}) {
    this.side = side;
    this.team = team; // rebuilt sets, preview order
    this.byKey = new Map(team.map(s => [s.key, s]));
    this.order = team.map(s => s.key); // party order as Showdown keeps it
    this.view = new ClientBattle(GENS, side);
    this.features = features;
    this.tracker = belief ? new BeliefTracker(side, team) : null;
    this.started = false;
    this.locked = null; // move the active is Choice-locked into
    this.steps = [];
  }

  /** Converts own HP from the public "55/100" to absolute HP, like the player's own log. */
  ownLine(line) {
    const parts = line.split('|');
    const at = HP_LINES[parts[1]];
    if (at === undefined || sideOf(parts[2]) !== this.side || !parts[at]) return line;
    const [hp, ...status] = parts[at].split(' ');
    if (!hp.includes('/')) return line;
    const [cur, max] = hp.split('/').map(Number);
    const forme = parts[1] === 'switch' || parts[1] === 'drag' ? speciesFromDetails(parts[3]) : this.activeForme();
    const set = forme && this.byKey.get(keyOf(this.side, forme));
    if (!set || !max) return line;
    let abs = Math.round(cur / max * set.maxhp);
    if (cur > 0) abs = Math.max(abs, 1);
    parts[at] = [`${abs}/${set.maxhp}`, ...status].join(' ');
    return parts.join('|');
  }

  activeForme() {
    return this.view[this.side].active[0]?.speciesForme;
  }

  /** The active's moves: its own set's, or the target's (5 PP each) while Transformed. */
  activeMoves() {
    const set = this.byKey.get(this.order[0]);
    const target = this.view[this.side].active[0]?.volatiles?.transform?.pokemon;
    if (!target) return {moves: set.moves, transformed: false};
    const foe = this.side === 'p1' ? 'p2' : 'p1';
    const theirs = this.foeTeam?.find(t => t.key === keyOf(foe, target.speciesForme));
    const moves = theirs ? theirs.moves : target.moveSlots.filter(m => !m.virtual).map(m => m.id);
    return {moves: moves.length ? moves : set.moves, transformed: true};
  }

  add(line) {
    const own = this.ownLine(line);
    const parts = line.split('|');
    if ((parts[1] === 'switch' || parts[1] === 'drag') && sideOf(parts[2]) === this.side) {
      // Showdown swaps the incoming Pokemon with the active (slot 1) in the party.
      const k = keyOf(this.side, speciesFromDetails(parts[3]));
      const i = this.order.indexOf(k);
      if (i < 0) throw new ReplayError('unknown_mon', `${k} not in ${this.side}'s team`);
      if (!this.started) {
        this.order.splice(i, 1);
        this.order.unshift(k);
        this.started = true;
      } else {
        [this.order[0], this.order[i]] = [this.order[i], this.order[0]];
      }
      this.locked = null;
    }
    if (parts[1] === 'move' && sideOf(parts[2]) === this.side && !parts.slice(4).some(x => x.startsWith('[from]'))) {
      this.locked = toID(parts[3]);
    }
    if (this.tracker) this.tracker.add(own, this.view);
    this.view.add(own);
  }

  /** The player's view of their party right now, as a Showdown request. */
  request(force) {
    const me = this.view[this.side];
    const teraUsed = me.team.some(p => teraOf(p));
    const pokemon = this.order.map((k, i) => {
      const set = this.byKey.get(k);
      const p = me.team.find(q => keyOf(this.side, q.speciesForme) === k);
      const seen = p && p.maxhp > 0;
      const forme = seen ? p.speciesForme : set.species;
      const stats = statsOf(forme, set);
      const hp = !seen ? set.maxhp : p.fainted ? 0 : Math.round(p.hp / p.maxhp * set.maxhp);
      const status = seen && p.status ? ' ' + p.status : '';
      const condition = hp === 0 ? '0 fnt' : `${Math.max(hp, 1)}/${set.maxhp}${status}`;
      let item = toID(set.item);
      if (p && p.item) item = p.item;
      else if (p && p.lastItem) item = '';
      return {
        ident: `${this.side}: ${set.name}`,
        // Same details string the client keeps (level, gender, shiny, tera), or it can't match the
        // entry to its Pokemon and replaces it with a blank one.
        details: seen ? p.details : forme,
        condition,
        active: i === 0 && this.started,
        stats: {atk: stats.atk, def: stats.def, spa: stats.spa, spd: stats.spd, spe: stats.spe},
        moves: set.moves.map(toID),
        baseAbility: toID(set.ability),
        item,
        pokeball: 'pokeball',
        ability: toID(p?.ability || set.ability),
        commanding: false,
        reviving: false,
        teraType: set.teraType,
        terastallized: (p && teraOf(p)) || '',
      };
    });
    const req = {side: {name: this.side, id: this.side, pokemon}, rqid: this.steps.length};
    if (force) {
      req.forceSwitch = [true];
      req.noCancel = true;
      return req;
    }
    const active = me.active[0];
    const set = this.byKey.get(this.order[0]);
    const vol = active?.volatiles || {};
    const item = pokemon[0].item;
    const {moves: names, transformed} = this.activeMoves();
    if (transformed) pokemon[0].moves = names.map(toID);
    const moves = names.map(name => {
      const m = Dex.moves.get(name);
      const slot = active?.moveSlots.find(s => s.id === m.id);
      // Transformed moves have 5 PP; the client credits their use to the target, so not tracked.
      const maxpp = transformed ? 5 : m.noPPBoosts ? m.pp : Math.floor(m.pp * 8 / 5);
      const pp = transformed ? maxpp : Math.max(0, maxpp - (slot?.ppUsed || 0));
      let disabled = pp === 0;
      if (CHOICE.has(item) && this.locked && names.map(toID).includes(this.locked) && m.id !== this.locked) disabled = true;
      if (vol.encore && this.locked && m.id !== this.locked) disabled = true;
      if (vol.taunt && m.category === 'Status') disabled = true;
      if (item === 'assaultvest' && m.category === 'Status') disabled = true;
      return {move: m.name, id: m.id, pp, maxpp, target: m.target, disabled};
    });
    if (moves.every(m => m.disabled)) for (const m of moves) m.disabled = false;
    req.active = [{moves, canTerastallize: teraUsed ? undefined : set.teraType}];
    return req;
  }

  /** Records a decision point now; returns the step so its label can be filled in later. */
  decide(kind) {
    const req = this.request(kind === 'force');
    this.view.add('|request|' + JSON.stringify(req));
    const obs = buildObservation(this.view, this.side, req);
    if (this.tracker) obs.belief = this.tracker.summary(this.view);
    const step = {kind, obs, action: -1, turn: this.view.turn};
    if (this.features) step.features = buildFeatures(this.view, this.side, req, this.team, this.tracker);
    this.steps.push(step);
    return step;
  }

  /** Party position (0-5) of a Pokemon, by its switch line's details. */
  position(details) {
    return this.order.indexOf(keyOf(this.side, speciesFromDetails(details)));
  }

  moveSlot(moveName) {
    return this.activeMoves().moves.map(toID).indexOf(toID(moveName));
  }
}

function legal(req) {
  const mask = new Array(N_ACTIONS).fill(false);
  const party = req.side.pokemon;
  const fainted = p => p.condition.endsWith(' fnt') || p.condition.startsWith('0');
  if (req.forceSwitch) {
    for (let pos = 1; pos < party.length; pos++) if (!fainted(party[pos])) mask[SWITCH0 + pos - 1] = true;
    return mask;
  }
  const a = req.active[0];
  a.moves.forEach((m, i) => {
    if (!m.disabled) {
      mask[MOVE0 + i] = true;
      if (a.canTerastallize) mask[TERA0 + i] = true;
    }
  });
  for (let pos = 1; pos < party.length; pos++) {
    if (!party[pos].active && !fainted(party[pos])) mask[SWITCH0 + pos - 1] = true;
  }
  return mask;
}

function label(step, action, stats) {
  if (step.action !== -1 || step.done) return;
  step.done = true;
  if (action < 0) {
    stats.unlabelled++;
    return;
  }
  const mask = legal(step.obs.request);
  if (!mask[action]) {
    stats.illegal++;
    return;
  }
  step.action = action;
  stats.labelled++;
}

/**
 * Converts one replay. Returns {id, winner, turns, sides: {p1: {won, steps}, p2: ...}, stats}.
 * Each step: {kind: "move"|"force", turn, obs, features?, action (-1 = unknown)}.
 */
export function convertReplay(log, {features = true, belief = true} = {}) {
  const lines = cleanLog(log);
  const has = cmd => lines.some(l => l.startsWith(`|${cmd}|`) || l === `|${cmd}`);
  if (!lines.includes('|gen|9')) throw new ReplayError('not_gen9', 'not a Gen 9 battle');
  if (!lines.includes('|gametype|singles')) throw new ReplayError('not_singles', 'not singles');
  const winLine = lines.find(l => l.startsWith('|win|'));
  if (!winLine) throw new ReplayError('no_winner', 'no winner (tie or unfinished)');
  const names = {};
  for (const l of lines) {
    const parts = l.split('|');
    if (parts[1] === 'player' && parts[3]) names[parts[2]] = parts[3];
  }
  const winName = winLine.split('|')[2];
  const winner = SIDES.find(s => names[s] === winName);
  if (!winner) throw new ReplayError('no_winner', `winner ${winName} is not a player`);

  const illusion = resolveIllusion(lines);
  const own = illusion ? illusion.own : {p1: lines, p2: lines};
  const teams = reconstructTeams(illusion ? illusion.truth : lines);
  const tracks = Object.fromEntries(SIDES.map(s => [s, new PlayerTrack(s, teams[s], {features, belief})]));
  // Where the disguises showed the player chose their own team order, start from that order.
  if (illusion) for (const s of SIDES) tracks[s].order = illusion.orders[s].map(b => `${s}:${b}`);
  tracks.p1.foeTeam = teams.p2;
  tracks.p2.foeTeam = teams.p1;
  const stats = {labelled: 0, unlabelled: 0, illegal: 0};
  const pending = {p1: null, p2: null}; // the open decision whose action we're waiting to see
  const needsReplacement = new Set();
  const forced = new Set(); // sides about to switch out mid-turn because of an item/ability
  let phase = 'preview';
  let turns = 0;

  const close = () => {
    for (const s of SIDES) {
      if (pending[s]) label(pending[s].step, -1, stats);
      pending[s] = null;
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i].split('|');
    const cmd = raw[1];
    const side = sideOf(raw[2]);
    // A side's own actions are read from its own resolved log (Zoroark under its real name).
    const line = (SIDES.includes(side) ? own[side][i] : lines[i]) ?? lines[i];
    const parts = line.split('|');
    const kw = parts.slice(3).filter(x => x.startsWith('['));
    const from = kw.find(x => x.startsWith('[from]')) || '';

    if (cmd === 'switch' && SIDES.includes(side) && phase !== 'preview') {
      const t = tracks[side];
      const pos = t.position(parts[3]);
      const action = pos >= 1 ? SWITCH0 + pos - 1 : -1;
      const p = pending[side];
      if (p && p.kind === 'move' && !p.acted && !forced.has(side)) {
        label(p.step, action, stats); // a voluntary switch at the start of the turn
        p.acted = true;
      } else if (p && p.kind === 'force') {
        label(p.step, action, stats); // faint replacement chosen at upkeep
        pending[side] = null;
      } else {
        // Mid-turn: U-turn and friends, Eject Button... The choice is made right now.
        if (p && p.kind === 'move' && !p.acted) {
          label(p.step, -1, stats);
          p.acted = true;
        }
        label(t.decide('force'), action, stats);
      }
      forced.delete(side);
    } else if (cmd === 'move' && SIDES.includes(side)) {
      const p = pending[side];
      if (p && p.kind === 'move' && !p.acted && !from) {
        p.acted = true;
        const slot = tracks[side].moveSlot(parts[3]);
        const forcedMove = kw.includes('[from]lockedmove') || toID(parts[3]) === 'struggle';
        label(p.step, slot < 0 || forcedMove ? -1 : (p.tera ? TERA0 : MOVE0) + slot, stats);
      } else if (p && p.kind === 'move' && !p.acted && from === '[from]lockedmove') {
        p.acted = true;
        label(p.step, -1, stats);
      }
    } else if (cmd === '-terastallize' && SIDES.includes(side)) {
      if (pending[side] && pending[side].kind === 'move') pending[side].tera = true;
    } else if (cmd === 'cant' && SIDES.includes(side)) {
      const p = pending[side];
      if (p && p.kind === 'move' && !p.acted) {
        p.acted = true;
        // "|cant|p1a: X|move: Taunt|Swords Dance" names the move they picked.
        const slot = parts[4] ? tracks[side].moveSlot(parts[4]) : -1;
        label(p.step, slot >= 0 && parts[3] !== 'recharge' ? (p.tera ? TERA0 : MOVE0) + slot : -1, stats);
      }
    } else if ((cmd === '-enditem' || cmd === '-activate' || cmd === '-ability') && SIDES.includes(side) && EJECT.test(line)) {
      forced.add(side);
    } else if (cmd === 'faint' && SIDES.includes(side)) {
      needsReplacement.add(side);
    }

    for (const s of SIDES) if (own[s][i] !== null) tracks[s].add(own[s][i]);

    if (cmd === 'start') phase = 'start';
    if (cmd === 'turn') {
      close();
      turns = Number(parts[2]);
      phase = 'turn';
      needsReplacement.clear();
      forced.clear();
      for (const s of SIDES) {
        const active = tracks[s].view[s].active[0];
        if (!active || active.fainted) continue;
        pending[s] = {kind: 'move', step: tracks[s].decide('move'), acted: false, tera: false};
      }
    } else if (cmd === 'upkeep') {
      close();
      for (const s of SIDES) {
        if (!needsReplacement.has(s)) continue;
        const bench = tracks[s].request(true).side.pokemon.slice(1);
        if (bench.some(p => !p.condition.endsWith('fnt'))) pending[s] = {kind: 'force', step: tracks[s].decide('force')};
      }
      needsReplacement.clear();
    } else if (cmd === 'win' || cmd === 'tie') {
      close();
      break;
    }
  }

  const sides = {};
  for (const s of SIDES) {
    for (const st of tracks[s].steps) delete st.done;
    sides[s] = {won: s === winner, steps: tracks[s].steps, team: teams[s].map(t => ({
      species: t.species, item: t.item, ability: t.ability, moves: t.moves, teraType: t.teraType, revealed: t.revealed,
    }))};
  }
  if (illusion) stats.illusion = illusion.stats;
  return {winner, turns, sides, stats};
}
