// Runs Showdown battles in-process and turns them into per-player decision points.
//
// The simulator (@pkmn/sim) is Showdown's own engine, so mechanics match the ladder exactly.
// Each player also gets a @pkmn/client view built only from the protocol lines that player
// would see online, so observations never leak hidden information (the opponent's unrevealed
// moves, items, EVs, or the random rolls ahead).
import {Battle, Teams, TeamValidator, toID} from '@pkmn/sim';
import {Battle as ClientBattle} from '@pkmn/client';
import './clientfix.mjs';
import {Generations} from '@pkmn/data';
import {Dex as DataDex} from '@pkmn/dex';

import {buildObservation} from './observation.mjs';
import {buildFeatures} from './features.mjs';
import {BeliefTracker} from './belief.mjs';
import {ENGINE, NativeSim} from './native.mjs';
import {encodeObservation, hasEncoder, material} from './encode.mjs';

const GENS = new Generations(DataDex);
const SIDES = ['p1', 'p2'];

export class SimError extends Error {
  constructor(kind, message) {
    super(message);
    this.kind = kind;
  }
}

const VALIDATORS = new Map();

/** Validates an exported (or packed) team against a format; returns {packed, errors}. */
export function validateTeam(formatid, teamText) {
  const sets = teamText.includes('\n') ? Teams.import(teamText) : Teams.unpack(teamText);
  if (!sets || sets.length === 0) return {packed: null, errors: ['team did not parse']};
  let tv = VALIDATORS.get(formatid);
  if (!tv) {
    tv = new TeamValidator(formatid);
    VALIDATORS.set(formatid, tv);
  }
  const errors = tv.validateTeam(sets);
  return {packed: errors ? null : Teams.pack(sets), errors: errors || []};
}

/** Real stats of every set in a packed team, keyed by species. */
export function teamStats(packed) {
  const out = {};
  for (const set of Teams.unpack(packed)) {
    out[set.species] = statsOf(set);
  }
  return out;
}

function statsOf(set) {
  const gen = GENS.get(9);
  const species = gen.species.get(set.species);
  const nature = gen.natures.get(set.nature || 'Serious');
  const out = {};
  for (const stat of ['hp', 'atk', 'def', 'spa', 'spd', 'spe']) {
    out[stat] = gen.stats.calc(stat, species.baseStats[stat], set.ivs?.[stat] ?? 31, set.evs?.[stat] ?? 0, set.level || 100, nature);
  }
  return out;
}

/** Splits a sim 'update' chunk into what each player and a spectator can see. */
function splitUpdate(lines) {
  const out = {p1: [], p2: [], spectator: []};
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.startsWith('|split|')) {
      const owner = line.slice('|split|'.length);
      const secret = lines[i + 1];
      const pub = lines[i + 2];
      for (const side of SIDES) out[side].push(side === owner ? secret : pub);
      out.spectator.push(pub);
      i += 2;
    } else {
      for (const side of SIDES) out[side].push(line);
      out.spectator.push(line);
    }
  }
  return out;
}

class HostedBattle {
  constructor({id, format, seed, p1, p2, features, featureExtras, belief, beliefSets, encode, keepLog, protocol, dedupBelief}) {
    this.id = id;
    // With dedupBelief, a belief entry that is unchanged since this side's last decision is sent
    // as {"same": ident}; the caller substitutes what it received last time (runner.py does).
    // Most entries are unchanged on most turns, and they were most of the reply.
    this.dedupBelief = !!dedupBelief;
    this.sentBelief = {p1: new Map(), p2: new Map()};
    // Sides that get the raw protocol (what a Showdown client would receive), for external bots
    // such as Foul Play that read the protocol themselves: true, or {p1, p2}.
    this.protocol = {};
    for (const side of SIDES) {
      if (protocol === true || protocol?.[side]) this.protocol[side] = {lines: [], request: null};
    }
    // Damage features per side: true, or {p1, p2}. featureExtras (true, or {p1, p2}; default
    // true) adds the belief-only party fields only the heuristic reads (opp_best_dmg_exp,
    // p_outspeed): about a third of the calcs, so learned agents skip them.
    this.features = {};
    this.featureExtras = {};
    for (const side of SIDES) {
      this.features[side] = features === true || !!features?.[side];
      this.featureExtras[side] = featureExtras === undefined || featureExtras === true || !!featureExtras?.[side];
    }
    // Sides whose decisions arrive already encoded for the learned policy ({p1, p2}: an encoder
    // id registered with the 'encoder' op, see encode.mjs): {side, enc, potential} instead of
    // the observation, belief and features. Team preview still sends the full decision.
    this.encode = {};
    for (const side of SIDES) {
      const e = encode?.[side];
      if (e === undefined || e === null) continue;
      if (!hasEncoder(e)) throw new SimError('unknown_encoder', `battle ${id}: encoder ${e} is not registered`);
      this.encode[side] = e;
    }
    this.keepLog = !!keepLog;
    this.spectatorLog = [];
    this.requests = {p1: null, p2: null};
    this.requestLines = {p1: null, p2: null};
    this.errors = {p1: null, p2: null};
    this.end = null;
    this.sets = {p1: Teams.unpack(p1), p2: Teams.unpack(p2)};
    if (!this.sets.p1 || !this.sets.p2) throw new SimError('bad_team', `battle ${id}: team did not unpack`);
    // Views learn our own team from requests; own EVs/natures for damage calcs come from this.sets.
    this.views = {p1: new ClientBattle(GENS, 'p1'), p2: new ClientBattle(GENS, 'p2')};
    // Belief over the opponent's hidden sets, per side that asked for it (true, or {p1, p2}).
    this.beliefs = {};
    // How many of the likeliest complete sets each belief entry lists ({p1, p2}; default 8).
    // The learned policy reads only the top one's probability, and the full list was the
    // largest part of the reply.
    this.beliefSets = {};
    for (const side of SIDES) {
      if (belief === true || belief?.[side]) this.beliefs[side] = new BeliefTracker(side, this.sets[side]);
      this.beliefSets[side] = beliefSets?.[side] ?? 8;
    }
    this.pendingLines = {p1: [], p2: []};
    const send = (type, data) => this.onSend(type, data);
    if (ENGINE === 'native') {
      this.sim = new NativeSim({formatid: format, seed, send, p1, p2});
    } else {
      this.sim = new Battle({formatid: format, seed, send});
      this.sim.setPlayer('p1', {name: 'p1', team: p1});
      this.sim.setPlayer('p2', {name: 'p2', team: p2});
    }
    this.flush();
  }

  onSend(type, data) {
    if (type === 'update') {
      const split = splitUpdate(data);
      for (const side of SIDES) {
        this.pendingLines[side].push(...split[side]);
        this.protocol[side]?.lines.push(...split[side]);
      }
      if (this.keepLog) this.spectatorLog.push(...split.spectator);
    } else if (type === 'sideupdate') {
      const nl = data.indexOf('\n');
      const side = data.slice(0, nl);
      const line = data.slice(nl + 1);
      if (line.startsWith('|request|')) {
        this.requestLines[side] = line;
        this.requests[side] = JSON.parse(line.slice('|request|'.length));
        if (this.protocol[side]) this.protocol[side].request = line;
      } else if (line.startsWith('|error|')) {
        this.errors[side] = line.slice('|error|'.length);
      }
    } else if (type === 'end') {
      this.end = JSON.parse(data);
    }
  }

  /** Pushes buffered sim output into the client views. */
  flush() {
    this.sim.sendUpdates();
    for (const side of SIDES) {
      const view = this.views[side];
      const tracker = this.beliefs[side];
      for (const line of this.pendingLines[side]) {
        if (tracker) tracker.add(line, view); // sees the state before the line applies
        view.add(line);
      }
      this.pendingLines[side] = [];
      // The request is applied after the log so the view merges it into up-to-date state.
      if (this.requestLines[side]) view.add(this.requestLines[side]);
      this.requestLines[side] = null;
    }
  }

  /** Sides that must choose now, with what they can see. */
  decisions() {
    if (this.sim.ended) return [];
    const out = [];
    for (const side of SIDES) {
      const req = this.requests[side];
      if (!req || req.wait || this.sim.getSide(side).isChoiceDone()) continue;
      const decision = {side, obs: buildObservation(this.views[side], side, req)};
      const tracker = this.beliefs[side];
      if (this.encode[side] !== undefined && !req.teamPreview) {
        const obs = decision.obs;
        if (tracker) obs.belief = tracker.summary(this.views[side], {topSets: this.beliefSets[side]});
        const features = this.features[side]
          ? buildFeatures(this.views[side], side, req, this.sets[side], tracker, {extras: this.featureExtras[side]})
          : null;
        const enc = {side, enc: encodeObservation(this.encode[side], obs, features), potential: material(this.encode[side], obs)};
        if (this.protocol[side]) enc.protocol = this.drainProtocol(side, true);
        out.push(enc);
        continue;
      }
      if (tracker) {
        let summary = tracker.summary(this.views[side], {topSets: this.beliefSets[side]});
        if (this.dedupBelief) {
          const sent = this.sentBelief[side];
          summary = summary.map(e => {
            if (sent.get(e.ident) === e) return {same: e.ident};
            sent.set(e.ident, e);
            return e;
          });
        }
        decision.obs.belief = summary;
      }
      if (this.features[side]) {
        decision.features = buildFeatures(this.views[side], side, req, this.sets[side], tracker,
                                          {extras: this.featureExtras[side]});
      }
      if (this.protocol[side]) decision.protocol = this.drainProtocol(side, true);
      out.push(decision);
    }
    return out;
  }

  /** Protocol lines this side has seen since it last decided (plus its request line). */
  drainProtocol(side, withRequest) {
    const p = this.protocol[side];
    const out = {lines: p.lines, request: withRequest ? p.request : null};
    p.lines = [];
    return out;
  }

  choose(choices) {
    for (const side of Object.keys(choices)) {
      if (!SIDES.includes(side)) throw new SimError('bad_side', `battle ${this.id}: unknown side ${side}`);
      this.errors[side] = null;
      const ok = this.sim.choose(side, choices[side]);
      if (!ok) {
        this.flush();
        const err = this.errors[side] || 'choice rejected';
        // An "Unavailable choice" means the player just learned something (e.g. a move is disabled);
        // the sim has re-sent an updated request, so the side simply decides again.
        if (err.startsWith('[Unavailable choice]')) continue;
        throw new SimError('invalid_choice', `battle ${this.id} ${side} chose "${choices[side]}": ${err}`);
      }
    }
    this.flush();
  }

  result() {
    const r = {id: this.id, decisions: this.decisions(), ended: this.sim.ended};
    if (this.sim.ended) {
      r.winner = this.sim.winner === 'p1' ? 'p1' : this.sim.winner === 'p2' ? 'p2' : null;
      r.turns = this.sim.turn;
      if (this.keepLog) r.log = this.spectatorLog.join('\n');
      const sides = Object.keys(this.protocol);
      if (sides.length) r.protocol = Object.fromEntries(sides.map(s => [s, this.drainProtocol(s, false)]));
    }
    return r;
  }
}

/** Owns many concurrent battles; the unit a single worker process serves. */
export class BattleHost {
  constructor() {
    this.battles = new Map();
  }

  start(spec) {
    if (this.battles.has(spec.id)) throw new SimError('duplicate_id', `battle ${spec.id} already exists`);
    const b = new HostedBattle(spec);
    this.battles.set(spec.id, b);
    return this.finish(b);
  }

  step(id, choices) {
    const b = this.battles.get(id);
    if (!b) throw new SimError('unknown_id', `battle ${id} does not exist`);
    b.choose(choices);
    return this.finish(b);
  }

  finish(b) {
    const r = b.result();
    if (r.ended) {
      this.battles.delete(b.id);
      b.sim.free?.(); // native engine: release the battle's memory now (no-op for @pkmn/sim)
    }
    return r;
  }
}

export {toID};
