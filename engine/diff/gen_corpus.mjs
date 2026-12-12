// Plays random battles in @pkmn/sim (the ground truth) and records everything needed to replay
// them in the native engine: format, seed, packed teams, every choice in order (and whether the
// sim accepted it), the full omniscient log and every request sent to each side.
//
//   node engine/diff/gen_corpus.mjs --source ou|rand|chaos --n 1000 --start 0 > corpus.jsonl
//
// Choices come from a separate PRNG seeded per battle, so a corpus is reproducible.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(HERE, 'package.json'));
const {Battle, Teams, Dex, PRNG} = require('@pkmn/sim');
const {TeamGenerators} = require('@pkmn/randoms');
Teams.setGeneratorFactory(TeamGenerators);

const args = Object.fromEntries(process.argv.slice(2).join(' ').split('--').filter(Boolean)
  .map(s => s.trim().split(/\s+/)).map(([k, v]) => [k, v ?? true]));
const SOURCE = args.source || 'ou';
const N = +(args.n || 100);
const START = +(args.start || 0);
const MAX_TURNS = +(args.maxturns || 300);

const dex = Dex.forGen(9);
const legal = x => x.exists && (!x.isNonstandard || x.isNonstandard === 'Unobtainable');

// --- team sources ---
const OU_DIR = path.join(HERE, '../../teams/gen9ou');
const ouTeams = fs.readdirSync(OU_DIR).map(f => Teams.pack(Teams.import(fs.readFileSync(path.join(OU_DIR, f), 'utf8'))));

const SPECIES = dex.species.all().filter(s => legal(s) && !s.battleOnly && !s.requiredItem && !s.requiredItems && !s.requiredMove && !s.requiredAbility);
const SPECIES_REQ = dex.species.all().filter(s => legal(s) && !s.battleOnly && (s.requiredItem || s.requiredItems));
const MOVES = dex.moves.all().filter(m => legal(m) && !m.isZ && !m.isMax);
const ABILITIES = dex.abilities.all().filter(a => legal(a) && a.id !== 'noability');
const ITEMS = dex.items.all().filter(i => legal(i) && !i.zMove && !i.megaStone);
const TYPES = dex.types.all().filter(t => t.exists && !t.isNonstandard).map(t => t.name);
const NATURES = dex.natures.all().map(n => n.name);

function chaosSet(rng) {
  const pickOf = a => a[rng.random(a.length)];
  let species = rng.random(10) === 0 ? pickOf(SPECIES_REQ) : pickOf(SPECIES);
  let item = rng.random(8) === 0 ? '' : pickOf(ITEMS).name;
  if (species.requiredItem) item = species.requiredItem;
  if (species.requiredItems) item = pickOf(species.requiredItems.filter(n => { const it = dex.items.get(n); return legal(it) && !it.zMove; }));
  const moves = new Set();
  while (moves.size < 4) moves.add(pickOf(MOVES).name);
  const evs = {}, ivs = {};
  let budget = 510;
  for (const s of ['hp', 'atk', 'def', 'spa', 'spd', 'spe']) {
    const e = Math.min(252, rng.random(Math.min(253, budget + 1)));
    evs[s] = e - (e % 4); budget -= evs[s];
    ivs[s] = rng.random(3) === 0 ? rng.random(32) : 31;
  }
  return {
    name: species.baseSpecies, species: species.name, item,
    ability: rng.random(3) === 0 ? pickOf(Object.values(species.abilities)) : pickOf(ABILITIES).name,
    moves: [...moves], nature: pickOf(NATURES), evs, ivs,
    gender: species.gender || (rng.random(2) ? 'M' : 'F'),
    level: rng.random(4) === 0 ? 50 + rng.random(51) : 100,
    shiny: false, happiness: rng.random(4) === 0 ? rng.random(256) : 255,
    teraType: pickOf(TYPES),
  };
}

function makeBattle(i, rng) {
  const hex = n => n.toString(16).padStart(8, '0');
  const seed = `sodium,${hex(0xC0FFEE)}${hex(i)}${hex(rng.random(2 ** 32))}${hex(rng.random(2 ** 32))}`;
  if (SOURCE === 'ou') {
    return {format: 'gen9ou', seed, p1: ouTeams[rng.random(ouTeams.length)], p2: ouTeams[rng.random(ouTeams.length)]};
  }
  if (SOURCE === 'rand') {
    const t = () => Teams.pack(Teams.generate('gen9randombattle', {seed: `sodium,${hex(i)}${hex(rng.random(2 ** 32))}${hex(rng.random(2 ** 32))}${hex(7)}`}));
    return {format: 'gen9randombattle', seed, p1: t(), p2: t()};
  }
  const team = () => Teams.pack(Array.from({length: 6}, () => chaosSet(rng)));
  return {format: rng.random(2) ? 'gen9customgame' : 'gen9anythinggoes', seed, p1: team(), p2: team()};
}

// --- random legal choices from a request ---
function randomChoice(req, rng) {
  const alive = (p, i) => !p.condition.endsWith(' fnt') && !p.active;
  const bench = req.side.pokemon.map((p, i) => [p, i]).filter(([p, i]) => alive(p, i)).map(([, i]) => i + 1);
  if (req.teamPreview) {
    const order = req.side.pokemon.map((_, i) => i + 1);
    for (let i = order.length - 1; i > 0; i--) { const j = rng.random(i + 1); [order[i], order[j]] = [order[j], order[i]]; }
    return `team ${order.join('')}`;
  }
  const reviving = req.side.pokemon.find(p => p.reviving);
  if (req.forceSwitch && reviving) {
    const dead = req.side.pokemon.map((p, i) => [p, i]).filter(([p]) => p.condition.endsWith(' fnt')).map(([, i]) => i + 1);
    return req.forceSwitch.map(f => f && dead.length ? `switch ${dead[rng.random(dead.length)]}` : 'pass').join(', ');
  }
  if (req.forceSwitch) {
    return req.forceSwitch.map(f => f && bench.length ? `switch ${bench[rng.random(bench.length)]}` : 'pass').join(', ');
  }
  if (req.active) {
    return req.active.map((a, slot) => {
      if (req.side.pokemon[slot]?.condition.endsWith(' fnt')) return 'pass';
      const moves = a.moves.map((m, i) => [m, i + 1]).filter(([m]) => !m.disabled);
      if (!a.trapped && bench.length && (rng.random(6) === 0 || !moves.length)) return `switch ${bench[rng.random(bench.length)]}`;
      if (!moves.length) return 'move 1';
      const [, idx] = moves[rng.random(moves.length)];
      return `move ${idx}${a.canTerastallize && rng.random(5) === 0 ? ' terastallize' : ''}`;
    }).join(', ');
  }
  return 'default';
}

function play(i) {
  const rng = new PRNG(`sodium,${(0xBA771E00 + i).toString(16).padStart(64, '0')}`);
  const spec = makeBattle(i, rng);
  const requests = [];
  const latest = {p1: null, p2: null};
  const battle = new Battle({formatid: spec.format, seed: spec.seed, send: (type, data) => {
    if (type !== 'sideupdate') return;
    const nl = data.indexOf('\n');
    const side = data.slice(0, nl), line = data.slice(nl + 1);
    if (line.startsWith('|request|')) { latest[side] = JSON.parse(line.slice(9)); requests.push([side, line.slice(9)]); }
  }});
  // Custom Game turns on debug mode, which logs every internal battle.debug() call. Those
  // messages are developer diagnostics, not mechanics, so the corpus is recorded without them.
  battle.debugMode = false;
  const inputs = [];
  let error = null;
  try {
    battle.setPlayer('p1', {name: 'p1', team: spec.p1});
    battle.setPlayer('p2', {name: 'p2', team: spec.p2});
    battle.sendUpdates();
    let guard = 0, rejects = 0;
    while (!battle.ended && battle.turn <= MAX_TURNS && guard++ < 5000) {
      let progressed = false;
      for (const side of ['p1', 'p2']) {
        const req = latest[side];
        if (!req || req.wait || battle.getSide(side).isChoiceDone()) continue;
        const choice = randomChoice(req, rng);
        const ok = battle.choose(side, choice);
        inputs.push([side, choice, ok ? 1 : 0]);
        if (!ok) { battle.sendUpdates(); if (++rejects > 50) throw new Error('too many rejected choices: ' + choice); }
        progressed = true;
        battle.sendUpdates();
        if (battle.ended) break;
      }
      if (!progressed) break;
    }
  } catch (e) {
    error = String(e && e.stack || e).split('\n').slice(0, 4).join(' | ');
  }
  return {id: i, source: SOURCE, ...spec, inputs, ended: battle.ended, winner: battle.winner, turns: battle.turn,
    log: battle.log, requests, error};
}

for (let i = START; i < START + N; i++) process.stdout.write(JSON.stringify(play(i)) + '\n');
