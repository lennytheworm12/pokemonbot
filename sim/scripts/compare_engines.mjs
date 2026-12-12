// Plays the same battles through BattleHost (client views + belief + features, as rollouts use it)
// and prints a hash of everything the host returned, per battle and overall, plus timing.
// Run once per engine and compare:
//   node sim/scripts/compare_engines.mjs --n 500 > /tmp/js.txt
//   POKESIM_ENGINE=native node sim/scripts/compare_engines.mjs --n 500 > /tmp/native.txt
//   diff /tmp/js.txt /tmp/native.txt   (only the timing line should differ)
// Choices are random legal moves from a PRNG seeded per battle, so they only stay in step if
// every request matches.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {PRNG, Teams} from '@pkmn/sim';
import {BattleHost} from '../src/host.mjs';
import {ENGINE} from '../src/native.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).join(' ').split('--').filter(Boolean)
  .map(s => s.trim().split(/\s+/)).map(([k, v]) => [k, v ?? true]));
const N = +(args.n || 100);
const START = +(args.start || 0);
const TEAM_DIR = args.teams || path.join(HERE, '../../teams/gen9ou');
const teams = fs.readdirSync(TEAM_DIR).filter(f => f.endsWith('.txt')).sort()
  .map(f => Teams.pack(Teams.import(fs.readFileSync(path.join(TEAM_DIR, f), 'utf8'))));

function randomChoice(req, rng) {
  const bench = req.side.pokemon.map((p, i) => [p, i]).filter(([p]) => !p.condition.endsWith(' fnt') && !p.active).map(([, i]) => i + 1);
  if (req.teamPreview) {
    const order = req.side.pokemon.map((_, i) => i + 1);
    for (let i = order.length - 1; i > 0; i--) { const j = rng.random(i + 1); [order[i], order[j]] = [order[j], order[i]]; }
    return `team ${order.join('')}`;
  }
  if (req.forceSwitch) return req.forceSwitch.map(f => f && bench.length ? `switch ${bench[rng.random(bench.length)]}` : 'pass').join(', ');
  if (req.active) {
    return req.active.map(a => {
      const moves = a.moves.map((m, i) => [m, i + 1]).filter(([m]) => !m.disabled);
      if (!a.trapped && bench.length && (rng.random(6) === 0 || !moves.length)) return `switch ${bench[rng.random(bench.length)]}`;
      if (!moves.length) return 'move 1';
      const [, idx] = moves[rng.random(moves.length)];
      return `move ${idx}${a.canTerastallize && rng.random(5) === 0 ? ' terastallize' : ''}`;
    }).join(', ');
  }
  return 'default';
}

const host = new BattleHost();
const total = crypto.createHash('sha256');
let decisions = 0, hostMs = 0;
for (let i = START; i < START + N; i++) {
  const rng = new PRNG(`sodium,${(0x5EED0000 + i).toString(16).padStart(64, '0')}`);
  const h = crypto.createHash('sha256');
  const spec = {id: i, format: 'gen9ou', seed: `sodium,${(0xC0FFEE00 + i).toString(16).padStart(64, '0')}`,
    p1: teams[rng.random(teams.length)], p2: teams[rng.random(teams.length)],
    features: true, belief: true, keepLog: true, dedupBelief: true};
  let t0 = performance.now();
  let r = host.start(spec);
  hostMs += performance.now() - t0;
  let steps = 0;
  while (true) {
    const s = JSON.stringify(r).replace(/\|t:\|\d+/g, "|t:|");  // wall-clock timestamps
    if (process.env.DUMP_ID == i) fs.appendFileSync(process.env.DUMP_FILE, s + "\n");
    h.update(s); total.update(s);
    if (r.ended || ++steps > 2000) break;
    const choices = {};
    for (const d of r.decisions) { choices[d.side] = randomChoice(d.obs.request, rng); decisions++; }
    t0 = performance.now();
    r = host.step(i, choices);
    hostMs += performance.now() - t0;
  }
  console.log(`${i} ${r.winner} ${r.turns} ${h.digest('hex').slice(0, 16)}`);
}
console.log(`total ${total.digest('hex')}`);
console.error(`engine=${ENGINE} battles=${N} decisions=${decisions} host_ms=${hostMs.toFixed(0)} per_battle=${(hostMs / N).toFixed(1)}ms`);

