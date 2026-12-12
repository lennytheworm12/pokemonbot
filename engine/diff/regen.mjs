// Rebuilds full corpus records (log + requests) from slim ones by replaying their inputs in @pkmn/sim.
// Slim records keep only {id, source, format, seed, p1, p2, inputs, note}, so regression cases stay small.
//
//   node engine/diff/regen.mjs engine/diff/regression/cases.jsonl > /tmp/regress.jsonl
//   cargo run --release --example replay_corpus -- /tmp/regress.jsonl v
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(HERE, 'package.json'));
const {Battle} = require('@pkmn/sim');

for (const line of fs.readFileSync(process.argv[2], 'utf8').split('\n')) {
  if (!line.trim()) continue;
  const rec = JSON.parse(line);
  const requests = [];
  const battle = new Battle({formatid: rec.format, seed: rec.seed, send: (type, data) => {
    if (type !== 'sideupdate') return;
    const nl = data.indexOf('\n');
    const l = data.slice(nl + 1);
    if (l.startsWith('|request|')) requests.push([data.slice(0, nl), l.slice(9)]);
  }});
  battle.debugMode = false;
  battle.setPlayer('p1', {name: 'p1', team: rec.p1});
  battle.setPlayer('p2', {name: 'p2', team: rec.p2});
  battle.sendUpdates();
  for (const [side, choice] of rec.inputs) { battle.choose(side, choice); battle.sendUpdates(); }
  process.stdout.write(JSON.stringify({...rec, ended: battle.ended, winner: battle.winner, turns: battle.turn,
    log: battle.log, requests, error: null}) + '\n');
}
