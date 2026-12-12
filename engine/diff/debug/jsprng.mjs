// node /tmp/jsprng.mjs corpus id -> prints each prng.random call (and log length) to stderr
import fs from 'node:fs';
import {createRequire} from 'node:module';
const require = createRequire('/home/claude/pokemonbot/engine/diff/package.json');
const {Battle} = require('@pkmn/sim');
const [,, file, id] = process.argv;
const rec = fs.readFileSync(file,'utf8').split('\n').filter(Boolean).map(JSON.parse).find(r => r.id == id);
const b = new Battle({formatid: rec.format, seed: rec.seed, send: () => {}});
b.debugMode = false;
const pr = b.prng; const orig = pr.random.bind(pr);
pr.random = (f, t) => { const v = orig(f, t); const st = new Error().stack.split('\n').slice(2,+(process.env.DEPTH||5)).map(x=>x.trim().split(' ')[1]).join('<'); console.error(`R ${f===undefined?'None':'Some('+f+')'} ${t===undefined?'None':'Some('+t+')'} -> ${v}  #L${b.log.length} t${b.turn} ${st}`); return v; };
b.setPlayer('p1', {name: 'p1', team: rec.p1}); b.setPlayer('p2', {name: 'p2', team: rec.p2});
for (const [side, choice] of rec.inputs) b.choose(side, choice);
