import fs from 'node:fs';
import {createRequire} from 'node:module';
const require = createRequire('/home/claude/pokemonbot/engine/diff/package.json');
const {Battle} = require('@pkmn/sim');
const [,, file, id, turn] = process.argv;
const rec = fs.readFileSync(file,'utf8').split('\n').filter(Boolean).map(JSON.parse).find(r => r.id == id);
const b = new Battle({formatid: rec.format, seed: rec.seed, send: () => {}});
const orig = b.runAction.bind(b);
b.runAction = function(a) {
  if (b.turn == +turn) console.error('RUN', a.choice, a.pokemon?.toString()||'', '| queue:', b.queue.list.map(x=>x.choice+':'+(x.pokemon?.toString()||'')+':o'+x.order+':p'+x.priority+':s'+x.speed).join(', '));
  return orig(a);
};
b.setPlayer('p1', {name: 'p1', team: rec.p1}); b.setPlayer('p2', {name: 'p2', team: rec.p2});
for (const [side, choice] of rec.inputs) b.choose(side, choice);
