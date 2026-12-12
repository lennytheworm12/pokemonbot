// node /tmp/jsss.mjs corpus id turn -> print speedSort tie groups (effects) during that turn
import fs from 'node:fs';
import {createRequire} from 'node:module';
const require = createRequire('/home/claude/pokemonbot/engine/diff/package.json');
const {Battle} = require('@pkmn/sim');
const [,, file, id, turn] = process.argv;
const rec = fs.readFileSync(file,'utf8').split('\n').filter(Boolean).map(JSON.parse).find(r => r.id == id);
const b = new Battle({formatid: rec.format, seed: rec.seed, send: () => {}});
const orig = b.speedSort.bind(b);
b.speedSort = function(list, cmp) {
  if (b.turn == +turn && list.length > 1) {
    const st = new Error().stack.split('\n').slice(2,4).map(x=>x.trim().split(' ')[1]).join('<');
    console.error('SS', st, list.map(h => `${h.effect?.id||h.id||h.choice||'?'}@${h.effectHolder?.toString?.()||''} o${h.order} p${h.priority} s${h.speed} sub${h.subOrder} eo${h.effectOrder}`).join(' | '));
  }
  return orig(list, cmp);
};
b.setPlayer('p1', {name: 'p1', team: rec.p1}); b.setPlayer('p2', {name: 'p2', team: rec.p2});
for (const [side, choice] of rec.inputs) b.choose(side, choice);
