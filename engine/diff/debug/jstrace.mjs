// node /tmp/jstrace.mjs corpus id events  -> replays a corpus battle printing runEvent results
import fs from 'node:fs';
import {createRequire} from 'node:module';
const require = createRequire('/home/claude/pokemonbot/engine/diff/package.json');
const {Battle} = require('@pkmn/sim');
const [,, file, id, evs] = process.argv;
const rec = fs.readFileSync(file,'utf8').split('\n').filter(Boolean).map(JSON.parse).find(r => r.id == id);
const want = new Set(evs.split(','));
const b = new Battle({formatid: rec.format, seed: rec.seed, send: () => {}});
const orig = b.runEvent.bind(b);
b.runEvent = function(eventid, target, source, effect, relayVar, onEffect, fastExit) {
  const before = JSON.stringify(relayVar);
  const r = orig(eventid, target, source, effect, relayVar, onEffect, fastExit);
  if (want.has(eventid) || want.has('*')) console.error(`EV t${b.turn} ${eventid} tgt=${target?.toString?.()} src=${source?.toString?.()} eff=${effect?.id||''} ${before} -> ${JSON.stringify(r)}`);
  return r;
};
b.setPlayer('p1', {name: 'p1', team: rec.p1}); b.setPlayer('p2', {name: 'p2', team: rec.p2});
for (const [side, choice] of rec.inputs) b.choose(side, choice);
