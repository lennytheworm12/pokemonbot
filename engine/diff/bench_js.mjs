// node diff/bench_js.mjs corpus.jsonl -> times @pkmn/sim replaying the same inputs (send collects requests like the Rust bench)
import fs from 'node:fs';
import {createRequire} from 'node:module';
const require = createRequire(import.meta.url);
const {Battle} = require('@pkmn/sim');
const recs = fs.readFileSync(process.argv[2], 'utf8').split('\n').filter(Boolean).map(JSON.parse).filter(r => !r.error);
for (let pass = 0; pass < 2; pass++) { // pass 0 = JIT warm-up
  let tNew = 0, tPlay = 0, dec = 0;
  for (const r of recs) {
    const t0 = performance.now();
    const b = new Battle({formatid: r.format, seed: r.seed, send: () => {}});
    b.setPlayer('p1', {name: 'p1', team: r.p1}); b.setPlayer('p2', {name: 'p2', team: r.p2});
    const t1 = performance.now();
    for (const [side, choice] of r.inputs) { b.choose(side, choice); dec++; }
    const t2 = performance.now();
    tNew += t1 - t0; tPlay += t2 - t1;
  }
  const n = recs.length;
  if (pass) console.log(`js battles ${n} new ${(tNew/n).toFixed(2)} ms play ${(tPlay/n).toFixed(2)} ms total ${((tNew+tPlay)/n).toFixed(2)} ms/battle (${dec} decisions, ${(tPlay*1000/dec).toFixed(1)} us/decision)`);
}
