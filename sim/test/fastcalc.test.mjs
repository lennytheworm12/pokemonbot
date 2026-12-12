// The Rust/WebAssembly calc against @smogon/calc on random matchups (a short run of
// scripts/check_fastcalc.mjs; run it with --n 1000000 after changing calc/).
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
import * as fastcalc from '../src/fastcalc.mjs';
import {calcRange, calcSpecs, speedOf} from '../src/features.mjs';

test('port follows the installed @smogon/calc version', () => {
  const installed = createRequire(import.meta.url)('@smogon/calc/package.json').version;
  assert.equal(fastcalc.portedVersion(), installed);
});

test('same damage as @smogon/calc on 30000 random matchups', () => {
  const script = fileURLToPath(new URL('../scripts/check_fastcalc.mjs', import.meta.url));
  const out = execFileSync(process.execPath, [script, '--n', '30000', '--seed', '11'], {encoding: 'utf8'});
  const summary = JSON.parse(out.trim().split('\n').pop());
  assert.equal(summary.fails, 0, out);
});

test('calcs stay right when the spec table fills up and is dropped', () => {
  // Long rollouts register more specs than the table holds. The drop used to be able to fall
  // between the defender's and the attacker's lookup, leaving a dead handle ("bad handle").
  let n = 0;
  const spec = species => {
    const i = n++;
    return {species, opts: {level: 100, nature: 'Serious', boosts: {}, status: '',
      evs: {hp: i % 253, atk: Math.floor(i / 253) % 253, def: Math.floor(i / 64009)}}, hpFrac: 1};
  };
  const field = {attackerSide: {}, defenderSide: {}};
  const same = (att, def) => {
    const {r, def: mon} = calcSpecs(att, def, 'Earthquake', field);
    assert.deepEqual(calcRange(att, def, 'Earthquake', field), [...r.range(), mon.maxHP()]);
  };
  // An odd count, so the 100,000th spec is the attacker of a pair; then enough pairs to go past it.
  for (let i = 0; i < 99_901; i++) speedOf(spec('Garchomp'));
  for (let i = 0; i < 150; i++) same(spec('Great Tusk'), spec('Gholdengo'));
});
