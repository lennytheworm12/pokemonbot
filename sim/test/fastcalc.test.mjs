// The Rust/WebAssembly calc against @smogon/calc on random matchups (a short run of
// scripts/check_fastcalc.mjs; run it with --n 1000000 after changing calc/).
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
import * as fastcalc from '../src/fastcalc.mjs';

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
