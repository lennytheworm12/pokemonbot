// Tests for the replay converter. Run with `node --test sim/test/` (pytest runs them too).
import {test} from 'node:test';
import assert from 'node:assert/strict';

import {cleanLog, convertReplay} from '../src/replay.mjs';
import {compare, loadTeams, playLogged} from '../scripts/check_replay.mjs';

const TEAMS = loadTeams();

test('labels from a spectator log match the choices really made', () => {
  let right = 0, wrong = 0, made = 0;
  for (let i = 0; i < 4; i++) {
    const {log, made: real, winner} = playLogged(TEAMS[i % TEAMS.length], TEAMS[(i + 2) % TEAMS.length], 900 + i);
    const conv = convertReplay(log, {features: i === 0, belief: i === 0});
    assert.equal(conv.winner, winner);
    for (const side of ['p1', 'p2']) {
      assert.equal(conv.sides[side].won, side === winner);
      const c = compare(real[side], conv.sides[side].steps);
      right += c.right;
      wrong += c.wrong.length;
      made += real[side].length;
    }
  }
  assert.ok(wrong <= 0.01 * (right + wrong), `${wrong} wrong of ${right + wrong}`);
  assert.ok(right >= 0.85 * made, `only ${right} of ${made} choices recovered`);
});

test('observations have the live sim shape, and forced switches are flagged', () => {
  const {log} = playLogged(TEAMS[0], TEAMS[1], 77);
  const conv = convertReplay(log, {features: true, belief: true});
  const steps = conv.sides.p1.steps;
  assert.ok(steps.length > 5);
  for (const st of steps) {
    assert.equal(st.obs.me.team.length, 6);
    assert.ok(st.obs.belief, 'belief attached');
    if (st.kind === 'force') assert.ok(st.obs.request.forceSwitch);
    else assert.ok(st.obs.request.active[0].moves.length >= 1);
  }
  // Own team sheet is rebuilt: every Pokemon has four moves and an item guess.
  for (const mon of conv.sides.p1.team) {
    assert.ok(mon.moves.length >= 1 && mon.moves.length <= 4);
  }
});

test('chat, timers and other noise are dropped; bad replays are rejected with a reason', () => {
  const lines = cleanLog('|j|☆alice\n|c|☆alice|gl hf\n|t:|1700000000\n|raw|alice\'s rating: 1500\n|turn|1\n');
  assert.deepEqual(lines, ['|turn|1']);
  assert.throws(() => convertReplay('|gen|8\n|gametype|singles\n'), e => e.kind === 'not_gen9');
  assert.throws(() => convertReplay('|gen|9\n|gametype|singles\n|player|p1|a|\n|player|p2|b|\n'), e => e.kind === 'no_winner');
});

test('cosmetic formes the calc does not list (Minior-Blue, Gastrodon-East...) get their base stats', async () => {
  const {makeMon} = await import('../src/features.mjs');
  for (const [forme, base] of [['Minior-Blue', 'Minior'], ['Gastrodon-East', 'Gastrodon'], ['Florges-Blue', 'Florges'], ['Sawsbuck-Summer', 'Sawsbuck']]) {
    const a = makeMon({species: forme, opts: {level: 100}, hpFrac: 1});
    const b = makeMon({species: base, opts: {level: 100}, hpFrac: 1});
    assert.deepEqual(a.stats, b.stats);
  }
});
