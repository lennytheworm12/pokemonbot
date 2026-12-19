// Illusion (Zoroark) and Transform (Ditto) in replays: see src/illusion.mjs and src/replay.mjs.
// Run with `node --test sim/test/` (pytest runs them too).
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

import {validateTeam} from '../src/host.mjs';
import {cleanLog, convertReplay} from '../src/replay.mjs';
import {resolveIllusion} from '../src/illusion.mjs';
import {compare, loadTeams, playLogged} from '../scripts/check_replay.mjs';

const TEAMS = loadTeams();
const fixture = name => {
  const {packed, errors} = validateTeam('gen9ou', readFileSync(new URL(`./fixtures/${name}.txt`, import.meta.url), 'utf8'));
  if (!packed) throw new Error(errors.join('; '));
  return packed;
};

/** Plays games with `team` on alternating sides; returns label/party-order accuracy. */
function roundTrip(team, games, seed) {
  const tot = {right: 0, wrong: 0, orderOk: 0, replaced: 0, disguised: 0, contradictions: 0};
  for (let i = 0; i < games; i++) {
    const other = TEAMS[i % TEAMS.length];
    const mine = i % 2 ? 'p2' : 'p1';
    const {log, made} = mine === 'p1' ? playLogged(team, other, seed + i) : playLogged(other, team, seed + i);
    if (log.includes('\n|replace|')) tot.replaced++;
    const conv = convertReplay(log, {features: i === 0, belief: i === 0});
    tot.disguised += conv.stats.illusion?.disguised || 0;
    tot.contradictions += conv.stats.illusion?.contradictions || 0;
    for (const side of ['p1', 'p2']) {
      // The lead (turn 0) is chosen at team preview; the round trip always leads slot 1.
      const c = compare(made[side], conv.sides[side].steps.filter(st => st.turn > 0));
      tot.right += c.right;
      tot.wrong += c.wrong.length;
      tot.orderOk += c.orderOk;
    }
  }
  return tot;
}

test('Zoroark games convert: disguised switch-ins are credited to Zoroark', () => {
  for (const [name, seed] of [['zoroark_specs', 5000], ['zoroark_boots', 6000]]) {
    const t = roundTrip(fixture(name), 12, seed);
    const n = t.right + t.wrong;
    assert.ok(t.replaced > 0 && t.disguised > 0, `${name}: no disguise exercised`);
    assert.ok(t.wrong <= 0.005 * n, `${name}: ${t.wrong} wrong labels of ${n}`);
    // zoroark_boots always leads Zoroark, the hardest case (a lead disguise shows nothing until
    // later), so a wrong guess there leaves the party order off for a stretch.
    assert.ok(t.orderOk >= 0.93 * n, `${name}: party order right on ${t.orderOk} of ${n} steps`);
  }
});

test('Ditto (Imposter) games convert, with the transformed moves as the move choices', () => {
  const t = roundTrip(fixture('ditto_scarf'), 12, 7000);
  const n = t.right + t.wrong;
  assert.ok(t.wrong <= 0.005 * n, `${t.wrong} wrong labels of ${n}`);
});

// A hand-written battle: p1's Zoroark-Hisui leads disguised as Slowking-Galar (its last party
// slot), uses Bitter Malice (Slowking-Galar can't learn it) and switches out undiscovered; later
// it comes back as Slowking again and a hit breaks the disguise.
const LOG = `|player|p1|alice|1|
|player|p2|bob|2|
|teamsize|p1|6
|teamsize|p2|6
|gen|9
|tier|[Gen 9] OU
|gametype|singles
|clearpoke
|poke|p1|Zoroark-Hisui, M|
|poke|p1|Great Tusk|
|poke|p1|Gholdengo|
|poke|p1|Kingambit, M|
|poke|p1|Dragonite, M|
|poke|p1|Slowking-Galar, M|
|poke|p2|Great Tusk|
|poke|p2|Gholdengo|
|poke|p2|Kingambit, M|
|poke|p2|Dragonite, M|
|poke|p2|Corviknight, M|
|poke|p2|Clefable, F|
|teampreview
|start
|switch|p1a: Slowking|Slowking-Galar, M|100/100
|switch|p2a: Corviknight|Corviknight, M|100/100
|turn|1
|move|p1a: Slowking|Bitter Malice|p2a: Corviknight
|-damage|p2a: Corviknight|80/100
|move|p2a: Corviknight|Roost|p2a: Corviknight
|-heal|p2a: Corviknight|100/100
|turn|2
|switch|p1a: Great Tusk|Great Tusk|100/100
|move|p2a: Corviknight|Body Press|p1a: Great Tusk
|-damage|p1a: Great Tusk|70/100
|turn|3
|switch|p1a: Slowking|Slowking-Galar, M|100/100
|move|p2a: Corviknight|Brave Bird|p1a: Slowking
|-damage|p1a: Slowking|40/100
|replace|p1a: Zoroark|Zoroark-Hisui, M
|-end|p1a: Zoroark|Illusion
|turn|4
|move|p1a: Zoroark|Hyper Voice|p2a: Corviknight
|-damage|p2a: Corviknight|60/100
|move|p2a: Corviknight|Brave Bird|p1a: Zoroark
|-damage|p1a: Zoroark|0 fnt
|faint|p1a: Zoroark
|upkeep
|switch|p1a: Slowking|Slowking-Galar, M|100/100
|turn|5
|-message|alice forfeited.
|win|bob
`;

test('disguises are resolved from the whole log: renamed for their owner, kept for the opponent', () => {
  const lines = cleanLog(LOG);
  const res = resolveIllusion(lines);
  assert.equal(res.stats.contradictions, 0);
  const at = text => lines.findIndex(l => l.startsWith(text));
  const lead = at('|switch|p1a: Slowking');
  const malice = at('|move|p1a: Slowking|Bitter Malice');
  const second = lines.indexOf('|switch|p1a: Slowking|Slowking-Galar, M|100/100', lead + 1);
  const replace = at('|replace|');
  const last = lines.lastIndexOf('|switch|p1a: Slowking|Slowking-Galar, M|100/100');
  // The unbroken lead disguise (Bitter Malice gives it away) and the broken one are Zoroark.
  assert.equal(res.truth[lead], '|switch|p1a: Zoroark|Zoroark-Hisui, M|100/100');
  assert.equal(res.truth[malice], '|move|p1a: Zoroark|Bitter Malice|p2a: Corviknight');
  assert.equal(res.truth[second], '|switch|p1a: Zoroark|Zoroark-Hisui, M|100/100');
  assert.equal(res.truth[replace], null);
  // After Zoroark faints, the real Slowking comes in.
  assert.equal(res.truth[last], lines[last]);
  // The owner's log is resolved; the opponent's keeps what they saw.
  assert.equal(res.own.p1[malice], res.truth[malice]);
  assert.equal(res.own.p2[malice], lines[malice]);
  assert.equal(res.own.p2[replace], lines[replace]);

  const conv = convertReplay(LOG, {features: true, belief: true});
  const zoro = conv.sides.p1.team.find(t => t.species === 'Zoroark-Hisui');
  const slowking = conv.sides.p1.team.find(t => t.species === 'Slowking-Galar');
  assert.ok(zoro.moves.includes('Bitter Malice') || zoro.moves.map(m => m.toLowerCase().replace(/\W/g, '')).includes('bittermalice'));
  assert.ok(!slowking.moves.map(m => m.toLowerCase().replace(/\W/g, '')).includes('bittermalice'));
  // p1's turn-1 choice is Zoroark's Bitter Malice, from a request with Zoroark active.
  const t1 = conv.sides.p1.steps.find(st => st.turn === 1 && st.kind === 'move');
  const active = t1.obs.request.side.pokemon[0];
  assert.match(active.details, /^Zoroark-Hisui/);
  assert.equal(t1.obs.request.active[0].moves[t1.action].id, 'bittermalice');
  // p2 saw a Slowking-Galar on turn 1.
  const p2t1 = conv.sides.p2.steps.find(st => st.turn === 1 && st.kind === 'move');
  assert.ok(p2t1.obs.opp.team.some(m => m.species === 'Slowking-Galar' && m.active));
});

test('battles without an Illusion user are untouched', () => {
  assert.equal(resolveIllusion(cleanLog(playLogged(TEAMS[0], TEAMS[1], 3).log)), null);
});
