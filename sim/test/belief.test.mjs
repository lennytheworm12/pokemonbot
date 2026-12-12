// Tests for the belief model. Run with `node --test sim/test/` (pytest runs them too).
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {Teams} from '@pkmn/sim';
import {Dex} from '@pkmn/dex';

import {
  coherence, drawParticles, effectiveSpeed, foeCalcSpec, likelihood, monKey, priorFor, priorKey, priorityOf, priors,
} from '../src/belief.mjs';
import {BattleHost, validateTeam} from '../src/host.mjs';
import {makeMon} from '../src/features.mjs';

const id = s => s.toLowerCase().replace(/[^a-z0-9]/g, '');
const EVS0 = {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0};

test('usage stats parse into sane priors', () => {
  const p = priors();
  assert.ok(p.size > 50);
  const tusk = p.get('Great Tusk');
  assert.ok(tusk.usage > 0.1);
  assert.ok(tusk.moves.find(([m]) => m === 'headlongrush')[1] > 0.8);
  for (const s of tusk.spreads) {
    assert.ok(Dex.natures.get(s.nature).exists, s.nature);
    assert.ok(Object.values(s.evs).reduce((a, b) => a + b, 0) <= 510);
  }
  const itemMass = tusk.items.reduce((a, [, x]) => a + x, 0);
  assert.ok(itemMass > 0.9 && itemMass <= 1.001, String(itemMass));
});

test('battle-only formes use their base forme\'s stats', () => {
  assert.equal(priorKey('Ogerpon-Wellspring-Tera'), 'Ogerpon-Wellspring');
  assert.equal(priorKey('Landorus-Therian'), 'Landorus-Therian');
  assert.equal(priorFor('Pikachu').generic, true); // not in OU stats: generic fallback
});

test('particles keep revealed facts and are reproducible', () => {
  const hard = {moves: ['suckerpunch'], item: 'leftovers', ability: '', tera: ''};
  const a = drawParticles('Kingambit', hard, 64);
  const b = drawParticles('Kingambit', hard, 64);
  assert.deepEqual(a, b);
  for (const s of a) {
    assert.ok(s.moves.includes('suckerpunch'));
    assert.equal(s.item, 'leftovers');
    assert.equal(new Set(s.moves).size, s.moves.length);
    assert.ok(s.moves.length <= 4);
  }
});

test('incoherent combinations are down-weighted', () => {
  const base = {ability: 'goodasgold', tera: 'Fairy', nature: 'Timid', evs: {...EVS0, spa: 252, spe: 252}};
  const specs = coherence({...base, item: 'choicespecs', moves: ['shadowball', 'makeitrain', 'trick', 'focusblast']});
  const statusSpecs = coherence({...base, item: 'choicespecs', moves: ['shadowball', 'nastyplot', 'recover', 'thunderwave']});
  assert.equal(specs, 1);
  assert.ok(statusSpecs < 0.01);
});

// One Kingambit hit on our Gholdengo (`lost` is filled in by the test).
function hitByObs() {
  const foe = {species: 'Kingambit', level: 100, boosts: {}, status: '', hp: 100, maxhp: 100, tera: '', item: '', itemGone: false, volatiles: []};
  const own = {species: 'Gholdengo', opts: {level: 100, nature: 'Timid', evs: {...EVS0, spa: 252, spe: 252}, ability: 'Good as Gold'}, hpFrac: 1};
  return {kind: 'hit_by', move: 'kowtowcleave', attackStat: 'atk', foe, own, field: {attackerSide: {}, defenderSide: {}}, ko: false};
}

test('damage taken favours the attacker spread that explains it', async () => {
  const {calculate, Move, Field} = await import('@smogon/calc');
  const {GEN} = await import('../src/features.mjs');
  const banded = {moves: ['kowtowcleave'], item: 'blackglasses', ability: 'supremeoverlord', tera: 'Dark', nature: 'Adamant', evs: {...EVS0, hp: 4, atk: 252, spe: 252}};
  const bulky = {...banded, nature: 'Careful', evs: {...EVS0, hp: 252, def: 4, spd: 252}};
  const obs = hitByObs();
  const r = calculate(GEN, makeMon(foeCalcSpec(obs.foe, banded)), makeMon(obs.own), new Move(GEN, 'Kowtow Cleave'), new Field(obs.field));
  obs.lost = r.damage[8];
  // One roll matches out of 16, against the 3% floor for a set that can't explain it.
  assert.ok(likelihood({...obs}, banded) > 2.5 * likelihood({...obs}, bulky));
});

test('turn order separates Choice Scarf from no Scarf', () => {
  const foe = {species: 'Gholdengo', level: 100, boosts: {}, status: '', hp: 100, maxhp: 100, tera: '', item: '', itemGone: false, volatiles: []};
  const field = {trickRoom: false, meTailwind: false, foeTailwind: false};
  const timid = {moves: ['shadowball'], ability: 'goodasgold', tera: 'Fairy', nature: 'Timid', evs: {...EVS0, spa: 252, spe: 252}};
  const scarf = {...timid, item: 'choicescarf'};
  const boots = {...timid, item: 'heavydutyboots'};
  // Gholdengo moved first against a 350-Speed Pokemon: max-Speed Timid Gholdengo is 293.
  const obs = {kind: 'order', foe, foeMove: 'shadowball', ownSpe: 350, ownPri: 0, field, foeFirst: true};
  assert.ok(likelihood({...obs}, scarf) > 10 * likelihood({...obs}, boots));
  // A +1 priority move beats Speed: no information.
  const prio = {...obs, ownPri: 1, foeFirst: false};
  assert.equal(likelihood({...prio}, scarf), likelihood({...prio}, boots));
});

test('negative item evidence spares abilities that explain it', () => {
  const obs = {kind: 'not_item', items: ['lifeorb'], unlessAbility: ['magicguard']};
  assert.ok(likelihood(obs, {item: 'lifeorb', ability: 'pressure'}) < 0.1);
  assert.equal(likelihood(obs, {item: 'lifeorb', ability: 'magicguard'}), 1);
  assert.equal(likelihood(obs, {item: 'leftovers', ability: 'pressure'}), 1);
});

// --- end to end: the evidence collected in real battles must agree with the real sets ---

const DIR = new URL('../../teams/gen9ou/', import.meta.url);
const NAMES = ['ours_balance', 'opp_balance', 'opp_bulky_offense', 'opp_hyper_offense', 'opp_stall'];

function truthOf(packed) {
  const out = {};
  for (const s of Teams.unpack(packed)) {
    out[Dex.species.get(s.species).baseSpecies] = {
      moves: s.moves.map(id), item: id(s.item), ability: id(s.ability), tera: s.teraType,
      nature: s.nature || 'Serious', evs: {...EVS0, ...s.evs}, ivs: s.ivs,
    };
  }
  return out;
}

function playOut(host, battleId, first) {
  let r = first;
  for (let n = 0; !r.ended && n < 300; n++) {
    const choices = {};
    for (const d of r.decisions) {
      const req = d.obs.request;
      if (req.teamPreview) choices[d.side] = 'default';
      else if (req.forceSwitch) {
        const i = req.side.pokemon.findIndex((p, j) => j > 0 && !p.condition.endsWith('fnt'));
        choices[d.side] = `switch ${i + 1}`;
      } else {
        const ms = req.active[0].moves.map((m, i) => [m, i]).filter(([m]) => !m.disabled);
        choices[d.side] = `move ${ms[(n * 7 + d.side.length) % ms.length][1] + 1}`;
      }
    }
    r = host.step(battleId, choices);
  }
  return r;
}

test('in real battles, nearly all evidence is consistent with the true sets', () => {
  const packed = Object.fromEntries(NAMES.map(n => [n, validateTeam('gen9ou', readFileSync(new URL(n + '.txt', DIR), 'utf8')).packed]));
  let total = 0;
  let inconsistent = 0;
  const kinds = new Set();
  for (let g = 0; g < 8; g++) {
    const a = NAMES[g % 5], b = NAMES[(g * 3 + 1) % 5];
    const host = new BattleHost();
    const first = host.start({id: g, format: 'gen9ou', seed: `sodium,${(g * 7919 + 1).toString(16).padStart(32, '0')}`, p1: packed[a], p2: packed[b], belief: true});
    const hosted = host.battles.get(g);
    const truth = {p1: truthOf(packed[b]), p2: truthOf(packed[a])};
    playOut(host, g, first);
    for (const side of ['p1', 'p2']) {
      for (const [key, mb] of hosted.beliefs[side].mons) {
        const t = truth[side][key.split(':')[1]];
        assert.ok(t, key);
        for (const o of mb.obs) {
          total++;
          kinds.add(o.kind);
          const floor = o.kind === 'hit' || o.kind === 'hit_by' ? 0.0301 : 0.0501;
          if (likelihood(o, t) <= floor) inconsistent++;
        }
      }
    }
  }
  assert.ok(total > 300, `only ${total} observations`);
  for (const k of ['hit', 'hit_by', 'order', 'not_item']) assert.ok(kinds.has(k), k);
  assert.ok(inconsistent / total < 0.03, `${inconsistent}/${total} observations contradict the true set`);
});

test('mons are keyed the same at team preview and on the field', () => {
  const p = {speciesForme: 'Ogerpon-Wellspring-Tera', side: {n: 1}};
  assert.equal(monKey(p), 'p2:Ogerpon');
});

test('weather and terrain speed abilities use the client\'s names', async () => {
  // What the features receive: @pkmn/client's field after Showdown's protocol lines.
  const {Battle} = await import('@pkmn/client');
  const {Generations} = await import('@pkmn/data');
  const b = new Battle(new Generations(Dex));
  b.add('|-weather|RainDance');
  b.add('|-fieldstart|move: Electric Terrain');
  assert.equal(b.field.weather, 'Rain');
  assert.equal(b.field.terrain, 'Electric');

  const mon = {boosts: {}, volatiles: [], status: ''};
  const at = (weather, terrain) => ({weather, terrain});
  const cases = [
    ['swiftswim', at('Rain'), '', 200], ['swiftswim', at('Heavy Rain'), '', 200],
    ['swiftswim', at('Rain'), 'utilityumbrella', 100], ['swiftswim', at('Sun'), '', 100],
    ['chlorophyll', at('Sun'), '', 200], ['chlorophyll', at('Harsh Sunshine'), '', 200],
    ['chlorophyll', at('Sun'), 'utilityumbrella', 100],
    ['sandrush', at('Sand'), '', 200], ['sandrush', at('Sand'), 'utilityumbrella', 200],
    ['slushrush', at('Snow'), '', 200], ['slushrush', at('Rain'), '', 100],
    ['surgesurfer', at(undefined, 'Electric'), '', 200], ['surgesurfer', at(undefined, 'Grassy'), '', 100],
    ['intimidate', at('Rain', 'Electric'), '', 100],
  ];
  for (const [ability, field, item, want] of cases) {
    assert.equal(effectiveSpeed(100, mon, item, ability, field, false), want, `${ability} ${JSON.stringify(field)} ${item}`);
  }
  const foe = {hp: 100, maxhp: 100};
  assert.equal(priorityOf('grassyglide', foe, 'grassysurge', at(undefined, 'Grassy')), 1);
  assert.equal(priorityOf('grassyglide', foe, 'grassysurge', at(undefined, 'Electric')), 0);
});
