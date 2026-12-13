// The client view must track our own Pokemon through Terastallization (see src/clientfix.mjs).
import {test} from 'node:test';
import assert from 'node:assert/strict';

import {BattleHost} from '../src/host.mjs';
import {loadTeams} from '../scripts/check_replay.mjs';

const TEAMS = loadTeams();

test('own boosts and Tera survive requests and switches after Terastallizing; Tera survives fainting', () => {
  let checked = 0, teraChecked = 0, faintedTera = 0;
  for (let g = 0; g < 6; g++) {
    const host = new BattleHost();
    let res = host.start({id: 1, format: 'gen9ou', seed: 'sodium,' + String(g + 1).padStart(32, '0'),
      p1: TEAMS[g % TEAMS.length], p2: TEAMS[(g + 2) % TEAMS.length]});
    const b = host.battles.get(1);
    const teraOfFoe = {p1: new Map(), p2: new Map()};
    for (let n = 0; !res.ended && n < 300; n++) {
      const choices = {};
      for (const d of res.decisions) {
        const req = d.obs.request;
        if (req.teamPreview || req.forceSwitch) { choices[d.side] = 'default'; continue; }
        const truth = b.sim[d.side].active[0];
        const mine = d.obs.me.team.find(m => m.active);
        const tb = Object.entries(truth.boosts).filter(([, v]) => v).sort();
        assert.deepEqual(Object.entries(mine.boosts).sort(), tb, `game ${g} turn ${d.obs.turn} ${d.side}`);
        checked++;
        if (truth.terastallized) {
          assert.equal(mine.tera, truth.terastallized);
          if (truth.terastallized !== 'Stellar') assert.deepEqual(mine.types, [truth.terastallized]);
          teraChecked++;
        }
        // The opponent's Tera stays known after that Pokemon faints.
        const foe = d.side === 'p1' ? 'p2' : 'p1';
        for (const p of b.sim[foe].pokemon) {
          if (p.terastallized) teraOfFoe[foe].set(p.species.name, p.terastallized);
          if (!p.fainted || !teraOfFoe[foe].has(p.species.name)) continue;
          const seen = d.obs.opp.team.find(m => m.fainted && m.species === p.species.name);
          if (seen) { assert.equal(seen.tera, teraOfFoe[foe].get(p.species.name)); faintedTera++; }
        }
        const mi = req.active[0].moves.findIndex(m => !m.disabled) + 1 || 1;
        choices[d.side] = `move ${mi}` + (req.active[0].canTerastallize ? ' terastallize' : '');
      }
      res = host.step(1, choices);
    }
  }
  assert.ok(checked > 200 && teraChecked > 50 && faintedTera > 5, JSON.stringify({checked, teraChecked, faintedTera}));
});
