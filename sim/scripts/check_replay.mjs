// Round-trip check of the replay converter: play battles in our own sim with random-but-sane
// choices, keep the spectator log (what a public replay holds), convert it, and compare the
// converter's labels with the choices that were really made.
//
//   node sim/scripts/check_replay.mjs [battles=20] [seed=1]
//
// Reports how many real choices got a label, how many labels are right, and the mismatches.
import {readFileSync, readdirSync} from 'node:fs';
import {fileURLToPath} from 'node:url';

import {BattleHost, validateTeam} from '../src/host.mjs';
import {convertReplay} from '../src/replay.mjs';

const TEAMS_DIR = fileURLToPath(new URL('../../teams/gen9ou/', import.meta.url));

export function loadTeams() {
  return readdirSync(TEAMS_DIR).filter(f => f.endsWith('.txt')).sort().map(f => {
    const {packed, errors} = validateTeam('gen9ou', readFileSync(TEAMS_DIR + f, 'utf8'));
    if (!packed) throw new Error(`${f}: ${errors.join('; ')}`);
    return packed;
  });
}

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const fainted = p => p.condition.endsWith(' fnt') || p.condition.startsWith('0');

/** A random legal choice, biased to moves so battles end, plus what it means. */
function choose(req, r) {
  const party = req.side.pokemon;
  const switches = [];
  for (let pos = 1; pos < party.length; pos++) if (!party[pos].active && !fainted(party[pos])) switches.push(pos);
  if (req.forceSwitch) {
    const pos = switches[Math.floor(r() * switches.length)];
    return {choice: `switch ${pos + 1}`, meaning: {switchTo: party[pos].details.split(',')[0]}};
  }
  const a = req.active[0];
  const moves = a.moves.map((m, i) => ({m, i})).filter(({m}) => !m.disabled && (m.pp > 0 || m.id === 'struggle'));
  const trapped = a.trapped || a.maybeTrapped;
  if ((r() < 0.2 && switches.length && !trapped) || !moves.length) {
    const pos = switches[Math.floor(r() * switches.length)];
    return {choice: `switch ${pos + 1}`, meaning: {switchTo: party[pos].details.split(',')[0]}};
  }
  const {m, i} = moves[Math.floor(r() * moves.length)];
  const tera = !!a.canTerastallize && r() < 0.15;
  return {choice: `move ${i + 1}${tera ? ' terastallize' : ''}`, meaning: {move: m.id, tera}};
}

/** Plays one battle; returns the spectator log and every choice made, in order per side. */
export function playLogged(p1, p2, seed) {
  const host = new BattleHost();
  const r = rng(seed);
  let res = host.start({id: 1, format: 'gen9ou', seed: 'sodium,' + seed.toString(16).padStart(32, '0'), p1, p2, keepLog: true});
  const made = {p1: [], p2: []};
  for (let guard = 0; !res.ended && guard < 2000; guard++) {
    const choices = {};
    for (const d of res.decisions) {
      const req = d.obs.request;
      if (req.teamPreview) {
        choices[d.side] = 'default';
        continue;
      }
      const c = choose(req, r);
      choices[d.side] = c.choice;
      made[d.side].push({turn: d.obs.turn, force: !!req.forceSwitch, ...c.meaning, obs: d.obs});
    }
    res = host.step(1, choices);
  }
  return {log: res.log, made, winner: res.winner};
}

/** What a converted step's action means, in the same terms as `made`. */
export function meaningOf(step) {
  const req = step.obs.request;
  const a = step.action;
  if (a >= 8) return {switchTo: req.side.pokemon[a - 7].details.split(',')[0]};
  return {move: req.active[0].moves[a % 4].id, tera: a >= 4};
}

export function compare(made, steps) {
  // Each labelled step corresponds to some real choice of that side at the same turn and kind;
  // walk both lists in order.
  let j = 0;
  const out = {right: 0, wrong: [], missed: 0, orderOk: 0, hpErr: 0, oppOk: 0, mask: 0};
  const labelled = steps.filter(s => s.action >= 0);
  for (const st of labelled) {
    const force = st.kind === 'force';
    while (j < made.length && !(made[j].turn === st.turn && made[j].force === force)) {
      j++;
      out.missed++;
    }
    if (j >= made.length) {
      out.wrong.push({turn: st.turn, got: meaningOf(st), want: null});
      continue;
    }
    const want = made[j++];
    const got = meaningOf(st);
    const same = want.switchTo ? got.switchTo === want.switchTo : (got.move === want.move && got.tera === want.tera);
    if (same) out.right++;
    else out.wrong.push({turn: st.turn, kind: st.kind, got, want: {switchTo: want.switchTo, move: want.move, tera: want.tera}});
    // How close the rebuilt observation is to the real one.
    const sp = o => o.me.team.map(m => m.species.split('-')[0]).join(',');
    if (sp(st.obs) === sp(want.obs)) out.orderOk++;
    out.hpErr += st.obs.me.team.reduce((a, m, i) => a + Math.abs(m.hp - (want.obs.me.team[i]?.hp ?? m.hp)), 0) / 6;
    const opp = o => JSON.stringify(o.opp.team.map(m => [m.species, Math.round(m.hp * 100), m.moves, m.item, m.status]));
    if (opp(st.obs) === opp(want.obs)) out.oppOk++;
  }
  out.missed += made.length - j;
  return out;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const n = Number(process.argv[2] || 20);
  const seed0 = Number(process.argv[3] || 1);
  const teams = loadTeams();
  const total = {right: 0, wrong: 0, missed: 0, made: 0, errors: 0, orderOk: 0, hpErr: 0, oppOk: 0};
  const t0 = performance.now();
  let steps = 0;
  for (let i = 0; i < n; i++) {
    const p1 = teams[i % teams.length];
    const p2 = teams[(i + 1 + Math.floor(i / teams.length)) % teams.length];
    const {log, made} = playLogged(p1, p2, seed0 * 1000 + i);
    let conv;
    try {
      conv = convertReplay(log, {features: true, belief: true});
    } catch (e) {
      total.errors++;
      console.log(`battle ${i}: ${e.kind || ''} ${e.message}`);
      if (!e.kind) console.log(e.stack);
      continue;
    }
    for (const side of ['p1', 'p2']) {
      const c = compare(made[side], conv.sides[side].steps);
      steps += conv.sides[side].steps.length;
      total.right += c.right;
      total.wrong += c.wrong.length;
      total.missed += c.missed;
      total.orderOk += c.orderOk;
      total.oppOk += c.oppOk;
      total.hpErr += c.hpErr;
      total.made += made[side].length;
      for (const w of c.wrong.slice(0, 3)) console.log(`battle ${i} ${side}:`, JSON.stringify(w));
    }
  }
  const ms = performance.now() - t0;
  const lab = total.right + total.wrong;
  console.log(`party order same ${(total.orderOk / lab * 100).toFixed(1)}%, mean own HP error ${(total.hpErr / lab * 100).toFixed(2)}%, opponent view same ${(total.oppOk / lab * 100).toFixed(1)}%`);
  console.log(JSON.stringify(total), `accuracy ${(total.right / Math.max(1, total.right + total.wrong) * 100).toFixed(1)}%`,
    `coverage ${(total.right / Math.max(1, total.made) * 100).toFixed(1)}%`, `${(ms / steps).toFixed(2)} ms/step (incl. playing)`);
}
