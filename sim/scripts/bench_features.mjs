// Plays seeded battles with random legal choices and records every decision the host emits
// (observation, belief summary and damage features), to time the features path and to check
// that two versions of sim/src produce byte-identical output.
//
//   node sim/scripts/bench_features.mjs --games 200 --teams ou [--src sim/src] [--out run.json]
//                                       [--dump dir] [--features 0] [--extras 0] [--belief 0] [--dedup 1] [--seed 1]
//
// --teams ou      our team vs the four opponent teams in teams/gen9ou
//         usage   teams drawn from the OU usage stats (species by usage, sets by frequency)
//         random  any Gen 9 species with random moves from its learnset, any item, ability,
//                 nature, EVs, Tera type and level (gen9customgame): exercises mechanics the
//                 OU pool never reaches
// --src           directory holding host.mjs (default: this checkout's sim/src), so an older
//                 copy of the code can be run against the same games
// --out           per-game SHA-256 of every decision's JSON, plus timing
// --dump          also write each game's decisions as JSON lines (for locating a difference)
// --dedup 1       send unchanged belief entries as {"same": ident}, as the Python runner asks
// --mem n         every n games, log memory after a full GC to stderr (run node with --expose-gc)
// --encoder f     also record the sim-side state encoding of each decision (spec file from
//                 scripts/check_worker_encode.py, which then compares it with the Python encoder)
//
// The choice policy depends only on the game seed and the request, never on features, so both
// versions see the same battles as long as their output agrees.
import {createHash} from 'node:crypto';
import {mkdirSync, readFileSync, readdirSync, writeFileSync} from 'node:fs';
import {resolve, dirname} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {Teams, Dex} from '@pkmn/sim';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '../..');

function args() {
  const a = {games: 100, teams: 'ou', src: resolve(ROOT, 'sim/src'), seed: 1, features: '1', belief: '1'};
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i += 2) a[argv[i].replace(/^--/, '')] = argv[i + 1];
  a.games = Number(a.games);
  a.seed = Number(a.seed);
  return a;
}

function rng(seed) { // mulberry32
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const pickOne = (r, xs) => xs[Math.floor(r() * xs.length)];
function shuffle(r, xs) {
  xs = [...xs];
  for (let i = xs.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [xs[i], xs[j]] = [xs[j], xs[i]];
  }
  return xs;
}

// --- teams -------------------------------------------------------------------------------

function ouTeams() {
  const dir = resolve(ROOT, 'teams/gen9ou');
  const load = f => Teams.pack(Teams.import(readFileSync(resolve(dir, f), 'utf8')));
  const files = readdirSync(dir).sort();
  return {ours: files.filter(f => f.startsWith('ours')).map(load), opps: files.filter(f => f.startsWith('opp')).map(load)};
}

const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const gen9 = Dex.forGen(9);
const TYPES = gen9.types.all().filter(t => !t.isNonstandard).map(t => t.name).concat(['Stellar']);
const ITEMS = gen9.items.all().filter(i => !i.isNonstandard).map(i => i.name);
const NATURES = gen9.natures.all().map(n => n.name);
// Cosmetic formes (Vivillon-Polar, Gastrodon-East...) are left out: @smogon/calc doesn't know
// them, so the features path can't handle them yet (a separate, pre-existing gap).
const isCosmetic = s => !!gen9.species.get(s.baseSpecies).cosmeticFormes?.includes(s.name);
const SPECIES = gen9.species.all().filter(s => !s.isNonstandard && !s.battleOnly && !isCosmetic(s));

function learnable(species) {
  const out = new Set();
  for (let s = species; s; s = s.prevo ? gen9.species.get(s.prevo) : (s.changesFrom ? gen9.species.get(s.changesFrom) : null)) {
    const ls = gen9.species.getLearnsetData(s.id)?.learnset || {};
    for (const [m, how] of Object.entries(ls)) if (how.some(x => x.startsWith('9'))) out.add(m);
    if (s.baseSpecies !== s.name && !s.prevo && !s.changesFrom) {
      const base = gen9.species.get(s.baseSpecies).id;
      for (const [m, how] of Object.entries(gen9.species.getLearnsetData(base)?.learnset || {})) if (how.some(x => x.startsWith('9'))) out.add(m);
    }
    if (s.changesFrom || s.prevo) continue;
    break;
  }
  return [...out].filter(m => !gen9.moves.get(m).isNonstandard);
}
const LEARN = new Map();

function randomTeam(r) {
  const used = new Set();
  const sets = [];
  while (sets.length < 6) {
    const s = pickOne(r, SPECIES);
    if (used.has(s.baseSpecies)) continue;
    let moves = LEARN.get(s.id);
    if (!moves) LEARN.set(s.id, moves = learnable(s));
    if (!moves.length) continue;
    used.add(s.baseSpecies);
    const evs = Object.fromEntries(STATS.map(k => [k, 0]));
    for (let left = 510; left > 0;) {
      const k = pickOne(r, STATS);
      const add = Math.min(left, 4 * Math.ceil(r() * 32), 252 - evs[k]);
      if (add <= 0 && evs[k] >= 252) continue;
      evs[k] += add;
      left -= add;
    }
    const abil = Object.values(s.abilities);
    sets.push({
      name: '', species: s.name, gender: '',
      item: s.requiredItem || (s.requiredItems ? pickOne(r, s.requiredItems) : (r() < 0.9 ? pickOne(r, ITEMS) : '')),
      ability: pickOne(r, abil),
      moves: shuffle(r, moves).slice(0, 4),
      nature: pickOne(r, NATURES),
      evs,
      ivs: Object.fromEntries(STATS.map(k => [k, r() < 0.8 ? 31 : Math.floor(r() * 32)])),
      level: r() < 0.7 ? 100 : 50 + Math.floor(r() * 51),
      teraType: s.forceTeraType || pickOne(r, TYPES),
    });
  }
  return Teams.pack(sets);
}

function usageTeams() {
  // Same compact stats file the belief model reads.
  const dir = resolve(ROOT, 'data/stats');
  const file = readdirSync(dir).filter(f => /^gen9ou-.*\.txt$/.test(f)).sort().pop();
  const out = [];
  const pairs = f => (f ? f.split(' ').map(kv => { const i = kv.lastIndexOf(':'); return [kv.slice(0, i), Number(kv.slice(i + 1))]; }) : []);
  for (const line of readFileSync(resolve(dir, file), 'utf8').split('\n')) {
    if (!line.trim() || line.startsWith('#')) continue;
    const [species, usage, abilities, items, moves, tera, spreads] = line.split('|');
    if (!gen9.species.get(species).exists) continue;
    out.push({species, usage: Number(usage), abilities: pairs(abilities), items: pairs(items), moves: pairs(moves),
      tera: pairs(tera), spreads: (spreads ? spreads.split(' ') : []).map(s => s.split('=')[0])});
  }
  return out;
}
function weighted(r, list) {
  let t = 0;
  for (const [, w] of list) t += w;
  let u = r() * t;
  for (const x of list) if ((u -= x[1]) <= 0) return x[0];
  return list[list.length - 1]?.[0];
}
const ABBR = Object.fromEntries(NATURES.map(n => [n.slice(0, 3), n]));
ABBR.Qui = 'Quiet';
function usageTeam(r, pool) {
  const used = new Set();
  const sets = [];
  const byUsage = pool.map(p => [p, p.usage]);
  for (let tries = 0; sets.length < 6 && tries < 1000; tries++) {
    const p = weighted(r, byUsage);
    const s = gen9.species.get(p.species);
    if (used.has(s.baseSpecies)) continue;
    used.add(s.baseSpecies);
    const moves = [];
    let mp = [...p.moves];
    while (moves.length < 4 && mp.length) {
      const m = weighted(r, mp);
      moves.push(m);
      mp = mp.filter(([x]) => x !== m);
    }
    const sp = p.spreads.length ? pickOne(r, p.spreads) : 'Ser:84/84/84/84/84/84';
    const [abbr, ev] = sp.split(':');
    const v = ev.split('/').map(Number);
    sets.push({
      name: '', species: s.name, gender: '', item: weighted(r, p.items) || '', ability: weighted(r, p.abilities) || Object.values(s.abilities)[0],
      moves, nature: ABBR[abbr] || 'Serious', evs: Object.fromEntries(STATS.map((k, i) => [k, v[i]])), level: 100,
      teraType: s.forceTeraType || (gen9.types.get(weighted(r, p.tera) || s.types[0]).name || s.types[0]),
    });
  }
  return Teams.pack(sets);
}

// --- choices -----------------------------------------------------------------------------

function choose(r, req) {
  if (req.teamPreview) return 'team ' + shuffle(r, req.side.pokemon.map((_, i) => i + 1)).join('');
  const team = req.side.pokemon;
  const bench = team.map((p, i) => [p, i + 1]).filter(([p]) => !p.active && !p.condition.endsWith(' fnt')).map(([, i]) => i);
  if (req.forceSwitch) return bench.length ? 'switch ' + pickOne(r, bench) : 'pass';
  const act = req.active?.[0];
  if (!act) return 'default';
  const moves = act.moves.map((m, i) => [m, i + 1]).filter(([m]) => !m.disabled && (m.pp === undefined || m.pp > 0 || m.maxpp === undefined)).map(([, i]) => i);
  const opts = moves.map(i => 'move ' + i + (act.canTerastallize && r() < 0.15 ? ' terastallize' : ''));
  if (!act.trapped) for (const i of bench) opts.push('switch ' + i);
  // Mostly attack, like a real policy, so battles reach late-game states.
  if (moves.length && r() < 0.75) return pickOne(r, opts.slice(0, moves.length));
  return opts.length ? pickOne(r, opts) : 'move 1';
}

// --- main --------------------------------------------------------------------------------

const a = args();
const {BattleHost} = await import(pathToFileURL(resolve(a.src, 'host.mjs')).href);
// --encoder spec.json (StateEncoder.worker_spec(), see scripts/check_worker_encode.py): add each
// decision's worker-side encoding ("enc", "potential") to the dump, to compare with Python's.
let encodeCheck = null;
if (a.encoder) {
  if (a.dedup === '1') throw new Error('--encoder needs whole belief entries: leave out --dedup 1');
  const enc = await import(pathToFileURL(resolve(a.src, 'encode.mjs')).href);
  enc.registerEncoder('check', JSON.parse(readFileSync(a.encoder, 'utf8')));
  encodeCheck = d => {
    if (d.obs.request.teamPreview) return;
    d.enc = enc.encodeObservation('check', d.obs, d.features ?? null);
    d.potential = enc.material('check', d.obs);
  };
}
const host = new BattleHost();
const ou = a.teams === 'ou' ? ouTeams() : null;
const pool = a.teams === 'usage' ? usageTeams() : null;
if (a.dump) mkdirSync(a.dump, {recursive: true});

const games = [];
let decisions = 0;
let errors = 0;
const t0 = performance.now();
for (let g = 0; g < a.games; g++) {
  const gseed = (a.seed * 1000003 + g) >>> 0;
  const r = rng(gseed);
  let p1, p2, format = 'gen9customgame';
  if (ou) {
    p1 = ou.ours[g % ou.ours.length];
    p2 = ou.opps[Math.floor(g / ou.ours.length) % ou.opps.length];
    if (g % 2) [p1, p2] = [p2, p1];
    format = 'gen9ou';
  } else if (pool) {
    p1 = usageTeam(r, pool);
    p2 = usageTeam(r, pool);
  } else {
    p1 = randomTeam(r);
    p2 = randomTeam(r);
  }
  const seed = 'sodium,' + gseed.toString(16).padStart(32, '0');
  const hash = createHash('sha256');
  const dump = a.dump ? [] : null;
  const record = res => {
    for (const d of res.decisions) {
      if (encodeCheck) encodeCheck(d);
      const s = JSON.stringify(d);
      hash.update(s);
      hash.update('\n');
      if (dump) dump.push(s);
      decisions++;
    }
  };
  let res = host.start({id: g, format, seed, p1, p2, dedupBelief: a.dedup === '1', features: a.features !== '0', featureExtras: a.extras !== '0', belief: a.belief !== '0' ? {p1: true, p2: true} : false});
  record(res);
  let steps = 0;
  const t = performance.now();
  while (!res.ended && steps++ < 2000) {
    const choices = {};
    for (const d of res.decisions) choices[d.side] = choose(r, d.obs.request);
    try {
      res = host.step(g, choices);
    } catch (e) {
      if (e.kind !== 'invalid_choice') throw e;
      errors++;
      const b = host.battles.get(g);
      const left = {};
      for (const side of Object.keys(choices)) if (!b.sim.getSide(side).isChoiceDone()) left[side] = 'default';
      res = host.step(g, left);
    }
    record(res);
  }
  if (!res.ended) host.battles.delete(g);
  if (a.mem && (g + 1) % Number(a.mem) === 0) {
    globalThis.gc?.();
    const m = process.memoryUsage(), mb = x => Math.round(x / 2 ** 20);
    console.error(JSON.stringify({games: g + 1, rss_mb: mb(m.rss), heap_used_mb: mb(m.heapUsed), heap_total_mb: mb(m.heapTotal),
      external_mb: mb(m.external), live_battles: host.battles.size}));
  }
  games.push({game: g, sha256: hash.digest('hex'), turns: res.turns ?? null, winner: res.winner ?? null, ms: performance.now() - t});
  if (dump) writeFileSync(resolve(a.dump, `game${g}.jsonl`), dump.join('\n') + '\n');
}
const wall = performance.now() - t0;
const summary = {teams: a.teams, games: a.games, seed: a.seed, decisions, invalid_choices: errors,
  ms_per_game: wall / a.games, ms_per_decision: wall / Math.max(1, decisions),
  combined: createHash('sha256').update(games.map(x => x.sha256).join('')).digest('hex')};
console.log(JSON.stringify(summary));
if (a.out) writeFileSync(a.out, JSON.stringify({...summary, per_game: games}, null, 1));
