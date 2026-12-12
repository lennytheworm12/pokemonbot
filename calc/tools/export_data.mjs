// Exports the Gen 9 data tables of the pinned @smogon/calc (sim/package.json) to calc/data/gen9.json,
// in the shape the Rust port reads. Only fields the damage mechanics use are kept.
//
//   node calc/tools/export_data.mjs
import {createRequire} from 'node:module';
import {writeFileSync} from 'node:fs';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const require = createRequire(resolve(HERE, '../../sim/package.json'));
const {Generations} = require('@smogon/calc');
const {getFlingPower} = require('@smogon/calc/dist/items.js');
const version = require('@smogon/calc/package.json').version;
const g = Generations.get(9);

const species = {};
for (const s of g.species) {
  species[s.id] = {
    name: s.name, types: s.types, baseStats: s.baseStats, weightkg: s.weightkg,
    gender: s.gender ?? null, ability0: s.abilities?.[0] ?? null, nfe: !!s.nfe,
  };
}
const moves = {};
for (const m of g.moves) {
  const flags = {};
  for (const [k, v] of Object.entries(m.flags)) flags[k] = v;
  moves[m.id] = {
    name: m.name, type: m.type, category: m.category ?? null, basePower: m.basePower,
    flags, multihit: m.multihit ?? null, multiaccuracy: !!m.multiaccuracy,
    selfBoosts: m.self?.boosts ?? null, secondaries: !!m.secondaries, target: m.target ?? null,
    recoil: !!m.recoil, hasCrashDamage: !!m.hasCrashDamage, willCrit: !!m.willCrit, drain: !!m.drain,
    priority: m.priority || 0, ignoreDefensive: !!m.ignoreDefensive,
    overrideDefensiveStat: m.overrideDefensiveStat ?? null, breaksProtect: !!m.breaksProtect,
    isZ: !!m.isZ, isMax: !!m.isMax,
  };
}
const items = {};
for (const i of g.items) {
  const mega = i.megaStone ? [...new Set([...Object.keys(i.megaStone), ...Object.values(i.megaStone)])] : [];
  items[i.id] = {
    name: i.name, megaStone: mega,
    naturalGift: i.naturalGift ? {type: i.naturalGift.type, basePower: i.naturalGift.basePower} : null,
  };
}
const natures = {};
for (const n of g.natures) natures[n.id] = {name: n.name, plus: n.plus ?? null, minus: n.minus ?? null};
const types = {};
for (const t of g.types) types[t.id] = {name: t.name, effectiveness: t.effectiveness};
// Fling power for every item name the data knows (getFlingPower keys on names, with substring
// fallbacks the port reimplements for names outside this table).
// Items reach the calc by their @pkmn/dex names, so every Dex item name is covered.
const {Dex} = require('@pkmn/dex');
const fling = {};
for (const name of new Set([...[...g.items].map(i => i.name), ...Dex.items.all().map(i => i.name)])) {
  fling[name] = getFlingPower(name, 9);
}

const out = {calcVersion: version, species, moves, items, natures, types, fling};
writeFileSync(resolve(HERE, '../data/gen9.json'), JSON.stringify(out));
console.log(`@smogon/calc ${version}: ${Object.keys(species).length} species, ${Object.keys(moves).length} moves, ${Object.keys(items).length} items`);
