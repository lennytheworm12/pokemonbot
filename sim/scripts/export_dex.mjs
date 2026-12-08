// Exports the Gen 9 dex tables the Python state encoder needs to src/pokebot/encoding/dex_gen9.json.
//
// The file is committed so Python never needs Node to encode a state, and so embedding indices
// are fixed: a trained model's embedding row N must keep meaning the same species/move/item.
// Re-running this APPENDS new entries (after a dex update) and never reorders existing ones.
//
//   cd sim && node scripts/export_dex.mjs
import {readFileSync, writeFileSync, existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {Dex} from '@pkmn/dex';

const OUT = fileURLToPath(new URL('../../src/pokebot/encoding/dex_gen9.json', import.meta.url));
const dex = Dex.forGen(9);
// Gen 9 legal plus 'Past' (National Dex); fan-made and other-game entries are left out.
const keep = e => e.exists && (e.isNonstandard === null || e.isNonstandard === 'Past');

const HAZARDS = new Set(['stealthrock', 'spikes', 'toxicspikes', 'stickyweb']);

const species = {};
for (const s of dex.species.all().filter(keep)) {
  const b = s.baseStats;
  species[s.id] = {types: s.types, base: [b.hp, b.atk, b.def, b.spa, b.spd, b.spe], weightkg: s.weightkg};
}
const moves = {};
for (const m of dex.moves.all().filter(keep)) {
  moves[m.id] = {
    type: m.type,
    category: m.category,
    bp: m.basePower,
    acc: m.accuracy === true ? 101 : m.accuracy,  // 101 = never misses
    priority: m.priority,
    pivot: !!m.selfSwitch,
    phaze: !!m.forceSwitch,
    heal: !!(m.heal || m.drain || m.flags.heal),
    recoil: !!(m.recoil || m.mindBlownRecoil),
    hazard: HAZARDS.has(m.sideCondition || ''),
    removal: ['defog', 'rapidspin', 'mortalspin', 'tidyup', 'courtchange'].includes(m.id),
    status: !!m.status,
    boost_self: !!(m.boosts && m.target === 'self') || !!m.self?.boosts,
    contact: !!m.flags.contact,
    sound: !!m.flags.sound,
    protect: m.stallingMove === true,
    multihit: !!m.multihit,
  };
}
const items = dex.items.all().filter(keep).map(i => i.id);
const abilities = dex.abilities.all().filter(keep).map(a => a.id);
const types = dex.types.all().map(t => t.name);

/** Old order first, then new ids alphabetically, so existing indices never move. An id that
 * left the dex keeps its slot (with no table data), so later ids don't shift either. */
function stableOrder(oldList, ids) {
  const old = oldList || [];
  const seen = new Set(old);
  return [...old, ...[...ids].filter(id => !seen.has(id)).sort()];
}

const prev = existsSync(OUT) ? JSON.parse(readFileSync(OUT, 'utf8')) : {};
const order = {
  species: stableOrder(prev.order?.species, new Set(Object.keys(species))),
  moves: stableOrder(prev.order?.moves, new Set(Object.keys(moves))),
  items: stableOrder(prev.order?.items, new Set(items)),
  abilities: stableOrder(prev.order?.abilities, new Set(abilities)),
  types: stableOrder(prev.order?.types, new Set(types)),
};
writeFileSync(OUT, JSON.stringify({order, species, moves}) + '\n');
console.log(Object.entries(order).map(([k, v]) => `${k}: ${v.length}`).join(', '));
