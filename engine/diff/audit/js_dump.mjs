import {createRequire} from 'node:module';
const require = createRequire('/home/claude/pokemonbot/engine/diff/package.json');
const base = require.resolve('@pkmn/sim').replace(/build\/cjs\/.*$/, 'build/cjs/data/');
const out = {};
function add(kind, id, ctx, obj) {
  if (!obj || typeof obj !== 'object') return;
  for (const [k, v] of Object.entries(obj)) {
    if (typeof v === 'function') out[`${kind}/${id}/${ctx}/${k}`] = v.toString();
  }
}
const {Moves} = require(base + 'moves.js');
for (const [id, m] of Object.entries(Moves)) {
  add('move', id, '', m); add('move', id, 'condition', m.condition); add('move', id, 'self', m.self);
  if (m.secondary) add('move', id, 'secondary', m.secondary);
}
const {Abilities} = require(base + 'abilities.js');
for (const [id, a] of Object.entries(Abilities)) { add('ability', id, '', a); add('ability', id, 'condition', a.condition); }
const {Items} = require(base + 'items.js');
for (const [id, a] of Object.entries(Items)) { add('item', id, '', a); add('item', id, 'condition', a.condition); }
const {Conditions} = require(base + 'conditions.js');
for (const [id, a] of Object.entries(Conditions)) add('condition', id, '', a);
console.log(JSON.stringify(out));
