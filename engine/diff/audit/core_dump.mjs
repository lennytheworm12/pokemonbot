import {createRequire} from 'node:module';
const require = createRequire('/home/claude/pokemonbot/engine/diff/package.json');
const sim = require('@pkmn/sim');
const base = require.resolve('@pkmn/sim').replace(/build\/cjs\/.*$/, 'build/cjs/sim/');
const out = {};
const classes = {
  Battle: require(base+'battle.js').Battle, BattleActions: require(base+'battle-actions.js').BattleActions,
  Pokemon: require(base+'pokemon.js').Pokemon, Side: require(base+'side.js').Side, Field: require(base+'field.js').Field,
  BattleQueue: require(base+'battle-queue.js').BattleQueue,
};
for (const [cn, C] of Object.entries(classes)) {
  for (const k of Object.getOwnPropertyNames(C.prototype)) {
    const d = Object.getOwnPropertyDescriptor(C.prototype, k);
    if (typeof d.value === 'function' && k !== 'constructor') out[`${cn}.${k}`] = d.value.toString();
  }
}
console.log(JSON.stringify(out));
