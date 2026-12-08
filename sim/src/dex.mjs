// Static Pokedex facts for Python-side tools (e.g. the team-variant generator), so Python
// never needs its own copy of the dex. Unknown names come back with exists: false.
import {Dex} from '@pkmn/dex';

export function dexInfo(gen, {species = [], moves = []}) {
  const dex = Dex.forGen(gen);
  const out = {species: {}, moves: {}};
  for (const name of species) {
    const s = dex.species.get(name);
    out.species[name] = s.exists
      ? {name: s.name, baseSpecies: s.baseSpecies, types: s.types, baseStats: s.baseStats}
      : {exists: false};
  }
  for (const name of moves) {
    const m = dex.moves.get(name);
    out.moves[name] = m.exists ? {name: m.name, category: m.category, type: m.type} : {exists: false};
  }
  return out;
}
