// Small corrections to what @pkmn/client remembers, applied once on import (host.mjs, replay.mjs
// and belief.mjs import this, so every view in the process gets them).
//
// 1. After a Pokemon Terastallizes, the client adds ", tera:<Type>" to its details, but
//    Showdown's requests don't carry it. Battle.update() matches request entries to Pokemon by
//    details, finds none, and swaps in a blank Pokemon: our active loses its boosts, volatiles
//    and Tera on every request. Match with the Tera suffix ignored instead, and keep the suffix
//    on our entries so later switch lines (which carry it) still find them.
// 2. The client forgets a Pokemon's Tera when it faints (Side.faint clears `terastallized`), so
//    after a Terastallized Pokemon goes down nothing shows that its side has used Tera. Keep it
//    on `teraUsed`; read it through teraOf().
import {Battle, Side} from '@pkmn/client';

const noTera = s => (s || '').replace(/, tera:[a-z]+/i, '');

if (!Battle.prototype.findPokemon.__ignoresTera) {
  const find = Battle.prototype.findPokemon;
  Battle.prototype.findPokemon = function (pokemon, team) {
    return find.call(this, pokemon, team) ??
      team.find(p => p.searchid && noTera(p.searchid) === noTera(pokemon.searchid));
  };
  Battle.prototype.findPokemon.__ignoresTera = true;
  // The request then overwrites details/searchid without the suffix; put it back, or the next
  // "|switch|...|<Species>, tera:<Type>" line can't find this Pokemon either.
  const update = Battle.prototype.update;
  Battle.prototype.update = function (request) {
    update.call(this, request);
    const side = request?.side && this.getSide(request.side.id);
    for (const p of side?.team || []) {
      if (p.terastallized && !/, tera:/i.test(p.searchid || '')) {
        p.details += `, tera:${p.terastallized}`;
        p.searchid += `, tera:${p.terastallized}`;
      }
    }
  };
}

if (!Side.prototype.faint.__keepsTera) {
  const faint = Side.prototype.faint;
  Side.prototype.faint = function (pokemon, ...rest) {
    if (pokemon?.terastallized) pokemon.teraUsed = pokemon.terastallized;
    return faint.call(this, pokemon, ...rest);
  };
  Side.prototype.faint.__keepsTera = true;
}

/** The Tera type a Pokemon has Terastallized into this battle (even if fainted since), or null. */
export function teraOf(p) {
  return p.terastallized || p.teraUsed || null;
}
