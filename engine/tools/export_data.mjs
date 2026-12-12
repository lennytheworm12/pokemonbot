// Regenerates engine/data/*.json from the pinned @pkmn/sim (the same version the training sim
// uses), so the engine's static data always matches ground truth. Functions become `true`
// (the Rust side has a hand-ported handler for each); a move's embedded `condition` handlers are
// also flagged at the top level as "condition.<name>": true, matching the original port's schema.
//
//   node engine/tools/export_data.mjs            (writes engine/data/)
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(HERE, '../diff/package.json'));
const OUT = path.join(HERE, '../data');
const SIM = path.join(HERE, '../diff/node_modules/@pkmn/sim/build/cjs');
const D = p => require(path.join(SIM, 'data', p));

// Mirrors the original port's schema: a top-level function becomes `true`; inside a move's
// `condition` functions also become `true`; any other nested function (self.onHit,
// secondary.onHit, fling.effect, ...) is dropped from its object and flagged at the top level
// as "<path>.<name>": true, so the Rust side can tell which hand-ported handler applies.
function clean(v, keepFns, flags, prefix) {
  if (typeof v === 'function') return true;
  if (Array.isArray(v)) return v.map((x, i) => clean(x, keepFns, flags, prefix));
  if (v && typeof v === 'object') {
    const o = {};
    for (const [k, x] of Object.entries(v)) {
      if (x === undefined) continue;
      if (typeof x === 'function' && !keepFns) { if (flags) flags[`${prefix}${k}`] = true; continue; }
      o[k] = clean(x, false, flags, `${prefix}${k}.`);
    }
    return o;
  }
  return v;
}

function cleanEntry(entry) {
  const flags = {};
  const e = {};
  for (const [k, x] of Object.entries(entry)) {
    if (x === undefined) continue;
    if (k === 'condition' && x && typeof x === 'object') {
      e[k] = clean(x, true, null, '');
      for (const [ck, cx] of Object.entries(x)) if (typeof cx === 'function') flags[`condition.${ck}`] = true;
    } else {
      e[k] = typeof x === 'function' ? true : clean(x, false, flags, `${k}.`);
    }
  }
  return Object.assign(e, flags);
}

function table(obj) {
  return Object.fromEntries(Object.entries(obj).map(([id, entry]) => [id, cleanEntry(entry)]));
}

const write = (name, data) => fs.writeFileSync(path.join(OUT, `${name}.json`), JSON.stringify(data, null, 2) + '\n');

write('moves', table(D('moves').Moves));
write('abilities', table(D('abilities').Abilities));
// Newer Showdown stores megaStone as {base: mega}; the port expects megaStone + megaEvolves strings.
const items = table(D('items').Items);
for (const it of Object.values(items)) {
  if (it.megaStone && typeof it.megaStone === 'object') {
    const [base, mega] = Object.entries(it.megaStone)[0];
    it.megaStone = mega;
    it.megaEvolves = base;
  }
}
write('items', items);
write('species', table(D('pokedex').Pokedex));
write('conditions', table(D('conditions').Conditions));
// The port keys the type chart by type name ("Bug"), not id.
write('typechart', Object.fromEntries(Object.entries(table(D('typechart').TypeChart)).map(([id, t]) => [id[0].toUpperCase() + id.slice(1), t])));
write('natures', table(D('natures').Natures));
write('formats-data', table(D('formats-data').FormatsData));
write('rulesets', table(D('rulesets').Rulesets));
write('aliases', D('aliases').Aliases);
write('compoundwordnames', D('aliases').CompoundWordNames);
write('formats', require(path.join(SIM, 'config/formats')).Formats.map(f => clean(f, true, null, '')));
// gen8-past.json (species ids that are Past in gen 8) is kept from the original port: Gen 9 never reads it.
console.log('wrote', OUT);

// Resolved rule tables for every Gen 9 format, in Showdown's own order, plus what each format's
// onBegin handlers print and switch on. Captured by starting a real battle in that format.
{
  const sim = require(path.join(SIM, 'sim'));
  const {Battle, Dex, Teams} = sim;
  const {TeamGenerators} = require('@pkmn/randoms');
  Teams.setGeneratorFactory(TeamGenerators);
  const team = Teams.pack(Teams.import(`Pikachu\nAbility: Static\n- Thunderbolt\n\nEevee\nAbility: Run Away\n- Tackle\n`));
  const out = {};
  for (const f of Dex.formats.all()) {
    if (f.mod !== 'gen9' || f.effectType !== 'Format') continue;
    let rt;
    try { rt = Dex.formats.getRuleTable(f); } catch { continue; }
    const entry = {
      id: f.id, name: f.name, gameType: f.gameType || 'singles', team: f.team || null,
      rules: [...rt.entries()],
      minTeamSize: rt.minTeamSize, maxTeamSize: rt.maxTeamSize, pickedTeamSize: rt.pickedTeamSize ?? null,
      maxMoveCount: rt.maxMoveCount, minLevel: rt.minLevel, maxLevel: rt.maxLevel, defaultLevel: rt.defaultLevel,
      adjustLevel: rt.adjustLevel ?? null, adjustLevelDown: rt.adjustLevelDown ?? null, evLimit: rt.evLimit ?? null,
      begin: null,
    };
    if (entry.gameType === 'singles') {
      try {
        const b = new Battle({formatid: f.id, seed: 'sodium,' + '0'.repeat(32)});
        const t = f.team ? undefined : team;
        b.setPlayer('p1', {name: 'p1', team: t});
        b.setPlayer('p2', {name: 'p2', team: t});
        const log = b.log.filter(l => !l.startsWith('|t:|'));
        const i = log.findIndex(l => l.startsWith('|tier|'));
        const begin = [];
        for (let j = i + 1; j < log.length && /^\|(rule|raw|rated)\|/.test(log[j]); j++) begin.push(log[j]);
        entry.begin = begin;
        entry.reportPercentages = !!b.reportPercentages;
        entry.reportExactHP = !!b.reportExactHP;
        entry.supportCancel = !!b.supportCancel;
      } catch (e) { entry.beginError = String(e.message); }
    }
    out[f.id] = entry;
  }
  write('format_rules', out);
}
