// Differential test of the Rust/WebAssembly calc (src/fastcalc.mjs) against @smogon/calc:
// random attacker/defender specs (any Gen 9 species, ability, item, nature, spread, boosts,
// status, Tera type, HP), random moves and random fields (every weather/terrain spelling the
// features can pass, screens, hazards, auras, rooms...). Every result.damage and every thrown
// error must match.
//
//   node sim/scripts/check_fastcalc.mjs [--n 200000] [--seed 1] [--show 5]
import {Generations, Field, Move, calculate} from '@smogon/calc';
import {Dex} from '@pkmn/dex';
import {makeMon} from '../src/features.mjs';
import * as fc from '../src/fastcalc.mjs';

const args = {n: 200000, seed: 1, show: 5};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i += 2) args[argv[i].replace(/^--/, '')] = Number(argv[i + 1]);

let s = args.seed >>> 0;
const r = () => { // mulberry32
  s = (s + 0x6d2b79f5) >>> 0;
  let t = s;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const pick = xs => xs[Math.floor(r() * xs.length)];
const chance = p => r() < p;
const int = (lo, hi) => lo + Math.floor(r() * (hi - lo + 1));

const GEN = Generations.get(9);
const SPECIES = [...GEN.species].map(x => x.name);
const MOVES = [...GEN.moves].map(x => x.name);
const ABILITIES = [...new Set([...[...GEN.abilities].map(x => x.name), ...Dex.abilities.all().map(x => x.name),
  'Parental Bond', 'Mega Sol', 'Dragonize', 'Aura Guard', 'Eelevate', 'Piercing Drill'])];
const ITEMS = [...new Set([...[...GEN.items].map(x => x.name), ...Dex.items.all().map(x => x.name)])];
const NATURES = [...GEN.natures].map(x => x.name);
const TYPES = [...GEN.types].map(x => x.name).filter(t => t !== '???');
const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const WEATHERS = ['Sun', 'Rain', 'Sand', 'Snow', 'Hail', 'Harsh Sunshine', 'Heavy Rain', 'Strong Winds',
  'SunnyDay', 'RainDance', 'Sandstorm', 'Snowscape', 'DesolateLand', 'PrimordialSea', 'DeltaStream'];
const TERRAINS = ['Electric', 'Grassy', 'Misty', 'Psychic', 'electricterrain', 'grassyterrain', 'mistyterrain', 'psychicterrain'];
// Moves the mechanics single out, so they come up often enough to be checked.
const SPECIAL_MOVES = ['Weather Ball', 'Judgment', 'Techno Blast', 'Multi-Attack', 'Natural Gift', 'Nature Power',
  'Terrain Pulse', 'Revelation Dance', 'Aura Wheel', 'Raging Bull', 'Ivy Cudgel', 'Tera Starstorm', 'Brick Break',
  'Psychic Fangs', 'Tera Blast', 'Photon Geyser', 'Shell Side Arm', 'Pain Split', 'Payback', 'Bolt Beak',
  'Fishious Rend', 'Pursuit', 'Electro Ball', 'Gyro Ball', 'Punishment', 'Low Kick', 'Grass Knot', 'Hex',
  'Infernal Parade', 'Barb Barrage', 'Heavy Slam', 'Heat Crash', 'Stored Power', 'Power Trip', 'Acrobatics',
  'Assurance', 'Wake-Up Slap', 'Smelling Salts', 'Rising Voltage', 'Psyblade', 'Fling', 'Dragon Energy', 'Eruption',
  'Water Spout', 'Flail', 'Reversal', 'Water Shuriken', 'Triple Axel', 'Triple Kick', 'Crush Grip', 'Wring Out',
  'Hard Press', 'Facade', 'Brine', 'Venoshock', 'Lash Out', 'Expanding Force', 'Knock Off', 'Misty Explosion',
  'Grav Apple', 'Solar Beam', 'Solar Blade', 'Collision Course', 'Electro Drift', 'Seismic Toss', 'Night Shade',
  'Final Gambit', "Nature's Madness", 'Spectral Thief', 'Foul Play', 'Body Press', 'Meteor Beam', 'Electro Shot',
  'Sky Drop', 'Synchronoise', 'Dream Eater', 'Steel Roller', 'Poltergeist', 'Thousand Arrows', 'Freeze-Dry',
  'Flying Press', 'Hydro Steam', 'Population Bomb', 'Bullet Seed', 'Dual Wingbeat', 'Surging Strikes',
  'Power-Up Punch', 'Draco Meteor', 'Overheat', 'Leaf Storm', 'Make It Rain', 'Struggle', 'Earthquake', 'Bulldoze',
  'Wicked Blow', 'Close Combat', 'Shadow Ball', 'Fake Out', 'Quick Attack', 'Extreme Speed', 'Return', 'Grassy Glide',
  'Order Up', 'Clangorous Soul', 'Boomburst', 'Hyper Voice', 'Drain Punch', 'Brave Bird', 'Head Smash'];
const SPECIAL_ABILITIES = ['Parental Bond', 'Multiscale', 'Tera Shell', 'Mold Breaker', 'Neutralizing Gas', 'Protean',
  'Adaptability', 'Technician', 'Sheer Force', 'Analytic', 'Rivalry', 'Supreme Overlord', 'Protosynthesis',
  'Quark Drive', 'Intimidate', 'Download', 'Unaware', 'Simple', 'Contrary', 'Klutz', 'Forecast', 'Air Lock',
  'Teraform Zero', 'Stamina', 'Weak Armor', 'Water Compaction', 'Mummy', 'Wandering Spirit', 'Gooey', 'Seed Sower',
  'Sand Spit', 'Scrappy', "Mind's Eye", 'Wonder Guard', 'Levitate', 'Fluffy', 'Ice Scales', 'Punk Rock', 'Filter',
  'Ripen', 'Unnerve', 'Gale Wings', 'Triage', 'Pixilate', 'Aerilate', 'Galvanize', 'Refrigerate', 'Normalize',
  'Liquid Voice', 'Guts', 'Huge Power', 'Hustle', 'Sniper', 'Tinted Lens', 'Neuroforce', 'Slow Start', 'Defeatist',
  'Flash Fire', 'Plus', 'Stakeout', 'Thick Fat', 'Heatproof', 'Dry Skin', 'Tablets of Ruin', 'Vessel of Ruin',
  'Sword of Ruin', 'Beads of Ruin', 'Orichalcum Pulse', 'Hadron Engine', 'Fairy Aura', 'Dark Aura', 'Aura Break',
  'Embody Aspect (Teal)', 'Embody Aspect (Hearthflame)', 'Embody Aspect (Wellspring)', 'Embody Aspect (Cornerstone)',
  'Intrepid Sword', 'Dauntless Shield', 'Wind Rider', 'Infiltrator', 'Electromorphosis', 'Unburden', 'Chlorophyll',
  'Swift Swim', 'Sand Rush', 'Slush Rush', 'Surge Surfer', 'Quick Feet', 'Marvel Scale', 'Fur Coat', 'Grass Pelt',
  'Heavy Metal', 'Light Metal', 'Merciless', 'Battle Armor', 'Long Reach', 'Solid Rock', 'Prism Armor',
  'Shadow Shield', 'Sap Sipper', 'Storm Drain', 'Lightning Rod', 'Earth Eater', 'Bulletproof', 'Soundproof',
  'Queenly Majesty', 'Armor Tail', 'Competitive', 'Defiant', 'Clear Body', 'Steely Spirit', 'Sharpness',
  'Tough Claws', 'Iron Fist', 'Reckless', 'Strong Jaw', 'Mega Launcher', 'Toxic Boost', 'Flare Boost', 'Sand Force',
  'Solar Power', 'Gorilla Tactics', 'Transistor', "Dragon's Maw", 'Rocky Payload', 'Water Bubble', 'Purifying Salt',
  'Comatose', 'Sticky Hold', 'Ability Shield', 'Unseen Fist', 'Mega Sol', 'Dragonize', 'Aura Guard', 'Eelevate',
  'Steelworker', 'Swarm', 'Blaze', 'Torrent', 'Overgrow', 'Lingering Aroma', 'Tangling Hair'];
const SPECIAL_ITEMS = ['Choice Band', 'Choice Specs', 'Choice Scarf', 'Life Orb', 'Expert Belt', 'Assault Vest',
  'Eviolite', 'Booster Energy', 'Utility Umbrella', 'Heavy-Duty Boots', 'Air Balloon', 'Iron Ball', 'Ring Target',
  'Punching Glove', 'Muscle Band', 'Wise Glasses', 'Metronome', 'Electric Seed', 'Grassy Seed', 'Misty Seed',
  'Psychic Seed', 'Ability Shield', 'Clear Amulet', 'White Herb', 'Luminous Moss', 'Kee Berry', 'Maranga Berry',
  'Occa Berry', 'Chilan Berry', 'Yache Berry', 'Normal Gem', 'Flying Gem', 'Fire Gem', 'Float Stone', 'Thick Club',
  'Light Ball', 'Deep Sea Tooth', 'Deep Sea Scale', 'Metal Powder', 'Quick Powder', 'Soul Dew', 'Adamant Crystal',
  'Lustrous Globe', 'Griseous Core', 'Cornerstone Mask', 'Hearthflame Mask', 'Wellspring Mask', 'Rusted Sword',
  'Charcoal', 'Mystic Water', 'Flame Plate', 'Legend Plate', 'Burn Drive', 'Fire Memory', 'Macho Brace',
  'Power Anklet', 'Charizardite X', 'Red Orb', 'Venusaurite', 'Leftovers'];
const SPECIAL_SPECIES = ['Castform', 'Cherrim', 'Ditto', 'Clamperl', 'Pikachu', 'Marowak', 'Dipplin', 'Tauros',
  'Tauros-Paldea-Aqua', 'Tauros-Paldea-Blaze', 'Tauros-Paldea-Combat', 'Ogerpon', 'Ogerpon-Wellspring',
  'Ogerpon-Hearthflame', 'Ogerpon-Cornerstone', 'Terapagos-Stellar', 'Morpeko-Hangry', 'Greninja-Ash', 'Arceus',
  'Genesect', 'Zacian', 'Giratina-Origin', 'Dialga-Origin', 'Palkia-Origin', 'Groudon', 'Kyogre', 'Latios',
  'Charizard', 'Venusaur', 'Shedinja', 'Chansey', 'Kingambit', 'Gholdengo', 'Great Tusk', 'Iron Valiant'];

const stats = (f, keys = STATS) => Object.fromEntries(keys.filter(() => chance(0.7)).map(k => [k, f()]));
function spec() {
  const opts = {
    level: chance(0.8) ? 100 : int(1, 100),
    item: chance(0.15) ? undefined : chance(0.5) ? pick(SPECIAL_ITEMS) : pick(ITEMS),
    ability: chance(0.1) ? undefined : chance(0.5) ? pick(SPECIAL_ABILITIES) : pick(ABILITIES),
    nature: chance(0.1) ? undefined : chance(0.01) ? 'Nonsense' : pick(NATURES),
    evs: chance(0.3) ? {hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84} : stats(() => pick([0, 4, 84, 252, int(0, 252)])),
    ivs: chance(0.7) ? undefined : stats(() => pick([0, 31, int(0, 31)])),
    boosts: chance(0.4) ? {} : stats(() => int(-6, 6), ['atk', 'def', 'spa', 'spd', 'spe']),
    status: chance(0.6) ? '' : pick(['brn', 'par', 'psn', 'tox', 'slp', 'frz']),
    teraType: chance(0.7) ? undefined : pick([...TYPES, 'Stellar']),
  };
  if (chance(0.15)) opts.boostedStat = pick(['atk', 'def', 'spa', 'spd', 'spe', 'auto']);
  if (chance(0.1)) opts.alliesFainted = int(0, 5);
  if (chance(0.2)) opts.abilityOn = chance(0.5);
  if (chance(0.05)) opts.gender = pick(['M', 'F', 'N']);
  if (chance(0.02)) opts.boosts.atk = pick([7, -8]);
  const hpFrac = chance(0.4) ? 1 : pick([0.5, 1 / 3, 0.25, 0.01, 0.51, 0.34, r()]);
  return {species: chance(0.3) ? pick(SPECIAL_SPECIES) : pick(SPECIES), opts, hpFrac};
}
function side() {
  const o = {};
  for (const k of ['isSR', 'isReflect', 'isLightScreen', 'isAuroraVeil', 'isProtected', 'isForesight', 'isCharge',
    'isTailwind', 'isHelpingHand', 'isFlowerGift', 'isPowerTrick', 'isFriendGuard', 'isBattery', 'isPowerSpot',
    'isSteelySpirit']) if (chance(k.startsWith('isS') || k === 'isReflect' || k === 'isLightScreen' || k === 'isAuroraVeil' ? 0.2 : 0.04)) o[k] = true;
  if (chance(0.2)) o.spikes = int(1, 3);
  if (chance(0.03)) o.isSwitching = 'out';
  return o;
}
function field() {
  const f = {weather: chance(0.5) ? undefined : pick(WEATHERS), terrain: chance(0.6) ? undefined : pick(TERRAINS),
    attackerSide: side(), defenderSide: side()};
  for (const k of ['isMagicRoom', 'isWonderRoom', 'isGravity', 'isAuraBreak', 'isFairyAura', 'isDarkAura',
    'isBeadsOfRuin', 'isSwordOfRuin', 'isTabletsOfRuin', 'isVesselOfRuin']) if (chance(0.03)) f[k] = true;
  if (chance(0.02)) f.gameType = 'Doubles';
  return f;
}

function viaJs(a, d, m, f) {
  try {
    return {damage: calculate(GEN, makeMon(a), makeMon(d), new Move(GEN, m), new Field(f)).damage};
  } catch (e) {
    return {error: true};
  }
}
function viaWasm(a, d, m, f) {
  try {
    return {damage: fc.damage(fc.addMon(a).h, fc.addMon(d).h, fc.addMove(m), fc.addField(f)).damage};
  } catch (e) {
    return {error: true};
  }
}

const t0 = Date.now();
let fails = 0, errors = 0, nonzero = 0;
for (let i = 0; i < args.n; i++) {
  if (i % 5000 === 0) fc.clear();
  const a = spec(), d = spec(), f = field();
  const m = chance(0.4) ? pick(SPECIAL_MOVES) : pick(MOVES);
  const x = viaJs(a, d, m, f), y = viaWasm(a, d, m, f);
  const same = JSON.stringify(x) === JSON.stringify(y);
  if (x.error) errors++;
  else if (x.damage !== 0) nonzero++;
  if (!same) {
    if (fails++ < args.show) console.log(JSON.stringify({i, a, d, m, f, js: x, wasm: y}));
  }
}
console.log(JSON.stringify({n: args.n, seed: args.seed, fails, errors, nonzero, s: (Date.now() - t0) / 1000}));
process.exitCode = fails ? 1 : 0;
