// Illusion (Zoroark) in replays.
//
// A Pokemon with Illusion switches in looking like the last healthy Pokemon in its party, and
// the public log names it that way ("|switch|p1a: Gholdengo|Gholdengo|...") until a damaging hit
// breaks the disguise ("|replace|p1a: Zoroark|Zoroark-Hisui, M|..." + "|-end|...|Illusion").
// Read naively, the disguised turns credit Zoroark's moves, HP and Tera to the Pokemon it copied,
// and the party order goes wrong for the rest of the battle.
//
// Its owner always knew. So, from the whole log, we work out which switch-ins were really the
// Illusion user and rewrite them under its real name:
// - truth: both sides rewritten, "|replace|" dropped (null). Used to rebuild the team sheets.
// - own[side]: only that side's disguises rewritten. Each player's own view gets this; the
//   opponent's lines stay as they were, because the opponent saw the disguise, exactly as an
//   agent in the live sim would.
//
// Which switch-ins were the Illusion user: Showdown copies the last non-fainted Pokemon in the
// party after the incoming one is swapped to the front (abilities.illusion.onBeforeSwitchIn), so
// a switch-in can only be a disguise if it shows exactly that Pokemon. Then:
// 1. a "|replace|" before that side's next switch settles it;
// 2. otherwise (the disguise was never broken) the HP shown on entry tells them apart when only
//    one of the two has that HP;
// 3. otherwise moves: one only the Illusion user can learn (or one the copied Pokemon can't)
//    settles it;
// 4. otherwise what came later: the same Pokemon switching in next (nobody switches to the one
//    already out), the HP each shows when it next appears (or appearing at all
//    after "it" fainted) has to fit only one story;
// 5. otherwise the moves each was seen using when we did know who was out;
// 6. otherwise we keep the name shown (the common case: the real Pokemon).
// Steps 4-6 are guesses. A reading is then checked against the whole log: a disguise broken as a
// Pokemon Illusion couldn't have copied, a Pokemon back after fainting, a move the Pokemon out
// can't learn, more than four moves. If it contradicts the log we flip guesses (fewest first),
// and if that isn't enough, try other team orders (players can send a full order at team
// preview, not just a lead), keeping the reading with the fewest contradictions.
// Arrays keep the log's line indices; a dropped line is null.
//
// Checked by round trips through our sim (sim/test/illusion.test.mjs): ~99.9% of labels right
// in Zoroark games, vs 100% without Zoroark; the misses are disguises nothing in the log reveals.
import {Dex} from '@pkmn/dex';

const SIDES = ['p1', 'p2'];
const toID = s => ('' + (s || '')).toLowerCase().replace(/[^a-z0-9]+/g, '');
const sideOf = ident => (ident || '').slice(0, 2);
const speciesOf = details => details.split(', ')[0].replace(/-\*$/, '');
const baseOf = forme => {
  const s = Dex.species.get(forme);
  return s.exists ? s.baseSpecies : forme;
};
const nickOf = ident => ident.slice(ident.indexOf(': ') + 2);

export function hasIllusion(forme) {
  const s = Dex.species.get(forme);
  return s.exists && Object.values(s.abilities).includes('Illusion');
}

// Gen 9 learnsets, loaded once; learnable(forme) includes prevolutions and the base forme.
await Dex.learnsets.get('zoroark'); // loads the whole table
const LEARNSETS = Dex.data.Learnsets;
const learnCache = new Map();
function learnable(forme) {
  const key = toID(forme);
  if (learnCache.has(key)) return learnCache.get(key);
  const out = new Set();
  const seen = new Set();
  const visit = name => {
    const s = Dex.species.get(name);
    if (!s.exists || seen.has(s.id)) return;
    seen.add(s.id);
    for (const [move, sources] of Object.entries(LEARNSETS[s.id]?.learnset || {})) {
      if (sources.some(src => src.startsWith('9'))) out.add(move);
    }
    if (s.prevo) visit(s.prevo);
    if (s.changesFrom) visit(s.changesFrom);
    if (s.baseSpecies !== s.name) visit(s.baseSpecies);
  };
  visit(forme);
  // No data (unknown forme): nothing can be ruled out.
  const res = out.size ? out : null;
  learnCache.set(key, res);
  return res;
}

/** False only when we know the forme can't learn the move (Smeargle can Sketch anything). */
function canLearn(forme, move) {
  if (move === 'struggle' || baseOf(forme) === 'Smeargle') return true;
  return learnable(forme)?.has(move) ?? true;
}

function pct(hpField) {
  const hp = (hpField || '').split(' ')[0];
  if (hp === '0') return 0;
  if (!hp.includes('/')) return null;
  const [cur, max] = hp.split('/').map(Number);
  return max ? cur / max * 100 : null;
}

/**
 * Resolves Illusion disguises. `lines` is a cleaned log (see replay.mjs cleanLog).
 * Returns {truth, own: {p1, p2}, stats} or null when neither side brought an Illusion user.
 */
export function resolveIllusion(lines) {
  const preview = {p1: [], p2: []};
  for (const l of lines) {
    const parts = l.split('|');
    if (parts[1] === 'poke' && preview[parts[2]]) preview[parts[2]].push({species: speciesOf(parts[3]), details: parts[3]});
  }
  const users = {};
  for (const s of SIDES) {
    const u = preview[s].find(p => hasIllusion(p.species));
    if (u) users[s] = u;
  }
  if (!users.p1 && !users.p2) return null;

  // The Illusion user's real name and details, from a "|replace|" or a plain switch-in.
  for (const s of Object.keys(users)) {
    const u = users[s];
    u.key = baseOf(u.species);
    for (const l of lines) {
      const parts = l.split('|');
      if (['replace', 'switch', 'drag'].includes(parts[1]) && sideOf(parts[2]) === s && baseOf(speciesOf(parts[3])) === u.key) {
        u.nick = nickOf(parts[2]);
        u.realDetails = parts[3];
        if (parts[1] === 'replace') break;
      }
    }
    u.nick = u.nick || u.species;
    u.realDetails = (u.realDetails || u.details).replace(/, tera:[a-z]+/i, '');
  }

  // Undecided switch-ins can still be settled by what each Pokemon did when we did know who was
  // out (moves it used): resolve once, collect those, and resolve again with them.
  const run = (orders, hints = null, flips = new Set()) => {
    const r = resolvePass(lines, orders, users, hints, flips);
    return r.stats.ambiguous && !hints ? resolvePass(lines, orders, users, r.known, flips) : r;
  };
  // Still a contradiction (a disguise broken as a Pokemon Illusion couldn't have copied, a
  // Pokemon back after fainting, a move it can't learn, more than four moves)? Then a guess was
  // wrong: try the other answers, fewest changes first, and keep the fewest contradictions.
  const solve = (orders, maxGuesses) => {
    let best = run(orders);
    const k = best.stats.guesses;
    if (!best.contradictions || k > maxGuesses) return best;
    const hints = best.known;
    const masks = [...Array(1 << k).keys()].slice(1).sort((a, b) => popcount(a) - popcount(b) || a - b);
    for (const mask of masks) {
      const r = run(orders, hints, new Set([...Array(k).keys()].filter(b => mask >> b & 1)));
      if (r.contradictions < best.contradictions) best = r;
      if (!best.contradictions) break;
    }
    return best;
  };
  // Party order. We assume the lead was put in front of the team-preview order (what Showdown
  // does when only a lead is sent), but some players send a full order of their own. If no
  // reading fits that order, try the other bench orders, nearest first.
  const orders = {p1: preview.p1.map(p => baseOf(p.species)), p2: preview.p2.map(p => baseOf(p.species))};
  let best = solve(orders, MAX_GUESSES);
  for (const s of Object.keys(users)) {
    if (!best.bad[s]) continue;
    for (const perm of permutationsByDistance(orders[s])) {
      const tryOrders = {...orders, [s]: perm};
      if (run(tryOrders).bad[s] >= best.bad[s] + 2) continue; // hopeless even before guessing again
      const r = solve(tryOrders, PERM_GUESSES);
      if (r.bad[s] < best.bad[s]) {
        best = r;
        orders[s] = perm;
        if (!best.bad[s]) break;
      }
    }
  }
  best.stats.contradictions = best.contradictions;
  best.orders = orders;
  return best;
}

const MAX_GUESSES = 10, PERM_GUESSES = 4;

/** Every other ordering of `items`, fewest pairwise swaps from the original first. */
function permutationsByDistance(items) {
  const out = [];
  const rec = (rest, acc) => {
    if (!rest.length) return out.push(acc);
    rest.forEach((x, i) => rec([...rest.slice(0, i), ...rest.slice(i + 1)], [...acc, x]));
  };
  rec(items, []);
  const inversions = perm => {
    let n = 0;
    const idx = perm.map(x => items.indexOf(x));
    for (let a = 0; a < idx.length; a++) for (let b = a + 1; b < idx.length; b++) if (idx[a] > idx[b]) n++;
    return n;
  };
  return out.map(p => [inversions(p), p]).filter(([d]) => d > 0).sort((a, b) => a[0] - b[0]).map(([, p]) => p);
}

const popcount = n => n.toString(2).replace(/0/g, '').length;

function resolvePass(lines, orders, users, hints, flips) {
  const truth = lines.slice();
  const own = {p1: lines.slice(), p2: lines.slice()};
  const stats = {disguised: 0, broken: 0, byHp: 0, byMoves: 0, byLater: 0, byKnown: 0, ambiguous: 0, guesses: 0, flipped: flips.size};
  const bad = {p1: 0, p2: 0}; // contradictions per side
  const state = {};
  const known = {p1: new Map(), p2: new Map()}; // key -> moves seen while we were sure who was out
  const credited = {p1: new Map(), p2: new Map()}; // key -> every move this pass credited it with
  for (const s of SIDES) state[s] = {order: orders[s].slice(), started: false, fainted: new Set(), hp: new Map(), active: null, sure: true};

  const nextSwitch = (s, from) => {
    for (let j = from; j < lines.length; j++) {
      const parts = lines[j].split('|');
      if ((parts[1] === 'switch' || parts[1] === 'drag') && sideOf(parts[2]) === s) return j;
      if (parts[1] === 'win' || parts[1] === 'tie') return j;
    }
    return lines.length;
  };

  for (let i = 0; i < lines.length; i++) {
    const parts = lines[i].split('|');
    const cmd = parts[1];
    const s = sideOf(parts[2]);
    if (!SIDES.includes(s)) continue;
    const st = state[s];
    if (cmd === 'switch' || cmd === 'drag') {
      const shown = baseOf(speciesOf(parts[3]));
      let real = shown, sure = true;
      const u = users[s];
      if (u && shown !== u.key && !st.fainted.has(u.key) && st.active !== u.key && st.order.includes(u.key)) {
        const end = nextSwitch(s, i + 1);
        let rep = -1;
        for (let j = i + 1; j < end; j++) {
          const q = lines[j].split('|');
          if (q[1] === 'replace' && sideOf(q[2]) === s) {
            rep = j;
            break;
          }
        }
        if (rep >= 0) {
          real = u.key;
          stats.broken++;
          if (shown !== illusionTarget(st, u.key)) bad[s]++;
        } else if (shown === st.active && cmd === 'switch') {
          real = u.key; // nobody switches to the Pokemon already out
          stats.byLater++;
        } else if (shown === illusionTarget(st, u.key)) {
          const before = stats.ambiguous;
          real = decide(lines, i, end, s, shown, u, st, stats, hints?.[s], flips);
          sure = stats.ambiguous === before;
        }
        if (real === u.key) {
          stats.disguised++;
          rewrite(lines, truth, own[s], i, rep >= 0 ? rep : end, s, nickOf(parts[2]), u);
          if (rep >= 0) {
            truth[rep] = null;
            own[s][rep] = null;
          }
        }
      }
      if (st.fainted.has(real) || (cmd === 'switch' && real === st.active)) bad[s]++;
      // Party order as Showdown keeps it (same as replay.mjs PlayerTrack.add).
      st.order = swapIn(st, real);
      st.started = true;
      st.active = real;
      st.forme = real === shown ? speciesOf(parts[3]) : users[s].species;
      st.sure = sure;
      const h = pct(parts[4]);
      if (h !== null) st.hp.set(real, h);
    } else if (cmd === 'move' && st.active && parts[2].startsWith(s + 'a') && !parts.slice(4).some(x => x.startsWith('[from]'))) {
      // A move the Pokemon we think is out can't learn.
      if (users[s] && !canLearn(st.forme, toID(parts[3]))) bad[s]++;
      for (const [map, ok] of [[known[s], st.sure], [credited[s], true]]) {
        if (!ok) continue;
        if (!map.has(st.active)) map.set(st.active, new Set());
        map.get(st.active).add(toID(parts[3]));
      }
    } else if (cmd === '-damage' || cmd === '-heal' || cmd === '-sethp') {
      const h = pct(parts[3]);
      if (h !== null && st.active && parts[2].startsWith(s + 'a')) st.hp.set(st.active, h);
    } else if (cmd === 'faint' && parts[2].startsWith(s + 'a')) {
      if (st.active) {
        st.fainted.add(st.active);
        st.hp.set(st.active, 0);
      }
      st.active = null;
    }
  }
  for (const s of SIDES) for (const m of credited[s].values()) if (m.size > 4) bad[s]++;
  return {truth, own, stats, bad, contradictions: bad.p1 + bad.p2, known: {p1: {sure: known.p1, all: credited.p1}, p2: {sure: known.p2, all: credited.p2}}};
}

/** Party order after `key` switches in (Showdown swaps it into slot 1). */
function swapIn(st, key) {
  const order = st.order.slice();
  const k = order.indexOf(key);
  if (k < 0) return order;
  if (!st.started) {
    order.splice(k, 1);
    order.unshift(key);
  } else {
    [order[0], order[k]] = [order[k], order[0]];
  }
  return order;
}

/** What the Illusion user would copy if it switched in now. */
function illusionTarget(st, userKey) {
  const order = swapIn(st, userKey);
  for (let j = order.length - 1; j > 0; j--) if (!st.fainted.has(order[j])) return order[j];
  return null;
}

function decide(lines, i, end, s, shown, u, st, stats, known, flips) {
  const shownForme = speciesOf(lines[i].split('|')[3]);
  const mine = q => (q[2] || '').startsWith(s + 'a');
  const stint = lines.slice(i + 1, end).map(l => l.split('|'));
  const fainted = stint.some(q => q[1] === 'faint' && mine(q));
  // Its next appearance: {hp} (null hp when the line doesn't say), or null if it never appears.
  const next = key => {
    for (let j = end; j < lines.length; j++) {
      const q = lines[j].split('|');
      if (['switch', 'drag', 'replace'].includes(q[1]) && sideOf(q[2]) === s && baseOf(speciesOf(q[3])) === key) {
        return {hp: q[1] === 'replace' ? null : pct(q[4])};
      }
    }
    return null;
  };
  const nShown = next(shown), nUser = next(u.key);

  // Nobody switches to the Pokemon already out: if the next switch-in shows the same Pokemon with
  // no faint between, one of the two was the disguise. If the next one can't be (the real one
  // being out, the user would copy someone else), it was this one.
  const nx = end < lines.length ? lines[end].split('|') : [];
  if ((nx[1] === 'switch' || nx[1] === 'drag') && baseOf(speciesOf(nx[3])) === shown && !fainted) {
    const after = {...st, order: swapIn(st, shown), started: true};
    if (illusionTarget(after, u.key) !== shown) return found(stats, 'byLater', u.key);
  }
  // It fainted here, yet one of the two shows up again later.
  if (fainted && nShown !== null) return found(stats, 'byLater', u.key);
  if (fainted && nUser !== null) return found(stats, 'byLater', shown);

  // HP on entry. Regenerator heals a third on the way out.
  const near = (a, b) => a !== null && b !== null && a >= 0 && Math.abs(a - b) <= 1.5;
  const regen = forme => Object.values(Dex.species.get(forme).abilities || {}).includes('Regenerator');
  const fits = (a, hp, forme) => near(a, hp) || (hp > 0 && regen(forme) && near(a, Math.min(100, hp + 100 / 3)));
  const h = pct(lines[i].split('|')[4]);
  const hShown = st.hp.has(shown) ? st.hp.get(shown) : 100;
  const hUser = st.hp.has(u.key) ? st.hp.get(u.key) : 100;
  const entryShown = fits(h, hShown, shownForme), entryUser = fits(h, hUser, u.species);
  if (entryUser && !entryShown) return found(stats, 'byHp', u.key);
  if (entryShown && !entryUser) return found(stats, 'byHp', shown);

  // A move only one of them can learn.
  const used = stint.filter(q => q[1] === 'move' && mine(q) && !q.slice(4).some(x => x.startsWith('[from]'))).map(q => toID(q[3]));
  for (const m of used) {
    const byShown = canLearn(shownForme, m), byUser = canLearn(u.species, m);
    if (byUser && !byShown) return found(stats, 'byMoves', u.key);
    if (byShown && !byUser) return found(stats, 'byMoves', shown);
  }

  // The HP each shows on its next appearance has to fit whoever was really out here.
  let exit = h ?? hShown;
  for (const q of stint) if (mine(q) && ['-damage', '-heal', '-sethp'].includes(q[1])) exit = pct(q[3]) ?? exit;
  if (!fainted && (Math.abs(exit - hShown) > 1.5 || Math.abs(exit - hUser) > 1.5)) {
    const ok = (n, hp, forme) => n === null || n.hp === null || fits(n.hp, hp, forme);
    const asUser = ok(nShown, hShown, shownForme) && ok(nUser, exit, u.species);
    const asShown = ok(nShown, exit, shownForme) && ok(nUser, hUser, u.species);
    // Soft: the "next appearance" may itself have been a disguise, so the search below may
    // overturn it.
    if (asUser && !asShown) return soft(stats, 'byLater', u.key, shown, flips);
    if (asShown && !asUser) return soft(stats, 'byLater', shown, u.key, flips);
  }

  // Moves each used when we knew who was out (from a first pass): a move the user is known to
  // have and the shown Pokemon isn't settles it once the shown Pokemon's four are all known, or
  // every move here is one of the user's.
  if (known) {
    const kShown = known.sure.get(shown) || new Set(), kUser = known.sure.get(u.key) || new Set();
    const notShown = used.filter(m => !kShown.has(m)), notUser = used.filter(m => !kUser.has(m));
    // Crediting every undecided stretch to the shown Pokemon gave it more than four moves.
    const overfull = (known.all.get(shown)?.size || 0) > 4;
    if (notShown.length && (kShown.size >= 4 || !notUser.length || overfull)) return soft(stats, 'byKnown', u.key, shown, flips);
    if (notUser.length && (kUser.size >= 4 || !notShown.length)) return soft(stats, 'byKnown', shown, u.key, flips);
  }
  stats.ambiguous++;
  return soft(stats, null, shown, u.key, flips);
}

/** A guess the search may overturn: each one takes the next slot in `flips`. */
function soft(stats, why, guess, other, flips) {
  if (why) stats[why]++;
  return flips.has(stats.guesses++) ? other : guess;
}

function found(stats, why, key) {
  stats[why]++;
  return key;
}

/** Renames the disguised Pokemon to its real self on lines [from, to). */
function rewrite(lines, truth, own, from, to, s, shownNick, u) {
  const fake = `${s}a: ${shownNick}`, real = `${s}a: ${u.nick}`;
  for (let j = from; j < to; j++) {
    const parts = lines[j].split('|');
    let changed = false;
    for (let f = 2; f < parts.length; f++) {
      if (parts[f] === fake) {
        parts[f] = real;
        changed = true;
      } else if (parts[f] === `[of] ${fake}`) {
        parts[f] = `[of] ${real}`;
        changed = true;
      }
    }
    if (j === from) {
      const tera = /, tera:[a-z]+/i.exec(parts[3]);
      parts[3] = u.realDetails + (tera ? tera[0] : '');
      changed = true;
    }
    if (changed) {
      const out = parts.join('|');
      truth[j] = out;
      own[j] = out;
    }
  }
}
