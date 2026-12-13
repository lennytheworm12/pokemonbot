// Native engine (engine/node, a Rust port of @pkmn/sim 0.11.2) behind the slice of @pkmn/sim's
// Battle interface that host.mjs uses. Output goes through the same send(type, data) callback,
// in the same order, so client views, belief and features get identical input.
//
// Selected per process with POKESIM_ENGINE=native (default: js). The addon is loaded from
// POKESIM_NATIVE_PATH, else engine/node/pokesim_node.node (build: node engine/node/build.mjs).
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
import path from 'node:path';

export const ENGINE = (process.env.POKESIM_ENGINE || 'js').toLowerCase();
if (!['js', 'native'].includes(ENGINE)) throw new Error(`POKESIM_ENGINE must be js or native, got ${ENGINE}`);

let addon = null;
function loadAddon() {
  if (addon) return addon;
  const here = path.dirname(fileURLToPath(import.meta.url));
  const file = process.env.POKESIM_NATIVE_PATH || path.resolve(here, '../../engine/node/pokesim_node.node');
  try {
    addon = createRequire(import.meta.url)(file);
  } catch (e) {
    throw new Error(`POKESIM_ENGINE=native but the addon did not load from ${file} ` +
      `(build it with: node engine/node/build.mjs): ${e.message}`);
  }
  return addon;
}

export class NativeSim {
  constructor({formatid, seed, send, p1, p2}) {
    this.b = new (loadAddon().NativeBattle)(formatid, p1, p2, seed, 'p1', 'p2');
    this.send = send;
    this.sides = {p1: {isChoiceDone: () => this.b.isChoiceDone('p1')},
                  p2: {isChoiceDone: () => this.b.isChoiceDone('p2')}};
  }
  sendUpdates() {
    const s = this.b.takeSends();
    for (let i = 0; i < s.length; i += 2) this.send(s[i], s[i] === 'update' ? s[i + 1].split('\n') : s[i + 1]);
  }
  choose(side, choice) {
    const ok = this.b.choose(side, choice);
    this.sendUpdates(); // JS sends |error| sideupdates immediately; deliver them before returning
    return ok;
  }
  getSide(side) { return this.sides[side]; }
  get ended() { return this.b.ended; }
  get winner() { return this.b.winner; }
  get turn() { return this.b.turn; }
  get inputLog() { return this.b.inputLog; }
  /** Frees the native battle now (V8 can't see its memory, so its GC would free it late). */
  free() { this.b.free(); }
}
