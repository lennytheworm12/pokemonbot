// JSON-lines driver over BattleHost: one request per stdin line, one response per stdout line.
// Holds no logic of its own; see src/host.mjs.
import {createInterface} from 'node:readline';
import {BattleHost, SimError, teamStats, validateTeam} from './src/host.mjs';
import {dexInfo} from './src/dex.mjs';
import {convertReplay} from './src/replay.mjs';
import {registerEncoder} from './src/encode.mjs';

const host = new BattleHost();

function handle(msg) {
  switch (msg.op) {
    case 'validate':
      return {results: msg.teams.map(t => validateTeam(msg.format, t))};
    case 'advance':
      return {results: [
        ...(msg.start || []).map(spec => host.start(spec)),
        ...(msg.step || []).map(it => host.step(it.id, it.choices)),
      ]};
    case 'stats': // real stats of each set in packed teams: {species: {hp, atk, ...}} per team
      return {results: msg.teams.map(teamStats)};
    case 'dex':
      return {result: dexInfo(msg.gen || 9, msg)};
    case 'convert': // replays -> per-player trajectories (see src/replay.mjs)
      return {results: msg.replays.map(r => {
        try {
          return {id: r.id, ok: true, ...convertReplay(r.log, {features: msg.features !== false, belief: msg.belief !== false})};
        } catch (e) {
          return {id: r.id, ok: false, error: {kind: e.kind || 'internal', message: e.message}};
        }
      })};
    case 'encoder': // register a state-encoder layout for battles started with encode: {side: id}
      return {result: registerEncoder(msg.id, msg.spec)};
    case 'ping':
      return {pong: true, battles: host.battles.size};
    default:
      throw new SimError('bad_op', `unknown op ${msg.op}`);
  }
}

const rl = createInterface({input: process.stdin, crlfDelay: Infinity});
rl.on('line', line => {
  if (!line.trim()) return;
  let reply;
  const t0 = performance.now();
  try {
    reply = handle(JSON.parse(line));
    reply.host_ms = performance.now() - t0;
  } catch (e) {
    reply = {error: {kind: e.kind || 'internal', message: e.message, stack: e.kind ? undefined : e.stack}};
  }
  process.stdout.write(JSON.stringify(reply) + '\n');
});
