// Builds the Node addon and copies it to engine/node/pokesim_node.node (where sim/src/native.mjs
// looks for it). Needs a Rust toolchain (rustup.rs). Usage: node engine/node/build.mjs
import {execFileSync} from 'node:child_process';
import {copyFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const dir = path.dirname(fileURLToPath(import.meta.url));
execFileSync('cargo', ['build', '--release'], {cwd: dir, stdio: 'inherit'});
const lib = {win32: 'pokesim_node.dll', darwin: 'libpokesim_node.dylib'}[process.platform] || 'libpokesim_node.so';
copyFileSync(path.join(dir, 'target', 'release', lib), path.join(dir, 'pokesim_node.node'));
console.log(`built ${path.join(dir, 'pokesim_node.node')}`);
