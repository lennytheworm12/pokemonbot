# Native Gen 9 engine

A Rust Gen 9 singles battle engine that reproduces `@pkmn/sim` 0.11.2 (Showdown) exactly: same seed and
same choices give the same protocol log and the same `|request|` JSON, byte for byte. It covers all
Gen 9 mechanics, not only the OU pool (the "chaos" corpus draws from every Gen 9 legal species, move,
ability and item). See `NOTICE.md` for its origin.

## Parity (differential testing against @pkmn/sim)

`diff/gen_corpus.mjs` plays battles in @pkmn/sim with random legal choices and records the seed, teams,
inputs, the full log and every request. `examples/replay_corpus.rs` replays them in Rust and diffs.

| corpus (seeds) | source | exact (log + requests) |
|---|---|---|
| ou (0-999) | our OU teams + variants | 1000/1000 |
| rand (0-999) | gen9randombattle | 1000/1000 |
| chaos (0-999) | random sets from all Gen 9 legal data | 1000/1000 |
| ou2 / rand2 / chaos2 (1000-1999, held out) | same | 3000/3000 |
| chaos 90000-92999, 95000-96999 (fresh) | chaos | 5000/5000 |
| ou 200000-202999, 230000-232999, 270000-271999, 340000-341999 (fresh) | our OU teams + variants | 10000/10000 |
| chaos 210000-212999, 240000-262999 step 10k, 280000-292999 step 10k, 350000-351999 (fresh) | chaos | 20000/20000 |
| rand 220000-220999, 330000-331999 (fresh) | gen9randombattle | 3000/3000 |
| `diff/regression/cases.jsonl` | every battle that ever diverged (58) | 58/58 |

Fresh chaos seeds still turn up a rare-mechanic diff roughly once per 1000-1500 battles
(each fixed and added to the regression set); fresh OU seeds have been exact since the
confusion-damage fix.

Regression cases are stored slim (teams, seed, inputs) and rebuilt with `node diff/regen.mjs
diff/regression/cases.jsonl > /tmp/regress.jsonl`; the Python tests run them too.

```
cd engine/diff && npm ci
node gen_corpus.mjs --source chaos --n 1000 --start 0 > /tmp/chaos.jsonl
cd .. && cargo run --release --example replay_corpus -- /tmp/chaos.jsonl v
```

## Speed

Same corpora, same inputs, one core (cloud container), sim only:

| | @pkmn/sim (`diff/bench_js.mjs`) | Rust (`examples/bench_corpus.rs`) | Python binding (`python/bench.py`) |
|---|---|---|---|
| ou | 43.4 ms/battle | ~18 ms | 19.4 ms |
| rand | 30.3 ms | 12.1 ms | 13.8 ms |
| chaos | 36.1 ms | ~16 ms | 17.1 ms |

## Python

```
pip install maturin
cd engine/python && maturin develop --release   # or: maturin build --release, pip install the wheel
```

```python
import pokesim_native as ps
b = ps.Battle("gen9ou", packed_team_1, packed_team_2, seed="sodium,<64 hex>")
u = b.take_updates()     # {"p1": [...], "p2": [...], "spectator": [...], "requests": {"p1": json, "p2": json}, "errors": []}
b.choose("p1", "move 1"); b.choose("p2", "switch 2")
u = b.take_updates()
b.ended, b.winner, b.turn, b.log, b.input_log
```

Per-player views have `|split|` resolved the same way as `sim/src/host.mjs`. Tests:
`cd engine/python && pytest tests` (generates fresh battles with node and replays them).

## Rollouts (Node addon)

The sim workers (`sim/worker.mjs` -> `sim/src/host.mjs`) can run battles on this engine instead
of @pkmn/sim. Everything else in the worker (client views, belief, features) is unchanged and gets
the same input, so rollouts are identical either way.

```
node engine/node/build.mjs          # needs a Rust toolchain (https://rustup.rs); writes engine/node/pokesim_node.node
python scripts/train_rl.py ... --engine native     # or set POKESIM_ENGINE=native for any worker pool
```

`--engine` can be changed when resuming a run. Check the two engines agree on your machine:

```
cd sim
node scripts/compare_engines.mjs --n 300 > /tmp/js.txt
POKESIM_ENGINE=native node scripts/compare_engines.mjs --n 300 > /tmp/native.txt
diff /tmp/js.txt /tmp/native.txt    # no output = every decision's observation, belief and features matched
```

`tests/test_native_host.py` does the same on a smaller scale (skipped until the addon is built).
Measured in the cloud, 300 OU battles with features and belief for both sides: identical output,
worker time 267 -> 243 ms per battle (-9%). The simulator is a small part of a worker's time; most of it
is the client views, belief and features.
