# pokecalc: @smogon/calc's Gen 9 damage calc in Rust

The feature code (`sim/src/features.mjs`, `sim/src/belief.mjs`) runs a damage calc for each of
our moves against each likely opponent set, and the reverse, at every decision: about 5,600
calcs per game. With `@smogon/calc` that was ~45% of the features' time. This crate is a
line-for-line port of `@smogon/calc` 0.12.0's Gen 9 path (`calculateSMSSSV` in
`dist/mechanics/gen789.js`, plus the `Pokemon`/`Move`/`Field` constructors and the helpers it
uses), so it gives **the same numbers**, and the features stay byte-identical.

It is not the native engine's damage code (`engine/`): that one only runs inside a live battle
(every ability, item and field effect reaches it through the battle's event system), and it
differs from the calc on purpose in places (one rolled hit vs 16 rolls, crits). The features
were trained on the calc's numbers, so they keep them.

## Use

Node loads the build in `sim/calc/pokecalc.wasm` (committed, so nothing needs Rust to run)
through `sim/src/fastcalc.mjs`; `features.mjs` uses it by default. `POKEBOT_CALC=js` switches
back to `@smogon/calc`, and so does a version mismatch between `sim/package.json`'s
`@smogon/calc` and the one this port follows (with a warning). From Rust, use `pokecalc::Calc`.

## Rebuild and check

```
rustup target add wasm32-unknown-unknown      # once
calc/build_wasm.sh                            # -> sim/calc/pokecalc.wasm
cargo test --release --manifest-path calc/Cargo.toml
node sim/scripts/check_fastcalc.mjs --n 1000000 --seed 2   # vs @smogon/calc, random matchups
node sim/scripts/bench_features.mjs --games 200 --teams ou --src <old sim/src>  # features identical
```

`check_fastcalc.mjs` draws any Gen 9 species, ability, item, nature, spread, boosts, status,
Tera type and HP, and random fields (weather/terrain, screens, hazards, auras, rooms, ...), and
requires every `result.damage` (all 16 rolls, multi-hit rows) and every thrown error to match.

## Updating @smogon/calc

1. Bump it in `sim/package.json`, `npm install` in `sim/`.
2. `node calc/tools/export_data.mjs` (data tables -> `calc/data/gen9.json`).
3. Diff `node_modules/@smogon/calc/dist/mechanics/{gen789,util}.js`, `pokemon.js`, `move.js`,
   `field.js`, `items.js` against the old version and port the changes to `src/`.
4. Rebuild and run the checks above.
