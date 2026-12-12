#!/usr/bin/env sh
# Builds sim/calc/pokecalc.wasm from this crate (needs: rustup target add wasm32-unknown-unknown).
set -e
cd "$(dirname "$0")"
cargo build --release --target wasm32-unknown-unknown
mkdir -p ../sim/calc
cp target/wasm32-unknown-unknown/release/pokecalc.wasm ../sim/calc/pokecalc.wasm
ls -l ../sim/calc/pokecalc.wasm
