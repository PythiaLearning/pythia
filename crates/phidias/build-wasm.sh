#!/bin/bash
# The engine for a web page: phidias.wasm, about half a megabyte. Then studio/build.py puts it in the app.
set -e; cd "$(dirname "$0")"; export RUSTC_BOOTSTRAP=1 CARGO_PROFILE_RELEASE_LTO=fat CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CARGO_PROFILE_RELEASE_PANIC=abort
RUSTFLAGS="-C target-feature=+simd128,+bulk-memory,+nontrapping-fptoint,+sign-ext" cargo build --release --lib -p phidias --no-default-features --target wasm32-unknown-unknown -Z build-std=std,panic_abort
O=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/wasm32-unknown-unknown/release/phidias.wasm
wasm-tools strip --all "$O" -o phidias.wasm 2>/dev/null || cp "$O" phidias.wasm
ls -la phidias.wasm
