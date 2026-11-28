#!/usr/bin/env bash
# Builds ../dho-kernel.wasm, the AudioWorklet's DSP kernel (see src/lib.rs).
# Needs Rust with the wasm32-unknown-unknown target:
#   rustup target add wasm32-unknown-unknown
set -euo pipefail
cd "$(dirname "$0")"
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/dho_kernel.wasm ../dho-kernel.wasm
ls -l ../dho-kernel.wasm
