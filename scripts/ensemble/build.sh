#!/bin/sh
set -eu
umask 077
# Compile standalone SIMD kernels with the Python distribution of Zig 0.13.0.
: "${PY:=python3}"
src=$(CDPATH= cd "$(dirname "$0")" && pwd -P)
out=$(CDPATH= cd "${1:?Provide an external staging directory}" && pwd -P)
repo=$(CDPATH= cd "$src/../.." && pwd -P)
case "$out/" in "$repo/"*) echo "Stage outside the repository" >&2; exit 1;; esac
export ZIG_GLOBAL_CACHE_DIR="$out/zig-global" ZIG_LOCAL_CACHE_DIR="$out/zig-local"
"$PY" -m ziglang cc -target wasm32-freestanding -O3 -msimd128 -ffp-contract=off \
  -fno-builtin -nostdlib -c "$src/tiny.c" -o "$out/tiny.o"
"$PY" -m ziglang wasm-ld --no-entry --initial-memory=3932160 --max-memory=3932160 \
  --strip-all "$out/tiny.o" -o "$out/tiny.wasm"
