#!/usr/bin/env bash
# Run after sourcing CANN's set_env.sh. Do not replace a loaded shared object in place.
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
out="${1:?usage: bash build_dynamics.sh BUILD_DIR}"
mkdir -p "$out"
tmp="$(mktemp "$out/dynamics.XXXXXX.so")"
trap 'rm -f "$tmp"' EXIT
bisheng -x asc --npu-arch=dav-2201 -O2 -shared -fPIC "$src/x5_dynamics.asc" -o "$tmp" -lascendcl -lruntime
mv "$tmp" "$out/dynamics.so"
