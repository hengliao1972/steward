#!/usr/bin/env bash
# Run after sourcing CANN's set_env.sh. Do not replace a loaded shared object in place.
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
out="${1:?usage: bash build_dynamics.sh BUILD_DIR}"
mkdir -p "$out"
tmp="$(mktemp -d "$out/x5.XXXXXX")"
trap 'rm -f "$tmp/dynamics.so" "$tmp/cloth.so"; rmdir "$tmp"' EXIT
compile() {
    bisheng -x asc --npu-arch=dav-2201 -O2 -shared -fPIC "$src/$1.asc" -o "$tmp/$2.so" -lascendcl -lruntime
}
compile x5_dynamics dynamics
compile cloth_dynamics cloth
mv "$tmp/cloth.so" "$out/cloth.so"
mv "$tmp/dynamics.so" "$out/dynamics.so"
