#!/bin/bash
# Build from reviewed lock files. The service never runs this script against incoming PRs.
set -euo pipefail
umask 022
source_dir=$(cd "$1" && pwd)
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/base" "$work/aarch64/wheels" "$work/x86_64/wheels"
cp "$source_dir"/{uv.lock,pyproject.toml} "$work/aarch64/"
cp run.sh sam.py sam_check.py "$work/x86_64/"
node=node-v24.24.0-linux-arm64
curl -fsS --max-time 180 "https://nodejs.org/dist/v24.24.0/$node.tar.xz" -o "$work/node.tar.xz"
echo "1d72b6c0f94bed300f455af7a57c373b1b899cf6768c51176b336a200db5de31  $work/node.tar.xz" | sha256sum -c -
tar -C "$work/base" --strip-components=2 -xf "$work/node.tar.xz" "$node/bin/node"
for arch in aarch64 x86_64; do
    docker run --rm --runtime runc --network none --read-only \
        -v "$PWD/wheels.py:/wheels.py:ro" -v "$work/aarch64/uv.lock:/uv.lock:ro" \
        python:3.11-slim python /wheels.py /uv.lock "$arch" > "$work/$arch.list"
    helper=$PWD/fetch.sh
    (cd "$work/$arch" && xargs -P 6 -n 2 sh "$helper" < "$work/$arch.list")
done
docker build -f Dockerfile.base -t steward-ci-base:arm64 "$work/base"
docker build --network none -f Dockerfile -t steward-ci:arm64 "$work/aarch64"
docker build -f Dockerfile.usd -t steward-ci:gate "$work/x86_64"
docker run --rm --runtime runc --network none --entrypoint cat steward-ci:gate /opt/mug.png > "$work/mug.png"
install -m 0644 "$work/mug.png" mug.png
