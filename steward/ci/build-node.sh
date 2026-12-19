#!/bin/bash
# Prepare only the reviewed dependency manifests for the networked build.
set -euo pipefail
umask 022
dsh=$(cd "$1/dsh" && pwd)
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/dsh"
(cd "$dsh" && cp --parents package.json pnpm-lock.yaml pnpm-workspace.yaml packages/*/package.json "$work/dsh/")
cp node.sh "$work/"
curl -fsS --max-time 120 https://registry.npmjs.org/pnpm/-/pnpm-11.28.5.tgz -o "$work/pnpm.tgz"
test "$(openssl dgst -sha512 -binary "$work/pnpm.tgz" | openssl base64 -A)" = \
    'SEVj0wtMKtJ8tIqpT/KzAtvOvI/2vyiBbCWJiG4UbOf3bzVPO8GkOOb16XaMMCqgpvet2CMpA81M+BQmy8FNng=='
docker build -f Dockerfile.node -t steward-ci:ext-node "$work"
