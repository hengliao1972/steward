#!/bin/sh
# Disposable network-isolated workspace, one official benchmark episode per container.
set -eu
umask 077
tar xzf /source.tar.gz --no-same-owner --no-same-permissions --strip-components=1 --wildcards '*/steward/*'
cd /tmp/steward
for file in uv.lock pyproject.toml; do cmp "$file" "/opt/locked/$file" || exit 78; done
test ! -e .env || exit 78
group=$1
index=$2
shift 2
python -I /opt/ci/cases.py "$group" "$index" validate
export STEWARD_EGO_ENGINE=universal STEWARD_ASSEMBLY_PROFILE=off
export STEWARD_SAM_LOCAL_URL=http://127.0.0.1:18650/sam3 STEWARD_SAM_CONCURRENCY=1 STEWARD_DIRECT_SAM_CHUNK=24
# The isolated client has one reachable endpoint. Keep its timeout above the relay's.
sed -i '/^\[services\.sam3\]$/,/^\[services\.sam3\.endpoints\]$/ {
  s|^urls = .*|urls = ["http://127.0.0.1:18650/sam3"]|
  s|^timeout_s = .*|timeout_s = 135|
}' config/perception-services.toml
export DEEPSEEK_BASE_URL=http://127.0.0.1:18650/anthropic DEEPSEEK_API_KEY=ci-placeholder
. /opt/node.sh
python -I /opt/ci/relay.py &
python -I - <<'PY'
from urllib.request import urlopen
import time
deadline = time.monotonic() + 10
while True:
    try:
        with urlopen("http://127.0.0.1:18650/health", timeout=2) as response:
            if response.status == 200:
                break
    except OSError as exc:
        if time.monotonic() > deadline:
            raise RuntimeError("Provider relay unavailable") from exc
        time.sleep(.1)
PY
status=0
python -m steward.cli --root /tmp/results up --scenario "bench:$group" --split-version v2 \
    --split validation --index "$index" "$@" --bench-mode agent --bench-root /home/steward-benchmarks \
    --bench-timeout 180 --turn-budget-s 240 --api-port 0 --robot-harness "$DSH_HOME" \
    --segmentation-config config/segmentation.toml || status=$?
if [ "$status" != 0 ]; then
    tail -n 15 /tmp/results/batches/benchmarks/validation-*/*/run.log >&2 || true
fi
exec python -I /opt/ci/cases.py "$group" "$index" "$status"
