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
python -I /opt/ci/cases.py "$group" "$index" validate
export STEWARD_EGO_ENGINE=universal STEWARD_ASSEMBLY_PROFILE=off
export STEWARD_SAM_LOCAL_URL=http://127.0.0.1:18650/sam3
# Pin only the endpoint. Keep the project's segmentation settings.
sed -i '/^\[services\.sam3\]$/,/^\[services\.sam3\.endpoints\]$/ {
  s|^urls = .*|urls = ["http://127.0.0.1:18650/sam3"]|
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
exec python -I /opt/ci/driver.py "$group" "$index"
