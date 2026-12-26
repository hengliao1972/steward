#!/usr/bin/env bash
# Start an idle toy console on its own world and RSI history.
set -euo pipefail

steward="$(cd "$(dirname "$0")/.." && pwd)"
python="$steward/.venv/bin/python"
lessons="$steward/config/experience/玩具逐件装配与紧固"
experience="${RSI_EXPERIENCE_FILE:-${DORO_EXPERIENCE_FILE:-$lessons/experience.txt}}"
if [[ "$experience" != /* ]]; then experience="$PWD/$experience"; fi
cd "$steward"
if [[ ! -x "$python" || ! -d var/dsh/rsi/profiles/rsi/node_modules || ! -x dsh/node_modules/.bin/dsh ]]; then
    echo 'Run uv sync and ./scripts/setup-dsh-profiles.sh from steward/ first.' >&2
    exit 1
fi
if [[ ! -s "$experience" || ! -s "$lessons/policy.txt" ]]; then
    echo "Missing RSI policy or experience in $lessons or RSI_EXPERIENCE_FILE." >&2
    exit 1
fi
export PATH="$steward/var/runtime/bin:$PATH"
export PYTHONPATH="$steward/rsi/src:$steward/src" PYTHONUNBUFFERED=1
export NODE_USE_SYSTEM_CA="${NODE_USE_SYSTEM_CA:-1}" NODE_USE_ENV_PROXY="${NODE_USE_ENV_PROXY:-1}"
export STEWARD_ASSEMBLY_PROFILE=toy STEWARD_FASTEN_MODE=driver STEWARD_NOSLIP=5
export RSI_MODEL="${RSI_MODEL:-${DORO_MODEL:-deepseek-flash}}"
export NO_PROXY="localhost,127.0.0.1,::1,${NO_PROXY:-}" no_proxy="localhost,127.0.0.1,::1,${no_proxy:-}"
unset STEWARD_START_STATE_DIR
if [[ "$(uname -s)" == Linux && -z "${DISPLAY:-}" && -z "${MUJOCO_GL:-}" ]]; then
    export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=true GALLIUM_DRIVER=softpipe
fi
export OPENBLAS_NUM_THREADS=1
run="$(mktemp -d "$steward/var/rsi-toy-v7-XXXXXXXX")"
printf 'RSI v7 run directory %s\n' "$run"
"$python" - "$run" "$experience" "$lessons/experience.txt" <<'PY'
from pathlib import Path
from shutil import copyfile
import sys
from steward.batch import _copy_harness
from steward.rsi import publish_experience

run = Path(sys.argv[1])
_copy_harness(Path("var/dsh/rsi"), run / "harness", "rsi")
source = Path(sys.argv[2])
if source.samefile(sys.argv[3]):
    publish_experience(run / "harness", 6, source.read_text(encoding="utf-8"))
else:
    copyfile(source, run / "experience.txt")
PY
export RSI_EXPERIENCE_FILE=""
if [[ -f "$run/experience.txt" ]]; then export RSI_EXPERIENCE_FILE="$run/experience.txt"; fi
"$python" -m steward.cli --root "$run/world" build-toy-assembly
exec "$python" -m steward.cli --root "$run/world" up --controller rsi --body steward-bot \
    --scenario toy-assembly --seed "${2:-17}" --freeze-idle --no-dispatch-task \
    --wca-port "${1:-7407}" --robot-port 0 --api-port 0 --world-harness '' \
    --rsi-harness "$run/harness" --rsi-policy "$lessons/policy.txt"
