#!/usr/bin/env bash
# Run a controller, trial or local check from this isolated experiment tree.
set -eo pipefail
umask 077
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
config=${STEWARD_AGENT_ENV:-"$root/agentic.local.sh"}
if [[ -n "${STEWARD_AGENT_ENV:-}" || -f "$config" ]]; then
    # Only source the operator's trusted machine configuration. Preserve RPC stdout.
    source "$config" >&2
fi
cd "$root"
export STEWARD_SOURCE="${STEWARD_SOURCE:-$(cd ../.. && pwd -P)}"
export PYTHONPATH="$STEWARD_SOURCE/src:$STEWARD_SOURCE/rsi/src:$STEWARD_SOURCE"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export STEWARD_ASSEMBLY_PROFILE=off STEWARD_PYTHON_BELIEF_MODE=python-only
export STEWARD_RGBD_ESTIMATOR=tracks STEWARD_RUNTIME_PLUGINS=1
export STEWARD_EGO_ENGINE="${STEWARD_EGO_ENGINE:-bridge}"
export MUJOCO_GL=disable PYOPENGL_PLATFORM=osmesa TORCH_DEVICE_BACKEND_AUTOLOAD=0
exec "${STEWARD_PYTHON:-python}" -B -u "$@"
