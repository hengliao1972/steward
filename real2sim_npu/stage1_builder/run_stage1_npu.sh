#!/usr/bin/env bash
# Stage-1 video-to-MuJoCo runtime launcher. No card allocation or service restart.
set -euo pipefail
umask 077
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
if [[ -n "${REAL2SIM_DEPLOY_HOME:-}" ]]; then
    : "${REAL2SIM_MODEL_ROOT:=$REAL2SIM_DEPLOY_HOME/projects/real2scene_npu}"
    : "${REAL2SIM_PYTHON:=$REAL2SIM_DEPLOY_HOME/miniconda3/envs/ta_sam3/bin/python}"
fi
if [[ -n "${R2S_RUNTIME:-}" ]]; then
    export PATH="$R2S_RUNTIME/node/bin:$PATH"
    export R2S_DSH_MODULES="${R2S_DSH_MODULES:-$R2S_RUNTIME/dsh/node_modules}"
fi
if [[ -n "${REAL2SIM_MODEL_ROOT:-}" ]]; then
    export REAL2SIM_MODEL_ROOT
    export R2S_VIDEO_DIR="${R2S_VIDEO_DIR:-$REAL2SIM_MODEL_ROOT/cleanroom/videos}"
    export R2S_ROBOT_SOURCE="${R2S_ROBOT_SOURCE:-$REAL2SIM_MODEL_ROOT/workspace}"
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH
exec "${REAL2SIM_PYTHON:-python3}" "$here/repro.py" "$@"
