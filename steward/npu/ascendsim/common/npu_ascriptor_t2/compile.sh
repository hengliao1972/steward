#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
ulimit -c 0
cann="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-8.5.2}"
source "$cann/set_env.sh"
py="${ASCENDSIM_NPU_PYTHON:-${ASCENDSIM_CONDA:-/opt/miniconda3}/envs/ta_sam3/bin/python3.11}"
export LD_LIBRARY_PATH="$(dirname "$(dirname "$py")")/lib:${LD_LIBRARY_PATH:-}:/usr/local/Ascend/driver/lib64"
export PYTHONPATH="$PWD/src_tree/src${PYTHONPATH:+:$PYTHONPATH}" TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
export MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4
timeout -k 15 900 "$py" -m proxy2real_render.custom_op.build --cann-path "$cann" \
    --compute-unit "${ASCENDSIM_COMPUTE_UNIT:-ascend910b}" --output "${ASCENDSIM_BUILD_DIR:-$PWD/build}"
