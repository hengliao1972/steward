#!/usr/bin/env bash
# Run inside the CANN container with one physical device selected by run-212.sh.
set -eo pipefail
cd "$(dirname "$0")"
src="$PWD/../steward"
export PYTHONPATH="$src/npu/ascendsim/common/npu_ascriptor_t2/src_tree/src:$src/npu/src:$src/src:$PWD:$PYTHONPATH"
export STEWARD_RENDER_BACKEND=npu_tex
export STEWARD_NPU_TEX_CACHE="${STEWARD_NPU_TEX_CACHE:-$PWD/build/cache}"
build="$PWD/build/t2"
export STEWARD_NPU_TEX_VENDOR="${STEWARD_NPU_TEX_VENDOR:-$build/custom_op/vendors/customize}"
if [[ ${1:-} == build ]]; then
    exec python -m proxy2real_render.custom_op.build --cann-path "$ASCEND_TOOLKIT_HOME" --output "$build"
fi
source "$STEWARD_NPU_TEX_VENDOR/bin/set_env.bash"
exec python -u "$@"
