#!/bin/bash
# Launch the renderer sidecar with the simulator's own environment scrubbed first.
# SimplerEnv's CPU side runs under a SAPIEN overlay whose PYTHONPATH, LD_LIBRARY_PATH and Vulkan ICD
# must not leak into this process, which loads CANN and torch_npu instead.
#
# Environment (the first three are steward/npu's own):
#   NPU_DEVICE              physical NPU card index for this worker (required)
#   STEWARD_NPU_PYTHON      python with torch and torch_npu (required here: the simulator's python has neither)
#   STEWARD_NPU_TEX_VENDOR  compiled operator package (default: the one under steward/npu/ascendsim)
#   STEWARD_ASCENDSIM_DIR   the vendored renderer, if not at steward/npu/ascendsim
#   ASCEND_TOOLKIT_HOME     CANN installation (default: /usr/local/Ascend/cann-8.5.2)
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
unset PYTHONPATH LD_LIBRARY_PATH VK_ICD_FILENAMES MUJOCO_GL PYOPENGL_PLATFORM
unset LD_PRELOAD VK_DRIVER_FILES ASCEND_CUSTOM_OPP_PATH
cann="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-8.5.2}"
source "$cann/set_env.sh"
py="${STEWARD_NPU_PYTHON:?STEWARD_NPU_PYTHON must name a python with torch_npu}"
export ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICE:?NPU_DEVICE must name one physical NPU card index}"
unset ASCEND_VISIBLE_DEVICES
export LD_LIBRARY_PATH="$(dirname "$(dirname "$py")")/lib:${LD_LIBRARY_PATH:-}:/usr/local/Ascend/driver/lib64"
# steward_npu (for its paths module, which locates the vendored renderer) plus this directory
export PYTHONPATH="${STEWARD_NPU_SRC:?STEWARD_NPU_SRC must name steward/npu/src}:$PWD"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
vendor="${STEWARD_NPU_TEX_VENDOR:-}"
if [ -z "$vendor" ]; then
  vendor=$("$py" -c 'from steward_npu.renderer_tex import paths; print(paths.vendor_dir())')
fi
source "$vendor/bin/set_env.bash"
exec "$py" -u worker.py
