#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD VK_ICD_FILENAMES MUJOCO_GL PYOPENGL_PLATFORM ASCEND_VISIBLE_DEVICES ASCEND_CUSTOM_OPP_PATH
source "$ASCEND_TOOLKIT_HOME/set_env.sh" >&2
export ASCEND_RT_VISIBLE_DEVICES="$NPU_DEVICE"
export LD_LIBRARY_PATH="$(dirname "$(dirname "$(readlink -f "$RENDER_PY")")")/lib:${LD_LIBRARY_PATH:-}:/usr/local/Ascend/driver/lib64"
export PYTHONPATH="$STEWARD_NPU_SRC:$STEWARD_ASCENDSIM_DIR/common/npu_ascriptor_t2/src_tree/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
source "$STEWARD_NPU_TEX_VENDOR/bin/set_env.bash" >&2
exec "$RENDER_PY" -u "$here/audit_worker.py" "$@"
