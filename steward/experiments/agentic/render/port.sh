#!/usr/bin/env bash
# Arguments: group, physical device, episode directory, benchmark command and arguments.
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source_dir=${STEWARD_SOURCE:-$(cd "$here/../../.." && pwd -P)}
group=$1
card=$2
out=$3
shift 3
case "$group" in libero|robotwin|robocasa) ;; *) echo "Unsupported benchmark" >&2; exit 2;; esac
allowed=${SAM_CARDS:?Specify a comma-separated list of allocated devices}
if [[ ! "$card" =~ ^(0|[1-9][0-9]*)$ || ",$allowed," != *",$card,"* ]]; then
    echo "Unassigned physical device" >&2
    exit 2
fi
[[ "$out" = /* ]] || { echo "Use an absolute episode path" >&2; exit 2; }
export STEWARD_BENCH_RENDERER="${STEWARD_BENCH_RENDERER:-auto}"
if [[ "$STEWARD_BENCH_RENDERER" == native ]]; then
    exec "$@"
fi
export NPU_DEVICE="$card" ASCEND_RT_VISIBLE_DEVICES="$card"
export STEWARD_NPU_SRC="$source_dir/npu/src"
export STEWARD_ASCENDSIM_DIR="$source_dir/npu/ascendsim"
export STEWARD_NPU_TEX_VENDOR="${STEWARD_NPU_TEX_VENDOR:-$here/vendor}"
export STEWARD_NPU_TEX_CACHE="${STEWARD_NPU_TEX_CACHE:-$here/cache}"
export STEWARD_NPU_TEX_MEMORY_FRACTION="${STEWARD_NPU_TEX_MEMORY_FRACTION:-0.45}"
export SAPIEN3_NPU_RENDER_WORK="$out/render_work"
export RENDER_PY="${RENDER_PY:-$(command -v python)}" RENDER_GROUP="$group"
export RENDER_AUDIT="$out/npu_frames.jsonl"
export PYTHONPATH="$STEWARD_NPU_SRC${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "$group" == libero ]]; then
    # The MuJoCo 2 environment exports cameras via an isolated MuJoCo 3+ sidecar.
    export STEWARD_RENDER_SIDECAR=1 LB_SIDE_PY="${LB_SIDE_PY:-$RENDER_PY}"
    export LB_SIDE_PYTHONPATH="$STEWARD_NPU_SRC"
    export LB_SIDE_LD_LIBRARY_PATH="${LB_SIDE_LD_LIBRARY_PATH:-$(dirname "$(dirname "$(readlink -f "$LB_SIDE_PY")")")/lib:/usr/lib64:/usr/lib/aarch64-linux-gnu}"
fi
if [[ "$STEWARD_BENCH_RENDERER" == tex_lit || "$STEWARD_BENCH_RENDERER" == t3_pre93 ]]; then
    export STEWARD_NPU_PYTHON="$RENDER_PY" STEWARD_NPU_TEX_PYTHON="$RENDER_PY"
    exec "$@"
fi
mkdir -p "$STEWARD_NPU_TEX_CACHE" "$SAPIEN3_NPU_RENDER_WORK"
export STEWARD_NPU_PYTHON="$here/worker.sh" STEWARD_NPU_TEX_PYTHON="$here/worker.sh"
if [[ "${STEWARD_RENDER_FALLBACK:-}" == cpu ]]; then
    # Let the port handle worker startup failures using its live simulator.
    exec "$@"
fi
export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:?Set ASCEND_TOOLKIT_HOME to the CANN installation}"
for f in "$STEWARD_NPU_TEX_VENDOR/op_api/lib/libcust_opapi.so" "$STEWARD_NPU_TEX_VENDOR/bin/set_env.bash" "$ASCEND_TOOLKIT_HOME/set_env.sh"; do
    [[ -f "$f" ]] || { echo "Missing rendering component $f" >&2; exit 3; }
done
[[ -x "$STEWARD_NPU_PYTHON" && -x "$RENDER_PY" ]] || { echo "Check executable worker.sh and RENDER_PY" >&2; exit 3; }
exec "$@"
