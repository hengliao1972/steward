#!/usr/bin/env bash
# Start, verify, inspect or stop the SAM instance owned by a physical device.
set -eo pipefail
umask 077
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
config=${STEWARD_AGENT_ENV:-"$here/../agentic.local.sh"}
if [[ -n "${STEWARD_AGENT_ENV:-}" || -f "$config" ]]; then
    source "$config" >&2
fi
export SAM_ROOT="$here"
export SAM_WIDTH="${SAM_WIDTH:-1}" SAM_PORT_BASE="${SAM_PORT_BASE:-36800}"
export SAM_CARDS="${SAM_CARDS:?Set SAM_CARDS to the allocated physical devices}"
export SAM_CKPT="${SAM_CKPT:?Set SAM_CKPT to the SAM 3 checkpoint}"
export SAM_SRC="${SAM_SRC:?Set SAM_SRC to the SAM 3 source checkout}"
export STEWARD_SOURCE="${STEWARD_SOURCE:-$(cd "$here/../../.." && pwd -P)}"
for name in $(compgen -e); do
    case "$name" in
        *KEY*|*TOKEN*|*SECRET*|*PASSWORD*|DEEPSEEK_*|OPENAI_*|RSI_*|STEWARD_RSI_*|DSH_HOME|STEWARD_AGENT_ENV)
            unset "$name" ;;
    esac
done
if [[ "$1" == start ]]; then
    source "${ASCEND_TOOLKIT_HOME:?Set ASCEND_TOOLKIT_HOME}/set_env.sh" >&2
fi
export PYTHONPATH="$STEWARD_SOURCE/npu/src:$SAM_SRC${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "${SAM_PYTHON:-${RENDER_PY:-python}}" -B "$here/controller.py" "$@"
