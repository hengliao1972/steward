# Shared by the two loopback-only launchers. Keep the caller's working directory.
set -eo pipefail
services_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -n "${CANN_SET_ENV:-}" ]]; then
    source "$CANN_SET_ENV"
elif [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for setup in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/cann/set_env.sh; do
        if [[ -f "$setup" ]]; then
            source "$setup"
            break
        fi
    done
fi
set -u
if [[ -n "${REAL2SIM_DEPLOY_HOME:-}" ]]; then
    : "${REAL2SIM_PYTHON:=$REAL2SIM_DEPLOY_HOME/miniconda3/envs/ta_sam3/bin/python}"
fi
python_bin="${REAL2SIM_PYTHON:-python3}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$services_dir${PYTHONPATH:+:$PYTHONPATH}"
select_device() {
    local index=$1
    if ! [[ "$index" =~ ^[0-9]+$ ]]; then
        echo 'Set the physical card explicitly using SAM3_NPU or FOUNDATION_NPU, or a single ASCEND_RT_VISIBLE_DEVICES index.' >&2
        exit 2
    fi
    export ASCEND_RT_VISIBLE_DEVICES="$index"
}
