#!/usr/bin/env bash
source "$(dirname -- "$0")/runtime.sh"
select_device "${SAM3_NPU:-${ASCEND_RT_VISIBLE_DEVICES:-}}"
exec "$python_bin" -B -u "$services_dir/launch_sam3.py"
