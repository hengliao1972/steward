#!/bin/sh
# Each adapter has its own library versions. Preserve the catalog's task selectors.
set -eu
root=/home/steward-benchmarks
envs=$root/envs
export NUMBA_DISABLE_JIT=1 NUMBA_CACHE_DIR=/tmp/numba
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=4
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
base=/packages/common:/packages/libs:/packages/bddl:$envs/rtextra:$envs/aloha/site:$envs/calvin/more:/packages/extra
adapter=${PYTHONPATH:+$PYTHONPATH:}
case "$0" in
    */robotwin/*) export PYTHONPATH="${adapter}$envs/s3native:$envs/s3pin:$envs/s3install:/packages/lb:$base:$envs/rc-extra:$envs/rc-site" ;;
    */libero/*) export PYTHONPATH="${adapter}/packages/lb:$base:$envs/rc-extra:$envs/rc-site" ;;
    */robocasa/*)
        # RoboCasa creates transient MJCF alongside each object. Only private directories are writable.
        work=$(mktemp -d)
        cp -as "$root/sources/robocasa" "$work/"
        export PYTHONPATH="$work/robocasa:${adapter}$base"
        ;;
    *) exit 64 ;;
esac
exec /usr/local/bin/python "$@"
