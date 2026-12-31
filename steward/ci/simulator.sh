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
    */metaworld/*)
        export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
        export PYTHONPATH="/packages/mw:/packages/libs:/tmp/steward/src"
        ;;
    */simplerenv/*)
        # The published catalog points to host Mesa. Use only this container's Vulkan loader and SAPIEN 2.
        unset LD_PRELOAD
        if [ ! -r "$VK_ICD_FILENAMES" ]; then
            VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.aarch64.json
        fi
        export VK_DRIVER_FILES="$VK_ICD_FILENAMES" MESA_SHADER_CACHE_DISABLE=true
        test -r "$VK_DRIVER_FILES" || { echo "Missing Mesa Lavapipe ICD: $VK_DRIVER_FILES" >&2; exit 1; }
        src=$root/adapters/benchmarks/simplerenv
        sx=$root/sources/SimplerEnv
        real=$sx/ManiSkill2_real2sim
        export SIMPLER_ASSET_DIR="$real/data" SIMPLER_OVERLAY_DIR="$real/data/real_inpainting" MS2_REAL2SIM_ASSET_DIR="$real/data"
        s2=$root/review-1214/s2
        LD_LIBRARY_PATH="$s2/build/lib:$envs/vkloader:$envs/xlibs:$s2/sysroot/usr/lib/aarch64-linux-gnu:$s2/sysroot/usr/lib:$envs/s3pin/cmeel.prefix/lib"
        for sub in more sasl gl; do
            LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$s2/$sub/sysroot/usr/lib/aarch64-linux-gnu"
        done
        export LD_LIBRARY_PATH
        PYTHONPATH="$src/aarch64_compat:$src:/packages/sx:$envs/s2native:$sx:$real:$envs/ms2more:$envs/molmo-more"
        export PYTHONPATH="$PYTHONPATH:$envs/aloha/site:$envs/ms3extras:$envs/rtextra:/packages/common:/packages/extra:/packages/bddl"
        export STEWARD_PROFILE_DIR="$root/adapters/embodiments/generated" SX_STEP_COUNT=all
        ;;
    */steward/*)
        export STEWARD_BENCH_ROOT="$root" PYTHONPATH=/tmp/steward/src:/tmp/steward/rsi/src
        ;;
    */robocasa/*)
        # RoboCasa creates transient MJCF alongside each object. Only private directories are writable.
        work=$(mktemp -d)
        cp -as "$root/sources/robocasa" "$work/"
        export PYTHONPATH="$work/robocasa:${adapter}$base"
        ;;
    *) exit 64 ;;
esac
exec /usr/local/bin/python "$@"
