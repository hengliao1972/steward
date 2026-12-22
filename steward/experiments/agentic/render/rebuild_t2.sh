#!/usr/bin/env bash
# Rebuild for 910C using a 910B build host. Run inside a clean throwaway directory.
# Usage: bash rebuild_t2.sh STEWARD_NPU_DIR PYTHON OUTPUT_PATH [ascend910_93|ascend910b]
set -eo pipefail
src=$(realpath "${1:?Path to steward/npu required}")
py=${2:?Python with CANN build dependencies required}
out=$(realpath -m "${3:?New output directory required}")
soc=${4:-ascend910_93}
case "$soc" in ascend910b|ascend910_93) ;; *) exit 2;; esac
[[ ! -e "$out" ]] || { echo "Use a fresh output directory" >&2;exit 1; }
cann=${ASCEND_TOOLKIT_HOME:?Set ASCEND_TOOLKIT_HOME to your CANN installation}
source "$cann/set_env.sh"
export ASCEND_HOME_PATH="$cann" BASE_LIBS_PATH="$cann"
export PATH="$(dirname "$py"):$PATH"
export LD_LIBRARY_PATH="$(dirname "$(dirname "$py")")/lib:${LD_LIBRARY_PATH:-}:/usr/local/Ascend/driver/lib64"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" -c 'import decorator,attr,google.protobuf,psutil,numpy'
umask 077
mkdir -p "$out"
cd "$out"
cp -a "$src/ascendsim/common/npu_ascriptor_t2/src_tree/src/proxy2real_render/custom_op" source
if [ "$soc" = ascend910_93 ]; then
    sed -i 's/ascend910b/ascend910_93/g' source/project/{CMakePresets.json,ascriptor_export.json} source/project/op_host/*.cpp
fi
sed -i 's/-j$(nproc)/-j8/g' source/project/build.sh
"$py" source/build.py --cann-path "$cann" --output "$out/build"
v=$out/build/custom_op/vendors/customize
test -f "$v/op_api/lib/libcust_opapi.so"
test -d "$v/op_impl/ai_core/tbe/kernel/$soc"
# Vendor tools embed the build host's path, so resolve it at source time on the target.
cat > "$v/bin/set_env.bash" <<'ENV'
#!/usr/bin/env bash
render_vendor="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export ASCEND_CUSTOM_OPP_PATH="$render_vendor:${ASCEND_CUSTOM_OPP_PATH:-}"
export LD_LIBRARY_PATH="$render_vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
unset render_vendor
ENV
tar -czf "$out/$soc.tgz" -C "$out/build/custom_op/vendors" customize
sha256sum "$out/$soc.tgz"
