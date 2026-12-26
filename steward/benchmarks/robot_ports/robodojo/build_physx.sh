#!/usr/bin/env bash
# Build the Linux CPU extension outside the source tree. Run with the port's Python on PATH.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "${1:?Specify an isolated build directory}"
cd "$1"
revision=5ca9f472105a90d70d957c243cb0ef36fe251a9f
if [[ ! -f physx.tar.gz ]]; then
    curl -fsSL --retry 2 "https://codeload.github.com/NVIDIA-Omniverse/PhysX/tar.gz/$revision" -o physx.tar.gz
fi
echo "1150b3a8430907632eaa7ac410b783be12f72dcee1b3287da974294104710234  physx.tar.gz" | sha256sum -c -
tar xzf physx.tar.gz --strip-components 1 "PhysX-$revision/physx"
cmake -S physx/compiler/public -B build -DPHYSX_ROOT_DIR="$PWD/physx" -DTARGET_BUILD_PLATFORM=linux \
    -DCMAKE_BUILD_TYPE=release -DPX_GENERATE_STATIC_LIBRARIES=ON -DPX_OUTPUT_LIB_DIR="$PWD/out" \
    -DPX_OUTPUT_BIN_DIR="$PWD/out" -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_CXX_FLAGS="-Wno-error"
cmake --build build --parallel "${JOBS:-4}" --target PhysX PhysXExtensions PhysXCooking
headers=$(python -c 'import pybind11; print(pybind11.get_include())')
inc=$(python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
ext=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
g++ -std=c++17 -shared -O2 -fvisibility=hidden -fPIC -DNDEBUG -DPX_PHYSX_STATIC_LIB \
    -Iphysx/include -I"$inc" -I"$headers" "$src/physx_cpu.cpp" \
    -Wl,--start-group out/bin/linux*/release/libPhysX*_static*.a -Wl,--end-group -ldl -lpthread \
    -o "_dojo_physx$ext"
python -c 'import _dojo_physx as px; print("PhysX version", hex(px.version)); px.World().close()'
