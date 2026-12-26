#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
mj=$(python -c 'import mujoco, pathlib; assert mujoco.__version__ == "3.5.0"; print(pathlib.Path(mujoco.__file__).parent)')
g++ -O3 -std=c++17 -fPIC -shared controller.cpp -I"$mj/include" "$mj/libmujoco.so.3.5.0" \
    -Wl,-rpath,"$mj" -o build/controller.so

log=build/native.log
cmake -S kernel -B build/native -DSOC_VERSION=Ascend910B3 -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" >"$log" 2>&1 || { tail -35 "$log"; exit 1; }
cmake --build build/native --parallel 2 >>"$log" 2>&1 || { tail -50 "$log"; exit 1; }
ls -l build/controller.so build/native/lib/*.so
