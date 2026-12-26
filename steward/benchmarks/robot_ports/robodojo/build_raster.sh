#!/usr/bin/env bash
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
headers=$(python -c 'import pybind11; print(pybind11.get_include())')
inc=$(python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
ext=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
g++ -std=c++17 -shared -O3 -fvisibility=hidden -fPIC -DNDEBUG -I"$inc" -I"$headers" \
    "$src/raster_cpu.cpp" -o "${1:-.}/_dojo_raster$ext"
