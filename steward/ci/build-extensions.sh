#!/bin/bash
# Run from the trusted CI installation after building the required gate.
set -euo pipefail
umask 022
source_dir=$(cd "$1" && pwd)
cd "$(dirname "$0")"
bash build-node.sh "$source_dir"
data=$PWD/extensions
mkdir -p "$data"/{inside,bench,packages,extbuild}
install -m644 relay.py cases.py validation36.json driver.py episode.sh "$data/inside/"
install -m644 Dockerfile.extensions "$data/extbuild/Dockerfile"
docker build -t steward-ci:extensions "$data/extbuild"
src=/mnt/sfs_steward/steward-benchmarks
docker run --rm --runtime runc --network none --user 0 --entrypoint python \
    -v "$data/bench:/home/steward-benchmarks" -v "$src/downloads:$src/downloads:ro" \
    -v "$PWD/prepare.py:/prepare.py:ro" -v "$source_dir/src/steward/benchmark_downloads.json:/pins.json:ro" \
    -v "$source_dir/src/steward/benchmark-splits.v2.1.json:/split.json:ro" \
    -v "$data/inside/cases.py:/cases.py:ro" -v "$data/inside/validation36.json:/validation36.json:ro" \
    steward-ci:extensions /prepare.py /pins.json /split.json

install_python() {
    local target=$1
    shift
    mkdir -p "$data/packages/$target"
    docker run --rm --runtime runc --user 0 --entrypoint python \
        -v "$data/packages/$target:/install" steward-ci:extensions -m pip install --upgrade \
        --disable-pip-version-check --timeout 55 --no-deps --no-build-isolation \
        --index-url https://repo.huaweicloud.com/repository/pypi/simple/ --target /install "$@"
}
install_python lb mujoco==2.3.7 robosuite==1.4.1 numpy==1.26.4 scipy==1.13.1
# MetaWorld uses Gymnasium 1.1.1. SimplerEnv gets 0.29.1 from the reviewed ARM runtime.
install_python mw metaworld==3.0.0 mujoco==3.3.2 gymnasium==1.1.1 farama-notifications==0.0.4 imageio==2.37.0
# SAPIEN 2 inverse kinematics requires NumPy 1.x even when the first frame renders with 2.x.
install_python sx numpy==1.26.4 opencv-python-headless==4.11.0.86 transforms3d==0.4.2
install_python common torch==2.6.0 filelock==3.18.0 networkx==3.4.2 jinja2==3.1.6 MarkupSafe==3.0.2 \
    fsspec==2025.5.1 sympy==1.13.1 mpmath==1.3.0
install_python libs absl-py==2.3.1 cloudpickle==3.1.1 easydict==1.13 future==1.0.0 termcolor==2.5.0 \
    matplotlib==3.10.3 python-dateutil==2.9.0.post0 six==1.17.0 fonttools==4.58.0 cycler==0.12.1 \
    kiwisolver==1.4.8 contourpy==1.3.2 pyparsing==3.2.3
install_python bddl bddl==1.0.1 nltk==3.9.1 click==8.1.8 joblib==1.4.2 regex==2024.11.6 tqdm==4.67.1
install_python extra pydantic==2.11.7 pydantic_core==2.33.2 annotated-types==0.7.0 typing-inspection==0.4.1 \
    psutil==7.0.0 decorator==5.2.1 ipython==8.34.0 jsonschema==4.24.0 attrs==25.3.0 referencing==0.36.2 \
    rpds-py==0.25.1 jsonschema-specifications==2025.4.1

# Only the simulator libraries from the ARM64 installation belong in the offline image mounts.
install -m755 simulator.sh "$data/"
cd "$data"
mkdir -p bench/envs bench/review-1214/MPlib-0.2.1
cp -a "$src"/envs/{rc-extra,rc-pinned,rc-site,calvin,aloha,ms3extras,s3pin,s3native,s3install,rtextra,rtlibs,vb-extra,vb-more} bench/envs/
mkdir -p bench/envs/{s2native,molmo-more} bench/review-1214/s2/build/lib
cp -aL "$src/envs/s2native/sapien" bench/envs/s2native/
cp -a "$src"/envs/{ms2more,xlibs} bench/envs/
cp -a "$src"/envs/molmo-more/{gymnasium,farama_notifications} bench/envs/molmo-more/
install -m755 "$src/review-1214/s2/build/lib/libsapien.so" bench/review-1214/s2/build/lib/
# The pinned SimplerEnv archives supply the Python packages. Their sibling data and ARM shim ship separately.
sx=sources/SimplerEnv/ManiSkill2_real2sim
for path in "$sx/mani_skill2_real2sim/__init__.py" sources/SimplerEnv/simpler_env/utils/env/env_builder.py; do
    test -f "bench/$path" || { echo "Missing SimplerEnv archive member: $path" >&2; exit 1; }
done
mkdir -p "bench/$sx/data"
cp -aL "$src/$sx/data/." "bench/$sx/data/"
install -Dm644 "$source_dir/benchmarks/simplerenv/aarch64_compat/sitecustomize.py" \
    bench/adapters/benchmarks/simplerenv/aarch64_compat/sitecustomize.py
cp -a "$src"/review-1214/MPlib-0.2.1/{mplib,mplib-0.2.1.dist-info} bench/review-1214/MPlib-0.2.1/
# Stage only shared libraries from directories on the simulator's search path.
for lib in review-1214/s2/sysroot/usr/lib review-1214/s2/{,more/,sasl/,gl/}sysroot/usr/lib/aarch64-linux-gnu; do
    test -d "$src/$lib" || { echo "Missing SAPIEN 2 runtime: $lib" >&2; exit 1; }
    mkdir -p "bench/$lib"
    find "$src/$lib" -maxdepth 1 \( -type f -o -type l \) -name 'lib*.so*' -exec cp -a -t "bench/$lib" {} +
done
mkdir -p bench/envs/vkloader
ln -sfn /usr/lib/aarch64-linux-gnu/libvulkan.so.1 bench/envs/vkloader/libvulkan.so.1
for d in libero robocasa robotwin metaworld simplerenv steward; do
    mkdir -p "bench/envs/$d/bin"
    install -m755 simulator.sh "bench/envs/$d/bin/python"
done
mkdir -p bench/envs/{robotwin,simplerenv}/lib/python3.11/site-packages
ln -sfn /home/steward-benchmarks/envs/s3native/sapien bench/envs/robotwin/lib/python3.11/site-packages/sapien
ln -sfn /home/steward-benchmarks/envs/s2native/sapien bench/envs/simplerenv/lib/python3.11/site-packages/sapien
chmod -R a+rX bench packages inside

# Probe the final, read-only container mounts. A missing ARM library must fail the build before dispatch.
probe() {
    docker run --rm --runtime runc --network none --read-only --tmpfs /tmp:mode=1777 \
        -v "$data/bench:/home/steward-benchmarks:ro" -v "$data/packages:/packages:ro" \
        -v "$data/inside:/opt/ci:ro" \
        --entrypoint "/home/steward-benchmarks/envs/$1/bin/python" steward-ci:extensions -c "$2"
}
probe metaworld '
import json
from importlib.metadata import version
from pathlib import Path
from metaworld.env_dict import ALL_V3_ENVIRONMENTS
import cloudpickle, gymnasium, imageio, mujoco
versions = (version("metaworld"), gymnasium.__version__, mujoco.__version__, cloudpickle.__version__, imageio.__version__)
if versions != ("3.0.0", "1.1.1", "3.3.2", "3.1.1", "2.37.0"):
    raise RuntimeError(f"Unexpected MetaWorld runtime: {versions}")
cases = json.loads(Path("/opt/ci/validation36.json").read_bytes())["cases"]
tasks = {c["task"] for c in cases if c["group"] == "metaworld"}
if not tasks.issubset(ALL_V3_ENVIRONMENTS):
    raise RuntimeError("Missing MetaWorld v3 tasks")
'
probe simplerenv '
import sys
from importlib.metadata import version
from pathlib import Path
import cv2, gymnasium, numpy, tqdm, transforms3d
import sapien.core
if numpy.__version__ != "1.26.4" or not Path(numpy.__file__).resolve().is_relative_to("/packages/sx"):
    raise RuntimeError("Expected isolated NumPy 1.26.4 for SAPIEN 2 inverse kinematics")
if version("opencv-python-headless") != "4.11.0.86" or cv2.__version__ != "4.11.0" or gymnasium.__version__ != "0.29.1":
    raise RuntimeError("Expected headless OpenCV 4.11.0.86 and Gymnasium 0.29.1")
if "sapien.sensor" not in sys.modules:
    raise RuntimeError("Missing ARM64 SAPIEN sensor shim")
if not Path(sapien.core.__file__).resolve().is_relative_to("/home/steward-benchmarks/envs/s2native"):
    raise RuntimeError("Expected the ARM64 SAPIEN 2 runtime for SimplerEnv")
import mani_skill2_real2sim.envs
from mani_skill2_real2sim import ASSET_DIR
from simpler_env.utils.env.env_builder import build_maniskill2_env
for filename in ("google_coke_can_real_eval_1.png", "google_move_near_real_eval_1.png"):
    if not (Path(ASSET_DIR) / "real_inpainting" / filename).is_file():
        raise FileNotFoundError(filename)
'
