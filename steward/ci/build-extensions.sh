#!/bin/bash
# Run from the trusted CI installation after building the required gate.
set -euo pipefail
umask 022
source_dir=$(cd "$1" && pwd)
cd "$(dirname "$0")"
bash build-node.sh "$source_dir"
data=$PWD/extensions
mkdir -p "$data"/{inside,bench,packages,extbuild}
install -m644 relay.py cases.py driver.py episode.sh "$data/inside/"
install -m644 Dockerfile.extensions "$data/extbuild/Dockerfile"
docker build -t steward-ci:extensions "$data/extbuild"
src=/mnt/sfs_steward/steward-benchmarks
docker run --rm --runtime runc --network none --user 0 --entrypoint python \
    -v "$data/bench:/home/steward-benchmarks" -v "$src/downloads:$src/downloads:ro" \
    -v "$PWD/prepare.py:/prepare.py:ro" -v "$source_dir/src/steward/benchmark_downloads.json:/pins.json:ro" \
    steward-ci:extensions /prepare.py /pins.json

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
cp -a "$src"/review-1214/MPlib-0.2.1/{mplib,mplib-0.2.1.dist-info} bench/review-1214/MPlib-0.2.1/
for sub in review-1214/s2/{more/,}sysroot/usr/lib/aarch64-linux-gnu; do
  mkdir -p "bench/$sub"
  find "$src/$sub" -maxdepth 1 \( -name 'libompl.so*' -o -name 'libboost*.so*' -o -name 'libode.so*' -o -name 'libfcl.so*' -o -name 'libccd.so*' -o -name 'libocto*.so*' -o -name 'liborocos*.so*' -o -name 'libc++*.so*' -o -name 'libqhull*.so*' -o -name 'libunwind.so*' \) -exec cp -a -t "bench/$sub" {} +
done
mkdir -p bench/envs/vkloader
ln -sfn /usr/lib/aarch64-linux-gnu/libvulkan.so.1 bench/envs/vkloader/libvulkan.so.1
for d in libero robocasa robotwin; do mkdir -p bench/envs/$d/bin; install -m755 simulator.sh bench/envs/$d/bin/python; done
mkdir -p bench/envs/robotwin/lib/python3.11/site-packages
ln -sfn /home/steward-benchmarks/envs/s3native/sapien bench/envs/robotwin/lib/python3.11/site-packages/sapien
chmod -R a+rX bench packages inside
