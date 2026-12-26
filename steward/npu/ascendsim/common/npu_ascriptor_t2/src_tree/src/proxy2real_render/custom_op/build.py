"""Compile and install the packaged AscendC project with CANN."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from ..ascrip_kernels.project import PROJECT as _PROJECT, snapshot


_BUILD_AND_INSTALL = """
cann_path=$1
install_dir=$2
if [ -f "$cann_path/bin/setenv.bash" ]; then
    source "$cann_path/bin/setenv.bash"
fi
export ASCEND_HOME_PATH="$cann_path"
export BASE_LIBS_PATH="$cann_path"
bash -e build.sh
for package in build_out/custom_*.run; do
    bash "$package" --install-path="$install_dir"
done
"""


def _configure_target(project, compute_unit):
    """Retarget the build copy only. The packaged export stays on 910B."""
    if compute_unit == "ascend910b":
        return
    if compute_unit != "ascend910_93":
        raise ValueError(f"Unsupported Ascend compute unit: {compute_unit}")
    presets = project / "CMakePresets.json"
    config = json.loads(presets.read_text())
    config["configurePresets"][0]["cacheVariables"]["ASCEND_COMPUTE_UNIT"]["value"] = compute_unit
    presets.write_text(json.dumps(config, indent=4) + "\n")
    hosts = list((project / "op_host").glob("*.cpp"))
    if not hosts:
        raise ValueError("Missing Ascend C host registrations")
    for host in hosts:
        source = host.read_text()
        token = 'AddConfig("ascend910b",'
        if token not in source:
            raise ValueError(f"Missing 910B registration in {host}")
        host.write_text(source.replace(token, f'AddConfig("{compute_unit}",'))


def _record_build(output, cann_path, compute_unit):
    """Record the portable source identity and target binaries without absolute build paths."""
    project = output / "project"
    vendor = output / "custom_op/vendors/customize"
    if not (vendor / "op_api/lib/libcust_opapi.so").is_file():
        raise RuntimeError(f"CANN vendor library is missing. See {output / 'build.log'}")
    kernel_root = vendor / "op_impl/ai_core/tbe/kernel" / compute_unit
    kernels = {}
    for host in sorted((project / "op_host").glob("*.cpp")):
        objects = sorted((kernel_root / host.stem).glob("*.o"))
        if not objects or any(not obj.stat().st_size for obj in objects):
            raise RuntimeError(f"Missing {compute_unit} kernel {host.stem}. See {output / 'build.log'}")
        for obj in objects:
            kernels[obj.relative_to(kernel_root).as_posix()] = hashlib.sha256(obj.read_bytes()).hexdigest()
    version = Path(cann_path) / "compiler/version.info"
    lines = version.read_text().splitlines() if version.is_file() else ()
    record = {
        "base_export_sha256": hashlib.sha256((project / "ascriptor_export.json").read_bytes()).hexdigest(),
        "compute_unit": compute_unit,
        "compiler_version": next((s[8:] for s in lines if s.startswith("Version=")), None),
        "kernel_sha256": kernels,
    }
    (output / "build_record.json").write_bytes((json.dumps(record, indent=2) + "\n").encode())
    return vendor


def build(output, cann_path, *, compute_unit="ascend910b"):
    output = output.resolve()
    project = output / "project"
    install = output / "custom_op"
    if project.exists() or install.exists():
        raise ValueError(f"Choose a new build output directory: {output}")
    snapshot(project, source=_PROJECT)
    _configure_target(project, compute_unit)
    # Generated build.sh otherwise overrides CMAKE_BUILD_PARALLEL_LEVEL with nproc.
    script = project / "build.sh"
    script.write_text(script.read_text().replace('-j$(nproc)', '-j"${CMAKE_BUILD_PARALLEL_LEVEL}"'))
    install.mkdir()

    env = os.environ.copy()
    jobs = int(env.get("CMAKE_BUILD_PARALLEL_LEVEL") or env.get("MAX_JOBS") or 4)
    if jobs < 1:
        raise ValueError("CMAKE_BUILD_PARALLEL_LEVEL must be positive")
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = str(jobs)
    env.pop("CC", None)
    env.pop("CXX", None)
    env.setdefault("ASCEND_CUSTOM_OPP_PATH", "")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    log = output / "build.log"
    try:
        with log.open("w") as stream:
            subprocess.run(
                ["bash", "-ec", _BUILD_AND_INSTALL, "robocasa-build",
                 str(Path(cann_path).resolve()), str(install)],
                cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT,
                check=True, timeout=3600,
            )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"CANN build or install failed. See {log}") from exc

    return _record_build(output, cann_path, compute_unit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cann-path", default=os.environ.get("ASCEND_HOME_PATH"))
    parser.add_argument("--compute-unit", choices=("ascend910b", "ascend910_93"), default="ascend910b")
    args = parser.parse_args()
    if not args.cann_path:
        parser.error("Set ASCEND_HOME_PATH or pass --cann-path")
    print(f"Installed vendor: {build(args.output, args.cann_path, compute_unit=args.compute_unit)}")


if __name__ == "__main__":
    main()
