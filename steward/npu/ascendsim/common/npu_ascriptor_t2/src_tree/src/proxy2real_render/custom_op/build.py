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


def _record_build(output, cann_path, compute_unit, *, edge_headers=None, normal_header=None, material_header=None, raster_header=None, transform_header=None, tile_header=None, binning_headers=None):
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
    if edge_headers is not None:
        record["shared_edge_sha256"] = edge_headers
    if normal_header is not None:
        record["sapien2_normal_sha256"] = normal_header
    if material_header is not None:
        record["sapien3_materials_sha256"] = material_header
    if raster_header is not None:
        record["sapien3_raster_sha256"] = raster_header
    if binning_headers:
        for key, digest in binning_headers.items():
            record[f"sapien3_{key}_sha256"] = digest
    if tile_header is not None:
        record['sapien3_tiles_sha256'] = tile_header
    if transform_header is not None:
        record["sapien3_transform_sha256"] = transform_header
    (output / "build_record.json").write_bytes((json.dumps(record, indent=2) + "\n").encode())
    return vendor


def _configure_sapien3_materials(project):
    """Keep sub-millimetre UVs. The squared cross product is in metres to the fourth."""
    header = project / "op_kernel/sapien_batch_pbr_shade_vec.h"
    selector = "(feature_flags & 128) ? 1e-30f : 1e-12f"
    source = header.read_text()
    if source.count(selector) != 1:
        raise ValueError("Unexpected barycentric denominator in SapienBatchPbrShade")
    derived = source.replace(selector, "1e-30f").encode()
    header.write_bytes(derived)
    return hashlib.sha256(derived).hexdigest()


def build(output, cann_path, *, compute_unit="ascend910b", shared_edges=False, sapien2_normals=False,
          sapien3_materials=False, sapien3_raster=False):
    if sapien3_raster and not sapien3_materials:
        raise ValueError("SAPIEN raster specialization requires --sapien3-materials")
    if sapien2_normals and sapien3_materials:
        raise ValueError("Select one SAPIEN shader version")
    output = output.resolve()
    project = output / "project"
    install = output / "custom_op"
    if project.exists() or install.exists():
        raise ValueError(f"Choose a new build output directory: {output}")
    snapshot(project, source=_PROJECT)
    edge_headers = None
    if shared_edges:
        from .shared_edges import configure_shared_edges
        edge_headers = configure_shared_edges(project)
    normal_header = None
    if sapien2_normals:
        from .sapien2_normals import configure_sapien2_normals
        normal_header = configure_sapien2_normals(project)
    material_header = _configure_sapien3_materials(project) if sapien3_materials else None
    raster_header = transform_header = tile_header = binning_headers = None
    if sapien3_raster:
        from .sapien3_raster import configure_binning, configure_raster, configure_tiles, configure_transform
        binning_headers = configure_binning(project)
        tile_header = configure_tiles(project)
        transform_header = configure_transform(project)
        raster_header = configure_raster(project)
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

    return _record_build(output, cann_path, compute_unit, edge_headers=edge_headers, normal_header=normal_header,
                         material_header=material_header, raster_header=raster_header,
                         transform_header=transform_header, tile_header=tile_header,
                         binning_headers=binning_headers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cann-path", default=os.environ.get("ASCEND_HOME_PATH"))
    parser.add_argument("--compute-unit", choices=("ascend910b", "ascend910_93"), default="ascend910b")
    parser.add_argument("--shared-edges", action="store_true",
                        help="Use conservative row spans and three direct edge tests for X5 geometry")
    parser.add_argument("--sapien2-normals", action="store_true",
                        help="Support SAPIEN 2 surface normals and filtering in SapienBatchPbrShade")
    parser.add_argument("--sapien3-materials", action="store_true",
                        help="Preserve UV interpolation on fine SAPIEN 3 meshes")
    parser.add_argument("--sapien3-raster", action="store_true",
                        help="Use native RGB truncation and specialize one-level texture atlases")
    args = parser.parse_args()
    if not args.cann_path:
        parser.error("Set ASCEND_HOME_PATH or pass --cann-path")
    vendor = build(args.output, args.cann_path, compute_unit=args.compute_unit, shared_edges=args.shared_edges,
                   sapien2_normals=args.sapien2_normals, sapien3_materials=args.sapien3_materials,
                   sapien3_raster=args.sapien3_raster)
    print(f"Installed vendor: {vendor}")


if __name__ == "__main__":
    main()
