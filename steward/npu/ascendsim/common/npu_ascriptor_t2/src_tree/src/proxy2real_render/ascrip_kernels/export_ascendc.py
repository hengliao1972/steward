"""Export the batched AscendC rendering project."""

import argparse
import json
from importlib.metadata import distribution
from pathlib import Path
from shutil import copy2, rmtree
from tempfile import TemporaryDirectory

from ascriptor.devices import load as load_device
from ascriptor.runtime import compile_kernel
from ascriptor.runtime.opexec import aclnn_entry
from ascriptor.runtime.project import generate_project

from .layout import BATCH_MAX_VIEWS
from .project import COMPILE_OPTION, COMPILER, finalize_dsl_export
from .stage01_vertex_transform.dsl import robocasa_batch_transform_vertices, robo_twin_batch_transform_vertices
from .stage02_chunk_cull.dsl import (
    robocasa_batch_compact_visible_chunks,
    robocasa_batch_cull_chunks,
)
from .stage03_clip_project.dsl import (
    robocasa_batch_clip_project_groups,
    robocasa_batch_compact_projected_slots,
)
from .stage04_row_spans.dsl import (
    robocasa_batch_count_slot_bands,
    robocasa_batch_emit_row_spans,
    robocasa_batch_scan_slot_bands,
)
from .stage05_tile_binning.dsl import (
    robocasa_batch_count_tile_spans,
    robocasa_batch_index_tile_rows,
    robocasa_batch_pack_tile_spans,
    robocasa_batch_scan_tile_packets,
)
from .stage06_tile_raster.dsl import robocasa_batch_raster_tiles_linear, robo_twin_batch_raster_tiles_linear
from .stage07_shade_prepare.dsl import robocasa_batch_prepare_shading
from .stage09_texture_sample.dsl import (
    robocasa_batch_collect_frame_status,
    robocasa_batch_lod_sample,
)

from .stage09_texture_sample.calvin import calvin_batch_shade
from .stage09_texture_sample.robotwin import robo_twin_batch_shade
from .stage09_texture_sample.sapien import sapien_batch_shade


_KERNELS = (
    (robocasa_batch_transform_vertices, 40),
    (robo_twin_batch_transform_vertices, 40),
    (robocasa_batch_cull_chunks, 40),
    (robocasa_batch_compact_visible_chunks, BATCH_MAX_VIEWS),
    (robocasa_batch_clip_project_groups, 40),
    (robocasa_batch_compact_projected_slots, 40),
    (robocasa_batch_count_slot_bands, 40),
    (robocasa_batch_scan_slot_bands, BATCH_MAX_VIEWS),
    (robocasa_batch_emit_row_spans, 40),
    (robocasa_batch_index_tile_rows, 40),
    (robocasa_batch_count_tile_spans, 40),
    (robocasa_batch_scan_tile_packets, BATCH_MAX_VIEWS),
    (robocasa_batch_pack_tile_spans, 40),
    (robocasa_batch_raster_tiles_linear, 40),
    (robo_twin_batch_raster_tiles_linear, 40),
    (robocasa_batch_prepare_shading, 40),
    (robocasa_batch_lod_sample, 40),
    (sapien_batch_shade, 40),
    (robo_twin_batch_shade, 40),
    (calvin_batch_shade, 40),
    (robocasa_batch_collect_frame_status, BATCH_MAX_VIEWS),
)


def _cann_header_compat(kernel_dir):
    # CANN 8.5 uses a different guard for the core constants and namespaces
    # its packed INT4 type. Adapt the generated support header to the SDK.
    header = kernel_dir / "tensorutils_cce.h"
    text = header.read_text()
    text = text.replace(
        "#ifndef IMPL_UTILS_SYS_CONSTANTS_H",
        "#if !defined(IMPL_UTILS_SYS_CONSTANTS_H) && !defined(ASCENDC_KERNEL_MACROS_H)",
    )
    text = text.replace(
        "#if !defined(ASCRIP_HAVE_CANN_HEADERS)  // the CANN kernel_operator headers define int4b_t themselves",
        "#if defined(ASCRIP_HAVE_CANN_HEADERS) && defined(ASCENDC_KERNEL_MACROS_H)\n"
        "using AscendC::int4b_t;\n#elif !defined(ASCRIP_HAVE_CANN_HEADERS)",
    )
    header.write_text(text)


def _merge_sources(source, target):
    for subdir in ("op_host", "op_kernel"):
        for path in (source / subdir).iterdir():
            destination = target / subdir / path.name
            if destination.exists():
                if destination.read_bytes() != path.read_bytes():
                    raise RuntimeError(f"Incompatible generated source {subdir}/{path.name}")
            else:
                copy2(path, destination)


def _configure_project(project):
    _cann_header_compat(project / "op_kernel")
    cmake = project / "op_kernel/CMakeLists.txt"
    cmake.write_text(cmake.read_text().replace(
        "add_kernels_compile()",
        f"add_ops_compile_options(ALL OPTIONS {COMPILE_OPTION})\nadd_kernels_compile()",
    ))
    config = project / "cmake/config.cmake"
    config.write_text(config.read_text().replace(
        'if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)\n'
        '    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/latest CACHE PATH "")',
        'if (NOT ASCEND_CANN_PACKAGE_PATH)\n'
        '    set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")',
    ))


def _check_compiler(revision):
    compiler = distribution("ascriptor")
    if revision != COMPILER["revision"] or compiler.version != COMPILER["version"]:
        raise ValueError(f"Expected Ascriptor {COMPILER}, got {compiler.version} at {revision}")
    origin = json.loads(compiler.read_text("direct_url.json") or "{}")
    commit = origin.get("vcs_info", {}).get("commit_id")
    if commit and not commit.startswith(revision):
        raise ValueError("Installed Ascriptor commit differs from the requested revision")
    return compiler


def _copy_license(project, compiler):
    for file in compiler.files or ():
        if file.parts[-2:] == ("licenses", "LICENSE"):
            copy2(compiler.locate_file(file), project / "LICENSE.ascriptor")
            return
    raise ValueError("Ascriptor license missing from installed distribution")


def export_project(output, ascriptor_revision):
    compiler = _check_compiler(ascriptor_revision)
    output = output.resolve()
    if output.exists():
        raise ValueError(f"Choose a new AscendC project path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        combined = staging / "project"
        manifests = staging / "manifests"
        manifests.mkdir()
        device = "b3"
        compute_unit = load_device(device).compile_unit
        if compute_unit != "ascend910b":
            raise ValueError("Expected the 910B Ascriptor target")
        for kernel, blocks in _KERNELS:
            artifacts = compile_kernel(kernel, "cce", blocks=blocks, entry=aclnn_entry(kernel.name))
            if artifacts.metadata["device"] != device:
                raise ValueError(f"{kernel.name} must target {device}")
            generated = generate_project(
                artifacts, staging / kernel.name, cann_path="",
                compute_unit=compute_unit, block_dim=blocks,
            )
            (generated / "manifest.json").rename(manifests / f"{kernel.name}.json")
            if combined.exists():
                _merge_sources(generated, combined)
            else:
                generated.rename(combined)
        manifests.rename(combined / "manifests")
        for cache in combined.rglob("__pycache__"):
            rmtree(cache)
        _configure_project(combined)
        _copy_license(combined, compiler)
        finalize_dsl_export(combined)
        combined.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ascriptor-revision", required=True, help="Source revision of the installed compiler")
    args = parser.parse_args()
    print(f"Exported AscendC project: {export_project(args.output, args.ascriptor_revision)}")


if __name__ == "__main__":
    main()
