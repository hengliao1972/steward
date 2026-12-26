"""Rebuild the packaged GL8 project without Git, Ascriptor or a prior build."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .stage03_clip_project.coverage import HEADER, lower_projection

SOURCE = Path(__file__).resolve().parent
PROJECT = SOURCE.parent / "custom_op" / "project"
BASE = SOURCE / "stage03_clip_project" / "base_vec.h"
RECORD = "ascriptor_export.json"
PROJECTION = "op_kernel/" + HEADER
COMPILER = {"version": "0.6.0.dev0", "revision": "8222cd1"}
COMPILE_OPTION = "-ffp-contract=off"
NATIVE_OP = "sapien_batch_pbr_shade"
NATIVE = (
    f"op_host/{NATIVE_OP}.cpp", f"op_host/{NATIVE_OP}_tiling.h",
    f"op_kernel/{NATIVE_OP}.cpp", f"op_kernel/{NATIVE_OP}_vec.h",
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources():
    inputs = [SOURCE / name for name in ("project.py", "export_ascendc.py", "batch_dsl.py", "layout.py")]
    inputs.extend(SOURCE.glob("stage*/dsl.py"))
    inputs.extend(SOURCE / "stage09_texture_sample" / f"{name}.py" for name in ("sapien", "robotwin", "calvin"))
    inputs.extend(BASE.with_name(name) for name in ("coverage.py", "viewport.inc", BASE.name))
    return {p.relative_to(SOURCE).as_posix(): _sha(p) for p in sorted(inputs, key=Path.as_posix)}


def _files(project):
    return {p.relative_to(project).as_posix(): p for p in sorted(project.rglob("*"), key=Path.as_posix)
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc" and p != project / RECORD}


def _metadata(project):
    return {
        "ascriptor": COMPILER,
        "device": "b3",
        "compute_unit": "ascend910b",
        "compile_options": [COMPILE_OPTION],
        "source_sha256": _sources(),
        "project_sha256": {name: _sha(p) for name, p in _files(project).items()},
    }


def _check(expected, actual):
    for key in sorted(expected.keys() | actual.keys()):
        if expected.get(key) != actual.get(key):
            if isinstance(expected.get(key), dict) and isinstance(actual.get(key), dict):
                _check(expected[key], actual[key])
            raise ValueError(f"AscendC export mismatch: {key}")


def _validate_layout(project):
    manifests = {p.stem for p in (project / "manifests").glob("*.json")}
    if len(manifests) != 21 or NATIVE_OP in manifests:
        raise ValueError("Expected 21 Ascriptor manifests and a separate native PBR operator")
    for folder in ("op_host", "op_kernel"):
        if {p.stem for p in (project / folder).glob("*.cpp")} != manifests | {NATIVE_OP}:
            raise ValueError(f"Incomplete AscendC operator set in {folder}")


def _finalize(project, expected, refresh=False):
    _validate_layout(project)
    # Wheel installation and copies via Windows may strip the executable bit.
    for pattern in ("*.sh", "cmake/util/*.py"):
        for path in project.rglob(pattern):
            path.chmod(path.stat().st_mode | 0o111)
    record = _metadata(project)
    if expected is not None:
        if refresh:
            # Only hand-written PBR and GL8 inputs may change in an offline refresh.
            for name in ("coverage.py", "viewport.inc"):
                path = f"stage03_clip_project/{name}"
                expected["source_sha256"][path] = record["source_sha256"][path]
            for path in (*NATIVE, PROJECTION):
                expected["project_sha256"][path] = record["project_sha256"][path]
        _check(expected, record)
    (project / RECORD).write_bytes((json.dumps(record, indent=2) + "\n").encode())


def finalize_dsl_export(project):
    """Merge hand-written sources into a fresh 21-kernel Ascriptor export."""
    raw = project / PROJECTION
    if raw.read_text(encoding="utf8") != BASE.read_text(encoding="utf8"):
        raise ValueError("Ascriptor projection changed. Review the GL8 UB layout and update the baseline.")
    raw.write_bytes(lower_projection(raw.read_text(encoding="utf8")).encode())
    for name in NATIVE:
        target = project / name
        if target.exists():
            raise ValueError(f"Ascriptor export conflicts with native operator: {name}")
        copyfile(PROJECT / name, target)
    _finalize(project, None)


def snapshot(output=None, *, source=PROJECT, refresh=False):
    """Replay Stage 03 from its pre-GL8 header and validate every project file before publication."""
    expected = json.loads((source / RECORD).read_text(encoding="utf8"))
    if refresh and output is None:
        raise ValueError("Refreshing GL8 or PBR requires a separate output directory")
    if output is not None:
        output = Path(output).resolve()
        if output.exists() or output.is_relative_to(source.resolve()):
            raise ValueError(f"Choose a new directory outside the packaged project: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent if output is not None else None) as temp:
        project = Path(temp) / "project"
        for name, path in _files(source).items():
            if name == PROJECTION:
                continue
            dest = project / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(path, dest)
        generated = lower_projection(BASE.read_text(encoding="utf8")).encode()
        (project / PROJECTION).write_bytes(generated)
        _finalize(project, expected, refresh)
        if output is None:
            if (source / RECORD).read_bytes() != (project / RECORD).read_bytes():
                raise ValueError("Non-canonical Ascriptor export record")
            if (source / PROJECTION).read_bytes() != generated:
                raise ValueError(f"Stale packaged header: {PROJECTION}")
        else:
            project.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify the checkout including its GL8 header")
    mode.add_argument("--output", type=Path, help="Generate a verified 910B base project in a new directory")
    parser.add_argument("--refresh-extensions", action="store_true",
                        help="Allow changes to GL8 lowering, viewport template and hand-written PBR sources only")
    args = parser.parse_args()
    snapshot(args.output, refresh=args.refresh_extensions)
    print("Verified GL8 projection and 22 AscendC operators")


if __name__ == "__main__":
    main()
