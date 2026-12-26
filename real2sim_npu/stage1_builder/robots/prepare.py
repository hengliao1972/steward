#!/usr/bin/env python3
"""Check or copy the pinned Panda and Piper assets for the 1214 reproduction."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "workspace.sha256"
MANIFEST_SHA = "10941e67003b926e1632e81e7481918c02c6f0ba0e625684424be13efc6e8cf9"
MODELS = {
    "panda": ("agentic_real2sim/assets/robot/franka_emika_panda/panda.xml",
              (9, 9, 8, 12, 9, 81, 67)),
    "piper": ("assets/robots/agilex_piper/piper.xml", (8, 8, 8, 10, 8, 20, 0)),
}
FIELDS = ("nq", "nv", "nu", "nbody", "njnt", "ngeom", "nmesh")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory():
    # Pin the expected inventory independently of all files in the source bundle.
    data = MANIFEST.read_text(encoding="utf-8")
    if hashlib.sha256(data.encode()).hexdigest() != MANIFEST_SHA:
        raise ValueError("workspace.sha256 differs from the pinned 1214 inventory")
    entries = {}
    for line in data.splitlines():
        digest, name = line.split("  ", 1)
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or rel in entries:
            raise ValueError(f"invalid inventory path {name}")
        entries[rel] = digest
    if len(entries) != 71:
        raise ValueError("incomplete asset inventory")
    return entries


def checked_path(root, rel):
    """Confine every read and write below the selected root."""
    path = root
    for part in rel.parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"symlink in asset path {path}")
        if path.exists() and path != root / rel and not path.is_dir():
            raise ValueError(f"expected directory {path}")
    return path


def inspect(root, entries, allow_missing=False):
    missing = []
    if root.exists() and not root.is_dir():
        raise ValueError(f"expected workspace directory {root}")
    for rel, expected in entries.items():
        path = checked_path(root, rel)
        if not path.exists():
            missing.append(rel)
        elif not path.is_file() or sha(path) != expected:
            raise ValueError(f"unexpected asset or SHA-256 mismatch at {path}")
    if missing and not allow_missing:
        raise ValueError(f"{len(missing)} missing files, first is {root / missing[0]}")
    return missing


def probe(root):
    try:
        import mujoco as mj
    except ImportError as exc:
        raise ValueError("MuJoCo is required for loading. Use --hash-only for file checks.") from exc
    result = {"mujoco": mj.__version__, "models": {}}
    for name, (path, expected) in MODELS.items():
        model = mj.MjModel.from_xml_path(str(root / path))
        counts = tuple(int(getattr(model, key)) for key in FIELDS)
        if counts != expected:
            raise ValueError(f"{name} structure mismatch {counts}, expected {expected}")
        state = mj.MjData(model)
        mj.mj_forward(model, state)
        mj.mj_step(model, state)
        if not all(math.isfinite(float(x)) for x in (*state.qpos, *state.qvel)):
            raise ValueError(f"{name} has nonfinite state")
        if state.time <= 0 or any(state.warning.number):
            raise ValueError(f"{name} did not advance without warnings")
        result["models"][name] = dict(zip(FIELDS, counts))
    return result


def copy_one(source, workspace, rel, expected):
    target = checked_path(workspace, rel)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Publish only complete, verified bytes. Hard-linking fails if target now exists.
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".robot-") as tmp:
        with checked_path(source, rel).open("rb") as stream:
            shutil.copyfileobj(stream, tmp)
        tmp.flush()
        if sha(Path(tmp.name)) != expected:
            raise ValueError(f"source file changed during copy {rel}")
        os.link(tmp.name, target)


def prepare(workspace, source=None, hash_only=False, source_workspace=None):
    entries = inventory()
    workspace = Path(workspace).expanduser().resolve()
    new = []
    if source is not None and source_workspace is not None:
        raise ValueError("choose one source")
    if source is not None or source_workspace is not None:
        if source_workspace is not None:
            source = Path(source_workspace).expanduser().resolve()
        else:
            bundle = Path(source).expanduser().resolve()
            source = checked_path(bundle, Path("workspace"))
        if source == workspace or source in workspace.parents:
            raise ValueError("choose a separate destination outside the source, or use --check")
        inspect(source, entries)
        new = inspect(workspace, entries, allow_missing=True)
        if new and not hash_only:
            probe(source)
        for rel in new:
            copy_one(source, workspace, rel, entries[rel])
    inspect(workspace, entries)
    report = {"workspace": str(workspace), "verified": len(entries), "installed": len(new),
              "mode": "hash-only" if hash_only else "hash-and-load"}
    if not hash_only:
        report.update(probe(workspace))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="private bundle containing workspace/")
    mode.add_argument("--source-workspace", type=Path,
                      help="existing workspace to read the 71 pinned assets from")
    mode.add_argument("--check", action="store_true", help="verify a workspace without writing")
    parser.add_argument("--workspace", default=os.environ.get("R2S_WORKSPACE"),
                        help="workspace root, defaults to R2S_WORKSPACE")
    parser.add_argument("--hash-only", action="store_true", help="skip MuJoCo loading and stepping")
    args = parser.parse_args()
    if not args.workspace:
        parser.error("specify --workspace or set R2S_WORKSPACE")
    try:
        os.umask(0o077)
        report = prepare(args.workspace, args.source, args.hash_only, args.source_workspace)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"robot preparation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
