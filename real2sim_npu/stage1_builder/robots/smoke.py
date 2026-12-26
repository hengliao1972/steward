"""Exercise the offline installer in a disposable workspace. The input is read-only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PREPARE = Path(__file__).with_name("prepare.py").resolve()


def invoke(out, *options, failure=None):
    proc = subprocess.run([sys.executable, "-B", str(PREPARE), *map(str, options)],
                          env=dict(os.environ, R2S_WORKSPACE=str(out)), text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if failure:
        if proc.returncode != 1 or failure not in proc.stderr:
            raise RuntimeError(f"expected rejection for {failure}, got {proc.stdout} {proc.stderr}")
        return
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout)


def require(value, expected):
    if value != expected:
        raise RuntimeError(f"expected {expected}, got {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--source-workspace", type=Path)
    args = parser.parse_args()
    option = "--source-workspace" if args.source_workspace else "--source"
    source = (args.source_workspace or args.source).resolve()
    workspace = source if args.source_workspace else source / "workspace"
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="r2s-robot-test-") as tmp:
        root = Path(tmp)
        out = root / "target"
        invoke(out, "--check", "--hash-only", failure="missing files")
        require(out.exists(), False)
        result = invoke(out, option, source)
        require((result["verified"], result["installed"]), (71, 71))
        require(invoke(out, "--check")["models"], result["models"])
        require(invoke(out, option, source)["installed"], 0)
        piper = Path("assets/robots/agilex_piper/piper.xml")
        victim = out / piper
        victim.write_bytes(b"deliberately corrupted temporary file")
        invoke(out, "--check", "--hash-only", failure="SHA-256 mismatch")
        invoke(out, option, source, "--hash-only", failure="SHA-256 mismatch")
        require(victim.read_bytes(), b"deliberately corrupted temporary file")
        victim.unlink()
        require(invoke(out, option, source, "--hash-only")["installed"], 1)
        trap = root / "symlink-test"
        trap.mkdir()
        (trap / "assets").symlink_to(workspace / "assets", target_is_directory=True)
        invoke(trap, option, source, "--hash-only", failure="symlink")
        require((trap / "agentic_real2sim").exists(), False)
        require(invoke(workspace, "--check", "--hash-only")["verified"], 71)
        invoke(workspace, "--source-workspace", workspace, failure="separate destination")
        invoke(workspace / "forbidden", "--source-workspace", workspace, failure="separate destination")
        require(invoke(root / "clone", "--source-workspace", out)["installed"], 71)
        del result["workspace"]
        result["checks"] = ["empty_read_only", "clean_install", "both_models_loaded_and_stepped",
                            "repeat_install", "digest_failure", "conflict_preserved",
                            "missing_file_repaired", "symlink_rejected_before_copy", "source_unchanged",
                            "source_overlap_rejected", "workspace_clone"]
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
