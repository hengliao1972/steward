"""Run the selected, checksum-pinned robot port inside its simulator environment."""

from pathlib import Path
import runpy
import sys


def main():
    """Keep the port's arguments and evaluator, adding only host compatibility hooks."""
    name = sys.argv.pop(1)
    entry = Path(sys.argv[1]).resolve()
    root = Path.cwd()
    sys.path.insert(0, str(entry.parent))
    if name == "metaworld":
        runpy.run_path(str(Path(__file__).parent / "world/metaworld_phase1.py"), run_name="__main__")
        return
    if name in ("libero", "libero-plus", "libero-pro"):
        from windows_libero import prepare
        prepare(name, root)
    if name == "vlabench":
        from windows_rrt import prepare_vlabench
        prepare_vlabench()
    if name == "molmospaces":
        from windows_molmo import prepare
        prepare()
    if name == "maniskill3":
        from windows_sapien import prepare
        prepare()
    sys.argv.pop(0)
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
