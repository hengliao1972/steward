"""Register the three opt-in robot tool sets in a compiled Steward DSH copy."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import stat
import tempfile

HERE = Path(__file__).resolve().parent
DEFAULT_DSH = HERE.parents[1] / "dsh"
INDEX = Path("packages/dsh-tool-ego/lib/index.js")
ENTRY = "function profileTools(ego, profile, attachments) {"
GATE = """    // Begin Steward experimental dispatcher
    switch (process.env.STEWARD_EGO_ENGINE?.trim().toLowerCase()) {
        case "bridge": return portTools(ego, profile, attachments);
        case "universal_plus": return universalPlusTools(ego, profile, attachments);
        case "universal_lite": return universalLiteTools(ego, profile, attachments);
    }
    // End Steward experimental dispatcher"""
BEGIN = "// Begin Steward experimental robot tools"
END = "// End Steward experimental robot tools"
FILES = ("port-tools.js", "plus_tools.js", "lite_tools.js")


def render(source: str) -> str:
    """Replace only this installer's own appendix. Leave the stock factory intact."""
    if BEGIN in source or END in source:
        if (source.count(BEGIN) != 1 or source.count(END) != 1 or
                not source.rstrip().endswith(END) or source.count(ENTRY + "\n" + GATE) != 1):
            raise ValueError("Incomplete or modified experimental DSH tools. Rebuild DSH first.")
        source = source.split(BEGIN, 1)[0].replace(ENTRY + "\n" + GATE, ENTRY)
    if any(marker in source for marker in (
        "Steward experimental dispatcher", "function portTools(", "function universalPlusTools(",
        "function universalLiteTools(",
    )):
        raise ValueError("Unexpected prior installation. Rebuild DSH before installing.")
    if (source.count(ENTRY) != 1 or
            source.count("const tools = egoTools(ctx.ego, profile, ctx.attachments);") != 1 or
            not all("function " + name + "(" in source for name in
                    ("pythonTool", "pluginTools", "standardTools", "receiptView"))):
        raise ValueError("Incompatible DSH build. Build the tool package from this checkout.")
    tools = "\n\n".join((HERE / "dsh" / name).read_text(encoding="utf8").rstrip() for name in FILES)
    main = source.replace(ENTRY, ENTRY + "\n" + GATE).rstrip()
    return f"{main}\n\n{BEGIN}\n{tools}\n{END}\n"


def install(dsh: Path) -> Path:
    root = dsh.resolve()
    target = root / INDEX
    if target.is_symlink() or not target.resolve().is_relative_to(root):
        raise ValueError("Use a local DSH build inside the selected directory.")
    if not target.is_file():
        raise FileNotFoundError(f"Build Steward DSH first. Missing {target}")
    source = target.read_text(encoding="utf8")
    updated = render(source)
    if updated == source:
        return target
    mode = stat.S_IMODE(target.stat().st_mode)
    # Replace one directory entry, even if an experiment copied the file by hard link.
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / target.name
        tmp.write_text(updated, encoding="utf8", newline="\n")
        tmp.chmod(mode)
        os.replace(tmp, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dsh", nargs="?", type=Path, default=DEFAULT_DSH, help="built steward/dsh directory")
    print(install(parser.parse_args().dsh))
