"""Offline tests of the installer and the selected, compiled DSH tools."""

import argparse
from pathlib import Path
import subprocess
import tempfile
import unittest

from install_dsh import DEFAULT_DSH, END, ENTRY, HERE, INDEX, install, render


class InstallerTest(unittest.TestCase):
    def test_reinstall_and_reject_invalid_targets(self):
        fixture = ENTRY + "\n    return stock();\n}\n" + "\n".join(
            f"function {name}() {{}}" for name in ("pythonTool", "pluginTools", "standardTools", "receiptView")
        ) + "\nconst tools = egoTools(ctx.ego, profile, ctx.attachments);\n"
        with tempfile.TemporaryDirectory() as folder:
            dsh = Path(folder)
            path = dsh / INDEX
            path.parent.mkdir(parents=True)
            path.write_text(fixture, encoding="utf8")
            install(dsh)
            first = path.read_bytes()
            install(dsh)
            self.assertEqual(path.read_bytes(), first)
            self.assertIn("return stock();", first.decode())
            for broken in ("// unknown build", first.decode().replace(END, ""), fixture * 2):
                path.write_text(broken, encoding="utf8")
                with self.assertRaises(ValueError):
                    install(dsh)
                self.assertEqual(path.read_text(encoding="utf8"), broken)


def check(dsh: Path) -> None:
    target = (dsh / INDEX).resolve()
    source = target.read_text(encoding="utf8")
    if source != render(source):
        raise ValueError("Missing or outdated selection. Run install_dsh.py on this build.")
    client = (dsh / "packages/dsh-ego-runtime-client/lib/index.js").resolve(strict=True)
    for suite in ("hooks", "lite"):
        subprocess.run(["node", str(HERE / suite / "test_tools.mjs"), target.as_uri(), client.as_uri()],
                       check=True, timeout=60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dsh", nargs="?", type=Path, default=DEFAULT_DSH)
    args = parser.parse_args()
    result = unittest.main(argv=["test_dsh.py"], exit=False)
    if not result.result.wasSuccessful():
        raise SystemExit(1)
    check(args.dsh)
