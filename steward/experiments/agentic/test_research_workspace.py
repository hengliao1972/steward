"""Synthetic study roots only. No model, robot, network or evaluation data."""

from pathlib import Path
import os
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research_workspace import Workspace, patch_sha256, readable_files, validate_patch

EGO = "src/steward/ego/"
SAM = EGO + "segmenter.py"
ADD = EGO + "query_vocabulary.py"
CONF = "config/ego_research_tools.json"
TRACE = "evidence/b-libero-42/frames/1/"
JS = "experiments/agentic/dsh/lite_tools.js"
TS = "dsh/packages/dsh-tool-ego/src/index.ts"


def put(root, path, data):
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data.encode("utf-8"))
    return p


class TestResearchWorkspace(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source"
        self.root = Path(tmp.name) / "workspace"
        self.body = 'def prompts():\n    return ["cup", "plate"]\n'
        put(self.source, SAM, self.body.replace("\n", "\r\n"))

    def test_projection_and_line_numbers(self):
        allowed = {
            SAM,
            JS,
            TS,
            EGO + "python_worker.py",
            EGO + "lite_core_rules.py",
            EGO + "plus_bench_hooks.py",
            "config/segmentation.toml",
        }
        for p in allowed - {SAM}:
            put(self.source, p, "# interface\n")
        hidden = [
            "src/steward/world/test.py",
            "src/steward/benchmark.py",
            "src/steward/assets/payload",
            EGO + "secret.py",
            "experiments/agentic/verifier_only_v2.json",
            "experiments/agentic/trial.py",
            "config/perception-services.toml",
            ".env",
        ]
        for p in hidden:
            put(self.source, p, "KEEP_OUT")
        ws = Workspace(self.source, self.root)
        self.assertEqual(sorted(allowed), readable_files(self.source))
        self.assertEqual(ws.list(), sorted(allowed))
        self.assertEqual(ws.read(SAM, 2, 1), '    return ["cup", "plate"]\n')
        self.assertIn(f"{SAM}:2:", ws.search("CUP", EGO))
        self.assertEqual(ws.search("KEEP_OUT"), "")
        for p in hidden:
            self.assertFalse((self.root / p).exists())
            with self.assertRaises(ValueError):
                ws.read(p)
        self.assertEqual(ws.snapshot(), dict(changes={}, diff="", sha256=patch_sha256({})))

    def test_incremental_edits_and_resume(self):
        ws = Workspace(self.source, self.root)
        ws.edit(SAM, "cup", "bowl")
        ws.write(ADD, "name = '测试'")
        ws.write("scratch/replay.py", "raise RuntimeError('not executed')\n")
        ws.write(CONF, "{}")
        actual = ws.snapshot()
        self.assertEqual(set(actual["changes"]), {ADD, SAM, CONF})
        self.assertIn("+++ b/" + SAM, actual["diff"])
        self.assertIn("--- /dev/null", actual["diff"])
        self.assertIn("\\ No newline at end of file", actual["diff"])
        self.assertEqual(actual["sha256"], patch_sha256(dict(reversed(list(actual["changes"].items())))))
        self.assertNotIn("scratch", actual["diff"])
        self.assertEqual((self.source / SAM).read_text(), self.body)
        self.assertEqual(Workspace(self.source, self.root).snapshot(), actual)

    def test_relative_to_parent_and_frozen_source(self):
        parent = {SAM: self.body.replace("cup", "mug"), ADD: "a = 1\n"}
        ws = Workspace(self.source, self.root, parent)
        self.assertEqual(ws.changes(), parent)
        self.assertEqual(ws.diff(), "")
        ws.edit(SAM, "mug", "cup")
        self.assertEqual(ws.changes(), {ADD: "a = 1\n"})
        self.assertIn('-    return ["mug"', ws.diff())
        self.assertIn('+    return ["cup"', ws.diff())
        self.assertNotIn(ADD, ws.diff())
        with self.assertRaisesRegex(ValueError, "Source or parent"):
            Workspace(self.source, self.root)
        put(self.source, SAM, "observation = 1\n")
        with self.assertRaisesRegex(ValueError, "Source or parent"):
            Workspace(self.source, self.root, parent)

    def test_old_text_must_match_once_including_overlap(self):
        ws = Workspace(self.source, self.root)
        ws.write(ADD, "# aaa")
        for old in ["aa", "a", "", "absent"]:
            with self.assertRaises(ValueError):
                ws.edit(ADD, old, "b")
        self.assertEqual(ws.read(ADD), "# aaa")

    def test_evidence_is_read_only_and_never_published(self):
        put(self.root, TRACE + "result.json", '{"state":"unknown"}')
        ws = Workspace(self.source, self.root)
        put(self.root, TRACE + "f0.npz", "binary")
        self.assertIn(TRACE + "result.json", ws.search("unknown", "evidence"))
        self.assertIn(TRACE + "f0.npz", ws.list("evidence/"))
        with self.assertRaises(ValueError):
            ws.read(TRACE + "f0.npz")
        with self.assertRaises(ValueError):
            ws.edit(TRACE + "result.json", "unknown", "ok")
        with self.assertRaises(ValueError):
            ws.read("evidence/h-libero-42/index.json")
        self.assertEqual(ws.changes(), {})

    def test_protected_files_and_noncanonical_paths(self):
        paths = [
            TS,
            JS,
            EGO + "server.py",
            EGO + "plugin_worker.py",
            EGO + "lite_policy_core.py",
            EGO + "lite_core_rules.py",
            "experiments/agentic/campaign96.py",
            EGO + "identity.py",
            "src/steward/world/query.py",
            "src/steward/benchmark.py",
            "config/secrets.toml",
        ]
        for p in paths:
            put(self.source, p, "")
        ws = Workspace(self.source, self.root)
        for p in paths + [
            "/" + SAM,
            "./" + SAM,
            "scratch/../" + SAM,
            SAM.replace("/", "\\"),
            SAM + ":stream",
            "C:/" + SAM,
            EGO + "CON.py",
            EGO + "x.py.",
            "scratch//a.py",
            "scratch/./a.py",
            "scratch/x.sh",
            "scratch/.env",
            EGO + "tester.py/../valid.py",
            EGO + "test_a.py",
            "scratch/x\x00.py",
        ]:
            with self.subTest(p=p):
                with self.assertRaises(ValueError):
                    ws.write(p, "X")
                with self.assertRaises(ValueError):
                    validate_patch(self.source, {p: "X"})
        put(self.root, EGO + "server.py", "# replaced")
        with self.assertRaisesRegex(ValueError, "read-only"):
            ws.changes()

    def test_candidate_syntax_size_and_no_execution(self):
        ws = Workspace(self.source, self.root)
        validate_patch(self.source, {SAM: "raise RuntimeError('not executed')\n"})
        for bad in [
            {SAM: "def "},
            {SAM: "return 1"},
            {CONF: "{"},
            {SAM: "a\x00b"},
            {ADD: b"raw"},
            {ADD: "#" * 2_000_000},
            {EGO + f"x{i}.py": "" for i in range(25)},
        ]:
            with self.assertRaises(ValueError):
                validate_patch(self.source, bad)
        with self.assertRaises(ValueError):
            ws.write("scratch/x.py", "x" * 150_000)
        with self.assertRaises(ValueError):
            ws.read(SAM, start=0)
        with self.assertRaises(ValueError):
            ws.read(SAM, limit=501)

    def test_runtime_algorithms_change_without_replacing_protected_methods(self):
        for mod in (
            "universal_runtime",
            "universal_lite",
            "universal_plus",
            "universal_objects",
            "lite_motion",
        ):
            name = EGO + mod + ".py"
            original = "class Robot:\n    def stop(self): return True\n    def bias(self): return 2\n"
            put(self.source, name, original)
            validate_patch(
                self.source, {name: original.replace("bias(self): return 2", "bias(self): return 1")}
            )
            with self.assertRaisesRegex(ValueError, "Protected"):
                validate_patch(self.source, {name: original.replace("True", "False")})

    def simulate_link(self, target, mode, count=1):
        # Windows sandboxes can deny link creation. Still exercise the lstat branch.
        real = Path.lstat

        def lstat(path):
            if path == target:
                return SimpleNamespace(st_mode=mode, st_nlink=count)
            return real(path)

        self.enterContext(patch.object(Path, "lstat", lstat))

    def test_broker_refuses_hard_links(self):
        ws = Workspace(self.source, self.root)
        original = put(self.source, "private.file", "private")
        try:
            os.link(original, self.root / ADD)
        except PermissionError:
            self.simulate_link(self.root / ADD, stat.S_IFREG, count=2)
        with self.assertRaises(ValueError):
            ws.read(ADD)
        with self.assertRaises(ValueError):
            ws.write(ADD, "replaced")
        self.assertEqual(original.read_text(), "private")

    def test_broker_refuses_symlinked_parent_directories(self):
        ws = Workspace(self.source, self.root)
        outside = self.root.parent / "outside"
        put(outside, "action.py", "do_not_read")
        try:
            (self.root / "scratch/link").symlink_to(outside, target_is_directory=True)
        except OSError as err:
            if getattr(err, "winerror", None) not in (5, 1314):
                raise
            self.simulate_link(self.root / "scratch/link", stat.S_IFLNK)
        with self.assertRaises(ValueError):
            ws.write("scratch/link/action.py", "overwritten")
        with self.assertRaises(ValueError):
            ws.read("scratch/link/action.py")
        self.assertEqual((outside / "action.py").read_text(), "do_not_read")


if __name__ == "__main__":
    unittest.main()
