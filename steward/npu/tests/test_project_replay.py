"""Offline regression tests for the complete GL8 and PBR export."""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from steward_npu.renderer_tex.paths import t2_source_dir


class ProjectReplayTest(unittest.TestCase):
    def setUp(self):
        with patch.object(sys, "path", [str(t2_source_dir()), *sys.path]):
            from proxy2real_render.ascrip_kernels import project
            from proxy2real_render.custom_op import build

        self.p, self.build = project, build
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.source = self.root / "snapshot"
        self.output = self.root / "export"
        shutil.copytree(project.PROJECT, self.source)

    def assert_matches_checkout(self, directory):
        expected = self.p._files(self.p.PROJECT)
        actual = self.p._files(directory)
        self.assertEqual(expected.keys(), actual.keys())
        for name in expected:
            self.assertEqual(expected[name].read_bytes(), actual[name].read_bytes(), name)
        self.assertEqual((directory / self.p.RECORD).read_bytes(), (self.p.PROJECT / self.p.RECORD).read_bytes())

    def test_recreate_missing_projection_and_restore_script_permissions(self):
        self.p.snapshot()
        (self.source / self.p.PROJECTION).unlink()
        script = "cmake/util/gen_ops_filter.sh"
        (self.source / script).chmod(0o644)
        self.p.snapshot(self.output, source=self.source)
        self.assert_matches_checkout(self.output)
        if os.name == "posix":
            self.assertTrue(os.access(self.output / script, os.X_OK))
            self.assertFalse(os.access(self.source / script, os.X_OK))
        with self.assertRaisesRegex(ValueError, "new directory"):
            self.p.snapshot(self.output, source=self.source)

    def test_recompose_native_pbr_and_gl8_from_the_base_project(self):
        # Model the hand-off after Ascriptor has generated its 21 standard operators.
        (self.source / self.p.RECORD).unlink()
        for name in self.p.NATIVE:
            (self.source / name).unlink()
        shutil.copyfile(self.p.BASE, self.source / self.p.PROJECTION)
        self.p.finalize_dsl_export(self.source)
        self.assert_matches_checkout(self.source)

    def test_reject_conflicting_operator_and_incompatible_projection(self):
        with self.assertRaisesRegex(ValueError, "projection changed"):
            self.p.finalize_dsl_export(self.source)
        shutil.copyfile(self.p.BASE, self.source / self.p.PROJECTION)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.p.finalize_dsl_export(self.source)

    def test_refresh_permits_only_reviewed_extension_inputs(self):
        pbr = self.p.NATIVE[-1]
        with (self.source / pbr).open("ab") as f:
            f.write(b"// local PBR change\n")
        with self.assertRaisesRegex(ValueError, "sapien_batch_pbr_shade_vec.h"):
            self.p.snapshot(self.output, source=self.source)
        self.assertFalse(self.output.exists())
        self.p.snapshot(self.output, source=self.source, refresh=True)
        self.p.snapshot(source=self.output)
        record = json.loads((self.output / self.p.RECORD).read_text())
        self.assertEqual(record["project_sha256"][pbr], self.p._sha(self.source / pbr))
        (self.source / "build.sh").write_text("exit 1\n")
        with self.assertRaisesRegex(ValueError, "build.sh"):
            self.p.snapshot(self.root / "bad", source=self.source, refresh=True)
        self.assertFalse((self.root / "bad").exists())

    def test_check_detects_stale_header_or_dsl(self):
        (self.source / self.p.PROJECTION).write_text("stale\n")
        with self.assertRaisesRegex(ValueError, "Stale packaged header"):
            self.p.snapshot(source=self.source)
        sources = self.p._sources()
        sources["stage03_clip_project/dsl.py"] = "changed"
        with patch.object(self.p, "_sources", return_value=sources):
            with self.assertRaisesRegex(ValueError, "dsl.py"):
                self.p.snapshot(self.output, source=self.source, refresh=True)
        self.assertFalse(self.output.exists())

    def test_missing_host_registration_stops_before_cann(self):
        (self.source / self.p.NATIVE[0]).unlink()
        with patch.object(self.build, "_PROJECT", self.source), patch.object(self.build.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "op_host"):
                self.build.build(self.output, self.root)
            run.assert_not_called()

    def test_build_record_requires_all_kernels(self):
        unit = "ascend910b"
        self.p.snapshot(self.output / "project")
        vendor = self.output / "custom_op/vendors/customize"
        lib = vendor / "op_api/lib/libcust_opapi.so"
        lib.parent.mkdir(parents=True)
        lib.touch()
        for cpp in (self.source / "op_host").glob("*.cpp"):
            obj = vendor / "op_impl/ai_core/tbe/kernel" / unit / cpp.stem / "kernel.o"
            obj.parent.mkdir(parents=True)
            obj.write_bytes(b"object")
            if cpp.stem == self.p.NATIVE_OP:
                pbr = obj
        self.build._record_build(self.output, self.root, unit)
        record = json.loads((self.output / "build_record.json").read_text())
        self.assertEqual(len(record["kernel_sha256"]), 22)
        pbr.unlink()
        with self.assertRaisesRegex(RuntimeError, "sapien_batch_pbr_shade"):
            self.build._record_build(self.output, self.root, unit)


if __name__ == "__main__":
    unittest.main()
