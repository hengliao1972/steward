"""CPU-only checks for the packaged Ascend C build targets."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from steward_npu.renderer_tex.paths import t2_source_dir


class ComputeUnitTest(unittest.TestCase):
    def test_a3_registration_changes_only_the_private_build_copy(self):
        with patch.object(sys, "path", [str(t2_source_dir()), *sys.path]):
            from proxy2real_render.custom_op.build import _configure_target, _PROJECT

        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "project"
            shutil.copytree(_PROJECT, project)
            presets = project / "CMakePresets.json"
            _configure_target(project, "ascend910b")
            self.assertEqual(presets.read_bytes(), (_PROJECT / presets.name).read_bytes())
            with self.assertRaisesRegex(ValueError, "compute unit"):
                _configure_target(project, "unknown")
            _configure_target(project, "ascend910_93")
            params = json.loads(presets.read_text())["configurePresets"][0]["cacheVariables"]
            self.assertEqual(params["ASCEND_COMPUTE_UNIT"]["value"], "ascend910_93")
            for host in (project / "op_host").glob("*.cpp"):
                self.assertIn('AddConfig("ascend910_93",', host.read_text())
                self.assertIn('AddConfig("ascend910b",', (_PROJECT / "op_host" / host.name).read_text())
