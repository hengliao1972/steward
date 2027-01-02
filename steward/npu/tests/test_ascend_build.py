"""CPU-only checks for the packaged Ascend C build targets."""

import hashlib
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


    def test_sapien3_fine_mesh_overlay_is_checked_and_isolated(self):
        with patch.object(sys, "path", [str(t2_source_dir()), *sys.path]):
            from proxy2real_render.custom_op.build import _configure_sapien3_materials, _PROJECT, build

        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "project"
            with self.assertRaisesRegex(ValueError, "one SAPIEN"):
                build(Path(tmp), "", sapien2_normals=True, sapien3_materials=True)
            path = Path("op_kernel/sapien_batch_pbr_shade_vec.h")
            original = (_PROJECT / path).read_bytes()
            (project / path.parent).mkdir(parents=True)
            (project / path).write_bytes(original)
            digest = _configure_sapien3_materials(project)
            self.assertEqual(digest, hashlib.sha256((project / path).read_bytes()).hexdigest())
            self.assertEqual((_PROJECT / path).read_bytes(), original)
            with self.assertRaisesRegex(ValueError, "barycentric"):
                _configure_sapien3_materials(project)

    def test_transform_offsets_leave_partial_tiles_on_the_scalar_path(self):
        with patch.object(sys, "path", [str(t2_source_dir()), *sys.path]):
            from proxy2real_render.custom_op.build import _PROJECT
            from proxy2real_render.custom_op.sapien3_raster import configure_transform

        with tempfile.TemporaryDirectory() as tmp:
            kernel = Path(tmp) / "op_kernel"
            kernel.mkdir()
            for name in ("robocasa", "robo_twin"):
                src = _PROJECT / "op_kernel" / f"{name}_batch_transform_vertices_vec.h"
                shutil.copyfile(src, kernel / src.name)
            target = kernel / "robocasa_batch_transform_vertices_vec.h"
            digest = configure_transform(Path(tmp))
            self.assertEqual(digest, hashlib.sha256(target.read_bytes()).hexdigest())
            self.assertIn("pose_count <= 512 && valid == 128", target.read_text())
            self.assertEqual(target.read_text().count("SetVectorMask(1152)"), 34)
            self.assertEqual(target.read_text().count("(float)(4097.0f)"), 4)
            self.assertIn("else if (pose_count <= 512)", target.read_text())
            with self.assertRaisesRegex(ValueError, "vertex transform"):
                configure_transform(Path(tmp))

    def test_binning_changes_only_private_clip_and_pack_sources(self):
        with patch.object(sys, "path", [str(t2_source_dir()), *sys.path]):
            from proxy2real_render.custom_op.build import _PROJECT
            from proxy2real_render.custom_op.sapien3_raster import configure_binning

        with tempfile.TemporaryDirectory() as tmp:
            kernel = Path(tmp) / "op_kernel"
            kernel.mkdir()
            files = {"clip": "clip_project_groups", "pack": "pack_tile_spans"}
            for name in files.values():
                path = _PROJECT / "op_kernel" / f"robocasa_batch_{name}_vec.h"
                shutil.copyfile(path, kernel / path.name)
            hashes = configure_binning(Path(tmp))
            for key, name in files.items():
                target = kernel / f"robocasa_batch_{name}_vec.h"
                self.assertEqual(hashes[key], hashlib.sha256(target.read_bytes()).hexdigest())
                self.assertNotEqual(target.read_bytes(), (_PROJECT / "op_kernel" / target.name).read_bytes())
            clip = (kernel / "robocasa_batch_clip_project_groups_vec.h").read_text()
            self.assertLess(clip.index("if (xmin > xmax)"), clip.index("work.load(128 + candidate)"))
            self.assertIn("exempt.load(add_63)", clip)
            self.assertIn("3, 1, 1, 1, 32, 32, 16", clip)
            self.assertIn("vmin(work.ptr()", clip)
            self.assertIn("vmax(work[256].ptr()", clip)
            pack = (kernel / "robocasa_batch_pack_tile_spans_vec.h").read_text()
            self.assertIn("Min(first + 48, tiles_x)", pack)
            self.assertIn("job < mul_1 * views", pack)
            self.assertEqual(pack.count(" & 31) == 31"), 4)
            self.assertIn("shr_17 & -4", pack)
            self.assertIn("mbuf((uint64_t)(70144))", pack)
            tail = pack[pack.index("for (int32_t col_5 = first;"):]
            self.assertIn("shr_17 & 3", tail)
            self.assertIn("        }\n        PipeBarrier<PIPE_ALL>();\n    }", tail)
            with self.assertRaises(ValueError):
                configure_binning(Path(tmp))

    def test_grouped_raster_preserves_packet_tail_and_depth_order(self):
        with patch.object(sys, "path", [str(t2_source_dir()), *sys.path]):
            from proxy2real_render.custom_op.build import _PROJECT
            from proxy2real_render.custom_op.sapien3_raster import configure_tiles

        with tempfile.TemporaryDirectory() as tmp:
            path = Path("op_kernel/robocasa_batch_raster_tiles_linear_vec.h")
            original = (_PROJECT / path).read_bytes()
            target = Path(tmp) / path
            target.parent.mkdir()
            target.write_bytes(original)
            digest = configure_tiles(Path(tmp))
            self.assertEqual(digest, hashlib.sha256(target.read_bytes()).hexdigest())
            text = target.read_text()
            self.assertIn("count = Min(16, end - packet)", text)
            self.assertIn("item < count", text)
            self.assertIn("job < div * views", text)
            self.assertIn("tile = mod ? linear", text)
            self.assertEqual(text.count("vdiv("), original.count(b"vdiv("))
            self.assertEqual((_PROJECT / path).read_bytes(), original)
            with self.assertRaisesRegex(ValueError, "tile raster layout"):
                configure_tiles(Path(tmp))

    def test_sapien3_raster_rejects_a_second_application(self):
        with patch.object(sys, "path", [str(t2_source_dir()), *sys.path]):
            from proxy2real_render.custom_op.build import _configure_sapien3_materials, _PROJECT, build
            from proxy2real_render.custom_op.sapien3_raster import configure_raster

        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            with self.assertRaises(ValueError):
                build(project, "", sapien3_raster=True)
            path = Path("op_kernel/sapien_batch_pbr_shade_vec.h")
            (project / path.parent).mkdir()
            shutil.copyfile(_PROJECT / path, project / path)
            _configure_sapien3_materials(project)
            digest = configure_raster(project)
            self.assertEqual(digest, hashlib.sha256((project / path).read_bytes()).hexdigest())
            self.assertIn("max_levels == 1", (project / path).read_text())
            self.assertIn("frame_bits", (project / path).read_text())
            with self.assertRaisesRegex(ValueError, "raster shader"):
                configure_raster(project)
