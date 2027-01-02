"""CPU-only tests of the T2 texture backend adapter; no accelerator or worker process is started."""

import importlib.util
import io
import json
import os
import pickletools
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import mujoco
import numpy as np

from steward_npu.renderer_tex import codes, paths, protocol, scene_export, tex_renderer, worker

XML = """
<mujoco>
  <visual><global offwidth="640" offheight="480"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="32" height="32" rgb1="1 0 0" rgb2="0 0 1"/>
    <material name="grid" texture="grid" texrepeat="2 2"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" material="grid"/>
    <geom name="ghost" type="box" size="0.1 0.1 0.1" pos="1 1 1" rgba="1 1 1 0"/>
    <body name="box" pos="0 0 0.2">
      <freejoint/>
      <geom name="box" type="box" size="0.1 0.2 0.1" rgba="0 1 0 1"/>
      <geom name="can" type="cylinder" size="0.05 0.1" pos="0 0 0.2" rgba="1 1 0 1" group="1"/>
    </body>
    <camera name="cam" pos="1.5 0 1.0" xyaxes="0 1 0 -0.5 0 1" fovy="50"/>
  </worldbody>
</mujoco>
"""

HAVE_EXPORTER = all((paths.exporter_dir() / name).is_file() for name in paths.EXPORTER_FILES)


def _model():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


class CameraTests(unittest.TestCase):
    @mock.patch.dict(os.environ, STEWARD_MUJOCO_COVERAGE="gl8", STEWARD_T5_EDGE_CAMERA="cam",
                     STEWARD_RENDER_PIPELINE="t5")
    def test_edge_selection_tracks_camera_changes_and_named_poses(self):
        model, data = _model()
        renderer = tex_renderer.TexNpuRenderer(model, height=240, width=320, t4=True)
        self.addCleanup(renderer.close)
        pose = dict(pos=[1, 2, 3], mat=np.eye(3), fovy=90)
        renderer.update_scene(data, camera=0)
        self.assertTrue(renderer._edge_aa)
        renderer.update_from_pose(data, pose)
        self.assertFalse(renderer._edge_aa)
        renderer.update_from_pose(data, pose, camera_name="cam")
        self.assertTrue(renderer._edge_aa)
        os.environ["STEWARD_RENDER_PIPELINE"] = "t4"
        renderer.update_scene(data, camera="cam")
        self.assertFalse(renderer._edge_aa)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_edge_filter_preserves_flat_color_and_replicates_borders(self):
        import torch

        rgb = np.full((5, 7, 3), 73, dtype=np.uint8)
        rgb[0, 0, :2] = (255, 0)
        rgb[2:4, 2:, :2] = (0, 255)
        x = np.square(rgb.astype(np.float32) / 255)
        p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
        dx = 2*x - p[1:-1, :-2] - p[1:-1, 2:]
        dy = 2*x - p[:-2, 1:-1] - p[2:, 1:-1]
        weight = np.minimum(.1, .025 + 1.5 * np.minimum(abs(dx), abs(dy)))
        expected = np.rint(255 * np.sqrt(x - weight * (dx + dy))).astype(np.uint8)
        actual = worker._edge_aa(torch.from_numpy(rgb)).numpy()
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[..., 2], 73)


    def test_port_camera_preserves_simulation_and_switches_back_to_model_view(self):
        model, data = _model()
        before = data.cam_xpos.copy(), data.cam_xmat.copy(), model.cam_fovy.copy()
        renderer = tex_renderer.TexNpuRenderer(model, height=240, width=320, t4=True)
        self.addCleanup(renderer.close)
        pose = dict(pos=[1, 2, 3], mat=np.eye(3), fovy=90, free_camera_headlight=True)
        renderer.update_from_pose(data, pose)
        k, twc, *_ = scene_export.camera_from_scene(renderer.scene, 320, 240)
        np.testing.assert_allclose(k, [120, 120, 160, 120], rtol=1e-6)
        np.testing.assert_allclose(twc[:3, 3], [1, 2, 3])
        np.testing.assert_allclose(twc[:3, :3], np.diag([1, -1, -1]))
        renderer.update_from_pose(data, dict(pose, pos=[1.000000001, 2, 3]))
        self.assertEqual(renderer._port_camera[1][0, 3], 1.000000001)
        np.testing.assert_allclose(tex_renderer._headlight_dir(renderer._free_camera_headlight),
                                   [0, 2 ** -.5, -(2 ** -.5)], atol=1e-6)
        renderer.update_scene(data, camera=0)
        self.assertIsNone(renderer._port_camera)
        self.assertIsNone(tex_renderer._headlight_dir(renderer._free_camera_headlight))
        for saved, current in zip(before, (data.cam_xpos, data.cam_xmat, model.cam_fovy), strict=True):
            np.testing.assert_array_equal(saved, current)
        with self.assertRaises(ValueError):
            renderer.update_from_pose(data, dict(pose, fovy=180))

    def test_fixed_camera_matches_fovy_and_pose(self):
        model, data = _model()
        scene = mujoco.MjvScene(model, maxgeom=100)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = 0
        mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        width, height = 640, 480
        (fx, fy, cx, cy), twc, near, far = scene_export.camera_from_scene(scene, width, height)
        focal = (height / 2) / np.tan(np.radians(50) / 2)
        np.testing.assert_allclose([fx, fy, cx, cy], [focal, focal, width / 2, height / 2], rtol=1e-6)
        expected = np.eye(4)
        expected[:3, :3] = data.cam_xmat[0].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        expected[:3, 3] = data.cam_xpos[0]
        np.testing.assert_allclose(twc, expected, atol=1e-6)
        self.assertAlmostEqual(near, model.vis.map.znear * model.stat.extent, places=6)
        self.assertAlmostEqual(far, model.vis.map.zfar * model.stat.extent, places=5)


class CodeTests(unittest.TestCase):
    def test_round_trip_geoms_sites_background(self):
        tri_geom = np.array([0, 3, -1, -4])  # geom 0, geom 3, site 0, site 3
        code = codes.code_from_triangle_geom(tri_geom)
        image = np.array([[code[0], code[1]], [code[2], -1], [code[3], code[1]]], np.int32)
        seg = codes.segmentation_from_code(image)
        self.assertEqual(seg.dtype, np.int32)
        self.assertEqual(seg.shape, (3, 2, 2))
        self.assertEqual(seg[0, 0].tolist(), [0, int(mujoco.mjtObj.mjOBJ_GEOM)])
        self.assertEqual(seg[0, 1].tolist(), [3, int(mujoco.mjtObj.mjOBJ_GEOM)])
        self.assertEqual(seg[1, 0].tolist(), [0, int(mujoco.mjtObj.mjOBJ_SITE)])
        self.assertEqual(seg[2, 0].tolist(), [3, int(mujoco.mjtObj.mjOBJ_SITE)])
        self.assertEqual(seg[1, 1].tolist(), [-1, -1])
        table = codes.segmentation_tables(tri_geom)
        self.assertEqual(table.shape, (5, 2))
        self.assertEqual(table[2].tolist(), [0, int(mujoco.mjtObj.mjOBJ_SITE)])
        self.assertEqual(table[-1].tolist(), [-1, -1])


@unittest.skipUnless(HAVE_EXPORTER, "AscendSim checkout not present at steward/npu/ascendsim")
class ExportTests(unittest.TestCase):
    def test_export_cache_and_invalidation(self):
        model, data = _model()
        groups = model.geom_group.copy()
        option = mujoco.MjvOption()
        with tempfile.TemporaryDirectory() as root:
            first = scene_export.export_model(model, option, root)
            self.assertFalse(first.from_cache)
            np.testing.assert_array_equal(model.geom_group, groups)  # live model untouched
            with np.load(first.pack) as pack:
                geoms = set(pack["tri_geom"].tolist())
                self.assertEqual(len(pack["F"]), first.triangles)
            # floor, box and cylinder exported; the transparent box is not
            self.assertEqual(geoms, {0, 2, 3})
            with np.load(first.texpack) as tex:
                self.assertEqual(len(tex["tri_mode"]), first.triangles)
                self.assertTrue((tex["tri_mode"] == 1).any())  # textured floor
            again = scene_export.export_model(model, option, root)
            self.assertTrue(again.from_cache)
            self.assertEqual(again.key, first.key)
            model.geom_rgba[2] = [0, 0, 1, 1]
            changed = scene_export.export_model(model, option, root)
            self.assertNotEqual(changed.key, first.key)
            option.geomgroup[0] = 0
            hidden = scene_export.export_model(model, option, root)
            self.assertNotEqual(hidden.key, changed.key)
            with np.load(hidden.pack) as pack:
                self.assertEqual(set(pack["tri_geom"].tolist()), {3})

    def test_opaque_mesh_tie_priority_preserves_associated_materials(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <asset><mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/></asset>
              <worldbody>
                <geom type="mesh" mesh="tet" rgba="1 0 0 1"/>
                <geom type="mesh" mesh="tet" rgba="0 1 0 1"/>
              </worldbody>
            </mujoco>""")
        with tempfile.TemporaryDirectory() as root:
            result = scene_export.export_model(model, mujoco.MjvOption(), root, gouraud=True)
            with np.load(result.pack) as geo, np.load(result.texpack) as tex:
                ids = geo["tri_geom"]
                np.testing.assert_array_equal(ids, [1] * 4 + [0] * 4)
                np.testing.assert_allclose(tex["tri_rgba"], model.geom_rgba[ids])
                self.assertTrue(np.all(geo["vobj"][geo["F"]] == geo["tri_obj"][:, None]))

    def test_gouraud_bakes_welded_lights_and_constant_sky(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <asset><texture type="skybox" builtin="flat" width="8" height="8"
                rgb1=".5 .25 .75" rgb2=".5 .25 .75"/></asset>
              <worldbody>
                <geom type="box" size=".2 .2 .2"/>
                <body pos="1 2 3" euler="0 0 90"><body pos="1 0 0">
                  <light pos="1 0 1" dir="1 0 0"/>
                </body></body>
              </worldbody>
            </mujoco>""")
        opt = mujoco.MjvOption()
        with tempfile.TemporaryDirectory() as root:
            result = scene_export.export_model(model, opt, root, gouraud=True)
            with np.load(result.texpack) as tex:
                lamp = json.loads(str(tex["lights"]))["lights"][0]
                self.assertEqual(lamp["bodyid"], 0)
                np.testing.assert_allclose(lamp["pos_local"], [1, 4, 4], atol=1e-6)
                np.testing.assert_allclose(lamp["dir_local"], [0, 1, 0], atol=1e-6)
                np.testing.assert_array_equal(tex["sky_rgb"], model.tex_data[:3])
            model.body_pos[1, 0] += .1
            self.assertNotEqual(result.key, scene_export.export_model(model, opt, root, gouraud=True).key)
            key = scene_export.dynamic_signature(model, opt)
            model.light_castshadow[0] = not model.light_castshadow[0]
            self.assertNotEqual(key, scene_export.dynamic_signature(model, opt))

    def test_gouraud_export_keeps_ids_and_materials_on_the_native_face_grid(self):
        model, _ = _model()
        opt = mujoco.MjvOption()
        with tempfile.TemporaryDirectory() as root:
            plain = scene_export.export_model(model, opt, root)
            gl = scene_export.export_model(model, opt, root, gouraud=True)
            self.assertNotEqual(plain.key, gl.key)
            with np.load(gl.pack) as geo, np.load(gl.texpack) as tex:
                self.assertTrue(tex["mujoco_gouraud"])
                ids = geo["tri_geom"]
                self.assertEqual(sum(ids == 0), 2 * 20 * 20)
                self.assertEqual(sum(ids == 2), 12 * model.vis.quality.numquads ** 2)
                self.assertEqual(len(ids), len(tex["tri_uv"]))
                tri = geo["V"][geo["F"]]
                cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                self.assertTrue(np.all((cross[ids == 2] * tex["tri_n"][ids == 2, 0]).sum(1) > 0))
                self.assertAlmostEqual(cross[ids == 0, 2].sum() / 2, 16)
                self.assertTrue(np.all(geo["vobj"][geo["F"]] == geo["tri_obj"][:, None]))
            model.vis.quality.numquads += 1
            revised = scene_export.export_model(model, opt, root, gouraud=True)
            self.assertNotEqual(gl.key, revised.key)

    def test_deferred_export_skips_preview_colors_and_retains_shader_inputs(self):
        model, _ = _model()
        opt = mujoco.MjvOption()
        with tempfile.TemporaryDirectory() as root:
            plain = scene_export.export_model(model, opt, root)
            deferred = scene_export.export_model(model, opt, root, deferred=True)
            self.assertNotEqual(plain.key, deferred.key)
            with np.load(plain.pack) as before, np.load(deferred.pack) as after:
                self.assertEqual(set(before) - set(after), {"tri_albedo", "tri_albedo_vflip"})
                for key in after:
                    np.testing.assert_array_equal(before[key], after[key])
            with np.load(plain.texpack) as before, np.load(deferred.texpack) as after:
                for key in before:
                    if key != "tex_meta":
                        np.testing.assert_array_equal(before[key], after[key])

    def test_t4_geometry_only_matches_the_raster_inputs_without_opening_textures(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        with mock.patch.object(sys, "path", [str(paths.t2_source_dir()), *sys.path]):
            from proxy2real_render.loaders.mujoco_materials import prepare_scene

        model, _ = _model()
        with tempfile.TemporaryDirectory() as root:
            ex = scene_export.export_model(model, mujoco.MjvOption(), root, gouraud=True)
            ep = SimpleNamespace(geometry=ex.pack, scene=ex.texpack, benchmark="steward", texture_store=None,
                                 poses=np.zeros((1, len(ex.ent_bodies), 7)))
            full, near = prepare_scene(ep, "cpu")
            ep.scene = None
            raster, clip = prepare_scene(ep, "cpu", geometry_only=True)
            self.assertEqual(near, clip)
            self.assertEqual(set(raster), {"V", "Fg", "vobj", "cent", "cc", "cr", "ex"})
            for key, value in raster.items():
                self.assertTrue(torch.equal(value, full[key]), key)

    def test_entity_poses_follow_bodies(self):
        model, data = _model()
        with tempfile.TemporaryDirectory() as root:
            export = scene_export.export_model(model, mujoco.MjvOption(), root)
        data.qpos[:3] = [0.3, -0.2, 0.5]
        mujoco.mj_forward(model, data)
        poses = scene_export.entity_poses(data, export.ent_bodies)
        self.assertEqual(poses.shape, (len(export.ent_bodies), 7))
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box")
        row = list(export.ent_bodies).index(body)
        np.testing.assert_allclose(poses[row, :3], [0.3, -0.2, 0.5])


class _FakeWorker:
    """Answers like the NPU worker: fills the shared block with a constant frame."""

    requests = []

    def __init__(self):
        self.spawn_s = 0.0
        self.owner_pid = os.getpid()

    def alive(self):
        return True

    def close(self):
        pass

    def request(self, message):
        _FakeWorker.requests.append(message["op"])
        if message["op"] == "render":
            from multiprocessing import shared_memory

            h, w = message["height"], message["width"]
            block = shared_memory.SharedMemory(name=message["shm"])
            pixels = h * w
            np.ndarray((h, w, 3), np.uint8, block.buf, 0)[:] = 7
            np.ndarray((h, w), np.float32, block.buf, pixels * 3)[:] = message["near"]
            seg = np.ndarray((h, w, 2), np.int32, block.buf, pixels * 7)
            seg[..., 0], seg[..., 1] = 2, int(mujoco.mjtObj.mjOBJ_GEOM)
            block.close()
        return {"ok": True, "timing": {}}


@unittest.skipUnless(HAVE_EXPORTER, "AscendSim checkout not present at steward/npu/ascendsim")
class AdapterTests(unittest.TestCase):
    def setUp(self):
        self._saved = tex_renderer._Worker
        tex_renderer.shutdown_worker()
        tex_renderer._Worker = _FakeWorker
        self._cache = tempfile.TemporaryDirectory()
        self._env = paths.os.environ.get("STEWARD_NPU_TEX_CACHE")
        paths.os.environ["STEWARD_NPU_TEX_CACHE"] = self._cache.name
        _FakeWorker.requests = []

    def tearDown(self):
        tex_renderer.shutdown_worker()
        tex_renderer._Worker = self._saved
        if self._env is None:
            paths.os.environ.pop("STEWARD_NPU_TEX_CACHE", None)
        else:
            paths.os.environ["STEWARD_NPU_TEX_CACHE"] = self._env
        self._cache.cleanup()

    def test_t4_requires_its_own_scene_and_fused_confirmation(self):
        m, d = _model()
        for t4 in (False, True):
            r = tex_renderer.TexNpuRenderer(m, width=64, height=48, t4=t4)
            self.addCleanup(r.close)
            r.update_scene(d, camera="cam")
            if t4:
                with self.assertRaisesRegex(RuntimeError, "confirmed fused PBR"):
                    r.render()
            else:
                r.render()
        self.assertEqual(_FakeWorker.requests.count("load"), 2)

    def test_standalone_t4_starts_the_worker_before_export_and_fails_on_bad_session(self):
        model, data = _model()
        with tex_renderer.TexNpuRenderer(model, t4=True) as renderer:
            renderer.update_scene(data, camera="cam")
            with mock.patch.object(tex_renderer, "_scene_for", side_effect=ValueError("export")):
                with self.assertRaisesRegex(ValueError, "export"):
                    renderer.render()
            self.assertIsInstance(tex_renderer._worker, _FakeWorker)
            with mock.patch.dict(os.environ, STEWARD_T4_FD="invalid"):
                with self.assertRaises(ValueError):
                    renderer.render()

    def test_replacing_t4_releases_previous_geometry_and_rejects_old_workers(self):
        worker = _FakeWorker()
        for key in ("t4:a", "t4:a", "t4:b", "c", "d"):
            tex_renderer._load_scene(worker, key, "pack", "textures", 1, t4=key.startswith("t4:"))
        self.assertEqual(_FakeWorker.requests, ["load", "clear", "load", "clear", "load", "load"])
        with self.assertRaisesRegex(RuntimeError, "MuJoCo modulation"):
            tex_renderer._require_t4({"using_ascendc": True})

    def test_t4_rejects_unconfirmed_or_unknown_shading(self):
        reply = dict(using_ascendc=True, mujoco_modulate=True, timing={"shading": "ggx"})
        with mock.patch.dict(os.environ, STEWARD_MUJOCO_SHADING="gouraud"):
            with self.assertRaisesRegex(RuntimeError, "shading mode"):
                tex_renderer._require_t4(reply)
        with mock.patch.dict(os.environ, STEWARD_MUJOCO_SHADING="ggx"):
            tex_renderer._require_t4(reply)
        with mock.patch.dict(os.environ, STEWARD_MUJOCO_SHADING="bad"):
            with self.assertRaisesRegex(ValueError, "STEWARD_MUJOCO_SHADING"):
                tex_renderer._require_t4(reply)

    def test_texture_edits_refresh_the_cached_export(self):
        opt = mujoco.MjvOption()
        for t4 in (False, True):
            for field in ("mat_texrepeat", "mat_texuniform", "mat_texid"):
                with self.subTest(t4=t4, field=field):
                    model, _ = _model()
                    before = tex_renderer._scene_for(model, opt, t4=t4)
                    self.assertIs(before, tex_renderer._scene_for(model, opt, t4=t4))
                    if field == "mat_texrepeat":
                        model.mat_texrepeat[0, 0] += 1
                    elif field == "mat_texuniform":
                        model.mat_texuniform[0] = not model.mat_texuniform[0]
                    else:
                        model.mat_texid[0] = -1
                    after = tex_renderer._scene_for(model, opt, t4=t4)
                    self.assertNotEqual(before.key, after.key)
                    self.assertIs(after, tex_renderer._scene_for(model, opt, t4=t4))
                    channel = "tri_tex" if field == "mat_texid" else "tri_uv"
                    with np.load(before.texpack) as old, np.load(after.texpack) as updated:
                        self.assertFalse(np.array_equal(old[channel], updated[channel]))

    def test_light_changes_invalidate_the_scene(self):
        m = mujoco.MjModel.from_xml_string(XML.replace("<worldbody>", "<worldbody><light/>"))
        opt = mujoco.MjvOption()
        unlit = scene_export.dynamic_signature(m, opt, lighting=False)
        key = scene_export.dynamic_signature(m, opt)
        for field in (m.vis.headlight.diffuse, m.vis.headlight.specular, m.light_specular[0], m.mat_shininess,
                      m.mat_specular, m.mat_emission, m.light_cutoff, m.light_exponent, m.light_attenuation[0]):
            field[0] += 0.25
            changed = scene_export.dynamic_signature(m, opt)
            self.assertNotEqual(key, changed)
            self.assertEqual(unlit, scene_export.dynamic_signature(m, opt, lighting=False))
            key = changed

    def test_install_starts_worker_eagerly(self):
        saved = {k: paths.os.environ.get(k) for k in ("STEWARD_RENDER_BACKEND", "NPU_DEVICE", "STEWARD_NPU_TEX_EAGER")}
        renderer = tex_renderer.mujoco.Renderer
        try:
            paths.os.environ["STEWARD_RENDER_BACKEND"] = "npu_tex"
            paths.os.environ["NPU_DEVICE"] = "0"
            paths.os.environ["STEWARD_NPU_TEX_EAGER"] = "0"
            tex_renderer.install()
            self.assertIsNone(tex_renderer._worker)
            paths.os.environ.pop("STEWARD_NPU_TEX_EAGER")
            _FakeWorker.requests = []
            tex_renderer.install()
            self.assertIsInstance(tex_renderer._worker, _FakeWorker)
            self.assertEqual(_FakeWorker.requests, ["ping"])
        finally:
            tex_renderer.mujoco.Renderer = renderer
            for k, v in saved.items():
                if v is None:
                    paths.os.environ.pop(k, None)
                else:
                    paths.os.environ[k] = v

    def test_forked_child_starts_its_own_worker(self):
        first = tex_renderer._get_worker()
        self.assertIs(tex_renderer._get_worker(), first)
        first.owner_pid = -1  # as seen from a forked child
        self.assertIsNot(tex_renderer._get_worker(), first)

    def test_independent_depth_defers_geometry_ids_and_preserves_the_frame(self):
        model, data = _model()
        seen = []
        request = _FakeWorker.request

        def record(worker, message):
            reply = request(worker, message)
            if message["op"] == "render":
                seen.append(message)
                reply.update(using_ascendc=True, mujoco_modulate=True, timing=dict(
                    shading="gouraud", coverage="gl8", depth_site_pass=True,
                    rgb_depth_sample=message["rgb_depth_sample"], supersample_rgb=message["supersample_rgb"]))
            return reply

        with mock.patch.object(_FakeWorker, "request", record), mock.patch.dict(
                os.environ, STEWARD_MUJOCO_SHADING="gouraud"), tex_renderer.TexNpuRenderer(
                model, 48, 64, t4=True) as renderer:
            renderer.rgb_depth_sample = (.375, .875)
            renderer.supersample_rgb = True
            renderer.update_scene(data, camera="cam")
            rgb = renderer.render()
            renderer.enable_depth_rendering()
            depth = renderer.render()
            self.assertEqual(len(seen), 1)
            missing = renderer.rgb_depth_misses()
            self.assertFalse(missing.any())
            missing[:] = True
            self.assertFalse(renderer.rgb_depth_misses().any())
            saved = seen[0]["poses"].copy()
            data.xpos[:] += 1.
            renderer.enable_segmentation_rendering()
            ids = renderer.render()
            self.assertIsNone(seen[1]["rgb_depth_sample"])
            self.assertFalse(seen[1]["supersample_rgb"])
            np.testing.assert_array_equal(seen[1]["poses"], saved)
            np.testing.assert_array_equal(ids, renderer.render())
            renderer.disable_segmentation_rendering()
            np.testing.assert_array_equal(rgb, renderer.render())
            renderer.enable_depth_rendering()
            np.testing.assert_array_equal(depth, renderer.render())
            self.assertEqual(len(seen), 2)
            renderer.update_scene(data, camera="cam")
            self.assertIsNone(renderer._pending_ids)
            with self.assertRaises(RuntimeError):
                renderer.rgb_depth_misses()

    def test_adaptive_room_needs_room_shadows_and_center_depth(self):
        model, data = _model()
        with mock.patch.dict(os.environ, STEWARD_MUJOCO_SHADING="gouraud"), tex_renderer.TexNpuRenderer(
                model, 48, 64, t4=True) as renderer:
            renderer.adaptive_room = renderer.supersample_rgb = True
            renderer.update_scene(data, camera="cam")
            with self.assertRaisesRegex(ValueError, "room with center depth"):
                renderer.render()

    def test_msaa4_requires_acknowledgment_and_never_shifts_segmentation(self):
        model, data = _model()
        seen = []
        request = _FakeWorker.request

        def record(worker, message):
            reply = request(worker, message)
            if message["op"] == "render":
                seen.append(message)
                reply.update(using_ascendc=True, mujoco_modulate=True, timing=dict(
                    shading="gouraud", coverage="gl8", depth_site_pass=True,
                    rgb_depth_sample=message["rgb_depth_sample"], supersample_rgb=message["supersample_rgb"]))
                if len(seen) > 1:
                    reply["timing"]["msaa4"] = message["msaa4"]
            return reply

        with mock.patch.object(_FakeWorker, "request", record), mock.patch.dict(
                os.environ, STEWARD_MUJOCO_SHADING="gouraud"), tex_renderer.TexNpuRenderer(
                model, 48, 64, t4=True) as renderer:
            renderer.rgb_depth_sample = (.375, .875)
            renderer.supersample_rgb = renderer.msaa4 = True
            renderer.update_scene(data, camera="cam")
            with self.assertRaisesRegex(RuntimeError, "sample positions"):
                renderer.render()
            renderer.update_scene(data, camera="cam")
            renderer.render()
            renderer.enable_segmentation_rendering()
            renderer.render()
            self.assertEqual([m["msaa4"] for m in seen], [True, True, False])
            self.assertIsNone(seen[-1]["rgb_depth_sample"])

    def test_mujoco_renderer_contract(self):
        model, data = _model()
        renderer = tex_renderer.TexNpuRenderer(model, 48, 64)
        renderer.update_scene(data, camera="cam")
        rgb = renderer.render()
        self.assertEqual((rgb.shape, rgb.dtype), ((48, 64, 3), np.uint8))
        renderer.enable_depth_rendering()
        depth = renderer.render()
        self.assertEqual((depth.shape, depth.dtype), ((48, 64), np.float32))
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        seg = renderer.render()
        self.assertEqual((seg.shape, seg.dtype), ((48, 64, 2), np.int32))
        self.assertEqual(seg[0, 0].tolist(), [2, int(mujoco.mjtObj.mjOBJ_GEOM)])
        again = renderer.render()
        self.assertIsNot(again, seg)  # repeated calls return arrays the caller owns
        np.testing.assert_array_equal(again, seg)
        renderer.disable_segmentation_rendering()
        out = np.zeros((48, 64, 3), np.uint8)
        self.assertIs(renderer.render(out=out), out)
        self.assertEqual(_FakeWorker.requests, ["load", "render"])  # one frame serves all modes
        renderer.update_scene(data, camera="cam")
        renderer.render()
        self.assertEqual(_FakeWorker.requests, ["load", "render", "render"])  # scene stays resident
        renderer.close()
        with self.assertRaises(RuntimeError):
            renderer.render()

    def test_install_requires_explicit_backend(self):
        previous = paths.os.environ.pop("STEWARD_RENDER_BACKEND", None)
        try:
            with self.assertRaises(RuntimeError):
                tex_renderer.install()
        finally:
            if previous is not None:
                paths.os.environ["STEWARD_RENDER_BACKEND"] = previous


class ProtocolTests(unittest.TestCase):
    def test_messages_hold_no_numpy_objects(self):
        message = {"op": "render", "poses": np.zeros((2, 7)), "intrinsics": (np.float64(500.0), 1.0, 2.0, 3.0),
                   "world_from_camera": np.eye(4, dtype=np.float32), "width": np.int64(64), "cull": 1.0,
                   "timing": {"device_s": np.float32(0.5)}, "shm": "block"}
        stream = io.BytesIO()
        protocol.send(stream, message)
        # no class references at all: the bytes unpickle with any NumPy version, or without NumPy
        globals_ = [op.name for op, _arg, _pos in pickletools.genops(stream.getvalue())
                    if op.name in ("GLOBAL", "STACK_GLOBAL", "INST", "OBJ", "REDUCE", "NEWOBJ", "NEWOBJ_EX")]
        self.assertEqual(globals_, [])
        stream.seek(0)
        received = protocol.receive(stream)
        self.assertEqual(received["poses"], [[0.0] * 7] * 2)
        self.assertEqual(received["world_from_camera"][1], [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(received["intrinsics"], (500.0, 1.0, 2.0, 3.0))
        self.assertIs(type(received["width"]), int)
        self.assertIs(type(received["timing"]["device_s"]), float)

    def test_rejects_other_objects(self):
        with self.assertRaises(TypeError):
            protocol.send(io.BytesIO(), {"path": Path("x")})


class MemoryFractionTests(unittest.TestCase):
    def test_default_and_override(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STEWARD_NPU_TEX_MEMORY_FRACTION", None)
            self.assertEqual(worker.memory_fraction(), 0.4)
        with mock.patch.dict(os.environ, {"STEWARD_NPU_TEX_MEMORY_FRACTION": "0.75"}):
            self.assertEqual(worker.memory_fraction(), 0.75)
        for bad in ("0", "1.5", "-0.1"):
            with mock.patch.dict(os.environ, {"STEWARD_NPU_TEX_MEMORY_FRACTION": bad}):
                with self.assertRaises(ValueError):
                    worker.memory_fraction()

    def test_batch_budget_respects_the_worker_quota_and_explicit_limit(self):
        npu = SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(total_memory=64 * 1024**3))
        with mock.patch.dict(os.environ):
            os.environ.pop("STEWARD_NPU_HBM_BUDGET_MB", None)
            self.assertEqual(worker.batch_budget_bytes(npu, 0.4), int(0.4 * 64 * 1024**3))
            os.environ["STEWARD_NPU_HBM_BUDGET_MB"] = "7680"
            self.assertEqual(worker.batch_budget_bytes(npu, 0.4), 7680 * 1024**2)
            self.assertEqual(worker.batch_budget_bytes(npu, 0.0625), 4 * 1024**3)
            os.environ["STEWARD_NPU_HBM_BUDGET_MB"] = "0"
            with self.assertRaises(ValueError):
                worker.batch_budget_bytes(npu, 0.4)

    def test_pinned_fraction_survives_renderer_setting(self):
        calls = []
        npu = SimpleNamespace(set_per_process_memory_fraction=lambda fraction, device: calls.append((fraction, device)))
        worker.pin_memory_fraction(npu, 0.4)
        npu.set_per_process_memory_fraction(8 / 64, 0)  # what the T2 Renderer constructor does
        self.assertEqual(calls, [(0.4, 0), (0.4, 0)])


class PortSamplingTests(unittest.TestCase):
    def test_legacy_mesh_uses_unambiguous_opaque_texcoord_binding(self):
        ids = np.zeros((3, 10), dtype=int)
        ids[:, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = [0, 1, 2]
        tex = mujoco.mjtTexture
        model = SimpleNamespace(mat_texid=ids, tex_type=[tex.mjTEXTURE_2D, tex.mjTEXTURE_CUBE, tex.mjTEXTURE_2D])

        def bindings(*items):
            geoms = [SimpleNamespace(matid=i, texcoord=uv, type=mujoco.mjtGeom.mjGEOM_MESH,
                                     rgba=(1, 1, 1, a)) for i, uv, a in items]
            return scene_export.legacy_uv_bindings(model, SimpleNamespace(geoms=geoms, ngeom=len(geoms)))

        old, mesh, new = (0, False, 1), (1, True, 1), (2, False, 1)
        self.assertEqual(bindings(old, mesh), ((1, 0),))
        self.assertEqual(bindings(old, (2, False, .9), mesh), ((1, 0),))
        self.assertEqual(bindings(mesh), ())
        self.assertEqual(bindings(old, mesh, new, mesh), ())
        self.assertEqual(bindings(old, mesh, (1, False, 1)), ())
        self.assertEqual(bindings(old, (1, True, .9)), ())
        self.assertEqual(ids[1, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)], 1)

    def test_depth_pass_offsets_pixel_excludes_translucency_and_restores_faces_on_failure(self):
        from dataclasses import dataclass

        @dataclass
        class View:
            intrinsics: tuple

        frame = SimpleNamespace(Frame=lambda idx, poses, views: views)
        view = View((200., 200., 128., 128.))
        renderer = mock.Mock()
        faces, source = mock.Mock(), mock.Mock()
        renderer.scene = {"Fg": faces}
        renderer.render.side_effect = RuntimeError("raster failed")
        shader = SimpleNamespace(shader=SimpleNamespace(F=source),
                                 layers=SimpleNamespace(alpha=np.array([.994, .995, 1.])))
        with mock.patch.dict(sys.modules, {"proxy2real_render.scene": frame}):
            with self.assertRaisesRegex(ValueError, "inside the pixel"):
                worker._opaque_depth(renderer, shader, (), view, (1, .5))
            with self.assertRaisesRegex(RuntimeError, "raster failed"):
                worker._opaque_depth(renderer, shader, (), view, (.375, .875))
        self.assertEqual(renderer.prepare_views.call_args.args[0][0].intrinsics, (200., 200., 128.125, 127.625))
        self.assertEqual(view.intrinsics, (200., 200., 128., 128.))
        np.testing.assert_array_equal(source.masked_fill.call_args.args[0][:, 0], [True, False, False])
        self.assertEqual(faces.copy_.call_args_list, [mock.call(source.masked_fill.return_value), mock.call(source)])

    def test_worker_acknowledges_rgb_depth_only_when_requested(self):
        reply = dict(using_ascendc=True, mujoco_modulate=True, timing=dict(shading="gouraud", coverage="gl8"))
        with mock.patch.dict(os.environ, STEWARD_MUJOCO_SHADING="gouraud", STEWARD_MUJOCO_COVERAGE="gl8"):
            tex_renderer._require_t4(reply)
            with self.assertRaisesRegex(RuntimeError, "depth sample"):
                tex_renderer._require_t4(reply, sample=(.375, .875))
            reply["timing"].update(rgb_depth_sample=(.375, .875), depth_site_pass=False)
            tex_renderer._require_t4(reply, sample=(.375, .875))
            with self.assertRaisesRegex(RuntimeError, "antialiasing"):
                tex_renderer._require_t4(reply, sample=(.375, .875), edge_aa=True)
            with self.assertRaisesRegex(RuntimeError, "depth sample"):
                tex_renderer._require_t4(reply, sample=(.5, .5))


class RGBPassTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_device_resolve_matches_integer_average_for_every_total(self):
        import torch

        for count in (2, 3, 4):
            total = np.arange(255 * count + 1)
            samples = np.clip(total - 255 * np.arange(count)[:, None], 0, 255).astype(np.uint8)
            colors = np.repeat(samples[:, None, :, None], 3, axis=-1)
            actual = worker._resolve_samples(torch.from_numpy(colors), count, 1, len(total))
            expected = (colors.sum(axis=0, dtype=np.uint16) + count // 2) // count
            np.testing.assert_array_equal(actual.numpy(), expected)


    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed")
    def test_depth_reuse_skips_misses_but_rejects_translucent_hits(self):
        import torch

        alpha = torch.tensor([.994, .995, 1.])
        self.assertTrue(worker._opaque_sample(torch.tensor([-1, 3, 1, 2]), alpha))
        self.assertFalse(worker._opaque_sample(torch.tensor([2, 0]), alpha))
        self.assertTrue(worker._opaque_sample(torch.tensor([0]), None))

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed")
    def test_shadow_limit_preserves_smaller_maps_and_default_resolution(self):
        from steward_npu.renderer_tex.mujoco_shadows import ShadowPasses

        settings = dict(quality=dict(shadowsize=8192), stat=dict(extent=1.), headlight=dict(active=False), lights=[])
        self.assertEqual(ShadowPasses(None, settings).size, 4096)
        self.assertEqual(ShadowPasses(None, settings, shadow_limit=2048).size, 2048)
        settings["quality"]["shadowsize"] = 512
        self.assertEqual(ShadowPasses(None, settings, shadow_limit=2048).size, 512)
        with self.assertRaises(ValueError):
            ShadowPasses(None, settings, shadow_limit=0)

    def test_sample_selection_resets_when_switching_to_a_free_camera(self):
        m = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(m)
        mujoco.mj_forward(m, data)
        with tex_renderer.TexNpuRenderer(m, height=32, width=32, t4=True) as renderer:
            renderer.camera_sampling = {"cam": 2}
            for camera in ("cam", m.cam("cam").id):
                renderer.update_scene(data, camera=camera)
                self.assertTrue(renderer.msaa4)
                renderer.update_scene(data)
                self.assertFalse(renderer.msaa4)
                self.assertFalse(renderer.supersample_rgb)
            renderer.camera_sampling = {"cam": 5}
            with self.assertRaisesRegex(ValueError, "sample count"):
                renderer.update_scene(data, camera="cam")

    def test_only_unambiguous_negative_shininess_inherits_an_opaque_predecessor(self):
        def inherited(*items):
            geoms = [SimpleNamespace(matid=mat, shininess=exp, rgba=(1, 1, 1, alpha)) for mat, exp, alpha in items]
            return scene_export.inherited_shininess(SimpleNamespace(geoms=geoms, ngeom=len(geoms)))

        first, cabinet = (0, .125, 1.), (2, -1., 1.)
        self.assertEqual(inherited(first, cabinet), ((2, .125),))
        self.assertEqual(inherited(first, (1, .9, .5), cabinet), ((2, .125),))
        self.assertEqual(inherited(first, cabinet, (1, .9, 1.), cabinet), ())
        self.assertEqual(inherited(cabinet, first, cabinet), ())
        self.assertEqual(inherited(first, (2, .0, 1.), cabinet), ((2, .0),))
        self.assertEqual(inherited(first, (2, -1., .4)), ())

    def test_room_color_supersampling_accepts_unshifted_center_depth(self):
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class View:
            intrinsics: tuple = (110., 140., 13., 11.)
            width: int = 31
            height: int = 19

        view = View()
        request = dict(supersample_rgb=True, msaa4=True)
        with self.assertRaisesRegex(ValueError, "independent depth"):
            worker._color_view(view, request)
        color, _ = worker._color_view(view, request, room_msaa4=True)
        self.assertEqual((color.width, color.height), (62, 38))
        self.assertEqual(view.intrinsics, (110., 140., 13., 11.))
        self.assertNotIn("rgb_depth_sample", request)

    def test_msaa4_uses_rotated_subpixel_offsets_at_native_resolution(self):
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class View:
            intrinsics: tuple
            width: int = 31
            height: int = 19

        view = View((110., 140., 13., 11.))
        samples = worker._mesa_views(view)
        self.assertEqual([v.intrinsics[2:] for v in samples],
                         [(13.125, 10.625), (12.625, 10.875), (13.375, 11.125), (12.875, 11.375)])
        self.assertTrue(all((v.width, v.height, *v.intrinsics[:2]) == (31, 19, 110., 140.) for v in samples))
        self.assertEqual(samples[0], worker._sample_view(view, (.375, .875)))

    def test_color_and_depth_use_the_same_field_of_view(self):
        from dataclasses import dataclass

        @dataclass
        class View:
            height: int
            width: int
            intrinsics: tuple

        view = View(2, 3, (2., 1., 1.25, .75))
        message = {"supersample_rgb": True}
        self.assertIs(worker._color_view(view, {})[0], view)
        with self.assertRaisesRegex(ValueError, "independent depth"):
            worker._color_view(view, message)
        message["rgb_depth_sample"] = (.375, .875)
        high, request = worker._color_view(view, message)
        self.assertEqual(high, View(4, 6, (4., 2., 2.5, 1.5)))
        self.assertEqual(request["intrinsics"], high.intrinsics)
        self.assertNotIn("width", message)

    def test_color_average_does_not_overflow_and_rounds_half_up(self):
        high = np.full((4, 6, 3), 255, np.uint8)
        high[:2, :2, 0] = [[0, 1], [1, 0]]
        high[:2, :2, 1] = [[0, 0], [0, 1]]
        colors = np.empty((2, 3, 3), np.uint8)
        worker._resolve_rgb(colors, high)
        np.testing.assert_array_equal(colors[0, 0], [1, 0, 255])
        np.testing.assert_array_equal(colors[1], 255)


if __name__ == "__main__":
    unittest.main()
