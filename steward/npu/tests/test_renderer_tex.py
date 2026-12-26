"""CPU-only tests of the T2 texture backend adapter; no accelerator or worker process is started."""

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


if __name__ == "__main__":
    unittest.main()
