"""CPU-only tests for the NPU hybrid (T2 mesh + 3DGS) renderer backend."""

from __future__ import annotations

import json
from multiprocessing import shared_memory
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import mujoco
import numpy as np

from steward_npu.renderer_hybrid import bindings, composite, hybrid_renderer, splats
from steward_npu.renderer_tex import scene_export, tex_renderer

XML = """
<mujoco>
  <visual><global offwidth="320" offheight="240"/></visual>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.5 0.5 0.5 1"/>
    <body name="cup::base" pos="0 0 0.2">
      <freejoint/>
      <geom name="cup_mesh" type="cylinder" size="0.04 0.06" rgba="0 1 0 1" group="0"/>
      <body name="cup::rim" pos="0 0 0.06">
        <geom name="rim_mesh" type="box" size="0.04 0.04 0.01" rgba="0 0.8 0 1" group="2"/>
      </body>
    </body>
    <camera name="cam" pos="1.0 0 0.5" xyaxes="0 1 0 -0.4 0 1" fovy="50"/>
  </worldbody>
</mujoco>
"""


def _write_test_ply(path: Path, count: int = 4) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    rows = []
    for i in range(count):
        rows.append(
            struct.pack(
                "<14f",
                float(i) * 0.01,
                0.02,
                0.03,
                0.5,
                0.2,
                0.1,
                2.0,
                -3.0,
                -3.0,
                -3.0,
                1.0,
                0.0,
                0.0,
                0.0,
            )
        )
    path.write_bytes(header + b"".join(rows))


def _model():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


class SplatsTests(unittest.TestCase):
    def test_read_ply_and_rigid_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            ply = Path(tmp) / "gaussians.ply"
            _write_test_ply(ply, count=4)
            raw = splats.read_ply(ply)
            local = splats.ply_local_to_veld(raw)
            self.assertEqual(local["xyz"].shape, (4, 3))
            self.assertEqual(local["sh_bands"], 0)
            self.assertEqual(splats.sh_degree_from_bands(local["sh_bands"]), 0)

            # 90 deg rotation around Z: (x, y, z) -> (-y, x, z)
            q_z90 = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], dtype=np.float32)
            p = np.array([1.0, 2.0, 3.0], dtype=np.float32)
            shift = np.array([0.1, 0.0, 0.0], dtype=np.float32)
            world = splats.transform_to_world(local, p, q_z90, shift)
            # First point local = (0, 0.02, 0.03) + (0.1, 0, 0) = (0.1, 0.02, 0.03)
            # Rotated around Z by +90 deg = (-0.02, 0.1, 0.03) + (1, 2, 3)
            np.testing.assert_allclose(world["xyz"][0], [0.98, 2.10, 3.03], atol=1e-5)

            merged = splats.concat_gaussians([world, world])
            self.assertEqual(merged["xyz"].shape, (8, 3))

    def test_opencv_to_veld_c2w_flips_y_column_only(self):
        model, data = _model()
        scene = mujoco.MjvScene(model, maxgeom=100)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = 0
        mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
        _intr, twc, _near, _far = scene_export.camera_from_scene(scene, 320, 240)
        veld = splats.opencv_to_veld_c2w(twc)
        np.testing.assert_allclose(veld[:3, 0], twc[:3, 0], atol=1e-6)
        np.testing.assert_allclose(veld[:3, 1], -twc[:3, 1], atol=1e-6)
        np.testing.assert_allclose(veld[:3, 2], twc[:3, 2], atol=1e-6)
        np.testing.assert_allclose(veld[:3, 3], twc[:3, 3], atol=1e-6)


class CompositeTests(unittest.TestCase):
    def test_occlusion_and_depth_calibration(self):
        h, w = 16, 16
        mesh_rgb = np.full((h, w, 3), 50, dtype=np.uint8)
        mesh_depth = np.full((h, w), 2.0, dtype=np.float32)
        mesh_depth[:, :8] = 0.5  # left half has a closer mesh occluder

        gs_rgb = np.zeros((h, w, 3), dtype=np.float32)
        gs_rgb[..., 0] = 1.0  # pure red 3DGS
        gs_alpha = np.full((h, w), 1.0, dtype=np.float32)
        gs_depth = np.full((h, w), 1.2, dtype=np.float32)

        out, mask = composite.composite_hybrid(
            mesh_rgb, mesh_depth, gs_rgb, gs_alpha, gs_depth, alpha_thr=0.08, depth_eps=0.12
        )
        # Left half occluded by closer mesh (0.5 + 0.12 < 1.2) -> keeps mesh colour 50
        self.assertEqual(int(out[8, 2, 0]), 50)
        self.assertEqual(float(mask[8, 2]), 0.0)
        # Right half not occluded (2.0 + 0.12 >= 1.2) -> replaced by red 3DGS
        self.assertEqual(int(out[8, 12, 0]), 255)
        self.assertEqual(float(mask[8, 12]), 1.0)

        # Calibration recovers linear relationship when enough pixels overlap
        gs_d = np.linspace(1.0, 2.0, h * w, dtype=np.float32).reshape(h, w)
        mesh_d = (1.1 * gs_d + 0.05).astype(np.float32)
        report = composite.calibrate_depth(mesh_d, gs_d, gs_alpha, alpha_thr=0.08)
        self.assertGreaterEqual(report["n"], 32)
        self.assertAlmostEqual(report["scale"], 1.1, places=4)
        self.assertAlmostEqual(report["bias"], 0.05, places=4)


class BindingsTests(unittest.TestCase):
    def test_manifest_binding_and_geom_hiding_restores_groups(self):
        model, data = _model()
        with tempfile.TemporaryDirectory() as tmp:
            ply = Path(tmp) / "cup.ply"
            _write_test_ply(ply)
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps([{"entity": "cup", "ply": "cup.ply", "import_shift": [0.0, 0.0, 0.01]}]))
            resolved = bindings.bindings_from_manifest(model, manifest)
            self.assertEqual(len(resolved), 1)
            self.assertEqual(resolved[0].body_name, "cup::base")

            before = model.geom_group.copy()
            with bindings.hide_bound_geoms(model, resolved):
                # floor (geom 0) untouched; cup_mesh (geom 1) and child rim_mesh (geom 2) hidden
                self.assertEqual(int(model.geom_group[0]), int(before[0]))
                self.assertEqual(int(model.geom_group[1]), bindings.HIDDEN_GEOM_GROUP)
                self.assertEqual(int(model.geom_group[2]), bindings.HIDDEN_GEOM_GROUP)
            np.testing.assert_array_equal(model.geom_group, before)

            data.qpos[:3] = [0.4, -0.1, 0.3]
            mujoco.mj_forward(model, data)
            poses = bindings.binding_poses(data, resolved)
            np.testing.assert_allclose(poses[0, :3], [0.4, -0.1, 0.3], atol=1e-6)


class HybridAdapterTests(unittest.TestCase):
    def test_passthrough_when_no_bindings(self):
        model, data = _model()
        rgb = np.full((24, 32, 3), 77, dtype=np.uint8)
        depth = np.full((24, 32), 1.5, dtype=np.float32)
        seg = np.full((24, 32, 2), -1, dtype=np.int32)
        with mock.patch.object(tex_renderer.TexNpuRenderer, "_render_all", return_value=(rgb, depth, seg)):
            with mock.patch.object(hybrid_renderer, "_get_gs_worker") as get_worker:
                r = hybrid_renderer.HybridNpuRenderer(model, height=24, width=32, bindings=[])
                r.update_scene(data, camera=0)
                np.testing.assert_array_equal(r.render(), rgb)
                r.enable_depth_rendering()
                np.testing.assert_array_equal(r.render(), depth)
                get_worker.assert_not_called()
                r.close()

    def test_hybrid_render_calls_gs_worker_and_preserves_depth_and_seg(self):
        model, data = _model()
        with tempfile.TemporaryDirectory() as tmp:
            ply = Path(tmp) / "cup.ply"
            _write_test_ply(ply)
            binding = bindings.BodyBinding(
                body_id=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cup::base"),
                body_name="cup::base",
                ply=ply,
            )
            h, w = 24, 32
            mesh_rgb = np.full((h, w, 3), 40, dtype=np.uint8)
            hidden_depth = np.full((h, w), 2.4, dtype=np.float32)
            mesh_depth = np.full((h, w), 1.25, dtype=np.float32)
            mesh_seg = np.full((h, w, 2), 3, dtype=np.int32)
            seen_groups: list[int] = []

            def fake_mesh_render(_self):
                group = int(model.geom_group[1])
                seen_groups.append(group)
                depth = hidden_depth if group == bindings.HIDDEN_GEOM_GROUP else mesh_depth
                return mesh_rgb.copy(), depth.copy(), mesh_seg.copy()

            calls: list[dict] = []

            class FakeGsWorker:
                def request(self, message: dict) -> dict:
                    calls.append(message)
                    if message["op"] == "load":
                        return {"ok": True, "timing": {"load_s": 0.01}}
                    if message["op"] == "composite":
                        shm = shared_memory.SharedMemory(name=message["shm"])
                        try:
                            buf_rgb = np.ndarray((h, w, 3), np.uint8, shm.buf, 0)
                            buf_depth = np.ndarray((h, w), np.float32, shm.buf, h * w * 3)
                            np.testing.assert_array_equal(buf_depth, mesh_depth)
                            buf_rgb[:] = 200  # simulated 3DGS composited appearance
                        finally:
                            shm.close()
                        return {"ok": True, "timing": {"total_s": 0.01}, "calibration": {}, "gs_cover": 0.5}
                    raise AssertionError(message)

            hybrid_renderer._loaded_gs.clear()
            with mock.patch.object(tex_renderer.TexNpuRenderer, "_render_all", fake_mesh_render):
                with mock.patch.object(hybrid_renderer, "_get_gs_worker", return_value=FakeGsWorker()):
                    r = hybrid_renderer.HybridNpuRenderer(model, height=h, width=w, bindings=[binding])
                    r.update_scene(data, camera=0)
                    out_rgb = r.render()
                    r.enable_depth_rendering()
                    out_depth = r.render()
                    r.enable_segmentation_rendering()
                    out_seg = r.render()
                    r.close()

            self.assertEqual(seen_groups, [bindings.HIDDEN_GEOM_GROUP, 0])
            self.assertEqual(int(model.geom_group[1]), 0)  # restored after render
            self.assertEqual([c["op"] for c in calls], ["load", "composite"])
            self.assertEqual(int(out_rgb[0, 0, 0]), 200)
            np.testing.assert_array_equal(out_depth, mesh_depth)
            np.testing.assert_array_equal(out_seg, mesh_seg)

    def test_mujoco_mesh_backend_keeps_bound_prop_depth(self):
        model, data = _model()
        saved_backend = os.environ.get("STEWARD_HYBRID_MESH_BACKEND")
        os.environ["STEWARD_HYBRID_MESH_BACKEND"] = "mujoco"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ply = Path(tmp) / "cup.ply"
                _write_test_ply(ply)
                binding = bindings.BodyBinding(
                    body_id=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cup::base"),
                    body_name="cup::base",
                    ply=ply,
                )
                h, w = 48, 64

                class FakeGsWorker:
                    def request(self, message: dict) -> dict:
                        if message["op"] == "load":
                            return {"ok": True, "timing": {"load_s": 0.01}}
                        if message["op"] == "composite":
                            return {"ok": True, "timing": {"total_s": 0.01}, "calibration": {}, "gs_cover": 0.0}
                        raise AssertionError(message)

                hybrid_renderer._loaded_gs.clear()
                with mock.patch.object(hybrid_renderer, "_get_gs_worker", return_value=FakeGsWorker()):
                    hidden = hybrid_renderer.HybridNpuRenderer(model, height=h, width=w, bindings=[binding])
                    hidden.update_scene(data, camera=0)
                    hidden.enable_depth_rendering()
                    hybrid_depth = hidden.render().copy()
                    hidden.close()

                with bindings.hide_bound_geoms(model, [binding]):
                    ref = mujoco.Renderer(model, height=h, width=w)
                    ref.update_scene(data, camera=0)
                    ref.enable_depth_rendering()
                    hidden_only = ref.render().copy()
                    ref.close()

                visible = mujoco.Renderer(model, height=h, width=w)
                visible.update_scene(data, camera=0)
                visible.enable_depth_rendering()
                mesh_depth = visible.render().copy()
                visible.close()

            closer = mesh_depth + 1e-4 < hidden_only
            self.assertTrue(bool(closer.any()))
            np.testing.assert_allclose(hybrid_depth[closer], mesh_depth[closer], atol=1e-4)
            self.assertGreater(float(np.median(hidden_only[closer] - hybrid_depth[closer])), 0.01)
        finally:
            if saved_backend is None:
                os.environ.pop("STEWARD_HYBRID_MESH_BACKEND", None)
            else:
                os.environ["STEWARD_HYBRID_MESH_BACKEND"] = saved_backend

    def test_install_requires_explicit_backend_and_eager_pings(self):
        saved_renderer = mujoco.Renderer
        keys = ("STEWARD_RENDER_BACKEND", "NPU_DEVICE", "STEWARD_NPU_HYBRID_EAGER")
        saved_env = {k: os.environ.get(k) for k in keys}
        try:
            os.environ.pop("STEWARD_RENDER_BACKEND", None)
            with self.assertRaises(RuntimeError):
                hybrid_renderer.install()

            os.environ["STEWARD_RENDER_BACKEND"] = "npu_hybrid"
            os.environ["NPU_DEVICE"] = "0"
            os.environ["STEWARD_NPU_HYBRID_EAGER"] = "1"
            tex_w = mock.Mock()
            gs_w = mock.Mock()
            with mock.patch.object(tex_renderer, "_get_worker", return_value=tex_w):
                with mock.patch.object(hybrid_renderer, "_get_gs_worker", return_value=gs_w):
                    hybrid_renderer.install()
            self.assertIs(mujoco.Renderer, hybrid_renderer.HybridNpuRenderer)
            tex_w.request.assert_called_once_with({"op": "ping"})
            gs_w.request.assert_called_once_with({"op": "ping"})
        finally:
            mujoco.Renderer = saved_renderer
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
