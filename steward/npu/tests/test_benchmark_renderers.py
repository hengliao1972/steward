"""CPU checks for explicit T4 routing and SAPIEN 3 material export."""
import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"


class RendererTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "path", [
            str(BENCHMARKS / "robot_ports"), str(BENCHMARKS / "simplerenv"), *sys.path,
        ]))

    @patch.dict(os.environ, STEWARD_T4_RGB_SSAA="1")
    def test_t4_pixel_queries_share_only_the_current_camera_observation(self):
        import libero_port
        import renderer_factory as rf

        port = libero_port.LiberoPort.__new__(libero_port.LiberoPort)
        port.steps = 513
        port.cameras = {"agentview": (3, 2), "wrist": (3, 2)}
        port.d = SimpleNamespace(time=25.9)
        port.renderer = rf.SidecarCameras.__new__(rf.SidecarCameras)
        port.renderer.info = {"mode": "t4"}
        port.renderer.render = Mock(side_effect=lambda c, w, h: (
            np.full((h, w, 3), port.steps % 256, np.uint8), np.full((h, w), 1.25)))
        rgb, depth = port.image("agentview")
        rgb.fill(0)
        depth.fill(0)
        port.image("wrist")
        cached_rgb, cached_depth = port.image("agentview")
        self.assertEqual(port.renderer.render.call_count, 2)
        self.assertEqual(port.renderer.info["cache_hits"], 1)
        self.assertTrue((cached_rgb == 1).all() and (cached_depth == 1.25).all())
        port.steps += 1
        self.assertTrue((port.image("agentview")[0] == 2).all())
        port.cameras["agentview"] = (5, 4)
        self.assertEqual(port.image("agentview")[0].shape, (4, 5, 3))
        port.sim_steps = port.steps + 5
        port.image("agentview")
        port.sim_steps += 1
        port.image("agentview")
        port.d.time += 0.05
        port.image("agentview")
        self.assertEqual(port.renderer.render.call_count, 7)
        port.renderer.info["mode"] = "tex_lit"
        port.image("agentview")
        port.image("agentview")
        self.assertEqual(port.renderer.render.call_count, 9)

    @patch.dict(os.environ, STEWARD_T4_RGB_SSAA="2")
    def test_t4_supersampling_averages_rgb_and_preserves_center_depth(self):
        import renderer_factory as rf

        renderer = rf.InProcessMjCameras.__new__(rf.InProcessMjCameras)
        renderer.info = {"mode": "t4"}
        high = np.array([[255, 255, 0, 255], [255, 255, 0, 255]], np.uint8)
        renderer.render = Mock(side_effect=[
            (np.zeros((1, 2, 3), np.uint8), np.array([[0.4, 2.5]])),
            (np.repeat(high[..., None], 3, axis=-1), np.ones((2, 4))),
        ])
        port = SimpleNamespace(cameras={"cam": (2, 1)}, d=SimpleNamespace(time=0), sim_steps=0, renderer=renderer)
        for _ in range(2):
            rgb, depth = rf.render_step_camera(port, "cam")
            np.testing.assert_array_equal(rgb, [[[255] * 3, [128] * 3]])
            np.testing.assert_array_equal(depth, [[0.4, 2.5]])
        self.assertEqual(renderer.render.call_count, 2)
        os.environ["STEWARD_T4_RGB_SSAA"] = "5"
        with self.assertRaisesRegex(ValueError, "STEWARD_T4_RGB_SSAA"):
            rf.render_step_camera(port, "cam")

    def test_t4_registry_camera_and_existing_renderer_paths(self):
        import renderer_factory as rf

        pose = dict(fovy=60, pos=[0, 1, 2], mat=np.eye(3), free_camera_headlight=True)
        port = SimpleNamespace(m=object(), d=object(), camera_pose=Mock(return_value=pose))
        renderer = Mock()
        renderer.render.return_value = np.zeros((2, 2))
        with patch.dict(os.environ, STEWARD_BENCH_RENDERER="t4"), patch.object(rf, "_make_mj_option") as option:
            cameras = rf.InProcessMjCameras(port, Mock(return_value=renderer))
            cameras.render("registry", 2, 2)
            port.camera_pose.assert_called_once_with("registry")
            renderer.update_from_pose.assert_called_once_with(port.d, pose, scene_option=option.return_value)
            renderer.update_scene.assert_not_called()
            plugin = rf._MjRendererInstanceAdapter(port, renderer)
            plugin.render("model", 2, 2)
            renderer.update_scene.assert_called_once_with(port.d, camera="model", scene_option=option.return_value)
            renderer.update_from_pose.assert_called_once()

    def test_unsupported_ports_reject_t4_before_returning_native_images(self):
        # The SimplerEnv port imports SAPIEN 2 and transforms3d before parsing its options.
        core = SimpleNamespace()
        modules = {"sapien": SimpleNamespace(core=core), "sapien.core": core,
                   "transforms3d": SimpleNamespace(), "transforms3d.euler": SimpleNamespace(euler2quat=None),
                   "transforms3d.quaternions": SimpleNamespace(mat2quat=None, quat2mat=None)}
        with patch.dict(sys.modules, modules):
            for name in ("calvin_port", "maniskill2_port", "simplerenv_port"):
                port = importlib.import_module(name)
                with self.subTest(port=name):
                    with self.assertRaisesRegex(SystemExit, "does not support T4"):
                        port._parse_renderer_spec(" T4 ")
                    for raw, expected in (("native", "native"), ("t2", "npu_tex"), ("tex_lit", "tex_lit"),
                                          ("t3", "tex_lit"), ("torch_render", "tex_lit"), ("pkg:make", "plugin")):
                        self.assertEqual(port._parse_renderer_spec(raw)[0], expected)

    def test_maniskill3_t4_requires_a_live_renderer_and_reads_external_rgbd(self):
        import maniskill3_port as ms

        port = ms.ManiSkill3Port.__new__(ms.ManiSkill3Port)
        port.renderer_mode, _ = ms._parse_renderer_spec(" T4 ")
        self.assertEqual(port.renderer_mode, "t4")
        self.assertEqual(ms._parse_renderer_spec("t3")[0], "tex_lit")
        port.cameras = {"cam": (3, 2)}
        port._s3_renderer = None
        with self.assertRaisesRegex(RuntimeError, "T4 renderer"):
            port.image("cam")
        port.obs = {"sensor_param": {"cam": {"intrinsic_cv": np.eye(3), "extrinsic_cv": np.eye(4)}}}
        port.u = SimpleNamespace(_sensors={"cam": SimpleNamespace(camera=SimpleNamespace(near=0.01))})
        expected = np.full((2, 3, 3), 61, np.uint8), np.full((2, 3), .5)
        port._s3_renderer = SimpleNamespace(render_views=lambda views: {next(iter(views)): expected})
        rgb, z = port.image("cam")
        np.testing.assert_array_equal(rgb, expected[0])
        np.testing.assert_array_equal(z, expected[1])

    def test_embedded_gltf_views_preserve_roughness_and_metallic_channels(self):
        import sapien3_renderer as s3

        packed = np.array([[[21, 87, 193], [19, 42, 5]]], np.uint8)
        r = SimpleNamespace(download=lambda: packed, mipmap_levels=2)
        m = SimpleNamespace(download=lambda: packed.copy(), mipmap_levels=2)
        rough, metal = s3._gltf_scalar_maps(r, m)
        np.testing.assert_array_equal(rough[0][:, :, 0], [[87, 42]])
        np.testing.assert_array_equal(metal[0][:, :, 0], [[193, 5]])
        self.assertEqual(rough[1:], (None, False, 2))
        m.download = lambda: packed + 1
        rough, metal = s3._gltf_scalar_maps(r, m)
        np.testing.assert_array_equal(rough[0], packed)
        np.testing.assert_array_equal(metal[0], packed + 1)
