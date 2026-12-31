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
            renderer.update_from_pose.assert_called_once_with(
                port.d, pose, scene_option=option.return_value, camera_name="registry",
            )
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


class PortRegressionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "path", [str(BENCHMARKS / "robot_ports"), *sys.path]))

    def test_only_selected_object_suites_request_extra_external_camera_samples(self):
        from libero_port import LiberoPort
        from libero_plus_port import LiberoPlusPort
        from libero_pro_port import LiberoProPort
        from metaworld_port import MetaWorldPort
        from renderer_factory import _camera_sampling

        for cls, suite, expected in (
            (LiberoPort, "libero_object", {"agentview": 2}),
            (LiberoPort, "libero_spatial", {}),
            (LiberoProPort, "libero_object_swap", {"agentview": 2}),
            (LiberoPlusPort, "libero_object", {}),
        ):
            port = cls.__new__(cls)
            port.suite = suite
            self.assertEqual(_camera_sampling(port), expected)
        self.assertEqual(_camera_sampling(MetaWorldPort.__new__(MetaWorldPort)), {})

    def test_vlabench_sampling_leaves_side_cameras_unchanged(self):
        from vlabench_port import VLABenchPort

        port = VLABenchPort.__new__(VLABenchPort)
        for name, count in (("select_painting", 3), ("select_mahjong", 4), ("select_toy", 1)):
            port.task_key = name
            self.assertEqual(port.t4_camera_sampling(), {"forward": count})
        port.task_key = "select_book"
        self.assertEqual(port.t4_camera_sampling(), {})

    def test_metaworld_enables_cube_projection_only_on_its_renderer(self):
        import libero_port
        from metaworld_port import MetaWorldPort

        renderer = SimpleNamespace(project_cubes=False)
        MetaWorldPort.__new__(MetaWorldPort).configure_t4_camera(renderer)
        self.assertTrue(renderer.project_cubes)
        self.assertFalse(getattr(libero_port.LiberoPort, "project_cubes", False))

    def test_only_flower_acceleration_failure_retries_with_original_configuration(self):
        import vlabench_port as vb

        class PhysicsError(Exception):
            pass

        self.enterContext(patch.dict(sys.modules, {"dm_control.rl.control": SimpleNamespace(PhysicsError=PhysicsError)}))
        recover = self.enterContext(patch.object(vb, "_settle_flowers"))
        load = Mock()
        cfg = {"trial": [31]}
        self.assertEqual(vb._load_episode(load, "insert_flower", cfg), (load.return_value, False))
        load.side_effect = PhysicsError("Warning(s) raised: mjWARN_BADQACC")
        with self.assertRaises(PhysicsError):
            vb._load_episode(load, "other", cfg)
        load.side_effect = PhysicsError("Warning(s) raised: mjWARN_BADQACC, mjWARN_BADQVEL")
        with self.assertRaises(PhysicsError):
            vb._load_episode(load, "insert_flower", cfg)
        recover.assert_not_called()
        load.side_effect = None

        def fail():
            cfg["trial"].clear()
            raise PhysicsError("Warning(s) raised: mjWARN_BADQACC")

        load.return_value.reset.side_effect = fail
        self.assertEqual(vb._load_episode(load, "insert_flower", cfg), (recover.return_value, True))
        recover.assert_called_once_with({"trial": [31]})
        load.return_value.close.assert_called_once()

    def test_flower_recovery_restores_solver_and_rejects_unstable_states(self):
        import vlabench_port as vb

        model = SimpleNamespace(opt=SimpleNamespace(integrator=3))
        state = np.zeros(3)
        data = SimpleNamespace(qpos=state, qvel=state, qacc=state, warning=SimpleNamespace(number=np.zeros(8)))
        env = Mock()
        env.physics.model.ptr, env.physics.data.ptr = model, data
        api = SimpleNamespace(ROBOT_CONFIG={"franka": {}}, TASK_CONFIG={"default": {}},
                              register=Mock(), LM4ManipDMEnv=Mock(return_value=env))
        mj = SimpleNamespace(mjtIntegrator=SimpleNamespace(mjINT_RK4=1), mj_forward=Mock())
        self.enterContext(patch.dict(sys.modules, {"VLABench.envs": api, "mujoco": mj}))

        def reset():
            model.opt.integrator = 3
            env.add_extra_hook.call_args.args[1](env.physics, None)
            self.assertEqual(model.opt.integrator, 1)

        env.reset.side_effect = reset
        self.assertIs(vb._settle_flowers({}), env)
        self.assertEqual(env.reset.call_count, 2)
        self.assertEqual(model.opt.integrator, 3)
        mj.mj_forward.assert_called_once_with(model, data)
        env.add_extra_hook.call_args.args[1](env.physics, None)
        self.assertEqual(model.opt.integrator, 3)
        data.warning.number[0] = 1
        with self.assertRaisesRegex(RuntimeError, "Unstable"):
            vb._settle_flowers({})
        env.close.assert_called_once()


class RoboCasaSampleTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "path", [str(BENCHMARKS / "robocasa"),
                                                     str(BENCHMARKS / "robot_ports"), *sys.path]))

    @patch.dict(os.environ, STEWARD_MUJOCO_SHADING="gouraud", STEWARD_T4_RGB_SSAA="1",
                RC_T4_DEPTH_SAMPLE="mesa4", RC_T4_RGB="msaa4")
    def test_msaa4_is_opt_in_and_does_not_change_the_depth_sample(self):
        import robocasa_port

        camera = SimpleNamespace()
        port = SimpleNamespace(m=SimpleNamespace(mat_shininess=np.array([-.1, 0.])))
        configure = robocasa_port.RoboCasaPort.configure_t4_camera
        configure(port, camera)
        self.assertTrue(camera.msaa4 and camera.supersample_rgb and camera.resolve_shininess)
        self.assertEqual(camera.rgb_depth_sample, (.375, .875))
        with patch.dict(os.environ, RC_T4_RGB="quality"):
            configure(port, camera)
            self.assertTrue(camera.supersample_rgb)
            self.assertFalse(camera.msaa4)
            self.assertEqual(camera.rgb_depth_sample, (.375, .875))
        with patch.dict(os.environ, RC_T4_DEPTH_SAMPLE="legacy"):
            with self.assertRaisesRegex(ValueError, "independent"):
                configure(port, camera)
        with patch.dict(os.environ, STEWARD_T4_RGB_SSAA="2"):
            with self.assertRaisesRegex(ValueError, "already supersamples"):
                configure(port, camera)
        with patch.dict(os.environ):
            del os.environ["RC_T4_RGB"], os.environ["RC_T4_DEPTH_SAMPLE"]
            configure(port, camera)
            self.assertFalse(camera.msaa4 or camera.supersample_rgb or camera.resolve_shininess)
            self.assertIsNone(camera.rgb_depth_sample)

    @patch.dict(os.environ, STEWARD_BENCH_RENDERER="t4", RC_T4_RGB="msaa4")
    def test_unconfigured_sidecar_cannot_return_legacy_pixels_for_msaa4(self):
        import robocasa_port as rc

        sidecar = Mock(spec=rc.rf.SidecarCameras)
        with patch.object(rc.rf, "load_mujoco_renderer", return_value=sidecar):
            with self.assertRaisesRegex(ValueError, "in-process"):
                rc.load_renderer(Mock())
        sidecar.close.assert_called_once()
