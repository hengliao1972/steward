#!/usr/bin/env python3
"""Self-contained end-to-end tests for Steward Real2Sim v6 Stages 3-6, conveyor builder, and CLI."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
import _gl_bootstrap  # noqa: E402, F401

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402

PKG_HOME = Path(__file__).resolve().parents[1]
SRC_DIR = PKG_HOME / "src"
PKG_DIR = SRC_DIR / "real2sim"
for _p in (str(SRC_DIR), str(PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from real2sim.control.embodiment_ik import load_embodiment_controller
from real2sim.pipeline.run_e2e import run_stage3_upgrades, run_stage6_verify
from real2sim.scene.conveyor_builder import detect_conveyor_candidates


SYNTHETIC_CONVEYOR_SCENE = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint damping="1.0" armature="0.05"/>
  </default>
  <asset>
    <material name="mat_belt" rgba="0.12 0.28 0.20 1"/>
    <material name="mat_rail" rgba="0.72 0.74 0.76 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1"/>
    <camera name="main_cam" pos="0.8 0.0 1.4" xyaxes="0 1 0 -0.5 0 0.866"/>
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.8 0.8 0.8 1"/>
    <geom name="tabletop" type="box" pos="0 0 0.70" size="0.8 0.5 0.02" rgba="0.7 0.6 0.5 1"/>
    <body name="conveyor_fixture" pos="0.15 0.0 0.72">
      <geom name="conveyor_belt" type="box" pos="0 0 0.02" size="0.32 0.06 0.005" material="mat_belt"/>
      <geom name="conveyor_rail_left" type="box" pos="0 0.065 0.025" size="0.32 0.005 0.012" material="mat_rail"/>
      <geom name="conveyor_rail_right" type="box" pos="0 -0.065 0.025" size="0.32 0.005 0.012" material="mat_rail"/>
    </body>
    <body name="arm_base" pos="-0.35 0 0.72">
      <geom type="cylinder" size="0.04 0.04" mass="1.0"/>
      <body name="link1" pos="0 0 0.08">
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.12" size="0.025" mass="0.4"/>
        <body name="link2" pos="0 0 0.12">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
          <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.022" mass="0.4"/>
          <body name="link3" pos="0.25 0 0">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.2 2.2"/>
            <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.02" mass="0.3"/>
            <body name="link4" pos="0.22 0 0">
              <joint name="j4" type="hinge" axis="1 0 0" range="-2.8 2.8"/>
              <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.018" mass="0.2"/>
              <body name="link5" pos="0.06 0 0">
                <joint name="j5" type="hinge" axis="0 1 0" range="-2.2 2.2"/>
                <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.016" mass="0.15"/>
                <body name="gripper" pos="0.05 0 0">
                  <joint name="j6" type="hinge" axis="1 0 0" range="-2.8 2.8"/>
                  <geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                  <site name="tcp_site" pos="0.04 0 0" size="0.005"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="payload_box" pos="0.0 0.0 0.765">
      <freejoint/>
      <geom type="box" size="0.02 0.02 0.02" mass="0.08" friction="1.2 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="80" kv="8"/>
    <position name="a2" joint="j2" kp="80" kv="8"/>
    <position name="a3" joint="j3" kp="80" kv="8"/>
    <position name="a4" joint="j4" kp="50" kv="5"/>
    <position name="a5" joint="j5" kp="50" kv="5"/>
    <position name="a6" joint="j6" kp="30" kv="3"/>
  </actuator>
</mujoco>
"""


class TestReal2SimE2EPipeline(unittest.TestCase):
    def test_bundled_frozen_verifier_sha256_exact(self) -> None:
        vp = PKG_DIR / "eval" / "isolated_verify.py"
        self.assertTrue(vp.is_file())
        digest = hashlib.sha256(vp.read_bytes()).hexdigest()
        self.assertEqual(digest, "c31a2e19e6c2dd3ec8e64a32cacd2f4fa822d6633e41ba3e2c0bcf1bb06c919c")

    def test_stage3_conveyor_upgrade_brighten_and_roller_transport(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r2s_e2e_conv_") as td:
            tdp = Path(td)
            src = tdp / "stage1"
            dst = tdp / "stage3"
            src.mkdir()
            (src / "scene.xml").write_text(SYNTHETIC_CONVEYOR_SCENE, encoding="utf-8")

            cands = detect_conveyor_candidates(src / "scene.xml")
            self.assertGreaterEqual(len(cands), 1)

            rep = run_stage3_upgrades(src, dst, swap_dex1=False, auto_conveyor=True, brighten=True)
            self.assertTrue(rep["conveyor_upgraded"])
            self.assertTrue(rep["brightened"])
            self.assertTrue(rep["bright_report"]["physics_check"]["bit_exact"])
            self.assertEqual(rep["bright_report"]["physics_check"]["max_qpos_diff"], 0.0)
            n_rol = int(rep["conveyor_report"]["n_rollers"])
            self.assertGreaterEqual(n_rol, 20)

            # Drive newly-built conveyor rollers via BaseEmbodimentController.set_conveyor_velocity!
            m = mj.MjModel.from_xml_path(str(dst / "scene.xml"))
            d = mj.MjData(m)
            ctrl = load_embodiment_controller(m, d)
            self.assertEqual(len(ctrl.spec.conveyor_act_ids), n_rol)
            bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "payload_box")
            x0 = float(d.xpos[bid][0])
            u_spin = ctrl.set_conveyor_velocity(np.zeros(m.nu, dtype=np.float64), 15.0)
            ctrl.hold_steps(u_spin, duration_s=0.8)
            x1 = float(d.xpos[bid][0])
            self.assertGreater(abs(x1 - x0), 0.008, f"Conveyor rollers failed to move payload: x0={x0}, x1={x1}")

            # Stop conveyor and run CLI inspect + Stage-6 no-render verify smoke check
            u_stop = ctrl.set_conveyor_velocity(np.zeros(m.nu, dtype=np.float64), 0.0)
            ctrl.hold_steps(u_stop, duration_s=0.2)
            ctrl_npz = tdp / "ctrl.npz"
            ctrl.export_ctrl_npz(ctrl_npz)

            v_res = run_stage6_verify(dst / "scene.xml", ctrl_npz, tdp / "verify_out", render=False)
            self.assertEqual(v_res["verify_rc"], 0)
            self.assertIsNotNone(v_res["verify_report"])

            cli_out = subprocess.check_output(
                [sys.executable, "-B", "-m", "real2sim.cli", "inspect", str(dst / "scene.xml")],
                env={"PYTHONPATH": f"{SRC_DIR}:{PKG_DIR}", "PATH": "/usr/bin:/bin"},
                text=True,
            )
            parsed = json.loads(cli_out)
            self.assertEqual(parsed["conveyor_actuators"], n_rol)
            self.assertTrue(parsed["feasible_for_teacher"])

    def test_rsi_commit_gate_and_stage2_module_import(self) -> None:
        import real2sim
        from real2sim.rsi import rsi_router, trajectory_diagnosis
        from real2sim.rsi.commit_gate import build_protected_manifest, verify_protected_hashes
        from real2sim.scene import audit_table_heights, metric_height_calibrator, stage2_visual_self_refine as s2

        self.assertEqual(real2sim.__version__, "6.0.0")
        self.assertIsNotNone(s2._VLM_TX)
        self.assertTrue(callable(rsi_router.route_remediation_plan))
        self.assertTrue(callable(trajectory_diagnosis.diagnose_trajectory))
        self.assertTrue(callable(audit_table_heights.detect_floor_z))
        self.assertTrue(callable(metric_height_calibrator.calibrate_scene))

        # Default protected manifest must resolve all bundled files without FileNotFoundError
        default_man = build_protected_manifest(PKG_DIR)
        default_chk = verify_protected_hashes(default_man, PKG_DIR)
        self.assertTrue(default_chk["ok"], f"Default protected manifest check failed: {default_chk}")

        with tempfile.TemporaryDirectory(prefix="r2s_rsi_cg_") as td:
            tdp = Path(td)
            f = tdp / "a.txt"
            f.write_text("ok", encoding="utf-8")
            man = build_protected_manifest(tdp, ["a.txt"])
            res_ok = verify_protected_hashes(man, tdp, required_relpaths=["a.txt"])
            self.assertTrue(res_ok["ok"])
            f.write_text("tampered", encoding="utf-8")
            res_bad = verify_protected_hashes(man, tdp, required_relpaths=["a.txt"])
            self.assertFalse(res_bad["ok"])

    def test_stage3_overlap_and_protected_dir_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r2s_guard_") as td:
            tdp = Path(td)
            src = tdp / "scene_a"
            src.mkdir()
            (src / "scene.xml").write_text(SYNTHETIC_CONVEYOR_SCENE, encoding="utf-8")
            sentinel = src / "keep.txt"
            sentinel.write_text("do-not-delete", encoding="utf-8")

            # Same dir, parent dir, child dir, package root, and package subdirectories must all be rejected without deletion
            for bad_dst in (src, tdp, src / "nested_out", PKG_HOME, PKG_DIR / "scene", Path("/")):
                with self.assertRaises(ValueError):
                    run_stage3_upgrades(src, bad_dst)
            self.assertTrue(sentinel.is_file())

    def test_r2_regression_guards(self) -> None:
        from unittest import mock
        from real2sim import cli as r2s_cli
        from real2sim.pipeline import run_e2e

        # 1. Stage-2 include promotion copies generated _s2sr_inc_*.xml alongside refined_scene.xml
        with tempfile.TemporaryDirectory(prefix="r2s_s2_inc_") as td:
            tdp = Path(td)
            s2_out = tdp / "stage2_refine"
            wrap = tdp / "scene_wrap"
            s2_out.mkdir()
            wrap.mkdir()
            (s2_out / "_s2sr_inc_extra.xml").write_text(
                '<mujocoinclude><geom name="extra_box" type="box" pos="0 0 0.5" size="0.1 0.1 0.1"/></mujocoinclude>\n',
                encoding="utf-8",
            )
            (s2_out / "refined_scene.xml").write_text(
                '<mujoco><worldbody><include file="_s2sr_inc_extra.xml"/></worldbody></mujoco>\n',
                encoding="utf-8",
            )
            extras = run_e2e._promote_stage2_refined_xml(s2_out / "refined_scene.xml", s2_out, wrap)
            self.assertEqual(extras, ["_s2sr_inc_extra.xml"])
            self.assertTrue((wrap / "_s2sr_inc_extra.xml").is_file())
            m = mj.MjModel.from_xml_path(str(wrap / "scene.xml"))
            self.assertGreaterEqual(m.ngeom, 1)

        # 2. Reused out_dir must NOT retain stale staged_input/vision_spec.json
        with tempfile.TemporaryDirectory(prefix="r2s_stale_") as td:
            tdp = Path(td)
            src = tdp / "scene_no_vis"
            out = tdp / "reused_out"
            src.mkdir()
            (src / "scene.xml").write_text(SYNTHETIC_CONVEYOR_SCENE, encoding="utf-8")
            stale_dir = out / "staged_input"
            stale_dir.mkdir(parents=True)
            (stale_dir / "vision_spec.json").write_text('{"objects": [{"id": "stale"}]}', encoding="utf-8")
            res = run_e2e.run_e2e_from_scene("stale_test", src, out, auto_conveyor=False, brighten=False, run_teacher=True)
            self.assertFalse(res["overall_ok"])
            self.assertEqual(res["stage4_vision_spec"]["source"], "none")
            self.assertEqual(res["stage5_teacher"]["error"], "missing_vision_spec_and_source_video")

        # 3. Automatic Stage-4 failure must fail overall_ok even when run_teacher=False
        with tempfile.TemporaryDirectory(prefix="r2s_s4_fail_") as td:
            tdp = Path(td)
            src = tdp / "scene_vid"
            out = tdp / "out_s4"
            src.mkdir()
            (src / "scene.xml").write_text(SYNTHETIC_CONVEYOR_SCENE, encoding="utf-8")
            (src / "source_video.mp4").write_bytes(b"not-a-valid-mp4")
            res = run_e2e.run_e2e_from_scene("s4_fail", src, out, auto_conveyor=False, brighten=False, run_teacher=False)
            self.assertEqual(res["stage4_vision_spec"]["source"], "auto_vision_spec")
            self.assertFalse(res["stage4_vision_spec"]["ok"])
            self.assertFalse(res["overall_ok"])

        # 4. Standalone CLI `verify --robot-eye` must return non-zero when robot_eye.ok is False
        with mock.patch.object(
            r2s_cli,
            "run_stage6_verify",
            return_value={"strict_rsi_gate_pass": True, "robot_eye": {"ok": False}},
        ), mock.patch.object(
            sys, "argv", ["real2sim", "verify", "a.xml", "b.npz", "out", "--robot-eye"]
        ):
            self.assertEqual(r2s_cli.main(), 2)

        # 5. Dex1 swapper resolves env REAL2SIM_DEX1_ORIGIN dynamically when origin_dir=None (reaches URDF lookup, never TypeError)
        import os
        import re
        from types import SimpleNamespace
        from real2sim.scene import dex1_swapper

        with tempfile.TemporaryDirectory(prefix="r2s_dex1_env_") as td:
            tdp = Path(td)
            src = tdp / "g1_src"
            dst = tdp / "g1_dst"
            src.mkdir()
            (src / "scene.xml").write_text(SYNTHETIC_CONVEYOR_SCENE, encoding="utf-8")
            custom_origin = (tdp / "custom_dex1_origin").resolve()
            fake_g1 = SimpleNamespace(embodiment="unitree_g1", hand_type="dex3", prefix="")
            with mock.patch.dict(os.environ, {"REAL2SIM_DEX1_ORIGIN": str(custom_origin)}), mock.patch.object(
                dex1_swapper, "discover_robot_spec", return_value=fake_g1
            ):
                with self.assertRaises(FileNotFoundError) as ctx:
                    dex1_swapper.swap_g1_to_dex1(src, dst, origin_dir=None)
            self.assertIn(str(custom_origin), str(ctx.exception))

        # 6. Dex1 swap temp directory uses mkdtemp and never deletes a source named _<dst>_dex1_tmp
        with tempfile.TemporaryDirectory(prefix="r2s_dex1_tmp_") as td:
            tdp = Path(td)
            src = tdp / "_output_dex1_tmp"
            dst = tdp / "output"
            src.mkdir()
            (src / "scene.xml").write_text(SYNTHETIC_CONVEYOR_SCENE, encoding="utf-8")
            sentinel = src / "preserve_me.txt"
            sentinel.write_text("alive", encoding="utf-8")

            def _fake_swap(src_d: Path, dst_d: Path, **kw: object) -> dict[str, object]:
                self.assertNotIn("origin_dir", kw)
                shutil.copytree(src_d, dst_d)
                return {"status": "MOCK_SWAPPED"}

            import shutil
            with mock.patch.object(dex1_swapper, "swap_g1_to_dex1", side_effect=_fake_swap):
                rep = run_stage3_upgrades(src, dst, swap_dex1=True, auto_conveyor=False, brighten=False)
            self.assertTrue(rep["dex1_swapped"])
            self.assertTrue(sentinel.is_file(), "Source named _output_dex1_tmp must survive Dex1 temp swap")

        # 7. run_e2e_from_video rejects inputs inside out_dir (any stage subdir) BEFORE cleanup, wipes stale stage1_build, and picks newest XML
        with tempfile.TemporaryDirectory(prefix="r2s_video_e2e_") as td:
            tdp = Path(td)
            out = tdp / "vid_out"
            for rel_sub in ("input.mp4", "stage1_build/input.mp4", "stage1_scene_normalized/input.mp4", "stage2_refine/input.mp4"):
                bad_vid = out / rel_sub
                bad_vid.parent.mkdir(parents=True, exist_ok=True)
                bad_vid.write_bytes(b"keep-input-video")
                with self.assertRaises(ValueError):
                    run_e2e.run_e2e_from_video(bad_vid, out, run_stage2_refine=True)
                self.assertTrue(bad_vid.is_file(), f"Input video deleted before overlap guard: {bad_vid}")

            # Stale stage1_build/old/scene.xml is wiped; newest model.xml beats older scene.xml; keyframe/max_duration forwarded
            real_vid = tdp / "external_real.mp4"
            real_vid.write_bytes(b"fake-video-bytes")
            stale_xml = out / "stage1_build" / "old_run" / "scene.xml"
            stale_xml.parent.mkdir(parents=True, exist_ok=True)
            stale_xml.write_text("<mujoco><!-- stale --></mujoco>", encoding="utf-8")

            def _fake_s1_run(cmd: list[str], env: dict[str, str] | None = None, **_: object) -> SimpleNamespace:
                s1_root = Path((env or {})["R2S_RUNS"])
                # Stale XML must already have been cleared before Stage 1 ran
                self.assertFalse((s1_root / "old_run" / "scene.xml").exists())
                older = s1_root / "r1" / "scene.xml"
                newer = s1_root / "r2" / "model.xml"
                older.parent.mkdir(parents=True, exist_ok=True)
                newer.parent.mkdir(parents=True, exist_ok=True)
                older.write_text("<mujoco><!-- older --></mujoco>", encoding="utf-8")
                newer.write_text("<mujoco><!-- newer-model --></mujoco>", encoding="utf-8")
                os.utime(older, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
                os.utime(newer, ns=(1_700_000_005_000_000_000, 1_700_000_005_000_000_000))
                return SimpleNamespace(returncode=0)

            captured: dict[str, object] = {}

            def _fake_from_scene(scene_id: str, scene_wrap: Path, out_d: Path, **kw: object) -> dict[str, object]:
                captured["scene_xml_text"] = (scene_wrap / "scene.xml").read_text(encoding="utf-8")
                captured["kwargs"] = kw
                return {"overall_ok": True}

            with mock.patch.object(run_e2e, "_probe_video", return_value={"path": str(real_vid), "fps": 20.0}), \
                 mock.patch.object(run_e2e.subprocess, "run", side_effect=_fake_s1_run), \
                 mock.patch.object(run_e2e, "run_e2e_from_scene", side_effect=_fake_from_scene):
                v_res = run_e2e.run_e2e_from_video(
                    real_vid, out, keyframe="home_kf", max_duration_s=19.5, run_stage2_refine=False, run_teacher=False
                )
            self.assertTrue(v_res["overall_ok"])
            self.assertIn("newer-model", str(captured["scene_xml_text"]))
            self.assertEqual(captured["kwargs"]["keyframe"], "home_kf")
            self.assertEqual(captured["kwargs"]["max_duration_s"], 19.5)

        # 8. pyproject.toml version parity and declared base + stage1/all runtime dependencies (Py 3.10+ compatible)
        import real2sim

        raw_toml = (PKG_HOME / "pyproject.toml").read_text(encoding="utf-8")
        try:
            import tomllib  # Python 3.11+

            meta = tomllib.loads(raw_toml)
            proj_ver = meta["project"]["version"]
            base_deps = " ".join(meta["project"]["dependencies"])
            opt_deps = {k: " ".join(v) for k, v in meta["project"]["optional-dependencies"].items()}
        except ModuleNotFoundError:
            # Pure-stdlib TOML fallback for Python 3.10
            m_ver = re.search(r'^version\s*=\s*"([^"]+)"', raw_toml, re.MULTILINE)
            self.assertIsNotNone(m_ver)
            proj_ver = m_ver.group(1)  # type: ignore[union-attr]
            m_base = re.search(r'^dependencies\s*=\s*\[([^\]]*)\]', raw_toml, re.MULTILINE | re.DOTALL)
            self.assertIsNotNone(m_base)
            base_deps = m_base.group(1)  # type: ignore[union-attr]
            opt_deps = {}
            for extra in ("stage1", "all"):
                m_ex = re.search(rf'^{extra}\s*=\s*\[([^\]]*)\]', raw_toml, re.MULTILINE | re.DOTALL)
                self.assertIsNotNone(m_ex, f"Missing optional dependency group {extra}")
                opt_deps[extra] = m_ex.group(1)  # type: ignore[union-attr]

        self.assertEqual(proj_ver, real2sim.__version__)
        self.assertIn("Pillow", base_deps)
        self.assertIn("trimesh", base_deps)
        for extra in ("stage1", "all"):
            self.assertIn("steward", opt_deps[extra])
            self.assertIn("coacd", opt_deps[extra])

    def test_cli_run_propagates_failure_exit_code_and_stage1_parity(self) -> None:
        from real2sim.pipeline.run_e2e import resolve_support_dir

        svc_dir = resolve_support_dir("services")
        s1_dir = resolve_support_dir("stage1_builder")
        self.assertTrue((svc_dir / "preflight.py").is_file())
        self.assertTrue((s1_dir / "videos.sha256").is_file())
        self.assertTrue((s1_dir / "run_stage1_npu.sh").is_file())

        # Verify TypeScript source & compiled JS export identical 22 tools
        ts_src = (s1_dir / "dsh/dsh-tool-real2sim/src/index.ts").read_text(encoding="utf-8")
        js_lib = (s1_dir / "dsh/dsh-tool-real2sim/lib/index.js").read_text(encoding="utf-8")
        self.assertEqual(ts_src.count("defineTool("), 22)
        self.assertEqual(js_lib.count("defineTool("), 22)

        # CLI `run --from-scene ... --run-teacher` without vision_spec/source_video must fail with exit != 0
        with tempfile.TemporaryDirectory(prefix="r2s_cli_fail_") as td:
            tdp = Path(td)
            src = tdp / "scene_no_vis"
            src.mkdir()
            (src / "scene.xml").write_text(SYNTHETIC_CONVEYOR_SCENE, encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "real2sim.cli",
                    "run",
                    "--from-scene",
                    str(src),
                    str(tdp / "out"),
                    "--run-teacher",
                ],
                env={"PYTHONPATH": f"{SRC_DIR}:{PKG_DIR}", "PATH": "/usr/bin:/bin"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, f"Expected non-zero exit on missing vision_spec, got 0:\n{proc.stdout}")
            parsed = json.loads(proc.stdout)
            self.assertFalse(parsed["overall_ok"])
            self.assertEqual(parsed["stage5_teacher"]["error"], "missing_vision_spec_and_source_video")


if __name__ == "__main__":
    unittest.main(verbosity=2)
