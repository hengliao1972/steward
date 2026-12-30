"""Unit tests for Steward native simulation Route-A M1-M4 capabilities."""
from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_STEWARD_DIR = Path(__file__).resolve().parents[1]
_PORTS_DIR = str(_STEWARD_DIR / "benchmarks" / "robot_ports")
if _PORTS_DIR not in sys.path:
    sys.path.insert(0, _PORTS_DIR)

import eval_route_a as era  # noqa: E402
import steward_native_port as snp  # noqa: E402
from steward.ego.graspnet_planner import GraspPlan  # noqa: E402
from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, TrackedObj  # noqa: E402
from steward.ego.nav_2d import OccupancyMap2D, RoomMemory3D  # noqa: E402
from steward.ego.specs import get_embodiment, get_simulator  # noqa: E402


def _make_obj(oid: int, label: str, xyz: list[float]) -> TrackedObj:
    c = np.asarray(xyz, dtype=np.float64)
    pts = c + np.array(
        [[x, y, z] for x in np.linspace(-0.02, 0.02, 3) for y in np.linspace(-0.02, 0.02, 3) for z in (-0.015, 0.015)]
    )
    return TrackedObj(
        id=oid,
        label=label,
        score=0.95,
        center=c,
        size=np.array([0.05, 0.05, 0.04], dtype=np.float64),
        top_z=float(c[2] + 0.02),
        bottom_z=float(c[2] - 0.02),
        pts_base=pts,
        mask=np.zeros((16, 16), dtype=bool),
        box_xyxy=(1, 1, 8, 8),
    )


def test_m1_m4_occupancy_map_detour_docking_and_narrow_gate():
    occ = OccupancyMap2D(res_m=0.05, half_extent_m=5.0)
    # Build a vertical barrier at x=1.0 spanning y=[-0.8, 0.8] (robot must detour around).
    ys = np.linspace(-0.8, 0.8, 40)
    wall = np.column_stack([np.full(ys.size, 1.0), ys, np.full(ys.size, 0.50)])
    occ.update_from_cloud(wall, (0.0, 0.0, 0.0))
    assert not occ.segment_clear((0.0, 0.0), (2.0, 0.0), inflation_m=0.35)
    path = occ.plan_path((0.0, 0.0), (2.0, 0.0), inflation_m=0.35)
    assert path is not None and len(path) >= 2
    assert all(occ.is_free(wx, wy, 0.30) for wx, wy in path)

    # Docking pose faces target squarely along +X.
    dock = occ.find_docking_pose((2.0, 0.0), (0.0, 0.0), standoff_m=0.58, inflation_m=0.35)
    assert dock is not None
    dx, dy, dyaw = dock
    assert math.hypot(2.0 - dx, 0.0 - dy) == pytest.approx(0.58, abs=0.10)
    expected_yaw = math.atan2(0.0 - dy, 2.0 - dx)
    assert abs((dyaw - expected_yaw + math.pi) % (2.0 * math.pi) - math.pi) < 1e-4

    # M4 narrow gate: wall spans full map height so gate at y=0 is the only opening.
    gate = OccupancyMap2D(res_m=0.05, half_extent_m=4.0)
    for y_val in np.concatenate([np.linspace(-3.95, -0.35, 100), np.linspace(0.35, 3.95, 100)]):
        gate.mark_occupied_world(1.0, float(y_val))
    assert gate.plan_path((0.0, 0.0), (2.0, 0.0), inflation_m=0.40) is None
    tight_path = gate.plan_path((0.0, 0.0), (2.0, 0.0), inflation_m=0.40, tight_inflation_m=0.25)
    assert tight_path is not None and len(tight_path) >= 1


def test_m1_steward_bot_blind_micro_probe_retry():
    sim = get_simulator("steward")
    emb = get_embodiment("steward-bot").to_planner_spec()

    class _ProbePort(Direct6DoFPort):
        def __init__(self):
            super().__init__("http://127.0.0.1:0")
            self.T = np.eye(4, dtype=np.float64)
            self.T[:3, 3] = [0.55, 0.0, 0.72]
            self.closed = False
            self.holding = False
            self.close_calls = 0

        def odometry(self):
            return (0.0, 0.0, 0.0)

        def tcp_pose(self, *a):
            return self.T.copy()

        def proprioception(self):
            return {
                "gripper": {
                    "state": "closed" if self.closed else "open",
                    "holding": self.holding,
                    "holdingHandle": False,
                    "fingerQpos": [],
                }
            }

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def command(self, cmd):
            if "gripper" in cmd:
                if cmd["gripper"] == "close":
                    self.close_calls += 1
                    self.closed = True
                    # Succeed only when micro-probe steps +0.04 m forward in X.
                    self.holding = bool(float(self.T[0, 3]) >= 0.58)
                else:
                    self.closed = False
                    self.holding = False

        def step(self, *a, **kw):
            return 0.05

        def move_tcp_6dof(self, t, *a, **kw):
            self.T = np.asarray(t, dtype=np.float64).copy()
            return True, {}

        def move_tcp_collision_free(self, t, *a, **kw):
            return self.move_tcp_6dof(t, *a, **kw)

    p = _ProbePort()
    rt = GraspNetRuntime(p, None, None, embodiment=emb, sim_spec=sim, enable_dual_view=False)
    rt.T_base_cam_cv = np.eye(4, dtype=np.float64)
    rt.objects[1] = _make_obj(1, "cup", [0.55, 0.0, 0.70])
    rt.scene_pts_base = rt.objects[1].pts_base.copy()
    T_pre = np.eye(4); T_pre[:3, 3] = [0.55, 0.0, 0.85]
    T_g = np.eye(4); T_g[:3, 3] = [0.55, 0.0, 0.72]
    rt._plan_with_relax = lambda *a, **kw: (
        [GraspPlan(T_pre=T_pre, T_grasp=T_g, T_lift=T_pre, width_m=0.05, score=0.9, clearance_m=0.05, ik_ok=True)],
        {},
    )
    res = rt.pick(1)
    assert res["ok"] is True and rt.held_id == 1 and p.close_calls == 2


def test_m2_look_around_room_memory_navigate_and_handle_probe():
    sim = get_simulator("steward")
    emb = get_embodiment("steward-bot").to_planner_spec()

    class _NavPort(Direct6DoFPort):
        def __init__(self):
            super().__init__("http://127.0.0.1:0")
            self.odom = [0.0, 0.0, 0.0]
            self.T = np.eye(4); self.T[:3, 3] = [0.55, 0.0, 0.75]
            self.rot_calls = 0
            self.closed = False
            self.hh = False
            self.close_n = 0

        def odometry(self):
            return tuple(self.odom)

        def tcp_pose(self, *a):
            return self.T.copy()

        def proprioception(self):
            return {
                "gripper": {
                    "state": "closed" if self.closed else "open",
                    "holding": self.hh,
                    "holdingHandle": self.hh,
                    "fingerQpos": [],
                }
            }

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def move_base(self, x, y, yaw, **kw):
            self.rot_calls += 1
            self.odom = [float(x), float(y), float(yaw)]
            return True

        def command(self, cmd):
            if "gripper" in cmd:
                if cmd["gripper"] == "close":
                    self.close_n += 1
                    self.closed = True
                    self.hh = self.close_n >= 2
                else:
                    self.closed = False
                    self.hh = False

        def step(self, *a, **kw):
            return 0.05

        def move_tcp_6dof(self, t, *a, **kw):
            self.T = np.asarray(t, dtype=np.float64).copy()
            return True, {}

        def move_tcp_collision_free(self, t, *a, **kw):
            return self.move_tcp_6dof(t, *a, **kw)

    p = _NavPort()
    rt = GraspNetRuntime(p, None, None, embodiment=emb, sim_spec=sim, enable_dual_view=False)
    rt.T_base_cam_cv = np.eye(4)
    rt.objects[5] = _make_obj(5, "coffee mug", [1.5, 0.0, 0.75])
    rt.scene_pts_base = rt.objects[5].pts_base.copy()
    rt._room_memory.update(rt.objects.values(), p.odometry(), step=1)

    # look_around executes 4x90deg rotation scan.
    r_la = rt.look_around()
    assert r_la["ok"] is True and r_la["headings_scanned"] == 4 and p.rot_calls == 4
    assert r_la["room_memory"] and r_la["room_memory"][0]["label"] == "coffee mug"

    # navigate_to_viewpoint resolves remembered landmark via A* and docks facing it.
    r_nv = rt.navigate_to_viewpoint(landmark="coffee mug")
    assert r_nv["ok"] is True and math.hypot(1.5 - p.odom[0], 0.0 - p.odom[1]) == pytest.approx(0.58, abs=0.12)

    # open_articulated handles holdingHandle=True after micro-probe.
    rt.objects[7] = _make_obj(7, "drawer handle", [0.55, 0.0, 0.75])
    r_op = rt.open_articulated(7)
    assert r_op["ok"] is True and p.close_n >= 2

    # RoomMemory3D round-trip merge check.
    mem = RoomMemory3D(merge_radius_m=0.35)
    mem.update([_make_obj(1, "Blue Bowl", [1.0, 0.0, 0.8])], (0.0, 0.0, 0.0), step=1)
    mem.update([_make_obj(2, "blue bowl", [1.1, 0.0, 0.8])], (0.0, 0.0, 0.0), step=2)
    assert len(mem.entries) == 1 and mem.entries[0]["seen_count"] == 2
    assert mem.lookup("bowl") is not None


def test_m3_m4_steward_native_port_solve_body_rgbd_header_and_wrist(tmp_path):
    solve_body_calls = []

    class _FakeCobotSim:
        def __init__(self):
            self.time = 0.0
            self.cmds = []

        def _entity_pose(self, rid):
            return {"p": [0.2, 0.1, 0.0], "q": [1.0, 0.0, 0.0, 0.0]}

        def grasp_point(self, rid, link=None):
            return {"p": [0.6, 0.25 if link == "L_link6" else -0.25, 0.9], "q": [1.0, 0.0, 0.0, 0.0]}

        def proprioception(self, rid):
            return {
                "stamp": self.time,
                "joints": {"lift": 0.25, **{f"L_j{i}": 0.1 * i for i in range(6)}},
                "grippers": {
                    "L_link6": {"state": "closed", "holding": True, "holdingHandle": False, "openingM": 0.0},
                    "R_link6": {"state": "open", "holding": False, "holdingHandle": False, "openingM": 0.0},
                },
            }

        def rgbd(self, rid, cam=None):
            buf = io.BytesIO()
            np.savez(
                buf,
                rgb=np.zeros((8, 8, 3), dtype=np.uint8),
                depth=np.full((8, 8), 800, dtype=np.uint16),
                fovy=np.float32(60.0),
                header=np.array(json.dumps({"stamp": self.time})),
            )
            return buf.getvalue()

        def command(self, rid, cmd):
            self.cmds.append(cmd)
            return {"ok": True, "t": self.time}

        def goal_progress(self):
            return {"complete": False, "failed": False}

    fake_ik = SimpleNamespace(
        joint_names=lambda arm: [f"{arm}_j{i}" for i in range(6)],
        set_base=lambda *a, **kw: None,
        solve_body=lambda arm, pos, quat, **kw: (solve_body_calls.append((arm, kw["lift_init"])), (0.42, [0.2] * 6))[1],
        solve=lambda *a, **kw: [0.0] * 6,
        reachable=lambda *a, **kw: True,
    )
    sim = _FakeCobotSim()
    port = snp.StewardNativePort(
        scenario_name="cobot-table",
        seed=0,
        max_steps=50,
        renderer="t4",
        out_dir=tmp_path / "cm",
        sim=sim,
        scenario_dict={"robots": ["w:robot-1"], "embodiment": "cobot-magic", "task": "dual demo"},
        piper_ik=fake_ik,
    )
    # M3: cobot-magic command uses solve_body (torso lift + 6 Piper joints).
    T = np.eye(4); T[:3, 3] = [0.55, 0.25, 0.95]
    port.command({"tcp": T.tolist(), "arm": "left"})
    assert solve_body_calls == [("L", 0.25)]
    assert sim.cmds[-1]["joints"]["lift"] == pytest.approx(0.42)
    assert sim.cmds[-1]["joints"]["L_j0"] == pytest.approx(0.2)

    # M3: rgbd() injects synchronized odometry/tcp/arms into header JSON.
    blob = port.rgbd("wide_camera")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        hdr = json.loads(str(z["header"]))
    assert "odometry" in hdr and "tcp" in hdr and "arms" in hdr
    assert hdr["odometry"]["x"] == pytest.approx(0.2)

    # Oversized camera frames (e.g. 2560x1920 head_camera) are proportionally downsampled
    # using BILINEAR for RGB and NEAREST for uint16 metric depth.
    assert snp.StewardNativePort._effective_cam_hw(2560, 1920, 480) == (480, 360)
    big_buf = io.BytesIO()
    big_dep = np.full((1920, 2560), 1234, dtype=np.uint16)
    np.savez(big_buf, rgb=np.full((1920, 2560, 3), 100, dtype=np.uint8), depth=big_dep, fovy=np.float32(60.0), header=np.array("{}"))
    sim.rgbd = lambda rid, cam=None: big_buf.getvalue()
    port.img_size = 480
    with np.load(io.BytesIO(port.rgbd("head_camera")), allow_pickle=False) as z:
        assert z["rgb"].shape == (360, 480, 3)
        assert z["depth"].shape == (360, 480) and z["depth"].dtype == np.uint16
        assert int(z["depth"][0, 0]) == 1234

    # M4: steward-bot extracts wrist_yaw & wrist_roll from non-identity TCP orientation.
    sb_sim = _FakeCobotSim()
    sb_port = snp.StewardNativePort(
        scenario_name="test-handle-heading",
        seed=0,
        max_steps=50,
        renderer="t4",
        out_dir=tmp_path / "sb",
        sim=sb_sim,
        scenario_dict={"robots": ["w:robot-1"], "embodiment": "steward-bot", "task": "turn mug"},
    )
    c, s = math.cos(0.5), math.sin(0.5)
    T_yaw = np.eye(4)
    T_yaw[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T_yaw[:3, 3] = [0.56, 0.0, 0.72]
    sb_port.command({"tcp": T_yaw.tolist()})
    assert sb_sim.cmds[-1]["wrist_yaw"] == pytest.approx(0.5, abs=1e-4)
    assert sb_sim.cmds[-1]["reach"] == pytest.approx(0.30, abs=1e-4)


def test_http_409_not_misclassified_as_port_connection_error(tmp_path):
    """HTTPError(409) subclasses OSError; must finalize as completed env_terminated, not infra_error."""
    import contextlib
    import io
    import urllib.error
    from unittest.mock import MagicMock, patch
    import steward.ego.graspnet_runtime as gr

    ep_dir = tmp_path / "task_v0"
    ep_dir.mkdir(parents=True, exist_ok=True)
    ev_p = ep_dir / "eval.json"
    ev_p.write_text(json.dumps({"lang": "t", "success": False, "steps": 0, "horizon_steps": 200}), encoding="utf-8")

    agent = MagicMock()
    agent.capture_raw.return_value = {"rgb": None}
    agent.last_som_rgb = agent.last_rgb = agent.last_observe_diag = None
    agent.last_extra_som_rgbs = {}
    agent.observe.return_value = {"objects": [], "som_rgb": np.zeros((8, 8, 3), dtype=np.uint8)}
    agent.state_summary.return_value = {}
    agent.progress_tracker.metrics.return_value = {}
    agent.physical_obs_snapshot.return_value = {}

    def _hit_409(*a, **kw):
        ev_p.write_text(json.dumps({"lang": "t", "success": False, "steps": 200, "horizon_steps": 200}), encoding="utf-8")
        raise urllib.error.HTTPError("http://127.0.0.1:0/clock/wait", 409, "Conflict", {}, io.BytesIO(b""))

    agent.look_around.side_effect = _hit_409
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(era, "_free_port", return_value=1234))
        stack.enter_context(patch.object(era, "_make_sam_client", return_value=None))
        stack.enter_context(patch.object(era.subprocess, "Popen", return_value=MagicMock(poll=lambda: None)))
        stack.enter_context(patch.object(era, "_propose_prompts_generic", return_value=[]))
        stack.enter_context(patch.object(era, "_choose_skill_generic", return_value={"skill": "look_around", "params": {}}))
        stack.enter_context(patch.object(era, "_check_http_ready", return_value=True))
        stack.enter_context(patch.object(era, "_build_spatial_frame_note", return_value=""))
        stack.enter_context(patch.object(gr.GraspNetRuntime, "from_port_identity", return_value=agent))
        with contextlib.redirect_stdout(io.StringIO()):
            rec = era.run_one_episode(
                sim_spec=get_simulator("steward"), task="task", variant=0, suite=None,
                renderer="t4", save_video=False, frame_dt=0.1, video_fps=10,
                task_texts={}, blind_eval=True, npu_card=0, graspnet_url="http://localhost",
                sam3_url="", img_size=480, max_steps=200, max_calls=3, out_root=tmp_path,
                side_ld="", enable_dual_view=False,
            )
    assert rec["completed"] is True and rec["infra_error"] is False and rec["interrupted"] is False
    assert rec["steps"] == 200 and ("horizon_reached" in rec["failure_reason"] or "env_terminated" in rec["failure_reason"])

