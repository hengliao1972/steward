"""M0 unit tests for Steward native simulation Route-A support (specs, port_boolean hold machine, port HTTP contract)."""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_STEWARD_DIR = Path(__file__).resolve().parents[1]
_PORTS_DIR = str(_STEWARD_DIR / "benchmarks" / "robot_ports")
if _PORTS_DIR not in sys.path:
    sys.path.insert(0, _PORTS_DIR)

import eval_libero_route_a as lb  # noqa: E402
import eval_route_a as era  # noqa: E402
import steward_native_port as snp  # noqa: E402
from steward.ego.graspnet_planner import GraspPlan  # noqa: E402
from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, TrackedObj  # noqa: E402
from steward.ego.specs import (  # noqa: E402
    GripperGeometrySpec,
    get_embodiment,
    get_simulator,
    resolve_from_identity,
)


def _make_obj(oid: int, label: str, xyz: list[float]) -> TrackedObj:
    c = np.asarray(xyz, dtype=np.float64)
    pts = c + np.array(
        [[x, y, z] for x in np.linspace(-0.02, 0.02, 4) for y in np.linspace(-0.02, 0.02, 4) for z in (-0.015, 0.015)]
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


def test_steward_specs_routing_and_v21_splits():
    sim = get_simulator("steward")
    assert sim.id == "steward"
    assert sim.launch["default_renderer"] == "t4"
    assert sim.launch["default_renderer"] != "npu_dynamic"
    assert "npu_dynamic" not in snp.VALID_RENDERERS
    with pytest.raises(ValueError, match="Unsupported Steward native renderer"):
        snp.validate_renderer("npu_dynamic")
    with pytest.raises(ValueError, match="hold_feedback_mode"):
        GripperGeometrySpec.from_dict({"hold_feedback_mode": "invalid_mode"})

    sb = get_embodiment("steward-bot")
    cm = get_embodiment("cobot-magic")
    assert sb.id == "steward_bot" and sb.use_cgn is False and sb.gripper.hold_feedback_mode == "port_boolean"
    assert sb.wrist_camera is None and sb.primary_camera == "wide_camera"
    assert cm.id == "cobot_magic" and cm.bimanual is True and cm.use_cgn is True
    assert cm.gripper.hold_feedback_mode == "port_boolean"
    assert cm.wrist_camera == "L_wrist_camera" and cm.gripper.flange_to_pinch_m == pytest.approx(0.13503)

    b_sb = resolve_from_identity({"embodiment": "steward-bot", "episode": "steward-phase0-kitchen-s0"})
    b_cm = resolve_from_identity({"embodiment": "cobot-magic", "episode": "steward-cobot-table-s0"})
    assert b_sb.simulator.id == "steward" and b_sb.embodiment.id == "steward_bot"
    assert b_cm.simulator.id == "steward" and b_cm.embodiment.id == "cobot_magic"

    # Dynamic camera routing via from_port_identity.
    class _IdentPort:
        def __init__(self, emb_id):
            self._emb_id = emb_id
            self._trajectory_mode = False
            self.hold_feedback_mode = "finger_gap"
            self.min_hold_gap_m = 0.0
            self.max_width_m = 0.09
            self.finger_qpos_mode = "opening_sum"
            self.orientation_controllable = True
            self.step_dt_s = 0.05

        def identity(self):
            return {"embodiment": self._emb_id, "episode": "steward-demo-s0"}

    rt_sb = GraspNetRuntime.from_port_identity(_IdentPort("steward-bot"), None, None, enable_dual_view=False)
    rt_cm = GraspNetRuntime.from_port_identity(_IdentPort("cobot-magic"), None, None, enable_dual_view=True)
    assert rt_sb.primary_camera == "wide_camera" and rt_sb.wrist_camera is None
    assert rt_cm.primary_camera == "wide_camera" and rt_cm.wrist_camera == "L_wrist_camera"

    # v2.1 splits must resolve exact 22 / 6 / 6 disjoint scenarios.
    tr = set(era._load_split_tasks(sim, "train"))
    va = set(era._load_split_tasks(sim, "validation"))
    te = set(era._load_split_tasks(sim, "test"))
    assert (len(tr), len(va), len(te)) == (22, 6, 6)
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)


def test_port_boolean_steward_bot_cycle_and_negative_controls():
    sim = get_simulator("steward")
    emb = get_embodiment("steward-bot").to_planner_spec()
    cgn_calls = []

    class _SBPort(Direct6DoFPort):
        def __init__(self):
            super().__init__("http://127.0.0.1:0")
            self.T = np.eye(4, dtype=np.float64)
            self.T[:3, 3] = [0.55, 0.0, 0.72]
            self.closed = False
            self.holding_val: bool | None = False
            self.jam_on_open = False

        def odometry(self):
            return (0.0, 0.0, 0.0)

        def tcp_pose(self, *a):
            return self.T.copy()

        def proprioception(self):
            return {
                "gripper": {
                    "state": "closed" if self.closed else "open",
                    "holding": self.holding_val,
                    "holdingHandle": False,
                    "fingerQpos": [],
                }
            }

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def command(self, cmd):
            if "gripper" in cmd:
                if cmd["gripper"] == "close":
                    self.closed = True
                    if self.holding_val is not None:
                        self.holding_val = True
                elif cmd["gripper"] == "open":
                    if self.jam_on_open:
                        self.closed = True
                        self.holding_val = True
                    else:
                        self.closed = False
                        if self.holding_val is not None:
                            self.holding_val = False

        def step(self, *a, **kw):
            return 0.05

        def move_tcp_6dof(self, t, *a, **kw):
            self.T = np.asarray(t, dtype=np.float64).copy()
            return True, {}

        def move_tcp_collision_free(self, t, *a, **kw):
            return self.move_tcp_6dof(t, *a, **kw)

    p = _SBPort()
    fake_cgn = SimpleNamespace(propose=lambda *a, **kw: (cgn_calls.append(1), [])[1])
    rt = GraspNetRuntime(p, None, fake_cgn, embodiment=emb, sim_spec=sim, enable_dual_view=False)
    rt.T_base_cam_cv = np.eye(4, dtype=np.float64)
    rt.T_base_cam_cv[:3, 3] = [0.0, 0.0, 1.5]
    rt.objects[1] = _make_obj(1, "cup", [0.55, 0.0, 0.70])
    rt.objects[2] = _make_obj(2, "table", [0.60, 0.0, 0.70])
    rt.scene_pts_base = np.vstack([rt.objects[1].pts_base, rt.objects[2].pts_base])
    T_pre = np.eye(4, dtype=np.float64); T_pre[:3, 3] = [0.55, 0.0, 0.85]
    T_g = np.eye(4, dtype=np.float64); T_g[:3, 3] = [0.55, 0.0, 0.72]
    rt._plan_with_relax = lambda *a, **kw: (
        [GraspPlan(T_pre=T_pre, T_grasp=T_g, T_lift=T_pre, width_m=0.05, score=0.9, clearance_m=0.05, ik_ok=True)],
        {},
    )

    # 1. Pick succeeds with fingerless gripper & skips CGN (use_cgn=False).
    r_pk1 = rt.pick(1)
    assert r_pk1["ok"] is True and rt.held_id == 1 and rt.held_status == "holding"
    assert cgn_calls == []
    assert rt.verify_holding() == (True, "port_holding")

    # 2. move_held succeeds without gap.
    r_mv = rt.move_held(dz_m=0.05)
    assert r_mv["ok"] is True and rt.held_id == 1

    # 3. Jammed place (holding=True) -> not_released, blocks duplicate pick.
    p.jam_on_open = True
    r_jam = rt.place(2)
    assert (not r_jam["ok"]) and r_jam["release_status"] == "not_released" and rt.held_id == 1
    r_occ = rt.pick(1)
    assert (not r_occ["ok"]) and r_occ["failed_stage"] == "occupied"

    # 4. Normal place (open, holding=False) -> confirmed release, second pick succeeds.
    p.jam_on_open = False
    r_pl = rt.place(2)
    assert r_pl["ok"] is True and r_pl["release_status"] == "confirmed"
    assert rt.held_id is None and 2 in rt._placed_spots
    r_pk2 = rt.pick(1)
    assert r_pk2["ok"] is True and rt.held_id == 1

    # 5. Missing holding boolean (None) -> unverified, blocks pick as occupied_unverified.
    p.holding_val = None
    assert rt.verify_holding() == (False, "state_unknown")
    r_mv_u = rt.move_held(dz_m=0.03)
    assert (not r_mv_u["ok"]) and rt.held_status == "unverified" and rt.held_id == 1
    r_occ_u = rt.pick(1)
    assert (not r_occ_u["ok"]) and r_occ_u["failed_stage"] == "occupied_unverified"


def test_port_boolean_cobot_magic_visual_fingers_dual_arm_and_handle():
    sim = get_simulator("steward")
    emb = get_embodiment("cobot-magic").to_planner_spec()

    class _CMPort(Direct6DoFPort):
        def __init__(self):
            super().__init__("http://127.0.0.1:0")
            self.active_arm = "left"
            self.arms = {
                "left": {"tcp_root": np.eye(4), "gripper_closed_cmd": True, "holding": True, "holdingHandle": False, "gripper_width_m": 0.0},
                "right": {"tcp_root": np.eye(4), "gripper_closed_cmd": True, "holding": True, "holdingHandle": False, "gripper_width_m": 0.0},
            }
            self.arms["left"]["tcp_root"][:3, 3] = [0.50, 0.20, 0.90]
            self.arms["right"]["tcp_root"][:3, 3] = [0.50, -0.20, 0.90]
            self.drop_right = False

        def odometry(self):
            return (0.0, 0.0, 0.0)

        def tcp_pose(self, *a):
            return self.arms[self.active_arm]["tcp_root"].copy()

        def proprioception(self):
            return {
                "arms": {k: dict(v) for k, v in self.arms.items()},
                "grippers": {
                    "L_link6": {"state": "closed" if self.arms["left"]["gripper_closed_cmd"] else "open", "holding": self.arms["left"]["holding"], "holdingHandle": self.arms["left"]["holdingHandle"]},
                    "R_link6": {"state": "closed" if self.arms["right"]["gripper_closed_cmd"] else "open", "holding": self.arms["right"]["holding"], "holdingHandle": self.arms["right"]["holdingHandle"]},
                },
            }

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def step(self, *a, **kw):
            return 0.05

        def command(self, cmd):
            for s in ("left", "right"):
                if s in (cmd.get("arms") or {}):
                    self.arms[s]["tcp_root"] = np.asarray(cmd["arms"][s]["tcp"], dtype=np.float64)
            if self.drop_right:
                self.arms["right"]["holding"] = False

    p = _CMPort()
    rt = GraspNetRuntime(p, None, None, embodiment=emb, sim_spec=sim, enable_dual_view=False)
    for i, s in enumerate(("left", "right")):
        rt.use_arm(s)
        rt.held_id, rt.held_label, rt.held_status = i + 1, "box", "holding"
        rt._save_arm_held()

    # Closed visual fingers have gap == 0.0 but holding=True -> dual_arm_move succeeds.
    r_ok = rt.dual_arm_move(dz_m=0.10)
    assert r_ok["ok"] is True
    assert rt._arm_held["left"]["held_id"] == 1 and rt._arm_held["right"]["held_id"] == 2

    # When right arm holding flips False, dual_arm_move halts & clears only right arm.
    p.drop_right = True
    r_drop = rt.dual_arm_move(dz_m=0.12)
    assert (not r_drop["ok"]) and r_drop["hold_lost_arms"] == ["right"]
    assert rt._arm_held["left"]["held_id"] == 1 and rt._arm_held["right"]["held_id"] is None

    # holdingHandle=True is reported distinctly by verify_holding.
    rt.use_arm("left")
    p.arms["left"]["holdingHandle"] = True
    assert rt.verify_holding() == (True, "port_holding_handle")


def test_steward_native_port_http_contract_and_strict_eval_json(tmp_path):
    class _FakeSim:
        def __init__(self, cobot: bool):
            self.cobot = cobot
            self.time = 0.0
            self.steps = 0
            self.commands = []
            self.closed = False
            self.holding = False

        def _entity_pose(self, rid):
            return {"p": [0.0, 0.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0]}

        def grasp_point(self, rid, link=None):
            y = 0.25 if link == "L_link6" else (-0.25 if link == "R_link6" else 0.0)
            return {"p": [0.50, y, 0.80], "q": [1.0, 0.0, 0.0, 0.0]}

        def robot_cameras(self, rid):
            return [
                {"id": "wide_camera", "intrinsics": {"width": 480, "height": 360, "fovy": 100.0}},
                {"id": "head_camera", "intrinsics": {"width": 320, "height": 240, "fovy": 60.0}},
            ]

        def camera_pose(self, rid, cid):
            return ({"p": [0.2, 0.0, 1.5], "q": [1.0, 0.0, 0.0, 0.0]}, {})

        def proprioception(self, rid):
            if self.cobot:
                g = {
                    "L_link6": {"state": "closed" if self.closed else "open", "holding": self.holding, "holdingHandle": False, "openingM": 0.0},
                    "R_link6": {"state": "open", "holding": False, "holdingHandle": False, "openingM": 0.0},
                }
            else:
                g = {"gripper": {"state": "closed" if self.closed else "open", "holding": self.holding, "holdingHandle": False}}
            return {"stamp": self.time, "joints": {}, "grippers": g, "gripper": next(iter(g.values()))}

        def command(self, rid, cmd):
            self.commands.append(cmd)
            if "gripper" in cmd:
                g = cmd["gripper"]
                val = next(iter(g.values())) if isinstance(g, dict) else g
                self.closed = (val == "close")
                self.holding = self.closed
            return {"ok": True, "t": self.time}

        def step_seconds(self, dt):
            self.steps += 1
            self.time += float(dt)

        def goal_progress(self):
            return {"complete": self.steps >= 2, "failed": False}

    for emb_id, is_bi in (("steward-bot", False), ("cobot-magic", True)):
        ep_dir = tmp_path / f"ep_{emb_id}"
        fake_sim = _FakeSim(cobot=is_bi)
        fake_ik = SimpleNamespace(
            solve=lambda arm, pos, quat: [0.1] * 6,
            joint_names=lambda arm: [f"{arm}_j{i}" for i in range(6)],
            reachable=lambda arm, pos, quat: True,
        )
        port_obj = snp.StewardNativePort(
            scenario_name="phase0-kitchen" if not is_bi else "cobot-table",
            seed=0,
            max_steps=5,
            renderer="t4",
            out_dir=ep_dir,
            sim=fake_sim,
            scenario_dict={"robots": ["w:robot-1"], "embodiment": emb_id, "task": "move cup"},
            piper_ik=fake_ik if is_bi else None,
        )
        srv = snp.make_http_server(port_obj, port=0)
        port_num = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port_num}"
            ident = json.loads(urllib.request.urlopen(f"{base}/identity").read())
            assert ident["embodiment"] == emb_id and ident["benchmark"] == "steward"

            prop = json.loads(urllib.request.urlopen(f"{base}/sensors/proprioception").read())
            assert "odometry" in prop and "tcp" in prop
            if is_bi:
                assert "left" in prop["arms"] and "right" in prop["arms"]

            kin = json.loads(urllib.request.urlopen(f"{base}/sensors/kinematics").read())
            assert kin["reference_camera"] == "wide_camera" and "wide_camera" in kin["views"]

            # Command TCP + gripper.
            T_cmd = np.eye(4); T_cmd[:3, 3] = [0.55, 0.0, 0.70]
            req = urllib.request.Request(
                f"{base}/command",
                data=json.dumps({"tcp": T_cmd.tolist(), "gripper": "close"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert json.loads(urllib.request.urlopen(req).read())["ok"] is True
            assert fake_sim.commands

            # /clock/wait reaches success at step 2, then returns HTTP 409.
            for _ in range(2):
                req_w = urllib.request.Request(
                    f"{base}/clock/wait",
                    data=json.dumps({"seconds": 0.05}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                json.loads(urllib.request.urlopen(req_w).read())
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                req_w3 = urllib.request.Request(
                    f"{base}/clock/wait",
                    data=json.dumps({"seconds": 0.05}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req_w3)
            assert exc_info.value.code == 409

            # Written eval.json must satisfy strict reader & resume validator.
            ev, ev_err = lb._read_eval_json_strict(ep_dir / "eval.json")
            assert ev_err is None and ev["success"] is True and ev["success_step"] == 2 and ev["steps"] == 2
            res_p = ep_dir / "result.json"
            proto = {
                "benchmark": "steward",
                "suite": None,
                "task": ev["task"],
                "variant": 0,
                "blind_eval": True,
                "img_size": 480,
                "renderer": "t4",
                "dual_view": True,
                "requested_max_steps": 5,
                "effective_max_steps": 5,
                "requested_max_calls": 10,
                "effective_max_calls": 10,
            }
            res_p.write_text(
                json.dumps({**proto, "success": True, "steps": 2, "success_step": 2, "skill_trace": [], "completed": True, "interrupted": False, "infra_error": False}),
                encoding="utf-8",
            )
            assert lb._validate_resume_record(res_p, proto, id_key="task", require_effective_budget=True)["steps"] == 2
        finally:
            srv.shutdown()
            srv.server_close()
