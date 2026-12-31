"""Unit & integration tests for full Route-A parity in NativeEgoRuntime."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from steward.ego.graspnet_planner import (
    DEFAULT_EMBODIMENT,
    GraspPlan,
    pinch_to_flange_pose,
    unproject_depth_to_clouds,
)
from steward.ego.universal_route_a_bridge import (
    HoldStateTracker,
    UniversalLinkAs6DoFPort,
    UniversalRouteABridge,
)
from steward.ego.universal_runtime import NativeEgoRuntime
from steward.ego.vlm_fusion import (
    VlmFusionClient,
    draw_coord_grid_1000,
    needs_tier2_grounding,
    render_grasp_candidates_vis,
    vlm_ground_missing_objects,
    vlm_select_grasp_pose,
    vlm_verify_holding,
    vlm_verify_pour,
)
from steward.ego.vlm_grounder import VlmConfig
from steward.math3d import quat_from_matrix


class _MockVlmServer:
    """Minimal OpenAI-compatible /chat/completions mock returning scripted JSON."""

    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.requests: list[dict] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.requests.append(body)
                if parent.responses:
                    reply_obj = parent.responses.pop(0)
                else:
                    reply_obj = {}
                resp = {
                    "choices": [
                        {"message": {"content": json.dumps(reply_obj)}}
                    ]
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_port
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _make_dummy_rgb(h: int = 120, w: int = 160) -> np.ndarray:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = 90
    arr[..., 1] = 120
    arr[..., 2] = 150
    return arr


def _make_grasp_plan(pos, score: float, src: str = "cgn") -> GraspPlan:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    T_pre = T.copy()
    T_pre[2, 3] += 0.08
    T_lift = T.copy()
    T_lift[2, 3] += 0.12
    return GraspPlan(
        T_pre=T_pre,
        T_grasp=T,
        T_lift=T_lift,
        width_m=0.05,
        score=score,
        clearance_m=0.03,
        ik_ok=True,
        meta={"source": src},
    )


def test_vlm_fusion_disabled_when_unset(monkeypatch):
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)
    client = VlmFusionClient()
    assert not client.enabled
    rgb = _make_dummy_rgb()
    assert vlm_ground_missing_objects(client, "mango", rgb) == []
    assert vlm_select_grasp_pose(client, rgb, "pick mango", "mango", "left", 3) is None
    assert vlm_verify_holding(client, rgb, rgb, "cube") is None
    assert vlm_verify_pour(client, rgb, rgb, rgb, rgb) is None


def test_vlm_fusion_end_to_end_mock():
    srv = _MockVlmServer([
        {"objects": [{"label": "mango", "box_1000": [100, 200, 300, 400], "point_1000": [200, 300]}]},
        {"choice": 2, "reason": "cleaner handle grasp"},
        {"holding": True, "reason": "pinched between pads"},
        {"status": "poured", "reason": "source emptied"},
    ])
    try:
        cfg = VlmConfig(base_url=srv.url, api_key="test", model="mock-vlm", timeout_s=5.0)
        client = VlmFusionClient(cfg)
        rgb = _make_dummy_rgb()
        grid = draw_coord_grid_1000(rgb, [{"id": "e:1", "label": "table", "box_1000": [0, 600, 1000, 1000]}])
        assert grid.shape[0] >= 384 and grid.shape[1] >= 384

        items = vlm_ground_missing_objects(client, "pick mango and put on cutting board", rgb)
        assert len(items) == 1
        assert items[0]["label"] == "mango"
        assert items[0]["box_1000"] == [100.0, 200.0, 300.0, 400.0]

        T_bc = np.eye(4, dtype=np.float64)
        T_bc[:3, 3] = [0.0, 0.0, 0.0]
        plans = [
            _make_grasp_plan([0.0, 0.0, 0.50], 0.8),
            _make_grasp_plan([0.05, 0.0, 0.52], 0.7),
        ]
        vis = render_grasp_candidates_vis(rgb, T_bc, 45.0, plans, DEFAULT_EMBODIMENT, None, "mug")
        assert vis is not None and vis.ndim == 3
        assert vlm_select_grasp_pose(client, vis, "hang mug", "mug", "left", 2) == 2

        assert vlm_verify_holding(client, rgb, rgb, "red cube") is True
        pour = vlm_verify_pour(client, rgb, rgb, rgb, rgb, "cup", "bowl")
        assert pour == {"status": "poured", "reason": "source emptied"}
        assert len(srv.requests) == 4
    finally:
        srv.close()


def test_needs_tier2_grounding():
    objs = [
        SimpleNamespace(category="cabinet", prompts=("cabinet",)),
        SimpleNamespace(category="counter", prompts=("kitchen counter",)),
        SimpleNamespace(category="tray", prompts=("tray",)),
        SimpleNamespace(category="handle", prompts=("handle",)),
    ]
    assert needs_tier2_grounding(["mango", "cutting board"], objs, 256)
    assert not needs_tier2_grounding(["cabinet", "counter"], objs, 256)
    assert needs_tier2_grounding([], objs, 256, task_text="put the mango on the board")


def test_hold_state_tracker_3state():
    tracker = HoldStateTracker()

    # 1. port_boolean mode
    pb_emb = SimpleNamespace(hold_feedback_mode="port_boolean", max_width_m=0.08, finger_qpos_mode="opening_sum", width_grasp_check_reliable=True, min_hold_gap_m=0.004)
    assert tracker.verify(None, {"state": "closed", "holding": True}, pb_emb) == (True, "holding", "port_holding")
    assert tracker.verify(None, {"state": "closed", "holding": None}, pb_emb) == (False, "unverified", "state_unknown")
    assert tracker.verify(None, {"state": "open", "holding": True}, pb_emb) == (False, "unverified", "release_unverified")
    assert tracker.verify(None, {"state": "open", "holding": False}, pb_emb, after_open=True) == (False, "released", "open")

    # 2. finger_gap + slip collapse
    fg_emb = SimpleNamespace(hold_feedback_mode="finger_gap", max_width_m=0.08, finger_qpos_mode="opening_sum", width_grasp_check_reliable=True, min_hold_gap_m=0.004, hold_wide_gap_m=0.012, hold_flush_gap_m=0.0025)
    assert tracker.verify("left", {"state": "closed", "fingerQpos": [0.02, -0.02]}, fg_emb) == (True, "holding", "gap_wide")
    assert tracker.verify("left", {"state": "closed", "fingerQpos": [0.0005, -0.0005]}, fg_emb, close_gap_m=0.03) == (False, "released", "slip_collapsed")

    # 3. unreliable width (Sawyer) + EIH VLM
    mw_emb = SimpleNamespace(hold_feedback_mode="finger_gap", max_width_m=0.072, finger_qpos_mode="closing_sum", width_grasp_check_reliable=False, min_hold_gap_m=0.006)
    srv = _MockVlmServer([{"holding": True, "reason": "cube held"}])
    try:
        client = VlmFusionClient(VlmConfig(base_url=srv.url, model="mock"))
        res = tracker.verify(None, {"state": "closed", "fingerQpos": [0.035, -0.03]}, mw_emb, vlm_client=client, wrist_rgb=_make_dummy_rgb())
        assert res == (True, "holding", "eih_vlm")
    finally:
        srv.close()


def test_robotwin_identity_has_valid_footprint():
    import ast, pathlib
    from steward.ego.universal_runtime import declared_base

    src = pathlib.Path("/mnt/sfs_turbo/guzhai/code/steward/steward/benchmarks/robot_ports/robotwin_ee_port.py").read_text()
    tree = ast.parse(src)
    base_dict = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "identity":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict):
                    for k, v in zip(sub.keys, sub.values):
                        if isinstance(k, ast.Constant) and k.value == "base":
                            base_dict = ast.literal_eval(v)
    assert base_dict is not None
    assert base_dict.get("fixedRoot") is True and base_dict.get("fixedHeading") is True
    norm = declared_base({"base": base_dict})
    assert norm is not None and norm["footprint"][0] > 0 and norm["footprint"][1] > 0


def test_camera_to_base_matches_unproject_depth_convention():
    """OpenCV camera_to_base -> Steward cam_pose conversion must yield identical 3D points."""
    # Construct a camera looking down-forward in OpenCV frame
    R_cv = np.array([
        [0.0, 0.70710678, -0.70710678],
        [-1.0, 0.0, 0.0],
        [0.0, 0.70710678, 0.70710678],
    ], dtype=np.float64)
    p_cv = np.array([0.8, 0.0, 0.6], dtype=np.float64)
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = R_cv
    T_bc[:3, 3] = p_cv

    # Convert to Steward pose (+X fwd, +Y left, +Z up)
    R_st = np.column_stack([R_cv[:, 2], -R_cv[:, 0], -R_cv[:, 1]])
    assert np.isclose(np.linalg.det(R_st), 1.0, atol=1e-6)
    cam_pose = {"p": p_cv.tolist(), "q": list(quat_from_matrix(R_st))}

    h, w, fovy = 64, 64, 45.0
    depth = np.full((h, w), 0.75, dtype=np.float64)
    _, pts_base, T_bc_out = unproject_depth_to_clouds(depth, fovy, cam_pose, stride=8)
    assert np.allclose(T_bc_out, T_bc, atol=1e-6)

    # Manual OpenCV unprojection check for pixel (u=24, v=16)
    f = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    z = 0.75
    p_local_cv = np.array([(24 - cx) * z / f, (16 - cy) * z / f, z])
    p_manual_base = R_cv @ p_local_cv + p_cv

    # Steward _backproject_mask formula
    p_local_st = np.array([z, -(24 - cx) * z / f, -(16 - cy) * z / f])
    p_st_base = R_st @ p_local_st + p_cv
    assert np.allclose(p_st_base, p_manual_base, atol=1e-6)
    assert pts_base.shape[0] > 0


def test_universal_runtime_route_a_helpers_and_nav_path(tmp_path, monkeypatch):
    monkeypatch.setenv("STEWARD_GRASPNET_MODE", "geometric")
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)

    class _FakeLink:
        def identity(self):
            return {"robotId": "r1", "embodiment": "metaworld-sawyer", "lang": "pick the red cube"}

        def proprioception(self):
            return {
                "stamp": 0.0,
                "joints": {},
                "gripper": {"state": "open", "holding": None, "fingerQpos": [0.0, 0.0]},
                "tcp": np.eye(4).tolist(),
                "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            }

        def sensors(self):
            return {"cameras": [], "joints": {}, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}}

        def ik_check(self, chains, **kwargs):
            # Capture received flange pose
            self.last_chains = chains
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

    link = _FakeLink()
    rt = NativeEgoRuntime(link, body="metaworld-sawyer", out_dir=tmp_path)
    assert rt._task_instruction == "pick the red cube"
    assert rt._supports_planar_fallback() is False

    # Verify pinch_to_flange_pose wrapper transforms orientation for Sawyer
    spec = rt._resolve_graspnet_embodiment()
    assert spec.R_hand_to_tool is not None
    ik_fn = rt._make_graspnet_ik_check_fn(spec)
    T_tool = np.eye(4, dtype=np.float64)
    T_tool[2, 3] = 0.25
    resp = ik_fn([[T_tool.tolist()]])
    assert resp["results"][0][0]["reachable"] is True
    expected = pinch_to_flange_pose(T_tool, spec)
    assert np.allclose(np.asarray(link.last_chains[0][0]), expected, atol=1e-5)

    # Verify off mode disables GraspNet
    rt._graspnet_mode = "off"
    assert rt._graspnet_enabled() is False

    # Verify mobile nav_2d A* path integration
    rt_mob = NativeEgoRuntime(
        SimpleNamespace(
            identity=lambda: {"robotId": "m1", "embodiment": "steward-bot"},
            proprioception=lambda: {"stamp": 0.0, "joints": {}, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}},
        ),
        body="steward-bot",
        out_dir=tmp_path / "mob",
    )
    bridge = rt_mob._get_route_a_bridge()
    wall = np.column_stack([
        np.full(40, 1.0),
        np.linspace(-0.4, 0.4, 40),
        np.full(40, 0.5),
    ])
    bridge.update_nav_memory(wall, [])
    path = bridge.plan_mobile_nav_path((2.0, 0.0))
    assert path is not None and len(path) >= 2
    assert isinstance(bridge, UniversalRouteABridge)
    port = UniversalLinkAs6DoFPort(rt)
    assert port.identity()["embodiment"] == "metaworld-sawyer"


def test_universal_vlm_grasp_reordering_and_tier2_grounding(tmp_path):
    """Verify VLM U-fork reordering and Tier-2 VLM box -> SAM3 mask refinement."""
    srv = _MockVlmServer([
        {"choice": 2, "reason": "cleaner side grasp"},
        {"objects": [{"label": "mango", "box_1000": [100, 100, 500, 500], "point_1000": [300, 300]}]},
    ])
    try:
        rgb = _make_dummy_rgb(120, 160)
        T_bc = np.eye(4, dtype=np.float64)
        T_bc[:3, 3] = [0.0, 0.0, 0.0]

        class _MockSam:
            def __init__(self):
                self.box_calls = []

            def segment_box(self, png_bytes, box_xyxy, label="target", threshold=0.25):
                self.box_calls.append((box_xyxy, label))
                m = np.zeros((120, 160), dtype=bool)
                m[20:60, 20:80] = True
                return [(0.88, m)]

        sam = _MockSam()
        rt = object.__new__(NativeEgoRuntime)
        rt._lock = threading.RLock()
        rt.objects = {}
        rt._primary_camera = "agentview"
        rt._task_instruction = "pick the mango"
        rt._last_rgbd = {"agentview": {"rgb": rgb, "depth": np.full((120, 160), 0.5), "fovy": 45.0}}
        rt._graspnet_embodiment = DEFAULT_EMBODIMENT
        rt._resolve_graspnet_embodiment = lambda: DEFAULT_EMBODIMENT
        rt._port_camera_to_base_cv = lambda cid: (T_bc, 45.0)
        rt._sam_client = lambda: sam
        rt._kin_views_cache = None

        bridge = UniversalRouteABridge(rt)
        bridge.vlm_client = VlmFusionClient(VlmConfig(base_url=srv.url, model="mock", timeout_s=5.0))

        # 1. VLM grasp reordering
        p1 = _make_grasp_plan([0.0, 0.0, 0.45], 0.90)
        p2 = _make_grasp_plan([0.04, 0.0, 0.48], 0.70)
        reordered, choice = bridge.select_grasp_with_vlm([p1, p2], SimpleNamespace(category="mango"), None, "left", "pick mango")
        assert choice == 2
        assert reordered[0] is p2 and reordered[1] is p1

        # 2. Tier-2 VLM -> SAM3 segment_box refinement
        t2 = bridge.run_tier2_vlm_sam3_grounding({"agentview": (rgb, {}, 45.0)}, ["mango"])
        assert len(t2) == 1
        assert t2[0]["label"] == "mango"
        assert int(np.count_nonzero(t2[0]["mask"])) == 40 * 60
        assert len(sam.box_calls) == 1
        assert sam.box_calls[0][1] == "mango"
    finally:
        srv.close()


def test_universal_extra_skills_predict_and_bridge_dispatch(tmp_path, monkeypatch):
    """Verify push/push_to/shake predict cleanly without altering _DIRECT_SKILLS and bridge delegates."""
    from steward.ego.universal_runtime import _DIRECT_SKILLS, _SkillJob

    monkeypatch.setenv("STEWARD_GRASPNET_MODE", "geometric")
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)

    assert "push" not in _DIRECT_SKILLS and "shake" not in _DIRECT_SKILLS

    link = SimpleNamespace(
        identity=lambda: {"robotId": "r1", "embodiment": "libero-mounted-panda"},
        proprioception=lambda: {
            "stamp": 0.0,
            "joints": {},
            "gripper": {"state": "closed" if rt.held_id else "open", "holding": bool(rt.held_id)},
            "tcp": np.eye(4).tolist(),
            "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        },
    )
    rt = NativeEgoRuntime(link, body="libero-mounted-panda", out_dir=tmp_path)
    rt.objects = {key: SimpleNamespace(category="object") for key in ("e:1", "e:2")}
    for skill, params in (
        ("push", {"target": "e:1", "direction_xy": [1.0, 0.0]}),
        ("push_to", {"target": "e:1", "dest": "e:2"}),
        ("shake", {"axis": "horizontal"}),
    ):
        rt.held_id = "e:1" if skill == "shake" else None
        pred = rt.predict(skill, params)
        assert pred["feasible"] is True, (skill, pred)
        assert pred["plan"]["skill"] == skill
    rt.held_id = None
    for skill, params in (
        ("push", {"target": "e:1", "direction_xy": [0, 0]}),
        ("push", {"target": "e:1", "direction_xy": [1, 0], "distance_m": -1}),
        ("push", {"target": "e:1", "direction_xy": [1, float("nan")]}),
        ("push_to", {"target": "e:1"}),
        ("push_to", {"target": "e:1", "dest": "e:1"}),
        ("push_to", {"target": "e:1", "dest": "e:9"}),
        ("shake", {}),
    ):
        refused = rt.predict(skill, params)
        assert not refused["feasible"] and refused["issues"]
        with pytest.raises(ValueError, match="not feasible"):
            rt._consume_receipt(refused["id"])
    rt.held_id = "e:1"
    for args in ({"axis": "unknown"}, {"cycles": 1.5}, {"cycles": True}, {"amplitude_m": 0.9}):
        assert not rt.predict("shake", args)["feasible"]
    rt.held_id = None

    # Mock GraspNetRuntime inside bridge to verify all 5 non-pick 6-DoF delegations
    bridge = rt._get_route_a_bridge()
    called = []

    class _FakeGnRt:
        objects = {}
        held_id = None
        held_status = "released"
        held_obj_offset_tcp = None
        active_arm = None

        def open_articulated(self, iid, pull_dist_m=None, arm=None):
            called.append(("open", iid, pull_dist_m))
            return {"ok": True, "message": "opened"}

        def toggle_control(self, iid, state="on", arm=None):
            called.append(("toggle", iid, state))
            return {"ok": True, "message": f"toggled {state}"}

        def press(self, iid, direction="auto", arm=None):
            called.append(("press", iid, direction))
            return {"ok": True, "message": "pressed"}

        def pour(self, iid):
            called.append(("pour", iid))
            return {"ok": True, "message": "poured", "vlm_pour": {"status": "poured"}}

        def push_to(self, tid, did):
            called.append(("push_to", tid, did))
            return {"ok": True, "message": "pushed", "pushed_m": 0.188}

        def shake(self, axis="horizontal", amplitude_m=0.08, cycles=2, arm=None):
            called.append(("shake", axis, cycles))
            return {"ok": True, "message": "shook"}

    fake_gn = _FakeGnRt()
    bridge._get_graspnet_rt = lambda: fake_gn
    bridge.sync_objects_to_graspnet_rt = lambda g: setattr(g, "objects", {1: SimpleNamespace(center=np.zeros(3)), 2: SimpleNamespace(center=np.ones(3))})
    bridge.sync_back_from_graspnet_rt = lambda g: None
    bridge._eid_to_int = {"e:1": 1, "e:2": 2}
    bridge._int_to_eid = {1: "e:1", 2: "e:2"}

    job = _SkillJob(id="j1", skill="open", receipt="r1")
    assert bridge.execute_open_close_6dof(job, "open", {"target": "e:1"}) is True
    assert job.state == "succeeded"
    assert bridge.execute_press_toggle_6dof(job, "turn_on", {"target": "e:1"}) is True
    assert bridge.execute_press_toggle_6dof(job, "press", {"target": "e:1"}) is True
    assert bridge.execute_pour_6dof(job, {"on": "e:2"}) is True
    assert bridge.execute_push_6dof(job, {"target": "e:1", "dest": "e:2"}) is True
    assert job.postcondition["skill"] == "push_to"
    assert job.postcondition["tcpTravelM"] == 0.188 and "TCP travel" in job.message
    assert not bridge.execute_shake_6dof(job, pred["plan"])  # no longer held
    rt.held_id = "e:1"
    assert bridge.execute_shake_6dof(job, pred["plan"]) is True
    assert [c[0] for c in called] == ["open", "toggle", "press", "pour", "push_to", "shake"]

    # Off mode cleanly disables graspnet delegation
    rt._graspnet_mode = "off"
    assert rt._graspnet_enabled() is False


def test_contact_skills_use_the_requested_hand_and_recheck_its_load(tmp_path, monkeypatch):
    from steward.ego.universal_runtime import _SkillBudgetExceeded, _SkillJob

    monkeypatch.setenv("STEWARD_GRASPNET_MODE", "geometric")
    link = SimpleNamespace(identity=lambda: {"robotId": "r1", "embodiment": "robotwin-aloha-agilex"})
    rt = NativeEgoRuntime(link, body="robotwin-aloha-agilex", out_dir=tmp_path)
    rt._read_proprio = lambda: {}
    rt._dual_arm_cmd_mode = "tcp"
    rt.active_arm = "left"
    rt.holding_left, rt.holding_right = None, "e:2"
    rt.objects = {key: SimpleNamespace(category="object") for key in ("e:1", "e:2")}
    assert not rt.predict("shake", {"arm": "L"})["feasible"]
    push = {"target": "e:1", "direction_xy": [1, 0]}
    assert not rt.predict("push", dict(push, arm="R"))["feasible"]
    assert rt.predict("push", dict(push, arm="L"))["plan"]["arm"] == "left"
    receipt = rt.predict("shake", {"arm": "R"})
    plan = receipt["plan"]
    assert receipt["feasible"] and plan["arm"] == "right" and plan["target"] == "e:2"

    bridge = rt._get_route_a_bridge()
    bridge._gn_owns_perception = True
    gn = MagicMock(active_arm="left", held_id=None)
    bridge._get_graspnet_rt = lambda: gn
    bridge.sync_back_from_graspnet_rt = lambda _: None
    def switch(arm):
        gn.active_arm = arm
        gn.held_id = bridge._map_id("e:2")
        return {"ok": True}

    gn.use_arm.side_effect = switch
    gn.shake.return_value = {"ok": True}
    job = _SkillJob(id="j1", skill="shake", receipt=receipt["id"])
    assert bridge.execute_shake_6dof(job, plan)
    gn.use_arm.assert_called_once_with("right")
    assert gn.shake.call_args.kwargs["arm"] == "right"
    gn.held_id = bridge._map_id("e:1")
    assert not bridge.execute_shake_6dof(job, plan)
    assert gn.shake.call_count == 1
    gn.held_id = bridge._map_id("e:2")
    gn.shake.side_effect = _SkillBudgetExceeded("timeout")
    with pytest.raises(_SkillBudgetExceeded):
        bridge.execute_shake_6dof(job, plan)


def test_metaworld_place_envelope_guard_and_trajectory_move_ticks(tmp_path, monkeypatch):
    """6-DoF TCP ports bypass the 0.28m planar envelope in predict(place), and trajectory ports run 1 tick/cmd."""
    from steward.ego.universal_runtime import _TrackedObject

    monkeypatch.setenv("STEWARD_GRASPNET_MODE", "geometric")
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)

    link_mw = SimpleNamespace(
        identity=lambda: {"robotId": "r1", "embodiment": "metaworld-sawyer"},
        proprioception=lambda: {
            "stamp": 0.0,
            "joints": {},
            "gripper": {"state": "closed", "holding": True, "fingerQpos": [0.02, -0.02]},
            "tcp": np.eye(4).tolist(),
            "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        },
    )
    rt = NativeEgoRuntime(link_mw, body="metaworld-sawyer", out_dir=tmp_path / "mw")
    rt.held_id = "e:1"
    rt.objects["e:1"] = _TrackedObject(
        id="e:1", category="red_cube", categories={"red_cube": 1.0}, prompts=["red cube"], prompt_scores={"red cube": 1.0},
        center=np.array([0.0, 0.55, 0.05]), size=np.array([0.04, 0.04, 0.04]), yaw=0.0,
        top_z=0.07, bottom_z=0.03, interior_z=None, rim_z=None, color="red",
        affordances=["graspable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
    )
    rt.objects["e:2"] = _TrackedObject(
        id="e:2", category="blue_sphere", categories={"blue_sphere": 1.0}, prompts=["blue sphere"], prompt_scores={"blue sphere": 1.0},
        center=np.array([0.05, 0.85, 0.15]), size=np.array([0.05, 0.05, 0.05]), yaw=0.0,
        top_z=0.175, bottom_z=0.125, interior_z=None, rim_z=None, color="blue",
        affordances=["support-surface"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
    )
    p_on = rt.predict("place", {"on": "e:2"})
    assert p_on["feasible"] is True, p_on

    rt._graspnet_mode = "off"
    p_off = rt.predict("place", {"on": "e:2"})
    assert p_off["feasible"] is False

    # Trajectory-mode port executes 1 waypoint + 1 _step_clock tick without spinning 36 ticks
    T_start = np.eye(4, dtype=np.float64)
    T_goal = np.eye(4, dtype=np.float64)
    T_goal[:3, 3] = [0.30, 0.10, 0.20]
    counts = {"cmd": 0, "tick": 0}
    rt_t = object.__new__(NativeEgoRuntime)
    rt_t.body = "robotwin_aloha_agilex"
    rt_t._graspnet_embodiment = None
    rt_t._identity = {"controller_mode": "trajectory", "arms": ["left", "right"]}
    rt_t.is_dual_arm = True
    rt_t._dual_arm_cmd_mode = "tcp"
    rt_t._current_tcp_pose = lambda hdr=None, arm=None: T_goal.copy() if counts["cmd"] > 0 else T_start.copy()
    rt_t._send_cmd = lambda cmd: counts.__setitem__("cmd", counts["cmd"] + 1)
    rt_t._step_clock = lambda dt: counts.__setitem__("tick", counts["tick"] + 1)
    rt_t._read_proprio = lambda: {}
    ok, cs = rt_t._move_tcp_6dof(T_goal, arm="right")
    assert ok is True and cs is False
    assert counts["cmd"] == 1 and counts["tick"] == 1

    # Dual-arm _current_tcp_pose accepts tcp_root (RoboTwin EE port format)
    T_rt = np.eye(4, dtype=np.float64)
    T_rt[:3, 3] = [0.45, -0.20, 0.80]
    rt_tr_p = object.__new__(NativeEgoRuntime)
    rt_tr_p.is_dual_arm = True
    rt_tr_p._identity = {"arms": ["left", "right"], "controller_mode": "trajectory"}
    assert np.allclose(
        rt_tr_p._current_tcp_pose({"arms": {"right": {"tcp_root": T_rt.tolist()}}}, arm="right"),
        T_rt,
        atol=1e-6,
    )


def test_set_gripper_trajectory_and_finger_gap_settle():
    """Trajectory ports always tick once on close; 6-DoF finger_gap ports settle by gap delta."""
    # 1. Dual-arm trajectory port (holding=False must STILL execute 1 tick!)
    rt_tr = object.__new__(NativeEgoRuntime)
    rt_tr._identity = {"controller_mode": "trajectory", "arms": ["left", "right"]}
    rt_tr.is_dual_arm = True
    rt_tr._dual_grip_mode = "gripper_side_map"
    rt_tr.arm_grippers = {"left": "fl_link6", "right": "fr_link6"}
    rt_tr.gripper_states = {"left": {"state": "open", "holding": False}, "right": {"state": "open", "holding": False}}
    rt_tr._in_planned_dwell = False
    rt_tr._episode_horizon = lambda: 400
    rt_tr._canon_arm = lambda a: a
    tr_events = []
    rt_tr._send_cmd = lambda c: tr_events.append(("cmd", c))
    rt_tr._step_clock = lambda dt: tr_events.append(("tick", dt))
    rt_tr._read_proprio = lambda: {"arms": {"right": {"gripper": {"state": "closed", "holding": False}}}}
    rt_tr._extract_side_gripper = lambda hdr, s: hdr["arms"][s]["gripper"]
    g = rt_tr._set_gripper("close", arm="right")
    assert g["state"] == "closed"
    assert [e[0] for e in tr_events] == ["cmd", "tick"]

    # 2. Single-arm finger_gap 6-DoF port settles after min_steps=4 + 2 flat ticks (not 0 or 12)
    rt_fg = object.__new__(NativeEgoRuntime)
    rt_fg._identity = {"embodiment": "libero-mounted-panda"}
    rt_fg.is_dual_arm = False
    rt_fg._in_planned_dwell = False
    rt_fg.gripper_state = {"state": "open", "holding": False}
    rt_fg._episode_horizon = lambda: 600
    rt_fg._canon_arm = lambda a: None
    rt_fg._graspnet_enabled = lambda arm=None: True
    rt_fg._resolve_graspnet_embodiment = lambda: SimpleNamespace(
        hold_feedback_mode="finger_gap", max_width_m=0.08, finger_qpos_mode="opening_sum"
    )
    fg_gaps = [0.06, 0.04, 0.03, 0.03, 0.03, 0.03, 0.03]
    fg_ticks = {"n": 0}
    rt_fg._send_cmd = lambda c: None

    def _tick_fg(dt):
        fg_ticks["n"] += 1

    rt_fg._step_clock = _tick_fg
    rt_fg._read_proprio = lambda: {
        "gripper": {
            "state": "closed",
            "holding": None,
            "fingerQpos": [fg_gaps[min(fg_ticks["n"] - 1, len(fg_gaps) - 1)] * 0.5] * 2,
        }
    }
    rt_fg._set_gripper("close")
    assert 4 <= fg_ticks["n"] <= 6, f"unexpected settle ticks: {fg_ticks['n']}"


def test_move_tcp_6dof_sawyer_ignores_rotation_and_flies_through():
    """orientation_controllable=False (MetaWorld Sawyer) skips SLERP & ignores da."""
    T_cur = np.eye(4, dtype=np.float64)
    T_cur[:3, 3] = [0.0, 0.5, 0.2]
    # Rotate goal by 90 deg around Z — Sawyer cannot actuate rotation, must still succeed fast
    T_goal = np.eye(4, dtype=np.float64)
    T_goal[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T_goal[:3, 3] = [0.16, 0.5, 0.2]
    sent_rots = []
    pos_state = {"p": T_cur[:3, 3].copy(), "ticks": 0}

    rt = object.__new__(NativeEgoRuntime)
    rt._identity = {"embodiment": "metaworld-sawyer"}
    rt.is_dual_arm = False
    rt._resolve_graspnet_embodiment = lambda: SimpleNamespace(
        orientation_controllable=False, R_hand_to_tool=None, flange_to_pinch_m=0.0
    )

    def _send(cmd):
        T = np.asarray(cmd["tcp"], dtype=np.float64)
        sent_rots.append(T[:3, :3].copy())
        pos_state["target"] = T[:3, 3].copy()

    def _tick(dt):
        pos_state["ticks"] += 1
        d = pos_state["target"] - pos_state["p"]
        n = float(np.linalg.norm(d))
        if n > 1e-6:
            pos_state["p"] = pos_state["p"] + d * min(1.0, 0.09 / n)

    rt._send_cmd = _send
    rt._step_clock = _tick
    rt._read_proprio = lambda: {}
    rt._current_tcp_pose = lambda hdr=None, arm=None: np.vstack([
        np.hstack([np.eye(3), pos_state["p"].reshape(3, 1)]),
        np.array([[0.0, 0.0, 0.0, 1.0]]),
    ])
    ok, cs = rt._move_tcp_6dof(T_goal)
    assert ok is True and cs is False
    assert pos_state["ticks"] <= 4
    for R in sent_rots:
        assert np.allclose(R, np.eye(3), atol=1e-5)


def test_place_6dof_mobile_redock_when_out_of_reach():
    """Mobile base place_6dof re-docks before building T_place when r_xy_b > 0.72m."""
    from steward.ego.universal_runtime import _SkillJob, _TrackedObject

    rt = object.__new__(NativeEgoRuntime)
    rt.body = "robocasa-panda-omron"
    rt._identity = {"embodiment": "robocasa-panda-omron", "tcpControl": "absolute"}
    rt.is_dual_arm = False
    rt.spec = SimpleNamespace(grid_arm=None, fixed_base=False, lift_min=0.02)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    rt._lock = threading.RLock()
    rt.held_id = "e:1"
    rt._last_grasp_T = None
    rt._last_grasp_T_by_arm = {}
    rt._held_obj_offset_tcp = None
    rt._held_obj_offset_tcp_by_arm = {}
    rt._graspnet_embodiment = None
    rt._primary_camera = "agentview"
    rt._cameras = {}
    rt._last_rgbd = {}
    rt.objects = {
        "e:1": _TrackedObject(
            id="e:1", category="mango", categories={"mango": 1.0}, prompts=["mango"], prompt_scores={"mango": 1.0},
            center=np.array([0.5, 0.0, 0.9]), size=np.array([0.08, 0.06, 0.06]), yaw=0.0,
            top_z=0.93, bottom_z=0.87, interior_z=None, rim_z=None, color="orange",
            affordances=["graspable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
        ),
        "e:2": _TrackedObject(
            id="e:2", category="cutting_board", categories={"cutting_board": 1.0}, prompts=["cutting board"], prompt_scores={"cutting board": 1.0},
            center=np.array([2.5, 0.0, 0.85]), size=np.array([0.3, 0.2, 0.02]), yaw=0.0,
            top_z=0.86, bottom_z=0.84, interior_z=None, rim_z=None, color="brown",
            affordances=["support-surface"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
        ),
    }
    rt.link = SimpleNamespace(ik_check=None)
    rt._read_proprio = lambda: {"gripper": {"state": "closed", "holding": True}}
    rt._arm_holding_check = lambda g, a: bool(g.get("holding"))
    rt._arm_held = lambda a: "e:1"
    tcp_pos = {"p": np.array([0.4, 0.0, 1.0])}
    rt._current_tcp_pose = lambda h=None, arm=None: np.array([[0, 1, 0, tcp_pos["p"][0]], [1, 0, 0, tcp_pos["p"][1]], [0, 0, -1, tcp_pos["p"][2]], [0, 0, 0, 1]], dtype=float)
    rt._live_scene_cloud = lambda cam_id=None: None
    rt._compute_stand_base = lambda x, y, target_z=None, prefer_standoff=False, arm=None: (x - 0.55, y, 0.0)
    rt._nav_step_cap = lambda n: n
    drives = []

    def _drive(bx, by, byaw, max_steps=80):
        drives.append((bx, by, byaw))
        rt.odometry = {"x": bx, "y": by, "yaw": byaw}
        return True

    rt._drive_base = _drive
    moves = []
    rt._move_tcp_collision_free = lambda T_g, *a, **kw: moves.append(("hov", T_g.copy())) or True

    def _mv_mock(T_g, *a, **kw):
        moves.append(("mv", T_g.copy()))
        tcp_pos["p"] = T_g[:3, 3].copy()
        return (True, False)

    rt._move_tcp_6dof = _mv_mock
    rt._set_gripper = lambda action, **kw: {"state": "open", "holding": False}
    rt._step_clock = lambda dt: None
    rt._set_arm_held = lambda arm, tid, local: setattr(rt, "held_id", tid)
    rt._safe_post_motion_reobserve = lambda **kw: None
    job = _SkillJob(id="jp", skill="place", receipt="rp")
    rt._execute_place_6dof(
        job,
        {"support": "e:2", "into": False, "objectSpot": [2.5, 0.0, 0.90], "gripSpot": [2.5, 0.0, 0.90], "spot": [2.5, 0.0, 0.90]},
    )
    assert len(drives) == 1
    T_pl = next(T for tag, T in moves if tag == "mv")
    assert abs(float(T_pl[0, 3]) - 0.55) < 1e-3


def test_vlm_fusion_deepseek_anthropic_fallback(monkeypatch):
    """VlmFusionClient falls back to DeepSeek /v1/messages when STEWARD_VLM_BASE_URL is unset."""
    received = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            received.append((self.path, self.headers.get("x-api-key"), body))
            resp = {"content": [{"type": "text", "text": '{"holding": true, "reason": "ok"}'}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-local-test-key")
        monkeypatch.setenv("DEEPSEEK_BASE_URL", f"http://127.0.0.1:{srv.server_port}")
        client = VlmFusionClient()
        assert client.enabled is True
        assert vlm_verify_holding(client, _make_dummy_rgb(), None, "cup") is True
        assert received and received[0][0] == "/v1/messages"
        assert received[0][1] == "dummy-local-test-key"
        assert received[0][2].get("thinking") == {"type": "disabled"}

        # STEWARD_VLM_BASE_URL takes priority when both are set
        oai_srv = _MockVlmServer([{"holding": False, "reason": "empty"}])
        try:
            monkeypatch.setenv("STEWARD_VLM_BASE_URL", oai_srv.url)
            assert vlm_verify_holding(client, _make_dummy_rgb(), None, "cup") is False
            assert len(oai_srv.requests) == 1
        finally:
            oai_srv.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_close_skill_calls_close_articulated():
    """execute_open_close_6dof('close') must call close_articulated, not open_articulated."""
    from steward.ego.universal_runtime import _SkillJob

    rt = object.__new__(NativeEgoRuntime)
    bridge = UniversalRouteABridge(rt)
    called = []

    class _FakeGn:
        objects = {1: SimpleNamespace(center=np.zeros(3))}
        held_id = None
        held_status = "released"
        held_obj_offset_tcp = None
        active_arm = None

        def open_articulated(self, iid, pull_dist_m=None, arm=None):
            called.append(("open", iid, pull_dist_m))
            return {"ok": True, "message": "opened"}

        def close_articulated(self, iid, push_dist_m=0.34):
            called.append(("close", iid, push_dist_m))
            return {"ok": True, "message": "closed"}

    bridge._get_graspnet_rt = lambda: _FakeGn()
    bridge.sync_objects_to_graspnet_rt = lambda g: None
    bridge.sync_back_from_graspnet_rt = lambda g: None
    bridge._eid_to_int = {"e:1": 1}
    bridge._int_to_eid = {1: "e:1"}

    job = _SkillJob(id="jc", skill="close", receipt="rc")
    assert bridge.execute_open_close_6dof(job, "close", {"target": "e:1"}) is True
    assert job.state == "succeeded"
    assert called == [("close", 1, 0.34)]


def test_hold_state_tracker_wrist_depth_thin_wall():
    """Thin-wall cup gap in (hold_flush_gap, min_hold_gap] returns holding via gap_wrist_depth."""
    tracker = HoldStateTracker()
    emb = SimpleNamespace(
        hold_feedback_mode="finger_gap",
        max_width_m=0.09,
        finger_qpos_mode="opening_sum",
        width_grasp_check_reliable=True,
        min_hold_gap_m=0.006,
        hold_wide_gap_m=0.014,
        hold_flush_gap_m=0.0025,
    )
    # 4mm thin wall cup rim, no VLM
    res = tracker.verify(
        "right",
        {"state": "closed", "fingerQpos": [0.002, -0.002]},
        emb,
        vlm_client=None,
        wrist_held_points=True,
    )
    assert res == (True, "holding", "gap_wrist_depth")
    # Flush zero gap still rejected even if wrist depth sees something
    res_f = tracker.verify(
        "right",
        {"state": "closed", "fingerQpos": [0.0005, -0.0005]},
        emb,
        vlm_client=None,
        wrist_held_points=True,
    )
    assert res_f == (False, "released", "gap_flush_conflict")


def test_place_6dof_occluded_container_and_mobile_abort():
    """into=True release with tight TCP error succeeds despite stale track; mobile >0.20m aborts before open."""
    from steward.ego.universal_runtime import _SkillJob, _TrackedObject

    def _mk_rt(fixed: bool, tcp_after_move: list[float]):
        rt = object.__new__(NativeEgoRuntime)
        rt.body = "libero-mounted-panda" if fixed else "robocasa-panda-omron"
        rt._identity = {"embodiment": rt.body, "controller_mode": "trajectory" if fixed else "position"}
        rt.is_dual_arm = False
        rt.spec = SimpleNamespace(grid_arm=None, fixed_base=fixed, lift_min=0.02)
        rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        rt._lock = threading.RLock()
        rt.held_id = "e:1"
        rt._last_grasp_T = None
        rt._last_grasp_T_by_arm = {}
        rt._held_obj_offset_tcp = None
        rt._held_obj_offset_tcp_by_arm = {}
        rt._graspnet_embodiment = None
        rt._primary_camera = "agentview"
        rt._cameras = {}
        rt._last_rgbd = {}
        rt.objects = {
            "e:1": _TrackedObject(
                id="e:1", category="tin_can", categories={"tin_can": 1.0}, prompts=["tin can"], prompt_scores={"tin can": 1.0},
                center=np.array([0.55, 0.22, 0.90]), size=np.array([0.06, 0.06, 0.10]), yaw=0.0,
                top_z=0.95, bottom_z=0.85, interior_z=None, rim_z=None, color="red",
                affordances=["graspable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
            ),
            "e:2": _TrackedObject(
                id="e:2", category="plastic_box", categories={"plastic_box": 1.0}, prompts=["plastic box"], prompt_scores={"plastic box": 1.0},
                center=np.array([0.54, 0.00, 0.80]), size=np.array([0.20, 0.20, 0.08]), yaw=0.0,
                top_z=0.84, bottom_z=0.76, interior_z=0.78, rim_z=0.84, color="blue",
                affordances=["container"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
            ),
        }
        rt.link = SimpleNamespace(ik_check=None)
        opened = []
        rt._read_proprio = lambda: {"gripper": {"state": "closed" if not opened else "open", "holding": not bool(opened)}}
        rt._arm_holding_check = lambda g, a: bool(g.get("holding"))
        rt._arm_held = lambda a: "e:1" if not opened else None
        T_ret = np.array([[0, 1, 0, tcp_after_move[0]], [1, 0, 0, tcp_after_move[1]], [0, 0, -1, tcp_after_move[2]], [0, 0, 0, 1]], dtype=float)
        rt._current_tcp_pose = lambda h=None, arm=None: T_ret.copy()
        rt._live_scene_cloud = lambda cam_id=None: None
        rt._compute_stand_base = lambda x, y, target_z=None, prefer_standoff=False, arm=None: (0.0, 0.0, 0.0)
        rt._drive_base = lambda *a, **kw: True
        rt._nav_step_cap = lambda n: n
        rt._move_tcp_collision_free = lambda *a, **kw: True
        rt._move_tcp_6dof = lambda *a, **kw: (True, False)
        rt._set_gripper = lambda action, **kw: (opened.append(action) if action == "open" else None) or {"state": action, "holding": False}
        rt._step_clock = lambda dt: None
        rt._set_arm_held = lambda arm, tid, local: setattr(rt, "held_id", tid)
        rt._safe_post_motion_reobserve = lambda **kw: 1.0
        return rt, opened

    # 1. Occluded container release with tight TCP error -> succeeds with placed_pos at destination
    rt_ok, op_ok = _mk_rt(True, [0.54, 0.00, 0.865])
    j_ok = _SkillJob(id="jo", skill="place", receipt="ro")
    rt_ok._execute_place_6dof(j_ok, {"support": "e:2", "into": True, "objectSpot": [0.54, 0.00, 0.82], "gripSpot": [0.54, 0.00, 0.82], "spot": [0.54, 0.00, 0.82]})
    assert op_ok == ["open"]
    assert j_ok.state == "succeeded", j_ok.message
    assert j_ok.postcondition["on_target"] is True

    # 2. Mobile base TCP error > 0.20m -> aborts BEFORE opening gripper
    rt_ab, op_ab = _mk_rt(False, [0.20, 0.00, 0.90])
    j_ab = _SkillJob(id="ja", skill="place", receipt="ra")
    rt_ab._execute_place_6dof(j_ab, {"support": "e:2", "into": False, "objectSpot": [0.54, 0.00, 0.86], "gripSpot": [0.54, 0.00, 0.86], "spot": [0.54, 0.00, 0.86]})
    assert op_ab == []
    assert j_ab.state == "failed" and j_ab.postcondition["holding_after"] is True


def test_predict_press_and_pour_bypass_envelope_when_graspnet_enabled(tmp_path, monkeypatch):
    """Fixed-base 6-DoF press/turn_on/turn_off/pour must bypass planar _check_envelope."""
    from steward.ego.universal_runtime import _TrackedObject

    monkeypatch.setenv("STEWARD_GRASPNET_MODE", "hybrid")
    monkeypatch.setenv("STEWARD_GRASPNET_URL", "http://127.0.0.1:18269")
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)
    link = SimpleNamespace(
        identity=lambda: {"robotId": "r1", "embodiment": "metaworld-sawyer"},
        proprioception=lambda: {
            "stamp": 0.0,
            "joints": {},
            "gripper": {"state": "closed", "holding": True},
            "tcp": np.eye(4).tolist(),
            "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        },
    )
    rt = NativeEgoRuntime(link, body="metaworld-sawyer", out_dir=tmp_path)
    rt.held_id = "e:cup"
    rt.objects["e:btn"] = _TrackedObject(
        id="e:btn", category="button", categories={"button": 1.0}, prompts=["button"], prompt_scores={"button": 1.0},
        center=np.array([0.65, 0.0, 0.15]), size=np.array([0.04, 0.04, 0.04]), yaw=0.0,
        top_z=0.17, bottom_z=0.13, interior_z=None, rim_z=None, color="red",
        affordances=["pressable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
    )
    rt.objects["e:cup"] = _TrackedObject(
        id="e:cup", category="cup", categories={"cup": 1.0}, prompts=["cup"], prompt_scores={"cup": 1.0},
        center=np.array([0.45, 0.0, 0.15]), size=np.array([0.06, 0.06, 0.08]), yaw=0.0,
        top_z=0.19, bottom_z=0.11, interior_z=None, rim_z=None, color="white",
        affordances=["graspable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
    )
    rt.objects["e:bowl"] = _TrackedObject(
        id="e:bowl", category="bowl", categories={"bowl": 1.0}, prompts=["bowl"], prompt_scores={"bowl": 1.0},
        center=np.array([0.65, 0.1, 0.12]), size=np.array([0.12, 0.12, 0.06]), yaw=0.0,
        top_z=0.15, bottom_z=0.09, interior_z=0.10, rim_z=0.15, color="blue",
        affordances=["container"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
    )
    for skill, params in (
        ("press", {"target": "e:btn"}),
        ("turn_on", {"target": "e:btn"}),
        ("pour", {"on": "e:bowl"}),
    ):
        pred = rt.predict(skill, params)
        assert pred["feasible"] is True, f"{skill} unexpectedly infeasible: {pred.get('issues')}"


def test_execute_place_6dof_preserves_side_grasp_orientation_and_uses_route_a_landing_z():
    """place_6dof must preserve rigid-body side-grasp rotation and use Route-A on/into landing Z without rim clamp."""
    from steward.ego.universal_runtime import _SkillJob, _TrackedObject

    # Side-grasp rotation: wrist approach (+Z) horizontal along +X (90 deg tilt from vertical!)
    R_side = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    T_cur = np.eye(4, dtype=float)
    T_cur[:3, :3] = R_side
    T_cur[:3, 3] = [0.40, 0.00, 0.95]

    def _run_place(into: bool, dest_bot: float, dest_top: float, held_h: float):
        captured: list[np.ndarray] = []
        rt = object.__new__(NativeEgoRuntime)
        rt.body = "robotwin-aloha-agilex"
        rt._identity = {"embodiment": rt.body, "controller_mode": "trajectory"}
        rt.is_dual_arm = False
        rt.spec = SimpleNamespace(grid_arm=None, fixed_base=True, lift_min=0.02)
        rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        rt._lock = threading.RLock()
        rt.held_id = "e:1"
        rt._last_grasp_T = None
        rt._last_grasp_T_by_arm = {}
        rt._held_obj_offset_tcp = None
        rt._held_obj_offset_tcp_by_arm = {}
        rt._graspnet_embodiment = None
        rt._primary_camera = "head_camera"
        rt._cameras = {}
        rt._last_rgbd = {}
        rt.objects = {
            "e:1": _TrackedObject(
                id="e:1", category="empty_cup", categories={"empty_cup": 1.0}, prompts=["cup"], prompt_scores={"cup": 1.0},
                center=np.array([0.40, 0.00, 0.95]), size=np.array([0.07, 0.07, held_h]), yaw=0.0,
                top_z=0.95 + 0.5 * held_h, bottom_z=0.95 - 0.5 * held_h, interior_z=None, rim_z=None, color="red",
                affordances=["graspable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
            ),
            "e:2": _TrackedObject(
                id="e:2", category="dest", categories={"dest": 1.0}, prompts=["dest"], prompt_scores={"dest": 1.0},
                center=np.array([0.55, 0.00, 0.5 * (dest_bot + dest_top)]), size=np.array([0.20, 0.20, dest_top - dest_bot]), yaw=0.0,
                top_z=dest_top, bottom_z=dest_bot, interior_z=dest_bot + 0.01, rim_z=dest_top, color="blue",
                affordances=["support"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
            ),
        }
        rt.link = SimpleNamespace(ik_check=None)
        opened = []
        rt._read_proprio = lambda: {"gripper": {"state": "closed" if not opened else "open", "holding": not bool(opened)}}
        rt._arm_holding_check = lambda g, a: bool(g.get("holding"))
        rt._arm_held = lambda a: "e:1" if not opened else None
        rt._current_tcp_pose = lambda h=None, arm=None: T_cur.copy()
        rt._live_scene_cloud = lambda cam_id=None: None
        rt._move_tcp_collision_free = lambda *a, **kw: True

        def _fake_move(T_tgt, **kw):
            captured.append(np.asarray(T_tgt, dtype=float).copy())
            return True, False

        rt._move_tcp_6dof = _fake_move
        rt._set_gripper = lambda action, **kw: (opened.append(action) if action == "open" else None) or {"state": action, "holding": False}
        rt._set_arm_held = lambda arm, tid, local: setattr(rt, "held_id", tid)
        rt._safe_post_motion_reobserve = lambda **kw: 1.0
        job = _SkillJob(id="jp", skill="place", receipt="rp")
        # Deliberately pass raw dest_top in plan["spot"][2] (the old buggy value).
        rt._execute_place_6dof(
            job,
            {
                "support": "e:2",
                "into": into,
                "objectSpot": [0.55, 0.00, dest_top],
                "gripSpot": [0.55, 0.00, dest_top],
                "spot": [0.55, 0.00, dest_top],
            },
        )
        return captured[0]

    # 1. "on" coaster (top=0.745, held_h=0.09) -> z = 0.745 + 0.015 + 0.35*0.09 = 0.7915, side rot preserved!
    T_on = _run_place(into=False, dest_bot=0.740, dest_top=0.745, held_h=0.09)
    assert np.allclose(T_on[:3, :3], R_side, atol=1e-6)
    assert math.isclose(T_on[2, 3], 0.745 + 0.015 + 0.35 * 0.09, abs_tol=1e-4)

    # 2. "into" plastic box (bot=0.76, top=0.84, held_h=0.10) -> z = 0.76 + 0.025 + 0.35*0.10 = 0.820 (NOT >= top+0.025 = 0.865!)
    T_in = _run_place(into=True, dest_bot=0.76, dest_top=0.84, held_h=0.10)
    assert np.allclose(T_in[:3, :3], R_side, atol=1e-6)
    assert math.isclose(T_in[2, 3], 0.76 + 0.025 + 0.35 * 0.10, abs_tol=1e-4)
    assert T_in[2, 3] < 0.84


def test_vlm_fusion_deepseek_retries_without_thinking_on_empty_json(monkeypatch):
    """When effort='low' returns stop_reason='max_tokens' with empty text, retry once with thinking disabled."""
    import io as _io
    import urllib.request as _ureq

    calls: list[dict] = []

    class _FakeResp:
        def __init__(self, body: dict):
            self._raw = json.dumps(body).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=45.0):
        payload = json.loads(req.data.decode("utf-8"))
        calls.append(payload)
        if len(calls) == 1:
            return _FakeResp({"stop_reason": "max_tokens", "content": [{"type": "thinking", "thinking": "..."}]})
        return _FakeResp({"stop_reason": "end_turn", "content": [{"type": "text", "text": '{"skill": "done"}'}]})

    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-test-key")
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)
    monkeypatch.setattr(_ureq, "urlopen", _fake_urlopen)

    out = VlmFusionClient().chat_json("sys", "usr", [], effort_override="low", max_tokens=128)
    assert out == {"skill": "done"}
    assert len(calls) == 2
    assert calls[0].get("output_config") == {"effort": "low"}
    assert "output_config" not in calls[1]
    assert calls[1].get("thinking") == {"type": "disabled"}


def test_pure_6dof_never_falls_back_to_planar_on_press_or_open_close():
    """Pure 6-DoF ports must fail cleanly instead of sending planar lift/reach/wrist_* commands."""
    from steward.ego.universal_runtime import _SkillJob

    rt_chk = object.__new__(NativeEgoRuntime)
    rt_chk.spec = SimpleNamespace(fixed_base=True)
    rt_chk.body = "robotwin-aloha-agilex"
    rt_chk._identity = {"embodiment": "robotwin-aloha-agilex", "controller_mode": "trajectory"}
    assert rt_chk._supports_planar_fallback() is False

    for method_name, skill_name in (("_execute_press", "press"), ("_execute_open_close", "close")):
        rt = object.__new__(NativeEgoRuntime)
        rt._graspnet_enabled = lambda: True
        rt._supports_planar_fallback = lambda: False
        fake_bridge = SimpleNamespace(
            execute_press_toggle_6dof=lambda *a, **kw: False,
            execute_open_close_6dof=lambda *a, **kw: False,
        )
        rt._get_route_a_bridge = lambda: fake_bridge
        job = _SkillJob(id="j1", skill=skill_name, receipt="r1")
        getattr(rt, method_name)(job, skill_name, {"target": "e:1"})
        assert job.state == "failed"
        assert "6-DoF execution unavailable" in job.message


def test_place_6dof_into_uses_free_spot_and_records_placed_spots():
    """place_6dof must call find_free_place_spot on into=True and record placed XY per destination."""
    from steward.ego.universal_runtime import _SkillJob, _TrackedObject

    rt = object.__new__(NativeEgoRuntime)
    rt.body = "robotwin-aloha-agilex"
    rt._identity = {"embodiment": rt.body, "controller_mode": "trajectory"}
    rt.is_dual_arm = False
    rt.spec = SimpleNamespace(grid_arm=None, fixed_base=True, lift_min=0.02)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    rt._lock = threading.RLock()
    rt.held_id = "e:1"
    rt._last_grasp_T = None
    rt._last_grasp_T_by_arm = {}
    rt._held_obj_offset_tcp = None
    rt._held_obj_offset_tcp_by_arm = {}
    rt._graspnet_embodiment = None
    rt._primary_camera = "head_camera"
    rt._cameras = {}
    rt._last_rgbd = {}
    rt.objects = {
        "e:1": _TrackedObject(
            id="e:1", category="tin_can", categories={"tin_can": 1.0}, prompts=["can"], prompt_scores={"can": 1.0},
            center=np.array([0.45, 0.0, 0.90]), size=np.array([0.06, 0.06, 0.10]), yaw=0.0,
            top_z=0.95, bottom_z=0.85, interior_z=None, rim_z=None, color="red",
            affordances=["graspable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
        ),
        "e:2": _TrackedObject(
            id="e:2", category="plastic_box", categories={"plastic_box": 1.0}, prompts=["box"], prompt_scores={"box": 1.0},
            center=np.array([0.55, 0.0, 0.80]), size=np.array([0.24, 0.24, 0.08]), yaw=0.0,
            top_z=0.84, bottom_z=0.76, interior_z=0.78, rim_z=0.84, color="blue",
            affordances=["container"], confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=None,
        ),
    }
    rt.link = SimpleNamespace(ik_check=None)
    opened: list[str] = []
    rt._read_proprio = lambda: {"gripper": {"state": "closed" if not opened else "open", "holding": not bool(opened)}}
    rt._arm_holding_check = lambda g, a: bool(g.get("holding"))
    rt._arm_held = lambda a: "e:1" if not opened else None
    T_cur = np.eye(4, dtype=float)
    T_cur[:3, 3] = [0.55, 0.04, 0.82]
    rt._current_tcp_pose = lambda h=None, arm=None: T_cur.copy()
    rt._live_scene_cloud = lambda cam_id=None: (np.zeros((10, 3)), np.full((10, 3), [0.55, 0.0, 0.76]), np.eye(4))
    rt._move_tcp_collision_free = lambda *a, **kw: True
    rt._move_tcp_6dof = lambda *a, **kw: (True, False)
    rt._set_gripper = lambda action, **kw: (opened.append(action) if action == "open" else None) or {"state": action, "holding": False}
    rt._set_arm_held = lambda arm, tid, local: setattr(rt, "held_id", tid)
    rt._safe_post_motion_reobserve = lambda **kw: 1.0

    spot_calls: list[tuple[str, int]] = []
    fake_bridge = SimpleNamespace(
        find_free_place_spot=lambda dest, sc, tcp, hxy, mode, occupied_xys=None, prefer_side_y=0.0: (
            spot_calls.append((mode, len(occupied_xys or ()))),
            (0.55, 0.04, True),
        )[1],
        verify_holding_3state=lambda *a, **kw: (False, "released", "open"),
    )
    rt._get_route_a_bridge = lambda: fake_bridge
    job = _SkillJob(id="j_in", skill="place", receipt="r_in")
    rt._execute_place_6dof(
        job,
        {"support": "e:2", "into": True, "objectSpot": [0.55, 0.0, 0.82], "gripSpot": [0.55, 0.0, 0.82], "spot": [0.55, 0.0, 0.82]},
    )
    assert job.state == "succeeded"
    assert spot_calls == [("into", 0)]
    assert len(rt._placed_spots_by_dest["e:2"]) == 1
    assert np.allclose(rt._placed_spots_by_dest["e:2"][0], [0.55, 0.04], atol=1e-6)


def test_universal_link_port_fresh_rgbd_and_raw_flange_passthrough():
    """UniversalLinkAs6DoFPort must fetch fresh rgbd() and pass raw flange poses without double conversion."""
    import io as _io

    rgb1 = np.full((16, 16, 3), 10, dtype=np.uint8)
    rgb2 = np.full((16, 16, 3), 200, dtype=np.uint8)
    depth_mm = np.full((16, 16), 500, dtype=np.uint16)
    blobs = []
    for arr in (rgb1, rgb2):
        b = _io.BytesIO()
        np.savez(b, rgb=arr, depth=depth_mm, fovy=45.0, header=json.dumps({}))
        blobs.append(b.getvalue())

    raw_tcp = np.eye(4, dtype=np.float64)
    raw_tcp[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    raw_tcp[:3, 3] = [0.42, -0.05, 0.31]
    sent_cmds: list[dict] = []
    ik_seen: list[list] = []
    rgbd_calls = [0]

    def _fake_rgbd(camera="agentview"):
        idx = rgbd_calls[0]
        rgbd_calls[0] += 1
        return blobs[min(idx, len(blobs) - 1)]

    fake_link = SimpleNamespace(
        url="",
        rgbd=_fake_rgbd,
        ik_check=lambda chains, **kw: (ik_seen.append(chains), {"results": [[{"reachable": True} for _ in c] for c in chains]})[1],
    )
    rt = SimpleNamespace(
        link=fake_link,
        is_dual_arm=False,
        _dual_arm_cmd_mode="",
        _identity={"embodiment": "metaworld-sawyer"},
        _last_rgbd={"agentview": {"rgb": np.zeros((16, 16, 3), dtype=np.uint8), "depth": np.zeros((16, 16)), "fovy": 45.0}},
        _read_proprio=lambda: {"tcp": raw_tcp.tolist()},
        _send_cmd=lambda cmd: (sent_cmds.append(cmd), {})[1],
        _resolve_graspnet_embodiment=lambda: SimpleNamespace(R_hand_to_tool=np.diag([1.0, -1.0, -1.0]), flange_to_pinch_m=0.10),
    )
    port = UniversalLinkAs6DoFPort(rt)
    out1 = port.rgbd("agentview")
    out2 = port.rgbd("agentview")
    assert rgbd_calls[0] == 2
    assert int(out1["rgb"][0, 0, 0]) == 10 and int(out2["rgb"][0, 0, 0]) == 200
    assert int(rt._last_rgbd["agentview"]["rgb"][0, 0, 0]) == 200
    assert np.allclose(port.tcp_pose(), raw_tcp, atol=1e-6)
    port.command({"tcp": raw_tcp.tolist()})
    assert np.allclose(np.asarray(sent_cmds[0]["tcp"]), raw_tcp, atol=1e-6)
    port.ik_check([[raw_tcp.tolist()]])
    assert np.allclose(np.asarray(ik_seen[0][0][0]), raw_tcp, atol=1e-6)


def test_universal_bridge_observe_pick_place_6dof_delegation():
    """observe_6dof / execute_pick_6dof / execute_place_6dof delegate directly to gn_rt and replace stale ghosts."""
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.universal_runtime import _SkillJob, _TrackedObject

    rt = object.__new__(NativeEgoRuntime)
    rt.body = "robotwin-aloha-agilex"
    rt._identity = {"embodiment": rt.body, "controller_mode": "trajectory"}
    rt.is_dual_arm = True
    rt.active_arm = "left"
    rt.holding_left = None
    rt.holding_right = None
    rt.held_id = None
    rt._held_grasp_local = None
    rt._held_grasp_dz = None
    rt._held_pick_wy = None
    rt._held_grasp_local_by_arm = {}
    rt._held_grasp_dz_by_arm = {}
    rt._held_pick_wy_by_arm = {}
    rt._held_obj_offset_tcp = None
    rt._held_obj_offset_tcp_by_arm = {}
    rt._bimanual_held_id = None
    rt._bimanual_lr_offset = None
    rt._lock = threading.RLock()
    rt.stamp = 1.0
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    rt.spec = SimpleNamespace(fixed_base=True)
    rt._last_rgbd = {}
    rt._task_instruction = "put can in box"
    # Pre-populate a stale ghost track that observe_6dof must wipe out.
    rt.objects = {
        "e:99": _TrackedObject(
            id="e:99", category="toy_airplane", categories={"toy_airplane": 1.0}, prompts=["toy_airplane"],
            prompt_scores={"toy_airplane": 1.0}, center=np.array([0.2, 0.2, 0.9]), size=np.array([0.1, 0.1, 0.1]),
            yaw=0.0, top_z=0.95, bottom_z=0.85, interior_z=None, rim_z=None, color="",
            affordances=["graspable"], confidence=0.5, uncertainty_m=0.01, last_seen=0.0,
        )
    }

    bridge = UniversalRouteABridge(rt)
    bridge.vlm_client = VlmFusionClient(VlmConfig(base_url=""))
    calls: list[tuple] = []

    class _FakeGn:
        def __init__(self):
            self.sam_client = object()
            self.primary_camera = "head_camera"
            self.task_instruction = ""
            self.last_prompts = []
            self.last_rgb = np.zeros((32, 32, 3), dtype=np.uint8)
            self._last_primary_depth = np.full((32, 32), 0.7)
            self.last_fovy = 45.0
            self.last_som_rgb = np.full((32, 32, 3), 123, dtype=np.uint8)
            self.active_arm = "left"
            self.held_id = None
            self.held_obj_offset_tcp = None
            self._arm_held = {"left": {"held_id": None}, "right": {"held_id": None}}
            self.objects = {
                1: TrackedObj(id=1, label="red can", score=0.9, center=np.array([0.4, 0.1, 0.8]), size=np.array([0.06, 0.06, 0.10]), top_z=0.85, bottom_z=0.75, pts_base=np.zeros((0, 3)), mask=np.zeros((32, 32), dtype=bool), box_xyxy=(1, 2, 10, 12)),
                2: TrackedObj(id=2, label="plastic box", score=0.9, center=np.array([0.5, 0.0, 0.78]), size=np.array([0.2, 0.2, 0.08]), top_z=0.82, bottom_z=0.74, pts_base=np.zeros((0, 3)), mask=np.zeros((32, 32), dtype=bool), box_xyxy=(12, 5, 28, 25)),
            }

        def observe(self, prompts, active_recenter=False):
            calls.append(("observe", list(prompts), active_recenter))
            return {}

        def pick(self, iid, arm=None):
            calls.append(("pick", iid, arm))
            self.held_id = iid
            self._arm_held["left"]["held_id"] = iid
            return {"ok": True, "holding": True, "held_status": "holding", "hold_src": "gap_wide", "source": "cgn", "stats": {"vlm_grasp_choice": 2}}

        def place(self, iid, mode="on", arm=None):
            calls.append(("place", iid, mode, arm))
            self.held_id = None
            self._arm_held["left"]["held_id"] = None
            return {"ok": True, "holding": False, "held_status": "released", "hold_src": "open", "off_target_m": 0.01}

    fake_gn = _FakeGn()
    bridge._gn_rt = fake_gn
    bridge._get_graspnet_rt = lambda: fake_gn

    obs = bridge.observe_6dof(["red can", "plastic box"], instruction="put can in box", active_recenter=True)
    assert obs is not None and "e:99" not in rt.objects
    assert set(rt.objects.keys()) == {"e:1", "e:2"}
    assert rt._last_som_rgb is fake_gn.last_som_rgb
    assert calls[0] == ("observe", ["red can", "plastic box"], True)

    # sync_objects_to_graspnet_rt must NOT clobber gn_rt.objects when _gn_owns_perception is True
    orig_objs_ref = fake_gn.objects
    bridge.sync_objects_to_graspnet_rt(fake_gn)
    assert fake_gn.objects is orig_objs_ref

    jp = _SkillJob(id="jp", skill="pick", receipt="rp")
    assert bridge.execute_pick_6dof(jp, {}, "e:1", arm="left") is True
    assert jp.state == "succeeded" and rt.holding_left == "e:1"
    assert bridge.gn_holding_any() is True

    jpl = _SkillJob(id="jpl", skill="place", receipt="rpl")
    assert bridge.execute_place_6dof(jpl, {"support": "e:2", "into": True, "object": "e:1"}, arm="left") is True
    assert jpl.state == "succeeded" and rt.holding_left is None
    assert calls[-1] == ("place", 2, "into", "left")


def test_unified_universal_ego_runtime_inherits_route_a_bridge(tmp_path, monkeypatch):
    """Unified steward.ego.universal.UniversalEgoRuntime inherits Route-A bridge & parity helpers."""
    from steward.ego.universal import UniversalEgoRuntime

    monkeypatch.setenv("STEWARD_GRASPNET_MODE", "geometric")
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)

    assert issubclass(UniversalEgoRuntime, NativeEgoRuntime)
    assert hasattr(UniversalEgoRuntime, "_get_route_a_bridge")
    assert hasattr(UniversalEgoRuntime, "_supports_planar_fallback")

    class _FakeLink:
        def identity(self):
            return {"robotId": "r1", "embodiment": "metaworld-sawyer", "lang": "pick the red cube"}

        def proprioception(self):
            return {
                "stamp": 0.0,
                "joints": {},
                "gripper": {"state": "open", "holding": None, "fingerQpos": [0.0, 0.0]},
                "tcp": np.eye(4).tolist(),
                "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            }

        def sensors(self):
            return {"cameras": [], "joints": {}, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}}

        def ik_check(self, chains, **kwargs):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

    rt = UniversalEgoRuntime(_FakeLink(), body="metaworld-sawyer", out_dir=tmp_path)
    assert rt.control()["contactSkills"] is True
    rt._graspnet_mode = "off"
    assert rt.control()["contactSkills"] is False
    rt._graspnet_mode = "geometric"
    assert rt.engine_name == "universal"
    assert rt._task_instruction == "pick the red cube"
    assert rt._supports_planar_fallback() is False
    bridge = rt._get_route_a_bridge()
    assert isinstance(bridge, UniversalRouteABridge)
    assert callable(rt.program_routes)
    assert "/ego/perception/python" in {p for _, p in rt.program_routes()}
