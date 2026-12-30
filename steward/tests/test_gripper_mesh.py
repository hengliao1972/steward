"""Unit tests for URDF/STL voxel+EDT gripper collision checking and 3D PCA oblique grasp fallback."""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from steward.ego.graspnet_planner import (
    GraspCandidate,
    _gripper_boxes_local,
    check_gripper_collision,
)
from steward.ego.graspnet_runtime import GraspNetRuntime, TrackedObj
from steward.ego.gripper_mesh import GripperMeshCollider, get_gripper_mesh_collider
from steward.ego.specs import get_embodiment


def test_aloha_real_stl_collider_accuracy_and_speed():
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    assert len(spec.collision_meshes) == 3
    if not all(Path(m[1]).is_file() for m in spec.collision_meshes):
        pytest.skip("ALOHA STL meshes not present on disk")

    t0 = time.perf_counter()
    collider = get_gripper_mesh_collider(spec)
    build_ms = (time.perf_counter() - t0) * 1000.0
    assert collider is not None
    assert build_ms < 2000.0, f"STL voxelization too slow: {build_ms:.1f}ms"

    w_bar = 0.015
    q_open = GripperMeshCollider.finger_slide_m(w_bar, spec)
    assert q_open < 0.022, f"Expected adaptive opening < 0.022m for 1.5cm bar, got {q_open}"

    # Fallback OBB boxes also adapt min_half cleanly for narrow targets.
    fboxes = _gripper_boxes_local(w_bar, spec=replace(spec, collision_meshes=()))
    left_box = dict((n, (mn, mx)) for n, mn, mx in fboxes)["left_finger"]
    assert float(left_box[0][0]) < 0.022

    # Point inside right finger tip solid pad wall (real STL at z=0.02 has pad at x=q_open+0.0015).
    T_id = np.eye(4, dtype=np.float64)
    p_hit_finger = np.array([[q_open + 0.0015, 0.001, 0.0201]], dtype=np.float64)
    ok_f, hits_f, clr_f = check_gripper_collision(T_id, p_hit_finger, width_m=w_bar, max_tol_pts=0, embodiment=spec)
    assert (not ok_f) and hits_f >= 1 and clr_f == 0.0, (ok_f, hits_f, clr_f)

    # Point inside left finger tip solid pad wall (symmetric x=-q_open-0.0015).
    p_hit_left = np.array([[-q_open - 0.0015, 0.001, 0.0201]], dtype=np.float64)
    ok_l, hits_l, _ = check_gripper_collision(T_id, p_hit_left, width_m=w_bar, max_tol_pts=0, embodiment=spec)
    assert (not ok_l) and hits_l >= 1, (ok_l, hits_l)

    # Point inside palm (link6 at z=-0.07) MUST collide.
    p_hit_palm = np.array([[0.0, -0.01, -0.07]], dtype=np.float64)
    ok_p, hits_p, _ = check_gripper_collision(T_id, p_hit_palm, width_m=w_bar, max_tol_pts=0, embodiment=spec)
    assert (not ok_p) and hits_p >= 1, (ok_p, hits_p)

    # Point 1.5 cm outside narrow fingertip (x = +q_open + 0.018, y = 0.0, z = +0.02) is CLEAR on real STL
    # (old 8.4 cm OBB rejected points all the way out to x = 0.022 + 0.020 = 0.042!).
    p_clear_gap = np.array([[q_open + 0.018, 0.0, 0.02]], dtype=np.float64)
    ok_c, hits_c, clr_c = check_gripper_collision(T_id, p_clear_gap, width_m=w_bar, max_tol_pts=0, embodiment=spec)
    assert ok_c and hits_c == 0 and clr_c > 0.003, (ok_c, hits_c, clr_c)

    # Point inside gap between fingertips (x = 0.0, y = 0.0, z = +0.02) is CLEAR.
    p_in_gap = np.array([[0.0, 0.0, 0.02]], dtype=np.float64)
    ok_g, hits_g, _ = check_gripper_collision(T_id, p_in_gap, width_m=w_bar, max_tol_pts=0, embodiment=spec)
    assert ok_g and hits_g == 0

    # Benchmark 24 poses against 4,000 points.
    rng = np.random.default_rng(7)
    bg = rng.uniform(-0.25, 0.25, size=(4000, 3))
    t1 = time.perf_counter()
    for _ in range(24):
        check_gripper_collision(T_id, bg, width_m=w_bar, embodiment=spec)
    elapsed_ms = (time.perf_counter() - t1) * 1000.0
    assert elapsed_ms < 250.0, f"24x4k mesh collision check too slow: {elapsed_ms:.1f}ms"


def test_missing_stl_falls_back_gracefully_to_obb():
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    bad_meshes = tuple((n, "/nonexistent/missing.STL", r, T, ax) for n, _p, r, T, ax in spec.collision_meshes)
    bad_spec = replace(spec, collision_meshes=bad_meshes)
    assert get_gripper_mesh_collider(bad_spec) is None
    ok, hits, _ = check_gripper_collision(np.eye(4), np.array([[0.0, 0.0, -0.07]]), width_m=0.04, max_tol_pts=0, embodiment=bad_spec)
    assert (not ok) and hits >= 1


def test_pick_horizontal_bar_uses_pca_oblique_not_upright_side():
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    # Use OBB fallback for deterministic fast CI if STLs missing; real STL works identically.
    T_down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08, "moves": []}
    st["T"][:3, :3] = T_down
    st["T"][:3, 3] = [0.40, 0.14, 1.02]

    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []

    class _ObliqueOnlyPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.090
        min_hold_gap_m = 0.006
        active_arm = "left"

        def odometry(self):
            return None

        def proprioception(self):
            return {
                "gripper": {
                    "state": "closed" if st["holding"] else "open",
                    "fingerQpos": [st["gap"] * 0.5, st["gap"] * 0.5],
                }
            }

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            # Reject pure top-down (-R[2,2] > 0.96) to force fallback; accept oblique top-down.
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    c_res.append({"reachable": float(-T_c[2, 2]) <= 0.96})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.015 if st["holding"] else 0.085
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["moves"].append(T_tgt.copy())
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["moves"].append(T_tgt.copy())
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.090, arm=None):
            return st["gap"]

    rt = GraspNetRuntime(_ObliqueOnlyPort(), None, _EmptyCGN(), embodiment=spec, enable_dual_view=False)
    rt.T_base_cam_cv = np.eye(4, dtype=np.float64)

    # Horizontal bar (pot handle) elongated along X at y=+0.15, adjacent pot wall at y=0.0.
    bx, by, bz = np.meshgrid(
        np.linspace(0.46, 0.54, 5),
        np.linspace(0.142, 0.158, 3),
        np.linspace(0.842, 0.858, 3),
    )
    bar_pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
    # Adjacent pot wall obstacle.
    px, py, pz = np.meshgrid(
        np.linspace(0.42, 0.58, 5),
        np.linspace(-0.08, 0.08, 5),
        np.linspace(0.76, 0.90, 4),
    )
    pot_pts = np.column_stack([px.ravel(), py.ravel(), pz.ravel()])
    rt.scene_pts_base = np.vstack([bar_pts, pot_pts])
    rt.objects = {
        2: TrackedObj(
            id=2,
            label="pot handle",
            score=0.90,
            center=np.array([0.50, 0.15, 0.85]),
            size=np.array([0.08, 0.016, 0.016]),
            top_z=0.858,
            bottom_z=0.842,
            pts_base=bar_pts,
            mask=np.zeros((64, 64), dtype=bool),
            box_xyxy=(20, 20, 30, 30),
        )
    }

    res = rt.pick(2, lift=False)
    assert res["ok"] is True, res
    assert res["stats"].get("tilted_grasp_fallback") is True, res["stats"]
    assert not res["stats"].get("side_grasp_fallback"), res["stats"]
    assert res["attempts"][0]["source"] == "geometric_tilted", res["attempts"]

    T_grasp_cmd = st["moves"][1]
    # Approach from oblique top-down (pitch <= 60 deg -> -R[2,2] >= 0.50), NOT horizontal 85 deg side poke!
    assert float(-T_grasp_cmd[2, 2]) >= 0.50, T_grasp_cmd[:3, :3]
    # Jaw opening axis (+X of tool) must straddle PERPENDICULAR to the X-aligned horizontal bar.
    bar_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    assert abs(float(np.dot(T_grasp_cmd[:3, 0], bar_axis))) < 0.25, T_grasp_cmd[:3, :3]


def test_save_grasp_pose_vis_overlay(tmp_path: Path):
    from PIL import Image

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    T_bc = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.05],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    blank = np.full((320, 320, 3), 240, dtype=np.uint8)
    vis_dir = tmp_path / "grasp_vis"

    class _DummyPort:
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.090
        min_hold_gap_m = 0.006
        active_arm = "left"

    rt = GraspNetRuntime(_DummyPort(), None, None, embodiment=spec, enable_dual_view=False, grasp_vis_dir=vis_dir)
    rt.last_rgb = blank
    rt.T_base_cam_cv = T_bc
    rt.last_fovy = 45.0

    T_plan = np.eye(4, dtype=np.float64)
    T_plan[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    T_plan[:3, 3] = [0.55, 0.0, 0.85]
    T_exec = T_plan.copy()
    T_exec[1, 3] = 0.02
    T_pre = T_exec.copy()
    T_pre[2, 3] = 0.94

    obj = TrackedObj(
        id=2,
        label="pot handle",
        score=0.90,
        center=np.array([0.55, 0.0, 0.85]),
        size=np.array([0.08, 0.02, 0.02]),
        top_z=0.86,
        bottom_z=0.84,
        pts_base=np.array([[0.55, 0.0, 0.85]]),
        mask=np.zeros((320, 320), dtype=bool),
        box_xyxy=(140, 160, 180, 200),
    )

    out_path = rt._save_grasp_pose_vis(
        T_exec,
        T_plan,
        T_pre,
        0.02,
        obj,
        attempt_idx=1,
        source="cgn",
        score=0.78,
        eih_mm=20.0,
        holding=True,
        hold_src="gap_wide",
    )
    assert out_path is not None
    p = Path(out_path)
    assert p.is_file()
    im = np.asarray(Image.open(p))
    assert max(im.shape[:2]) >= 512
    # Must actually draw overlays & caption bar (not identical to uniform gray 240).
    assert int(np.count_nonzero(np.abs(im.astype(np.int16) - 240) > 20)) > 500


def test_wrist_refinement_ignores_adjacent_background_pts():
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    T_bc = np.array(
        [
            [0.0, 0.0, 1.0, 0.50],
            [-1.0, 0.0, 0.0, 0.14],
            [0.0, -1.0, 0.0, 1.15],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Depth map filled with a tall adjacent pot lid shifted toward y=0.08 while handle is at y=0.14.
    depth = np.full((64, 64), 0.30, dtype=np.float32)
    hx, hy, hz = np.meshgrid(
        np.linspace(0.49, 0.51, 3),
        np.linspace(0.13, 0.15, 3),
        np.linspace(0.84, 0.86, 3),
    )
    handle_pts = np.column_stack([hx.ravel(), hy.ravel(), hz.ravel()])
    # Adjacent pot lid cloud covering the whole wrist view (including where depth unprojects).
    lx, ly, lz = np.meshgrid(
        np.linspace(0.40, 0.60, 12),
        np.linspace(0.02, 0.24, 12),
        np.linspace(0.83, 0.87, 4),
    )
    bg_lid = np.column_stack([lx.ravel(), ly.ravel(), lz.ravel()])

    class _WriPort:
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.090
        min_hold_gap_m = 0.006
        active_arm = "left"

        def tcp_pose(self, header=None):
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
            T[:3, 3] = [0.50, 0.14, 0.85]
            return T

    rt = GraspNetRuntime(_WriPort(), None, None, embodiment=spec, enable_dual_view=True)
    rt.capture_raw = lambda camera=None, **kw: {
        "rgb": np.zeros((64, 64, 3), dtype=np.uint8),
        "depth": depth,
        "fovy": 45.0,
        "T_base_cam_cv": T_bc,
        "header": {},
    }
    obj = TrackedObj(
        id=1,
        label="pot handle",
        score=0.9,
        center=np.array([0.50, 0.14, 0.85]),
        size=np.array([0.04, 0.02, 0.02]),
        top_z=0.86,
        bottom_z=0.84,
        pts_base=handle_pts,
        mask=np.zeros((64, 64), dtype=bool),
        box_xyxy=(20, 20, 40, 40),
    )
    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    T_grasp[:3, 3] = [0.50, 0.14, 0.85]
    T_out, _cxy, delta_mm = rt._refine_grasp_with_wrist(T_grasp, obj, False, 0.74, bg_pts=bg_lid)
    assert delta_mm == 0.0
    assert np.allclose(T_out, T_grasp)


def test_hybrid_balances_cgn_and_geo_in_topk_and_vlm():
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    T_down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08}
    st["T"][:3, :3] = T_down
    st["T"][:3, 3] = [0.45, 0.0, 1.00]

    T_cgn = np.eye(4, dtype=np.float64)
    T_cgn[:3, :3] = T_down
    T_cgn[:3, 3] = [0.50, 0.0, 0.82]

    class _MockCGN:
        def propose(self, *a, **kw):
            return [GraspCandidate(T_base_tcp=T_cgn, score=0.35, width_m=0.04, source="cgn")]

    class _OkPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.090
        min_hold_gap_m = 0.006
        active_arm = "left"

        def odometry(self):
            return None

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5] * 2}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    c_res.append({"reachable": float(T_c[0, 3]) < 1.0})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.035 if st["holding"] else 0.085
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.090, arm=None):
            return st["gap"]

    # 1. With VLM selector, hybrid Top-K MUST include BOTH geometric and CGN families.
    seen_srcs = []
    rt = GraspNetRuntime(
        _OkPort(),
        None,
        _MockCGN(),
        embodiment=spec,
        enable_dual_view=False,
        vlm_grasp_fn=lambda img, lang, lbl, arm, k: (seen_srcs.append(k) or 1),
    )
    rt.last_rgb = np.full((320, 320, 3), 230, dtype=np.uint8)
    rt.T_base_cam_cv = np.array([[0.0, -0.8, 0.6, 0.2], [-1.0, 0.0, 0.0, 0.0], [0.0, -0.6, -0.8, 1.35], [0.0, 0.0, 0.0, 1.0]])
    bx, by, bz = np.meshgrid(np.linspace(0.48, 0.52, 4), np.linspace(-0.02, 0.02, 4), np.linspace(0.76, 0.84, 4))
    obj_pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
    rt.scene_pts_base = obj_pts.copy()
    rt.objects = {
        1: TrackedObj(
            id=1,
            label="block",
            score=0.95,
            center=np.array([0.50, 0.0, 0.80]),
            size=np.array([0.04, 0.04, 0.08]),
            top_z=0.84,
            bottom_z=0.76,
            pts_base=obj_pts,
            mask=np.zeros((320, 320), dtype=bool),
            box_xyxy=(140, 140, 180, 180),
        )
    }
    res = rt.pick(1, lift=False)
    assert res["ok"] is True, res
    assert res["stats"].get("hybrid") is True
    assert res["stats"].get("cgn_raw") == 1 and res["stats"].get("geo_raw", 0) >= 1
    assert seen_srcs and seen_srcs[0] >= 2
    assert not res["stats"].get("tilted_grasp_fallback")

    # 2. plan_6dof_grasps reserves balanced hybrid quota across both pre-IK NMS and diverse Top-K.
    from steward.ego.graspnet_planner import plan_6dof_grasps
    many_cgn = []
    for i in range(18):
        Tc = T_cgn.copy()
        Tc[0, 3] = 0.46 + 0.01 * i
        many_cgn.append(GraspCandidate(T_base_tcp=Tc, score=0.75 - 0.01 * i, width_m=0.04, source="cgn"))
    few_geo = []
    for j in range(4):
        Tg = T_cgn.copy()
        Tg[1, 3] = -0.04 + 0.025 * j
        few_geo.append(GraspCandidate(T_base_tcp=Tg, score=0.55 - 0.01 * j, width_m=0.04, source="geometric_solid"))
    plans_h, st_h = plan_6dof_grasps(
        many_cgn + few_geo,
        np.zeros((0, 3)),
        R_ref=T_down,
        embodiment=spec,
        max_ik_candidates=12,
        max_plans=6,
        diverse_top_k=True,
    )
    assert st_h["nms"] == 12
    srcs_h = [str((p.meta or {}).get("source")) for p in plans_h]
    assert sum(s == "cgn" for s in srcs_h) >= 2 and sum(s != "cgn" for s in srcs_h) >= 2, srcs_h


def test_cgn_layer1_obj_seeded_fps_and_vanilla_parity(monkeypatch):
    import sys
    import torch

    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    import cgn_nvidia_torch as cgn_mod

    rng = np.random.default_rng(42)
    n_obj, n_bg, npoint = 120, 3880, 512
    # Small 6cm target part placed in front of a large 0.5m scene cube.
    obj_pts = rng.uniform(-0.03, 0.03, size=(n_obj, 3)).astype(np.float32) + np.array([0.05, -0.04, 0.02], dtype=np.float32)
    bg_pts = rng.uniform(-0.25, 0.25, size=(n_bg, 3)).astype(np.float32)
    xyz_np = np.vstack([obj_pts, bg_pts])[None, :, :]
    xyz_t = torch.from_numpy(xyz_np)

    # 1. C99 vs pure-PyTorch fallback parity with adaptive s_obj budget on n_obj_pts=120.
    s_obj_exp = min(n_obj, max(1, min(npoint // 4, max(32, int(round(npoint * (float(n_obj) / float(n_obj + n_bg)) * 2.5))))))
    assert 32 <= s_obj_exp < n_obj
    c_res = cgn_mod._c_fps_and_ball_query_multi(xyz_t, npoint, [0.02, 0.04], [16, 32], n_obj_pts=n_obj)
    if c_res is not None:
        fps_c, idx_c = c_res
        assert fps_c.shape == (1, npoint)
        # Reserved s_obj_exp seeds must all lie inside object indices 0..n_obj-1.
        obj_selected = set(fps_c[0, :s_obj_exp].tolist())
        assert len(obj_selected) == s_obj_exp
        assert obj_selected.issubset(set(range(n_obj)))
        assert len(set(fps_c[0].tolist())) == npoint
        # Ball query MUST operate over the full N=4000 scene (some neighbors >= n_obj).
        assert any(int((t >= n_obj).sum().item()) > 0 for t in idx_c)

    # Vanilla n_obj_pts=0 matches standard farthest_point_sample.
    fps_vanilla_pt = cgn_mod.farthest_point_sample(xyz_t, npoint)
    if c_res is not None:
        fps_c0, _ = cgn_mod._c_fps_and_ball_query_multi(xyz_t, npoint, [0.02, 0.04], [16, 32], n_obj_pts=0)
        assert torch.equal(fps_c0, fps_vanilla_pt)

    # 2. Pure-PyTorch fallback path inside PointNetSAMsgNvidia.
    sa = cgn_mod.PointNetSAMsgNvidia(npoint, [0.02, 0.04], [16, 32], 0, [[8, 8], [8, 8]])
    sa.eval()
    xyz_chw = xyz_t.transpose(1, 2).contiguous()
    with torch.no_grad():
        if c_res is not None:
            l1_c, _ = sa(xyz_chw, None, n_obj_pts=n_obj)
        else:
            l1_c = None
        monkeypatch.setattr(cgn_mod, "_c_fps_and_ball_query_multi", lambda *a, **kw: None)
        l1_pt, _ = sa(xyz_chw, None, n_obj_pts=n_obj)
        l1_pt_v, _ = sa(xyz_chw, None, n_obj_pts=0)

    assert l1_pt.shape == (1, 3, npoint)
    # Every reserved object seed coordinate must appear in obj_pts.
    l1_obj_xyz = l1_pt[0].transpose(0, 1)[:s_obj_exp].numpy()
    d_min = np.min(np.linalg.norm(l1_obj_xyz[:, None, :] - obj_pts[None, :, :], axis=-1), axis=1)
    assert float(np.max(d_min)) < 1e-6
    if l1_c is not None:
        assert torch.allclose(l1_c, l1_pt, atol=1e-6)
    # Vanilla l1_pt_v should NOT match object-seeded ordering.
    assert not torch.allclose(l1_pt, l1_pt_v, atol=1e-6)


def test_cgn_skips_eih_flat_clamp_and_floor_mutation_and_keeps_moderate_tilts():
    from steward.ego.graspnet_planner import GraspCandidate, plan_6dof_grasps

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    # ALOHA static_boxes should no longer include oversized 'wrist'.
    assert all(b[0] != "wrist" for b in spec.static_boxes)

    # 1. plan_6dof_grasps protects downward CGN poses with floor_clamp_z (matching gy_rua).
    R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_cgn_low = np.eye(4, dtype=np.float64)
    T_cgn_low[:3, :3] = R_down
    T_cgn_low[:3, 3] = [0.50, 0.0, 0.748]
    # floor_clamp_z=0.744 lifts downward TCP to max(0.744, 0.744-0.004+finger_z_max+0.002) = 0.778.
    plans_cgn, _ = plan_6dof_grasps(
        [GraspCandidate(T_base_tcp=T_cgn_low, score=0.6, width_m=0.04, source="cgn")],
        np.zeros((0, 3)),
        R_ref=R_down,
        floor_clamp_z=0.744,
        embodiment=spec,
    )
    assert len(plans_cgn) == 1
    expected_floor = max(0.744, 0.744 - 0.004 + float(spec.finger_z_max_m) + 0.002)
    assert plans_cgn[0].T_grasp[2, 3] == pytest.approx(expected_floor, abs=1e-6)

    # 2. Moderate-tilt CGN candidates survive NMS even when steep high-score candidates exceed max_ik_candidates.
    steep_cands = []
    mod_cands = []
    for i in range(10):
        # 80 deg steep tilt
        ang = np.radians(80.0)
        Rz = np.array([[np.cos(i * 0.4), -np.sin(i * 0.4), 0.0], [np.sin(i * 0.4), np.cos(i * 0.4), 0.0], [0.0, 0.0, 1.0]])
        app = Rz @ np.array([np.sin(ang), 0.0, -np.cos(ang)])
        x_ax = Rz @ np.array([0.0, 1.0, 0.0])
        y_ax = np.cross(app, x_ax)
        R_s = np.column_stack([x_ax, y_ax, app])
        Ts = np.eye(4)
        Ts[:3, :3] = R_s
        Ts[:3, 3] = [0.50 + 0.02 * i, 0.0, 0.85]
        steep_cands.append(GraspCandidate(T_base_tcp=Ts, score=0.95, width_m=0.03, source="cgn"))
    for j in range(6):
        ang = np.radians(20.0)
        app = np.array([np.sin(ang), 0.0, -np.cos(ang)])
        x_ax = np.array([0.0, 1.0, 0.0])
        y_ax = np.cross(app, x_ax)
        R_m = np.column_stack([x_ax, y_ax, app])
        Tm = np.eye(4)
        Tm[:3, :3] = R_m
        Tm[:3, 3] = [0.50 + 0.03 * j, 0.05, 0.85]
        mod_cands.append(GraspCandidate(T_base_tcp=Tm, score=0.30, width_m=0.03, source="cgn"))

    plans_mix, st_mix = plan_6dof_grasps(
        steep_cands + mod_cands,
        np.zeros((0, 3)),
        R_ref=R_down,
        embodiment=spec,
        max_ik_candidates=8,
        max_plans=8,
    )
    assert st_mix["nms"] == 8
    assert any(float(gp.T_grasp[2, 2]) <= -0.57 for gp in plans_mix)

    # 3. Runtime pick() with CGN plan skips _refine_grasp_with_wrist and is_flat_top Z overwrite.
    st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08, "grasp_cmd": None}
    st["T"][:3, :3] = R_down
    st["T"][:3, 3] = [0.50, 0.0, 0.98]
    T_cgn_flat = np.eye(4, dtype=np.float64)
    T_cgn_flat[:3, :3] = R_down
    T_cgn_flat[:3, 3] = [0.50, 0.0, 0.760]

    class _OnlyCGN:
        def propose(self, *a, **kw):
            return [GraspCandidate(T_base_tcp=T_cgn_flat, score=0.45, width_m=0.025, source="cgn")]

    class _RecPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.090
        min_hold_gap_m = 0.006
        active_arm = "left"

        def odometry(self):
            return None

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5] * 2}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    c_res.append({"reachable": float(T_c[0, 3]) < 1.0})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.025 if st["holding"] else 0.085
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["grasp_cmd"] = T_tgt.copy()
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.090, arm=None):
            return st["gap"]

    rt = GraspNetRuntime(_RecPort(), None, _OnlyCGN(), embodiment=spec, enable_dual_view=True, wrist_camera="left_camera")
    rt.T_base_cam_cv = np.eye(4, dtype=np.float64)
    rt.last_rgb = np.zeros((320, 320, 3), dtype=np.uint8)
    eih_called = {"n": 0}

    def _boom_eih(*a, **kw):
        eih_called["n"] += 1
        raise AssertionError("_refine_grasp_with_wrist must not run on CGN plans")

    rt._refine_grasp_with_wrist = _boom_eih
    bx, by, bz = np.meshgrid(np.linspace(0.47, 0.53, 4), np.linspace(-0.03, 0.03, 4), np.linspace(0.750, 0.772, 3))
    obj_pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
    rt.scene_pts_base = obj_pts.copy()
    rt.objects = {
        1: TrackedObj(
            id=1,
            label="flat block",
            score=0.9,
            center=np.array([0.50, 0.0, 0.761]),
            size=np.array([0.06, 0.06, 0.022]),
            top_z=0.772,
            bottom_z=0.750,
            pts_base=obj_pts,
            mask=np.zeros((320, 320), dtype=bool),
            box_xyxy=(140, 140, 180, 180),
        )
    }
    res = rt.pick(1, lift=False)
    assert res["ok"] is True, res
    assert eih_called["n"] == 0
    assert res["attempts"][0]["source"] == "cgn"
    assert res["attempts"][0]["eih_delta_mm"] == 0.0
    expected_flat_floor = max(0.754, 0.754 - 0.004 + float(spec.finger_z_max_m) + 0.002)
    assert st["grasp_cmd"][2, 3] == pytest.approx(max(0.760 + float(spec.pinch_center_z_m), expected_flat_floor), abs=1e-6)


def test_shoulder_friendly_priority_parent_seed_and_vlm_grasp_selection(tmp_path: Path):
    from steward.ego.graspnet_planner import GraspCandidate, plan_6dof_grasps

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

    # 1. shoulder_xy=(0.0, 0.30) prioritizes forward/side approach over backward app_x < -0.35.
    T_back = np.eye(4)
    app_b = np.array([-0.85, -0.30, -0.43])
    app_b /= np.linalg.norm(app_b)
    x_b = np.array([0.0, 1.0, 0.0]) - float(np.dot([0.0, 1.0, 0.0], app_b)) * app_b
    x_b /= np.linalg.norm(x_b)
    T_back[:3, :3] = np.column_stack([x_b, np.cross(app_b, x_b), app_b])
    T_back[:3, 3] = [0.58, 0.12, 0.82]

    T_fwd = np.eye(4)
    app_f = np.array([0.65, -0.45, -0.60])
    app_f /= np.linalg.norm(app_f)
    x_f = np.array([0.0, 1.0, 0.0]) - float(np.dot([0.0, 1.0, 0.0], app_f)) * app_f
    x_f /= np.linalg.norm(x_f)
    T_fwd[:3, :3] = np.column_stack([x_f, np.cross(app_f, x_f), app_f])
    T_fwd[:3, 3] = [0.58, 0.10, 0.82]

    plans_sh, st_sh = plan_6dof_grasps(
        [
            GraspCandidate(T_base_tcp=T_back, score=0.90, width_m=0.03, source="cgn"),
            GraspCandidate(T_base_tcp=T_fwd, score=0.35, width_m=0.03, source="cgn"),
        ],
        np.zeros((0, 3)),
        R_ref=R_down,
        embodiment=spec,
        max_ik_candidates=1,
        max_plans=1,
        shoulder_xy=(0.0, 0.30),
    )
    assert st_sh["nms"] == 1
    assert len(plans_sh) == 1
    assert float(plans_sh[0].T_grasp[0, 2]) > 0.0, plans_sh[0].T_grasp[:3, 2]

    # 2. _extract_cgn_seed_cloud expands a small <14cm handle to parent foreground cluster,
    #    and vlm_grasp_fn promotes candidate [2] while saving *_candidates_*.png.
    T_c1 = np.eye(4)
    T_c1[:3, :3] = R_down
    T_c1[:3, 3] = [0.58, 0.12, 0.82]
    T_c2 = np.eye(4)
    T_c2[:3, :3] = R_down
    T_c2[:3, 3] = [0.58, 0.06, 0.82]
    seen_seed = {"shape": None}
    st = {"T": np.eye(4), "holding": False, "gap": 0.08, "first_grasp": None}
    st["T"][:3, :3] = R_down
    st["T"][:3, 3] = [0.55, 0.12, 0.98]

    class _TwoCGN:
        def propose(self, scene, obj, T_bc, **kw):
            s = kw.get("seed_pts_cam")
            seen_seed["shape"] = None if s is None else s.shape
            return [
                GraspCandidate(T_base_tcp=T_c1, score=0.70, width_m=0.03, source="cgn"),
                GraspCandidate(T_base_tcp=T_c2, score=0.45, width_m=0.03, source="cgn"),
            ]

    class _SimplePort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.090
        min_hold_gap_m = 0.006
        active_arm = "left"

        def odometry(self):
            return None

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5] * 2}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    c_res.append({"reachable": float(T_c[0, 3]) < 1.0})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.030 if st["holding"] else 0.085
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            if st["first_grasp"] is None:
                st["first_grasp"] = T_tgt.copy()
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.090, arm=None):
            return st["gap"]

    vis_dir = tmp_path / "grasp_vis"
    vlm_calls = []

    def _pick_two(img, lang, lbl, arm, k):
        vlm_calls.append((img.shape, lbl, arm, k))
        return 2

    T_bc = np.array([[0.0, -0.8, 0.6, 0.2], [-1.0, 0.0, 0.0, 0.0], [0.0, -0.6, -0.8, 1.35], [0.0, 0.0, 0.0, 1.0]])
    rt = GraspNetRuntime(
        _SimplePort(),
        None,
        _TwoCGN(),
        embodiment=spec,
        enable_dual_view=False,
        vlm_grasp_fn=_pick_two,
        task_instruction="lift the pot",
        grasp_vis_dir=vis_dir,
    )
    rt.T_base_cam_cv = T_bc
    rt.last_rgb = np.full((240, 320, 3), 230, dtype=np.uint8)
    hx, hy, hz = np.meshgrid(np.linspace(0.55, 0.61, 4), np.linspace(0.09, 0.14, 4), np.linspace(0.80, 0.84, 3))
    handle_pts = np.column_stack([hx.ravel(), hy.ravel(), hz.ravel()])
    px, py, pz = np.meshgrid(np.linspace(0.50, 0.70, 6), np.linspace(-0.10, 0.10, 6), np.linspace(0.76, 0.85, 5))
    pot_pts = np.column_stack([px.ravel(), py.ravel(), pz.ravel()])
    rt.scene_pts_base = np.vstack([handle_pts, pot_pts])
    rt.objects = {
        1: TrackedObj(
            id=1,
            label="pot handle",
            score=0.9,
            center=handle_pts.mean(0),
            size=np.ptp(handle_pts, axis=0),
            top_z=0.84,
            bottom_z=0.80,
            pts_base=handle_pts,
            mask=np.zeros((240, 320), dtype=bool),
            box_xyxy=(100, 100, 140, 140),
        )
    }

    res = rt.pick(1, lift=False)
    assert res["ok"] is True, res
    assert seen_seed["shape"] is not None and seen_seed["shape"][0] >= 150
    assert len(vlm_calls) == 1 and vlm_calls[0][3] >= 2
    assert res["stats"]["vlm_grasp_choice"] == 2
    y_chosen = float(st["first_grasp"][1, 3])
    assert list(vis_dir.glob("*_candidates_left.png"))

    # Fallback when vlm_grasp_fn returns None picks score-order candidate [1] cleanly.
    rt._clear_active_held_state()
    rt.port.set_gripper("open")
    st["first_grasp"] = None
    rt.vlm_grasp_fn = lambda *a: None
    res2 = rt.pick(1, lift=False)
    assert res2["ok"] is True, res2
    assert "vlm_grasp_choice" not in res2["stats"]
    assert float(st["first_grasp"][1, 3]) != pytest.approx(y_chosen, abs=1e-4)

    # Raw primary-camera cloud (pri_scene_pts_cv) is preferred over voxelized scene_pts_cv for CGN.
    seen_scene_n = {"n": -1}

    class _SpyCGN:
        def propose(self, scene, obj, T_bc, **kw):
            seen_scene_n["n"] = int(len(scene))
            return [GraspCandidate(T_base_tcp=T_c1, score=0.55, width_m=0.03, source="cgn")]

    rt.graspnet = _SpyCGN()
    raw_pri = np.vstack([handle_pts, pot_pts, np.random.default_rng(1).uniform([0.4, -0.2, 0.75], [0.8, 0.2, 0.90], size=(240, 3))])
    rt.pri_scene_pts_base = raw_pri
    rt.pri_scene_pts_cv = (raw_pri - T_bc[:3, 3]) @ T_bc[:3, :3]
    rt.pri_scene_pts_cv = rt.pri_scene_pts_cv[rt.pri_scene_pts_cv[:, 2] > 0.05]
    expected_n = int(len(rt.pri_scene_pts_cv))
    assert expected_n >= 200
    rt.scene_pts_cv = rt.pri_scene_pts_cv[:50]  # smaller voxelized cloud
    rt._clear_active_held_state()
    rt.port.set_gripper("open")
    res3 = rt.pick(1, lift=False)
    assert res3["ok"] is True, res3
    assert seen_scene_n["n"] == expected_n
    assert res3["stats"]["cgn_scene_pts"] == expected_n
    assert res3["stats"]["cgn_seed_pts"] >= 150


def test_seed_cloud_uniform_sampling_and_small_part_no_wrist_contamination():
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    rt = GraspNetRuntime(object(), None, None, embodiment=spec, enable_dual_view=True, wrist_camera="left_camera")
    rt.objects = {}

    # 7500-point scanline-ordered parent cloud: top half y in [-0.15, 0.0], bottom half y in [0.0, 0.15].
    rng = np.random.default_rng(123)
    top_half = np.column_stack([rng.uniform(0.48, 0.68, 3750), rng.uniform(-0.15, 0.0, 3750), rng.uniform(0.76, 0.85, 3750)])
    bot_half = np.column_stack([rng.uniform(0.48, 0.68, 3750), rng.uniform(0.0, 0.15, 3750), rng.uniform(0.76, 0.85, 3750)])
    parent_cloud = np.vstack([top_half, bot_half])
    # Handle sits at bottom half (y ~ +0.13) with 60 points (<14cm part).
    handle_pts = np.column_stack([rng.uniform(0.55, 0.61, 60), rng.uniform(0.11, 0.15, 60), rng.uniform(0.80, 0.83, 60)])
    rt.pri_scene_pts_base = parent_cloud
    rt.scene_pts_base = parent_cloud
    obj = TrackedObj(
        id=1,
        label="pot handle",
        score=0.9,
        center=handle_pts.mean(0),
        size=np.ptp(handle_pts, axis=0),
        top_z=float(handle_pts[:, 2].max()),
        bottom_z=float(handle_pts[:, 2].min()),
        pts_base=handle_pts,
        mask=np.zeros((240, 320), dtype=bool),
        box_xyxy=(100, 100, 140, 140),
    )

    # 1. _extract_cgn_seed_cloud must preserve both top and bottom halves (NOT truncate to [:4000]!).
    seed = rt._extract_cgn_seed_cloud(obj, handle_pts, support_z=0.74)
    assert seed is not None and seed.shape[0] == 4000
    assert int(np.sum(seed[:, 1] > 0.05)) >= 500
    assert int(np.sum(seed[:, 1] < -0.05)) >= 500

    # 2. _augment_with_wrist_view must NOT call capture_raw or pull adjacent points for well-observed small parts.
    rt.capture_raw = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not augment <14cm part with >=40 pts"))
    aug = rt._augment_with_wrist_view(obj)
    assert aug is handle_pts


def test_pick_no_lift_eih_vlm_thin_handle_not_overridden():
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08}
    st["T"][:3, :3] = R_down
    st["T"][:3, 3] = [0.50, 0.0, 0.96]

    class _OneCGN:
        def propose(self, *a, **kw):
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R_down
            T[:3, 3] = [0.50, 0.0, 0.80]
            return [GraspCandidate(T_base_tcp=T, score=0.40, width_m=0.015, source="cgn")]

    class _ThinHandlePort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.090
        min_hold_gap_m = 0.006
        active_arm = "left"

        def __init__(self, close_gap: float):
            self._close_gap = close_gap

        def odometry(self):
            return None

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5] * 2}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    c_res.append({"reachable": float(T_c[0, 3]) < 1.0})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = self._close_gap if st["holding"] else 0.085
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.090, arm=None):
            return st["gap"]

    bx, by, bz = np.meshgrid(np.linspace(0.48, 0.52, 4), np.linspace(-0.02, 0.02, 4), np.linspace(0.78, 0.82, 3))
    pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])

    # gap=0.004m (< min_hold_gap_m=0.006, >= hold_flush_gap_m=0.002) with eih_vlm=True MUST stay holding.
    rt_ok = GraspNetRuntime(_ThinHandlePort(0.004), None, _OneCGN(), embodiment=spec, enable_dual_view=False)
    rt_ok.T_base_cam_cv = np.eye(4)
    rt_ok.last_rgb = np.zeros((320, 320, 3), dtype=np.uint8)
    rt_ok.scene_pts_base = pts.copy()
    rt_ok.verify_holding = lambda **kw: (True, "eih_vlm")
    rt_ok.objects = {
        1: TrackedObj(
            id=1, label="pot handle", score=0.9, center=pts.mean(0), size=np.ptp(pts, axis=0),
            top_z=0.82, bottom_z=0.78, pts_base=pts, mask=np.zeros((320, 320), dtype=bool), box_xyxy=(100, 100, 140, 140),
        )
    }
    res_ok = rt_ok.pick(1, lift=False)
    assert res_ok["ok"] is True, res_ok
    assert res_ok["attempts"][0]["holding"] is True
    assert res_ok["attempts"][0]["hold_src"] == "eih_vlm"

    # gap=0.0005m (< hold_flush_gap_m=0.002, closed flush on air) MUST still override to gap_flush_no_lift.
    rt_fl = GraspNetRuntime(_ThinHandlePort(0.0005), None, _OneCGN(), embodiment=spec, enable_dual_view=False)
    rt_fl.T_base_cam_cv = np.eye(4)
    rt_fl.last_rgb = np.zeros((320, 320, 3), dtype=np.uint8)
    rt_fl.scene_pts_base = pts.copy()
    rt_fl.verify_holding = lambda **kw: (True, "eih_vlm")
    rt_fl.objects = rt_ok.objects
    res_fl = rt_fl.pick(1, lift=False)
    assert res_fl["ok"] is False, res_fl
    assert res_fl["attempts"][0]["holding"] is False
    assert res_fl["attempts"][0]["hold_src"] == "gap_flush_no_lift"


def test_pick_keeps_mid_score_cgn_candidates():
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08}
    st["T"][:3, :3] = R_down
    st["T"][:3, 3] = [0.50, 0.0, 0.96]

    class _MidScoreCGN:
        def propose(self, *a, **kw):
            T_lo = np.eye(4, dtype=np.float64)
            T_lo[:3, :3] = R_down
            T_lo[:3, 3] = [0.50, 0.0, 0.80]
            # Unreachable high-score candidate: old >=0.10 filter dropped T_lo whenever any >=0.10 existed.
            T_hi = np.eye(4, dtype=np.float64)
            T_hi[:3, :3] = R_down
            T_hi[:3, 3] = [2.50, 0.0, 0.80]
            return [
                GraspCandidate(T_base_tcp=T_hi, score=0.25, width_m=0.03, source="cgn"),
                GraspCandidate(T_base_tcp=T_lo, score=0.07, width_m=0.03, source="cgn"),
            ]

    class _OkPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.090
        min_hold_gap_m = 0.006
        active_arm = "left"

        def odometry(self):
            return None

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5] * 2}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    c_res.append({"reachable": float(T_c[0, 3]) < 1.0})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.030 if st["holding"] else 0.085
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.090, arm=None):
            return st["gap"]

    rt = GraspNetRuntime(_OkPort(), None, _MidScoreCGN(), embodiment=spec, enable_dual_view=False)
    rt.T_base_cam_cv = np.eye(4)
    rt.last_rgb = np.zeros((320, 320, 3), dtype=np.uint8)
    bx, by, bz = np.meshgrid(np.linspace(0.48, 0.52, 4), np.linspace(-0.02, 0.02, 4), np.linspace(0.76, 0.84, 4))
    pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
    rt.scene_pts_base = pts.copy()
    rt.objects = {
        1: TrackedObj(
            id=1, label="block", score=0.95, center=pts.mean(0), size=np.ptp(pts, axis=0),
            top_z=0.84, bottom_z=0.76, pts_base=pts, mask=np.zeros((320, 320), dtype=bool), box_xyxy=(140, 140, 180, 180),
        )
    }
    res = rt.pick(1, lift=False)
    assert res["ok"] is True, res
    assert res["stats"].get("hybrid") is True
    assert res["stats"].get("cgn_raw") == 2
    assert res["stats"].get("geo_raw", 0) >= 1
    # Ensure reachable mid-score CGN (0.07) is retained in the hybrid pool (even with unreachable 0.25 present).
    assert res["stats"].get("ik_ok", 0) >= 2
    assert res["attempts"][0]["score"] > 0.0


def test_pick_pca_fallback_only_runs_when_hybrid_empty():
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    R_down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08, "reject_topdown": False}
    st["T"][:3, :3] = R_down
    st["T"][:3, 3] = [0.45, 0.14, 1.00]

    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []

    class _OkPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.090
        min_hold_gap_m = 0.006
        active_arm = "left"

        def odometry(self):
            return None

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5] * 2}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    ok_r = float(T_c[0, 3]) < 1.0
                    if st["reject_topdown"]:
                        ok_r = ok_r and (float(-T_c[2, 2]) <= 0.96)
                    c_res.append({"reachable": ok_r})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.020 if st["holding"] else 0.085
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.090, arm=None):
            return st["gap"]

    T_bc = np.array([[0.0, -0.8, 0.6, 0.2], [-1.0, 0.0, 0.0, 0.0], [0.0, -0.6, -0.8, 1.35], [0.0, 0.0, 0.0, 1.0]])
    rt = GraspNetRuntime(_OkPort(), None, _EmptyCGN(), embodiment=spec, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc
    rt.last_rgb = np.full((240, 320, 3), 230, dtype=np.uint8)
    bx, by, bz = np.meshgrid(np.linspace(0.46, 0.54, 5), np.linspace(0.142, 0.158, 3), np.linspace(0.842, 0.858, 3))
    bar_pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
    rt.scene_pts_base = bar_pts.copy()
    rt.objects = {
        2: TrackedObj(
            id=2, label="pot handle", score=0.90, center=bar_pts.mean(0), size=np.ptp(bar_pts, axis=0),
            top_z=0.858, bottom_z=0.842, pts_base=bar_pts, mask=np.zeros((240, 320), dtype=bool), box_xyxy=(100, 100, 140, 140),
        )
    }
    # 1. When upright geometric_solid IS feasible, tilted PCA fallback MUST NOT trigger.
    res1 = rt.pick(2, lift=False)
    assert res1["ok"] is True, res1
    assert res1["stats"].get("hybrid") is True
    assert not res1["stats"].get("tilted_grasp_fallback"), res1["stats"]
    assert res1["attempts"][0]["source"] == "geometric_solid"

    # 2. When hybrid has zero IK-reachable plans (pure top-down rejected), tilted PCA fallback triggers cleanly.
    rt._clear_active_held_state()
    rt.port.set_gripper("open")
    st["reject_topdown"] = True
    res2 = rt.pick(2, lift=False)
    assert res2["ok"] is True, res2
    assert res2["stats"].get("tilted_grasp_fallback") is True, res2["stats"]
    assert res2["attempts"][0]["source"] == "geometric_tilted"


def test_aloha_j4_j5_limits_and_cgn_forward_cone_sweep():
    from steward.ego.graspnet_planner import plan_6dof_grasps

    emb = get_embodiment("robotwin_aloha_agilex")
    j_lo = emb.source_metadata["joint_lower_rad"]
    j_hi = emb.source_metadata["joint_upper_rad"]
    # J4/J5 relaxed to +-2.60 while J2/J3 stay >= -0.10 to prevent camera-blocking backflips.
    assert j_lo[3] == pytest.approx(-2.60) and j_hi[3] == pytest.approx(2.60)
    assert j_lo[4] == pytest.approx(-2.60) and j_hi[4] == pytest.approx(2.60)
    assert j_lo[1] >= -0.10 and j_lo[2] >= -0.10

    spec = emb.to_planner_spec()
    # Backward-leaning CGN hor prior pose (z_x = -0.65, x_ax along +Y).
    app_back = np.array([-0.65, 0.0, -0.76], dtype=np.float64)
    app_back /= np.linalg.norm(app_back)
    x_ax = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_ax = np.cross(app_back, x_ax)
    T_back = np.eye(4, dtype=np.float64)
    T_back[:3, :3] = np.column_stack([x_ax, y_ax, app_back])
    T_back[:3, 3] = [0.55, 0.0, 0.85]
    R_down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    plans, st_p = plan_6dof_grasps(
        [GraspCandidate(T_base_tcp=T_back, score=0.60, width_m=0.04, source="cgn")],
        np.zeros((0, 3)),
        R_ref=R_down,
        embodiment=spec,
        max_plans=6,
    )
    assert st_p["raw"] == 1
    assert len(plans) >= 2
    fwd_plans = [p for p in plans if float(p.T_grasp[0, 2]) > 0.20]
    assert fwd_plans, [p.T_grasp[:3, 2].tolist() for p in plans]
    for fp in fwd_plans:
        assert np.allclose(fp.T_grasp[:3, 0], x_ax, atol=1e-5)
        expected_tcp = T_back[:3, 3] - float(spec.pinch_center_z_m) * fp.T_grasp[:3, 2]
        assert np.allclose(fp.T_grasp[:3, 3], expected_tcp, atol=1e-5)


def test_dual_arm_move_shared_scale_and_skew_failure():
    from dataclasses import replace

    spec = replace(get_embodiment("robotwin_aloha_agilex").to_planner_spec(), z_ceiling_m=1.04)
    R_down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_l = np.eye(4, dtype=np.float64); T_l[:3, :3] = R_down; T_l[:3, 3] = [0.50, 0.20, 0.90]
    T_r = np.eye(4, dtype=np.float64); T_r[:3, :3] = R_down; T_r[:3, 3] = [0.50, -0.20, 0.98]
    st = {
        "left": T_l.copy(),
        "right": T_r.copy(),
        "lps": {"left": {"status": "Success", "sym_flipped": False, "reason": ""}, "right": {"status": "Success", "sym_flipped": False, "reason": ""}},
        "inject_skew": 0.0,
        "cmds": [],
    }

    class _SyncPort:
        _trajectory_mode = True
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.090
        min_hold_gap_m = 0.006
        active_arm = "left"

        def odometry(self):
            return None

        def proprioception(self):
            return {
                "arms": {
                    "left": {"tcp_root": st["left"].tolist(), "gripper_val": 0.0, "finger_qpos": [0.015, 0.015]},
                    "right": {"tcp_root": st["right"].tolist(), "gripper_val": 0.0, "finger_qpos": [0.015, 0.015]},
                },
                "gripper": {"state": "closed", "fingerQpos": [0.015, 0.015]},
                "last_plan_status": {s: dict(v) for s, v in st["lps"].items()},
            }

        def ik_check(self, chains, arm="left", **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def command(self, cmd):
            st["cmds"].append(cmd)
            arms = cmd.get("arms", {})
            if "left" in arms:
                st["left"] = np.asarray(arms["left"]["tcp"], dtype=np.float64)
            if "right" in arms:
                st["right"] = np.asarray(arms["right"]["tcp"], dtype=np.float64)
                st["right"][2, 3] -= float(st["inject_skew"])
            return {"ok": True}

        def step(self, seconds=0.05):
            return seconds

    rt = GraspNetRuntime(_SyncPort(), None, None, embodiment=spec, enable_dual_view=False)
    # 1. Right arm starts 0.06m below z_ceiling (1.04); requesting dz=0.12 MUST scale BOTH arms to +0.06m (0 Z-skew!).
    res = rt.dual_arm_move(dz_m=0.12)
    assert res["ok"] is True, res
    assert res["scale"] == pytest.approx(0.5, abs=0.01)
    assert res["z_skew_m"] == pytest.approx(0.0, abs=1e-4)
    assert st["left"][2, 3] == pytest.approx(0.96, abs=1e-3)
    assert st["right"][2, 3] == pytest.approx(1.04, abs=1e-3)

    # 2. If post-step actual z_skew > 0.04m, dual_arm_move MUST return ok=False.
    st["left"] = T_l.copy(); st["right"] = T_r.copy()
    st["inject_skew"] = 0.08
    res_sk = rt.dual_arm_move(dz_m=0.05)
    assert res_sk["ok"] is False and "skew" in res_sk["message"].lower(), res_sk

    # 3. If last_plan_status reports Fail, dual_arm_move MUST return ok=False immediately.
    st["inject_skew"] = 0.0
    st["left"] = T_l.copy(); st["right"] = T_r.copy()
    st["lps"]["right"] = {"status": "Fail", "sym_flipped": False, "reason": "substep_unreachable"}
    res_fl = rt.dual_arm_move(dz_m=0.05)
    assert res_fl["ok"] is False and "ik plan failed" in res_fl["message"].lower(), res_fl


def test_move_tcp_6dof_sym_flipped_and_ik_fail_abort():
    from steward.ego.graspnet_runtime import Direct6DoFPort

    port = Direct6DoFPort("http://127.0.0.1:0")
    port._trajectory_mode = True
    port.active_arm = "left"
    R_down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    R_flip = R_down @ np.diag([-1.0, -1.0, 1.0])
    T_tgt = np.eye(4, dtype=np.float64); T_tgt[:3, :3] = R_down; T_tgt[:3, 3] = [0.55, 0.15, 0.85]
    T_flipped = T_tgt.copy(); T_flipped[:3, :3] = R_flip
    st = {"T": T_flipped.copy(), "lps": {"status": "Success", "sym_flipped": True, "reason": ""}, "cmds": 0}

    port.command = lambda cmd: (st.__setitem__("cmds", st["cmds"] + 1) or {"ok": True})
    port.step = lambda *a, **kw: 0.05
    port.tcp_pose = lambda *a, **kw: st["T"].copy()
    port.proprioception = lambda: {
        "arms": {"left": {"tcp_root": st["T"].tolist()}},
        "last_plan_status": {"left": dict(st["lps"])},
    }

    # 1. 180 deg Z-flip with sym_flipped=True is treated as reached (da ~ 0 deg).
    ok1, _ = port.move_tcp_6dof(T_tgt, tol_pos=0.015, tol_rot_rad=0.15)
    assert ok1 is True and port.last_move_info["sym_flipped"] is True and port.last_move_info["da_deg"] < 1.0

    # 2. IK Fail in last_plan_status returns False immediately and aborts move_path_6dof early.
    st["lps"] = {"status": "Fail", "sym_flipped": False, "reason": "branch_jump_exceeded"}
    st["cmds"] = 0
    ok_path = port.move_path_6dof([T_tgt, T_tgt, T_tgt])
    assert ok_path is False and st["cmds"] == 1
    assert port.last_move_info["reason"] == "branch_jump_exceeded"


def test_is_arm_knotted_aloha_home_and_active_arm_filter():
    from steward.ego.graspnet_runtime import GraspNetRuntime

    profile = get_embodiment("robotwin_aloha_agilex")
    spec = profile.to_planner_spec()
    j_lo = profile.source_metadata["joint_lower_rad"]
    j_hi = profile.source_metadata["joint_upper_rad"]
    limits = {}
    init_q = {}
    for side in ("left", "right"):
        for k in range(6):
            jn = f"{side}_joint{k+1}"
            limits[jn] = (float(j_lo[k]), float(j_hi[k]))
            init_q[jn] = 0.0

    class _DummyPort:
        _trajectory_mode = True
        step_dt_s = 0.05
        active_arm = "left"

        def odometry(self):
            return None

        def proprioception(self):
            return {"joints": dict(init_q)}

    rt = GraspNetRuntime(_DummyPort(), None, None, embodiment=spec, enable_dual_view=False)
    rt._joint_limits = limits
    rt._initial_joints = dict(init_q)
    # 1. Resting ALOHA at home (J2=J3=0 are <5% from -0.10 lower bound) MUST NOT be flagged knotted.
    knotted_home, _ = rt._is_arm_knotted()
    assert knotted_home is False

    # 2. If only the INACTIVE right arm is driven near limits, active left arm MUST remain unknotted.
    q_right_knotted = dict(init_q)
    q_right_knotted.update({"right_joint1": 2.55, "right_joint2": 2.95, "right_joint3": 2.85, "right_joint4": 2.55})
    assert rt._is_arm_knotted({"joints": q_right_knotted})[0] is False

    # 3. If the ACTIVE left arm itself is far from home and near >=3 limits, it IS knotted.
    q_left_knotted = dict(init_q)
    q_left_knotted.update({"left_joint1": 2.55, "left_joint2": 2.95, "left_joint3": 2.85, "left_joint4": 2.55})
    assert rt._is_arm_knotted({"joints": q_left_knotted})[0] is True


def test_verify_holding_skip_gap_wide_delegates_to_vlm():
    from steward.ego.graspnet_runtime import GraspNetRuntime

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    class _WideGapPort:
        _trajectory_mode = True
        step_dt_s = 0.05
        active_arm = "left"

        def odometry(self):
            return None

        def proprioception(self):
            return {
                "arms": {"left": {"gripper_val": 0.0, "finger_qpos": [0.018, 0.018]}},
                "gripper": {"state": "closed", "val": 0.0, "fingerQpos": [0.018, 0.018]},
            }

        def finger_gap(self, prop, mode="opening_sum", max_width_m=0.09, arm=None):
            return 0.036

    vlm_calls = []

    def _fake_vlm(w_rgb, p_rgb, label):
        vlm_calls.append(label)
        return False

    rt = GraspNetRuntime(
        _WideGapPort(),
        None,
        None,
        embodiment=spec,
        enable_dual_view=True,
        vlm_hold_fn=_fake_vlm,
    )
    rt._has_wrist_held_points = lambda: None
    rt.capture_raw = lambda cam=None, kin=None: {"rgb": np.zeros((32, 32, 3), dtype=np.uint8)}
    # Default behavior keeps fast gap_wide shortcut (gap=0.036 >= hold_wide_gap_m).
    ok_fast, src_fast = rt.verify_holding(label="pot handle", use_vlm=True, skip_gap_wide=False)
    assert ok_fast is True and src_fast == "gap_wide" and len(vlm_calls) == 0

    # Overshoot guard (skip_gap_wide=True) bypasses gap_wide and trusts VLM verdict.
    ok_vlm, src_vlm = rt.verify_holding(label="pot handle", use_vlm=True, skip_gap_wide=True)
    assert ok_vlm is False and src_vlm == "eih_vlm" and vlm_calls == ["pot handle"]


def test_robotwin_port_gripper_two_phase_commit():
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    from robotwin_ee_port import RoboTwinEEPort

    port = RoboTwinEEPort.__new__(RoboTwinEEPort)
    port.steps, port.max_steps, port.success_step = 0, 100, None
    port.sim_t, port.dt, port.settle_steps, port.frame_dt = 0.0, 0.05, 1, 0.0
    port._img_cache = {}
    port._render_synced_step = -1
    port._pending_arms = {"left": {}, "right": {}}
    port._last_gripper_cmd = {"left": None, "right": None}
    port._last_plan_status = {k: {"status": "idle"} for k in port._pending_arms}
    port._dirty_cmd = False
    port._gripper_val = lambda side: 1.0
    calls = []
    pose = lambda: np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])
    robot = SimpleNamespace(get_left_ee_pose=pose, get_right_ee_pose=pose)
    port.env = SimpleNamespace(
        robot=robot,
        scene=SimpleNamespace(step=lambda: None),
        take_action=lambda a, action_type: calls.append(a),
    )
    port._score = port._dump = lambda: None
    port._arm_ee_pose7_world_from_tcp_base = lambda side, T: pose()
    port._select_best_sym_tcp_base = lambda arm, T, **kw: (T, False, False, "unreachable")
    port.command({"arm": "left", "tcp": np.eye(4).tolist(), "gripper": "close"})
    assert port._last_gripper_cmd["left"] is None
    port.wait_until(None, 0.05, 1)
    assert not calls and port._last_gripper_cmd["left"] is None
    port.command({"arm": "right", "gripper": "open"})
    port.wait_until(None, 0.05, 1)
    assert calls[-1][7] == 1.0 and port._last_gripper_cmd["right"] == 1.0


def test_rank_bimanual_grasp_pairs_prefers_symmetric_height_and_width():
    from steward.ego.graspnet_planner import GraspPlan, rank_bimanual_grasp_pairs

    def _plan(pos, width, score, y_dir):
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = pos
        T[:3, 2] = [0.0, y_dir, -1.0]
        T[:3, 2] /= np.linalg.norm(T[:3, 2])
        Tp = T.copy()
        Tp[:3, 3] -= 0.08 * T[:3, 2]
        return GraspPlan(T_pre=Tp, T_grasp=T, T_lift=Tp, score=score, width_m=width, clearance_m=0.02, ik_ok=True, meta={"source": "cgn"})

    l_sym = _plan([0.55, 0.14, 0.88], 0.012, 0.48, -0.5)
    l_asym = _plan([0.55, 0.14, 0.843], 0.065, 0.50, -0.5)  # 3.7cm lower, 5.6cm wider
    l_cross = _plan([0.55, -0.14, 0.88], 0.012, 0.99, -0.5)  # wrong side (y_l < y_r)
    r_sym = _plan([0.55, -0.14, 0.88], 0.009, 0.52, 0.5)

    ranked = rank_bimanual_grasp_pairs([l_asym, l_cross, l_sym], [r_sym], max_pairs=6)
    assert len(ranked) == 2  # l_cross filtered out
    best_score, best_l, best_r, best_meta = ranked[0]
    assert best_l is l_sym and best_r is r_sym
    assert best_score > ranked[1][0]
    assert best_meta["dz_m"] == 0.0 and abs(best_meta["dw_m"] - 0.003) < 1e-4


def test_bimanual_pick_sync_flow_test_lift_and_recovery():
    from steward.ego.graspnet_planner import GraspPlan
    from steward.ego.graspnet_runtime import GraspNetRuntime, TrackedObj

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _mk_plan(pos, w):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        T[:3, 3] = pos
        Tp = T.copy()
        Tp[2, 3] += 0.08
        return GraspPlan(T_pre=Tp, T_grasp=T, T_lift=Tp, score=0.55, width_m=w, clearance_m=0.02, ik_ok=True, meta={"source": "cgn"})

    def _run_case(slip_on_first_test_lift: bool):
        Tl0 = np.eye(4); Tl0[:3, 3] = [0.50, 0.20, 0.96]
        Tr0 = np.eye(4); Tr0[:3, 3] = [0.50, -0.20, 0.96]
        st = {
            "left": Tl0.copy(),
            "right": Tr0.copy(),
            "g_left": 1.0,
            "g_right": 1.0,
            "gap_l": 0.09,
            "gap_r": 0.09,
            "cmds": [],
            "ik_calls": [],
            "test_lift_count": 0,
        }

        class _BiPort:
            _trajectory_mode = True
            step_dt_s = 0.05
            orientation_controllable = True
            finger_qpos_mode = "opening_sum"
            max_width_m = 0.090
            min_hold_gap_m = 0.006
            active_arm = "left"

            def odometry(self):
                return None

            def proprioception(self):
                return {
                    "arms": {
                        "left": {"tcp_root": st["left"].tolist(), "gripper_val": st["g_left"]},
                        "right": {"tcp_root": st["right"].tolist(), "gripper_val": st["g_right"]},
                    },
                    "gripper": {"state": "closed" if st["g_left"] <= 0.5 else "open", "val": st["g_left"]},
                    "last_plan_status": {
                        "left": {"status": "Success", "sym_flipped": False, "reason": ""},
                        "right": {"status": "Success", "sym_flipped": False, "reason": ""},
                    },
                }

            def finger_gap(self, prop, mode="opening_sum", max_width_m=0.09, arm=None):
                return st["gap_l"] if arm == "left" else st["gap_r"]

            def gripper_state(self, prop, arm=None):
                gv = st["g_left"] if arm == "left" else st["g_right"]
                return "closed" if gv <= 0.5 else "open"

            def ik_check(self, chains, **kw):
                st["ik_calls"].append(kw)
                return {"results": [[{"reachable": True} for _ in chains[0]]]}

            def command(self, cmd):
                st["cmds"].append(cmd)
                for side, sub in (cmd.get("arms") or {}).items():
                    prev_z = float(st[side][2, 3])
                    if "tcp" in sub:
                        st[side] = np.asarray(sub["tcp"], dtype=np.float64).copy()
                    if "gripper" in sub:
                        if sub["gripper"] == "close":
                            st[f"g_{side}"] = 0.0
                            st[f"gap_{'l' if side == 'left' else 'r'}"] = 0.012
                        else:
                            st[f"g_{side}"] = 1.0
                            st[f"gap_{'l' if side == 'left' else 'r'}"] = 0.090
                    if slip_on_first_test_lift and side == "left" and float(st[side][2, 3]) > prev_z + 0.015 and prev_z < 0.90:
                        st["test_lift_count"] += 1
                        if st["test_lift_count"] == 1:
                            st["gap_l"] = 0.0  # simulate slip during first test-lift!

            def step(self, seconds=0.05):
                return seconds

        rt = GraspNetRuntime(_BiPort(), None, None, embodiment=spec, enable_dual_view=False)
        pts_l = np.tile(np.array([0.55, 0.14, 0.88]), (20, 1))
        pts_r = np.tile(np.array([0.55, -0.14, 0.88]), (20, 1))
        rt.objects = {
            1: TrackedObj(id=1, label="left handle", score=0.9, center=np.array([0.55, 0.14, 0.88]), size=np.array([0.04, 0.04, 0.04]), top_z=0.90, bottom_z=0.86, pts_base=pts_l, mask=np.ones((10, 10), bool), box_xyxy=(0, 0, 10, 10)),
            2: TrackedObj(id=2, label="right handle", score=0.9, center=np.array([0.55, -0.14, 0.88]), size=np.array([0.04, 0.04, 0.04]), top_z=0.90, bottom_z=0.86, pts_base=pts_r, mask=np.ones((10, 10), bool), box_xyxy=(0, 0, 10, 10)),
        }
        p_l1 = _mk_plan([0.55, 0.14, 0.88], 0.012)
        p_l2 = _mk_plan([0.56, 0.15, 0.88], 0.012)
        p_r1 = _mk_plan([0.55, -0.14, 0.88], 0.012)
        rt._plan_arm_grasps_for_bimanual = lambda obj, pts, arm, max_plans=8: (
            ([p_l1, p_l2] if arm == "left" else [p_r1]), {}, np.zeros((0, 3))
        )
        rt.verify_holding = lambda label="", use_vlm=True, skip_gap_wide=False: (
            (st["gap_l"] if rt.active_arm == "left" else st["gap_r"]) >= 0.008,
            "mock_hold",
        )
        res = rt.bimanual_pick(2, 1, lift_dz_m=0.14, test_lift_dz_m=0.025)  # intentionally reversed IDs to check auto-swap
        return res, rt, st

    # 1. Happy path: auto-swaps IDs, uses strict dual-arm IK flags, runs 2.5cm test-lift + full lift, populates both _arm_held.
    res_ok, rt_ok, st_ok = _run_case(slip_on_first_test_lift=False)
    assert res_ok["ok"] is True, res_ok
    assert res_ok["left_target_id"] == 1 and res_ok["right_target_id"] == 2
    assert res_ok["test_lift_dz_m"] >= 0.020
    assert rt_ok._arm_held["left"]["held_id"] == 1
    assert rt_ok._arm_held["right"]["held_id"] == 2
    assert all(kw.get("strict_path") is True and kw.get("allow_single_shot") is False and kw.get("skip_sym_fallback") is True for kw in st_ok["ik_calls"])

    # 2. Recovery path: slip on first test-lift lowers, opens, retreats, and succeeds on pair #2.
    res_rec, rt_rec, _ = _run_case(slip_on_first_test_lift=True)
    assert res_rec["ok"] is True, res_rec
    assert len(res_rec["attempts"]) == 2
    assert res_rec["attempts"][0]["stage"] == "test_lift"
    assert res_rec["attempts"][1]["stage"] == "done"
    assert rt_rec._arm_held["left"]["held_id"] == 1 and rt_rec._arm_held["right"]["held_id"] == 2


def test_bimanual_pick_edge_cases_occupied_crossed_yaw_slip_open_limited():
    from steward.ego.graspnet_planner import GraspPlan, rank_bimanual_grasp_pairs
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, TrackedObj

    names = ("left", "right")
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _pose(y, z):
        t = np.diag([1.0, -1.0, -1.0, 1.0])
        t[:3, 3] = [0.55, y, z]
        return t

    def _mk_plan(t, pre):
        return GraspPlan(T_pre=pre, T_grasp=t, T_lift=pre, score=0.6, width_m=0.025, clearance_m=0.02, ik_ok=True, meta={"source": "geo"})

    # 1. Crossed/converging T_pre paths rejected even when grasp endpoints are 12cm apart.
    cross_plans = []
    for sign in (1, -1):
        t = _pose(sign * 0.06, 0.88)
        t[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -0.8, 0.6 * sign], [0.0, -0.6 * sign, -0.8]])
        pre = t.copy()
        pre[:3, 3] -= 0.10 * t[:3, 2]
        cross_plans.append(_mk_plan(t, pre))
    assert not rank_bimanual_grasp_pairs([cross_plans[0]], [cross_plans[1]])

    class _EdgePort:
        _trajectory_mode = True
        active_arm = "left"
        step_dt_s = 0.05
        orientation_controllable = True
        finger_gap = staticmethod(Direct6DoFPort.finger_gap)
        gripper_state = staticmethod(Direct6DoFPort.gripper_state)

        def __init__(self, mode):
            self.mode = mode
            self.arms = {
                s: {"tcp_root": _pose(y, 0.96), "gripper_closed_cmd": False, "gripper_width_m": 0.09}
                for s, y in zip(names, (0.14, -0.14))
            }
            self.cmds = []

        def odometry(self):
            return None

        def step(self, *a, **kw):
            pass

        def proprioception(self):
            return {"arms": self.arms, "last_plan_status": {s: {"status": "Success"} for s in names}}

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": (self.mode != "limited" or t[2][3] <= 0.995)} for t in chains[0]]]}

        def command(self, cmd):
            self.cmds.append(cmd)
            for s, u in cmd["arms"].items():
                a = self.arms[s]
                if "tcp" in u:
                    t = np.array(u["tcp"], dtype=np.float64)
                    if self.mode == "yaw" and abs(t[2, 3] - 0.88) < 1e-4:
                        t[:3, :3] = t[:3, :3] @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
                    a["tcp_root"] = t
                    if t[2, 3] > 0.99 and s == "right":
                        if self.mode == "open":
                            a.update(gripper_closed_cmd=False, gripper_width_m=0.09)
                        if self.mode == "slip":
                            a.update(gripper_closed_cmd=True, gripper_width_m=0.0)
                if "gripper" in u:
                    closed = u["gripper"] == "close"
                    a.update(gripper_closed_cmd=closed, gripper_width_m=0.025 if closed else 0.09)

    def _run(mode):
        port = _EdgePort(mode)
        rt = GraspNetRuntime(port, None, None, embodiment=spec, enable_dual_view=False)
        rt._plan_arm_grasps_for_bimanual = lambda obj, pts, arm, **kw: ([_mk_plan(_pose(obj.center[1], 0.88), _pose(obj.center[1], 0.96))], {}, np.empty((0, 3)))
        for i, y in enumerate((0.14, -0.14), 1):
            c = np.array([0.55, y, 0.88])
            rt.objects[i] = TrackedObj(id=i, label="handle", score=0.95, center=c, size=np.full(3, 0.04), top_z=0.90, bottom_z=0.86, pts_base=np.tile(c, (20, 1)), mask=np.ones((10, 10), bool), box_xyxy=(0, 0, 10, 10))
        if mode == "occupied":
            rt.use_arm("left")
            rt.held_id = 99
            rt.held_label = "other"
            rt._save_arm_held()
            port.arms["left"].update(gripper_closed_cmd=True, gripper_width_m=0.025)
        r = rt.bimanual_pick(1, 2, lift_dz_m=0.14)
        held = [rt._arm_held.get(s, {}).get("held_id") for s in names]
        closed_any = any(u.get("gripper") == "close" for cmd in port.cmds for u in cmd["arms"].values())
        return r, held, port.cmds, closed_any

    r_occ, h_occ, cmds_occ, _ = _run("occupied")
    assert (not r_occ["ok"]) and (not cmds_occ) and h_occ[0] == 99
    r_yaw, _, _, closed_yaw = _run("yaw")
    assert (not r_yaw["ok"]) and (not closed_yaw)
    r_slip, h_slip, _, _ = _run("slip")
    assert (not r_slip["ok"]) and h_slip == [1, None]
    r_open, h_open, _, _ = _run("open")
    assert (not r_open["ok"]) and h_open == [1, None]
    r_lim, h_lim, _, _ = _run("limited")
    assert (not r_lim["ok"]) and (r_lim["reached_requested_target"] is False) and h_lim == [1, 2]


def test_bimanual_pick_geometry_recovery_lag_and_rotation():
    from copy import deepcopy
    from steward.ego.graspnet_planner import GraspPlan
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, TrackedObj

    names = ("left", "right")
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _pose(y, z):
        t = np.diag([1.0, -1.0, -1.0, 1.0])
        t[:3, 3] = [0.55, y, z]
        return t

    def _mk_plan(t, pre):
        return GraspPlan(T_pre=pre, T_grasp=t, T_lift=pre, score=0.6, width_m=0.025, clearance_m=0.02, ik_ok=True, meta={"source": "geo"})

    class _FaultPort:
        _trajectory_mode = True
        active_arm = "left"
        step_dt_s = 0.05
        orientation_controllable = True
        finger_gap = staticmethod(Direct6DoFPort.finger_gap)
        gripper_state = staticmethod(Direct6DoFPort.gripper_state)

        def __init__(self, mode):
            self.mode = mode
            self.arms = {
                s: {"tcp_root": _pose(y, 0.96), "gripper_closed_cmd": False, "gripper_width_m": 0.09}
                for s, y in zip(names, (0.14, -0.14))
            }
            self.cmds = []
            self.rejected = False
            self.raised = False
            self.opened_high = False

        def odometry(self):
            return None

        def step(self, *a, **kw):
            pass

        def proprioception(self):
            p = {"arms": deepcopy(self.arms), "last_plan_status": {s: {"status": "Success"} for s in names}}
            if self.rejected:
                p["last_plan_status"]["left"]["status"] = "Fail"
            return p

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in chains[0]]]}

        def command(self, cmd):
            sub_l = cmd["arms"]["left"]
            if self.mode == "recovery" and self.raised:
                if sub_l.get("gripper") == "close" and "tcp" in sub_l and sub_l["tcp"][2][3] < 0.90:
                    self.rejected = True
                    self.cmds.append(cmd)
                    return
                if self.rejected and sub_l.get("gripper") == "open" and self.arms["left"]["tcp_root"][2, 3] > 0.90:
                    self.opened_high = True
            self.cmds.append(cmd)
            for s, u in cmd["arms"].items():
                a = self.arms[s]
                if "tcp" in u:
                    a["tcp_root"] = np.array(u["tcp"], dtype=np.float64)
                if "gripper" in u:
                    closed = u["gripper"] == "close"
                    a.update(gripper_closed_cmd=closed, gripper_width_m=0.025 if closed else 0.09)
            if "tcp" not in sub_l:
                return
            tr = self.arms["right"]["tcp_root"]
            if 0.90 < tr[2, 3] < 0.91 and self.mode == "recovery":
                self.raised = True
                self.arms["right"]["gripper_width_m"] = 0.0
            if tr[2, 3] > 0.99:
                if self.mode == "lag":
                    tr[2, 3] -= 0.025
                if self.mode == "rot":
                    tr[:3, :3] = tr[:3, :3] @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    def _run(mode):
        p = _FaultPort(mode)
        r = GraspNetRuntime(p, None, None, embodiment=spec, enable_dual_view=False)
        r._plan_arm_grasps_for_bimanual = lambda obj, pts, arm, **kw: ([_mk_plan(_pose(obj.center[1], 0.88), _pose(obj.center[1], 0.96))], {}, np.empty((0, 3)))
        for i, y in enumerate((0.14, -0.14), 1):
            c = np.array([0.55, y, 0.88])
            pts = c + np.array([[x, yy, z] for x in (-0.02, 0.02) for yy in (-0.02, 0.02) for z in (-0.02, 0.02)])
            r.objects[i] = TrackedObj(id=i, label="handle", score=0.95, center=c, size=np.full(3, 0.04), top_z=0.90, bottom_z=0.86, pts_base=pts, mask=np.ones((10, 10), bool), box_xyxy=(0, 0, 10, 10))
        return r.bimanual_pick(1, 2, lift_dz_m=0.14), r, p

    res_g, r_g, p_g = _run("geometry")
    assert res_g["ok"] is True
    h_l = r_g._arm_held["left"]
    t_l = p_g.arms["left"]["tcp_root"]
    c_world = t_l[:3, :3] @ h_l["held_obj_offset_tcp"] + t_l[:3, 3]
    pts_world = h_l["held_pts_tcp"] @ t_l[:3, :3].T + t_l[:3, 3]
    assert np.allclose(c_world, t_l[:3, 3]) and np.allclose(pts_world.mean(axis=0), t_l[:3, 3])
    # Also verify rigid-body rotation invariance of reconstructed center & cloud.
    R_rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t_rot = t_l.copy()
    t_rot[:3, :3] = R_rot @ t_l[:3, :3]
    assert np.allclose(t_rot[:3, :3] @ h_l["held_obj_offset_tcp"] + t_rot[:3, 3], t_rot[:3, 3])
    assert np.allclose((h_l["held_pts_tcp"] @ t_rot[:3, :3].T + t_rot[:3, 3]).mean(axis=0), t_rot[:3, 3])

    res_rec, r_rec, p_rec = _run("recovery")
    assert p_rec.rejected and (not p_rec.opened_high) and (not res_rec["ok"])
    assert res_rec["failed_stage"] == "test_lift_recovery"
    assert r_rec._arm_held["left"]["held_id"] == 1 and r_rec._arm_held["right"]["held_id"] is None

    res_lag, _, _ = _run("lag")
    assert (not res_lag["reached_requested_target"]) and (res_lag["reached_l"] is True) and (res_lag["reached_r"] is False)

    res_rot, _, _ = _run("rot")
    assert (not res_rot["ok"]) and (res_rot["holding"] is True) and (res_rot["failed_stage"] in ("lift_rotation", "lift_incomplete"))


def test_e2d5_and_val_followup_regressions():
    from copy import deepcopy
    from steward.ego.graspnet_planner import GraspPlan
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, TrackedObj

    names = ("left", "right")
    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _pose(y, z):
        t = np.diag([1.0, -1.0, -1.0, 1.0])
        t[:3, 3] = [0.55, y, z]
        return t

    def _mk_plan(t, pre):
        return GraspPlan(T_pre=pre, T_grasp=t, T_lift=pre, score=0.6, width_m=0.025, clearance_m=0.02, ik_ok=True, meta={"source": "geo"})

    # 1. Strict per-arm finger_gap never leaks left global fingerQpos onto right arm.
    prop_missing_r = {
        "arms": {"left": {"gripper_width_m": 0.025}, "right": {"gripper_closed_cmd": True}},
        "gripper": {"state": "closed", "fingerQpos": [0.0125, -0.0125]},
    }
    assert np.isnan(Direct6DoFPort.finger_gap(prop_missing_r, arm="right"))
    assert Direct6DoFPort.finger_gap(prop_missing_r, arm="left") == 0.025

    class _EdgeSim:
        _trajectory_mode = True
        active_arm = "left"
        step_dt_s = 0.05
        orientation_controllable = True
        finger_gap = staticmethod(Direct6DoFPort.finger_gap)
        gripper_state = staticmethod(Direct6DoFPort.gripper_state)

        def __init__(self, mode):
            self.mode = mode
            self.arms = {s: {"tcp_root": _pose(y, 0.96), "gripper_closed_cmd": False, "gripper_width_m": 0.09} for s, y in zip(names, (0.14, -0.14))}
            self.cmds = []
            self.raised = False
            self.return_attempted = False
            self.opened_high = False

        def odometry(self):
            return None

        def step(self, *a, **kw):
            pass

        def tcp_pose(self, *a):
            return self.arms[self.active_arm]["tcp_root"].copy()

        def move_tcp_6dof(self, t, **kw):
            if self.mode == "failed_home":
                return False, False
            self.arms[self.active_arm].update(tcp_root=t.copy(), gripper_width_m=0.0)
            return True, False

        def ik_check(self, chains, **kw):
            if self.mode == "ceiling":
                raise AssertionError("unexpected IK call when workspace_limit blocks")
            return {"results": [[{"reachable": True} for _ in chains[0]]]}

        def proprioception(self):
            p = {"arms": deepcopy(self.arms), "last_plan_status": {s: {"status": "Success"} for s in names}}
            if self.mode == "missing_right_gap" and self.arms["left"]["tcp_root"][2, 3] > 0.99:
                p["arms"]["right"].pop("gripper_width_m")
                p["gripper"] = {"state": "closed", "fingerQpos": [0.0125, -0.0125]}
            return p

        def command(self, cmd):
            left = cmd["arms"]["left"]
            if self.mode == "stalled_return" and self.raised:
                if left.get("gripper") == "close" and "tcp" in left and left["tcp"][2][3] < 0.90:
                    self.return_attempted = True
                    self.cmds.append(cmd)
                    return
                if left.get("gripper") == "open" and self.arms["left"]["tcp_root"][2, 3] > 0.90:
                    self.opened_high = True
            self.cmds.append(cmd)
            for s, u in cmd["arms"].items():
                a = self.arms[s]
                if "tcp" in u:
                    a["tcp_root"] = np.array(u["tcp"], dtype=np.float64)
                if "gripper" in u:
                    closed = u["gripper"] == "close"
                    a.update(gripper_closed_cmd=closed, gripper_width_m=0.025 if closed else 0.09)
            if self.mode == "stalled_return" and "tcp" in left and 0.90 < left["tcp"][2][3] < 0.91:
                self.raised = True
                self.arms["right"]["gripper_width_m"] = 0.0

    # 2. stalled_return: Success plan with zero descent MUST NOT open grippers high in the air.
    p_sr = _EdgeSim("stalled_return")
    r_sr = GraspNetRuntime(p_sr, None, None, embodiment=spec, enable_dual_view=False)
    r_sr._plan_arm_grasps_for_bimanual = lambda obj, pts, arm, **kw: ([_mk_plan(_pose(obj.center[1], 0.88), _pose(obj.center[1], 0.96))], {}, np.empty((0, 3)))
    for i, y in enumerate((0.14, -0.14), 1):
        c = np.array([0.55, y, 0.88])
        r_sr.objects[i] = TrackedObj(id=i, label="handle", score=0.95, center=c, size=np.full(3, 0.04), top_z=0.90, bottom_z=0.86, pts_base=np.tile(c, (10, 1)), mask=np.ones((10, 10), bool), box_xyxy=(0, 0, 10, 10))
    res_sr = r_sr.bimanual_pick(1, 2, lift_dz_m=0.14)
    assert p_sr.return_attempted and (not p_sr.opened_high) and (not res_sr["ok"]) and res_sr["failed_stage"] == "test_lift_recovery"

    # 3. missing_right_gap: missing width on right arm fails right hold cleanly.
    p_mr = _EdgeSim("missing_right_gap")
    r_mr = GraspNetRuntime(p_mr, None, None, embodiment=spec, enable_dual_view=False)
    r_mr._plan_arm_grasps_for_bimanual = lambda obj, pts, arm, **kw: ([_mk_plan(_pose(obj.center[1], 0.88), _pose(obj.center[1], 0.96))], {}, np.empty((0, 3)))
    for i, y in enumerate((0.14, -0.14), 1):
        c = np.array([0.55, y, 0.88])
        r_mr.objects[i] = TrackedObj(id=i, label="handle", score=0.95, center=c, size=np.full(3, 0.04), top_z=0.90, bottom_z=0.86, pts_base=np.tile(c, (10, 1)), mask=np.ones((10, 10), bool), box_xyxy=(0, 0, 10, 10))
    res_mr = r_mr.bimanual_pick(1, 2, lift_dz_m=0.14)
    assert (not res_mr["ok"]) and (not res_mr["holding_right"]) and res_mr["hold_src_r"] == "gap_missing"

    # 4. ceiling: workspace_limit reported separately from unreachable by IK (0 IK calls).
    p_c = _EdgeSim("ceiling")
    p_c.arms["left"]["tcp_root"][:3, 3] = [0.849, 0.174, 1.179]
    p_c.arms["right"]["tcp_root"][:3, 3] = [0.854, -0.168, 1.179]
    r_c = GraspNetRuntime(p_c, None, None, embodiment=spec, enable_dual_view=False)
    res_c = r_c.dual_arm_move(dx_m=-0.08, dz_m=0.12)
    assert (not res_c["ok"]) and res_c["failed_stage"] == "workspace_limit" and "workspace_limit" in res_c["message"]

    # 5. conflict, drop, and retract_home wrong-arm feedback.
    p_cf = _EdgeSim("empty")
    r_cf = GraspNetRuntime(p_cf, None, None, embodiment=spec, enable_dual_view=True)
    r_cf.use_arm("right")
    p_cf.arms["right"].update(gripper_closed_cmd=True, gripper_width_m=0.0)
    r_cf.wrist_camera = "right_camera"
    r_cf._has_wrist_held_points = lambda: True
    r_cf.capture_raw = lambda *a, **kw: {"rgb": np.zeros((12, 12, 3), dtype=np.uint8)}
    r_cf.vlm_hold_fn = lambda *a: True
    assert r_cf.verify_holding(label="bottle", use_vlm=True)[0] is False
    assert r_cf.verify_holding(label="bottle", use_vlm=False)[0] is False
    assert r_cf.is_holding() is False

    p_dr = _EdgeSim("drop")
    r_dr = GraspNetRuntime(p_dr, None, None, embodiment=spec, enable_dual_view=False)
    r_dr.use_arm("right")
    r_dr.held_id, r_dr.held_label = 4, "bottle"
    r_dr._save_arm_held()
    r_dr._estimate_table_z = lambda: 0.74
    p_dr.arms["right"].update(gripper_closed_cmd=True, gripper_width_m=0.025)
    res_dr = r_dr.move_held(dz_m=0.05, arm="right")
    assert (not res_dr["ok"]) and res_dr["pos_reached"] is True and res_dr["holding"] is False
    assert r_dr.held_id is None and r_dr._arm_held["right"]["held_id"] is None

    p_hm = _EdgeSim("failed_home")
    r_hm = GraspNetRuntime(p_hm, None, None, embodiment=spec, enable_dual_view=False)
    r_hm.use_arm("left")
    goal = _pose(-0.04, 0.96)
    r_hm._arm_home_tcp["right"] = goal.copy()
    p_hm.arms["left"]["tcp_root"] = goal.copy()
    p_hm.arms["left"]["tcp_root"][1, 3] += 0.04
    p_hm.arms["right"]["tcp_root"] = _pose(-0.25, 0.96)
    res_hm = r_hm.retract_home(arm="right")
    assert (not res_hm["ok"]) and "failed to retract" in res_hm["message"]


def test_bimanual_observe_suppresses_other_holding_arm_and_records_diag():
    import numpy as np
    from steward.ego.graspnet_planner import EmbodimentSpec
    from steward.ego.graspnet_runtime import GraspNetRuntime

    def _pose(x, y, z):
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [x, y, z]
        return T

    T_left = _pose(0.50, 0.16, 0.90)
    T_right = _pose(0.32, -0.32, 1.02)
    T_cam = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.92],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    h, w = 80, 80
    rgb = np.full((h, w, 3), 128, dtype=np.uint8)
    depth = np.full((h, w), 0.50, dtype=np.float64)
    # Depth patch at left-held object (~0.50, +0.16, 0.90): in cam_cv, X=-y=-0.16, Y=-z+0.92=0.02, Z=x=0.50
    # Depth patch at tabletop object (~0.56, -0.14, 0.80): in cam_cv, X=0.14, Y=0.12, Z=0.56
    fovy = 60.0
    f = (h / 2.0) / np.tan(np.radians(fovy) / 2.0)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

    m_left = np.zeros((h, w), dtype=bool)
    m_right = np.zeros((h, w), dtype=bool)
    for px, py, pz, m in (
        (0.50, 0.16, 0.90, m_left),
        (0.56, -0.14, 0.80, m_right),
    ):
        pcv = (np.array([px, py, pz]) - T_cam[:3, 3]) @ T_cam[:3, :3]
        u = int(round(cx + pcv[0] * f / pcv[2]))
        v = int(round(cy + pcv[1] * f / pcv[2]))
        m[max(0, v - 4):min(h, v + 5), max(0, u - 4):min(w, u + 5)] = True
        depth[m] = pcv[2]

    class _BimanualObsPort:
        def __init__(self):
            self.active_arm = "left"
            self.arms = {
                "left": {"tcp_root": T_left.copy(), "gripper_closed_cmd": True, "gripper_width_m": 0.032},
                "right": {"tcp_root": T_right.copy(), "gripper_closed_cmd": False, "gripper_width_m": 0.08},
            }

        def _hdr(self):
            return {"arms": {k: dict(v) for k, v in self.arms.items()}}

        def kinematics(self):
            return {"views": {"head_camera": {"camera_to_base": T_cam.tolist(), "fovy": fovy}}}

        def rgbd(self, camera):
            return {"rgb": rgb.copy(), "depth": depth.copy(), "fovy": fovy, "header": self._hdr()}

        def proprioception(self):
            return self._hdr()

        def tcp_pose(self, header=None):
            return self.arms[self.active_arm]["tcp_root"].copy()

        def finger_gap(self, prop, mode=None, max_width_m=0.08, arm=None):
            side = arm or self.active_arm
            return float(prop["arms"][side]["gripper_width_m"])

        def gripper_state(self, prop, arm=None):
            side = arm or self.active_arm
            return "closed" if prop["arms"][side]["gripper_closed_cmd"] else "open"

    class _FakeSam:
        def segment(self, png, prompts, threshold=0.25):
            return [("bottle", 0.95, m_left.copy()), ("bottle", 0.92, m_right.copy())]

    spec = EmbodimentSpec(
        name="aloha_obs_test",
        max_width_m=0.08,
        min_hold_gap_m=0.004,
        bimanual=True,
        arms=("left", "right"),
        arm_shoulder_y_m=0.22,
        ws_x_range=(0.20, 0.90),
        ws_y_range=(-0.50, 0.50),
        ws_z_range=(0.60, 1.30),
        ws_max_radius_m=1.20,
        z_ceiling_m=1.18,
    )
    port = _BimanualObsPort()
    rt = GraspNetRuntime(port, _FakeSam(), None, primary_camera="head_camera", embodiment=spec, enable_dual_view=False)
    rt.held_id, rt.held_label = 3, "bottle"
    rt._save_arm_held()
    rt.use_arm("right")
    out = rt.observe(["bottle"])
    # Left-held detection near T_left must be suppressed; genuine tabletop bottle survives.
    assert len(out["objects"]) == 1
    assert float(out["objects"][0]["pos"][1]) < 0.0
    diag = rt.last_observe_diag
    assert diag["active_arm"] == "right"
    assert diag["arms"]["left"]["holding"] is True
    assert diag["arms"]["left"]["held_id"] == 3
    assert diag["arms"]["right"]["holding"] is False
    assert (len(diag["suppressed"]) + len(diag["body_filtered"])) >= 1
    assert len(diag["tracked"]) == 1
    assert "prev_id" in diag["tracked"][0]
    assert "left" in diag["tracked"][0]["dist_to_arms_m"]
    assert "right" in diag["tracked"][0]["dist_to_arms_m"]


def test_action_progress_tracker_detects_cross_id_donor_loop_and_clears_on_receiver():
    import numpy as np
    from steward.ego.graspnet_planner import EmbodimentSpec
    from steward.ego.graspnet_runtime import GraspNetRuntime, TrackedObj

    class _MiniPort:
        def __init__(self):
            self.active_arm = "left"
            self.arms = {
                "left": {"tcp_root": np.eye(4), "gripper_closed_cmd": False, "gripper_width_m": 0.08},
                "right": {"tcp_root": np.eye(4), "gripper_closed_cmd": False, "gripper_width_m": 0.08},
            }

        def proprioception(self):
            return {"arms": {k: dict(v) for k, v in self.arms.items()}}

        def finger_gap(self, prop, mode=None, max_width_m=0.08, arm=None):
            return float(prop["arms"][arm or self.active_arm]["gripper_width_m"])

        def gripper_state(self, prop, arm=None):
            return "closed" if prop["arms"][arm or self.active_arm]["gripper_closed_cmd"] else "open"

        def step(self, *a, **k):
            return 0.05

    spec = EmbodimentSpec(name="aloha_loop_test", max_width_m=0.08, min_hold_gap_m=0.004, bimanual=True, arms=("left", "right"))
    p = _MiniPort()
    rt = GraspNetRuntime(p, None, None, embodiment=spec, enable_dual_view=False)

    def _obj(oid, x, y, lbl="microphone"):
        c = np.array([x, y, 0.78])
        return TrackedObj(id=oid, label=lbl, score=0.95, center=c, size=np.full(3, 0.04), top_z=0.80, bottom_z=0.76, pts_base=np.tile(c, (6, 1)), mask=np.ones((4, 4), bool), box_xyxy=(0, 0, 4, 4))

    # Cycle 1: left picks id=0 at (0.55, 0.18), places at (0.58, 0.0)
    rt.objects = {0: _obj(0, 0.55, 0.18)}
    st0 = rt.state_summary()
    rt.held_id, rt.held_label = 0, "microphone"
    p.arms["left"].update(gripper_closed_cmd=True, gripper_width_m=0.03)
    rt._save_arm_held()
    rt.record_skill_outcome("pick", {"target_id": 0, "arm": "left"}, {"ok": True, "arm": "left"}, before_state=st0)

    st1 = rt.state_summary()
    rt.held_id, rt.held_label = None, None
    p.arms["left"].update(gripper_closed_cmd=False, gripper_width_m=0.08)
    rt._save_arm_held()
    rt.record_skill_outcome("place_at", {"x_m": 0.58, "y_m": 0.0, "arm": "left"}, {"ok": True, "arm": "left", "target_xy": [0.58, 0.0]}, before_state=st1)

    prog1 = rt.state_summary()["progress"]
    assert prog1["transfer"]["donor_arm"] == "left"
    assert prog1["transfer"]["expected_receiver_arm"] == "right"
    assert prog1["transfer"]["completed"] is False

    # Cycle 2: NEW target_id=2 appears near (0.58, 0.01); left re-picks and places again!
    rt.objects = {2: _obj(2, 0.58, 0.01)}
    st2 = rt.state_summary()
    rt.held_id, rt.held_label = 2, "microphone"
    p.arms["left"].update(gripper_closed_cmd=True, gripper_width_m=0.03)
    rt._save_arm_held()
    rt.record_skill_outcome("pick", {"target_id": 2, "arm": "left"}, {"ok": True, "arm": "left"}, before_state=st2)
    prog2 = rt.state_summary()["progress"]
    assert prog2["transfer"]["donor_regrab_count"] == 1
    assert "no_progress_warning" in prog2

    st3 = rt.state_summary()
    rt.held_id, rt.held_label = None, None
    p.arms["left"].update(gripper_closed_cmd=False, gripper_width_m=0.08)
    rt._save_arm_held()
    rt.record_skill_outcome("place_at", {"x_m": 0.58, "y_m": 0.0, "arm": "left"}, {"ok": True, "arm": "left", "target_xy": [0.58, 0.0]}, before_state=st3)
    m_mid = rt.progress_tracker.metrics()
    assert m_mid["donor_regrab_count"] == 1
    assert m_mid["same_op_loop_count"] >= 2
    assert m_mid["receiver_arm_executions"] == 0
    assert m_mid["transfer_completed"] is False

    # Receiver arm right picks new id=4 -> completes transfer and clears warning.
    rt.objects = {4: _obj(4, 0.58, 0.0)}
    rt.use_arm("right")
    st4 = rt.state_summary()
    rt.held_id, rt.held_label = 4, "microphone"
    p.arms["right"].update(gripper_closed_cmd=True, gripper_width_m=0.03)
    rt._save_arm_held()
    rt.record_skill_outcome("pick", {"target_id": 4, "arm": "right"}, {"ok": True, "arm": "right"}, before_state=st4)
    prog_done = rt.state_summary()["progress"]
    assert prog_done["transfer"]["completed"] is True
    assert "no_progress_warning" not in prog_done
    m_done = rt.progress_tracker.metrics()
    assert m_done["receiver_arm_executions"] == 1
    assert m_done["transfer_completed"] is True


def test_action_progress_tracker_no_false_loop_on_distinct_multi_objects():
    from steward.ego.graspnet_runtime import ActionProgressTracker

    tr = ActionProgressTracker(arm_names=("left", "right"))
    s_empty = {"arms": {"left": {"holding": False}, "right": {"holding": False}}}
    s_l_hold = {"arms": {"left": {"holding": True, "held_label": "can"}, "right": {"holding": False}}}
    s_r_hold = {"arms": {"left": {"holding": False}, "right": {"holding": True, "held_label": "can"}}}

    # Left picks object A far on the left and places into container at (0.58, 0.0).
    tr.record("pick", {"target_id": 1, "arm": "left"}, {"ok": True}, active_arm="left", before_state=s_empty, after_state=s_l_hold, target_label="can", target_xy=(0.55, 0.16))
    tr.record("place", {"dest_id": 9, "mode": "into", "arm": "left"}, {"ok": True}, active_arm="left", before_state=s_l_hold, after_state=s_empty, target_label="plasticbox", target_xy=(0.58, 0.0))
    # Right picks distinct object B on the right and places into container at (0.58, 0.0).
    tr.record("pick", {"target_id": 2, "arm": "right"}, {"ok": True}, active_arm="right", before_state=s_empty, after_state=s_r_hold, target_label="can", target_xy=(0.55, -0.16))
    tr.record("place", {"dest_id": 9, "mode": "into", "arm": "right"}, {"ok": True}, active_arm="right", before_state=s_r_hold, after_state=s_empty, target_label="plasticbox", target_xy=(0.58, 0.0))

    m = tr.metrics()
    assert m["same_op_loop_count"] == 0
    assert m["donor_regrab_count"] == 0
    assert tr.summary() is None


def test_move_held_boundary_partial_normal_and_pure_rotation():
    import numpy as np
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import GraspNetRuntime

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    class _MovePort:
        def __init__(self, start_xyz):
            self.active_arm = "left"
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = start_xyz
            self.T = T
            self.move_calls = 0

        def tcp_pose(self, header=None):
            return self.T.copy()

        def ik_check(self, chains, stop_on_first_reachable=True):
            return {"results": [[{"reachable": True}] for _ in chains]}

        def move_tcp_6dof(self, T_goal, **kw):
            self.move_calls += 1
            self.T = np.asarray(T_goal, dtype=np.float64).copy()
            return True, None

        def proprioception(self):
            return {"arms": {"left": {"tcp_root": self.T.copy(), "gripper_closed_cmd": True, "gripper_width_m": 0.03}}}

        def finger_gap(self, prop, mode=None, max_width_m=0.08, arm=None):
            return 0.03

        def gripper_state(self, prop, arm=None):
            return "closed"

    # 1. Boundary stationary: at z=1.179, request dz=+0.06 (ceiling=1.180) -> workspace_limit, no move called.
    p_b = _MovePort([0.55, 0.14, 1.179])
    r_b = GraspNetRuntime(p_b, None, None, embodiment=spec, enable_dual_view=False)
    r_b.held_id, r_b.held_label = 5, "bottle"
    r_b.verify_holding = lambda **kw: (True, "mock")
    res_b = r_b.move_held(dz_m=0.06)
    assert (not res_b["ok"]) and res_b["failed_stage"] == "workspace_limit"
    assert res_b["pos_reached"] is False and res_b["reached_requested_target"] is False
    assert res_b["actual_disp_m"] == 0.0 and p_b.move_calls == 0

    # 2. Partial move: at z=1.12, request dz=+0.10 (clipped to 1.180, moves +0.06) -> ok=True, reached_requested_target=False.
    p_p = _MovePort([0.55, 0.14, 1.12])
    r_p = GraspNetRuntime(p_p, None, None, embodiment=spec, enable_dual_view=False)
    r_p.held_id, r_p.held_label = 5, "bottle"
    r_p.verify_holding = lambda **kw: (True, "mock")
    res_p = r_p.move_held(dz_m=0.10)
    assert res_p["ok"] is True and res_p["pos_reached"] is True
    assert res_p["clipped"] is True and res_p["reached_requested_target"] is False
    assert res_p["actual_disp_m"] >= 0.05

    # 3. Normal full move: at z=0.96, request dz=+0.06 -> ok=True, reached_requested_target=True.
    p_n = _MovePort([0.55, 0.14, 0.96])
    r_n = GraspNetRuntime(p_n, None, None, embodiment=spec, enable_dual_view=False)
    r_n.held_id, r_n.held_label = 5, "bottle"
    r_n.verify_holding = lambda **kw: (True, "mock")
    res_n = r_n.move_held(dz_m=0.06)
    assert res_n["ok"] is True and res_n["pos_reached"] is True and res_n["reached_requested_target"] is True

    # 4. Pure rotation: yaw_deg=30 at valid height -> ok=True, reached_requested_target=True.
    p_r = _MovePort([0.55, 0.14, 0.96])
    r_r = GraspNetRuntime(p_r, None, None, embodiment=spec, enable_dual_view=False)
    r_r.held_id, r_r.held_label = 5, "bottle"
    r_r.verify_holding = lambda **kw: (True, "mock")
    res_r = r_r.move_held(yaw_deg=30.0)
    assert res_r["ok"] is True and res_r["pos_reached"] is True and res_r["reached_requested_target"] is True


def test_ground_vlm_targets_respects_other_holding_arm_and_allows_distant_or_override():
    import numpy as np
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import GraspNetRuntime

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _pose(x, y, z):
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [x, y, z]
        return T

    class _GPort:
        def __init__(self):
            self.active_arm = "left"
            self.arms = {
                "left": {"tcp_root": _pose(0.45, 0.25, 0.96), "gripper_closed_cmd": False, "gripper_width_m": 0.08},
                "right": {"tcp_root": _pose(0.55, -0.14, 0.96), "gripper_closed_cmd": True, "gripper_width_m": 0.04},
            }

        def proprioception(self):
            return {"arms": {k: dict(v) for k, v in self.arms.items()}}

        def tcp_pose(self, header=None):
            return self.arms[self.active_arm]["tcp_root"].copy()

        def finger_gap(self, prop, mode=None, max_width_m=0.08, arm=None):
            return float(prop["arms"][arm or self.active_arm]["gripper_width_m"])

        def gripper_state(self, prop, arm=None):
            return "closed" if prop["arms"][arm or self.active_arm]["gripper_closed_cmd"] else "open"

        def step(self, *a, **k):
            return 0.05

    p = _GPort()
    rt = GraspNetRuntime(p, None, None, embodiment=spec, enable_dual_view=False)
    rt._scene_arm_tcps = {s: m["tcp_root"].copy() for s, m in p.arms.items()}
    rt._arm_held["right"] = {"held_id": 8, "held_label": "bottle"}
    rt.last_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    rt._last_primary_depth = np.tile(np.linspace(0.4, 0.6, 100), (100, 1))
    rt._last_primary_fovy = 60.0
    rt.T_base_cam_cv = np.eye(4, dtype=np.float64)
    rt.T_base_cam_cv[:3, 3] = [0.55, -0.14, 0.46]
    mask = np.zeros((100, 100), dtype=bool)
    mask[44:56, 44:56] = True
    rt._segment_box_point_cascade = lambda *a, **kw: [("bottle", 0.99, mask)]

    # Right-held candidate (~0.7mm from right TCP) MUST be rejected by default.
    res_rej = rt.ground_vlm_targets([{"label": "bottle", "point_1000": [500, 500]}])
    assert res_rej["n_added"] == 0 and len(res_rej["rejected"]) >= 1

    # Explicit override allows it.
    res_ov = rt.ground_vlm_targets([{"label": "bottle", "point_1000": [500, 500]}], allow_held_arm_targets=True)
    assert res_ov["n_added"] == 1

    # Distant tabletop object well away from holding right arm is still added without override.
    rt.objects.clear()
    rt.T_base_cam_cv[:3, 3] = [0.55, 0.05, 0.30]
    res_far = rt.ground_vlm_targets([{"label": "cup", "point_1000": [500, 500]}])
    assert res_far["n_added"] == 1


def test_progress_tracker_real_lifts_not_loop_but_stationary_failures_are():
    from steward.ego.graspnet_runtime import ActionProgressTracker

    def _st(z):
        return {
            "arms": {
                "left": {"holding": True, "held_label": "A", "tcp_pos": [0.58, 0.14, z]},
                "right": {"holding": True, "held_label": "B", "tcp_pos": [0.58, -0.14, z]},
            }
        }

    tr = ActionProgressTracker(arm_names=("left", "right"))
    tr.no_progress_warning = "stale warning"
    tr.record("dual_arm_move", {"dz_m": 0.08}, {"ok": True}, before_state=_st(0.998), after_state=_st(1.077))
    tr.record("dual_arm_move", {"dz_m": 0.12}, {"ok": True}, before_state=_st(1.077), after_state=_st(1.179))
    assert tr.metrics()["same_op_loop_count"] == 0
    assert tr.summary() is None

    # Stationary repeated failures MUST still be flagged.
    tr.record("dual_arm_move", {"dz_m": 0.05}, {"ok": False}, before_state=_st(1.179), after_state=_st(1.179))
    tr.record("dual_arm_move", {"dz_m": 0.05}, {"ok": False}, before_state=_st(1.179), after_state=_st(1.179))
    assert tr.metrics()["same_op_loop_count"] >= 1
    assert tr.summary() is not None and "no_progress_warning" in tr.summary()


def test_handover_metrics_ordinary_place_unrelated_pick_and_failed_vs_succeeded_regrab():
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import GraspNetRuntime

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _st(l=None, r=None, z=0.90):
        return {
            "arms": {
                "left": {"holding": bool(l), "held_label": l, "held_id": (1 if l else None), "tcp_pos": [0.58, 0.14, z]},
                "right": {"holding": bool(r), "held_label": r, "held_id": (2 if r else None), "tcp_pos": [0.58, -0.14, z]},
            },
            "objects": [
                {"id": 1, "label": "mic", "pos": [0.58, 0.0, 0.85]},
                {"id": 2, "label": "bottle", "pos": [0.80, -0.30, 0.85]},
                {"id": 9, "label": "tray", "pos": [0.58, 0.0, 0.85]},
            ],
        }

    # 1. Ordinary place(apple onto tray dest_id=9) must NOT create a handover transfer.
    rt1 = GraspNetRuntime(None, None, None, embodiment=spec, enable_dual_view=False)
    rt1.record_skill_outcome("place", {"arm": "left", "dest_id": 9, "mode": "on"}, {"ok": True}, before_state=_st("apple"), after_state=_st())
    assert rt1.progress_tracker.transfer is None

    # 2. Staging mic via place_at records label='mic'; right picking unrelated bottle 37cm away does NOT complete transfer.
    rt2 = GraspNetRuntime(None, None, None, embodiment=spec, enable_dual_view=False)
    rt2.record_skill_outcome("place_at", {"arm": "left", "x_m": 0.58, "y_m": 0.0}, {"ok": True}, before_state=_st("mic"), after_state=_st())
    assert rt2.progress_tracker.transfer is not None and rt2.progress_tracker.transfer["label"] == "mic"
    rt2.record_skill_outcome("pick", {"arm": "right", "target_id": 2}, {"ok": True}, before_state=_st(), after_state=_st(r="bottle"))
    assert rt2.progress_tracker.metrics()["transfer_completed"] is False
    assert rt2.progress_tracker.metrics()["receiver_arm_executions"] == 0

    # 3. Failed donor re-pick increments attempts only, NOT donor_regrab_count.
    rt3 = GraspNetRuntime(None, None, None, embodiment=spec, enable_dual_view=False)
    rt3.record_skill_outcome("place_at", {"arm": "left", "x_m": 0.58, "y_m": 0.0}, {"ok": True}, before_state=_st("mic"), after_state=_st())
    rt3.record_skill_outcome("pick", {"arm": "left", "target_id": 1}, {"ok": False}, before_state=_st(), after_state=_st())
    m3 = rt3.progress_tracker.metrics()
    assert m3["donor_regrab_count"] == 0 and m3["donor_regrab_attempts"] == 1

    # 4. Succeeded donor re-pick increments donor_regrab_count AND attempts.
    rt3.record_skill_outcome("pick", {"arm": "left", "target_id": 1}, {"ok": True}, before_state=_st(), after_state=_st("mic"))
    m3b = rt3.progress_tracker.metrics()
    assert m3b["donor_regrab_count"] == 1 and m3b["donor_regrab_attempts"] == 2

    # 5. Succeeded receiver pick of mic at staging spot completes transfer cleanly.
    rt4 = GraspNetRuntime(None, None, None, embodiment=spec, enable_dual_view=False)
    rt4.record_skill_outcome("place_at", {"arm": "left", "x_m": 0.58, "y_m": 0.0}, {"ok": True}, before_state=_st("mic"), after_state=_st())
    rt4.record_skill_outcome("pick", {"arm": "right", "target_id": 1}, {"ok": True}, before_state=_st(), after_state=_st(r="mic"))
    m4 = rt4.progress_tracker.metrics()
    assert m4["transfer_completed"] is True and m4["receiver_arm_executions"] == 1


def test_move_held_mixed_short_and_explicit_euler_no_free_yaw_cancel():
    import numpy as np
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import GraspNetRuntime

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _run(mode, **kw):
        from steward.ego.graspnet_runtime import GraspNetRuntime as _RT

        class _P:
            def __init__(self):
                self.active_arm = "left"
                T = np.eye(4, dtype=np.float64)
                T[:3, 3] = [0.55, 0.14, 0.90]
                self.arms = {"left": {"tcp_root": T, "gripper_closed_cmd": True, "gripper_width_m": 0.03}}

            def tcp_pose(self, *a):
                return self.arms["left"]["tcp_root"].copy()

            def proprioception(self):
                return {"arms": {k: dict(v) for k, v in self.arms.items()}}

            def finger_gap(self, *a, **k):
                return 0.03

            def gripper_state(self, *a, **k):
                return "closed"

            def ik_check(self, chains, **k):
                return {
                    "results": [
                        [
                            {
                                "reachable": (
                                    mode != "fallback"
                                    or np.allclose(np.asarray(ch[0])[:3, :3], self.tcp_pose()[:3, :3])
                                )
                            }
                        ]
                        for ch in chains
                    ]
                }

            def move_tcp_6dof(self, t, **k):
                if mode in ("normal", "fallback"):
                    self.arms["left"]["tcp_root"] = np.asarray(t, dtype=np.float64).copy()
                elif mode == "translation_only":
                    self.arms["left"]["tcp_root"][:3, 3] = np.asarray(t, dtype=np.float64)[:3, 3]
                return mode in ("normal", "fallback"), None

        rt = _RT( _P(), None, None, embodiment=spec, enable_dual_view=False)
        rt.held_id, rt.held_label = 5, "bottle"
        rt.verify_holding = lambda **k: (True, "mock")
        return rt.move_held(**kw)

    r_norm = _run("normal", yaw_deg=90)
    assert r_norm["ok"] is True and r_norm["reached_requested_target"] is True and abs(r_norm["rot_deg"] - 90.0) < 1.0

    r_st60 = _run("stationary", dz_m=0.06)
    assert (not r_st60["ok"]) and r_st60["failed_stage"] == "no_motion" and r_st60["reached_requested_target"] is False

    r_st10 = _run("stationary", dz_m=0.01)
    assert (not r_st10["ok"]) and r_st10["failed_stage"] == "no_motion" and r_st10["reached_requested_target"] is False

    r_stmix = _run("stationary", dz_m=0.03, yaw_deg=90)
    assert (not r_stmix["ok"]) and r_stmix["reached_requested_target"] is False

    r_to = _run("translation_only", dz_m=0.06, yaw_deg=90)
    assert (not r_to["ok"]) and r_to["reached_requested_target"] is False and r_to["failed_stage"] == "rotation_incomplete"
    assert "rotation" in (r_to.get("unmet") or [])

    r_fb = _run("fallback", yaw_deg=90)
    assert (not r_fb["ok"]) and r_fb["failed_stage"] == "ik_unreachable" and r_fb["reached_requested_target"] is False


def test_progress_tracker_retry_clears_warning_and_no_color_or_two_object_confusion():
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import GraspNetRuntime

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _st(l=None, r=None, z=0.90, objs=None):
        return {
            "arms": {
                "left": {"holding": bool(l), "held_label": l, "tcp_pos": [0.58, 0.14, z]},
                "right": {"holding": bool(r), "held_label": r, "tcp_pos": [0.58, -0.14, z]},
            },
            "objects": objs or [
                {"id": 1, "label": "mic", "pos": [0.58, 0.0, 0.85]},
                {"id": 2, "label": "bottle", "pos": [0.80, -0.30, 0.85]},
            ],
        }

    # 1. Two failed picks followed by a successful pick (empty -> holding) MUST clear old warning.
    rt1 = GraspNetRuntime(None, None, None, embodiment=spec, enable_dual_view=False)
    rt1.record_skill_outcome("pick", {"arm": "left", "target_id": 1}, {"ok": False}, before_state=_st(), after_state=_st())
    rt1.record_skill_outcome("pick", {"arm": "left", "target_id": 1}, {"ok": False}, before_state=_st(), after_state=_st())
    assert rt1.progress_tracker.summary() is not None and "no_progress_warning" in rt1.progress_tracker.summary()
    rt1.record_skill_outcome("pick", {"arm": "left", "target_id": 1}, {"ok": True}, before_state=_st(), after_state=_st("mic"))
    assert rt1.progress_tracker.summary() is None

    # 2. red apple -> red cup at the same spot MUST NOT complete handover solely on color word 'red'.
    rt2 = GraspNetRuntime(None, None, None, embodiment=spec, enable_dual_view=False)
    rt2.record_skill_outcome("place_at", {"arm": "left", "x_m": 0.58, "y_m": 0.0}, {"ok": True}, before_state=_st("red apple"), after_state=_st())
    b_cup = _st(objs=[{"id": 1, "label": "red cup", "pos": [0.58, 0.0, 0.85]}])
    rt2.record_skill_outcome("pick", {"arm": "right", "target_id": 1}, {"ok": True}, before_state=b_cup, after_state=_st(r="red cup"))
    assert rt2.progress_tracker.metrics()["transfer_completed"] is False
    assert rt2.progress_tracker.metrics()["receiver_arm_executions"] == 0

    # 3. Distinct second object (bottle) placed 8cm from apple replaces candidate cleanly (donor_cycles=1, no warning).
    rt3 = GraspNetRuntime(None, None, None, embodiment=spec, enable_dual_view=False)
    rt3.record_skill_outcome("place_at", {"arm": "left", "x_m": 0.58, "y_m": 0.0}, {"ok": True}, before_state=_st("apple"), after_state=_st())
    rt3.record_skill_outcome("pick", {"arm": "left", "target_id": 2}, {"ok": True}, before_state=_st(), after_state=_st("bottle"))
    rt3.record_skill_outcome("place_at", {"arm": "left", "x_m": 0.66, "y_m": 0.0}, {"ok": True}, before_state=_st("bottle"), after_state=_st())
    s3 = rt3.progress_tracker.summary()
    assert s3["transfer"]["label"] == "bottle"
    assert s3["transfer"]["donor_cycles"] == 1
    assert s3["transfer"]["status"] == "staged_candidate"
    assert "no_progress_warning" not in s3


def test_state_summary_missing_gap_is_strict_json_null():
    import json
    import numpy as np
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    class _MissingGapPort(Direct6DoFPort):
        def __init__(self):
            self.active_arm = "left"
            self.arms = {
                "left": {"tcp_root": np.eye(4), "gripper_closed_cmd": False, "gripper_width_m": 0.08},
                "right": {"tcp_root": np.eye(4), "gripper_closed_cmd": True},
            }

        def proprioception(self):
            return {"arms": {k: dict(v) for k, v in self.arms.items()}}

    rt = GraspNetRuntime(_MissingGapPort(), None, None, embodiment=spec, enable_dual_view=False)
    s = rt.state_summary()
    assert s["arms"]["right"]["gripper_gap_m"] is None
    assert s["arms"]["right"]["holding"] is False
    # Must serialize cleanly under strict JSON (no NaN / Infinity).
    encoded = json.dumps(s, allow_nan=False)
    assert '"gripper_gap_m": null' in encoded


def test_physical_obs_snapshot_and_observe_diag_strict_json():
    import json
    import numpy as np
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import GraspNetRuntime

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _pose(x, y, z):
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [x, y, z]
        return T

    class _PhysPort:
        def __init__(self):
            self.active_arm = "left"
            self.arms = {
                "left": {"tcp_root": _pose(0.55, 0.16, 0.96), "gripper_closed_cmd": True, "gripper_width_m": 0.045},
                "right": {"tcp_root": _pose(0.55, -0.16, 0.96), "gripper_closed_cmd": False},
            }

        def proprioception(self):
            return {"arms": {k: dict(v) for k, v in self.arms.items()}}

        def tcp_pose(self, header=None):
            return self.arms[self.active_arm]["tcp_root"].copy()

        def finger_gap(self, prop, mode=None, max_width_m=0.08, arm=None):
            ad = prop["arms"][arm or self.active_arm]
            return float(ad["gripper_width_m"]) if "gripper_width_m" in ad else float("nan")

        def gripper_state(self, prop, arm=None):
            return "closed" if prop["arms"][arm or self.active_arm]["gripper_closed_cmd"] else "open"

        def step(self, *a, **k):
            return 0.05

    rt = GraspNetRuntime(_PhysPort(), None, None, embodiment=spec, enable_dual_view=False)
    rt.held_id, rt.held_label = 1, "bottle"
    rt.held_principal_axis_tcp = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rt.held_grasp_gap_m = 0.050
    rt._save_arm_held()
    snap = rt.physical_obs_snapshot()
    assert abs(snap["arms"]["left"]["held_gap_delta_m"] - (-0.005)) < 1e-6
    assert abs(snap["arms"]["left"]["held_tilt_deg"] - 0.0) < 1e-6
    assert snap["arms"]["right"]["gripper_gap_m"] is None
    assert abs(snap["inter_arm_dy_m"] - 0.32) < 1e-4
    json.dumps(snap, allow_nan=False)


def test_bimanual_pick_stores_axis_upright_preserves_vertical_and_dual_gap_baselines():
    import numpy as np
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_planner import GraspPlan
    from steward.ego.graspnet_runtime import GraspNetRuntime, TrackedObj

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _pose(y, z):
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [0.55, y, z]
        return T

    def _mk_plan(T_g, T_p):
        return GraspPlan(T_grasp=T_g, T_pre=T_p, T_lift=T_p, width_m=0.025, score=0.9, clearance_m=0.05, ik_ok=True, meta={"source": "geo"})

    class _DualPort:
        def __init__(self, drop_lift_gap=False):
            self.active_arm = "left"
            self.drop_lift_gap = drop_lift_gap
            self.arms = {
                "left": {"tcp_root": _pose(0.14, 0.96), "gripper_closed_cmd": False, "gripper_width_m": 0.08},
                "right": {"tcp_root": _pose(-0.14, 0.96), "gripper_closed_cmd": False, "gripper_width_m": 0.08},
            }

        def proprioception(self):
            return {"arms": {k: dict(v) for k, v in self.arms.items()}}

        def tcp_pose(self, *a):
            return self.arms[self.active_arm]["tcp_root"].copy()

        def finger_gap(self, prop, mode=None, max_width_m=0.08, arm=None):
            return float(prop["arms"][arm or self.active_arm]["gripper_width_m"])

        def gripper_state(self, prop, arm=None):
            return "closed" if prop["arms"][arm or self.active_arm]["gripper_closed_cmd"] else "open"

        def step(self, *a, **k):
            return 0.05

        def ik_check(self, chains, **k):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def move_tcp_6dof(self, t, **k):
            self.arms[self.active_arm]["tcp_root"] = np.asarray(t, dtype=np.float64).copy()
            return True, None

        def command(self, cmd):
            for s, u in (cmd.get("arms") or {}).items():
                a = self.arms[s]
                if "tcp" in u:
                    a["tcp_root"] = np.asarray(u["tcp"], dtype=np.float64).copy()
                if "gripper" in u:
                    cl = u["gripper"] == "close"
                    a["gripper_closed_cmd"] = cl
                    a["gripper_width_m"] = 0.025 if cl else 0.08
                if self.drop_lift_gap and a["gripper_closed_cmd"] and a["tcp_root"][2, 3] > 0.99:
                    a["gripper_width_m"] = 0.021

    def _run_case(pts_offset):
        p = _DualPort(drop_lift_gap=True)
        rt = GraspNetRuntime(p, None, None, embodiment=spec, enable_dual_view=False)
        rt._plan_arm_grasps_for_bimanual = lambda obj, pts, arm, **kw: ([_mk_plan(_pose(obj.center[1], 0.88), _pose(obj.center[1], 0.96))], {}, np.empty((0, 3)))
        for i, y in enumerate((0.14, -0.14), 1):
            c = np.array([0.55, y, 0.88])
            rt.objects[i] = TrackedObj(id=i, label="bottle", score=0.95, center=c, size=np.array([0.024, 0.024, 0.16]), top_z=0.96, bottom_z=0.80, pts_base=c + pts_offset, mask=np.ones((10, 10), bool), box_xyxy=(0, 0, 10, 10))
        res = rt.bimanual_pick(1, 2, lift_dz_m=0.14)
        assert res["ok"]
        return rt, p

    # 1. Vertical objects: held_tilt_deg ~0°, upright preserves vertical (does NOT tip 90°!), dual gap baseline shows -4mm!
    v_pts = np.array([[x, y0, z] for x in (-0.012, 0.012) for y0 in (-0.012, 0.012) for z in np.linspace(-0.08, 0.08, 40)])
    rt_v, p_v = _run_case(v_pts)
    snap_v = rt_v.physical_obs_snapshot()
    assert snap_v["arms"]["left"]["held_tilt_deg"] < 1.0
    assert snap_v["arms"]["right"]["held_tilt_deg"] < 1.0
    assert abs(snap_v["arms"]["left"]["held_gap_delta_from_close_m"] - (-0.004)) < 1e-5
    assert abs(snap_v["arms"]["left"]["held_gap_delta_from_lift_m"]) < 1e-5
    rt_v.use_arm("left")
    rt_v.verify_holding = lambda **k: (True, "mock")
    axis_tcp_l = p_v.tcp_pose()[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    r_up = rt_v.move_held(upright=True)
    assert r_up["ok"] is True
    tilt_after = float(np.degrees(np.arccos(np.clip(abs((p_v.tcp_pose()[:3, :3] @ axis_tcp_l)[2]), 0.0, 1.0))))
    assert tilt_after < 2.0

    # 2. Horizontal objects: upright rotates ~90° to stand them vertical.
    h_pts = np.array([[x, y0, z] for x in np.linspace(-0.08, 0.08, 40) for y0 in (-0.012, 0.012) for z in (-0.012, 0.012)])
    rt_h, p_h = _run_case(h_pts)
    rt_h.use_arm("right")
    rt_h.verify_holding = lambda **k: (True, "mock")
    axis_tcp_r = p_h.tcp_pose()[:3, :3].T @ np.array([1.0, 0.0, 0.0])
    assert rt_h.move_held(upright=True)["ok"] is True
    tilt_h_after = float(np.degrees(np.arccos(np.clip(abs((p_h.tcp_pose()[:3, :3] @ axis_tcp_r)[2]), 0.0, 1.0))))
    assert tilt_h_after < 5.0

    # 3. Ambiguous cube: upright MUST refuse with unknown_object_axis instead of substituting TCP Y-axis.
    c_pts = np.array([[x, y0, z] for x in (-0.03, 0.03) for y0 in (-0.03, 0.03) for z in (-0.03, 0.03)])
    rt_c, _ = _run_case(c_pts)
    rt_c.use_arm("left")
    rt_c.verify_holding = lambda **k: (True, "mock")
    r_cu = rt_c.move_held(upright=True)
    assert (not r_cu["ok"]) and r_cu["failed_stage"] == "unknown_object_axis"


def test_move_held_pure_rotation_checks_position_drift_bump_and_small_angle():
    import numpy as np
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import GraspNetRuntime

    spec = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _run(mode, yaw):
        class _P:
            def __init__(self):
                self.active_arm = "left"
                T = np.eye(4, dtype=np.float64)
                T[:3, 3] = [0.55, 0.14, 0.96]
                self.arms = {"left": {"tcp_root": T}}

            def tcp_pose(self, *a):
                return self.arms["left"]["tcp_root"].copy()

            def ik_check(self, chains, **k):
                return {"results": [[{"reachable": (mode != "bump" or float(c[0][2][3]) > 0.99)}] for c in chains]}

            def move_tcp_6dof(self, t, **k):
                out = np.asarray(t, dtype=np.float64).copy()
                if mode == "drift":
                    out[0, 3] += 0.12
                elif mode == "stuck":
                    out = self.tcp_pose()
                self.arms["left"]["tcp_root"] = out
                return mode not in ("drift", "stuck"), None

        rt = GraspNetRuntime(_P(), None, None, embodiment=spec, enable_dual_view=False)
        rt.held_id, rt.held_label = 5, "bottle"
        rt.verify_holding = lambda **k: (True, "mock")
        return rt.move_held(yaw_deg=yaw)

    rn = _run("normal", 90)
    assert rn["ok"] is True and rn["reached_requested_target"] is True
    rd = _run("drift", 90)
    assert (not rd["ok"]) and rd["failed_stage"] == "position_drift" and rd["reached_requested_target"] is False
    rb = _run("bump", 90)
    assert rb["ok"] is True and rb["reached_requested_target"] is False and "position_offset" in (rb.get("unmet") or [])
    rs = _run("stuck", 4)
    assert (not rs["ok"]) and rs["failed_stage"] == "rotation_incomplete"


def test_toggle_control_sweeps_reject_stationary_port():
    import numpy as np
    from steward.ego.specs import get_simulator, get_embodiment
    from steward.ego.graspnet_runtime import GraspNetRuntime, TrackedObj

    sim = get_simulator("metaworld")
    emb = get_embodiment(sim.default_embodiment).to_planner_spec()
    for wall in (False, True):
        class _MWPort:
            def tcp_pose(self, *a):
                return np.array([[1., 0, 0, 0], [0, -1., 0, .50], [0, 0, -1., .35], [0, 0, 0, 1.]])
            def proprioception(self):
                return {"gripper": {"state": "open", "fingerQpos": [0.04, -0.04]}}
            def finger_gap(self, prop, **kw):
                return 0.08
            def set_gripper(self, *a, **k):
                return None
            def ik_check(self, chains, **k):
                return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}
            def move_tcp_6dof(self, *a, **k):
                return False, self.tcp_pose()
            def move_tcp_collision_free(self, *a, **k):
                return False, self.tcp_pose()

        rt = GraspNetRuntime(_MWPort(), None, None, embodiment=emb, sim_spec=sim, enable_dual_view=False)
        rt.T_base_cam_cv = np.eye(4)
        rt.T_base_cam_cv[:3, 3] = [0.0, 0.20, 0.35]
        pts = np.array([[x, y, z] for x in np.linspace(-.02, .06, 5) for y in np.linspace(.68, .70, 3) for z in np.linspace(.19, .23, 3)])
        rt.objects[3] = TrackedObj(id=3, label="lever", score=0.95, center=np.array([.02, .69, .21]), size=np.array([.08, .02, .04]), top_z=.23, bottom_z=.19, pts_base=pts, mask=np.zeros((64, 64), bool), box_xyxy=(20, 20, 30, 30))
        rt.scene_pts_base = (
            np.vstack([pts, np.array([[x, .73, z] for x in np.linspace(-.08, .08, 9) for z in np.linspace(.05, .28, 12)])])
            if wall
            else pts.copy()
        )
        res = rt.toggle_control(3, state="off")
        assert (not res["ok"]) and res["failed_stage"] == "start_unreachable"


def test_move_base_local_rejects_reversed_and_short_moves_and_single_arm_tracker():
    from steward.ego.specs import get_simulator, get_embodiment
    from steward.ego.graspnet_runtime import GraspNetRuntime

    sim = get_simulator("robocasa")
    emb = get_embodiment(sim.default_embodiment).to_planner_spec()

    def _run_base(x_after, ok_ret):
        class _BP:
            step_dt_s = 0.05
            def __init__(self):
                self._odom = (0.0, 0.0, 0.0)
            def odometry(self):
                return self._odom
            def move_base(self, *a, **k):
                self._odom = (x_after, 0.0, 0.0)
                return ok_ret
        rt = GraspNetRuntime(_BP(), None, None, embodiment=emb, sim_spec=sim, enable_dual_view=False)
        return rt.move_base_local(0.40)

    assert _run_base(0.40, True)["ok"] is True
    r_rev = _run_base(-0.04, False)
    assert (not r_rev["ok"]) and r_rev["failed_stage"] == "reversed"
    r_short = _run_base(0.04, False)
    assert (not r_short["ok"]) and r_short["failed_stage"] == "insufficient_progress"

    # Two successful 20cm base moves must NOT trigger a loop warning or say "switch arm".
    rt_t = GraspNetRuntime(None, None, None, embodiment=emb, sim_spec=sim, enable_dual_view=False)
    for i in range(2):
        rt_t.record_skill_outcome(
            "move_base", {"dx_m": 0.2}, {"ok": True, "moved_m": 0.2, "dyaw_deg": 0.0},
            before_state={"holding": False, "base_offset_from_start": {"fwd_m": i * 0.2}},
            after_state={"holding": False, "base_offset_from_start": {"fwd_m": (i + 1) * 0.2}},
        )
    assert rt_t.progress_tracker.summary() is None
    for _ in range(2):
        rt_t.record_skill_outcome("move_base", {"dx_m": 0.2}, {"ok": False, "moved_m": 0.0}, before_state={"holding": False}, after_state={"holding": False})
    w = rt_t.progress_tracker.summary()["no_progress_warning"]
    assert "switch arm" not in w.lower()


def test_single_arm_missing_finger_qpos_returns_null_and_never_confirms_holding():
    import json
    from steward.ego.specs import get_simulator, get_embodiment
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime

    for name in ("libero", "metaworld", "robocasa"):
        sim = get_simulator(name)
        emb = get_embodiment(sim.default_embodiment).to_planner_spec()

        class _P(Direct6DoFPort):
            def __init__(self):
                super().__init__("http://127.0.0.1:0")
            def proprioception(self):
                return {"gripper": {"state": "closed"}}

        rt = GraspNetRuntime(_P(), None, None, embodiment=emb, sim_spec=sim, enable_dual_view=False)
        rt.held_id, rt.held_label = 2, "cup"
        rt._has_wrist_held_points = lambda: None
        s = rt.state_summary()
        assert s["gripper_gap_m"] is None
        assert rt.verify_holding(use_vlm=False)[0] is False
        assert rt.is_holding() is False
        json.dumps(s, allow_nan=False)
        json.dumps(rt.physical_obs_snapshot(), allow_nan=False)


def test_libero_split_isolation_and_unique_keys():
    import sys
    from pathlib import Path
    import pytest

    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    import eval_route_a as ev
    from steward.ego.specs import get_simulator

    assert len(ev._load_split_tasks(get_simulator("libero"), "validation")) == 26
    assert len(ev._load_split_tasks(get_simulator("libero_plus"), "test")) == 200
    assert len(ev._load_split_tasks(get_simulator("libero_pro"), "test")) == 150
    assert ev._load_split_tasks(get_simulator("libero_plus"), "validation") == []
    assert ev._load_split_tasks(get_simulator("libero_pro"), "validation") == []


def test_resume_record_strict_protocol_and_evidence_validation(tmp_path):
    import json
    import sys
    from pathlib import Path
    import pytest

    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    import eval_libero_route_a as lb

    exp_mw = {
        "benchmark": "metaworld",
        "suite": None,
        "task": "reach-v3",
        "variant": 0,
        "blind_eval": True,
        "img_size": 360,
        "renderer": "tex_lit",
        "dual_view": True,
    }
    p_hit = tmp_path / "hit.json"
    p_hit.write_text(json.dumps({**exp_mw, "success": True, "steps": 42, "success_step": 42, "skill_trace": []}), encoding="utf-8")
    assert lb._validate_resume_record(p_hit, exp_mw, id_key="task")["steps"] == 42

    p_miss_blind = tmp_path / "miss_blind.json"
    p_miss_blind.write_text(json.dumps({**exp_mw, "blind_eval": False, "success": True, "steps": 42}), encoding="utf-8")
    with pytest.raises(ValueError, match="blind_eval"):
        lb._validate_resume_record(p_miss_blind, exp_mw, id_key="task")

    p_corrupt = tmp_path / "corrupt.json"
    p_corrupt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt"):
        lb._validate_resume_record(p_corrupt, exp_mw, id_key="task")

    p_zero = tmp_path / "zero.json"
    p_zero.write_text(json.dumps({**exp_mw, "success": True, "steps": 0, "skill_trace": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="success_step"):
        lb._validate_resume_record(p_zero, exp_mw, id_key="task")

    p_infra = tmp_path / "infra.json"
    p_infra.write_text(
        json.dumps({**exp_mw, "success": False, "steps": 0, "failure_reason": "port_start_timeout"}),
        encoding="utf-8",
    )
    assert lb._validate_resume_record(p_infra, exp_mw, id_key="task") is None

    exp_lb = {
        "benchmark": "libero",
        "suite": "libero_spatial",
        "task_id": 0,
        "init": 0,
        "blind_eval": True,
        "img_size": 128,
        "dual_view": True,
    }
    p_cross = tmp_path / "cross.json"
    p_cross.write_text(
        json.dumps({**exp_lb, "benchmark": "libero_plus", "success": True, "steps": 12}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="benchmark"):
        lb._validate_resume_record(p_cross, exp_lb, id_key="task_id")


def test_cli_rejects_invalid_libero_combos_and_duplicate_seeds(tmp_path):
    import contextlib
    import io
    import json
    import sys
    from pathlib import Path
    from unittest.mock import patch
    import pytest

    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    import eval_libero_route_a as lb
    import eval_route_a as ev

    def _run_cli(mod, argv):
        with contextlib.ExitStack() as stack:
            for fn in ("_load_env_file", "_side_ld_library_path", "_check_http_ready"):
                stack.enter_context(patch.object(mod, fn, return_value=True, create=True))
            stack.enter_context(patch.object(mod, "run_one_episode", side_effect=AssertionError("must not launch")))
            stack.enter_context(patch.object(sys, "argv", ["cli", "--out", str(tmp_path), "--workers", "1"] + argv))
            with contextlib.redirect_stdout(io.StringIO()):
                mod.main()

    for b in ("libero_plus", "libero_pro"):
        with pytest.raises(ValueError, match="requires explicit --split test"):
            _run_cli(lb, ["--benchmark", b, "--split", "validation"])
        with pytest.raises(ValueError, match="does not support --tasks"):
            _run_cli(lb, ["--benchmark", b, "--split", "test", "--tasks", "0"])
    with pytest.raises(ValueError, match="no standalone split='test'"):
        _run_cli(lb, ["--benchmark", "libero", "--split", "test"])
    with pytest.raises(ValueError, match="Duplicate job output key"):
        _run_cli(ev, ["--benchmark", "metaworld", "--tasks", "reach-v3", "--seeds", "0,0"])

    # Confirm mismatched existing record blocks --resume without overwriting it.
    ep_dir = tmp_path / "reach-v3_v0"
    ep_dir.mkdir(parents=True, exist_ok=True)
    orig = json.dumps({"benchmark": "metaworld", "task": "reach-v3", "variant": 0, "steps": 50, "success": True, "blind_eval": False})
    (ep_dir / "result.json").write_text(orig, encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        _run_cli(ev, ["--benchmark", "metaworld", "--tasks", "reach-v3", "--variant", "0", "--blind-eval", "--resume"])
    assert (ep_dir / "result.json").read_text(encoding="utf-8") == orig


def test_shake_rejects_unreachable_ik_detects_stall_drop_and_counts_cycles():
    import numpy as np
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime

    emb = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    def _mk(ik_reach: bool, move_mode: str, hold_after: bool):
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [0.40, 0.0, 0.30]
        moves = []

        class _SP(Direct6DoFPort):
            def __init__(self):
                super().__init__("http://127.0.0.1:0")
            def tcp_pose(self):
                return T.copy()
            def ik_check(self, chains, **kw):
                return {"results": [[{"reachable": ik_reach} for _ in c] for c in chains]}
            def move_tcp_6dof(self, target, **kw):
                moves.append(target.copy())
                if move_mode == "move":
                    T[:] = target
                    return True, T.copy()
                return False, T.copy()

        rt = GraspNetRuntime(_SP(), None, None, embodiment=emb, enable_dual_view=False)
        rt.held_id = 1
        rt.held_label = "bottle"
        rt.held_axis_reliable = True
        rt.held_principal_axis_tcp = np.array([0.0, 0.0, 1.0])
        rt.verify_holding = lambda **kw: (True if kw.get("use_vlm") else hold_after, "mock")
        return rt, moves

    rt_ik, m_ik = _mk(False, "stall", False)
    r_ik = rt_ik.shake(cycles=2)
    assert (not r_ik["ok"]) and r_ik["failed_stage"] == "ik_unreachable" and len(m_ik) == 0
    assert rt_ik.held_id == 1

    rt_dr, _ = _mk(True, "stall", False)
    r_dr = rt_dr.shake(cycles=2)
    assert (not r_dr["ok"]) and r_dr["failed_stage"] == "dropped" and r_dr["cycles_completed"] == 0
    assert rt_dr.held_id is None and rt_dr.held_axis_reliable is False

    rt_st, _ = _mk(True, "stall", True)
    r_st = rt_st.shake(cycles=2)
    assert (not r_st["ok"]) and r_st["failed_stage"] == "stalled" and r_st["cycles_completed"] == 0

    rt_ok, _ = _mk(True, "move", True)
    r_ok = rt_ok.shake(cycles=2)
    assert r_ok["ok"] is True and r_ok["cycles_completed"] == 2 and r_ok["max_swing_m"] >= 0.10


def test_move_held_rejects_conflicting_orientation_constraints_before_motion():
    import numpy as np
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime

    emb = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    moves = []
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [0.40, 0.0, 0.30]

    class _MP(Direct6DoFPort):
        def __init__(self):
            super().__init__("http://127.0.0.1:0")
        def tcp_pose(self):
            return T.copy()
        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in c] for c in chains]}
        def move_tcp_6dof(self, target, **kw):
            moves.append(target.copy())
            T[:] = target
            return True, T.copy()

    rt = GraspNetRuntime(_MP(), None, None, embodiment=emb, enable_dual_view=False)
    rt.held_id = 1
    rt.held_label = "bottle"
    rt.held_normal_tcp = np.array([1.0, 0.0, 0.0])
    rt.verify_holding = lambda **kw: (True, "mock")

    r1 = rt.move_held(upright=True, align_normal="up")
    assert (not r1["ok"]) and r1["failed_stage"] == "conflicting_orientation_constraints" and len(moves) == 0
    r2 = rt.move_held(upright=True, yaw_deg=30.0)
    assert (not r2["ok"]) and r2["failed_stage"] == "conflicting_orientation_constraints" and len(moves) == 0


def test_move_base_local_verifies_unrequested_dofs_and_tiny_stall():
    import math
    from steward.ego.specs import get_embodiment, get_simulator
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime

    sim = get_simulator("robocasa")
    emb = get_embodiment(sim.default_embodiment).to_planner_spec()

    def _run(req, actual, port_ret=False):
        class _BP(Direct6DoFPort):
            step_dt_s = 0.02
            def __init__(self):
                super().__init__("http://127.0.0.1:0")
                self._odom = (0.0, 0.0, 0.0)
            def odometry(self):
                return self._odom
            def move_base(self, *a, **kw):
                self._odom = actual
                return port_ret

        rt = GraspNetRuntime(_BP(), None, None, embodiment=emb, sim_spec=sim, enable_dual_view=False)
        return rt.move_base_local(*req)

    r_pos_drift = _run((0.0, 0.0, 90.0), (0.30, 0.0, math.pi / 2), False)
    assert (not r_pos_drift["ok"]) and (not r_pos_drift["reached_requested_target"]) and r_pos_drift["failed_stage"] == "position_drift"

    r_yaw_drift = _run((0.40, 0.0, 0.0), (0.40, 0.0, math.pi / 2), False)
    assert (not r_yaw_drift["ok"]) and (not r_yaw_drift["reached_requested_target"]) and r_yaw_drift["failed_stage"] == "yaw_drift"

    r_tiny = _run((0.01, 0.0, 0.0), (0.0, 0.0, 0.0), False)
    assert (not r_tiny["ok"]) and (not r_tiny["reached_requested_target"]) and r_tiny["failed_stage"] == "stalled"

    r_noop = _run((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), False)
    assert r_noop["ok"] is True and r_noop["reached_requested_target"] is True


def test_single_arm_pick_occupancy_guard_and_auto_switch():
    import numpy as np
    from steward.ego.specs import get_embodiment
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, TrackedObj

    emb = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    opens = []
    arms_st = {
        "left": {"tcp_root": np.eye(4), "gripper_closed_cmd": True, "gripper_width_m": 0.025},
        "right": {"tcp_root": np.eye(4), "gripper_closed_cmd": False, "gripper_width_m": 0.080},
    }
    arms_st["left"]["tcp_root"][:3, 3] = [0.55, 0.14, 0.90]
    arms_st["right"]["tcp_root"][:3, 3] = [0.55, -0.14, 0.90]

    class _BP(Direct6DoFPort):
        def __init__(self):
            super().__init__("http://127.0.0.1:0")
            self.active_arm = "left"
        def proprioception(self):
            return {"arms": {k: dict(v) for k, v in arms_st.items()}}
        def tcp_pose(self):
            return arms_st[self.active_arm]["tcp_root"].copy()
        def set_gripper(self, action, **kw):
            opens.append((self.active_arm, action))
            return {"state": action, "gap_m": 0.08, "holding": False}

    rt = GraspNetRuntime(_BP(), None, None, embodiment=emb, enable_dual_view=False)
    pts = np.array([[0.55, 0.14, 0.88]] * 10)
    rt.objects[3] = TrackedObj(id=3, label="cube", score=0.9, center=np.array([0.55, 0.14, 0.88]), size=np.array([0.04, 0.04, 0.04]), top_z=0.90, bottom_z=0.86, pts_base=pts, mask=np.zeros((1, 1), bool), box_xyxy=(0, 0, 1, 1))
    rt.use_arm("left")
    rt.held_id, rt.held_label = 1, "first"
    rt._save_arm_held()

    r_exp = rt.pick(3, arm="left")
    assert (not r_exp["ok"]) and r_exp["failed_stage"] == "occupied" and r_exp["held_id"] == 1
    assert opens == [] and "right" in r_exp["message"]

    # Cache conflict: held_id cached on left but physical gripper reports open.
    arms_st["left"]["gripper_closed_cmd"] = False
    r_conf = rt.pick(3, arm="left")
    assert (not r_conf["ok"]) and r_conf["failed_stage"] == "occupied_cache_conflict" and opens == []

    # Both arms occupied -> auto-select refuses without opening.
    arms_st["left"]["gripper_closed_cmd"] = True
    arms_st["right"]["gripper_closed_cmd"] = True
    arms_st["right"]["gripper_width_m"] = 0.025
    rt.use_arm("right")
    rt.held_id, rt.held_label = 2, "second"
    rt._save_arm_held()
    r_both = rt.pick(3)
    assert (not r_both["ok"]) and r_both["failed_stage"] == "occupied" and opens == []


def test_place_verifies_gripper_release_across_platforms():
    import numpy as np
    from steward.ego.specs import get_embodiment, get_simulator
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, TrackedObj

    for name in ("libero", "robocasa", "robotwin"):
        sim = get_simulator(name)
        emb = get_embodiment(sim.default_embodiment).to_planner_spec()
        is_bi = bool(emb.bimanual)
        z_t = 0.85 if name != "libero" else 0.10
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [0.55, 0.14 if is_bi else 0.0, z_t + 0.06]
        events = []

        class _JP(Direct6DoFPort):
            def __init__(self):
                super().__init__("http://127.0.0.1:0")
                self._trajectory_mode = is_bi
                self.min_hold_gap_m = 0.006
                self.finger_qpos_mode = "opening_sum"
                self.max_width_m = 0.08
                self.active_arm = "left" if is_bi else None
                self.jammed = True
                self.opened = False
            def proprioception(self):
                st = "open" if (self.opened and not self.jammed) else "closed"
                w = 0.080 if (self.opened and not self.jammed) else 0.025
                if is_bi:
                    return {"arms": {"left": {"tcp_root": T.copy(), "gripper_closed_cmd": not (self.opened and not self.jammed), "gripper_width_m": w}}}
                return {"gripper": {"state": st, "fingerQpos": [w / 2.0, -w / 2.0]}}
            def tcp_pose(self):
                return T.copy()
            def command(self, cmd):
                events.append(cmd)
                if isinstance(cmd, dict) and cmd.get("gripper") == "open":
                    self.opened = True
            def step(self, *a, **kw):
                return None
            def move_tcp_6dof(self, target, **kw):
                events.append("move")
                T[:] = target
                return True, False
            def move_tcp_collision_free(self, target, *a, **kw):
                events.append("move")
                T[:] = target
                return True, False

        p = _JP()
        rt = GraspNetRuntime(p, None, None, embodiment=emb, sim_spec=sim, enable_dual_view=False)
        pts = np.array([[0.55, 0.14 if is_bi else 0.0, z_t]] * 10)
        rt.objects[3] = TrackedObj(id=3, label="tray", score=0.9, center=pts[0], size=np.array([0.1, 0.1, 0.02]), top_z=z_t + 0.01, bottom_z=z_t - 0.01, pts_base=pts, mask=np.zeros((1, 1), bool), box_xyxy=(0, 0, 1, 1))
        rt.held_id = 1
        rt.held_label = "cup"
        rt.held_size = np.array([0.04, 0.04, 0.06])
        rt.verify_holding = lambda **kw: (True, "mock")
        rt._save_arm_held()

        r_jam = rt.place(3)
        assert (not r_jam["ok"]) and r_jam["failed_stage"] == "release_not_confirmed"
        assert r_jam["release_status"] == "not_released" and rt.held_id == 1
        assert 3 not in rt._placed_spots

        p.jammed = False
        p.opened = False
        r_ok = rt.place(3)
        assert r_ok["ok"] is True and r_ok["release_status"] == "confirmed"
        assert rt.held_id is None and 3 in rt._placed_spots


def test_interrupted_episode_quarantine_and_strict_trace_validation(tmp_path):
    import contextlib
    import json
    import sys
    from pathlib import Path
    from unittest.mock import MagicMock, patch
    import pytest

    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    import eval_libero_route_a as lb

    ep_dir = tmp_path / "libero_spatial_t1_i0"
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "eval.json").write_text(json.dumps({"lang": "turn", "success": False, "steps": 0}), encoding="utf-8")

    agent = MagicMock()
    agent.capture_raw.return_value = {"rgb": None}
    agent.last_rgb = None
    agent.observe.side_effect = [{"objects": []}, RuntimeError("synthetic post-action observer failure")]

    def _turn(*a, **kw):
        (ep_dir / "eval.json").write_text(json.dumps({"success": False, "steps": 78}), encoding="utf-8")
        return {"ok": True, "message": "turned"}

    agent.toggle_control.side_effect = _turn
    agent.state_summary.return_value = {}
    agent.progress_tracker.metrics.return_value = {}
    agent.physical_obs_snapshot.return_value = {}

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(lb.importlib.util, "find_spec", return_value=object()))
        stack.enter_context(patch.object(lb, "_free_port", return_value=1234))
        stack.enter_context(patch.object(lb, "_make_sam_client", return_value=None))
        stack.enter_context(patch.object(lb, "_propose_prompts", return_value=[]))
        stack.enter_context(patch.object(lb, "_choose_skill", return_value={"skill": "turn_on", "params": {"target_id": 3}}))
        stack.enter_context(patch.object(lb.subprocess, "Popen", return_value=MagicMock(poll=lambda: None)))
        url_m = stack.enter_context(patch.object(lb.urllib.request, "urlopen", return_value=MagicMock()))
        url_m.return_value.__enter__.return_value.status = 200
        stack.enter_context(patch("steward.ego.graspnet_runtime.GraspNetRuntime", return_value=agent))
        rec_int = lb.run_one_episode(
            suite="libero_spatial", task_id=1, init=0, npu_card=0,
            graspnet_url="http://localhost", sam3_url="", img_size=128,
            max_steps=600, max_calls=3, out_root=tmp_path, side_ld="", enable_dual_view=False,
        )
        assert rec_int["completed"] is False and rec_int["interrupted"] is True and rec_int["steps"] == 78

    assert not (ep_dir / "result.json").exists()
    q_row = json.loads((ep_dir / "interrupted_result.json").read_text(encoding="utf-8"))
    assert q_row["completed"] is False and q_row["interrupted"] is True and q_row["steps"] == 78

    # Strict skill_trace and 0-step evidence checks.
    exp = {
        "benchmark": "metaworld", "suite": None, "task": "reach-v3", "variant": 0,
        "blind_eval": True, "img_size": 360, "renderer": "tex_lit", "dual_view": True,
        "requested_max_steps": 500, "requested_max_calls": None,
    }
    p_bad_trace = tmp_path / "bad_trace.json"
    p_bad_trace.write_text(json.dumps({**exp, "effective_max_steps": 500, "effective_max_calls": 15, "steps": 10, "success": True, "skill_trace": [None]}), encoding="utf-8")
    with pytest.raises(ValueError, match="skill_trace"):
        lb._validate_resume_record(p_bad_trace, exp, id_key="task", require_effective_budget=True)

    p_zero_ok = tmp_path / "zero_ok.json"
    p_zero_ok.write_text(json.dumps({**exp, "effective_max_steps": 500, "effective_max_calls": 15, "steps": 0, "success": True, "success_step": None, "skill_trace": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="success_step"):
        lb._validate_resume_record(p_zero_ok, exp, id_key="task", require_effective_budget=True)

    p_int = tmp_path / "int.json"
    p_int.write_text(json.dumps({**exp, "effective_max_steps": 500, "effective_max_calls": 15, "steps": 10, "success": False, "interrupted": True, "completed": False}), encoding="utf-8")
    assert lb._validate_resume_record(p_int, exp, id_key="task", require_effective_budget=True) is None


def test_effective_budget_resume_verification_and_libero_cli_guards(tmp_path):
    import contextlib
    import io
    import json
    import sys
    from pathlib import Path
    from unittest.mock import patch
    import pytest

    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    import eval_libero_route_a as lb
    import eval_route_a as ev

    def _run_cli(mod, argv):
        with contextlib.ExitStack() as stack:
            for fn in ("_load_env_file", "_side_ld_library_path", "_check_http_ready"):
                stack.enter_context(patch.object(mod, fn, return_value=True, create=True))
            stack.enter_context(patch.object(mod, "run_one_episode", side_effect=AssertionError("must not launch")))
            stack.enter_context(patch.object(sys, "argv", ["cli", "--out", str(tmp_path), "--workers", "1"] + argv))
            with contextlib.redirect_stdout(io.StringIO()):
                mod.main()

    with pytest.raises(ValueError, match="requires explicit --split test"):
        _run_cli(lb, ["--benchmark", "libero_plus", "--suite", "libero_spatial"])
    with pytest.raises(ValueError, match="does not support overriding --init"):
        _run_cli(lb, ["--benchmark", "libero_plus", "--split", "test", "--indices", "0", "--init", "9"])
    with pytest.raises(ValueError, match="out of bounds"):
        _run_cli(lb, ["--benchmark", "libero_plus", "--split", "test", "--indices", "0,9999"])
    with pytest.raises(ValueError, match="does not support --indices"):
        _run_cli(lb, ["--benchmark", "libero", "--indices", "9"])

    # Budget mismatch on LIBERO 98-step record when --max-steps 50 requested.
    ld = tmp_path / "libero_goal_t7_i0"
    ld.mkdir(parents=True, exist_ok=True)
    (ld / "result.json").write_text(json.dumps({
        "benchmark": "libero", "suite": "libero_goal", "task_id": 7, "init": 0,
        "blind_eval": True, "img_size": 128, "dual_view": True,
        "requested_max_steps": 600, "effective_max_steps": 600,
        "requested_max_calls": 10, "effective_max_calls": 10,
        "steps": 98, "success": True, "success_step": 98, "skill_trace": [{"skill": "turn_on"}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="requested_max_steps"):
        _run_cli(lb, ["--benchmark", "libero", "--suite", "libero_goal", "--tasks", "7", "--resume", "--max-steps", "50"])

    # Budget mismatch on Meta-World 350-step record missing effective budget fields.
    md = tmp_path / "reach-v3_v0"
    md.mkdir(parents=True, exist_ok=True)
    (md / "result.json").write_text(json.dumps({
        "benchmark": "metaworld", "suite": None, "task": "reach-v3", "variant": 0,
        "blind_eval": True, "img_size": 480, "renderer": "tex_lit", "dual_view": True,
        "steps": 350, "success": True, "success_step": 350, "skill_trace": [],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="requested_max_steps"):
        _run_cli(ev, ["--benchmark", "metaworld", "--tasks", "reach-v3", "--variant", "0", "--blind-eval", "--resume", "--max-steps", "50", "--max-calls", "1"])


def test_libero_episode_over_counts_final_call_and_preflight_robosuite(tmp_path):
    import contextlib
    import json
    import sys
    from pathlib import Path
    from unittest.mock import MagicMock, patch

    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    import eval_libero_route_a as lb

    # Missing robosuite -> infra_error quarantined, no result.json written.
    with patch.object(lb.importlib.util, "find_spec", return_value=None):
        r_inf = lb.run_one_episode(
            suite="libero_goal", task_id=7, init=0, npu_card=0,
            graspnet_url="http://localhost", sam3_url="", img_size=128,
            max_steps=600, max_calls=3, out_root=tmp_path, side_ld="", enable_dual_view=False,
        )
    assert r_inf["infra_error"] is True and "robosuite" in r_inf["failure_reason"]
    assert not (tmp_path / "libero_goal_t7_i0" / "result.json").exists()
    assert (tmp_path / "libero_goal_t7_i0" / "interrupted_result.json").exists()

    # EpisodeOver on final turn_on must count actual_calls == 1.
    ep2 = tmp_path / "libero_goal_t3_i0"
    ep2.mkdir(parents=True, exist_ok=True)
    (ep2 / "eval.json").write_text(json.dumps({"lang": "turn", "success": False, "steps": 0}), encoding="utf-8")
    agent = MagicMock()
    agent.capture_raw.return_value = {"rgb": None}
    agent.last_rgb = None
    agent.observe.return_value = {"objects": []}

    def _finish_409(*a, **kw):
        (ep2 / "eval.json").write_text(json.dumps({"success": True, "success_step": 42, "steps": 42}), encoding="utf-8")
        raise RuntimeError("HTTP Error 409: Conflict")

    agent.toggle_control.side_effect = _finish_409
    agent.state_summary.return_value = {}
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(lb.importlib.util, "find_spec", return_value=object()))
        stack.enter_context(patch.object(lb, "_free_port", return_value=1235))
        stack.enter_context(patch.object(lb, "_make_sam_client", return_value=None))
        stack.enter_context(patch.object(lb, "_propose_prompts", return_value=[]))
        stack.enter_context(patch.object(lb, "_choose_skill", return_value={"skill": "turn_on", "params": {"target_id": 5}}))
        stack.enter_context(patch.object(lb.subprocess, "Popen", return_value=MagicMock(poll=lambda: None)))
        url_m = stack.enter_context(patch.object(lb.urllib.request, "urlopen", return_value=MagicMock()))
        url_m.return_value.__enter__.return_value.status = 200
        stack.enter_context(patch("steward.ego.graspnet_runtime.GraspNetRuntime", return_value=agent))
        r_ok = lb.run_one_episode(
            suite="libero_goal", task_id=3, init=0, npu_card=0,
            graspnet_url="http://localhost", sam3_url="", img_size=128,
            max_steps=600, max_calls=3, out_root=tmp_path, side_ld="", enable_dual_view=False,
        )
    assert r_ok["success"] is True and r_ok["actual_calls"] == 1 and r_ok["completed"] is True
    assert r_ok["last_frame_captured"] is False and (ep2 / "result.json").exists()


def test_skill_preconditions_residuals_and_drop_cleanup():
    import numpy as np
    from steward.ego.specs import get_embodiment, get_simulator
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, TrackedObj

    # 1) push_to(id, id) rejected; distinct close IDs remain ok.
    sim_mw = get_simulator("metaworld")
    emb_mw = get_embodiment(sim_mw.default_embodiment).to_planner_spec()
    c = np.array([0.02, 0.65, 0.20])
    pts = c + np.array([[x, y, z] for x in np.linspace(-0.02, 0.02, 4) for y in np.linspace(-0.02, 0.02, 4) for z in (-0.015, 0.015)])
    moves = []

    class _P(Direct6DoFPort):
        def __init__(self):
            super().__init__("http://127.0.0.1:0")
            self.T = np.eye(4)
            self.T[:3, 3] = c.copy()
        def tcp_pose(self):
            return self.T.copy()
        def proprioception(self):
            return {"gripper": {"state": "open", "fingerQpos": [0.04, -0.04]}}
        def set_gripper(self, action, **kw):
            return {"state": action, "gap_m": 0.025, "holding": True}
        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": False} for _ in ch] for ch in chains]}
        def move_tcp_6dof(self, t, **kw):
            moves.append(t.copy())
            return False, False
        def move_tcp_collision_free(self, t, *a, **kw):
            moves.append(t.copy())
            return False, False

    p_mw = _P()
    rt_mw = GraspNetRuntime(p_mw, None, None, embodiment=emb_mw, sim_spec=sim_mw, enable_dual_view=False)
    rt_mw.scene_pts_base = pts.copy()
    rt_mw.T_base_cam_cv = np.eye(4)
    rt_mw.T_base_cam_cv[:3, 3] = [0.0, 0.0, 0.35]
    rt_mw.objects[3] = TrackedObj(id=3, label="knob", score=0.95, center=c, size=np.array([0.04, 0.04, 0.03]), top_z=0.215, bottom_z=0.185, pts_base=pts, mask=np.zeros((1, 1), bool), box_xyxy=(0, 0, 1, 1))
    rt_mw.objects[4] = TrackedObj(id=4, label="goal", score=0.95, center=c + np.array([0.005, 0.0, 0.0]), size=np.array([0.04, 0.04, 0.03]), top_z=0.215, bottom_z=0.185, pts_base=pts, mask=np.zeros((1, 1), bool), box_xyxy=(0, 0, 1, 1))
    r_self = rt_mw.push_to(3, 3)
    assert (not r_self["ok"]) and r_self["failed_stage"] == "same_target_and_dest"
    assert rt_mw.push_to(3, 4)["ok"] is True

    # 2) press(down) refuses IK unreachable with 0 motions.
    r_pr = rt_mw.press(3, direction="down")
    assert (not r_pr["ok"]) and r_pr["failed_stage"] == "ik_unreachable" and len(moves) == 0

    # 3) pinch_rotate rejects stationary rotation.
    sim_lb = get_simulator("libero")
    emb_lb = get_embodiment(sim_lb.default_embodiment).to_planner_spec()
    c_lb = np.array([0.55, 0.0, 0.10])
    pts_lb = c_lb + np.array([[x, y, z] for x in np.linspace(-0.02, 0.02, 4) for y in np.linspace(-0.02, 0.02, 4) for z in (-0.015, 0.015)])
    p_lb = _P()
    p_lb.T[:3, 3] = c_lb + [0.0, 0.0, 0.12]
    p_lb.ik_check = lambda chains, **kw: {"results": [[{"reachable": True} for _ in ch] for ch in chains]}
    _orig_m = p_lb.move_tcp_6dof
    _rot_calls = [0]
    def _approach_then_freeze(t, *a, **kw):
        _rot_calls[0] += 1
        if _rot_calls[0] <= 2:
            p_lb.T = np.asarray(t, dtype=np.float64).copy()
            return True, False
        return _orig_m(t, **kw)
    p_lb.move_tcp_6dof = _approach_then_freeze
    p_lb.move_tcp_collision_free = _approach_then_freeze
    rt_lb = GraspNetRuntime(p_lb, None, None, embodiment=emb_lb, sim_spec=sim_lb, enable_dual_view=False)
    rt_lb.scene_pts_base = pts_lb.copy()
    rt_lb.T_base_cam_cv = np.eye(4)
    rt_lb.T_base_cam_cv[:3, 3] = [0.0, 0.0, 0.35]
    rt_lb.is_holding = lambda: True
    rt_lb.objects[3] = TrackedObj(id=3, label="knob", score=0.95, center=c_lb, size=np.array([0.04, 0.04, 0.03]), top_z=0.115, bottom_z=0.085, pts_base=pts_lb, mask=np.zeros((1, 1), bool), box_xyxy=(0, 0, 1, 1))
    r_rot = rt_lb.toggle_control(3)
    assert (not r_rot["ok"]) and r_rot["failed_stage"] == "rotation_failed" and r_rot["actual_rot_deg"] == 0.0

    # 4) shake rejects orthogonal motion & recenter drift, passes normal.
    emb_rt = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    for mode, want_ok, want_stage in [("normal", True, None), ("orthogonal", False, "axis_mismatch"), ("drift", False, "recenter_drift")]:
        T0 = np.eye(4)
        T0[:3, 3] = [0.55, 0.14, 0.96]
        start = T0.copy()
        cnt = [0]

        class _ShP(Direct6DoFPort):
            def __init__(self):
                super().__init__("http://127.0.0.1:0")
            def tcp_pose(self):
                return T0.copy()
            def ik_check(self, chains, **kw):
                return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}
            def move_tcp_6dof(self, t, **kw):
                v = t.copy()
                if mode == "orthogonal":
                    v[2, 3] = start[2, 3] + (v[1, 3] - start[1, 3])
                    v[1, 3] = start[1, 3]
                if mode == "drift" and cnt[0] == 5:
                    v[0, 3] += 0.15
                cnt[0] += 1
                T0[:] = v
                return True, False

        rt_s = GraspNetRuntime(_ShP(), None, None, embodiment=emb_rt, enable_dual_view=False)
        rt_s.held_id = 7
        rt_s.held_label = "bottle"
        rt_s._save_arm_held()
        rt_s.verify_holding = lambda **kw: (True, "mock")
        res_s = rt_s.shake(axis="horizontal", cycles=2, amplitude_m=0.08)
        assert res_s["ok"] is want_ok and res_s.get("failed_stage") == want_stage

    # 5) move_held clears cached held_id on confirmed pre-motion drop.
    rt_mh = GraspNetRuntime(p_lb, None, None, embodiment=emb_rt, enable_dual_view=False)
    rt_mh.held_id = 7
    rt_mh.held_label = "bottle"
    rt_mh._save_arm_held()
    rt_mh.verify_holding = lambda **kw: (False, "open")
    r_mh = rt_mh.move_held(dz_m=0.10)
    assert (not r_mh["ok"]) and rt_mh.held_id is None and rt_mh._arm_held["left"]["held_id"] is None

    # 6) dual_arm_move clears only the lost arm on open/slip and reports hold_lost.
    for right_mode, want_ok in [("closed", True), ("open", False), ("slip", False)]:
        arms_d = {
            "left": {"tcp_root": np.eye(4), "gripper_closed_cmd": True, "gripper_width_m": 0.025},
            "right": {"tcp_root": np.eye(4), "gripper_closed_cmd": True, "gripper_width_m": 0.025},
        }
        arms_d["left"]["tcp_root"][:3, 3] = [0.55, 0.14, 0.90]
        arms_d["right"]["tcp_root"][:3, 3] = [0.55, -0.14, 0.90]

        class _DM(Direct6DoFPort):
            def __init__(self):
                super().__init__("http://127.0.0.1:0")
                self._trajectory_mode = True
            def proprioception(self):
                return {"arms": {k: dict(v) for k, v in arms_d.items()}}
            def ik_check(self, chains, **kw):
                return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}
            def step(self, *a, **kw):
                return 0.05
            def command(self, cmd):
                for s in ("left", "right"):
                    if s in (cmd.get("arms") or {}):
                        arms_d[s]["tcp_root"] = np.asarray(cmd["arms"][s]["tcp"], dtype=np.float64)
                if right_mode == "open":
                    arms_d["right"]["gripper_closed_cmd"] = False
                    arms_d["right"]["gripper_width_m"] = 0.09
                elif right_mode == "slip":
                    arms_d["right"]["gripper_width_m"] = 0.0

        rt_dm = GraspNetRuntime(_DM(), None, None, embodiment=emb_rt, enable_dual_view=False)
        for i, side in enumerate(("left", "right")):
            rt_dm.use_arm(side)
            rt_dm.held_id = i + 1
            rt_dm.held_label = "bottle"
            rt_dm._save_arm_held()
        r_dm = rt_dm.dual_arm_move(dz_m=0.10)
        assert r_dm["ok"] is want_ok
        assert rt_dm._arm_held["left"]["held_id"] == 1
        if want_ok:
            assert rt_dm._arm_held["right"]["held_id"] == 2
        else:
            assert r_dm["failed_stage"] == "hold_lost" and r_dm["hold_lost_arms"] == ["right"]
            assert rt_dm._arm_held["right"]["held_id"] is None


def test_review_787_a1_a8_runtime_regressions():
    """Formal regression tests for review_full_787.md groups A1-A8."""
    import numpy as np
    from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, TrackedObj
    from steward.ego.specs import get_embodiment, get_simulator

    def _make_rt(sim_name, xyz, *, trajectory=False):
        sim = get_simulator(sim_name)
        emb = get_embodiment(sim.default_embodiment).to_planner_spec()
        c = np.asarray(xyz, dtype=np.float64)
        events = []

        class _MockP(Direct6DoFPort):
            def __init__(self):
                super().__init__("http://127.0.0.1:0")
                self._trajectory_mode = trajectory
                self.min_hold_gap_m = 0.006
                self.finger_qpos_mode = "opening_sum"
                self.max_width_m = 0.08
                self.active_arm = "left" if emb.bimanual else None
                self.arms = {
                    "left": {"tcp_root": np.eye(4), "gripper_closed_cmd": False, "gripper_width_m": 0.08},
                    "right": {"tcp_root": np.eye(4), "gripper_closed_cmd": False, "gripper_width_m": 0.08},
                }
                self.arms["left"]["tcp_root"][:3, 3] = c + [0.0, 0.0, 0.12]
                self.arms["right"]["tcp_root"][:3, 3] = np.array([c[0], -0.14, c[2] + 0.12])
                self.prop_fn = None
                self.move_fn = None
                self.grip_fn = None
                self.step_fn = None

            def odometry(self):
                return (0.0, 0.0, 0.0)

            def tcp_pose(self, *a):
                side = self.active_arm or "left"
                return self.arms[side]["tcp_root"].copy()

            def proprioception(self):
                if self.prop_fn is not None:
                    return self.prop_fn()
                side = self.active_arm or "left"
                st = "closed" if self.arms[side]["gripper_closed_cmd"] else "open"
                w = self.arms[side]["gripper_width_m"]
                return {"arms": self.arms, "gripper": {"state": st, "fingerQpos": [] if w is None else [w / 2.0, -w / 2.0]}}

            def ik_check(self, chains, **kw):
                return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

            def command(self, cmd):
                events.append(cmd)

            def step(self, *a, **kw):
                if self.step_fn is not None:
                    self.step_fn()
                return 0.05

            def move_tcp_6dof(self, t, *a, **kw):
                if self.move_fn is not None:
                    return self.move_fn(t, *a, **kw)
                events.append("move")
                side = self.active_arm or "left"
                self.arms[side]["tcp_root"] = np.asarray(t, dtype=np.float64).copy()
                return True, {}

            def move_tcp_collision_free(self, t, *a, **kw):
                return self.move_tcp_6dof(t, *a, **kw)

            def set_gripper(self, action, **kw):
                if self.grip_fn is not None:
                    return self.grip_fn(action, **kw)
                events.append(action)
                side = self.active_arm or "left"
                self.arms[side]["gripper_closed_cmd"] = (action == "close")
                return {"state": action, "gap_m": self.arms[side]["gripper_width_m"], "holding": action == "close"}

        p = _MockP()
        rt = GraspNetRuntime(p, None, None, embodiment=emb, sim_spec=sim, enable_dual_view=False)
        pts = c + np.array([[x, y, z] for x in np.linspace(-0.02, 0.02, 5) for y in np.linspace(-0.02, 0.02, 5) for z in (-0.015, 0.015)])
        rt.scene_pts_base = pts.copy()
        rt.T_base_cam_cv = np.eye(4)
        rt.T_base_cam_cv[:3, 3] = [0.0, 0.0, 0.35]
        rt.objects[3] = TrackedObj(
            id=3, label="bowl", score=0.95, center=c, size=np.array([0.06, 0.06, 0.04]),
            top_z=c[2] + 0.02, bottom_z=c[2] - 0.02, pts_base=pts, mask=np.zeros((16, 16), bool), box_xyxy=(1, 1, 8, 8),
        )
        return rt, p, events

    # A1: gap_missing -> unverified, retains held_id across move_held/place/shake/pour; no open command sent.
    for sim_name in ("libero", "robocasa", "metaworld", "robotwin"):
        for skill in ("move_held", "place", "shake", "pour"):
            rt, p, ev = _make_rt(sim_name, [0.55, 0.0, 0.1 if sim_name == "libero" else 0.9])
            p.arms["left"].update(gripper_closed_cmd=True, gripper_width_m=None)
            rt.held_id, rt.held_label, rt.held_status = 1, "cup", "holding"
            rt._save_arm_held()
            assert rt.verify_holding() == (False, "gap_missing")
            res = getattr(rt, skill)(*([3] if skill in ("place", "pour") else []))
            assert (not res["ok"]) and rt.held_id == 1 and rt.held_label == "cup"
            assert rt.held_status == "unverified" and "open" not in ev

    # A1: open + missing / 66->66 / 25->25 -> unverified, retains held_id on next skill.
    for case, init_w, post_w in [("missing", 0.025, None), ("unchanged_wide", 0.066, 0.066), ("jam_25", 0.025, 0.025)]:
        rt, p, ev = _make_rt("robotwin", [0.55, 0.14, 0.85], trajectory=True)
        rt.held_id, rt.held_label, rt.held_size, rt.held_status = 1, "cup", np.array([0.04, 0.04, 0.06]), "holding"
        rt._save_arm_held()
        p.arms["left"].update(gripper_closed_cmd=True, gripper_width_m=init_w)
        def _g_open(action, _pw=post_w, **kw):
            ev.append(action)
            p.arms["left"].update(gripper_closed_cmd=(action == "close"), gripper_width_m=_pw)
            return {"state": action, "gap_m": _pw}
        p.grip_fn = _g_open
        r_pl = rt.place(3)
        assert (not r_pl["ok"]) and r_pl["release_status"] == "unverified", (case, r_pl)
        assert rt.held_id == 1 and rt.held_status == "unverified" and 3 not in rt._placed_spots
        r_mv = rt.move_held(dz_m=0.1)
        assert (not r_mv["ok"]) and rt.held_id == 1 and rt.held_status == "unverified"

    # A1: bounded settle wait confirms slow-opening jaw (0.022 -> 0.023 -> 0.088), normal 25->80 confirms immediately.
    for seq in ([0.023, 0.023, 0.088], [0.080]):
        rt, p, ev = _make_rt("robotwin", [0.55, 0.14, 0.85], trajectory=True)
        rt.held_id, rt.held_label, rt.held_size, rt.held_status = 1, "cup", np.array([0.04, 0.04, 0.06]), "holding"
        rt._save_arm_held()
        p.arms["left"].update(gripper_closed_cmd=True, gripper_width_m=0.022 if len(seq) > 1 else 0.025)
        idx = [0]
        def _g_seq(action, **kw):
            ev.append(action)
            p.arms["left"]["gripper_closed_cmd"] = (action == "close")
            if action == "open":
                p.arms["left"]["gripper_width_m"] = seq[0]
        def _step_seq():
            if not p.arms["left"]["gripper_closed_cmd"]:
                idx[0] = min(idx[0] + 1, len(seq) - 1)
                p.arms["left"]["gripper_width_m"] = seq[idx[0]]
        p.grip_fn = _g_seq
        p.step_fn = _step_seq
        r_ok = rt.place(3)
        assert r_ok["ok"] is True and r_ok["release_status"] == "confirmed", (seq, r_ok)
        assert rt.held_id is None and 3 in rt._placed_spots

    # A2: dual_arm_move substep-0 drop halts before substep-1; tracking fail + drop keeps motion stage & clears only lost arm.
    for mode in ("lost_at_mid", "lost_and_stalled"):
        rt, p, ev = _make_rt("robotwin", [0.55, 0.14, 0.85], trajectory=True)
        for i, side in enumerate(("left", "right")):
            rt.use_arm(side)
            rt.held_id, rt.held_label, rt.held_status = i + 1, "bottle", "holding"
            rt._save_arm_held()
            p.arms[side].update(gripper_closed_cmd=True, gripper_width_m=0.025)
        cmds = []
        def _cmd(c, _m=mode):
            cmds.append(c)
            if _m != "lost_and_stalled":
                for s in ("left", "right"):
                    if s in (c.get("arms") or {}):
                        p.arms[s]["tcp_root"] = np.asarray(c["arms"][s]["tcp"], dtype=np.float64)
            p.arms["right"].update(gripper_closed_cmd=False, gripper_width_m=0.09)
        p.command = _cmd
        r_dm = rt.dual_arm_move(dz_m=0.12)
        assert (not r_dm["ok"]) and len(cmds) == 1
        assert r_dm["hold_lost_arms"] == ["right"]
        assert rt._arm_held["left"]["held_id"] == 1 and rt._arm_held["right"]["held_id"] is None
        assert r_dm["stage"] == ("substep_0_hold_lost" if mode == "lost_at_mid" else "substep_0_tracking")

    # A3: open_articulated & toggle_control resolve executing arm BEFORE occupancy check (left/right swap, 0 opens).
    for occ_side in ("right", "left"):
        rt, p, ev = _make_rt("robotwin", [0.55, -0.14, 0.85], trajectory=True)
        rt.use_arm(occ_side)
        rt.held_id, rt.held_label, rt.held_status = 1, "cup", "holding"
        rt._save_arm_held()
        p.arms[occ_side].update(gripper_closed_cmd=True, gripper_width_m=0.025)
        rt.use_arm("left")
        from types import SimpleNamespace
        rt.graspnet = SimpleNamespace(propose=lambda *a, **kw: [])
        rt._augment_with_wrist_view = lambda obj: obj.pts_base
        r_op = rt.open_articulated(3, arm="right")
        if occ_side == "right":
            assert (not r_op["ok"]) and r_op["failed_stage"] == "occupied" and r_op["held_status"] == "holding"
            assert "open" not in ev
        else:
            assert r_op.get("failed_stage") != "occupied"

    rt_tc, p_tc, ev_tc = _make_rt("libero", [0.55, 0.0, 0.10])
    rt_tc.held_id, rt_tc.held_label, rt_tc.held_status = 1, "cup", "holding"
    p_tc.arms["left"].update(gripper_closed_cmd=True, gripper_width_m=0.025)
    r_tc = rt_tc.toggle_control(3, state="on")
    assert (not r_tc["ok"]) and r_tc["failed_stage"] == "occupied" and rt_tc.held_id == 1 and "open" not in ev_tc

    # A4: pick rejects lateral 5cm drift with 0 Z lift.
    rt_pk, p_pk, ev_pk = _make_rt("robotwin", [0.55, 0.14, 0.85], trajectory=True)
    T_pre_pk = np.eye(4); T_pre_pk[:3, 3] = [0.55, 0.14, 0.96]
    T_g_pk = np.eye(4); T_g_pk[:3, 3] = [0.55, 0.14, 0.873]
    rt_pk.graspnet = SimpleNamespace(propose=lambda *a, **kw: [])
    rt_pk._augment_with_wrist_view = lambda obj: obj.pts_base
    from steward.ego.graspnet_planner import GraspPlan
    rt_pk._plan_with_relax = lambda *a, **kw: ([GraspPlan(T_pre=T_pre_pk, T_grasp=T_g_pk, T_lift=T_pre_pk, width_m=0.05, score=0.9, clearance_m=0.05, ik_ok=True)], {})
    def _mv_drift(t, *a, **kw):
        if "close" in ev_pk:
            p_pk.arms["left"]["tcp_root"][0, 3] = 0.60
            return False, {}
        p_pk.arms["left"]["tcp_root"] = np.asarray(t, dtype=np.float64).copy()
        return True, {}
    p_pk.move_fn = _mv_drift
    p_pk.grip_fn = lambda a, **kw: (ev_pk.append(a), p_pk.arms["left"].update(gripper_closed_cmd=(a == "close"), gripper_width_m=0.025 if a == "close" else 0.09), {"state": a, "gap_m": 0.025})[2]
    r_pk = rt_pk.pick(3, arm="left")
    assert (not r_pk["ok"]) and rt_pk.held_id is None

    # A5: place refuses off-target open across into/at/on.
    for mode in ("into", "at", "on"):
        rt_pl, p_pl, ev_pl = _make_rt("libero", [0.55, 0.0, 0.10])
        rt_pl.held_id, rt_pl.held_label, rt_pl.held_size, rt_pl.held_status = 1, "cup", np.array([0.04, 0.04, 0.06]), "holding"
        p_pl.arms["left"].update(gripper_closed_cmd=True, gripper_width_m=0.025)
        def _mv_off(t, *a, **kw):
            p_pl.arms["left"]["tcp_root"] = np.asarray(t, dtype=np.float64).copy()
            p_pl.arms["left"]["tcp_root"][0, 3] += 0.135
            return False, {}
        p_pl.move_fn = _mv_off
        r_pl = rt_pl.place(3, mode=mode)
        assert (not r_pl["ok"]) and r_pl["failed_stage"] == "place_not_reached" and "open" not in ev_pl

    # A6: toggle_control pinch_rotate refuses close/rotate on failed approach.
    rt_a6, p_a6, ev_a6 = _make_rt("libero", [0.55, 0.0, 0.10])
    p_a6.move_fn = lambda t, *a, **kw: (False, {})
    r_a6 = rt_a6.toggle_control(3, state="on")
    assert (not r_a6["ok"]) and r_a6["failed_stage"] == "approach_failed" and "close" not in ev_a6

    # A7: pour refuses hover miss and zero-tilt motion.
    rt_pr, p_pr, ev_pr = _make_rt("robotwin", [0.55, 0.14, 0.85], trajectory=True)
    rt_pr.held_id, rt_pr.held_label, rt_pr.held_status = 1, "cup", "holding"
    p_pr.arms["left"].update(gripper_closed_cmd=True, gripper_width_m=0.025)
    p_pr.move_fn = lambda t, *a, **kw: (False, {})
    r_pr = rt_pr.pour(3)
    assert (not r_pr["ok"]) and r_pr["status"] == "not_executed" and r_pr["motion_ok"] is False

    # A8: _rigid_transform_scene_after_base_move transforms _wrist_inspect_pts and _placed_spots (translation + 90deg yaw) & clears _miss_spots.
    rt_a8, p_a8, _ = _make_rt("robocasa", [0.55, 0.14, 0.85])
    rt_a8._wrist_inspect_pts = [np.array([0.55, 0.14, 0.85])]
    rt_a8._placed_spots = {3: [np.array([0.55, 0.14])]}
    rt_a8._miss_spots = {3: [np.array([0.55, 0.14, 0.85])]}
    rt_a8._rigid_transform_scene_after_base_move((0.0, 0.0, 0.0), (0.20, 0.0, 0.0))
    assert np.allclose(rt_a8._wrist_inspect_pts[0], [0.35, 0.14, 0.85], atol=1e-6)
    assert np.allclose(rt_a8._placed_spots[3][0], [0.35, 0.14], atol=1e-6)
    assert rt_a8._miss_spots == {}
    import math
    rt_a8._rigid_transform_scene_after_base_move((0.20, 0.0, 0.0), (0.20, 0.0, math.pi / 2.0))
    assert np.allclose(rt_a8._wrist_inspect_pts[0], [0.14, -0.35, 0.85], atol=1e-5)
    assert np.allclose(rt_a8._placed_spots[3][0], [0.14, -0.35], atol=1e-5)


def test_review_787_b1_b7_eval_and_retry_regressions(tmp_path):
    """Formal regression tests for review_full_787.md groups B1-B7."""
    import contextlib
    import io
    import json
    import sys
    from pathlib import Path
    from unittest.mock import MagicMock, patch
    import numpy as np
    import pytest

    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    import eval_libero_route_a as lb
    import eval_route_a as g
    import steward.ego.graspnet_runtime as gr
    from steward.ego.specs import get_embodiment, get_simulator

    def _run_generic(case, out_dir):
        tag = out_dir / "task_v0"
        tag.mkdir(parents=True, exist_ok=True)
        ep = tag / "eval.json"
        ep.write_text(json.dumps({"lang": "turn", "success": False, "steps": 0, "horizon_steps": 600}), encoding="utf-8")
        agent = MagicMock()
        agent.capture_raw.return_value = {"rgb": None}
        agent.last_som_rgb = agent.last_rgb = agent.last_observe_diag = None
        agent.last_extra_som_rgbs = {}
        agent.observe.return_value = {"objects": [], "som_rgb": np.zeros((16, 16, 3), dtype=np.uint8)}
        agent.state_summary.return_value = {}
        agent.progress_tracker.metrics.return_value = {}
        agent.physical_obs_snapshot.return_value = {}
        actions = []

        def _act(*a, **kw):
            actions.append(kw)
            ep.write_text(json.dumps({"lang": "turn", "success": False, "steps": 15 * len(actions), "horizon_steps": 600}), encoding="utf-8")
            if case == "missing_final":
                ep.unlink()
            elif case == "bad_final":
                ep.write_text("{", encoding="utf-8")
            elif case == "action_error":
                raise RuntimeError("boom after move")
            elif case == "connection":
                raise ConnectionError("port disconnected")
            return {"ok": True, "message": "done"}

        agent.toggle_control.side_effect = agent.pick.side_effect = agent.press.side_effect = _act

        def _choose(*a, **kw):
            if case == "llm_down":
                raise RuntimeError("llm offline")
            if case == "bad_bool":
                return {"skill": "pick", "params": {"target_id": 3, "lift": "false"}}
            if case == "invalid_inspect":
                return {"skill": "inspect", "params": {"target_id": "oops"}}
            return {"skill": "turn_on", "params": {"target_id": 3}}

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(g, "_free_port", return_value=1234))
            stack.enter_context(patch.object(g, "_make_sam_client", return_value=None))
            stack.enter_context(patch.object(g.subprocess, "Popen", return_value=MagicMock(poll=lambda: None)))
            stack.enter_context(patch.object(g, "_propose_prompts_generic", return_value=[]))
            stack.enter_context(patch.object(g, "_choose_skill_generic", side_effect=_choose))
            stack.enter_context(patch.object(g, "_check_http_ready", return_value=True))
            stack.enter_context(patch.object(g, "_build_spatial_frame_note", return_value=""))
            stack.enter_context(patch.object(gr.GraspNetRuntime, "from_port_identity", return_value=agent))
            with contextlib.redirect_stdout(io.StringIO()):
                rec = g.run_one_episode(
                    sim_spec=get_simulator("metaworld"), task="task", variant=0, suite=None,
                    renderer="tex_lit", save_video=False, frame_dt=0.1, video_fps=10,
                    task_texts={}, blind_eval=True, npu_card=0, graspnet_url="http://localhost",
                    sam3_url="", img_size=128, max_steps=600, max_calls=1, out_root=out_dir,
                    side_ld="", enable_dual_view=False,
                )
        return rec, actions, tag

    # B1: action_calls charged at dispatch so max_calls=1 stops after 1 exception.
    rec_b1, acts_b1, _ = _run_generic("action_error", tmp_path / "b1")
    assert len(acts_b1) == 1 and rec_b1["steps"] == 15

    # B2: missing/corrupt eval.json quarantines as interrupted, never completed=True.
    for b2_case in ("missing_final", "bad_final"):
        rec_b2, _, tag_b2 = _run_generic(b2_case, tmp_path / f"b2_{b2_case}")
        assert rec_b2["completed"] is False and rec_b2["steps"] == 0
        assert not (tag_b2 / "result.json").exists() and (tag_b2 / "interrupted_result.json").exists()

    # B3: attempt archiving + attempt_index.json prevents stale 47-step resume after interrupted rerun; rejects invalid success_step.
    b3_dir = tmp_path / "b3"
    b3_tag = b3_dir / "libero_spatial_t1_i0"
    b3_tag.mkdir(parents=True, exist_ok=True)
    proto = dict(
        benchmark="libero", suite="libero_spatial", task_id=1, init=0, blind_eval=True,
        img_size=128, dual_view=False, requested_max_steps=600, effective_max_steps=600,
        requested_max_calls=3, effective_max_calls=3,
    )
    old_p = b3_tag / "result.json"
    old_p.write_text(json.dumps({**proto, "success": True, "steps": 47, "success_step": 47, "skill_trace": [], "completed": True, "interrupted": False, "infra_error": False}), encoding="utf-8")
    (b3_tag / "eval.json").write_text(json.dumps({"lang": "turn", "success": False, "steps": 0}), encoding="utf-8")
    ag3 = MagicMock()
    ag3.capture_raw.return_value = {"rgb": None}
    ag3.last_rgb = None
    ag3.observe.side_effect = [{"objects": []}, RuntimeError("obs fail")]
    ag3.toggle_control.side_effect = lambda *a, **kw: ((b3_tag / "eval.json").write_text(json.dumps({"success": False, "steps": 78})), {"ok": True, "message": "t"})[1]
    ag3.state_summary.return_value = {}; ag3.progress_tracker.metrics.return_value = {}; ag3.physical_obs_snapshot.return_value = {}
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(lb.importlib.util, "find_spec", return_value=object()))
        stack.enter_context(patch.object(lb, "_free_port", return_value=1234))
        stack.enter_context(patch.object(lb, "_make_sam_client", return_value=None))
        stack.enter_context(patch.object(lb, "_propose_prompts", return_value=[]))
        stack.enter_context(patch.object(lb, "_choose_skill", return_value={"skill": "turn_on", "params": {"target_id": 3}}))
        stack.enter_context(patch.object(lb.subprocess, "Popen", return_value=MagicMock(poll=lambda: None)))
        u_m = stack.enter_context(patch.object(lb.urllib.request, "urlopen", return_value=MagicMock()))
        u_m.return_value.__enter__.return_value.status = 200
        stack.enter_context(patch.object(gr, "GraspNetRuntime", return_value=ag3))
        rec_b3 = lb.run_one_episode(
            suite="libero_spatial", task_id=1, init=0, npu_card=0,
            graspnet_url="http://localhost", sam3_url="", img_size=128,
            max_steps=600, max_calls=3, out_root=b3_dir, side_ld="", enable_dual_view=False,
        )
    assert rec_b3["completed"] is False and rec_b3["interrupted"] is True and rec_b3["steps"] == 78
    assert lb._validate_resume_record(old_p, proto, id_key="task_id", require_effective_budget=True) is None
    b3_clean = tmp_path / "b3_clean"
    b3_clean.mkdir()
    for bad_ss in (None, 99, -1):
        p_ss = b3_clean / "r.json"
        p_ss.write_text(json.dumps({**proto, "success": True, "steps": 47, "success_step": bad_ss, "skill_trace": [], "completed": True, "interrupted": False, "infra_error": False}), encoding="utf-8")
        with pytest.raises(ValueError, match="success_step"):
            lb._validate_resume_record(p_ss, proto, id_key="task_id", require_effective_budget=True)

    # B4: policy down & connection error marked infra_error=True, completed=False; summary separates interrupted/incomplete/raw_env_success.
    rec_llm, acts_llm, _ = _run_generic("llm_down", tmp_path / "b4_llm")
    assert rec_llm["infra_error"] is True and rec_llm["completed"] is False and len(acts_llm) == 0
    rec_conn, _, _ = _run_generic("connection", tmp_path / "b4_conn")
    assert rec_conn["infra_error"] is True and rec_conn["completed"] is False
    counts = lb._compute_eval_summary_counts([
        {"completed": False, "interrupted": True, "infra_error": False, "success": True, "steps": 4},
        {"completed": True, "interrupted": False, "infra_error": False, "success": False, "steps": 10},
    ])
    assert counts["completed"] == 1 and counts["interrupted"] == 1 and counts["raw_env_success"] == 1 and counts["success"] == 0

    # B5: "false" bool string parsed as False; invalid inspect.target_id rejected cleanly with 0 robot moves.
    _, acts_bool, _ = _run_generic("bad_bool", tmp_path / "b5_bool")
    assert acts_bool and acts_bool[0]["lift"] is False
    _, acts_insp, _ = _run_generic("invalid_inspect", tmp_path / "b5_insp")
    assert len(acts_insp) == 0

    # B6: CLI rejects conflicting --tasks + --split, negative --seeds, non-positive --max-steps.
    for bad_argv in (
        ["probe", "--out", str(tmp_path / "b6a"), "--benchmark", "metaworld", "--tasks", "reach-v3", "--split", "validation"],
        ["probe", "--out", str(tmp_path / "b6b"), "--benchmark", "metaworld", "--tasks", "reach-v3", "--seeds", "-1"],
        ["probe", "--out", str(tmp_path / "b6c"), "--benchmark", "metaworld", "--tasks", "reach-v3", "--max-steps", "0"],
    ):
        with patch.object(sys, "argv", bad_argv), patch.object(g, "_load_env_file", return_value=True), patch.object(g, "_side_ld_library_path", return_value=""), patch.object(g, "_check_http_ready", return_value=True):
            with pytest.raises((SystemExit, ValueError)):
                g.main()

    # B7: verify diagnostic whitelist keys exist in both eval scripts & pick/open/press base-IK retries preserve arm/lift.
    src_g = (Path(ports_dir) / "eval_route_a.py").read_text(encoding="utf-8")
    src_l = (Path(ports_dir) / "eval_libero_route_a.py").read_text(encoding="utf-8")
    for k in ("stage", "hold_lost_arms", "hold_unknown_arms", "motion_ok", "release_status", "cycles_completed"):
        assert f'"{k}"' in src_g and f'"{k}"' in src_l
    src_r = Path(gr.__file__).read_text(encoding="utf-8")
    assert src_r.count("return self.pick(target_id, _allow_base_ik=False, arm=arm, lift=lift)") == 3
    assert src_r.count("return self.open_articulated(target_id, pull_dist_m=pull_dist_m, _allow_base_ik=False, arm=arm)") == 3
    assert src_r.count("return self.press(target_id, direction=direction, _allow_base_ik=False, arm=arm)") == 2
















