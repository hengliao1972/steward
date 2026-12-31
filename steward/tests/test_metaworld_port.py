"""Tests for MetaWorld goal-site visibility and camera_to_base 180-deg upright flip in ``metaworld_port.py``."""
from __future__ import annotations

import ast
import copy
import importlib.util
import pathlib
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_PORT_PATH = _REPO_ROOT / "steward" / "benchmarks" / "robot_ports" / "metaworld_port.py"
_TEX_LIT_PATH = _REPO_ROOT / "steward" / "npu" / "ascendsim" / "common" / "tex_lit"


def _load_port_module():
    spec = importlib.util.spec_from_file_location("metaworld_port_under_test", _PORT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_variant_keeps_seed_zero_and_advances_by_complete_task_blocks():
    mp = _load_port_module()

    def mt1(task, seed):
        return SimpleNamespace(train_tasks=[(task, seed, i) for i in range(50)])

    task = "drawer-close-v3"
    for variant, seed, index in ((0, 0, 0), (49, 0, 49), (50, 1, 0), (104, 2, 4)):
        assert mp._variant_task(mt1, task, variant) == (task, seed, index)
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError):
            mp._variant_task(mt1, task, invalid)


def test_is_active_goal_site_filters_correctly():
    mp = _load_port_module()
    tpos = np.array([0.1, 0.7, 0.2])
    far = np.array([0.5, 0.5, 0.5])

    # Active opaque "goal" site is always kept; transparent "goal" is hidden.
    assert mp._is_active_goal_site("goal", 1.0, far, far, tpos) is True
    assert mp._is_active_goal_site("goal", 0.0, tpos, tpos, tpos) is False

    # Transparent helper goal site is hidden.
    assert mp._is_active_goal_site("hand-goal-site", 0.0, tpos, tpos, tpos) is False

    # Multi-goal tasks keep only the goal site matching target_pos (via site_xpos or site_pos).
    assert mp._is_active_goal_site("mug_goal", 1.0, far, tpos, tpos) is True
    assert mp._is_active_goal_site("mug_goal", 1.0, tpos, far, tpos) is True
    assert mp._is_active_goal_site("coffee_goal", 1.0, far, far, tpos) is False
    assert mp._is_active_goal_site("goal_open", 1.0, far, tpos, tpos) is True
    assert mp._is_active_goal_site("goal_close", 1.0, far, far, tpos) is False

    # Robot/debug sites are never kept even if near target_pos.
    for name in (
        "rightEndEffector",
        "leftEndEffector",
        "basesite",
        "headsite",
        "armsite",
        "endEffector",
        "buttonStart",
        "hole",
    ):
        assert mp._is_active_goal_site(name, 1.0, tpos, tpos, tpos) is False


def test_metaworld_port_source_does_not_blanket_hide_sites():
    src = _PORT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    # Check active AST nodes so docstring explanations mentioning the old bug don't trip the assertion.
    hide_sites_vals = [
        kw.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for kw in node.keywords
        if kw.arg == "hide_sites" and isinstance(kw.value, ast.Constant)
    ]
    assert hide_sites_vals == [False]
    sitegroup_zero_assigns = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Subscript) and isinstance(t.value, ast.Attribute) and t.value.attr == "sitegroup"
            for t in node.targets
        )
    ]
    assert not sitegroup_zero_assigns


def test_kinematics_flips_camera_to_base_for_upright_cameras():
    mp = _load_port_module()
    turn = np.diag([-1.0, -1.0, 1.0, 1.0])

    T_cb_corner = np.array(
        [
            [0.0, -1.0, 0.0, 0.3],
            [1.0, 0.0, 0.0, -0.4],
            [0.0, 0.0, 1.0, 0.8],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    T_cb_wrist = np.array(
        [
            [1.0, 0.0, 0.0, 0.1],
            [0.0, 0.0, 1.0, 0.5],
            [0.0, -1.0, 0.0, 0.25],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    raw = {
        "reference_camera": "corner",
        "views": {
            "corner": {
                "camera_to_reference": np.eye(4).tolist(),
                "camera_to_base": T_cb_corner.tolist(),
                "width": 480,
                "height": 480,
            },
            "gripperPOV": {
                "camera_to_reference": (np.linalg.inv(T_cb_corner) @ T_cb_wrist).tolist(),
                "camera_to_base": T_cb_wrist.tolist(),
                "width": 480,
                "height": 480,
            },
        },
    }

    orig_kin = mp.lb.LiberoPort.kinematics
    mp.lb.LiberoPort.kinematics = lambda self: copy.deepcopy(raw)
    try:
        dummy = object.__new__(mp.MetaWorldPort)
        dummy.upright = {"corner"}
        out = dummy.kinematics()
    finally:
        mp.lb.LiberoPort.kinematics = orig_kin

    corner_cb = np.asarray(out["views"]["corner"]["camera_to_base"], dtype=float)
    wrist_cb = np.asarray(out["views"]["gripperPOV"]["camera_to_base"], dtype=float)
    assert np.allclose(corner_cb, T_cb_corner @ turn, atol=1e-9)
    assert np.allclose(wrist_cb, T_cb_wrist, atol=1e-9)

    ref_cb_inv = np.linalg.inv(np.asarray(out["views"][out["reference_camera"]]["camera_to_base"], dtype=float))
    for name, view in out["views"].items():
        T_cb_c = np.asarray(view["camera_to_base"], dtype=float)
        T_cr_c = np.asarray(view["camera_to_reference"], dtype=float)
        assert np.allclose(ref_cb_inv @ T_cb_c, T_cr_c, atol=1e-9), name


def _visible_scene_sites(mujoco, model, data) -> list[str]:
    opt = mujoco.MjvOption()
    scn = mujoco.MjvScene(model, maxgeom=1000)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "corner")
    mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
    out = []
    for i in range(scn.ngeom):
        g = scn.geoms[i]
        if g.objtype == mujoco.mjtObj.mjOBJ_SITE:
            out.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, g.objid) or "")
    return out


_FORBIDDEN_DEBUG_SITES = {"leftEndEffector", "rightEndEffector", "basesite", "headsite", "armsite", "endEffector"}


@pytest.mark.parametrize(
    ("task", "expected_sites"),
    [
        ("reach-v3", ["goal"]),
        ("pick-place-wall-v3", ["goal"]),
        ("push-v3", ["goal"]),
        ("sweep-v3", ["goal"]),
        ("coffee-pull-v3", ["mug_goal"]),
        ("coffee-button-v3", []),
        ("faucet-open-v3", ["goal_open"]),
        ("faucet-close-v3", ["goal_close"]),
        ("bin-picking-v3", []),
        ("assembly-v3", []),
    ],
)
def test_live_metaworld_goal_site_visibility(task, expected_sites):
    metaworld = pytest.importorskip("metaworld")
    mujoco = pytest.importorskip("mujoco")
    mp = _load_port_module()

    env = metaworld.env_dict.ALL_V3_ENVIRONMENTS[task](render_mode=None)
    try:
        env.set_task(metaworld.MT1(task, seed=0).train_tasks[0])
        env.reset()
        kept = mp._configure_goal_site_visibility(env.model, env.data, getattr(env, "_target_pos", None))
        assert kept == expected_sites

        rendered = _visible_scene_sites(mujoco, env.model, env.data)
        assert rendered == expected_sites
        assert not (_FORBIDDEN_DEBUG_SITES & set(rendered))

        # Verify mj_saveLastXML preserves runtime site_rgba for render_sidecar.py.
        with tempfile.NamedTemporaryFile("r", suffix=".xml") as f:
            mujoco.mj_saveLastXML(f.name, env.model)
            xml = f.read()
        for site_name in expected_sites:
            assert f'<site name="{site_name}"' in xml
        for line in xml.splitlines():
            stripped = line.strip()
            if not stripped.startswith("<site "):
                continue
            for dbg in _FORBIDDEN_DEBUG_SITES:
                if f'name="{dbg}"' in stripped:
                    assert 'rgba="' in stripped and ' 0"' in stripped, stripped

        # Verify NPU/PyTorch exporter hide_invisible keeps only active goal sites enabled.
        if str(_TEX_LIT_PATH) not in sys.path:
            sys.path.insert(0, str(_TEX_LIT_PATH))
        import mjx_dump as MX

        opt = mujoco.MjvOption()
        mc = copy.deepcopy(env.model)
        MX.hide_invisible(mc, opt)
        enabled_groups = {k for k in range(6) if opt.sitegroup[k]}
        pack_sites = [
            mujoco.mj_id2name(mc, mujoco.mjtObj.mjOBJ_SITE, s) or ""
            for s in range(mc.nsite)
            if int(mc.site_group[s]) in enabled_groups
        ]
        assert pack_sites == expected_sites
    finally:
        env.close()


def test_live_metaworld_camera_to_base_upright_projection(tmp_path=None):
    import os

    pytest.importorskip("metaworld")
    pytest.importorskip("mujoco")
    mp = _load_port_module()

    prev_renderer = os.environ.get("STEWARD_BENCH_RENDERER")
    os.environ["STEWARD_BENCH_RENDERER"] = "native"
    try:
        with tempfile.TemporaryDirectory() as td:
            out_dir = str(tmp_path) if tmp_path is not None else td
            port = mp.MetaWorldPort("reach-v3", 0, out_dir, frame_dt=0.0)
            try:
                assert "corner" in port.upright
                assert "gripperPOV" not in port.upright

                kin = port.kinematics()
                ref = kin["reference_camera"]
                T_cb_ref = np.asarray(kin["views"][ref]["camera_to_base"], dtype=float)
                T_cb_ref_inv = np.linalg.inv(T_cb_ref)
                for c, view in kin["views"].items():
                    T_cb_c = np.asarray(view["camera_to_base"], dtype=float)
                    T_cr_c = np.asarray(view["camera_to_reference"], dtype=float)
                    assert np.allclose(T_cb_ref_inv @ T_cb_c, T_cr_c, atol=1e-9), c

                # 3D projection round-trip for the 180-deg-flipped "corner" camera:
                # raw MuJoCo OpenCV camera coords -> image flip (-x, -y, z) -> T_cb_corner -> base coords.
                cid = port.m.camera("corner").id
                R_wc_raw = port.d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
                p_wc_raw = port.d.cam_xpos[cid]
                p_goal_w = np.asarray(port.env._target_pos, dtype=float)
                p_cam_raw = R_wc_raw.T @ (p_goal_w - p_wc_raw)
                p_cam_img = np.array([-p_cam_raw[0], -p_cam_raw[1], p_cam_raw[2], 1.0])

                T_cb_corner = np.asarray(kin["views"]["corner"]["camera_to_base"], dtype=float)
                p_goal_base_from_img = (T_cb_corner @ p_cam_img)[:3]
                p0, R0 = port._root()
                p_goal_base_gt = R0.T @ (p_goal_w - p0)
                assert np.allclose(p_goal_base_from_img, p_goal_base_gt, atol=1e-6)
            finally:
                port.env.close()
    finally:
        if prev_renderer is None:
            os.environ.pop("STEWARD_BENCH_RENDERER", None)
        else:
            os.environ["STEWARD_BENCH_RENDERER"] = prev_renderer


def test_live_metaworld_ik_check():
    import os

    pytest.importorskip("metaworld")
    pytest.importorskip("mujoco")
    mp = _load_port_module()

    prev_renderer = os.environ.get("STEWARD_BENCH_RENDERER")
    os.environ["STEWARD_BENCH_RENDERER"] = "native"
    try:
        with tempfile.TemporaryDirectory() as td:
            port = mp.MetaWorldPort("reach-v3", 0, td, frame_dt=0.0)
            try:
                # Arbitrary rotation at an in-bounds TCP pose must still be reachable with rot_err_deg == 0.
                T_in = port.tcp_root().copy()
                T_in[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
                T_out = T_in.copy()
                T_out[:3, 3] = [1.20, 1.60, 0.85]

                resp = port.ik_check({"chains": [[T_in.tolist()], [T_out.tolist()]]})
                res_in = resp["results"][0][0]
                res_out = resp["results"][1][0]
                assert res_in["reachable"] is True
                assert res_in["pos_err_m"] == 0.0
                assert res_in["rot_err_deg"] == 0.0
                assert res_out["reachable"] is False
                assert res_out["pos_err_m"] > 0.1
                assert port.identity()["embodiment"] == mp.BODY
            finally:
                port.env.close()
    finally:
        if prev_renderer is None:
            os.environ.pop("STEWARD_BENCH_RENDERER", None)
        else:
            os.environ["STEWARD_BENCH_RENDERER"] = prev_renderer
