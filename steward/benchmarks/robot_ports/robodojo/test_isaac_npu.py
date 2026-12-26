"""Opt-in hardware tests. The NPU process needs neither CPU simulator extension."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.getenv("STEWARD_TEST_ISAAC_NPU") != "1", reason="requires one Ascend 910B")


def test_device_stack(tmp_path):
    from isaac_npu import IsaacNpu
    from port import Rig, layout_file
    from test_physx import exercise

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    rig = Rig("robodojo-arx-x5")
    path = layout_file(assets, "stack_blocks", 0, 0)
    saved = json.loads(path.read_bytes())
    positions = {o["label"]: np.array(o["default_pos"]) for o in saved["Rigid"]["block"]}
    backend = IsaacNpu(rig.profile, assets, "stack_blocks", path)
    try:
        assert backend.evidence()["physics_steps"] == 0
        exercise(backend, rig, positions, tmp_path)
        evidence = backend.evidence()
        assert evidence["physics_steps"] == 10 * backend.steps
        assert evidence["render_frames"] == 6
        assert evidence["physics_device"] == evidence["render_device"] == "npu:0"
        assert evidence == json.loads((tmp_path/"eval.json").read_bytes())["evidence"]
        assert backend.contacts() == [["block_0", "block_1"], ["block_0", "block_2"], ["block_2", "table"]]
        assert not {"_dojo_physx", "_dojo_raster", "mujoco", "omni", "carb"}.intersection(sys.modules)
    finally:
        backend.close()
    assert not backend.application.is_running()
    backend.close()


def test_perturbed_free_fall():
    """Give one block a non-reference initial height and check free fall and rest."""
    from npu_dynamics import NpuWorld
    from physx_stack import load_scene
    from port import Rig, layout_file

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    profile = Rig("robodojo-arx-x5").profile
    layout = json.loads(layout_file(assets, "stack_blocks", 0, 0).read_bytes())
    block = next(b for b in layout["Rigid"]["block"] if b["label"] == "block_1")
    initial = block["default_pos"][2]
    block["default_pos"][2] += .14
    with pytest.raises(RuntimeError, match="one Ascend"):
        NpuWorld(1)
    world = NpuWorld()
    try:
        load_scene(world, profile, assets, layout)
        q = world.positions()
        with pytest.raises(ValueError, match="sixteen"):
            world.step([np.nan]*16)
        assert world.host[0] == 0
        world.step(q)
        z = world.frames()["block_1"][2, 3]
        np.testing.assert_allclose(z, initial+.14-9.81*(.004**2)*55, atol=1.e-6)
        assert ["block_1", "table"] not in world.contacts()
        for _ in range(12):
            world.step(q)
        assert ["block_1", "table"] in world.contacts()
        np.testing.assert_allclose(world.frames()["block_1"][2, 3], initial, atol=.0001)
        np.testing.assert_allclose(world.positions(), q, atol=1.e-6)
    finally:
        world.close()


def test_table_stops_fingers():
    """Drive an open hand below the table, far from the evaluation objects."""
    from npu_dynamics import NpuWorld
    from physx_stack import load_scene
    from port import Rig, layout_file

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    rig = Rig("robodojo-arx-x5")
    layout = json.loads(layout_file(assets, "stack_blocks", 0, 0).read_bytes())
    world = NpuWorld()
    try:
        load_scene(world, rig.profile, assets, layout)
        q = rig.arm["home"].copy()
        orientation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
        for height in (.93, .83, .75):
            start = q.copy()
            joints, _ = rig.ik("R", q, np.array([.25, -.12, height]), orientation)
            for t in np.linspace(0, 1, 41)[1:]:
                q.update({j: (1-t)*start[j]+t*target for j, target in joints.items()})
                world.step([q[f"{s}_joint{i}"] for s in "LR" for i in range(1, 9)])
        constrained_z = world.frames()["R_link6"][2, 3]
        assert constrained_z > rig.fk("R_link6", q)[2, 3] + .01
        assert constrained_z > .765 + .157 - .001
    finally:
        world.close()


@pytest.fixture
def x5():
    from npu_dynamics import NpuWorld
    from physx_stack import load_scene
    from port import Rig, layout_file

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    rig = Rig("robodojo-arx-x5")
    layout = json.loads(layout_file(assets, "stack_blocks", 0, 0).read_bytes())
    world = NpuWorld()
    try:
        load_scene(world, rig.profile, assets, layout)
        yield world, rig
    finally:
        world.close()


def test_finger_slew_uses_last_limited_command(x5):
    """Compare both free-space control steps with the matched PhysX trace."""
    world, rig = x5
    target = world.positions()
    target[8] = .01
    target[14:] = [np.interp(.39, [0, 1], rig.profile["gripper"]["scale"])]*2
    samples = []
    for _ in range(2):
        world.step(target)
        samples.append(np.asarray(world.positions())[[8, 14, 15]])
    np.testing.assert_allclose(samples, [[.008789, .035697, .035704], [.009855, .026270, .026257]], atol=5e-5)


@pytest.mark.parametrize("direction", [-1, 1])
def test_folded_elbow_stops_only_in_the_colliding_direction(x5, direction):
    world, _ = x5
    target = world.positions()
    for angle in np.linspace(0, direction*2.2, 56)[1:]:
        target[2] = angle
        world.step(target)
    for _ in range(10):
        world.step(target)
    assert world.host[391] == 0
    if direction < 0:
        assert world.host[390] == 1 and -.15 < world.positions()[2] < 0
    else:
        assert world.host[390] == 0 and world.positions()[2] == pytest.approx(2.2, abs=.001)
    np.testing.assert_allclose(world.positions()[8:], target[8:], atol=1e-6)


def test_opposing_wrists_cannot_share_a_pose(x5):
    world, rig = x5
    start = np.asarray(world.positions())
    target = start.copy()
    orientation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    for index, side in enumerate("LR"):
        joints, _ = rig.ik(side, rig.arm["home"], np.array([0., -.16, .95]), orientation)
        target[8*index:8*index+6] = [joints[f"{side}_joint{i}"] for i in range(1, 7)]
    contacts = []
    for t in range(1, 66):
        world.step(start+min(t/55, 1)*(target-start))
        contacts.append(world.host[391])
    assert not any(contacts[:25]) and any(contacts[25:])
    frames = world.frames()
    assert frames["L_link6"][0, 3] < -.03 and frames["R_link6"][0, 3] > .03


@pytest.mark.parametrize("name,fall,rest", [("pick30", .810671, .780), ("pick40", .820766, .785)])
def test_release_matches_physx_after_loss_of_finger_contact(name, fall, rest):
    """Compare the last airborne pose and the final resting height with the 4 ms SDK replay."""
    from check_contacts import CASES, plan
    from npu_dynamics import NpuWorld
    from physx_stack import load_scene
    from port import Rig, layout_file

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    layout = json.loads(layout_file(assets, "stack_blocks", 0, CASES[name]).read_bytes())
    rig = Rig("robodojo-arx-x5")
    world = NpuWorld()
    try:
        load_scene(world, rig.profile, assets, layout)
        heights = []
        for row in plan(rig, name, layout, np.asarray(world.positions())):
            world.step(row)
            heights.append(world.frames()["block_0"][2, 3])
        assert heights[112] > .90
        assert heights[116] == pytest.approx(fall, abs=.001)
        assert heights[-1] == pytest.approx(rest, abs=.0001)
    finally:
        world.close()
