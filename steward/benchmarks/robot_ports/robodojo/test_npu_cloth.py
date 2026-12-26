"""Garment topology, contact and end-to-end Kit-free X5 checks."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from npu_cloth import CAPACITY, NpuCloth, coefficients, topology


def test_welded_edge_has_two_triangles_and_one_cross_spring():
    # A duplicate vertex on the diagonal marks a texture seam.
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 0]])
    x, ids, model = topology(p, np.array([[0, 1, 2], [1, 3, 4]]))
    np.testing.assert_array_equal(x[ids], p)
    assert ids[2] == ids[4] and len(x) == 4
    assert model[:, 0].sum() == 10
    assert model[:, 1].sum() == 12
    a, b = model[ids[[0, 3]]]
    assert (a[0], a[1], a[6], b[6]) == (2, 3, ids[3], ids[0])
    assert a[7] == pytest.approx(np.sqrt(2))


@pytest.mark.parametrize("face", [[0, 1, 3], [-1, 1, 2], [0, 1, 1], [1., 0., 2.]])
def test_invalid_topology_never_reaches_the_device(face):
    with pytest.raises(ValueError):
        topology(np.eye(3), np.array([face]))


def test_particle_capacity_is_checked_after_welding():
    points = np.arange((CAPACITY+1)*3).reshape(-1, 3)
    with pytest.raises(ValueError, match="maximum"):
        topology(points, np.array([[0, 1, 2]]))


def test_valence_cannot_overflow_device_rows():
    points = np.arange(32*3).reshape(-1, 3)
    with pytest.raises(ValueError, match="spring count"):
        topology(points, np.array([[0, i, i+1] for i in range(1, 31)]))


def inputs():
    cloth = dict(self_collision=True, particle_mass=.01, stretch_stiffness=1.e8,
                 bend_stiffness=5000., spring_damping=10.)
    system = dict(global_self_collision_enabled=True, solver_position_iteration_count=32,
                  rest_offset=.004, solid_rest_offset=.0025, max_velocity=5.)
    material = dict(damping=.05, gravity_scale=2., friction=.5, particle_friction_scale=.6)
    physics = dict(garment_config=cloth, particle_system=system, particle_material=material)
    return dict(Garment=dict(Top_Long=[dict(physics=physics)]),
                Table=dict(default_ori=[1., 0., 0., 0.], default_pos=[0., 0., .715], scale=[1., 1., .1]))


def test_layout_sets_contact_gap_gravity_and_compliance():
    layout = inputs()
    params = coefficients(layout)
    np.testing.assert_allclose(params[[0, 1, 2, 6, 7, 9, 10]], [.002, 19.62, .769, .005, .3, .000025, .5])
    layout["Table"]["default_ori"] = [0, 1, 0, 0]
    with pytest.raises(ValueError, match="horizontal"):
        coefficients(layout)


device = pytest.mark.skipif(os.getenv("STEWARD_TEST_ISAAC_NPU") != "1", reason="requires one Ascend 910B")


@device
def test_free_fall_uses_gravity_and_a_missed_grasp_stays_empty():
    from types import SimpleNamespace
    import torch
    import torch_npu

    torch.npu.set_device(0)
    initial = np.array([[0., 0., 1.], [.01, 0., 1.], [0., .01, 1.]], np.float32)
    mesh = SimpleNamespace(vertices=initial, faces=np.array([[0, 1, 2]]))
    cloth = NpuCloth(mesh, inputs(), torch.device("npu:0"))
    try:
        pose = torch.zeros((21, 2, 16), device=cloth.device)
        pose[0, :, 12] = .044
        cloth.advance(pose)
        assert cloth.attachments() == []
        v, z = 0., 1.
        for _ in range(20):
            v -= 19.62*.002
            z += v*.002
            v *= np.exp(-.002*2.55)
        np.testing.assert_allclose(cloth.vertices[:, 2], z, atol=1.e-5)
        cloth.settle()
        np.testing.assert_allclose(cloth.vertices[:, 2], .769, atol=1.e-5)
        with pytest.raises(ValueError, match="control interval"):
            cloth.advance(pose[:-1])
    finally:
        cloth.close()


@device
def test_fold_scene_updates_usd_sensor_and_device_record(tmp_path):
    from isaac_npu import IsaacNpu
    from port import Rig, Port, layout_file

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    profile = Rig("robodojo-arx-x5").profile
    path = layout_file(assets, "fold_clothes", 0, 0)
    app = IsaacNpu(profile, assets, "fold_clothes", path)
    try:
        port = Port(app, profile, tmp_path, "fold_clothes", 0, 0)
        stage = app.application.context.get_stage()
        assert not stage.GetPrimAtPath("/World/block_0")
        points = stage.GetPrimAtPath("/World/target/mesh").GetAttribute("points")
        before = np.asarray(points.Get()).copy()
        np.testing.assert_array_equal(before, app.engine.vertices)
        assert not app.contacts() and not app.done and app.limit == 500
        assert app.evidence()["cloth"]["microsteps"] == 400
        port.command({"joints": {"L_joint1": -.02}})
        assert not np.array_equal(before, app.engine.vertices)
        np.testing.assert_array_equal(points.Get(), app.engine.vertices)
        for rgb, mm in port.capture().values():
            assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8 and np.ptp(rgb) > 0
            assert mm.shape == (480, 640) and mm.dtype == np.uint16 and mm.max() > 0
        record = json.loads((tmp_path / "eval.json").read_bytes())
        assert not record["official"] and not record["success"] and not record["leaderboard_eligible"]
        evidence = record["evidence"]
        assert evidence == app.evidence()
        assert evidence["physics_device"] == evidence["render_device"] == evidence["cloth"]["device"] == "npu:0"
        assert evidence["physics_steps"] == 10 and evidence["cloth"]["microsteps"] == 420
        assert evidence["render_frames"] == 3 and evidence["view"]["garment_updates"] == 2
    finally:
        app.close()
    assert not app.application.is_running()
