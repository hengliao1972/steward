"""Small offline checks for paired open-loop dynamics recording."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from check_dynamics import FIELDS, STEPS, action_dict, compare, replay
from replay_demo import BLOCKS, demonstration, estimate_layout, rgb_errors


@pytest.mark.parametrize("args,enabled", [([], False), (["--match-x5"], True)])
def test_x5_diagnostic_requires_explicit_capture_option(monkeypatch, tmp_path, args, enabled):
    import check_dynamics

    calls = []
    monkeypatch.setattr(sys, "argv", ["check_dynamics.py", "capture", "--out", str(tmp_path), *args])
    monkeypatch.setattr(check_dynamics, "capture", lambda out, *, match_x5: calls.append((out, match_x5)))
    check_dynamics.main()
    assert calls == [(tmp_path, enabled)]


@pytest.mark.skipif(not os.getenv("ROBODOJO_ASSETS"), reason="requires the X5 assets and CPU extensions")
def test_physx_x5_ramp_and_gripper_slew_across_controls():
    pytest.importorskip("_dojo_physx")
    pytest.importorskip("_dojo_raster")
    from physx_stack import PhysxStack
    from port import Rig, layout_file

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    layout = layout_file(assets, "stack_blocks", 0, 0)
    rig = Rig("robodojo-arx-x5")
    row = np.zeros(14)
    row[[6, 7, 13]] = [1., .01, .39]

    def measure(**options):
        scene = PhysxStack(rig.profile, assets, "stack_blocks", layout, **options)
        try:
            values = []
            for _ in range(2):
                scene.step(action_dict(row))
                q = scene.state()
                values.append([q["R_joint1"], q["R_joint7"], q["R_joint8"]])
            return values
        finally:
            scene.close()

    # PhysX 5.6.1 free motion. The second step distinguishes starting at the prior
    # limited drive target from starting at either the measured gap or the raw command.
    np.testing.assert_allclose(measure(), [[.009216, .029782, .029768], [.009940, .021582, .021565]], atol=2e-5)
    np.testing.assert_allclose(measure(match_x5=True),
                               [[.008789, .035697, .035704], [.009855, .026270, .026257]], atol=2e-5)


def stationary():
    def poses(n):
        return np.tile(np.eye(4), (STEPS+1, n, 1, 1))

    return dict(actions=np.zeros((STEPS, 14)), joints=np.zeros((STEPS+1, 16)), tools=poses(2), blocks=poses(3))


class Backend:
    def __init__(self, limit=STEPS):
        self.steps = 0
        self.limit = limit
        self.frames = {name: np.eye(4) for name in ("block_0", "block_1", "block_2", "L_link6", "R_link6")}

    @property
    def done(self):
        return self.steps == self.limit

    def state(self):
        return {f"{s}_joint{i}": self.steps+i for s in "RL" for i in range(1, 9)}

    def step(self, action):
        self.steps += 1
        self.frames["block_2"][1, 3] += 1
        action["left_ee_joint_state"][0] = 1.


def test_raw_target_order():
    values = np.arange(14, dtype=float)
    values[[6, 13]] = [.2, .9]
    assert action_dict(values) == dict(left_arm_joint_state=list(range(6)), left_ee_joint_state=[.2],
                                       right_arm_joint_state=list(range(7, 13)), right_ee_joint_state=[.9])


def test_replay_keeps_original_actions_and_reset_state():
    reference = stationary()
    candidate = replay(Backend(), reference)
    np.testing.assert_array_equal(reference["actions"], candidate["actions"])
    np.testing.assert_array_equal(candidate["joints"][[0, 1, -1], 14], [7, 8, STEPS+7])
    np.testing.assert_array_equal(candidate["blocks"][:, 2, 1, 3], np.arange(STEPS+1))


def test_replay_rejects_invalid_commands_before_actuation():
    backend = Backend()
    reference = stationary()
    reference["actions"][-1, 13] = 1.2
    with pytest.raises(ValueError, match="normalized"):
        replay(backend, reference)
    assert backend.steps == 0


def test_partial_episodes_cannot_be_paired():
    with pytest.raises(RuntimeError, match="terminated after 4"):
        replay(Backend(limit=4), stationary())
    reference = stationary()
    reference["tools"] = reference["tools"][:-1]
    with pytest.raises(ValueError, match="tools"):
        compare(reference, stationary())


def test_pairing_rejects_different_actions_nonfinite_and_scaled_transforms():
    ref = stationary()
    other = stationary()
    other["actions"][1, 1] = .1
    with pytest.raises(ValueError, match="different control"):
        compare(ref, other)
    other["joints"][3, 1] = np.nan
    with pytest.raises(ValueError, match="finite joints"):
        compare(ref, other)
    other = stationary()
    other["tools"][1, 0, 2, 2] = -1
    with pytest.raises(ValueError, match="rigid"):
        compare(ref, other)


def test_units_worst_step_and_checkpoint_identity():
    candidate = stationary()
    candidate["joints"][113, 14:] = .0165
    candidate["joints"][5, 8] = -.3
    candidate["blocks"][113, 0, 2, 3] = .12
    candidate["tools"][42, 1, :2, :2] = [[0., 1.], [-1., 0.]]
    report = compare(stationary(), candidate)
    errors = report["errors"]
    assert errors["arm_rad"]["max"] == .3
    assert errors["finger_mm"]["max"] == 16.5
    assert errors["tools_deg"]["max"] == 90.
    assert errors["tools_deg"]["worst_step"] == 42
    assert errors["blocks_mm"]["max"] == 120.
    assert errors["blocks_mm"]["rms"] == pytest.approx(120 / np.sqrt(3*(STEPS+1)))
    assert report["candidate"]["lift0"]["lift_m"] == .12
    assert report["candidate"]["lift0"]["right_gap_m"] == .033


def test_demo_uses_measured_successors_and_excludes_unpaired_last_action():
    data = {"additional_info/frequency": np.array(25)}
    for i, key in enumerate(FIELDS):
        targets = np.full((267, 6 if i % 2 == 0 else 1), .2*i)
        targets[-1] = 1.
        data["action/"+key+"s"] = targets
        data["state/"+key+"s"] = np.roll(targets, 1, axis=0)
    data["state/left_ee_poses"] = np.tile([0, 0, 0, 1, 0, 0, 0], (267, 1))
    data["state/right_ee_poses"] = np.tile([1, 2, 3, 0, 1, 0, 0], (267, 1))
    actions, arms, tools = demonstration(data)
    assert actions.shape == (266, 14)
    assert arms.shape == (267, 12)
    np.testing.assert_array_equal(arms[1:, 6:], actions[:, 7:13])
    np.testing.assert_array_equal(tools[0, 0], np.eye(4))
    np.testing.assert_array_equal(tools[-1, 1, :3, :3], np.diag([1., -1., -1.]))
    np.testing.assert_array_equal(tools[-1, 1, :3, 3], [1, 2, 3])
    data["state/left_ee_joint_states"][5] = .3
    with pytest.raises(ValueError, match="aligned"):
        demonstration(data)


def test_demo_layout_reprojects_annotated_centres_without_editing_the_template(tmp_path):
    template = tmp_path/"scene.json"
    scene = {"Table": {"default_pos": [0., 0., .74], "scale": [1., 1., .05]},
             "Rigid": {"block": [{"label": f"block_{i}"} for i in range(3)]}}
    template.write_text(json.dumps(scene))
    k = np.array([[288., 0., 320.], [0., 288., 240.], [0., 0., 1.]])
    camera = np.eye(4)
    camera[2, 3] = 1.308
    layout = estimate_layout(template, dict(intrinsic_matrix=k, extrinsic_matrix=camera[None]))
    assert json.loads(template.read_bytes()) == scene
    for block, (category, u, v) in zip(layout["Rigid"]["block"], BLOCKS, strict=True):
        x, y, z = block["default_pos"]
        assert z == pytest.approx(.7825)
        assert block["category_idx"] == category
        pixel = k @ [x, -y, camera[2, 3] - z - .0175]
        np.testing.assert_allclose(pixel[:2]/pixel[2], [u, v])


def test_image_metrics_preserve_frame_indices_and_pool_squared_errors(tmp_path):
    from PIL import Image

    ref, actual = tmp_path/"reference", tmp_path/"candidate"
    ref.mkdir()
    actual.mkdir()
    for step in (0, 35):
        for name in ("head", "wrist"):
            Image.new("RGB", (640, 480), "white").save(ref/f"{name}_{step}.jpg")
            color = "black" if step and name == "wrist" else "white"
            Image.new("RGB", (640, 480), color).save(actual/f"{name}_{step}.png")
    rgb = rgb_errors(tmp_path, [0, 35], ["head", "wrist"])
    assert rgb["frames"][0]["head"]["psnr_db"] is None
    assert rgb["frames"][35]["wrist"]["mae_255"] == 255.
    assert rgb["cameras"]["wrist"]["psnr_db"] == pytest.approx(10*np.log10(2))
    assert rgb["overall"] == dict(pairs=4, mae_255=255/4, psnr_db=pytest.approx(10*np.log10(4)))
    Image.new("RGB", (320, 240)).save(actual/"wrist_35.png")
    with pytest.raises(ValueError, match="640x480"):
        rgb_errors(tmp_path, [35], ["wrist"])
