"""Opt in to simulation checks by setting ROBODOJO_ASSETS to the full X5 asset tree."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dojo_goal import Goal, equation
from dojo_tasks import CONFIGS, RANDOM, TASKS
from port import Port, Rig, layout_file


def test_catalog_and_mixed_case_layout_names(tmp_path):
    assert len(TASKS) == 42 and len(RANDOM) == 12 and len(CONFIGS) == 54
    assert RANDOM <= TASKS.keys()
    folder = tmp_path / "Eval_Layout/RoboDojo/arx_x5/0"
    folder.mkdir(parents=True)
    for task in ("swap_T", "push_T_random", "play_Xylophone"):
        path = folder / f"{task}_0.json"
        path.touch()
        assert layout_file(tmp_path, task, 0, 0) == path
    for bad in ("../push_T", "push_T/0", "play Xylophone", ""):
        with pytest.raises(ValueError):
            layout_file(tmp_path, bad, 0, 0)


def test_equation_uses_both_result_digits_and_exact_division():
    assert equation([9, "x", 7, "=", 6, 3])
    assert equation([8, "/", 2, "=", 4])
    assert not equation([8, "/", 3, "=", 2])
    assert not equation([0, "/", 0, "=", 0])
    assert not equation([4, "+", 3, "=", 6])


def test_button_counts_require_release_and_confirmation_in_order():
    goal = Goal("press_by_number", {"num0": SimpleNamespace(index=1), "num1": SimpleNamespace(index=2),
                                    "button0": None, "button1": None, "button2": None})
    values = dict.fromkeys(goal.labels("button"), 0.)
    goal.data = SimpleNamespace(joint=lambda key: SimpleNamespace(qpos=[values[key]]))
    for i, button in enumerate(["button0", "button2", "button1", "button1", "button2"]):
        values[button] = .008
        goal.observe(None)
        goal.observe(None)
        assert goal.stage == i and not goal.evaluate()
        values[button] = 0.
        goal.observe(None)
    assert goal.evaluate() and not goal.invalid
    goal.press("button0")
    assert goal.invalid


@pytest.mark.parametrize("spare", range(3))
@pytest.mark.parametrize("first", [0, 1])
def test_swap_tracks_the_actual_empty_pad(spare, first):
    items = {f"mat{i}": SimpleNamespace(position=np.array([i, 0., 0.])) for i in range(3)}
    a, b = [k for k in items if k != f"mat{spare}"]
    items.update(target0=items[a], target1=items[b])
    goal = Goal("swap_blocks", items)
    places = {"target0": a, "target1": b}
    goal.above = lambda k, pad: places[k] == pad
    for obj, dest in [(first, f"mat{spare}"), (1-first, (a, b)[first]), (first, (a, b)[1-first])]:
        assert not goal.evaluate()
        goal.lifted.add(f"target{obj}")
        places[f"target{obj}"] = dest
        goal.press("button0")
    assert goal.evaluate() and not goal.invalid


@pytest.fixture(scope="module")
def scene():
    if not os.getenv("ROBODOJO_ASSETS"):
        pytest.skip("Set ROBODOJO_ASSETS to run CPU scenes")
    assets = Path(os.environ["ROBODOJO_ASSETS"])
    if not (assets / "Object/RoboDojo").is_dir():
        pytest.skip("The two original stacking layouts do not require object metadata")
    from cpu import Cpu

    profile = Rig("robodojo-arx-x5").profile

    def load(name):
        return Cpu(profile, assets, name, layout_file(assets, name, 0, 0))

    return load, profile


@pytest.mark.parametrize("name", CONFIGS)
def test_scene_steps_and_renders_without_idle_success(scene, name, tmp_path):
    load, profile = scene
    backend = load(name)
    port = Port(backend, profile, tmp_path, name, 0, 0)
    initial = backend.state()["L_joint1"]
    for _ in range(25):
        port.command({"joints": {"L_joint1": initial+.08}})
    assert abs(backend.state()["L_joint1"]-initial) > .02
    assert np.isfinite(backend.data.qpos).all() and not backend.data.warning.number.any()
    record = json.loads((tmp_path/"eval.json").read_text())
    assert record["instruction"] and record["steps"] == 25
    assert record["limit"] == TASKS[name.removesuffix("_random")][0]
    assert not any(record[k] for k in ("done", "official", "success", "development_success", "leaderboard_eligible"))
    if "conveyor" in name:
        k = "target" if "image" in name else "target1"
        assert backend.data.body(k).xpos[0] - backend.goal.items[k].position[0] > .07
    assert len(port.capture()) == 3
    for rgb, depth in port.capture().values():
        assert rgb.shape == (*depth.shape, 3) and rgb.std() > 0
        assert depth.dtype == np.uint16 and depth.any()


def test_pickup_requires_only_the_requested_object(scene):
    import mujoco as mj
    load, _ = scene
    backend = load("general_pickup")
    goal = backend.goal
    goal.data = backend.data
    assert not goal.evaluate()
    for k, expected in (("target", True), (goal.labels("distractor_")[0], False)):
        joint = backend.model.body(k).jntadr[0]
        backend.data.qpos[backend.model.jnt_qposadr[joint]+2] += .12
        mj.mj_forward(backend.model, backend.data)
        assert bool(goal.evaluate()) == expected


def test_language_layout_and_spilled_beads(scene):
    import mujoco as mj
    load, _ = scene
    backend = load("pour_by_language")
    goal = backend.goal
    goal.data = backend.data
    assert "violet bottle into black bowl" in backend.instruction
    for i in range(3):
        for j in range(9):
            joint = backend.model.body(f"drop_{i}_{j}").jntadr[0]
            start = backend.model.jnt_qposadr[joint]
            backend.data.qpos[start:start+3] = goal.center(f"bowl_{i}") + [.013*(j%3-1), .013*(j//3-1), 0]
        mj.mj_forward(backend.model, backend.data)
        assert bool(goal.evaluate()) == (i == 2)
    assert not goal.invalid
    for j in range(2):
        joint = backend.model.body(f"drop_0_{j}").jntadr[0]
        backend.data.qpos[backend.model.jnt_qposadr[joint]] += .2
    mj.mj_forward(backend.model, backend.data)
    assert not goal.evaluate()


def hold(backend):
    action = {}
    for tag, side in (("left", "L"), ("right", "R")):
        action[tag+"_arm_joint_state"] = [backend.state()[k] for k in backend.arm["chains"][side]]
        action[tag+"_ee_joint_state"] = [1.]
    return action


@pytest.mark.parametrize("task", ["stack_bowls", "stack_bowls_random"])
def test_bowls_can_nest_under_gravity(scene, task):
    import mujoco as mj
    load, _ = scene
    backend = load(task)
    base = backend.goal.items["bowl0"]
    # Start with three separate bowls in a vertical line. No contact is forced.
    for i in (1, 2):
        start = backend.model.jnt_qposadr[backend.model.body(f"bowl{i}").jntadr[0]]
        backend.data.qpos[start:start+3] = base.position+[0, 0, (2*base.half[2]+.005)*i]
    mj.mj_forward(backend.model, backend.data)
    action = hold(backend)
    backend.step(action)
    assert not backend.success
    for _ in range(24):
        backend.step(action)
    assert backend.success
    assert backend.data.body("bowl2").xpos[2]-backend.data.body("bowl0").xpos[2] < 2*base.half[2]


def test_spring_buttons_rebound_and_register_once_per_press(scene):
    load, _ = scene
    backend = load("press_by_number")
    action = hold(backend)
    for i, key in enumerate(backend.goal.sequence):
        for force in (2.3, 0.):
            backend.data.joint(key).qfrc_applied[0] = force
            for _ in range(4):
                backend.step(action)
        assert backend.goal.stage == i+1 and not backend.goal.invalid
    assert backend.success
