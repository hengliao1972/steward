"""Exercise the household scorers through World state, without a renderer or agent."""

import copy
import json
from contextlib import contextmanager
from math import pi

import mujoco
import pytest

from steward.assets.cobot import park
from steward.authoring import service
from steward.authoring.service import AuthoringService
from steward.embodiments import with_body
from steward.math3d import quat_from_axis_angle
from steward.scene.schema import pose
from steward.world.episode_goal import KIND
from steward.world.sim import WorldSim

NAMES = ("phase0-kitchen", "phase0-shuttle", "phase0-chores", "cobot-table", "cobot-kitchen", "cobot-errand")


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    author = AuthoringService(tmp_path_factory.mktemp("household"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(service, "render_template", lambda *a, **kw: [])
        patch.setattr(service, "render_scene", lambda *a, **kw: [])
        for name in NAMES:
            author.ensure_scenario(name)
    return author


@pytest.fixture
def world(catalog):
    sims = []

    def start(name, *, tied_bowls=False):
        scenario = catalog.load_scenario(name)
        if tied_bowls:
            # Exercise a small red bowl and two equal larger bowls.
            entities = {entity["id"]: entity for entity in scenario["sceneState"]["entities"]}
            for dst, src in (("red", "blue"), ("blue", "green")):
                entities[f"w:bowl-{dst}"]["body"] = copy.deepcopy(entities[f"w:bowl-{src}"]["body"])
        assert scenario["goal"]["kind"] == KIND
        sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
        sims.append(sim)
        sim.step_seconds(0.35)
        report = sim.goal_progress()
        assert not report["complete"] and not report["failed"], report
        return sim

    yield start
    for sim in sims:
        sim.stop()


def _move(sim, name, x, y, z, q=None):
    sim._set_root_pose(sim.template.entity(f"w:{name}"), pose([x, y, z], q))
    mujoco.mj_forward(sim.model, sim.data)


def _sample(sim):
    sim.step_count += 1
    mujoco.mj_forward(sim.model, sim.data)
    return sim.goal_progress()


@contextmanager
def _holding(sim, item, hand=None):
    grippers = next(iter(sim.robots.values())).grippers
    grip = grippers[hand] if hand else next(iter(grippers.values()))
    grip.attached = f"w:{item}"
    try:
        _sample(sim)
        yield
    finally:
        grip.attached = None


def _set_robot(sim, *, x=None, **joints):
    robot = "w:cobot-1"
    names = sim.build.names[robot]
    if x is not None:
        sim.command(robot, {"base": [x, 0, 0]})
        sim.data.qpos[sim.model.joint(names.root_joints[0]).qposadr[0]] = x
    sim.command(robot, {"joints": joints})
    for key, q in joints.items():
        sim.data.qpos[sim.model.joint(names.joints[key]).qposadr[0]] = q
    _sample(sim)


def _finished(sim):
    sim.step_seconds(0.45)
    report = sim.goal_progress()
    assert report["complete"] and not report["failed"], report


def _milestones(sim):
    return [c["id"] for c in sim.goal_progress()["checks"] if c["role"] == "milestone" and c["status"] == "met"]


def test_cup_needs_table_contact_release_and_settling(world):
    sim = world("phase0-kitchen")
    _move(sim, "cup-1", 0.3, -0.8, 0.771)
    sim.step_seconds(0.45)
    assert not sim.goal_progress()["complete"]  # The cup rests on the plate.
    _move(sim, "cup-1", 0.7, -0.9, 0.751)
    sim.step_seconds(0.1)
    assert not sim.goal_progress()["complete"]
    with _holding(sim, "cup-1"):
        assert sim.goal_progress()["checks"][-1]["status"] == "pending"
    _finished(sim)
    sim.events.append({"type": "world/edit"})
    assert sim.goal_progress()["failed"]
    sim.reset()
    assert not sim.goal_progress()["failed"] and not sim.goal_progress()["complete"]


def test_cobot_must_park_the_arm_used_to_place_the_bowl(world):
    sim = world("cobot-table")
    with _holding(sim, "bowl-1", "L_link6"):
        _move(sim, "bowl-1", 0.54, 0.42, 0.771)
    sim.step_seconds(0.45)
    assert not sim.goal_progress()["complete"]
    _set_robot(sim, **{f"L_joint{i}": q for i, q in enumerate(park("L"), 1)})
    _finished(sim)


def test_cobot_simultaneous_grips_violate_the_episode(world):
    sim = world("cobot-table")
    with _holding(sim, "bowl-1", "L_link6"), _holding(sim, "plate-1", "R_link6"):
        assert sim.goal_progress()["failed"]
    assert sim.goal_progress()["failed"]


def test_cobot_bowls_nest_on_the_table_and_the_glasses_stay(world):
    sim = world("cobot-kitchen")
    _move(sim, "bowl-green", 0.48, 0, 0.761)
    _move(sim, "bowl-blue", 0.48, 0, 0.771)
    _finished(sim)
    with _holding(sim, "wine-glass"):
        assert sim.goal_progress()["failed"]


def test_errand_requires_arrival_before_raising_the_lift(world):
    sim = world("cobot-errand")
    _set_robot(sim, lift=0.15)
    assert sim.goal_progress()["failed"]
    sim.reset()
    sim.step_seconds(0.35)
    with _holding(sim, "bowl-1"):
        _set_robot(sim, x=1.93)
        _set_robot(sim, lift=0.15)
        _move(sim, "bowl-1", 3.0, 0.2, 0.901)
    _finished(sim)


def test_errand_cannot_skip_carrying_the_bowl(world):
    sim = world("cobot-errand")
    with _holding(sim, "bowl-1"):
        pass
    _move(sim, "bowl-1", 3.0, 0.2, 0.901)
    sim.step_seconds(0.45)
    assert sim.goal_progress()["failed"] and not sim.goal_progress()["complete"]


def test_shuttle_requires_six_ordered_transfers(world):
    sim = world("phase0-shuttle")
    table, cabinet, board = (0.6, -0.9, 0.751), (2.7, 0.6, 0.801), (-2.755, 0.6, 0.851)
    for i, destination in enumerate((board, cabinet, table, board, cabinet, table)):
        item = ("bowl-1", "cup-1")[i % 2]
        with _holding(sim, item):
            _move(sim, item, *destination)
        sim.step_seconds(0.24)
        assert len(_milestones(sim)) == 2 * (i + 1), sim.goal_progress()
        assert not sim.goal_progress()["complete"]
    _finished(sim)


def test_shuttle_forbids_picking_the_wrong_item_or_double_occupancy(world):
    sim = world("phase0-shuttle")
    with _holding(sim, "cup-1"):
        assert sim.goal_progress()["failed"]
    sim.reset()
    sim.step_seconds(0.35)
    with _holding(sim, "bowl-1"):
        _move(sim, "bowl-1", 0.8, -0.95, 0.751)
    sim.step_seconds(0.24)
    assert sim.goal_progress()["failed"]


def _arrange_board(sim):
    _move(sim, "bowl-red", -2.755, 0.6, 0.851)
    _move(sim, "bowl-green", -2.755, 0.6, 0.861)
    _move(sim, "bowl-blue", -2.755, 0.6, 0.871)
    _move(sim, "wine-glass", -2.755, 0.27, 0.851)
    _move(sim, "mug", -2.755, 0.93, 0.851)


def _swap(sim):
    # The 177 mm bear fits under the 144 mm cabinet clearance on its side.
    _move(sim, "teddy-bear", 2.69, 0.52, 0.696, quat_from_axis_angle([1, 0, 0], pi / 2))
    _move(sim, "pistol", 2.67, 0.73, 0.637)
    _move(sim, "toy-airplane", -2.67, 0.72, 0.617)
    _move(sim, "pill-bottle", -2.82, 0.46, 0.617)
    _move(sim, "perfume-bottle", -2.62, 0.46, 0.617)


def test_chores_requires_ordered_row_then_sideboard_then_drawer_exchange(world):
    sim = world("phase0-chores")
    items = ("wine-glass", "mug", "bowl-blue", "bowl-green", "bowl-red")
    for i, item in enumerate(items):
        _move(sim, item, (0.1, 0.28, 0.46, 0.68, 1.0)[i], -0.9 if i else -0.7, 0.751)
    sim.step_seconds(0.3)
    assert not _milestones(sim)
    _move(sim, "wine-glass", 0.1, -0.9, 0.751)
    sim.step_seconds(0.3)
    assert _milestones(sim) == ["sorted-table-row"]
    _arrange_board(sim)
    sim.step_seconds(0.3)
    assert _milestones(sim) == ["sorted-table-row", "stacked-before-swap"]
    assert not sim.goal_progress()["complete"]
    _swap(sim)
    _finished(sim)


def test_chores_final_layout_alone_cannot_pass(world):
    sim = world("phase0-chores")
    _arrange_board(sim)
    _swap(sim)
    sim.step_seconds(0.55)
    assert not _milestones(sim) and not sim.goal_progress()["complete"]


@pytest.mark.parametrize("name", NAMES)
def test_old_local_and_published_records_get_checks_without_modifying_stored_json(catalog, name, tmp_path, monkeypatch):
    local = AuthoringService(tmp_path)
    scenario = catalog.load_scenario(name)
    payload = {key: scenario[key] for key in ("name", "task", "scene", "robots")}
    scene_path = tmp_path / "scenes" / f"{name}.json"
    scenario_path = tmp_path / "scenarios" / f"{name}.json"
    scene_path.write_text(json.dumps(scenario["sceneState"]), encoding="utf-8")
    original = json.dumps(payload)
    scenario_path.write_text(original, encoding="utf-8")
    assert local.load_scenario(name)["goal"] == scenario["goal"]
    assert scenario_path.read_text(encoding="utf-8") == original
    monkeypatch.setattr(service, "published_world", lambda _: (scenario_path, scene_path))
    assert service.load_published_scenario(name)["goal"] == scenario["goal"]
    assert scenario_path.read_text(encoding="utf-8") == original


def test_custom_tasks_and_explicit_goals_take_precedence(catalog, tmp_path):
    local = AuthoringService(tmp_path)
    name = "phase0-kitchen"
    scenario = catalog.load_scenario(name)
    scene = scenario.pop("sceneState")
    scene_path = tmp_path / "scenes" / f"{name}.json"
    scene_path.write_text(json.dumps(scene), encoding="utf-8")
    scenario.pop("goal")
    explicit = {"kind": "another-goal"}
    local.save_scenario(scenario | {"goal": explicit})
    assert local.load_scenario(name)["goal"] == explicit
    local.save_scenario(scenario | {"task": "把杯子放到柜子上。"})
    assert "goal" not in local.load_scenario(name)
    scene["entities"] = [e for e in scene["entities"] if e["id"] != "w:cup-1"]
    scene_path.write_text(json.dumps(scene), encoding="utf-8")
    local.save_scenario(scenario)
    assert "goal" not in local.load_scenario(name)


@pytest.mark.parametrize("name", ("cobot-table", "cobot-errand"))
def test_cobot_joint_checks_only_apply_to_the_matching_body(catalog, name):
    scenario = catalog.load_scenario(name)
    assert with_body(scenario, "cobot-magic")["goal"] == scenario["goal"]
    assert "goal" not in with_body(scenario, "steward-bot")
    kitchen = catalog.load_scenario("cobot-kitchen")
    assert with_body(kitchen, "steward-bot")["goal"] == kitchen["goal"]


@pytest.mark.parametrize(("bottom", "middle"), [("green", "blue"), ("blue", "green")])
def test_physical_size_and_ties_determine_stack_and_row_order(world, bottom, middle):
    sim = world("cobot-kitchen", tied_bowls=True)
    _move(sim, f"bowl-{bottom}", 0.48, 0, 0.751)
    _move(sim, f"bowl-{middle}", 0.48, 0, 0.811)
    _move(sim, "bowl-red", 0.48, 0, 0.825)
    _finished(sim)

    chores = world("phase0-chores", tied_bowls=True)
    row = ("wine-glass", "mug", "bowl-red", f"bowl-{middle}", f"bowl-{bottom}")
    for item, x in zip(row, (0.1, 0.28, 0.46, 0.68, 1.0), strict=True):
        _move(chores, item, x, -0.9, 0.751)
    chores.step_seconds(0.3)
    assert _milestones(chores) == ["sorted-table-row"]


def test_a_small_physical_bowl_cannot_support_the_larger_pair(world):
    sim = world("cobot-kitchen", tied_bowls=True)
    _move(sim, "bowl-red", 0.48, 0, 0.751)
    _move(sim, "bowl-green", 0.48, 0, 0.796)
    _move(sim, "bowl-blue", 0.48, 0, 0.856)
    sim.step_seconds(0.5)
    support = {r.a["entity"]: r.b["entity"] for r in sim._relations() if r.type == "supported-by"}
    assert support["w:bowl-blue"] == "w:bowl-green" and support["w:bowl-green"] == "w:bowl-red"
    assert not sim.goal_progress()["complete"]


@pytest.mark.parametrize("suffix", ["", "-v2"])
def test_retired_records_stay_off_the_menu_but_authored_aliases_still_load(catalog, tmp_path, suffix):
    author = AuthoringService(tmp_path, use_published=True)
    name = "phase0-kitchen-open"
    record = tmp_path / "scenarios" / f"{name}.json"
    original = json.dumps({"name": name, "scene": name + suffix})
    record.write_text(original, encoding="utf-8")
    assert name not in author.list_scenarios()
    assert name not in {entry["name"] for entry in author.scenario_catalog()}
    for call in (author.ensure_scenario, author.load_scenario):
        with pytest.raises(service.AuthoringError, match="use 'phase0-kitchen'"):
            call(name)
    assert record.read_text(encoding="utf-8") == original
    custom = catalog.load_scenario("phase0-kitchen")
    (tmp_path / "scenes/my-kitchen.json").write_text(json.dumps(custom["sceneState"]), encoding="utf-8")
    author.save_scenario({"name": name, "scene": "my-kitchen", "task": "custom", "robots": custom["robots"]})
    assert name in author.list_scenarios()
    assert author.load_scenario(name)["task"] == "custom"
    assert "goal" not in author.load_scenario(name)


def test_merom_fills_only_missing_defaults_in_the_recognized_layout(tmp_path, monkeypatch):
    author = AuthoringService(tmp_path)
    name = "merom-house"
    task = service.BUILTIN_SCENARIOS[name]["task"]
    assert task and next(r for r in author.scenario_catalog() if r["name"] == name)["task"] == task
    author.ensure_scenario(name)
    record = tmp_path / "scenarios" / f"{name}.json"
    scene = tmp_path / "scenes" / f"{name}.json"
    monkeypatch.setattr(service, "published_world", lambda _: (record, scene))
    blank = {"name": name, "scene": name, "robots": ["w:robot-1"], "task": ""}
    original = json.dumps(blank)
    record.write_text(original, encoding="utf-8")
    for load in (author.load_scenario, service.load_published_scenario):
        loaded = load(name)
        assert loaded["task"] == task and loaded["goal"]["outcomes"][0]["id"] == "park-by-sofa"
        assert record.read_text(encoding="utf-8") == original
    for override in ({"task": "custom"}, {"task": "custom", "goal": {"kind": "custom"}}, {"goal": None}):
        record.write_text(json.dumps(blank | override), encoding="utf-8")
        loaded = service.load_published_scenario(name)
        assert loaded["task"] == override.get("task", "") and loaded.get("goal") == override.get("goal")
    record.write_text(original, encoding="utf-8")
    state = json.loads(scene.read_bytes())
    state["entities"] = [e for e in state["entities"] if e["id"] != "w:sofa_xhxdqf_0"]
    scene.write_text(json.dumps(state), encoding="utf-8")
    loaded = service.load_published_scenario(name)
    assert loaded["task"] == "" and "goal" not in loaded
