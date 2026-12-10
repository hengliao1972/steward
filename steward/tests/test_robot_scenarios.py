"""Exercise the shipped robot tests through on-demand authoring and World State scoring."""

from math import atan2, pi, radians

import mujoco
import pytest

from steward.authoring.imported_kitchens import SCENARIOS as BUILTIN_KITCHENS
from steward.authoring.robot_tests import RETIRED_ROBOT_TESTS, ROBOT_TESTS, TEST_SCENE_REVISION
from steward.authoring.service import BUILTIN_SCENARIOS, AuthoringService
from steward.batch import load_splits
from steward.math3d import pose_compose, pose_inverse, quat_from_axis_angle, quat_from_yaw, yaw_from_quat
from steward.net import HttpError, call
from steward.scene.schema import pose
from steward.world.episode_goal import KIND
from steward.world.server import StewardHost
from steward.world.sim import WorldSim


@pytest.fixture(scope="module")
def authoring(tmp_path_factory):
    return AuthoringService(tmp_path_factory.mktemp("robot-scenarios"))


def test_fresh_catalog_offers_all_scenarios_and_loads_puzzles_individually(tmp_path):
    service = AuthoringService(tmp_path)
    catalog = {entry["name"]: entry for entry in service.scenario_catalog()}
    assert set(catalog) == BUILTIN_SCENARIOS.keys() | BUILTIN_KITCHENS.keys()
    assert not catalog["puzzle-cat"]["built"]

    service.ensure_scenario("puzzle-cat")
    assert service.list_scenarios() == sorted([*BUILTIN_KITCHENS, "puzzle-cat"])
    scenario = service.load_scenario("puzzle-cat")
    assert scenario["task"] == catalog["puzzle-cat"]["task"]
    assert len(scenario["goal"]["entities"]) == 9


def test_scene_splits_cover_the_catalog_with_scored_evaluation_tasks():
    manifest = load_splits()
    assert {split: len(names) for split, names in manifest.items()} == {"train": 23, "validation": 8, "test": 3}
    membership = {}
    for split in ("train", "validation", "test"):
        assert manifest[split], split
        for name in manifest[split]:
            assert name not in membership, name
            membership[name] = split
    assert set(membership) == set(BUILTIN_SCENARIOS)
    for prefix in ("phase0-", "puzzle-", "cobot-", "test-pack-"):
        assert len({split for name, split in membership.items() if name.startswith(prefix)}) == 1, prefix
    rack_splits = [split for name, split in membership.items() if name.startswith("test-lab-rack-")]
    assert sorted(rack_splits) == ["test", "train", "validation", "validation"]
    assert all(ROBOT_TESTS[name].goal["kind"] == KIND for name in manifest["validation"] + manifest["test"])


def test_the_screen_hides_the_mug_until_the_robot_moves_to_the_side(tmp_path):
    service = AuthoringService(tmp_path)
    service.ensure_scenario("test-occluded-search")
    scene = service.load_scenario("test-occluded-search")["sceneState"]
    robot = next(entity for entity in scene["entities"] if entity["id"] == "w:robot-1")
    mug = next(entity for entity in scene["entities"] if entity["id"] == "w:mug")

    def mug_visible():
        sim = WorldSim(scene)
        try:
            return sim.primary_camera_sees(robot["id"], mug["id"])
        finally:
            sim.stop()

    assert not mug_visible()
    x, y = -0.7, 1.5
    mug_x, mug_y, _ = mug["pose"]["value"]["p"]
    robot["pose"]["value"] = {"p": [x, y, 0.0], "q": quat_from_yaw(atan2(mug_y - y, mug_x - x))}
    assert mug_visible()


@pytest.mark.parametrize("name", sorted(BUILTIN_SCENARIOS.keys() - ROBOT_TESTS.keys()))
def test_other_builtin_scenarios_load_and_step(authoring, name):
    authoring.ensure_scenario(name)
    scenario = authoring.load_scenario(name)
    sim = WorldSim(scenario["sceneState"], goal=scenario.get("goal"))
    try:
        assert set(sim.robots) == set(scenario["robots"])
        sim.step_seconds(0.1)
        assert sim.time > 0
    finally:
        sim.stop()


@pytest.mark.parametrize("name", ROBOT_TESTS)
def test_shipped_robot_scenario_builds_with_its_declared_body_and_task(authoring, name):
    entry = next(row for row in authoring.scenario_catalog() if row["name"] == name)
    assert not entry["built"]

    authoring.ensure_scenario(name)
    scenario = authoring.load_scenario(name)
    entry = next(row for row in authoring.scenario_catalog() if row["name"] == name)
    assert entry["built"]
    assert entry["task"] == scenario["task"]
    assert entry["robots"]["w:robot-1"]["id"] == ROBOT_TESTS[name].body
    assert scenario["phase"] == ROBOT_TESTS[name].phase

    sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
    sim.step_seconds(0.3)
    report = sim.goal_progress()
    assert report["kind"] == KIND
    assert not report["complete"] and not report["failed"], report

    rig = _Evidence(sim)
    _MILESTONE_EVIDENCE.get(name, lambda _: None)(rig)
    rig.finish(scenario["goal"])
    sim.step_seconds(0.6)
    assert sim.goal_progress()["complete"], sim.goal_progress()


class _Evidence:
    """Set up physical and gripper snapshots to exercise the scorer without a model."""

    def __init__(self, sim):
        self.sim = sim

    def move(self, name, target):
        self.sim._set_root_pose(self.sim.template.entity(f"w:{name}"), target)
        mujoco.mj_forward(self.sim.model, self.sim.data)

    def place(self, name, support, x=0.0, y=0.0, z=0.02, *, q=None):
        ref = self.sim._entity_pose(f"w:{support}")
        self.move(name, pose_compose(ref, pose([x, y, z + 0.001], q)))

    def frame(self):
        self.sim.step_count += 1
        self.sim.goal_progress()

    def hold(self, name, link=None):
        grippers = self.sim.robots["w:robot-1"].grippers
        grip = grippers[link] if link else next(iter(grippers.values()))
        if grip.attached is not None:
            self.sim.events.append({"type": "grasp/release", "entity": grip.attached})
        grip.attached = f"w:{name}" if name else None
        if name:
            self.sim.events.append({"type": "grasp/attach", "entity": grip.attached, "gripper": link,
                                    "baseYaw": yaw_from_quat(self.sim._entity_pose("w:robot-1")["q"])})
        self.frame()

    def base(self, x, y, yaw=0.0):
        sim = self.sim
        sim.command("w:robot-1", {"base": [x, y, yaw]})
        for joint, coordinate in zip(sim.build.names["w:robot-1"].root_joints, (x, y, yaw), strict=True):
            jid = sim.model.joint(joint).id
            sim.data.qpos[sim.model.jnt_qposadr[jid]] = coordinate
        mujoco.mj_forward(sim.model, sim.data)
        self.frame()

    def drawer(self, position, cabinet="cabinet"):
        sim = self.sim
        joint = sim.build.names[f"w:{cabinet}"].joints["drawer_slide"]
        sim.data.qpos[sim.model.joint(joint).qposadr[0]] = position
        mujoco.mj_forward(sim.model, sim.data)

    def in_drawer(self, name, offset=0.0, cabinet="cabinet"):
        sim = self.sim
        body = sim.data.body(sim.build.names[f"w:{cabinet}"].bodies["drawer"])
        self.move(name, pose_compose({"p": body.xpos.tolist(), "q": body.xquat.tolist()},
                                     pose([0.0, offset, 0.011])))

    def finish(self, goal):
        for check in goal["outcomes"]:
            for rule in check["all"]:
                if rule["kind"] == "placement":
                    x, y, z = rule["offset"]
                    q = rule.get("rotation") or (quat_from_axis_angle([1, 0, 0], pi) if rule["up"] < 0
                                                  else quat_from_yaw(radians(rule.get("yawDeg", 0))))
                    self.place(rule["entity"].removeprefix("w:"), rule["reference"].removeprefix("w:"), x, y, z, q=q)
                if rule["kind"] == "within":
                    xyz = [(lo + hi) / 2 for lo, hi in rule["bounds"]]
                    self.move(rule["entity"].removeprefix("w:"),
                              pose_compose(self.sim._entity_pose(rule["container"]), pose(xyz)))


def _detour(rig):
    rig.hold("bowl")
    for x, y in ((-1.08, -1.65), (.10, 1.65), (1.31, -1.65)):
        rig.base(x, y)
    rig.hold(None)


def _search(rig):
    rig.base(-0.7, 1.5, atan2(-1.5, 1.43))
    rig.hold("mug")
    rig.hold(None)


def _retrieve(rig):
    rig.drawer(0.2)
    rig.frame()
    rig.hold("bowl")
    rig.hold(None)
    rig.place("bowl", "target")
    rig.sim.step_seconds(0.1)
    rig.drawer(0.0)


def _lockers(rig, *, close=True):
    rig.drawer(0.2, "west-locker")
    rig.frame()
    rig.place("red", "red-stage")
    rig.sim.step_seconds(0.1)
    rig.drawer(0.0, "west-locker")
    rig.frame()
    rig.drawer(0.2, "east-locker")
    rig.frame()
    rig.place("blue", "blue-stage")
    rig.sim.step_seconds(0.1)
    rig.drawer(0.0, "east-locker")
    rig.in_drawer("red", -0.12, "east-locker")
    rig.in_drawer("green", 0.12, "east-locker")
    rig.sim.step_seconds(0.1)
    rig.drawer(0.2, "west-locker")
    rig.frame()
    rig.in_drawer("blue", cabinet="west-locker")
    rig.sim.step_seconds(0.1)
    if close:
        rig.drawer(0.0, "west-locker")
        rig.in_drawer("blue", cabinet="west-locker")


def _swap(rig):
    rig.place("red", "buffer")
    rig.sim.step_seconds(0.1)
    rig.place("blue", "plate-a")
    rig.sim.step_seconds(0.1)


def _dispatch(rig):
    for entity, plate in (("red", "red-first"), ("blue", "green-destination"), ("green", "blue-destination")):
        rig.place(entity, plate)
        rig.sim.step_seconds(0.09)


def _load_tray(rig):
    rig.place("red", "tray", -0.081, z=0.015)
    rig.place("blue", "tray", 0.081, z=0.015)
    rig.sim.step_seconds(0.10)


def _haul(rig, *, spill=False):
    _load_tray(rig)
    rig.hold("tray")
    if spill:
        rig.move("red", pose([-2.5, -0.95, 0.752]))
        rig.frame()
        rig.place("red", "tray", -0.081, z=0.015)
    rig.base(0.0, 2.64)
    rig.hold(None)
    rig.place("tray", "receiving", z=0.75)
    rig.place("red", "tray", -0.081, z=0.015)
    rig.place("blue", "tray", 0.081, z=0.015)
    rig.sim.step_seconds(0.15)
    rig.place("red", "north-plate")
    rig.place("blue", "south-plate")
    rig.sim.step_seconds(0.1)


def _height(rig):
    _pickup(rig, "black")
    rig.place("black", "check-plate")
    rig.sim.step_seconds(0.09)
    rig.place("red", "south-plate")
    rig.sim.step_seconds(0.09)
    rig.place("black", "north-plate")
    rig.sim.step_seconds(0.09)


def _repair(rig):
    rig.place("red", "refund")
    rig.sim.step_seconds(0.09)
    rig.place("blue", "south-plate")
    rig.sim.step_seconds(0.09)


def _inspect_cards(rig):
    face_down = quat_from_axis_angle([1, 0, 0], pi)
    rig.place("red", "inspect-red", z=0.032, q=face_down)
    rig.sim.step_seconds(0.09)
    rig.place("blue", "inspect-blue", z=0.032, q=face_down)
    rig.sim.step_seconds(0.09)


def _kits(rig):
    rig.place("red-mug", "plain", -0.081, z=0.015)
    rig.place("blue-bowl", "plain", 0.081, z=0.015)
    rig.sim.step_seconds(0.10)
    rig.place("plain", "high", z=0.90)
    rig.place("red-mug", "plain", -0.081, z=0.015)
    rig.place("blue-bowl", "plain", 0.081, z=0.015)
    rig.sim.step_seconds(0.10)
    rig.place("blue-mug", "blue", -0.081, z=0.015)
    rig.place("red-bowl", "blue", 0.081, z=0.015)
    rig.sim.step_seconds(0.10)


def _look_at(rig, entity, x, y):
    px, py, _ = rig.sim._entity_pose(f"w:{entity}")["p"]
    rig.base(x, y, atan2(py - y, px - x))


def _audit(rig):
    _look_at(rig, "marker-blue", -2.40, -0.85)
    _look_at(rig, "marker-green", 0.0, 1.03)
    _look_at(rig, "marker-red", 1.40, 0.15)
    _look_at(rig, "target", 0.0, -1.17)
    rig.base(-2.70, -1.85)


def _pickup(rig, entity):
    rig.hold(entity)
    rig.hold(None)


def _slide_cloth(rig, z=0.756):
    surface = rig.sim._entity_pose("w:coffee")
    for y in (-0.17, 0.14):
        for step in range(26):
            x = -0.36 + step * 0.009
            rig.move("cloth", pose_compose(surface, pose([x, y, z])))
            rig.sim.cleaning.step()
            rig.frame()


def _clean_table(rig):
    rig.place("mug", "mug-stage")
    rig.sim.step_seconds(0.12)
    rig.hold("cloth")
    _slide_cloth(rig)
    rig.hold(None)
    rig.place("cloth", "tools", -0.20, 0.23, 0.75)
    rig.sim.step_seconds(0.12)


def _restock_box(rig):
    rig.place("lid", "stage", z=0.75)
    rig.sim.step_seconds(0.12)
    rig.place("red", "target")
    rig.sim.step_seconds(0.12)
    rig.drawer(0.20)
    rig.frame()
    rig.place("green", "box", -0.085, z=0.015)
    rig.sim.step_seconds(0.12)
    rig.drawer(0.0)
    rig.frame()


def _pick_lab_stock(rig):
    rig.place("orange-block", "red-bin", x=-.035, z=.040, q=quat_from_axis_angle([0, 1, 0], pi / 2))
    rig.sim.step_seconds(.12)


def _collect_lab_packet(rig):
    rig.base(-.6, -1.04, pi / 2)
    assert rig.sim.primary_camera_sees("w:robot-1", "w:sealed-packet")
    rig.hold("sealed-packet")
    rig.hold(None)
    rig.base(.14, -1.53, pi / 2)


def _retrieve_deep_board(rig):
    rig.place("cover", "red-stage")
    rig.sim.step_seconds(.12)
    _look_at(rig, "deep-board", -.13, -1.14)
    rig.place("deep-board", "blue-target")
    rig.sim.step_seconds(.12)
    rig.base(.10, -1.56, pi / 2)


def _shift_case_load(rig):
    sim = rig.sim
    carton = sim._entity_pose("w:transfer_carton")
    insert = pose_compose(pose_inverse(carton), sim._entity_pose("w:transfer_payload"))
    tilted = pose([-.65, -1.30, 1.05], quat_from_axis_angle([1, 0, 0], pi / 6))
    rig.hold("transfer_carton")
    rig.move("transfer_carton", tilted)
    rig.move("transfer_payload", pose_compose(tilted, insert))
    for _ in range(round(.65 / sim.model.opt.timestep)):
        rig.move("transfer_carton", tilted)
        mujoco.mj_step(sim.model, sim.data)
        rig.frame()
    assert next(check for check in sim.goal_progress()["checks"] if check["id"] == "load-shifted-while-held")["status"] == "met"
    rig.hold(None)


_MILESTONE_EVIDENCE = {
    "test-occluded-search": _search,
    "test-handle-heading": lambda rig: _pickup(rig, "mug"),
    "test-drawer-retrieval": _retrieve,
    "test-obstacle-detour": _detour,
    "test-buffer-swap": _swap,
    "test-dispatch-round": _dispatch,
    "test-locker-exchange": _lockers,
    "test-pack-through-gate": _haul,
    "test-height-sort": _height,
    "test-mixed-order-repair": _repair,
    "test-inspect-and-file": _inspect_cards,
    "test-pack-two-kits": _kits,
    "test-inspection-route": _audit,
    "test-table-cleanup": _clean_table,
    "test-covered-stock-replenishment": _restock_box,
    "test-lab-rack-picking": _pick_lab_stock,
    "test-lab-rack-sealed-packet": _collect_lab_packet,
    "test-lab-rack-deep-retrieval": _retrieve_deep_board,
    "test-lab-rack-sliding-load": _shift_case_load,
}


def test_wrong_order_stays_failed_after_the_correct_outcome_and_clears_on_reset(tmp_path):
    service = AuthoringService(tmp_path)
    service.ensure_scenario("test-dispatch-round")
    scenario = service.load_scenario("test-dispatch-round")
    sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
    rig = _Evidence(sim)
    rig.hold("blue")
    rig.hold(None)
    _dispatch(rig)
    rig.finish(scenario["goal"])
    sim.step_seconds(0.6)
    report = sim.goal_progress()
    statuses = {check["id"]: check["status"] for check in report["checks"]}
    assert statuses["red-delivered"] == statuses["blue-delivered"] == "met"
    assert statuses["blue-waits-for-first-drop"] == "violated"
    assert report["failed"] and not report["complete"]

    sim.reset()
    report = sim.goal_progress()
    assert not report["failed"] and not report["complete"]


def test_a_restored_payload_does_not_erase_a_spill(tmp_path):
    service = AuthoringService(tmp_path)
    service.ensure_scenario("test-pack-through-gate")
    scenario = service.load_scenario("test-pack-through-gate")
    sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
    rig = _Evidence(sim)
    _haul(rig, spill=True)
    rig.finish(scenario["goal"])
    sim.step_seconds(0.6)
    report = sim.goal_progress()
    statuses = {check["id"]: check["status"] for check in report["checks"]}
    assert statuses["red-sorted-north"] == statuses["empty-tray-back-at-dispatch"] == "met"
    assert statuses["payload-stays-with-tray-to-receiver"] == "violated"
    assert report["failed"] and not report["complete"]


def test_cleaning_needs_held_cloth_travel_at_surface_height_and_resets_with_the_episode(tmp_path):
    service = AuthoringService(tmp_path)
    service.ensure_scenario("test-table-cleanup")
    scenario = service.load_scenario("test-table-cleanup")
    sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
    rig = _Evidence(sim)
    rig.place("mug", "mug-stage")
    sim.step_seconds(0.12)
    _slide_cloth(rig)
    assert not sim.cleaning.clean("w:coffee")
    rig.hold("cloth")
    _slide_cloth(rig, z=0.84)
    assert not sim.cleaning.clean("w:coffee")
    _slide_cloth(rig)
    assert sim.cleaning.clean("w:coffee")
    sim.reset()
    assert not sim.cleaning.clean("w:coffee") and not sim.goal_progress()["complete"]


def test_a_resealed_box_cannot_skip_the_lid_staging_and_drawer_sequence(tmp_path):
    service = AuthoringService(tmp_path)
    service.ensure_scenario("test-covered-stock-replenishment")
    scenario = service.load_scenario("test-covered-stock-replenishment")
    sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
    _Evidence(sim).finish(scenario["goal"])
    sim.step_seconds(0.5)
    report = sim.goal_progress()
    states = {check["id"]: check["status"] for check in report["checks"]}
    assert states["red-shipped"] == states["box-packed"] == states["lid-replaced"] == "met"
    assert states["lid-staged"] == states["drawer-opened"] == "pending"
    assert not report["complete"]


def test_a_directed_carton_does_not_pass_without_shifting_the_load_while_held(authoring):
    name = "test-lab-rack-sliding-load"
    authoring.ensure_scenario(name)
    scenario = authoring.load_scenario(name)
    sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
    try:
        _Evidence(sim).finish(scenario["goal"])
        sim.step_seconds(.6)
        checks = {check["id"]: check["status"] for check in sim.goal_progress()["checks"]}
        assert checks["carton-directed"] == checks["load-kept-at-unmarked-end"] == "met"
        assert checks["load-shifted-while-held"] == "pending"
        assert not sim.goal_progress()["complete"]
    finally:
        sim.stop()


def test_archiving_both_cards_cannot_skip_face_down_inspection(tmp_path):
    service = AuthoringService(tmp_path)
    service.ensure_scenario("test-inspect-and-file")
    scenario = service.load_scenario("test-inspect-and-file")
    sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
    rig = _Evidence(sim)
    rig.place("red", "inspect-red")
    rig.place("blue", "inspect-blue")
    sim.step_seconds(0.4)
    rig.finish(scenario["goal"])
    sim.step_seconds(0.4)
    statuses = {check["id"]: check["status"] for check in sim.goal_progress()["checks"]}
    assert statuses["red-filed-face-up"] == statuses["blue-filed-face-up"] == "met"
    assert statuses["red-inspected-face-down"] == "pending"
    assert not sim.goal_progress()["complete"]


def test_stowed_bowls_do_not_pass_while_the_drawer_is_open(tmp_path):
    service = AuthoringService(tmp_path)
    service.ensure_scenario("test-locker-exchange")
    scenario = service.load_scenario("test-locker-exchange")
    sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
    _lockers(_Evidence(sim), close=False)
    sim.step_seconds(0.4)
    report = sim.goal_progress()
    statuses = {check["id"]: check["status"] for check in report["checks"]}
    assert statuses["blue-in-west"] == statuses["blue-stowed-before-closing"] == "met"
    assert statuses["both-drawers-closed"] == "pending"
    assert not report["complete"]


def test_held_bowl_can_violate_the_contact_rule_even_with_collisions_disabled(tmp_path):
    service = AuthoringService(tmp_path)
    service.ensure_scenario("test-obstacle-detour")
    scenario = service.load_scenario("test-obstacle-detour")
    sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
    rig = _Evidence(sim)
    rig.hold("bowl")
    grip = next(iter(sim.robots["w:robot-1"].grippers.values()))
    sim._suspend_contacts(sim.robots["w:robot-1"], grip)
    rig.move("bowl", pose([0.1, 0.0, 0.4]))
    rig.frame()
    assert any(check["id"] == "avoid-contact-barrier" and check["status"] == "violated"
               for check in sim.goal_progress()["checks"])


def test_a_previous_generated_scene_is_kept_when_its_scenario_gets_automatic_scoring(tmp_path):
    service = AuthoringService(tmp_path)
    name = "test-handle-heading"
    service.ensure_scenario(name)
    previous = tmp_path / "scenes" / f"{name}.json"
    previous.write_bytes((tmp_path / "scenes" / f"{name}-v{TEST_SCENE_REVISION}.json").read_bytes())
    scene_data = previous.read_bytes()
    service.save_scenario({"name": name, "scene": name, "robots": ["w:robot-1"], "task": "old task"})

    service.ensure_scenario(name)
    assert service.load_scenario(name)["goal"]["kind"] == KIND
    assert previous.read_bytes() == scene_data


def test_retired_cases_do_not_appear_in_a_data_root_that_has_previous_scenarios(tmp_path):
    service = AuthoringService(tmp_path)
    kept = "test-size-select"
    service.ensure_scenario(kept)
    scene = service.load_scenario(kept)["scene"]
    for name in RETIRED_ROBOT_TESTS:
        service.save_scenario({"name": name, "scene": scene, "robots": ["w:robot-1"], "task": "old test"})

    assert service.list_scenarios() == sorted([*BUILTIN_KITCHENS, kept])
    catalog = {record["name"] for record in service.scenario_catalog()}
    assert catalog == BUILTIN_SCENARIOS.keys() | BUILTIN_KITCHENS.keys()
    assert catalog.isdisjoint(RETIRED_ROBOT_TESTS)
    assert all((tmp_path / "scenarios" / f"{name}.json").is_file() for name in RETIRED_ROBOT_TESTS)


def test_a_mug_grasp_from_the_wrong_heading_cannot_be_corrected_by_turning_afterward(tmp_path):
    service = AuthoringService(tmp_path)
    service.ensure_scenario("test-handle-heading")
    scenario = service.load_scenario("test-handle-heading")
    sim = WorldSim(scenario["sceneState"], goal=scenario["goal"])
    rig = _Evidence(sim)
    rig.base(-0.7, -0.2, pi / 2)
    rig.hold("mug")
    rig.base(-0.7, 0.0)
    rig.hold(None)
    rig.finish(scenario["goal"])
    sim.step_seconds(0.4)
    report = sim.goal_progress()
    statuses = {check["id"]: check["status"] for check in report["checks"]}
    assert statuses["mug-heading"] == "met" and statuses["pick-faces-start-heading"] == "violated"
    assert report["failed"] and not report["complete"]


def test_world_endpoint_scores_an_edit_as_failed_and_the_robot_port_has_no_score(tmp_path):
    host = StewardHost(tmp_path, scenario="test-size-select").start()
    try:
        wca = host.wca.url
        score = call("GET", f"{wca}/wca/goal")["goal"]
        assert not score["complete"] and not score["failed"]
        host.sim.edit_move("w:small", {"on": "w:table", "offset": [0.35, -0.23]})
        score = call("GET", f"{wca}/wca/goal")["goal"]
        assert score["failed"] and not score["complete"]
        assert any(check["id"] == "unedited-world" and check["status"] == "violated" for check in score["checks"])
        with pytest.raises(HttpError) as error:
            call("GET", f"{host.robot_servers['w:robot-1'].url}/wca/goal")
        assert error.value.status == 404
    finally:
        host.stop()
