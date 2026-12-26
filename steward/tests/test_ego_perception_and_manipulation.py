"""Offline checks for Universal Ego perception and manipulation."""

from __future__ import annotations

import dataclasses
import json
import math
import time
import threading
from typing import Any

import numpy as np
import pytest

import steward.ego.universal_runtime as ur
from steward.ego.universal_runtime import UniversalEgoRuntime, _SkillJob, _TrackedObject
from steward.ego.vlm_grounder import SomBox, VlmBoxAnnotation, VlmConfig, VlmGroundResult, VlmGrounder
from steward.ego.segmenter import Sam3Client, SegmenterError
from steward.ego.server import ego_api
from steward.net import HttpError, call
from steward.perception_services import Endpoint, Service


class _StubLink:
    """Minimal in-memory Robot Port link requiring no sockets."""

    def __init__(self, *, fixed_base: bool = False, holding: bool = False) -> None:
        self.fixed_base = fixed_base
        self.holding = holding
        self.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self._t = 0.0

    def identity(self) -> dict[str, Any]:
        return {"body": "metaworld-sawyer" if self.fixed_base else "steward-bot", "fixedBase": self.fixed_base}

    def proprioception(self) -> dict[str, Any]:
        self._t += 0.05
        return {
            "stamp": self._t,
            "odometry": dict(self.odometry),
            "joints": {"lift": 0.55, "reach": 0.25, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0},
            "gripper": {"state": "closed" if self.holding else "open", "holding": self.holding},
        }

    def command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        return self.proprioception()


def _make_runtime(*, fixed_base: bool = False) -> UniversalEgoRuntime:
    link = _StubLink(fixed_base=fixed_base)
    rt = UniversalEgoRuntime(link, body=link.identity()["body"], identity=link.identity())
    rt.spec = dataclasses.replace(rt.spec, fixed_base=fixed_base)
    return rt


def _add_obj(
    rt: UniversalEgoRuntime,
    eid: str,
    category: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float] = (0.06, 0.06, 0.08),
    *,
    affordances: tuple[str, ...] = ("graspable",),
    color: str = "gray",
) -> _TrackedObject:
    c = np.asarray(center, dtype=float)
    s = np.asarray(size, dtype=float)
    obj = _TrackedObject(
        id=eid,
        category=category,
        categories={category: 0.95},
        prompts=[category],
        prompt_scores={category: 0.95},
        center=c,
        size=s,
        yaw=0.0,
        bottom_z=float(c[2] - s[2] / 2.0),
        top_z=float(c[2] + s[2] / 2.0),
        interior_z=None,
        rim_z=None,
        color=color,
        confidence=0.95,
        uncertainty_m=0.01,
        last_seen=0.0,
        affordances=list(affordances),
    )
    rt.objects[eid] = obj
    return obj



def test_live_sam_fails_over_once_per_url_with_the_remaining_budget(monkeypatch):
    rt = _make_runtime()
    urls = ("http://a.invalid", "http://b.invalid")
    service = Service("sam3", "t", "segmentation", urls, "", "/api/health", 30.0,
                      {"segment": Endpoint("POST", "/api/segment")})
    calls = []

    def send(client, png, prompts, threshold):
        calls.append((client.service.urls, client.service.timeout_s))
        if client.service.urls == urls[:1]:
            raise SegmenterError("no reachable URL")
        return []

    monkeypatch.setenv("STEWARD_SAM_RETRY_FIX", "1")
    monkeypatch.setattr(Sam3Client, "_segment_once", send)
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("nested retry"))
    assert rt._segment_with_failover(Sam3Client(service), b"png", ["mug"], 0.3,
                                     live_deadline=time.monotonic() + 5) == []
    assert [entry[0] for entry in calls] == [urls[:1], urls[1:]]
    assert 0 < calls[1][1] <= calls[0][1] <= 5


def test_live_observation_timeout_and_busy_use_existing_tracks(monkeypatch):
    rt = _make_runtime()
    _add_obj(rt, "e:mug", "mug", (0.45, 0.1, 0.85))
    entered, release = threading.Event(), threading.Event()

    def stalled_sensors():
        entered.set()
        assert release.wait(timeout=5)
        return {"stamp": 100.0}

    monkeypatch.setattr(rt.link, "sensors", stalled_sensors, raising=False)
    monkeypatch.setattr(ur, "_LIVE_OBSERVATION_BUDGET_S", 0.25)
    try:
        response = rt.observe({"prompts": ["mug"]})
        assert entered.is_set()
        assert response["perceptionStatus"] == "budgetExceeded"
        assert [o["id"] for o in response["objects"]] == ["e:mug"]
        assert rt.observe()["perceptionStatus"] == "busy"
    finally:
        release.set()
        rt.stop()
    assert not rt._live_worker.is_alive()
    assert rt.stamp != 100.0


def test_status_cache_isolates_responses_and_does_not_mix_jobs():
    rt = _make_runtime()
    route = "/skill/status"
    original = rt.read_status(route, "a", lambda: {"state": "running", "events": [1]})
    original["events"].clear()
    ready, release = threading.Event(), threading.Event()

    def hold_state():
        with rt._lock:
            ready.set()
            release.wait(timeout=5)

    thread = threading.Thread(target=hold_state)
    thread.start()
    try:
        assert ready.wait(timeout=2)
        response = rt.read_status(route, "a", lambda: pytest.fail("blocked read"))
        assert response == {"state": "running", "events": [1], "snapshotBusy": True}
        with pytest.raises(HttpError) as exc:
            rt.read_status(route, "b", lambda: pytest.fail("blocked read"))
        assert exc.value.status == 503
    finally:
        release.set()
        thread.join(timeout=2)
    assert not thread.is_alive()
    assert rt.read_status(route, "a", lambda: {"state": "succeeded"}) == {"state": "succeeded"}


def test_spatial_context_ranks_stacked_drawers():
    assert ur._color_name(np.array([0.08, 0.08, 0.08], dtype=float)) == "black"
    rt = _make_runtime(fixed_base=True)
    d_bot = _add_obj(rt, "e:d1", "drawer", (0.5, 0.0, 0.72), (0.20, 0.25, 0.08), affordances=("openable",))
    d_mid = _add_obj(rt, "e:d2", "drawer", (0.5, 0.0, 0.82), (0.20, 0.25, 0.08), affordances=("openable",))
    d_top = _add_obj(rt, "e:d3", "drawer", (0.5, 0.0, 0.92), (0.20, 0.25, 0.08), affordances=("openable",))
    assert "bottom" in rt._spatial_context(d_bot)
    assert "middle" in rt._spatial_context(d_mid)
    assert "top" in rt._spatial_context(d_top)


@pytest.mark.parametrize("fast_label", ["box", "cookie box"])
def test_vlm_focus_checks_specific_landmark_labels(monkeypatch, fast_label):
    monkeypatch.setenv("STEWARD_VLM_REASONING_EFFORT", "none")
    rt = _make_runtime()
    target = _add_obj(rt, "package", "box", (0.5, 0.0, 0.8), affordances=("support-surface",))
    counter = _add_obj(rt, "counter", "counter", (0.5, 0.0, 0.65), affordances=("support-surface",))
    floor = _add_obj(rt, "floor", "floor", (0.5, 0.0, 0.05), affordances=("support-surface",))
    robot = _add_obj(rt, "robot", "robot arm", (0.4, 0.0, 0.8), affordances=())
    other = [_add_obj(rt, f"fixture-{i}", "stove", (0.7, i * 0.12, 0.8), affordances=()) for i in range(8)]
    objects = [target, counter, floor, robot, *other]
    for i, obj in enumerate(objects):
        obj.cam_bboxes["head"] = (3 + 4 * i, 5, 11 + 4 * i, 19)
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", "http://vlm.invalid")
    monkeypatch.setenv("STEWARD_VLM_MAX_BOXES", "12")
    calls = []

    def ground(rgb, boxes, prompts, *, cfg, reasoning_effort=None, **kwargs):
        ids = {box.entity_id for box in boxes}
        calls.append((reasoning_effort or cfg.reasoning_effort, ids, prompts))
        assert target.id in ids
        label = "cookie box" if reasoning_effort else fast_label
        return VlmGroundResult(annotations={target.id: VlmBoxAnnotation(label=label, color="unknown", note="")})

    monkeypatch.setattr(rt._vlm_grounder, "ground", ground)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    camera_pose = {"p": [0.0, 0.0, 1.0], "q": [1.0, 0.0, 0.0, 0.0]}
    rt._apply_vlm_grounding(
        {"head": (rgb, camera_pose, 60.0)}, objects, ["cookie box", "counter", "bowl"], {},
        threshold=0.2, allow_rescan=False, live_deadline=time.monotonic() + 10.5,
    )

    assert calls[0][0] == "none"
    assert target.category == "cookie_box"
    if fast_label == "box":
        (effort, ids, prompts), = calls[1:]
        assert effort == "low"
        assert len(ids) == 8
        assert ids <= {obj.id for obj in [target, *other]}
        assert prompts == ["cookie box"]
    else:
        assert len(calls) == 1


@pytest.mark.parametrize("enclosure_category", ["cabinet", "drawer"])
def test_spatial_context_elevated_peers_and_enclosure_interiors(enclosure_category):
    rt = _make_runtime()
    table = _add_obj(rt, "table", "table", (0.5, 0.0, 0.70), (0.90, 0.90, 0.10))
    box = _add_obj(rt, "box", "box", (0.45, 0.0, 0.79), (0.14, 0.14, 0.08))
    low = _add_obj(rt, "low", "bowl", (0.25, 0.0, 0.79))
    high = _add_obj(rt, "high", "white_bowl", (0.45, 0.0, 0.87))
    low.on = high.on = table.id
    enclosure = _add_obj(
        rt, "enclosure", enclosure_category, (0.50, 0.40, 1.00), (0.38, 0.16, 0.36),
        affordances=("openable",),
    )
    enclosure.yaw = math.pi / 2
    inside = _add_obj(rt, "inside", "mug", (0.50, 0.58, 1.00))
    roof = _add_obj(rt, "roof", "mug", (0.50, 0.58, enclosure.top_z + 0.04))
    outside = _add_obj(rt, "outside", "cup", (0.64, 0.40, 1.00))

    entities = {entity.id: entity.state_vars for entity in rt.ego_state().entities}
    assert f"on={box.id}(box)" in entities[high.id]["spatialContext"].value
    assert "elevated=+8cm" in entities[high.id]["spatialContext"].value
    assert "elevated=" not in rt._spatial_context(low)
    assert f"inside={enclosure.id}({enclosure_category})" in entities[inside.id]["spatialContext"].value
    assert "inside=" not in rt._spatial_context(roof)
    assert "inside=" not in rt._spatial_context(outside)


@pytest.mark.parametrize("corroborates", [True, False])
def test_vlm_effort_preserves_specific_sam_evidence(monkeypatch, corroborates):
    monkeypatch.setenv("STEWARD_VLM_REASONING_EFFORT", "none")
    rt = _make_runtime()
    prompt = "tomato sauce"
    leader = _add_obj(rt, "e:leader", "tomato_sauce", (0.5, -0.1, 0.8))
    other = _add_obj(rt, "e:other", "can", (0.5, 0.1, 0.8))
    leader.cam_bboxes["head"] = (4, 5, 20, 28)
    other.cam_bboxes["head"] = (30, 5, 46, 28)
    leader.categories = {"tomato_sauce": 0.62}
    leader.prompts = [prompt]
    leader.prompt_scores = {prompt: 0.62}
    leader.sam_prompt_scores = {prompt: 0.62}
    other.sam_prompt_scores = {"tomato_sauce": 0.12}
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", "http://vlm.invalid")
    monkeypatch.setattr(rt, "_sam_client", lambda: None)
    efforts = []

    def ground(rgb, boxes, prompts, *, cfg, reasoning_effort=None, **kwargs):
        effort = reasoning_effort or cfg.reasoning_effort
        efforts.append(effort)
        if effort == "none":
            return VlmGroundResult(annotations={
                leader.id: VlmBoxAnnotation(label="can", color="unknown", note=""),
                other.id: VlmBoxAnnotation(label=prompt, color="unknown", note=""),
            })
        assert leader.category == "tomato_sauce"
        assert rt.candidates({"name": prompt})["candidates"][0]["id"] == leader.id
        target = leader if corroborates else other
        return VlmGroundResult(annotations={
            target.id: VlmBoxAnnotation(label=prompt, color="unknown", note=""),
        })

    monkeypatch.setattr(rt._vlm_grounder, "ground", ground)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    camera_pose = {"p": [0.0, 0.0, 1.0], "q": [1.0, 0.0, 0.0, 0.0]}
    rt._apply_vlm_grounding(
        {"head": (rgb, camera_pose, 60.0)}, [leader, other], [prompt], {}, threshold=0.2, live_deadline=time.monotonic() + 10.5,
    )
    assert efforts == ["none", "low"]
    assert leader.prompt_scores[prompt] == (0.92 if corroborates else 0.62)
    if not corroborates:
        assert other.prompt_scores[prompt] == pytest.approx(0.67)


def test_candidates_targeted_rescan_and_direct_focused_vlm(monkeypatch):
    monkeypatch.setenv("STEWARD_VLM_REASONING_EFFORT", "none")
    rt = _make_runtime()
    a = _add_obj(rt, "e:a", "bottle", (0.5, -0.08, 0.8))
    b = _add_obj(rt, "e:b", "ketchup", (0.5, 0.08, 0.8))
    for i, obj in enumerate((a, b)):
        obj.vlm_verified = True
        obj.vlm_focused = False
        obj.cam_bboxes["head"] = (4 + 26 * i, 5, 22 + 26 * i, 28)
    b.vlm_label = "ketchup"
    b.prompt_scores["ketchup"] = 0.92
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", "http://vlm.invalid")

    # Direct focused rescan skips the redundant effort=none fast pass and marks vlm_focused.
    seen = []

    def ground(rgb, boxes, prompts, *, cfg, reasoning_effort=None, **kwargs):
        seen.append((reasoning_effort or cfg.reasoning_effort, cfg.image_detail, list(prompts)))
        return VlmGroundResult(annotations={
            a.id: VlmBoxAnnotation(label="tomato sauce", color="red", note=""),
        })

    monkeypatch.setattr(rt._vlm_grounder, "ground", ground)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    camera_pose = {"p": [0.0, 0.0, 1.0], "q": [1.0, 0.0, 0.0, 0.0]}
    rt._apply_vlm_grounding(
        {"head": (rgb, camera_pose, 60.0)}, [a, b], ["tomato sauce"], {},
        threshold=0.2, allow_rescan=True, live_deadline=time.monotonic() + 10.5,
    )
    assert seen == [("low", "high", ["tomato sauce"])]
    assert a.category == "tomato_sauce" and a.vlm_focused is True

    # candidates() rescans an unfocused fast guess once per observation and skips generic prompts.
    monkeypatch.setattr(rt, "_sam_client", lambda: object())
    scans = []

    def refresh(*, extra_prompts, deadline_t0, live_deadline, force=False, save_images=False):
        scans.append(extra_prompts)
        return {"objects": []}

    monkeypatch.setattr(rt, "_refresh_perception", refresh)
    rt.candidates({"name": "ketchup"})
    rt.candidates({"name": " Ketchup "})
    rt.candidates({"name": "carton"})
    assert scans == [["ketchup"]]
    rt.observe()
    b.vlm_focused = True
    rt.candidates({"name": "ketchup"})
    assert scans == [["ketchup"], None]


def test_vlm_low_detail_separates_cache_and_skips_lowres_retries():
    calls = []

    def transport(url, headers, payload, timeout):
        body = json.loads(payload)
        detail = next(
            item["image_url"]["detail"]
            for item in body["messages"][1]["content"]
            if isinstance(item, dict) and item.get("type") == "image_url"
        )
        calls.append(detail)
        content = json.dumps({"boxes": {"1": {"label": "ketchup", "color": "red"}}})
        return json.dumps({
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 220},
        }).encode()

    grounder = VlmGrounder(transport=transport)
    box = SomBox(1, "e:1", (8, 8, 32, 32), "bottle", "red", (0.06, 0.06, 0.14))
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    low_cfg = VlmConfig(base_url="http://vlm.invalid", reasoning_effort="low", image_detail="low")
    high_cfg = VlmConfig(base_url="http://vlm.invalid", reasoning_effort="low", image_detail="high")

    low_res = grounder.ground(rgb, [box], ["ketchup"], cfg=low_cfg)
    assert low_res.attempts == 1 and calls == ["low"]
    assert grounder.ground(rgb, [box], ["ketchup"], cfg=low_cfg).cached
    quick = grounder.ground(rgb, [box], ["ketchup"], cfg=low_cfg, reasoning_effort="none")
    assert not quick.cached and calls == ["low", "low"]
    high_res = grounder.ground(rgb, [box], ["ketchup"], cfg=high_cfg)
    assert not high_res.cached and len(calls) > 2 and all(d == "high" for d in calls[2:])



def test_relation_ranking_precedes_limit_and_flags_ambiguous_matches():
    rt = _make_runtime()
    a = _add_obj(rt, "a", "plate", (0.5, -0.2, 0.8))
    b = _add_obj(rt, "b", "plate", (0.5, 0.2, 0.8))
    _add_obj(rt, "outside", "mug", (0.85, 0.0, 0.8))
    target = _add_obj(rt, "middle", "mug", (0.5, 0.0, 0.8))
    request = {"name": "mug", "operator": "between", "anchors": [a.id, b.id], "limit": 1}
    winner, = rt.candidates(request)["candidates"]
    assert winner["id"] == target.id and winner["relation"]["operator"] == "between"
    assert rt.query("mug", operator="between", anchors=[a.id, b.id])[0]["id"] == target.id
    _add_obj(rt, "other", "mug", (0.5, 0.035, 0.8))
    ambiguous, = rt.candidates(request)["candidates"]
    assert ambiguous["ambiguous"] and ambiguous["requiresReobserve"]


def test_conflicting_color_and_depth_keep_distinct_tracks():
    rt = _make_runtime()
    mug = _add_obj(rt, "mug", "mug", (0.5, 0.0, 0.8), color="red")
    assert rt._matches_category(mug, "blue mug") == 0
    assert not rt.candidates({"name": "blue mug"})["candidates"]
    left = np.zeros((20, 20), dtype=bool)
    left[:, :16] = True
    right = np.fliplr(left)
    depth = np.full(left.shape, 1.0)
    depth[:, :10] = 0.45
    matches = [("mug", 0.85, left), ("cup", 0.8, right)]
    assert len(rt._merge_camera_detections(matches, {})) == 1
    assert len(rt._merge_camera_detections(matches, {}, depth=depth)) == 2


def test_universal_http_status_snapshot_and_spatial_query():
    rt = _make_runtime()
    _add_obj(rt, "a", "plate", (0.5, -0.2, 0.8))
    _add_obj(rt, "b", "plate", (0.5, 0.2, 0.8))
    _add_obj(rt, "far", "mug", (0.85, 0.0, 0.8))
    _add_obj(rt, "middle", "mug", (0.5, 0.0, 0.8))
    server = ego_api(rt).start()
    try:
        url = server.url
        objects = call("GET", url + "/ego/query?category=mug&operator=between&anchors=a,b")["objects"]
        assert objects[0]["id"] == "middle"
        paths = ("/ego/summary", "/ego/state")
        initial = {path: call("GET", url + path) for path in paths}
        with rt._lock:
            for path in paths:
                assert call("GET", url + path, timeout=3) == {**initial[path], "snapshotBusy": True}
        assert sum(record["path"] == "/ego/summary" for record in rt.inputs) == 2
    finally:
        server.stop()
        rt.stop()


@pytest.mark.parametrize("wrist_pitch_max", [0.0, 1.0])
def test_fixed_base_drawer_pull_retry_advances_at_anchored_height(monkeypatch, wrist_pitch_max):
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_heading=False, wrist_pitch_max=wrist_pitch_max)
    drawer = _add_obj(rt, "drawer", "drawer", (0.38, 0.10, 0.25), (0.20, 0.24, 0.12), affordances=("pullable",))
    normal = np.array([-0.8, 0.6])
    monkeypatch.setattr(rt, "_resolve_open_handle", lambda *args, **kwargs: (0.30, 0.10, 0.08, *normal))
    monkeypatch.setattr(rt, "_classify_open_posture", lambda *args: (True, 0.0, 0.0, 0.0))
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kwargs: None)
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, **kwargs: (x, y))
    grip = None
    moves = []
    contacts = []

    def move(x, y, z, **kwargs):
        moves.append((grip, np.array([x, y, z])))
        return True, False

    def set_gripper(state, **kwargs):
        nonlocal grip
        grip = state
        if state == "close":
            assert moves[-1][0] == "open"
            contacts.append(moves[-1][1])
        return {"holding": state == "close"}

    monkeypatch.setattr(rt, "_move_world_xyz", move)
    monkeypatch.setattr(rt, "_set_gripper", set_gripper)
    monkeypatch.setattr(rt, "_measure_articulation_disp", lambda *args, **kwargs: 0.02 if len(contacts) == 1 else 0.15)
    job = _SkillJob(id="open", skill="open", receipt="receipt")
    rt._execute_open_close(job, "open", {"target": drawer.id})

    first, retry = contacts
    assert retry[:2] - first[:2] == pytest.approx(-0.025 * normal)
    assert retry[2] == pytest.approx(drawer.center[2])
    assert job.state == "succeeded"


def test_place_estimates_deep_container_floor_and_centers_inside(monkeypatch):
    rt = _make_runtime()
    rt.link.holding = True
    held = _add_obj(rt, "e:held", "cylinder", (0.5, -0.2, 0.8), (0.05, 0.05, 0.12))
    rt.held_id = held.id
    basket = _add_obj(rt, "e:basket", "basket", (0.5, 0.1, 0.81), (0.24, 0.20, 0.14),
                      affordances=("container", "support-surface"))
    free_spot = rt._free_spot_on
    monkeypatch.setattr(rt, "_free_spot_on", lambda sup, size, offset, *args, **kwargs: (
        (0.54, 0.08) if offset is None else free_spot(sup, size, offset, *args, **kwargs)
    ))

    def plan_for(**params):
        result = rt.predict("place", {"on": basket.id, **params})
        assert result["feasible"], result
        return result["plan"]

    plan = plan_for()
    assert plan["into"] is True and plan["interiorDrop"] is True
    assert plan["spot"] == pytest.approx([0.5, 0.1, 0.870])
    assert plan_for(offset=[0.03, 0.02])["spot"][:2] == pytest.approx([0.53, 0.12])
    assert plan_for(alignTo="left")["spot"][:2] == pytest.approx([0.5, 0.15])
    assert plan_for(into=False)["into"] is False

    basket.interior_z = basket.top_z - 0.02
    shallow = plan_for()
    assert shallow["into"] is False and "interiorDrop" not in shallow
    explicit = plan_for(into=True)
    assert explicit["interiorDrop"] is True
    assert explicit["spot"][2] == pytest.approx(basket.interior_z + 0.025 + 0.35 * held.size[2])
