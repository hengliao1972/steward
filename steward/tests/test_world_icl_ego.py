"""Concise unit tests for World-ICL Ego ledger, toggle/guidance API, and runtime improvements."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steward.ego import reflection, server as ego_server, universal_runtime as ur_mod
from steward.ego.universal_runtime import UniversalEgoRuntime, _SkillJob, _TrackedObject, _color_name
from steward.ego.vlm_grounder import (
    SomBox,
    VlmBoxAnnotation,
    VlmConfig,
    VlmGroundResult,
    VlmGrounder,
    should_trigger_vlm,
)
from steward.ego.world_icl_ledger import (
    EpisodeWorldLedger,
    action_signature,
    infer_stop_reason,
    normalize_world_icl_mode,
    world_icl_blocking_enabled,
    world_icl_enabled,
)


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


def test_world_icl_disabled_by_default_and_mode_normalization(monkeypatch):
    monkeypatch.delenv("STEWARD_WORLD_ICL", raising=False)
    assert not world_icl_enabled()
    assert not world_icl_blocking_enabled()
    assert normalize_world_icl_mode("0") == "off"
    assert normalize_world_icl_mode("shadow") == "shadow"
    assert normalize_world_icl_mode("block") == "block"
    with pytest.raises(ValueError):
        normalize_world_icl_mode("invalid_mode")


def test_ledger_blocks_repeated_identical_failure_and_allows_after_change():
    ledger = EpisodeWorldLedger()
    sig = action_signature("pick", {"target": "e:bowl", "label": "bowl"})
    ledger.record(
        stamp=1.0,
        skill="pick",
        target_id="e:bowl",
        label="bowl",
        arm=None,
        target_pos=(0.5, 0.0, 0.8),
        base_pose=(0.0, 0.0, 0.0),
        holding_before=False,
        holding_after=False,
        obj_disp=0.0,
        tcp_disp=0.05,
        status="failed",
        message="gripper empty",
        action_sig=sig,
    )
    v1 = ledger.check_pre_execution(
        skill="pick",
        target_id="e:bowl",
        label="bowl",
        arm=None,
        target_pos=(0.5, 0.0, 0.8),
        base_pose=(0.0, 0.0, 0.0),
        holding_state=False,
        is_dual_arm=False,
        fixed_base=True,
        action_sig=sig,
        blocking=True,
    )
    assert not v1.feasible and v1.reason

    # An intervening physical change unlocks retrying the target.
    ledger.record(
        stamp=2.0,
        skill="open",
        target_id="e:drawer",
        label="drawer",
        arm=None,
        target_pos=(0.5, 0.0, 0.7),
        base_pose=(0.0, 0.0, 0.0),
        holding_before=False,
        holding_after=False,
        obj_disp=0.15,
        tcp_disp=0.15,
        status="succeeded",
        message="opened",
        action_sig="open:e:drawer",
    )
    v2 = ledger.check_pre_execution(
        skill="pick",
        target_id="e:bowl",
        label="bowl",
        arm=None,
        target_pos=(0.5, 0.0, 0.8),
        base_pose=(0.0, 0.0, 0.0),
        holding_state=False,
        is_dual_arm=False,
        fixed_base=True,
        action_sig=sig,
        blocking=True,
    )
    assert v2.feasible


def test_ledger_requires_reobserve_never_blocks_retry():
    assert (
        infer_stop_reason("place", "failed", "retract_partial", {"requires_reobserve": True})
        == "requires_reobserve"
    )
    ledger = EpisodeWorldLedger()
    sig = action_signature("place", {"target": "e:plate", "label": "plate"})
    ledger.record(
        stamp=1.0,
        skill="place",
        target_id="e:plate",
        label="plate",
        arm=None,
        target_pos=(0.5, 0.0, 0.8),
        base_pose=(0.0, 0.0, 0.0),
        holding_before=True,
        holding_after=False,
        obj_disp=0.0,
        tcp_disp=0.1,
        status="failed",
        message="unverified",
        postcondition={"requires_reobserve": True},
        action_sig=sig,
    )
    verdict = ledger.check_pre_execution(
        skill="place",
        target_id="e:plate",
        label="plate",
        arm=None,
        target_pos=(0.5, 0.0, 0.8),
        base_pose=(0.0, 0.0, 0.0),
        holding_state=True,
        is_dual_arm=False,
        fixed_base=True,
        action_sig=sig,
        blocking=True,
    )
    assert verdict.feasible


def test_reflection_merges_physical_diagnosis():
    diag = {"key": "empty-grasp", "label": "Empty grasp", "advice": "Re-observe before retrying."}
    out = reflection.reflect(
        [], {}, {}, reflection.ReflectionConfig(),
        {"tool": "pick", "message": "grasp miss"},
        physical_diagnosis=diag,
        world_ledger=[{"skill": "pick", "status": "failed"}],
    )
    assert out["cause"]["key"] == "empty-grasp"
    assert "Re-observe" in out["cause"]["advice"]
    assert out["physicalDiagnosis"] == diag


def test_toggle_guidance_endpoints_and_nonblocking_snapshots(monkeypatch, tmp_path):
    guidance_path = tmp_path / "guidance.json"
    guidance_path.write_text(
        json.dumps({
            "advisory": True,
            "playbookVersion": 1,
            "libraryVersion": 2,
            "rules": [{"id": "G-01", "when": "Planning", "do": "Use macro skills.", "check": "Check receipts."}],
            "cards": [{
                "card_id": "mem-111122223333",
                "action_verbs": ["pick", "place"],
                "object_roles": ["graspable", "container"],
                "operators": ["inside"],
                "embodiment_tags": ["tabletop"],
                "stages": [{"goal": "Place inside container", "arm_policy": "active_holding_arm", "action_family": "place", "postcondition": "inside"}],
                "params": {"release_height_margin_m": 0.02},
            }],
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("STEWARD_WORLD_ICL", "shadow")
    monkeypatch.setenv("STEWARD_WORLD_ICL_ACTIVATION", "on_demand")
    monkeypatch.setenv("STEWARD_WORLD_ICL_GUIDANCE", str(guidance_path))

    rt = _make_runtime(fixed_base=True)
    _add_obj(rt, "e:bowl", "bowl", (0.5, 0.0, 0.8))
    routes = {}
    monkeypatch.setattr(ego_server, "JsonServer", lambda handlers, **kw: handlers)
    routes = ego_server.ego_api(rt)

    st = routes[("GET", "/ego/world_icl")]({}, {})
    assert st["activation"] == "on_demand" and st["envMode"] == "shadow" and st["mode"] == "off"

    updated = routes[("POST", "/ego/world_icl")]({}, {"mode": "block", "activation": "always"})
    assert updated["mode"] == "block" and updated["blocking"] is True and updated["overridden"] is True

    guide = routes[("GET", "/ego/world_icl/guidance")]({"q": "put the bowl inside the basket", "top_k": "2"}, {})
    assert guide["versionTag"] == "wicl-v2"
    assert guide["available"] is True and guide["advisory"] is True
    assert any(c["card_id"] == "mem-111122223333" for c in guide["cards"])

    # Non-blocking snapshots answer immediately while rt._lock is held.
    rt._publish_read_snapshots()
    acquired, release = threading.Event(), threading.Event()

    def _hold():
        with rt._lock:
            acquired.set()
            release.wait(timeout=3.0)

    t = threading.Thread(target=_hold, daemon=True)
    t.start()
    try:
        assert acquired.wait(timeout=1.0)
        t0 = time.monotonic()
        summ = routes[("GET", "/ego/summary")]({}, {})
        state = routes[("GET", "/ego/state")]({}, {})
        assert time.monotonic() - t0 < 0.25
        assert "objects" in summ and "entities" in state
    finally:
        release.set()
        t.join(timeout=2.0)


def test_live_observe_budget_vlm_env_color_and_spatial_context(monkeypatch):
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("STEWARD_VLM_REASONING_EFFORT", "none")
    monkeypatch.setenv("STEWARD_VLM_RESCAN_REASONING_EFFORT", "medium")
    monkeypatch.setenv("STEWARD_VLM_IMAGE_DETAIL", "low")
    cfg = VlmConfig.from_env()
    assert cfg.reasoning_effort == "none"
    assert cfg.rescan_reasoning_effort == "medium"
    assert cfg.image_detail == "low"

    # Dark low-saturation object classifies as black rather than gray.
    assert _color_name(np.array([0.08, 0.08, 0.08], dtype=float)) == "black"

    # Vertical stack ranking populates spatialContext for stacked drawer tracks.
    rt = _make_runtime(fixed_base=True)
    d_bot = _add_obj(rt, "e:d1", "drawer", (0.5, 0.0, 0.72), (0.20, 0.25, 0.08), affordances=("openable",))
    d_mid = _add_obj(rt, "e:d2", "drawer", (0.5, 0.0, 0.82), (0.20, 0.25, 0.08), affordances=("openable",))
    d_top = _add_obj(rt, "e:d3", "drawer", (0.5, 0.0, 0.92), (0.20, 0.25, 0.08), affordances=("openable",))
    assert "bottom" in rt._spatial_context(d_bot)
    assert "middle" in rt._spatial_context(d_mid)
    assert "top" in rt._spatial_context(d_top)

    # Stalled sensor call respects STEWARD_LIVE_OBSERVE_BUDGET_S and returns tracked objects.
    _add_obj(rt, "e:mug", "mug", (0.45, 0.1, 0.85))
    monkeypatch.setenv("STEWARD_LIVE_OBSERVE_BUDGET_S", "0.1")
    monkeypatch.setattr(rt, "_sam_client", lambda: object())
    entered, release = threading.Event(), threading.Event()

    def _stalled_sensors():
        entered.set()
        release.wait(timeout=3.0)
        return {"stamp": 100.0}

    monkeypatch.setattr(rt.link, "sensors", _stalled_sensors, raising=False)
    try:
        resp = rt.observe({"prompts": ["mug"]})
        assert entered.wait(timeout=2.0)
        assert any(o["id"] == "e:mug" for o in resp["objects"])
    finally:
        release.set()


@pytest.mark.parametrize("fast_label", ["box", "cookie box"])
def test_vlm_focus_checks_specific_landmark_labels(monkeypatch, fast_label):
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
    monkeypatch.setenv("STEWARD_VLM_REASONING_EFFORT", "none")
    monkeypatch.setenv("STEWARD_VLM_RESCAN_REASONING_EFFORT", "low")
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
        threshold=0.2, allow_rescan=False,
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


@pytest.mark.parametrize("corroborates", [True, False])
def test_vlm_effort_preserves_specific_sam_evidence(monkeypatch, corroborates):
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
    monkeypatch.setenv("STEWARD_VLM_REASONING_EFFORT", "none")
    monkeypatch.setenv("STEWARD_VLM_RESCAN_REASONING_EFFORT", "low")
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
        {"head": (rgb, camera_pose, 60.0)}, [leader, other], [prompt], {}, threshold=0.2,
    )
    assert efforts == ["none", "low"]
    assert leader.prompt_scores[prompt] == (0.92 if corroborates else 0.62)
    if not corroborates:
        assert other.prompt_scores[prompt] == pytest.approx(0.67)


def test_candidates_targeted_rescan_and_direct_focused_vlm(monkeypatch):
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
    monkeypatch.setenv("STEWARD_VLM_REASONING_EFFORT", "none")
    monkeypatch.setenv("STEWARD_VLM_RESCAN_REASONING_EFFORT", "low")
    monkeypatch.setenv("STEWARD_VLM_RESCAN_IMAGE_DETAIL", "low")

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
        threshold=0.2, allow_rescan=True,
    )
    assert seen == [("low", "low", ["tomato sauce"])]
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
    high_res = grounder.ground(rgb, [box], ["ketchup"], cfg=high_cfg)
    assert not high_res.cached and calls[0] == "low" and len(calls) > 1 and all(d == "high" for d in calls[1:])


def test_place_estimates_deep_container_floor_and_centers_inside(monkeypatch):
    monkeypatch.delenv("STEWARD_WORLD_ICL", raising=False)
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


def test_ego_fix1_sparse_tabletop_fallback_and_vlm_trigger(monkeypatch):
    # Part A: should_trigger_vlm allows sparse <=1-object scenes (unprompted, tiny, or placeholder)
    # while preserving False for a normal-sized single object explicitly matching requested_prompts.
    cfg_on = VlmConfig(base_url="http://127.0.0.1:9999/v1")
    assert should_trigger_vlm([{"id": "e:1", "category": "block"}], [], cfg=cfg_on) is True
    assert should_trigger_vlm(
        [{"id": "e:1", "category": "block", "prompts": ["block"], "sizeM": [0.008, 0.008, 0.006]}],
        ["block"],
        cfg=cfg_on,
    ) is True
    assert should_trigger_vlm(
        [{"id": "e:1", "category": "object", "prompts": ["object"], "sizeM": [0.05, 0.05, 0.05]}],
        ["object"],
        cfg=cfg_on,
    ) is True
    assert should_trigger_vlm(
        [{"id": "e:1", "category": "mug", "prompts": ["mug"], "sizeM": [0.08, 0.08, 0.10]}],
        ["mug"],
        cfg=cfg_on,
    ) is False
    assert should_trigger_vlm(
        [{"id": "e:1", "category": "block", "vlmVerified": True}],
        [],
        cfg=cfg_on,
    ) is False

    # Part B: SAM fallback triggers when all non-support detections are tiny false positives (<25mm),
    # and does NOT re-trigger when a normal-sized (>=25mm) non-support detection is present.
    rt = _make_runtime(fixed_base=True)
    h, w = 64, 64
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    depth = np.full((h, w), 0.70, dtype=np.float32)
    tiny_mask = np.zeros((h, w), dtype=bool)
    tiny_mask[30:32, 30:32] = True  # ~0.01m speck at 0.7m
    big_mask = np.zeros((h, w), dtype=bool)
    big_mask[20:40, 20:40] = True  # >0.10m block at 0.7m

    cam_pose = {"p": [0.0, 0.0, 1.0], "q": [1.0, 0.0, 0.0, 0.0]}
    monkeypatch.setattr(rt, "_camera_pose", lambda cid, **kw: cam_pose)
    monkeypatch.setattr(rt, "_body_boxes", lambda **kw: [])
    monkeypatch.setattr(rt, "_sam_client", lambda: object())
    monkeypatch.setattr(rt, "_apply_vlm_grounding", lambda *a, **kw: [])
    monkeypatch.setattr(rt.link, "sensors", lambda **kw: {
        "stamp": 1.0, "imaging": "rgbd", "cameras": ["head"], "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
    }, raising=False)
    monkeypatch.setattr(rt.link, "rgbd", lambda cid, **kw: b"stub", raising=False)
    monkeypatch.setattr(ur_mod, "decode_rgbd", lambda raw: {
        "rgb": rgb, "depth": depth, "fovy": 60.0,
        "header": {"stamp": 1.0, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "joints": {}},
    })

    calls_tiny: list[list[str]] = []

    def _sam_tiny(img, prompts_in, th, **kw):
        calls_tiny.append(list(prompts_in))
        if len(calls_tiny) == 1:
            return [("red block", 0.40, tiny_mask)]
        return [("red object", 0.85, big_mask)]

    monkeypatch.setattr(rt, "_run_sam3_chunked", _sam_tiny)
    rt.observe({"prompts": ["red cube"]})
    assert len(calls_tiny) >= 2, f"expected sparse fallback scan after tiny <25mm detection, got {calls_tiny}"
    assert any("red object" in c or "red block" in c for c in calls_tiny[1:])

    # Normal-sized non-support detection should NOT trigger sparse fallback
    rt2 = _make_runtime(fixed_base=True)
    monkeypatch.setattr(rt2, "_camera_pose", lambda cid, **kw: cam_pose)
    monkeypatch.setattr(rt2, "_body_boxes", lambda **kw: [])
    monkeypatch.setattr(rt2, "_sam_client", lambda: object())
    monkeypatch.setattr(rt2, "_apply_vlm_grounding", lambda *a, **kw: [])
    monkeypatch.setattr(rt2.link, "sensors", lambda **kw: {
        "stamp": 2.0, "imaging": "rgbd", "cameras": ["head"], "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
    }, raising=False)
    monkeypatch.setattr(rt2.link, "rgbd", lambda cid, **kw: b"stub", raising=False)
    calls_big: list[list[str]] = []

    def _sam_big(img, prompts_in, th, **kw):
        calls_big.append(list(prompts_in))
        return [("red cube", 0.90, big_mask)]

    monkeypatch.setattr(rt2, "_run_sam3_chunked", _sam_big)
    rt2.observe({"prompts": ["red cube"]})
    assert len(calls_big) == 1


def test_ego_fix2_thin_support_relations_and_color_fallback_z_extent(monkeypatch):
    # Part A: _update_relations() widens bot_tol to 0.012m for thin horizontal supports
    # and exempts occluded thin supports when XY footprints overlap from above.
    rt = _make_runtime(fixed_base=True)
    table = _add_obj(rt, "e:table", "table", (0.50, 0.00, 0.37), (0.80, 0.80, 0.74), affordances=("support-surface",))
    pad = _add_obj(rt, "e:pad", "plate", (0.50, 0.00, 0.748), (0.08, 0.08, 0.006), affordances=("support-surface",))
    # Depth noise pushes pad.bottom_z=0.745 slightly above block.bottom_z=0.738 (delta=0.007m <= 0.012m)
    blk = _add_obj(rt, "e:blk", "block", (0.50, 0.00, 0.763), (0.05, 0.05, 0.05))
    rt._update_relations()
    assert blk.on == pad.id

    # Severely occluded thin support (visible strip smaller than 75% of block area and shifted to edge)
    pad.center = np.array([0.535, 0.00, 0.746], dtype=float)
    pad.size = np.array([0.03, 0.04, 0.006], dtype=float)
    pad.bottom_z = 0.743
    pad.top_z = 0.749
    rt._update_relations()
    assert blk.on == pad.id

    # Off-target block 10cm away on the table must NOT attach to the thin pad
    off_blk = _add_obj(rt, "e:off", "block", (0.66, 0.00, 0.765), (0.05, 0.05, 0.05))
    rt._update_relations()
    assert off_blk.on == table.id

    # Part B: Primary-color fallback floors Z-size at 0.004m (not 0.04m) and includes support-surface when flat
    rt_fb = _make_runtime(fixed_base=True)
    h, w = 64, 64
    rgb = np.full((h, w, 3), 210, dtype=np.uint8)
    rgb[26:38, 26:38] = [20, 25, 220]  # bright flat blue patch
    depth = np.full((h, w), 0.70, dtype=np.float32)
    # Camera looking straight down (-z) from z=1.45 so constant depth=0.70 lies on a flat z=0.75 plane
    cam_pose = {"p": [0.50, 0.00, 1.45], "q": [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]}
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)
    monkeypatch.setattr(rt_fb, "_camera_pose", lambda cid, **kw: cam_pose)
    monkeypatch.setattr(rt_fb, "_body_boxes", lambda **kw: [])
    monkeypatch.setattr(rt_fb, "_sam_client", lambda: object())
    monkeypatch.setattr(rt_fb, "_run_sam3_chunked", lambda *a, **kw: [])
    monkeypatch.setattr(rt_fb.link, "sensors", lambda **kw: {
        "stamp": 1.0, "imaging": "rgbd", "cameras": ["head"], "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
    }, raising=False)
    monkeypatch.setattr(rt_fb.link, "rgbd", lambda cid, **kw: b"stub", raising=False)
    monkeypatch.setattr(ur_mod, "decode_rgbd", lambda raw: {
        "rgb": rgb, "depth": depth, "fovy": 60.0,
        "header": {"stamp": 1.0, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "joints": {}},
    })
    rt_fb.observe({"prompts": ["blue pad"]})
    blue_objs = [o for o in rt_fb.objects.values() if o.color == "blue"]
    assert len(blue_objs) == 1
    assert float(blue_objs[0].size[2]) == pytest.approx(0.004, abs=0.002)
    assert "support-surface" in blue_objs[0].affordances


def test_ego_fix3_parallel_handover_retry_width_offset_stale_id_and_pour_predict(monkeypatch):
    # Part A: Parallel-mount dual-arm (half_sep=0.30 < 0.35) scales tgt_off_y from object width
    # and executes pinch retry on initial miss.
    class _ParallelDualLink:
        def __init__(self) -> None:
            self.tcps = {"left": [0.22, 0.28, 0.22], "right": [0.22, -0.22, 0.22]}
            self.grippers = {
                "left": {"state": "open", "holding": False},
                "right": {"state": "closed", "holding": True},
            }
            self.left_close_count = 0

        def identity(self) -> dict[str, Any]:
            return {
                "robotId": "dual-1",
                "embodiment": "robotwin-aloha-agilex",
                "fixedBase": True,
                "arms": {
                    "left": {"tool_offset": 0.0, "lateral": 0.30, "z": 0.20},
                    "right": {"tool_offset": 0.0, "lateral": -0.30, "z": 0.20},
                },
                "grippers": {"left": "left", "right": "right"},
            }

        def proprioception(self) -> dict[str, Any]:
            return {
                "stamp": 1.0,
                "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
                "joints": {},
                "tcp_left": {"position": list(self.tcps["left"]), "orientation": [1.0, 0.0, 0.0, 0.0]},
                "tcp_right": {"position": list(self.tcps["right"]), "orientation": [1.0, 0.0, 0.0, 0.0]},
                "gripper_left": dict(self.grippers["left"]),
                "gripper_right": dict(self.grippers["right"]),
            }

    link = _ParallelDualLink()
    rt = UniversalEgoRuntime(link, body="robotwin-aloha-agilex", identity=link.identity())
    _add_obj(rt, "e:wide", "block", (0.22, -0.22, 0.82), (0.06, 0.04, 0.04))
    rt.holding_right = "e:wide"
    rt.gripper_states["right"] = {"state": "closed", "holding": True}
    rt.gripper_states["left"] = {"state": "open", "holding": False}
    rt._safe_post_motion_reobserve = lambda **kw: None
    rt._clamp_xy_to_reach = lambda x, y, arm=None: (float(x), float(y))
    rt._step_clock = lambda dt=0.04: rt.stamp

    moves: list[tuple[str, float, float, float]] = []

    def _fake_move(tx, ty, tz, *, arm=None, **kw):
        side = rt._canon_arm(arm)
        link.tcps[side] = [float(tx), float(ty), float(tz)]
        moves.append((side, float(tx), float(ty), float(tz)))
        return True, False

    def _fake_grip(state, *, arm=None, **kw):
        side = rt._canon_arm(arm)
        link.grippers[side]["state"] = state
        if state == "open":
            link.grippers[side]["holding"] = False
        elif side == "left":
            link.left_close_count += 1
            # Miss initial pinch, succeed on retry!
            link.grippers[side]["holding"] = link.left_close_count >= 2
        rt.gripper_states[side] = dict(link.grippers[side])
        return dict(link.grippers[side])

    rt._move_world_xyz = _fake_move
    rt._set_gripper = _fake_grip

    job = _SkillJob(id="j_retry", skill="pick", receipt="r_retry")
    rt._execute_bimanual_handover(job, "e:wide", "right", "left", np.array([0.22, -0.22, 0.82]))
    assert job.state == "succeeded", job.message
    assert link.left_close_count == 2
    assert rt.holding_left == "e:wide" and rt.holding_right is None
    # Verify width-scaled initial grasp offset: 0.45 * 0.06 = 0.027m from donor stage pose
    donor_stage = moves[0]
    rx_initial = moves[2]
    rx_retry = moves[3]
    assert donor_stage[0] == "right" and rx_initial[0] == "left" and rx_retry[0] == "left"
    assert abs((rx_initial[2] - donor_stage[2]) - 0.027) < 1e-4
    # Retry moves deeper toward donor along -y_dir
    assert rx_retry[2] < rx_initial[2] - 0.005

    # Part B: Stale other_held ID still in self.objects does not block TCP-proximity handover detection
    link.tcps["right"] = [0.22, -0.05, 0.25]
    rt._read_proprio()
    rt.holding_right = "e:stale"
    rt.holding_left = None
    rt.gripper_states["right"] = {"state": "closed", "holding": True}
    stale = _add_obj(rt, "e:stale", "block", (0.22, -0.28, 0.05), (0.04, 0.04, 0.04))
    stale.last_seen = 1.0
    reseg = _add_obj(rt, "e:reseg", "block", (0.22, -0.04, 0.25), (0.04, 0.04, 0.04))
    reseg.last_seen = 2.0
    distant = _add_obj(rt, "e:far", "block", (0.22, 0.22, 0.05), (0.04, 0.04, 0.04))
    distant.last_seen = 2.0
    assert rt._detect_bimanual_handover_source("e:reseg", "left") == "right"
    assert rt._detect_bimanual_handover_source("e:far", "left") is None

    # Part C: predict('pour') verifies holding, self-pour guard, and fixed-base envelope
    monkeypatch.delenv("STEWARD_WORLD_ICL", raising=False)
    rt_p = _make_runtime(fixed_base=True)
    cup = _add_obj(rt_p, "e:cup", "cup", (0.18, 0.0, 0.12), (0.06, 0.06, 0.09))
    bowl_ok = _add_obj(rt_p, "e:bowl_ok", "bowl", (0.20, 0.05, 0.12), (0.12, 0.12, 0.06))
    bowl_far = _add_obj(rt_p, "e:bowl_far", "bowl", (0.85, 0.0, 0.12), (0.12, 0.12, 0.06))

    # Empty gripper -> infeasible with actionable message
    res_empty = rt_p.predict("pour", {"on": bowl_ok.id})
    assert res_empty["feasible"] is False
    assert any("empty" in iss.lower() for iss in res_empty["issues"])

    # Holding cup, pouring onto itself -> infeasible
    rt_p.held_id = cup.id
    rt_p.link.holding = True
    res_self = rt_p.predict("pour", {"on": cup.id})
    assert res_self["feasible"] is False
    assert any("itself" in iss.lower() for iss in res_self["issues"])

    # Holding cup, target out of fixed-base reach envelope -> infeasible
    res_far = rt_p.predict("pour", {"on": bowl_far.id})
    assert res_far["feasible"] is False
    assert res_far["issues"]

    # Holding cup, reachable bowl -> feasible with full geometric plan
    res_ok = rt_p.predict("pour", {"on": bowl_ok.id})
    assert res_ok["feasible"] is True, res_ok
    assert "reach" in res_ok["plan"] and "lift" in res_ok["plan"] and "dock" in res_ok["plan"]


def test_ego_fix4_robot_command_http_timeout(monkeypatch):
    from steward import net as net_mod
    from steward.ego import runtime as legacy_rt_mod
    from steward.ego.universal_runtime import DirectRobotLink

    monkeypatch.delenv("STEWARD_ROBOT_COMMAND_TIMEOUT_S", raising=False)
    assert net_mod.robot_command_timeout_s() == pytest.approx(60.0)

    monkeypatch.setenv("STEWARD_ROBOT_COMMAND_TIMEOUT_S", "95.5")
    assert net_mod.robot_command_timeout_s() == pytest.approx(95.5)

    monkeypatch.setenv("STEWARD_ROBOT_COMMAND_TIMEOUT_S", "1.0")
    assert net_mod.robot_command_timeout_s() == pytest.approx(5.0)

    for bad in ("abc", "-5", "0", "nan", "inf"):
        monkeypatch.setenv("STEWARD_ROBOT_COMMAND_TIMEOUT_S", bad)
        assert net_mod.robot_command_timeout_s() == pytest.approx(60.0)

    monkeypatch.setenv("STEWARD_ROBOT_COMMAND_TIMEOUT_S", "75")
    seen_ur: list[tuple[str, str, float]] = []

    def _fake_ur_call(method, url, body=None, timeout=net_mod.DEFAULT_HTTP_TIMEOUT_S):
        seen_ur.append((method, url, float(timeout)))
        return {"ok": True}

    monkeypatch.setattr(ur_mod, "call", _fake_ur_call)
    dlink = DirectRobotLink("http://127.0.0.1:19999")
    dlink.command({"gripper": "close"})
    dlink.sensors()
    assert seen_ur[0] == ("POST", "http://127.0.0.1:19999/command", 75.0)
    assert seen_ur[1] == ("GET", "http://127.0.0.1:19999/sensors", net_mod.DEFAULT_HTTP_TIMEOUT_S)

    seen_leg: list[tuple[str, str, float]] = []

    def _fake_leg_call(method, url, body=None, timeout=net_mod.DEFAULT_HTTP_TIMEOUT_S):
        seen_leg.append((method, url, float(timeout)))
        return {"ok": True}

    monkeypatch.setattr(legacy_rt_mod, "call", _fake_leg_call)
    rlink = legacy_rt_mod.RobotLink("http://127.0.0.1:19998")
    rlink.command({"gripper": "open"})
    assert seen_leg == [("POST", "http://127.0.0.1:19998/command", 75.0)]


def test_ego_fix5_place_at_3d_z_and_fixed_base_tabletop_z(monkeypatch):
    monkeypatch.delenv("STEWARD_WORLD_ICL", raising=False)
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, lift_min=0.405, lift_max=1.15, reach_min=0.0, reach_max=0.80, grid_arm=None)
    held = _add_obj(rt, "e:held", "block", (0.25, 0.0, 0.85), (0.05, 0.05, 0.06))
    rt.held_id = held.id
    rt.link.holding = True

    # Case A: 3D at:[x, y, z] honors explicit Z and clamps to [lift_min, lift_max]
    r_3d = rt.predict("place", {"at": [0.25, 0.05, 0.82]})
    assert r_3d["feasible"] is True, r_3d
    assert r_3d["plan"]["spot"] == pytest.approx([0.25, 0.05, 0.82])
    r_hi = rt.predict("place", {"at": [0.25, 0.05, 2.00]})
    assert r_hi["feasible"] is True, r_hi
    assert r_hi["plan"]["spot"][2] == pytest.approx(1.15)
    r_lo = rt.predict("place", {"at": [0.25, 0.05, 0.10]})
    assert r_lo["feasible"] is True, r_lo
    assert r_lo["plan"]["spot"][2] == pytest.approx(0.405)

    # Case D (before adding tabletop objects): falls back cleanly to floor Z=0.02 (clamped to lift_min+0.01)
    r_empty = rt.predict("place", {"at": [0.25, 0.05]})
    assert r_empty["feasible"] is True, r_empty
    assert r_empty["plan"]["spot"][2] == pytest.approx(0.415)

    # Case C: Covering tabletop support takes priority over an elevated riser object elsewhere
    _add_obj(rt, "e:floor", "floor", (0.0, 0.0, -0.02), (3.0, 3.0, 0.04), affordances=("support-surface",))
    table = _add_obj(rt, "e:table", "table", (0.35, 0.0, 0.375), (0.90, 0.80, 0.75), affordances=("support-surface",))
    riser_obj = _add_obj(rt, "e:riser_blk", "block", (0.20, -0.25, 0.905), (0.05, 0.05, 0.05))  # bottom_z = 0.88
    r_tbl = rt.predict("place", {"at": [0.25, 0.05]})
    assert r_tbl["feasible"] is True, r_tbl
    assert r_tbl["plan"]["spot"][2] == pytest.approx(0.75 + 0.015 + 0.45 * 0.06, abs=1e-3)

    # Case B: Non-held tabletop objects supply median bottom_z when no table entity is tracked
    del rt.objects[table.id]
    del rt.objects[riser_obj.id]
    _add_obj(rt, "e:b1", "block", (0.20, -0.10, 0.765), (0.05, 0.05, 0.05))  # bottom_z = 0.74
    _add_obj(rt, "e:b2", "bowl", (0.30, 0.12, 0.770), (0.12, 0.12, 0.06))    # bottom_z = 0.74
    r_fg = rt.predict("place", {"at": [0.25, 0.05]})
    assert r_fg["feasible"] is True, r_fg
    assert r_fg["plan"]["spot"][2] == pytest.approx(0.74 + 0.015 + 0.45 * 0.06, abs=1e-3)

    # Case E: Mobile robot (fixed_base=False) keeps floor fallback for 2D at, honors Z for 3D at
    rt_mob = _make_runtime(fixed_base=False)
    rt_mob.spec = dataclasses.replace(rt_mob.spec, lift_min=0.02, lift_max=1.20)
    held_m = _add_obj(rt_mob, "e:held", "block", (0.50, 0.0, 0.85), (0.05, 0.05, 0.06))
    rt_mob.held_id = held_m.id
    rt_mob.link.holding = True
    _add_obj(rt_mob, "e:b1", "block", (0.50, 0.20, 0.765), (0.05, 0.05, 0.05))
    r_mob2 = rt_mob.predict("place", {"at": [0.50, 0.05]})
    assert r_mob2["feasible"] is True, r_mob2
    assert r_mob2["plan"]["spot"][2] == pytest.approx(0.02 + 0.45 * 0.06, abs=1e-3)
    r_mob3 = rt_mob.predict("place", {"at": [0.50, 0.05, 0.78]})
    assert r_mob3["feasible"] is True, r_mob3
    assert r_mob3["plan"]["spot"][2] == pytest.approx(0.78)


def test_ego_fix6_sam3_chunk_concurrency_behind_single_lb_url(monkeypatch):
    from types import SimpleNamespace

    rt = _make_runtime(fixed_base=True)
    monkeypatch.delenv("STEWARD_SAM_CLIENT_CONCURRENCY", raising=False)

    # Unit check _sam_chunk_workers policy & bounds
    rt.segmenter = SimpleNamespace(config=SimpleNamespace(concurrency=4))
    assert rt._sam_chunk_workers(n_healthy=1, n_chunks=6) == 4
    assert rt._sam_chunk_workers(n_healthy=1, n_chunks=1) == 1
    assert rt._sam_chunk_workers(n_healthy=0, n_chunks=6) == 1
    assert rt._sam_chunk_workers(n_healthy=5, n_chunks=6) == 5

    monkeypatch.setenv("STEWARD_SAM_CLIENT_CONCURRENCY", "1")
    assert rt._sam_chunk_workers(n_healthy=1, n_chunks=6) == 1
    monkeypatch.setenv("STEWARD_SAM_CLIENT_CONCURRENCY", "20")
    assert rt._sam_chunk_workers(n_healthy=1, n_chunks=12) == 12
    assert rt._sam_chunk_workers(n_healthy=1, n_chunks=20) == 16
    monkeypatch.setenv("STEWARD_SAM_CLIENT_CONCURRENCY", "invalid")
    assert rt._sam_chunk_workers(n_healthy=1, n_chunks=6) == 4
    monkeypatch.delenv("STEWARD_SAM_CLIENT_CONCURRENCY", raising=False)

    # Live parallel execution test behind a single load-balancer URL
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    barrier = threading.Barrier(4, timeout=3.0)

    class _SingleLbSamClient:
        def __init__(self) -> None:
            self.service = SimpleNamespace(urls=("http://127.0.0.1:18080",), timeout_s=5.0)
            self._base = "http://127.0.0.1:18080"

        def segment(self, png: bytes, chunk: list[str], threshold: float):
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass
            finally:
                with lock:
                    in_flight -= 1
            return []

    rt.segmenter = SimpleNamespace(config=SimpleNamespace(concurrency=4), client=_SingleLbSamClient())
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    prompts = [f"obj_{i}" for i in range(32)]  # 4 chunks of 8 prompts
    rt._run_sam3_chunked(rgb, prompts, 0.25)
    assert max_in_flight == 4

    # Default concurrency=1 remains strictly serial on a single URL
    rt._sam_cache.clear()
    in_flight = 0
    max_in_flight = 0

    class _SerialSamClient:
        def __init__(self) -> None:
            self.service = SimpleNamespace(urls=("http://127.0.0.1:18080",), timeout_s=5.0)
            self._base = "http://127.0.0.1:18080"

        def segment(self, png: bytes, chunk: list[str], threshold: float):
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            time.sleep(0.01)
            with lock:
                in_flight -= 1
            return []

    rt.segmenter = SimpleNamespace(config=SimpleNamespace(concurrency=1), client=_SerialSamClient())
    rt._run_sam3_chunked(rgb, prompts, 0.25)
    assert max_in_flight == 1

    # Pinned local LB URL stays first across all chunk indices (never rotated onto remote fallback URLs)
    pinned_client = SimpleNamespace(
        service=SimpleNamespace(urls=("http://127.0.0.1:18080", "https://remote.invalid/sam3"), timeout_s=5.0),
        _base="http://127.0.0.1:18080",
        pinned="http://127.0.0.1:18080",
    )
    for cidx in range(4):
        urls_ord, nh = rt._ordered_sam_urls(pinned_client, cidx)
        assert nh == 2 and urls_ord[0] == "http://127.0.0.1:18080"


def test_ego_fix_mw1_grid_arm_lift_min_relaxation_and_low_tabletop_pick_descent(monkeypatch):
    rt = _make_runtime(fixed_base=True)
    # metaworld-sawyer grid_arm has lift axis starting at 0.0 with dlift=0.02m; quantized lift_min=0.02 relaxes to 0.005m.
    assert rt.spec.grid_arm is not None
    assert rt.spec.lift_min == pytest.approx(0.005, abs=1e-4)

    puck = _add_obj(rt, "e:puck", "cylinder", (0.20, 0.0, 0.015), (0.04, 0.04, 0.016))
    puck.bottom_z = 0.007
    puck.top_z = 0.023
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: None)
    monkeypatch.setattr(rt, "_refresh_perception", lambda **kw: {"t": 0.0, "visible": [], "objects": []})
    monkeypatch.setattr(rt, "_set_gripper", lambda state, **kw: {"state": state, "holding": False})
    descend_zs: list[float] = []

    def _fake_move(tx, ty, tz, **kw):
        if kw.get("contact_stop_z") is not None:
            descend_zs.append(float(tz))
        return True, False

    monkeypatch.setattr(rt, "_move_world_xyz", _fake_move)
    plan = rt.predict("pick", {"target": puck.id})["plan"]
    job = _SkillJob(id="j_low", skill="pick", receipt="r_low")
    rt._execute_pick(job, plan)
    assert descend_zs and min(descend_zs) < 0.016, f"expected low-tabletop descent <0.016m, got {descend_zs}"


def test_ego_fix_mw2_sparse_vlm_rule4_mechanical_fallback_and_fixed_base_depth_clusters(monkeypatch):
    from steward.ego import segmenter as seg_mod

    # Part A: VlmGrounder Rule 4 expands for sparse scenes (<=4 boxes) and stays concise for dense scenes (>4 boxes)
    prompts_seen: list[str] = []

    def _fake_transport(url, headers, body, timeout_s):
        payload = json.loads(body.decode("utf-8"))
        prompts_seen.append(payload["messages"][1]["content"][0]["text"])
        return json.dumps({"choices": [{"message": {"content": '{"boxes":{},"_missing_prompts":[]}'}}]}).encode("utf-8")

    cfg = VlmConfig(base_url="http://127.0.0.1:9999/v1")
    grounder = VlmGrounder(transport=_fake_transport)
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    sparse_boxes = [SomBox(1, "e:1", (10, 10, 30, 30), "counter", "gray", (0.6, 0.6, 0.7))]
    dense_boxes = [SomBox(i + 1, f"e:{i+1}", (2 + 10 * i, 10, 10 + 10 * i, 30), "block", "red", (0.04, 0.04, 0.04)) for i in range(5)]
    grounder.ground(rgb, sparse_boxes, [], cfg=cfg)
    grounder.ground(rgb, dense_boxes, [], cfg=cfg)
    assert "visible unboxed manipulable object/actuator" in prompts_seen[0]
    assert "visible unboxed manipulable object/actuator" not in prompts_seen[1]

    # Part B: Segmenter.clusters forwards fixed_base=True into masks_from_depth
    called_fb: list[bool] = []
    monkeypatch.setattr(seg_mod, "masks_from_depth", lambda *a, **kw: (called_fb.append(bool(kw.get("fixed_base"))) or np.zeros((16, 16), np.uint8)))
    seg = seg_mod.Segmenter(seg_mod.SegmenterConfig(service="sam3", geometric_fill=True, crop_prompts=()), client=None)
    seg.clusters(np.full((16, 16), 1.0, np.float32), 60.0, np.array([0.0, 0.0, 1.0]), fixed_base=True)
    assert called_fb == [True]

    # Part C: Unprompted fixed-base tabletop scan with <=1 fg object triggers mechanical shape fallback + depth fill
    rt = _make_runtime(fixed_base=True)
    h, w = 64, 64
    depth = np.full((h, w), 0.80, dtype=np.float32)
    depth[16:28, 40:52] = 0.75  # 5cm raised bump
    m_one = np.zeros((h, w), dtype=bool)
    m_one[16:28, 12:24] = True
    m_geo = np.zeros((h, w), dtype=bool)
    m_geo[16:28, 40:52] = True
    cam_pose = {"p": [0.30, 0.0, 0.85], "q": [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]}
    monkeypatch.setattr(rt, "_camera_pose", lambda cid, **kw: cam_pose)
    monkeypatch.setattr(rt, "_body_boxes", lambda **kw: [])
    monkeypatch.setattr(rt, "_sam_client", lambda: object())
    monkeypatch.setattr(rt, "_apply_vlm_grounding", lambda *a, **kw: [])
    monkeypatch.setattr(rt.link, "sensors", lambda **kw: {
        "stamp": 1.0, "imaging": "rgbd", "cameras": ["head"], "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
    }, raising=False)
    monkeypatch.setattr(rt.link, "rgbd", lambda cid, **kw: b"stub", raising=False)
    monkeypatch.setattr(ur_mod, "decode_rgbd", lambda raw: {
        "rgb": rgb, "depth": depth, "fovy": 60.0,
        "header": {"stamp": 1.0, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "joints": {}},
    })
    sam_calls: list[list[str]] = []

    def _sam_sparse(img, prompts_in, th, **kw):
        sam_calls.append(list(prompts_in))
        return [("ring", 0.80, m_one)] if len(sam_calls) == 1 else []

    geo_calls: list[bool] = []
    monkeypatch.setattr(rt, "_run_sam3_chunked", _sam_sparse)
    monkeypatch.setattr(
        ur_mod,
        "masks_from_depth",
        lambda *a, **kw: (geo_calls.append(bool(kw.get("fixed_base"))) or m_geo.astype(np.uint8)),
    )
    rt.observe()
    assert len(sam_calls) >= 2
    assert any(p in sam_calls[1] for p in ("peg", "lever", "knob", "handle"))
    assert geo_calls == [True]
    assert len(rt.objects) >= 2


def test_ego_fix_mw3_articulated_horizon_guard_and_wp_step_cap(monkeypatch):
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_heading=False, wrist_pitch_max=0.0)
    rt._episode_horizon_steps = 500
    rt._episode_step_count = 300  # 40% remaining (< 0.45)
    assert rt._horizon_remaining_ratio() == pytest.approx(0.40)
    assert rt._fixed_articulated_wp_cap(24) == 18

    drawer = _add_obj(rt, "e:drw", "drawer", (0.35, 0.0, 0.15), (0.20, 0.20, 0.12), affordances=("openable",))
    monkeypatch.setattr(rt, "_resolve_open_handle", lambda *a, **kw: (0.28, 0.0, 0.12, -1.0, 0.0))
    monkeypatch.setattr(rt, "_classify_open_posture", lambda *a: (True, 0.0, 0.0, 0.0))
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: None)
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, **kw: (x, y))
    monkeypatch.setattr(rt, "_measure_articulation_disp", lambda *a, **kw: 0.0)

    wp_caps_seen: list[int] = []
    grip_closes = 0

    def _move(x, y, z, **kw):
        if "max_steps_per_wp" in kw:
            wp_caps_seen.append(int(kw["max_steps_per_wp"]))
        return True, False

    def _grip(state, **kw):
        nonlocal grip_closes
        if state == "close":
            grip_closes += 1
        return {"state": state, "holding": False}

    monkeypatch.setattr(rt, "_move_world_xyz", _move)
    monkeypatch.setattr(rt, "_set_gripper", _grip)
    job = _SkillJob(id="j_open", skill="open", receipt="r_open")
    rt._execute_open_close(job, "open", {"target": drawer.id})
    assert job.state == "failed"
    assert grip_closes == 1, "expected only pass 1 when remaining horizon ratio < 0.45"
    assert wp_caps_seen and max(wp_caps_seen) <= 18

    # Close fallback is also skipped when remaining ratio < 0.45
    close_calls = 0
    monkeypatch.setattr(rt, "_fixed_base_top_clear_approach", lambda *a, **kw: 0.25)
    monkeypatch.setattr(rt, "_fixed_base_top_clear_retract", lambda *a, **kw: None)

    def _grip_close_track(state, **kw):
        nonlocal close_calls
        if state == "close":
            close_calls += 1
        return {"state": state, "holding": False}

    monkeypatch.setattr(rt, "_set_gripper", _grip_close_track)
    job_c = _SkillJob(id="j_close", skill="close", receipt="r_close")
    rt._execute_open_close(job_c, "close", {"target": drawer.id})
    assert close_calls == 1  # initial closed-fist poke only; no grasp-handle fallback

    # Lever actuation skips opposite-tangent & vertical-tilt fallbacks when remaining ratio < 0.25 (ego-fix-mw-16)
    rt._episode_step_count = 400  # 20% remaining (< 0.25)
    lever = _add_obj(rt, "e:lev", "lever", (0.28, 0.0, 0.12), (0.06, 0.06, 0.08), affordances=("pressable",))
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: None)
    tcp_pos = [0.28, 0.0, 0.12]

    def _move_lev(x, y, z, **kw):
        tcp_pos[0], tcp_pos[1], tcp_pos[2] = float(x), float(y), float(z)
        return True, False

    monkeypatch.setattr(rt, "_move_world_xyz", _move_lev)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp_pos, float))
    job_l = _SkillJob(id="j_lev", skill="open", receipt="r_lev")
    rt._execute_lever_actuation(job_l, "open", {"targetP": [0.28, 0.0, 0.12], "normal": [-1.0, 0.0]}, lever.id, lever)
    assert not any("opposite-tangent fallback" in line for line in job_l.log)
    assert not any("vertical-tilt fallback" in line for line in job_l.log)


def test_ego_fix_mw4_scoped_pick_retry_refresh_and_no_rim_on_flat_solid(monkeypatch):
    rt = _make_runtime(fixed_base=True)
    # Flat solid puck mislabeled as plate (interior_z=None, size[2]=0.020 <= 0.035) must NOT use rim grasp
    puck = _add_obj(rt, "e:flat_plate", "plate", (0.20, 0.0, 0.015), (0.11, 0.11, 0.020))
    puck.interior_z = None
    _, _, _, _, is_rim = rt._select_grasp_pose(puck)
    assert is_rim is False

    # Mid-pick retry scopes _refresh_perception to target's prompts on primary camera
    puck.prompts = ["green puck"]
    puck.camera = "corner"
    rt._cameras = {"corner": {}, "gripperPOV": {}}
    rt._primary_camera = "corner"
    refresh_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(rt.link, "sensors", lambda **kw: {"stamp": 1.0}, raising=False)
    monkeypatch.setattr(rt, "_refresh_perception", lambda **kw: (refresh_calls.append(dict(kw)) or {"t": 1.0, "visible": [], "objects": []}))
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: None)
    monkeypatch.setattr(rt, "_move_world_xyz", lambda *a, **kw: (True, False))
    monkeypatch.setattr(rt, "_set_gripper", lambda state, **kw: {"state": state, "holding": False})
    plan = rt.predict("pick", {"target": puck.id})["plan"]
    job = _SkillJob(id="j_retry_scope", skill="pick", receipt="r_retry_scope")
    rt._execute_pick(job, plan)
    assert len(refresh_calls) == 2
    for call_kw in refresh_calls:
        assert call_kw["prompts_override"] == ["green puck", "plate"]
        assert call_kw["cameras_override"] == ["corner"]


def test_ego_fix_mw5_drop_vlm_robot_self_geometry_anywhere_in_workspace(monkeypatch):
    rt = _make_runtime(fixed_base=True)
    grip_obj = _add_obj(rt, "e:grip", "block", (0.45, 0.15, 0.22), (0.06, 0.06, 0.06), color="red")
    grip_obj.cam_bboxes["head"] = (10, 10, 30, 30)
    real_obj = _add_obj(rt, "e:real", "lever", (0.25, -0.10, 0.08), (0.06, 0.06, 0.08), color="gray")
    real_obj.cam_bboxes["head"] = (35, 20, 55, 45)
    assert rt._is_near_robot_body(grip_obj.center) is False

    monkeypatch.setenv("STEWARD_VLM_BASE_URL", "http://vlm.invalid")
    monkeypatch.setattr(
        rt._vlm_grounder,
        "ground",
        lambda *a, **kw: VlmGroundResult(annotations={
            grip_obj.id: VlmBoxAnnotation(label="robot gripper", color="red", note="red gripper fingers"),
            real_obj.id: VlmBoxAnnotation(label="lever", color="gray", note="gray lever handle"),
        }),
    )
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    cam_pose = {"p": [0.0, 0.0, 0.8], "q": [1.0, 0.0, 0.0, 0.0]}
    rt._apply_vlm_grounding({"head": (rgb, cam_pose, 60.0)}, [grip_obj, real_obj], [], {}, threshold=0.2)
    assert grip_obj.id not in rt.objects
    assert real_obj.id in rt.objects
    assert any(d["id"] == grip_obj.id and "vlm_robot_part" in d["reason"] for d in rt.dropped_records)


def test_robocasa_rc1_perception_scoping_wrist_skip_pipelining_lru_and_startup_deadline(monkeypatch):
    import io
    import json
    import threading
    import time
    from types import SimpleNamespace
    from steward.ego.universal_runtime import _LiveObservationExpired

    rt = _make_runtime(fixed_base=False)
    rt._cameras = {
        "robot0_agentview_left": ("base", {"mount": {"p": [0.0, 0.2, 1.2], "q": [1.0, 0.0, 0.0, 0.0]}}),
        "robot0_agentview_right": ("base", {"mount": {"p": [0.0, -0.2, 1.2], "q": [1.0, 0.0, 0.0, 0.0]}}),
        "robot0_eye_in_hand": ("base", {"mount": {"p": [0.4, 0.0, 1.0], "q": [1.0, 0.0, 0.0, 0.0]}}),
    }
    rt._primary_camera = "robot0_agentview_left"

    def _pack_rgbd(cam_id: str, val: int) -> bytes:
        buf = io.BytesIO()
        rgb = np.full((32, 32, 3), val, dtype=np.uint8)
        depth = np.full((32, 32), 1000, dtype=np.uint16)
        hdr = {"stamp": 1.0, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "joints": {}, "gripper": {"state": "open"}}
        np.savez_compressed(buf, camera=np.array(cam_id), rgb=rgb, depth=depth, fovy=np.float32(60.0), header=np.array(json.dumps(hdr)))
        return buf.getvalue()

    rgbd_called: list[str] = []
    monkeypatch.setattr(
        rt.link, "sensors",
        lambda **kw: {
            "stamp": 1.0, "imaging": "rgbd",
            "cameras": [{"id": c} for c in rt._cameras],
            "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "joints": {}, "gripper": {"state": "open"},
        },
        raising=False,
    )
    monkeypatch.setattr(rt.link, "rgbd", lambda cam_id, **kw: (rgbd_called.append(cam_id) or _pack_rgbd(cam_id, 100 + len(rgbd_called))), raising=False)
    rt.segmenter = SimpleNamespace(config=SimpleNamespace(concurrency=4, threshold=0.25, vocabulary={"mug": "mug", "bowl": "bowl"}))
    dummy_client = SimpleNamespace(service=SimpleNamespace(urls=("http://127.0.0.1:18080",), timeout_s=5.0), pinned=None)
    monkeypatch.setattr(rt, "_sam_client", lambda: dummy_client)

    active = 0
    max_active = 0
    act_lock = threading.Lock()

    def _fake_sam_chunked(rgb_in, prompts, threshold, **kw):
        nonlocal active, max_active
        with act_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with act_lock:
            active -= 1
        return []

    monkeypatch.setattr(rt, "_run_sam3_chunked", _fake_sam_chunked)
    rt._refresh_perception(run_crops=False, run_vlm=False)
    # Eye-in-hand is skipped when >=2 external cameras exist, and both external cameras run pipelined concurrently
    assert rgbd_called == ["robot0_agentview_left", "robot0_agentview_right"]
    assert max_active >= 2

    # Bounded LRU _sam_cache evicts oldest while retaining recently-hit key
    rt._sam_cache.clear()
    rt._sam_cache_max = 3
    for i in range(3):
        rt._sam_cache[("h", 32, 32, f"p{i}", 0.25)] = []
    rt._sam_cache.move_to_end(("h", 32, 32, "p0", 0.25))
    rt._sam_cache[("h", 32, 32, "p3", 0.25)] = []
    while len(rt._sam_cache) > rt._sam_cache_max:
        rt._sam_cache.popitem(last=False)
    assert ("h", 32, 32, "p0", 0.25) in rt._sam_cache
    assert ("h", 32, 32, "p1", 0.25) not in rt._sam_cache

    # _safe_post_motion_reobserve scopes prompts & camera and enforces abort_on_stop + finite deadline
    mug = _add_obj(rt, "e:mug", "mug", (0.8, 0.0, 0.9), (0.08, 0.08, 0.10))
    mug.prompts = ["blue mug"]
    mug.camera = "robot0_agentview_left"
    captured_kw: dict[str, Any] = {}
    monkeypatch.setattr(rt, "_refresh_perception", lambda **kw: (captured_kw.update(kw) or {"t": 2.0, "visible": [], "objects": []}))
    visible = rt._safe_post_motion_reobserve(run_vlm=False, target_ids=[mug.id], budget_s=22.0)
    assert visible == frozenset()
    assert rt._last_reobserve_ok is True
    assert captured_kw["abort_on_stop"] is True
    assert captured_kw["live_deadline"] is not None
    assert captured_kw["prompts_override"] == ["blue mug", "mug"]
    assert captured_kw["cameras_override"] == ["robot0_agentview_left"]

    # Redundant post-dock reobserve is skipped when freshly seen within <=2.0s from <1.3m with minimal base shift
    rt._last_rgbd["robot0_agentview_left"] = {"rgb": np.zeros((8, 8, 3), dtype=np.uint8)}
    rt._last_perception_wall_t = time.monotonic()
    assert rt._should_skip_post_dock_reobserve(mug, base_moved_m=0.05) is True
    assert rt._should_skip_post_dock_reobserve(mug, base_moved_m=0.60) is False

    # start() honors STEWARD_STARTUP_OBSERVE_BUDGET_S and passes allow_partial_deadline=True
    start_kw: dict[str, Any] = {}
    monkeypatch.setenv("STEWARD_STARTUP_OBSERVE_BUDGET_S", "18.0")
    monkeypatch.setattr(rt, "_refresh_perception", lambda **kw: (start_kw.update(kw) or {"t": 0.0, "visible": [], "objects": []}))
    rt.start()
    assert start_kw["allow_partial_deadline"] is True
    assert start_kw["abort_on_stop"] is True
    assert start_kw["live_deadline"] is not None
    assert 10.0 <= (start_kw["live_deadline"] - start_kw["deadline_t0"]) <= 19.0

    # Timeout during _safe_post_motion_reobserve sets _last_reobserve_ok=False and returns None cleanly
    def _raise_exp(**kw):
        raise _LiveObservationExpired("expired")

    monkeypatch.setattr(rt, "_refresh_perception", _raise_exp)
    assert rt._safe_post_motion_reobserve(run_vlm=False, target_ids=[mug.id], budget_s=5.0) is None
    assert rt._last_reobserve_ok is False


def test_robocasa_rc2_panel_skill_button_rotary_knob_toaster_slide_and_short_press_dwell(monkeypatch):
    from steward.ego.universal_runtime import _OPENABLE_CATS, _PANEL_APPLIANCE_CATS, _PURE_PRESSABLE_CATS

    # Generalized panel detection (explicit panel/pressable/child controls only, no appliance-name shortcut)
    assert _PANEL_APPLIANCE_CATS == frozenset({"control_panel"})
    assert "slider" in _PURE_PRESSABLE_CATS and "slider" not in _OPENABLE_CATS

    rt = _make_runtime(fixed_base=False)
    dev_panel = _add_obj(rt, "e:dev", "beverage_brewer", (1.00, 0.0, 1.15), (0.28, 0.24, 0.34), affordances=("pressable",))
    assert rt._has_control_panel(dev_panel) is True
    prompts_exp, _ = rt._collect_prompts(["turn on the machine and heat the burner"])
    p_low = {p.lower() for p in prompts_exp}
    assert {"handle", "button", "knob", "lever", "switch", "control panel"} <= p_low

    # Skill-aware start vs stop button preference in _resolve_press_target (and rejection of opposite-action buttons)
    mw = _add_obj(rt, "e:mw", "microwave", (1.20, 0.0, 1.25), (0.42, 0.50, 0.34), affordances=("openable", "pressable"))
    _add_obj(rt, "e:btn_start", "start_button", (1.02, -0.15, 1.18), (0.04, 0.04, 0.03), affordances=("pressable",))
    _add_obj(rt, "e:btn_stop", "stop_button", (1.02, -0.08, 1.18), (0.04, 0.04, 0.03), affordances=("pressable",))
    sx_on, sy_on, _, _, _ = rt._resolve_press_target(mw, skill="open")
    sx_off, sy_off, _, _, _ = rt._resolve_press_target(mw, skill="close")
    assert abs(sy_on - (-0.15)) < 0.03
    assert abs(sy_off - (-0.08)) < 0.03
    # When only start_button exists, turn_off must NOT silently press start_button
    rt.objects.pop("e:btn_stop")
    _, sy_off_only_start, _, _, _ = rt._resolve_press_target(mw, skill="close")
    assert abs(sy_off_only_start - (-0.15)) > 0.05

    # Rotary knob executes wrist_roll twist +-1.2 rad and reports controlKind='knob'
    knob = _add_obj(rt, "e:knob", "stove_knob", (0.78, 0.0, 0.90), (0.05, 0.05, 0.04), affordances=("pressable",))
    rolls_seen: list[float] = []
    tcp_pos = [0.78, 0.0, 0.90]
    cur_wr = {"v": 0.0}

    def _rec_move(x, y, z, **kw):
        tcp_pos[0], tcp_pos[1], tcp_pos[2] = float(x), float(y), float(z)
        wr_v = float(kw.get("wrist_roll", 0.0))
        rolls_seen.append(wr_v)
        cur_wr["v"] = wr_v
        return True, False

    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_move_world_xyz", _rec_move)
    monkeypatch.setattr(rt, "_read_proprio", lambda: {"stamp": 0.5, "odometry": dict(rt.odometry), "joints": {"wrist_roll": cur_wr["v"]}, "gripper": {"state": "closed", "holding": True}})
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp_pos, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": st == "close"})
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.1)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda run_vlm=False: 1.0)
    job_k = _SkillJob(id="j_knob", skill="turn_on", receipt="r_knob")
    rt._execute_lever_actuation(job_k, "turn_on", {"targetP": [0.78, 0.0, 0.90], "normal": [-1.0, 0.0]}, knob.id, knob)
    assert job_k.state == "succeeded"
    assert job_k.postcondition["controlKind"] == "knob"
    assert abs(float(job_k.postcondition["twist_rad"])) >= 0.6
    assert max(abs(r) for r in rolls_seen) >= 0.6

    # Vertical-slide actuator press moves downward along -Z by >=0.08m
    slider = _add_obj(rt, "e:slider", "slider", (0.82, 0.0, 0.98), (0.20, 0.26, 0.20), affordances=("pressable", "vertical_slide"))
    z_moves: list[float] = []

    def _rec_toast(x, y, z, **kw):
        tcp_pos[0], tcp_pos[1], tcp_pos[2] = float(x), float(y), float(z)
        z_moves.append(float(z))
        return True, False

    monkeypatch.setattr(rt, "_move_world_xyz", _rec_toast)
    job_t = _SkillJob(id="j_toast", skill="press", receipt="r_toast")
    rt._execute_press(job_t, "press", {"target": slider.id, "targetP": [0.72, 0.0, 1.04], "normal": [-1.0, 0.0]})
    assert job_t.state == "succeeded"
    assert max(z_moves) - min(z_moves) >= 0.08
    assert job_t.postcondition["observation_fresh"] is True
    assert job_t.postcondition["outcome"] in ("confirmed", "contact_only")

    # Feedback-driven _hold_steps exits early once done_fn returns True past min_duration_s
    rt_h = _make_runtime(fixed_base=False)
    step_cnt = {"n": 0}
    monkeypatch.setattr(rt_h, "_step_clock", lambda dt: step_cnt.__setitem__("n", step_cnt["n"] + 1))
    elapsed = rt_h._hold_steps(2.0, step_s=0.05, min_duration_s=0.20, done_fn=lambda: step_cnt["n"] >= 4)
    assert step_cnt["n"] == 4 and abs(elapsed - 0.20) < 1e-6


def test_robocasa_rc3_rc4_bottom_hinged_arc_close_normal_base_escape_and_fresh_evidence_gate(monkeypatch):
    import math
    from dataclasses import replace

    # 1) Geometry-inferred bottom-hinged door (tall hinged door with upper horizontal bar handle)
    #    uses horizontal-bar pinch and 10-step vertical downward+outward pull arc
    from types import SimpleNamespace
    rt = _make_runtime(fixed_base=False)
    rt.spec = replace(
        rt.spec,
        grid_arm=SimpleNamespace(axes={"reach": [0.25, 0.45, 0.65]}, reachable=lambda *a, **kw: True),
        lift_min=0.10, lift_max=1.50, reach_min=0.05, reach_max=0.75,
    )
    dw = _add_obj(rt, "e:dw", "door", (1.20, 0.0, 0.50), (0.55, 0.60, 0.72), affordances=("openable",))
    _add_obj(rt, "e:dw_bar", "handle", (0.92, 0.0, 0.78), (0.04, 0.42, 0.04), affordances=("pullable",))
    _, _, hz_dw, _, _ = rt._resolve_open_handle(dw, prefer_protrusion=True, allow_sam=False)
    assert rt._is_bottom_hinged_door(dw, hz_dw) is True
    is_lin, wy_dw, wp_dw, wr_dw = rt._classify_open_posture(dw, 0.92, 0.0, 0.78, -1.0, 0.0)
    assert is_lin is False and abs(wy_dw - math.pi / 2.0) < 1e-3 and abs(wr_dw + math.pi / 2.0) < 1e-3

    synced_wps_seen: list[list[dict[str, Any]]] = []
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_move_planar_pose", lambda *a, **kw: (True, False))
    monkeypatch.setattr(rt, "_move_world_xyz", lambda *a, **kw: (True, False))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": st == "close"})
    monkeypatch.setattr(rt, "_execute_synced_steps", lambda wps, **kw: (synced_wps_seen.append(list(wps)) or False))
    monkeypatch.setattr(rt, "_is_holding_now", lambda: True)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda run_vlm=False: 1.0)
    job_dw = _SkillJob(id="j_dw", skill="open", receipt="r_dw")
    rt._execute_open_close(job_dw, "open", {"target": dw.id, "handle": [0.92, 0.0, 0.78], "normal": [-1.0, 0.0]})
    assert synced_wps_seen and len(synced_wps_seen[0]) == 10
    lifts = [w["lift"] for w in synced_wps_seen[0]]
    assert lifts[0] > lifts[-1] + 0.10  # pulls downward along vertical arc
    assert synced_wps_seen[0][-1]["base"][0] < synced_wps_seen[0][0]["base"][0] - 0.10  # base steps back along -x normal

    # 2) _drive_base 1-shot orthogonal stall escape clears a front corner snag
    rt_esc = _make_runtime(fixed_base=False)
    rt_esc.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    esc_odom = {"x": 0.0, "y": 0.0, "yaw": 0.0}

    def _snag_cmd(cmd):
        if "base" in cmd:
            tx, ty, tyaw = float(cmd["base"][0]), float(cmd["base"][1]), float(cmd["base"][2])
            # Corner obstacle at x in [0.02, 0.25], |y| < 0.06 blocks forward entry while aligned at |y| < 0.06
            if esc_odom["x"] <= 0.03 and tx > 0.02 and abs(esc_odom["y"]) < 0.06 and abs(ty) < 0.06:
                esc_odom["x"] = 0.02
            else:
                esc_odom["x"] = tx
            esc_odom["y"] = ty
            esc_odom["yaw"] = tyaw
        return {"ok": True, "t": 0.0}

    monkeypatch.setattr(rt_esc, "_send_cmd", _snag_cmd)
    monkeypatch.setattr(rt_esc, "_step_clock", lambda dt: None)
    monkeypatch.setattr(rt_esc, "_read_proprio", lambda: {"stamp": 0.0, "odometry": dict(esc_odom), "joints": {}, "gripper": {"state": "open"}})
    assert rt_esc._drive_base(0.50, 0.0, 0.0, max_steps=40, avoid_obstacles=True) is True
    assert abs(esc_odom["x"] - 0.50) <= 0.03

    # 3) Pick routed on non-graspable control emits dsh-matching recommended_skill hint
    rt_pk = _make_runtime(fixed_base=False)
    btn = _add_obj(rt_pk, "e:b1", "button", (0.80, 0.0, 0.90), (0.04, 0.04, 0.04), affordances=("pressable",))
    monkeypatch.setattr(rt_pk, "_execute_press", lambda job, sk, pl: setattr(job, "postcondition", {"target": btn.id}))
    job_pk = _SkillJob(id="j_pk", skill="pick", receipt="r_pk")
    rt_pk._execute_pick(job_pk, {"target": btn.id})
    assert job_pk.postcondition["recommended_skill"] == "open (turn_on/start) or close (turn_off/stop/press)"

    # 4) Fresh postcondition evidence gate: failed live reobserve blocks blind opposite-tangent / vertical-tilt repeats
    rt_fe = _make_runtime(fixed_base=False)
    lev = _add_obj(rt_fe, "e:lev_fe", "faucet_handle", (0.80, 0.0, 1.02), (0.08, 0.03, 0.08), affordances=("pressable",))
    tcp_fe = [0.80, 0.0, 1.02]
    monkeypatch.setattr(rt_fe, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt_fe, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt_fe, "_move_world_xyz", lambda x, y, z, **kw: (tcp_fe.__setitem__(slice(None), [float(x), float(y), float(z)]) or (True, False)))
    monkeypatch.setattr(rt_fe, "_tcp_map_pos", lambda *a, **kw: np.array(tcp_fe, float))
    monkeypatch.setattr(rt_fe, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt_fe, "_hold_steps", lambda *a, **kw: 0.1)
    monkeypatch.setattr(rt_fe.link, "sensors", lambda **kw: (_ for _ in ()).throw(RuntimeError("cam timeout")), raising=False)
    job_fe = _SkillJob(id="j_fe", skill="open", receipt="r_fe")
    rt_fe._execute_lever_actuation(job_fe, "open", {"targetP": [0.80, 0.0, 1.02], "normal": [-1.0, 0.0]}, lev.id, lev)
    assert job_fe.postcondition["observation_fresh"] is False
    assert not any("opposite-tangent fallback" in line for line in job_fe.log)
    assert not any("vertical-tilt fallback" in line for line in job_fe.log)


def test_ego_fix_mw6_fixed_base_press_cap_and_topdown_fallback(monkeypatch):
    # Fixed-base press caps max_steps_per_wp<=20 & hold<=0.40s, and runs top-down -Z fallback when horizontal press is unverified
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, fixed_heading=False, lift_min=0.005, lift_max=0.45, reach_max=0.95)
    rt._episode_horizon_steps = 500
    rt._episode_step_count = 100
    btn = _add_obj(rt, "e:td_btn", "button", (0.05, 0.35, 0.11), (0.06, 0.06, 0.04), affordances=("pressable",))
    wall = _add_obj(rt, "e:wall_obs", "wall_divider", (0.05, 0.22, 0.10), (0.20, 0.03, 0.20), affordances=())
    assert wall.top_z == pytest.approx(0.20, abs=1e-3)

    moves: list[tuple[float, float, float, int]] = []
    holds: list[float] = []
    tcp = [0.05, 0.10, 0.12]
    reobs_n = {"n": 0}

    def _rec_move(x, y, z, **kw):
        moves.append((float(x), float(y), float(z), int(kw.get("max_steps_per_wp", 35))))
        tcp[0], tcp[1], tcp[2] = float(x), float(y), float(z)
        return True, False

    def _reobs(run_vlm=False):
        reobs_n["n"] += 1
        # Horizontal press (1st reobs) produces 0 motion; top-down -Z fallback (2nd reobs) depresses button by 3cm
        if reobs_n["n"] >= 2:
            btn.center = np.array([0.05, 0.35, 0.08], float)
        return float(reobs_n["n"])

    monkeypatch.setattr(rt, "_move_world_xyz", _rec_move)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_hold_steps", lambda dur, **kw: (holds.append(float(dur)) or float(dur)))
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", _reobs)

    job = _SkillJob(id="j_td", skill="press", receipt="r_td")
    rt._execute_press(job, "press", {"target": btn.id, "targetP": [0.05, 0.32, 0.11], "normal": [0.0, -1.0]})
    assert job.state == "succeeded"
    assert job.postcondition["topdown_fallback"] is True
    assert job.postcondition["verified"] is True
    assert all(cap <= 20 for _, _, _, cap in moves)
    assert all(h <= 0.40 + 1e-6 for h in holds)
    # Must clear intervening front obstacle (wall top_z=0.20 -> clear >= 0.25) and descend to bottom_z - 0.01 (0.08)
    assert max(z for _, _, z, _ in moves) >= 0.249
    assert min(z for _, _, z, _ in moves) <= 0.081

    # When remaining horizon ratio < 0.25, top-down fallback is skipped to preserve budget
    rt._episode_step_count = 420
    btn.center = np.array([0.05, 0.35, 0.11], float)
    reobs_n["n"] = 0
    job2 = _SkillJob(id="j_td_low", skill="press", receipt="r_td_low")
    rt._execute_press(job2, "press", {"target": btn.id, "targetP": [0.05, 0.32, 0.11], "normal": [0.0, -1.0]})
    assert "topdown_fallback" not in job2.postcondition


def test_ego_fix_mw7_effective_tabletop_z_filters_vertical_backdrop_bleed(monkeypatch):
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, lift_min=0.005, lift_max=0.45, reach_max=0.95)
    # Table mask with 20 flat tabletop points at z=0.00 and 4 vertical backdrop bleed points at z=0.12
    flat_pts = np.array([[0.05 * (i % 5) - 0.10, 0.20 + 0.05 * (i // 5), 0.002] for i in range(20)], dtype=float)
    bleed_pts = np.array([[0.20, 0.45, 0.12], [0.22, 0.45, 0.116], [0.24, 0.45, 0.118], [0.26, 0.45, 0.115]], dtype=float)
    tbl = _add_obj(rt, "e:tbl", "counter", (0.05, 0.30, 0.045), (0.80, 0.60, 0.15), affordances=("support-surface",))
    tbl.top_z = 0.120
    tbl.bottom_z = -0.030
    tbl.points = np.vstack([flat_pts, bleed_pts])

    assert rt._effective_tabletop_z(tbl, (0.0, 0.25)) == pytest.approx(0.002, abs=0.005)
    assert rt._estimate_tabletop_surface_z((0.0, 0.25)) == pytest.approx(0.002, abs=0.005)

    # Clean flat table (top_z - median < 0.04m) preserves raw top_z
    clean_tbl = _add_obj(rt, "e:clean", "table", (0.0, 0.30, 0.72), (0.80, 0.60, 0.04), affordances=("support-surface",))
    clean_tbl.top_z = 0.74
    clean_tbl.points = np.array([[0.0, 0.30, 0.73]] * 16, dtype=float)
    assert rt._effective_tabletop_z(clean_tbl, (0.0, 0.30)) == pytest.approx(0.74, abs=1e-6)

    # predict(place) and _execute_wipe use effective tabletop Z (~0.002m), not 0.120m mid-air bleed
    rt.objects.pop("e:clean")
    cube = _add_obj(rt, "e:cube", "cube", (0.0, 0.20, 0.02), (0.04, 0.04, 0.04))
    rt.held_id = cube.id
    rt.link.holding = True
    rcpt = rt.predict("place", {"on": tbl.id, "offset": [0.0, 0.0]})
    assert rcpt["feasible"] is True
    assert rcpt["plan"]["spot"][2] <= 0.055

    wipe_zs: list[float] = []
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (wipe_zs.append(float(z)) or (True, False)))
    job_w = _SkillJob(id="j_w", skill="wipe", receipt="r_w")
    rt._execute_wipe(job_w, {"on": tbl.id, "offset": [0.0, 0.0], "endOffset": [0.10, 0.0]})
    assert min(wipe_zs) <= 0.030


def test_ego_fix_mw8_corridor_filtered_transit_z_and_fixed_place_wp_cap(monkeypatch):
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, fixed_heading=False, lift_min=0.005, lift_max=0.42, reach_max=0.95)
    rt._episode_horizon_steps = 500
    cube = _add_obj(rt, "e:c", "cube", (-0.15, 0.20, 0.02), (0.04, 0.04, 0.04))
    tbl = _add_obj(rt, "e:t", "counter", (0.0, 0.25, 0.0), (0.80, 0.60, 0.02), affordances=("support-surface",))
    # Tall background appliance far off the transit segment (-0.15,0.20)->(0.15,0.20)
    bg_app = _add_obj(rt, "e:bg", "coffee_machine", (0.0, 0.55, 0.185), (0.20, 0.18, 0.37), affordances=())
    assert bg_app.top_z == pytest.approx(0.37, abs=1e-3)
    rt.held_id = cube.id

    moves: list[tuple[float, float, float, int]] = []
    tcp = [-0.15, 0.20, 0.10]
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (moves.append((float(x), float(y), float(z), int(kw.get("max_steps_per_wp", 35)))) or tcp.__setitem__(slice(None), [float(x), float(y), float(z)]) or (True, False)))
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda run_vlm=False: frozenset())
    plan = {
        "on": tbl.id, "spot": [0.15, 0.20, 0.04], "gripSpot": [0.15, 0.20, 0.04],
        "approachZ": 0.12, "wristYaw": 0.0, "wristRoll": 0.0,
    }
    job = _SkillJob(id="j_pl", skill="place", receipt="r_pl")
    rt._execute_place(job, plan)
    assert all(cap <= 22 for _, _, _, cap in moves)
    # Off-corridor 0.37m appliance must NOT inflate transit_z to lift_max=0.42m
    assert max(z for _, _, z, _ in moves) <= 0.20


def test_ego_fix_mw9_diagonal_hinged_retry_and_fixed_lever_vertical_fallback(monkeypatch):
    # 1) Non-drawer fixed-base top-down open uses diagonal hinged arc on retry #2 when straight +n gives disp < 0.03m
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, fixed_heading=False, wrist_pitch_max=0.0, lift_min=0.005, lift_max=0.45, reach_max=0.95)
    rt._episode_horizon_steps = 500
    rt._episode_step_count = 50
    door = _add_obj(rt, "e:door", "door", (0.20, 0.45, 0.12), (0.30, 0.05, 0.20), affordances=("openable",))
    move_pts: list[tuple[float, float, float]] = []
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (move_pts.append((float(x), float(y), float(z))) or (True, False)))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda run_vlm=False: 1.0)
    job_d = _SkillJob(id="j_door", skill="open", receipt="r_door")
    rt._execute_open_close(job_d, "open", {"target": door.id, "handle": [0.20, 0.42, 0.12], "normal": [0.0, -1.0]})
    assert any("hinged diagonal arc" in line for line in job_d.log)
    # Diagonal pull from x=0.20 toward workspace center (x=0.0) moves significantly in -X (<= 0.08)
    assert min(x for x, _, _ in move_pts) <= 0.08

    # 2) Finite-horizon fixed-base vertical-only lever skips redundant 2nd horizontal sweep and runs vertical-tilt fallback
    rt_l = _make_runtime(fixed_base=True)
    rt_l.spec = dataclasses.replace(rt_l.spec, fixed_base=True, fixed_heading=False, lift_min=0.005, lift_max=0.45, reach_max=0.95)
    rt_l._episode_horizon_steps = 500
    rt_l._episode_step_count = 50
    lev = _add_obj(rt_l, "e:lev_v", "lever", (0.10, 0.35, 0.10), (0.04, 0.10, 0.04), affordances=("pressable",))
    tcp_l = [0.10, 0.35, 0.10]
    reobs_l = {"n": 0}

    def _reobs_l(run_vlm=False):
        reobs_l["n"] += 1
        # Horizontal passes 1 & 2 produce 0m motion; vertical-tilt fallback (3rd reobs) moves lever vertically by 4cm
        if reobs_l["n"] >= 3:
            lev.center = np.array([0.10, 0.35, 0.14], float)
        return float(reobs_l["n"])

    monkeypatch.setattr(rt_l, "_move_world_xyz", lambda x, y, z, **kw: (tcp_l.__setitem__(slice(None), [float(x), float(y), float(z)]) or (True, False)))
    monkeypatch.setattr(rt_l, "_tcp_map_pos", lambda *a, **kw: np.array(tcp_l, float))
    monkeypatch.setattr(rt_l, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt_l, "_hold_steps", lambda *a, **kw: 0.1)
    monkeypatch.setattr(rt_l, "_safe_post_motion_reobserve", _reobs_l)
    job_l = _SkillJob(id="j_lev_v", skill="open", receipt="r_lev_v")
    rt_l._execute_lever_actuation(job_l, "open", {"targetP": [0.10, 0.35, 0.10], "normal": [0.0, -1.0]}, lev.id, lev)
    assert job_l.state == "succeeded"
    assert any("opposite-tangent fallback" in line for line in job_l.log)
    assert any("vertical-tilt fallback" in line for line in job_l.log)


def test_ego_fix_rc5_mobile_place_retract_clearance_and_radial_pullback(monkeypatch):
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.50, reach_min=0.05, reach_max=0.80)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    peach = _add_obj(rt, "e:peach", "peach", (0.65, 0.0, 0.80), (0.06, 0.06, 0.06))
    sink = _add_obj(rt, "e:sink", "sink", (0.65, 0.0, 0.78), (0.45, 0.45, 0.16), affordances=("support-surface", "container"))
    sink.rim_z = 0.86
    rt.held_id = peach.id

    xyz_calls: list[tuple[float, float, float]] = []
    planar_calls: list[tuple[float, float, float]] = []
    tcp = [0.65, 0.0, 0.82]
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (xyz_calls.append((float(x), float(y), float(z))) or tcp.__setitem__(slice(None), [float(x), float(y), float(z)]) or (True, False)))
    monkeypatch.setattr(rt, "_move_planar_pose", lambda yaw, r, l, **kw: (planar_calls.append((float(yaw), float(r), float(l))) or (True, False)))
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda run_vlm=False: frozenset())
    plan = {
        "on": sink.id, "into": True, "spot": [0.65, 0.0, 0.82], "gripSpot": [0.65, 0.0, 0.82],
        "approachZ": 0.96, "wristYaw": 0.0, "wristRoll": 0.0,
    }
    job = _SkillJob(id="j_rc5", skill="place", receipt="r_rc5")
    rt._execute_place(job, plan)
    # Post-release retract lifts >= sz + 0.30 (1.12m) AND pulls back radially by 0.18m
    assert max(z for _, _, z in xyz_calls) >= 1.119
    assert planar_calls
    cur_r_exp = rt._planar_reach_at(0.65, 0.0)
    assert planar_calls[-1][1] <= cur_r_exp - 0.15


def test_ego_fix_rc6_collision_free_drawer_normal_and_mobile_grasp_cap(monkeypatch):
    # Diagonal robot (4.68, -3.31) approaching drawer (5.13, -2.85) inside a counter running along Y (-3.9..-2.3):
    # normal must NOT snap to (0, -1) into the counter; must select collision-free (-1, 0) into the aisle!
    rt = _make_runtime(fixed_base=False)
    rt.odometry = {"x": 4.686, "y": -3.310, "yaw": 0.0}
    counter = _add_obj(rt, "e:cnt", "counter", (5.30, -3.10, 0.45), (0.60, 1.80, 0.90), affordances=("support-surface",))
    assert counter.top_z == pytest.approx(0.90, abs=1e-3)
    drw = _add_obj(rt, "e:drw", "drawer", (5.135, -2.852, 0.72), (0.28, 0.42, 0.18), affordances=("openable",))
    # Point cloud covering front + side so raw diagonal vector would otherwise lean toward (0, -1)
    xs, ys = np.meshgrid(np.linspace(5.00, 5.27, 6), np.linspace(-3.06, -2.64, 6))
    drw.points = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.72)], axis=1)
    _, _, _, nx, ny = rt._select_front_point(drw, prefer_protrusion=False)
    assert nx <= -0.8 and abs(ny) <= 0.3

    # Mobile open grasp retries are capped to <=2 probes and max_steps_per_wp <= 14, and lateral shift >0.10m triggers re-align
    from types import SimpleNamespace
    rt2 = _make_runtime(fixed_base=False)
    rt2.spec = dataclasses.replace(
        rt2.spec,
        grid_arm=SimpleNamespace(axes={"reach": [0.25, 0.45, 0.65]}, reachable=lambda *a, **kw: True),
        lift_min=0.10, lift_max=1.50, reach_min=0.05, reach_max=0.75,
    )
    rt2.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    oven = _add_obj(rt2, "e:oven", "oven", (0.75, 0.20, 0.60), (0.50, 0.60, 0.70), affordances=("openable",))
    aligned_calls: list[tuple[float, float]] = []
    planar_wps: list[int] = []
    monkeypatch.setattr(rt2, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt2, "_align_base_lateral", lambda x, y, **kw: (aligned_calls.append((float(x), float(y))) or True))
    monkeypatch.setattr(rt2, "_move_planar_pose", lambda *a, **kw: (planar_wps.append(int(kw.get("max_steps_per_wp", 35))) or (True, False)))
    monkeypatch.setattr(rt2, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt2, "_safe_post_motion_reobserve", lambda run_vlm=False: 1.0)
    job_o = _SkillJob(id="j_ov", skill="open", receipt="r_ov")
    rt2._execute_open_close(job_o, "open", {"target": oven.id, "handle": [0.55, 0.25, 0.78], "normal": [-1.0, 0.0]})
    assert job_o.state == "failed"
    assert any("re-aligning base before grasp" in line for line in job_o.log)
    assert all(wp <= 14 for wp in planar_wps)
    # Initial pre+eng (2) + at most 2 retry probes * 2 (4) + retract (1) = <= 7 planar moves
    assert len(planar_wps) <= 7


def test_ego_fix_rc7_vlm_appliance_protection_and_multilabel_matching(monkeypatch):
    from steward.ego.universal_runtime import _DRAWER_LIKE_CATS, _obj_matches_cats

    rt = _make_runtime(fixed_base=False)
    dw = _add_obj(rt, "e:dw", "dishwasher", (1.20, 0.0, 0.50), (0.55, 0.60, 0.72), affordances=("openable",))
    dw.cam_bboxes["cam_l"] = (10, 10, 50, 50)
    toast = _add_obj(rt, "e:tst", "appliance", (1.00, 0.20, 0.95), (0.20, 0.24, 0.18), affordances=("pressable",))
    toast.cam_bboxes["cam_l"] = (60, 10, 90, 40)

    monkeypatch.setenv("STEWARD_VLM_BASE_URL", "http://vlm.invalid")
    monkeypatch.setattr(
        rt._vlm_grounder,
        "ground",
        lambda *a, **kw: VlmGroundResult(annotations={
            dw.id: VlmBoxAnnotation(label="cabinet door", color="silver", note="metal panel"),
            toast.id: VlmBoxAnnotation(label="basket", color="black", note="dark box"),
        }),
    )
    rgb = np.full((128, 128, 3), 180, dtype=np.uint8)
    cam_pose = {"p": [0.0, 0.0, 1.0], "q": [1.0, 0.0, 0.0, 0.0]}
    rt._apply_vlm_grounding({"cam_l": (rgb, cam_pose, 60.0)}, [dw, toast], [], {}, threshold=0.2)
    # Coarser generic VLM labels must NOT overwrite specific articulated/pressable SAM3 classes
    assert dw.category == "dishwasher"
    assert toast.category == "appliance"

    # _obj_matches_cats matches multi-label categories (e.g. drawer labeled cabinet_door with drawer:0.5)
    fdrw = _add_obj(rt, "e:fdrw", "cabinet_door", (1.20, 0.0, 0.50), (0.40, 0.50, 0.20), affordances=("openable",))
    fdrw.categories = {"cabinet_door": 0.5, "drawer": 0.5}
    assert _obj_matches_cats(fdrw, _DRAWER_LIKE_CATS) is True
    is_lin, _, _, _ = rt._classify_open_posture(fdrw, 1.0, 0.0, 0.50, -1.0, 0.0)
    assert is_lin is True

    # Tall hinged door with horizontal upper bar is inferred bottom-hinged from geometry alone
    dw_alias = _add_obj(rt, "e:dw2", "cabinet_door", (1.20, 0.0, 0.50), (0.55, 0.60, 0.72), affordances=("openable",))
    _add_obj(rt, "e:dw2_h", "handle", (0.92, 0.0, 0.78), (0.04, 0.40, 0.04), affordances=("pullable",))
    _, _, hz_a, _, _ = rt._resolve_open_handle(dw_alias, prefer_protrusion=True, allow_sam=False)
    assert rt._is_bottom_hinged_door(dw_alias, hz_a) is True


def test_ego_fix_rc8_rc9_coffee_maker_press_faucet_child_handle_and_fallback_cap(monkeypatch):
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.50, reach_min=0.05, reach_max=0.80)

    # 1) Panel device skips false button overlapping a tracked foreground container/graspable item,
    #    and accepts a neutral toggle/power_button for both 'open' and 'close'
    cm = _add_obj(rt, "e:cm", "appliance", (1.00, 0.0, 1.15), (0.28, 0.24, 0.36), affordances=("pressable",))
    _add_obj(rt, "e:mug_fg", "mug", (0.88, 0.0, 1.04), (0.09, 0.09, 0.10), affordances=("graspable", "container"))
    _add_obj(rt, "e:mug_low", "button", (0.88, 0.0, 1.04), (0.06, 0.06, 0.06), affordances=("pressable",))  # false btn on mug
    _, _, hz_fb, _, _ = rt._resolve_press_target(cm, skill="close")
    assert hz_fb >= 1.12  # skipped mug-occluded false button and kept device front center (1.15m)

    _add_obj(rt, "e:cm_pwr", "power_button", (0.88, 0.0, 1.24), (0.04, 0.04, 0.03), affordances=("pressable",))
    _, _, hz_btn, _, _ = rt._resolve_press_target(cm, skill="close")
    assert abs(hz_btn - 1.24) < 0.03  # toggle power_button kept for both open and close!

    # Updated press hint advises 'open' (start/turn on) or 'close' (stop/turn off)
    rec_cm = rt._obj_to_summary(cm, stamp=0.0)
    assert "'open' (start/turn on)" in rec_cm.get("notes", "")
    assert "'close' (stop/turn off)" in rec_cm.get("notes", "")

    # Large appliance displacement > 0.04m (knocked mug / mask shift) must NOT falsely set verified=True
    tcp_cm = [0.88, 0.0, 1.24]
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_move_planar_pose", lambda *a, **kw: (True, False))
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp_cm, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.1)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda run_vlm=False: (setattr(cm, "center", np.array([1.00, 0.09, 1.15])) or 1.0))
    job_cm = _SkillJob(id="j_cm", skill="open", receipt="r_cm")
    rt._execute_press(job_cm, "open", {"target": cm.id, "targetP": [0.88, 0.0, 1.24], "normal": [-1.0, 0.0]})
    assert job_cm.postcondition["verified"] is False

    # 2) _resolve_lever_target auto-resolves child faucet_handle on faucet instead of tall spout top
    rt_f = _make_runtime(fixed_base=False)
    rt_f.odometry = {"x": 0.20, "y": 0.0, "yaw": 0.0}
    faucet = _add_obj(rt_f, "e:fauc", "faucet", (0.90, 0.0, 1.12), (0.14, 0.10, 0.34), affordances=("pressable",))
    fhandle = _add_obj(rt_f, "e:fh", "faucet_handle", (0.90, 0.07, 1.00), (0.06, 0.06, 0.06), affordances=("pressable",))
    fhandle.on = faucet.id
    lhx, lhy, lhz, _, _ = rt_f._resolve_lever_target(faucet)
    assert abs(lhy - 0.07) < 0.02 and abs(lhz - 1.00) < 0.02

    # 3) Lever fallback is capped to at most 1 fallback when horizon_remaining < 50%
    rt_f._episode_horizon_steps = 300
    rt_f._episode_step_count = 165  # 45% remaining (< 50%, >= 35%)
    tcp_f = [0.90, 0.07, 1.00]
    monkeypatch.setattr(rt_f, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt_f, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt_f, "_move_world_xyz", lambda x, y, z, **kw: (tcp_f.__setitem__(slice(None), [float(x), float(y), float(z)]) or (True, False)))
    monkeypatch.setattr(rt_f, "_tcp_map_pos", lambda *a, **kw: np.array(tcp_f, float))
    monkeypatch.setattr(rt_f, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt_f, "_hold_steps", lambda *a, **kw: 0.1)
    monkeypatch.setattr(rt_f, "_safe_post_motion_reobserve", lambda run_vlm=False: 1.0)
    job_f = _SkillJob(id="j_fcap", skill="close", receipt="r_fcap")
    rt_f._execute_lever_actuation(job_f, "close", {"targetP": [0.90, 0.07, 1.00], "normal": [-1.0, 0.0]}, fhandle.id, fhandle)
    assert any("opposite-tangent fallback" in line for line in job_f.log)
    assert not any("vertical-tilt fallback" in line for line in job_f.log)


def test_ego_fix_rt6_dual_arm_ik_extended_reach_tilt_and_world_jaw_yaw(monkeypatch):
    """ego-fix-rt-6: _solve_dual_arm_joints tilts forward for far radial targets (>0.48m) and locks world jaw yaw."""
    from steward.ego.universal_runtime import _apply_joint, matrix_from_quat, pose_compose

    rt = _make_runtime(fixed_base=True)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    chain = ("fl_j1", "fl_j2", "fl_j3", "fl_j4", "fl_j5", "fl_j6")
    rt.arm_joints = {"left": chain}
    jt_defs = [
        {"id": "fl_j1", "type": "revolute", "parent": "base", "child": "fl_l1", "axis": [0, 0, 1], "origin": {"value": {"p": [0.0, 0.30, 0.74], "q": [1, 0, 0, 0]}}},
        {"id": "fl_j2", "type": "revolute", "parent": "fl_l1", "child": "fl_l2", "axis": [0, 1, 0], "origin": {"value": {"p": [0.0, 0.0, 0.08], "q": [1, 0, 0, 0]}}},
        {"id": "fl_j3", "type": "revolute", "parent": "fl_l2", "child": "fl_l3", "axis": [0, 1, 0], "origin": {"value": {"p": [0.30, 0.0, 0.0], "q": [1, 0, 0, 0]}}},
        {"id": "fl_j4", "type": "revolute", "parent": "fl_l3", "child": "fl_l4", "axis": [1, 0, 0], "origin": {"value": {"p": [0.28, 0.0, 0.0], "q": [1, 0, 0, 0]}}},
        {"id": "fl_j5", "type": "revolute", "parent": "fl_l4", "child": "fl_l5", "axis": [0, 1, 0], "origin": {"value": {"p": [0.05, 0.0, 0.0], "q": [1, 0, 0, 0]}}},
        {"id": "fl_j6", "type": "revolute", "parent": "fl_l5", "child": "fl_flange", "axis": [1, 0, 0], "origin": {"value": {"p": [0.05, 0.0, 0.0], "q": [1, 0, 0, 0]}}},
    ]
    children = {}
    for jt in jt_defs:
        children.setdefault(jt["parent"], []).append((jt, jt["child"]))
    rt._joint_tree = (children, "base")
    bias = [0.12, 0.0, 0.0]
    monkeypatch.setattr(rt, "_arm_flange_link_and_bias", lambda side: ("fl_flange", bias))
    monkeypatch.setattr(rt, "_link_poses", lambda **kw: {"base": {"p": [0.0, 0.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0]}})
    rt.joints = {jn: 0.0 for jn in chain}
    rt.joints["fl_j2"] = -0.35
    rt.joints["fl_j3"] = 0.70
    rt.joints["fl_j5"] = 1.20

    def _eval_fk(qmap):
        cur = {"p": [0.0, 0.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0]}
        for jt in jt_defs:
            cur = _apply_joint(cur, jt, float(qmap[jt["id"]]))
        tcp = pose_compose(cur, {"p": bias, "q": [1.0, 0.0, 0.0, 0.0]})
        return np.asarray(tcp["p"], float), matrix_from_quat(tcp["q"])

    # 1) Far radial target (r_hor = 0.66m > 0.54m straight-down cap) tilts forward and reaches < 1.5cm
    far_tgt = np.array([0.66, 0.30, 0.78])
    q_far = rt._solve_dual_arm_joints("left", far_tgt, 0.0, 0.0, 0.0)
    p_far, r_far = _eval_fk(q_far)
    assert float(np.linalg.norm(p_far - far_tgt)) < 0.015
    assert r_far[0, 0] > 0.40  # forward-tilted approach axis instead of stuck straight-down

    # 2) Pick-to-place lateral sweep preserves world jaw axis (rot[:, 1]) within < 8 deg
    p_a = np.array([0.38, 0.08, 0.78])
    p_b = np.array([0.38, 0.52, 0.78])
    q_a = rt._solve_dual_arm_joints("left", p_a, 0.0, 0.0, 0.0)
    rt.joints.update(q_a)
    q_b = rt._solve_dual_arm_joints("left", p_b, 0.0, 0.0, 0.0)
    pa_fk, ra_fk = _eval_fk(q_a)
    pb_fk, rb_fk = _eval_fk(q_b)
    assert float(np.linalg.norm(pa_fk - p_a)) < 0.01
    assert float(np.linalg.norm(pb_fk - p_b)) < 0.01
    jaw_cos = abs(float(ra_fk[:, 1] @ rb_fk[:, 1]))
    assert jaw_cos >= math.cos(math.radians(8.0))

    # 3) Explicit wy = pi/2 rotates world jaw axis by ~90 deg
    q_rot = rt._solve_dual_arm_joints("left", p_a, math.pi / 2.0, 0.0, 0.0)
    _, rr_fk = _eval_fk(q_rot)
    assert abs(float(ra_fk[:, 1] @ rr_fk[:, 1])) < math.cos(math.radians(75.0))


def test_ego_fix_rt7_occupied_container_auto_offset_avoids_existing_object():
    """ego-fix-rt-7: predict('place', on=container) auto-offsets away from an object occupying container center."""
    rt = _make_runtime(fixed_base=True)
    rt.link.holding = True
    rt.spec = dataclasses.replace(rt.spec, lift_min=0.50, lift_max=1.30, reach_min=0.05, reach_max=0.90, grid_arm=None)
    box = _add_obj(rt, "e:box", "plastic_box", (0.35, 0.0, 0.78), (0.26, 0.18, 0.10), affordances=("container", "support-surface"))
    box.interior_z = 0.74
    can2 = _add_obj(rt, "e:can2", "can", (0.20, 0.20, 0.78), (0.06, 0.06, 0.10), affordances=("graspable",))
    rt.held_id = can2.id
    rt.gripper_state = {"state": "closed", "holding": True}

    # Empty container -> targets exact center with centerOnSupport=True
    rcpt_empty = rt.predict("place", {"on": box.id})
    assert rcpt_empty["feasible"] is True
    assert rcpt_empty["plan"]["centerOnSupport"] is True
    assert math.hypot(rcpt_empty["plan"]["spot"][0] - 0.35, rcpt_empty["plan"]["spot"][1] - 0.0) < 1e-3

    # Add first can already occupying center of box (without explicit .on link) -> auto-offsets into free slot
    _add_obj(rt, "e:can1", "can", (0.35, 0.0, 0.79), (0.06, 0.06, 0.10), affordances=("graspable",))
    rcpt_occ = rt.predict("place", {"on": box.id})
    assert rcpt_occ["feasible"] is True
    assert rcpt_occ["plan"]["centerOnSupport"] is False
    sx, sy = rcpt_occ["plan"]["spot"][0], rcpt_occ["plan"]["spot"][1]
    assert math.hypot(sx - 0.35, sy - 0.0) >= 0.06
    assert abs(sx - 0.35) <= 0.13 and abs(sy - 0.0) <= 0.09


def test_ego_fix_rt8_parallel_handover_gentle_transit_and_tabletop_relay(monkeypatch):
    """ego-fix-rt-8: parallel-mount joints_map handover uses tabletop set-down relay for compact objects and step_m<=0.07 transit."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, lift_min=0.70, lift_max=1.30, reach_min=0.05, reach_max=0.80)
    rt.is_dual_arm = True
    rt._dual_arm_cmd_mode = "joints_map"
    rt.arm_mounts = {"left": (0.0, 0.30, 0.74), "right": (0.0, -0.30, 0.74)}
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    _add_obj(rt, "e:tbl", "table", (0.30, 0.0, 0.37), (1.00, 0.80, 0.74), affordances=("support-surface",))
    mic = _add_obj(rt, "e:mic", "microphone", (0.25, -0.22, 0.86), (0.05, 0.05, 0.12), affordances=("graspable",))
    rt.holding_right = mic.id
    rt.gripper_states = {
        "left": {"state": "open", "holding": False},
        "right": {"state": "closed", "holding": True},
    }
    tcps = {"left": [0.25, 0.25, 0.90], "right": [0.25, -0.22, 0.90]}
    events: list[tuple] = []

    monkeypatch.setattr(rt, "_read_proprio", lambda: {
        "stamp": 0.0,
        "odometry": dict(rt.odometry),
        "joints": {},
        "tcp_left": {"position": list(tcps["left"]), "orientation": [1, 0, 0, 0]},
        "tcp_right": {"position": list(tcps["right"]), "orientation": [1, 0, 0, 0]},
        "gripper_left": dict(rt.gripper_states["left"]),
        "gripper_right": dict(rt.gripper_states["right"]),
    })
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, arm=None: (float(x), float(y)))
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)
    monkeypatch.setattr(rt, "_step_clock", lambda dt=0.04: 0.0)

    def _fake_move(x, y, z, *, arm=None, step_m=0.1, **kw):
        side = rt._canon_arm(arm)
        tcps[side] = [float(x), float(y), float(z)]
        events.append(("move", side, float(x), float(y), float(z), float(step_m)))
        return True, False

    def _fake_grip(st, *, arm=None, **kw):
        side = rt._canon_arm(arm)
        events.append(("grip", side, st))
        rt.gripper_states[side] = {"state": st, "holding": (st == "close")}
        return dict(rt.gripper_states[side])

    monkeypatch.setattr(rt, "_move_world_xyz", _fake_move)
    monkeypatch.setattr(rt, "_set_gripper", _fake_grip)

    job = _SkillJob(id="j_rl", skill="pick", receipt="r_rl")
    rt._execute_bimanual_handover(job, mic.id, "right", "left", np.array([0.25, -0.22, 0.86]))
    assert job.state == "succeeded"
    assert job.postcondition.get("handoverMode") == "tabletop_relay"
    assert job.postcondition.get("holding") is True
    assert rt.holding_left == mic.id and rt.holding_right is None
    # First donor transit uses gentle step_m <= 0.07
    first_move = next(e for e in events if e[0] == "move")
    assert first_move[1] == "right" and first_move[5] <= 0.07
    # Donor opens & retracts BEFORE receiver closes
    idx_donor_open = events.index(("grip", "right", "open"))
    idx_rx_close = events.index(("grip", "left", "close"))
    assert idx_donor_open < idx_rx_close
    donor_moves_after_open = [e for e in events[idx_donor_open + 1 : idx_rx_close] if e[0] == "move" and e[1] == "right"]
    assert any(m[3] <= -0.10 for m in donor_moves_after_open)  # donor retracted toward right (-Y)

    # Wide object (>= 0.14m) stays on mid-air path with gentle midline transit step_m == 0.07
    events.clear()
    roller = _add_obj(rt, "e:rol", "roller", (0.25, -0.22, 0.86), (0.22, 0.05, 0.05), affordances=("graspable",))
    rt.holding_right = roller.id
    rt.holding_left = None
    rt.gripper_states = {"left": {"state": "open", "holding": False}, "right": {"state": "closed", "holding": True}}
    tcps["right"] = [0.25, -0.22, 0.90]
    job_w = _SkillJob(id="j_wide", skill="pick", receipt="r_wide")
    rt._execute_bimanual_handover(job_w, roller.id, "right", "left", np.array([0.25, -0.22, 0.86]))
    assert job_w.state == "succeeded"
    assert job_w.postcondition.get("handoverMode") is None
    first_w_move = next(e for e in events if e[0] == "move")
    assert first_w_move[1] == "right" and abs(first_w_move[5] - 0.07) < 1e-6


def test_ego_fix_lb1_fixed_base_rotary_knob_top_clear_approach_and_toggle_fallback(monkeypatch):
    """ego-fix-lb-1: fixed-base rotary knobs use top-clear approach, run toggle sweep fallback, and distinguish engaged vs unverified."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=True, lift_min=0.70, lift_max=1.30, reach_min=0.05, reach_max=0.80,
        wrist_pitch_max=0.0, wrist_roll_max=1.5, grid_arm=None,
    )
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    knob = _add_obj(rt, "e:knob", "stove_knob", (0.45, 0.0, 0.78), (0.04, 0.04, 0.03), affordances=("pressable",))

    top_clear_calls: list[tuple] = []
    tcp = [0.35, 0.0, 0.85]
    reobs_calls = {"n": 0}

    def _fake_top_clear(tx, ty, tz, cz, **kw):
        top_clear_calls.append((tx, ty, tz, cz))
        tcp[:] = [float(tx), float(ty), float(tz)]
        return float(cz)

    def _fake_move(x, y, z, **kw):
        tcp[:] = [float(x), float(y), float(z)]
        return True, False

    def _fake_reobs(run_vlm=False):
        reobs_calls["n"] += 1
        # First reobserve (after rotary twist): 0 disp; second reobserve (after toggle fallback): moves 2cm!
        if reobs_calls["n"] == 2:
            knob.center = np.array([0.45, 0.02, 0.78], float)
        return 1.0

    monkeypatch.setattr(rt, "_fixed_base_top_clear_approach", _fake_top_clear)
    monkeypatch.setattr(rt, "_move_world_xyz", _fake_move)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.1)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", _fake_reobs)
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, arm=None: (float(x), float(y)))

    job = _SkillJob(id="j_lb1", skill="open", receipt="r_lb1")
    rt._execute_lever_actuation(job, "open", {"targetP": [0.45, 0.0, 0.78], "normal": [-1.0, 0.0]}, knob.id, knob)
    assert len(top_clear_calls) >= 2  # initial standoff + toggle sweep fallback both used top-clear approach
    assert job.postcondition.get("toggle_fallback") is True
    assert job.state == "succeeded" and job.postcondition.get("verified") is True

    # Case B: engaged but neither twist nor toggle produces motion -> honest distinct failure message
    knob.center = np.array([0.45, 0.0, 0.78], float)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda run_vlm=False: 1.0)
    job2 = _SkillJob(id="j_lb1b", skill="open", receipt="r_lb1b")
    rt._execute_lever_actuation(job2, "open", {"targetP": [0.45, 0.0, 0.78], "normal": [-1.0, 0.0]}, knob.id, knob)
    assert job2.state == "failed"
    assert job2.postcondition.get("engaged") is True
    assert "knob engaged but actuation unverified" in job2.message


def test_ego_fix_lb2_camera_view_axes_handedness_metadata(monkeypatch):
    """ego-fix-lb-2: cameraViewAxes / camera_view_axes reports exact viewer-to-robot axis handedness from extrinsics."""
    from steward.ego.universal_runtime import quat_from_yaw

    rt = _make_runtime(fixed_base=True)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    rt._cameras = {"agentview": ("base", {"mount": {"p": [0.6, 0.0, 1.2], "q": quat_from_yaw(math.pi)}})}
    rt._primary_camera = "agentview"

    # 1) Front-facing camera looking -X toward robot base (yaw = pi): viewer left = -y, viewer front = +x
    monkeypatch.setattr(rt, "_camera_pose", lambda cid=None, **kw: {"p": [0.6, 0.0, 1.2], "q": quat_from_yaw(math.pi)})
    summ = rt.summary()
    axes_front = summ.get("cameraViewAxes")
    assert axes_front is not None
    assert axes_front["viewer_left_robot_axis"] == "-y"
    assert axes_front["viewer_right_robot_axis"] == "+y"
    assert axes_front["viewer_front_robot_axis"] == "+x"
    assert axes_front["viewer_back_robot_axis"] == "-x"
    assert axes_front["facing_robot"] is True

    monkeypatch.setattr(rt.link, "kinematics", lambda: {"stamp": 0.0, "views": {"agentview": {"width": 64, "height": 64, "fovy": 60.0}}}, raising=False)
    cal = rt.camera_calibration()
    assert "camera_view_axes" in cal
    assert cal["camera_view_axes"]["agentview"]["viewer_left_robot_axis"] == "-y"

    # 2) Behind-robot camera looking +X (yaw = 0): viewer left = +y, viewer front = -x
    monkeypatch.setattr(rt, "_camera_pose", lambda cid=None, **kw: {"p": [-0.4, 0.0, 1.2], "q": [1.0, 0.0, 0.0, 0.0]})
    axes_back = rt.summary()["cameraViewAxes"]
    assert axes_back["viewer_left_robot_axis"] == "+y"
    assert axes_back["viewer_front_robot_axis"] == "-x"
    assert axes_back["facing_robot"] is False


def test_ego_fix_lb3_articulated_close_fails_on_zero_displacement_fresh_obs(monkeypatch):
    """ego-fix-lb-3: articulated close returns state='failed' when disp < 0.005m on fresh observation unless verified flush."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, lift_min=0.50, lift_max=1.30, reach_min=0.05, reach_max=0.90, grid_arm=None)
    rng = np.random.default_rng(7)
    cab_pts = np.column_stack([rng.uniform(0.45, 0.75, 40), rng.uniform(-0.30, 0.30, 40), rng.uniform(0.65, 0.90, 40)])
    drw_prot_pts = np.column_stack([rng.uniform(0.34, 0.50, 30), rng.uniform(-0.15, 0.15, 30), rng.uniform(0.72, 0.84, 30)])
    drw_flush_pts = np.column_stack([rng.uniform(0.45, 0.60, 30), rng.uniform(-0.15, 0.15, 30), rng.uniform(0.72, 0.84, 30)])
    cab = _add_obj(rt, "e:cab", "cabinet", (0.60, 0.0, 0.78), (0.30, 0.60, 0.26), affordances=("openable",))
    cab.points = cab_pts
    cab.front_normal = (-1.0, 0.0)
    drw = _add_obj(rt, "e:drw", "drawer", (0.42, 0.0, 0.78), (0.16, 0.30, 0.12), affordances=("openable", "pullable"))
    drw.points = drw_prot_pts
    drw.front_normal = (-1.0, 0.0)
    monkeypatch.setattr(rt, "_resolve_open_handle", lambda obj, **kw: (0.34, 0.0, 0.78, -1.0, 0.0))
    monkeypatch.setattr(rt, "_move_world_xyz", lambda *a, **kw: (True, False))
    monkeypatch.setattr(rt, "_move_planar_pose", lambda *a, **kw: (True, False))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_step_clock", lambda dt=0.04: 0.0)
    monkeypatch.setattr(rt, "_measure_articulation_disp", lambda *a, **kw: 0.0)

    # 1) Fresh re-observation of drawer + 0 disp + still protruding -> FAILED
    def _fresh_reobs(**kw):
        drw.last_seen += 1.0
        return drw.last_seen

    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", _fresh_reobs)
    j_fail = _SkillJob(id="j_lb3_fail", skill="close", receipt="r_lb3_fail")
    rt._execute_open_close(j_fail, "close", {"target": drw.id})
    assert j_fail.state == "failed"
    assert j_fail.postcondition["verified"] is False
    assert j_fail.postcondition["observation_fresh"] is True

    # 2) Fresh re-observation + 0 disp + verified already flush (<= 0.045m) -> SUCCEEDED
    drw.points = drw_flush_pts
    j_flush = _SkillJob(id="j_lb3_flush", skill="close", receipt="r_lb3_flush")
    rt._execute_open_close(j_flush, "close", {"target": drw.id})
    assert j_flush.state == "succeeded"

    # 3) No fresh re-observation of drawer (occluded / no sensors) + 0 disp -> backward-compatible succeeded + partial_warning
    drw.points = drw_prot_pts
    monkeypatch.delattr(rt, "_safe_post_motion_reobserve")
    j_stale = _SkillJob(id="j_lb3_stale", skill="close", receipt="r_lb3_stale")
    rt._execute_open_close(j_stale, "close", {"target": drw.id})
    assert j_stale.state == "succeeded"
    assert j_stale.postcondition["partial_warning"] is True
    assert j_stale.postcondition["observation_fresh"] is False


def test_ego_fix_mw10_topdown_press_full_travel_depth(monkeypatch):
    """ego-fix-mw-10: top-down -Z press fallback presses to max(lift_min, bottom_z - 0.065) with contact_stop_z & wp cap 18."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, fixed_heading=False, lift_min=0.005, lift_max=0.45, reach_max=0.95)
    rt._episode_horizon_steps = 500
    rt._episode_step_count = 50
    # Vertical handle at center z=0.14, size_z=0.04 -> bottom_z=0.12 -> bottom_z - 0.065 = 0.055
    handle = _add_obj(rt, "e:hdl", "handle", (0.05, 0.35, 0.14), (0.05, 0.05, 0.04), affordances=("pressable",))
    down_calls: list[dict] = []
    tcp = [0.05, 0.10, 0.16]
    reobs_n = {"n": 0}

    def _rec_move(x, y, z, **kw):
        down_calls.append({"x": float(x), "y": float(y), "z": float(z), "contact_stop_z": kw.get("contact_stop_z"), "wp": kw.get("max_steps_per_wp")})
        tcp[:] = [float(x), float(y), float(z)]
        return True, False

    def _reobs(run_vlm=False):
        reobs_n["n"] += 1
        if reobs_n["n"] >= 2:
            handle.center = np.array([0.05, 0.35, 0.08], float)
        return float(reobs_n["n"])

    monkeypatch.setattr(rt, "_move_world_xyz", _rec_move)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.1)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", _reobs)

    job = _SkillJob(id="j_mw10", skill="press", receipt="r_mw10")
    rt._execute_press(job, "press", {"target": handle.id, "targetP": [0.05, 0.32, 0.14], "normal": [0.0, -1.0]})
    assert job.state == "succeeded" and job.postcondition["topdown_fallback"] is True
    td_press = [c for c in down_calls if c["contact_stop_z"] is not None]
    assert len(td_press) == 1
    assert td_press[0]["z"] == pytest.approx(0.055, abs=1e-3)
    assert td_press[0]["contact_stop_z"] == pytest.approx(0.055, abs=1e-3)
    assert td_press[0]["wp"] <= 18


def test_ego_fix_mw11_pick_retry_recenters_on_bumped_target(monkeypatch):
    """ego-fix-mw-11: mid-pick retry re-centers (tx, ty) on bumped target within 0.15m (even if synthetic prompt or new ID)."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, lift_min=0.01, lift_max=0.45, reach_min=0.05, reach_max=0.90, grid_arm=None)
    rt.link.sensors = lambda: {}  # enable mid-pick refresh path
    ball = _add_obj(rt, "e:ball", "object", (0.02, -0.06, 0.04), (0.06, 0.06, 0.06), affordances=("graspable",))
    ball.prompts = ["depth_cluster"]
    ball.last_seen = 1.0

    descents: list[tuple[float, float]] = []
    refresh_kwargs: list[dict] = []
    attempt_n = {"n": 0}

    def _fake_move(x, y, z, **kw):
        if kw.get("contact_stop_z") is not None:
            descents.append((float(x), float(y)))
        return True, False

    def _fake_grip(st, **kw):
        if st == "close":
            attempt_n["n"] += 1
            # Attempt 1 misses (bumps ball 13cm); Attempt 2 succeeds at new XY!
            ok = attempt_n["n"] >= 2
            rt.link.holding = ok
            return {"state": "closed", "holding": ok}
        rt.link.holding = False
        return {"state": "open", "holding": False}

    def _fake_refresh(**kw):
        refresh_kwargs.append(dict(kw))
        # Simulate ball rolling 13.5cm (> old 0.12m gate, <= new 0.15m gate) to (0.14, 0.00)
        ball.center = np.array([0.14, 0.00, 0.04], float)
        ball.top_z = 0.07
        ball.bottom_z = 0.01
        ball.last_seen = 2.0
        return {"t": 2.0}

    monkeypatch.setattr(rt, "_move_world_xyz", _fake_move)
    monkeypatch.setattr(rt, "_set_gripper", _fake_grip)
    monkeypatch.setattr(rt, "_refresh_perception", _fake_refresh)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 2.0)

    job = _SkillJob(id="j_mw11", skill="pick", receipt="r_mw11")
    rt._execute_pick(job, {"target": ball.id})
    assert job.state == "succeeded"
    assert len(descents) == 2
    assert descents[0] == pytest.approx((0.02, -0.06), abs=0.01)
    # Attempt 2 re-centered on rolled ball (0.14, 0.00) plus +0.018m oblique camera-ray depth-bias shift (mw-13)
    assert descents[1] == pytest.approx((0.14, 0.00), abs=0.022)
    # Synthetic tag 'depth_cluster' was filtered out of prompts_override
    assert refresh_kwargs and refresh_kwargs[0]["prompts_override"] is None


def test_ego_fix_rc10_mobile_place_post_release_clearance_guard(monkeypatch):
    """ego-fix-rc-10: mobile place raises retract Z, bumps radial steps to 22, and backs base / lifts if < 0.29m."""
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.60, reach_min=0.10, reach_max=0.90)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    sink = _add_obj(rt, "e:sink", "sink", (0.75, 0.0, 0.80), (0.45, 0.45, 0.20), affordances=("container", "support-surface"))
    sink.rim_z = 0.90
    sink.interior_z = 0.72
    peach = _add_obj(rt, "e:peach", "peach", (0.75, 0.0, 0.76), (0.06, 0.06, 0.06), affordances=("graspable",))
    rt.held_id = peach.id
    rt.link.holding = True

    xyz_calls: list[dict] = []
    planar_calls: list[dict] = []
    drive_calls: list[tuple] = []
    # Simulate snagged retract stuck only 0.22m from placed peach at (0.75, 0.0, 0.76)
    tcp = [0.75, 0.0, 0.98]

    def _rec_xyz(x, y, z, **kw):
        xyz_calls.append({"x": float(x), "y": float(y), "z": float(z), "wp": kw.get("max_steps_per_wp")})
        # Simulate lift capped/snagged until clearance guard runs
        if len(xyz_calls) >= 4:
            tcp[2] = min(float(z), 0.98)
        return True, False

    def _rec_planar(h, r, l, **kw):
        planar_calls.append({"h": float(h), "r": float(r), "l": float(l), "wp": kw.get("max_steps_per_wp")})
        return True, False

    def _rec_drive(bx, by, byaw, **kw):
        drive_calls.append((float(bx), float(by), float(byaw)))
        rt.odometry = {"x": float(bx), "y": float(by), "yaw": float(byaw)}
        tcp[0] = float(bx) + 0.60
        return True

    monkeypatch.setattr(rt, "_drive_base", _rec_drive)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_move_world_xyz", _rec_xyz)
    monkeypatch.setattr(rt, "_move_planar_pose", _rec_planar)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: (setattr(rt.link, "holding", st == "close") or {"state": st, "holding": st == "close"}))
    monkeypatch.setattr(rt, "_step_clock", lambda dt=0.04: 0.0)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: frozenset())

    job = _SkillJob(id="j_rc10", skill="place", receipt="r_rc10")
    rt._execute_place(job, {
        "support": sink.id, "spot": [0.75, 0.0, 0.76], "approachLift": 0.98,
        "dock": [0.0, 0.0], "yaw": 0.0, "into": True, "interiorDrop": True,
    })
    assert job.state == "succeeded"
    # Vertical retract targeted >= rim_top + 0.24 = 1.14m
    assert any(c["z"] >= 1.139 for c in xyz_calls)
    # Radial retract used max_steps_per_wp == 22
    assert any(c["wp"] == 22 for c in planar_calls)
    # Clearance guard triggered extra lift and/or base back-off (bx < -0.10)
    assert any("post-release clearance guard" in line for line in job.log)
    assert any(bx <= -0.14 for bx, _, _ in drive_calls)


def test_ego_fix_rc11_mobile_planar_press_tight_tol_and_vertical_micro_offset(monkeypatch):
    """ego-fix-rc-11: single-arm mobile panel press uses push_extra=0.060, tol=0.008, tight contact tol, and 2-pt Z micro-offset."""
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.60, reach_min=0.10, reach_max=0.95)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    btn = _add_obj(rt, "e:btn", "start_button", (0.65, 0.0, 1.15), (0.03, 0.03, 0.03), affordances=("pressable",))

    planar_calls: list[dict] = []
    tcp = [0.65, 0.0, 1.15]

    def _rec_planar(h, r, l, **kw):
        planar_calls.append({"r": float(r), "l": float(l), "tol": kw.get("tol")})
        tcp[:] = [float(r), 0.0, float(l)]
        return True, False

    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_move_planar_pose", _rec_planar)
    monkeypatch.setattr(rt, "_refine_panel_button_eye_in_hand", lambda *a, **kw: None)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.1)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)

    job = _SkillJob(id="j_rc11", skill="open", receipt="r_rc11")
    rt._execute_press(job, "open", {"target": btn.id, "targetP": [0.65, 0.0, 1.15], "normal": [-1.0, 0.0]})
    reach_at = rt._planar_reach_at(0.65, 0.0)
    # Primary press pushed +0.060m with tol=0.008m
    assert any(abs(c["r"] - (reach_at + 0.060)) < 1e-3 and c["tol"] == pytest.approx(0.008) for c in planar_calls)
    # 2-point vertical micro-offset pressed hz-0.015 (1.135) and hz+0.012 (1.162)
    z_micro = [c["l"] for c in planar_calls if c["tol"] == pytest.approx(0.008)]
    assert any(abs(z - 1.135) < 1e-3 for z in z_micro)
    assert any(abs(z - 1.162) < 1e-3 for z in z_micro)


def test_ego_fix_rc12_eye_in_hand_local_cap_prevents_sibling_button_jump(monkeypatch):
    """ego-fix-rc-12: localized small button caps eye-in-hand jump to <=4cm XY so sibling button 7.5cm away is rejected."""
    import io
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, lift_min=0.10, lift_max=1.70)
    rt._cameras = {"robot0_eye_in_hand": ("base", {"mount": {"p": [5.12, -3.793, 1.47], "q": [1.0, 0.0, 0.0, 0.0]}})}
    monkeypatch.setattr(rt, "_sam_client", lambda: object())
    monkeypatch.setattr(rt, "_camera_pose", lambda *a, **kw: {"p": [5.12, -3.793, 1.47], "q": [1.0, 0.0, 0.0, 0.0]})
    monkeypatch.setattr(rt, "_body_boxes", lambda *a, **kw: [])
    eye_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    eye_d = np.full((256, 256), 190, dtype=np.uint16)
    buf = io.BytesIO()
    np.savez_compressed(buf, camera=np.array("robot0_eye_in_hand"), rgb=eye_rgb, depth=eye_d, fovy=np.float32(60.0), header=np.array("{}"))
    monkeypatch.setattr(rt.link, "rgbd", lambda cam: buf.getvalue(), raising=False)

    # Local stop button near image center (dy ~ 0.004m) vs distant sibling start button ~7.5cm right (col ~ 215)
    m_local = np.zeros((256, 256), dtype=bool); m_local[145:162, 122:142] = True
    m_far = np.zeros((256, 256), dtype=bool); m_far[145:162, 205:225] = True

    def _mock_sam(img, prompts_req, th, **kw):
        if "START ENTER" in prompts_req:
            return []
        # Even though far sibling scored HIGHER on "stop button", RC12 rejects >4cm jump on localized small button!
        return [("stop button", 0.72, m_far), ("stop button", 0.55, m_local)]

    monkeypatch.setattr(rt, "_run_sam3_chunked", _mock_sam)
    stop_obj = _add_obj(rt, "e:stop", "stop_button", (5.312, -3.793, 1.46), (0.04, 0.04, 0.03), affordances=("pressable",))
    ref = rt._refine_panel_button_eye_in_hand(stop_obj, 5.312, -3.793, 1.46, skill="close")
    assert ref is not None
    assert abs(ref[1] - (-3.793)) <= 0.040  # stayed on local stop button, did NOT jump 7.5cm to m_far!


def test_ego_fix_rc13_vertical_slide_full_stroke_and_lateral_retry(monkeypatch):
    """ego-fix-rc-13: vertical-slide lever strokes >= 0.115m down to bottom_z+0.005 with tol=0.008 and retries +/-0.025m laterally."""
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.50, reach_min=0.10, reach_max=0.90)
    toaster = _add_obj(rt, "e:toast", "slide_lever", (0.65, 0.0, 1.04), (0.18, 0.16, 0.10), affordances=("pressable", "vertical_slide"))
    # bottom_z = 0.99, top_z = 1.09 -> slide_stroke = 0.115 -> z_down_slide <= 0.995
    moves: list[dict] = []
    tcp = [0.65, 0.0, 1.08]
    reobs_n = {"n": 0}

    def _rec_move(x, y, z, **kw):
        moves.append({"x": float(x), "y": float(y), "z": float(z), "tol": kw.get("tol")})
        tcp[:] = [float(x), float(y), float(z)]
        return True, False

    def _reobs(run_vlm=False):
        reobs_n["n"] += 1
        # Primary pass yields 0 disp -> triggers lateral +0.025m retry which moves lever 3cm!
        if reobs_n["n"] >= 2:
            toaster.center = np.array([0.65, 0.0, 1.00], float)
        return float(reobs_n["n"])

    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_move_world_xyz", _rec_move)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.1)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", _reobs)

    job = _SkillJob(id="j_rc13", skill="open", receipt="r_rc13")
    rt._execute_press(job, "open", {"target": toaster.id, "targetP": [0.65, 0.0, 1.08], "normal": [-1.0, 0.0]})
    assert job.state == "succeeded" and job.postcondition["verified"] is True
    # Downward stroke reached <= 0.995m with tight tol=0.008
    assert any(m["z"] <= 0.996 and m["tol"] == pytest.approx(0.008) for m in moves)
    # Lateral retry (+/-0.025m along tangent axis) fired when primary stroke yielded 0 displacement
    assert any(abs(abs(m["y"]) - 0.025) < 1e-3 for m in moves)


def test_ego_fix_rc14_elevated_shelf_pick_never_clamps_below_gz_and_pulls_out(monkeypatch):
    """ego-fix-rc-14: elevated-shelf pick never clamps pre_az/cry_z below gz=1.53m and pulls out -0.18m horizontally."""
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.65, reach_min=0.10, reach_max=0.95, grid_arm=None)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    carton = _add_obj(rt, "e:juice", "carton", (0.72, 0.0, 1.53), (0.07, 0.07, 0.14), affordances=("graspable",))

    xyz_moves: list[tuple[float, float, float]] = []
    tcp_cur = [0.58, 0.0, 1.54]

    def _rec_move(x, y, z, **kw):
        xyz_moves.append((float(x), float(y), float(z)))
        tcp_cur[:] = [float(x), float(y), float(z)]
        return True, False

    def _fake_grip(st, **kw):
        ok = st == "close"
        rt.link.holding = ok
        return {"state": st, "holding": ok}

    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_move_world_xyz", _rec_move)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp_cur, float))
    monkeypatch.setattr(rt, "_set_gripper", _fake_grip)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)

    job = _SkillJob(id="j_rc14", skill="pick", receipt="r_rc14")
    rt._execute_pick(job, {"target": carton.id, "dock": [0.0, 0.0], "yaw": 0.0})
    assert job.state == "succeeded"
    # Pre-entry Z >= gz + 0.015 (> 1.495 old clamp!)
    assert xyz_moves[0][2] >= 1.53
    # Carry lift Z >= gz + 0.040
    assert any(z >= 1.56 for _, _, z in xyz_moves)
    # Horizontal pull-out by ~0.18m along -X at cry_z after grasping
    assert any("elevated-shelf pull-out horizontally by 0.18m" in line for line in job.log)
    assert xyz_moves[-1][0] <= xyz_moves[-2][0] - 0.15


def test_ego_fix_mw12_3axis_cartesian_handle_latch_knob_actuation(monkeypatch):
    """ego-fix-mw-12: compact handle/latch/lock routes to lever; 3-DOF fixed-orientation knob runs bounded +t/-t/signed-Z sweeps."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=True, lift_min=0.01, lift_max=0.45, reach_min=0.05, reach_max=0.90,
        wrist_pitch_max=0.0, wrist_roll_max=0.0, grid_arm=None,
    )
    rt._episode_horizon_steps = 500
    rt._episode_step_count = 50

    latch = _add_obj(rt, "e:lat", "latch", (0.05, 0.35, 0.14), (0.08, 0.04, 0.04), affordances=("pressable",))
    cab_h = _add_obj(rt, "e:ch", "cabinet_handle", (0.05, 0.35, 0.14), (0.08, 0.04, 0.04), affordances=("pullable",))
    blk = _add_obj(rt, "e:blk", "block", (0.05, 0.35, 0.03), (0.05, 0.05, 0.05), affordances=("graspable",))
    clk = _add_obj(rt, "e:clk", "alarm_clock", (0.05, 0.35, 0.04), (0.08, 0.06, 0.07), affordances=("pressable",))
    assert UniversalEgoRuntime._is_lever_like_control(latch) is True
    assert UniversalEgoRuntime._is_lever_like_control(cab_h) is False  # enclosure handles stay on door/drawer path
    assert UniversalEgoRuntime._is_lever_like_control(blk) is False  # word-boundary guard: 'lock' must not match 'block'
    assert UniversalEgoRuntime._is_lever_like_control(clk) is False  # word-boundary guard: 'lock' must not match 'clock'

    # On 3-DOF fixed-orientation arm (wrist_roll_max=0.0), knob skips futile wrist twist -> +t, -t, signed ±Z
    knob = _add_obj(rt, "e:dial", "dial", (0.05, 0.35, 0.14), (0.05, 0.05, 0.04), affordances=("pressable",))
    tcp = [0.05, 0.25, 0.14]
    z_hist: list[float] = []
    reobs_n = {"n": 0}

    def _rec_move(x, y, z, **kw):
        tcp[:] = [float(x), float(y), float(z)]
        z_hist.append(float(z))
        return True, False

    def _reobs(run_vlm=False):
        reobs_n["n"] += 1
        # Succeed on 3rd axis (vertical sweep)
        if reobs_n["n"] >= 3:
            knob.center = np.array([0.05, 0.35, 0.10], float)
        return float(reobs_n["n"])

    monkeypatch.setattr(rt, "_move_world_xyz", _rec_move)
    monkeypatch.setattr(rt, "_fixed_base_top_clear_approach", lambda tx, ty, tz, cz, **kw: (tcp.__setitem__(slice(None), [tx, ty, tz]) or cz))
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.05)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", _reobs)
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, arm=None: (float(x), float(y)))

    job_close = _SkillJob(id="j_mw12_c", skill="close", receipt="r_mw12_c")
    rt._execute_lever_actuation(job_close, "close", {"targetP": [0.05, 0.35, 0.14], "normal": [0.0, -1.0]}, knob.id, knob)
    assert job_close.state == "succeeded" and job_close.postcondition["controlKind"] == "lever"
    assert any("opposite-tangent fallback" in l for l in job_close.log)
    assert any("vertical-tilt fallback (-Z)" in l for l in job_close.log)
    assert min(z_hist) <= 0.08  # signed -Z downward press for close

    # skill == 'open' uses signed +Z upward fallback
    knob.center = np.array([0.05, 0.35, 0.14], float)
    z_hist.clear()
    reobs_n["n"] = 0
    job_open = _SkillJob(id="j_mw12_o", skill="open", receipt="r_mw12_o")
    rt._execute_lever_actuation(job_open, "open", {"targetP": [0.05, 0.35, 0.14], "normal": [0.0, -1.0]}, knob.id, knob)
    assert any("vertical-tilt fallback (+Z)" in l for l in job_open.log)
    assert max(z_hist) >= 0.20  # signed +Z upward lift for open


def test_ego_fix_mw13_oblique_camera_ray_depth_bias_retry(monkeypatch):
    """ego-fix-mw-13: fixed-base single-arm pick retries shift +0.018m (att 2) / +0.028m (att 3) along camera ray."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, lift_min=0.01, lift_max=0.45, reach_min=0.05, reach_max=0.90, grid_arm=None)
    rt._cameras = {"front": ("base", {"mount": {"p": [0.0, -0.50, 0.50], "q": [1.0, 0.0, 0.0, 0.0]}})}
    rt._primary_camera = "front"
    monkeypatch.setattr(rt, "_camera_pose", lambda *a, **kw: {"p": [0.0, -0.50, 0.50], "q": [1.0, 0.0, 0.0, 0.0]})
    peg = _add_obj(rt, "e:peg", "peg", (0.0, 0.20, 0.04), (0.04, 0.04, 0.06), affordances=("graspable",))

    descents: list[tuple[float, float]] = []
    att = {"n": 0}

    def _fake_move(x, y, z, **kw):
        if kw.get("contact_stop_z") is not None:
            descents.append((float(x), float(y)))
        return True, False

    def _fake_grip(st, **kw):
        if st == "close":
            att["n"] += 1
            ok = att["n"] >= 3
            rt.link.holding = ok
            return {"state": "closed", "holding": ok}
        rt.link.holding = False
        return {"state": "open", "holding": False}

    monkeypatch.setattr(rt, "_move_world_xyz", _fake_move)
    monkeypatch.setattr(rt, "_set_gripper", _fake_grip)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, arm=None: (float(x), float(y)))

    job = _SkillJob(id="j_mw13", skill="pick", receipt="r_mw13")
    rt._execute_pick(job, {"target": peg.id})
    assert job.state == "succeeded" and len(descents) == 3
    # Attempt 1 untouched (0.0, 0.20), Attempt 2 shifted +0.018m along +Y ray, Attempt 3 shifted +0.028m along +Y ray
    assert descents[0] == pytest.approx((0.0, 0.20), abs=0.003)
    assert descents[1] == pytest.approx((0.0, 0.218), abs=0.003)
    assert descents[2] == pytest.approx((0.0, 0.228), abs=0.003)


def test_ego_fix_mw14_lid_cover_top_of_rim_placement_guard():
    """ego-fix-mw-14: flat wide lid/cover placed on open container forces use_into=False and seats on sup.top_z."""
    rt = _make_runtime(fixed_base=True)
    rt.link.holding = True
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, lift_min=0.01, lift_max=0.60, reach_min=0.05, reach_max=0.90, grid_arm=None)
    box = _add_obj(rt, "e:box", "box", (0.20, 0.20, 0.06), (0.16, 0.16, 0.12), affordances=("container", "support-surface"))
    box.interior_z = 0.02  # top_z = 0.12
    lid = _add_obj(rt, "e:lid", "lid", (0.0, 0.20, 0.02), (0.14, 0.14, 0.03), affordances=("graspable",))
    rt.held_id = lid.id
    rt.gripper_state = {"state": "closed", "holding": True}

    rcpt = rt.predict("place", {"on": box.id})
    assert rcpt["feasible"] is True
    assert rcpt["plan"]["into"] is False
    assert rcpt["plan"]["spot"][0] == pytest.approx(0.20, abs=1e-3)
    assert rcpt["plan"]["spot"][1] == pytest.approx(0.20, abs=1e-3)
    # Seated on top of rim: sup.top_z (0.12) + 0.012 + 0.40 * 0.03 = 0.144 (NOT shoved down to interior_z ~ 0.055!)
    assert rcpt["plan"]["spot"][2] >= 0.135


def test_ego_fix_mw15_flat_hollow_ring_rim_grasp_and_coffee_maker_eih(monkeypatch):
    """ego-fix-mw-15: flat hollow ring grasps upper rim cluster at bottom_z+0.008; whole coffee_maker keeps eye-in-hand button refine."""
    import io
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, lift_min=0.005, lift_max=0.60, jaw_opening=0.08)
    angles = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    xs = 0.20 + 0.065 * np.cos(angles)
    ys = 0.20 + 0.065 * np.sin(angles)
    # Thicker/higher rim section on the +X side (z=0.032 vs 0.012)
    zs = np.where(np.cos(angles) > 0.5, 0.032, 0.012)
    pts = np.column_stack([xs, ys, zs])
    ring = _add_obj(rt, "e:ring", "ring", (0.20, 0.20, 0.018), (0.13, 0.13, 0.032), affordances=("graspable",))
    ring.points = pts
    ring.bottom_z = 0.002
    ring.top_z = 0.034
    ring.interior_z = 0.000
    gx, gy, gz, _, is_rim = rt._select_grasp_pose(ring)
    assert is_rim is True
    assert gx > 0.23  # targeted the highest/thickest upper rim cluster (+X side)
    assert gz == pytest.approx(0.010, abs=0.003)  # max(lift_min, bottom_z + 0.008)

    # Bonus RC12 coffee_maker polish: whole coffee_maker (>0.065m) is NOT rejected by dual-panel OCR ambiguity guard
    rt_cm = _make_runtime(fixed_base=False)
    rt_cm.spec = dataclasses.replace(rt_cm.spec, lift_min=0.10, lift_max=1.70)
    rt_cm._cameras = {"robot0_eye_in_hand": ("base", {"mount": {"p": [4.62, -5.20, 1.20], "q": [1.0, 0.0, 0.0, 0.0]}})}
    monkeypatch.setattr(rt_cm, "_sam_client", lambda: object())
    monkeypatch.setattr(rt_cm, "_camera_pose", lambda *a, **kw: {"p": [4.62, -5.20, 1.20], "q": [1.0, 0.0, 0.0, 0.0]})
    monkeypatch.setattr(rt_cm, "_body_boxes", lambda *a, **kw: [])
    eye_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    eye_d = np.full((256, 256), 190, dtype=np.uint16)
    buf = io.BytesIO()
    np.savez_compressed(buf, camera=np.array("robot0_eye_in_hand"), rgb=eye_rgb, depth=eye_d, fovy=np.float32(60.0), header=np.array("{}"))
    monkeypatch.setattr(rt_cm.link, "rgbd", lambda cam: buf.getvalue(), raising=False)
    m_b1 = np.zeros((256, 256), dtype=bool); m_b1[160:178, 185:205] = True  # >6cm lateral from housing center
    m_b2 = np.zeros((256, 256), dtype=bool); m_b2[160:178, 70:90] = True
    monkeypatch.setattr(
        rt_cm,
        "_run_sam3_chunked",
        lambda img, req, th, **kw: [] if "START ENTER" in req else [("button", 0.65, m_b1), ("button", 0.55, m_b2)],
    )
    cm_obj = _add_obj(rt_cm, "e:cm", "coffee_maker", (4.81, -5.20, 1.15), (0.28, 0.24, 0.36), affordances=("pressable",))
    ref_cm = rt_cm._refine_panel_button_eye_in_hand(cm_obj, 4.81, -5.20, 1.235, skill="open")
    assert ref_cm is not None and ref_cm[2] < 1.20  # refined down onto button instead of rejected!


def test_ego_fix_rc15_bottom_hinged_top_rail_handle_and_open_door_guard(monkeypatch):
    """ego-fix-rc-15: bottom-hinged doors preserve top horizontal bar handle (and high fallback Z); open on doors never routes to press."""
    rt = _make_runtime(fixed_base=False)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    dw = _add_obj(rt, "e:dw", "dishwasher", (1.00, 0.0, 0.46), (0.08, 0.60, 0.72), affordances=("openable", "pullable"))
    # bottom_z = 0.10, top_z = 0.82 -> top horizontal rail handle at z=0.76
    bar = _add_obj(rt, "e:bar", "handle", (0.95, 0.0, 0.76), (0.04, 0.42, 0.04), affordances=("pullable",))
    _, _, hz_h, _, _ = rt._resolve_open_handle(dw, prefer_protrusion=True, allow_sam=False)
    assert hz_h == pytest.approx(0.76, abs=0.03)

    # Without handle child & low front point fallback (kickplate z=0.30), fallback raises above kickplate third
    rt.objects.pop("e:bar")
    monkeypatch.setattr(rt, "_select_front_point", lambda o, **kw: (0.96, 0.0, 0.30, -1.0, 0.0))
    _, _, hz_fb, _, _ = rt._resolve_open_handle(dw, prefer_protrusion=True, allow_sam=False)
    assert hz_fb >= 0.55

    # Open on cabinet door with pressable affordance NEVER routes to _execute_press
    door = _add_obj(rt, "e:cabd", "cabinet_door", (1.00, 0.0, 1.30), (0.06, 0.42, 0.50), affordances=("pressable", "openable"))
    called = {"press": 0, "impl": 0}
    monkeypatch.setattr(rt, "_execute_press", lambda *a, **kw: called.__setitem__("press", called["press"] + 1))
    monkeypatch.setattr(rt, "_run_open_close_impl", lambda *a, **kw: called.__setitem__("impl", called["impl"] + 1))
    job_d = _SkillJob(id="j_rc15", skill="open", receipt="r_rc15")
    rt._execute_open_close(job_d, "open", {"target": door.id})
    assert called["press"] == 0 and called["impl"] == 1


def test_ego_fix_rc16_2d_panel_press_stop_left_prior_multislot_slide_and_2stage_knob(monkeypatch):
    """Generalized panel 2D cross micro-sweep, EIH OCR disambiguation, symmetric multi-slot slide, 2-stage knob twist."""
    import io

    # 1) Generic pressable panel device without tight EIH lock -> 2D cross micro-sweep (+/-0.03m lat, -0.03m Z) + EIH standoff Z drop
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.60, reach_min=0.10, reach_max=0.95)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    bl = _add_obj(rt, "e:bl", "appliance", (0.65, 0.0, 1.05), (0.18, 0.18, 0.34), affordances=("pressable",))
    assert rt._has_control_panel(bl) is True
    # top_z = 1.22 -> target hz=1.18 >= top_z - 0.12 triggers EIH standoff drop <= 1.14
    lat_targets: list[tuple[float, float]] = []
    planar_zs: list[float] = []
    tcp = [0.65, 0.0, 1.10]
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda x, y, **kw: (lat_targets.append((float(x), float(y))) or True))
    monkeypatch.setattr(rt, "_move_planar_pose", lambda h, r, l, **kw: (planar_zs.append(float(l)) or tcp.__setitem__(2, float(l)) or (True, False)))
    monkeypatch.setattr(rt, "_refine_panel_button_eye_in_hand", lambda *a, **kw: None)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.1)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)
    j_bl = _SkillJob(id="j_bl", skill="open", receipt="r_bl")
    rt._execute_press(j_bl, "open", {"target": bl.id, "targetP": [0.65, 0.0, 1.18], "normal": [-1.0, 0.0]})
    assert planar_zs[0] <= 1.141  # dropped standoff Z for EIH framing
    assert any(abs(y - (-0.03)) < 1e-3 for _, y in lat_targets) and any(abs(y - 0.03) < 1e-3 for _, y in lat_targets)
    assert any(abs(z - (planar_zs[1] - 0.03)) < 1e-3 for z in planar_zs)  # -0.03m Z tap in 2D cross
    assert lat_targets[-1][1] == pytest.approx(0.0, abs=1e-3)  # re-centered laterally before -0.03m Z tap!

    # 2) EIH want_stop=True with 2 bottom-row buttons resolves STOP via visual/OCR evidence regardless of left/right layout
    rt_eih = _make_runtime(fixed_base=False)
    rt_eih.spec = dataclasses.replace(rt_eih.spec, lift_min=0.10, lift_max=1.70)
    rt_eih._cameras = {"robot0_eye_in_hand": ("base", {"mount": {"p": [5.12, -3.21, 1.47], "q": [1.0, 0.0, 0.0, 0.0]}})}
    monkeypatch.setattr(rt_eih, "_sam_client", lambda: object())
    monkeypatch.setattr(rt_eih, "_camera_pose", lambda *a, **kw: {"p": [5.12, -3.21, 1.47], "q": [1.0, 0.0, 0.0, 0.0]})
    monkeypatch.setattr(rt_eih, "_body_boxes", lambda *a, **kw: [])
    eye_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    eye_d = np.full((256, 256), 170, dtype=np.uint16)
    buf = io.BytesIO()
    np.savez_compressed(buf, camera=np.array("robot0_eye_in_hand"), rgb=eye_rgb, depth=eye_d, fovy=np.float32(60.0), header=np.array("{}"))
    monkeypatch.setattr(rt_eih.link, "rgbd", lambda cam: buf.getvalue(), raising=False)
    m_left = np.zeros((256, 256), dtype=bool); m_left[150:168, 70:90] = True
    m_right = np.zeros((256, 256), dtype=bool); m_right[150:168, 165:185] = True
    monkeypatch.setattr(
        rt_eih, "_run_sam3_chunked",
        lambda img, req, th, **kw: [] if "START ENTER" in req else [("start button", 0.72, m_right), ("stop button", 0.72, m_left)],
    )
    mw_obj = _add_obj(rt_eih, "e:mw", "microwave", (5.29, -3.21, 1.46), (0.35, 0.45, 0.30), affordances=("pressable",))
    ref_stop = rt_eih._refine_panel_button_eye_in_hand(mw_obj, 5.29, -3.21, 1.46, skill="close")
    assert ref_stop is not None and ref_stop[1] > -3.20

    # 3) Wide vertical-slide body (lat_width=0.24 >= 0.16) probes centered first (0.0), then symmetrically (-0.25*W, +0.25*W) outside casing (+0.005*nx)
    toast_body = _add_obj(rt, "e:tb", "slider", (0.65, 0.0, 1.04), (0.18, 0.24, 0.14), affordances=("pressable", "vertical_slide"))
    sl_moves: list[tuple[float, float, float]] = []
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (sl_moves.append((float(x), float(y), float(z))) or tcp.__setitem__(slice(None), [x, y, z]) or (True, False)))
    j_tb = _SkillJob(id="j_tb", skill="open", receipt="r_tb")
    hx_tb = rt._resolve_press_target(toast_body, skill="open")[0]
    rt._execute_press(j_tb, "open", {"target": toast_body.id, "targetP": [hx_tb, 0.0, 1.09], "normal": [-1.0, 0.0]})
    assert any(abs(y) < 1e-3 for _, y, _ in sl_moves)  # centered primary pass
    assert any(abs(y - 0.06) < 0.01 for _, y, _ in sl_moves)  # symmetric retry -0.25 * 0.24
    assert any(abs(y - (-0.06)) < 0.01 for _, y, _ in sl_moves)  # symmetric retry +0.25 * 0.24
    assert all(x <= hx_tb - 0.004 for x, _, _ in sl_moves) and any(abs(x - (hx_tb - 0.005)) < 1e-3 for x, _, _ in sl_moves)  # stays outside front face (+0.005*nx), never plunges inside!

    # 4) Rotary knob 2-stage twist when pass 1 < 0.55 rad and verified_k >= 0.40 rad
    rt_k = _make_runtime(fixed_base=False)
    rt_k.spec = dataclasses.replace(rt_k.spec, fixed_base=False, lift_min=0.10, lift_max=1.50, wrist_roll_max=1.8)
    knob = _add_obj(rt_k, "e:kn", "stove_knob", (0.65, 0.0, 0.90), (0.04, 0.04, 0.04), affordances=("pressable",))
    wr_state = {"wr": 0.0, "closes": 0}
    monkeypatch.setattr(rt_k, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt_k, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt_k, "_tcp_map_pos", lambda *a, **kw: np.array([0.65, 0.0, 0.90], float))
    monkeypatch.setattr(rt_k, "_hold_steps", lambda *a, **kw: 0.05)
    monkeypatch.setattr(rt_k, "_safe_post_motion_reobserve", lambda **kw: 1.0)
    monkeypatch.setattr(rt_k, "_read_proprio", lambda: {"stamp": 0.0, "odometry": dict(rt_k.odometry), "joints": {"wrist_roll": wr_state["wr"]}, "gripper": {"state": "closed", "holding": True}})

    def _k_move(x, y, z, *, wrist_roll=0.0, **kw):
        # Clamp actual achieved roll to 0.25 rad per pass so 2 passes accumulate 0.50 rad (>= 0.40 verified!)
        wr_state["wr"] = min(0.25, float(wrist_roll)) if float(wrist_roll) > 0.05 else 0.0
        return True, False

    def _k_grip(st, **kw):
        if st == "close":
            wr_state["closes"] += 1
        return {"state": st, "holding": (st == "close")}

    monkeypatch.setattr(rt_k, "_move_world_xyz", _k_move)
    monkeypatch.setattr(rt_k, "_set_gripper", _k_grip)
    j_k = _SkillJob(id="j_k2", skill="open", receipt="r_k2")
    rt_k._execute_lever_actuation(j_k, "open", {"targetP": [0.65, 0.0, 0.90], "normal": [-1.0, 0.0]}, knob.id, knob)
    assert wr_state["closes"] == 2  # 2-stage re-grasp + twist fired!
    assert j_k.state == "succeeded" and j_k.postcondition["twist_rad"] >= 0.45


def test_ego_fix_rc17_mobile_base_decoupled_yaw_stand_offsets_and_3dir_escape(monkeypatch):
    """ego-fix-rc-17: _compute_stand_base tries +-0.25 angle offsets; _drive_base decouples large yaw and runs 3-dir escape."""
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, reach_min=0.10, reach_max=0.90)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    # Support obstacle blocking entire -X ray (x in [-1.10, -0.20]), clear at +-0.25 rad angle offset
    _add_obj(rt, "e:obs", "counter", (-0.65, 0.0, 0.45), (0.90, 0.16, 0.90), affordances=("support-surface",))
    bx, by, byaw = rt._compute_stand_base(0.0, 0.0, normal_xy=(-1.0, 0.0))
    assert abs(byaw) >= 0.20  # chose non-zero fallback angle offset (+/-0.25) to clear obstacle!

    # _drive_base decouples large yaw (>0.35 rad) during translation, then rotates in place
    cmds: list[list[float]] = []
    odom_live = {"x": 0.0, "y": 0.0, "yaw": 0.0}

    def _send(cmd):
        b = cmd["base"]
        cmds.append(list(b))
        odom_live["x"], odom_live["y"], odom_live["yaw"] = float(b[0]), float(b[1]), float(b[2])
        rt.odometry = dict(odom_live)

    monkeypatch.setattr(rt, "_send_cmd", _send)
    monkeypatch.setattr(rt, "_step_clock", lambda dt=0.1: 0.0)
    monkeypatch.setattr(rt, "_read_proprio", lambda: {"stamp": 0.0, "odometry": dict(odom_live), "joints": {}, "gripper": {"state": "open", "holding": False}})
    rt.objects.clear()
    assert rt._drive_base(0.60, 0.0, 1.20, max_steps=30, avoid_obstacles=True) is True
    # First translation command kept yaw=0.0 (decoupled from gyaw=1.20), final command rotated to 1.20
    assert abs(cmds[0][2]) < 0.05 and abs(cmds[-1][2] - 1.20) < 0.05


def test_ego_fix_rc18_overhang_horizontal_front_approach_pick_and_post_pullout_check(monkeypatch):
    """ego-fix-rc-18: overhang/alcove above mobile mug triggers horizontal front-approach pick & post-pullout grasp check."""
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.60, reach_min=0.10, reach_max=0.95, wrist_pitch_max=1.45, grid_arm=None)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    _add_obj(rt, "e:cm", "coffee_machine", (0.72, 0.0, 1.15), (0.28, 0.24, 0.36), affordances=("pressable",))
    mug = _add_obj(rt, "e:mug", "mug", (0.70, 0.0, 0.96), (0.08, 0.08, 0.09), affordances=("graspable",))
    mug.on = "e:cm"

    moves: list[dict] = []
    tcp = [0.50, 0.0, 1.00]
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (moves.append({"x": x, "y": y, "z": z, "wp": kw.get("wrist_pitch", 0.0)}) or tcp.__setitem__(slice(None), [x, y, z]) or (True, False)))
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: (setattr(rt.link, "holding", st == "close") or {"state": st, "holding": st == "close"}))
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)

    job = _SkillJob(id="j_rc18", skill="pick", receipt="r_rc18")
    rt._execute_pick(job, {"target": mug.id, "dock": [0.0, 0.0], "yaw": 0.0})
    assert job.state == "succeeded"
    assert any("overhang/alcove detected" in l for l in job.log)
    assert any("overhang pull-out +0.22m" in l for l in job.log)
    assert any(m["wp"] >= 1.35 for m in moves)

    # Fixed-base tabletop pick is NOT disrupted by overhang detector
    rt_fb = _make_runtime(fixed_base=True)
    mug_fb = _add_obj(rt_fb, "e:mfb", "mug", (0.40, 0.0, 0.80), (0.08, 0.08, 0.09), affordances=("graspable",))
    _add_obj(rt_fb, "e:sh", "shelf", (0.40, 0.0, 1.00), (0.30, 0.30, 0.20), affordances=("support-surface",))
    assert rt_fb._detect_overhead_overhang(mug_fb)[0] is False


def test_ego_fix_rc19_skip_post_pick_reobs_and_fast_explore(monkeypatch):
    """ego-fix-rc-19: successful lifted pick skips redundant SAM3 re-observe; look_around exits early when >=8 objects visible."""
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.60, reach_min=0.10, reach_max=0.95, grid_arm=None)
    cup = _add_obj(rt, "e:cup", "cup", (0.65, 0.0, 0.85), (0.07, 0.07, 0.09), affordances=("graspable",))
    reobs_calls = {"n": 0}
    tcp = [0.65, 0.0, 0.85]
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (tcp.__setitem__(slice(None), [x, y, z]) or (True, False)))
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: (setattr(rt.link, "holding", st == "close") or {"state": st, "holding": st == "close"}))
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: (reobs_calls.__setitem__("n", reobs_calls["n"] + 1) or 1.0))

    job = _SkillJob(id="j_rc19p", skill="pick", receipt="r_rc19p")
    rt._execute_pick(job, {"target": cup.id, "dock": [0.0, 0.0], "yaw": 0.0})
    assert job.state == "succeeded" and job.postcondition["lifted_dz_m"] >= 0.08
    assert reobs_calls["n"] == 0  # skipped redundant post-pick SAM3 re-observe!

    # _execute_explore exits immediately without driving base when >=8 non-structural objects already visible
    for i in range(8):
        _add_obj(rt, f"e:obj{i}", "bowl", (0.8 + 0.1 * i, 0.0, 0.85), (0.10, 0.10, 0.06))
    drive_exp = {"n": 0}
    monkeypatch.setattr(rt, "_refresh_perception", lambda **kw: {"t": 1.0, "visible": [], "objects": []})
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: (drive_exp.__setitem__("n", drive_exp["n"] + 1) or True))
    j_exp = _SkillJob(id="j_rc19e", skill="look_around", receipt="r_rc19e")
    rt._execute_explore(j_exp)
    assert j_exp.state == "succeeded" and drive_exp["n"] == 0


def test_ego_fix_lb4_dynamic_negative_z_lift_floor(monkeypatch):
    """ego-fix-lb-4: fixed-base mounted arms (grid_arm=None, lift_min=0) relax lift_min down to -0.18m for below-origin surfaces."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=True, lift_min=0.0, lift_max=1.42, reach_min=0.05, reach_max=0.90, grid_arm=None
    )
    # Standard above-zero scene keeps lift_min=0.0 and rejects bogus negative targets
    _add_obj(rt, "e:hi", "bowl", (0.40, 0.0, 0.08), (0.10, 0.10, 0.06), affordances=("graspable",))
    assert rt._effective_lift_min() == pytest.approx(0.0)
    assert len(rt._check_envelope(0.35, -0.12)) > 0

    # Lowered coffee table item at z=-0.047m relaxes lift_min and passes envelope + pick grasp Z!
    pudding = _add_obj(rt, "e:pud", "box", (0.45, 0.0, -0.032), (0.06, 0.06, 0.030), affordances=("graspable",))
    assert rt._effective_lift_min() == pytest.approx(-0.067, abs=0.005)
    assert rt._check_envelope(0.35, -0.045) == []
    _, _, gz, _, _ = rt._select_grasp_pose(pudding)
    assert gz < -0.025  # descends into the object below z=0.0 rather than clamping at 0.000m!
    # Observed low drawer at z=-0.118m unlocks -0.138m; deeply negative observations clamp at -0.18m floor
    _add_obj(rt, "e:ldrw", "drawer", (0.50, 0.0, -0.08), (0.20, 0.25, 0.076), affordances=("openable",))
    assert rt._check_envelope(0.35, -0.12) == []
    _add_obj(rt, "e:deep", "table", (0.50, 0.0, -0.25), (0.40, 0.40, 0.10), affordances=("support-surface",))
    assert rt._effective_lift_min() == pytest.approx(-0.18)


def test_ego_fix_lb5_fixed_base_drawer_yaw_pull_close_normal_and_press_guard(monkeypatch):
    """ego-fix-lb-5: normal-aligned top-down drawer yaw, fast 4-wp pull, parent-cabinet close normal, no open->press on cabinet handles."""
    import math
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=True, fixed_heading=False, wrist_pitch_max=0.0, wrist_yaw_max=math.pi,
        lift_min=0.0, lift_max=1.40, reach_min=0.05, reach_max=0.90, grid_arm=None,
    )
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    drw = _add_obj(rt, "e:drw", "drawer", (0.45, 0.0, 0.12), (0.20, 0.25, 0.10), affordances=("openable",))
    # 1) Front-facing drawer (-1,0) at heading=0 -> wy=±pi/2; 90-deg rotated drawer (0,-1) at heading=0 -> wy=0!
    lin1, wy1, _, _ = rt._classify_open_posture(drw, 0.45, 0.0, 0.12, -1.0, 0.0)
    lin2, wy2, _, _ = rt._classify_open_posture(drw, 0.45, 0.0, 0.12, 0.0, -1.0)
    assert lin1 is True and abs(abs(wy1) - math.pi / 2.0) < 1e-3
    assert lin2 is True and abs(wy2) < 1e-3

    # 2) _fixed_top_pull uses 4 waypoints (<=12 steps/wp) and early-exits on stall
    move_calls: list[dict] = []
    tcp = [0.35, 0.0, 0.12]
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, **kw: (float(x), float(y)))
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (move_calls.append(dict(kw)) or (False, False)))
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: None)
    monkeypatch.setattr(rt, "_resolve_open_handle", lambda *a, **kw: (0.35, 0.0, 0.12, -1.0, 0.0))
    j_o = _SkillJob(id="j_lb5o", skill="open", receipt="r_lb5o")
    rt._execute_open_close(j_o, "open", {"target": drw.id})
    assert all(int(c.get("max_steps_per_wp", 0)) <= 12 for c in move_calls if "max_steps_per_wp" in c)
    assert any("stalled at wp 2/4; early exit" in l for l in j_o.log)

    # 3) Parent-cabinet close normal overrides sideways normal for fixed_base drawer
    _add_obj(rt, "e:cab", "cabinet", (0.60, 0.0, 0.15), (0.35, 0.40, 0.35), affordances=("openable",))
    drw.center = np.array([0.42, 0.0, 0.12], float)
    close_moves: list[tuple[float, float]] = []
    monkeypatch.setattr(rt, "_resolve_open_handle", lambda *a, **kw: (0.35, 0.0, 0.12, 0.0, 1.0))  # noisy sideways +Y!
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (close_moves.append((float(x), float(y))) or (True, False)))
    monkeypatch.setattr(rt, "_fixed_base_top_clear_approach", lambda *a, **kw: 0.25)
    monkeypatch.setattr(rt, "_fixed_base_top_clear_retract", lambda *a, **kw: None)
    j_c = _SkillJob(id="j_lb5c", skill="close", receipt="r_lb5c")
    rt._execute_open_close(j_c, "close", {"target": drw.id})
    # Corrected outward normal is (-1, 0), so push moves inward along +X (x > 0.45) with y ≈ 0 (never sideways!)
    assert any(x >= 0.45 and abs(y) <= 0.02 for x, y in close_moves)

    # 4) Small drawer handle misclassified as button on cabinet face never routes open -> _execute_press
    fake_btn = _add_obj(rt, "e:fb", "button", (0.43, 0.0, 0.12), (0.04, 0.08, 0.03), affordances=("pressable",))
    called = {"press": 0, "impl": 0}
    monkeypatch.setattr(rt, "_execute_press", lambda *a, **kw: called.__setitem__("press", called["press"] + 1))
    monkeypatch.setattr(rt, "_run_open_close_impl", lambda *a, **kw: called.__setitem__("impl", called["impl"] + 1))
    j_fb = _SkillJob(id="j_lb5fb", skill="open", receipt="r_lb5fb")
    rt._execute_open_close(j_fb, "open", {"target": fake_btn.id})
    assert called["press"] == 0 and called["impl"] == 1


def test_ego_fix_lb6_top_down_knob_wrist_yaw_and_two_way_toggle(monkeypatch):
    """ego-fix-lb-6: top-down fixed-base knob twists wrist_yaw (not wrist_roll), requires visual disp, and tries opposite tangent."""
    import math
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=True, lift_min=0.0, lift_max=1.30, reach_min=0.05, reach_max=0.90,
        wrist_pitch_max=0.0, wrist_yaw_max=math.pi, wrist_roll_max=math.pi, grid_arm=None,
    )
    knob = _add_obj(rt, "e:kn", "stove_knob", (0.45, 0.0, 0.12), (0.04, 0.04, 0.03), affordances=("pressable",))
    twist_yaws: list[float] = []
    twist_rolls: list[float] = []
    tcp = [0.35, 0.0, 0.12]
    reobs_n = {"n": 0}

    def _fake_move(x, y, z, **kw):
        tcp[:] = [float(x), float(y), float(z)]
        twist_yaws.append(float(kw.get("wrist_yaw", 0.0)))
        twist_rolls.append(float(kw.get("wrist_roll", 0.0)))
        return True, False

    def _fake_reobs(run_vlm=False):
        reobs_n["n"] += 1
        # Reobs 1 (after wrist_yaw twist): 0 disp; Reobs 2 (pass 1 toggle): 0 disp; Reobs 3 (opposite toggle): moves 2.2cm!
        if reobs_n["n"] >= 3:
            knob.center = np.array([0.45, -0.022, 0.12], float)
        return float(reobs_n["n"])

    monkeypatch.setattr(rt, "_fixed_base_top_clear_approach", lambda tx, ty, tz, cz, **kw: (tcp.__setitem__(slice(None), [tx, ty, tz]) or cz))
    monkeypatch.setattr(rt, "_move_world_xyz", _fake_move)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": st == "close"})
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.05)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", _fake_reobs)
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, arm=None: (float(x), float(y)))

    job = _SkillJob(id="j_lb6", skill="close", receipt="r_lb6")
    rt._execute_lever_actuation(job, "close", {"targetP": [0.45, 0.0, 0.12], "normal": [-1.0, 0.0]}, knob.id, knob)
    assert max(abs(w) for w in twist_yaws) >= 1.0  # twisted wrist_yaw (_rz)!
    assert max(abs(r) for r in twist_rolls) < 1e-3  # did NOT tilt wrist_roll (_rx)!
    assert any("opposite horizontal toggle sweep fallback" in l for l in job.log)
    assert job.state == "succeeded" and job.postcondition["verified"] is True


def test_ego_fix_lb7_closed_vessel_body_grasp_and_shallow_pan_cluster_z():
    """ego-fix-lb-7: tall closed vessel (>=10cm, no verified cavity) uses body grasp; shallow pan with raised handle uses local rim Z."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, lift_min=0.0, lift_max=1.30, reach_min=0.05, reach_max=0.90, grid_arm=None)
    # 1) Tall closed moka pot (height=0.14m, interior_z=None, tagged container) -> use_rim=False (body grasp, not lid rim!)
    moka = _add_obj(rt, "e:moka", "pot", (0.45, 0.0, 0.07), (0.095, 0.095, 0.14), affordances=("graspable", "container"))
    moka.interior_z = None
    _, _, gz_m, _, is_rim_m = rt._select_grasp_pose(moka)
    assert is_rim_m is False and 0.04 <= gz_m <= 0.10

    # 2) Shallow frying pan (bowl rim z=0.05, raised handle tip z=0.12) -> rim grasp lands on bowl rim (~0.03-0.05m), not 0.10m air!
    xs = np.linspace(0.35, 0.55, 10)
    ys = np.linspace(-0.10, 0.10, 10)
    gx, gy = np.meshgrid(xs, ys)
    r_pan = np.hypot(gx - 0.45, gy)
    rim_mask = (r_pan >= 0.07) & (r_pan <= 0.10)
    bowl_pts = np.column_stack([gx[rim_mask], gy[rim_mask], np.full(int(rim_mask.sum()), 0.050)])
    # Add 5 raised handle tip points sticking up to z=0.12m on the far side (+X)
    handle_pts = np.column_stack([np.linspace(0.56, 0.65, 5), np.zeros(5), np.linspace(0.08, 0.12, 5)])
    pan_pts = np.vstack([bowl_pts, handle_pts])
    pan = _add_obj(rt, "e:pan", "pan", (0.47, 0.0, 0.05), (0.30, 0.20, 0.12), affordances=("graspable", "container"))
    pan.points = pan_pts
    pan.bottom_z = 0.0
    pan.top_z = 0.12
    pan.rim_z = None
    pan.interior_z = 0.005
    _, _, gz_p, _, is_rim_p = rt._select_grasp_pose(pan)
    assert is_rim_p is True and gz_p <= 0.055


def test_ego_fix_lb8_container_60pct_clamp_undershelf_place_and_library_rule():
    """ego-fix-lb-8: container auto-offset clamped <=60% half-extent; under-shelf at=[x,y,z] gets frontNormal; library rule drops ego_capture_cameras."""
    from steward_rsi.world_icl.library import WorkflowCard, WorkflowStage
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, lift_min=0.0, lift_max=1.40, reach_min=0.05, reach_max=0.90, grid_arm=None)

    # 1) Wide tray (0.44 x 0.30 -> half-extents 0.22, 0.15): occupied auto-offset must stay strictly <= 60% of half-extent!
    tray = _add_obj(rt, "e:tray", "tray", (0.45, 0.0, 0.02), (0.44, 0.30, 0.04), affordances=("container", "support-surface"))
    _add_obj(rt, "e:occ", "butter", (0.45, 0.0, 0.04), (0.08, 0.08, 0.04), affordances=("graspable",))
    nx_s, ny_s, shifted = rt._find_unoccupied_interior_spot(tray, 0.45, 0.0, np.array([0.07, 0.07, 0.04]))
    assert shifted is True
    assert abs(nx_s - 0.45) <= 0.60 * 0.22 + 1e-4
    assert abs(ny_s - 0.0) <= 0.60 * 0.15 + 1e-4

    # 2) Under-shelf explicit place(at=[x,y,z]) below shelf.top_z sets frontNormal & low approachLift
    rt.link.holding = True
    rt.held_id = "e:book"
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    _add_obj(rt, "e:book", "book", (0.20, 0.0, 0.20), (0.14, 0.10, 0.03), affordances=("graspable",))
    _add_obj(rt, "e:sh", "shelf", (0.50, 0.0, 0.20), (0.28, 0.36, 0.30), affordances=("support-surface",))
    # shelf top_z=0.35, bottom_z=0.05 -> placing at z=0.12 is under the shelf roof!
    pred = rt.predict("place", {"at": [0.50, 0.0, 0.12]})
    assert pred["feasible"] is True
    assert pred["plan"].get("underShelf") is True
    assert pred["plan"].get("frontNormal") is not None
    assert pred["plan"]["approachLift"] <= 0.325  # stays below shelf top_z=0.35!

    # 3) library.py compact rule no longer tells agent to call ego_capture_cameras()
    card = WorkflowCard(
        card_id="test_card",
        action_verbs=["pick", "place"],
        object_roles=["graspable", "support"],
        embodiment_tags=["tabletop"],
        stages=[WorkflowStage(goal="pick object", arm_policy="closer_free_arm", action_family="pick", postcondition="holding=true")],
    )
    compact = card.render_compact_block()
    assert "ego_capture_cameras()" not in compact and "rules:" not in compact
    compact_rules = card.render_compact_block(include_rules=True)
    assert "ego_capture_cameras()" not in compact_rules and "ego_inspect(" in compact_rules


def test_ego_fix_mw16_full_throw_lever_jitter_gate_and_grasp_lift(monkeypatch):
    """ego-fix-mw-16: 0.22m full-throw sweep, 0.024m jitter gate, 0.25 horizon guard, and Pass-3 +Z grasp-lift (0.155m)."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=True, lift_min=0.01, lift_max=0.45, reach_min=0.05, reach_max=0.90,
        wrist_pitch_max=0.0, wrist_roll_max=0.0, wrist_yaw_max=0.0, grid_arm=None,
    )
    rt._episode_horizon_steps = 500
    rt._episode_step_count = 340  # 32% remaining (>= 0.25, < 0.45!)
    lev = _add_obj(rt, "e:lv", "lever", (0.05, 0.35, 0.14), (0.06, 0.06, 0.06), affordances=("pressable",))
    xs_seen: list[float] = []
    zs_seen: list[float] = []
    grips_seen: list[str] = []
    tcp = [0.05, 0.25, 0.14]
    reobs_n = {"n": 0}

    def _move(x, y, z, **kw):
        tcp[:] = [float(x), float(y), float(z)]
        xs_seen.append(float(x))
        zs_seen.append(float(z))
        return True, False

    def _reobs(run_vlm=False):
        reobs_n["n"] += 1
        # Pass 1 (+t): 1.4cm SAM3 jitter (< 0.024m!) must NOT abort before Pass 2 & Pass 3!
        if reobs_n["n"] == 1:
            lev.center = np.array([0.064, 0.35, 0.14], float)
        elif reobs_n["n"] >= 3:
            lev.center = np.array([0.05, 0.35, 0.22], float)
        return float(reobs_n["n"])

    monkeypatch.setattr(rt, "_move_world_xyz", _move)
    monkeypatch.setattr(rt, "_fixed_base_top_clear_approach", lambda tx, ty, tz, cz, **kw: (tcp.__setitem__(slice(None), [tx, ty, tz]) or cz))
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: (grips_seen.append(st) or {"state": st, "holding": False}))
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.05)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", _reobs)
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, arm=None: (float(x), float(y)))

    job = _SkillJob(id="j_mw16", skill="open", receipt="r_mw16")
    rt._execute_lever_actuation(job, "open", {"targetP": [0.05, 0.35, 0.14], "normal": [0.0, -1.0]}, lev.id, lev)
    assert job.state == "succeeded"
    assert max(xs_seen) >= 0.05 + 0.180  # swept full +0.185m throw!
    assert any("opposite-tangent fallback" in l for l in job.log)
    assert any("vertical-tilt fallback (+Z)" in l for l in job.log)
    assert max(zs_seen) >= 0.265  # Pass 3 +Z lifted 0.155m from vz_start=0.115 -> 0.270!
    assert "open" in grips_seen and "close" in grips_seen  # opened & closed around handle for Pass 3 +Z lift


def test_ego_fix_mw17_mw18_mw19_flat_ring_thin_att1_and_3dof_door_lever(monkeypatch):
    """ego-fix-mw-17/18/19: flat ring ignores container tag; thin low obj gets low-Z + +1cm ray shift on att1; compact 3-DOF door_handle routes to lever."""
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=True, lift_min=0.005, lift_max=0.45, reach_min=0.05, reach_max=0.90,
        wrist_pitch_max=0.0, wrist_roll_max=0.0, wrist_yaw_max=0.0, grid_arm=None,
    )
    rt._cameras = {"front": ("base", {"mount": {"p": [0.0, -0.50, 0.50], "q": [1.0, 0.0, 0.0, 0.0]}})}
    rt._primary_camera = "front"
    monkeypatch.setattr(rt, "_camera_pose", lambda *a, **kw: {"p": [0.0, -0.50, 0.50], "q": [1.0, 0.0, 0.0, 0.0]})

    # 1) mw-17: 3.3cm hollow ring tagged as 'bowl' + 'container' still gets flat-ring low gz (~0.008m) & att-2 ray shift!
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    ring_pts = np.column_stack([0.10 + 0.055 * np.cos(ang), 0.20 + 0.055 * np.sin(ang), np.full(32, 0.030)])
    ring = _add_obj(rt, "e:ring", "bowl", (0.10, 0.20, 0.016), (0.11, 0.11, 0.033), affordances=("graspable", "container"))
    ring.points = ring_pts
    ring.bottom_z = 0.000
    ring.top_z = 0.033
    ring.interior_z = 0.000
    _, _, gz_r, _, is_rim_r = rt._select_grasp_pose(ring)
    assert is_rim_r is True and gz_r <= 0.012

    # 2) mw-18: thin low object (span_z=0.030, bottom_z=0.002, short_xy=0.030) gets low gz (~0.010) AND +0.010m ray shift on att 1!
    puck = _add_obj(rt, "e:puck", "peg", (0.0, 0.20, 0.017), (0.030, 0.030, 0.030), affordances=("graspable",))
    _, _, gz_pk, _, _ = rt._select_grasp_pose(puck)
    assert gz_pk == pytest.approx(0.010, abs=0.002)
    desc_p: list[tuple[float, float, float]] = []
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (desc_p.append((float(x), float(y), float(z))) if kw.get("contact_stop_z") is not None else None) or (True, False))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: (setattr(rt.link, "holding", st == "close") or {"state": st, "holding": st == "close"}))
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, arm=None: (float(x), float(y)))
    j_pk = _SkillJob(id="j_mw18", skill="pick", receipt="r_mw18")
    rt._execute_pick(j_pk, {"target": puck.id})
    assert desc_p and desc_p[0][1] == pytest.approx(0.210, abs=0.003)  # +0.010m along +Y camera ray on attempt 1!
    assert desc_p[0][2] == pytest.approx(0.010, abs=0.003)

    # 3) mw-19: compact door_handle (<=0.16m, min<=0.05m) on fixed-base 3-DOF arm routes to lever (unless next to >0.35m door)
    dh = _add_obj(rt, "e:dh", "door_handle", (0.10, 0.30, 0.14), (0.08, 0.03, 0.03), affordances=("pullable",))
    assert rt._is_compact_3dof_door_lever(dh) is True
    _add_obj(rt, "e:bigdoor", "cabinet_door", (0.10, 0.35, 0.30), (0.45, 0.06, 0.60), affordances=("openable",))
    assert rt._is_compact_3dof_door_lever(dh) is False


def _make_dual_rt() -> UniversalEgoRuntime:
    rt = _make_runtime(fixed_base=True)
    rt.is_dual_arm = True
    rt.arm_mounts = {"left": (0.0, 0.30, 0.74), "right": (0.0, -0.30, 0.74)}
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=True, is_dual_arm=True, lift_min=0.405, lift_max=1.40,
        reach_min=0.05, reach_max=0.95, jaw_opening=0.08, wrist_yaw_max=np.pi, grid_arm=None,
    )
    return rt


def test_ego_fix_rt9_table_relative_floor_pad_place_retract_yaw_and_open_settle(monkeypatch):
    """ego-fix-rt-9: elevated-table floor guard, minor-axis >=0.045m, flat-pad grasp_dz/pick_wy, retract preserves wy, open settle."""
    rt = _make_dual_rt()
    # 1) Elevated tabletop (z=0.74m, lift_min=0.405m): floor guard prevents ramming into table & aligns minor axis for 0.06m object
    _add_obj(rt, "e:tbl", "table", (0.40, 0.0, 0.72), (0.80, 0.90, 0.04), affordances=("support-surface",))
    stapler = _add_obj(rt, "e:st", "stapler", (0.42, 0.15, 0.752), (0.065, 0.025, 0.024), affordances=("graspable",))
    stapler.yaw = 0.7
    _, _, gz_s, wy_s, _ = rt._select_grasp_pose(stapler, arm="left")
    assert 0.745 <= gz_s <= float(stapler.center[2])  # table-relative floor active (tbl_z+0.006) without rising above center_z!
    assert abs(wy_s) > 0.15  # eff_long=0.065 >= 0.045 aligns jaws across minor axis!
    # Tiny low mouse (center_z=0.746) keeps floor_z <= center_z - 0.003 (never floats above object!)
    mouse = _add_obj(rt, "e:ms", "mouse", (0.42, -0.10, 0.746), (0.07, 0.04, 0.012), affordances=("graspable",))
    _, fl_ms = rt._dual_arm_tabletop_floor_z(mouse)
    assert fl_ms is not None and fl_ms <= float(mouse.center[2]) - 0.0029
    # Rectangular container auto-offset prefers wider Y axis over narrow X rim and enforces min_sep >= 0.065m!
    box_w = _add_obj(rt, "e:bw", "plastic_box", (0.45, 0.0, 0.78), (0.16, 0.34, 0.08), affordances=("container", "support-surface"))
    _add_obj(rt, "e:c1", "can", (0.45, 0.0, 0.79), (0.04, 0.04, 0.08), affordances=("graspable",))
    ox_w, oy_w, sh_w = rt._find_unoccupied_interior_spot(box_w, 0.45, 0.0, np.array([0.04, 0.04, 0.08]))
    assert sh_w is True and abs(oy_w - 0.0) > abs(ox_w - 0.45)  # offset along wider Y axis!
    assert math.hypot(ox_w - 0.45, oy_w - 0.0) >= 0.065 - 1e-4  # min_sep >= 0.065m even for thin depth estimates!
    rt.objects.pop("e:bw"); rt.objects.pop("e:c1"); rt.objects.pop("e:ms")
    # Fixed-base dual-arm open gets >=95.0s sim-clock budget
    _, open_sim_s = rt._skill_budget_limits("open")
    assert open_sim_s >= 95.0

    # 2) Flat-pad place uses stored held_grasp_dz (defaulting yaw=0.0 canonically unless explicit yaw given), and retract preserves wy
    rt._set_arm_held("left", stapler.id, None, grasp_dz=0.016, pick_wy=0.62)
    rt.gripper_states["left"] = {"state": "closed", "holding": True}
    pad = _add_obj(rt, "e:pad", "pad", (0.45, 0.10, 0.744), (0.14, 0.14, 0.008), affordances=("support-surface",))
    pred_def = rt.predict("place", {"on": pad.id, "arm": "left"})
    assert pred_def["feasible"] is True
    assert pred_def["plan"]["spot"][2] == pytest.approx(pad.top_z + 0.016 + 0.004, abs=0.004)
    assert pred_def["plan"]["wristYaw"] == pytest.approx(0.0, abs=1e-4)  # canonical 0.0 when yaw omitted
    pred = rt.predict("place", {"on": pad.id, "arm": "left", "yaw": 0.62})
    assert pred["feasible"] is True and pred["plan"]["wristYaw"] == pytest.approx(0.62, abs=0.005)

    retract_wys: list[float] = []
    tcp = [0.45, 0.10, 0.85]
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (retract_wys.append(float(kw.get("wrist_yaw", 0.0))) or tcp.__setitem__(slice(None), [x, y, z]) or (True, False)))
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: frozenset())
    j_p = _SkillJob(id="j_rt9", skill="place", receipt="r_rt9")
    rt._execute_place(j_p, pred["plan"])
    assert retract_wys and retract_wys[-1] == pytest.approx(0.62, abs=0.005)  # retract preserves wy!

    # 3) _set_gripper("open") steps clock >=3 ticks until openingM >= 0.70 * jaw_opening
    rt_g = _make_dual_rt()
    rt_g._dual_grip_mode = "gripper_link"
    ticks = {"n": 0}
    monkeypatch.setattr(rt_g, "_send_cmd", lambda cmd: {"ok": True})
    monkeypatch.setattr(rt_g, "_step_clock", lambda dt: ticks.__setitem__("n", ticks["n"] + 1))
    monkeypatch.setattr(rt_g, "_read_proprio", lambda: {
        "stamp": float(ticks["n"]) * 0.05,
        "odometry": rt_g.odometry,
        "joints": {},
        "grippers": {"fl_link6": {"state": "open", "holding": False, "openingM": 0.02 + 0.02 * ticks["n"]}},
    })
    rt_g._set_gripper("open", arm="left")
    assert ticks["n"] >= 3


def test_ego_fix_rt10_native_synchronized_bimanual_pick_and_place(monkeypatch):
    """ego-fix-rt-10: arm='both' & wide tabletop auto-detect bimanualLift, opposing L/R grasps, merged lockstep commands."""
    from steward.ego.universal_runtime import _normalize_arm_name
    assert _normalize_arm_name("both") == "both"
    assert _normalize_arm_name("bimanual") == "both"

    rt = _make_dual_rt()
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, lift_min=0.40, lift_max=1.30, reach_min=0.05, reach_max=0.95, grid_arm=None)
    rt._dual_arm_cmd_mode = "joints_map"
    rt._dual_grip_mode = "gripper_link"
    rt.arm_joints = {"left": ("fl_j1",), "right": ("fr_j1",)}
    rt.arm_grippers = {"left": "fl_link6", "right": "fr_link6"}
    # Wide two-handled pot (span=0.30m >= 0.22m, short=0.22m >= 0.14m) auto-triggers bimanualLift!
    pot = _add_obj(rt, "e:pot", "pot", (0.42, 0.0, 0.80), (0.22, 0.30, 0.12), affordances=("graspable", "container"))
    pred = rt.predict("pick", {"target": pot.id})
    assert pred["feasible"] is True and pred["plan"].get("bimanualLift") is True and pred["plan"]["arm"] == "both"
    assert pred["plan"]["leftTargetP"][1] > 0.05 and pred["plan"]["rightTargetP"][1] < -0.05
    assert pred["plan"]["leftTargetP"][2] == pytest.approx(pred["plan"]["rightTargetP"][2], abs=1e-4)

    cmds_sent: list[dict] = []
    pos_l, pos_r = [0.42, 0.15, 0.90], [0.42, -0.15, 0.90]
    closed = {"v": False}

    def _fake_solve(side, wp, *a):
        if side == "left":
            pos_l[:] = [float(wp[0]), float(wp[1]), float(wp[2])]
            return {"fl_j1": round(float(wp[2]), 3)}
        pos_r[:] = [float(wp[0]), float(wp[1]), float(wp[2])]
        return {"fr_j1": round(float(wp[2]), 3)}

    def _fake_send(cmd):
        cmds_sent.append(cmd)
        if "gripper" in cmd and isinstance(cmd["gripper"], dict):
            closed["v"] = all(v == "close" for v in cmd["gripper"].values())
        return {"ok": True}

    monkeypatch.setattr(rt, "_solve_dual_arm_joints", _fake_solve)
    monkeypatch.setattr(rt, "_send_cmd", _fake_send)
    monkeypatch.setattr(rt, "_step_clock", lambda dt: None)
    monkeypatch.setattr(rt, "_read_proprio", lambda: {
        "stamp": 1.0, "odometry": rt.odometry, "joints": {},
        "grippers": {
            "fl_link6": {"state": "closed" if closed["v"] else "open", "holding": closed["v"], "openingM": 0.01 if closed["v"] else 0.07},
            "fr_link6": {"state": "closed" if closed["v"] else "open", "holding": closed["v"], "openingM": 0.01 if closed["v"] else 0.07},
        },
    })
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda hdr=None, arm=None: np.array(pos_l if arm == "left" else pos_r, float))

    j_pick = _SkillJob(id="j_rt10_p", skill="pick", receipt="r_rt10_p")
    rt._execute_pick(j_pick, pred["plan"])
    assert j_pick.state == "succeeded" and j_pick.postcondition.get("bimanual") is True
    assert rt.holding_left == pot.id and rt.holding_right == pot.id
    # Merged joint & gripper commands contain BOTH arms in the same payload!
    assert any("joints" in c and "fl_j1" in c["joints"] and "fr_j1" in c["joints"] for c in cmds_sent)
    assert any("gripper" in c and "fl_link6" in c["gripper"] and "fr_link6" in c["gripper"] for c in cmds_sent)

    # Lockstep bimanual place releases both arms cleanly
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: frozenset())
    pred_pl = rt.predict("place", {"at": [0.46, 0.0, 0.80]})
    assert pred_pl["feasible"] is True and pred_pl["plan"].get("bimanualPlace") is True
    j_pl = _SkillJob(id="j_rt10_pl", skill="place", receipt="r_rt10_pl")
    rt._execute_place(j_pl, pred_pl["plan"])
    assert j_pl.state == "succeeded" and rt.holding_left is None and rt.holding_right is None


def test_ego_fix_rt11_fixed_dual_arm_clamshell_lid_and_hinged_door_arcs(monkeypatch):
    """ego-fix-rt-11: fixed-base dual-arm open runs UP-and-BACK clamshell lid arc (with Z-disp verify) and side-hinged door arc."""
    rt = _make_dual_rt()
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, lift_min=0.40, lift_max=1.40, reach_min=0.05, reach_max=0.95, grid_arm=None)

    # 1) Clamshell / top-hinged lid (laptop-like: size_z=0.04 <= 0.24, max_xy=0.30 >= 1.25*0.04) -> UP-and-BACK arc + Z-disp verify!
    laptop = _add_obj(rt, "e:lap", "laptop", (0.45, 0.0, 0.76), (0.24, 0.30, 0.04), affordances=("openable",))
    zs_lid: list[float] = []
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, **kw: (float(x), float(y)))
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (zs_lid.append(float(z)) or (True, False)))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": st == "close"})
    monkeypatch.setattr(rt, "_resolve_open_handle", lambda *a, **kw: (0.33, 0.0, 0.78, -1.0, 0.0))

    def _reobs_lid(run_vlm=False, **kw):
        # Lid flipped upward: top_z rose +0.20m even though XY center barely shifted!
        laptop.top_z = 0.98
        laptop.points = np.array([[0.45, 0.0, 0.76], [0.45, 0.0, 0.98], [0.46, 0.05, 0.95], [0.46, -0.05, 0.95], [0.44, 0.05, 0.92], [0.44, -0.05, 0.92]])
        return 1.0

    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", _reobs_lid)
    j_lap = _SkillJob(id="j_rt11_c", skill="open", receipt="r_rt11_c")
    rt._execute_open_close(j_lap, "open", {"target": laptop.id, "arm": "left"})
    assert j_lap.state == "succeeded"
    assert any("clamshell lid arc" in l for l in j_lap.log)
    assert max(zs_lid) >= 0.90  # swept UP along circular arc!

    # 2) Vertical side-hinged door (size_z=0.28 >= 0.16, max_xy=0.30 < 1.25*0.28) -> pitched side-hinged arc + opposite-hinge retry!
    mw = _add_obj(rt, "e:mw", "microwave", (0.50, 0.0, 0.88), (0.28, 0.30, 0.28), affordances=("openable",))
    wps_door: list[float] = []
    reobs_d = {"n": 0}
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (wps_door.append(float(kw.get("wrist_pitch", 0.0))) or (True, False)))

    def _reobs_door(run_vlm=False, **kw):
        reobs_d["n"] += 1
        if reobs_d["n"] >= 2:
            mw.center = np.array([0.40, 0.08, 0.88], float)
        return float(reobs_d["n"])

    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", _reobs_door)
    j_mw = _SkillJob(id="j_rt11_d", skill="open", receipt="r_rt11_d")
    rt._execute_open_close(j_mw, "open", {"target": mw.id, "arm": "left"})
    assert j_mw.state == "succeeded"
    assert any("side-hinged door arc" in l for l in j_mw.log)
    assert any("opposite-hinge door arc" in l for l in j_mw.log)
    assert max(wps_door) >= 0.70  # pitched-forward approach


def test_ego_fix_rt12_spatial_relations_at_parity_and_vertical_peg_place(monkeypatch):
    """ego-fix-rt-12: left_of/right_of/beside in predict('place') & _referent_rank, place(at=...) parity, vertical stand peg placement."""
    rt = _make_dual_rt()
    rt.spec = dataclasses.replace(rt.spec, fixed_base=True, lift_min=0.40, lift_max=1.40, reach_min=0.05, reach_max=0.95, grid_arm=None)
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    _add_obj(rt, "e:tbl", "table", (0.45, 0.0, 0.72), (0.80, 0.90, 0.04), affordances=("support-surface",))
    anchor = _add_obj(rt, "e:anc", "block", (0.45, 0.0, 0.76), (0.06, 0.06, 0.04), affordances=("graspable",))
    left_peer = _add_obj(rt, "e:lp", "block", (0.45, 0.14, 0.76), (0.06, 0.06, 0.04), affordances=("graspable",))
    right_peer = _add_obj(rt, "e:rp", "block", (0.45, -0.14, 0.76), (0.06, 0.06, 0.04), affordances=("graspable",))

    # 1) _referent_rank supports left_of / right_of
    lid, lamb = UniversalEgoRuntime._referent_rank([anchor, left_peer, right_peer], "left_of", [anchor.id])
    rid, ramb = UniversalEgoRuntime._referent_rank([anchor, left_peer, right_peer], "right_of", [anchor.id])
    assert lid == left_peer.id and not lamb
    assert rid == right_peer.id and not ramb

    # 2) predict('place', on=anchor, relation='right_of') places at tabletop Z to the right (-Y) of anchor, not stacked on top!
    held_b = _add_obj(rt, "e:hb", "block", (0.30, 0.10, 0.90), (0.05, 0.05, 0.04), affordances=("graspable",))
    rt._set_arm_held("left", held_b.id, (0.03, 0.0), grasp_dz=0.020, pick_wy=0.40)
    rt.gripper_states["left"] = {"state": "closed", "holding": True}
    rt.objects.pop("e:rp")
    p_rel = rt.predict("place", {"on": anchor.id, "relation": "right_of", "arm": "left"})
    assert p_rel["feasible"] is True
    assert p_rel["plan"]["support"] is None and p_rel["plan"]["relation"] == "right_of"
    assert p_rel["plan"]["spot"][1] < -0.06  # placed to the right (-Y) of anchor
    assert p_rel["plan"]["spot"][2] == pytest.approx(0.764, abs=0.008)  # at tabletop Z, not stacked!

    # 3) place(at=...) forwards explicit yaw/roll/flip + held_grasp_local XY comp
    p_at = rt.predict("place", {"at": [0.45, 0.10, 0.78], "yaw": 0.40, "flip": True, "arm": "left"})
    assert p_at["feasible"] is True
    assert p_at["plan"]["wristYaw"] == pytest.approx(0.40, abs=0.005)
    assert p_at["plan"]["roll"] == pytest.approx(np.pi, abs=0.01)
    assert p_at["plan"]["gripSpot"][:2] != p_at["plan"]["objectSpot"][:2]  # applied held_grasp_local XY comp!

    # 4) Vertical stand with protruding upper-half lateral peg -> detects pegPlace & executes lateral peg slide
    trunk_pts = np.column_stack([
        np.full(12, 0.48) + np.linspace(-0.01, 0.01, 12),
        np.zeros(12),
        np.linspace(0.74, 0.96, 12),
    ])
    peg_pts = np.column_stack([
        np.full(8, 0.48),
        np.linspace(0.05, 0.10, 8),
        np.full(8, 0.92),
    ])
    stand = _add_obj(rt, "e:rack", "mug_tree", (0.48, 0.02, 0.85), (0.08, 0.12, 0.22), affordances=("support-surface",))
    stand.points = np.vstack([trunk_pts, peg_pts])
    stand.bottom_z = 0.74
    stand.top_z = 0.96
    p_peg = rt.predict("place", {"on": stand.id, "arm": "left"})
    assert p_peg["feasible"] is True and isinstance(p_peg["plan"].get("pegPlace"), dict)
    assert p_peg["plan"]["pegPlace"]["tip"][1] >= 0.05
    assert p_peg["plan"]["pegPlace"]["dir"][1] > 0.8

    peg_moves: list[tuple[float, float, float]] = []
    monkeypatch.setattr(rt, "_clamp_xy_to_reach", lambda x, y, **kw: (float(x), float(y)))
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (peg_moves.append((float(x), float(y), float(z))) or (True, False)))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)
    j_peg = _SkillJob(id="j_rt12_peg", skill="place", receipt="r_rt12_peg")
    rt._execute_place(j_peg, p_peg["plan"])
    assert j_peg.state == "succeeded" and j_peg.postcondition.get("pegPlace") is True
    assert peg_moves[0][1] > peg_moves[1][1]  # slid outer-to-inner onto peg!


def test_ego_fix_rc20_mobile_wall_clock_budget_fast_reobs_and_knob_full_turn(monkeypatch):
    """ego-fix-rc-20: mobile hard wall-clock budget in _step_clock, <=12s single-cam target reobserve, and 1.15 rad Stage-2 knob trigger."""
    import time
    from steward.ego.universal_runtime import _SkillBudgetExceeded

    # 1) Hard mobile wall-clock ceiling (240s open / 210s others) triggers _SkillBudgetExceeded cleanly in _step_clock
    rt = _make_runtime(fixed_base=False)
    rt._skill_budget_active = True
    rt._skill_wall_limit_s = 210.0
    rt._skill_wall_t0 = time.monotonic() - 215.0
    rt._skill_phase = "close"
    with pytest.raises(_SkillBudgetExceeded, match="wall-clock ceiling"):
        rt._step_clock(0.05)

    # 2) Mobile target re-observe uses single primary non-wrist camera and caps deadline <= 12s
    rt._skill_budget_active = False
    rt._skill_wall_limit_s = 0.0
    rt._cameras = {"agentview_left": {}, "agentview_right": {}, "robot0_eye_in_hand": {}}
    rt._primary_camera = "agentview_left"
    kn = _add_obj(rt, "e:kn", "stove_knob", (0.70, 0.0, 0.90), (0.04, 0.04, 0.04), affordances=("pressable",))
    kn.camera = "robot0_eye_in_hand"  # wrist cam ignored -> falls back to single primary non-wrist cam!
    sc_prompts, sc_cams = rt._build_reobserve_scope([kn.id])
    assert sc_cams == ["agentview_left"]
    deadlines: list[float] = []
    monkeypatch.setattr(rt.link, "sensors", lambda **kw: {"stamp": 1.0}, raising=False)
    monkeypatch.setattr(
        rt, "_refresh_perception",
        lambda **kw: (deadlines.append(float(kw["live_deadline"]) - time.monotonic()) or {"t": 1.0}),
    )
    rt._reobserve_after_motion(run_vlm=False, target_ids=[kn.id])
    assert deadlines and deadlines[0] <= 12.5

    # 3) Mobile rotary knob triggers Stage-2 re-grasp + twist when Stage-1 twist is 0.61 rad (< 1.15 rad!)
    rt.spec = dataclasses.replace(rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.60, reach_min=0.05, reach_max=0.95, wrist_roll_max=1.5, grid_arm=None)
    tcp = [0.70, 0.0, 0.90]
    grip_closes = {"n": 0}
    cur_wr = {"v": 0.0}
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_should_skip_post_dock_reobserve", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.05)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)

    def _move_knob(x, y, z, **kw):
        # Simulate mechanical stop at +0.61 rad on each stage (so Stage 1 alone = 0.61 < 1.15 -> triggers Stage 2 -> ~1.22 rad!)
        wr_cmd = float(kw.get("wrist_roll", 0.0))
        cur_wr["v"] = min(0.61, max(-0.61, wr_cmd))
        tcp[:] = [float(x), float(y), float(z)]
        return True, False

    def _grip_knob(st, **kw):
        if st == "close":
            grip_closes["n"] += 1
        return {"state": st, "holding": st == "close"}

    monkeypatch.setattr(rt, "_move_world_xyz", _move_knob)
    monkeypatch.setattr(rt, "_set_gripper", _grip_knob)
    monkeypatch.setattr(rt, "_read_proprio", lambda: {"stamp": 1.0, "odometry": rt.odometry, "joints": {"wrist_roll": cur_wr["v"]}, "gripper": {"state": "closed", "holding": True}})
    j_kn = _SkillJob(id="j_rc20_kn", skill="open", receipt="r_rc20_kn")
    rt._execute_lever_actuation(j_kn, "open", {"targetP": [0.70, 0.0, 0.90], "normal": [-1.0, 0.0]}, kn.id, kn)
    assert grip_closes["n"] == 2  # Stage 2 fired after 0.61 rad Stage 1!
    assert abs(float(j_kn.postcondition["twist_rad"])) >= 1.15
    assert j_kn.state == "succeeded"


def test_ego_fix_rc21_hinged_door_handle_engagement_and_orientation(monkeypatch):
    """ego-fix-rc-21: handle orientation propagates to posture; mobile hinged open seats deeper & retries deeper."""
    class _StubGridArm:
        axes = {"reach": np.array([0.4, 0.8]), "lift": np.array([0.5, 1.5]), "pitch": np.array([-1.45, 0.0, 1.45])}
        def reachable(self, lift, reach, wrist_yaw=0.0, wrist_roll=0.0, wrist_pitch=0.0):
            return True

    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=False, lift_min=0.40, lift_max=1.60, reach_min=0.10, reach_max=0.95,
        wrist_pitch_max=1.45, wrist_roll_max=math.pi, wrist_yaw_max=math.pi, grid_arm=_StubGridArm(),
    )
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    # 1) Resolved horizontal handle bar on a microwave/toaster-style door aligns vertical jaw pinch (wr=-pi/2)
    door = _add_obj(rt, "e:door", "microwave", (0.75, 0.0, 1.05), (0.30, 0.42, 0.28), affordances=("openable",))
    door.front_normal = (-1.0, 0.0)
    hbar = _add_obj(rt, "e:hbar", "handle", (0.58, 0.0, 1.12), (0.03, 0.22, 0.025), affordances=("pullable",))
    hbar.on = door.id
    hx, hy, hz, nx, ny = rt._resolve_open_handle(door, prefer_protrusion=True, allow_sam=False)
    assert rt._resolved_handle_orient.get(door.id) == "horiz"
    is_lin, wy_h, wp_h, wr_h = rt._classify_open_posture(door, hx, hy, hz, nx, ny)
    assert is_lin is False
    assert abs(wr_h) > 1.0  # jaws open vertically perpendicular to horizontal handle bar

    # 2) Vertical handle bar aligns horizontal jaw pinch (abs(wp) > 1.0, wr == 0)
    rt.objects.pop(hbar.id)
    vbar = _add_obj(rt, "e:vbar", "handle", (0.58, 0.14, 1.05), (0.03, 0.025, 0.18), affordances=("pullable",))
    vbar.on = door.id
    hx2, hy2, hz2, nx2, ny2 = rt._resolve_open_handle(door, prefer_protrusion=True, allow_sam=False)
    assert rt._resolved_handle_orient.get(door.id) == "vert"
    _, _, wp_v, wr_v = rt._classify_open_posture(door, hx2, hy2, hz2, nx2, ny2)
    assert abs(wp_v) > 1.0 and abs(wr_v) < 0.1

    # 3) Mobile hinged door open seats +0.015m deeper (reach_at + 0.033) and retries +0.020m deeper on holding=False
    rt.objects.pop(vbar.id)
    rt.objects[hbar.id] = hbar
    rt._resolved_handle_orient[door.id] = "horiz"
    planar_calls: list[tuple[float, float, float]] = []
    close_n = {"n": 0}
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_should_skip_post_dock_reobserve", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)
    monkeypatch.setattr(rt, "_reobserve_after_motion", lambda **kw: setattr(rt, "_last_reobserve_ok", True))
    monkeypatch.setattr(rt, "_execute_synced_steps", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_is_holding_now", lambda: True)
    monkeypatch.setattr(rt, "_move_planar_pose", lambda h, r, l, **kw: (planar_calls.append((float(r), float(l), float(kw.get("wrist_roll", 0.0)))) or (True, False)))

    def _grip_door(st, **kw):
        if st == "close":
            close_n["n"] += 1
            # First close misses (holding=False), deeper retry probe catches handle (holding=True)
            return {"state": "closed", "holding": close_n["n"] >= 2}
        return {"state": "open", "holding": False}

    monkeypatch.setattr(rt, "_set_gripper", _grip_door)
    reach_at = rt._planar_reach_at(hx, hy)
    j_open = _SkillJob(id="j_rc21_open", skill="open", receipt="r_rc21_open")
    rt._execute_open_close(j_open, "open", {"target": door.id, "handle": [hx, hy, hz], "normal": [nx, ny]})
    assert close_n["n"] == 2
    # Initial engage seated deeper than legacy +0.018m; retry probe seated even deeper with same wr posture
    eng_rs = [r for r, _, wr in planar_calls if r > reach_at + 0.015]
    assert len(eng_rs) >= 2
    assert eng_rs[0] >= reach_at + 0.030
    assert eng_rs[1] >= eng_rs[0] + 0.012


def test_ego_fix_rc21_low_counter_rotary_knob_z_anchor_and_trim(monkeypatch):
    """ego-fix-rc-21: rotary knob anchors to point-cloud median Z; pitched grid check & closed-loop Z trim engage low knobs."""
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=False, lift_min=0.40, lift_max=1.60, reach_min=0.10, reach_max=0.95,
        wrist_pitch_max=1.45, wrist_roll_max=math.pi, wrist_yaw_max=math.pi,
    )
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}

    # 1) _resolve_lever_target uses clean knob point-cloud median Z (not top bezel protrusion skew)
    knob = _add_obj(rt, "e:kn21", "stove_knob", (0.68, 0.0, 0.854), (0.04, 0.04, 0.036), affordances=("pressable",))
    rng = np.random.default_rng(42)
    body_pts = np.column_stack([
        0.68 + rng.uniform(-0.012, 0.012, 30),
        rng.uniform(-0.012, 0.012, 30),
        0.854 + rng.uniform(-0.008, 0.008, 30),
    ])
    # Add protruding bezel outliers at top_z + 0.015 that previously pulled top-25% protrusion Z upward
    bezel_pts = np.column_stack([
        np.full(10, 0.655),
        rng.uniform(-0.018, 0.018, 10),
        np.full(10, 0.871),
    ])
    knob.points = np.vstack([body_pts, bezel_pts])
    _, _, hz_k, _, _ = rt._resolve_lever_target(knob)
    assert abs(hz_k - 0.854) <= 0.010

    # 2) _clamp_reach_lift honors wrist_pitch reachability without snapping Z upward
    class _PitchedGrid:
        axes = {"reach": np.array([0.50, 0.60, 0.70]), "lift": np.array([0.85, 0.92, 1.00]), "pitch": np.array([-1.45, 0.0, 1.45])}
        def reachable(self, lift, reach, wrist_yaw=0.0, wrist_roll=0.0, wrist_pitch=0.0):
            if abs(wrist_pitch) > 0.5:
                return 0.80 <= lift <= 1.20
            return lift >= 0.92  # vertical gripper cannot reach 0.854m

    rt.spec = dataclasses.replace(rt.spec, grid_arm=_PitchedGrid())
    _, l_vert = rt._clamp_reach_lift(0.60, 0.854, wrist_pitch=0.0)
    _, l_pitched = rt._clamp_reach_lift(0.60, 0.854, wrist_pitch=-1.40)
    assert l_vert >= 0.919
    assert abs(l_pitched - 0.854) < 1e-6

    # 3) Closed-loop Z trim cancels +0.067m wrist-pitch tip offset on low-counter rotary knob
    rt.spec = dataclasses.replace(rt.spec, grid_arm=None)
    tcp = [0.68, 0.0, 0.921]
    z_cmds: list[float] = []
    cur_wr = {"v": 0.0}
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_should_skip_post_dock_reobserve", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.05)
    monkeypatch.setattr(rt, "_safe_post_motion_reobserve", lambda **kw: 1.0)
    monkeypatch.setattr(rt, "_reobserve_after_motion", lambda **kw: setattr(rt, "_last_reobserve_ok", True))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": st == "close"})
    monkeypatch.setattr(rt, "_read_proprio", lambda: {"stamp": 1.0, "odometry": rt.odometry, "joints": {"wrist_roll": cur_wr["v"]}, "gripper": {"state": "closed", "holding": True}})

    def _move_with_z_bias(x, y, z, **kw):
        z_cmds.append(float(z))
        cur_wr["v"] = float(kw.get("wrist_roll", 0.0))
        # Simulate +0.067m constant vertical tip offset from wrist_pitch
        tcp[:] = [float(x), float(y), float(z) + 0.067]
        return True, False

    monkeypatch.setattr(rt, "_move_world_xyz", _move_with_z_bias)
    j_kn21 = _SkillJob(id="j_rc21_kn", skill="open", receipt="r_rc21_kn")
    rt._execute_lever_actuation(j_kn21, "open", {"targetP": [0.68, 0.0, 0.854], "normal": [-1.0, 0.0]}, knob.id, knob)
    assert j_kn21.state == "succeeded"
    assert any("Z-offset trim" in l for l in j_kn21.log)
    # Trimmed command lowered Z by ~0.067m so physical TCP landed right at 0.854m
    assert any(abs(zc - (0.854 - 0.067)) < 0.015 for zc in z_cmds)


def test_ego_fix_rc21_category_agnostic_overhead_overhang():
    """ego-fix-rc-21: overhang detection is 100% geometric / category-agnostic (generic 'box' triggers; open-top basket does not)."""
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=False, lift_min=0.10, lift_max=1.60, reach_min=0.10, reach_max=0.95, wrist_pitch_max=1.45, grid_arm=None,
    )
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}

    # 1) Generic 'box'-labeled overhanging machine (NO appliance category, NO mug.on) triggers overhang detection
    mug = _add_obj(rt, "e:mug_g", "mug", (0.70, 0.0, 0.96), (0.08, 0.08, 0.09), affordances=("graspable",))
    _add_obj(rt, "e:box_ov", "box", (0.72, 0.0, 1.15), (0.28, 0.24, 0.36), affordances=())
    assert rt._detect_overhead_overhang(mug)[0] is True

    # 2) Open-top basket surrounding mug (no roof points above mug) must NOT falsely trigger horizontal overhang pick
    rt.objects.clear()
    mug2 = _add_obj(rt, "e:mug_b", "mug", (0.70, 0.0, 0.92), (0.08, 0.08, 0.09), affordances=("graspable",))
    basket = _add_obj(rt, "e:bsk", "basket", (0.70, 0.0, 0.98), (0.30, 0.28, 0.22), affordances=("container",))
    basket.interior_z = 0.88
    assert rt._detect_overhead_overhang(mug2)[0] is False

    # 2b) Adjacent tall box sitting beside mug (does NOT cover mug center) must NOT trigger overhang
    rt.objects.clear()
    mug_adj = _add_obj(rt, "e:mug_adj", "mug", (0.70, 0.0, 0.96), (0.08, 0.08, 0.09), affordances=("graspable",))
    _add_obj(rt, "e:box_side", "box", (0.70, 0.22, 1.15), (0.28, 0.24, 0.36), affordances=())
    assert rt._detect_overhead_overhang(mug_adj)[0] is False

    # 3) Floating shelf labeled generic 'object' with roof points directly above target triggers via point-cloud check
    rt.objects.clear()
    mug3 = _add_obj(rt, "e:mug_p", "mug", (0.70, 0.0, 0.92), (0.08, 0.08, 0.09), affordances=("graspable",))
    ov_obj = _add_obj(rt, "e:obj_r", "object", (0.70, 0.0, 1.10), (0.24, 0.24, 0.28), affordances=())
    ov_obj.interior_z = 0.88  # even if interior_z is set, real roof points above mug3 still trigger!
    ov_obj.points = np.array([
        [0.68, -0.02, 1.08], [0.70, 0.00, 1.09], [0.72, 0.02, 1.08], [0.70, 0.03, 1.10],
        [0.69, -0.03, 1.12], [0.71, 0.01, 1.11], [0.70, -0.01, 1.15], [0.72, -0.02, 1.16],
    ], dtype=float)
    assert rt._detect_overhead_overhang(mug3)[0] is True


def test_ego_fix_rc22_live_observe_budget_ceiling(monkeypatch):
    """_LIVE_MAX_BUDGET_S=60.0 honors explicit relaxed live observe budgets while keeping 10.5s default."""
    from steward.ego.universal_runtime import _LIVE_MAX_BUDGET_S, _live_observation_deadline

    assert _LIVE_MAX_BUDGET_S == 60.0
    monkeypatch.delenv("STEWARD_LIVE_OBSERVE_BUDGET_S", raising=False)
    assert _live_observation_deadline(100.0) == pytest.approx(110.5)
    monkeypatch.setenv("STEWARD_LIVE_OBSERVE_BUDGET_S", "24.0")
    assert _live_observation_deadline(100.0) == pytest.approx(124.0)
    monkeypatch.setenv("STEWARD_LIVE_OBSERVE_BUDGET_S", "40.0")
    assert _live_observation_deadline(100.0) == pytest.approx(140.0)
    monkeypatch.setenv("STEWARD_LIVE_OBSERVE_BUDGET_S", "120.0")
    assert _live_observation_deadline(100.0) == pytest.approx(160.0)


def test_phase3_server_query_dispatch_default_toy_and_universal(monkeypatch):
    """Phase 3 (Astra P0-1/P1-1 + Sol P1-1): GET /ego/query works on default, toy (3-arg), and universal (5-arg) runtimes."""
    from steward.ego import server as ego_server

    class _StrictThreeArgRuntime:
        def __init__(self):
            self.calls = []
            self.inputs = []
            self.perception_mode = "gt"
            self.segmentation = {"lastError": None}

        def apply(self, req, fn):
            return fn()

        def alert(self, *a, **kw):
            return {}

        def query(self, category=None, near=None, radius=None):
            self.calls.append((category, near, radius))
            return []

    monkeypatch.setattr(ego_server, "JsonServer", lambda handlers, **kw: handlers)

    # 1) Default standard EgoRuntime surface (3-arg query, no universal World-ICL routes)
    monkeypatch.setattr(ego_server, "_assembly_enabled", lambda: False)
    rt_default = _StrictThreeArgRuntime()
    h_default = ego_server.ego_api(rt_default)
    assert h_default[("GET", "/ego/query")]({"category": "cup", "near": "e:1", "radius": "0.5"}, {}) == {"objects": []}
    assert rt_default.calls == [("cup", "e:1", 0.5)]
    assert ("GET", "/ego/world_icl") not in h_default

    # 2) Toy profile standard EgoRuntime surface (3-arg query, no universal World-ICL routes)
    monkeypatch.setattr(ego_server, "_assembly_enabled", lambda: True)
    monkeypatch.setattr(ego_server, "public_json", lambda v: v, raising=False)
    rt_toy = _StrictThreeArgRuntime()
    h_toy = ego_server.ego_api(rt_toy)
    assert h_toy[("GET", "/ego/query")]({}, {}) == {"objects": []}
    assert rt_toy.calls == [(None, None, None)]
    assert ("GET", "/ego/world_icl") not in h_toy

    # 3) UniversalEgoRuntime surface (5-arg relational query + World-ICL endpoints)
    monkeypatch.setattr(ego_server, "_assembly_enabled", lambda: False)
    rt_uni = _make_runtime(fixed_base=True)
    _add_obj(rt_uni, "e:cup", "cup", (0.45, 0.0, 0.80))
    h_uni = ego_server.ego_api(rt_uni)
    assert ("GET", "/ego/world_icl") in h_uni
    res_uni = h_uni[("GET", "/ego/query")]({"category": "cup", "operator": "beside", "anchors": ["e:cup"]}, {})
    assert isinstance(res_uni["objects"], list) and len(res_uni["objects"]) == 1


def test_phase3_enclosure_place_category_renaming_invariance(monkeypatch, tmp_path):
    """Phase 3 (Astra P1-2): closed-enclosure placement check depends on geometry/affordance/state, never appliance names."""
    import steward.ego.universal_runtime as ur

    assert not hasattr(ur, "_APPLIANCE_CAVITY_CATS")

    guidance_path = tmp_path / "guidance.json"
    guidance_path.write_text(json.dumps({
        "cards": [{"card_id": "wicl-encl", "operators": ["open_enclosure", "inside"], "params": {}}],
    }), encoding="utf-8")
    monkeypatch.setenv("STEWARD_WORLD_ICL", "block")
    monkeypatch.setenv("STEWARD_WORLD_ICL_ACTIVATION", "always")
    monkeypatch.setenv("STEWARD_WORLD_ICL_GUIDANCE", str(guidance_path))

    def _run_place_for_cat(cat_name: str, opened: bool) -> dict:
        rt = _make_runtime(fixed_base=True)
        rt.spec = dataclasses.replace(rt.spec, lift_min=0.0, lift_max=1.50, reach_min=0.05, reach_max=0.95, grid_arm=None)
        rt.link.holding = True
        rt.held_id = "e:bowl"
        _add_obj(rt, "e:bowl", "bowl", (0.30, 0.0, 0.80), (0.08, 0.08, 0.06), affordances=("graspable",))
        encl = _add_obj(rt, "e:encl", cat_name, (0.55, 0.0, 0.90), (0.40, 0.36, 0.30), affordances=("openable", "container"))
        encl.interior_z = 0.78 if opened else None
        return rt.predict("place", {"on": encl.id})

    p_mw_closed = _run_place_for_cat("microwave", opened=False)
    p_box_closed = _run_place_for_cat("storage_locker", opened=False)
    assert p_mw_closed["feasible"] is False and p_box_closed["feasible"] is False
    assert any("appears closed" in i for i in p_mw_closed["issues"])
    assert any("appears closed" in i for i in p_box_closed["issues"])

    p_mw_open = _run_place_for_cat("microwave", opened=True)
    p_box_open = _run_place_for_cat("storage_locker", opened=True)
    assert p_mw_open["feasible"] is True and p_box_open["feasible"] is True
    assert p_mw_open["plan"]["gripSpot"] == p_box_open["plan"]["gripSpot"]

    # Flat-support & cavity renaming invariance across storage_locker, tray, stove, burner (Astra R2 P1-1)
    def _run_flat_or_cavity(cat_name: str, size: tuple[float, float, float], affs: tuple[str, ...], interior_z: float | None) -> tuple[bool, float]:
        rt = _make_runtime(fixed_base=True)
        rt.spec = dataclasses.replace(rt.spec, lift_min=0.0, lift_max=1.50, reach_min=0.05, reach_max=0.95, grid_arm=None)
        rt.link.holding = True
        rt.held_id = "e:item"
        _add_obj(rt, "e:item", "cup", (0.30, 0.0, 0.85), (0.07, 0.07, 0.08), affordances=("graspable",))
        sup = _add_obj(rt, "e:sup", cat_name, (0.52, 0.0, 0.80), size, affordances=affs)
        sup.interior_z = interior_z
        pred = rt.predict("place", {"on": sup.id})
        assert pred["feasible"] is True, f"{cat_name} infeasible: {pred}"
        return bool(pred["plan"].get("into")), round(float(pred["plan"]["gripSpot"][2]), 5)

    flat_results = {
        cat: _run_flat_or_cavity(cat, (0.30, 0.25, 0.03), ("container", "support-surface"), None)
        for cat in ("storage_locker", "tray", "stove", "burner")
    }
    assert len(set(flat_results.values())) == 1, f"flat support diverged by category name: {flat_results}"
    assert next(iter(flat_results.values()))[0] is False

    cavity_results = {
        cat: _run_flat_or_cavity(cat, (0.30, 0.25, 0.14), ("container", "support-surface"), 0.76)
        for cat in ("storage_locker", "tray", "stove", "burner")
    }
    assert len(set(cavity_results.values())) == 1, f"cavity support diverged by category name: {cavity_results}"
    assert next(iter(cavity_results.values()))[0] is True


def test_phase3_has_control_panel_no_appliance_label_shortcut():
    """Phase 3 (Sol P0-2 + Astra R2 P0-3): _has_control_panel uses exact control_panel class, pressable affordance, or child controls consistently across all names."""
    rt = _make_runtime(fixed_base=False)

    # Negative invariance: appliance/panel-substring names WITHOUT pressable affordance or child controls MUST return False
    for label in ("device", "oven", "microwave", "stove", "appliance", "fridge", "refrigerator", "wood_panel"):
        rt.objects.clear()
        plain = _add_obj(rt, "e:plain", label, (0.80, 0.0, 1.05), (0.40, 0.40, 0.40), affordances=("openable",))
        assert rt._has_control_panel(plain) is False, f"{label!r} should not auto-trigger _has_control_panel"

    # Positive invariance: identical 0.4x0.4x0.4m geometry + pressable affordance MUST return True equally across all names
    for label in ("device", "oven", "microwave", "fridge", "refrigerator"):
        rt.objects.clear()
        dev = _add_obj(rt, "e:dev", label, (0.80, 0.0, 1.05), (0.40, 0.40, 0.40), affordances=("pressable",))
        assert rt._has_control_panel(dev) is True, f"{label!r} with pressable affordance should return True"

    # Unlabeled/renamed generic box or fridge WITH a detected child button/knob returns True
    for label in ("box", "fridge", "wood_panel"):
        rt.objects.clear()
        host = _add_obj(rt, "e:host", label, (0.80, 0.0, 1.05), (0.40, 0.40, 0.40), affordances=())
        assert rt._has_control_panel(host) is False
        btn = _add_obj(rt, "e:btn", "button", (0.64, 0.05, 1.10), (0.03, 0.03, 0.02), affordances=("pressable",))
        btn.on = host.id
        assert rt._has_control_panel(host) is True

    # Exact control_panel returns True
    rt.objects.clear()
    cp = _add_obj(rt, "e:cp", "control_panel", (0.80, 0.40, 1.05), (0.06, 0.16, 0.12), affordances=())
    assert rt._has_control_panel(cp) is True


def test_phase3_knob_verification_requires_fresh_measured_effect(monkeypatch):
    """Phase 3 (Sol P0-3): grip_k_holding=None or failed re-observe or open-loop-only twist must NOT mark knob verified."""
    rt = _make_runtime(fixed_base=False)
    rt.spec = dataclasses.replace(
        rt.spec, fixed_base=False, lift_min=0.40, lift_max=1.60, reach_min=0.10, reach_max=0.95,
        wrist_pitch_max=1.45, wrist_roll_max=math.pi, wrist_yaw_max=math.pi, grid_arm=None,
    )
    rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    kn = _add_obj(rt, "e:kn_p3", "stove_knob", (0.68, 0.0, 0.90), (0.04, 0.04, 0.04), affordances=("pressable",))
    tcp = [0.68, 0.0, 0.90]
    cur_wr = {"v": 0.0}
    monkeypatch.setattr(rt, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_should_skip_post_dock_reobserve", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array(tcp, float))
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.05)

    def _move_kn(x, y, z, **kw):
        cur_wr["v"] = float(kw.get("wrist_roll", 0.0))
        tcp[:] = [float(x), float(y), float(z)]
        return True, False

    monkeypatch.setattr(rt, "_move_world_xyz", _move_kn)

    # Case 1: grip_k_holding=None + failed re-observe (_last_reobserve_ok=False) -> MUST fail (verified=False)
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": None})
    monkeypatch.setattr(rt, "_read_proprio", lambda: {"stamp": 1.0, "odometry": rt.odometry, "joints": {"wrist_roll": cur_wr["v"]}, "gripper": {"state": "closed", "holding": None}})
    monkeypatch.setattr(rt, "_reobserve_after_motion", lambda **kw: setattr(rt, "_last_reobserve_ok", False))
    j1 = _SkillJob(id="j_kn_p3_1", skill="open", receipt="r_kn_p3_1")
    rt._execute_lever_actuation(j1, "open", {"targetP": [0.68, 0.0, 0.90], "normal": [-1.0, 0.0]}, kn.id, kn)
    assert j1.state == "failed"
    assert j1.postcondition["verified"] is False
    assert j1.postcondition["observation_fresh"] is False

    # Case 2: grip_k_holding=True + fresh re-observe, but NO joint encoder feedback (open-loop commanded twist only) & disp=0 -> MUST fail
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": st == "close"})
    monkeypatch.setattr(rt, "_read_proprio", lambda: {"stamp": 1.0, "odometry": rt.odometry, "joints": {}, "gripper": {"state": "closed", "holding": True}})
    monkeypatch.setattr(rt, "_reobserve_after_motion", lambda **kw: setattr(rt, "_last_reobserve_ok", True))
    j2 = _SkillJob(id="j_kn_p3_2", skill="open", receipt="r_kn_p3_2")
    rt._execute_lever_actuation(j2, "open", {"targetP": [0.68, 0.0, 0.90], "normal": [-1.0, 0.0]}, kn.id, kn)
    assert j2.state == "failed"
    assert j2.postcondition["verified"] is False
    assert j2.postcondition["measured_twist_rad"] is None
    assert abs(float(j2.postcondition["commanded_twist_rad"])) >= 1.0


def test_phase3_vlm_retry_budget_never_exceeds_caller_deadline(monkeypatch):
    """Phase 3 (Sol P1-7 + Astra R2 P1-3): VLM retry/fallback and real _default_post strictly obey subsecond caller deadlines."""
    import time
    import urllib.request
    from steward.ego.vlm_grounder import SomBox, VlmConfig, VlmGrounder

    seen_timeouts: list[float] = []

    def _slow_timeout_transport(url, headers, raw_req, timeout_s):
        seen_timeouts.append(float(timeout_s))
        time.sleep(min(0.20, float(timeout_s)))
        raise TimeoutError("simulated timeout")

    cfg = VlmConfig(
        base_url="http://127.0.0.1:9999/v1",
        model="test-vlm",
        api_key="test",
        timeout_s=20.0,
        budget_s=45.0,
    )
    grounder = VlmGrounder(transport=_slow_timeout_transport)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    boxes = [SomBox(index=i, entity_id=f"e:{i}", category="box", color="gray", bbox=(4, 4, 24, 24), size_m=(0.1, 0.1, 0.1)) for i in range(1, 8)]

    t0 = time.monotonic()
    res = grounder.ground(rgb, boxes, ["box"], cfg=cfg, timeout_s=0.35, deadline=t0 + 0.35)
    elapsed = time.monotonic() - t0
    assert res.error is not None
    assert seen_timeouts, "expected at least one attempt"
    assert all(t <= 0.36 for t in seen_timeouts), f"attempt timeout exceeded caller timeout: {seen_timeouts}"
    assert elapsed < 1.0, f"VLM retries exceeded caller deadline ({elapsed:.2f}s)"

    # Already-expired deadline makes zero transport calls
    seen_timeouts.clear()
    res_exp = grounder.ground(rgb, boxes, ["box"], cfg=cfg, timeout_s=5.0, deadline=time.monotonic() - 0.1)
    assert seen_timeouts == []
    assert res_exp.error is not None and "deadline" in res_exp.error.lower()

    # Real _default_post() propagates subsecond timeout <= 0.30 directly to urllib.request.urlopen (never clamped up to 1.0s)
    urlopen_timeouts: list[float] = []

    def _fake_urlopen(req, timeout=None):
        urlopen_timeouts.append(float(timeout))
        raise TimeoutError("simulated socket timeout")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    real_grounder = VlmGrounder()  # uses real _default_post
    res_sub = real_grounder.ground(rgb, boxes[:2], ["box"], cfg=cfg, timeout_s=0.30)
    assert res_sub.error is not None
    assert urlopen_timeouts, "expected urllib.request.urlopen call via _default_post"
    assert all(0.05 <= t <= 0.30 + 1e-6 for t in urlopen_timeouts), f"subsecond timeout inflated: {urlopen_timeouts}"


def test_phase3_vlm_response_body_read_cannot_exceed_deadline(monkeypatch):
    """Phase 3 (Sol R3 P1-2): 240ms urlopen + 240ms body/SSE read under 300ms budget MUST fail with TimeoutError."""
    import urllib.request
    from steward.ego import vlm_grounder as vg
    from steward.ego.vlm_grounder import SomBox, VlmConfig, VlmGrounder

    clock = {"now": 100.0}
    monkeypatch.setattr(vg.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(vg.time, "sleep", lambda dt: clock.__setitem__("now", clock["now"] + float(dt)))

    valid_json_body = json.dumps({
        "choices": [{"message": {"content": json.dumps({"boxes": {"1": {"label": "mug", "color": "red", "note": "red mug"}}, "_missing_prompts": []})}}],
    }).encode("utf-8")
    valid_sse_lines = [
        b'data: {"choices":[{"delta":{"content":"{\\"boxes\\":{\\"1\\":{\\"label\\":\\"mug\\",\\"color\\":\\"red\\"}}}"}}]}\n',
        b"data: [DONE]\n",
    ]

    class _FakeSock:
        def __init__(self) -> None:
            self.timeouts: list[float] = []

        def settimeout(self, t: float) -> None:
            self.timeouts.append(float(t))

    class _SlowResp:
        def __init__(self, *, sse: bool, sock: _FakeSock) -> None:
            self._sse = sse
            self._sock = sock
            self._idx = 0
            self.headers = {"Content-Type": "text/event-stream" if sse else "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self) -> bytes:
            clock["now"] += 0.24
            return valid_json_body

        def readline(self) -> bytes:
            clock["now"] += 0.24
            if self._idx >= len(valid_sse_lines):
                return b""
            ln = valid_sse_lines[self._idx]
            self._idx += 1
            return ln

    # 1) Real _default_post() JSON response: 240ms urlopen + 240ms read = 480ms > 300ms -> raises TimeoutError
    sock_json = _FakeSock()

    def _urlopen_json(req, timeout=None):
        clock["now"] += 0.24
        return _SlowResp(sse=False, sock=sock_json)

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_json)
    g_real = VlmGrounder()
    clock["now"] = 100.0
    try:
        g_real._default_post("http://127.0.0.1:9999/v1/chat/completions", {}, b"{}", 0.30)
        raise AssertionError("expected TimeoutError on slow JSON body read")
    except TimeoutError:
        pass
    assert sock_json.timeouts and sock_json.timeouts[-1] <= 0.06 + 1e-6

    # 2) Real _default_post() SSE response: 240ms urlopen + 240ms readline = 480ms > 300ms -> raises TimeoutError
    sock_sse = _FakeSock()

    def _urlopen_sse(req, timeout=None):
        clock["now"] += 0.24
        return _SlowResp(sse=True, sock=sock_sse)

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_sse)
    clock["now"] = 200.0
    try:
        g_real._default_post("http://127.0.0.1:9999/v1/chat/completions", {}, b"{}", 0.30)
        raise AssertionError("expected TimeoutError on slow SSE readline")
    except TimeoutError:
        pass
    assert sock_sse.timeouts and sock_sse.timeouts[-1] <= 0.06 + 1e-6

    # 3) End-to-end real VlmGrounder().ground() under 300ms budget -> returns error (never error=None)
    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_json)
    cfg = VlmConfig(base_url="http://127.0.0.1:9999/v1", model="test-vlm", api_key="test", timeout_s=20.0, budget_s=45.0)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    boxes = [SomBox(index=1, entity_id="e:1", category="box", color="red", bbox=(4, 4, 24, 24), size_m=(0.1, 0.1, 0.1))]
    clock["now"] = 300.0
    res = VlmGrounder().ground(rgb, boxes, ["mug"], cfg=cfg, timeout_s=0.30)
    assert res.error is not None and "timeout" in res.error.lower()
    assert res.annotations == {}

    # 4) Slow-drip real http.client.HTTPResponse (1 byte every 40ms under 300ms budget) aborts at <=340ms (never 5000ms+)
    import http.client as _hc
    import io as _io

    class _DripRaw(_io.RawIOBase):
        def __init__(self, header_bytes: bytes, body_bytes: bytes, drip_s: float = 0.04) -> None:
            self._header = header_bytes
            self._header_sent = False
            self._body = body_bytes
            self._pos = 0
            self._drip_s = drip_s
            self._timeout = 10.0

        def readable(self) -> bool:
            return True

        def settimeout(self, t: float) -> None:
            self._timeout = float(t)

        def readinto(self, b) -> int:
            if not self._header_sent:
                n = min(len(b), len(self._header))
                b[:n] = self._header[:n]
                self._header = self._header[n:]
                if not self._header:
                    self._header_sent = True
                return n
            if self._pos >= len(self._body):
                return 0
            if self._timeout < self._drip_s:
                clock["now"] += self._timeout
                raise TimeoutError("simulated socket timeout")
            clock["now"] += self._drip_s
            b[0] = self._body[self._pos]
            self._pos += 1
            return 1

    class _DripSock:
        def __init__(self, header_bytes: bytes, body_bytes: bytes, drip_s: float = 0.04) -> None:
            self._raw = _DripRaw(header_bytes, body_bytes, drip_s=drip_s)

        def makefile(self, mode: str) -> _io.BufferedReader:
            return _io.BufferedReader(self._raw, buffer_size=16)

        def settimeout(self, t: float) -> None:
            self._raw.settimeout(t)

        def close(self) -> None:
            pass

    def _make_drip_http_resp(*, sse: bool, drip_s: float = 0.04) -> _hc.HTTPResponse:
        body_b = b"".join(valid_sse_lines) if sse else valid_json_body
        ctype = "text/event-stream" if sse else "application/json"
        hdr = f"HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {len(body_b)}\r\n\r\n".encode("ascii")
        sock = _DripSock(hdr, body_b, drip_s=drip_s)
        resp = _hc.HTTPResponse(sock)
        resp.begin()
        return resp

    for sse_flag in (False, True):
        monkeypatch.setattr(
            urllib.request, "urlopen",
            lambda req, timeout=None, _sse=sse_flag: _make_drip_http_resp(sse=_sse, drip_s=0.04),
        )
        t0 = 400.0 + (50.0 if sse_flag else 0.0)
        clock["now"] = t0
        try:
            g_real._default_post("http://127.0.0.1:9999/v1/chat/completions", {}, b"{}", 0.30)
            raise AssertionError(f"expected TimeoutError on slow-drip sse={sse_flag}")
        except TimeoutError:
            pass
        assert (clock["now"] - t0) <= 0.35, f"slow-drip sse={sse_flag} ran for {clock['now'] - t0:.3f}s (>0.35s)"

        clock["now"] = t0 + 10.0
        res_drip = VlmGrounder().ground(rgb, boxes, ["mug"], cfg=cfg, timeout_s=0.30)
        assert res_drip.error is not None and "timeout" in res_drip.error.lower()
        assert res_drip.annotations == {}
        assert (clock["now"] - (t0 + 10.0)) <= 0.35

    # Positive control: fast drip completes cleanly within 10s budget for both JSON and SSE
    for sse_flag in (False, True):
        monkeypatch.setattr(
            urllib.request, "urlopen",
            lambda req, timeout=None, _sse=sse_flag: _make_drip_http_resp(sse=_sse, drip_s=0.001),
        )
        clock["now"] = 600.0
        out = g_real._default_post("http://127.0.0.1:9999/v1/chat/completions", {}, b"{}", 10.0)
        assert b"mug" in out

    # 5) Chunked transfer encoding with slow-drip chunk extension header (40ms/byte under 300ms budget) aborts at <=350ms
    def _make_chunked_ext_http_resp(*, sse: bool, drip_s: float = 0.04) -> _hc.HTTPResponse:
        body_b = b"".join(valid_sse_lines) if sse else valid_json_body
        ctype = "text/event-stream" if sse else "application/json"
        chunked_wire = f"{len(body_b):x};ext=slow_extension_padding_0123456789\r\n".encode("ascii") + body_b + b"\r\n0\r\n\r\n"
        hdr = f"HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nTransfer-Encoding: chunked\r\n\r\n".encode("ascii")
        sock = _DripSock(hdr, chunked_wire, drip_s=drip_s)
        resp = _hc.HTTPResponse(sock)
        resp.begin()
        return resp

    for sse_flag in (False, True):
        monkeypatch.setattr(
            urllib.request, "urlopen",
            lambda req, timeout=None, _sse=sse_flag: _make_chunked_ext_http_resp(sse=_sse, drip_s=0.04),
        )
        t0 = 700.0 + (50.0 if sse_flag else 0.0)
        clock["now"] = t0
        try:
            g_real._default_post("http://127.0.0.1:9999/v1/chat/completions", {}, b"{}", 0.30)
            raise AssertionError(f"expected TimeoutError on chunked extension slow-drip sse={sse_flag}")
        except TimeoutError:
            pass
        assert (clock["now"] - t0) <= 0.35, f"chunked ext slow-drip sse={sse_flag} ran for {clock['now'] - t0:.3f}s (>0.35s)"

    # 6) Premature EOF with declared Content-Length raises http.client.IncompleteRead (no silent truncation)
    partial = b'{"choices":[{"message":{"content":"{}"}}]}'
    declared = len(partial) + 20
    hdr_trunc = f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {declared}\r\n\r\n".encode("ascii")

    def _make_truncated_resp(req, timeout=None):
        sock = _DripSock(hdr_trunc, partial, drip_s=0.001)
        resp = _hc.HTTPResponse(sock)
        resp.begin()
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", _make_truncated_resp)
    clock["now"] = 800.0
    try:
        g_real._default_post("http://127.0.0.1:9999/v1/chat/completions", {}, b"{}", 10.0)
        raise AssertionError("expected IncompleteRead on truncated Content-Length response")
    except _hc.IncompleteRead as exc:
        assert len(exc.partial) == len(partial) and exc.expected == 20

    # 7) Chunked SSE with valid data: [DONE] returns immediately without blocking on peek() (open keep-alive stream)
    sse_payload = b"data: hello\n\ndata: [DONE]\n\n"
    for trailer in (b"", b"0\r\n\r\n"):
        chunked_sse_wire = f"{len(sse_payload):x}\r\n".encode("ascii") + sse_payload + b"\r\n" + trailer
        hdr_sse = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"

        class _OpenKeepAliveRaw(_io.RawIOBase):
            """Delivers the initial chunk bytes once, then raises TimeoutError if caller blocks waiting for more."""
            def __init__(self, header_b: bytes, body_b: bytes) -> None:
                self._buf = bytearray(header_b + body_b)
                self._timeout = 10.0

            def readable(self) -> bool:
                return True

            def settimeout(self, t: float) -> None:
                self._timeout = float(t)

            def readinto(self, b) -> int:
                if self._buf:
                    n = min(len(b), len(self._buf))
                    b[:n] = self._buf[:n]
                    del self._buf[:n]
                    return n
                clock["now"] += self._timeout
                raise TimeoutError("blocked waiting on open keep-alive connection")

        class _OpenKeepAliveSock:
            def __init__(self, header_b: bytes, body_b: bytes) -> None:
                self._raw = _OpenKeepAliveRaw(header_b, body_b)

            def makefile(self, mode: str) -> _io.BufferedReader:
                return _io.BufferedReader(self._raw, buffer_size=4096)

            def settimeout(self, t: float) -> None:
                self._raw.settimeout(t)

            def close(self) -> None:
                pass

        def _make_keepalive_sse(req, timeout=None, _hdr=hdr_sse, _wire=chunked_sse_wire):
            sock = _OpenKeepAliveSock(_hdr, _wire)
            resp = _hc.HTTPResponse(sock)
            resp.begin()
            return resp

        monkeypatch.setattr(urllib.request, "urlopen", _make_keepalive_sse)
        clock["now"] = 900.0
        out_sse = g_real._default_post("http://127.0.0.1:9999/v1/chat/completions", {}, b"{}", 0.25)
        assert b"data: hello\n" in out_sse and b"data: [DONE]\n" in out_sse
        assert (clock["now"] - 900.0) < 0.05


def test_phase3_all_five_world_icl_parameters_wired_to_consumers(monkeypatch, tmp_path):
    """Phase 3 (Sol P1-4): all 5 _world_icl_parameters (grasp_height_frac, approach_clearance_m, post_grasp_lift_m, release_height_margin_m, articulation_step_m) measurably affect runtime behavior."""
    guidance_path = tmp_path / "wicl_params.json"
    monkeypatch.setenv("STEWARD_WORLD_ICL_GUIDANCE", str(guidance_path))

    def _write_params(params: dict[str, float]) -> None:
        guidance_path.write_text(json.dumps({
            "cards": [{"card_id": "wicl-p5", "operators": [], "params": {k: {"value": v} for k, v in params.items()}}],
        }), encoding="utf-8")

    # 1) grasp_height_frac, approach_clearance_m, post_grasp_lift_m
    rt = _make_runtime(fixed_base=True)
    rt.spec = dataclasses.replace(rt.spec, lift_min=0.0, lift_max=1.50, reach_min=0.05, reach_max=0.95, grid_arm=None)
    obj = _add_obj(rt, "e:blk", "block", (0.45, 0.0, 0.20), (0.06, 0.06, 0.16), affordances=("graspable",))

    monkeypatch.setenv("STEWARD_WORLD_ICL", "0")
    _, _, gz_base, _, _ = rt._select_grasp_pose(obj)
    app_base, carry_base, _, _ = rt._plan_pick_waypoints(0.45, 0.0, gz_base, obj.top_z)

    monkeypatch.setenv("STEWARD_WORLD_ICL", "block")
    monkeypatch.setenv("STEWARD_WORLD_ICL_ACTIVATION", "always")
    _write_params({
        "grasp_height_frac": 0.75,
        "approach_clearance_m": 0.15,
        "post_grasp_lift_m": 0.22,
        "release_height_margin_m": 0.06,
        "articulation_step_m": 0.14,
    })
    _, _, gz_wicl, _, _ = rt._select_grasp_pose(obj)
    app_wicl, carry_wicl, _, _ = rt._plan_pick_waypoints(0.45, 0.0, gz_base, obj.top_z)
    assert gz_wicl > gz_base + 0.025
    assert app_wicl > app_base + 0.05
    assert carry_wicl > carry_base + 0.08

    # 2) release_height_margin_m in _execute_place (general + short-horizon container drop clearance)
    cont = _add_obj(rt, "e:bsk", "basket", (0.50, 0.10, 0.12), (0.20, 0.20, 0.12), affordances=("container", "support-surface"))
    cont.interior_z = 0.08
    cont.rim_z = 0.18
    rt.link.holding = True
    rt.held_id = obj.id
    place_zs: list[float] = []
    monkeypatch.setattr(rt, "_move_world_xyz", lambda x, y, z, **kw: (place_zs.append(float(z)) or (True, False)))
    monkeypatch.setattr(rt, "_set_gripper", lambda st, **kw: {"state": st, "holding": False})
    monkeypatch.setattr(rt, "_reobserve_after_motion", lambda **kw: setattr(rt, "_last_reobserve_ok", True))
    monkeypatch.setattr(rt, "_hold_steps", lambda *a, **kw: 0.05)
    monkeypatch.setattr(rt, "_tcp_map_pos", lambda *a, **kw: np.array([0.50, 0.10, 0.24], float))
    j_pl = _SkillJob(id="j_p5_pl", skill="place", receipt="r_p5_pl")
    rt._execute_place(j_pl, {
        "support": cont.id, "gripSpot": [0.50, 0.10, 0.14], "objectSpot": [0.50, 0.10, 0.14],
        "approachLift": 0.30, "into": True, "yaw": 0.0, "wristYaw": 0.0, "roll": 0.0,
    })
    # sz=0.14 + (release_height_margin_m=0.06 - stock 0.02) -> 0.18m drop Z (vs 0.14m stock)
    assert any(abs(z - 0.18) < 1e-3 for z in place_zs), f"expected 0.18m drop Z in {place_zs}"
    # Also verify short-horizon container branch uses rim_top + release_height_margin_m = 0.24m
    place_zs.clear()
    rt.link.holding = True
    rt.held_id = obj.id
    monkeypatch.setattr(rt, "_episode_horizon", lambda: 80)
    j_pl2 = _SkillJob(id="j_p5_pl2", skill="place", receipt="r_p5_pl2")
    rt._execute_place(j_pl2, {
        "support": cont.id, "gripSpot": [0.50, 0.10, 0.14], "objectSpot": [0.50, 0.10, 0.14],
        "approachLift": 0.30, "into": True, "yaw": 0.0, "wristYaw": 0.0, "roll": 0.0,
    })
    assert any(abs(z - 0.24) < 1e-3 for z in place_zs), f"expected 0.24m short-horizon drop Z in {place_zs}"

    # 3) articulation_step_m in linear open pull stride
    rt2 = _make_runtime(fixed_base=False)
    rt2.spec = dataclasses.replace(rt2.spec, fixed_base=False, lift_min=0.40, lift_max=1.60, reach_min=0.10, reach_max=0.95, grid_arm=None)
    rt2.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    drw = _add_obj(rt2, "e:drw5", "drawer", (0.75, 0.0, 0.85), (0.30, 0.40, 0.16), affordances=("openable",))
    drw.front_normal = (-1.0, 0.0)
    monkeypatch.setattr(rt2, "_drive_base", lambda *a, **kw: True)
    monkeypatch.setattr(rt2, "_align_base_lateral", lambda *a, **kw: True)
    monkeypatch.setattr(rt2, "_should_skip_post_dock_reobserve", lambda *a, **kw: True)
    monkeypatch.setattr(rt2, "_reobserve_after_motion", lambda **kw: setattr(rt2, "_last_reobserve_ok", True))
    monkeypatch.setattr(rt2, "_set_gripper", lambda st, **kw: {"state": st, "holding": st == "close"})
    monkeypatch.setattr(rt2, "_is_holding_now", lambda: True)

    def _capture_pull_step_m(wicl_mode: str) -> list[float]:
        monkeypatch.setenv("STEWARD_WORLD_ICL", wicl_mode)
        monkeypatch.setenv("STEWARD_WORLD_ICL_ACTIVATION", "off" if wicl_mode == "0" else "always")
        steps_seen: list[float] = []
        monkeypatch.setattr(rt2, "_move_planar_pose", lambda h, r, l, **kw: (steps_seen.append(float(kw.get("step_m", 0.0))) or (True, False)))
        j_o = _SkillJob(id=f"j_art_{wicl_mode}", skill="open", receipt="r_art")
        rt2._execute_open_close(j_o, "open", {"target": drw.id, "handle": [0.60, 0.0, 0.85], "normal": [-1.0, 0.0]})
        return steps_seen

    steps_stock = _capture_pull_step_m("0")
    steps_wicl = _capture_pull_step_m("block")
    assert 0.10 in [round(s, 3) for s in steps_stock]
    assert 0.16 in [round(s, 3) for s in steps_wicl]  # articulation_step_m=0.14 -> step_m=0.16


def test_shallow_rimmed_container_centers_object_and_preserves_rim_grasp_offset():
    """Shallow rimmed containers center objectSpot at (sup.center[0], sup.center[1]) without breaking rim-grasp compensation or category invariance."""
    results = {}
    for cat in ("storage_locker", "tray", "plate", "dish"):
        rt = _make_runtime(fixed_base=True)
        rt.spec = dataclasses.replace(rt.spec, lift_min=0.0, lift_max=1.50, reach_min=0.05, reach_max=1.10, grid_arm=None)
        rt.link.holding = True
        rt.held_id = "e:item"
        rt._held_grasp_local = (0.04, 0.01)
        _add_obj(rt, "e:item", "cup", (0.30, 0.0, 0.85), (0.08, 0.08, 0.07), affordances=("graspable",))
        sup = _add_obj(rt, "e:sup", cat, (0.52, 0.04, 0.80), (0.42, 0.34, 0.03), affordances=("container", "support-surface"))
        sup.interior_z = None
        # Force _free_spot_on to return an off-center spot so shallow_rimmed_container centering is explicitly exercised
        rt._free_spot_on = lambda *_a, **_kw: (0.68, 0.16)
        pred = rt.predict("place", {"on": sup.id})
        assert pred["feasible"] is True, f"{cat} infeasible: {pred}"
        spot = pred["plan"]["objectSpot"]
        grip = pred["plan"]["gripSpot"]
        assert abs(spot[0] - 0.52) < 1e-3 and abs(spot[1] - 0.04) < 1e-3, f"{cat} not centered: {spot}"
        assert pred["plan"]["into"] is False
        # Rim-grasp offset compensation must remain active so object center (not gripper) lands at sup.center
        assert math.hypot(grip[0] - spot[0], grip[1] - spot[1]) >= 0.03
        results[cat] = (tuple(spot), tuple(grip), bool(pred["plan"]["into"]))
    assert len(set(results.values())) == 1, f"shallow container place diverged by category name: {results}"
