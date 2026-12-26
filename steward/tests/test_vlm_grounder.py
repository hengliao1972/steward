"""Unit & integration tests for Set-of-Mark VLM grounding, A3 outcomes, and base avoidance."""

from __future__ import annotations

import io
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from steward.ego.universal_runtime import UniversalEgoRuntime, _TrackedObject
from steward.ego.vlm_grounder import (
    SomBox,
    VlmBoxAnnotation,
    VlmConfig,
    VlmGroundResult,
    VlmGrounder,
    parse_vlm_response,
    render_som_image,
    should_trigger_vlm,
)
from steward.net import call
from test_universal_runtime import (
    _MockRobotPort,
    _MockSam3Server,
    _make_test_segmenter,
)


class _MockVlmServer:
    def __init__(self, responder):
        self.responder = responder
        self.requests: list[dict] = []
        self.httpd: HTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.url = ""

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                parent.requests.append(body)
                status, payload = parent.responder(body, len(parent.requests))
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self.url

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()


def test_vlm_disabled_by_default_and_trigger_policy(monkeypatch):
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)
    cfg = VlmConfig.from_env()
    assert cfg.enabled is False

    rgb = np.full((128, 128, 3), 200, dtype=np.uint8)
    boxes = [SomBox(1, "e:1", (10, 10, 40, 40), "can", "red", (0.06, 0.06, 0.10))]
    grounder = VlmGrounder(transport=lambda *a: (_ for _ in ()).throw(AssertionError("should not call network")))
    res = grounder.ground(rgb, boxes, ["can"], cfg=cfg)
    assert res.annotations == {}
    assert res.error is None

    # Trigger logic with enabled config
    cfg_on = VlmConfig(base_url="http://127.0.0.1:9999/v1")
    # Single matched object with no unmatched prompts -> False
    assert should_trigger_vlm(
        [{"id": "e:1", "category": "mug", "prompts": ["mug"]}],
        ["mug"],
        cfg=cfg_on,
    ) is False
    # Single object with unmatched dynamic prompt -> True
    assert should_trigger_vlm(
        [{"id": "e:1", "category": "teddy_bear", "prompts": ["teddy bear"]}],
        ["action figure"],
        cfg=cfg_on,
    ) is True
    # All candidates already vlmVerified and prompt matches -> False
    assert should_trigger_vlm(
        [{"id": "e:1", "category": "mug", "prompts": ["mug"], "vlmVerified": True},
         {"id": "e:2", "category": "bowl", "prompts": ["bowl"], "vlmVerified": True}],
        ["mug"],
        cfg=cfg_on,
    ) is False
    # >= 2 unverified objects -> True
    assert should_trigger_vlm(
        [{"id": "e:1", "category": "can"}, {"id": "e:2", "category": "can"}],
        [],
        cfg=cfg_on,
    ) is True


def test_som_rendering_zoom_mosaic_and_cache_and_fallback(monkeypatch):
    rgb = np.full((128, 160, 3), 180, dtype=np.uint8)
    rgb[20:45, 20:45] = [220, 40, 40]   # 25x25 (<40px -> zoomed crop!)
    rgb[50:110, 70:130] = [40, 180, 70]  # 60x60 (>=40px)
    boxes = [
        SomBox(1, "e:1", (20, 20, 45, 45), "object", "red", (0.04, 0.04, 0.04)),
        SomBox(2, "e:2", (70, 50, 130, 110), "bowl", "green", (0.14, 0.14, 0.07)),
    ]
    jpeg_bytes = render_som_image(rgb, boxes)
    img = Image.open(io.BytesIO(jpeg_bytes))
    assert img.size[0] >= 512
    # Main scaled image height (~410) + zoomed crop strip (>120)
    assert img.size[1] > int(round(128 * (512 / 160))) + 100

    # Parse fenced JSON & alternate key formats
    parsed, missing = parse_vlm_response(
        "```json\n"
        '{"1": {"label": "red cube", "color": "red", "note": "small bright red cube"}, '
        '"box_2": {"label": "green bowl", "color": "green", "note": "wide ceramic green bowl"}, '
        '"_missing_prompts": ["blue cup"]}\n'
        "```",
        boxes,
    )
    assert parsed["e:1"].label == "red cube"
    assert parsed["e:2"].label == "green bowl"
    assert missing == ("blue cup",)

    # Cache test: identical (image, sorted_prompts, box_coords) makes only 1 call
    calls = []

    def _ok_transport(url, headers, body, timeout_s):
        calls.append(json.loads(body.decode("utf-8")))
        return json.dumps({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "1": {"label": "red block", "color": "red", "note": "small red toy cube"},
                        "2": {"label": "green bowl", "color": "green", "note": "deep green bowl"},
                    })
                }
            }]
        }).encode("utf-8")

    cfg = VlmConfig(base_url="http://127.0.0.1:9999/v1")
    g = VlmGrounder(transport=_ok_transport)
    r1 = g.ground(rgb, boxes, ["green bowl", "red block"], cfg=cfg)
    r2 = g.ground(rgb, boxes, ["red block", "green bowl"], cfg=cfg)
    assert r1.cached is False
    assert r2.cached is True
    assert len(calls) == 1
    assert r2.annotations["e:1"].label == "red block"
    # Prompt change busts cache
    r3 = g.ground(rgb, boxes, ["red block", "green bowl", "blue mug"], cfg=cfg)
    assert r3.cached is False
    assert len(calls) == 2

    # Graceful fallback on transport failure or bad JSON
    g_err = VlmGrounder(transport=lambda *a: (_ for _ in ()).throw(TimeoutError("timed out")))
    r_err = g_err.ground(rgb, boxes, ["red block"], cfg=cfg)
    assert r_err.annotations == {}
    assert "TimeoutError" in (r_err.error or "")

    g_bad = VlmGrounder(transport=lambda *a: b'{"choices":[{"message":{"content":"not json"}}]}')
    r_bad = g_bad.ground(rgb, boxes, ["red block"], cfg=cfg)
    assert r_bad.annotations == {}


def test_universal_ego_vlm_grounding_end_to_end_and_manual_annotate_preserved(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    scene_objs = [
        {
            "mask_key": "toy",
            "center": (0.58, -0.10, 0.05),
            "size": (0.06, 0.06, 0.09),
            "rgb": (200, 50, 35),
            "sam_scores": {"teddy bear": 0.72},
        },
        {
            "mask_key": "can_a",
            "center": (0.60, 0.14, 0.06),
            "size": (0.06, 0.06, 0.10),
            "rgb": (210, 195, 160),
            "sam_scores": {"can": 0.75},
        },
        {
            "mask_key": "giftbox",
            "center": (0.62, 0.02, 0.07),
            "size": (0.16, 0.16, 0.12),
            "rgb": (220, 175, 45),
            "sam_scores": {"box": 0.65},
        },
    ]
    port = _MockRobotPort("libero-mounted-panda", [("agentview", 256, 256, 55.0)], scene_objs)
    sam = _MockSam3Server(port.current_masks_for_rgb)

    def _vlm_resp(body, call_idx):
        # Verify request adheres to compact multimodal schema
        assert body["max_tokens"] == 8192
        assert body["reasoning_effort"] == "low"
        prompt_text = body["messages"][1]["content"][0]["text"]
        assert "sam=" not in prompt_text
        return 200, {
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "1": {"label": "action figure", "color": "red", "note": "red-gold armored figurine"},
                        "2": {"label": "white basket", "color": "white", "note": "white woven gift basket"},
                        "3": {"label": "alphabet soup", "color": "red", "note": "red-white soup can"},
                    })
                }
            }]
        }

    vlm = _MockVlmServer(_vlm_resp)
    robot_url = port.start()
    sam_url = sam.start()
    vlm_url = vlm.start()
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", vlm_url)
    try:
        seg = _make_test_segmenter(
            sam_url,
            extra_vocab={"teddy bear": "teddy_bear", "can": "can", "box": "box"},
        )
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_vlm", segmenter=seg, body="libero-mounted-panda")
        try:
            assert len(vlm.requests) == 1
            summary = call("GET", f"{api.url}/ego/summary")
            cats = {o["category"]: o for o in summary["objects"]}
            assert "action_figure" in cats
            assert "alphabet_soup" in cats
            # Adjective-prefixed VLM container label canonicalizes while preserving container affordances
            assert "basket" in cats
            assert "container" in cats["basket"]["affordances"]
            assert cats["basket"]["color"] == "white"
            assert cats["action_figure"]["notes"] == "red-gold armored figurine"
            assert cats["action_figure"]["vlmVerified"] is True

            # Query finds VLM-grounded category immediately
            q_soup = call("GET", f"{api.url}/ego/query?category=alphabet_soup")
            assert len(q_soup["objects"]) == 1
            assert q_soup["objects"][0]["id"] == cats["alphabet_soup"]["id"]

            # Repeated observe on unchanged scene hits cache -> 0 new VLM calls
            call("POST", f"{api.url}/ego/observe", {"prompts": []})
            assert len(vlm.requests) == 1

            # Explicit manual annotate is preserved across subsequent observe calls
            fig_id = cats["action_figure"]["id"]
            call("POST", f"{api.url}/ego/annotate", {"entity": fig_id, "label": "hero_toy"})
            call("POST", f"{api.url}/ego/observe", {"prompts": ["hero toy"]})
            summary2 = call("GET", f"{api.url}/ego/summary")
            by_id = {o["id"]: o for o in summary2["objects"]}
            assert by_id[fig_id]["category"] == "hero_toy"
            assert by_id[fig_id]["label"] == "hero_toy"
        finally:
            api.stop()
            runtime.stop()
    finally:
        vlm.stop()
        port.stop()
        sam.stop()


@pytest.mark.parametrize("bowl_on_plate", [True, False])
def test_furniture_avoidance_and_pick_place_postconditions(monkeypatch, tmp_path, bowl_on_plate):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)

    # Wide dining table directly in front of robot: base must stay outside table box
    # while reaching bowl/plate well inside arm.reach_max - 0.04.
    scene_objs = [
        {
            "mask_key": "table",
            "center": (1.40, 0.00, 0.375),
            "size": (1.00, 1.40, 0.75),
            "rgb": (175, 145, 110),
            "sam_scores": {"table": 0.94},
        },
        {
            "mask_key": "bowl",
            "center": (1.28, 0.12, 0.79),  # 0.38m inside table front edge (x=0.90)
            "size": (0.12, 0.12, 0.08),
            "rgb": (240, 240, 240),
            "sam_scores": {"bowl": 0.90},
        },
        {
            "mask_key": "plate",
            "center": (1.28, -0.22, 0.76),
            "size": (0.20, 0.20, 0.02),
            "rgb": (245, 245, 245),
            "sam_scores": {"plate": 0.90},
        },
    ]
    port = _MockRobotPort(
        "steward-bot",
        [("head_camera", 320, 240, 60.0)],
        scene_objs,
        holding_always=True,
    )
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(
            sam_url,
            extra_vocab={"table": "table", "bowl": "bowl", "plate": "plate"},
        )
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_a3_pp", segmenter=seg, body="steward-bot")
        try:
            summary = call("GET", f"{api.url}/ego/summary")["objects"]
            bowl_id = next(o["id"] for o in summary if o["category"] == "bowl")
            plate_id = next(o["id"] for o in summary if o["category"] == "plate")

            bx, by, byaw = runtime._compute_stand_base(1.28, 0.12, target_z=0.79)
            supports = runtime._support_footprints_xy()
            assert runtime._base_clears_supports(bx, by, byaw, supports) is True
            _, r_chk, _ = runtime._target_to_planar(1.28, 0.12, 0.79, base_xy=(bx, by))
            assert r_chk <= runtime.spec.reach_max - 0.04 + 1e-4

            # Pick A3 postcondition
            r_pk = call("POST", f"{api.url}/ego/predict", {"skill": "pick", "params": {"target": bowl_id}})
            j_pk = call("POST", f"{api.url}/skill/run", {"receipt": r_pk["id"]})
            res_pk = call("POST", f"{api.url}/skill/wait", {"job": j_pk["id"], "timeoutS": 25.0})
            assert res_pk["state"] == "succeeded"
            post_pk = res_pk["postcondition"]
            assert post_pk["holding"] is True
            assert "lifted_dz_m" in post_pk and isinstance(post_pk["target_pos_after"], list)

            # Place A3 postcondition
            r_pl = call("POST", f"{api.url}/ego/predict", {"skill": "place", "params": {"on": plate_id}})
            # The mock gripper reports holding without moving geometry. Supply the scene seen after release.
            if bowl_on_plate:
                scene_objs[1]["center"] = (1.28, -0.22, 0.81)
            j_pl = call("POST", f"{api.url}/skill/run", {"receipt": r_pl["id"]})
            res_pl = call("POST", f"{api.url}/skill/wait", {"job": j_pl["id"], "timeoutS": 25.0})
            assert res_pl["state"] == ("succeeded" if bowl_on_plate else "failed")
            post_pl = res_pl["postcondition"]
            assert post_pl["verified"] is bowl_on_plate
            assert post_pl.get("requires_reobserve", False) is not bowl_on_plate
            assert post_pl["actual_on"] == (plate_id if bowl_on_plate else None)
            assert post_pl["holding_after"] is False
            assert isinstance(post_pl["placed_pos"], list)
            assert post_pl["off_target_m"] is not None
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_open_close_press_postconditions_and_close_grasp_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)

    # Drawer and button both placed cleanly inside initial forward head_camera FOV
    scene_objs = [
        {
            "mask_key": "drawer",
            "center": (1.45, 0.25, 0.90),  # front face at x = 1.275
            "size": (0.35, 0.50, 0.16),
            "rgb": (150, 120, 90),
            "sam_scores": {"drawer": 0.92},
        },
        {
            "mask_key": "button",
            "center": (1.35, -0.25, 0.90),  # front face at x = 1.325
            "size": (0.05, 0.05, 0.05),
            "rgb": (50, 200, 60),
            "sam_scores": {"button": 0.90},
        },
    ]
    port = _MockRobotPort(
        "steward-bot",
        [("head_camera", 320, 240, 72.0)],
        scene_objs,
        holding_always=True,
    )
    sam = _MockSam3Server(port.current_masks_for_rgb)

    orig_step = port._step_physics
    phase = {"close_done": False, "open_started": False, "open_done": False}

    def _custom_step(dt: float):
        orig_step(dt)
        # During close fallback: first poke uses gripper=close then opens,
        # then fallback opens->reaches->closes fingers on handle and pushes along +x.
        if not phase["close_done"] and not phase["open_started"]:
            n_opens = sum(1 for c in port.commands if c.get("gripper") == "open")
            if n_opens >= 2 and port.gripper_closed and port.odometry["x"] > 0.40:
                tx, ty, tz = port._tcp_pos()
                if math.hypot(tx - 1.275, ty - 0.25) < 0.35 and abs(tz - 0.90) < 0.20:
                    scene_objs[0]["center"] = (1.63, 0.25, 0.90)
                    phase["close_done"] = True
        elif phase["open_started"] and not phase["open_done"]:
            if port.gripper_closed and port.odometry["x"] > 0.30:
                tx, ty, tz = port._tcp_pos()
                if abs(ty - 0.25) < 0.35 and abs(tz - 0.90) < 0.20 and port.joints.get("reach", 0.0) < 0.55:
                    # Partial pull of 0.10m (< 0.12m threshold -> partial_warning=True)
                    cx, cy, cz = scene_objs[0]["center"]
                    scene_objs[0]["center"] = (cx - 0.10, cy, cz)
                    phase["open_done"] = True

    port._step_physics = _custom_step
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(
            sam_url,
            extra_vocab={"drawer": "drawer", "button": "button"},
        )
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_a3_ocp", segmenter=seg, body="steward-bot")
        try:
            summary = call("GET", f"{api.url}/ego/summary")["objects"]
            drawer_id = next(o["id"] for o in summary if o["category"] == "drawer")
            btn_id = next(o["id"] for o in summary if o["category"] == "button")

            # Press A3 postcondition
            r_pr = call("POST", f"{api.url}/ego/predict", {"skill": "press", "params": {"target": btn_id}})
            j_pr = call("POST", f"{api.url}/skill/run", {"receipt": r_pr["id"]})
            res_pr = call("POST", f"{api.url}/skill/wait", {"job": j_pr["id"], "timeoutS": 25.0})
            assert res_pr["state"] == "succeeded"
            post_pr = res_pr["postcondition"]
            assert isinstance(post_pr["pressed_pos"], list)
            assert post_pr["contact_confirmed"] is True
            assert post_pr["verified"] is False and post_pr["requires_reobserve"] is True
            assert post_pr["retracted_m"] >= 0.15

            # Close fallback: first poke yields <0.02m -> automatically grasps handle & pushes inward
            r_cl = call("POST", f"{api.url}/ego/predict", {"skill": "close", "params": {"target": drawer_id}})
            j_cl = call("POST", f"{api.url}/skill/run", {"receipt": r_cl["id"]})
            res_cl = call("POST", f"{api.url}/skill/wait", {"job": j_cl["id"], "timeoutS": 30.0})
            assert res_cl["state"] == "succeeded"
            assert phase["close_done"] is True
            assert res_cl["postcondition"]["handle_displacement_m"] >= 0.10
            assert res_cl["postcondition"]["verified"] is True
            assert res_cl["postcondition"]["partial_warning"] is False

            # Open partial_warning=True when displacement is between 0.08 and 0.12
            phase["open_started"] = True
            r_op = call("POST", f"{api.url}/ego/predict", {"skill": "open", "params": {"target": drawer_id}})
            j_op = call("POST", f"{api.url}/skill/run", {"receipt": r_op["id"]})
            res_op = call("POST", f"{api.url}/skill/wait", {"job": j_op["id"], "timeoutS": 25.0})
            assert res_op["state"] == "succeeded"
            assert phase["open_done"] is True
            assert 0.08 <= res_op["postcondition"]["handle_displacement_m"] < 0.12
            assert res_op["postcondition"]["partial_warning"] is True
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_base_detour_around_table_and_pressable_pick_redirect(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    monkeypatch.delenv("STEWARD_VLM_BASE_URL", raising=False)

    # Large table centered at (0.84, 0.0) size 1.24 x 0.84 -> x in [0.22..1.46], y in [-0.42..0.42].
    scene_objs = [
        {
            "mask_key": "table",
            "center": (0.84, 0.0, 0.37),
            "size": (1.24, 0.84, 0.74),
            "rgb": (175, 145, 110),
            "sam_scores": {"table": 0.95},
        },
        {
            "mask_key": "bowl",
            "center": (0.65, 0.22, 0.77),
            "size": (0.15, 0.15, 0.06),
            "rgb": (240, 240, 240),
            "sam_scores": {"bowl": 0.92},
        },
        {
            "mask_key": "plate",
            "center": (1.05, 0.04, 0.75),
            "size": (0.28, 0.28, 0.02),
            "rgb": (245, 245, 245),
            "sam_scores": {"plate": 0.92},
        },
        {
            "mask_key": "btn",
            "center": (1.42, 0.0, 0.92),
            "size": (0.04, 0.04, 0.03),
            "rgb": (60, 200, 70),
            "sam_scores": {"start button": 0.91},
        },
    ]
    port = _MockRobotPort(
        "steward-bot",
        [("head_camera", 320, 240, 75.0)],
        scene_objs,
        holding_always=True,
    )
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(
            sam_url,
            extra_vocab={"table": "table", "bowl": "bowl", "plate": "plate", "start button": "start_button"},
        )
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_detour", segmenter=seg, body="steward-bot")
        try:
            # Verify full furniture OBB corner detour even when RGB-D only saw tabletop surface (bottom_z ~ 0.70)
            tbl = next(o for o in runtime.objects.values() if o.category == "table")
            tbl.center = np.array([0.84, 0.0, 0.37], dtype=float)
            tbl.size = np.array([1.24, 0.84, 0.74], dtype=float)
            tbl.bottom_z = 0.70
            tbl.top_z = 0.74
            supports = runtime._support_footprints_xy()
            px0, py0, _ = (-0.20, 0.15, 0.0)
            px1, py1, yaw1 = runtime._compute_stand_base(1.05, 0.04, target_z=0.75)
            assert abs(px1 - 1.05) < 0.30 and py1 > 0.70
            path = runtime._plan_base_path_2d(px0, py0, px1, py1, supports)
            # Straight diagonal cuts corner of table -> path must include >=1 corner detour waypoint
            assert len(path) >= 2
            pts = [(px0, py0), *path]
            for a, b in zip(pts[:-1], pts[1:]):
                for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                    sx = a[0] + frac * (b[0] - a[0])
                    sy = a[1] + frac * (b[1] - a[1])
                    assert runtime._base_clears_supports(sx, sy, 0.0, supports, clearance=0.02, rotation_safe=True)

            # Driving via _drive_base routes cleanly around corner without hitting table footprint
            assert runtime._drive_base(px0, py0, 0.0) is True
            assert runtime._drive_base(px1, py1, yaw1) is True
            base_cmds = [c["base"] for c in port.commands if "base" in c]
            assert any(abs(b[1]) > 0.65 for b in base_cmds)

            # Predicting/running pick on a pure pressable start_button executes press instead of pull/grasp
            summary = call("GET", f"{api.url}/ego/summary")["objects"]
            btn_id = next(o["id"] for o in summary if o["category"] == "start_button")
            r_pk = call("POST", f"{api.url}/ego/predict", {"skill": "pick", "params": {"target": btn_id}})
            assert r_pk["feasible"] is True
            j_pk = call("POST", f"{api.url}/skill/run", {"receipt": r_pk["id"]})
            res_pk = call("POST", f"{api.url}/skill/wait", {"job": j_pk["id"], "timeoutS": 25.0})
            assert res_pk["state"] == "succeeded"
            assert "pressed_pos" in res_pk["postcondition"]
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_vlm_missing_prompt_generic_fallback_and_pressable_note(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    scene_objs = [
        {
            "mask_key": "giftbox",
            "center": (0.60, 0.10, 0.06),
            "size": (0.16, 0.16, 0.12),
            "rgb": (200, 45, 45),
            "sam_scores": {"giftbox": 0.90},
        },
        {
            "mask_key": "hero",
            "center": (0.58, -0.15, 0.05),
            "size": (0.06, 0.05, 0.09),
            "rgb": (210, 150, 35),
            # Bare prompt 'ironman' intentionally misses, generic 'action figure' succeeds
            "sam_scores": {"action figure": 0.88},
        },
        {
            "mask_key": "btn",
            "center": (0.50, 0.25, 0.15),
            "size": (0.03, 0.03, 0.02),
            "rgb": (25, 25, 25),
            "sam_scores": {"start button": 0.91},
        },
    ]
    port = _MockRobotPort("libero-mounted-panda", [("agentview", 128, 128, 55.0)], scene_objs)
    sam = _MockSam3Server(port.current_masks_for_rgb)

    def _vlm_resp(body, call_idx):
        prompt_text = body["messages"][1]["content"][0]["text"]
        out = {}
        for line in prompt_text.splitlines():
            if not line.startswith("[") or "size_m=[" not in line:
                continue
            idx_s = line.split("]", 1)[0][1:]
            sz_vals = [float(x) for x in line.split("size_m=[", 1)[1].split("]", 1)[0].split(",")]
            if max(sz_vals) >= 0.11:
                out[idx_s] = {"label": "giftbox", "color": "red", "note": "red square giftbox"}
            elif sz_vals[2] <= 0.04:
                out[idx_s] = {"label": "start button", "color": "black", "note": "lower right button"}
            else:
                out[idx_s] = {"label": "ironman", "color": "red", "note": "red-gold action figure"}
        if call_idx == 1:
            out["_missing_prompts"] = ["ironman"]
        return 200, {"choices": [{"message": {"content": json.dumps(out)}}]}

    vlm = _MockVlmServer(_vlm_resp)
    robot_url = port.start()
    sam_url = sam.start()
    vlm_url = vlm.start()
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", vlm_url)
    try:
        seg = _make_test_segmenter(
            sam_url,
            extra_vocab={"giftbox": "giftbox", "start button": "start_button", "ironman": "ironman"},
        )
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_fallback", segmenter=seg, body="libero-mounted-panda")
        try:
            summary = call("GET", f"{api.url}/ego/summary")["objects"]
            by_cat = {o["category"]: o for o in summary}
            assert "ironman" in by_cat
            assert "start_button" in by_cat
            assert "skill 'pick' or 'close'" in by_cat["start_button"]["notes"]
            assert len(vlm.requests) == 2

            # Solid irregular figure with protruding arms must NOT trigger hollow-container rim grasp
            fig_obj = runtime.objects[by_cat["ironman"]["id"]]
            xs = np.linspace(0.50, 0.70, 20)
            pts_solid = np.array(
                [[x, -0.15 + dy, 0.05 if abs(x - 0.60) < 0.03 else 0.10]
                 for x in xs for dy in (-0.044, -0.02, 0.0, 0.02, 0.044)],
                dtype=float,
            )
            fig_obj.points = pts_solid
            fig_obj.center = np.array([0.60, -0.15, 0.07], dtype=float)
            fig_obj.size = np.array([0.20, 0.088, 0.10], dtype=float)
            _, _, _, _, is_rim = runtime._select_grasp_pose(fig_obj)
            assert is_rim is False
        finally:
            api.stop()
            runtime.stop()
    finally:
        vlm.stop()
        port.stop()
        sam.stop()


def test_vlm_multibatch_secondary_camera_and_cabinet_shelf_promotion(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    scene_objs = [
        {
            "mask_key": "cab_upper",
            "center": (1.20, 0.00, 1.55),
            "size": (0.20, 0.05, 0.35),
            "rgb": (175, 175, 175),
            "sam_scores": {"cabinet": 0.90},
        },
    ]
    port = _MockRobotPort("robocasa-panda-omron", [("robot0_agentview_left", 256, 256, 55.0)], scene_objs, serve_cameras_routes=False, proprio_has_odom=False)
    sam = _MockSam3Server(port.current_masks_for_rgb)

    def _vlm_resp(body, call_idx):
        prompt_text = body["messages"][1]["content"][0]["text"]
        out = {}
        for line in prompt_text.splitlines():
            if not line.startswith("["):
                continue
            idx_s = line.split("]", 1)[0][1:]
            if "size_m=[0.4, 0.25, 0.02]" in line:
                out[idx_s] = {"label": "shelf", "color": "white", "note": "open upper cabinet shelf"}
            elif "size_m=[0.35," in line:
                out[idx_s] = {"label": "open fridge door", "color": "gray", "note": "open hinged door"}
            elif "size_m=[0.2," in line:
                out[idx_s] = {"label": "cabinet", "color": "gray", "note": "upper cabinet side"}
            else:
                out[idx_s] = {"label": "drawer", "color": "beige", "note": "small drawer"}
        return 200, {"choices": [{"message": {"content": json.dumps(out)}}]}

    vlm = _MockVlmServer(_vlm_resp)
    robot_url = port.start()
    sam_url = sam.start()
    vlm_url = vlm.start()
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", vlm_url)
    try:
        seg = _make_test_segmenter(sam_url, extra_vocab={"cabinet": "cabinet", "counter": "counter", "drawer": "drawer"})
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_multi_vlm", segmenter=seg, body="robocasa-panda-omron")
        try:
            vlm.requests.clear()
            runtime.objects.clear()
            runtime._vlm_grounder.clear_cache()
            # Build 15 objects in cam_left (triggering 2 primary batches) + 1 door visible only in cam_right
            runtime.objects["e:1"] = _TrackedObject(
                id="e:1", category="cabinet", categories={"cabinet": 0.9}, prompts=["cabinet"],
                prompt_scores={"cabinet": 0.9}, center=np.array([1.20, 0.0, 1.55]),
                size=np.array([0.20, 0.05, 0.35]), yaw=0.0, top_z=1.72, bottom_z=1.37,
                interior_z=None, rim_z=None, color="gray", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="cam_left",
                cam_bboxes={"cam_left": (10, 10, 50, 90)},
            )
            runtime.objects["e:2"] = _TrackedObject(
                id="e:2", category="counter", categories={"counter": 0.7}, prompts=["counter"],
                prompt_scores={"counter": 0.7}, center=np.array([1.30, 0.0, 1.42]),
                size=np.array([0.40, 0.25, 0.02]), yaw=0.0, top_z=1.43, bottom_z=1.41,
                interior_z=None, rim_z=None, color="white", affordances=["support-surface"],
                confidence=0.7, uncertainty_m=0.01, last_seen=0.5, camera="cam_left",
                cam_bboxes={"cam_left": (20, 40, 110, 60)},
            )
            for k in range(3, 16):
                runtime.objects[f"e:{k}"] = _TrackedObject(
                    id=f"e:{k}", category="drawer", categories={"drawer": 0.75}, prompts=["drawer"],
                    prompt_scores={"drawer": 0.75}, center=np.array([1.25, -0.3 + 0.04 * k, 0.80]),
                    size=np.array([0.08, 0.08, 0.08]), yaw=0.0, top_z=0.84, bottom_z=0.76,
                    interior_z=None, rim_z=None, color="beige", affordances=["pullable"],
                    confidence=0.75, uncertainty_m=0.01, last_seen=0.5, camera="cam_left",
                    cam_bboxes={"cam_left": (10 + (k % 5) * 35, 100 + (k // 5) * 30, 35 + (k % 5) * 35, 125 + (k // 5) * 30)},
                )
            runtime.objects["e:99"] = _TrackedObject(
                id="e:99", category="cabinet", categories={"cabinet": 0.82}, prompts=["cabinet"],
                prompt_scores={"cabinet": 0.82}, center=np.array([-1.40, -0.90, 0.85]),
                size=np.array([0.35, 0.06, 0.75]), yaw=0.0, top_z=1.22, bottom_z=0.47,
                interior_z=None, rim_z=None, color="gray", affordances=["pullable"],
                confidence=0.82, uncertainty_m=0.01, last_seen=0.5, camera="cam_right",
                cam_bboxes={"cam_right": (80, 40, 160, 210)},
            )
            runtime.stamp = 0.5
            rgb_blank = np.full((256, 256, 3), 180, dtype=np.uint8)
            cam_pose_left = {"p": [0.0, 0.0, 1.0], "q": [1.0, 0.0, 0.0, 0.0]}
            cam_pose_right = {"p": [0.0, -0.90, 1.0], "q": [0.0, 0.0, 0.0, 1.0]}
            runtime._apply_vlm_grounding(
                {"cam_left": (rgb_blank, cam_pose_left, 60.0), "cam_right": (rgb_blank, cam_pose_right, 60.0)},
                list(runtime.objects.values()),
                ["cabinet", "fridge door"],
                {"cabinet": "cabinet", "counter": "counter", "drawer": "drawer"},
                threshold=0.20,
            )
            # 2 primary batches (12 + 3) + 1 secondary camera batch for e:99 = 3 VLM requests
            assert len(vlm.requests) == 3
            assert runtime.objects["e:2"].category == "cabinet_shelf"
            assert runtime.objects["e:99"].category in ("open_fridge_door", "fridge_door")
            q_cab = call("GET", f"{api.url}/ego/query?category=cabinet")["objects"]
            assert any(o["id"] == "e:2" for o in q_cab)

            # Verify cam_views prefers overview camera with larger foreground bbox pixel area & demotes stale VLM label
            vlm.requests.clear()
            runtime.objects.clear()
            runtime._vlm_grounder.clear_cache()
            runtime.objects["e:200"] = _TrackedObject(
                id="e:200", category="upper_cabinet", categories={"upper_cabinet": 0.9}, prompts=["upper cabinet"],
                prompt_scores={"upper cabinet": 0.9}, center=np.array([1.20, 0.0, 1.55]),
                size=np.array([0.20, 0.05, 0.35]), yaw=0.0, top_z=1.72, bottom_z=1.37,
                interior_z=None, rim_z=None, color="gray", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_far": (20, 20, 40, 40), "cam_close": (20, 20, 100, 120)},
                vlm_verified=True, vlm_label="upper_cabinet",
            )
            runtime.objects["e:201"] = _TrackedObject(
                id="e:201", category="counter", categories={"counter": 0.7}, prompts=["counter"],
                prompt_scores={"counter": 0.7}, center=np.array([1.30, 0.0, 1.40]),
                size=np.array([0.40, 0.25, 0.03]), yaw=0.0, top_z=1.415, bottom_z=1.385,
                interior_z=None, rim_z=None, color="white", affordances=["support-surface"],
                confidence=0.7, uncertainty_m=0.01, last_seen=0.5, camera="cam_far",
                cam_bboxes={"cam_far": (50, 50, 70, 60), "cam_close": (50, 50, 150, 85)},
            )
            seen_cams: list[str] = []

            def _track_cam(img, som_boxes, prompts, *, cfg=None, **_kw):
                seen_cams.append("far" if max((b.bbox[2] - b.bbox[0]) for b in som_boxes) <= 25 else "close")
                return VlmGroundResult(annotations={
                    "e:201": VlmBoxAnnotation(label="shelf", color="white", note="flat white horizontal board"),
                })

            with monkeypatch.context() as mp_cam:
                mp_cam.setattr(runtime._vlm_grounder, "ground", _track_cam)
                runtime._apply_vlm_grounding(
                    {"cam_far": (rgb_blank, cam_pose_left, 60.0), "cam_close": (rgb_blank, cam_pose_left, 60.0)},
                    list(runtime.objects.values()),
                    ["cabinet", "counter"],
                    {"cabinet": "cabinet", "counter": "counter", "shelf": "shelf"},
                    threshold=0.20,
                )
            assert seen_cams == ["close"]
            assert runtime.objects["e:201"].category == "cabinet_shelf"
            # Verify stale vlm_label demotion when corrected
            e200 = runtime.objects["e:200"]
            e200.vlm_verified = False
            with monkeypatch.context() as mp_fix:
                mp_fix.setattr(
                    runtime._vlm_grounder,
                    "ground",
                    lambda img, boxes, pr, **kw: VlmGroundResult(annotations={
                        "e:200": VlmBoxAnnotation(label="cabinet door", color="blue", note="blue upper door"),
                    }),
                )
                runtime._apply_vlm_grounding(
                    {"cam_close": (rgb_blank, cam_pose_left, 60.0)},
                    [e200],
                    ["cabinet door"],
                    {"cabinet door": "cabinet_door"},
                    threshold=0.20,
                )
            assert e200.category == "cabinet_door"
            assert e200.categories["upper_cabinet"] <= 0.25

            # Verify missing=[] still triggers SAM generic fallback when requested target is unmatched
            e201 = runtime.objects["e:201"]
            e200.vlm_verified = True
            e201.vlm_verified = True
            sam_calls: list[list[str]] = []

            def _mock_sam_fb(rgb_i, req_p, th, **kw):
                sam_calls.append(list(req_p))
                return []

            with monkeypatch.context() as mp_fb:
                mp_fb.setattr(runtime, "_sam_client", lambda: object())
                mp_fb.setattr(runtime, "_run_sam3_chunked", _mock_sam_fb)
                mp_fb.setitem(runtime._last_rgbd, "cam_close", {
                    "rgb": rgb_blank,
                    "depth": np.ones((256, 256), dtype=np.float32),
                    "fovy": 60.0,
                    "header": {},
                })
                mp_fb.setattr(
                    runtime._vlm_grounder,
                    "ground",
                    lambda img, boxes, pr, **kw: VlmGroundResult(annotations={
                        "e:201": VlmBoxAnnotation(label="shelf", color="white", note="shelf"),
                    }),
                )
                runtime._apply_vlm_grounding(
                    {"cam_close": (rgb_blank, cam_pose_left, 60.0)},
                    [e200, e201],
                    ["jessie", "cabinet"],
                    {"cabinet": "cabinet", "shelf": "shelf", "jessie": "jessie"},
                    threshold=0.20,
                )
            assert any("jessie" in c for c in sam_calls)
            assert any("action figure" in c for c in sam_calls)
        finally:
            api.stop()
            runtime.stop()
    finally:
        vlm.stop()
        port.stop()
        sam.stop()


def test_relative_size_ranks_and_drawer_normal_and_compact_relations(tmp_path):
    from steward.ego.vlm_grounder import compute_relative_size_ranks
    from test_universal_runtime import _box_points_grid

    ranks = compute_relative_size_ranks([
        ("e:2", "bowl", (0.221, 0.211, 0.056)),
        ("e:3", "bowl", (0.172, 0.161, 0.057)),
        ("e:4", "bowl", (0.103, 0.097, 0.058)),
        ("e:5", "cup", (0.119, 0.115, 0.061)),
        ("e:6", "cup", (0.121, 0.114, 0.060)),
    ])
    assert ranks["e:4"]["label"] == "smallest" and ranks["e:4"]["rank"] == 1
    assert ranks["e:3"]["label"] == "middle" and ranks["e:3"]["rank"] == 2
    assert ranks["e:2"]["label"] == "largest" and ranks["e:2"]["rank"] == 3
    # Identical-size cups must NOT receive spurious size ranks
    assert "e:5" not in ranks and "e:6" not in ranks

    class _DummyLink:
        def proprioception(self):
            return {"stamp": 0.0, "odometry": {"x": -0.30, "y": 0.10, "yaw": 0.0}, "joints": {}, "gripper": {"state": "open", "holding": False}}

    rt = UniversalEgoRuntime(_DummyLink(), body="steward-bot", out_dir=tmp_path / "r1_checks")
    rt.odometry = {"x": -0.30, "y": 0.10, "yaw": 0.0}
    rt.objects["e:1"] = _TrackedObject(
        id="e:1", category="table", categories={"table": 0.9}, prompts=["table"],
        prompt_scores={"table": 0.9}, center=np.array([0.81, 0.0, 0.45]),
        size=np.array([1.13, 0.77, 0.60]), yaw=0.0, top_z=0.75, bottom_z=0.15,
        interior_z=None, rim_z=None, color="beige", affordances=["support-surface"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0,
    )
    rt.objects["e:2"] = _TrackedObject(
        id="e:2", category="bowl", categories={"bowl": 0.9}, prompts=["bowl"],
        prompt_scores={"bowl": 0.9}, center=np.array([0.64, -0.03, 0.78]),
        size=np.array([0.221, 0.211, 0.056]), yaw=0.0, top_z=0.81, bottom_z=0.754,
        interior_z=0.757, rim_z=0.81, color="white", affordances=["graspable", "support-surface", "container"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, notes="medium white bowl",
    )
    rt.objects["e:3"] = _TrackedObject(
        id="e:3", category="bowl", categories={"bowl": 0.9}, prompts=["bowl"],
        prompt_scores={"bowl": 0.9}, center=np.array([0.64, 0.22, 0.78]),
        size=np.array([0.172, 0.161, 0.057]), yaw=0.0, top_z=0.81, bottom_z=0.754,
        interior_z=0.757, rim_z=0.81, color="white", affordances=["graspable", "support-surface", "container"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, notes="smaller white bowl",
    )
    rt.objects["e:4"] = _TrackedObject(
        id="e:4", category="bowl", categories={"bowl": 0.9}, prompts=["bowl"],
        prompt_scores={"bowl": 0.9}, center=np.array([0.64, -0.24, 0.78]),
        size=np.array([0.103, 0.097, 0.058]), yaw=0.0, top_z=0.81, bottom_z=0.753,
        interior_z=0.753, rim_z=0.81, color="white", affordances=["graspable", "support-surface", "container"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, notes="small white bowl",
    )
    summary = {o["id"]: o for o in rt.summary()["objects"]}
    assert summary["e:2"]["sizeRank"] == "3/3 (largest)"
    assert "largest (3/3)" in summary["e:2"]["notes"] and "medium" not in summary["e:2"]["notes"]
    assert summary["e:3"]["sizeRank"] == "2/3 (middle)"
    assert "middle (2/3)" in summary["e:3"]["notes"] and "smaller" not in summary["e:3"]["notes"]
    assert summary["e:4"]["sizeRank"] == "1/3 (smallest)"

    # Off-plate cup (18cm from diagonal plate center) must map to table, not plate!
    rt.objects["e:plate"] = _TrackedObject(
        id="e:plate", category="plate", categories={"plate": 0.9}, prompts=["plate"],
        prompt_scores={"plate": 0.9}, center=np.array([1.09, 0.025, 0.764]),
        size=np.array([0.274, 0.268, 0.017]), yaw=math.radians(-68.8), top_z=0.772, bottom_z=0.755,
        interior_z=None, rim_z=None, color="white", affordances=["graspable", "support-surface", "container"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0,
    )
    rt.objects["e:cup"] = _TrackedObject(
        id="e:cup", category="cup", categories={"cup": 0.9}, prompts=["cup"],
        prompt_scores={"cup": 0.9}, center=np.array([0.911, 0.010, 0.803]),
        size=np.array([0.119, 0.115, 0.061]), yaw=0.0, top_z=0.833, bottom_z=0.772,
        interior_z=0.775, rim_z=0.833, color="red", affordances=["graspable", "support-surface", "container"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0,
    )
    rt._update_relations()
    assert rt.objects["e:cup"].on == "e:1"

    # Drawer retaining front_normal (0, -1) never pokes sideways from +x when closing
    dr_pts, _ = _box_points_grid((-0.55, 0.71, 0.68), (0.54, 0.40, 0.17), step=0.04)
    rt.objects["e:drawer"] = _TrackedObject(
        id="e:drawer", category="drawer", categories={"drawer": 1.0}, prompts=["drawer"],
        prompt_scores={"drawer": 1.0}, center=np.array([-0.55, 0.71, 0.68]),
        size=np.array([0.54, 0.40, 0.17]), yaw=0.0, top_z=0.767, bottom_z=0.593,
        interior_z=None, rim_z=None, color="beige", affordances=["pullable", "support-surface", "container"],
        confidence=1.0, uncertainty_m=0.01, last_seen=0.0, points=dr_pts, front_normal=(0.0, -1.0),
    )
    _, _, _, fnx, fny = rt._select_front_point(rt.objects["e:drawer"], prefer_protrusion=False, base_xy=(0.0, 0.50))
    assert fny < -0.90 and abs(fnx) < 0.25

    # Open drawer keeps its drawer identity even when VLM guesses generic clutter like toy/mat
    from steward.ego.universal_runtime import _is_valid_vlm_annotation

    assert _is_valid_vlm_annotation("toy", "toy", rt.objects["e:drawer"]) is False
    assert _is_valid_vlm_annotation("mat", "blue_rectangular_mat", rt.objects["e:drawer"]) is False
    assert _is_valid_vlm_annotation("drawer", "drawer", rt.objects["e:drawer"]) is True
    assert _is_valid_vlm_annotation("handle", "drawer_handle", rt.objects["e:drawer"]) is True

    # Open drawer close-point ignores asymmetric corner/bottom bleed and stays centered at safe front height
    asym_pts, _ = _box_points_grid((-0.55, 0.71, 0.65), (0.55, 0.40, 0.12), step=0.04)
    corner_noise, _ = _box_points_grid((-0.36, 0.505, 0.60), (0.04, 0.02, 0.02), step=0.01)
    rt.objects["e:drawer"].points = np.vstack([asym_pts, corner_noise])
    rt.objects["e:drawer"].center = np.array([-0.55, 0.71, 0.65])
    rt.objects["e:drawer"].size = np.array([0.55, 0.40, 0.12])
    rt.objects["e:drawer"].bottom_z = 0.593
    rt.objects["e:drawer"].top_z = 0.712
    rt.objects["e:drawer"].handle_z = 0.682
    dhx, _, dhz, _, dny = rt._select_front_point(rt.objects["e:drawer"], prefer_protrusion=True, base_xy=(-0.33, 0.10))
    assert dny < -0.90 and abs(dhx - (-0.55)) <= 0.06 and abs(dhz - 0.682) <= 0.01
    chx, _, chz, _, cny = rt._select_front_point(rt.objects["e:drawer"], prefer_protrusion=False, base_xy=(-0.33, 0.10))
    assert cny < -0.90 and abs(chx - (-0.55)) <= 0.05 and chz >= 0.640
def test_abstract_destination_marker_promotion_and_physical_overwrite_guard(monkeypatch, tmp_path):
    """VLM cannot overwrite a matching physical object with 'target', and compact markers promote to 'target'."""
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    port = _MockRobotPort("metaworld-sawyer", [("corner", 128, 128, 55.0)], [])
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(sam_url, extra_vocab={"red cylinder": "red_cylinder", "circle": "circle"})
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_abs", segmenter=seg, body="metaworld-sawyer")
        try:
            runtime.objects.clear()
            runtime.stamp = 0.5
            runtime.objects["e:1"] = _TrackedObject(
                id="e:1", category="red_cylinder", categories={"red_cylinder": 0.9}, prompts=["red cylinder"],
                prompt_scores={"red cylinder": 0.9}, center=np.array([-0.05, -0.04, 0.02]),
                size=np.array([0.04, 0.04, 0.04]), yaw=0.0, top_z=0.04, bottom_z=0.0,
                interior_z=None, rim_z=None, color="red", affordances=["graspable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="corner",
                cam_bboxes={"corner": (20, 40, 40, 60)},
            )
            runtime.objects["e:3"] = _TrackedObject(
                id="e:3", category="circle", categories={"circle": 0.6}, prompts=["circle"],
                prompt_scores={"circle": 0.6}, center=np.array([0.06, 0.14, 0.16]),
                size=np.array([0.035, 0.02, 0.034]), yaw=0.0, top_z=0.177, bottom_z=0.143,
                interior_z=None, rim_z=None, color="blue", affordances=["graspable"],
                confidence=0.6, uncertainty_m=0.01, last_seen=0.5, camera="corner",
                cam_bboxes={"corner": (70, 30, 88, 48)},
            )
            rgb_b = np.full((128, 128, 3), 180, dtype=np.uint8)
            cam_pose = {"p": [0.0, -0.5, 0.5], "q": [1.0, 0.0, 0.0, 0.0]}
            monkeypatch.setenv("STEWARD_VLM_BASE_URL", "http://127.0.0.1:9/v1")
            with monkeypatch.context() as mp:
                # Simulate mis-annotated e:1='target' and generic e:3='ball'
                mp.setattr(
                    runtime._vlm_grounder,
                    "ground",
                    lambda img, boxes, pr, **kw: VlmGroundResult(annotations={
                        "e:1": VlmBoxAnnotation(label="target", color="red", note="red cylinder"),
                        "e:3": VlmBoxAnnotation(label="ball", color="blue", note="blue ball marker"),
                    }),
                )
                runtime._apply_vlm_grounding(
                    {"corner": (rgb_b, cam_pose, 55.0)},
                    list(runtime.objects.values()),
                    ["red cylinder", "target"],
                    {"red cylinder": "red_cylinder", "circle": "circle"},
                    threshold=0.20,
                    allow_rescan=False,
                )
            assert runtime.objects["e:1"].category == "red_cylinder"
            assert runtime.objects["e:3"].category == "target"

            # Sparse-bleed stretched marker (e.g. 2 wall pixels stretching size[0]=0.21) also promotes & recenters onto dense core
            xs_c, zs_c = np.meshgrid(np.linspace(0.012, 0.046, 5), np.linspace(0.065, 0.101, 5))
            core_pts = np.stack([xs_c.ravel(), np.full(xs_c.size, 0.114), zs_c.ravel()], axis=1)
            bleed_pts = np.vstack([core_pts, np.array([[0.18, 0.25, 0.05], [0.19, 0.26, 0.05]])])
            runtime.objects["e:3"] = _TrackedObject(
                id="e:3", category="circle", categories={"circle": 0.6}, prompts=["circle"],
                prompt_scores={"circle": 0.6}, center=np.array([0.088, 0.187, 0.082]),
                size=np.array([0.21, 0.036, 0.038]), yaw=0.9, top_z=0.101, bottom_z=0.050,
                interior_z=None, rim_z=None, color="blue", affordances=["graspable"],
                confidence=0.6, uncertainty_m=0.01, last_seen=0.5, camera="corner",
                points=bleed_pts, cam_bboxes={"corner": (70, 30, 88, 48)},
            )
            with monkeypatch.context() as mp:
                mp.setattr(runtime._vlm_grounder, "ground", lambda img, boxes, pr, **kw: VlmGroundResult(annotations={}))
                runtime._apply_vlm_grounding(
                    {"corner": (rgb_b, cam_pose, 55.0)},
                    list(runtime.objects.values()),
                    ["red cylinder", "target"],
                    {"red cylinder": "red_cylinder", "circle": "circle"},
                    threshold=0.20,
                    allow_rescan=False,
                )
            assert runtime.objects["e:3"].category == "target"
            assert float(runtime.objects["e:3"].size.max()) <= 0.10
            assert float(runtime.objects["e:3"].center[0]) < 0.06
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_vlm_physical_consistency_robot_eviction_and_sliver_dedup(monkeypatch, tmp_path):
    from steward.ego.universal_runtime import _is_valid_vlm_annotation

    flat_plate = _TrackedObject(
        id="e:1", category="bowl", categories={"bowl": 0.6}, prompts=["bowl"],
        prompt_scores={"bowl": 0.6}, center=np.array([0.70, 0.20, 0.0]),
        size=np.array([0.12, 0.12, 0.011]), yaw=0.0, top_z=0.005, bottom_z=-0.005,
        interior_z=None, rim_z=None, color="white", affordances=["graspable"],
        confidence=0.6, uncertainty_m=0.01, last_seen=0.0, camera="agentview",
    )
    assert _is_valid_vlm_annotation("bowl", "bowl", flat_plate) is False
    assert _is_valid_vlm_annotation("can", "can", flat_plate) is False
    assert _is_valid_vlm_annotation("plate", "plate", flat_plate) is True

    broad_table = _TrackedObject(
        id="e:2", category="counter", categories={"counter": 0.8}, prompts=["counter"],
        prompt_scores={"counter": 0.8}, center=np.array([0.52, -0.02, 0.05]),
        size=np.array([0.52, 0.43, 0.13]), yaw=0.0, top_z=0.12, bottom_z=-0.01,
        interior_z=None, rim_z=None, color="gray", affordances=["support-surface"],
        confidence=0.8, uncertainty_m=0.01, last_seen=0.0, camera="agentview",
    )
    assert _is_valid_vlm_annotation("plate", "plate", broad_table) is False
    assert _is_valid_vlm_annotation("table", "table", broad_table) is True

    basket_obj = _TrackedObject(
        id="e:3", category="basket", categories={"basket": 0.8}, prompts=["basket"],
        prompt_scores={"basket": 0.8}, center=np.array([0.60, 0.25, 0.07]),
        size=np.array([0.17, 0.15, 0.13]), yaw=0.0, top_z=0.14, bottom_z=0.01,
        interior_z=0.03, rim_z=0.14, color="white", affordances=["container"],
        confidence=0.8, uncertainty_m=0.01, last_seen=0.0, camera="agentview",
    )
    assert _is_valid_vlm_annotation("alphabet_soup", "alphabet_soup", basket_obj) is False
    assert _is_valid_vlm_annotation("basket", "basket", basket_obj) is True

    tall_bottle = _TrackedObject(
        id="e:4", category="bottle", categories={"bottle": 0.8}, prompts=["bottle"],
        prompt_scores={"bottle": 0.8}, center=np.array([0.66, -0.10, 0.09]),
        size=np.array([0.053, 0.032, 0.140]), yaw=0.0, top_z=0.16, bottom_z=0.02,
        interior_z=None, rim_z=None, color="white", affordances=["graspable"],
        confidence=0.8, uncertainty_m=0.01, last_seen=0.0, camera="agentview",
    )
    assert _is_valid_vlm_annotation("soup", "soup", tall_bottle) is False
    assert _is_valid_vlm_annotation("bottle", "bottle", tall_bottle) is True

    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    port = _MockRobotPort("libero-mounted-panda", [("agentview", 128, 128, 45.0)], [])
    sam = _MockSam3Server(port.current_masks_for_rgb)
    vlm = _MockVlmServer(lambda b, c: (200, {"choices": [{"message": {"content": "{}"}}]}))
    r_url, s_url, v_url = port.start(), sam.start(), vlm.start()
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", v_url)
    try:
        seg = _make_test_segmenter(s_url, extra_vocab={"car wheel": "car_wheel", "can": "can", "basket": "basket"})
        from steward.cli import _start_ego
        runtime, api = _start_ego(r_url, 0, tmp_path / "ego_evict", segmenter=seg, body="libero-mounted-panda")
        try:
            # Verify sliver merge + duplicate suppression in _fuse_frame_instances
            can_rec = {
                "category": "can", "categories": {"can": 0.85}, "confidence": 0.85,
                "prompts": ["can"], "prompt_scores": {"can": 0.85},
                "center": np.array([0.55, -0.10, 0.05]), "size": np.array([0.06, 0.06, 0.08]),
                "yaw": 0.0, "top_z": 0.09, "bottom_z": 0.01, "interior_z": None, "rim_z": None,
                "color": "red", "affordances": ["graspable"], "range": 0.8, "camera": "agentview",
                "uncertainty_m": 0.01, "points": np.zeros((10, 3)), "cam_bboxes": {"agentview": (20, 20, 40, 50)},
            }
            sliver_rec = {
                "category": "can", "categories": {"can": 0.92}, "confidence": 0.92,
                "prompts": ["soup can"], "prompt_scores": {"soup can": 0.92},
                "center": np.array([0.56, -0.10, 0.045]), "size": np.array([0.05, 0.009, 0.055]),
                "yaw": 0.0, "top_z": 0.072, "bottom_z": 0.017, "interior_z": None, "rim_z": None,
                "color": "red", "affordances": ["graspable"], "range": 0.8, "camera": "agentview",
                "uncertainty_m": 0.01, "points": np.zeros((6, 3)),
            }
            fused = runtime._fuse_frame_instances([sliver_rec, can_rec], 1.0)
            assert len(fused) == 1
            assert float(fused[0].size[1]) >= 0.05
            assert "soup can" in fused[0].prompts

            # Verify VLM robot-part eviction near robot base footprint & no respawn
            mount_rec = {
                "category": "car_wheel", "categories": {"car_wheel": 0.8}, "confidence": 0.8,
                "prompts": ["car wheel"], "prompt_scores": {"car wheel": 0.8},
                "center": np.array([0.24, -0.13, 0.02]), "size": np.array([0.09, 0.08, 0.05]),
                "yaw": 0.0, "top_z": 0.045, "bottom_z": -0.005, "interior_z": None, "rim_z": None,
                "color": "black", "affordances": ["graspable"], "range": 0.9, "camera": "agentview",
                "uncertainty_m": 0.01, "points": np.array([[0.24, -0.13, 0.02]] * 8),
                "cam_bboxes": {"agentview": (40, 10, 58, 28)},
            }
            spawned = runtime._fuse_frame_instances([mount_rec], 1.5)
            assert len(spawned) == 1
            mid = spawned[0].id
            rgb_b = np.full((128, 128, 3), 160, dtype=np.uint8)
            cp = runtime._camera_pose("agentview")
            with monkeypatch.context() as mp_r:
                mp_r.setattr(
                    runtime._vlm_grounder, "ground",
                    lambda *a, **kw: VlmGroundResult(annotations={
                        mid: VlmBoxAnnotation(label="robot gripper", color="black", note="robot mount gripper"),
                        fused[0].id: VlmBoxAnnotation(label="alphabet soup", color="blue", note="blue-top soup can"),
                    }),
                )
                runtime._apply_vlm_grounding({"agentview": (rgb_b, cp, 45.0)}, [spawned[0], fused[0]], ["bowl"], {}, threshold=0.2)
            assert mid not in runtime.objects
            assert any(d["id"] == mid and "vlm_robot_part" in d["reason"] for d in runtime.dropped_records)
            respawn = runtime._fuse_frame_instances([mount_rec], 2.0)
            assert respawn == []
        finally:
            api.stop()
            runtime.stop()
    finally:
        vlm.stop()
        port.stop()
        sam.stop()


def test_r2_vlm_structural_guards_dual_image_subfragment_and_height_preserve(monkeypatch, tmp_path):
    from steward.ego.universal_runtime import _is_valid_vlm_annotation

    # 1. Partial/truncated & stringified JSON recovery + dual-image + structural-only hints
    boxes = [
        SomBox(1, "e:1", (10, 10, 50, 60), "drawer", "black", (0.24, 0.19, 0.20)),
        SomBox(2, "e:2", (60, 20, 90, 55), "car_wheel", "black", (0.09, 0.08, 0.05)),
        SomBox(3, "e:3", (95, 25, 115, 50), "soup_can", "red", (0.06, 0.03, 0.09)),
    ]
    truncated_raw = (
        '{"1": "{\\"label\\": \\"drawer\\", \\"color\\": \\"black\\", \\"note\\": \\"black drawer\\"}", '
        '"2": {"label": "robot gripper", "color": "black", "note": "gripper fingers"}, '
        '"3": {"label": "alphabet soup", "color": "red", "note": "cut off mid str'
    )
    anns_rec, _ = parse_vlm_response(truncated_raw, boxes)
    assert anns_rec["e:1"].label == "drawer"
    assert anns_rec["e:2"].label == "robot gripper"
    assert "e:3" not in anns_rec

    sent_payloads: list[dict] = []

    def _capture_dual(url, headers, body, timeout_s):
        payload = json.loads(body.decode("utf-8"))
        sent_payloads.append(payload)
        return json.dumps({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "1": {"label": "drawer", "color": "black", "note": "wooden drawer"},
                        "2": {"label": "robot gripper", "color": "black", "note": "robot gripper"},
                        "3": {"label": "alphabet soup", "color": "blue", "note": "soup can"},
                    })
                }
            }]
        }).encode("utf-8")

    g = VlmGrounder(transport=_capture_dual)
    cfg = VlmConfig(base_url="http://127.0.0.1:9999/v1")
    rgb_a = np.full((128, 128, 3), 120, dtype=np.uint8)
    rgb_b = np.full((128, 128, 3), 150, dtype=np.uint8)
    g.ground(rgb_a, boxes, ["black bowl", "alphabet soup"], cfg=cfg, secondary_views=[("wrist", rgb_b, [boxes[2]])])
    assert len(sent_payloads) == 1
    user_content = sent_payloads[0]["messages"][1]["content"]
    assert len(user_content) == 2  # text + single SBS high-res image (MAIN VIEW | CLOSEUP VIEW)
    img_url = user_content[1]["image_url"]["url"]
    assert user_content[1]["image_url"]["detail"] == "high"
    import base64 as _b64
    sbs_img = Image.open(io.BytesIO(_b64.b64decode(img_url.split(",", 1)[1])))
    assert sbs_img.width > 900  # primary panel (>=512) + 6px gap + closeup panel (>=420)
    prompt_txt = user_content[0]["text"]
    assert "hint=drawer" in prompt_txt
    assert "car_wheel" not in prompt_txt and "soup_can" not in prompt_txt

    # 2. _is_valid_vlm_annotation: drawer protection, upright >=4.2cm packet rejection, oversized bowl rejection
    drawer_obj = _TrackedObject(
        id="e:10", category="drawer", categories={"drawer": 0.9}, prompts=["drawer"],
        prompt_scores={"drawer": 0.9}, center=np.array([0.45, 0.20, 0.10]),
        size=np.array([0.24, 0.19, 0.19]), yaw=0.0, top_z=0.195, bottom_z=0.005,
        interior_z=None, rim_z=None, color="black", affordances=["pullable", "container"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, camera="agentview",
    )
    assert _is_valid_vlm_annotation("black_bowl", "black bowl", drawer_obj) is False
    assert _is_valid_vlm_annotation("fork", "fork", drawer_obj) is False
    assert _is_valid_vlm_annotation("drawer", "drawer", drawer_obj) is True

    soup_obj = _TrackedObject(
        id="e:11", category="soup_can", categories={"soup_can": 0.9}, prompts=["soup can"],
        prompt_scores={"soup can": 0.9}, center=np.array([0.50, -0.24, 0.05]),
        size=np.array([0.054, 0.014, 0.054]), yaw=0.0, top_z=0.076, bottom_z=0.022,
        interior_z=None, rim_z=None, color="red", affordances=["graspable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, camera="agentview",
    )
    assert _is_valid_vlm_annotation("packet", "packet", soup_obj) is False
    assert _is_valid_vlm_annotation("soup_can", "soup can", soup_obj) is True

    # 3. Sub-fragment containment merge + top-down standing body height preservation + rescan guard
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    port = _MockRobotPort("libero-mounted-panda", [("agentview", 128, 128, 45.0)], [])
    sam = _MockSam3Server(port.current_masks_for_rgb)
    vlm = _MockVlmServer(lambda b, c: (200, {"choices": [{"message": {"content": "{}"}}]}))
    r_url, s_url, v_url = port.start(), sam.start(), vlm.start()
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", v_url)
    try:
        seg = _make_test_segmenter(s_url, extra_vocab={"bottle": "bottle", "soup can": "soup_can"})
        from steward.cli import _start_ego
        runtime, api = _start_ego(r_url, 0, tmp_path / "ego_r2_subfrag", segmenter=seg, body="libero-mounted-panda")
        try:
            body_pts = np.array(
                [[0.704 + dx, -0.198 + dy, z]
                 for z in np.linspace(0.005, 0.130, 12)
                 for dx in (-0.02, 0.02) for dy in (-0.015, 0.015)],
                dtype=float,
            )
            full_bottle = {
                "category": "bottle", "categories": {"bottle": 0.9}, "confidence": 0.9,
                "prompts": ["bottle"], "prompt_scores": {"bottle": 0.9},
                "center": np.array([0.704, -0.198, 0.070]), "size": np.array([0.051, 0.041, 0.129]),
                "yaw": 0.0, "top_z": 0.134, "bottom_z": 0.005, "interior_z": None, "rim_z": None,
                "color": "clear", "affordances": ["graspable"], "range": 0.7, "camera": "agentview",
                "uncertainty_m": 0.01, "points": body_pts, "cam_bboxes": {"agentview": (20, 20, 35, 60)},
            }
            subfrag = {
                "category": "soup_can", "categories": {"soup_can": 0.95}, "confidence": 0.95,
                "prompts": ["soup can"], "prompt_scores": {"soup can": 0.95},
                "center": np.array([0.677, -0.188, 0.056]), "size": np.array([0.057, 0.028, 0.098]),
                "yaw": 0.0, "top_z": 0.105, "bottom_z": 0.008, "interior_z": None, "rim_z": None,
                "color": "green", "affordances": ["graspable"], "range": 0.7, "camera": "agentview",
                "uncertainty_m": 0.006, "points": np.full((8, 3), [0.677, -0.188, 0.056]),
            }
            fused = runtime._fuse_frame_instances([subfrag, full_bottle], 1.0)
            assert len(fused) == 1
            obj = fused[0]
            assert obj.category == "bottle"
            assert float(obj.size[2]) >= 0.12

            # Top-down wrist lid observation updates XY cleanly WITHOUT crushing standing height
            lid_pts = np.array(
                [[0.715 + dx, -0.228 + dy, 0.128]
                 for dx in (-0.03, 0.0, 0.03) for dy in (-0.03, 0.0, 0.03)],
                dtype=float,
            )
            lid_rec = {
                "category": "bottle", "categories": {"bottle": 0.92}, "confidence": 0.92,
                "prompts": ["bottle"], "prompt_scores": {"bottle": 0.92},
                "center": np.array([0.715, -0.228, 0.128]), "size": np.array([0.065, 0.065, 0.012]),
                "yaw": 0.0, "top_z": 0.134, "bottom_z": 0.122, "interior_z": None, "rim_z": None,
                "color": "red", "affordances": ["graspable"], "range": 0.3, "camera": "robot0_eye_in_hand",
                "uncertainty_m": 0.005, "points": lid_pts, "cam_bboxes": {"robot0_eye_in_hand": (40, 40, 80, 80)},
            }
            runtime._fuse_frame_instances([lid_rec], 1.5)
            assert abs(float(obj.center[0]) - 0.715) < 0.005
            assert abs(float(obj.center[1]) - (-0.228)) < 0.005
            assert float(obj.bottom_z) <= 0.010
            assert float(obj.size[2]) >= 0.12
            _, _, gz, _, _ = runtime._select_grasp_pose(obj)
            assert gz < 0.105

            # Verified objects stay protected under allow_rescan=False while unverified sibling is updated,
            # and static rescan runs once per scene state
            obj.vlm_verified = True
            obj.vlm_label = "alphabet_soup"
            obj.category = "alphabet_soup"
            unv_sib = _TrackedObject(
                id="e:99", category="bottle", categories={"bottle": 0.8}, prompts=["bottle"],
                prompt_scores={"bottle": 0.8}, center=np.array([0.65, -0.05, 0.06]),
                size=np.array([0.05, 0.05, 0.12]), yaw=0.0, top_z=0.12, bottom_z=0.0,
                interior_z=None, rim_z=None, color="white", affordances=["graspable"],
                confidence=0.8, uncertainty_m=0.01, last_seen=1.5, camera="agentview",
                cam_bboxes={"agentview": (60, 20, 80, 55)}, vlm_verified=False,
            )
            runtime.objects["e:99"] = unv_sib
            with monkeypatch.context() as mp_p:
                mp_p.setattr(
                    runtime._vlm_grounder, "ground",
                    lambda *a, **kw: VlmGroundResult(annotations={
                        obj.id: VlmBoxAnnotation(label="box", color="red", note="overwrite attempt"),
                        "e:99": VlmBoxAnnotation(label="carton", color="white", note="milk carton"),
                    }),
                )
                runtime._apply_vlm_grounding(
                    {"agentview": (rgb_a, runtime._camera_pose("agentview"), 45.0)},
                    [unv_sib],
                    ["alphabet soup"],
                    {"bottle": "bottle", "carton": "carton", "box": "box"},
                    threshold=0.2,
                    allow_rescan=False,
                )
            assert obj.category == "alphabet_soup"
            assert unv_sib.category == "carton"

            sam_rescans: list[list[str]] = []
            with monkeypatch.context() as mp_rs:
                mp_rs.setattr(runtime, "_sam_client", lambda: object())
                mp_rs.setattr(runtime, "_run_sam3_chunked", lambda rgb_i, p, th, **kw: (sam_rescans.append(list(p)) or []))
                mp_rs.setitem(runtime._last_rgbd, "agentview", {"rgb": rgb_a, "depth": np.ones((128, 128), np.float32), "fovy": 45.0, "header": {}})
                mp_rs.setattr(runtime._vlm_grounder, "ground", lambda *a, **kw: VlmGroundResult(annotations={}, missing_prompts=("missing bowl",)))
                cp_av = runtime._camera_pose("agentview")
                runtime._apply_vlm_grounding({"agentview": (rgb_a, cp_av, 45.0)}, [obj], ["missing bowl"], {}, threshold=0.2, allow_rescan=True)
                n_first = len(sam_rescans)
                assert n_first >= 1
                runtime._apply_vlm_grounding({"agentview": (rgb_a, cp_av, 45.0)}, [obj], ["missing bowl"], {}, threshold=0.2, allow_rescan=True)
                assert len(sam_rescans) == n_first
                obj.center[0] += 0.06
                runtime._apply_vlm_grounding({"agentview": (rgb_a, cp_av, 45.0)}, [obj], ["missing bowl"], {}, threshold=0.2, allow_rescan=True)
                assert len(sam_rescans) > n_first

            # R12: Verify tall lower_cabinet cannot be overwritten to drawer/left_drawer, while drawer_face & img_xy work
            rgb_blank = rgb_a
            cam_pose_left = cp_av
            tall_cab = _TrackedObject(
                id="e:300", category="lower_cabinet", categories={"lower_cabinet": 0.9}, prompts=["lower cabinet"],
                prompt_scores={"lower cabinet": 0.9}, center=np.array([2.40, -0.60, 0.45]),
                size=np.array([0.55, 0.04, 0.68]), yaw=0.0, top_z=0.79, bottom_z=0.11,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (40, 120, 120, 230)},
            )
            flat_drw = _TrackedObject(
                id="e:301", category="drawer", categories={"drawer": 0.85}, prompts=["drawer"],
                prompt_scores={"drawer": 0.85}, center=np.array([2.92, -0.61, 0.77]),
                size=np.array([0.42, 0.05, 0.14]), yaw=0.0, top_z=0.84, bottom_z=0.70,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.85, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (60, 80, 110, 105)},
            )
            seen_prompt_txt: list[str] = []

            def _drawer_guard_transport(url, headers, body_bytes, timeout_s):
                req_j = json.loads(body_bytes.decode("utf-8"))
                seen_prompt_txt.append(req_j["messages"][1]["content"][0]["text"])
                return json.dumps({
                    "choices": [{"message": {"content": json.dumps({
                        "1": {"label": "left drawer", "color": "blue", "note": "tall lower door"},
                        "2": {"label": "cabinet face", "color": "blue", "note": "horizontal drawer front"},
                    })}}]
                }).encode("utf-8")

            g_img = VlmGrounder(transport=_drawer_guard_transport)
            g_res = g_img.ground(
                rgb_blank,
                [
                    SomBox(1, "e:300", (40, 120, 120, 230), "lower_cabinet", "blue", (0.55, 0.04, 0.68), z_m=0.45),
                    SomBox(2, "e:301", (60, 80, 110, 105), "drawer", "blue", (0.42, 0.05, 0.14), z_m=0.77),
                ],
                ["left drawer"],
                cfg=VlmConfig(base_url="http://127.0.0.1:9999/v1"),
            )
            assert seen_prompt_txt and "img_xy=" in seen_prompt_txt[0] and "z_m=0.77" in seen_prompt_txt[0]
            assert "measuring cup" in seen_prompt_txt[0] and "knife block" in seen_prompt_txt[0]
            runtime.objects.clear()
            runtime.objects["e:300"] = tall_cab
            runtime.objects["e:301"] = flat_drw
            runtime._vlm_grounder.clear_cache()
            with monkeypatch.context() as mp_dg:
                mp_dg.setattr(runtime._vlm_grounder, "ground", lambda img, boxes, pr, **kw: g_res)
                runtime._apply_vlm_grounding(
                    {"cam_close": (rgb_blank, cam_pose_left, 60.0)},
                    [tall_cab, flat_drw],
                    ["left drawer"],
                    {"drawer": "drawer", "left drawer": "left_drawer", "lower cabinet": "lower_cabinet"},
                    threshold=0.20,
                )
            assert runtime.objects["e:300"].category == "lower_cabinet"
            assert runtime.objects["e:301"].category == "drawer"

            # Verify heavy appliance carcass downgraded from 'open fridge door' strips open-door note & prompts
            carc_fr = _TrackedObject(
                id="e:302", category="refrigerator", categories={"refrigerator": 0.9}, prompts=["refrigerator"],
                prompt_scores={"refrigerator": 0.9}, center=np.array([5.33, -1.76, 0.94]),
                size=np.array([0.89, 0.68, 1.46]), yaw=0.0, top_z=1.67, bottom_z=0.21,
                interior_z=None, rim_z=None, color="gray", affordances=[],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (40, 20, 180, 230)},
            )
            open_fr = _TrackedObject(
                id="e:303", category="closed_fridge_door", categories={"closed_fridge_door": 0.92},
                prompts=["fridge door"], prompt_scores={"fridge door": 0.92},
                center=np.array([5.09, -1.89, 0.70]), size=np.array([0.39, 0.07, 0.88]),
                yaw=0.0, top_z=1.14, bottom_z=0.26, interior_z=None, rim_z=None,
                color="gray", affordances=["pullable"], confidence=0.9, uncertainty_m=0.01,
                last_seen=0.5, camera="cam_close", vlm_verified=True, vlm_label="closed_fridge_door",
                vlm_camera="cam_close",
                cam_bboxes={"cam_close": (10, 40, 50, 200), "cam_alt": (100, 30, 170, 210)},
            )
            runtime.objects["e:302"] = carc_fr
            runtime.objects["e:303"] = open_fr
            runtime._vlm_grounder.clear_cache()

            class _SecFridgeGrounder:
                def ground(self, rgb, boxes, pr, **kw):
                    anns = {}
                    for b in boxes:
                        if b.entity_id == "e:302":
                            anns[b.entity_id] = VlmBoxAnnotation("open fridge door", "gray", "tall open fridge door")
                        elif b.entity_id == "e:303":
                            anns[b.entity_id] = VlmBoxAnnotation("open fridge door", "gray", "angled open fridge door")
                    return VlmGroundResult(annotations=anns)

            with monkeypatch.context() as mp_fr:
                mp_fr.setattr(runtime, "_vlm_grounder", _SecFridgeGrounder())
                runtime._apply_vlm_grounding(
                    {
                        "cam_close": (rgb_blank, cam_pose_left, 60.0),
                        "cam_alt": (rgb_blank, cam_pose_left, 60.0),
                    },
                    [carc_fr, open_fr],
                    ["open fridge door"],
                    {"refrigerator": "refrigerator", "open fridge door": "open_fridge_door", "closed fridge door": "closed_fridge_door"},
                    threshold=0.20,
                )
            assert runtime.objects["e:302"].category == "refrigerator"
            assert "open" not in (runtime.objects["e:302"].notes or "").lower()
            assert runtime.objects["e:303"].category == "open_fridge_door"

            # Verify range_m included in SomBox prompt text and noisy 'clipped_edge' tag removed
            r6_prompts: list[str] = []

            def _r6_transport(url, headers, body_bytes, timeout_s):
                req_j = json.loads(body_bytes.decode("utf-8"))
                r6_prompts.append(req_j["messages"][1]["content"][0]["text"])
                return json.dumps({
                    "choices": [{"message": {"content": json.dumps({
                        "1": {"label": "cabinet door", "color": "blue", "note": "upper door with handle"},
                    })}}]
                }).encode("utf-8")

            g_r6 = VlmGrounder(transport=_r6_transport)
            g_r6.ground(
                rgb_blank,
                [
                    SomBox(
                        1, "e:401", (40, 0, 140, 90), "cabinet_door", "blue",
                        (0.65, 0.22, 0.29), border_clipped=True, z_m=1.56, range_m=1.02,
                    ),
                ],
                ["cabinet door", "left drawer"],
                cfg=VlmConfig(base_url="http://127.0.0.1:9999/v1"),
            )
            assert r6_prompts
            assert "range_m=1.02" in r6_prompts[0]
            assert "clipped_edge" not in r6_prompts[0]
            assert "left ..." in r6_prompts[0] and "open fridge door" in r6_prompts[0]

            # Stale pre-VLM score attenuation, sibling panel button notes, multi-door fridge disambiguation, compact-tabletop retry
            runtime.objects.clear()
            runtime._vlm_grounder.clear_cache()
            runtime.odometry = {"x": 4.76, "y": -2.93, "yaw": 0.0}
            runtime.objects["e:btn_r"] = _TrackedObject(
                id="e:btn_r", category="button", categories={"button": 0.76}, prompts=["button"],
                prompt_scores={"button": 0.76}, center=np.array([5.30, -3.27, 1.53]),
                size=np.array([0.023, 0.004, 0.018]), yaw=0.0, top_z=1.54, bottom_z=1.52,
                interior_z=None, rim_z=None, color="black", affordances=["pressable"],
                confidence=0.76, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (140, 40, 155, 55)},
            )
            runtime.objects["e:btn_l"] = _TrackedObject(
                id="e:btn_l", category="button", categories={"button": 0.75}, prompts=["button"],
                prompt_scores={"button": 0.75}, center=np.array([5.30, -3.22, 1.53]),
                size=np.array([0.026, 0.004, 0.018]), yaw=0.0, top_z=1.54, bottom_z=1.52,
                interior_z=None, rim_z=None, color="black", affordances=["pressable"],
                confidence=0.75, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (125, 40, 140, 55)},
            )
            runtime.objects["e:whl"] = _TrackedObject(
                id="e:whl", category="cup", categories={"cup": 1.0, "car_wheel": 0.1}, prompts=["cup"],
                prompt_scores={"cup": 1.0}, center=np.array([1.53, -0.32, 0.95]),
                size=np.array([0.081, 0.081, 0.062]), yaw=0.0, top_z=0.98, bottom_z=0.92,
                interior_z=None, rim_z=None, color="gray", affordances=["graspable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (40, 90, 65, 115)},
            )
            runtime.objects["e:mcup"] = _TrackedObject(
                id="e:mcup", category="pot", categories={"pot": 0.8}, prompts=["pot"],
                prompt_scores={"pot": 0.8}, center=np.array([1.53, -0.41, 0.95]),
                size=np.array([0.175, 0.078, 0.059]), yaw=0.0, top_z=0.98, bottom_z=0.92,
                interior_z=None, rim_z=None, color="beige", affordances=["graspable"],
                confidence=0.8, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (20, 90, 45, 110)},
            )
            cmp_calls: list[list[str]] = []

            class _CompactRetryGrounder:
                def ground(self, rgb, boxes, pr, **kw):
                    cmp_calls.append([b.entity_id for b in boxes])
                    anns = {}
                    for b in boxes:
                        if b.entity_id in ("e:btn_r", "e:btn_l"):
                            anns[b.entity_id] = VlmBoxAnnotation("button", "black", "tiny dark panel button")
                        elif b.entity_id == "e:whl":
                            anns[b.entity_id] = VlmBoxAnnotation("car wheel", "gray", "beige wheel disc")
                        elif b.entity_id == "e:mcup":
                            anns[b.entity_id] = VlmBoxAnnotation(
                                "measuring cup" if len(boxes) <= 2 else "pot",
                                "beige",
                                "handled cup",
                            )
                    return VlmGroundResult(annotations=anns)

            with monkeypatch.context() as mp_r9:
                mp_r9.setattr(runtime, "_vlm_grounder", _CompactRetryGrounder())
                runtime._apply_vlm_grounding(
                    {"cam_close": (rgb_blank, cam_pose_left, 60.0)},
                    list(runtime.objects.values()),
                    ["measuring cup"],
                    {"measuring cup": "measuring_cup", "pot": "pot", "car wheel": "car_wheel", "button": "button"},
                    threshold=0.20,
                )
            assert runtime.objects["e:whl"].categories["cup"] <= 0.25
            assert runtime.objects["e:mcup"].category == "measuring_cup"
            assert len(cmp_calls) == 2 and "e:mcup" in cmp_calls[1]
            assert "rightmost" in (runtime.objects["e:btn_r"].notes or "").lower()
            assert "leftmost" in (runtime.objects["e:btn_l"].notes or "").lower()

            runtime.objects.clear()
            runtime._vlm_grounder.clear_cache()
            runtime.objects["e:fcarc"] = _TrackedObject(
                id="e:fcarc", category="refrigerator", categories={"refrigerator": 0.9}, prompts=["refrigerator"],
                prompt_scores={"refrigerator": 0.9}, center=np.array([5.33, -1.76, 0.94]),
                size=np.array([0.89, 0.68, 1.46]), yaw=0.0, top_z=1.67, bottom_z=0.21,
                interior_z=None, rim_z=None, color="gray", affordances=[],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (40, 20, 180, 230)}, vlm_verified=True, vlm_label="refrigerator",
            )
            runtime.objects["e:fd1"] = _TrackedObject(
                id="e:fd1", category="drawer", categories={"drawer": 0.9}, prompts=["drawer"],
                prompt_scores={"drawer": 0.9}, center=np.array([5.09, -1.89, 0.70]),
                size=np.array([0.39, 0.07, 0.88]), yaw=0.0, top_z=1.14, bottom_z=0.26,
                interior_z=None, rim_z=None, color="gray", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (10, 40, 50, 200)},
            )
            runtime.objects["e:fd2"] = _TrackedObject(
                id="e:fd2", category="fridge_door", categories={"fridge_door": 0.9}, prompts=["fridge door"],
                prompt_scores={"fridge door": 0.9}, center=np.array([5.31, -1.36, 0.91]),
                size=np.array([0.35, 0.12, 1.53]), yaw=0.0, top_z=1.67, bottom_z=0.14,
                interior_z=None, rim_z=None, color="gray", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (120, 20, 175, 220)},
            )
            door_batches: list[tuple[list[str], list[str]]] = []

            class _MultiDoorGrounder:
                def ground(self, rgb, boxes, pr, **kw):
                    door_batches.append(([b.entity_id for b in boxes], list(pr)))
                    anns = {}
                    for b in boxes:
                        if b.entity_id in ("e:fd1", "e:fd2"):
                            if "open fridge door" in pr:
                                lbl = "open fridge door" if b.entity_id == "e:fd1" else "closed fridge door"
                            else:
                                lbl = "cabinet"
                            anns[b.entity_id] = VlmBoxAnnotation(lbl, "gray", "fridge panel")
                    return VlmGroundResult(annotations=anns)

            with monkeypatch.context() as mp_md:
                mp_md.setattr(runtime, "_vlm_grounder", _MultiDoorGrounder())
                runtime._apply_vlm_grounding(
                    {"cam_close": (rgb_blank, cam_pose_left, 60.0)},
                    list(runtime.objects.values()),
                    ["fridge door"],
                    {"fridge door": "fridge_door", "open fridge door": "open_fridge_door", "closed fridge door": "closed_fridge_door", "cabinet": "cabinet"},
                    threshold=0.20,
                )
            assert len(door_batches) == 2
            assert set(door_batches[1][0]) == {"e:fd1", "e:fd2"}
            assert "e:fcarc" not in door_batches[1][0]
            assert runtime.objects["e:fd1"].category == "open_fridge_door"
            assert runtime.objects["e:fd2"].category == "closed_fridge_door"

            # Side-modified category ('left drawer') globally reconciles across front-bank peers
            runtime.objects.clear()
            runtime._vlm_grounder.clear_cache()
            runtime.odometry = {"x": 3.44, "y": -1.16, "yaw": math.pi / 2.0}
            runtime.objects["e:dl"] = _TrackedObject(
                id="e:dl", category="drawer", categories={"drawer": 0.9}, prompts=["drawer"],
                prompt_scores={"drawer": 0.9}, center=np.array([2.92, -0.62, 0.77]),
                size=np.array([0.39, 0.06, 0.12]), yaw=0.0, top_z=0.83, bottom_z=0.71,
                interior_z=None, rim_z=None, color="beige", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (20, 120, 70, 145)},
            )
            runtime.objects["e:dr"] = _TrackedObject(
                id="e:dr", category="drawer", categories={"drawer": 0.9}, prompts=["drawer"],
                prompt_scores={"drawer": 0.9}, center=np.array([4.96, -0.64, 0.79]),
                size=np.array([0.40, 0.06, 0.14]), yaw=0.0, top_z=0.86, bottom_z=0.72,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, camera="cam_close",
                cam_bboxes={"cam_close": (160, 120, 210, 145)},
            )
            with monkeypatch.context() as mp_sd:
                mp_sd.setattr(
                    runtime._vlm_grounder,
                    "ground",
                    lambda rgb, boxes, pr, **kw: VlmGroundResult(annotations={
                        "e:dl": VlmBoxAnnotation("drawer", "beige", "leftmost front drawer"),
                        "e:dr": VlmBoxAnnotation("left drawer", "blue", "right drawer"),
                    }),
                )
                runtime._apply_vlm_grounding(
                    {"cam_close": (rgb_blank, cam_pose_left, 60.0)},
                    list(runtime.objects.values()),
                    ["left drawer"],
                    {"left drawer": "left_drawer", "drawer": "drawer"},
                    threshold=0.20,
                )
            assert runtime.objects["e:dl"].category == "left_drawer"
            assert runtime.objects["e:dr"].category == "drawer"
        finally:
            api.stop()
            runtime.stop()
    finally:
        vlm.stop()
        port.stop()
        sam.stop()


def test_r3_lowres_retry_drawer_bounds_narrow_can_base_guard_and_top_cap(monkeypatch, tmp_path):
    from steward.ego.universal_runtime import _is_valid_vlm_annotation

    # 1. Low-res prompt_tokens retry guard + drawer hint bounds + near_robot_base hint
    boxes = [
        SomBox(1, "e:1", (10, 10, 80, 90), "drawer", "brown", (0.771, 0.213, 0.524)),
        SomBox(2, "e:2", (85, 15, 110, 45), "drawer", "black", (0.226, 0.031, 0.078)),
        SomBox(3, "e:3", (30, 80, 60, 115), "car_wheel", "black", (0.090, 0.080, 0.049), near_robot_base=True),
    ]
    calls = []

    def _lowres_then_highres(url, headers, body, timeout_s):
        calls.append(json.loads(body.decode("utf-8")))
        if len(calls) == 1:
            return json.dumps({
                "usage": {"prompt_tokens": 220},
                "choices": [{"message": {"content": json.dumps({
                    "1": {"label": "bowl", "color": "black", "note": "lowres hallucination"},
                    "2": {"label": "drawer", "color": "black", "note": "drawer"},
                    "3": {"label": "black bowl", "color": "black", "note": "lowres"},
                })}}],
            }).encode("utf-8")
        return json.dumps({
            "usage": {"prompt_tokens": 1450},
            "choices": [{"message": {"content": json.dumps({
                "1": {"label": "table", "color": "brown", "note": "desk surface"},
                "2": {"label": "drawer", "color": "black", "note": "drawer front"},
                "3": {"label": "robot base", "color": "black", "note": "robot pedestal"},
            })}}],
        }).encode("utf-8")

    g = VlmGrounder(transport=_lowres_then_highres)
    cfg = VlmConfig(base_url="http://127.0.0.1:9999/v1")
    rgb = np.full((128, 128, 3), 140, dtype=np.uint8)
    res = g.ground(rgb, boxes, ["black bowl"], cfg=cfg)
    assert len(calls) == 2
    assert res.prompt_tokens == 1450
    assert res.attempts == 2
    assert res.annotations["e:1"].label == "table"
    assert res.annotations["e:3"].label == "robot base"
    prompt_txt = calls[0]["messages"][1]["content"][0]["text"]
    assert "[1] size_m=[0.771, 0.213, 0.524]\n" in prompt_txt  # giant desk must NOT emit hint=drawer
    assert "[2] size_m=[0.226, 0.031, 0.078], hint=drawer" in prompt_txt  # LIBERO thin drawer kept
    assert "[3] size_m=[0.09, 0.08, 0.049], near_robot_base=true" in prompt_txt

    # 2. Physical bounds: oversized SimplerEnv drawer relabeling, narrow cylinder bowl rejection, flat juice rejection
    desk_false_drawer = _TrackedObject(
        id="e:4", category="drawer", categories={"drawer": 1.0}, prompts=["drawer"],
        prompt_scores={"drawer": 1.0}, center=np.array([0.507, -0.002, 0.277]),
        size=np.array([0.771, 0.213, 0.524]), yaw=0.0, top_z=0.539, bottom_z=0.015,
        interior_z=None, rim_z=None, color="brown", affordances=["pullable", "support-surface"],
        confidence=1.0, uncertainty_m=0.01, last_seen=0.0, camera="overhead_camera",
    )
    assert _is_valid_vlm_annotation("table", "table", desk_false_drawer) is True
    narrow_can = _TrackedObject(
        id="e:5", category="bottle", categories={"bottle": 0.9}, prompts=["bottle"],
        prompt_scores={"bottle": 0.9}, center=np.array([0.755, 0.027, 0.042]),
        size=np.array([0.059, 0.059, 0.075]), yaw=0.0, top_z=0.080, bottom_z=0.005,
        interior_z=None, rim_z=None, color="green", affordances=["graspable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, camera="agentview",
    )
    assert _is_valid_vlm_annotation("bowl", "bowl", narrow_can) is False
    assert _is_valid_vlm_annotation("can", "can", narrow_can) is True
    tiny_chip = _TrackedObject(
        id="e:12", category="packet", categories={"packet": 0.9}, prompts=["packet"],
        prompt_scores={"packet": 0.9}, center=np.array([0.709, -0.178, 0.023]),
        size=np.array([0.029, 0.022, 0.041]), yaw=0.0, top_z=0.043, bottom_z=0.002,
        interior_z=None, rim_z=None, color="white", affordances=["graspable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, camera="agentview",
    )
    assert _is_valid_vlm_annotation("ramekin", "ramekin", tiny_chip) is False
    assert _is_valid_vlm_annotation("bowl", "bowl", tiny_chip) is False
    wall_sliver = _TrackedObject(
        id="e:13", category="packet", categories={"packet": 0.9}, prompts=["packet"],
        prompt_scores={"packet": 0.9}, center=np.array([1.245, 0.786, 0.896]),
        size=np.array([0.026, 0.004, 0.043]), yaw=0.0, top_z=0.918, bottom_z=0.875,
        interior_z=None, rim_z=None, color="red", affordances=["graspable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, camera="overhead_camera",
    )
    assert _is_valid_vlm_annotation("can", "can", wall_sliver) is False
    assert _is_valid_vlm_annotation("coke_can", "coke can", wall_sliver) is False
    flat_butter = _TrackedObject(
        id="e:6", category="packet", categories={"packet": 0.9}, prompts=["packet"],
        prompt_scores={"packet": 0.9}, center=np.array([0.477, -0.234, 0.012]),
        size=np.array([0.074, 0.037, 0.012]), yaw=0.0, top_z=0.018, bottom_z=0.006,
        interior_z=None, rim_z=None, color="orange", affordances=["graspable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, camera="agentview",
    )
    assert _is_valid_vlm_annotation("orange_juice", "orange_juice", flat_butter) is False

    # 3. Near-robot car_wheel dish rejection + generic note->prompt promotion + top-cap on <0.06m standing can
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    port = _MockRobotPort("libero-mounted-panda", [("agentview", 128, 128, 45.0)], [])
    sam = _MockSam3Server(port.current_masks_for_rgb)
    vlm = _MockVlmServer(lambda b, c: (200, {"choices": [{"message": {"content": "{}"}}]}))
    r_url, s_url, v_url = port.start(), sam.start(), vlm.start()
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", v_url)
    try:
        seg = _make_test_segmenter(s_url, extra_vocab={"can": "can", "carton": "carton", "orange juice": "orange_juice"})
        from steward.cli import _start_ego
        runtime, api = _start_ego(r_url, 0, tmp_path / "ego_r3", segmenter=seg, body="libero-mounted-panda")
        try:
            can_pts = np.array(
                [[0.485 + dx, -0.228 + dy, z]
                 for z in np.linspace(0.011, 0.079, 8)
                 for dx in (-0.025, 0.025) for dy in (-0.025, 0.025)],
                dtype=float,
            )
            can_rec = {
                "category": "can", "categories": {"can": 0.9}, "confidence": 0.9,
                "prompts": ["can"], "prompt_scores": {"can": 0.9},
                "center": np.array([0.485, -0.228, 0.045]), "size": np.array([0.059, 0.055, 0.068]),
                "yaw": 0.0, "top_z": 0.079, "bottom_z": 0.011, "interior_z": None, "rim_z": None,
                "color": "blue", "affordances": ["graspable"], "range": 0.5, "camera": "agentview",
                "uncertainty_m": 0.008, "points": can_pts, "cam_bboxes": {"agentview": (20, 20, 40, 45)},
            }
            fused = runtime._fuse_frame_instances([can_rec], 1.0)
            assert len(fused) == 1
            cid = fused[0].id
            cap_rec = {
                "category": "packet", "categories": {"packet": 0.85}, "confidence": 0.85,
                "prompts": ["packet"], "prompt_scores": {"packet": 0.85},
                "center": np.array([0.481, -0.226, 0.072]), "size": np.array([0.060, 0.058, 0.015]),
                "yaw": 0.0, "top_z": 0.0795, "bottom_z": 0.0645, "interior_z": None, "rim_z": None,
                "color": "blue", "affordances": ["graspable"], "range": 0.25, "camera": "robot0_eye_in_hand",
                "uncertainty_m": 0.005, "points": np.full((9, 3), [0.481, -0.226, 0.072]),
            }
            runtime._fuse_frame_instances([cap_rec], 1.2)
            assert len(runtime.objects) == 1
            assert abs(float(runtime.objects[cid].center[0]) - 0.481) < 0.004
            assert float(runtime.objects[cid].size[2]) >= 0.065

            wheel_obj = _TrackedObject(
                id="e:70", category="car_wheel", categories={"car_wheel": 0.8}, prompts=["car wheel"],
                prompt_scores={"car wheel": 0.8}, center=np.array([0.244, -0.131, 0.022]),
                size=np.array([0.090, 0.080, 0.049]), yaw=0.0, top_z=0.046, bottom_z=-0.003,
                interior_z=None, rim_z=None, color="black", affordances=["graspable"],
                confidence=0.8, uncertainty_m=0.01, last_seen=1.2, camera="agentview",
                cam_bboxes={"agentview": (40, 10, 58, 28)},
            )
            juice_obj = _TrackedObject(
                id="e:71", category="bottle", categories={"bottle": 0.8}, prompts=["bottle"],
                prompt_scores={"bottle": 0.8}, center=np.array([0.647, -0.098, 0.075]),
                size=np.array([0.050, 0.050, 0.124]), yaw=0.0, top_z=0.137, bottom_z=0.013,
                interior_z=None, rim_z=None, color="orange", affordances=["graspable"],
                confidence=0.8, uncertainty_m=0.01, last_seen=1.2, camera="agentview",
                cam_bboxes={"agentview": (70, 30, 90, 80)},
            )
            burner_obj = _TrackedObject(
                id="e:72", category="plate", categories={"plate": 0.8}, prompts=["plate"],
                prompt_scores={"plate": 0.8}, center=np.array([0.394, -0.120, 0.007]),
                size=np.array([0.190, 0.159, 0.023]), yaw=0.0, top_z=0.019, bottom_z=-0.004,
                interior_z=None, rim_z=None, color="gray", affordances=["support-surface"],
                confidence=0.8, uncertainty_m=0.01, last_seen=1.2, camera="agentview",
                cam_bboxes={"agentview": (25, 35, 55, 65)},
            )
            runtime.objects["e:70"] = wheel_obj
            runtime.objects["e:71"] = juice_obj
            runtime.objects["e:72"] = burner_obj
            cp_av = runtime._camera_pose("agentview")
            with monkeypatch.context() as mp_g:
                mp_g.setattr(
                    runtime._vlm_grounder, "ground",
                    lambda *a, **kw: VlmGroundResult(annotations={
                        "e:70": VlmBoxAnnotation(label="black bowl", color="black", note="dark ring"),
                        "e:71": VlmBoxAnnotation(label="carton", color="orange", note="orange juice carton"),
                        "e:72": VlmBoxAnnotation(label="plate", color="gray", note="round perforated plate"),
                    }),
                )
                runtime._apply_vlm_grounding(
                    {"agentview": (rgb, cp_av, 45.0)},
                    [wheel_obj, juice_obj, burner_obj],
                    ["black bowl", "orange juice", "plate"],
                    {"carton": "carton", "orange juice": "orange_juice", "plate": "plate"},
                    threshold=0.2,
                )
            assert wheel_obj.category == "car_wheel"
            assert juice_obj.category == "orange_juice"
            assert burner_obj.category == "burner"

            # Verified specific prompt matches stay protected against later rescan flips
            juice_obj.vlm_verified = True
            with monkeypatch.context() as mp_stay:
                mp_stay.setattr(
                    runtime._vlm_grounder, "ground",
                    lambda *a, **kw: VlmGroundResult(annotations={
                        "e:71": VlmBoxAnnotation(label="ramekin", color="brown", note="rescan flip"),
                    }),
                )
                runtime._apply_vlm_grounding(
                    {"agentview": (rgb, cp_av, 45.0)},
                    [juice_obj],
                    ["orange juice", "basket"],
                    {"ramekin": "ramekin", "orange juice": "orange_juice"},
                    threshold=0.2,
                    allow_rescan=True,
                )
            assert juice_obj.category == "orange_juice"
        finally:
            api.stop()
            runtime.stop()
    finally:
        vlm.stop()
        port.stop()
        sam.stop()


def test_wrist_camera_vlm_fallback_and_observe_budget_deadline(monkeypatch, tmp_path):
    """Wrist fallback uses available views and live observation passes its remaining budget to VLM."""
    import steward.ego.universal_runtime as ur_mod
    from steward.ego.vlm_grounder import SomBox, VlmConfig, VlmGroundResult, VlmGrounder, VlmBoxAnnotation

    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.delenv("STEWARD_LIVE_OBSERVE_BUDGET_S", raising=False)
    monkeypatch.setenv("STEWARD_VLM_TIMEOUT_S", "12.0")
    port = _MockRobotPort("maniskill3-fetch", [("fetch_head", 256, 256, 60.0), ("fetch_hand", 256, 256, 60.0)], [])
    sam = _MockSam3Server(port.current_masks_for_rgb)
    vlm_calls: list[dict] = []

    def _vlm_server_cb(body, call_idx):
        vlm_calls.append(body)
        return 200, {"choices": [{"message": {"content": "{}"}}]}

    vlm = _MockVlmServer(_vlm_server_cb)
    r_url, s_url, v_url = port.start(), sam.start(), vlm.start()
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", v_url)
    try:
        seg = _make_test_segmenter(s_url, extra_vocab={"apple": "apple", "mug": "mug"})
        from steward.cli import _start_ego
        runtime, api = _start_ego(r_url, 0, tmp_path / "ego_wrist_fb", segmenter=seg, body="maniskill3-fetch")
        try:
            rgb_h = np.full((256, 256, 3), 120, dtype=np.uint8)
            rgb_w = np.full((256, 256, 3), 160, dtype=np.uint8)
            pose_h = runtime._camera_pose("fetch_head")
            pose_w = runtime._camera_pose("fetch_hand")

            # Case 1: Head camera has 0 foreground objects (only a wall/table blocked or empty),
            # while wrist camera ('fetch_hand') sees the mug -> wrist camera VLM fallback must run & verify it!
            wrist_mug = _TrackedObject(
                id="e:wmug", category="cup", categories={"cup": 0.7}, prompts=["cup"],
                prompt_scores={"cup": 0.7}, center=np.array([0.55, 0.0, 0.85]),
                size=np.array([0.08, 0.08, 0.10]), yaw=0.0, top_z=0.90, bottom_z=0.80,
                interior_z=None, rim_z=None, color="red", affordances=["graspable"],
                confidence=0.7, uncertainty_m=0.01, last_seen=1.0, camera="fetch_hand",
                cam_bboxes={"fetch_hand": (70, 70, 140, 150)},
            )
            runtime.objects["e:wmug"] = wrist_mug
            grounded_cams: list[tuple[list[str], float]] = []

            def _fake_ground(rgb, boxes, req_p, *, cfg=None, **kw):
                grounded_cams.append(([b.entity_id for b in boxes], float(cfg.timeout_s if cfg else -1.0)))
                return VlmGroundResult(annotations={
                    "e:wmug": VlmBoxAnnotation("mug", "red", "red mug from wrist"),
                })

            with monkeypatch.context() as mp_w1:
                mp_w1.setattr(runtime._vlm_grounder, "ground", _fake_ground)
                runtime._apply_vlm_grounding(
                    {"fetch_head": (rgb_h, pose_h, 60.0), "fetch_hand": (rgb_w, pose_w, 60.0)},
                    [wrist_mug],
                    ["mug"],
                    {"mug": "mug", "cup": "cup"},
                    threshold=0.20,
                    deadline_t0=time.monotonic(),
                )
            assert any("e:wmug" in ids for ids, _ in grounded_cams)
            assert runtime.objects["e:wmug"].category == "mug"
            assert runtime.objects["e:wmug"].vlm_verified is True

            # Case 2: Primary head camera sees a counter & misses requested 'apple',
            # wrist camera fallback runs VLM AND targeted SAM rescan on fetch_hand!
            head_ctr = _TrackedObject(
                id="e:hctr", category="counter", categories={"counter": 0.9}, prompts=["counter"],
                prompt_scores={"counter": 0.9}, center=np.array([0.75, 0.0, 0.42]),
                size=np.array([0.80, 1.20, 0.84]), yaw=0.0, top_z=0.84, bottom_z=0.0,
                interior_z=None, rim_z=None, color="gray", affordances=["support-surface"],
                confidence=0.9, uncertainty_m=0.01, last_seen=1.0, camera="fetch_head",
                cam_bboxes={"fetch_head": (10, 120, 240, 250)},
            )
            runtime.objects.clear()
            runtime.objects["e:hctr"] = head_ctr
            runtime._vlm_rescan_sigs.clear()
            rescan_cam_calls: list[tuple[int, list[str]]] = []

            def _fake_sam_wrist(rgb_in, prompts_in, th, **kw):
                rescan_cam_calls.append((int(rgb_in[0, 0, 0]), list(prompts_in)))
                return []

            with monkeypatch.context() as mp_w2:
                mp_w2.setattr(runtime, "_sam_client", lambda: object())
                mp_w2.setattr(runtime, "_run_sam3_chunked", _fake_sam_wrist)
                mp_w2.setitem(runtime._last_rgbd, "fetch_head", {"rgb": rgb_h, "depth": np.ones((256, 256), np.float32), "fovy": 60.0, "header": {}})
                mp_w2.setitem(runtime._last_rgbd, "fetch_hand", {"rgb": rgb_w, "depth": np.ones((256, 256), np.float32), "fovy": 60.0, "header": {}})
                mp_w2.setattr(
                    runtime._vlm_grounder,
                    "ground",
                    lambda rgb, boxes, req_p, **kw: VlmGroundResult(annotations={}, missing_prompts=("red apple",)),
                )
                runtime._apply_vlm_grounding(
                    {"fetch_head": (rgb_h, pose_h, 60.0), "fetch_hand": (rgb_w, pose_w, 60.0)},
                    [head_ctr],
                    ["apple"],
                    {"counter": "counter", "apple": "apple"},
                    threshold=0.20,
                )
            assert any(px_val == 160 and "red apple" in plist for px_val, plist in rescan_cam_calls)

            runtime.objects.clear()
            runtime.objects["e:obs1"] = _TrackedObject(
                id="e:obs1", category="cup", categories={"cup": 0.8}, prompts=["cup"],
                prompt_scores={"cup": 0.8}, center=np.array([0.60, 0.0, 0.85]),
                size=np.array([0.08, 0.08, 0.10]), yaw=0.0, top_z=0.90, bottom_z=0.80,
                interior_z=None, rim_z=None, color="blue", affordances=["graspable"],
                confidence=0.8, uncertainty_m=0.01, last_seen=1.0, camera="fetch_head",
                cam_bboxes={"fetch_head": (80, 80, 140, 140)},
            )
            fake_clk = [1000.0]

            def _mono():
                val = fake_clk[0]
                return val

            observed_budgets: list[tuple[float | None, int]] = []

            def _budget_ground(rgb, boxes, req_p, *, cfg=None, timeout_s=None, **kw):
                observed_budgets.append((timeout_s, int(cfg.max_tokens if cfg else 0)))
                return VlmGroundResult(annotations={})

            def _advance_fuse(records, stamp, held_pos=None):
                fake_clk[0] += 2.0
                return [runtime.objects["e:obs1"]]

            with monkeypatch.context() as mp_b:
                mp_b.setattr(ur_mod.time, "monotonic", _mono)
                mp_b.setattr(runtime, "_fuse_frame_instances", _advance_fuse)
                mp_b.setattr(runtime._vlm_grounder, "ground", _budget_ground)
                runtime.observe({"prompts": ["cup"]})
            assert len(observed_budgets) >= 1
            b_timeout, b_max_tok = observed_budgets[0]
            assert b_timeout == pytest.approx(7.5)
            assert b_max_tok == 8192

            # Case 4: VlmGrounder.ground respects explicit timeout_s retry deadline without hanging 10 retries
            t_vlm = [500.0]
            retry_calls = 0

            def _slow_lowres_transport(url, headers, body_bytes, t_s):
                nonlocal retry_calls
                retry_calls += 1
                t_vlm[0] += 4.2  # Consumes almost all of 5.0s deadline on attempt 1
                return json.dumps({
                    "usage": {"prompt_tokens": 180},
                    "choices": [{"message": {"content": json.dumps({"1": {"label": "cup", "color": "blue", "note": "lowres"}})}}],
                }).encode("utf-8")

            import steward.ego.vlm_grounder as vg_mod
            with monkeypatch.context() as mp_vd:
                mp_vd.setattr(vg_mod.time, "monotonic", lambda: t_vlm[0])
                g_dl = VlmGrounder(transport=_slow_lowres_transport)
                res_dl = g_dl.ground(
                    rgb_h,
                    [SomBox(1, "e:1", (40, 40, 120, 120), "cup", "blue", (0.08, 0.08, 0.10))],
                    ["cup"],
                    cfg=VlmConfig(base_url="http://127.0.0.1:9999/v1"),
                    timeout_s=5.0,
                )
            assert retry_calls == 1 and res_dl.annotations["e:1"].label == "cup"
        finally:
            api.stop()
            runtime.stop()
    finally:
        vlm.stop()
        port.stop()
        sam.stop()


def test_round9_vlm_max_boxes_8_crop_cap_4_and_fast_timeout_fallback(monkeypatch):
    """Round-9: cap VLM SoM requests to <=8 boxes & <=4 zoom crops, with fast <=5-box 0-crop timeout fallback."""
    import base64
    from steward.ego.vlm_grounder import (
        DEFAULT_MAX_BOXES,
        DEFAULT_MAX_CROPS,
        FALLBACK_MAX_BOXES,
        FALLBACK_TIMEOUT_S,
    )

    assert DEFAULT_MAX_BOXES == 8
    assert DEFAULT_MAX_CROPS == 4
    assert FALLBACK_MAX_BOXES == 5
    assert FALLBACK_TIMEOUT_S == 8.0

    monkeypatch.delenv("STEWARD_VLM_TIMEOUT_S", raising=False)
    assert VlmConfig.from_env().timeout_s == 12.0

    rgb = np.full((256, 256, 3), 180, dtype=np.uint8)
    # 12 small boxes (<48px each): default render_som_image must cap zoom crops to <=4 (2 rows of 3 -> <=2 rows)
    boxes_12 = [
        SomBox(
            index=i + 1,
            entity_id=f"e:{i + 1}",
            bbox=(10 + (i % 4) * 50, 10 + (i // 4) * 50, 34 + (i % 4) * 50, 34 + (i // 4) * 50),
            category="object" if i % 2 == 0 else "drawer",
            color="gray",
            size_m=(0.08, 0.08, 0.08),
            confidence=0.45 if i % 2 == 0 else 0.85,
        )
        for i in range(12)
    ]
    # 4 crops fit in 2 rows (cols=3 -> ceil(4/3)=2), whereas 12 crops would need 4 rows (>1000px tall)
    img_default = Image.open(io.BytesIO(render_som_image(rgb, boxes_12)))
    img_nocrop = Image.open(io.BytesIO(render_som_image(rgb, boxes_12, max_crops=0)))
    assert img_default.size[1] > img_nocrop.size[1]
    assert img_default.size[1] < img_nocrop.size[1] + 320  # <=2 rows of 120px tiles + header

    # Grounding 12 boxes caps primary request to <=8 boxes; on TimeoutError, retries once with <=5 boxes, 0 crops, timeout <=20s
    calls: list[dict] = []

    def _timeout_then_ok(url, headers, body_bytes, t_s):
        body = json.loads(body_bytes.decode("utf-8"))
        prompt_text = body["messages"][1]["content"][0]["text"]
        img_b64 = body["messages"][1]["content"][1]["image_url"]["url"].split(",", 1)[1]
        dec_img = Image.open(io.BytesIO(base64.b64decode(img_b64)))
        box_lines = [ln for ln in prompt_text.splitlines() if ln.startswith("[") and "size_m=" in ln]
        calls.append({
            "n_boxes": len(box_lines),
            "img_h": dec_img.size[1],
            "timeout_s": t_s,
            "prompt_text": prompt_text,
        })
        if len(calls) == 1:
            raise TimeoutError("timed out")
        return json.dumps({
            "usage": {"prompt_tokens": 1850},
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "boxes": {
                            "1": {"label": "mug", "color": "blue", "note": "small blue mug"},
                            "2": {"label": "bowl", "color": "white", "note": "ceramic bowl"},
                        },
                        "_missing_prompts": [],
                    })
                }
            }],
        }).encode("utf-8")

    cfg = VlmConfig(base_url="http://127.0.0.1:9999/v1", timeout_s=30.0)
    g = VlmGrounder(transport=_timeout_then_ok)
    res = g.ground(rgb, boxes_12, ["mug", "bowl"], cfg=cfg)
    assert len(calls) == 2
    # Primary request capped to 8 boxes with crop strip and 30s timeout
    assert calls[0]["n_boxes"] == 8
    assert calls[0]["timeout_s"] == 30.0
    assert calls[0]["img_h"] > img_nocrop.size[1]
    # Fast fallback retry: <=5 boxes, 0 crop tiles (exact overview height), timeout <=8s
    assert calls[1]["n_boxes"] == 5
    assert calls[1]["timeout_s"] == 8.0
    assert calls[1]["img_h"] == img_nocrop.size[1]
    assert "directly from the overview image" in calls[1]["prompt_text"]
    # Result succeeds cleanly with annotations from fallback
    assert res.error is None
    assert res.attempts == 2
    assert res.annotations["e:1"].label == "mug"
    assert res.annotations["e:2"].label == "bowl"


def test_vlm_sse_streaming_budget_and_503_retry(monkeypatch):
    monkeypatch.setenv("STEWARD_VLM_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("STEWARD_VLM_TIMEOUT_S", "25")
    monkeypatch.setenv("STEWARD_VLM_BUDGET_S", "45")
    monkeypatch.setenv("STEWARD_VLM_STREAM", "1")
    cfg = VlmConfig.from_env()
    assert cfg.timeout_s == 25.0
    assert cfg.budget_s == 45.0
    assert cfg.stream is True

    requests_seen: list[dict] = []

    class _SseHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            requests_seen.append(body)
            if len(requests_seen) == 1:
                self.send_response(503)
                self.send_header("Retry-After", "0.2")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            chunks = [
                'data: {"choices":[{"delta":{"content":"{\\"boxes\\":{\\"1\\":{\\"label\\":\\"ceramic mug\\","}}]}\n\n',
                'data: {"choices":[{"delta":{"content":"\\"color\\":\\"white\\",\\"note\\":\\"handle right\\"}},\\"_missing_prompts\\":[]}"}}],"usage":{"prompt_tokens":900}}\n\n',
                "data: [DONE]\n\n",
            ]
            raw = "".join(chunks).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = HTTPServer(("127.0.0.1", 0), _SseHandler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        live_cfg = VlmConfig(
            base_url=f"http://127.0.0.1:{httpd.server_address[1]}/v1",
            timeout_s=12.0,
            budget_s=20.0,
            stream=True,
        )
        rgb = np.full((128, 128, 3), 180, dtype=np.uint8)
        boxes = [SomBox(1, "e:1", (20, 20, 60, 60), "mug", "white", (0.08, 0.08, 0.10))]
        res = VlmGrounder().ground(rgb, boxes, ["mug"], cfg=live_cfg)
        assert res.error is None
        assert len(requests_seen) == 2
        assert requests_seen[0]["stream"] is True
        assert res.annotations["e:1"].label == "ceramic mug"
        assert res.annotations["e:1"].color == "white"
        assert res.prompt_tokens == 900
    finally:
        httpd.shutdown()
        httpd.server_close()
