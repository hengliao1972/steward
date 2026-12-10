#!/usr/bin/env python3
"""Offline Steward Console Replay Server.

Serves teacher's byte-identical ``src/steward/world/console.html`` at ``/console``,
and implements the Steward World Control API & Console API backed by recorded
passing pure-DeepSeek episodes in ``demos/replays/``.

Usage:
    python tools/replay_console.py --port 8765
    # then open http://127.0.0.1:8765/console
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import mimetypes
import re
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image, ImageDraw, ImageOps

_STEWARD_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONSOLE_HTML = _STEWARD_ROOT / "src" / "steward" / "world" / "console.html"
DEFAULT_REPLAYS_DIR = _STEWARD_ROOT / "demos" / "replays"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
RENDER_W = 1024
RENDER_H = 768
TEXT_PREVIEW_LIMIT = 2000
BASE_STEP_DURATION_S = 2.2
END_HOLD_S = 10.0

_WORLD_NS = "w:"

PHASES_CATALOG = [
    {
        "level": "phase0",
        "label": "Phase 0 · 理想感知",
        "description": "WSim 直接给出带噪声的检测结果（类别与包围盒）；ER 用卡尔曼融合",
    },
    {
        "level": "phase0-misnamed",
        "label": "Phase 0 · 理想感知（名称混淆）",
        "description": "同 Phase 0，但按 config/misnames.toml 把一些类别报成混淆的名字，用来调试 Ego Harness 的反思",
    },
    {
        "level": "phase1",
        "label": "Phase 1 · RGB-D 感知链路",
        "description": "WSim 只给 RGB、深度与匿名实例掩码；ER 自行反投影、分类、多视角积累与形状补全",
    },
    {
        "level": "phase1-sam",
        "label": "Phase 1 · SAM 3.1 分割",
        "description": "WSim 只给 RGB 与深度；ER 在关键帧调用 SAM 3.1 做开放词汇实例分割，类别以分割词为主、形状先验为辅",
    },
]

COLOR_RGB = {
    "red": (235, 82, 82),
    "green": (78, 205, 124),
    "blue": (88, 166, 255),
    "yellow": (242, 199, 68),
    "black": (80, 88, 98),
    "white": (235, 240, 245),
    "gray": (150, 160, 172),
    "beige": (205, 178, 138),
    "brown": (166, 118, 76),
    "wood": (184, 136, 86),
    "orange": (255, 159, 67),
    "clear": (180, 225, 245),
}

CATEGORY_RGB = {
    "table": (201, 164, 107),
    "counter": (152, 118, 84),
    "cabinet": (160, 120, 80),
    "lower_cabinet": (146, 110, 74),
    "cabinet_shelf": (168, 132, 92),
    "drawer": (204, 171, 128),
    "bowl": (232, 232, 234),
    "plate": (242, 242, 242),
    "cup": (127, 211, 255),
    "measuring_cup": (127, 211, 255),
    "bin": (88, 166, 255),
    "basket": (196, 152, 98),
    "green_cube": (72, 204, 120),
    "red_cube": (235, 82, 82),
    "blue_block_left": (88, 166, 255),
    "green_block": (72, 204, 120),
    "can": (235, 82, 82),
    "soup": (225, 108, 96),
    "alphabet_soup": (225, 120, 92),
    "orange_juice": (255, 168, 60),
    "toy": (200, 166, 255),
    "giftbox": (242, 199, 68),
}

BENCH_ROBOT_IDS = {
    "steward_bot": f"{_WORLD_NS}robot-1",
    "metaworld": f"{_WORLD_NS}sawyer",
    "robocasa": f"{_WORLD_NS}panda-omron",
    "calvin": f"{_WORLD_NS}panda",
    "simplerenv": f"{_WORLD_NS}google-robot",
    "libero_spatial": f"{_WORLD_NS}panda",
    "libero_pro": f"{_WORLD_NS}panda",
    "libero_plus": f"{_WORLD_NS}panda",
    "vlabench": f"{_WORLD_NS}franka",
    "maniskill3": f"{_WORLD_NS}panda",
}


def _parse_speed(raw: str | float | int) -> int | float | str:
    """Normalize speed value to ``'max'``, int, or float."""
    if isinstance(raw, str) and raw.strip().lower() == "max":
        return "max"
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"invalid speed {raw!r}: expected positive number or 'max'") from exc
    if not math.isfinite(val) or val <= 0:
        raise argparse.ArgumentTypeError(f"speed must be positive, got {raw!r}")
    return int(val) if val.is_integer() else val


def _resolve_replay_asset(replays_dir: Path, rel: str) -> Path | None:
    """Resolve an asset path from timeline/manifest URLs safely inside ``replays_dir``."""
    cleaned = rel.lstrip("/")
    if not cleaned:
        return None
    root = replays_dir.resolve()
    candidates: list[Path] = []
    if cleaned.startswith("replays/"):
        candidates.append((root / cleaned.removeprefix("replays/")).resolve())
    candidates.append((root / cleaned).resolve())
    candidates.append((root.parent / cleaned).resolve())
    for cand in candidates:
        if (cand == root or root in cand.parents) and cand.is_file():
            return cand
    return None


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Incrementally decode all valid JSON dicts embedded in a possibly truncated string."""
    out: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                out.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = pos + 1
    return out


def _extract_self_pose(text: str) -> dict[str, Any] | None:
    """Extract the ``self`` pose object even if the enclosing ego_state JSON was sliced."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r'"self"\s*:\s*\{', text):
        try:
            obj, _ = decoder.raw_decode(text, match.end() - 1)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _normalize_ego_obj(raw: dict[str, Any]) -> dict[str, Any] | None:
    oid = raw.get("id")
    if not isinstance(oid, str) or not oid.startswith("e:"):
        return None
    pos = raw.get("position") or raw.get("pos")
    if not isinstance(pos, list) or len(pos) < 3:
        return None
    size = raw.get("sizeM") or raw.get("extentM") or raw.get("size")
    if not isinstance(size, list) or len(size) < 3:
        cat = str(raw.get("category") or raw.get("cat") or "")
        if cat in ("table", "counter", "cabinet", "lower_cabinet"):
            size = [0.6, 0.4, 0.3]
        elif cat in ("drawer", "tray", "bin", "basket"):
            size = [0.22, 0.18, 0.1]
        else:
            size = [0.08, 0.08, 0.08]
    size = [max(float(v), 0.015) for v in size[:3]]
    pos = [float(v) for v in pos[:3]]
    yaw_deg = float(raw.get("yawDeg", raw.get("yaw", 0.0)) or 0.0)
    if "yaw" in raw and "yawDeg" not in raw and abs(yaw_deg) <= 6.3:
        yaw_rad = yaw_deg
    else:
        yaw_rad = math.radians(yaw_deg)
    cat = str(raw.get("category") or raw.get("cat") or "unknown")
    role = str(raw.get("role") or cat)
    color = raw.get("color")
    sigma = float(raw.get("uncertaintyM", 0.012) or 0.012)
    existence = float(raw.get("existence", 1.0) or 1.0)
    return {
        "id": oid,
        "category": cat,
        "center": [round(pos[0], 4), round(pos[1], 4), round(pos[2], 4)],
        "size": [round(size[0], 4), round(size[1], 4), round(size[2], 4)],
        "yaw": round(yaw_rad, 4),
        "sigma": round(sigma, 4),
        "existence": round(existence, 3),
        "color": str(color) if color else None,
        "role": role,
        "on": raw.get("on"),
        "vlmVerified": bool(raw.get("vlmVerified", False)),
    }


def _compute_scene_view(objects: list[dict[str, Any]], self_pose: dict[str, Any]) -> dict[str, Any]:
    """Compute a stable default camera framing all known objects and the robot."""
    xs = [o["center"][0] for o in objects] + [self_pose["x"]]
    ys = [o["center"][1] for o in objects] + [self_pose["y"]]
    zs = [o["center"][2] for o in objects]
    if not xs:
        return {"lookat": [0.0, 0.0, 0.4], "distance": 2.4, "azimuth": 90.0, "elevation": -50.0, "fovy": 45.0}
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    cz = max(0.05, min(0.9, (min_z + max_z) / 2.0))
    span = max(max_x - min_x, max_y - min_y, 0.9)
    distance = max(1.6, min(9.0, span * 1.45))
    return {
        "lookat": [round(cx, 3), round(cy, 3), round(cz, 3)],
        "distance": round(distance, 3),
        "azimuth": 90.0,
        "elevation": -50.0,
        "fovy": 45.0,
    }


def _sensor_list_for(bench_key: str, timeline: dict[str, Any]) -> list[str]:
    if bench_key == "steward_bot":
        return ["head_camera", "wide_camera"]
    labels = timeline.get("camera_labels") or []
    return [str(lbl).split(" ", 1)[0] for lbl in labels] or ["main_camera"]


@dataclass
class StepSnapshot:
    """Reconstructed console state for a single episode timeline step."""

    step_idx: int
    sim_t: float
    frame_idx: int
    ego_version: int
    self_pose: dict[str, Any]
    objects: list[dict[str, Any]]
    holding_id: str | None
    gripper_state: str
    active_skill: str | None
    skill_started_t: float | None
    plan_steps: list[dict[str, str]]
    plan_current: str
    plan_difficulty: str
    goal_checks: list[dict[str, str]]
    goal_complete: bool
    events: list[dict[str, Any]]
    error_history: list[list[Any]]
    recall: float | None
    category_accuracy: float | None


@dataclass
class BenchmarkReplay:
    """Loaded benchmark replay bundle with precomputed step snapshots."""

    bench_key: str
    bench_name: str
    bench_short: str
    engine: str
    renderer: str
    body_profile: str
    resolution: str
    episode_id: str
    model: str
    task_goal: str
    task_goal_full: str
    final_summary: str
    robot_id: str
    body_desc: dict[str, Any]
    cameras: list[str]
    default_phase: str
    default_view: dict[str, Any]
    frames: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    steps: list[dict[str, Any]]
    snapshots: list[StepSnapshot]
    ground_truth_base: list[dict[str, Any]]
    floor_box: dict[str, Any]
    verdict: dict[str, Any]
    thinking_by_id: dict[str, str] = field(default_factory=dict)


def _load_raw_tool_results(raw_dir: Path) -> dict[int, str]:
    events_path = raw_dir / "events.jsonl"
    raw_tool_results: dict[int, str] = {}
    if not events_path.exists():
        return raw_tool_results

    step_counter = 0
    cur_results: list[str] = []
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        et = ev.get("type")
        if et == "status" and ev.get("phase") == "step_start":
            if step_counter > 0 and cur_results:
                raw_tool_results[step_counter] = "\n---\n".join(cur_results)
            step_counter += 1
            cur_results = []
        elif et == "tool_result":
            cur_results.append(str(ev.get("result") or ""))
        elif et == "status" and ev.get("phase") == "step_end":
            if step_counter > 0 and cur_results:
                raw_tool_results[step_counter] = "\n---\n".join(cur_results)
                cur_results = []
    if step_counter > 0 and cur_results:
        raw_tool_results[step_counter] = "\n---\n".join(cur_results)
    return raw_tool_results


def _load_benchmark(meta: dict[str, Any], replays_dir: Path) -> BenchmarkReplay:
    bench_key = meta["key"] if "key" in meta else meta["bench_key"]
    bdir = replays_dir / bench_key
    tl = json.loads((bdir / "timeline.json").read_text(encoding="utf-8"))

    raw_dir = bdir / "raw"
    eval_path = raw_dir / "eval.json"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    raw_tool_results = _load_raw_tool_results(raw_dir)

    robot_id = BENCH_ROBOT_IDS.get(bench_key, f"{_WORLD_NS}robot-1")
    body_id = tl.get("body_profile") or "steward-bot"
    if bench_key == "steward_bot":
        body_id = "steward-bot"
    body_desc = {
        "id": body_id,
        "label": f"{tl['bench_short']} · {tl.get('body_profile', body_id)}",
        "description": f"{tl.get('engine', '')} · {tl.get('renderer', '')} · {tl.get('resolution', '')}",
        "registered": True,
        "skills": True,
    }
    cameras = _sensor_list_for(bench_key, tl)
    default_phase = eval_data.get("phase") or ("phase1-sam" if bench_key == "steward_bot" else "phase1")

    steps = tl.get("steps") or []
    frames = tl.get("frames") or []
    observations = tl.get("observations") or []
    verdict = tl.get("verdict") or {}
    met_checks = list(verdict.get("met_checks") or ["task_success"])
    first_success_call = verdict.get("first_success_call")

    # Pass 1: discover all ego objects across the episode so groundTruth & recall are well-formed.
    all_objs_by_id: dict[str, dict[str, Any]] = {}
    initial_objs_list: list[dict[str, Any]] = []
    initial_self: dict[str, Any] = {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": 0.01}
    got_initial_self = False

    for step in steps:
        sidx = step["step_idx"]
        text = raw_tool_results.get(sidx) or step.get("execution_raw") or ""
        sp = _extract_self_pose(text)
        if sp and not got_initial_self:
            initial_self = {
                "x": float(sp.get("x", 0.0) or 0.0),
                "y": float(sp.get("y", 0.0) or 0.0),
                "yaw": math.radians(float(sp.get("yawDeg", 0.0) or 0.0)),
                "sigma": 0.01,
            }
            got_initial_self = True
        step_found_objs: list[dict[str, Any]] = []
        for obj in _extract_json_objects(text):
            if isinstance(obj.get("objects"), list):
                for item in obj["objects"]:
                    if isinstance(item, dict):
                        norm = _normalize_ego_obj(item)
                        if norm:
                            all_objs_by_id[norm["id"]] = norm
                            step_found_objs.append(norm)
            if isinstance(obj.get("visible"), list):
                for item in obj["visible"]:
                    if isinstance(item, dict):
                        norm = _normalize_ego_obj(item)
                        if norm and norm["id"] not in all_objs_by_id:
                            all_objs_by_id[norm["id"]] = norm
                            step_found_objs.append(norm)
            norm_single = _normalize_ego_obj(obj)
            if norm_single:
                prev = all_objs_by_id.get(norm_single["id"])
                if prev:
                    merged = dict(prev)
                    for k, v in norm_single.items():
                        if v is not None:
                            merged[k] = v
                    all_objs_by_id[norm_single["id"]] = merged
                else:
                    all_objs_by_id[norm_single["id"]] = norm_single
                step_found_objs.append(all_objs_by_id[norm_single["id"]])
        if not initial_objs_list and step_found_objs:
            initial_objs_list = list({o["id"]: o for o in step_found_objs}.values())

    # Compute floor box covering all known objects + robot start
    all_objs_list = list(all_objs_by_id.values())
    default_view = _compute_scene_view(all_objs_list, initial_self)
    xs = [o["center"][0] for o in all_objs_list] + [initial_self["x"]]
    ys = [o["center"][1] for o in all_objs_list] + [initial_self["y"]]
    min_x, max_x = (min(xs), max(xs)) if xs else (-1.0, 1.0)
    min_y, max_y = (min(ys), max(ys)) if ys else (-1.0, 1.0)
    floor_box = {
        "id": f"{_WORLD_NS}room/floor",
        "category": "floor",
        "role": "environment",
        "center": [round((min_x + max_x) / 2.0, 3), round((min_y + max_y) / 2.0, 3), 0.0],
        "size": [round(max(2.2, (max_x - min_x) + 1.2), 3), round(max(1.8, (max_y - min_y) + 1.2), 3), 0.02],
        "yaw": 0.0,
        "upright": True,
    }

    # Build skill milestone outline for the native Robot Plan panel
    skill_sequence: list[tuple[int, str]] = []
    for idx, step in enumerate(steps):
        if "skill_run" in (step.get("apis") or []):
            m = re.search(r"skill_run\(([^)]+)\)", step.get("code_or_tool") or "")
            sk_name = m.group(1) if m else "skill"
            skill_sequence.append((idx, sk_name))

    raw_grasp_events = list(eval_data.get("grasp_events_tail") or [])

    # Pass 2: simulate step-by-step state snapshots
    cur_objs: dict[str, dict[str, Any]] = {}
    cur_self = dict(initial_self)
    cur_holding: str | None = None
    cur_gripper = "open"
    ego_version = 1
    events_acc: list[dict[str, Any]] = [
        {"t": 0.0, "type": "episode/start", "entity": tl.get("episode_id"), "robot": robot_id}
    ]
    error_hist: list[list[Any]] = []
    snapshots: list[StepSnapshot] = []
    thinking_by_id: dict[str, str] = {}
    total_sim_t = float(verdict.get("sim_time_s") or 1.0)
    total_obj_count = max(len(all_objs_by_id), 1)
    completed_skills: set[int] = set()
    placed_once = False

    for idx, step in enumerate(steps):
        sidx = int(step["step_idx"])
        step_t = float(step.get("sim_t") or 0.0)
        fidx = int(step.get("frame_idx") or 0)
        if fidx < len(frames) and frames[fidx].get("sim_t") is not None:
            step_t = max(step_t, float(frames[fidx]["sim_t"]))
        if step_t == 0.0 and len(steps) > 1:
            step_t = round(total_sim_t * (idx / max(len(steps) - 1, 1)), 2)

        text = raw_tool_results.get(sidx) or step.get("execution_raw") or ""
        sp = _extract_self_pose(text)
        if sp:
            cur_self = {
                "x": float(sp.get("x", cur_self["x"]) or cur_self["x"]),
                "y": float(sp.get("y", cur_self["y"]) or cur_self["y"]),
                "yaw": math.radians(float(sp.get("yawDeg", math.degrees(cur_self["yaw"])) or 0.0)),
                "sigma": 0.01,
            }
            if "holding" in sp:
                cur_holding = sp["holding"]

        updated_obs = False
        for obj in _extract_json_objects(text):
            if isinstance(obj.get("objects"), list):
                for item in obj["objects"]:
                    if isinstance(item, dict):
                        norm = _normalize_ego_obj(item)
                        if norm:
                            cur_objs[norm["id"]] = norm
                            updated_obs = True
            if isinstance(obj.get("visible"), list):
                for item in obj["visible"]:
                    if isinstance(item, dict):
                        norm = _normalize_ego_obj(item)
                        if norm:
                            prev = cur_objs.get(norm["id"], {})
                            merged = dict(prev)
                            merged.update({k: v for k, v in norm.items() if v is not None})
                            cur_objs[norm["id"]] = merged
                            updated_obs = True
            if obj.get("skill") and obj.get("state"):
                sk = str(obj["skill"])
                st_val = str(obj["state"])
                post = obj.get("postcondition") or {}
                if st_val == "succeeded":
                    completed_skills.add(idx)
                    if sk == "pick":
                        held_id = post.get("held") or cur_holding
                        cur_holding = held_id
                        cur_gripper = "closed"
                        after_pos = post.get("target_pos_after")
                        if held_id and held_id in cur_objs and isinstance(after_pos, list) and len(after_pos) >= 3:
                            cur_objs[held_id]["center"] = [round(float(v), 4) for v in after_pos[:3]]
                        events_acc.append({"t": round(step_t, 2), "type": "grasp/attach", "entity": held_id, "robot": robot_id})
                    elif sk == "place":
                        placed_once = True
                        if cur_holding and cur_holding in cur_objs:
                            m_spot = re.search(r"move above place spot \(([0-9.\-]+),\s*([0-9.\-]+)", text)
                            if m_spot:
                                cur_objs[cur_holding]["center"][0] = float(m_spot.group(1))
                                cur_objs[cur_holding]["center"][1] = float(m_spot.group(2))
                        events_acc.append({"t": round(step_t, 2), "type": "grasp/release", "entity": cur_holding, "robot": robot_id})
                        cur_holding = None
                        cur_gripper = "open"
                    elif sk == "open":
                        events_acc.append({"t": round(step_t, 2), "type": "grasp/handle", "entity": post.get("target") or "drawer", "robot": robot_id})
                    elif sk == "close":
                        events_acc.append({"t": round(step_t, 2), "type": "grasp/handle-release", "entity": post.get("target") or "drawer", "robot": robot_id})
                    else:
                        events_acc.append({"t": round(step_t, 2), "type": f"skill/{sk}", "entity": post.get("target"), "robot": robot_id})
                else:
                    events_acc.append({"t": round(step_t, 2), "type": "grasp/miss", "entity": sk, "robot": robot_id})

            if "ego_predict" in (step.get("apis") or []) and isinstance(obj.get("plan"), dict):
                dock = obj["plan"].get("dock")
                if isinstance(dock, list) and len(dock) >= 2 and (abs(dock[0]) > 1e-4 or abs(dock[1]) > 1e-4):
                    cur_self["next_dock"] = (float(dock[0]), float(dock[1]))

        if "skill_run" in (step.get("apis") or []) and "next_dock" in cur_self:
            dx, dy = cur_self.pop("next_dock")
            cur_self["x"] = round(dx, 4)
            cur_self["y"] = round(dy, 4)

        if step.get("holding") is not None:
            cur_holding = step["holding"]
            cur_gripper = "closed"

        if not cur_objs and initial_objs_list:
            for o in initial_objs_list:
                cur_objs[o["id"]] = dict(o)

        if updated_obs:
            ego_version += 1

        for ge in raw_grasp_events:
            gt_t = float(ge.get("t") or 0.0)
            if gt_t <= step_t + 0.05:
                if not any(abs(e["t"] - gt_t) < 0.05 and e["type"] == ge.get("type") for e in events_acc):
                    raw_ent = ge.get("entity")
                    ent = (
                        f"{_WORLD_NS}{raw_ent}"
                        if isinstance(raw_ent, str) and not raw_ent.startswith((_WORLD_NS, "e:"))
                        else raw_ent
                    )
                    raw_rob = ge.get("robot")
                    rob = (
                        f"{_WORLD_NS}{raw_rob}"
                        if isinstance(raw_rob, str) and not raw_rob.startswith(_WORLD_NS)
                        else (raw_rob or robot_id)
                    )
                    events_acc.append({
                        "t": round(gt_t, 2),
                        "type": ge.get("type", "event"),
                        "entity": ent,
                        "robot": rob,
                    })

        if step.get("execution_status") == "error":
            events_acc.append({"t": round(step_t, 2), "type": "code/error", "entity": step.get("code_or_tool", "")[:40], "robot": robot_id})
        elif idx == len(steps) - 1:
            events_acc.append({"t": round(step_t, 2), "type": "episode/pass", "entity": f"{len(met_checks)}/{len(met_checks)}", "robot": robot_id})

        checks_state: list[dict[str, str]] = []
        if bench_key == "steward_bot" and len(met_checks) == 6:
            has_open = any(e["type"] == "grasp/handle" for e in events_acc)
            has_pick = any(e["type"] == "grasp/attach" for e in events_acc)
            has_place = any(e["type"] == "grasp/release" for e in events_acc) or placed_once
            has_close = any(e["type"] == "grasp/handle-release" and e["t"] > 8.0 for e in events_acc) or (idx >= len(steps) - 4)
            flags = [
                True,
                has_open,
                has_pick,
                has_place,
                has_place,
                has_close or idx == len(steps) - 1,
            ]
            for cid, met in zip(met_checks, flags):
                checks_state.append({"id": cid, "status": "met" if met else "pending"})
            goal_complete = all(flags)
        else:
            done = (
                (first_success_call is not None and sidx >= int(first_success_call))
                or "success True" in text
                or idx == len(steps) - 1
            )
            for cid in met_checks:
                checks_state.append({"id": cid, "status": "met" if done else "pending"})
            goal_complete = done

        plan_steps: list[dict[str, str]] = [{"name": "场景感知 (ego_state)", "status": "done" if idx >= 1 else "active"}]
        for sk_idx, sk_name in skill_sequence:
            if sk_idx in completed_skills or idx > sk_idx:
                st_label = "done"
            elif idx == sk_idx:
                st_label = "active"
            else:
                st_label = "pending"
            plan_steps.append({"name": f"执行 {sk_name}", "status": st_label})
        plan_steps.append({"name": "验证任务完成", "status": "done" if idx == len(steps) - 1 else ("active" if goal_complete else "pending")})

        active_skill = None
        skill_started_t = None
        if "skill_run" in (step.get("apis") or []):
            m_sk = re.search(r"skill_run\(([^)]+)\)", step.get("code_or_tool") or "")
            active_skill = m_sk.group(1) if m_sk else "skill"
            skill_started_t = step_t

        objs_copy = [{k: v for k, v in o.items() if k not in ("on", "vlmVerified")} for o in cur_objs.values()]
        recall = round(min(1.0, len(cur_objs) / total_obj_count), 3) if cur_objs else None
        vlm_cnt = sum(1 for o in cur_objs.values() if o.get("vlmVerified"))
        cat_acc = round(vlm_cnt / len(cur_objs), 3) if (cur_objs and vlm_cnt) else None
        if recall is not None:
            mean_sig = sum(o["sigma"] for o in cur_objs.values()) / max(len(cur_objs), 1)
            error_hist.append([round(step_t, 2), round(mean_sig, 4), None, recall, default_phase])

        reasoning = (step.get("thinking") or step.get("assistant_text") or "(Completed)").strip()
        code = (step.get("code") or "").strip()
        exec_res = (step.get("execution_result") or "").strip()
        full_parts = [reasoning]
        if code:
            full_parts.append(f"--- Code ({step.get('code_or_tool', 'run_code')}) ---\n{code}")
        if exec_res:
            full_parts.append(f"--- Execution ---\n{exec_res}")
        entry_id = f"{bench_key}:{sidx}"
        thinking_by_id[entry_id] = "\n\n".join(full_parts)

        snapshots.append(
            StepSnapshot(
                step_idx=sidx,
                sim_t=round(step_t, 2),
                frame_idx=fidx,
                ego_version=ego_version,
                self_pose={
                    "x": round(cur_self["x"], 4),
                    "y": round(cur_self["y"], 4),
                    "yaw": round(cur_self["yaw"], 4),
                    "sigma": cur_self["sigma"],
                },
                objects=objs_copy,
                holding_id=cur_holding,
                gripper_state=cur_gripper,
                active_skill=active_skill,
                skill_started_t=skill_started_t,
                plan_steps=plan_steps,
                plan_current=step.get("code_or_tool") or "推理中",
                plan_difficulty=step.get("execution_result", "") if step.get("execution_status") == "error" else "",
                goal_checks=checks_state,
                goal_complete=goal_complete,
                events=sorted(events_acc, key=lambda e: e["t"])[-25:],
                error_history=[list(row) for row in error_hist[-300:]],
                recall=recall,
                category_accuracy=cat_acc,
            )
        )

    gt_base: list[dict[str, Any]] = [floor_box]
    for o in all_objs_list:
        gt_base.append(
            {
                "id": f"{_WORLD_NS}{o['id'].removeprefix('e:')}",
                "category": o["category"],
                "role": "furniture" if o["category"] in ("table", "counter", "cabinet", "lower_cabinet") else "object",
                "center": list(o["center"]),
                "size": list(o["size"]),
                "yaw": o["yaw"],
                "upright": True,
            }
        )

    return BenchmarkReplay(
        bench_key=bench_key,
        bench_name=tl["bench_name"],
        bench_short=tl["bench_short"],
        engine=tl.get("engine", ""),
        renderer=tl.get("renderer", ""),
        body_profile=tl.get("body_profile", body_id),
        resolution=tl.get("resolution", ""),
        episode_id=tl.get("episode_id", bench_key),
        model=tl.get("model", "deepseek-flash"),
        task_goal=tl.get("task_goal", ""),
        task_goal_full=tl.get("task_goal_full") or tl.get("task_goal", ""),
        final_summary=tl.get("final_summary") or "",
        robot_id=robot_id,
        body_desc=body_desc,
        cameras=cameras,
        default_phase=default_phase,
        default_view=default_view,
        frames=frames,
        observations=observations,
        steps=steps,
        snapshots=snapshots,
        ground_truth_base=gt_base,
        floor_box=floor_box,
        verdict=verdict,
        thinking_by_id=thinking_by_id,
    )


def _camera_frame(cam: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    az = math.radians(float(cam["azimuth"]))
    el = math.radians(float(cam["elevation"]))
    fwd = [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
    up = [-math.cos(az) * math.sin(el), -math.sin(az) * math.sin(el), math.cos(el)]
    right = [
        fwd[1] * up[2] - fwd[2] * up[1],
        fwd[2] * up[0] - fwd[0] * up[2],
        fwd[0] * up[1] - fwd[1] * up[0],
    ]
    lookat = cam["lookat"]
    dist = float(cam["distance"])
    pos = [lookat[i] - dist * fwd[i] for i in range(3)]
    fovy = float(cam.get("fovy", 45.0))
    f = (height / 2.0) / math.tan(math.radians(fovy) / 2.0)
    return {"fwd": fwd, "up": up, "right": right, "pos": pos, "f": f, "w": width, "h": height}


def _project_point(frame: dict[str, Any], p: list[float]) -> tuple[float, float] | None:
    d = [p[0] - frame["pos"][0], p[1] - frame["pos"][1], p[2] - frame["pos"][2]]
    z = d[0] * frame["fwd"][0] + d[1] * frame["fwd"][1] + d[2] * frame["fwd"][2]
    if z < 0.05:
        return None
    x = d[0] * frame["right"][0] + d[1] * frame["right"][1] + d[2] * frame["right"][2]
    y = d[0] * frame["up"][0] + d[1] * frame["up"][1] + d[2] * frame["up"][2]
    return (frame["w"] / 2.0 + frame["f"] * x / z, frame["h"] / 2.0 - frame["f"] * y / z)


def _obb_corners(center: list[float], size: list[float], yaw: float) -> list[list[float]]:
    hx, hy, hz = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    corners = []
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            for sz in (-hz, hz):
                wx = center[0] + c * sx - s * sy
                wy = center[1] + s * sx + c * sy
                wz = center[2] + sz
                corners.append([wx, wy, wz])
    return corners


_OBB_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


class ReplayBridge:
    """Thread-safe state and rendering engine for the 10-benchmark Steward Console Replay."""

    def __init__(
        self,
        replays_dir: Path,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        initial_speed: int | float | str = 1,
    ) -> None:
        self.replays_dir = replays_dir.resolve()
        self.host = host
        self.port = port
        manifest_path = self.replays_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing replay manifest at {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.benchmarks: dict[str, BenchmarkReplay] = {}
        self.order: list[str] = []
        for entry in manifest["benchmarks"]:
            rep = _load_benchmark(entry, self.replays_dir)
            self.benchmarks[rep.bench_key] = rep
            self.order.append(rep.bench_key)
        if not self.order:
            raise ValueError(f"No benchmarks listed in {manifest_path}")

        self._lock = threading.Lock()
        self._image_cache: dict[tuple[Any, ...], bytes] = {}
        self.active_key: str = self.order[0]
        self.episode_gen: int = 1
        self.phase: str = self.benchmarks[self.active_key].default_phase
        self.paused: bool = False
        self.speed: int | float | str = _parse_speed(initial_speed)
        self.view_camera: dict[str, Any] = dict(self.benchmarks[self.active_key].default_view)
        self.view_fps: float = 10.0
        self.view_w: int = RENDER_W
        self.view_h: int = RENDER_H
        self.view_rev: int = 1

        self.step_pos: int = 0
        self.frame_pos: int = 0
        self.step_entered_wall: float = time.monotonic()
        self.last_frame_step_wall: float = time.monotonic()
        self.finished_wall: float | None = None
        self.frame_seq_counter: dict[str, int] = {"world": 1, "ego": 1}
        self.last_rendered_sig: dict[str, tuple[Any, ...]] = {}
        self.phase_events: list[dict[str, Any]] = []
        self.user_chat: list[dict[str, Any]] = []
        self.chat_seq_offset: int = 10000

        self._running = True
        self._thread = threading.Thread(target=self._playback_loop, name="replay-clock", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)

    def _speed_multiplier(self) -> float:
        if self.speed == "max":
            return 14.0
        return max(0.25, float(self.speed))

    def _playback_loop(self) -> None:
        while self._running:
            time.sleep(0.04)
            with self._lock:
                if self.paused:
                    continue
                rep = self.benchmarks[self.active_key]
                n_steps = len(rep.steps)
                if n_steps == 0:
                    continue
                now = time.monotonic()
                mult = self._speed_multiplier()
                step_dur = BASE_STEP_DURATION_S / mult

                cur_snap = rep.snapshots[self.step_pos]
                target_fidx = cur_snap.frame_idx

                if self.frame_pos < target_fidx:
                    gap = max(1, target_fidx - self.frame_pos)
                    frame_interval = max(0.045, (step_dur * 0.85) / gap)
                    if now - self.last_frame_step_wall >= frame_interval:
                        self.frame_pos += 1
                        self.last_frame_step_wall = now
                elif self.frame_pos > target_fidx:
                    self.frame_pos = target_fidx

                if self.step_pos < n_steps - 1:
                    if now - self.step_entered_wall >= step_dur and self.frame_pos >= target_fidx:
                        self.step_pos += 1
                        self.step_entered_wall = now
                        self.last_frame_step_wall = now
                else:
                    if self.frame_pos >= target_fidx:
                        if self.finished_wall is None:
                            self.finished_wall = now
                        elif now - self.finished_wall >= (END_HOLD_S / min(mult, 4.0)):
                            self._reset_locked(keep_paused=False)
                    else:
                        self.finished_wall = None

    def _reset_locked(self, keep_paused: bool = False) -> None:
        rep = self.benchmarks[self.active_key]
        self.episode_gen += 1
        self.step_pos = 0
        self.frame_pos = rep.snapshots[0].frame_idx if rep.snapshots else 0
        now = time.monotonic()
        self.step_entered_wall = now
        self.last_frame_step_wall = now
        self.finished_wall = None
        self.paused = keep_paused
        self.phase_events.clear()
        self.user_chat.clear()

    def load_episode(self, scenario: str) -> dict[str, Any]:
        with self._lock:
            if scenario not in self.benchmarks:
                raise KeyError(f"unknown scenario {scenario!r}")
            self.active_key = scenario
            rep = self.benchmarks[scenario]
            self.phase = rep.default_phase
            self.view_camera = dict(rep.default_view)
            self.view_rev += 1
            self._reset_locked(keep_paused=False)
            return {
                "scenario": scenario,
                "robots": {rep.robot_id: f"http://{self.host}:{self.port}"},
                "task": rep.task_goal_full,
            }

    def reset_episode(self) -> dict[str, Any]:
        with self._lock:
            self._reset_locked(keep_paused=False)
            self.view_rev += 1
            return {"reset": True}

    def control_clock(self, action: str, value: Any = None) -> dict[str, Any]:
        with self._lock:
            if action == "pause":
                self.paused = True
            elif action == "resume":
                self.paused = False
                now = time.monotonic()
                self.step_entered_wall = now
                self.last_frame_step_wall = now
                self.finished_wall = None
            elif action == "speed":
                self.speed = _parse_speed(value)
            else:
                raise ValueError("action must be pause, resume or speed")
            snap = self.benchmarks[self.active_key].snapshots[self.step_pos]
            return {"paused": self.paused, "speed": self.speed, "t": self._interpolated_t_locked(snap)}

    def set_phase(self, level: str) -> dict[str, Any]:
        known = {p["level"] for p in PHASES_CATALOG}
        if level not in known:
            raise ValueError(f"unknown phase level {level!r}")
        with self._lock:
            self.phase = level
            snap = self.benchmarks[self.active_key].snapshots[self.step_pos]
            self.phase_events.append({"t": self._interpolated_t_locked(snap), "type": "phase/switch", "level": level})
            return {"level": self.phase, "levels": PHASES_CATALOG}

    def set_view(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            changed = False
            cam = body.get("camera") if isinstance(body, dict) else None
            if isinstance(cam, dict):
                for key in ("lookat", "distance", "azimuth", "elevation"):
                    if key in cam and cam[key] != self.view_camera.get(key):
                        self.view_camera[key] = cam[key]
                        changed = True
            if isinstance(body, dict):
                if "fps" in body:
                    self.view_fps = max(1.0, min(30.0, float(body["fps"])))
                if "width" in body:
                    nw = max(256, min(1920, int(body["width"])))
                    if nw != self.view_w:
                        self.view_w = nw
                        changed = True
                if "height" in body:
                    nh = max(192, min(1440, int(body["height"])))
                    if nh != self.view_h:
                        self.view_h = nh
                        changed = True
            if changed:
                self.view_rev += 1
            return self.view_state_locked()

    def view_state_locked(self) -> dict[str, Any]:
        rep = self.benchmarks[self.active_key]
        return {
            "world": {
                "settings": {
                    "camera": self.view_camera,
                    "fps": self.view_fps,
                    "width": self.view_w,
                    "height": self.view_h,
                },
                "fps": round(self.view_fps, 2),
                "frame": self.frame_seq_counter["world"],
                "renderMs": 2.0,
                "error": None,
            },
            "ego": {
                rep.robot_id: {
                    "settings": {
                        "camera": self.view_camera,
                        "fps": self.view_fps,
                        "width": self.view_w,
                        "height": self.view_h,
                    },
                    "fps": round(self.view_fps, 2),
                    "frame": self.frame_seq_counter["ego"],
                    "renderMs": 2.5,
                    "error": None,
                }
            },
        }

    def view_state(self) -> dict[str, Any]:
        with self._lock:
            return self.view_state_locked()

    def _interpolated_t_locked(self, snap: StepSnapshot) -> float:
        rep = self.benchmarks[self.active_key]
        t = snap.sim_t
        if 0 <= self.frame_pos < len(rep.frames):
            ft = rep.frames[self.frame_pos].get("sim_t")
            if ft is not None:
                t = max(t, float(ft))
        return round(t, 2)

    def scenarios_payload(self) -> dict[str, Any]:
        with self._lock:
            rep = self.benchmarks[self.active_key]
            catalog = []
            for key in self.order:
                b = self.benchmarks[key]
                catalog.append(
                    {
                        "name": b.bench_key,
                        "task": f"{b.bench_name} — {b.task_goal}",
                        "mission": None,
                        "robots": {b.robot_id: b.body_desc},
                        "built": True,
                    }
                )
            return {
                "scenarios": list(self.order),
                "catalog": catalog,
                "bodies": [rep.body_desc],
                "body": rep.body_desc["id"],
            }

    def console_state(self) -> dict[str, Any]:
        with self._lock:
            rep = self.benchmarks[self.active_key]
            snap = rep.snapshots[self.step_pos]
            cur_t = self._interpolated_t_locked(snap)

            ego_by_gt = {f"{_WORLD_NS}{o['id'].removeprefix('e:')}": o for o in snap.objects}
            gt_list = []
            for item in rep.ground_truth_base:
                copied = dict(item)
                if item["id"] in ego_by_gt:
                    copied["center"] = list(ego_by_gt[item["id"]]["center"])
                gt_list.append(copied)
            gt_list.append(
                {
                    "id": rep.robot_id,
                    "category": "steward-bot",
                    "role": "robot",
                    "center": [snap.self_pose["x"], snap.self_pose["y"], 0.5],
                    "size": [0.42, 0.42, 0.9],
                    "yaw": snap.self_pose["yaw"],
                    "upright": True,
                }
            )

            matches = {o["id"]: f"{_WORLD_NS}{o['id'].removeprefix('e:')}" for o in snap.objects}
            ego_payload = {
                "version": snap.ego_version,
                "t": cur_t,
                "self": snap.self_pose,
                "objects": snap.objects,
                "holding": [snap.holding_id] if snap.holding_id else [],
            }

            thinking_entries = []
            for idx in range(self.step_pos + 1):
                st = rep.steps[idx]
                sidx = int(st["step_idx"])
                eid = f"{rep.bench_key}:{sidx}"
                reasoning = (st.get("thinking") or st.get("assistant_text") or "(Completed)").strip()
                full_text = rep.thinking_by_id.get(eid, reasoning)
                preview = reasoning[-TEXT_PREVIEW_LIMIT:] if len(reasoning) > TEXT_PREVIEW_LIMIT else reasoning
                conclusions = []
                if st.get("code_or_tool"):
                    conclusions.append(st["code_or_tool"])
                if st.get("execution_result"):
                    conclusions.append(st["execution_result"])
                thinking_entries.append(
                    {
                        "id": eid,
                        "step": sidx,
                        "active": idx == self.step_pos,
                        "text": preview,
                        "truncated": len(full_text) > len(preview),
                        "totalChars": len(full_text),
                        "conclusion": conclusions,
                    }
                )

            combined_events = sorted(snap.events + self.phase_events, key=lambda e: e["t"])[-25:]
            satisfied = sum(1 for c in snap.goal_checks if c["status"] == "met")

            return {
                "loaded": True,
                "view": dict(rep.default_view),
                "scenario": rep.bench_key,
                "embodiments": {rep.robot_id: rep.body_desc},
                "phase": {"level": self.phase, "levels": PHASES_CATALOG},
                "task": f"[{rep.bench_short} · {rep.model}] {rep.task_goal_full}",
                "goal": {
                    "kind": "episode-checks",
                    "complete": snap.goal_complete,
                    "failed": False,
                    "checks": snap.goal_checks,
                    "satisfied": satisfied,
                    "total": len(snap.goal_checks),
                },
                "t": cur_t,
                "paused": self.paused,
                "speed": self.speed,
                "groundTruth": gt_list,
                "holding": {
                    rep.robot_id: {
                        "holding": snap.holding_id,
                        "gripper": snap.gripper_state,
                        "grippers": {"gripper": {"holding": snap.holding_id, "state": snap.gripper_state}},
                    }
                },
                "events": combined_events,
                "robots": {
                    rep.robot_id: {
                        "ego": ego_payload,
                        "metrics": {
                            "t": cur_t,
                            "recall": snap.recall,
                            "falsePositives": 0,
                            "meanPositionErrorM": None,
                            "meanSizeErrorM": None,
                            "meanNees3": None,
                            "categoryAccuracy": snap.category_accuracy,
                            "selfPositionErrorM": None,
                            "phase": self.phase,
                        },
                        "matches": matches,
                        "errorHistory": snap.error_history,
                        "camera": f"robot:{rep.robot_id}",
                        "cameras": rep.cameras,
                        "embodiment": rep.body_desc,
                    }
                },
                "thinking": {rep.robot_id: {"entries": thinking_entries, "error": None}},
                "perceptionAlerts": [],
            }

    def thinking_text(self, robot: str, entry: str) -> dict[str, Any]:
        with self._lock:
            rep = self.benchmarks[self.active_key]
            if robot and robot != rep.robot_id:
                raise KeyError(entry)
            text = rep.thinking_by_id.get(entry)
            if text is None:
                for b in self.benchmarks.values():
                    if entry in b.thinking_by_id:
                        text = b.thinking_by_id[entry]
                        break
            if text is None:
                raise KeyError(entry)
            return {"id": entry, "text": text}

    def chat_state(self, since: int = 0, activity_since: int = 0) -> dict[str, Any]:
        with self._lock:
            rep = self.benchmarks[self.active_key]
            snap = rep.snapshots[self.step_pos]
            cur_t = self._interpolated_t_locked(snap)
            robot_label = rep.robot_id.removeprefix(_WORLD_NS)
            n_steps = len(rep.steps)
            is_running = not self.paused and (self.step_pos < n_steps - 1 or self.frame_pos < snap.frame_idx)

            messages: list[dict[str, Any]] = [
                {
                    "id": 1,
                    "agent": "robot",
                    "role": "user",
                    "text": rep.task_goal_full,
                    "t": 0.0,
                }
            ]
            msg_id = 2
            activity: list[dict[str, Any]] = []
            act_id = 1

            for idx in range(self.step_pos + 1):
                st = rep.steps[idx]
                st_snap = rep.snapshots[idx]
                st_t = st_snap.sim_t
                desc = st.get("code_or_tool") or "run_code"
                code = st.get("code") or ""
                exec_res = st.get("execution_result") or ""
                exec_raw = st.get("execution_raw") or ""
                status = "error" if st.get("execution_status") == "error" else "completed"

                if code:
                    messages.append(
                        {
                            "id": msg_id,
                            "agent": "robot",
                            "role": "tool",
                            "tool": st.get("tool") or "run_code",
                            "input": {"description": desc, "code": code},
                            "status": status,
                            "text": exec_raw[:1200],
                            "t": st_t,
                        }
                    )
                    msg_id += 1

                if st.get("assistant_text"):
                    messages.append(
                        {
                            "id": msg_id,
                            "agent": "robot",
                            "role": "assistant",
                            "text": st["assistant_text"],
                            "t": st_t,
                        }
                    )
                    msg_id += 1

                act_kind = (
                    "difficulty"
                    if status == "error"
                    else ("skill" if "skill_run" in (st.get("apis") or []) else "step")
                )
                act_text = f"{desc} → {exec_res}" if exec_res else desc
                activity.append({"id": act_id, "t": st_t, "kind": act_kind, "text": act_text})
                act_id += 1

            last_asst = next((m.get("text", "") for m in reversed(messages) if m.get("role") == "assistant"), "")
            if self.step_pos == n_steps - 1 and rep.final_summary and rep.final_summary.strip() != last_asst.strip():
                messages.append(
                    {
                        "id": msg_id,
                        "agent": "robot",
                        "role": "assistant",
                        "text": rep.final_summary,
                        "t": cur_t,
                    }
                )
                msg_id += 1
                activity.append({"id": act_id, "t": cur_t, "kind": "state", "text": "running"})
                act_id += 1

            messages.extend(self.user_chat)
            activity_last = activity[-1]["id"] if activity else 0
            filtered_activity = [e for e in activity if e["id"] > activity_since]
            filtered_messages = [m for m in messages if m["id"] > since]

            wait_info = None
            if is_running:
                cur_step = rep.steps[self.step_pos]
                if "skill_run" in (cur_step.get("apis") or []):
                    wait_info = {
                        "kind": "run_code",
                        "since": time.time() - max(0.0, time.monotonic() - self.step_entered_wall),
                        "tool": "run_code",
                        "detail": (cur_step.get("code_or_tool") or "")[:80],
                    }
                else:
                    wait_info = {
                        "kind": "llm",
                        "since": time.time() - max(0.0, time.monotonic() - self.step_entered_wall),
                        "detail": f"{rep.model} 推理第 {cur_step['step_idx']} 步",
                    }

            plan_block = {
                "plan": {
                    "goal": rep.task_goal,
                    "source": f"Ego Harness ({rep.model})",
                    "round": 1,
                    "t": cur_t,
                    "state": "running",
                    "current": snap.plan_current,
                    "difficulty": snap.plan_difficulty,
                    "steps": snap.plan_steps,
                },
                "skill": (
                    {"skill": snap.active_skill, "started": snap.skill_started_t or cur_t}
                    if snap.active_skill
                    else None
                ),
                "activity": filtered_activity,
                "activityLast": activity_last,
                "boot": f"replay-{rep.bench_key}-{self.episode_gen}",
                "t": cur_t,
            }

            return {
                "agents": {
                    "world": {
                        "label": "World Harness",
                        "available": True,
                        "reason": None,
                        "busy": False,
                        "sessionId": f"world-{rep.bench_key}",
                        "wait": None,
                    },
                    "robot": {
                        "label": robot_label,
                        "available": True,
                        "reason": None,
                        "busy": False,
                        "sessionId": rep.episode_id,
                        "wait": wait_info,
                        "control": None,
                        "alerts": [],
                        "plan": plan_block,
                    },
                },
                "messages": filtered_messages,
            }

    def post_chat(self, agent: str, message: str) -> dict[str, Any]:
        text = (message or "").strip()
        if not text:
            raise ValueError("message is empty")
        with self._lock:
            self.chat_seq_offset += 1
            uid = self.chat_seq_offset
            self.user_chat.append(
                {"id": uid, "agent": agent, "role": "user", "text": text, "t": time.time()}
            )
            self.chat_seq_offset += 1
            aid = self.chat_seq_offset
            rep = self.benchmarks[self.active_key]
            self.user_chat.append(
                {
                    "id": aid,
                    "agent": agent,
                    "role": "assistant",
                    "text": (
                        f"[回放模式] 当前正在回放 {rep.bench_name}（{rep.model} · "
                        f"第 {self.step_pos + 1}/{len(rep.steps)} 步）。可使用顶部场景下拉切换 10 个基准或控制暂停/倍速/重置。"
                    ),
                    "t": time.time(),
                }
            )
            return {"accepted": True, "id": uid}

    def _frame_file_for_locked(self, rep: BenchmarkReplay, frame_idx: int) -> Path | None:
        if not rep.frames:
            return None
        idx = max(0, min(frame_idx, len(rep.frames) - 1))
        return _resolve_replay_asset(self.replays_dir, rep.frames[idx]["url"])

    def _observation_file_for_locked(
        self, rep: BenchmarkReplay, sim_t: float, sensor: str | None = None
    ) -> Path | None:
        if not rep.observations:
            return None
        candidates = rep.observations
        if sensor:
            matched = [o for o in candidates if o["camera"] == sensor]
            if matched:
                candidates = matched
        best = min(
            candidates,
            key=lambda o: abs((float(o["sim_t"]) if o.get("sim_t") is not None else 0.0) - sim_t),
        )
        return _resolve_replay_asset(self.replays_dir, best["url"])

    def _encode_jpeg(self, img: Image.Image, quality: int = 88) -> bytes:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def _cache_put(self, key: tuple[Any, ...], value: bytes) -> None:
        if len(self._image_cache) > 512:
            self._image_cache.clear()
        self._image_cache[key] = value

    def _render_world_image_locked(self, rep: BenchmarkReplay, fidx: int, w: int, h: int) -> bytes:
        cache_key = ("world", rep.bench_key, fidx, w, h)
        cached = self._image_cache.get(cache_key)
        if cached is not None:
            return cached
        fpath = self._frame_file_for_locked(rep, fidx)
        canvas = Image.new("RGB", (w, h), (17, 21, 26))
        top_bar = 38
        if fpath is not None:
            src = Image.open(fpath).convert("RGB")
            fitted = ImageOps.contain(src, (w - 16, max(64, h - top_bar - 10)), method=Image.Resampling.LANCZOS)
            ox = (w - fitted.width) // 2
            oy = top_bar + ((h - top_bar - fitted.height) // 2)
            canvas.paste(fitted, (ox, oy))
        draw = ImageDraw.Draw(canvas)
        frame_lbl = rep.frames[fidx].get("label", f"Frame {fidx + 1}") if fidx < len(rep.frames) else ""
        hud = f"{rep.bench_name}  |  {rep.model}  |  {frame_lbl}  |  PASS"
        draw.rectangle([0, 0, w, top_bar - 2], fill=(15, 18, 22))
        draw.line([(0, top_bar - 2), (w, top_bar - 2)], fill=(42, 49, 58), width=1)
        draw.text((14, 12), hud, fill=(221, 227, 234))
        data = self._encode_jpeg(canvas)
        self._cache_put(cache_key, data)
        return data

    def _render_ego_image_locked(
        self, rep: BenchmarkReplay, snap: StepSnapshot, fidx: int, cam: dict[str, Any], w: int, h: int
    ) -> bytes:
        cam_key = (
            round(float(cam["lookat"][0]), 3),
            round(float(cam["lookat"][1]), 3),
            round(float(cam["lookat"][2]), 3),
            round(float(cam["distance"]), 3),
            round(float(cam["azimuth"]), 1),
            round(float(cam["elevation"]), 1),
            round(float(cam.get("fovy", 45.0)), 1),
        )
        cache_key = ("ego", rep.bench_key, self.step_pos, fidx, cam_key, w, h)
        cached = self._image_cache.get(cache_key)
        if cached is not None:
            return cached

        canvas = Image.new("RGB", (w, h), (17, 21, 26))
        draw = ImageDraw.Draw(canvas)
        fr = _camera_frame(cam, w, h)

        fl = rep.floor_box
        fc = fl["center"]
        fs = fl["size"]
        z0 = fc[2]
        x0, x1 = fc[0] - fs[0] / 2.0, fc[0] + fs[0] / 2.0
        y0, y1 = fc[1] - fs[1] / 2.0, fc[1] + fs[1] / 2.0

        gx = math.ceil(x0 * 2) / 2.0
        while gx <= x1:
            p_a = _project_point(fr, [gx, y0, z0])
            p_b = _project_point(fr, [gx, y1, z0])
            if p_a and p_b:
                draw.line([p_a, p_b], fill=(32, 39, 48), width=1)
            gx += 0.5
        gy = math.ceil(y0 * 2) / 2.0
        while gy <= y1:
            p_a = _project_point(fr, [x0, gy, z0])
            p_b = _project_point(fr, [x1, gy, z0])
            if p_a and p_b:
                draw.line([p_a, p_b], fill=(32, 39, 48), width=1)
            gy += 0.5

        fl_pts = [_project_point(fr, [px, py, z0]) for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        if all(fl_pts):
            for i in range(4):
                draw.line([fl_pts[i], fl_pts[(i + 1) % 4]], fill=(55, 65, 81), width=2)

        def cam_dist(o: dict[str, Any]) -> float:
            c = o["center"]
            return sum((c[i] - fr["pos"][i]) ** 2 for i in range(3))

        for obj in sorted(snap.objects, key=cam_dist, reverse=True):
            corners = _obb_corners(obj["center"], obj["size"], obj["yaw"])
            pts = [_project_point(fr, c) for c in corners]
            if not all(pts):
                continue
            is_held = snap.holding_id == obj["id"]
            col = COLOR_RGB.get(obj.get("color") or "", CATEGORY_RGB.get(obj["category"], (255, 159, 67)))
            if is_held:
                col = (255, 159, 67)
            line_w = 3 if is_held else 2
            for a, b in _OBB_EDGES:
                draw.line([pts[a], pts[b]], fill=col, width=line_w)
            center_2d = _project_point(fr, [obj["center"][0], obj["center"][1], obj["center"][2] + obj["size"][2] / 2.0])
            if center_2d:
                tag = f"{obj['id']} {obj['category']}"
                tx, ty = int(center_2d[0]), int(center_2d[1]) - 12
                draw.text((tx - len(tag) * 3, ty), tag, fill=col)

        rx, ry, ryaw = snap.self_pose["x"], snap.self_pose["y"], snap.self_pose["yaw"]
        r_corners = _obb_corners([rx, ry, 0.25], [0.34, 0.34, 0.5], ryaw)
        r_pts = [_project_point(fr, c) for c in r_corners]
        if all(r_pts):
            for a, b in _OBB_EDGES:
                draw.line([r_pts[a], r_pts[b]], fill=(74, 163, 255), width=2)
        p_head = _project_point(fr, [rx + 0.4 * math.cos(ryaw), ry + 0.4 * math.sin(ryaw), 0.15])
        p_base = _project_point(fr, [rx, ry, 0.15])
        if p_base and p_head:
            draw.line([p_base, p_head], fill=(255, 159, 67), width=3)

        pip_src: Image.Image | None = None
        fpath = self._frame_file_for_locked(rep, fidx)
        if rep.bench_key == "steward_bot" and fpath is not None:
            full_im = Image.open(fpath).convert("RGB")
            if full_im.size == (800, 480):
                pip_src = full_im.crop((480, 0, 800, 240))
        if pip_src is None:
            obs_path = self._observation_file_for_locked(rep, snap.sim_t) or fpath
            if obs_path is not None:
                pip_src = Image.open(obs_path).convert("RGB")
        if pip_src is not None:
            pip_w, pip_h = 240, 180
            pip = ImageOps.contain(pip_src, (pip_w, pip_h), method=Image.Resampling.LANCZOS)
            px = w - pip.width - 12
            py = 12
            draw.rectangle([px - 2, py - 2, px + pip.width + 2, py + pip.height + 2], outline=(255, 159, 67), fill=(15, 18, 22))
            canvas.paste(pip, (px, py))

        hud = f"Ego State ES v{snap.ego_version} | {len(snap.objects)} objects | holding={snap.holding_id or 'none'}"
        draw.rectangle([10, 10, min(w - 270, 18 + len(hud) * 7), 34], fill=(15, 18, 22))
        draw.text((16, 16), hud, fill=(255, 210, 166))

        data = self._encode_jpeg(canvas)
        self._cache_put(cache_key, data)
        return data

    def console_frame(self, view: str, after: int | None) -> tuple[bytes, dict[str, str]] | None:
        with self._lock:
            rep = self.benchmarks[self.active_key]
            snap = rep.snapshots[self.step_pos]
            fidx = max(0, min(self.frame_pos, max(len(rep.frames) - 1, 0)))
            cam = dict(self.view_camera)
            cam.setdefault("fovy", rep.default_view.get("fovy", 45.0))

            vkey = "ego" if view == "ego" else "world"
            sig = (
                (rep.bench_key, self.episode_gen, fidx, self.view_rev, self.view_w, self.view_h)
                if vkey == "world"
                else (rep.bench_key, self.episode_gen, self.step_pos, fidx, self.view_rev, self.view_w, self.view_h)
            )
            if self.last_rendered_sig.get(vkey) != sig:
                self.last_rendered_sig[vkey] = sig
                self.frame_seq_counter[vkey] += 1

            idx = self.frame_seq_counter[vkey]
            if after is not None and idx == after:
                return None

            if vkey == "world":
                img_bytes = self._render_world_image_locked(rep, fidx, self.view_w, self.view_h)
            else:
                img_bytes = self._render_ego_image_locked(rep, snap, fidx, cam, self.view_w, self.view_h)

            headers = {
                "X-Frame-Index": str(idx),
                "X-Frame-Seq": str(idx),
                "X-Frame-Stamp": f"{time.time():.3f}",
                "X-Frame-Camera": json.dumps(
                    {
                        "lookat": cam["lookat"],
                        "distance": cam["distance"],
                        "azimuth": cam["azimuth"],
                        "elevation": cam["elevation"],
                    }
                ),
                "X-Frame-Meta": json.dumps({"t": self._interpolated_t_locked(snap), "esVersion": snap.ego_version}),
                "X-Render-Fps": f"{self.view_fps:.1f}",
                "X-Render-Ms": "2.0",
                "Cache-Control": "no-store",
            }
            return img_bytes, headers

    def wca_render(self, camera: str, sensor: str | None, width: int, height: int, fmt: str) -> tuple[bytes, str]:
        with self._lock:
            rep = self.benchmarks[self.active_key]
            snap = rep.snapshots[self.step_pos]
            fidx = max(0, min(self.frame_pos, max(len(rep.frames) - 1, 0)))
            width = max(64, min(1920, width))
            height = max(64, min(1440, height))
            fmt = "png" if fmt == "png" else "jpeg"

            cache_key = ("render", rep.bench_key, fidx, camera, sensor or "", width, height, fmt)
            cached = self._image_cache.get(cache_key)
            if cached is not None:
                return cached, ("image/png" if fmt == "png" else "image/jpeg")

            src: Image.Image | None = None
            fpath = self._frame_file_for_locked(rep, fidx)
            if rep.bench_key == "steward_bot" and sensor in ("head_camera", "wide_camera"):
                if fpath is not None:
                    full_im = Image.open(fpath).convert("RGB")
                    if full_im.size == (800, 480):
                        src = full_im.crop((480, 0, 800, 240)) if sensor == "wide_camera" else full_im.crop((480, 240, 800, 480))
                if src is None:
                    obs_path = self._observation_file_for_locked(rep, snap.sim_t, sensor=sensor)
                    if obs_path is not None:
                        src = Image.open(obs_path).convert("RGB")

            if src is None and fpath is not None:
                full_img = Image.open(fpath).convert("RGB")
                cams = rep.cameras
                if sensor and sensor in cams and len(cams) > 1:
                    s_idx = cams.index(sensor)
                    n_cams = len(cams)
                    cw = full_img.width // n_cams
                    x_left = s_idx * cw
                    x_right = full_img.width if s_idx == n_cams - 1 else (s_idx + 1) * cw
                    src = full_img.crop((x_left, 0, x_right, full_img.height))
                else:
                    src = full_img

            canvas = Image.new("RGB", (width, height), (17, 21, 26))
            if src is not None:
                fitted = ImageOps.contain(src, (width, height), method=Image.Resampling.LANCZOS)
                canvas.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))

            buf = io.BytesIO()
            if fmt == "png":
                canvas.save(buf, format="PNG")
                ctype = "image/png"
            else:
                canvas.save(buf, format="JPEG", quality=88)
                ctype = "image/jpeg"
            out = buf.getvalue()
            self._cache_put(cache_key, out)
            return out, ctype

    def frame_progress(self) -> dict[str, int]:
        with self._lock:
            rep = self.benchmarks[self.active_key]
            return {
                "frame_idx": self.frame_pos,
                "frames_total": len(rep.frames),
                "step_pos": self.step_pos,
                "steps_total": len(rep.steps),
            }

    def segmentation_preview(self, robot: str, camera: str, after: str | None) -> dict[str, Any]:
        with self._lock:
            rep = self.benchmarks[self.active_key]
            snap = rep.snapshots[self.step_pos]
            fidx = max(0, min(self.frame_pos, max(len(rep.frames) - 1, 0)))
            frame_id = f"{rep.bench_key}:{self.episode_gen}:{fidx}:{camera}"
            if after and after == frame_id:
                return {"active": True, "error": None, "frame": None}

            img_path = self._observation_file_for_locked(rep, snap.sim_t, sensor=camera) or self._frame_file_for_locked(rep, fidx)
            data_uri = ""
            if img_path is not None:
                im = Image.open(img_path).convert("RGB")
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=85)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                data_uri = f"data:image/jpeg;base64,{b64}"

            labels = []
            for idx_o, o in enumerate(snap.objects[:10]):
                col = COLOR_RGB.get(o.get("color") or "", CATEGORY_RGB.get(o["category"], (255, 159, 67)))
                labels.append(
                    {
                        "id": o["id"],
                        "category": o["category"],
                        "color": f"#{col[0]:02x}{col[1]:02x}{col[2]:02x}",
                        "score": round(0.95 - idx_o * 0.02, 2),
                    }
                )
            return {
                "active": True,
                "error": None,
                "frame": {
                    "id": frame_id,
                    "stamp": self._interpolated_t_locked(snap),
                    "image": data_uri,
                    "labels": labels,
                },
            }


class BridgeHTTPHandler(BaseHTTPRequestHandler):
    """HTTP handler exposing Steward Console and World Control API endpoints."""

    bridge: ReplayBridge
    console_html_bytes: bytes
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: dict[str, str] | None = None,
        head_only: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if not head_only and body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw, {"Cache-Control": "no-store"})

    def _send_no_content(self) -> None:
        self.send_response(204)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _read_json_body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _serve_static(self, raw_path: str, head_only: bool = False) -> None:
        if raw_path in ("", "/", "/index.html"):
            self.send_response(302)
            self.send_header("Location", "/console")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        rel = unquote(raw_path).lstrip("/")
        if rel.startswith("replays/"):
            rel = rel.removeprefix("replays/")
        root = self.bridge.replays_dir
        target = (root / rel).resolve()
        if target != root and root not in target.parents:
            self._send_json(403, {"error": "forbidden"})
            return
        if not target.is_file():
            self._send_json(404, {"error": f"not found: {raw_path}"})
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if not ctype:
            ctype = "application/octet-stream"
        size = target.stat().st_size
        rng = self.headers.get("Range")
        cache_hdr = {} if str(target).endswith((".mp4", ".jpg", ".png", ".webp")) else {"Cache-Control": "no-cache"}

        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
            if m:
                s, e = m.groups()
                if s == "":
                    start, end = max(0, size - int(e or 0)), size - 1
                else:
                    start, end = int(s), min(int(e) if e else size - 1, size - 1)
                if start >= size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                for k, v in cache_hdr.items():
                    self.send_header(k, v)
                self.end_headers()
                if not head_only:
                    with open(target, "rb") as fh:
                        fh.seek(start)
                        left = length
                        try:
                            while left > 0:
                                chunk = fh.read(min(1 << 20, left))
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                left -= len(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        for k, v in cache_hdr.items():
            self.send_header(k, v)
        self.end_headers()
        if not head_only:
            with open(target, "rb") as fh:
                try:
                    while True:
                        chunk = fh.read(1 << 20)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    def do_HEAD(self) -> None:
        self._handle_get(head_only=True)

    def do_GET(self) -> None:
        self._handle_get(head_only=False)

    def _handle_get(self, head_only: bool) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        q = {k: vals[-1] for k, vals in parse_qs(parsed.query, keep_blank_values=True).items()}

        if path in ("/console", "/console/"):
            self._send_bytes(
                200,
                "text/html; charset=utf-8",
                self.console_html_bytes,
                {"Cache-Control": "no-cache"},
                head_only=head_only,
            )
            return

        if path == "/scenarios":
            self._send_json(200, self.bridge.scenarios_payload())
            return

        if path == "/console/state":
            self._send_json(200, self.bridge.console_state())
            return

        if path == "/console/thinking":
            robot = q.get("robot", "")
            entry = q.get("entry", "")
            if not entry:
                self._send_json(400, {"error": "需要指定思考记录 entry"})
                return
            try:
                self._send_json(200, self.bridge.thinking_text(robot, entry))
            except KeyError:
                self._send_json(404, {"error": "这条思考记录已不可用，请刷新后重试"})
            return

        if path == "/console/frame":
            view = q.get("view", "world")
            after_raw = q.get("after")
            after = int(after_raw) if (after_raw and after_raw.isdigit()) else None
            res = self.bridge.console_frame(view, after)
            if res is None:
                self._send_no_content()
                return
            img_bytes, hdrs = res
            self._send_bytes(200, "image/jpeg", img_bytes, hdrs, head_only=head_only)
            return

        if path == "/wca/render":
            camera = q.get("camera", "overview")
            sensor = q.get("sensor")
            try:
                width = int(q.get("width", 800) or 800)
                height = int(q.get("height", 600) or 600)
            except ValueError:
                self._send_json(400, {"error": "invalid width or height"})
                return
            fmt = q.get("format", "jpeg")
            img_bytes, ctype = self.bridge.wca_render(camera, sensor, width, height, fmt)
            self._send_bytes(
                200,
                ctype,
                img_bytes,
                {"Cache-Control": "no-store"},
                head_only=head_only,
            )
            return

        if path == "/console/chat":
            since = int(q.get("since", 0) or 0)
            activity = int(q.get("activity", 0) or 0)
            self._send_json(200, self.bridge.chat_state(since, activity))
            return

        if path == "/console/segmentation":
            robot = q.get("robot", "")
            camera = q.get("camera", "head_camera")
            after = q.get("after")
            self._send_json(200, self.bridge.segmentation_preview(robot, camera, after))
            return

        if path == "/console/localization":
            self._send_json(200, {})
            return

        if path == "/console/view":
            self._send_json(200, self.bridge.view_state())
            return

        if path == "/wca/phase":
            with self.bridge._lock:
                self._send_json(200, {"level": self.bridge.phase, "levels": PHASES_CATALOG})
            return

        if path == "/wca/status":
            st = self.bridge.console_state()
            fp = self.bridge.frame_progress()
            self._send_json(
                200,
                {
                    "scenario": st["scenario"],
                    "t": st["t"],
                    "paused": st["paused"],
                    "speed": st["speed"],
                    "robots": st["holding"],
                    "events": st["events"],
                    "frame_idx": fp["frame_idx"],
                    "frames_total": fp["frames_total"],
                    "step_pos": fp["step_pos"],
                    "steps_total": fp["steps_total"],
                },
            )
            return

        if path == "/wca/goal":
            st = self.bridge.console_state()
            self._send_json(200, {"goal": st["goal"]})
            return

        if path == "/wca/scene":
            st = self.bridge.console_state()
            self._send_json(200, {"entities": st["groundTruth"]})
            return

        self._serve_static(path, head_only=head_only)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._read_json_body()

        try:
            if path == "/wca/episode":
                action = body.get("action")
                if action == "load":
                    scenario = str(body.get("scenario") or "")
                    self._send_json(200, self.bridge.load_episode(scenario))
                elif action == "reset":
                    self._send_json(200, self.bridge.reset_episode())
                else:
                    self._send_json(400, {"error": "action must be load or reset"})
                return

            if path == "/wca/clock":
                action = str(body.get("action") or "")
                self._send_json(200, self.bridge.control_clock(action, body.get("value")))
                return

            if path == "/wca/phase":
                self._send_json(200, self.bridge.set_phase(str(body.get("level") or "")))
                return

            if path == "/console/view":
                self._send_json(200, self.bridge.set_view(body))
                return

            if path == "/console/alerts/ack":
                self._send_json(200, {"robot": {}, "perception": []})
                return

            if path == "/console/chat":
                self._send_json(
                    200,
                    self.bridge.post_chat(str(body.get("agent") or "robot"), str(body.get("message") or "")),
                )
                return

            if path == "/console/chat/reset":
                with self.bridge._lock:
                    self.bridge.user_chat.clear()
                self._send_json(200, {"reset": True})
                return

            if path == "/console/chat/stop":
                self._send_json(200, {"stopped": True})
                return

            self._send_json(404, {"error": f"unknown endpoint {path}"})
        except KeyError as exc:
            self._send_json(404, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline Steward Console Replay Server for 10 passing pure-DeepSeek benchmark episodes.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--replays-dir",
        type=Path,
        default=DEFAULT_REPLAYS_DIR,
        help=f"Path to replays directory containing manifest.json (default: {DEFAULT_REPLAYS_DIR})",
    )
    parser.add_argument(
        "--console-html",
        type=Path,
        default=DEFAULT_CONSOLE_HTML,
        help=f"Path to unmodified teacher console.html (default: {DEFAULT_CONSOLE_HTML})",
    )
    parser.add_argument(
        "--speed",
        type=_parse_speed,
        default=1.0,
        help="Initial playback speed multiplier (positive float or 'max', default: 1.0)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    console_html_path = args.console_html.resolve()
    if not console_html_path.is_file():
        raise FileNotFoundError(f"Missing teacher console.html at {console_html_path}")

    console_bytes = console_html_path.read_bytes()
    bridge = ReplayBridge(
        replays_dir=args.replays_dir,
        host=args.host,
        port=args.port,
        initial_speed=args.speed,
    )

    class ConfiguredHandler(BridgeHTTPHandler):
        pass

    ConfiguredHandler.bridge = bridge
    ConfiguredHandler.console_html_bytes = console_bytes

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True
        request_queue_size = 64

    server = ReusableThreadingHTTPServer((args.host, args.port), ConfiguredHandler)
    print(
        f"Steward Console Replay listening on http://{args.host}:{args.port}/console "
        f"(benchmarks={len(bridge.order)}, speed={bridge.speed}x)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.stop()
        server.server_close()


if __name__ == "__main__":
    main()
