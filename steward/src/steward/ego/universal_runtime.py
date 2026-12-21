"""Universal Ego Engine (``STEWARD_EGO_ENGINE=universal``).

A self-contained, single-frame SAM 3 + RGB-D perception and direct geometric skill
execution runtime that implements the complete Steward Ego HTTP API contract without
importing legacy ``estimator.py`` / ``esim.py`` / ``skills.py`` or simulator ground truth.

All world data comes strictly through the Robot Port HTTP API, SAM 3 HTTP API, and
static embodiment YAML profiles under ``steward/embodiments/``.
"""

from __future__ import annotations

import base64
import collections
import copy
import hashlib
import io
import itertools
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from steward.assembly_profile import enabled as _assembly_enabled
from steward.diagnosis import classify_failure
from steward.ego import reflection, world_icl_ledger
from steward.ego.arm import Arm, ArmGeometry, VIRTUAL_JOINTS
from steward.ego.grid_arm import GridArm
from steward.ego.kinematics import gripper_pose as compute_gripper_pose
from steward.ego.perception import (
    box_of,
    decode_rgbd,
    face_colour_stats,
    match_face as perception_match_face,
    top_face,
    world_up_face,
)
from steward.ego.roles import RoleConfig, assign_roles
from steward.ego.segmenter import Sam3Client, SegmenterConfig, SegmenterError
from steward.ego.segmentation_preview import SegmentationPreview
from steward.ego.skill_catalog import PUBLIC_SKILLS
from steward.ego.vlm_grounder import (
    DEFAULT_MAX_BOXES,
    DEFAULT_MAX_CROPS,
    GENERIC_AMBIGUOUS_CATEGORIES,
    SomBox,
    VlmConfig,
    VlmGrounder,
    compute_relative_size_ranks,
    project_points_bbox,
    should_trigger_vlm,
)
from steward.embodiments import generated_profile
from steward.math3d import (
    matrix_from_quat,
    pose_compose,
    pose_inverse,
    quat_from_axis_angle,
    quat_from_yaw,
    quat_mul,
    quat_rotate,
    wrap_angle,
    yaw_from_quat,
)
from steward.net import HttpError, call
from steward.scene.schema import Entity, Est, Link, Relation, RigidTree, SceneState, exact, pose, primitive
from steward.viewloop import ViewLoop, ViewSettings

SELF_ID = "e:self"
SAM_MAX_PROMPTS = min(32, max(1, int(os.environ.get("STEWARD_DIRECT_SAM_CHUNK", "8"))))
DEFAULT_DETECT_THRESHOLD = float(os.environ.get("STEWARD_DIRECT_THRESHOLD", "0.20"))
DEFAULT_MERGE_IOU = 0.55
DEFAULT_RECEIPT_TTL_S = 300.0
WAYPOINT_STEP_M = 0.055
HEAD_HEIGHT_M = 1.50
CONTACT_STOP_MAX_ABOVE_M = 0.045
CONTACT_STOP_VEL_MPS = 0.006
CONTACT_STOP_DELTA_M = 0.001
CONTACT_STOP_TICKS = 4
FINGER_HOLD_GAP_M = 0.004

FIXED_BASE_NOTE = (
    "fixed in place: this robot cannot move its base (navigate is refused); it turns its arm about "
    "where it stands and works only within the arm's reach from here; its cameras do not turn with "
    "the arm, so there is no look_around"
)
FIXED_HEADING_NOTE = (
    "fixed in place and cannot turn: this robot cannot move or turn its base (navigate is refused); "
    "each arm works only along the line it stands with, within its reach from here; pick the arm "
    "whose line passes through the target; its cameras are fixed, so there is no look_around"
)

_SUPPORT_CATS = frozenset({
    "table", "counter", "sideboard", "cabinet", "shelf", "cabinet_shelf", "desk", "bench",
    "tabletop", "countertop", "platform", "stand", "island", "stove",
})
_TABLETOP_SUPPORT_CATS = frozenset({
    "table", "counter", "sideboard", "desk", "bench",
    "tabletop", "countertop", "platform", "stand", "island", "shelf", "cabinet_shelf",
})
_CONTAINER_CATS = frozenset({
    "bowl", "basket", "bin", "box", "giftbox", "giftbox_seen", "tray",
    "pot", "pan", "sink", "bucket", "crate", "container", "mug", "cup",
    "drawer", "hoop", "vase", "plate", "ramekin", "kettle",
})
_STRUCTURAL_CATS = frozenset({"wall", "floor", "ceiling", "room", "background"})
_APPLIANCE_CAVITY_CATS = frozenset({"microwave", "oven", "fridge", "refrigerator", "toaster_oven"})
_VERTICAL_RANK_WORDS = {
    "top": "top", "upper": "top", "middle": "middle", "mid": "middle", "bottom": "bottom", "lower": "bottom",
}
_BG_ARCHITECTURAL_CATS = frozenset({
    "wall_tile", "tile", "backsplash", "window", "kickplate",
    "baseboard", "trim", "molding", "floor_tile",
})
_OPENABLE_CATS = frozenset({
    "drawer", "drawer_front", "left_drawer", "right_drawer", "cabinet", "open_cabinet", "cabinet_door",
    "door", "microwave", "oven", "fridge", "refrigerator",
    "toaster", "toaster_oven", "dishwasher", "cupboard",
})
_DRAWER_LIKE_CATS = frozenset({"drawer", "drawer_front", "left_drawer", "right_drawer", "drawer_handle"})
_HANDLE_CATS = frozenset({"handle", "door_handle", "cabinet_handle", "drawer_handle", "gold_handle"})
_OPEN_HANDLE_PROMPTS = ("handle", "door handle", "cabinet handle", "drawer handle")
_HINGED_DOOR_CATS = frozenset({
    "cabinet", "cabinet_door", "open_cabinet_door", "closed_cabinet_door",
    "door", "fridge", "refrigerator", "fridge_door", "open_fridge_door", "closed_fridge_door",
    "microwave", "oven", "toaster_oven", "dishwasher", "cupboard",
})
_PANEL_APPLIANCE_CATS = frozenset({"microwave"})
_PANEL_PART_CATS = frozenset({"button", "start_button", "stop_button", "control_panel"})
_PANEL_PART_PROMPTS = ("start button", "button", "control panel")
_PRESSABLE_CATS = frozenset({
    "button", "start_button", "stop_button", "control_panel", "switch", "knob", "stove_knob",
    "lever", "faucet", "faucet_handle", "handle", "coffee_machine",
    "coffee_maker", "microwave", "stove", "sink", "toaster",
})
_ABSTRACT_DEST_PROMPTS = frozenset({"target", "goal", "destination", "spot", "marker", "waypoint", "zone"})
_GEO_MARKER_TOKENS = frozenset({"sphere", "ball", "circle", "dot", "disc", "ring", "marker", "pad", "site", "orb"})
_PURE_PRESSABLE_CATS = _PRESSABLE_CATS - _OPENABLE_CATS
_VLM_JUNK_SUBSTRS = (
    "region", "patch", "background", "unidentifi", "unknown", "empty_space",
    "robot_arm", "robot_gripper", "gripper", "shadow", "noise", "glare",
    "_edge", "_surface", "_with_",
)
_VLM_ROBOT_PART_CATS = frozenset({
    "robot", "arm", "gripper", "robot_base", "robot_gripper", "robot_arm", "robot_mount",
})
_VLM_ROBOT_PART_SUBSTRS = ("robot_base", "robot_gripper", "robot_arm", "robot_mount", "gripper")
_GENERIC_VLM_LABELS = GENERIC_AMBIGUOUS_CATEGORIES | {"carton", "packet", "container", "item", "food"}
_GENERIC_TARGET_PROMPTS = _GENERIC_VLM_LABELS | _SUPPORT_CATS | _STRUCTURAL_CATS | {"basket", "robot"}
_TARGET_SCAN_COOLDOWN_S = 15.0
_VLM_FOCUS_EXCLUDED_CATS = _STRUCTURAL_CATS | _SUPPORT_CATS | _OPENABLE_CATS | _BG_ARCHITECTURAL_CATS
_FLAT_REJECT_VLM_TOKENS = frozenset({
    "bowl", "ramekin", "cup", "mug", "can", "soup", "bottle", "carton", "jar", "pot", "kettle", "basket", "bin",
    "juice", "milk", "sauce", "soda",
})
_GENERIC_PROMOTABLE_VLM_CATS = frozenset({
    "can", "bottle", "carton", "box", "jar", "cup", "mug", "bowl", "tray",
})
_COMPACT_FLAT_VLM_TOKENS = frozenset({
    "packet", "sachet", "plate", "tray", "coaster", "saucer",
})
_BASKET_REJECT_VLM_TOKENS = frozenset({
    "soup", "can", "bottle", "packet", "ramekin", "cup", "mug", "sauce",
})


def _is_heavy_appliance_carcass(size: Any) -> bool:
    """True when 3D extent represents a deep appliance carcass/body block, never a thin door leaf."""
    return (
        min(float(size[0]), float(size[1])) >= 0.45
        and max(float(size[0]), float(size[1])) >= 0.65
        and float(size[2]) >= 0.85
    )


def _is_articulated_openable(obj: Any) -> bool:
    """True for articulated drawers/doors whose identity must not be downgraded to generic clutter."""
    if obj is None:
        return False
    cur_cat = getattr(obj, "category", "")
    if not _cat_matches_any(cur_cat, _OPENABLE_CATS):
        return False
    return (
        getattr(obj, "front_normal", None) is not None
        or (
            float(max(obj.size[0], obj.size[1])) >= 0.25
            and ("pullable" in getattr(obj, "affordances", ()) or _is_drawer_cat(cur_cat))
        )
    )


def _is_robot_part_vlm_label(clean_cat: str, raw_cat: str) -> bool:
    """True when VLM explicitly identified a box as robot hardware (base/arm/gripper)."""
    if clean_cat in _VLM_ROBOT_PART_CATS or raw_cat in _VLM_ROBOT_PART_CATS:
        return True
    if clean_cat.startswith("robot_") or raw_cat.startswith("robot_"):
        return True
    return any(tok in raw_cat or tok in clean_cat for tok in _VLM_ROBOT_PART_SUBSTRS)


def _is_valid_vlm_annotation(clean_cat: str, raw_cat: str, obj: Any) -> bool:
    """Reject non-object region/robot-part and physically inconsistent 3D VLM overwrites."""
    if not clean_cat or clean_cat in _STRUCTURAL_CATS or _is_robot_part_vlm_label(clean_cat, raw_cat):
        return False
    if any(tok in raw_cat or tok in clean_cat for tok in _VLM_JUNK_SUBSTRS):
        return False
    if obj is not None:
        sx, sy, sz = float(obj.size[0]), float(obj.size[1]), float(obj.size[2])
        max_xy, min_xy = max(sx, sy), min(sx, sy)
        obj_cat = str(getattr(obj, "category", "") or "").lower()
        cat_toks = set(re.split(r"[\s_\-]+", clean_cat))
        is_compact_fg = (
            not _cat_matches_any(obj_cat, _SUPPORT_CATS)
            and max_xy <= 0.35
        )
        if is_compact_fg and _cat_matches_any(clean_cat, _TABLETOP_SUPPORT_CATS):
            return False
        if "door" in clean_cat and (
            _is_heavy_appliance_carcass(obj.size)
            or (min_xy >= 0.28 and sz >= 1.15)
            or (
                clean_cat in (
                    "door", "cabinet_door", "open_cabinet_door", "closed_cabinet_door",
                    "fridge_door", "open_fridge_door", "closed_fridge_door",
                )
                and sz < 0.14
                and max_xy < 0.16
            )
        ):
            return False
        if (
            clean_cat in ("pot", "cooking_pot", "saucepan", "frying_pan")
            and min_xy <= 0.105
            and sz <= 0.080
            and max_xy <= 0.20
        ):
            return False
        is_thin_tall_door = (
            min_xy <= 0.18
            and sz >= 0.45
            and (
                "door" in obj_cat
                or any("door" in str(p).lower() for p in getattr(obj, "prompts", ()))
            )
        )
        if is_thin_tall_door and clean_cat in (
            "cabinet", "lower_cabinet", "upper_cabinet", "refrigerator", "fridge", "appliance",
            "shelf", "cabinet_shelf", "counter", "table", "countertop",
        ):
            return False
        if clean_cat in ("shelf", "cabinet_shelf") and (
            (sz >= 0.22 and min_xy <= 0.18)
            or (sz >= 0.10 and min_xy <= 0.04 and max_xy < 0.20)
        ):
            return False
        if sz >= 0.35 and min_xy <= 0.18 and _cat_matches_any(clean_cat, _TABLETOP_SUPPORT_CATS):
            return False
        if clean_cat in ("cabinet", "lower_cabinet", "upper_cabinet", "cupboard", "refrigerator", "fridge") and (
            sz < 0.22 and max_xy < 0.22
        ):
            return False
        if clean_cat in ("button", "start_button", "stop_button", "switch", "knob") and float(obj.size.max()) > 0.15:
            return False
        if clean_cat == "measuring_cup" and (sz >= 0.135 or max_xy >= 0.23):
            return False
        if clean_cat in ("cup", "mug", "measuring_cup", "bowl", "can", "bottle", "jar") and (
            sz <= 0.025 or max_xy <= 0.045
        ):
            return False
        if (
            _is_drawer_cat(clean_cat)
            and not _is_handle_cat(clean_cat)
            and (
                sz >= 0.38
                or max_xy >= 0.85
                or float(getattr(obj, "bottom_z", obj.center[2])) >= 0.96
                or float(obj.center[2]) >= 1.12
                or (min_xy >= 0.24 and float(getattr(obj, "top_z", obj.center[2])) >= 1.00)
                or (sz < 0.045 and min_xy >= 0.18)
            )
        ):
            return False
        if _is_articulated_openable(obj):
            cur_cat = getattr(obj, "category", "")
            if _is_drawer_cat(cur_cat) and float(obj.size[2]) <= 0.40:
                allowed = _DRAWER_LIKE_CATS | _HANDLE_CATS | frozenset({"cabinet", "cabinet_door", "door"})
                if not (_is_drawer_cat(clean_cat) or _is_handle_cat(clean_cat) or clean_cat in allowed):
                    return False
            elif not _cat_matches_any(clean_cat, _OPENABLE_CATS | _SUPPORT_CATS | _HANDLE_CATS):
                return False
        # Broad tabletop/furniture surfaces cannot be overwritten by small dishes or cans
        if max_xy >= 0.38 and min_xy >= 0.28:
            if (cat_toks & _FLAT_REJECT_VLM_TOKENS) or ("plate" in cat_toks and sz >= 0.055):
                return False
        # Very flat items (e.g., plates, packets, coasters) cannot become bowls, ramekins, cans, or bottles
        if sz <= 0.022 and max_xy >= 0.045 and (cat_toks & _FLAT_REJECT_VLM_TOKENS):
            return False
        # Open woven baskets / large bins cannot be overwritten by small packaged food items
        if obj_cat in ("basket", "bin", "crate") or (min_xy >= 0.12 and sz >= 0.09):
            if cat_toks & _BASKET_REJECT_VLM_TOKENS:
                return False
            if obj_cat == "basket" and min_xy >= 0.125 and sz >= 0.115 and "bowl" in cat_toks:
                return False
        # Tall narrow bottles/cartons cannot be overwritten as shallow dishes or cans
        if sz >= 0.120 and min_xy <= 0.048 and (cat_toks & {"soup", "bowl", "ramekin", "plate", "can"}):
            return False
        # Articulated furniture/cabinetry tracks (realistic drawer/cabinet dimensions) cannot become dishes/baskets
        is_trusted_drawer = (
            _is_drawer_cat(obj_cat)
            and 0.022 <= min_xy
            and max_xy <= 0.42
            and sz <= 0.35
        )
        is_trusted_cabinet = (
            obj_cat in ("cabinet", "lower_cabinet", "upper_cabinet", "cabinet_door", "cupboard")
            and 0.04 <= min_xy
            and max_xy <= 0.45
        )
        if (
            max_xy >= 0.14
            and (is_trusted_drawer or is_trusted_cabinet)
            and not _cat_matches_any(
                clean_cat, _DRAWER_LIKE_CATS | _OPENABLE_CATS | _HANDLE_CATS | _SUPPORT_CATS | _HINGED_DOOR_CATS
            )
        ):
            return False
        # Bowls and ramekins need real open rim width (>=6.8cm); reject narrow upright cans and tiny chips
        if max_xy <= 0.068 and (cat_toks & {"bowl", "ramekin"}):
            return False
        # Flat dish/packet labels cannot overwrite compact upright objects (>=4.2cm tall)
        if (
            not _cat_matches_any(obj_cat, _SUPPORT_CATS | _OPENABLE_CATS)
            and sz >= 0.042
            and max_xy <= 0.12
            and (cat_toks & _COMPACT_FLAT_VLM_TOKENS)
        ):
            return False
        # Oversized or tall furniture/appliances cannot be relabeled as a bowl (normal serving bowls reach ~0.38m x 0.16m)
        if "bowl" in cat_toks and (sz >= 0.20 or max_xy >= 0.42):
            return False
        # Paper-thin wall/edge slivers or <3.6cm chips cannot become cans, bottles, or dishes
        if (min_xy <= 0.009 or (max_xy <= 0.036 and sz < 0.050)) and (
            cat_toks & (_FLAT_REJECT_VLM_TOKENS | {"plate", "tray", "saucer", "coaster"})
        ):
            return False
    return True


def _is_handle_cat(cat: str) -> bool:
    return cat in _HANDLE_CATS or cat.endswith("_handle")


def _is_drawer_cat(cat: str) -> bool:
    return cat in _DRAWER_LIKE_CATS or cat.endswith("_drawer") or "drawer_front" in cat


def _is_shelf_cat(cat: str) -> bool:
    return cat in ("shelf", "cabinet_shelf") or cat.endswith("_shelf")


_ADJECTIVE_MODIFIER_WORDS = frozenset({
    "red", "green", "blue", "yellow", "orange", "purple", "pink", "brown", "beige",
    "black", "white", "gray", "grey", "silver", "gold", "golden", "clear", "transparent",
    "dark", "light", "bright", "tall", "short", "small", "medium", "large", "big",
    "tiny", "mini", "open", "closed", "wooden", "wood", "metal", "plastic", "ceramic",
    "woven", "round", "square", "rectangular", "cylindrical", "flat",
})
_COLOR_MODIFIER_WORDS = frozenset({
    "red", "green", "blue", "yellow", "orange", "purple", "pink", "brown", "beige",
    "black", "white", "gray", "grey", "silver", "gold", "golden",
})


def _strip_adjective_modifiers(cat: str) -> str:
    toks = [t for t in str(cat or "").strip().lower().split("_") if t]
    while len(toks) > 1 and toks[0] in _ADJECTIVE_MODIFIER_WORDS:
        toks = toks[1:]
    return "_".join(toks) if toks else str(cat or "").strip().lower()


def _cat_matches_any(cat: str, cat_set: frozenset[str]) -> bool:
    c = str(cat or "").strip().lower()
    if not c:
        return False
    if c in cat_set:
        return True
    stripped = _strip_adjective_modifiers(c)
    if stripped in cat_set:
        return True
    toks = stripped.split("_")
    if len(toks) > 1 and toks[-1] in cat_set:
        if cat_set is _HANDLE_CATS or not _is_handle_cat(stripped):
            return True
    return False


_CANONICAL_KNOWN_CATS = (
    _CONTAINER_CATS | _SUPPORT_CATS | _OPENABLE_CATS | _PURE_PRESSABLE_CATS | _HANDLE_CATS | _STRUCTURAL_CATS
)


def _canonicalize_vlm_category(raw_cat: str) -> str:
    """Preserve core semantic nouns (e.g. ``white_basket -> basket``) without stripping multi-word nouns like ``alphabet_soup``."""
    c = str(raw_cat or "").strip().lower()
    if c == "drawer_face":
        return "drawer"
    if not c or c in _CANONICAL_KNOWN_CATS:
        return c
    stripped = _strip_adjective_modifiers(c)
    if stripped in _CANONICAL_KNOWN_CATS:
        return stripped
    return c


def _is_container_obj(obj: Any) -> bool:
    return (
        _cat_matches_any(getattr(obj, "category", ""), _CONTAINER_CATS)
        or "container" in (getattr(obj, "affordances", ()) or ())
        or getattr(obj, "interior_z", None) is not None
    )


def _is_pure_pressable_obj(obj: Any) -> bool:
    cat = getattr(obj, "category", "")
    if _cat_matches_any(cat, _OPENABLE_CATS):
        return False
    affs = getattr(obj, "affordances", ()) or ()
    return _cat_matches_any(cat, _PURE_PRESSABLE_CATS) or ("pressable" in affs and "graspable" not in affs)
_DIRECT_SKILLS = tuple(dict.fromkeys((*PUBLIC_SKILLS, "look_around", "press", "turn_on", "turn_off")))
_COLORS: dict[str, list[float]] = {
    "red": [0.85, 0.15, 0.15],
    "green": [0.15, 0.70, 0.25],
    "blue": [0.15, 0.35, 0.90],
    "yellow": [0.92, 0.80, 0.15],
    "orange": [0.92, 0.48, 0.12],
    "purple": [0.55, 0.20, 0.75],
    "pink": [0.90, 0.45, 0.65],
    "brown": [0.48, 0.30, 0.16],
    "beige": [0.82, 0.72, 0.56],
    "black": [0.06, 0.06, 0.07],
    "white": [0.94, 0.94, 0.93],
    "gray": [0.50, 0.50, 0.50],
}
_CHROMATIC = {k: v for k, v in _COLORS.items() if k not in ("black", "white", "gray")}
_PLAN_STEP_STATES = frozenset({"pending", "active", "done", "failed", "skipped"})
_ALERT_MAX = 1500
_ACTIVITY_MAX = 300


def universal_ego_enabled() -> bool:
    """Return True iff ``STEWARD_EGO_ENGINE=universal`` (or legacy ``direct_macro``) is selected."""
    return os.environ.get("STEWARD_EGO_ENGINE", "stock").strip().lower() in {"universal", "direct_macro"}


direct_macro_enabled = universal_ego_enabled


# ---------------------------------------------------------------------------
# Helpers: colors, angles, declared envelopes, pure-Python robot model
# ---------------------------------------------------------------------------
def _color_name(rgb: np.ndarray, invalid_frac: float = 0.0) -> str:
    arr = np.asarray(rgb, float)
    if arr.size < 3 or not np.isfinite(arr).all():
        return "gray"
    hi, lo = float(arr.max()), float(arr.min())
    if invalid_frac > 0.15 and hi > 0.55 and (hi - lo) / max(hi, 1e-6) < 0.25:
        return "clear"
    if (hi - lo) / max(hi, 1e-6) < 0.18:
        return "black" if float(arr.mean()) < 65 / 255 else "gray" if hi < 0.55 else "white"
    best, best_d = "gray", math.inf
    for name, ref in _CHROMATIC.items():
        ref_arr = np.asarray(ref, float)
        scale = min(max(hi, 1e-3) / max(float(ref_arr.max()), 1e-3), 1.4)
        d = float(np.sum((arr - ref_arr * scale) ** 2))
        if d < best_d:
            best, best_d = name, d
    return best


def _pair(value: Any, name: str, default: tuple[float, float] | None = None) -> tuple[float, float]:
    if value is None and default is not None:
        return default
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"base.{name} must be [x, y] in metres, got {value!r}")
    x, y = (float(v) for v in value)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"base.{name} must be finite, got {value!r}")
    return x, y


def declared_base(identity: dict | None) -> dict | None:
    """Validate optional ``identity["base"]`` declaration from a Robot Port."""
    base = (identity or {}).get("base")
    if base is None:
        return None
    if not isinstance(base, dict) or "footprint" not in base:
        raise ValueError(f"identity base must be an object with a footprint, got {base!r}")
    length, width = _pair(base["footprint"], "footprint")
    if length <= 0 or width <= 0:
        raise ValueError(f"base.footprint must be positive, got {base['footprint']!r}")
    out = {
        "footprint": [length, width],
        "centre": list(_pair(base.get("centre"), "centre", (0.0, 0.0))),
        "pivot": list(_pair(base.get("pivot"), "pivot", (0.0, 0.0))),
    }
    for key in ("height", "groundClearance"):
        if base.get(key) is not None:
            val = float(base[key])
            if not math.isfinite(val) or val < 0 or (key == "height" and val == 0):
                raise ValueError(f"base.{key} must be positive, got {base[key]!r}")
            out[key] = val
    return out


def declared_arm(identity: dict | None) -> dict | None:
    """Validate optional ``identity["arm"]`` envelope declaration from a Robot Port."""
    arm = (identity or {}).get("arm")
    if arm is None:
        return None
    if not isinstance(arm, dict) or not ({"lift", "reach"} & set(arm)):
        raise ValueError(f"identity arm must be an object with lift and/or reach, got {arm!r}")
    out = {}
    for key in ("lift", "reach"):
        if arm.get(key) is None:
            continue
        lo, hi = _pair(arm[key], key)
        if lo < 0 or hi <= lo:
            raise ValueError(f"arm.{key} must satisfy 0 <= lo < hi, got {arm[key]!r}")
        out[key] = [lo, hi]
    return out


_LEFT_ARM_KEYS = frozenset({
    "left", "l", "l_link6", "fl_link6", "gripper_left", "left_gripper",
    "vx300s_left/gripper_link", "left_arm_gripper", "left_arm",
})
_RIGHT_ARM_KEYS = frozenset({
    "right", "r", "r_link6", "fr_link6", "gripper_right", "right_gripper",
    "vx300s_right/gripper_link", "right_arm_gripper", "right_arm",
})


def _normalize_arm_name(arm: Any) -> str | None:
    """Normalize arm selector aliases (``'L'``/``'left'``, ``'R'``/``'right'``, ``'auto'``)."""
    if arm is None:
        return "auto"
    if not isinstance(arm, str):
        return None
    low = arm.strip().lower()
    if not low or low == "auto":
        return "auto"
    if low in ("left", "l"):
        return "left"
    if low in ("right", "r"):
        return "right"
    return None


def _side_from_arm_key(key: Any) -> str | None:
    """Return ``'left'`` or ``'right'`` when ``key`` names a left/right arm or gripper slot."""
    if not isinstance(key, str):
        return None
    low = key.strip().lower()
    if not low or "wheel" in low or "castor" in low or "camera" in low:
        return None
    if low in _LEFT_ARM_KEYS:
        return "left"
    if low in _RIGHT_ARM_KEYS:
        return "right"
    if low.startswith(("fl_", "l_arm", "left_arm", "vx300s_left/", "gripper_left", "l_link", "l_joint")):
        return "left"
    if low.startswith(("fr_", "r_arm", "right_arm", "vx300s_right/", "gripper_right", "r_link", "r_joint")):
        return "right"
    if "left" in low and "right" not in low:
        return "left"
    if "right" in low and "left" not in low:
        return "right"
    return None


def _detect_joint_arm_groups(joints_obj: Any) -> dict[str, tuple[str, ...]]:
    """Detect paired left/right arm joint chains from a joint mapping or sequence."""
    if isinstance(joints_obj, dict):
        names = [str(k) for k in joints_obj.keys()]
    elif isinstance(joints_obj, (list, tuple, set)):
        names = [str(k) for k in joints_obj]
    else:
        return {}
    left_list: list[str] = []
    right_list: list[str] = []
    seen_l: set[str] = set()
    seen_r: set[str] = set()
    for name in names:
        low = name.lower()
        if any(tok in low for tok in ("wheel", "castor", "camera", "finger")) or re.search(r"(?:^|_)(?:fl|fr|l|r)_joint[78]$", low):
            continue
        side: str | None = None
        if low.startswith(("fl_joint", "vx300s_left/", "left_arm_", "l_joint")) or "/left_arm_" in low:
            side = "left"
        elif low.startswith(("fr_joint", "vx300s_right/", "right_arm_", "r_joint")) or "/right_arm_" in low:
            side = "right"
        if side == "left" and name not in seen_l:
            seen_l.add(name)
            left_list.append(name)
        elif side == "right" and name not in seen_r:
            seen_r.add(name)
            right_list.append(name)
    # Prefer canonical physical names (e.g. fl_joint1..6 over L_joint1..6 aliases) when both are present
    for pref_l, pref_r in (("fl_joint", "fr_joint"), ("vx300s_left/", "vx300s_right/"), ("left_arm_", "right_arm_")):
        sub_l = [n for n in left_list if n.lower().startswith(pref_l)]
        sub_r = [n for n in right_list if n.lower().startswith(pref_r)]
        if sub_l and sub_r:
            return {"left": tuple(sub_l), "right": tuple(sub_r)}
    if left_list and right_list:
        return {"left": tuple(left_list), "right": tuple(right_list)}
    return {}


def _classify_dual_gripper_dict(grippers: Any) -> dict[str, str]:
    """Return ``{'left': key_l, 'right': key_r}`` when ``grippers`` advertises both left and right grippers."""
    if not isinstance(grippers, dict) or len(grippers) < 2:
        return {}
    out: dict[str, str] = {}
    for k in grippers:
        side = _side_from_arm_key(k)
        if side in ("left", "right") and side not in out:
            out[side] = str(k)
    return out if ("left" in out and "right" in out) else {}


def _parse_mount_xyz(entry: Any, default_x: float, default_y: float, default_z: float) -> tuple[float, float, float]:
    """Extract base-frame ``(x, y, z)`` mount/shoulder coordinates from a mount spec."""
    if isinstance(entry, dict):
        p = entry.get("p") or entry.get("pos") or entry.get("position")
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            return (
                float(p[0]),
                float(p[1]),
                float(p[2]) if len(p) >= 3 else float(default_z),
            )
        if "tool_offset" in entry or "lateral" in entry:
            return (
                float(entry.get("tool_offset", default_x)),
                float(entry.get("lateral", default_y)),
                float(entry.get("z", default_z)),
            )
    elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
        return (
            float(entry[0]),
            float(entry[1]),
            float(entry[2]) if len(entry) >= 3 else float(default_z),
        )
    return (float(default_x), float(default_y), float(default_z))


def _extract_dual_arm_metadata(
    profile: dict | None,
    identity: dict | None,
    robot_model: dict | None,
    tool_offset: float,
    lateral: float,
    home_lift: float,
) -> tuple[bool, dict[str, tuple[float, float, float]], dict[str, str], dict[str, tuple[str, ...]]]:
    """Detect whether the embodiment has two arms and resolve base-frame mounts, grippers, and joint chains."""
    is_dual = False
    mounts: dict[str, tuple[float, float, float]] = {}
    grippers: dict[str, str] = {}
    chains: dict[str, tuple[str, ...]] = {}

    if profile is not None:
        arms_cfg = profile.get("arms") or []
        if len(arms_cfg) >= 2:
            is_dual = True
            for idx, a_cfg in enumerate(arms_cfg):
                if not isinstance(a_cfg, dict):
                    continue
                side = _side_from_arm_key(a_cfg.get("side") or a_cfg.get("id"))
                if side is None:
                    lat_a = float(a_cfg.get("lateral", 0.0))
                    if abs(lat_a) > 1e-4:
                        side = "left" if lat_a > 0.0 else "right"
                    else:
                        side = "left" if idx == 0 else "right"
                m_src = a_cfg.get("mounts")
                if isinstance(m_src, dict):
                    for mk, mv in m_src.items():
                        ms = _side_from_arm_key(mk) or side
                        mounts[ms] = _parse_mount_xyz(mv, a_cfg.get("tool_offset", tool_offset), a_cfg.get("lateral", 0.25 if ms == "left" else -0.25), home_lift)
                if side not in mounts:
                    mounts[side] = (
                        float(a_cfg.get("tool_offset") if a_cfg.get("tool_offset") is not None else tool_offset),
                        float(a_cfg.get("lateral") if a_cfg.get("lateral") is not None else (0.25 if side == "left" else -0.25)),
                        home_lift,
                    )
                if isinstance(a_cfg.get("chains"), dict):
                    for ck, cv in a_cfg["chains"].items():
                        cs = _side_from_arm_key(ck) or side
                        if isinstance(cv, (list, tuple)) and cv:
                            chains[cs] = tuple(str(j) for j in cv)
                elif isinstance(a_cfg.get("joints"), (list, tuple)) and a_cfg["joints"]:
                    chains[side] = tuple(str(j) for j in a_cfg["joints"])
        elif arms_cfg and isinstance(arms_cfg[0], dict):
            arm0 = arms_cfg[0]
            raw_mounts = arm0.get("mounts")
            if isinstance(raw_mounts, dict):
                mount_sides = {_side_from_arm_key(k): v for k, v in raw_mounts.items()}
                mount_sides.pop(None, None)
                if "left" in mount_sides and "right" in mount_sides:
                    is_dual = True
                    for s_key in ("left", "right"):
                        mounts[s_key] = _parse_mount_xyz(
                            mount_sides[s_key],
                            tool_offset,
                            abs(lateral) if s_key == "left" else -abs(lateral),
                            home_lift,
                        )
            raw_chains = arm0.get("chains")
            if isinstance(raw_chains, dict):
                for ck, cv in raw_chains.items():
                    cs = _side_from_arm_key(ck)
                    if cs in ("left", "right") and isinstance(cv, (list, tuple)) and cv:
                        chains[cs] = tuple(str(j) for j in cv)
                if "left" in chains and "right" in chains:
                    is_dual = True
        g_arms = ((profile.get("gripper") or {}).get("arms")) if isinstance(profile.get("gripper"), dict) else None
        if isinstance(g_arms, dict):
            g_sides = {_side_from_arm_key(k): v for k, v in g_arms.items()}
            g_sides.pop(None, None)
            if "left" in g_sides and "right" in g_sides:
                is_dual = True
                for s_key in ("left", "right"):
                    flange = g_sides[s_key].get("flange") if isinstance(g_sides[s_key], dict) else None
                    if isinstance(flange, str) and flange:
                        grippers[s_key] = flange
        kin_groups = ((profile.get("kinematics") or {}).get("groups")) if isinstance(profile.get("kinematics"), dict) else None
        if isinstance(kin_groups, dict):
            has_lr = ({"L", "R"}.issubset(kin_groups) or {"left", "right"}.issubset(kin_groups)
                      or {"left_arm", "right_arm"}.issubset(kin_groups))
            if has_lr:
                is_dual = True
                for gk, gv in kin_groups.items():
                    gs = _side_from_arm_key(gk)
                    if gs in ("left", "right") and gs not in chains and isinstance(gv, dict) and gv.get("joints"):
                        chains[gs] = tuple(str(j) for j in gv["joints"])

    if isinstance(identity, dict):
        id_grippers = _classify_dual_gripper_dict(identity.get("grippers"))
        if id_grippers:
            is_dual = True
            for s_key, g_val in id_grippers.items():
                raw_target = identity["grippers"][g_val]
                if isinstance(raw_target, str) and raw_target:
                    grippers.setdefault(s_key, raw_target)
                else:
                    grippers.setdefault(s_key, g_val)
        id_mounts = identity.get("mounts")
        if isinstance(id_mounts, dict):
            m_sides = {_side_from_arm_key(k): v for k, v in id_mounts.items()}
            m_sides.pop(None, None)
            if "left" in m_sides and "right" in m_sides:
                is_dual = True
                for s_key in ("left", "right"):
                    mounts[s_key] = _parse_mount_xyz(
                        m_sides[s_key], tool_offset, 0.25 if s_key == "left" else -0.25, home_lift
                    )
        id_arms = identity.get("arms")
        if isinstance(id_arms, dict):
            a_sides = {_side_from_arm_key(k): v for k, v in id_arms.items()}
            a_sides.pop(None, None)
            if "left" in a_sides and "right" in a_sides:
                is_dual = True
                for s_key in ("left", "right"):
                    mounts.setdefault(s_key, _parse_mount_xyz(a_sides[s_key], tool_offset, 0.25 if s_key == "left" else -0.25, home_lift))
        elif isinstance(id_arms, (list, tuple)) and len(id_arms) >= 2:
            s_found = {_side_from_arm_key(v if isinstance(v, str) else (v.get("side") or v.get("id") if isinstance(v, dict) else "")) for v in id_arms}
            if {"left", "right"}.issubset(s_found) or len(id_arms) >= 2:
                is_dual = True
                for idx, item in enumerate(id_arms):
                    if isinstance(item, dict):
                        s_key = _side_from_arm_key(item.get("side") or item.get("id")) or ("left" if idx == 0 else "right")
                        mounts.setdefault(s_key, _parse_mount_xyz(item, tool_offset, 0.25 if s_key == "left" else -0.25, home_lift))
        id_joints = _detect_joint_arm_groups(identity.get("joints"))
        if id_joints:
            is_dual = True
            for s_key, ch in id_joints.items():
                chains.setdefault(s_key, ch)

    if isinstance(robot_model, dict):
        body_tree = robot_model.get("body") or {}
        jts = body_tree.get("joints") or []
        jt_by_id = {j.get("id"): j for j in jts if isinstance(j, dict) and j.get("id")}
        state_vars = robot_model.get("state_vars") or {}
        if "gripper_left" in state_vars and "gripper_right" in state_vars:
            is_dual = True
        if "L_mount" in jt_by_id and "R_mount" in jt_by_id:
            is_dual = True
            for s_key, jname in (("left", "L_mount"), ("right", "R_mount")):
                if s_key not in mounts:
                    orig = ((jt_by_id[jname].get("origin") or {}).get("value") or {}).get("p")
                    if isinstance(orig, (list, tuple)) and len(orig) >= 2:
                        mounts[s_key] = _parse_mount_xyz(orig, tool_offset, 0.25 if s_key == "left" else -0.25, home_lift)
        # Only infer from raw URDF joint tree if there isn't a single-arm grid profile wrapping unused limbs
        if not (profile is not None and len(profile.get("arms") or []) == 1 and not (profile["arms"][0].get("mounts")) and profile["arms"][0].get("model") == "grid"):
            model_j = _detect_joint_arm_groups(list(jt_by_id.keys()))
            if model_j:
                is_dual = True
                for s_key, ch in model_j.items():
                    chains.setdefault(s_key, ch)

    if is_dual:
        lat_mag = abs(float(lateral)) if abs(float(lateral)) > 1e-4 else 0.25
        mounts.setdefault("left", (float(tool_offset), lat_mag, float(home_lift)))
        mounts.setdefault("right", (float(tool_offset), -lat_mag, float(home_lift)))
        grippers.setdefault("left", "gripper_left")
        grippers.setdefault("right", "gripper_right")
    return is_dual, mounts, grippers, chains


def _detect_dual_arm_from_header(header: dict) -> tuple[bool, dict[str, str], dict[str, tuple[str, ...]]]:
    """Detect dual-arm capability dynamically from live Robot Port proprioception or sensor headers."""
    if not isinstance(header, dict):
        return False, {}, {}
    grippers = header.get("grippers")
    dual_g = _classify_dual_gripper_dict(grippers)
    has_side_grip_keys = isinstance(header.get("gripper_left"), dict) and isinstance(header.get("gripper_right"), dict)
    has_side_tcp_keys = ("tcp_left" in header and "tcp_right" in header) or (
        isinstance(header.get("endpose"), dict) and "left" in header["endpose"] and "right" in header["endpose"]
    )
    has_side_hold_keys = ("holding_left" in header or "holding_right" in header)

    # Single-gripper port guard (e.g. single-arm RBY1M exports unused left/right encoders alongside one gripper)
    if (
        isinstance(grippers, dict)
        and len(grippers) == 1
        and next(iter(grippers.keys())) == "gripper"
        and not dual_g
        and not has_side_grip_keys
        and not has_side_tcp_keys
        and not has_side_hold_keys
    ):
        return False, {}, {}

    joint_groups = _detect_joint_arm_groups(header.get("joints"))
    if dual_g or has_side_grip_keys or has_side_tcp_keys or has_side_hold_keys or joint_groups:
        g_map = dict(dual_g)
        if has_side_grip_keys:
            g_map.setdefault("left", "gripper_left")
            g_map.setdefault("right", "gripper_right")
        elif "gripper_left" in header or "gripper_right" in header:
            g_map.setdefault("left", "gripper_left")
            g_map.setdefault("right", "gripper_right")
        if joint_groups:
            g_map.setdefault("left", "gripper_left")
            g_map.setdefault("right", "gripper_right")
        return True, g_map, joint_groups
    return False, {}, {}


def _steward_bot_template() -> dict:
    """Pure-Python ``steward-bot`` kinematic model dict (avoids importing ``mujoco``)."""
    ex = lambda v: {"exact": True, "value": v}
    head_pitch = quat_from_axis_angle([0.0, 1.0, 0.0], math.radians(30.0))
    wide_pitch = quat_from_axis_angle([0.0, 1.0, 0.0], math.radians(45.0))
    links = [
        {
            "id": "base",
            "name": "base",
            "geometry": {
                "collision": [primitive("box", [0.5, 0.44, 0.28], pose([0.0, 0.0, 0.16]), [0.2, 0.32, 0.55, 1.0])],
                "visual": [primitive("box", [0.5, 0.44, 0.28], pose([0.0, 0.0, 0.16]), [0.2, 0.32, 0.55, 1.0])],
            },
            "inertial": ex({"mass": 60.0}),
            "sensors": [],
            "affordances": [],
        },
        {
            "id": "head",
            "name": "head",
            "geometry": {"visual": [primitive("box", [0.08, 0.16, 0.08], pose(), [0.15, 0.15, 0.15, 1.0])]},
            "inertial": ex({"mass": 0.5}),
            "sensors": [
                {
                    "id": "head_camera",
                    "kind": "rgbd",
                    "mount": pose([0.05, 0.0, 0.0], head_pitch),
                    "intrinsics": {"width": 2560, "height": 1920, "fovy": 60},
                    "rateHz": 10,
                },
                {
                    "id": "wide_camera",
                    "kind": "rgbd",
                    "mount": pose([0.05, 0.0, -0.05], wide_pitch),
                    "intrinsics": {"width": 480, "height": 360, "fovy": 100},
                    "rateHz": 10,
                },
            ],
            "affordances": [],
        },
        {"id": "carriage", "name": "carriage", "geometry": {"visual": [primitive("box", [0.08, 0.16, 0.05])]},
         "inertial": ex({"mass": 2.0}), "sensors": [], "affordances": []},
        {"id": "arm", "name": "arm", "geometry": {"visual": [primitive("box", [0.5, 0.04, 0.03], pose([-0.25, 0.0, 0.0]))]},
         "inertial": ex({"mass": 1.5}), "sensors": [], "affordances": []},
        {"id": "wrist", "name": "wrist", "geometry": {"visual": [primitive("cylinder", [0.02, 0.03])]},
         "inertial": ex({"mass": 0.1}), "sensors": [], "affordances": []},
        {"id": "hand", "name": "hand", "geometry": {"visual": [primitive("box", [0.03, 0.03, 0.03])]},
         "inertial": ex({"mass": 0.1}), "sensors": [], "affordances": []},
        {
            "id": "gripper",
            "name": "gripper",
            "geometry": {
                "visual": [
                    primitive("box", [0.06, 0.012, 0.05], pose([0.0, 0.045, 0.0])),
                    primitive("box", [0.06, 0.012, 0.05], pose([0.0, -0.045, 0.0])),
                    primitive("box", [0.02, 0.10, 0.03], pose([-0.03, 0.0, 0.0])),
                ],
            },
            "inertial": ex({"mass": 0.5}),
            "sensors": [],
            "affordances": [ex("grasp-point")],
        },
    ]
    joints = [
        {"id": "head_mount", "parent": "base", "child": "head", "type": ex("fixed"),
         "origin": ex(pose([0.16, 0.0, HEAD_HEIGHT_M])), "q": ex([]), "qd": ex([])},
        {"id": "lift", "parent": "base", "child": "carriage", "type": ex("prismatic"),
         "origin": ex(pose([0.22, 0.0, 0.0])), "axis": ex([0.0, 0.0, 1.0]),
         "limits": ex({"lo": 0.0, "hi": 1.30}), "q": ex([0.60]), "qd": ex([0.0])},
        {"id": "reach", "parent": "carriage", "child": "arm", "type": ex("prismatic"),
         "origin": ex(pose([0.0, 0.0, 0.0])), "axis": ex([1.0, 0.0, 0.0]),
         "limits": ex({"lo": 0.05, "hi": 0.70}), "q": ex([0.10]), "qd": ex([0.0])},
        {"id": "gripper_mount", "parent": "arm", "child": "wrist", "type": ex("fixed"),
         "origin": ex(pose([0.04, 0.0, 0.0])), "q": ex([]), "qd": ex([])},
        {"id": "wrist_yaw", "parent": "wrist", "child": "hand", "type": ex("revolute"),
         "origin": ex(pose()), "axis": ex([0.0, 0.0, 1.0]),
         "limits": ex({"lo": -math.pi, "hi": math.pi}), "q": ex([0.0]), "qd": ex([0.0])},
        {"id": "wrist_roll", "parent": "hand", "child": "gripper", "type": ex("revolute"),
         "origin": ex(pose()), "axis": ex([1.0, 0.0, 0.0]),
         "limits": ex({"lo": -3.2, "hi": 3.2}), "q": ex([0.0]), "qd": ex([0.0])},
    ]
    return {
        "id": SELF_ID,
        "role": "robot",
        "category": ex("steward-bot"),
        "asset": {"id": "steward-bot"},
        "pose": ex(pose()),
        "body": {"root": ex("planar"), "links": links, "joints": joints},
        "state_vars": {"gripper": ex("open")},
    }


def _attach_generated_profile_pure(entity: dict, profile: dict, grid_arm: GridArm | None) -> dict:
    """Populate a ``steward-bot`` template dict from a generated YAML profile in pure Python."""
    model = copy.deepcopy(entity)
    model["category"] = {**model["category"], "value": profile["id"]}
    model["asset"] = {"id": profile["id"]}
    links_by_id = {lk["id"]: lk for lk in model["body"]["links"]}
    joints_by_id = {j["id"]: j for j in model["body"]["joints"]}

    base = profile["base"]
    (length, width), (cx, cy), (px, py) = base["footprint"], base["centre"], base["pivot"]
    height, clearance = float(base["height"]), float(base["groundClearance"])
    box = copy.deepcopy(links_by_id["base"]["geometry"]["collision"][0])
    box["size"] = [float(length), float(width), height]
    box["pose"] = pose([cx - px, cy - py, clearance + height / 2.0])
    links_by_id["base"]["geometry"]["collision"] = [box]

    arm_cfg = profile["arms"][0]
    mount_x = float(joints_by_id["gripper_mount"]["origin"]["value"]["p"][0])
    lift_origin = joints_by_id["lift"]["origin"]["value"]
    lift_origin["p"] = [float(arm_cfg.get("tool_offset") or 0.0) - mount_x,
                        float(arm_cfg.get("lateral") or 0.0),
                        float(lift_origin["p"][2])]
    if grid_arm is not None:
        g = grid_arm.geometry
        for jid, lo, hi in (("lift", g.lift_min, g.lift_max), ("reach", g.reach_min, g.reach_max)):
            j = joints_by_id[jid]
            j["limits"]["value"] = {**j["limits"]["value"], "lo": lo, "hi": hi}
            j["q"]["value"] = [min(max(float(j["q"]["value"][0]), lo), hi)]

    if profile.get("links"):
        stand_ins = ("base", "head", "carriage", "arm")
        old_sensors = [s for lid in stand_ins for s in links_by_id[lid].get("sensors", [])]
        for lid in stand_ins:
            links_by_id[lid].setdefault("geometry", {})["visual"] = []
            links_by_id[lid]["sensors"] = []
        base_template = {k: v for k, v in links_by_id["base"].items() if k not in ("geometry", "sensors")}
        home = arm_cfg.get("home") or {}
        model_prefix = "model/"
        root_frame = "model/@root"
        for body_part in profile["links"]:
            lid = model_prefix + body_part["body"]
            vis = [primitive("box", b["size"], {"p": b["p"], "q": b["q"]}, [0.5, 0.5, 0.5, 1.0])
                   for b in body_part.get("boxes", [])]
            model["body"]["links"].append({**copy.deepcopy(base_template), "id": lid, "name": lid,
                                           "geometry": {"visual": vis}, "sensors": [], "affordances": []})
            parent = model_prefix + body_part["parent"] if body_part.get("parent") else "base"
            origin = body_part["origin"]
            b_joints = body_part.get("joints") or []
            for k, jt in enumerate(b_joints):
                child = lid if k == len(b_joints) - 1 else f"{lid}/{jt['name']}"
                if child != lid:
                    model["body"]["links"].append({**copy.deepcopy(base_template), "id": child, "name": child,
                                                   "geometry": {"visual": []}, "sensors": [], "affordances": []})
                model["body"]["joints"].append({
                    "id": jt["name"], "parent": parent, "child": child,
                    "type": {"value": jt["type"]}, "origin": {"value": origin},
                    "axis": {"value": jt["axis"]}, "anchor": {"value": jt.get("anchor", [0.0, 0.0, 0.0])},
                    "q": {"value": [float(home.get(jt["name"], 0.0))]}, "qd": {"value": [0.0]},
                })
                parent, origin = child, {"p": [0.0, 0.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0]}
            if not b_joints:
                model["body"]["joints"].append({
                    "id": f"{lid}/mount", "parent": parent, "child": lid,
                    "type": {"value": "fixed"}, "origin": {"value": origin},
                    "q": {"value": [0.0]}, "qd": {"value": [0.0]},
                })
        fixed = bool(base.get("fixedRoot"))
        if fixed:
            for jt in model["body"]["joints"]:
                if jt["parent"] == "base" and str(jt["child"]).startswith(model_prefix):
                    jt["yawLocked"] = True
        for lk in model["body"]["links"]:
            if not str(lk["id"]).startswith(model_prefix):
                lk["selfMask"] = False
        world_cams = [cam for cam in (profile.get("cameras") or []) if cam.get("world")]
        if world_cams:
            model["body"]["links"].append({**copy.deepcopy(base_template), "id": root_frame, "name": root_frame,
                                           "geometry": {"visual": []}, "sensors": [], "affordances": []})
            model["body"]["joints"].append({
                "id": f"{root_frame}/mount", "parent": "base", "child": root_frame,
                "type": {"value": "fixed"}, "origin": {"value": pose()},
                "q": {"value": [0.0]}, "qd": {"value": [0.0]}, "yawLocked": True,
            })
        links_by_id = {lk["id"]: lk for lk in model["body"]["links"]}
        for cam in profile.get("cameras") or []:
            old = next((s for s in old_sensors if s["id"] == cam["id"]), None) or {
                "id": cam["id"], "kind": cam.get("kind", "rgbd"),
                "rateHz": cam.get("rateHz", 10), "intrinsics": {},
            }
            size = {k: int(cam[k]) for k in ("width", "height") if k in cam}
            host = root_frame if cam.get("world") else model_prefix + cam["body"]
            if host in links_by_id:
                links_by_id[host].setdefault("sensors", []).append({
                    **old,
                    "mount": cam["mount"],
                    "intrinsics": {**old.get("intrinsics", {}), "fovy": cam["fovy"], **size},
                })
    return model


@dataclass(frozen=True)
class _BodySpec:
    embodiment: str
    pivot: tuple[float, float]
    tool_offset: float
    lateral: float
    fixed_base: bool
    fixed_heading: bool
    lift_min: float
    lift_max: float
    reach_min: float
    reach_max: float
    wrist_yaw_max: float
    wrist_roll_max: float
    wrist_pitch_max: float
    gripper_link: str
    jaw_opening: float
    home_reach: float
    home_lift: float
    selectable_arms: tuple[str, ...]
    grid_arm: GridArm | None = None
    profile: dict | None = None
    is_dual_arm: bool = False
    arm_mounts: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    arm_grippers: dict[str, str] = field(default_factory=dict)
    arm_joints: dict[str, tuple[str, ...]] = field(default_factory=dict)
    has_torso_pitch: bool = False


def _build_body_spec(body: str, identity: dict | None, robot_model: dict | None = None) -> tuple[_BodySpec, dict]:
    profile = generated_profile(body)
    grid_arm: GridArm | None = None
    if profile is not None and profile["arms"][0].get("model") == "grid":
        grid_arm = GridArm(profile)

    if robot_model is None:
        if profile is not None and profile["arms"][0].get("model") == "piper":
            try:
                from steward.embodiments import robot_entity
                robot_model = robot_entity(body)
            except Exception:
                robot_model = _attach_generated_profile_pure(_steward_bot_template(), profile, None)
        elif profile is not None:
            robot_model = _attach_generated_profile_pure(_steward_bot_template(), profile, grid_arm)
        elif body == "steward-bot":
            robot_model = _steward_bot_template()
        else:
            try:
                from steward.embodiments import robot_entity
                robot_model = robot_entity(body)
            except Exception:
                robot_model = _steward_bot_template()

    base_decl = declared_base(identity)
    arm_decl = declared_arm(identity)
    if base_decl is not None:
        robot_model = copy.deepcopy(robot_model)
        base_link = next(lk for lk in robot_model["body"]["links"] if lk["id"] == "base")
        old_cols = base_link.get("geometry", {}).get("collision") or [None]
        old = old_cols[0]
        if old is not None and old.get("kind") == "primitive" and old.get("shape") == "box":
            h = float(old["size"][2])
            clr = float(old["pose"]["p"][2]) - h / 2.0
            box = copy.deepcopy(old)
        else:
            h, clr, box = 0.30, 0.0, primitive("box", [1.0, 1.0, 1.0])
        h = base_decl.get("height", h)
        clr = base_decl.get("groundClearance", clr)
        (length, width), (cx, cy), (px, py) = base_decl["footprint"], base_decl["centre"], base_decl["pivot"]
        box["size"] = [length, width, h]
        box["pose"] = pose([cx - px, cy - py, clr + h / 2.0])
        base_link.setdefault("geometry", {})["collision"] = [box]

    # Determine kinematic parameters cleanly
    pivot = (0.0, 0.0)
    if base_decl is not None:
        pivot = (float(base_decl["pivot"][0]), float(base_decl["pivot"][1]))
    elif profile is not None:
        pivot = (float(profile["base"]["pivot"][0]), float(profile["base"]["pivot"][1]))

    if grid_arm is not None:
        g = grid_arm.geometry
        if arm_decl:
            changes = {}
            if "lift" in arm_decl:
                changes["lift_min"] = max(g.lift_min, float(arm_decl["lift"][0]))
                changes["lift_max"] = min(g.lift_max, float(arm_decl["lift"][1]))
            if "reach" in arm_decl:
                changes["reach_min"] = max(g.reach_min, float(arm_decl["reach"][0]))
                changes["reach_max"] = min(g.reach_max, float(arm_decl["reach"][1]))
            grid_arm.geometry = ArmGeometry(**{**vars(g), **changes})
            g = grid_arm.geometry
        tool_offset, lateral = float(g.tool_offset), float(g.lateral)
        lift_min, lift_max = float(g.lift_min), float(g.lift_max)
        reach_min, reach_max = float(g.reach_min), float(g.reach_max)
        wy_max, wr_max, wp_max = float(g.wrist_yaw_max), float(g.wrist_roll_max), float(g.wrist_pitch_max)
        jaw_opening = float(g.jaw_opening or 0.08)
        torso_cfg = (profile or {}).get("torso") or {}
        torso_joints = torso_cfg.get("joints") or []
        torso_lims = torso_cfg.get("limits") or {}
        has_torso_pitch = any(
            "pitch" in str(jn).lower()
            and isinstance(torso_lims.get(jn), (list, tuple))
            and len(torso_lims[jn]) >= 2
            and float(torso_lims[jn][1]) >= 0.30
            for jn in torso_joints
        )
        if has_torso_pitch and profile is not None and profile.get("arms"):
            m_p = (profile["arms"][0].get("mount") or {}).get("p_in_base") or [0.0, 0.0, 0.0]
            mount_z = float(m_p[2]) if len(m_p) >= 3 else 0.0
            if mount_z >= 1.05:
                lift_min = min(lift_min, max(0.60, round(mount_z - 0.68, 4)))
            reach_max = max(reach_max, round(reach_max + 0.18, 4))
    elif profile is not None and profile["arms"][0].get("model") == "piper":
        arm_cfg = profile["arms"][0]
        heights = arm_cfg.get("heights") or {}
        l_span = heights.get("lift_span", [0.40, 0.90])
        r_span = heights.get("reach_span", [0.10, 0.52])
        tool_offset = float(arm_cfg.get("tool_offset") or 0.23)
        lateral = float(arm_cfg.get("lateral") or 0.30)
        lift_min, lift_max = float(l_span[0]), float(l_span[1])
        mount_h = float(heights.get("mount_height") or 0.0)
        if mount_h > 0.0:
            lift_max = max(lift_max, round(mount_h + 0.30, 4))
        reach_min, reach_max = float(r_span[0]), float(r_span[1])
        env_cols = (arm_cfg.get("envelope") or {}).get("columns") or []
        col_r_max = max((float(c[0]) for c in env_cols if isinstance(c, (list, tuple)) and c), default=reach_max)
        grasp_bias = float((arm_cfg.get("flange") or {}).get("grasp_bias_m") or 0.0)
        if grasp_bias > 0.0:
            reach_max = max(reach_max, round(col_r_max + grasp_bias + 0.04, 4))
        wy_max, wr_max, wp_max = math.pi, math.pi, 0.6
        jaw_opening = float((profile.get("gripper") or {}).get("openingM") or 0.09)
    else:
        joints_map = {j["id"]: j for j in robot_model["body"]["joints"]}
        lift_j = joints_map.get("lift")
        reach_j = joints_map.get("reach")
        mount_j = joints_map.get("gripper_mount")
        tool_offset = (
            (float(lift_j["origin"]["value"]["p"][0]) if lift_j else 0.22)
            + (float(mount_j["origin"]["value"]["p"][0]) if mount_j else 0.04)
        )
        lateral = float(lift_j["origin"]["value"]["p"][1]) if lift_j else 0.0
        l_lim = (lift_j or {}).get("limits", {}).get("value", {"lo": 0.0, "hi": 1.30})
        r_lim = (reach_j or {}).get("limits", {}).get("value", {"lo": 0.05, "hi": 0.70})
        lift_min = max(float(l_lim.get("lo", 0.0)), float((arm_decl or {}).get("lift", [0.0, 1.30])[0]))
        lift_max = min(float(l_lim.get("hi", 1.30)), float((arm_decl or {}).get("lift", [0.0, 1.30])[1]))
        reach_min = max(float(r_lim.get("lo", 0.05)), float((arm_decl or {}).get("reach", [0.05, 0.70])[0]))
        reach_max = min(float(r_lim.get("hi", 0.70)), float((arm_decl or {}).get("reach", [0.05, 0.70])[1]))
        wy_max, wr_max, wp_max = math.pi, math.pi, 0.0
        jaw_opening = 0.08

    if arm_decl and grid_arm is None:
        if "lift" in arm_decl:
            lift_min = max(lift_min, float(arm_decl["lift"][0]))
            lift_max = min(lift_max, float(arm_decl["lift"][1]))
        if "reach" in arm_decl:
            reach_min = max(reach_min, float(arm_decl["reach"][0]))
            reach_max = min(reach_max, float(arm_decl["reach"][1]))

    id_base = (identity or {}).get("base") or {}
    if profile is not None:
        fixed_base = bool(profile["base"].get("fixedRoot") or not profile["base"].get("mobile", True))
        fixed_heading = bool(profile["base"].get("fixedHeading"))
    elif isinstance(id_base, dict) and ("fixedRoot" in id_base or "mobile" in id_base or "fixedHeading" in id_base):
        fixed_base = bool(id_base.get("fixedRoot") or not id_base.get("mobile", True))
        fixed_heading = bool(id_base.get("fixedHeading", fixed_base))
    elif str(body or "").lower().startswith("aloha-"):
        fixed_base = True
        fixed_heading = True
    else:
        fixed_base = False
        fixed_heading = False

    gripper_link = next(
        (lk["id"] for lk in robot_model["body"]["links"]
         if any((a if isinstance(a, str) else a.get("value")) == "grasp-point" for a in lk.get("affordances", []))),
        "gripper",
    )
    home_tcp = (profile["arms"][0].get("home_tcp") or {}) if profile else {}
    travel_cfg = (profile["arms"][0].get("travel") or {}) if profile else {}
    home_reach = float(home_tcp.get("reach", travel_cfg.get("reach", 0.5 * (reach_min + reach_max))))
    home_reach = min(max(home_reach, reach_min), reach_max)
    home_lift = float(home_tcp.get("lift", travel_cfg.get("lift", min(lift_max - 0.02, max(lift_min, 0.35)))))
    home_lift = min(max(home_lift, lift_min), lift_max)

    is_dual_arm, arm_mounts, arm_grippers, arm_joints = _extract_dual_arm_metadata(
        profile, identity, robot_model, tool_offset, lateral, home_lift
    )
    arms_sel: tuple[str, ...] = ("L", "R") if is_dual_arm else ()
    spec = _BodySpec(
        embodiment=body,
        pivot=pivot,
        tool_offset=tool_offset,
        lateral=lateral,
        fixed_base=fixed_base,
        fixed_heading=fixed_heading,
        lift_min=lift_min,
        lift_max=lift_max,
        reach_min=reach_min,
        reach_max=reach_max,
        wrist_yaw_max=wy_max,
        wrist_roll_max=wr_max,
        wrist_pitch_max=wp_max,
        gripper_link=gripper_link,
        jaw_opening=jaw_opening,
        home_reach=home_reach,
        home_lift=home_lift,
        selectable_arms=arms_sel,
        grid_arm=grid_arm,
        profile=profile,
        is_dual_arm=is_dual_arm,
        arm_mounts=arm_mounts,
        arm_grippers=arm_grippers,
        arm_joints=arm_joints,
        has_torso_pitch=bool(locals().get("has_torso_pitch", False)),
    )
    return spec, robot_model


def _cap_lift(value: float, spec: _BodySpec, *, margin: float = 0.02) -> float:
    span = max(0.0, spec.lift_max - spec.lift_min)
    eff = min(float(margin), 0.1 * span) if span > 0 else 0.0
    lo, hi = spec.lift_min, max(spec.lift_min, spec.lift_max - eff)
    return min(max(float(value), lo), hi)


def _apply_joint(pose_in: dict, joint: dict, q: float) -> dict:
    if joint.get("yawLocked"):
        pose_in = {"p": list(pose_in["p"]),
                   "q": quat_mul(quat_from_yaw(-yaw_from_quat(pose_in["q"])), pose_in["q"])}
    origin = joint["origin"]["value"]
    kind = joint["type"]["value"] if isinstance(joint["type"], dict) else joint["type"]
    at = pose_compose(pose_in, {"p": origin["p"], "q": origin["q"]})
    if kind == "fixed":
        return at
    axis = [float(v) for v in (joint["axis"]["value"] if isinstance(joint["axis"], dict) else joint["axis"])]
    if kind == "prismatic":
        off = quat_rotate(at["q"], [axis[0] * q, axis[1] * q, axis[2] * q])
        return {"p": [at["p"][i] + off[i] for i in range(3)], "q": list(at["q"])}
    if kind == "revolute":
        spin = quat_from_axis_angle(axis, q)
        anchor = np.asarray((joint.get("anchor") or {}).get("value", [0.0, 0.0, 0.0]), float)
        off = quat_rotate(at["q"], (anchor - matrix_from_quat(spin) @ anchor).tolist())
        return {"p": [at["p"][i] + off[i] for i in range(3)], "q": quat_mul(at["q"], spin)}
    return at


def _in_boxes(points: np.ndarray, boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]], margin: float) -> np.ndarray:
    if len(points) == 0 or not boxes:
        return np.zeros(len(points), dtype=bool)
    hit = np.zeros(len(points), dtype=bool)
    for centre, half, rot in boxes:
        rel = (points - centre) @ rot
        hit |= np.all(np.abs(rel) <= (half + margin), axis=1)
    return hit


# ---------------------------------------------------------------------------
# DirectRobotLink (zero legacy runtime imports)
# ---------------------------------------------------------------------------
class DirectRobotLink:
    """HTTP client of a Steward Robot Port using only ``steward.net.call``."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.closed = False

    def identity(self) -> dict:
        return call("GET", f"{self.url}/identity")

    def require_body(self, body: str) -> dict:
        ident = self.identity()
        actual = ident["embodiment"]
        if actual != body:
            raise ValueError(f"Controller for {body!r} cannot drive {actual!r}; use steward ego --body {actual}")
        return ident

    def sensors(self, *, timeout: float = 10.0) -> dict:
        return call("GET", f"{self.url}/sensors", timeout=timeout)

    def proprioception(self) -> dict:
        return call("GET", f"{self.url}/sensors/proprioception")

    def rgbd(self, camera: str | None = None, *, timeout: float = 10.0) -> bytes:
        return call("GET", f"{self.url}/sensors/rgbd" + ("" if camera is None else f"?camera={camera}"), timeout=timeout)

    def command(self, cmd: dict) -> dict | None:
        return call("POST", f"{self.url}/command", cmd)

    def telemetry(self, scene: dict) -> None:
        call("POST", f"{self.url}/telemetry", scene)

    def camera_png(self, width: int = 320, height: int = 240, camera: str | None = None) -> bytes:
        return call("GET", f"{self.url}/camera/rgb?width={width}&height={height}" + ("" if camera is None else f"&camera={camera}"))

    def cameras(self) -> dict:
        return call("GET", f"{self.url}/sensors/cameras")

    def kinematics(self) -> dict:
        return call("GET", f"{self.url}/sensors/kinematics")

    def camera_calibration(self) -> dict:
        return call("GET", f"{self.url}/sensors/cameras/calibration")

    def rgb_recording_start(self, body: dict) -> dict:
        return call("POST", f"{self.url}/sensors/rgb/record/start", body)

    def rgb_recording_status(self, rec_id: str) -> dict:
        from urllib.parse import urlencode
        return call("GET", f"{self.url}/sensors/rgb/record/status?{urlencode({'recording_id': rec_id})}")

    def rgb_recording_stop(self, rec_id: str, cancel: bool) -> dict:
        return call("POST", f"{self.url}/sensors/rgb/record/stop", {"recording_id": rec_id, "cancel": cancel}, timeout=25)

    def rgb_recording_result(self, rec_id: str) -> dict:
        from urllib.parse import urlencode
        return call("GET", f"{self.url}/sensors/rgb/record/result?{urlencode({'recording_id': rec_id})}")

    def rgb_pose(self) -> dict:
        return call("GET", f"{self.url}/sensors/rgb/pose")

    def wait_until(self, t: float | None = None, hold: str | None = None, rank: int = 0, pulls: bool = True) -> float:
        body = {"hold": hold, "rank": rank, "pulls": pulls, **({} if t is None else {"until": t})}
        deadline = time.monotonic() + 60.0
        while True:
            try:
                return float(call("POST", f"{self.url}/clock/wait", body, timeout=8)["t"])
            except HttpError as exc:
                if exc.status != 504 or self.closed:
                    raise
                if pulls and time.monotonic() >= deadline:
                    raise RuntimeError(f"robot clock wait timed out ({exc})") from exc

    def sleep(self, seconds: float) -> float:
        now = self.wait_until()
        return self.wait_until(now + float(seconds))

    def release(self, hold: str) -> None:
        call("POST", f"{self.url}/clock/release", {"hold": hold})

    def renew(self, hold: str) -> None:
        call("POST", f"{self.url}/clock/renew", {"hold": hold})


# ---------------------------------------------------------------------------
# Contact-stop detector + Direct Job / Executor records
# ---------------------------------------------------------------------------
class _ContactStopDetector:
    """Detect physical downward contact stall within ``max_above_m`` of lowering target."""

    def __init__(self, target_z: float, t0: float, *,
                 max_above_m: float = CONTACT_STOP_MAX_ABOVE_M,
                 vel_thresh_mps: float = CONTACT_STOP_VEL_MPS,
                 delta_thresh_m: float = CONTACT_STOP_DELTA_M,
                 consecutive_ticks: int = CONTACT_STOP_TICKS,
                 min_dwell_s: float = 0.20):
        self.target_z = float(target_z)
        self.t0 = float(t0)
        self.max_above_m = float(max_above_m)
        self.vel_thresh_mps = float(vel_thresh_mps)
        self.delta_thresh_m = float(delta_thresh_m)
        self.consecutive_ticks = max(2, int(consecutive_ticks))
        self.min_dwell_s = max(0.0, float(min_dwell_s))
        self._prev_z: float | None = None
        self._prev_t: float | None = None
        self._still_count = 0

    def update(self, stamp: float, z: float) -> bool:
        t, cur = float(stamp), float(z)
        above = cur - self.target_z
        if not (0.0 <= above <= self.max_above_m):
            self._still_count = 0
            self._prev_z, self._prev_t = cur, t
            return False
        if self._prev_z is None or self._prev_t is None:
            self._prev_z, self._prev_t = cur, t
            return False
        dz = abs(cur - self._prev_z)
        dt = t - self._prev_t
        self._prev_z, self._prev_t = cur, t
        near_zero = dz <= 0.002 and (
            (dt > 1e-6 and (dz / dt) <= self.vel_thresh_mps)
            or (dt <= 1e-6 and dz <= self.delta_thresh_m)
        )
        self._still_count = (self._still_count + 1) if near_zero else 0
        eff_ticks = (
            self.consecutive_ticks
            if dt <= 0.10
            else max(2, min(self.consecutive_ticks, int(math.ceil(0.20 / max(dt, 0.01)))))
        )
        return self._still_count >= eff_ticks and (t - self.t0) >= self.min_dwell_s


class _HorizontalContactStopDetector:
    """Detect physical forward contact stall near/past a surface target along push axis ``(ux, uy)``."""

    def __init__(self, target_xy: tuple[float, float], push_dir: tuple[float, float], t0: float, *,
                 max_rem_m: float = 0.08, delta_thresh_m: float = 0.002,
                 consecutive_ticks: int = CONTACT_STOP_TICKS, min_dwell_s: float = 0.12):
        self.tx, self.ty = float(target_xy[0]), float(target_xy[1])
        norm = math.hypot(push_dir[0], push_dir[1]) or 1.0
        self.ux, self.uy = float(push_dir[0]) / norm, float(push_dir[1]) / norm
        self.t0 = float(t0)
        self.max_rem_m = float(max_rem_m)
        self.delta_thresh_m = float(delta_thresh_m)
        self.consecutive_ticks = max(2, int(consecutive_ticks))
        self.min_dwell_s = max(0.0, float(min_dwell_s))
        self._prev_xy: tuple[float, float] | None = None
        self._still_count = 0

    def update(self, stamp: float, x: float, y: float) -> bool:
        t, cx, cy = float(stamp), float(x), float(y)
        rem = (self.tx - cx) * self.ux + (self.ty - cy) * self.uy
        if rem > self.max_rem_m:
            self._still_count = 0
            self._prev_xy = (cx, cy)
            return False
        if self._prev_xy is None:
            self._prev_xy = (cx, cy)
            return False
        dp = math.hypot(cx - self._prev_xy[0], cy - self._prev_xy[1])
        self._prev_xy = (cx, cy)
        self._still_count = (self._still_count + 1) if dp <= self.delta_thresh_m else 0
        return self._still_count >= self.consecutive_ticks and (t - self.t0) >= self.min_dwell_s


def _sanitize_camera_id(cam_id: str) -> str:
    """Convert any camera identifier to match ``dsh`` regex ``/^[a-z][a-z0-9_]*$/``."""
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(cam_id).strip()).lower()
    cleaned = re.sub(r"[^a-z0-9_]", "_", snake)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "cam_" + cleaned
    return cleaned


def _clean_rigid_transform(mat: Any) -> list[list[float]]:
    """Orthonormalize a 4x4 rigid transform so ``dsh`` checks (det=1, R^T R=I, row3=[0,0,0,1]) pass."""
    arr = np.asarray(mat, dtype=float).reshape(4, 4)
    u, _, vt = np.linalg.svd(arr[:3, :3])
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1.0
        rot = u @ vt
    out = np.eye(4, dtype=float)
    out[:3, :3] = np.round(rot, 12)
    out[:3, 3] = np.round(arr[:3, 3], 12)
    out[3, :] = [0.0, 0.0, 0.0, 1.0]
    return [[float(v) for v in row] for row in out]


def _intrinsics_matrix(width: int, height: int, fovy_deg: float) -> list[list[float]]:
    f = (float(height) / 2.0) / math.tan(math.radians(float(fovy_deg)) / 2.0)
    return [
        [float(f), 0.0, float((width - 1) / 2.0)],
        [0.0, float(f), float((height - 1) / 2.0)],
        [0.0, 0.0, 1.0],
    ]


@dataclass
class _SkillJob:
    id: str
    skill: str
    receipt: str
    state: str = "running"
    message: str = ""
    log: list[str] = field(default_factory=list)
    timing: list[dict] = field(default_factory=list)
    postcondition: dict | None = None
    done: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> dict:
        out = {
            "id": self.id,
            "skill": self.skill,
            "receipt": self.receipt,
            "state": self.state,
            "message": self.message,
            "log": list(self.log),
            "timing": list(self.timing),
        }
        if self.postcondition is not None:
            out["postcondition"] = copy.deepcopy(self.postcondition)
        return out


@dataclass
class _TrackedObject:
    id: str
    category: str
    categories: dict[str, float]
    prompts: list[str]
    prompt_scores: dict[str, float]
    center: np.ndarray        # (3,) in map frame
    size: np.ndarray          # (3,) full extents [sx, sy, sz]
    yaw: float                # radians
    top_z: float
    bottom_z: float
    interior_z: float | None
    rim_z: float | None
    color: str
    affordances: list[str]
    confidence: float
    uncertainty_m: float
    last_seen: float
    existence: float = 1.0
    on: str | None = None
    camera: str | None = None
    label: str | None = None
    points: np.ndarray | None = None
    face: dict | None = None
    screw_holes: list[dict] | None = None
    notes: str | None = None
    vlm_verified: bool = False
    vlm_focused: bool = False
    vlm_label: str | None = None
    vlm_camera: str = ""
    manual_label: bool = False
    front_normal: tuple[float, float] | None = None
    handle_z: float | None = None
    cam_bboxes: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    sam_prompt_scores: dict[str, float] = field(default_factory=dict)
    observed_color: str | None = None


class _SkillAborted(Exception):
    pass


class _LiveObservationExpired(TimeoutError):
    pass


_LIVE_OPTIONAL_MIN_S = 3.5
# Reserve time for response serialization before the 15 s tool timeout.
_LIVE_OBSERVATION_BUDGET_S = 10.5


def _check_live_observation_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise _LiveObservationExpired


class _SkillBudgetExceeded(Exception):
    def __init__(
        self,
        message: str,
        *,
        ticks: int = 0,
        sim_elapsed_s: float = 0.0,
        stalled: bool = False,
        phase: str = "",
        port_steps_delta: int = 0,
    ):
        super().__init__(message)
        self.ticks = ticks
        self.sim_elapsed_s = sim_elapsed_s
        self.stalled = stalled
        self.phase = phase
        self.port_steps_delta = port_steps_delta


class _EpisodeEnded(Exception):
    def __init__(self, message: str, *, succeeded: bool = False):
        super().__init__(message)
        self.succeeded = succeeded


# ---------------------------------------------------------------------------
# Prompt & category normalization / matching
# ---------------------------------------------------------------------------
def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[\s_\-]+", str(text).strip().lower()) if t]


def _conflicts_with_observed_color(obj: _TrackedObject, label: str) -> bool:
    """Check explicit chromatic label colors against a confident chromatic observation."""
    observed = (obj.observed_color or obj.color).strip().lower()
    if obj.confidence < 0.70 or observed not in _CHROMATIC:
        return False
    words = set(re.findall(r"[a-z]+", label.lower()))
    colors = words & _CHROMATIC.keys()
    return bool(colors and observed not in colors)


def _prompt_to_category(prompt: str, vocab: dict[str, str]) -> str:
    clean = str(prompt).strip()
    if clean in vocab:
        return vocab[clean]
    low = clean.lower()
    for k, v in vocab.items():
        if k.lower() == low:
            return v
    toks = _tokens(clean)
    if toks and toks[-1] == "seen" and len(toks) > 1:
        toks = toks[:-1]
    return "_".join(toks) if toks else "object"


def _specific_prompt_keys(prompt: str, vocab: dict[str, str]) -> set[str]:
    """Match literal prompts and specific vocabulary aliases, excluding bare categories."""
    literal = "_".join(_tokens(prompt))
    if not literal or literal in _GENERIC_TARGET_PROMPTS:
        return set()
    canonical = "_".join(_tokens(_prompt_to_category(prompt, vocab)))
    return {literal, canonical} - _GENERIC_TARGET_PROMPTS


def _direct_prompt_score(scores: dict[str, float], keys: set[str], vocab: dict[str, str]) -> float:
    return max(
        (score for prompt, score in scores.items() if keys & _specific_prompt_keys(prompt, vocab)),
        default=0.0,
    )


def _expand_request_prompts(raw: list[str], vocab: dict[str, str]) -> list[str]:
    """Turn requested strings into deduped SAM 3 prompt candidates + sensible head nouns."""
    out: list[str] = []
    seen: set[str] = set()

    def add(p: str) -> None:
        s = str(p).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)

    for item in raw:
        s = str(item).strip()
        if not s:
            continue
        add(s)
        spaced = s.replace("_", " ").strip()
        if spaced != s:
            add(spaced)
        # If passed a canonical category value present in vocab values, include its prompt keys
        for k, v in vocab.items():
            if v.lower() == s.lower() or v.lower() == "_".join(_tokens(s)):
                add(k)
        toks = _tokens(s)
        if toks and toks[-1] == "seen" and len(toks) > 1:
            add(" ".join(toks[:-1]))
        if len(toks) >= 2:
            head = toks[-1]
            if head not in ("seen", "object", "item", "thing"):
                add(head)
    return out


# ---------------------------------------------------------------------------
# UniversalEgoRuntime
# ---------------------------------------------------------------------------
class UniversalEgoRuntime:
    """Clean single-frame SAM 3 + RGB-D perception and direct geometric execution runtime."""

    _is_universal = True
    _is_direct_macro = True
    advertised_skills = _DIRECT_SKILLS
    _world_ledger: world_icl_ledger.EpisodeWorldLedger | None = None

    def __init__(
        self,
        link: Any,
        body: str = "steward-bot",
        *,
        identity: dict | None = None,
        robot_model: dict | None = None,
        out_dir: Path | None = None,
        segmenter: Any = None,
    ):
        self.link = link
        self.body = body
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.segmenter = segmenter

        if identity is None and hasattr(link, "identity"):
            try:
                identity = link.identity()
            except Exception:
                identity = None
        self._identity = dict(identity) if isinstance(identity, dict) else None
        self.spec, model = _build_body_spec(body, self._identity, robot_model=robot_model)
        # Keep `.estimator.robot_model` for server.py EGoIdentity route builder
        self.estimator = type("_Est", (), {"robot_model": model})()
        self._joint_tree = self._index_joint_tree(model)
        self._cameras = self._index_cameras(model)
        self._primary_camera = next(iter(self._cameras))

        self.odometry: dict[str, float] = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self.joints: dict[str, float] = {
            "lift": self.spec.home_lift,
            "reach": self.spec.home_reach,
            "wrist_yaw": 0.0,
            "wrist_roll": 0.0,
            "wrist_pitch": 0.0,
        }
        self.gripper_state: dict[str, Any] = {"state": None, "holding": False}
        self.is_dual_arm: bool = bool(self.spec.is_dual_arm)
        self.arm_mounts: dict[str, tuple[float, float, float]] = dict(self.spec.arm_mounts)
        self.arm_grippers: dict[str, str] = dict(self.spec.arm_grippers)
        self.arm_joints: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in self.spec.arm_joints.items()}
        self.active_arm: str = "left"
        self.holding_left: str | None = None
        self.holding_right: str | None = None
        self.gripper_states: dict[str, dict[str, Any]] = {
            "left": {"state": None, "holding": False},
            "right": {"state": None, "holding": False},
        }
        self._held_grasp_local_by_arm: dict[str, tuple[float, float] | None] = {"left": None, "right": None}
        self._last_cmd_tcp_map: dict[str, np.ndarray] = {}
        self._last_cmd_joints: dict[str, dict[str, float]] = {}
        is_rt_port = isinstance(self._identity, dict) and str(self._identity.get("action") or "").startswith("RoboTwin")
        self._dual_arm_cmd_mode: str = "joints_map" if is_rt_port else "tcp"
        self._dual_grip_mode: str = "gripper_link" if is_rt_port else "auto"
        self.stamp: float = 0.0
        self.version: int = 0

        self._lock = threading.RLock()
        self._input_lock = threading.Lock()
        self._live_refresh_lock = threading.Lock()
        self._target_scan_attempts: dict[str, float] = {}
        self._motion_lock = threading.RLock()
        self._snap_lock = threading.Lock()
        self._read_snapshots: dict[tuple[str, str], dict] = {}
        self._live_worker: threading.Thread | None = None
        self._next_eid = itertools.count(1)
        self._next_rcpt = itertools.count(1)
        self._next_job = itertools.count(1)
        self._alert_ids = itertools.count(1)
        self._activity_ids = itertools.count(1)

        self.objects: dict[str, _TrackedObject] = {}
        self.held_id: str | None = None
        self._active_motion_tid: str | None = None
        self._held_grasp_local: tuple[float, float] | None = None
        self._recent_placed: tuple[str, float, np.ndarray, str] | None = None
        self._evicted_robot_centers: list[np.ndarray] = []
        self.receipts: dict[str, dict] = {}
        self._world_ledger = world_icl_ledger.EpisodeWorldLedger.for_episode()
        self.jobs: dict[str, _SkillJob] = {}
        self.current_job: _SkillJob | None = None
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._skill_budget_active: bool = False
        self._skill_clock_ticks: int = 0
        self._skill_tick_limit: int = 0
        self._skill_sim_t0: float = 0.0
        self._skill_sim_limit: float = 0.0
        self._skill_progress_anchor: tuple[float, float, float, float, float, float, tuple[tuple[str, float], ...]] | None = None
        self._skill_stall_ticks: int = 0
        self._skill_phase: str = ""
        self._in_planned_dwell: bool = False
        self._episode_horizon_steps: int | None = None
        self._episode_step_count: int = 0
        self._skill_port_steps_start: int = 0
        self._skill_port_step_limit: int = 0
        if isinstance(self._identity, dict):
            for hk in ("horizonSteps", "horizon_steps", "maxSteps", "max_steps", "horizon"):
                hv = self._identity.get(hk)
                if isinstance(hv, (int, float)) and int(hv) > 0:
                    self._episode_horizon_steps = int(hv)
                    break

        self.dropped_records: list[dict] = []
        self.stage_anchors: list[dict] = []
        self.alerts: list[dict] = []
        self.activity: collections.deque[dict] = collections.deque(maxlen=_ACTIVITY_MAX)
        self.plan: dict | None = None
        self.control_owner: str | None = None
        self.last_error: str | None = None
        self.face_error: str | None = None
        self.inputs: list[dict] = []
        self._roles: dict[str, str] = {}
        self._role_cfg = RoleConfig()
        self._dynamic_prompts: list[str] = []
        self._sam_cache: dict[tuple[str, int, int, str, float], list[tuple[float, np.ndarray]]] = {}
        self._sam_url_fails: dict[str, int] = {}
        self._last_rgbd: dict[str, dict] = {}
        self._twin_handle_seps: dict[str, float] = {}
        self._ego_api_url: str | None = None
        self._consecutive_skill_failures: int = 0
        self._last_vlm_missing: list[str] = []
        self._vlm_grounder = VlmGrounder()
        self._vlm_fail_keys: dict[tuple, int] = {}
        self._vlm_rescan_sigs: set[tuple] = set()

        self.perception_mode = "rgbd-segmenter" if segmenter is not None else "sensors"
        self.segmentation = {
            "frames": 0, "cached": 0, "skipped": 0, "failures": 0,
            "lastSeconds": None, "lastError": None,
        }
        self.segmentation_preview = SegmentationPreview()
        self.boot = uuid.uuid4().hex
        self.view = ViewLoop("direct-macro-view", self._render_stub_view)

        # Best-effort proprioception probe so port-only dual-arm robots (e.g. aloha-viperx, RBY1M bimanual)
        # advertise selectable_arms before server.py constructs EgoIdentity.
        if not self.is_dual_arm and callable(getattr(self.link, "proprioception", None)):
            try:
                prop0 = self.link.proprioception()
                if isinstance(prop0, dict):
                    self._ingest_header(prop0)
            except Exception:
                pass

    # ------------------------------------------------------------------ setup helpers
    @staticmethod
    def _index_joint_tree(model: dict) -> tuple[dict[str, list[tuple[dict, str]]], str]:
        tree = model["body"]
        children: dict[str, list[tuple[dict, str]]] = {}
        child_ids = set()
        for jt in tree["joints"]:
            children.setdefault(jt["parent"], []).append((jt, jt["child"]))
            child_ids.add(jt["child"])
        root_id = tree["root"]
        if isinstance(root_id, dict):
            root_id = root_id.get("value")
        if root_id not in children and root_id not in child_ids:
            root_id = next(lk["id"] for lk in tree["links"] if lk["id"] not in child_ids)
        return children, root_id

    @staticmethod
    def _index_cameras(model: dict) -> dict[str, tuple[str, dict]]:
        cams = {}
        for lk in model["body"]["links"]:
            for s in lk.get("sensors", []):
                if s.get("kind") in ("rgb", "depth", "rgbd"):
                    cams[s["id"]] = (lk["id"], s)
        if not cams:
            raise ValueError("robot model has no camera")
        return cams

    def _render_stub_view(self, settings: ViewSettings) -> tuple[bytes, str, dict]:
        img = Image.new("RGB", (settings.width, settings.height), (24, 28, 34))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), "image/png", {"t": self.stamp, "version": self.version}

    # ------------------------------------------------------------------ properties for server.py
    @property
    def selectable_arms(self) -> tuple[str, ...]:
        if self.is_dual_arm:
            return ("L", "R")
        return self.spec.selectable_arms

    @property
    def fixed_base(self) -> bool:
        return self.spec.fixed_base

    @property
    def fixed_heading(self) -> bool:
        return self.spec.fixed_base and self.spec.fixed_heading

    def _base_view(self) -> dict:
        if not self.fixed_base:
            return {}
        return {"base": FIXED_HEADING_NOTE if self.fixed_heading else FIXED_BASE_NOTE}

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if callable(getattr(self.link, "sensors", None)):
            try:
                self._refresh_perception(force=True, deadline_t0=time.monotonic())
            except Exception as exc:
                self.last_error = f"initial observe warning: {exc}"
                self.alert(self.last_error, "runtime", level="warning")

    def stop(self) -> None:
        self._stop_event.set()
        if hasattr(self.link, "closed"):
            self.link.closed = True
        self.view.stop()
        t = self._worker_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)

        live = self._live_worker
        if live is not None and live.is_alive() and live is not threading.current_thread():
            live.join(timeout=2.0)

    def read_status(self, route: str, job_id: str, read: Callable[[], dict]) -> dict:
        """Return the last successful response for this route and job if a motion holds the state lock."""
        key = (route, job_id)
        if not self._lock.acquire(timeout=0.05):
            with self._snap_lock:
                snapshot = self._read_snapshots.get(key)
            if snapshot is None:
                raise HttpError(503, "Ego is busy and no status snapshot is available yet")
            return {**copy.deepcopy(snapshot), "snapshotBusy": True}
        try:
            response = read()
            snapshot = copy.deepcopy(response)
            with self._snap_lock:
                self._read_snapshots[key] = snapshot
            return response
        finally:
            self._lock.release()

    def apply(self, request: dict, fn, at: float | None = None, then: float | None = None):
        """Record API mutation requests identically to EgoRuntime without forcing idle clock ticks."""
        res = fn()
        with self._input_lock:
            self.inputs.append({
                "t": float(self.stamp if at is None else at),
                "method": request.get("method"),
                "path": request.get("path"),
                "query": request.get("query"),
                "body": request.get("body"),
            })
            if len(self.inputs) > 500:
                del self.inputs[:-500]
        return res

    # ------------------------------------------------------------------ kinematics & state sync
    def _base_pose(self, odom: dict | None = None) -> dict:
        o = self.odometry if odom is None else odom
        return {"p": [float(o.get("x", 0.0)), float(o.get("y", 0.0)), 0.0],
                "q": quat_from_yaw(float(o.get("yaw", 0.0)))}

    def _link_poses(self, joints: dict | None = None, odometry: dict | None = None) -> dict[str, dict]:
        model = self.estimator.robot_model["body"]
        qmap = self.joints if joints is None else joints
        children, root_id = self._joint_tree
        poses: dict[str, dict] = {root_id: self._base_pose(odometry)}
        queue = [root_id]
        visited = {root_id}
        while queue:
            parent = queue.pop(0)
            for jt, child in children.get(parent, []):
                default_q = float((jt.get("q", {}).get("value") or [0.0])[0])
                qval = float(qmap.get(jt["id"], default_q))
                poses[child] = _apply_joint(poses[parent], jt, qval)
                if child not in visited:
                    visited.add(child)
                    queue.append(child)
        # Populate any disconnected link defensively at base pose
        for lk in model["links"]:
            poses.setdefault(lk["id"], poses[root_id])
        return poses

    def _camera_pose(self, camera: str | None = None, *, joints: dict | None = None,
                     odometry: dict | None = None) -> dict:
        cam_id = camera or self._primary_camera
        if cam_id not in self._cameras:
            cam_id = self._primary_camera
        link_id, sensor = self._cameras[cam_id]
        poses = self._link_poses(joints=joints, odometry=odometry)
        return pose_compose(poses[link_id], sensor["mount"])

    def _body_boxes(self, joints: dict | None = None, odometry: dict | None = None) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        poses = self._link_poses(joints=joints, odometry=odometry)
        boxes = []
        for lk in self.estimator.robot_model["body"]["links"]:
            if lk.get("selfMask") is False:
                continue
            lp = poses[lk["id"]]
            for geom in lk.get("geometry", {}).get("visual", []):
                shape = geom.get("shape")
                size = geom.get("size") or []
                half = {
                    "box": lambda s: [s[0] / 2.0, s[1] / 2.0, s[2] / 2.0],
                    "cylinder": lambda s: [s[0], s[0], s[1] / 2.0],
                    "capsule": lambda s: [s[0], s[0], s[1] / 2.0 + s[0]],
                    "sphere": lambda s: [s[0], s[0], s[0]],
                }.get(shape)
                if half is None or len(size) < 2:
                    continue
                world = pose_compose(lp, geom.get("pose") or pose())
                boxes.append((
                    np.asarray(world["p"], float),
                    np.asarray(half(size), float),
                    matrix_from_quat(world["q"]),
                ))
        return boxes

    def _is_near_robot_body(self, pos: np.ndarray) -> bool:
        """True iff ``pos`` lies inside or within 8cm of the robot base footprint or link geometry."""
        hx, hy, bx, by, base_top = self._base_footprint_2d()
        if (
            abs(float(pos[0]) - bx) <= hx + 0.08
            and abs(float(pos[1]) - by) <= hy + 0.08
            and float(pos[2]) <= max(base_top + 0.15, 0.35)
        ):
            return True
        body_boxes = self._body_boxes()
        if body_boxes and bool(_in_boxes(np.asarray([pos], float), body_boxes, margin=0.06)[0]):
            return True
        return False

    def _read_proprio(self) -> dict:
        """Fetch live proprioception cleanly without triggering a camera render or clock wait."""
        try:
            if callable(getattr(self.link, "proprioception", None)):
                prop = self.link.proprioception()
                if (not self.fixed_base or not self.fixed_heading) and "odometry" not in prop:
                    if callable(getattr(self.link, "sensors", None)):
                        prop = self.link.sensors()
            elif callable(getattr(self.link, "sensors", None)):
                prop = self.link.sensors()
            else:
                return {"stamp": self.stamp, "odometry": self.odometry, "joints": self.joints,
                        "gripper": self.gripper_state}
        except HttpError as exc:
            self._raise_if_episode_over(exc)
            raise
        self._ingest_header(prop)
        return prop

    def _canon_arm(self, arm: Any = None) -> str:
        norm = _normalize_arm_name(arm)
        if norm in ("left", "right"):
            return norm
        return self.active_arm

    def _arm_held(self, arm: str) -> str | None:
        side = self._canon_arm(arm)
        return self.holding_left if side == "left" else self.holding_right

    def _set_arm_held(
        self, arm: str | None, tid: str | None, grasp_local: tuple[float, float] | None = None
    ) -> None:
        if not self.is_dual_arm or arm is None:
            self.held_id = tid
            self._held_grasp_local = grasp_local
            return
        side = self._canon_arm(arm)
        if side == "left":
            self.holding_left = tid
        else:
            self.holding_right = tid
        self._held_grasp_local_by_arm[side] = grasp_local
        if tid is not None:
            self.held_id = tid
            self._held_grasp_local = grasp_local
        else:
            other = "right" if side == "left" else "left"
            other_tid = self.holding_right if side == "left" else self.holding_left
            self.held_id = other_tid
            self._held_grasp_local = self._held_grasp_local_by_arm.get(other) if other_tid else None

    def _detect_bimanual_handover_source(self, tid: str, chosen_arm: str | None) -> str | None:
        """Return opposite arm name when ``tid`` is currently held by the other arm."""
        if not self.is_dual_arm or chosen_arm is None:
            return None
        side = self._canon_arm(chosen_arm)
        other_arm = "right" if side == "left" else "left"
        other_held = self._arm_held(other_arm)
        if other_held == tid:
            return other_arm
        # Handle re-segmented/untracked held object only when other_arm isn't already holding a distinct tracked ID
        if (other_held is None or other_held not in self.objects) and (
            other_held is not None or self._is_arm_gripper_holding(other_arm)
        ) and tid in self.objects:
            try:
                other_tcp = self._tcp_map_pos(arm=other_arm)
                if float(np.linalg.norm(self.objects[tid].center - other_tcp)) <= 0.10:
                    return other_arm
            except Exception:
                pass
        return None

    def _arm_mount(self, arm: str | None = None) -> tuple[float, float, float]:
        if self.is_dual_arm:
            side = self._canon_arm(arm)
            if side in self.arm_mounts:
                return self.arm_mounts[side]
        return (float(self.spec.tool_offset), float(self.spec.lateral), float(self.spec.home_lift))

    def _arm_tool_offset(self, arm: str | None = None) -> float:
        return float(self._arm_mount(arm)[0])

    def _arm_lateral(self, arm: str | None = None) -> float:
        return float(self._arm_mount(arm)[1])

    def _arm_mount_yaw(self, arm: str | None = None) -> float:
        prof = getattr(self.spec, "profile", None)
        if isinstance(prof, dict):
            arms = prof.get("arms") or []
            side = self._canon_arm(arm) if self.is_dual_arm else None
            for a in arms:
                if not isinstance(a, dict):
                    continue
                aid = str(a.get("side") or a.get("id") or "").lower()
                if (
                    side is None
                    or aid == side
                    or (side == "left" and aid in ("l", "left"))
                    or (side == "right" and aid in ("r", "right"))
                ):
                    rpy = (a.get("mount") or {}).get("rpy")
                    if isinstance(rpy, (list, tuple)) and len(rpy) >= 3:
                        return float(rpy[2])
        return 0.0

    def _extract_side_gripper(self, header: dict, arm: str) -> dict:
        side = self._canon_arm(arm)
        direct = header.get(f"gripper_{side}")
        if isinstance(direct, dict):
            return direct
        grippers = header.get("grippers")
        if isinstance(grippers, dict) and grippers:
            cfg_key = self.arm_grippers.get(side)
            if cfg_key and isinstance(grippers.get(cfg_key), dict):
                return grippers[cfg_key]
            preferred = (
                ("left", "L", "L_link6", "fl_link6", "gripper_left", "left_gripper", "vx300s_left/gripper_link", "left_arm_gripper")
                if side == "left"
                else ("right", "R", "R_link6", "fr_link6", "gripper_right", "right_gripper", "vx300s_right/gripper_link", "right_arm_gripper")
            )
            for k in preferred:
                if isinstance(grippers.get(k), dict):
                    return grippers[k]
            for k, v in grippers.items():
                if _side_from_arm_key(k) == side and isinstance(v, dict):
                    return v
        return {}

    def _is_arm_gripper_holding(self, arm: str) -> bool:
        side = self._canon_arm(arm)
        g = self.gripper_states.get(side) or {}
        return self._is_holding_now(g)

    def _select_arm_for_target(
        self,
        target_xyz: Any = None,
        requested_arm: str | None = "auto",
        *,
        action: str | None = None,
        base_odom: dict | None = None,
    ) -> str:
        """Choose ``'left'`` or ``'right'`` by explicit request, holding state, and mount proximity."""
        norm = _normalize_arm_name(requested_arm)
        if norm in ("left", "right"):
            return norm
        if norm is None:
            raise ValueError(f"unknown arm {requested_arm!r}; expected 'left', 'right', 'L', 'R', or 'auto'")
        if not self.is_dual_arm:
            return self.active_arm

        left_held = (self.holding_left is not None) or self._is_arm_gripper_holding("left")
        right_held = (self.holding_right is not None) or self._is_arm_gripper_holding("right")
        if action in ("pick", "open", "close", "press", "wipe"):
            if left_held and not right_held:
                return "right"
            if right_held and not left_held:
                return "left"
        elif action in ("place", "pour"):
            if left_held and not right_held:
                return "left"
            if right_held and not left_held:
                return "right"

        if target_xyz is not None and len(target_xyz) >= 2:
            odom = self.odometry if base_odom is None else base_odom
            bx = float(odom.get("x", 0.0))
            by = float(odom.get("y", 0.0))
            byaw = float(odom.get("yaw", 0.0))
            dx, dy = float(target_xyz[0]) - bx, float(target_xyz[1]) - by
            c, s = math.cos(byaw), math.sin(byaw)
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            ml = self._arm_mount("left")
            mr = self._arm_mount("right")
            if len(target_xyz) >= 3:
                tz = float(target_xyz[2])
                dl = math.sqrt((lx - ml[0]) ** 2 + (ly - ml[1]) ** 2 + (tz - ml[2]) ** 2)
                dr = math.sqrt((lx - mr[0]) ** 2 + (ly - mr[1]) ** 2 + (tz - mr[2]) ** 2)
            else:
                dl = math.hypot(lx - ml[0], ly - ml[1])
                dr = math.hypot(lx - mr[0], ly - mr[1])
            if action == "pick" and abs(dl - dr) <= 0.06:
                # Midline target equally reachable by both arms: prefer the arm on the same side as an
                # on-surface workspace container destination so pick-and-place avoids a cross-body reach.
                sup_zs_s = [
                    float(o_s.top_z)
                    for o_s in self.objects.values()
                    if o_s.category in _SUPPORT_CATS and float(max(o_s.size[0], o_s.size[1])) >= 0.40
                ]
                main_sup_s = max(sup_zs_s) if sup_zs_s else None
                cont_ys = []
                for o_c in self.objects.values():
                    if not (o_c.vlm_verified and (_is_container_obj(o_c) or "container" in (o_c.affordances or ()))):
                        continue
                    if main_sup_s is not None and o_c.on is None and float(o_c.center[2]) < main_sup_s - 0.02:
                        continue
                    if float(max(o_c.size[0], o_c.size[1])) < 0.12:
                        continue
                    odx, ody = float(o_c.center[0]) - bx, float(o_c.center[1]) - by
                    oly = -s * odx + c * ody
                    if abs(oly) >= 0.12:
                        cont_ys.append(oly)
                if cont_ys:
                    if all(y_c < -0.12 for y_c in cont_ys):
                        return "right"
                    if all(y_c > 0.12 for y_c in cont_ys):
                        return "left"
            return "left" if dl <= dr + 1e-9 else "right"
        return self.active_arm

    def _activate_dual_arm(self, grip_map: dict[str, str], joint_map: dict[str, tuple[str, ...]]) -> None:
        """Promote runtime to dual-arm dynamically when live proprioception reveals two arms."""
        if not self.is_dual_arm:
            self.is_dual_arm = True
            lat_mag = abs(float(self.spec.lateral)) if abs(float(self.spec.lateral)) > 1e-4 else 0.25
            self.arm_mounts.setdefault("left", (float(self.spec.tool_offset), lat_mag, float(self.spec.home_lift)))
            self.arm_mounts.setdefault("right", (float(self.spec.tool_offset), -lat_mag, float(self.spec.home_lift)))
            if self.held_id is not None and self.holding_left is None and self.holding_right is None:
                if self.active_arm == "right":
                    self.holding_right = self.held_id
                else:
                    self.holding_left = self.held_id
        for side, g_key in grip_map.items():
            if side in ("left", "right") and g_key:
                self.arm_grippers.setdefault(side, g_key)
        for side, ch in joint_map.items():
            if side in ("left", "right") and ch:
                self.arm_joints.setdefault(side, ch)
        self.arm_grippers.setdefault("left", "gripper_left")
        self.arm_grippers.setdefault("right", "gripper_right")

    def _ingest_header(self, header: dict) -> None:
        with self._lock:
            if "stamp" in header and math.isfinite(float(header["stamp"])):
                self.stamp = float(header["stamp"])
            for hk in ("horizonSteps", "horizon_steps", "maxSteps", "max_steps", "horizon"):
                hv = header.get(hk)
                if isinstance(hv, (int, float)) and int(hv) > 0:
                    self._episode_horizon_steps = int(hv)
                    break
            for sk in ("steps", "simSteps", "sim_steps", "step"):
                sv = header.get(sk)
                if isinstance(sv, (int, float)) and int(sv) >= 0:
                    self._episode_step_count = int(sv)
                    break
            odom = header.get("odometry") or {}
            if all(k in odom for k in ("x", "y", "yaw")):
                self.odometry = {
                    "x": float(odom["x"]),
                    "y": float(odom["y"]),
                    "yaw": wrap_angle(float(odom["yaw"])),
                }
            if isinstance(header.get("joints"), dict):
                self.joints = {k: float(v) for k, v in header["joints"].items()
                               if isinstance(v, (int, float)) and math.isfinite(float(v))}
            detected_dual, grip_map, joint_map = _detect_dual_arm_from_header(header)
            if detected_dual:
                self._activate_dual_arm(grip_map, joint_map)
            elif self.is_dual_arm and joint_map:
                for side, ch in joint_map.items():
                    self.arm_joints.setdefault(side, ch)

            if self.is_dual_arm:
                for side in ("left", "right"):
                    g_side = self._extract_side_gripper(header, side)
                    if g_side:
                        self.gripper_states[side] = dict(g_side)
                        if g_side.get("holding") is False and g_side.get("state") == "open":
                            if side == "left" and self.holding_left is not None:
                                self.holding_left = None
                                self._held_grasp_local_by_arm["left"] = None
                            elif side == "right" and self.holding_right is not None:
                                self.holding_right = None
                                self._held_grasp_local_by_arm["right"] = None
                act = self.gripper_states.get(self.active_arm) or {}
                any_h = any(self._is_holding_now(self.gripper_states[s]) for s in ("left", "right"))
                any_c = any(self.gripper_states[s].get("state") == "closed" for s in ("left", "right"))
                self.gripper_state = {
                    **act,
                    "state": act.get("state") or ("closed" if any_c else "open"),
                    "holding": any_h,
                }
                if self.holding_left is None and self.holding_right is None:
                    self.held_id = None
                    self._held_grasp_local = None
                else:
                    self.held_id = self.holding_left if (self.active_arm == "left" and self.holding_left) else (self.holding_right or self.holding_left)
                return

            grippers = header.get("grippers") or {}
            grip = grippers.get(self.spec.gripper_link) or grippers.get("gripper") or header.get("gripper") or {}
            if isinstance(grip, dict):
                self.gripper_state = dict(grip)
                if grip.get("holding") is False and self.held_id is not None:
                    # Only clear if gripper is explicitly open/unholding and empty
                    if grip.get("state") == "open":
                        self.held_id = None

    def _virtual_joints(self, joints: dict | None = None) -> dict[str, float]:
        j = self.joints if joints is None else joints
        out = {
            "lift": float(j.get("lift", self.spec.home_lift)),
            "reach": float(j.get("reach", self.spec.home_reach)),
            "wrist_yaw": float(j.get("wrist_yaw", 0.0)),
            "wrist_roll": float(j.get("wrist_roll", 0.0)),
            "wrist_pitch": float(j.get("wrist_pitch", 0.0)),
        }
        return out

    def _arm_flange_link_and_bias(self, arm: str) -> tuple[str | None, list[float]]:
        """Locate the URDF flange link id and local TCP bias for FK/IK when available."""
        side = self._canon_arm(arm)
        short = "L" if side == "left" else "R"
        link_ids = {lk["id"] for lk in (self.estimator.robot_model.get("body", {}).get("links") or [])}
        cands = (
            f"model/{'fl' if side == 'left' else 'fr'}_link6",
            f"{'fl' if side == 'left' else 'fr'}_link6",
            f"model/{short}_link6",
            f"{short}_link6",
            self.arm_grippers.get(side, ""),
            f"model/{self.arm_grippers.get(side, '')}",
        )
        link_id = next((c for c in cands if c and c in link_ids), None)
        bias = [0.0, 0.0, 0.0]
        if link_id is not None and self.spec.profile:
            arm0 = (self.spec.profile.get("arms") or [{}])[0]
            fl = arm0.get("flange") or {}
            gb = float(fl.get("grasp_bias_m") or 0.0)
            ap = fl.get("approach_in_link") or [1.0, 0.0, 0.0]
            if gb > 0.0 and len(ap) == 3:
                bias = [float(ap[0]) * gb, float(ap[1]) * gb, float(ap[2]) * gb]
        return link_id, bias

    @staticmethod
    def _parse_tcp_field(raw: Any, odom: dict) -> np.ndarray | None:
        """Parse an explicit TCP vector / dict / 4x4 matrix from a Robot Port header."""
        if isinstance(raw, dict):
            p = raw.get("p") or raw.get("pos") or raw.get("position")
            if isinstance(p, (list, tuple)) and len(p) >= 3:
                p_loc = [float(p[0]), float(p[1]), float(p[2])]
                if str(raw.get("frame", "")).lower() in ("world", "map"):
                    return np.array(p_loc, dtype=float)
                bx, by = float(odom.get("x", 0.0)), float(odom.get("y", 0.0))
                byaw = float(odom.get("yaw", 0.0))
                p_world = pose_compose(
                    {"p": [bx, by, 0.0], "q": quat_from_yaw(byaw)},
                    {"p": p_loc, "q": [1.0, 0.0, 0.0, 0.0]},
                )["p"]
                return np.asarray(p_world, dtype=float)
            return None
        if isinstance(raw, (list, tuple, np.ndarray)):
            arr = np.asarray(raw, dtype=float)
            if arr.shape == (4, 4):
                bx, by = float(odom.get("x", 0.0)), float(odom.get("y", 0.0))
                byaw = float(odom.get("yaw", 0.0))
                p_world = pose_compose({"p": [bx, by, 0.0], "q": quat_from_yaw(byaw)}, {"p": arr[:3, 3].tolist(), "q": [1.0, 0.0, 0.0, 0.0]})["p"]
                return np.asarray(p_world, dtype=float)
            flat = arr.ravel()
            if len(flat) >= 3:
                return np.asarray(flat[:3], dtype=float)
        return None

    def _tcp_map_pos(self, header: dict | None = None, *, arm: str | None = None) -> np.ndarray:
        """Current TCP [x, y, z] in Steward map frame from live encoders or TCP telemetry."""
        if header is not None:
            odom = header.get("odometry") or self.odometry
            raw_j = header.get("joints") if isinstance(header.get("joints"), dict) else self.joints
        else:
            odom = self.odometry
            raw_j = self.joints

        side = self._canon_arm(arm) if self.is_dual_arm else None
        if side is not None and header is not None and f"tcp_{side}" in header:
            parsed = self._parse_tcp_field(header[f"tcp_{side}"], odom)
            if parsed is not None:
                return parsed
        if side is None and header is not None and "tcp" in header:
            parsed = self._parse_tcp_field(header["tcp"], odom)
            if parsed is not None:
                return parsed

        yaw = float(odom.get("yaw", 0.0))
        c, s = math.cos(yaw), math.sin(yaw)
        if side is not None:
            # Prefer arm-specific FK chain when arm encoders are reported in joints
            chain = self.arm_joints.get(side) or ()
            flange_id, bias = self._arm_flange_link_and_bias(side)
            if flange_id is not None and chain and sum(1 for jn in chain if jn in raw_j) >= min(3, len(chain)):
                poses = self._link_poses(joints=raw_j, odometry=odom)
                if flange_id in poses:
                    tcp_p = pose_compose(poses[flange_id], {"p": bias, "q": [1.0, 0.0, 0.0, 0.0]})["p"]
                    return np.asarray(tcp_p, dtype=float)
            # Arm-specific planar keys (reach_left/lift_left) if supplied
            if f"reach_{side}" in raw_j and f"lift_{side}" in raw_j:
                r_s = self._arm_tool_offset(side) + float(raw_j[f"reach_{side}"])
                lat_s = self._arm_lateral(side)
                return np.array([
                    float(odom.get("x", 0.0)) + c * r_s - s * lat_s,
                    float(odom.get("y", 0.0)) + s * r_s + c * lat_s,
                    float(raw_j[f"lift_{side}"]),
                ], float)
            if side in self._last_cmd_tcp_map and "reach" not in raw_j:
                return self._last_cmd_tcp_map[side].copy()

        vj = self._virtual_joints(raw_j)
        tool_off = self._arm_tool_offset(side)
        lat = self._arm_lateral(side)
        r = tool_off + vj["reach"]
        px = float(odom.get("x", 0.0)) + c * r - s * lat
        py = float(odom.get("y", 0.0)) + s * r + c * lat
        pz = vj["lift"]
        return np.array([px, py, pz], float)

    def _target_to_planar(self, tx: float, ty: float, tz: float,
                          base_xy: tuple[float, float] | None = None,
                          *, arm: str | None = None) -> tuple[float, float, float]:
        """Convert Steward map-frame target (tx, ty, tz) to ``(heading, reach, lift)``."""
        bx, by = (self.odometry["x"], self.odometry["y"]) if base_xy is None else base_xy
        dx, dy = float(tx) - bx, float(ty) - by
        dist = math.hypot(dx, dy)
        tool_off = self._arm_tool_offset(arm)
        lat = self._arm_lateral(arm)
        if self.fixed_heading:
            heading = self.odometry["yaw"]
            c, s = math.cos(heading), math.sin(heading)
            r_eff = c * dx + s * dy
            if self.is_dual_arm:
                lat_err = (-s * dx + c * dy) - lat
                fwd = r_eff - tool_off
                myaw = self._arm_mount_yaw(arm)
                arm_fwd = math.cos(myaw) * fwd + math.sin(myaw) * lat_err
                reach = math.hypot(fwd, lat_err) if arm_fwd >= -0.02 else arm_fwd
            else:
                reach = r_eff - tool_off
        elif dist > abs(lat) + 1e-4:
            r_eff = math.sqrt(max(0.0, dist * dist - lat * lat))
            heading = wrap_angle(math.atan2(dy, dx) - math.atan2(lat, max(r_eff, 1e-6)))
            reach = r_eff - tool_off
        else:
            heading = self.odometry["yaw"] if dist < 1e-4 else wrap_angle(math.atan2(dy, dx))
            reach = max(0.0, dist - tool_off)
        return heading, reach, float(tz)

    def _clamp_reach_lift(self, reach: float, lift: float) -> tuple[float, float]:
        r = min(max(float(reach), self.spec.reach_min), self.spec.reach_max)
        l = min(max(float(lift), self.spec.lift_min), self.spec.lift_max)
        if self.spec.grid_arm is not None and not (self.is_dual_arm and self.spec.has_torso_pitch) and not self.spec.grid_arm.reachable(l, r):
            # Find nearest reachable grid node within small workspace tolerance
            best = None
            r_axes = self.spec.grid_arm.axes["reach"]
            l_axes = self.spec.grid_arm.axes["lift"]
            for ri in r_axes:
                if abs(ri - r) > 0.08:
                    continue
                for li in l_axes:
                    if abs(li - l) > 0.08:
                        continue
                    if self.spec.grid_arm.reachable(li, ri):
                        d = (ri - r) ** 2 + (li - l) ** 2
                        if best is None or d < best[0]:
                            best = (d, ri, li)
            if best is None:
                for ri in r_axes:
                    for li in l_axes:
                        if self.spec.grid_arm.reachable(li, ri):
                            d = (ri - r) ** 2 + 2.0 * (li - l) ** 2
                            if best is None or d < best[0]:
                                best = (d, float(ri), float(li))
            if best is not None:
                r, l = float(best[1]), float(best[2])
        return r, l

    def _reachable_lift_target(
        self,
        tx: float,
        ty: float,
        target_lift: float,
        *,
        min_lift: float | None = None,
        prefer_lift_weight: float = 3.0,
        arm: str | None = None,
    ) -> tuple[float, float, float]:
        """Keep approach/carry poses inside ``grid_arm`` when extended XY reaches exceed ceiling lift."""
        l_tgt = min(max(float(target_lift), self.spec.lift_min), self.spec.lift_max)
        # Cartesian / dual-arm / fixed-heading arms must never be reconstructed onto a 1D GridArm line
        if self.spec.grid_arm is None or self.is_dual_arm or (self.fixed_base and self.fixed_heading):
            return float(tx), float(ty), l_tgt
        heading, r_tgt, _ = self._target_to_planar(tx, ty, l_tgt, arm=arm)
        r_tgt = min(max(r_tgt, self.spec.reach_min), self.spec.reach_max)
        if self.spec.grid_arm.reachable(l_tgt, r_tgt):
            return float(tx), float(ty), l_tgt
        best = None
        for ri in self.spec.grid_arm.axes["reach"]:
            for li in self.spec.grid_arm.axes["lift"]:
                if min_lift is not None and li < min_lift:
                    continue
                if self.spec.grid_arm.reachable(li, ri):
                    d = (ri - r_tgt) ** 2 + prefer_lift_weight * (li - l_tgt) ** 2
                    if best is None or d < best[0]:
                        best = (d, float(ri), float(li))
        if best is None:
            r_c, l_c = self._clamp_reach_lift(r_tgt, l_tgt)
        else:
            r_c, l_c = best[1], best[2]
        c, s = math.cos(heading), math.sin(heading)
        r_eff = self._arm_tool_offset(arm) + r_c
        lat = self._arm_lateral(arm)
        bx, by = self.odometry["x"], self.odometry["y"]
        return float(bx + c * r_eff - s * lat), float(by + s * r_eff + c * lat), float(l_c)

    def _check_envelope(self, reach: float, lift: float, margin: float = 0.035) -> list[str]:
        issues: list[str] = []
        if reach < self.spec.reach_min - margin or reach > self.spec.reach_max + margin:
            issues.append(
                f"target reach {reach:.3f} m is outside arm envelope [{self.spec.reach_min:.3f}, {self.spec.reach_max:.3f}] m"
            )
        if lift < self.spec.lift_min - margin or lift > self.spec.lift_max + margin:
            issues.append(
                f"target height {lift:.3f} m is outside arm lift envelope [{self.spec.lift_min:.3f}, {self.spec.lift_max:.3f}] m"
            )
        if not issues and self.spec.grid_arm is not None and not self.is_dual_arm:
            r_in = min(max(float(reach), self.spec.reach_min), self.spec.reach_max)
            l_in = min(max(float(lift), self.spec.lift_min), self.spec.lift_max)
            if not self.spec.grid_arm.reachable(l_in, r_in):
                r_clamped, l_clamped = self._clamp_reach_lift(r_in, l_in)
                if (
                    not self.spec.grid_arm.reachable(l_clamped, r_clamped)
                    or math.hypot(r_clamped - r_in, l_clamped - l_in) > max(float(margin), 0.04)
                ):
                    issues.append(
                        f"(lift={lift:.3f} m, reach={reach:.3f} m) has no reachable IK solution in body envelope"
                    )
        return issues

    def _is_holding_now(self, grip: dict | None = None, *, arm: str | None = None) -> bool:
        if grip is not None:
            g = grip
        elif self.is_dual_arm:
            if arm is not None:
                g = self.gripper_states.get(self._canon_arm(arm)) or {}
            else:
                return any(self._is_holding_now(self.gripper_states[s]) for s in ("left", "right"))
        else:
            g = self.gripper_state
        if g.get("holding") is True:
            return True
        if g.get("holding") is False:
            return False
        if g.get("state") == "closed":
            opening_m = g.get("openingM")
            if isinstance(opening_m, (int, float)):
                if "holding" in g and g.get("holding") is None:
                    return False
                return float(opening_m) > FINGER_HOLD_GAP_M
            fq = g.get("fingerQpos")
            if fq and len(fq) >= 2:
                gap = sum(abs(float(x)) for x in fq)
                return gap > FINGER_HOLD_GAP_M
        return False

    def _arm_holding_check(self, grip: dict | None = None, arm: str | None = None) -> bool:
        """Check per-arm holding while keeping ``_is_holding_now(grip=None)`` positional signature intact for monkeypatches."""
        if grip is not None:
            return bool(self._is_holding_now(grip))
        if self.is_dual_arm and arm is not None:
            return bool(self._is_holding_now(self.gripper_states.get(self._canon_arm(arm)) or {}))
        return bool(self._is_holding_now())

    # ------------------------------------------------------------------ SAM 3 + RGB-D perception
    def _prompt_vocab(self) -> dict[str, str]:
        cfg = getattr(self.segmenter, "config", None)
        vocab = dict(getattr(cfg, "vocabulary", {}) or {})
        for p in self._dynamic_prompts:
            if p not in vocab:
                vocab[p] = _prompt_to_category(p, vocab)
        return vocab

    def _collect_prompts(self, extra_prompts: list[str] | None = None) -> tuple[list[str], dict[str, str]]:
        cfg = getattr(self.segmenter, "config", None)
        vocab = self._prompt_vocab()
        prompts: list[str] = []
        seen: set[str] = set()

        def add_one(text: str) -> None:
            s = str(text).strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                prompts.append(s)

        if cfg is not None:
            for k in vocab:
                add_one(k)
            for p in getattr(cfg, "crop_prompts", ()) or ():
                add_one(p)
        if extra_prompts:
            for p in _expand_request_prompts(extra_prompts, vocab):
                add_one(p)
                if p not in vocab:
                    vocab[p] = _prompt_to_category(p, vocab)
                if p not in self._dynamic_prompts:
                    self._dynamic_prompts.append(p)
        for p in self._dynamic_prompts:
            add_one(p)
        return prompts, vocab

    def _vlm_requested_prompts(self, extra_prompts: list[str] | None = None) -> list[str]:
        """Collect episode-specific and dynamic prompts (excluding static base vocabulary)."""
        out: list[str] = []
        seen: set[str] = set()

        def add_one(text: str) -> None:
            s = str(text).strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)

        for p in extra_prompts or ():
            add_one(p)
        for p in self._dynamic_prompts:
            add_one(p)
        cfg = getattr(self.segmenter, "config", None)
        if cfg is not None:
            # Episode drivers append instruction-derived nouns after "instruction sheet"
            crop_p = list(getattr(cfg, "crop_prompts", ()) or ())
            if "instruction sheet" in crop_p:
                idx = crop_p.index("instruction sheet")
                for p in crop_p[idx + 1:]:
                    add_one(p)
            vocab_keys = list((getattr(cfg, "vocabulary", {}) or {}).keys())
            if "instruction sheet" in vocab_keys:
                idx = vocab_keys.index("instruction sheet")
                for p in vocab_keys[idx + 1:]:
                    add_one(p)
        return out

    def _sam_client(self) -> Any:
        seg = self.segmenter
        if seg is None:
            return None
        return getattr(seg, "client", None) or (seg if hasattr(seg, "segment") else None)

    def _ordered_sam_urls(self, client: Any, chunk_idx: int = 0) -> tuple[list[str], int]:
        svc = getattr(client, "service", None)
        urls = list(getattr(svc, "urls", ()) or ())
        if not urls:
            return [], 0
        preferred = getattr(client, "_base", None)
        with self._lock:
            fails = dict(self._sam_url_fails)
        healthy = [u for u in urls if fails.get(u, 0) == 0]
        degraded = sorted([u for u in urls if fails.get(u, 0) > 0], key=lambda u: fails[u])
        if len(healthy) > 1 and chunk_idx > 0:
            rot = chunk_idx % len(healthy)
            ordered_healthy = healthy[rot:] + healthy[:rot]
        elif preferred in healthy:
            ordered_healthy = [preferred, *(u for u in healthy if u != preferred)]
        else:
            ordered_healthy = healthy
        return ordered_healthy + degraded, len(healthy)

    def _segment_with_failover(
        self,
        client: Any,
        png: bytes,
        chunk: list[str],
        threshold: float,
        chunk_idx: int = 0,
        *,
        abort_on_stop: bool = False,
        live_deadline: float | None = None,
    ) -> list[tuple[str, float, np.ndarray]]:
        urls, _ = self._ordered_sam_urls(client, chunk_idx)
        if not urls:
            self._check_stop(abort_on_stop)
            return client.segment(png, chunk, threshold)
        svc = client.service
        use_per_url_client = isinstance(client, Sam3Client) and type(client).segment is Sam3Client.segment
        last_exc: Exception | None = None
        for base in urls:
            self._check_stop(abort_on_stop)
            _check_live_observation_deadline(live_deadline)
            try:
                if use_per_url_client:
                    timeout_s = svc.timeout_s
                    if live_deadline is not None:
                        timeout_s = min(timeout_s, max(0.1, live_deadline - time.monotonic()))
                    single_svc = replace(svc, urls=(base,), timeout_s=timeout_s)
                    single_client = Sam3Client(single_svc)
                    dets = single_client.segment(png, chunk, threshold, retry=live_deadline is None)
                else:
                    client._base = base
                    dets = client.segment(png, chunk, threshold)
                _check_live_observation_deadline(live_deadline)
                with self._lock:
                    self._sam_url_fails[base] = 0
                    if hasattr(client, "_base"):
                        client._base = base
                return dets
            except (_SkillAborted, _EpisodeEnded, _LiveObservationExpired):
                raise
            except Exception as exc:  # noqa: BLE001 - failover across SAM3 URLs on 5xx / connection errors
                _check_live_observation_deadline(live_deadline)
                last_exc = exc
                with self._lock:
                    self._sam_url_fails[base] = self._sam_url_fails.get(base, 0) + 1
                self.segmentation["lastError"] = str(exc)[:300]
                continue
        if last_exc is not None:
            raise last_exc
        return []

    def _check_stop(self, abort_on_stop: bool = False) -> None:
        """Raise ``_SkillAborted`` promptly when ``stop_motion`` is active for this worker."""
        if (abort_on_stop or self._worker_thread is threading.current_thread()) and self._stop_event.is_set():
            raise _SkillAborted("stopped by operator")

    def _run_sam3_chunked(
        self,
        rgb: np.ndarray,
        prompts: list[str],
        threshold: float,
        *,
        upscale_small: bool = True,
        abort_on_stop: bool = False,
        live_deadline: float | None = None,
    ) -> list[tuple[str, float, np.ndarray]]:
        """Run SAM 3 on ``rgb`` with small prompt chunks (<=8) and multi-URL failover."""
        self._check_stop(abort_on_stop)
        _check_live_observation_deadline(live_deadline)
        client = self._sam_client()
        if client is None or not prompts:
            return []
        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        if upscale_small and min(orig_h, orig_w) <= 160:
            send_img = Image.fromarray(rgb_u8).resize((orig_w * 2, orig_h * 2), Image.Resampling.BILINEAR)
        else:
            send_img = Image.fromarray(rgb_u8)
        img_buf = io.BytesIO()
        send_img.save(img_buf, format="PNG")
        png = img_buf.getvalue()
        img_hash = hashlib.sha256(png).hexdigest()[:20]

        results: list[tuple[str, float, np.ndarray]] = []
        missing: list[str] = []
        for p in prompts:
            key = (img_hash, orig_h, orig_w, p, round(threshold, 3))
            cached = self._sam_cache.get(key)
            if cached is not None:
                for sc, m in cached:
                    results.append((p, sc, m))
            else:
                missing.append(p)

        if not missing:
            return results

        chunks = [missing[i:i + SAM_MAX_PROMPTS] for i in range(0, len(missing), SAM_MAX_PROMPTS)]
        t_start = time.monotonic()
        raw_dets: list[tuple[str, float, np.ndarray]] = []

        _, n_healthy = self._ordered_sam_urls(client, 0)

        def segment_chunk(idx: int, chunk: list[str]) -> list[tuple[str, float, np.ndarray]]:
            _check_live_observation_deadline(live_deadline)
            kwargs = {"live_deadline": live_deadline} if live_deadline is not None else {}
            dets = self._segment_with_failover(client, png, chunk, threshold, idx, abort_on_stop=abort_on_stop, **kwargs)
            _check_live_observation_deadline(live_deadline)
            return dets

        # Never hammer one single SAM3 process with parallel prompt batches (causes VRAM OOM spikes).
        workers = 1 if n_healthy <= 1 or len(chunks) <= 1 else min(n_healthy, len(chunks))
        start_idx = 0
        if workers > 1 and not self._sam_url_fails:
            # Probe chunk 0 first on cold failover pool so dead/5xx URLs are deprioritized before fan-out.
            self._check_stop(abort_on_stop)
            raw_dets.extend(segment_chunk(0, chunks[0]))
            start_idx = 1
            _, n_healthy = self._ordered_sam_urls(client, 0)
            workers = 1 if n_healthy <= 1 or (len(chunks) - start_idx) <= 1 else min(n_healthy, len(chunks) - start_idx)
        rem_chunks = list(enumerate(chunks[start_idx:], start=start_idx))
        if rem_chunks:
            if workers <= 1:
                for idx, chunk in rem_chunks:
                    self._check_stop(abort_on_stop)
                    raw_dets.extend(segment_chunk(idx, chunk))
            else:
                pool = ThreadPoolExecutor(max_workers=workers)
                try:
                    for chunk_res in pool.map(lambda item: segment_chunk(*item), rem_chunks):
                        self._check_stop(abort_on_stop)
                        raw_dets.extend(chunk_res)
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                else:
                    pool.shutdown(wait=True)

        elapsed = time.monotonic() - t_start
        self.segmentation["frames"] += 1
        self.segmentation["lastSeconds"] = round(elapsed, 3)

        grouped: dict[str, list[tuple[float, np.ndarray]]] = {p: [] for p in missing}
        for p_txt, score, mask in raw_dets:
            if float(score) < threshold:
                continue
            m = np.asarray(mask, dtype=bool)
            if m.shape[:2] != (orig_h, orig_w):
                pil_m = Image.fromarray((m.astype(np.uint8)) * 255).resize(
                    (orig_w, orig_h), Image.Resampling.NEAREST
                )
                m = np.asarray(pil_m) > 127
            grouped.setdefault(p_txt, []).append((float(score), m))
            results.append((p_txt, float(score), m))
        for p_txt, items in grouped.items():
            self._sam_cache[(img_hash, orig_h, orig_w, p_txt, round(threshold, 3))] = items
        if len(self._sam_cache) > 400:
            self._sam_cache.clear()
        return results

    def _run_sam3_roi_crop(
        self,
        rgb: np.ndarray,
        wy0: int,
        wy1: int,
        wx0: int,
        wx1: int,
        prompts_req: list[str],
        threshold: float,
        *,
        target_px: int = 480,
        abort_on_stop: bool = False,
        live_deadline: float | None = None,
    ) -> list[tuple[str, float, np.ndarray]]:
        """Crop ``rgb[wy0:wy1, wx0:wx1]``, upscale, segment via SAM 3, and remap masks to full size."""
        self._check_stop(abort_on_stop)
        h, w = rgb.shape[:2]
        if wy1 - wy0 < 16 or wx1 - wx0 < 16 or not prompts_req:
            return []
        scale = min(4.0, float(target_px) / max(wy1 - wy0, wx1 - wx0))
        crop_rgb = rgb[wy0:wy1, wx0:wx1]
        if scale > 1.1:
            new_w = max(16, int(round((wx1 - wx0) * scale)))
            new_h = max(16, int(round((wy1 - wy0) * scale)))
            resized = np.asarray(Image.fromarray(crop_rgb).resize((new_w, new_h), Image.Resampling.BILINEAR))
        else:
            resized = crop_rgb
        out: list[tuple[str, float, np.ndarray]] = []
        for p_txt, sc, sub_mask in self._run_sam3_chunked(
            resized, prompts_req, threshold, upscale_small=False, abort_on_stop=abort_on_stop,
            **({"live_deadline": live_deadline} if live_deadline is not None else {}),
        ):
            if (wy1 - wy0, wx1 - wx0) != sub_mask.shape[:2]:
                small_m = np.asarray(
                    Image.fromarray(sub_mask.astype(np.uint8) * 255).resize(
                        (wx1 - wx0, wy1 - wy0), Image.Resampling.NEAREST
                    )
                ) > 127
            else:
                small_m = sub_mask
            if int(small_m.sum()) < 6:
                continue
            full_m = np.zeros((h, w), dtype=bool)
            full_m[wy0:wy1, wx0:wx1] = small_m
            out.append((p_txt, sc, full_m))
        return out

    def _crop_small_object_pass(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        base_dets: list[tuple[str, float, np.ndarray]],
        vocab: dict[str, str],
        extra_prompts: list[str],
        threshold: float,
        *,
        abort_on_stop: bool = False,
        live_deadline: float | None = None,
    ) -> list[tuple[str, float, np.ndarray]]:
        """Enlarge detected support/panel regions and segment missed small objects or controls."""
        self._check_stop(abort_on_stop)
        cfg = getattr(self.segmenter, "config", None)
        crop_cats = set(getattr(cfg, "crop_categories", ("table", "counter", "sideboard", "cabinet", "drawer")))
        target_px = int(getattr(cfg, "crop_target_px", 480))
        if target_px <= 0:
            return []
        already_found_cats = {_prompt_to_category(p, vocab) for p, _, _ in base_dets}
        crop_prompts = list(getattr(cfg, "crop_prompts", ()) or ())
        low_res = min(rgb.shape[:2]) <= 160
        req_missing = (
            [p for p in _expand_request_prompts(self._vlm_requested_prompts(), vocab)
             if _prompt_to_category(p, vocab) not in already_found_cats]
            if low_res else []
        )
        specific_crop = False
        if extra_prompts:
            ask = _expand_request_prompts(extra_prompts, vocab)
            allowed_support_cats = crop_cats | _SUPPORT_CATS
            specific_crop = True
        elif req_missing:
            ask = req_missing
            allowed_support_cats = _TABLETOP_SUPPORT_CATS
            specific_crop = True
        else:
            ask = [p for p in _expand_request_prompts(crop_prompts, vocab)
                   if _prompt_to_category(p, vocab) not in already_found_cats]
            allowed_support_cats = _TABLETOP_SUPPORT_CATS

        h, w = rgb.shape[:2]
        crop_thresh = min(threshold, 0.13) if specific_crop else threshold
        supports = []
        panel_crops = []
        need_panel = not bool(already_found_cats & _PANEL_PART_CATS)
        for p_txt, sc, mask in base_dets:
            cat = _prompt_to_category(p_txt, vocab)
            ys, xs = np.nonzero(mask)
            if len(ys) < 25:
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            long_side = max(y1 - y0, x1 - x0)
            if cat in allowed_support_cats and long_side < target_px * 0.9:
                supports.append((long_side, y0, y1, x0, x1, cat))
            if need_panel and cat in _PANEL_APPLIANCE_CATS and long_side >= 20:
                panel_crops.append((long_side, y0, y1, x0, x1))

        out: list[tuple[str, float, np.ndarray]] = []
        if ask and supports:
            supports.sort(reverse=True)
            for _, y0, y1, x0, x1, cat in supports[:2]:
                self._check_stop(abort_on_stop)
                box_h = max(1, y1 - y0)
                wy0 = max(0, int(y0 - 0.30 * box_h))
                wy1 = min(h, int(y0 + (1.0 if cat == "drawer" else 0.55) * box_h))
                wx0 = max(0, int(x0 - 0.05 * w))
                wx1 = min(w, int(x1 + 0.05 * w))
                out.extend(
                    self._run_sam3_roi_crop(
                        rgb, wy0, wy1, wx0, wx1, ask, crop_thresh,
                        target_px=target_px, abort_on_stop=abort_on_stop, live_deadline=live_deadline,
                    )
                )

        if panel_crops:
            self._check_stop(abort_on_stop)
            panel_crops.sort(reverse=True)
            _, y0, y1, x0, x1 = panel_crops[0]
            pad_y = max(8, int(0.15 * (y1 - y0)))
            pad_x = max(8, int(0.12 * (x1 - x0)))
            p_dets = self._run_sam3_roi_crop(
                rgb,
                max(0, y0 - pad_y),
                min(h, y1 + pad_y),
                max(0, x0 - pad_x),
                min(w, x1 + pad_x),
                list(_PANEL_PART_PROMPTS),
                min(threshold, 0.20),
                target_px=target_px,
                abort_on_stop=abort_on_stop,
                live_deadline=live_deadline,
            )
            cp_masks = [m for p_t, _, m in p_dets if _prompt_to_category(p_t, vocab) == "control_panel" and int(m.sum()) >= 100]
            cp_box: tuple[int, int, int, int] | None = None
            if cp_masks:
                cy_s, cx_s = np.nonzero(max(cp_masks, key=lambda m: int(m.sum())))
                cp_box = (int(cy_s.min()), int(cy_s.max()) + 1, int(cx_s.min()), int(cx_s.max()) + 1)
            btn_cands: list[tuple[tuple, str, float, np.ndarray]] = []
            for p_t, sc, m in p_dets:
                c_p = _prompt_to_category(p_t, vocab)
                if c_p == "control_panel":
                    out.append((p_t, sc, m))
                    continue
                ys_m, xs_m = np.nonzero(m)
                if len(ys_m) < 6:
                    continue
                ym, xm = float(ys_m.mean()), float(xs_m.mean())
                in_cp = (cp_box is None) or (cp_box[0] - 10 <= ym <= cp_box[1] + 24 and cp_box[2] - 8 <= xm <= cp_box[3] + 8)
                if c_p == "start_button" and float(sc) < 0.35 and not in_cp:
                    continue
                rank = (c_p == "start_button" and float(sc) >= 0.35, in_cp, float(sc) >= 0.45, round(float(sc), 2), ym, len(ys_m))
                btn_cands.append((rank, p_t, sc, m))
            btn_cands.sort(key=lambda item: item[0], reverse=True)
            for _, p_t, sc, m in btn_cands[:3]:
                out.append((p_t, sc, m))
        return out

    @staticmethod
    def _trim_sparse_bg_depth_tail(dv: np.ndarray, *, min_points: int) -> np.ndarray | None:
        """Keep foreground depths and drop a <=12% background bleed tail separated by an empty air gap."""
        n_d = len(dv)
        if n_d < 12:
            return None
        d_med = float(np.median(dv))
        d_q90 = float(np.percentile(dv, 90))
        if d_q90 - d_med > 0.16:
            fg = dv <= d_med + 0.12
            return fg if int(fg.sum()) >= min_points else None
        if float(np.percentile(dv, 85)) - d_med > 0.06:
            return None
        dv_s = np.sort(dv)
        max_tail = min(40, max(3, int(0.12 * n_d)))
        start_i = max(0, n_d - 1 - max_tail)
        if n_d - start_i < 2:
            return None
        diffs = np.diff(dv_s[start_i:])
        jumps = np.nonzero(diffs >= 0.065)[0]
        if len(jumps) == 0:
            return None
        cut_idx = start_i + int(jumps[0])
        fg = dv <= float(dv_s[cut_idx]) + 1e-4
        return fg if int(fg.sum()) >= min_points else None

    def _backproject_mask(
        self,
        cam_pose: dict,
        fovy_deg: float,
        depth: np.ndarray,
        rgb: np.ndarray,
        mask: np.ndarray,
        self_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        held_pos: np.ndarray | None,
        *,
        is_support: bool,
        min_points: int = 6,
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray] | None:
        h, w = depth.shape
        ys, xs = np.nonzero(mask)
        if len(ys) < min_points:
            return None
        d = depth[ys, xs].astype(np.float64)
        valid = np.isfinite(d) & (d > 0.05) & (d < 8.0)
        if int(valid.sum()) < min_points:
            return None
        u, v, dv = xs[valid].astype(np.float64), ys[valid].astype(np.float64), d[valid]
        # Reject edge-bleed background or foreground occluder pixels on non-support objects
        if not is_support:
            fg = self._trim_sparse_bg_depth_tail(dv, min_points=min_points)
            if fg is not None:
                u, v, dv = u[fg], v[fg], dv[fg]
            if len(dv) >= 16:
                d_med = float(np.median(dv))
                d_q10 = float(np.percentile(dv, 10))
                if d_med > 0.35 and d_med - d_q10 > 0.16:
                    bg = dv >= d_med - 0.12
                    if int(bg.sum()) >= min_points:
                        u, v, dv = u[bg], v[bg], dv[bg]

        f = (h / 2.0) / math.tan(math.radians(float(fovy_deg)) / 2.0)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        local = np.stack([dv, -(u - cx) * dv / f, -(v - cy) * dv / f], axis=1)
        rot = matrix_from_quat(cam_pose["q"])
        origin = np.asarray(cam_pose["p"], float)
        pts = local @ rot.T + origin

        # Self-masking against robot links (exempting held object itself, while stripping held-object bleed from scene objects)
        on_robot = _in_boxes(pts, self_boxes, margin=0.025)
        if held_pos is not None:
            held_r = 0.08
            if self.held_id and self.held_id in self.objects:
                h_sz = self.objects[self.held_id].size
                held_r = max(0.08, 0.5 * float(max(h_sz[0], h_sz[1])) + 0.025)
            pts_med = np.median(pts, axis=0)
            if float(np.linalg.norm(pts_med - held_pos)) <= held_r + 0.08:
                on_robot &= np.linalg.norm(pts - held_pos, axis=1) > held_r
            else:
                on_robot |= np.linalg.norm(pts - held_pos, axis=1) <= held_r
        robot_frac = float(on_robot.mean())
        if robot_frac >= 0.70:
            return None
        pts_clean = pts[~on_robot] if int((~on_robot).sum()) >= min_points else pts
        if len(pts_clean) < min_points:
            return None

        col = rgb[v.astype(int), u.astype(int)].reshape(-1, 3).mean(axis=0) / 255.0
        invalid_frac = float(1.0 - valid.mean())
        rng = float(np.median(dv))
        return pts_clean, col, rng, np.array([invalid_frac], float)

    @staticmethod
    def _split_multitier_support_pts(
        pts: np.ndarray,
        p_scores: dict[str, float],
        vocab: dict[str, str],
    ) -> list[tuple[dict[str, float], np.ndarray]]:
        """Separate a vertically merged support mask across an empty Z air-gap (e.g. counter + upper shelf)."""
        top_p = max(p_scores, key=p_scores.get)
        cat = _prompt_to_category(top_p, vocab)
        if cat not in _SUPPORT_CATS or len(pts) < 40:
            return [(p_scores, pts)]
        z_sorted = np.sort(pts[:, 2])
        k0 = max(0, int(0.02 * len(z_sorted)))
        k1 = len(z_sorted) - k0
        z_trim = z_sorted[k0:k1] if k1 - k0 >= 20 else z_sorted
        if len(z_trim) < 20 or float(z_trim[-1] - z_trim[0]) < 0.30:
            return [(p_scores, pts)]
        diffs = np.diff(z_trim)
        g_idx = int(np.argmax(diffs))
        if float(diffs[g_idx]) < 0.22:
            return [(p_scores, pts)]
        split_z = 0.5 * float(z_trim[g_idx] + z_trim[g_idx + 1])
        low_pts = pts[pts[:, 2] <= split_z]
        high_pts = pts[pts[:, 2] > split_z]
        if len(low_pts) < 15 or len(high_pts) < 15:
            return [(p_scores, pts)]
        hi_top = float(np.percentile(high_pts[:, 2], 95))
        hi_bot = float(np.percentile(high_pts[:, 2], 5))
        if hi_top < 1.15 or (hi_top - hi_bot) > 0.16:
            return [(p_scores, pts)]
        best_sc = float(max(p_scores.values()))
        return [(p_scores, low_pts), ({"shelf": best_sc}, high_pts)]

    def _compute_instance_record(
        self,
        prompt_scores: dict[str, float],
        vocab: dict[str, str],
        pts: np.ndarray,
        col: np.ndarray,
        rng: float,
        invalid_frac: float,
        cam_id: str,
        *,
        from_sam: bool = False,
    ) -> dict | None:
        if len(pts) < 6:
            return None
        # Compute robust bounds ignoring isolated 2% fringe pixels on non-furniture objects
        cat_scores: dict[str, float] = {}
        for p_txt, sc in prompt_scores.items():
            cat = _prompt_to_category(p_txt, vocab)
            cat_scores[cat] = max(cat_scores.get(cat, 0.0), float(sc))
        if not cat_scores:
            return None
        primary_cat = max(cat_scores, key=cat_scores.get)
        if primary_cat in _STRUCTURAL_CATS:
            return None

        is_support = primary_cat in _SUPPORT_CATS
        trim = 0.02 if len(pts) > 35 else 0.0
        centre, size, yaw = box_of(pts, trim=trim)
        if len(pts) > 35:
            z_lo = float(np.percentile(pts[:, 2], 3))
            if is_support:
                z_pct = 93 if max(float(size[0]), float(size[1])) > 0.55 else 96
                z_hi = float(np.percentile(pts[:, 2], z_pct))
            else:
                z_hi = float(np.percentile(pts[:, 2], 98))
            size = np.array([float(size[0]), float(size[1]), max(0.004, z_hi - z_lo)], float)
            centre = np.array([float(centre[0]), float(centre[1]), 0.5 * (z_lo + z_hi)], float)
        else:
            z_lo = float(pts[:, 2].min())
            z_hi = float(pts[:, 2].max())

        sorted_sz = np.sort(size)
        if float(sorted_sz[2]) > 3.5 or float(sorted_sz[1]) < 0.004:
            return None
        size = np.maximum(size, 0.004)
        if "door" in primary_cat and _is_heavy_appliance_carcass(size):
            primary_cat = "refrigerator" if (
                "fridge" in primary_cat or any("fridge" in k or "refrigerator" in k for k in cat_scores)
            ) else "cabinet"
            cat_scores[primary_cat] = max(cat_scores.get(primary_cat, 0.0), float(max(cat_scores.values())))
            is_support = primary_cat in _SUPPORT_CATS
        elif (
            (
                primary_cat in ("cup", "mug", "measuring_cup", "bowl", "can", "bottle", "jar")
                and (float(size[2]) <= 0.020 or float(max(size[0], size[1])) <= 0.045)
            )
            or (
                primary_cat in ("cabinet", "lower_cabinet", "upper_cabinet", "cupboard", "refrigerator", "fridge")
                and float(size[2]) < 0.22
                and float(max(size[0], size[1])) < 0.22
            )
        ):
            bad_cat = primary_cat
            cat_scores = {k: v for k, v in cat_scores.items() if k != bad_cat}
            if cat_scores:
                primary_cat = max(cat_scores, key=cat_scores.get)
            else:
                primary_cat = "object"
                cat_scores = {"object": 0.4}
            prompt_scores = {
                p_k: p_v for p_k, p_v in prompt_scores.items()
                if _prompt_to_category(p_k, vocab) != bad_cat
            } or {"object": 0.4}
            is_support = primary_cat in _SUPPORT_CATS
        elif (
            "door" in primary_cat
            and float(size[2]) < 0.14
            and float(max(size[0], size[1])) < 0.16
        ):
            primary_cat = "panel"
            cat_scores[primary_cat] = max(cat_scores.get(primary_cat, 0.0), float(max(cat_scores.values())))
            is_support = False
        elif (
            _is_drawer_cat(primary_cat)
            and not _is_handle_cat(primary_cat)
            and (
                float(size[2]) >= 0.38
                or float(max(size[0], size[1])) >= 0.85
                or float(z_lo) >= 0.96
                or float(centre[2]) >= 1.12
                or (float(min(size[0], size[1])) >= 0.24 and float(z_hi) >= 1.00)
                or (float(size[2]) < 0.045 and float(min(size[0], size[1])) >= 0.18)
            )
        ):
            if float(size[2]) < 0.045 and float(min(size[0], size[1])) >= 0.18:
                primary_cat = "counter"
            else:
                primary_cat = "cabinet_door" if float(size[2]) >= 0.38 else "cabinet"
            cat_scores[primary_cat] = max(cat_scores.get(primary_cat, 0.0), float(max(cat_scores.values())))
            is_support = primary_cat in _SUPPORT_CATS

        # Concave container interior / rim estimate purely from point cloud
        interior_z: float | None = None
        rim_z: float | None = None
        if not is_support and float(size[0]) >= 0.06 and float(size[1]) >= 0.06 and len(pts) >= 18:
            c, s = math.cos(yaw), math.sin(yaw)
            rel = pts[:, :2] - centre[:2]
            lx = rel[:, 0] * c + rel[:, 1] * s
            ly = -rel[:, 0] * s + rel[:, 1] * c
            inner = (np.abs(lx) <= 0.25 * size[0]) & (np.abs(ly) <= 0.25 * size[1])
            outer = ~inner
            if int(inner.sum()) >= 4 and int(outer.sum()) >= 6:
                in_z = float(np.percentile(pts[inner, 2], 20))
                out_z = float(np.percentile(pts[outer, 2], 95))
                if out_z - in_z >= 0.015:
                    interior_z = in_z
                    rim_z = max(z_hi, out_z)
            elif int(inner.sum()) < 4 and int(outer.sum()) >= 10 and (
                primary_cat in _CONTAINER_CATS or float(size[2]) >= 0.025
            ):
                rim_z = max(z_hi, float(np.percentile(pts[outer, 2], 95)))
                interior_z = z_lo

        # Affordances
        aff: list[str] = []
        if primary_cat in _OPENABLE_CATS:
            aff = ["pullable", "support-surface", "container"]
            if primary_cat in _PRESSABLE_CATS:
                aff.append("pressable")
        elif primary_cat in _PURE_PRESSABLE_CATS:
            aff = ["pressable"]
        elif primary_cat == "panel":
            aff = []
        elif is_support:
            aff = ["support-surface"]
        elif primary_cat in _CONTAINER_CATS or interior_z is not None:
            aff = ["graspable", "support-surface", "container"]
        else:
            aff = ["graspable", "support-surface"]

        # Strip <=2% distant XY background-bleed fringe points on non-furniture objects before sampling
        if not is_support and trim > 0.0 and len(pts) > 35:
            c_b, s_b = math.cos(yaw), math.sin(yaw)
            rel_b = pts[:, :2] - centre[:2]
            lx_b = rel_b[:, 0] * c_b + rel_b[:, 1] * s_b
            ly_b = -rel_b[:, 0] * s_b + rel_b[:, 1] * c_b
            in_b = (np.abs(lx_b) <= 0.5 * float(size[0]) + 0.025) & (np.abs(ly_b) <= 0.5 * float(size[1]) + 0.025)
            if int(in_b.sum()) >= max(18, int(0.85 * len(pts))):
                pts = pts[in_b]

        # Sample points for compact storage & face inspection / collisions
        if len(pts) > 400:
            step = max(1, len(pts) // 400)
            pts_sample = pts[::step][:400].copy()
        else:
            pts_sample = pts.copy()

        total_sc = sum(cat_scores.values()) or 1.0
        cat_probs = {k: round(v / total_sc, 4) for k, v in sorted(cat_scores.items(), key=lambda kv: -kv[1])}
        sigma = round(0.004 + 0.006 * rng, 4)
        return {
            "category": primary_cat,
            "categories": cat_probs,
            "confidence": float(cat_scores[primary_cat]),
            "prompts": list(prompt_scores.keys()),
            "prompt_scores": dict(prompt_scores),
            "sam_prompt_scores": dict(prompt_scores) if from_sam else {},
            "center": np.asarray(centre, float),
            "size": np.asarray(size, float),
            "yaw": float(yaw),
            "top_z": float(z_hi),
            "bottom_z": float(z_lo),
            "interior_z": interior_z,
            "rim_z": rim_z,
            "color": _color_name(col, invalid_frac),
            "affordances": aff,
            "range": rng,
            "camera": cam_id,
            "uncertainty_m": sigma,
            "points": pts_sample,
        }

    def _merge_camera_detections(
        self,
        dets: list[tuple[str, float, np.ndarray]],
        vocab: dict[str, str],
        merge_iou: float = DEFAULT_MERGE_IOU,
        depth: np.ndarray | None = None,
    ) -> list[tuple[dict[str, float], np.ndarray]]:
        """Deduplicate same-surface prompts while retaining distinct RGB-D surfaces."""
        _EXPLICIT_COLORS = frozenset({
            "red", "green", "blue", "yellow", "orange", "purple", "pink",
            "white", "black", "brown", "cyan", "magenta", "silver", "gold",
        })

        def _prompt_colors(text: str) -> set[str]:
            return {tok for tok in _tokens(text) if tok in _EXPLICIT_COLORS}

        ordered = sorted(dets, key=lambda d: float(d[1]), reverse=True)
        clusters: list[tuple[dict[str, float], np.ndarray, int]] = []

        def median_depth(mask: np.ndarray) -> float | None:
            if depth is None or depth.shape[:2] != mask.shape[:2]:
                return None
            values = np.asarray(depth)[mask]
            values = values[np.isfinite(values) & (values > 0.05) & (values < 8.0)]
            return float(np.median(values)) if len(values) >= 6 else None

        for p_txt, sc, mask in ordered:
            area = int(mask.sum())
            if area < 6:
                continue
            cat = _prompt_to_category(p_txt, vocab)
            is_sup = cat in _SUPPORT_CATS
            p_cols = _prompt_colors(p_txt)
            matched_idx = None
            work_mask = mask
            for idx, (c_prompts, c_mask, c_area) in enumerate(clusters):
                c_cats = {_prompt_to_category(k, vocab) for k in c_prompts}
                c_is_sup = bool(c_cats & _SUPPORT_CATS)
                if is_sup != c_is_sup:
                    continue
                inter = int(np.logical_and(work_mask, c_mask).sum())
                if inter == 0:
                    continue
                union = int(work_mask.sum()) + c_area - inter
                iou = inter / max(union, 1)
                contain = inter / max(min(int(work_mask.sum()), c_area), 1)
                d_new, d_existing = median_depth(work_mask), median_depth(c_mask)
                if d_new is not None and d_existing is not None and abs(d_new - d_existing) >= 0.07:
                    continue
                c_cols: set[str] = set()
                for ck in c_prompts:
                    c_cols |= _prompt_colors(ck)
                # Keep overlapping distinct-color foreground objects separate (e.g. floating target in front of cube)
                if p_cols and c_cols and not (p_cols & c_cols) and iou < 0.85:
                    stripped = np.logical_and(work_mask, ~c_mask)
                    if int(stripped.sum()) >= 6:
                        work_mask = stripped
                    continue
                # Merge duplicate labels on the same object; keep disjoint parts apart
                if iou >= merge_iou or (contain >= 0.80 and max(int(work_mask.sum()), c_area) <= 2.2 * min(int(work_mask.sum()), c_area)):
                    matched_idx = idx
                    break
            if matched_idx is None:
                w_area = int(work_mask.sum())
                if w_area >= 6:
                    clusters.append(({p_txt: float(sc)}, work_mask, w_area))
            else:
                c_prompts, c_mask, _ = clusters[matched_idx]
                c_prompts[p_txt] = max(c_prompts.get(p_txt, 0.0), float(sc))
                merged_m = np.logical_or(c_mask, work_mask)
                clusters[matched_idx] = (c_prompts, merged_m, int(merged_m.sum()))
        return [(p, m) for p, m, _ in clusters]

    @staticmethod
    def _is_broad_slab_size(size: np.ndarray) -> bool:
        return float(size[2]) <= 0.05 and float(max(size[0], size[1])) >= 0.55 and float(min(size[0], size[1])) >= 0.30

    def _same_support_surface(
        self,
        rec: dict,
        ex_cat: str,
        ex_center: np.ndarray,
        ex_size: np.ndarray,
        ex_yaw: float,
        ex_top_z: float,
    ) -> bool:
        """True when ``rec`` and an existing track represent the same horizontal tabletop/furniture surface."""
        rec_cat = str(rec["category"])
        rec_sz = rec["size"]
        rec_sup = rec_cat in _SUPPORT_CATS or self._is_broad_slab_size(rec_sz)
        ex_sup = ex_cat in _SUPPORT_CATS or self._is_broad_slab_size(ex_size)
        if not (rec_sup and ex_sup):
            return False
        if not (_cat_matches_any(ex_cat, _TABLETOP_SUPPORT_CATS) or _cat_matches_any(rec_cat, _TABLETOP_SUPPORT_CATS)):
            return False
        if abs(float(rec["top_z"]) - float(ex_top_z)) > 0.035:
            return False
        max_span = min(float(max(rec_sz[0], rec_sz[1])), float(max(ex_size[0], ex_size[1])))
        if max_span < 0.45:
            return False
        dx = float(rec["center"][0]) - float(ex_center[0])
        dy = float(rec["center"][1]) - float(ex_center[1])
        if math.hypot(dx, dy) <= 0.30:
            return True
        return not self._point_clears_obb_2d(
            float(rec["center"][0]), float(rec["center"][1]), 0.06,
            float(ex_center[0]), float(ex_center[1]),
            max(0.05, 0.5 * float(ex_size[0])), max(0.05, 0.5 * float(ex_size[1])), float(ex_yaw),
        )

    def _update_relations(self) -> None:
        objs = list(self.objects.values())
        for obj in objs:
            if obj.id == self.held_id:
                obj.on = None
                continue
            valid_sups: list[_TrackedObject] = []
            obj_area = float(obj.size[0] * obj.size[1])
            obj_is_broad_sup = _cat_matches_any(obj.category, _TABLETOP_SUPPORT_CATS) and obj_area >= 0.35
            for cand in objs:
                if cand.id == obj.id or cand.id == self.held_id:
                    continue
                bot_tol = 0.010 if _cat_matches_any(cand.category, _TABLETOP_SUPPORT_CATS) else 0.002
                if float(cand.bottom_z) > float(obj.bottom_z) + bot_tol:
                    continue
                cand_area = float(cand.size[0] * cand.size[1])
                if obj_is_broad_sup and (not _cat_matches_any(cand.category, _SUPPORT_CATS) or float(cand.bottom_z) >= float(obj.bottom_z) - 0.03):
                    continue
                if _is_container_obj(cand) and not _is_container_obj(obj) and obj_area > cand_area * 1.15:
                    continue
                if cand.category not in _SUPPORT_CATS and cand_area < obj_area * 0.75:
                    continue
                c, s = math.cos(cand.yaw), math.sin(cand.yaw)
                rel = obj.center[:2] - cand.center[:2]
                lx = rel[0] * c + rel[1] * s
                ly = -rel[0] * s + rel[1] * c
                is_compact_cont = (
                    not _cat_matches_any(cand.category, _TABLETOP_SUPPORT_CATS)
                    and float(max(cand.size[0], cand.size[1])) <= 0.45
                )
                xy_pad = 0.015 if is_compact_cont else 0.04
                in_xy = abs(lx) <= cand.size[0] / 2.0 + xy_pad and abs(ly) <= cand.size[1] / 2.0 + xy_pad
                if in_xy and is_compact_cont:
                    aspect = float(max(cand.size[0], cand.size[1])) / max(float(min(cand.size[0], cand.size[1])), 1e-4)
                    if aspect <= 1.38:
                        in_xy = math.hypot(lx, ly) <= 0.5 * float(max(cand.size[0], cand.size[1])) + xy_pad
                if in_xy:
                    ref_top = cand.interior_z if (cand.interior_z is not None and obj.bottom_z < cand.top_z - 0.005) else cand.top_z
                    if ref_top - 0.08 <= obj.bottom_z <= ref_top + 0.08:
                        valid_sups.append(cand)
            if not valid_sups:
                obj.on = None
                continue
            max_top = max(float(c.top_z) for c in valid_sups)
            top_tier = [c for c in valid_sups if float(c.top_z) >= max_top - 0.035]
            best_sup = max(
                top_tier,
                key=lambda c: (
                    _is_container_obj(c) or not _cat_matches_any(c.category, _TABLETOP_SUPPORT_CATS) or max(float(c.size[0]), float(c.size[1])) <= 0.45,
                    -round(float(c.size[0] * c.size[1]), 3),
                    round(float(c.top_z), 3),
                ),
            )
            obj.on = best_sup.id

        # Break any residual support cycle at its lowest/broadest member so .on is a strict DAG.
        by_id = {o.id: o for o in objs}
        for obj in objs:
            seen: list[str] = []
            cur: _TrackedObject | None = obj
            while cur is not None and cur.on in by_id:
                if cur.id in seen:
                    cyc_ids = seen[seen.index(cur.id):]
                    root_id = min(
                        cyc_ids,
                        key=lambda oid: (round(float(by_id[oid].bottom_z), 3), -round(float(by_id[oid].size[0] * by_id[oid].size[1]), 3)),
                    )
                    by_id[root_id].on = None
                    break
                seen.append(cur.id)
                cur = by_id[cur.on]

    @staticmethod
    def _same_object_3d(
        rec: dict, ex_cat: str, ex_center: np.ndarray, ex_size: np.ndarray
    ) -> bool:
        """True when two detections have near-identical 3D box center & extents (even across support/non-support)."""
        rec_cat = str(rec["category"])
        if rec_cat in _STRUCTURAL_CATS or ex_cat in _STRUCTURAL_CATS:
            return False
        rec_broad_tab = _cat_matches_any(rec_cat, _TABLETOP_SUPPORT_CATS) and float(max(rec["size"][:2])) >= 0.45
        ex_broad_tab = _cat_matches_any(ex_cat, _TABLETOP_SUPPORT_CATS) and float(max(ex_size[:2])) >= 0.45
        if rec_broad_tab != ex_broad_tab:
            return False
        max_dim = max(float(rec["size"].max()), float(ex_size.max()))
        max_dist = 0.04 if max_dim < 0.25 else 0.045
        if float(np.linalg.norm(rec["center"] - ex_center)) > max_dist:
            return False
        for i in range(3):
            rs, es = float(rec["size"][i]), float(ex_size[i])
            if abs(rs - es) > 0.30 * max(rs, es, 0.03):
                return False
        return True

    @staticmethod
    def _is_cross_cam_distinct_compact(
        rec_cat: str,
        rec_size: np.ndarray,
        rec_cam: str,
        ex_cat: str,
        ex_size: np.ndarray,
        ex_cam: str,
        dist: float,
        is_top_cap: bool,
    ) -> bool:
        """True when a compact detection from a different/secondary camera is >4cm away from an existing track."""
        if is_top_cap or not rec_cam or not ex_cam or rec_cam == ex_cam:
            return False
        if rec_cat in _SUPPORT_CATS or ex_cat in _SUPPORT_CATS:
            return False
        if _cat_matches_any(ex_cat, _OPENABLE_CATS | _HINGED_DOOR_CATS):
            return False
        if max(float(rec_size.max()), float(ex_size.max())) >= 0.25:
            return False
        return dist > 0.04

    @staticmethod
    def _is_sliver_for_object(
        rec_cat: str,
        rec_center: np.ndarray,
        rec_size: np.ndarray,
        ex_cat: str,
        ex_center: np.ndarray,
        ex_size: np.ndarray,
    ) -> bool:
        """True when ``rec`` is a thin edge sliver or basket inner-wall strip belonging to ``ex``."""
        if (
            _cat_matches_any(rec_cat, _SUPPORT_CATS | _OPENABLE_CATS | _HANDLE_CATS | _PANEL_PART_CATS)
            or _cat_matches_any(ex_cat, _SUPPORT_CATS | _OPENABLE_CATS | _HANDLE_CATS)
        ):
            return False
        rx, ry, rz = float(rec_size[0]), float(rec_size[1]), float(rec_size[2])
        ex, ey, ez = float(ex_size[0]), float(ex_size[1]), float(ex_size[2])
        r_min_xy, e_min_xy, e_max_xy = min(rx, ry), min(ex, ey), max(ex, ey)
        dx = float(rec_center[0] - ex_center[0])
        dy = float(rec_center[1] - ex_center[1])
        dz = abs(float(rec_center[2] - ex_center[2]))
        if dz > 0.06:
            return False
        if r_min_xy <= 0.022 and rz >= 0.025 and e_min_xy >= 2.0 * r_min_xy and math.hypot(dx, dy) <= 0.042:
            return True
        if (
            _cat_matches_any(ex_cat, _CONTAINER_CATS)
            and e_max_xy >= 0.13
            and e_min_xy >= 0.11
            and ez >= 0.08
            and r_min_xy <= 0.035
            and abs(dx) <= 0.5 * ex + 0.025
            and abs(dy) <= 0.5 * ey + 0.025
        ):
            return True
        return False

    @staticmethod
    def _is_subfragment_of(
        rec_cat: str,
        rec_center: np.ndarray,
        rec_size: np.ndarray,
        ex_cat: str,
        ex_center: np.ndarray,
        ex_size: np.ndarray,
    ) -> bool:
        """True when a compact detection sits inside a larger co-elevated sibling (partial-mask fragment)."""
        if (
            _cat_matches_any(rec_cat, _SUPPORT_CATS | _OPENABLE_CATS | _HANDLE_CATS | _PANEL_PART_CATS)
            or _cat_matches_any(ex_cat, _SUPPORT_CATS | _OPENABLE_CATS | _HANDLE_CATS)
        ):
            return False
        rx, ry, rz = float(rec_size[0]), float(rec_size[1]), float(rec_size[2])
        ex, ey, ez = float(ex_size[0]), float(ex_size[1]), float(ex_size[2])
        if max(rx, ry) >= 0.14 or max(ex, ey) >= 0.14:
            return False
        if math.hypot(float(rec_center[0] - ex_center[0]), float(rec_center[1] - ex_center[1])) > 0.036:
            return False
        r_lo, r_hi = float(rec_center[2]) - 0.5 * rz, float(rec_center[2]) + 0.5 * rz
        e_lo, e_hi = float(ex_center[2]) - 0.5 * ez, float(ex_center[2]) + 0.5 * ez
        if min(r_hi, e_hi) - max(r_lo, e_lo) < 0.030:
            return False
        vol_r = max(1e-7, rx * ry * rz)
        vol_e = max(1e-7, ex * ey * ez)
        return vol_e >= 1.15 * vol_r

    @staticmethod
    def _is_top_cap_of(
        rec: dict,
        ex_cat: str,
        ex_center: np.ndarray,
        ex_size: np.ndarray,
        ex_bottom_z: float,
        ex_top_z: float,
    ) -> bool:
        """True when a flat top-down cap/lid observation sits atop a taller standing object."""
        if (
            _cat_matches_any(str(rec["category"]), _SUPPORT_CATS | _OPENABLE_CATS | _HANDLE_CATS)
            or _cat_matches_any(ex_cat, _SUPPORT_CATS | _OPENABLE_CATS | _HANDLE_CATS)
        ):
            return False
        if float(ex_size[2]) < 0.065 or float(rec["size"][2]) >= 0.45 * float(ex_size[2]):
            return False
        if float(rec["bottom_z"]) < float(ex_bottom_z) + 0.030:
            return False
        if abs(float(rec["top_z"]) - float(ex_top_z)) > 0.030:
            return False
        return math.hypot(float(rec["center"][0] - ex_center[0]), float(rec["center"][1] - ex_center[1])) <= 0.065

    @staticmethod
    def _merge_rec_into_obj(rec: dict, target: _TrackedObject) -> None:
        """Fold prompt/category/bbox observations from a duplicate or sliver into ``target``."""
        for p, sc in rec["prompt_scores"].items():
            target.prompt_scores[p] = max(target.prompt_scores.get(p, 0.0), sc)
        for p, sc in rec.get("sam_prompt_scores", {}).items():
            target.sam_prompt_scores[p] = max(target.sam_prompt_scores.get(p, 0.0), sc)
        for p in rec["prompts"]:
            if p not in target.prompts:
                target.prompts.append(p)
        for cat, prob in rec["categories"].items():
            target.categories[cat] = max(target.categories.get(cat, 0.0), prob)
        if rec.get("cam_bboxes"):
            target.cam_bboxes.update(rec["cam_bboxes"])

    def _fuse_frame_instances(
        self, records: list[dict], stamp: float, *, held_pos: np.ndarray | None = None
    ) -> list[_TrackedObject]:
        """Deduplicate cross-camera detections of the SAME instant and promote immediately to ``self.objects``."""
        # Cross-camera merge first: prioritize supports/thick/larger objects over thin slivers
        deduped: list[dict] = []
        ordered_recs = sorted(
            records,
            key=lambda r: (
                r["category"] in _SUPPORT_CATS or float(r["size"][2]) >= 0.20,
                min(float(r["size"][0]), float(r["size"][1])) > 0.022,
                float(r["size"][0]) * float(r["size"][1]) * float(r["size"][2]),
                float(r["confidence"]),
            ),
            reverse=True,
        )
        for rec in ordered_recs:
            is_sup = rec["category"] in _SUPPORT_CATS
            match_rec = None
            for existing in deduped:
                if self._same_support_surface(
                    rec, existing["category"], existing["center"], existing["size"], existing["yaw"], existing["top_z"]
                ):
                    match_rec = existing
                    break
                same_3d = self._same_object_3d(rec, existing["category"], existing["center"], existing["size"])
                is_sliver = self._is_sliver_for_object(
                    rec["category"], rec["center"], rec["size"],
                    existing["category"], existing["center"], existing["size"],
                )
                is_subfrag = self._is_subfragment_of(
                    rec["category"], rec["center"], rec["size"],
                    existing["category"], existing["center"], existing["size"],
                )
                is_top_cap = self._is_top_cap_of(
                    rec, existing["category"], existing["center"], existing["size"],
                    existing["bottom_z"], existing["top_z"],
                )
                if not same_3d and not is_sliver and not is_subfrag and not is_top_cap and is_sup != (existing["category"] in _SUPPORT_CATS):
                    continue
                dist = float(np.linalg.norm(rec["center"] - existing["center"]))
                if self._is_cross_cam_distinct_compact(
                    rec["category"], rec["size"], str(rec.get("camera", "")),
                    existing["category"], existing["size"], str(existing.get("camera", "")),
                    dist, is_top_cap,
                ):
                    continue
                tiny = max(float(rec["size"].max()), float(existing["size"].max())) < 0.06
                gate = 0.25 if is_sup else (0.025 if tiny else 0.055)
                if same_3d or is_sliver or is_subfrag or is_top_cap or (dist <= gate and (rec["category"] == existing["category"] or dist <= 0.025)):
                    match_rec = existing
                    break
            if match_rec is None:
                deduped.append(rec)
            else:
                for p, sc in rec["prompt_scores"].items():
                    match_rec["prompt_scores"][p] = max(match_rec["prompt_scores"].get(p, 0.0), sc)
                if rec.get("sam_prompt_scores"):
                    sam_scores = match_rec.setdefault("sam_prompt_scores", {})
                    for p, sc in rec["sam_prompt_scores"].items():
                        sam_scores[p] = max(sam_scores.get(p, 0.0), sc)
                for p in rec["prompts"]:
                    if p not in match_rec["prompts"]:
                        match_rec["prompts"].append(p)
                if rec.get("cam_bboxes"):
                    match_rec.setdefault("cam_bboxes", {}).update(rec["cam_bboxes"])
                rec_thin_sliver = (
                    self._is_sliver_for_object(
                        rec["category"], rec["center"], rec["size"],
                        match_rec["category"], match_rec["center"], match_rec["size"],
                    )
                    or self._is_subfragment_of(
                        rec["category"], rec["center"], rec["size"],
                        match_rec["category"], match_rec["center"], match_rec["size"],
                    )
                    or self._is_top_cap_of(
                        rec, match_rec["category"], match_rec["center"], match_rec["size"],
                        match_rec["bottom_z"], match_rec["top_z"],
                    )
                )
                match_full_h = float(match_rec["size"][2]) >= 0.20
                rec_thin_slab = match_full_h and float(rec["size"][2]) < 0.72 * float(match_rec["size"][2])
                if (not rec_thin_sliver) and (not rec_thin_slab) and len(rec["points"]) > len(match_rec["points"]):
                    match_rec["center"] = rec["center"]
                    match_rec["size"] = rec["size"]
                    match_rec["yaw"] = rec["yaw"]
                    match_rec["top_z"] = rec["top_z"]
                    match_rec["bottom_z"] = rec["bottom_z"]
                    if rec["interior_z"] is not None:
                        match_rec["interior_z"] = rec["interior_z"]
                        match_rec["rim_z"] = rec["rim_z"]
                if (not rec_thin_sliver) and rec["confidence"] > match_rec["confidence"] and (
                    rec["category"] in _SUPPORT_CATS or match_rec["category"] not in _SUPPORT_CATS
                ):
                    match_rec["category"] = rec["category"]
                    match_rec["confidence"] = rec["confidence"]

        with self._lock:
            matched_ids: set[str] = set()
            updated: list[_TrackedObject] = []
            unmatched_recs: list[dict] = []
            rec_matches: list[tuple[dict, _TrackedObject | None]] = []
            for rec in deduped:
                # Pass 1: standard nearest-3D association so stationary tracks never get stolen.
                best_obj: _TrackedObject | None = None
                best_score = math.inf
                is_sup = rec["category"] in _SUPPORT_CATS
                rec_tiny = float(rec["size"].max()) < 0.06
                base_gate = 0.25 if is_sup else 0.09
                for oid, obj in self.objects.items():
                    if oid in matched_ids or oid == self.held_id:
                        continue
                    same_sup_surface = self._same_support_surface(
                        rec, obj.category, obj.center, obj.size, obj.yaw, obj.top_z
                    )
                    if not same_sup_surface:
                        both_large_furn = (
                            float(max(rec["size"][0], rec["size"][1])) >= 0.40
                            and float(rec["size"][2]) >= 0.30
                            and float(max(obj.size[0], obj.size[1])) >= 0.40
                            and float(obj.size[2]) >= 0.30
                        )
                        same_3d = self._same_object_3d(rec, obj.category, obj.center, obj.size)
                        is_top_cap = self._is_top_cap_of(
                            rec, obj.category, obj.center, obj.size, obj.bottom_z, obj.top_z,
                        )
                        if (is_sup != (obj.category in _SUPPORT_CATS)) and not (both_large_furn or same_3d):
                            continue
                        gate = 0.025 if (not is_sup and not is_top_cap and (rec_tiny or float(obj.size.max()) < 0.06)) else base_gate
                        d = (
                            math.hypot(float(rec["center"][0] - obj.center[0]), float(rec["center"][1] - obj.center[1]))
                            if is_top_cap
                            else float(np.linalg.norm(rec["center"] - obj.center))
                        )
                        if self._is_cross_cam_distinct_compact(
                            rec["category"], rec["size"], str(rec.get("camera", "")),
                            obj.category, obj.size, obj.camera, d, is_top_cap,
                        ):
                            continue
                        if (
                            not is_sup
                            and not is_top_cap
                            and not _is_articulated_openable(obj)
                            and max(float(rec["size"].max()), float(obj.size.max())) < 0.16
                        ):
                            gate = min(gate, 0.04)
                        if d > (0.18 if (both_large_furn or same_3d) else gate):
                            continue
                    else:
                        d = float(math.hypot(float(rec["center"][0] - obj.center[0]), float(rec["center"][1] - obj.center[1]))) - 0.12
                    same_cat = (obj.category == rec["category"]
                                or obj.category in rec["categories"]
                                or rec["category"] in obj.categories)
                    cost = d - (0.04 if same_cat else 0.0)
                    if cost < best_score:
                        best_score = cost
                        best_obj = obj
                if best_obj is not None:
                    matched_ids.add(best_obj.id)
                    rec_matches.append((rec, best_obj))
                else:
                    unmatched_recs.append(rec)

            # Pass 2: allow an articulated active motion target (open/close up to 0.45m),
            # a recently placed object (up to 0.20m), or an unmatched same-elevation drawer track (up to 0.22m),
            # to re-associate cleanly without spawning duplicates.
            active_tid = self._active_motion_tid
            active_rebound = False
            rp_info = self._recent_placed
            rp_tid: str | None = None
            pass2_cands: list[tuple[str, float, float]] = []
            if active_tid and active_tid in self.objects and active_tid not in matched_ids and active_tid != self.held_id:
                pass2_cands.append((active_tid, 0.45, 0.14))
            if (
                rp_info is not None
                and abs(stamp - rp_info[1]) <= 5.0
                and rp_info[0] in self.objects
                and rp_info[0] not in matched_ids
                and rp_info[0] != self.held_id
                and rp_info[0] != active_tid
            ):
                rp_tid = rp_info[0]
                pass2_cands.append((rp_tid, 0.20, 0.10))
            for oid, obj in self.objects.items():
                if oid in matched_ids or oid == self.held_id or oid == active_tid or oid == rp_tid:
                    continue
                if _is_drawer_cat(obj.category) and not _is_handle_cat(obj.category):
                    pass2_cands.append((oid, 0.28, 0.045))
            for cand_tid, max_d, max_dz in pass2_cands:
                act_obj = self.objects[cand_tid]
                ref_pos = rp_info[2] if (cand_tid == rp_tid and rp_info is not None) else act_obj.center
                best_idx = -1
                best_d = max_d
                for idx, rec in enumerate(unmatched_recs):
                    is_active_door = (
                        cand_tid == active_tid
                        and act_obj.category in _HINGED_DOOR_CATS
                        and (rec["category"] in _HINGED_DOOR_CATS or rec["category"] == "cabinet")
                    )
                    if (rec["category"] in _SUPPORT_CATS) != (act_obj.category in _SUPPORT_CATS) and not is_active_door:
                        continue
                    same_cat = (
                        is_active_door
                        or act_obj.category == rec["category"]
                        or act_obj.category in rec["categories"]
                        or rec["category"] in act_obj.categories
                        or (cand_tid == rp_tid and _is_container_obj(act_obj) == (rec["category"] in _CONTAINER_CATS))
                    )
                    if not same_cat:
                        continue
                    if abs(float(rec["center"][2]) - float(ref_pos[2])) > max_dz:
                        continue
                    d = float(np.linalg.norm(rec["center"] - ref_pos))
                    if d <= best_d:
                        best_d = d
                        best_idx = idx
                if best_idx >= 0:
                    matched_ids.add(cand_tid)
                    rec_matches.append((unmatched_recs.pop(best_idx), act_obj))
                    if cand_tid == active_tid:
                        active_rebound = True
                    if cand_tid == rp_tid:
                        self._recent_placed = None
            for rec in unmatched_recs:
                rec_matches.append((rec, None))

            held_obj_cur = self.objects.get(self.held_id) if self.held_id else None
            held_guard_r = max(0.11, 0.5 * float(max(held_obj_cur.size[:2])) + 0.045) if held_obj_cur is not None else 0.11
            for rec, best_obj in rec_matches:
                if best_obj is None:
                    if (
                        self.held_id is not None
                        and held_pos is not None
                        and rec["category"] not in _SUPPORT_CATS
                        and float(np.linalg.norm(rec["center"] - held_pos)) <= held_guard_r
                    ):
                        continue
                    if any(
                        o.id != self.held_id
                        and self._same_support_surface(rec, o.category, o.center, o.size, o.yaw, o.top_z)
                        for o in self.objects.values()
                    ):
                        continue
                    dup_obj = next(
                        (
                            o for o in self.objects.values()
                            if o.id != self.held_id
                            and not self._is_cross_cam_distinct_compact(
                                rec["category"], rec["size"], str(rec.get("camera", "")),
                                o.category, o.size, o.camera,
                                float(np.linalg.norm(rec["center"] - o.center)),
                                self._is_top_cap_of(
                                    rec, o.category, o.center, o.size, o.bottom_z, o.top_z,
                                ),
                            )
                            and (
                                self._same_object_3d(rec, o.category, o.center, o.size)
                                or self._is_sliver_for_object(
                                    rec["category"], rec["center"], rec["size"],
                                    o.category, o.center, o.size,
                                )
                                or self._is_subfragment_of(
                                    rec["category"], rec["center"], rec["size"],
                                    o.category, o.center, o.size,
                                )
                                or self._is_top_cap_of(
                                    rec, o.category, o.center, o.size, o.bottom_z, o.top_z,
                                )
                            )
                        ),
                        None,
                    )
                    if dup_obj is not None:
                        self._merge_rec_into_obj(rec, dup_obj)
                        continue
                    if (
                        self._evicted_robot_centers
                        and rec["category"] not in _SUPPORT_CATS
                        and float(max(rec["size"][0], rec["size"][1])) <= 0.14
                        and any(float(np.linalg.norm(rec["center"] - rc)) <= 0.055 for rc in self._evicted_robot_centers)
                        and self._is_near_robot_body(rec["center"])
                    ):
                        continue
                    eid = f"e:{next(self._next_eid)}"
                    obj = _TrackedObject(
                        id=eid,
                        category=rec["category"],
                        categories=dict(rec["categories"]),
                        prompts=list(rec["prompts"]),
                        prompt_scores=dict(rec["prompt_scores"]),
                        sam_prompt_scores=dict(rec.get("sam_prompt_scores", {})),
                        center=rec["center"].copy(),
                        size=rec["size"].copy(),
                        yaw=rec["yaw"],
                        top_z=rec["top_z"],
                        bottom_z=rec["bottom_z"],
                        interior_z=rec["interior_z"],
                        rim_z=rec["rim_z"],
                        color=rec["color"],
                        affordances=list(rec["affordances"]),
                        confidence=rec["confidence"],
                        uncertainty_m=rec["uncertainty_m"],
                        last_seen=stamp,
                        camera=rec["camera"],
                        points=rec["points"],
                        cam_bboxes=dict(rec.get("cam_bboxes") or {}),
                    )
                    self.objects[eid] = obj
                    matched_ids.add(eid)
                    updated.append(obj)
                else:
                    matched_ids.add(best_obj.id)
                    moved_dist = float(np.linalg.norm(rec["center"] - best_obj.center))
                    prev_max_sz = max(float(best_obj.size.max()), 1e-4)
                    size_ratio = abs(float(rec["size"].max()) - prev_max_sz) / prev_max_sz
                    is_broad_furniture = (
                        _cat_matches_any(best_obj.category, _TABLETOP_SUPPORT_CATS)
                        and float(max(best_obj.size[0], best_obj.size[1])) >= 0.65
                    )
                    prev_area = max(float(best_obj.size[0] * best_obj.size[1]), 1e-4)
                    rec_area = float(rec["size"][0] * rec["size"][1])
                    prev_major = max(float(best_obj.size[0]), float(best_obj.size[1]), 1e-4)
                    prev_minor = max(min(float(best_obj.size[0]), float(best_obj.size[1])), 1e-4)
                    rec_major = max(float(rec["size"][0]), float(rec["size"][1]))
                    rec_minor = min(float(rec["size"][0]), float(rec["size"][1]))
                    dyaw = abs(wrap_angle(float(rec["yaw"]) - float(best_obj.yaw)))
                    preserve_occluded_support = (
                        best_obj.id != self.held_id
                        and not is_broad_furniture
                        and not _cat_matches_any(best_obj.category, _OPENABLE_CATS)
                        and prev_area >= 0.006
                        and (_cat_matches_any(best_obj.category, _TABLETOP_SUPPORT_CATS) or _is_container_obj(best_obj))
                        and (
                            (self.held_id is not None and (rec_area < 0.90 * prev_area or rec_minor < 0.90 * prev_minor) and moved_dist <= 0.10)
                            or (
                                _is_container_obj(best_obj)
                                and prev_area >= 0.008
                                and moved_dist <= 0.06
                                and (rec_area < 0.82 * prev_area or min(rec_major / prev_major, rec_minor / prev_minor) < 0.82)
                            )
                            or (
                                moved_dist <= 0.08
                                and (rec_area < 0.68 * prev_area or min(rec_major / prev_major, rec_minor / prev_minor) < 0.72)
                            )
                        )
                    )
                    preserve_furniture_box = preserve_occluded_support or (is_broad_furniture and (
                        (float(best_obj.size[2]) >= 0.20 and float(rec["size"][2]) < 0.82 * float(best_obj.size[2]))
                        or (_is_shelf_cat(best_obj.category) and float(best_obj.size[2]) <= 0.12 and float(rec["size"][2]) >= 0.22)
                        or rec_major < 0.88 * prev_major
                        or rec_minor < 0.88 * prev_minor
                        or rec_area < 0.82 * prev_area
                        or (rec_area > 1.15 * prev_area and dyaw > 0.14)
                        or rec["category"] not in _SUPPORT_CATS
                    ))
                    preserve_active_door = (
                        best_obj.id == active_tid
                        and best_obj.category in _HINGED_DOOR_CATS
                        and prev_major <= 0.58
                        and rec_major >= 1.50 * prev_major
                        and rec_major >= 0.62
                    )
                    keep_box = preserve_furniture_box or preserve_active_door
                    # When a standing object is seen only as a top-down lid/cap (e.g. close wrist view),
                    # update XY cleanly while preserving lower body height so grasp Z remains on the torso.
                    preserve_standing_height = (
                        not keep_box
                        and best_obj.id != self.held_id
                        and self._is_top_cap_of(
                            rec, best_obj.category, best_obj.center, best_obj.size,
                            best_obj.bottom_z, best_obj.top_z,
                        )
                    )
                    if preserve_standing_height:
                        dx_xy = float(rec["center"][0] - best_obj.center[0])
                        dy_xy = float(rec["center"][1] - best_obj.center[1])
                        prev_pts = best_obj.points
                        rec_pts = rec["points"]
                        if prev_pts is not None and len(prev_pts) > 0:
                            body_pts = prev_pts[prev_pts[:, 2] < float(rec["bottom_z"]) - 0.005].copy()
                            if len(body_pts) > 0:
                                body_pts[:, 0] += dx_xy
                                body_pts[:, 1] += dy_xy
                                comb_pts = np.vstack([body_pts, rec_pts]) if len(rec_pts) > 0 else body_pts
                            else:
                                comb_pts = rec_pts
                        else:
                            comb_pts = rec_pts
                        if len(comb_pts) > 400:
                            comb_pts = comb_pts[np.linspace(0, len(comb_pts) - 1, 400, dtype=int)]
                        new_top = max(float(best_obj.top_z), float(rec["top_z"]))
                        new_bot = float(best_obj.bottom_z)
                        best_obj.top_z = new_top
                        best_obj.center = np.array(
                            [float(rec["center"][0]), float(rec["center"][1]), 0.5 * (new_bot + new_top)],
                            dtype=float,
                        )
                        best_obj.size = np.array(
                            [
                                max(float(rec["size"][0]), float(best_obj.size[0])),
                                max(float(rec["size"][1]), float(best_obj.size[1])),
                                max(float(best_obj.size[2]), new_top - new_bot),
                            ],
                            dtype=float,
                        )
                        best_obj.yaw = rec["yaw"]
                        best_obj.points = comb_pts
                        best_obj.uncertainty_m = rec["uncertainty_m"]
                    elif not keep_box:
                        best_obj.center = rec["center"].copy()
                        best_obj.size = rec["size"].copy()
                        best_obj.yaw = rec["yaw"]
                        best_obj.top_z = rec["top_z"]
                        best_obj.bottom_z = rec["bottom_z"]
                        if rec["interior_z"] is not None:
                            best_obj.interior_z = rec["interior_z"]
                        if rec["rim_z"] is not None:
                            best_obj.rim_z = rec["rim_z"]
                        best_obj.points = rec["points"]
                        best_obj.uncertainty_m = rec["uncertainty_m"]
                    best_obj.color = rec["color"]
                    best_obj.observed_color = rec["color"]
                    best_obj.last_seen = stamp
                    best_obj.camera = rec["camera"]
                    if rec.get("cam_bboxes"):
                        best_obj.cam_bboxes.update(rec["cam_bboxes"])
                    for p, sc in rec["prompt_scores"].items():
                        best_obj.prompt_scores[p] = max(best_obj.prompt_scores.get(p, 0.0), sc)
                    for p, sc in rec.get("sam_prompt_scores", {}).items():
                        best_obj.sam_prompt_scores[p] = max(best_obj.sam_prompt_scores.get(p, 0.0), sc)
                    if not keep_box and moved_dist >= 0.05 and (
                        (
                            best_obj.category in GENERIC_AMBIGUOUS_CATEGORIES
                            and best_obj.vlm_label not in _HINGED_DOOR_CATS
                            and not _is_drawer_cat(best_obj.vlm_label or "")
                        )
                        or size_ratio > 0.65
                    ):
                        best_obj.vlm_verified = False
                    if best_obj.label is None and not keep_box:
                        if best_obj.vlm_verified and best_obj.vlm_label:
                            best_obj.category = best_obj.vlm_label
                            merged_cats = dict(rec["categories"])
                            previous_vlm_score = min(0.92, best_obj.categories.get(best_obj.vlm_label, 0.92))
                            merged_cats[best_obj.vlm_label] = max(merged_cats.get(best_obj.vlm_label, 0.0), previous_vlm_score)
                            if best_obj.vlm_label == "cabinet_shelf":
                                merged_cats["cabinet"] = max(merged_cats.get("cabinet", 0.0), 0.78)
                            best_obj.categories = merged_cats
                        elif not (
                            best_obj.category in _HINGED_DOOR_CATS
                            and not _is_valid_vlm_annotation(rec["category"], rec["category"], best_obj)
                        ):
                            best_obj.category = rec["category"]
                            best_obj.categories = dict(rec["categories"])
                        if (
                            not best_obj.vlm_verified
                            and _is_drawer_cat(best_obj.category)
                            and not _is_handle_cat(best_obj.category)
                            and float(best_obj.size[2]) >= 0.38
                        ):
                            best_obj.category = "cabinet_door"
                            best_obj.categories["cabinet_door"] = max(best_obj.categories.get("cabinet_door", 0.0), 0.75)
                        best_obj.confidence = max(best_obj.confidence, rec["confidence"])
                    for p in rec["prompts"]:
                        if p not in best_obj.prompts:
                            best_obj.prompts.append(p)
                    for a in rec["affordances"]:
                        if a not in best_obj.affordances:
                            best_obj.affordances.append(a)
                    updated.append(best_obj)
            self._update_relations()
            self.version += 1
            return updated

    @staticmethod
    def _project_world_point(
        pt: np.ndarray,
        cam_pose: dict,
        fovy_deg: float,
        width: int,
        height: int,
    ) -> tuple[float, float, float] | None:
        if width <= 0 or height <= 0 or fovy_deg <= 1e-3:
            return None
        rot = matrix_from_quat(cam_pose["q"])
        origin = np.asarray(cam_pose["p"], dtype=float)
        local = (np.asarray(pt, dtype=float) - origin) @ rot
        fwd = float(local[0])
        if not math.isfinite(fwd) or fwd <= 0.08:
            return None
        f = (float(height) / 2.0) / math.tan(math.radians(float(fovy_deg)) / 2.0)
        cx, cy = (float(width) - 1.0) / 2.0, (float(height) - 1.0) / 2.0
        u = cx - float(local[1]) * f / fwd
        v = cy - float(local[2]) * f / fwd
        return (u, v, fwd)

    @classmethod
    def _upright_rot_deg(
        cls,
        obj: _TrackedObject | None,
        cam_pose: dict,
        fovy_deg: float,
        width: int,
        height: int,
    ) -> int:
        """Return upright crop rotation (0/90/180/270 CCW) so world +Z stands upright in SoM tiles."""
        rot = matrix_from_quat(cam_pose["q"])
        up_z = float(rot[2, 2])
        right_z = float(-rot[2, 1])
        if abs(up_z) >= 0.45:
            return 0 if up_z > 0.0 else 180
        if abs(right_z) >= 0.45:
            return 90 if right_z > 0.0 else 270
        if obj is None or float(obj.size[2]) < 0.04:
            return 0
        c = np.asarray(obj.center, dtype=float)
        p_bot = cls._project_world_point(c - np.array([0.0, 0.0, 0.05]), cam_pose, fovy_deg, width, height)
        p_top = cls._project_world_point(c + np.array([0.0, 0.0, 0.05]), cam_pose, fovy_deg, width, height)
        if p_bot is None or p_top is None:
            return 0
        du, dv = p_top[0] - p_bot[0], p_top[1] - p_bot[1]
        if math.hypot(du, dv) < 0.8:
            return 0
        if -dv >= abs(du):
            return 0
        if du >= abs(dv):
            return 90
        if dv >= abs(du):
            return 180
        return 270

    @staticmethod
    def _box_inter_frac(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = float((ix1 - ix0) * (iy1 - iy0))
        area = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
        return inter / area

    def _is_depth_occluded(self, obj: _TrackedObject, cam_id: str, cam_pose: dict, fovy_deg: float) -> bool:
        rgbd = self._last_rgbd.get(cam_id)
        if not rgbd or rgbd.get("depth") is None:
            return False
        depth = rgbd["depth"]
        dh, dw = int(depth.shape[0]), int(depth.shape[1])
        pts = self._core_obb_points(obj)
        if pts is not None and len(pts) >= 4:
            samp = pts if len(pts) <= 24 else pts[np.linspace(0, len(pts) - 1, 24, dtype=int)]
        else:
            c = np.asarray(obj.center, float)
            dz = min(0.03, float(obj.size[2]) * 0.35)
            samp = np.array([c, c + [0.0, 0.0, dz], c - [0.0, 0.0, dz]], float)
        rot = matrix_from_quat(cam_pose["q"])
        origin = np.asarray(cam_pose["p"], dtype=float)
        local = (samp - origin) @ rot
        fwd = local[:, 0]
        f = (float(dh) / 2.0) / math.tan(math.radians(float(fovy_deg)) / 2.0)
        cx, cy = (float(dw) - 1.0) / 2.0, (float(dh) - 1.0) / 2.0
        u = np.rint(cx - local[:, 1] * f / np.maximum(fwd, 1e-4)).astype(int)
        v = np.rint(cy - local[:, 2] * f / np.maximum(fwd, 1e-4)).astype(int)
        in_img = np.isfinite(fwd) & (fwd > 0.08) & (u >= 0) & (u < dw) & (v >= 0) & (v < dh)
        if int(in_img.sum()) < 2:
            return False
        d_obs = depth[v[in_img], u[in_img]].astype(float)
        d_obj = fwd[in_img]
        valid = np.isfinite(d_obs) & (d_obs > 0.05) & (d_obs < 8.0)
        if int(valid.sum()) < 2:
            return False
        occluded_frac = float((d_obs[valid] < d_obj[valid] - 0.035).mean())
        return occluded_frac >= 0.55

    def _apply_vlm_grounding(
        self,
        cam_frames: dict[str, tuple[np.ndarray, dict, float]],
        promoted: list[_TrackedObject],
        requested_prompts: list[str],
        vocab: dict[str, str],
        *,
        threshold: float,
        allow_rescan: bool = True,
        deadline_t0: float | None = None,
        live_deadline: float | None = None,
        abort_on_stop: bool = False,
    ) -> list[_TrackedObject]:
        """Run cached Set-of-Mark VLM grounding on ambiguous/multi-object scenes."""
        self._check_stop(abort_on_stop)
        _check_live_observation_deadline(live_deadline)
        vlm_cfg = VlmConfig.from_env()
        if not vlm_cfg.enabled or not cam_frames:
            return []

        def _normalized_prompt(prompt: str) -> str:
            return _strip_adjective_modifiers(_canonicalize_vlm_category(_prompt_to_category(prompt, vocab)))

        requested_keys = [
            keys for prompt in requested_prompts if (keys := _specific_prompt_keys(prompt, vocab))
        ]
        specific_prompts = {}
        for prompt in requested_prompts:
            category = _normalized_prompt(prompt)
            if (
                category not in _GENERIC_VLM_LABELS | _ABSTRACT_DEST_PROMPTS
                and not _cat_matches_any(category, _VLM_FOCUS_EXCLUDED_CATS | {"basket", "rack"})
                and not _is_drawer_cat(category)
                and not _is_shelf_cat(category)
                and not _is_robot_part_vlm_label(category, category)
            ):
                specific_prompts[prompt] = category
        specific_categories = set(specific_prompts.values())
        # A live, targeted scan can spend the remaining budget on a focused second pass.
        adaptive_effort = live_deadline is not None and bool(requested_keys)
        if adaptive_effort:
            vlm_cfg = replace(vlm_cfg, reasoning_effort="none")
        landmark_categories = _CONTAINER_CATS | _SUPPORT_CATS | _OPENABLE_CATS | _PRESSABLE_CATS | {
            "appliance", "caddy", "carton",
        }
        bare_landmarks = {"table", "counter", "floor", "wall", "robot", "plate", "bowl", "basket"}
        landmark_prompts = {}
        if adaptive_effort:
            for prompt in requested_prompts:
                category = _prompt_to_category(prompt, {})
                if category in bare_landmarks or _is_robot_part_vlm_label(category, category):
                    continue
                if _cat_matches_any(category, landmark_categories) and (
                    "_" in category
                    or category not in _GENERIC_VLM_LABELS | _TABLETOP_SUPPORT_CATS
                ):
                    landmark_prompts[prompt] = set(_tokens(category))

        def _is_landmark_focus_candidate(obj: _TrackedObject) -> bool:
            category = "_".join(_tokens(obj.category))
            return (
                not _cat_matches_any(category, _STRUCTURAL_CATS | _BG_ARCHITECTURAL_CATS | _TABLETOP_SUPPORT_CATS)
                and not _is_robot_part_vlm_label(category, category)
            )

        def _is_focus_candidate(obj: _TrackedObject) -> bool:
            category = "_".join(_tokens(obj.category))
            return (
                "graspable" in obj.affordances
                and not _cat_matches_any(category, _VLM_FOCUS_EXCLUDED_CATS)
                and not _is_drawer_cat(category)
                and not _is_shelf_cat(category)
                and not _is_robot_part_vlm_label(category, category)
            )

        now_m = time.monotonic()
        vlm_t0 = now_m if deadline_t0 is None else float(deadline_t0)
        raw_budget = os.environ.get("STEWARD_STARTUP_VLM_BUDGET_S", "").strip()
        try:
            vlm_budget_s = max(5.0, float(raw_budget)) if raw_budget else 18.0
        except ValueError:
            vlm_budget_s = 18.0
        vlm_deadline = now_m + vlm_budget_s
        if deadline_t0 is not None:
            vlm_deadline = min(vlm_deadline, float(deadline_t0) + max(42.0, vlm_budget_s + 12.0))
        if live_deadline is not None:
            vlm_deadline = min(vlm_deadline, live_deadline)

        def _remaining_vlm_budget_s() -> float:
            return vlm_deadline - time.monotonic()

        def _has_observe_budget() -> bool:
            return _remaining_vlm_budget_s() >= (_LIVE_OPTIONAL_MIN_S if live_deadline is not None else 15.0)

        with self._lock:
            candidates = [
                o for o in (promoted or list(self.objects.values()))
                if o.category not in _STRUCTURAL_CATS
            ]
            cand_ids = {o.id for o in candidates}
            recent_objs = [
                o for o in self.objects.values()
                if o.category not in _STRUCTURAL_CATS
                and (o.id in cand_ids or abs(self.stamp - o.last_seen) <= 0.15)
            ]
            cand_summaries = [
                {
                    "id": o.id,
                    "category": o.category,
                    "prompts": list(o.prompts),
                    "vlmVerified": bool(o.vlm_verified),
                }
                for o in recent_objs
            ]
        if not candidates:
            return []

        def _vlm_prompt_score(obj_chk: _TrackedObject, prompt_q: str) -> float:
            sc = self._matches_category(obj_chk, prompt_q)
            q_toks_p = set(_tokens(prompt_q))
            q_cols_p = q_toks_p & _COLOR_MODIFIER_WORDS
            if q_cols_p:
                obj_col = str(obj_chk.color or "").strip().lower()
                obj_toks_p = {
                    t
                    for nm in (
                        obj_chk.category,
                        obj_chk.label or "",
                        obj_chk.vlm_label or "",
                        *obj_chk.categories.keys(),
                        *obj_chk.prompts,
                    )
                    for t in _tokens(nm)
                }
                if obj_col and obj_col not in ("unknown", "none", "gray", "grey"):
                    obj_toks_p.add(obj_col)
                if not (q_cols_p <= obj_toks_p):
                    return 0.0
            if not obj_chk.vlm_verified and len(q_toks_p) >= 2 and sc >= 0.45:
                obj_toks_all = {
                    t
                    for nm in (obj_chk.category, *obj_chk.prompts, *obj_chk.categories.keys())
                    for t in _tokens(nm)
                }
                if obj_chk.color and str(obj_chk.color).lower() not in ("unknown", "none", "gray", "grey"):
                    obj_toks_all.add(str(obj_chk.color).lower())
                if not (q_toks_p <= obj_toks_all):
                    return min(sc, 0.35)
            return sc

        if not (
            (not allow_rescan and any(not o.vlm_verified for o in candidates))
            or (landmark_prompts and any(
                not o.vlm_verified and _is_landmark_focus_candidate(o) for o in candidates
            ))
            or (allow_rescan and adaptive_effort and specific_prompts
                and sum(_is_focus_candidate(o) for o in recent_objs) >= 2)
            or should_trigger_vlm(
                cand_summaries,
                requested_prompts,
                match_fn=lambda od, p: _vlm_prompt_score(self.objects[od["id"]], p) if od["id"] in self.objects else 0.0,
                cfg=vlm_cfg,
            )
        ):
            return []

        # Collect per-camera visible boxes so multi-object (>12) & multi-view scenes get full coverage
        cam_views: list[tuple[tuple[bool, int, int, int, int], str, np.ndarray, list[tuple[_TrackedObject, tuple[int, int, int, int]]]]] = []
        for cid, (rgb_c, pose_c, fovy_c) in cam_frames.items():
            h, w = int(rgb_c.shape[0]), int(rgb_c.shape[1])
            img_area = max(1, h * w)
            is_wrist = any(tok in cid.lower() for tok in ("hand", "wrist", "grip"))
            visible_pairs: list[tuple[_TrackedObject, tuple[int, int, int, int]]] = []
            fg_count = 0
            fg_px_area = 0
            with self._lock:
                pool_objs = [
                    o for o in self.objects.values()
                    if o.category not in _STRUCTURAL_CATS
                    and (o.id in cand_ids or (cid in o.cam_bboxes and abs(self.stamp - o.last_seen) <= 0.15))
                ]
                for obj in pool_objs:
                    bbox = obj.cam_bboxes.get(cid)
                    if bbox is None:
                        bbox = project_points_bbox(obj.points, obj.center, obj.size, pose_c, fovy_c, w, h)
                    if bbox is None:
                        continue
                    x0, y0, x1, y1 = bbox
                    px_area = max(0, (x1 - x0) * (y1 - y0))
                    area_frac = float(px_area) / img_area
                    if area_frac > 0.72 and _cat_matches_any(obj.category, _TABLETOP_SUPPORT_CATS):
                        continue
                    visible_pairs.append((obj, bbox))
                    if not _cat_matches_any(obj.category, _TABLETOP_SUPPORT_CATS):
                        fg_count += 1
                        fg_px_area += px_area
            if not visible_pairs:
                continue
            rank = (not is_wrist, fg_count, len(visible_pairs), fg_px_area, img_area)
            cam_views.append((rank, cid, rgb_c, visible_pairs))

        if not cam_views:
            return []

        # Only let foreground bbox pixel area break ties when one view is substantially closer (>=1.65x),
        # preserving deterministic left-camera spatial ordering on symmetric stereo pairs.
        ov_fg_areas = [v[0][3] for v in cam_views if v[0][0] and v[0][3] > 0]
        use_px_tiebreak = bool(len(ov_fg_areas) >= 2 and max(ov_fg_areas) >= 1.65 * min(ov_fg_areas))
        cam_views.sort(
            key=lambda item: (
                item[0][0],
                item[0][1],
                item[0][2],
                item[0][3] if use_px_tiebreak else (1 if "left" in item[1].lower() else 0),
                item[0][4],
            ),
            reverse=True,
        )
        _, cam_id, rgb_c, visible_pairs = cam_views[0]
        req_toks = {t for p in requested_prompts for t in _tokens(p) if len(t) > 1 and t != "seen"}

        def _annotate_panel_buttons() -> None:
            btn_cats = ("button", "switch", "knob", "start_button", "stop_button")
            btns = [
                o for o in self.objects.values()
                if o.category in btn_cats and float(o.size.max()) <= 0.08 and o.vlm_verified
            ]
            if len(btns) < 2:
                return
            ryaw = float(self.odometry.get("yaw", 0.0))
            rx_v, ry_v = math.sin(ryaw), -math.cos(ryaw)
            for b in btns:
                peers = [
                    p for p in btns
                    if p.id == b.id or math.hypot(float(p.center[0] - b.center[0]), float(p.center[1] - b.center[1])) <= 0.25
                ]
                if len(peers) < 2:
                    continue
                lat_vals = [(p.id, float(p.center[0]) * rx_v + float(p.center[1]) * ry_v, float(p.center[2])) for p in peers]
                lat_min = min(v[1] for v in lat_vals)
                lat_max = max(v[1] for v in lat_vals)
                z_min = min(v[2] for v in lat_vals)
                z_max = max(v[2] for v in lat_vals)
                my_lat = float(b.center[0]) * rx_v + float(b.center[1]) * ry_v
                my_z = float(b.center[2])
                pos_tags: list[str] = []
                if z_max - z_min >= 0.015:
                    if my_z >= z_max - 0.008:
                        pos_tags.append("upper")
                    elif my_z <= z_min + 0.008:
                        pos_tags.append("lower")
                if lat_max - lat_min >= 0.015:
                    if my_lat >= lat_max - 0.008:
                        pos_tags.append("rightmost")
                    elif my_lat <= lat_min + 0.008:
                        pos_tags.append("leftmost")
                if not pos_tags:
                    continue
                cur_note = str(b.notes or "").strip()
                if "panel position" in cur_note.lower():
                    continue
                pos_prefix = "-".join(pos_tags) + " panel position"
                b.notes = (f"{pos_prefix}; {cur_note}" if cur_note else pos_prefix)[:96]

        def _apply_annotations(
            res_anns: dict,
            pairs_used: list[tuple[_TrackedObject, tuple[int, int, int, int]]],
            src_cid: str = "",
            *,
            effective_effort: str,
            focused: bool = False,
        ) -> None:
            if not res_anns:
                return
            with self._lock:
                _check_live_observation_deadline(live_deadline)
                sam_by_prompt = [
                    (keys, {
                        o.id: _direct_prompt_score(o.sam_prompt_scores, keys, vocab)
                        for o in self.objects.values() if o.sam_prompt_scores
                    })
                    for keys in requested_keys
                ]
                fast_pass = effective_effort == "none"
                has_upper_cab = any(
                    ("cabinet" in str(o.category) or o.category in _HINGED_DOOR_CATS or _cat_matches_any(o.category, _HINGED_DOOR_CATS))
                    and float(o.top_z) >= 1.25
                    for o in self.objects.values()
                )
                has_fridge_req = any(w in p.lower() for p in requested_prompts for w in ("fridge", "refrigerator", "freezer"))
                wheel_requested = any("wheel" in p.lower() for p in requested_prompts)
                multiword_prompts = [
                    (str(p).strip().lower(), _canonicalize_vlm_category(_prompt_to_category(p, vocab)))
                    for p in requested_prompts
                    if len(_tokens(p)) >= 2
                ]
                claimed_cats = {
                    _canonicalize_vlm_category(_prompt_to_category(a.label, vocab))
                    for a in res_anns.values()
                    if getattr(a, "label", "")
                } | {
                    o.category for o in self.objects.values() if o.vlm_verified
                }
                for eid, ann in res_anns.items():
                    obj = self.objects.get(eid)
                    if obj is None or obj.manual_label:
                        continue
                    raw_cat = _prompt_to_category(ann.label, vocab)
                    if _conflicts_with_observed_color(obj, ann.label) or _conflicts_with_observed_color(obj, raw_cat):
                        continue
                    if (not allow_rescan) and obj.vlm_verified and not focused:
                        continue
                    if (
                        obj.vlm_verified
                        and any(self._matches_category(obj, p) >= 0.45 for p in requested_prompts if str(p).strip())
                        and not (
                            focused
                            and _normalized_prompt(ann.label) in specific_categories
                            and _normalized_prompt(obj.category) not in specific_categories
                        )
                    ):
                        clean_probe = _canonicalize_vlm_category(raw_cat)
                        is_specific_cat = (
                            obj.category not in GENERIC_AMBIGUOUS_CATEGORIES
                            and obj.category not in ("bowl", "plate", "bottle", "can", "box", "packet", "tray")
                        )
                        is_openable_state = (
                            _cat_matches_any(obj.category, _OPENABLE_CATS | _HINGED_DOOR_CATS)
                            and _strip_adjective_modifiers(clean_probe) == _strip_adjective_modifiers(obj.category)
                        )
                        from_secondary_wrist = bool(
                            src_cid and _is_wrist_cam(src_cid)
                            and obj.vlm_camera and not _is_wrist_cam(obj.vlm_camera)
                        )
                        ann_color = str(getattr(ann, "color", "") or "").strip().lower()
                        obj_color = str(obj.color or "").strip().lower()
                        color_conflict = bool(
                            ann_color and ann_color not in ("unknown", "none")
                            and obj_color and obj_color not in ("unknown", "none", "gray", "grey")
                            and ann_color != obj_color
                        )
                        if (clean_probe != obj.category or color_conflict) and not is_openable_state and (is_specific_cat or from_secondary_wrist):
                            continue
                    clean_cat = _canonicalize_vlm_category(raw_cat)
                    if (
                        clean_cat in _GENERIC_PROMOTABLE_VLM_CATS
                        and ann.note
                        and multiword_prompts
                    ):
                        note_low = ann.note.lower()
                        for p_low, p_cat in multiword_prompts:
                            if (
                                p_low in note_low
                                and p_cat
                                and p_cat not in claimed_cats
                                and not _conflicts_with_observed_color(obj, p_low)
                                and not _conflicts_with_observed_color(obj, p_cat)
                                and _is_valid_vlm_annotation(p_cat, p_cat, obj)
                            ):
                                clean_cat = p_cat
                                raw_cat = p_cat
                                claimed_cats.add(p_cat)
                                break
                    if _strip_adjective_modifiers(clean_cat) in _GENERIC_VLM_LABELS and any(
                        float(score) >= 0.55 and _normalized_prompt(prompt) in specific_categories
                        for prompt, score in obj.prompt_scores.items()
                    ):
                        continue
                    if _is_robot_part_vlm_label(clean_cat, raw_cat):
                        if (
                            not obj.manual_label
                            and obj.id != self.held_id
                            and self._is_near_robot_body(obj.center)
                        ):
                            self.objects.pop(eid, None)
                            self._evicted_robot_centers.append(obj.center.copy())
                            self.dropped_records.append({
                                "id": eid,
                                "category": obj.category,
                                "reason": f"vlm_robot_part:{clean_cat}",
                                "t": round(self.stamp, 2),
                            })
                            self.version += 1
                        continue
                    if (
                        clean_cat == "plate"
                        and ann.note
                        and any(w in ann.note.lower() for w in ("burner", "coil", "hotplate", "perforated", "stove", "heating"))
                    ):
                        clean_cat = "burner"
                        raw_cat = "burner"
                    downgraded_carcass = False
                    has_nearby_thin_door = any(
                        o.id != obj.id
                        and ("door" in str(o.category) or any("door" in str(p).lower() for p in o.prompts))
                        and float(min(o.size[0], o.size[1])) <= 0.18
                        and float(o.size[2]) >= 0.70
                        and math.hypot(float(o.center[0]) - float(obj.center[0]), float(o.center[1]) - float(obj.center[1])) <= 0.85
                        for o in self.objects.values()
                    )
                    is_thick_fridge_cavity = (
                        has_fridge_req
                        and float(obj.size[2]) >= 1.15
                        and (
                            float(min(obj.size[0], obj.size[1])) >= 0.26
                            or (has_nearby_thin_door and float(max(obj.size[0], obj.size[1])) >= 0.82)
                        )
                    )
                    if "door" in clean_cat and (
                        is_thick_fridge_cavity
                        or (_is_heavy_appliance_carcass(obj.size) and (
                            "fridge" in clean_cat or obj.category in ("fridge", "refrigerator") or has_fridge_req
                        ))
                    ):
                        clean_cat = "refrigerator"
                        downgraded_carcass = True
                    if not _is_valid_vlm_annotation(clean_cat, raw_cat, obj):
                        if _is_articulated_openable(obj):
                            obj.vlm_verified = True
                        continue
                    # Horizontal under-counter drawer fronts with existing drawer evidence should stay drawer
                    if (
                        clean_cat in ("cabinet_face", "cabinet_panel", "front_panel")
                        and 0.05 <= float(obj.size[2]) <= 0.32
                        and float(max(obj.size[0], obj.size[1])) >= 0.22
                        and float(obj.top_z) <= 1.05
                        and ("drawer" in obj.categories or any("drawer" in str(p).lower() for p in obj.prompts))
                    ):
                        clean_cat = "drawer"
                    if clean_cat in _ABSTRACT_DEST_PROMPTS:
                        other_reqs = [
                            rp for rp in requested_prompts
                            if _prompt_to_category(rp, vocab) not in _ABSTRACT_DEST_PROMPTS
                        ]
                        if any(self._matches_category(obj, op) >= 0.45 for op in other_reqs):
                            continue
                    if (
                        not wheel_requested
                        and obj.category in ("car_wheel", "wheel")
                        and self._is_near_robot_body(obj.center)
                        and (set(_tokens(clean_cat)) & {"bowl", "ramekin", "plate", "cup", "mug", "can", "soup"})
                    ):
                        continue
                    # Floor-height (>=0.80m) door near refrigerator in a fridge-targeted query is a fridge door
                    if (
                        clean_cat in ("cabinet_door", "open_cabinet_door", "door")
                        and float(obj.size[2]) >= 0.80
                        and has_fridge_req
                    ):
                        is_open_lbl = ("open" in clean_cat) or ("open" in str(ann.label or "").lower())
                        clean_cat = "open_fridge_door" if is_open_lbl else "fridge_door"
                    # Promote upper-level shelf inside or adjacent to cabinet into cabinet_shelf matching 'cabinet'
                    if clean_cat == "shelf" and float(obj.center[2]) >= 1.15 and float(obj.size[2]) <= 0.14 and (
                        has_upper_cab
                        or float(max(obj.size[0], obj.size[1])) >= 0.30
                        or obj.vlm_label == "cabinet_shelf"
                        or "cabinet" in str(ann.note or "").lower()
                    ):
                        clean_cat = "cabinet_shelf"
                    annotation_keys = _specific_prompt_keys(ann.label, vocab) | _specific_prompt_keys(clean_cat, vocab)
                    annotation_score = 0.92
                    preserve_sam = False
                    for keys, sam_scores in sam_by_prompt:
                        obj_sam = sam_scores.get(obj.id, 0.0)
                        peer_sam = max((score for pid, score in sam_scores.items() if pid != obj.id), default=0.0)
                        if fast_pass and (
                            (clean_cat in _GENERIC_TARGET_PROMPTS and obj_sam >= 0.35 and obj_sam >= peer_sam + 0.10)
                            or (keys & annotation_keys and peer_sam >= 0.35 and peer_sam >= obj_sam + 0.10)
                        ):
                            preserve_sam = True
                            break
                        if not fast_pass and keys & annotation_keys and peer_sam >= 0.45 and obj_sam < 0.20:
                            annotation_score = min(annotation_score, 0.75, peer_sam + 0.05)
                    if preserve_sam:
                        continue
                    if downgraded_carcass:
                        obj.notes = "large appliance body"
                    elif ann.note:
                        note_s = str(ann.note).strip()
                        if clean_cat == "cabinet_door" and not any(w in note_s.lower() for w in ("upper", "lower")):
                            if float(obj.center[2]) >= 1.20:
                                note_s = f"upper {note_s}".strip()
                            elif float(obj.top_z) <= 0.95:
                                note_s = f"lower {note_s}".strip()
                        elif clean_cat == "cabinet_shelf" and float(obj.center[2]) >= 1.15 and float(obj.size[2]) <= 0.14 and "open" not in note_s.lower():
                            note_s = f"open upper cabinet shelf interior; {note_s}".strip()
                        obj.notes = note_s[:96]
                    elif clean_cat == "cabinet_shelf" and float(obj.center[2]) >= 1.15 and float(obj.size[2]) <= 0.14:
                        obj.notes = "open upper cabinet shelf interior"
                    prev_vlm = obj.vlm_label
                    clean_toks = set(_tokens(clean_cat))
                    for old_cat, old_sc in list(obj.categories.items()):
                        if old_cat == clean_cat or old_cat == raw_cat:
                            continue
                        if clean_cat == "cabinet_shelf" and old_cat == "cabinet":
                            continue
                        old_toks = set(_tokens(old_cat))
                        if not (old_toks & clean_toks) and float(old_sc) > 0.25:
                            obj.categories[old_cat] = 0.25
                    preserve_req_container = (
                        prev_vlm
                        and prev_vlm != clean_cat
                        and _cat_matches_any(prev_vlm, _CONTAINER_CATS)
                        and _cat_matches_any(clean_cat, _CONTAINER_CATS)
                        and (
                            (prev_vlm == "bowl" and clean_cat in ("plate", "dish", "saucer"))
                            or (
                                any(self._matches_category(obj, rp) >= 0.65 and set(_tokens(prev_vlm)) <= set(_tokens(rp)) for rp in requested_prompts)
                                and not any(set(_tokens(clean_cat)) <= set(_tokens(rp)) for rp in requested_prompts)
                            )
                        )
                    )
                    if preserve_req_container:
                        clean_cat = prev_vlm
                    elif prev_vlm and prev_vlm != clean_cat and _strip_adjective_modifiers(prev_vlm) != _strip_adjective_modifiers(clean_cat):
                        if prev_vlm in obj.categories:
                            obj.categories[prev_vlm] = min(obj.categories[prev_vlm], 0.20)
                    obj.category = clean_cat
                    obj.vlm_label = clean_cat
                    obj.categories[clean_cat] = max(obj.categories.get(clean_cat, 0.0), annotation_score)
                    if clean_cat == "cabinet_shelf":
                        obj.categories["cabinet"] = max(obj.categories.get("cabinet", 0.0), 0.95)
                        obj.categories["cabinet_shelf"] = max(obj.categories.get("cabinet_shelf", 0.0), 0.95)
                        if "support-surface" not in obj.affordances:
                            obj.affordances.append("support-surface")
                    if raw_cat != clean_cat and not downgraded_carcass:
                        obj.categories[raw_cat] = max(obj.categories.get(raw_cat, 0.0), min(0.88, annotation_score))
                    store_prompt = "refrigerator" if downgraded_carcass else ann.label
                    if store_prompt not in obj.prompts:
                        obj.prompts.append(store_prompt)
                    obj.prompt_scores[store_prompt] = max(obj.prompt_scores.get(store_prompt, 0.0), annotation_score)
                    if (ann.color and ann.color not in ("unknown", "none")
                            and not (obj.color == "black" and ann.color in ("gray", "grey"))):
                        if obj.observed_color is None:
                            obj.observed_color = obj.color
                        obj.color = ann.color
                    obj.vlm_verified = True
                    if not fast_pass:
                        obj.vlm_focused = True
                    if src_cid:
                        obj.vlm_camera = src_cid
                    if _cat_matches_any(clean_cat, _PURE_PRESSABLE_CATS):
                        if "pressable" not in obj.affordances:
                            obj.affordances.append("pressable")
                        if clean_cat in _PANEL_PART_CATS or clean_cat in ("button", "switch", "knob"):
                            if "graspable" in obj.affordances:
                                obj.affordances.remove("graspable")
                    elif _cat_matches_any(clean_cat, _OPENABLE_CATS):
                        for aff_k in ("pullable", "support-surface", "container"):
                            if aff_k not in obj.affordances:
                                obj.affordances.append(aff_k)
                    elif _cat_matches_any(clean_cat, _CONTAINER_CATS) or obj.interior_z is not None:
                        for aff_k in ("graspable", "support-surface", "container"):
                            if aff_k not in obj.affordances:
                                obj.affordances.append(aff_k)
                    elif not _cat_matches_any(clean_cat, _SUPPORT_CATS):
                        if "graspable" not in obj.affordances:
                            obj.affordances.append("graspable")
                _annotate_panel_buttons()
                self.version += 1

        def _ground_camera_batch(
            target_cid: str,
            target_rgb: np.ndarray,
            batch_pairs: list[tuple[_TrackedObject, tuple[int, int, int, int]]],
            use_closeup: bool = False,
            override_prompts: list[str] | None = None,
            is_primary_call: bool = False,
            reasoning_effort: str | None = None,
        ):
            self._check_stop(abort_on_stop)
            ordered = sorted(batch_pairs, key=lambda it: (it[1][1], it[1][0], it[0].id))
            secondary_views: list[tuple[str, np.ndarray, list[SomBox], int, dict[str, int]]] = []
            occluded_eids: set[str] = set()
            clipped_eids: set[str] = set()
            prim_crop_rots: dict[str, int] = {}
            prim_rot_deg = 0
            cam_origin_p = np.asarray(cam_frames[target_cid][1]["p"], float) if target_cid in cam_frames else None
            if use_closeup and target_cid in cam_frames:
                _, prim_pose, prim_fovy = cam_frames[target_cid]
                prim_origin = cam_origin_p
                assert prim_origin is not None
                th, tw = int(target_rgb.shape[0]), int(target_rgb.shape[1])
                prim_rot_deg = self._upright_rot_deg(None, prim_pose, prim_fovy, tw, th)
                fg_dists = {
                    o.id: float(np.linalg.norm(np.asarray(o.center, float) - prim_origin))
                    for o, _ in visible_pairs
                    if not _cat_matches_any(o.category, _TABLETOP_SUPPORT_CATS)
                }
                fg_boxes = {
                    o.id: b
                    for o, b in visible_pairs
                    if not _cat_matches_any(o.category, _TABLETOP_SUPPORT_CATS)
                }
                overlapped_eids: set[str] = set()
                for obj, bbox in ordered:
                    bx0, by0, bx1, by1 = bbox
                    if bx0 <= 1 or by0 <= 1 or bx1 >= tw - 1 or by1 >= th - 1:
                        clipped_eids.add(obj.id)
                    rot_p = self._upright_rot_deg(obj, prim_pose, prim_fovy, tw, th)
                    if rot_p:
                        prim_crop_rots[obj.id] = rot_p
                    if obj.id in fg_dists:
                        my_d = fg_dists[obj.id]
                        max_cov = 0.0
                        for oid, obbox in fg_boxes.items():
                            if oid != obj.id and fg_dists[oid] + 0.025 < my_d:
                                max_cov = max(max_cov, self._box_inter_frac(bbox, obbox))
                        if max_cov >= 0.18:
                            overlapped_eids.add(obj.id)
                        if max_cov >= 0.45 or (target_cid not in obj.cam_bboxes and (max_cov >= 0.20 or self._is_depth_occluded(obj, target_cid, prim_pose, prim_fovy))):
                            occluded_eids.add(obj.id)
                has_fridge_req_sec = any(w in p.lower() for p in requested_prompts for w in ("fridge", "refrigerator", "freezer"))
                for sec_cid, (sec_rgb, sec_pose, sec_fovy) in cam_frames.items():
                    if sec_cid == target_cid:
                        continue
                    sh, sw = int(sec_rgb.shape[0]), int(sec_rgb.shape[1])
                    sec_origin = np.asarray(sec_pose["p"], float)
                    sec_boxes: list[SomBox] = []
                    sec_crop_rots: dict[str, int] = {}
                    adds_clear_view = False
                    for idx, (obj, prim_bbox) in enumerate(ordered, start=1):
                        if _cat_matches_any(obj.category, _TABLETOP_SUPPORT_CATS):
                            continue
                        sb = obj.cam_bboxes.get(sec_cid)
                        if sb is None:
                            sb = project_points_bbox(obj.points, obj.center, obj.size, sec_pose, sec_fovy, sw, sh)
                        if sb is None or (sb[2] - sb[0]) < 10 or (sb[3] - sb[1]) < 10:
                            continue
                        if sb[0] <= 1 or sb[1] <= 1 or sb[2] >= sw - 1 or sb[3] >= sh - 1:
                            clipped_eids.add(obj.id)
                        s_rot = self._upright_rot_deg(obj, sec_pose, sec_fovy, sw, sh)
                        if s_rot:
                            sec_crop_rots[obj.id] = s_rot
                        dist_sec = float(np.linalg.norm(np.asarray(obj.center, float) - sec_origin))
                        sec_boxes.append(SomBox(
                            index=idx,
                            entity_id=obj.id,
                            bbox=sb,
                            category=obj.category,
                            color=obj.color,
                            size_m=(float(obj.size[0]), float(obj.size[1]), float(obj.size[2])),
                            confidence=float(obj.confidence),
                            prompts=tuple(obj.prompts),
                            border_clipped=(sb[0] <= 1 or sb[1] <= 1 or sb[2] >= sw - 1 or sb[3] >= sh - 1),
                            near_robot_base=bool(
                                not _cat_matches_any(obj.category, _TABLETOP_SUPPORT_CATS | _OPENABLE_CATS)
                                and self._is_near_robot_body(obj.center)
                            ),
                            z_m=float(obj.center[2]),
                            range_m=round(dist_sec, 2),
                        ))
                        dist_prim = fg_dists.get(obj.id, float("inf"))
                        prim_area = max(1, (prim_bbox[2] - prim_bbox[0]) * (prim_bbox[3] - prim_bbox[1]))
                        sec_area = (sb[2] - sb[0]) * (sb[3] - sb[1])
                        if (
                            obj.id in occluded_eids
                            or obj.id in overlapped_eids
                            or (target_cid not in obj.cam_bboxes and sec_cid in obj.cam_bboxes)
                            or (dist_sec < 0.78 * dist_prim and sec_area >= (0.25 if "hand" not in sec_cid.lower() else 0.45) * prim_area)
                            or (
                                has_fridge_req_sec
                                and float(obj.size[2]) >= 0.65
                                and float(min(obj.size[0], obj.size[1])) <= 0.22
                                and (
                                    ("hand" in sec_cid.lower() and sec_area >= 400)
                                    or (obj.id in clipped_eids and sec_area >= 0.50 * prim_area)
                                )
                            )
                        ):
                            adds_clear_view = True
                    if sec_boxes and adds_clear_view:
                        secondary_views.append((sec_cid, sec_rgb, sec_boxes, 0, sec_crop_rots))
                if not secondary_views:
                    occluded_eids.clear()
            som_boxes = [
                SomBox(
                    index=idx,
                    entity_id=obj.id,
                    bbox=bbox,
                    category=obj.category,
                    color=obj.color,
                    size_m=(float(obj.size[0]), float(obj.size[1]), float(obj.size[2])),
                    confidence=float(obj.confidence),
                    prompts=tuple(obj.prompts),
                    border_clipped=(obj.id in clipped_eids),
                    near_robot_base=bool(
                        not _cat_matches_any(obj.category, _TABLETOP_SUPPORT_CATS | _OPENABLE_CATS)
                        and self._is_near_robot_body(obj.center)
                    ),
                    z_m=float(obj.center[2]),
                    range_m=(
                        round(float(np.linalg.norm(np.asarray(obj.center, float) - cam_origin_p)), 2)
                        if cam_origin_p is not None else None
                    ),
                )
                for idx, (obj, bbox) in enumerate(ordered, start=1)
            ]
            fail_key = (target_cid, reasoning_effort or vlm_cfg.reasoning_effort, tuple(b.bbox for b in som_boxes))
            if self._vlm_fail_keys.get(fail_key, 0) >= 2:
                return None
            rem_s = _remaining_vlm_budget_s()
            min_secondary_s = _LIVE_OPTIONAL_MIN_S if live_deadline is not None else 4.0
            if not is_primary_call and rem_s < min_secondary_s:
                return None
            if is_primary_call and rem_s <= (3.0 if live_deadline is not None else 2.0):
                return None
            budget_s = max(2.0, min(float(vlm_cfg.timeout_s), rem_s - (1.0 if live_deadline is not None else 0.0)))
            call_cfg = replace(vlm_cfg, timeout_s=budget_s)
            raw_mb = os.environ.get("STEWARD_VLM_MAX_BOXES", "").strip()
            raw_mc = os.environ.get("STEWARD_VLM_MAX_CROPS", "").strip()
            eff_max_boxes = max(1, int(raw_mb)) if raw_mb.isdigit() else DEFAULT_MAX_BOXES
            eff_max_crops = max(0, int(raw_mc)) if raw_mc.isdigit() else DEFAULT_MAX_CROPS
            if not self.fixed_base and is_primary_call and raw_mb.isdigit() and secondary_views and not occluded_eids and len(som_boxes) >= 3:
                secondary_views = []
            if reasoning_effort is not None and reasoning_effort != "none" and secondary_views and len(som_boxes) >= 3:
                # Keep focused reasoned calls single-view so oversized side-by-side composites don't stall/timeout.
                secondary_views = []
                occluded_eids.clear()
            ground_kw: dict[str, Any] = {
                "timeout_s": budget_s,
                "max_boxes": eff_max_boxes,
                "max_crops": eff_max_crops,
            }
            if reasoning_effort is not None:
                ground_kw["reasoning_effort"] = reasoning_effort
            v_res = self._vlm_grounder.ground(
                target_rgb,
                som_boxes,
                list(override_prompts) if override_prompts is not None else requested_prompts,
                cfg=call_cfg,
                secondary_views=secondary_views or None,
                occluded_in_primary=occluded_eids or None,
                primary_rot_deg=prim_rot_deg,
                crop_rot_by_id=prim_crop_rots or None,
                **ground_kw,
            )
            _check_live_observation_deadline(live_deadline)
            if v_res.error or (not v_res.annotations and not v_res.missing_prompts):
                self._vlm_fail_keys[fail_key] = self._vlm_fail_keys.get(fail_key, 0) + 1
            else:
                self._vlm_fail_keys.pop(fail_key, None)
            if v_res.error:
                print(f"[vlm_grounder] cam={target_cid} boxes={len(som_boxes)} error={v_res.error}", file=sys.stderr, flush=True)
            elif not v_res.cached:
                preview = {eid: f"{a.label}({a.color})" for eid, a in v_res.annotations.items()}
                print(
                    f"[vlm_grounder] cam={target_cid} boxes={len(som_boxes)} ptok={v_res.prompt_tokens} tries={v_res.attempts} grounded={preview} missing={list(v_res.missing_prompts)}",
                    file=sys.stderr,
                    flush=True,
                )
            _apply_annotations(
                v_res.annotations, ordered, target_cid,
                effective_effort=reasoning_effort or call_cfg.reasoning_effort,
                focused=reasoning_effort is not None,
            )
            return v_res

        def _multi_blob_ids(pairs: list[tuple[_TrackedObject, tuple[int, int, int, int]]]) -> set[str]:
            pair_objs = [o for o, _ in pairs]
            blobs: set[str] = set()
            for o in pair_objs:
                if _cat_matches_any(o.category, _CONTAINER_CATS | _OPENABLE_CATS | _HANDLE_CATS | _SUPPORT_CATS):
                    continue
                ox, oy, oz = float(o.size[0]), float(o.size[1]), float(o.size[2])
                o_max_xy = max(ox, oy)
                if o_max_xy < 0.13 or oz < 0.03:
                    continue
                rad_xy = 0.55 * o_max_xy + 0.025
                hits = sum(
                    1 for other in pair_objs
                    if other.id != o.id
                    and not _cat_matches_any(other.category, _SUPPORT_CATS | _OPENABLE_CATS)
                    and math.hypot(float(other.center[0] - o.center[0]), float(other.center[1] - o.center[1])) <= rad_xy
                    and float(other.size[2]) >= 0.035
                    and min(float(o.top_z), float(other.top_z)) + 0.05 >= max(float(o.bottom_z), float(other.bottom_z))
                )
                if hits >= 2:
                    blobs.add(o.id)
            return blobs

        def _rank_pairs(pairs: list[tuple[_TrackedObject, tuple[int, int, int, int]]], img_w: int, img_h: int) -> list[tuple[_TrackedObject, tuple[int, int, int, int]]]:
            img_area = max(1, img_w * img_h)
            cat_counts = collections.Counter(o.category for o, _ in pairs)
            multi_blob_ids = _multi_blob_ids(pairs)

            def _box_priority(item: tuple[_TrackedObject, tuple[int, int, int, int]]) -> tuple:
                obj, bbox = item
                area_frac = float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / img_area
                is_bg_arch = _cat_matches_any(obj.category, _BG_ARCHITECTURAL_CATS)
                is_fg = (not _cat_matches_any(obj.category, _TABLETOP_SUPPORT_CATS)) and (not is_bg_arch)
                obj_toks = set(_tokens(obj.category)) | {t for p in obj.prompts for t in _tokens(p)}
                prompt_match = bool(req_toks and (obj_toks & req_toks))
                non_tiny = float(obj.size.max()) >= 0.035 or _cat_matches_any(
                    obj.category, _PANEL_PART_CATS | frozenset({"button", "switch", "knob"})
                )
                is_high_shelf_cand = bool(
                    _is_shelf_cat(obj.category)
                    or (_cat_matches_any(obj.category, _TABLETOP_SUPPORT_CATS) and float(obj.center[2]) >= 1.15 and float(obj.size[2]) <= 0.16)
                )
                is_drawer_panel = bool(
                    bool(req_toks & {"drawer", "drawers", "open", "close"})
                    and _is_drawer_cat(obj.category)
                    and not _is_handle_cat(obj.category)
                    and float(obj.size.max()) >= 0.18
                )
                is_handle_or_ctrl = bool(
                    _is_handle_cat(obj.category)
                    or self._is_lever_like_control(obj)
                    or _cat_matches_any(obj.category, _PANEL_PART_CATS | frozenset({"button", "switch", "knob"}))
                )
                is_door_or_shelf = bool(obj.category in _HINGED_DOOR_CATS or is_high_shelf_cand or is_drawer_panel)
                is_small_fg = bool(is_fg and float(obj.size.max()) < 0.35)
                want_artic = bool(req_toks & {"drawer", "drawers", "open", "close", "cabinet", "door"})
                is_unreq_drawer = bool((not want_artic) and _is_drawer_cat(obj.category))
                is_tabletop_grasp = bool(
                    is_small_fg
                    and (not _is_drawer_cat(obj.category))
                    and obj.category not in _HINGED_DOOR_CATS
                    and (obj.on is not None or float(obj.bottom_z) >= 0.85)
                )
                is_container_fg = bool(
                    is_small_fg
                    and (obj.interior_z is not None or obj.category in _CONTAINER_CATS or obj.category in ("pot", "cup", "mug"))
                )
                is_dup = cat_counts[obj.category] >= 2
                is_low_conf = float(obj.confidence) < 0.55
                is_clean_single = obj.id not in multi_blob_ids
                return (
                    is_clean_single,
                    not is_bg_arch,
                    not obj.vlm_verified,
                    prompt_match,
                    not is_unreq_drawer,
                    is_fg or is_high_shelf_cand,
                    is_small_fg or is_door_or_shelf or is_handle_or_ctrl,
                    non_tiny,
                    is_tabletop_grasp,
                    is_container_fg,
                    is_dup and not is_door_or_shelf,
                    is_low_conf,
                    0.0 if is_door_or_shelf else -area_frac,
                    obj.id,
                )

            return sorted(pairs, key=_box_priority, reverse=True)

        def _has_prompt_match_locked(objs_list: list[_TrackedObject], prompt_q: str) -> bool:
            q_cat = _prompt_to_category(prompt_q, vocab)
            for o in objs_list:
                if _conflicts_with_observed_color(o, prompt_q):
                    continue
                if _vlm_prompt_score(o, prompt_q) >= 0.45:
                    return True
                if not (set(_tokens(prompt_q)) & _COLOR_MODIFIER_WORDS):
                    if q_cat in o.categories and o.categories[q_cat] >= 0.35:
                        return True
                    if any(_prompt_to_category(pr, vocab) == q_cat for pr in o.prompts):
                        return True
            return False

        def _is_wrist_cam(cid_chk: str) -> bool:
            return any(tok in cid_chk.lower() for tok in ("hand", "wrist", "grip"))

        ranked_primary = _rank_pairs(visible_pairs, int(rgb_c.shape[1]), int(rgb_c.shape[0]))
        primary_blobs = _multi_blob_ids(visible_pairs)
        clean_primary = [it for it in ranked_primary if it[0].id not in primary_blobs]
        if clean_primary:
            ranked_primary = clean_primary
        raw_pcap = os.environ.get("STEWARD_VLM_MAX_BOXES", "").strip()
        primary_cap = max(1, int(raw_pcap)) if raw_pcap.isdigit() else DEFAULT_MAX_BOXES
        primary_batch = ranked_primary[:primary_cap]
        skip_fast_primary = bool(
            allow_rescan
            and adaptive_effort
            and specific_prompts
            and not landmark_prompts
            and any(obj.vlm_verified for obj, _ in visible_pairs)
            and len({
                obj.id for _, _, _, pairs in cam_views for obj, _ in pairs if _is_focus_candidate(obj)
            }) >= 2
        )
        if skip_fast_primary:
            res = None
            primary_grounded = 0
            merged_missing: list[str] = []
            covered_ids: set[str] = set()
        else:
            res = _ground_camera_batch(cam_id, rgb_c, primary_batch, use_closeup=True, is_primary_call=True)
            primary_grounded = len(res.annotations) if (res is not None and getattr(res, "annotations", None)) else 0
            if res is None and (len(cam_views) < 2 or not _has_observe_budget()):
                return []
            merged_missing = list(res.missing_prompts) if res is not None else []
            covered_ids = {obj.id for obj, _ in primary_batch}

        if (res is not None or skip_fast_primary) and adaptive_effort and (specific_prompts or landmark_prompts):
            # Require the fast pass to identify the landmark, including its modifiers.
            fast_labels = [
                set(_tokens(ann.label)) | set(_tokens(ann.color or ""))
                for ann in (res.annotations.values() if res is not None else ())
            ]
            missing_landmarks = [
                p for p, words in landmark_prompts.items()
                if not any(words <= label for label in fast_labels)
            ]
            with self._lock:
                focus_views = [
                    (cid, rgb, [(obj, bbox) for obj, bbox in pairs
                                if obj.id in self.objects and (
                                    _is_focus_candidate(obj)
                                    or (missing_landmarks and _is_landmark_focus_candidate(obj))
                                )])
                    for _, cid, rgb, pairs in cam_views
                ]
                focus_cid, focus_rgb, focus_pairs = max(focus_views, key=lambda view: len(view[2]))
                current_objects = list(self.objects.values())
                reported_missing = {_normalized_prompt(p) for p in merged_missing}
                focus_prompts = [
                    p for p, cat in specific_prompts.items()
                    if p not in landmark_prompts
                    and (cat in reported_missing or not _has_prompt_match_locked(current_objects, p))
                ]
                if allow_rescan and len({
                    obj.id for _, _, pairs in focus_views for obj, _ in pairs if _is_focus_candidate(obj)
                }) >= 2:
                    focus_prompts = [p for p in specific_prompts if p not in landmark_prompts]
                focus_prompts = list(dict.fromkeys([*focus_prompts, *missing_landmarks]))
            if focus_pairs and focus_prompts:
                focus_pairs = _rank_pairs(focus_pairs, focus_rgb.shape[1], focus_rgb.shape[0])
                focus_pairs.sort(key=lambda pair: (
                    max(self._matches_category(pair[0], p) for p in focus_prompts),
                    pair[0].vlm_verified and _normalized_prompt(pair[0].category) in _GENERIC_VLM_LABELS,
                ), reverse=True)
                focus_batch = focus_pairs[:min(8, primary_cap)]
                focused_res = _ground_camera_batch(
                    focus_cid, focus_rgb, focus_batch, use_closeup=True,
                    override_prompts=focus_prompts,
                    is_primary_call=skip_fast_primary,
                    reasoning_effort="low",
                )
                if focused_res is not None:
                    if skip_fast_primary:
                        res = focused_res
                    covered_ids.update(obj.id for obj, _ in focus_batch)
                    merged_missing.extend(p for p in focused_res.missing_prompts if p not in merged_missing)
                    primary_grounded += len(focused_res.annotations)

        # Batch 2 on primary camera when >primary_cap unverified objects are present (e.g. crowded kitchen counters/doors)
        unverified_rem = [it for it in ranked_primary[primary_cap:] if not it[0].vlm_verified]
        if allow_rescan and res is not None and unverified_rem and _has_observe_budget():
            batch2 = unverified_rem[:primary_cap]
            covered_ids.update(obj.id for obj, _ in batch2)
            res2 = _ground_camera_batch(cam_id, rgb_c, batch2, use_closeup=True)
            if res2 is not None:
                if getattr(res2, "annotations", None):
                    primary_grounded += len(res2.annotations)
                for mp in res2.missing_prompts:
                    if mp not in merged_missing:
                        merged_missing.append(mp)

        # Secondary overview/front/angle camera fallback:
        # 1) Always attempt when primary grounded 0 objects (e.g. top-down overhead view on dual-arm/tabletop robots)
        # 2) Also check when allow_rescan is True and large/foreground unverified objects were unseen on primary
        if (allow_rescan or primary_grounded == 0) and len(cam_views) >= 2 and _has_observe_budget():
            for _, sec_cid, sec_rgb, sec_pairs in cam_views[1:]:
                if _is_wrist_cam(sec_cid):
                    continue
                if primary_grounded == 0:
                    unv_sec = [
                        it for it in sec_pairs
                        if not _cat_matches_any(it[0].category, _TABLETOP_SUPPORT_CATS)
                    ] or list(sec_pairs)
                else:
                    unv_sec = [
                        it for it in sec_pairs
                        if not (
                            _is_heavy_appliance_carcass(it[0].size)
                            or (
                                it[0].vlm_verified
                                and it[0].category in ("refrigerator", "fridge")
                                and float(max(it[0].size[0], it[0].size[1])) >= 0.70
                                and float(it[0].size[2]) >= 1.20
                            )
                        ) and (
                            (
                                not it[0].vlm_verified
                                and not _cat_matches_any(it[0].category, _TABLETOP_SUPPORT_CATS)
                                and (it[0].id not in covered_ids or it[0].category in _HINGED_DOOR_CATS)
                            ) or (
                                it[0].vlm_camera != sec_cid
                                and (
                                    (
                                        it[0].camera == sec_cid
                                        and (
                                            it[0].category in ("cabinet", "lower_cabinet", "upper_cabinet")
                                            or (it[0].category in _HINGED_DOOR_CATS and not (req_toks & set(_tokens(it[0].category))))
                                        )
                                    )
                                    or (
                                        bool(req_toks & {"open", "close", "fridge", "refrigerator", "freezer"})
                                        and (
                                            it[0].category in ("fridge_door", "closed_fridge_door", "open_fridge_door")
                                            or (
                                                float(min(it[0].size[0], it[0].size[1])) <= 0.22
                                                and float(it[0].size[2]) >= 0.65
                                                and it[0].category in ("cabinet", "cabinet_door", "door")
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    ]
                if unv_sec:
                    sec_ranked = _rank_pairs(unv_sec, int(sec_rgb.shape[1]), int(sec_rgb.shape[0]))[:DEFAULT_MAX_BOXES]
                    sec_closeup = bool(
                        primary_grounded == 0
                        or (
                            (req_toks & {"open", "close", "fridge", "refrigerator", "freezer"})
                            and any(
                                "fridge" in it[0].category
                                or (float(min(it[0].size[0], it[0].size[1])) <= 0.22 and float(it[0].size[2]) >= 0.65)
                                for it in sec_ranked
                            )
                        )
                    )
                    res_sec = _ground_camera_batch(sec_cid, sec_rgb, sec_ranked, use_closeup=sec_closeup)
                    if res_sec is not None:
                        for mp in res_sec.missing_prompts:
                            if mp not in merged_missing:
                                merged_missing.append(mp)
                        if getattr(res_sec, "annotations", None):
                            primary_grounded += len(res_sec.annotations)
                            break
                    if primary_grounded > 0 or not _has_observe_budget():
                        break

        # Wrist/hand camera fallback VLM grounding when non-wrist cameras found 0 targets or a requested prompt is still missing
        with self._lock:
            cur_objs_pre_w = list(self.objects.values())
            non_wrist_fg_objs = [
                self.objects[obj.id]
                for _, cid_v, _, pairs_v in cam_views
                if not _is_wrist_cam(cid_v)
                for obj, _ in pairs_v
                if obj.id in self.objects
                and not _cat_matches_any(self.objects[obj.id].category, _TABLETOP_SUPPORT_CATS)
            ]
        still_missing_req = any(
            str(p).strip() and not _has_prompt_match_locked(cur_objs_pre_w, str(p).strip())
            for p in requested_prompts
        )
        if (
            (allow_rescan or primary_grounded == 0)
            and len(cam_views) >= 2
            and (not non_wrist_fg_objs or primary_grounded == 0 or still_missing_req or bool(merged_missing))
            and _has_observe_budget()
        ):
            for _, w_cid, w_rgb, w_pairs in cam_views[1:]:
                if not _is_wrist_cam(w_cid):
                    continue
                def _already_grounded_non_wrist(cand_obj: _TrackedObject) -> bool:
                    return bool(
                        cand_obj.vlm_verified
                        and cand_obj.vlm_camera
                        and not _is_wrist_cam(cand_obj.vlm_camera)
                        and any(
                            self._matches_category(cand_obj, rp) >= 0.45
                            for rp in requested_prompts
                            if str(rp).strip()
                        )
                    )
                w_cands = [
                    it for it in w_pairs
                    if not _cat_matches_any(it[0].category, _TABLETOP_SUPPORT_CATS)
                    and not _already_grounded_non_wrist(it[0])
                    and (
                        not it[0].vlm_verified
                        or it[0].id not in covered_ids
                        or (
                            (still_missing_req or not non_wrist_fg_objs)
                            and it[0].vlm_camera != w_cid
                        )
                    )
                ]
                if not w_cands and (still_missing_req or bool(merged_missing)):
                    w_cands = [
                        it for it in w_pairs
                        if not _already_grounded_non_wrist(it[0])
                    ]
                if w_cands:
                    w_ranked = _rank_pairs(w_cands, int(w_rgb.shape[1]), int(w_rgb.shape[0]))[:DEFAULT_MAX_BOXES]
                    covered_ids.update(obj.id for obj, _ in w_ranked)
                    res_w = _ground_camera_batch(w_cid, w_rgb, w_ranked, use_closeup=True)
                    if res_w is not None:
                        for mp in res_w.missing_prompts:
                            if mp not in merged_missing:
                                merged_missing.append(mp)
                    break

        # Promote compact geometric markers to any still-unmatched abstract destination prompt (e.g. 'target'/'goal')
        # and promote upper-level shelves inside/adjacent to upper cabinets to cabinet_shelf even if VLM skipped them.
        with self._lock:
            cur_objs = list(self.objects.values())
            has_ucab_post = any(
                ("cabinet" in str(o.category) or o.category in _HINGED_DOOR_CATS or _cat_matches_any(o.category, _HINGED_DOOR_CATS))
                and float(o.top_z) >= 1.25
                for o in cur_objs
            )
            if has_ucab_post:
                for o in cur_objs:
                    if (
                        str(o.category) == "shelf"
                        and not o.manual_label
                        and float(o.center[2]) >= 1.15
                        and float(o.size[2]) <= 0.26
                    ):
                        o.category = "cabinet_shelf"
                        o.vlm_label = "cabinet_shelf"
                        o.categories["cabinet_shelf"] = max(o.categories.get("cabinet_shelf", 0.0), 0.92)
                        o.categories["cabinet"] = max(o.categories.get("cabinet", 0.0), 0.92)
                        if "support-surface" not in o.affordances:
                            o.affordances.append("support-surface")
                        if not o.notes or "cabinet shelf" not in str(o.notes).lower():
                            o.notes = "open upper cabinet shelf interior"
                        self.version += 1
                for o in cur_objs:
                    if (
                        not _cat_matches_any(o.category, _TABLETOP_SUPPORT_CATS | _OPENABLE_CATS | _HINGED_DOOR_CATS)
                        and not _is_shelf_cat(o.category)
                        and o.category not in _STRUCTURAL_CATS
                        and float(o.size.max()) <= 0.35
                    ):
                        cur_n = str(o.notes or "")
                        if float(o.bottom_z) >= 1.22 and "upper cabinet" not in cur_n.lower():
                            o.notes = (f"{cur_n}; " if cur_n else "") + f"elevated inside upper cabinet (z={float(o.center[2]):.2f}m)"
                            self.version += 1
                        elif 0.75 <= float(o.bottom_z) <= 1.08 and "counter level" not in cur_n.lower():
                            o.notes = (f"{cur_n}; " if cur_n else "") + f"on lower counter level (z={float(o.center[2]):.2f}m)"
                            self.version += 1
                    elif "cabinet" in str(o.category).lower() or o.category in _HINGED_DOOR_CATS:
                        cur_n = str(o.notes or "")
                        bx_c, by_c = float(self.odometry.get("x", 0.0)), float(self.odometry.get("y", 0.0))
                        byaw_c = float(self.odometry.get("yaw", 0.0))
                        dx_c, dy_c = float(o.center[0]) - bx_c, float(o.center[1]) - by_c
                        fwd_c = dx_c * math.cos(byaw_c) + dy_c * math.sin(byaw_c)
                        signed_lat_c = -dx_c * math.sin(byaw_c) + dy_c * math.cos(byaw_c)
                        lat_c = abs(signed_lat_c)
                        if 0.20 <= fwd_c <= 1.25 and lat_c <= 0.25:
                            loc_tag = ", center directly in front of robot"
                        elif signed_lat_c > 0.25:
                            loc_tag = ", to robot's left"
                        elif signed_lat_c < -0.25:
                            loc_tag = ", to robot's right"
                        else:
                            loc_tag = ""
                        if float(o.center[2]) >= 1.25 and "upper" not in cur_n.lower():
                            o.notes = (f"{cur_n}; " if cur_n else "") + f"upper/wall-mounted cabinet (z={float(o.center[2]):.2f}m{loc_tag})"
                            self.version += 1
                        elif float(o.center[2]) < 1.05 and "lower" not in cur_n.lower():
                            o.notes = (f"{cur_n}; " if cur_n else "") + f"lower/base cabinet (z={float(o.center[2]):.2f}m{loc_tag})"
                            self.version += 1
            max_tbl_post = max(
                (float(o.top_z) for o in cur_objs
                 if _cat_matches_any(o.category, _TABLETOP_SUPPORT_CATS) and float(o.top_z) <= 1.15),
                default=0.0,
            )
            short_h_vlm = len(cur_objs) <= 8 or (self._episode_horizon() is not None and self._episode_horizon() <= 120)
            if max_tbl_post > 0.20 and short_h_vlm:
                for o in cur_objs:
                    if (
                        o.on is None
                        and not _cat_matches_any(o.category, _TABLETOP_SUPPORT_CATS | _OPENABLE_CATS)
                        and not _is_shelf_cat(o.category)
                        and o.category not in _STRUCTURAL_CATS
                        and float(o.size.max()) <= 0.12
                        and float(o.bottom_z) >= max_tbl_post + 0.08
                    ):
                        if "support-surface" not in o.affordances:
                            o.affordances.append("support-surface")
                        if not o.notes or "floating 3d target" not in str(o.notes).lower():
                            o.notes = (f"{o.notes}; " if o.notes else "") + "floating 3D target marker (place(on=...) holds object steady here)"
                        self.version += 1
            unmatched_abs = [
                p for p in requested_prompts
                if _prompt_to_category(p, vocab) in _ABSTRACT_DEST_PROMPTS
                and not _has_prompt_match_locked(cur_objs, p)
            ]
            if unmatched_abs:
                other_reqs = [
                    p for p in requested_prompts
                    if _prompt_to_category(p, vocab) not in _ABSTRACT_DEST_PROMPTS
                ]
                marker_cands = []
                for o in cur_objs:
                    if (
                        o.category in _STRUCTURAL_CATS
                        or _cat_matches_any(o.category, _SUPPORT_CATS)
                        or _is_container_obj(o)
                        or float(np.sort(o.size)[1]) > 0.085
                        or float(o.size.max()) > 0.35
                    ):
                        continue
                    if any(self._matches_category(o, op) >= 0.45 for op in other_reqs):
                        continue
                    toks = set(_tokens(o.category)) | set(_tokens(o.notes or "")) | {t for pr in o.prompts for t in _tokens(pr)}
                    if not (toks & _GEO_MARKER_TOKENS):
                        continue
                    cand_size = o.size
                    trimmed_geom: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None
                    cx_flt, cy_flt = float(o.center[0]), float(o.center[1])
                    if float(o.size.max()) > 0.10:
                        if o.points is None or len(o.points) < 12:
                            continue
                        _, _, core_pts = self._dense_core(o.points, float(o.center[0]), float(o.center[1]))
                        if core_pts is None or len(core_pts) < 6 or len(core_pts) >= len(o.points):
                            continue
                        core_c, core_sz, core_yaw = box_of(core_pts, trim=0.0)
                        if float(core_sz.max()) > 0.10:
                            continue
                        cand_size = core_sz
                        trimmed_geom = (core_pts, core_c, core_sz, float(core_yaw))
                        cx_flt, cy_flt = float(core_c[0]), float(core_c[1])
                    is_flt = self._is_floating_target(
                        o,
                        cx_flt,
                        cy_flt,
                        size_override=trimmed_geom[2] if trimmed_geom is not None else None,
                        center_z=float(trimmed_geom[1][2]) if trimmed_geom is not None else None,
                        bottom_z=float(trimmed_geom[0][:, 2].min()) if trimmed_geom is not None else None,
                    )
                    cand_z = float(trimmed_geom[1][2]) if trimmed_geom is not None else float(o.center[2])
                    marker_cands.append((is_flt, -float(cand_size.max()), cand_z, o, trimmed_geom))
                if marker_cands:
                    marker_cands.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
                    best_m = marker_cands[0][3]
                    best_trim = marker_cands[0][4]
                    if best_trim is not None:
                        core_pts, core_c, core_sz, core_yaw = best_trim
                        best_m.points = core_pts.copy()
                        best_m.center = core_c.copy()
                        best_m.size = np.maximum(core_sz.copy(), 0.004)
                        best_m.yaw = core_yaw
                        best_m.top_z = float(core_pts[:, 2].max())
                        best_m.bottom_z = float(core_pts[:, 2].min())
                    abs_req = unmatched_abs[0]
                    abs_cat = _prompt_to_category(abs_req, vocab)
                    best_m.category = abs_cat
                    best_m.vlm_label = abs_cat
                    best_m.categories[abs_cat] = max(best_m.categories.get(abs_cat, 0.0), 0.88)
                    if abs_req not in best_m.prompts:
                        best_m.prompts.append(abs_req)
                    best_m.prompt_scores[abs_req] = max(best_m.prompt_scores.get(abs_req, 0.0), 0.88)
                    self.version += 1

        # Prune missing_prompts if batch2 / secondary / wrist grounding already matched them, or synthesize unfound prompts
        with self._lock:
            cur_objs = list(self.objects.values())
        def _has_prompt_match(prompt_q: str) -> bool:
            return _has_prompt_match_locked(cur_objs, prompt_q)

        # Dedicated door-state pass when 2+ fridge-sized doors exist without an open/closed distinction
        has_fridge_req_top = any(w in p.lower() for p in requested_prompts for w in ("fridge", "refrigerator", "freezer"))
        if allow_rescan and has_fridge_req_top and _has_observe_budget():
            fridge_carcs = [
                o for o in cur_objs
                if o.category in ("refrigerator", "fridge")
                and (_is_heavy_appliance_carcass(o.size) or (float(o.size[2]) >= 1.15 and float(min(o.size[0], o.size[1])) >= 0.24))
            ]
            fridge_door_ids = {
                o.id for o in cur_objs
                if not _is_heavy_appliance_carcass(o.size)
                and float(max(o.size[0], o.size[1])) < 0.78
                and float(min(o.size[0], o.size[1])) <= 0.22
                and float(o.size[2]) >= 0.65
                and o.category in ("fridge_door", "closed_fridge_door", "open_fridge_door", "cabinet_door", "door", "cabinet", "lower_cabinet", "upper_cabinet", "drawer")
                and (
                    not fridge_carcs
                    or any(math.hypot(float(o.center[0] - fc.center[0]), float(o.center[1] - fc.center[1])) <= 1.40 for fc in fridge_carcs)
                )
            }
            if len(fridge_door_ids) >= 2 and not any(self.objects[did].category == "open_fridge_door" for did in fridge_door_ids if did in self.objects):
                best_door_view = None
                best_door_score = (-1, -1)
                for _, d_cid, d_rgb, d_pairs in cam_views:
                    if _is_wrist_cam(d_cid):
                        continue
                    dp = [it for it in d_pairs if it[0].id in fridge_door_ids]
                    if len(dp) >= 2:
                        area_sum = sum((b[2] - b[0]) * (b[3] - b[1]) for _, b in dp)
                        sc_v = (len(dp), area_sum)
                        if sc_v > best_door_score:
                            best_door_score = sc_v
                            best_door_view = (d_cid, d_rgb, dp[:8])
                if best_door_view is not None:
                    _ground_camera_batch(
                        best_door_view[0],
                        best_door_view[1],
                        best_door_view[2],
                        use_closeup=True,
                        override_prompts=["open fridge door", "closed fridge door"],
                    )
                    with self._lock:
                        cur_objs = list(self.objects.values())

        # Uncrowded compact-tabletop VLM retry when a requested graspable object was unverified or misclassified in a crowded batch
        non_grasp_toks = {"cabinet", "drawer", "fridge", "refrigerator", "freezer", "door", "counter", "shelf", "microwave", "button", "switch"}
        if allow_rescan and _has_observe_budget() and any(
            not _has_prompt_match(p) and not (set(_tokens(p)) & non_grasp_toks)
            for p in requested_prompts
        ):
            compact_ids = {
                o.id for o in cur_objs
                if 0.03 <= float(o.size[2]) <= 0.15
                and 0.04 <= float(max(o.size[0], o.size[1])) <= 0.23
                and float(o.bottom_z) >= 0.60
                and (not o.vlm_verified or not any(_has_prompt_match(pr) for pr in requested_prompts if pr in o.prompts))
            }
            if compact_ids:
                best_cmp_view = None
                best_cmp_score = (-1, -1)
                for _, c_cid, c_rgb, c_pairs in cam_views:
                    if _is_wrist_cam(c_cid):
                        continue
                    cp_list = [it for it in c_pairs if it[0].id in compact_ids]
                    if cp_list:
                        unv_cnt = sum(1 for o, _ in cp_list if not o.vlm_verified)
                        area_sum = sum((b[2] - b[0]) * (b[3] - b[1]) for _, b in cp_list)
                        sc_c = (len(cp_list), unv_cnt * 10000 + area_sum)
                        if sc_c > best_cmp_score:
                            best_cmp_score = sc_c
                            best_cmp_view = (c_cid, c_rgb, cp_list[:6])
                if best_cmp_view is not None:
                    _ground_camera_batch(best_cmp_view[0], best_cmp_view[1], best_cmp_view[2], use_closeup=True)
                    with self._lock:
                        cur_objs = list(self.objects.values())

        # Reconcile side-modified category labels ('left_drawer', etc.) using robot-frame front-bank rank
        with self._lock:
            all_now = list(self.objects.values())
            for rp in requested_prompts:
                rp_toks = _tokens(rp)
                if not rp_toks or rp_toks[0] not in ("left", "right") or len(rp_toks) < 2:
                    continue
                side_cat = _prompt_to_category(rp, vocab)
                base_cat = "_".join(rp_toks[1:])
                side_dir, side_ranks = self._spatial_side_ranks(all_now, rp)
                if not side_dir or len(side_ranks) < 2:
                    continue
                win_id = max(side_ranks, key=side_ranks.get)
                for o in all_now:
                    if o.manual_label:
                        continue
                    if o.id == win_id:
                        if o.id in side_ranks and o.category == base_cat and not _conflicts_with_observed_color(o, rp):
                            o.category = side_cat
                            o.vlm_label = side_cat
                            o.categories[side_cat] = max(o.categories.get(side_cat, 0.0), 0.94)
                            if rp not in o.prompts:
                                o.prompts.append(rp)
                            o.prompt_scores[rp] = max(o.prompt_scores.get(rp, 0.0), 0.94)
                    elif o.category == side_cat or o.vlm_label == side_cat:
                        if side_cat in o.categories:
                            o.categories[side_cat] = min(o.categories[side_cat], 0.25)
                        o.category = base_cat
                        if o.vlm_label == side_cat:
                            o.vlm_label = base_cat
                        o.categories[base_cat] = max(o.categories.get(base_cat, 0.0), 0.92)
            cur_objs = list(self.objects.values())

        merged_missing = [mp for mp in merged_missing if not _has_prompt_match(mp)]
        if allow_rescan:
            for prompt in requested_prompts:
                if len(merged_missing) >= 4:
                    break
                if prompt not in merged_missing and not _has_prompt_match(prompt):
                    merged_missing.append(prompt)

        # If VLM saw requested targets outside all numbered boxes, run one targeted SAM pass per scene state
        extra_added: list[_TrackedObject] = []
        rescan_sig = (
            tuple(sorted({str(p).strip().lower() for p in requested_prompts if str(p).strip()})),
            tuple(
                (o.id, o.category, round(float(o.center[0]), 2), round(float(o.center[1]), 2), round(float(o.center[2]), 2))
                for o in sorted(cur_objs, key=lambda x: x.id)
            ),
        )
        rescan_cams: list[str] = []
        if cam_id in self._last_rgbd:
            rescan_cams.append(cam_id)
        for _, w_cid, _, _ in cam_views[1:]:
            if _is_wrist_cam(w_cid) and w_cid in self._last_rgbd and w_cid not in rescan_cams:
                rescan_cams.append(w_cid)
        if not _is_wrist_cam(cam_id):
            for w_cid in cam_frames:
                if _is_wrist_cam(w_cid) and w_cid in self._last_rgbd and w_cid not in rescan_cams:
                    rescan_cams.append(w_cid)
        should_rescan = (
            allow_rescan
            and bool(merged_missing)
            and self._sam_client() is not None
            and bool(rescan_cams)
            and rescan_sig not in self._vlm_rescan_sigs
            and _has_observe_budget()
        )
        if should_rescan:
            if len(self._vlm_rescan_sigs) >= 64:
                self._vlm_rescan_sigs.clear()
            self._vlm_rescan_sigs.add(rescan_sig)
            ask = [p for p in _expand_request_prompts(list(merged_missing), vocab) if p]
            for p in ask:
                if p not in vocab:
                    vocab[p] = _prompt_to_category(p, vocab)
                if p not in self._dynamic_prompts:
                    self._dynamic_prompts.append(p)
            for scan_cid in rescan_cams:
                self._check_stop(abort_on_stop)
                if not _has_observe_budget():
                    break
                rgbd_c = self._last_rgbd[scan_cid]
                header_c = rgbd_c.get("header") or {}
                cam_pose_c = self._camera_pose(scan_cid, joints=header_c.get("joints"), odometry=header_c.get("odometry"))
                self_boxes_c = self._body_boxes(joints=header_c.get("joints"), odometry=header_c.get("odometry"))
                held_pos = self._tcp_map_pos(header_c) if self.held_id else None
                try:
                    new_dets = self._run_sam3_chunked(
                        rgbd_c["rgb"], ask, min(threshold, 0.18),
                        abort_on_stop=abort_on_stop, live_deadline=live_deadline,
                    )
                except (_SkillAborted, _LiveObservationExpired):
                    raise
                except Exception:
                    new_dets = []
                if not new_dets and _has_observe_budget():
                    # Generic visual fallback when an open-vocab proper noun (e.g. character/brand name) misses SAM 3
                    generic_ask = ["action figure", "toy", "figure", "sphere", "ball", "circle", "dot", "disc", "marker", "ring", "bottle", "can", "cup", "bowl", "box"]
                    for gp in generic_ask:
                        if gp not in vocab:
                            vocab[gp] = _prompt_to_category(gp, vocab)
                    try:
                        new_dets = self._run_sam3_chunked(
                            rgbd_c["rgb"], generic_ask, min(threshold, 0.14),
                            abort_on_stop=abort_on_stop, live_deadline=live_deadline,
                        )
                    except (_SkillAborted, _LiveObservationExpired):
                        raise
                    except Exception:
                        new_dets = []
                if new_dets:
                    new_clusters = self._merge_camera_detections(new_dets, vocab, depth=rgbd_c["depth"])
                    new_recs: list[dict] = []
                    for p_scores, mask_bool in new_clusters:
                        cat = _prompt_to_category(max(p_scores, key=p_scores.get), vocab)
                        bp = self._backproject_mask(
                            cam_pose_c, rgbd_c["fovy"], rgbd_c["depth"], rgbd_c["rgb"], mask_bool,
                            self_boxes_c, held_pos, is_support=(cat in _SUPPORT_CATS),
                        )
                        if bp is None:
                            continue
                        pts, col, rng, inv_arr = bp
                        ys_m, xs_m = np.nonzero(mask_bool)
                        raw_bbox = (int(xs_m.min()), int(ys_m.min()), int(xs_m.max()) + 1, int(ys_m.max()) + 1) if len(ys_m) > 0 else None
                        split_parts = self._split_multitier_support_pts(pts, p_scores, vocab)
                        h_c, w_c = int(rgbd_c["rgb"].shape[0]), int(rgbd_c["rgb"].shape[1])
                        for part_scores, part_pts in split_parts:
                            rec = self._compute_instance_record(
                                part_scores, vocab, part_pts, col, rng, float(inv_arr[0]), scan_cid, from_sam=True,
                            )
                            if rec is not None:
                                bbox_p = (
                                    project_points_bbox(rec["points"], rec["center"], rec["size"], cam_pose_c, rgbd_c["fovy"], w_c, h_c)
                                    if len(split_parts) > 1
                                    else raw_bbox
                                ) or raw_bbox
                                if bbox_p is not None:
                                    rec["cam_bboxes"] = {scan_cid: bbox_p}
                                new_recs.append(rec)
                    if new_recs:
                        added_here = self._fuse_frame_instances(
                            new_recs,
                            float(rgbd_c.get("header", {}).get("stamp", self.stamp)),
                            held_pos=held_pos,
                        )
                        extra_added.extend(added_here)
                        unverified_extra = [o for o in added_here if not o.vlm_verified]
                        if unverified_extra and scan_cid in cam_frames and _has_observe_budget():
                            self._apply_vlm_grounding(
                                {scan_cid: cam_frames[scan_cid]},
                                unverified_extra,
                                requested_prompts,
                                vocab,
                                threshold=threshold,
                                allow_rescan=False,
                                deadline_t0=vlm_t0,
                                live_deadline=live_deadline,
                                abort_on_stop=abort_on_stop,
                            )
                        with self._lock:
                            now_objs = list(self.objects.values())
                        if all(_has_prompt_match_locked(now_objs, mp) for mp in merged_missing):
                            break
        if allow_rescan:
            # Suppress tiny unverified non-requested sub-part detections (e.g. handle/rim slivers) sitting on a VLM-verified small graspable
            with self._lock:
                sup_rm: list[str] = []
                for o in list(self.objects.values()):
                    if (
                        not o.vlm_verified
                        and not o.manual_label
                        and o.id != self.held_id
                        and o.on is not None
                        and float(o.size[2]) <= 0.065
                        and float(o.size.max()) <= 0.14
                        and not any(self._matches_category(o, rp) >= 0.45 for rp in requested_prompts if str(rp).strip())
                    ):
                        par_o = self.objects.get(o.on)
                        if (
                            par_o is not None
                            and par_o.vlm_verified
                            and not _cat_matches_any(par_o.category, _SUPPORT_CATS | _OPENABLE_CATS)
                            and float(par_o.size.max()) <= 0.25
                        ):
                            sup_rm.append(o.id)
                for rid_s in sup_rm:
                    self.objects.pop(rid_s, None)
                    self.version += 1
            with self._lock:
                final_objs = list(self.objects.values())
            self._last_vlm_missing = [
                mp for mp in merged_missing if not _has_prompt_match_locked(final_objs, mp)
            ]
        return extra_added

    def _refresh_perception(
        self,
        *,
        extra_prompts: list[str] | None = None,
        force: bool = False,
        save_images: bool = False,
        run_crops: bool = True,
        run_vlm: bool = True,
        deadline_t0: float | None = None,
        live_deadline: float | None = None,
        abort_on_stop: bool = False,
    ) -> dict:
        """Pull live sensors + RGB-D, run chunked SAM 3 + backprojection, promote immediately."""
        self._check_stop(abort_on_stop)
        if deadline_t0 is None:
            deadline_t0 = time.monotonic()

        def optional_pass_has_time() -> bool:
            return live_deadline is None or live_deadline - time.monotonic() >= _LIVE_OPTIONAL_MIN_S

        def sensor_timeout_kwargs() -> dict[str, float]:
            _check_live_observation_deadline(live_deadline)
            if live_deadline is not None and isinstance(self.link, DirectRobotLink):
                return {"timeout": min(10.0, max(0.1, live_deadline - time.monotonic()))}
            return {}

        _check_live_observation_deadline(live_deadline)
        if not callable(getattr(self.link, "sensors", None)):
            return {"t": self.stamp, "visible": [], "objects": []}
        frame = self.link.sensors(**sensor_timeout_kwargs())
        _check_live_observation_deadline(live_deadline)
        self._check_stop(abort_on_stop)
        self._ingest_header(frame)
        stamp = float(frame.get("stamp", self.stamp))
        raw_cams = [c["id"] for c in (frame.get("cameras") or []) if "id" in c]
        known_cams = [cid for cid in raw_cams if cid in self._cameras]
        cameras = known_cams or raw_cams or list(self._cameras.keys())
        held_pos = self._tcp_map_pos(frame) if self.held_id else None
        extra = list(extra_prompts or [])
        prompts, vocab = self._collect_prompts(extra)
        with self._lock:
            existing_obj_count = len(self.objects)
        targeted_live_scan = bool(
            live_deadline is not None
            and not force
            and extra
            and existing_obj_count >= 2
        )
        if targeted_live_scan:
            narrow_prompts = _expand_request_prompts(extra, vocab)
            if narrow_prompts:
                prompts = narrow_prompts
                run_crops = False
        threshold = DEFAULT_DETECT_THRESHOLD
        if self.segmenter is not None and not extra:
            cfg_th = float(getattr(self.segmenter.config, "threshold", DEFAULT_DETECT_THRESHOLD))
            threshold = min(cfg_th, 0.25)

        records: list[dict] = []
        visible: list[dict] = []
        image_paths: dict[str, str] = {}
        cam_frames: dict[str, tuple[np.ndarray, dict, float]] = {}
        broader_query_used = False

        if frame.get("imaging") == "rgbd":
            for cam_id in cameras:
                self._check_stop(abort_on_stop)
                raw_blob = self.link.rgbd(cam_id, **sensor_timeout_kwargs())
                _check_live_observation_deadline(live_deadline)
                self._check_stop(abort_on_stop)
                rgbd = decode_rgbd(raw_blob)
                header = rgbd.get("header") or frame
                self._ingest_header(header)
                self._last_rgbd[cam_id] = rgbd
                cam_pose = self._camera_pose(cam_id, joints=header.get("joints"), odometry=header.get("odometry"))
                cam_frames[cam_id] = (rgbd["rgb"], cam_pose, float(rgbd["fovy"]))
                self_boxes = self._body_boxes(joints=header.get("joints"), odometry=header.get("odometry"))

                if save_images and self.out_dir is not None:
                    self.out_dir.mkdir(parents=True, exist_ok=True)
                    img_path = self.out_dir / f"observe-{stamp:.2f}-{cam_id}.png"
                    if live_deadline is None and callable(getattr(self.link, "camera_png", None)):
                        try:
                            img_path.write_bytes(self.link.camera_png(camera=cam_id))
                        except Exception:
                            Image.fromarray(rgbd["rgb"]).save(img_path, format="PNG")
                    else:
                        Image.fromarray(rgbd["rgb"]).save(img_path, format="PNG")
                    image_paths[cam_id] = str(img_path)

                from_sam = False
                if rgbd.get("mask") is not None:
                    # Pre-masked RGB-D (e.g. Steward world or unit test)
                    mask_arr = rgbd["mask"]
                    labels_map = rgbd.get("labels") or {}
                    clustered = []
                    for iid in np.unique(mask_arr):
                        if iid == 0:
                            continue
                        lab = labels_map.get(int(iid)) or {f"object_{int(iid)}": 0.9}
                        clustered.append((dict(lab), mask_arr == iid))
                elif self._sam_client() is not None:
                    from_sam = True
                    self.perception_mode = "rgbd-segmenter"
                    dets = self._run_sam3_chunked(
                        rgbd["rgb"], prompts, threshold, abort_on_stop=abort_on_stop, live_deadline=live_deadline,
                    )
                    if extra and dets:
                        thin_masks = [
                            (p, score, mask) for p, score, mask in dets
                            if int(mask.sum()) >= 6 and min(mask.shape) > 0
                            and min(int(np.ptp(np.nonzero(mask)[1]) + 1), int(np.ptp(np.nonzero(mask)[0]) + 1))
                            <= max(4, int(0.12 * max(mask.shape)))
                        ]
                        if (thin_masks and not broader_query_used and optional_pass_has_time()
                                and time.monotonic() - deadline_t0 < 30.0):
                            broader_query_used = True
                            family_prompts = list(dict.fromkeys(
                                _prompt_to_category(p, vocab) for p, _, _ in thin_masks
                            ))
                            broader = self._run_sam3_chunked(
                                rgbd["rgb"], family_prompts, min(threshold, 0.20),
                                abort_on_stop=abort_on_stop, live_deadline=live_deadline,
                            )
                            dets.extend(broader)
                    has_panel_app = any(_prompt_to_category(p, vocab) in _PANEL_APPLIANCE_CATS for p, _, _ in dets)
                    found_cats_det = {_prompt_to_category(p, vocab) for p, _, _ in dets}
                    req_vlm = self._vlm_requested_prompts(extra)
                    has_missing_req = any(_prompt_to_category(p, vocab) not in found_cats_det for p in req_vlm)
                    if run_crops and optional_pass_has_time() and (
                        extra
                        or (has_missing_req and min(rgbd["rgb"].shape[:2]) <= 160)
                        or getattr(getattr(self.segmenter, "config", None), "crop_prompts", None)
                        or has_panel_app
                    ):
                        crop_dets = self._crop_small_object_pass(
                            rgbd["rgb"], rgbd["depth"], dets, vocab, extra, threshold,
                            abort_on_stop=abort_on_stop, live_deadline=live_deadline,
                        )
                        dets.extend(crop_dets)
                    clustered = self._merge_camera_detections(dets, vocab, depth=rgbd["depth"])
                    self.segmentation["lastError"] = None
                    if dets:
                        h, w = rgbd["rgb"].shape[:2]
                        overlay_mask = np.zeros((h, w), dtype=np.uint8)
                        overlay_labels: dict[int, dict[str, float]] = {}
                        for k, (p_scores, m_bool) in enumerate(clustered[:254], start=1):
                            overlay_mask[m_bool] = k
                            overlay_labels[k] = {_prompt_to_category(p, vocab): s for p, s in p_scores.items()}
                        try:
                            self.segmentation_preview.record(
                                cam_id, stamp, rgbd["rgb"], overlay_mask, overlay_labels, cached=False
                            )
                        except Exception:
                            pass
                elif self.segmenter is not None and callable(getattr(self.segmenter, "segment_frame", None)):
                    seg = self.segmenter.segment_frame(rgbd["rgb"], rgbd["depth"], rgbd["fovy"])
                    clustered = [
                        (dict(seg.labels.get(int(iid), {"object": 0.8})), seg.mask == iid)
                        for iid in np.unique(seg.mask) if iid != 0
                    ]
                else:
                    clustered = []

                recs_before = len(records)
                def _ingest_clustered(items: list[tuple[dict[str, float], np.ndarray]], *, from_sam: bool) -> None:
                    for p_scores, mask_bool in items:
                        self._check_stop(abort_on_stop)
                        cat = _prompt_to_category(max(p_scores, key=p_scores.get), vocab)
                        bp = self._backproject_mask(
                            cam_pose, rgbd["fovy"], rgbd["depth"], rgbd["rgb"], mask_bool,
                            self_boxes, held_pos, is_support=(cat in _SUPPORT_CATS),
                        )
                        if bp is None:
                            continue
                        pts, col, rng, inv_arr = bp
                        ys_m, xs_m = np.nonzero(mask_bool)
                        raw_bbox = (int(xs_m.min()), int(ys_m.min()), int(xs_m.max()) + 1, int(ys_m.max()) + 1) if len(ys_m) > 0 else None
                        split_parts = self._split_multitier_support_pts(pts, p_scores, vocab)
                        h_r, w_r = int(rgbd["rgb"].shape[0]), int(rgbd["rgb"].shape[1])
                        for part_scores, part_pts in split_parts:
                            rec = self._compute_instance_record(
                                part_scores, vocab, part_pts, col, rng, float(inv_arr[0]), cam_id, from_sam=from_sam,
                            )
                            if rec is not None:
                                bbox_p = (
                                    project_points_bbox(rec["points"], rec["center"], rec["size"], cam_pose, rgbd["fovy"], w_r, h_r)
                                    if len(split_parts) > 1
                                    else raw_bbox
                                ) or raw_bbox
                                if bbox_p is not None:
                                    rec["cam_bboxes"] = {cam_id: bbox_p}
                                records.append(rec)

                _ingest_clustered(clustered, from_sam=from_sam)
                if len(records) == recs_before and rgbd.get("mask") is None and self._sam_client() is not None and prompts:
                    _std_colors = (
                        "red", "blue", "green", "yellow", "orange",
                        "purple", "pink", "white", "black", "gray", "grey", "brown",
                    )
                    _seen_fb: set[str] = {p.lower() for p in prompts}
                    _color_fb: list[str] = []
                    for _p in prompts:
                        _toks = _p.lower().split()
                        if _toks and _toks[0] in _std_colors:
                            for _gen in (f"{_toks[0]} object", f"{_toks[0]} block"):
                                if _gen not in _seen_fb:
                                    _seen_fb.add(_gen)
                                    _color_fb.append(_gen)
                    _fb_dets: list[tuple[str, float, np.ndarray]] = []
                    if _color_fb and optional_pass_has_time():
                        _fb_dets = self._run_sam3_chunked(
                            rgbd["rgb"], _color_fb[:8], threshold,
                            abort_on_stop=abort_on_stop, live_deadline=live_deadline,
                        )
                    if not _fb_dets and optional_pass_has_time():
                        _shape_fb = [s for s in ("block", "bar", "cylinder", "box", "cube") if s not in _seen_fb]
                        if _shape_fb:
                            _fb_dets = self._run_sam3_chunked(
                                rgbd["rgb"], _shape_fb[:8], max(0.25, threshold - 0.15),
                                abort_on_stop=abort_on_stop, live_deadline=live_deadline,
                            )
                    if _fb_dets:
                        _ingest_clustered(self._merge_camera_detections(_fb_dets, vocab), from_sam=True)
        else:
            # Pre-detected Robot Port format (``imaging != 'rgbd'``)
            for det in frame.get("detections") or []:
                self._check_stop(abort_on_stop)
                cam_id = det.get("camera") or self._primary_camera
                if cam_id not in cameras:
                    continue
                cam_pose = self._camera_pose(cam_id, joints=frame.get("joints"), odometry=frame.get("odometry"))
                world = pose_compose(cam_pose, det["pose"])
                pos = np.asarray(world["p"], float)
                yaw = yaw_from_quat(world["q"])
                size = np.asarray(det.get("size", [0.1, 0.1, 0.1]), float)
                cat = str(det.get("category", "object"))
                probs = dict(det.get("categories") or {cat: float(det.get("confidence", 0.9))})
                records.append({
                    "category": cat,
                    "categories": probs,
                    "confidence": float(probs.get(cat, 0.9)),
                    "prompts": [cat],
                    "prompt_scores": {cat: float(probs.get(cat, 0.9))},
                    "center": pos,
                    "size": size,
                    "yaw": yaw,
                    "top_z": float(pos[2] + size[2] / 2.0),
                    "bottom_z": float(pos[2] - size[2] / 2.0),
                    "interior_z": det.get("interiorZ"),
                    "rim_z": det.get("rimZ"),
                    "color": str(det.get("color") or "gray"),
                    "affordances": list(det.get("affordances") or (["support-surface"] if cat in _SUPPORT_CATS else ["graspable", "support-surface"])),
                    "range": float(det.get("range", np.linalg.norm(det["pose"]["p"]))),
                    "camera": cam_id,
                    "uncertainty_m": float(det.get("uncertaintyM", 0.01)),
                    "points": np.array([pos], float),
                })

        self._check_stop(abort_on_stop)
        _check_live_observation_deadline(live_deadline)
        promoted = self._fuse_frame_instances(records, stamp, held_pos=held_pos)
        if run_vlm and cam_frames:
            self._check_stop(abort_on_stop)
            _check_live_observation_deadline(live_deadline)
            if targeted_live_scan:
                with self._lock:
                    vlm_targets = list(self.objects.values())
            else:
                vlm_targets = promoted
            extra_vlm = self._apply_vlm_grounding(
                cam_frames,
                vlm_targets,
                self._vlm_requested_prompts(extra),
                vocab,
                threshold=threshold,
                deadline_t0=deadline_t0,
                live_deadline=live_deadline,
                abort_on_stop=abort_on_stop,
            )
            if extra_vlm:
                promoted.extend(extra_vlm)
        _check_live_observation_deadline(live_deadline)
        # Demote unverified low-confidence tabletop-container phantoms whose center lies underneath a main counter
        with self._lock:
            sup_zs_p = [
                float(o.top_z)
                for o in self.objects.values()
                if o.category in _SUPPORT_CATS and float(max(o.size[0], o.size[1])) >= 0.40
            ]
            if sup_zs_p:
                main_sup_p = max(sup_zs_p)
                for o in self.objects.values():
                    if (
                        not o.vlm_verified
                        and o.on is None
                        and o.category in ("bowl", "plate", "cup", "mug", "dish")
                        and float(o.center[2]) < main_sup_p - 0.03
                        and max((float(v) for v in o.prompt_scores.values()), default=0.0) < 0.25
                    ):
                        o.category = "recess"
                        o.categories = {"recess": 0.25}
                        o.affordances = []
        # Universal primary-color RGB-D fallback on sparse tabletop scenes (runs even if VLM times out)
        req_col_prompts = self._vlm_requested_prompts(extra)
        if cam_frames and req_col_prompts and len(self.objects) <= 6:
            with self._lock:
                chk_objs = list(self.objects.values())
            primary_cids = [c for c in cam_frames if not any(w in c.lower() for w in ("hand", "wrist", "grip"))] or list(cam_frames.keys())
            for fb_cid in primary_cids[:1]:
                rgbd_m = self._last_rgbd.get(fb_cid)
                if rgbd_m is None:
                    continue
                rgb_m = rgbd_m["rgb"]
                depth_m = rgbd_m["depth"]
                fovy_m = float(rgbd_m["fovy"])
                hdr_m = rgbd_m.get("header") or {}
                cam_pose_m = self._camera_pose(fb_cid, joints=hdr_m.get("joints"), odometry=hdr_m.get("odometry"))
                self_boxes_m = self._body_boxes(joints=hdr_m.get("joints"), odometry=hdr_m.get("odometry"))
                r_ch = rgb_m[:, :, 0].astype(np.int16)
                g_ch = rgb_m[:, :, 1].astype(np.int16)
                b_ch = rgb_m[:, :, 2].astype(np.int16)
                color_masks = {
                    "red": (r_ch >= 120) & (g_ch <= 60) & (b_ch <= 60) & (r_ch - np.maximum(g_ch, b_ch) >= 75),
                    "green": (g_ch >= 130) & (r_ch <= 60) & (b_ch <= 60) & (g_ch - np.maximum(r_ch, b_ch) >= 70),
                    "blue": (b_ch >= 130) & (r_ch <= 60) & (g_ch <= 60) & (b_ch - np.maximum(r_ch, g_ch) >= 70),
                    "yellow": (r_ch >= 160) & (g_ch >= 150) & (b_ch <= 60),
                    "orange": (r_ch >= 190) & (g_ch >= 75) & (g_ch <= 155) & (b_ch <= 50),
                }
                seen_ckeys: set[str] = set()
                added_fb: list[_TrackedObject] = []
                for mp in req_col_prompts:
                    if not str(mp).strip():
                        continue
                    c_key = next((c for c in color_masks if c in _tokens(mp)), None)
                    if c_key is None or c_key in seen_ckeys:
                        continue
                    if any((str(o.color or "").strip().lower() == c_key) or (c_key in _tokens(o.category)) for o in chk_objs):
                        continue
                    seen_ckeys.add(c_key)
                    cmask = color_masks[c_key]
                    if int(cmask.sum()) < 2:
                        continue
                    bp_c = self._backproject_mask(
                        cam_pose_m, fovy_m, depth_m, rgb_m, cmask, self_boxes_m, None,
                        is_support=False, min_points=2,
                    )
                    if bp_c is None:
                        continue
                    pts_c = bp_c[0]
                    if mp not in vocab:
                        vocab[mp] = _prompt_to_category(mp, vocab)
                    cat_c = _canonicalize_vlm_category(vocab[mp])
                    ctr_c = np.median(pts_c, axis=0).astype(float)
                    sz_c = np.maximum(pts_c.max(axis=0) - pts_c.min(axis=0), np.array([0.04, 0.04, 0.04]))
                    with self._lock:
                        new_eid = f"e:{next(self._next_eid)}"
                        new_obj = _TrackedObject(
                            id=new_eid,
                            category=cat_c,
                            categories={cat_c: 0.92},
                            prompts=[mp],
                            prompt_scores={mp: 0.85},
                            center=ctr_c,
                            size=sz_c,
                            yaw=0.0,
                            top_z=float(ctr_c[2] + 0.5 * sz_c[2]),
                            bottom_z=float(ctr_c[2] - 0.5 * sz_c[2]),
                            interior_z=None,
                            rim_z=None,
                            color=c_key,
                            affordances=["graspable"],
                            confidence=0.85,
                            uncertainty_m=0.015,
                            last_seen=stamp,
                            camera=fb_cid,
                            points=pts_c,
                            vlm_verified=True,
                            vlm_label=cat_c,
                            vlm_camera=fb_cid,
                        )
                        self.objects[new_eid] = new_obj
                        added_fb.append(new_obj)
                        chk_objs.append(new_obj)
                        self.version += 1
                if added_fb:
                    self._update_relations()
                    promoted.extend(added_fb)
        sum_objs = {o["id"]: o for o in self.summary()["objects"]}
        seen_ids = set()
        for obj in promoted:
            if obj.id in seen_ids:
                continue
            seen_ids.add(obj.id)
            visible.append({
                "id": obj.id,
                "category": obj.category,
                "confidence": round(obj.confidence, 2),
                "rangeM": round(float(np.linalg.norm(obj.center - self._camera_pose(obj.camera)["p"])), 2),
                "camera": obj.camera,
                "position": [round(float(v), 3) for v in obj.center],
                "sizeM": [round(float(v), 3) for v in obj.size],
                **({"notes": obj.notes} if obj.notes else {}),
                **({"vlmVerified": True} if obj.vlm_verified else {}),
            })
        out = {
            "t": round(stamp, 3),
            "visible": visible,
            "objects": [sum_objs[oid] for oid in seen_ids if oid in sum_objs],
        }
        if image_paths:
            out["imagePaths"] = image_paths
        return out

    # ------------------------------------------------------------------ query / state / observe / candidates
    def _vertical_rank(self, obj: _TrackedObject) -> str | None:
        """Rank objects in a same-family group with pairwise-close XY centers."""
        def family(category: str) -> str:
            category = _strip_adjective_modifiers(_canonicalize_vlm_category(category))
            if _is_drawer_cat(category) and not _is_handle_cat(category):
                return "drawer"
            if _is_shelf_cat(category) or {"shelf", "compartment"}.intersection(_tokens(category)):
                return "shelf"
            return category

        held = {self.held_id, self.holding_left, self.holding_right}
        obj_family = family(obj.category)
        peers = [o for o in self.objects.values() if o.id not in held and family(o.category) == obj_family]
        groups: list[list[_TrackedObject]] = []
        for peer in sorted(peers, key=lambda o: (o.center[0], o.center[1], o.id)):
            for group in groups:
                if all(math.hypot(*(peer.center[:2] - other.center[:2])) <= 0.25 for other in group):
                    group.append(peer)
                    break
            else:
                groups.append([peer])
        for group in groups:
            if len(group) < 2 or not any(o.id == obj.id for o in group):
                continue
            stack = sorted(group, key=lambda o: (o.center[2], o.id))
            if float(stack[-1].center[2] - stack[0].center[2]) + 1e-9 < 0.04:
                return None
            if stack[0].id == obj.id:
                return "bottom"
            if stack[-1].id == obj.id:
                return "top"
            return "middle"
        return None

    def _spatial_context(self, obj: _TrackedObject) -> str:
        """Describe support, landmarks, vertical rank, peer elevation, and enclosure interiors."""
        surfaces = _TABLETOP_SUPPORT_CATS - {"shelf", "cabinet_shelf"}
        excluded = surfaces | _STRUCTURAL_CATS | _BG_ARCHITECTURAL_CATS
        held = {self.held_id, self.holding_left, self.holding_right}
        if obj.id in held:
            return ""
        parts = []
        if not _cat_matches_any(obj.category, _STRUCTURAL_CATS | _BG_ARCHITECTURAL_CATS):
            if vertical := self._vertical_rank(obj):
                parts.append(f"vertical={vertical}")
        if _cat_matches_any(obj.category, excluded):
            return " ".join(parts)
        parent = self.objects.get(obj.on) if obj.on is not None else None
        elevated_cm = None
        enclosures = []
        if "graspable" in obj.affordances:
            peers = [o for o in self.objects.values() if o.id != obj.id and o.id not in held]
            category = _canonicalize_vlm_category("_".join(_tokens(obj.category)))
            lowest = min(
                (peer.bottom_z for peer in peers
                 if "graspable" in peer.affordances
                 and _canonicalize_vlm_category("_".join(_tokens(peer.category))) == category),
                default=obj.bottom_z,
            )
            dz = obj.bottom_z - lowest
            if dz + 1e-9 >= 0.035:
                elevated_cm = int(round(dz * 100))

            enclosure_categories = _APPLIANCE_CAVITY_CATS | {"cabinet", "cupboard"}
            support_categories = _SUPPORT_CATS | _CONTAINER_CATS | _OPENABLE_CATS | {"appliance", "caddy", "carton"}
            supports = []
            infer_support = obj.on is None or (parent is not None and _cat_matches_any(parent.category, surfaces))
            for peer in peers:
                dx, dy = obj.center[:2] - peer.center[:2]
                peer_cat = "_".join(_tokens(peer.category))
                if (
                    (_cat_matches_any(peer_cat, enclosure_categories)
                     or (_is_drawer_cat(peer_cat) and not _is_handle_cat(peer_cat)))
                    and peer.bottom_z - 0.02 <= obj.center[2] <= peer.top_z - 0.015
                ):
                    cosine, sine = math.cos(peer.yaw), math.sin(peer.yaw)
                    if (
                        abs(cosine * dx + sine * dy) <= peer.size[0] / 2 + 0.04
                        and abs(-sine * dx + cosine * dy) <= peer.size[1] / 2 + 0.04
                    ):
                        enclosures.append(peer)
                        continue
                if (
                    infer_support and peer.bottom_z < obj.bottom_z and peer.center[2] < obj.center[2]
                    and not _cat_matches_any(peer_cat, excluded)
                    and (_cat_matches_any(peer_cat, support_categories)
                         or {"support-surface", "container"}.intersection(peer.affordances))
                ):
                    gap = abs(obj.bottom_z - peer.top_z)
                    distance = math.hypot(dx, dy)
                    if gap <= 0.06 and distance <= max(0.10, 0.65 * max(peer.size[:2])):
                        supports.append((gap, distance, peer.id, peer))
            if supports:
                parent = min(supports)[-1]
        if parent is not None and not _cat_matches_any(parent.category, excluded):
            parts.append(f"on={parent.id}({parent.category})")

        nearby = []
        for landmark in self.objects.values():
            if landmark.id in (obj.id, obj.on) or landmark is parent or landmark.id in held or _cat_matches_any(landmark.category, excluded):
                continue
            delta = landmark.center - obj.center
            distance2 = float(delta @ delta)
            if distance2 > 0.30 ** 2 or self._obb_overlap_2d(
                *obj.center[:2], *(obj.size[:2] / 2), obj.yaw,
                *landmark.center[:2], *(landmark.size[:2] / 2), landmark.yaw,
            ):
                continue
            nearby.append((distance2, landmark.id, landmark))
        if nearby:
            dist2, _, nearest = min(nearby)
            parts.append(f"near={nearest.id}({nearest.category},{math.sqrt(dist2) * 100:.0f}cm)")

        anchors = sorted((row for row in nearby if row[0] <= 0.25 ** 2), key=lambda row: row[1])
        best = None
        for (dist_a, id_a, a), (dist_b, id_b, b) in itertools.combinations(anchors, 2):
            axis = b.center - a.center
            length2 = float(axis @ axis)
            if length2 <= 1e-9:
                continue
            offset = obj.center - a.center
            fraction = float(offset @ axis) / length2
            if not 0.0 < fraction < 1.0:
                continue
            residual = offset - fraction * axis
            perpendicular2 = float(residual @ residual)
            if perpendicular2 <= 0.06 ** 2:
                score = (perpendicular2, max(dist_a, dist_b), id_a, id_b)
                if best is None or score < best[0]:
                    best = (score, a, b)
        if best is not None:
            _, a, b = best
            parts.append(f"between=({a.id}:{a.category},{b.id}:{b.category})")
        if elevated_cm is not None:
            parts.append(f"elevated=+{elevated_cm}cm")
        for enclosure in sorted(enclosures, key=lambda peer: peer.id):
            parts.append(f"inside={enclosure.id}({enclosure.category})")
        return " ".join(parts)

    @staticmethod
    def _referent_rank(objs: list[_TrackedObject], operator: str, anchors: list[str],
                       *, eligible_ids: set[str] | None = None) -> tuple[str | None, bool]:
        """Return the best eligible referent and whether the geometry is inconclusive."""
        op = str(operator).strip().lower()
        by_id = {obj.id: obj for obj in objs}
        expected = 2 if op == "between" else 1
        if len(anchors) != expected or len(set(anchors)) != expected or any(a not in by_id for a in anchors):
            return None, True
        anchor = by_id[anchors[0]]
        peers = [
            obj for obj in objs if obj.id not in anchors
            and (obj.id in eligible_ids if eligible_ids is not None
                 else op in ("on", "in") or obj.category == anchor.category)
        ]
        scores: list[tuple[float, str]] = []
        if op == "between":
            a, b = anchor.center[:2], by_id[anchors[1]].center[:2]
            vector = b - a
            length2 = float(np.dot(vector, vector))
            if length2 <= 1e-9:
                return None, True
            for obj in peers:
                fraction = float(np.dot(obj.center[:2] - a, vector) / length2)
                if not 0.0 < fraction < 1.0:
                    continue
                projection = a + fraction * vector
                perpendicular = float(np.linalg.norm(obj.center[:2] - projection))
                if perpendicular <= 0.06:
                    scores.append((perpendicular + abs(fraction - 0.5) * 0.25, obj.id))
        elif op in ("beside", "on", "in"):
            for obj in peers:
                distance = float(np.linalg.norm(obj.center[:2] - anchor.center[:2]))
                if op == "beside":
                    if distance > 0.30:
                        continue
                    if np.all(np.abs(obj.center[:2] - anchor.center[:2]) < (obj.size[:2] + anchor.size[:2]) / 2):
                        continue
                    score = distance
                else:
                    dx, dy = obj.center[:2] - anchor.center[:2]
                    c, s = math.cos(anchor.yaw), math.sin(anchor.yaw)
                    inside = abs(dx * c + dy * s) <= anchor.size[0] / 2 and abs(dy * c - dx * s) <= anchor.size[1] / 2
                    if not inside:
                        continue
                    rim = anchor.rim_z if anchor.rim_z is not None else anchor.top_z
                    interior = (anchor.interior_z is not None and obj.center[2] < rim - 0.015
                                and abs(obj.bottom_z - anchor.interior_z) <= 0.06)
                    if op == "in":
                        if anchor.interior_z is None or not interior:
                            continue
                        score = abs(obj.bottom_z - anchor.interior_z)
                    else:
                        score = abs(obj.bottom_z - anchor.top_z)
                        if interior or score > 0.06:
                            continue
                scores.append((score, obj.id))
        else:
            return None, True
        scores.sort()
        if not scores:
            return None, True
        ambiguous = len(scores) > 1 and abs(scores[1][0] - scores[0][0]) <= max(0.03, 0.12 * max(scores[0][0], 0.1))
        return scores[0][1], ambiguous

    def _obj_to_summary(self, obj: _TrackedObject, stamp: float) -> dict:
        out = {
            "id": obj.id,
            "category": obj.category,
            "categoryConfidence": round(float(obj.categories.get(obj.category, obj.confidence)), 3),
            "categories": {k: round(float(v), 4) for k, v in obj.categories.items()},
            "position": [round(float(v), 3) for v in obj.center],
            "yawDeg": round(math.degrees(obj.yaw), 1),
            "uncertaintyM": round(float(obj.uncertainty_m), 4),
            "sizeM": [round(float(v), 3) for v in obj.size],
            "extentM": [round(float(v), 3) for v in obj.size],
            "topM": round(float(obj.top_z), 3),
            "bottomM": round(float(obj.bottom_z), 3),
            "on": obj.on,
            "existence": round(float(obj.existence), 3),
            "lastSeenAgoS": round(max(0.0, stamp - obj.last_seen), 2),
            "affordances": list(obj.affordances),
            "color": obj.color,
        }
        if context := self._spatial_context(obj):
            out["spatialContext"] = context
        if obj.interior_z is not None:
            out["interiorZM"] = round(float(obj.interior_z), 3)
            out["rimM"] = round(float(obj.rim_z if obj.rim_z is not None else obj.top_z), 3)
        if obj.prompts:
            out["prompts"] = list(obj.prompts)
        if obj.label is not None:
            out["label"] = obj.label
        note_text = str(obj.notes or "").strip()
        is_lever = self._is_lever_control(obj)
        if is_lever:
            for aff_name in ("lever_actuatable", "openable"):
                if aff_name not in out["affordances"]:
                    out["affordances"].append(aff_name)
            lever_hint = (
                f"lever-actuatable control: invoke skill 'open' to activate/turn on or 'close' to deactivate/turn off {obj.id} "
                f"(actuates lever via contact-following sweep; do not invoke 'pick')"
            )
            note_text = f"{note_text}; {lever_hint}" if note_text else lever_hint
        elif _is_pure_pressable_obj(obj):
            press_hint = (
                f"pressable control: invoke skill 'pick' or 'close' on {obj.id} directly "
                f"(auto-docks to panel & refines via eye-in-hand camera)"
            )
            note_text = f"{note_text}; {press_hint}" if note_text else press_hint
        if self.is_dual_arm:
            if self.holding_left == obj.id and self.holding_right is None:
                ho_hint = (
                    f"currently held by left arm: right arm can directly pick {obj.id} "
                    f"(arm='R') for mid-air bimanual handover without placing it back on the table first"
                )
                note_text = f"{note_text}; {ho_hint}" if note_text else ho_hint
            elif self.holding_right == obj.id and self.holding_left is None:
                ho_hint = (
                    f"currently held by right arm: left arm can directly pick {obj.id} "
                    f"(arm='L') for mid-air bimanual handover without placing it back on the table first"
                )
                note_text = f"{note_text}; {ho_hint}" if note_text else ho_hint
        if note_text:
            out["notes"] = note_text
        if obj.vlm_verified:
            out["vlmVerified"] = True
        return out

    @staticmethod
    def _sanitize_size_notes(note_text: str, label: str, descriptor: str) -> str:
        conflict_map = {
            "largest": frozenset({"small", "smaller", "smallest", "tiny", "mini", "medium", "middle", "mid"}),
            "larger": frozenset({"small", "smaller", "smallest", "tiny", "mini", "medium", "middle", "mid"}),
            "smallest": frozenset({"large", "larger", "largest", "big", "bigger", "biggest", "medium", "middle", "mid"}),
            "smaller": frozenset({"large", "larger", "largest", "big", "bigger", "biggest", "medium", "middle", "mid"}),
            "middle": frozenset({"small", "smaller", "smallest", "tiny", "mini", "large", "larger", "largest", "big", "bigger", "biggest"}),
        }
        bad = conflict_map.get(label, frozenset())
        cleaned = str(note_text or "").strip()
        if cleaned and bad:
            cleaned = re.sub(
                r"\b(?:" + "|".join(sorted(bad)) + r")\b",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:")
        prefix = f"size={descriptor}"
        return f"{prefix}; {cleaned}" if cleaned else prefix

    def _annotate_relative_sizes(self, objects: list[dict]) -> list[dict]:
        if not objects:
            return objects
        with self._lock:
            tracked = list(self.objects.values())
        pool_items: dict[str, tuple[str, str, Any]] = {}
        for to in tracked:
            cat = _canonicalize_vlm_category(str(to.category or ""))
            is_broad = _cat_matches_any(cat, _TABLETOP_SUPPORT_CATS) and max(float(to.size[0]), float(to.size[1])) >= 0.45
            if "graspable" in (to.affordances or ()) and not is_broad and cat:
                pool_items[to.id] = (to.id, cat, to.size.tolist())
        for obj in objects:
            oid = str(obj.get("id") or "")
            if oid and oid not in pool_items:
                affs = obj.get("affordances") or ()
                sz = obj.get("sizeM") or obj.get("extentM") or (0.0, 0.0, 0.0)
                cat = _canonicalize_vlm_category(str(obj.get("category") or ""))
                is_broad = _cat_matches_any(cat, _TABLETOP_SUPPORT_CATS) and max(float(sz[0]), float(sz[1])) >= 0.45
                if "graspable" in affs and not is_broad and cat:
                    pool_items[oid] = (oid, cat, sz)
        ranks = compute_relative_size_ranks(list(pool_items.values()))
        for obj in objects:
            sr = ranks.get(str(obj.get("id") or ""))
            if sr is not None:
                obj["sizeRank"] = f"{sr['rank']}/{sr['count']} ({sr['label']})"
                obj["sizeOrder"] = sr["rank"]
                obj["sameCategoryCount"] = sr["count"]
                obj["notes"] = self._sanitize_size_notes(str(obj.get("notes") or ""), sr["label"], sr["descriptor"])
        return objects

    def _assign_roles(self, objects: list[dict]) -> list[dict]:
        if not objects:
            return objects
        with self._lock:
            roles = assign_roles(objects, self._role_cfg, self._roles)
            self._roles = {oid: role for oid, (role, _) in roles.items()}
        for obj in objects:
            role, conf = roles[obj["id"]]
            obj["role"] = role
            obj["roleConfidence"] = round(float(conf), 3)
        return self._annotate_relative_sizes(objects)

    def _dual_holding_snapshot(self) -> tuple[bool, bool, bool]:
        left_h = bool(self.holding_left is not None or self._is_holding_now(self.gripper_states.get("left")))
        right_h = bool(self.holding_right is not None or self._is_holding_now(self.gripper_states.get("right")))
        any_h = bool(left_h or right_h or self.held_id is not None)
        return any_h, left_h, right_h

    def _available_camera_names(self) -> list[str]:
        names: list[str] = []
        for pool in (getattr(self, "_cameras", None) or {}, getattr(self, "_last_rgbd", None) or {}):
            for cid in pool:
                s = str(cid)
                if s and s not in names:
                    names.append(s)
        return names

    def _primary_camera_name(self) -> str:
        cams = self._available_camera_names()
        prim = getattr(self, "_primary_camera", None)
        if isinstance(prim, str) and prim and (not cams or prim in cams):
            return prim
        if cams:
            return cams[0]
        return "head"

    def _atomic_api_hint(self) -> dict | None:
        url = getattr(self, "_ego_api_url", None)
        if not url:
            return None
        cam = self._primary_camera_name()
        cams = self._available_camera_names() or [cam]
        return {
            "baseUrl": str(url),
            "cameras": cams,
            "note": "Use POST with JSON body (no GET/OPTIONS/openapi; use tools.ego_state() for state).",
            "endpoints": {
                "POST /ego/color-blobs": f'{{"camera":"{cam}","min_saturation":0.35}}',
                "POST /ego/depth-patch": f'{{"camera":"{cam}","u":320,"v":240,"radius_px":6}}',
                "POST /ego/pixel-to-3d": f'{{"camera":"{cam}","u":320,"v":240}}',
                "POST /ego/move-tcp-delta": '{"target_xyz":[x,y,z],"arm":"right"} (or {"dxyz":[dx,dy,dz],"arm":"right"})',
                "POST /ego/gripper": '{"action":"open"|"close","arm":"right"}',
                "POST /ego/base-delta": '{"dx":0.1,"dy":0.0,"dyaw":0.0,"frame":"robot"}',
            },
        }

    def _atomic_api_message(self, hint: dict) -> str:
        base = str(hint.get("baseUrl") or "").rstrip("/")
        cams = hint.get("cameras") or [self._primary_camera_name()]
        cam = str(cams[0]) if cams else self._primary_camera_name()
        cams_str = ",".join(str(c) for c in cams)
        return (
            f"[Slow-Path escape hatch (Use POST with JSON body (no GET/OPTIONS/openapi; use tools.ego_state() for state). cameras=[{cams_str}]): "
            f'POST {base}/ego/color-blobs {{"camera":"{cam}","min_saturation":0.35}}; '
            f'POST /ego/depth-patch {{"camera":"{cam}","u":320,"v":240,"radius_px":6}}; '
            f'POST /ego/pixel-to-3d {{"camera":"{cam}","u":320,"v":240}}; '
            f'POST /ego/move-tcp-delta {{"target_xyz":[x,y,z],"arm":"right"}} (or {{"dxyz":[dx,dy,dz],"arm":"right"}}); '
            f'POST /ego/gripper {{"action":"open"|"close","arm":"right"}}; '
            f'POST /ego/base-delta {{"dx":0.1,"dy":0.0,"dyaw":0.0,"frame":"robot"}}]'
        )

    def _attach_atomic_api_to_job(self, res: dict) -> dict:
        if res.get("state") != "failed" or int(getattr(self, "_consecutive_skill_failures", 0)) < 2:
            return res
        hint = self._atomic_api_hint()
        if hint is None:
            return res
        res["atomicApi"] = hint
        pc = dict(res.get("postcondition") or {})
        pc["atomicApi"] = hint
        res["postcondition"] = pc
        suffix = self._atomic_api_message(hint)
        msg = str(res.get("message") or "")
        if suffix not in msg:
            res["message"] = f"{msg} {suffix}".strip() if msg else suffix
        return res

    def summary(self) -> dict:
        with self._lock:
            objs = [self._obj_to_summary(obj, self.stamp) for obj in self.objects.values()]
            self._assign_roles(objs)
            job = self.current_job.to_dict() if self.current_job else None
            if job is not None and job.get("state") == "failed":
                self._attach_atomic_api_to_job(job)
            vj = {k: round(float(v), 3) for k, v in self._virtual_joints().items()}
            if self.is_dual_arm:
                any_h, left_h, right_h = self._dual_holding_snapshot()
                holding_by_grip = {
                    k: v
                    for k, v in (
                        (self.arm_grippers.get("left", "gripper_left"), self.holding_left),
                        (self.arm_grippers.get("right", "gripper_right"), self.holding_right),
                    )
                    if v is not None
                }
                self_block: dict[str, Any] = {
                    **self._base_view(),
                    "x": round(self.odometry["x"], 3),
                    "y": round(self.odometry["y"], 3),
                    "yawDeg": round(math.degrees(self.odometry["yaw"]), 1),
                    "holding": self.held_id,
                    "holdingByGripper": holding_by_grip,
                    "holdingLeft": self.holding_left,
                    "holdingRight": self.holding_right,
                    "activeArm": self.active_arm,
                    "gripper": {
                        "holding": any_h,
                        "left_holding": left_h,
                        "right_holding": right_h,
                    },
                    "joints": vj,
                }
                if self.holding_left is not None and self.holding_right is None:
                    self_block["handoverNote"] = (
                        f"left arm holds {self.holding_left}; right arm can directly pick {self.holding_left} "
                        f"(arm='R') for mid-air bimanual handover without placing it back on the table first"
                    )
                elif self.holding_right is not None and self.holding_left is None:
                    self_block["handoverNote"] = (
                        f"right arm holds {self.holding_right}; left arm can directly pick {self.holding_right} "
                        f"(arm='L') for mid-air bimanual handover without placing it back on the table first"
                    )
            else:
                holding_by_grip = {self.spec.gripper_link: self.held_id} if self.held_id else {}
                self_block = {
                    **self._base_view(),
                    "x": round(self.odometry["x"], 3),
                    "y": round(self.odometry["y"], 3),
                    "yawDeg": round(math.degrees(self.odometry["yaw"]), 1),
                    "holding": self.held_id,
                    "holdingByGripper": holding_by_grip,
                    "joints": vj,
                }
            res = {
                "version": self.version,
                "t": round(self.stamp, 3),
                "self": self_block,
                "objects": objs,
                "dropped": list(self.dropped_records[-20:]),
                "currentSkill": job,
                "perception": self.perception_mode,
                "runtimeError": self.last_error,
                "faceCaptureError": self.face_error,
            }
            if self._world_ledger is not None:
                res["worldIcl"] = self._world_ledger.summary()
            if self.perception_mode == "rgbd-segmenter":
                res["segmentation"] = dict(self.segmentation)
            if _assembly_enabled():
                res["assemblyProfile"] = "toy"
            needs_escape = (
                len(objs) == 0
                or (
                    job is not None
                    and job.get("state") == "failed"
                    and self._consecutive_skill_failures >= 2
                )
            )
            if needs_escape:
                hint = self._atomic_api_hint()
                if hint is not None:
                    res["atomicApi"] = hint
                    alerts = list(res.get("alerts") or [])
                    alert_entry: dict[str, Any] = {
                        "kind": "atomicApi",
                        "message": self._atomic_api_message(hint),
                        "atomicApi": hint,
                    }
                    alerts.append(alert_entry)
                    res["alerts"] = alerts
            return res

    def ego_state(self) -> SceneState:
        with self._lock:
            if self.is_dual_arm:
                any_h, left_h, right_h = self._dual_holding_snapshot()
                l_state = (self.gripper_states.get("left") or {}).get("state") or ("closed" if left_h else "open")
                r_state = (self.gripper_states.get("right") or {}).get("state") or ("closed" if right_h else "open")
                all_state = "closed" if (l_state == "closed" or r_state == "closed") else "open"
                self_vars = {
                    "gripper": Est(
                        value={
                            "state": all_state,
                            "holding": any_h,
                            "left_holding": left_h,
                            "right_holding": right_h,
                            "left_held": self.holding_left,
                            "right_held": self.holding_right,
                        },
                        t=self.stamp,
                    ),
                    "gripper_left": Est(value=l_state, t=self.stamp),
                    "gripper_right": Est(value=r_state, t=self.stamp),
                    "holding": Est(value=any_h, t=self.stamp),
                    "left_holding": Est(value=left_h, t=self.stamp),
                    "right_holding": Est(value=right_h, t=self.stamp),
                }
            else:
                self_vars = {"gripper": Est(value=self.gripper_state.get("state") or "open", t=self.stamp)}
            me = Entity(
                id=SELF_ID,
                role="robot",
                category=exact(self.spec.embodiment),
                pose=Est(value=self._base_pose(), t=self.stamp),
                body=RigidTree(root=exact("planar"), links=[], joints=[]),
                state_vars=self_vars,
            )
            entities = [me]
            relations = []
            for obj in self.objects.values():
                cov = [obj.uncertainty_m ** 2] * 3 + [0.0] * 6
                state_vars = {"color": Est(value=obj.color, t=obj.last_seen)}
                if context := self._spatial_context(obj):
                    state_vars["spatialContext"] = Est(value=context, t=self.stamp)
                lk = Link(
                    id="body",
                    name=obj.category,
                    geometry={"collision": [primitive("box", obj.size.tolist())]},
                    affordances=[exact(a) for a in obj.affordances],
                )
                entities.append(Entity(
                    id=obj.id,
                    role=obj.category,
                    category=Est(value=obj.category, unc={"p": dict(obj.categories)}, t=obj.last_seen),
                    pose=Est(
                        value=pose(obj.center.tolist(), quat_from_yaw(obj.yaw)),
                        unc={"cov": cov},
                        t=obj.last_seen,
                    ),
                    body=RigidTree(root=exact("free"), links=[lk], joints=[]),
                    existence=obj.existence,
                    state_vars=state_vars,
                ))
                if obj.on is not None:
                    relations.append(Relation("supported-by", {"entity": obj.id}, {"entity": obj.on}, derived=True))
                if self.is_dual_arm:
                    if obj.id == self.holding_left:
                        relations.append(Relation(
                            "attached", {"entity": obj.id},
                            {"entity": SELF_ID, "link": self.arm_grippers.get("left", "gripper_left")},
                            derived=True,
                        ))
                    if obj.id == self.holding_right and obj.id != self.holding_left:
                        relations.append(Relation(
                            "attached", {"entity": obj.id},
                            {"entity": SELF_ID, "link": self.arm_grippers.get("right", "gripper_right")},
                            derived=True,
                        ))
                elif obj.id == self.held_id:
                    relations.append(Relation("attached", {"entity": obj.id},
                                              {"entity": SELF_ID, "link": self.spec.gripper_link}, derived=True))
            return SceneState(mode="ego", stamp=self.stamp, version=self.version, self_id=SELF_ID,
                              entities=entities, relations=relations)

    @staticmethod
    def _matches_category(obj: _TrackedObject, sought: str) -> float:
        q_toks = _tokens(sought)
        if not q_toks or _conflicts_with_observed_color(obj, sought):
            return 0.0
        q_cat = "_".join(q_toks)
        q_head = q_toks[-1]
        best = 0.0
        names = [obj.category, *(obj.label and [obj.label] or []), *(obj.vlm_label and [obj.vlm_label] or []), *obj.categories.keys(), *obj.prompts]
        q_colors = set(q_toks) & _COLOR_MODIFIER_WORDS
        obj_color_tok = str(obj.color or "").strip().lower()
        name_colors = {
            t for name in names for t in _tokens(name) if t in _COLOR_MODIFIER_WORDS
        }
        if obj_color_tok and obj_color_tok not in ("unknown", "none", "gray", "grey"):
            name_colors.add(obj_color_tok)
        color_conflict = bool(q_colors and name_colors and not (q_colors & name_colors))
        for name in names:
            n_toks = _tokens(name)
            n_cat = "_".join(n_toks)
            if not n_cat:
                continue
            if n_cat == q_cat or name.lower() == sought.lower():
                best = max(best, float(obj.categories.get(name, obj.prompt_scores.get(name, obj.confidence))))
            elif q_cat in n_cat or (
                n_cat in q_cat and (not q_colors or q_colors <= (set(n_toks) | name_colors))
            ):
                best = max(best, 0.75 * float(obj.categories.get(name, obj.confidence)))
            elif q_head in n_toks or (set(q_toks) & set(n_toks)):
                overlap = len(set(q_toks) & set(n_toks)) / max(len(set(q_toks)), 1)
                best = max(best, 0.65 * overlap * float(obj.confidence))
        if obj.color and obj.color.lower() in q_toks and (set(q_toks) - {obj.color.lower()}) & set(_tokens(obj.category)):
            best = max(best, 0.85 * obj.confidence)
        if color_conflict:
            best = min(best, 0.25)
        if best <= 0.05 and obj.notes:
            note_toks = set(_tokens(obj.notes))
            if set(q_toks) <= note_toks:
                best = max(best, 0.60 * obj.confidence)
        return best

    def _spatial_side_ranks(self, objs: list[_TrackedObject], sought: str) -> tuple[str | None, dict[str, float]]:
        """Rank comparable front-bank objects spatially along robot-left/right when sought uses 'left'/'right'."""
        q_toks = _tokens(sought)
        has_left, has_right = "left" in q_toks, "right" in q_toks
        if has_left == has_right:
            return None, {}
        base_toks = [t for t in q_toks if t not in ("left", "right")]
        if not base_toks:
            return None, {}
        side = "left" if has_left else "right"
        base_name = " ".join(base_toks)
        base_drawer = ("drawer" in base_toks)
        base_door = any(t in ("door", "cabinet", "fridge") for t in base_toks)
        candidates_p: list[_TrackedObject] = []
        for o in objs:
            if o.id == self.held_id or _cat_matches_any(o.category, _STRUCTURAL_CATS):
                continue
            if base_drawer and not (_is_drawer_cat(o.category) and not _is_handle_cat(o.category)):
                continue
            if base_door and not base_drawer and _is_drawer_cat(o.category):
                continue
            if self._matches_category(o, base_name) < 0.35:
                continue
            candidates_p.append(o)
        if len(candidates_p) < 2:
            return side, {}
        max_ext = max(max(float(o.size[0]), float(o.size[1])) for o in candidates_p)
        if max_ext >= 0.22:
            full_peers = [o for o in candidates_p if max(float(o.size[0]), float(o.size[1])) >= max(0.18, 0.52 * max_ext)]
            if len(full_peers) >= 2:
                candidates_p = full_peers
        rx, ry = float(self.odometry.get("x", 0.0)), float(self.odometry.get("y", 0.0))
        ryaw = float(self.odometry.get("yaw", 0.0))
        fx, fy = math.cos(ryaw), math.sin(ryaw)
        lx, ly = -fy, fx
        front_peers = [
            (o, (float(o.center[0]) - rx) * fx + (float(o.center[1]) - ry) * fy, (float(o.center[0]) - rx) * lx + (float(o.center[1]) - ry) * ly)
            for o in candidates_p
        ]
        pos_fwd = [item for item in front_peers if item[1] > 0.05]
        if len(pos_fwd) >= 2:
            min_f = min(item[1] for item in pos_fwd)
            same_bank = [item for item in pos_fwd if item[1] <= min_f + 0.85]
            local_bank = [item for item in same_bank if abs(item[2]) <= 1.25]
            if len(local_bank) >= 2:
                front_peers = local_bank
            elif len(same_bank) >= 2:
                front_peers = same_bank
        front_peers.sort(key=lambda item: item[2], reverse=(side == "left"))
        n = len(front_peers)
        return side, {item[0].id: round((n - 1 - idx) / max(1, n - 1), 3) for idx, item in enumerate(front_peers)}

    def query(
        self, category: str | None = None, near: str | None = None, radius: float | None = None,
        operator: str | None = None, anchors: list[str] | None = None,
    ) -> list[dict]:
        """Find tracked objects and bound any targeted refresh by the live observation budget."""
        deadline_t0 = time.monotonic()
        if isinstance(category, str) and category.strip():
            if not self._lock.acquire(timeout=0.05):
                raise HttpError(503, "Ego is busy, retry the query")
            try:
                has_match = any(self._matches_category(o, category) > 0.05 for o in self.objects.values())
            finally:
                self._lock.release()
            if not has_match and self._sam_client() is not None:
                self._refresh_live(deadline_t0, candidate_target=category.strip())

        if not self._lock.acquire(timeout=0.05):
            raise HttpError(503, "Ego is busy, retry the query")
        try:
            objs = list(self.objects.values())
            origin = None
            if near is not None:
                if near not in self.objects:
                    raise KeyError(f"unknown entity {near!r}")
                origin = self.objects[near].center
                rad = 1.0 if radius is None else float(radius)
            else:
                rad = math.inf

            side_dir, side_ranks = self._spatial_side_ranks(objs, category) if category else (None, {})
            scored: list[tuple[float, float, _TrackedObject]] = []
            for obj in objs:
                dist = 0.0
                if origin is not None:
                    if obj.id == near:
                        continue
                    dist = float(np.linalg.norm(obj.center[:2] - origin[:2]))
                    if dist > rad:
                        continue
                if category:
                    m = self._matches_category(obj, category)
                    if m <= 0.05:
                        continue
                    eff = m + (0.40 * side_ranks[obj.id] if obj.id in side_ranks else (-0.25 if side_dir and side_ranks else 0.0))
                    scored.append((-eff, dist, obj))
                else:
                    scored.append((0.0, dist, obj))
            scored.sort(key=lambda item: (item[0], item[1]))
            out = [self._obj_to_summary(o, self.stamp) for _, _, o in scored]
            referent_id, referent_ambiguous = None, False
            if operator:
                eligible = {obj.id for _, _, obj in scored}
                referent_id, referent_ambiguous = self._referent_rank(objs, operator, anchors or [], eligible_ids=eligible)
            if referent_id is not None and not referent_ambiguous:
                out.sort(key=lambda item: item["id"] != referent_id)
            elif referent_ambiguous:
                for item in out:
                    item["ambiguous"] = True
                    item["requiresReobserve"] = True
            return self._assign_roles(out)
        finally:
            self._lock.release()

    def _refresh_live(
        self, deadline_t0: float, *, candidate_target: str = "", **kwargs: Any,
    ) -> tuple[dict | None, str | None]:
        """Wait for one live refresh at a time and report when the caller must use tracked objects."""
        deadline = deadline_t0 + _LIVE_OBSERVATION_BUDGET_S
        now = time.monotonic()
        if now >= deadline:
            return None, "budgetExceeded"
        if not self._live_refresh_lock.acquire(blocking=False):
            return None, "busy"
        if candidate_target:
            key = "_".join(_tokens(candidate_target))
            self._target_scan_attempts = {
                p: expires for p, expires in self._target_scan_attempts.items() if expires > now
            }
            prompts = list(kwargs.get("extra_prompts") or ())
            if key not in self._target_scan_attempts:
                if not any("_".join(_tokens(p)) == key for p in prompts):
                    prompts.append(candidate_target)
                self._target_scan_attempts[key] = now + _TARGET_SCAN_COOLDOWN_S
            if not prompts:
                self._live_refresh_lock.release()
                return None, None
            kwargs["extra_prompts"] = prompts
        result: Future[dict] = Future()

        def refresh() -> None:
            try:
                try:
                    _check_live_observation_deadline(deadline)
                    observation = self._refresh_perception(deadline_t0=deadline_t0, live_deadline=deadline, **kwargs)
                    if kwargs.get("force"):
                        self._target_scan_attempts.clear()
                finally:
                    self._live_refresh_lock.release()
            except BaseException as exc:
                result.set_exception(exc)
            else:
                result.set_result(observation)

        worker = threading.Thread(target=refresh, name="ego-live-perception", daemon=True)
        self._live_worker = worker
        try:
            worker.start()
        except BaseException:
            self._live_refresh_lock.release()
            raise
        try:
            observation = result.result(timeout=max(0.0, deadline - time.monotonic()))
            _check_live_observation_deadline(deadline)
            return observation, None
        except TimeoutError:
            return None, "budgetExceeded"

    def observe(self, request: dict | None = None) -> dict:
        """Refresh within the live observation budget.

        When fresh perception is unavailable, return tracked objects and a ``perceptionStatus``.
        """
        t0 = time.monotonic()
        req = request if isinstance(request, dict) else {}
        extra: list[str] = []
        raw_p = req.get("prompts")
        if isinstance(raw_p, list):
            extra.extend(str(x).strip() for x in raw_p if isinstance(x, str) and x.strip())
        elif isinstance(raw_p, str) and raw_p.strip():
            extra.append(raw_p.strip())
        for key in ("query", "category", "name"):
            val = req.get(key)
            if isinstance(val, str) and val.strip():
                extra.append(val.strip())
        res, status = self._refresh_live(
            t0, extra_prompts=extra or None, force=True, save_images=True,
        )
        if res is None:
            objects = []
            if self._lock.acquire(blocking=False):
                try:
                    objects = self._assign_roles([self._obj_to_summary(o, self.stamp) for o in self.objects.values()])
                finally:
                    self._lock.release()
            res = {"t": round(self.stamp, 3), "visible": [], "objects": objects, "perceptionStatus": status}
        if not res.get("objects") and not status:
            hint = self._atomic_api_hint()
            if hint is not None:
                res["atomicApi"] = hint
                alerts = list(res.get("alerts") or [])
                alert_entry: dict[str, Any] = {
                    "kind": "atomicApi",
                    "message": self._atomic_api_message(hint),
                    "atomicApi": hint,
                }
                alerts.append(alert_entry)
                res["alerts"] = alerts
        return res

    def _naming_tables(self) -> tuple[list[dict], dict[str, reflection.Evidence], dict[str, list[str]]]:
        summary_objs = self.summary()["objects"]
        vocab = self._prompt_vocab()
        prompt_words: dict[str, list[str]] = {}
        for p, cat in vocab.items():
            prompt_words.setdefault(cat, [])
            if p not in prompt_words[cat]:
                prompt_words[cat].append(p)
        evidence: dict[str, reflection.Evidence] = {}
        with self._lock:
            for obj in self.objects.values():
                seg_cats: dict[str, float] = {}
                for p, sc in obj.prompt_scores.items():
                    cat = _prompt_to_category(p, vocab)
                    seg_cats[cat] = max(seg_cats.get(cat, 0.0), sc)
                evidence[obj.id] = reflection.Evidence(
                    perceived=dict(obj.categories),
                    segmenter=seg_cats,
                    label=obj.label,
                )
        return summary_objs, evidence, prompt_words

    def candidates(self, request: dict) -> dict:
        """Rank tracked objects, with a bounded live refresh for new prompts."""
        deadline_t0 = time.monotonic()
        name = request.get("name")
        size = request.get("size")
        exclude = request.get("exclude")
        limit = request.get("limit")
        prompts_in = request.get("prompts")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("name must be a non-empty string")
        if size is not None and (not isinstance(size, list) or not 1 <= len(size) <= 3
                                 or not all(isinstance(v, (int, float)) and v > 0 for v in size)):
            raise ValueError("size must list one to three positive dimensions in metres")
        if exclude is not None and (not isinstance(exclude, list) or not all(isinstance(e, str) for e in exclude)):
            raise ValueError("exclude must be a list of entity ids")
        if limit is not None and (not isinstance(limit, int) or limit < 1):
            raise ValueError("limit must be a positive integer")

        ask: list[str] = []
        if isinstance(prompts_in, list):
            ask.extend(str(p).strip() for p in prompts_in if isinstance(p, str) and p.strip())
        status = None
        candidate_target = ""
        if (name or ask) and self._sam_client() is not None:
            if not self._lock.acquire(timeout=0.05):
                return {"candidates": [], "perceptionStatus": "busy"}
            try:
                vocab = self._prompt_vocab()
                keys = _specific_prompt_keys(name or "", vocab)
                adaptive_vlm = VlmConfig.from_env().enabled
                if keys and not any(
                    (
                        _direct_prompt_score(o.sam_prompt_scores, keys, vocab) >= 0.35
                        or (not adaptive_vlm and _direct_prompt_score(o.prompt_scores, keys, vocab) >= 0.35)
                        or (
                            o.vlm_verified
                            and (o.vlm_focused or not adaptive_vlm)
                            and keys & _specific_prompt_keys(o.vlm_label or "", vocab)
                        )
                    )
                    for o in self.objects.values()
                ):
                    candidate_target = name.strip()
            finally:
                self._lock.release()
            if ask or candidate_target:
                _, status = self._refresh_live(deadline_t0, candidate_target=candidate_target, extra_prompts=ask)
        if not self._lock.acquire(timeout=0.05):
            return {"candidates": [], "perceptionStatus": status or "busy"}
        try:
            cands = self._rank_candidates(request, name, size, exclude or (), limit)
        finally:
            self._lock.release()
        return {"candidates": cands, **({"perceptionStatus": status} if status else {})}

    def _rank_candidates(self, request: dict, name: str | None, size: list[float] | None,
                         exclude: list[str] | tuple[str, ...], limit: int | None) -> list[dict]:
        objs, evidence, words = self._naming_tables()
        excluded_ids = set(exclude)
        if name:
            excluded_ids.update(
                obj.id for obj in self.objects.values() if _conflicts_with_observed_color(obj, name)
            )
        operator = str(request.get("operator") or "").strip().lower()
        anchors = request.get("anchors", [])
        if not isinstance(anchors, list) or not all(isinstance(a, str) and a for a in anchors):
            raise ValueError("anchors must be a list of entity ids")
        relational = bool(operator)
        name_tokens = _tokens(name) if name else []
        colors = set(name_tokens) & _COLOR_MODIFIER_WORDS
        vertical_rank = next((_VERTICAL_RANK_WORDS[t] for t in name_tokens if t in _VERTICAL_RANK_WORDS), None)
        rerank = relational or bool(colors) or vertical_rank is not None
        cfg = reflection.ReflectionConfig()
        cands = reflection.candidates(objs, evidence, words, cfg, name, size, excluded_ids,
                                      len(objs) if rerank else limit)
        # Also include token-overlap matches if reflection missed multi-word / unseen prototype prompts
        if name and not cands:
            with self._lock:
                extra_hits = [
                    (self._matches_category(o, name), o)
                    for o in self.objects.values()
                    if o.id not in excluded_ids
                ]
            extra_hits = [(sc, o) for sc, o in extra_hits if sc > 0.05]
            extra_hits.sort(key=lambda x: -x[0])
            sum_map = {o["id"]: o for o in objs}
            for sc, o in extra_hits[: (len(objs) if rerank else limit or cfg.candidate_limit)]:
                so = sum_map.get(o.id)
                if so is None:
                    continue
                cands.append({
                    "id": o.id, "category": o.category, "role": so.get("role"),
                    "extentM": so["extentM"], "color": so["color"], "on": so["on"],
                    "position": so["position"], "lastSeenAgoS": so["lastSeenAgoS"],
                    "perceived": dict(o.categories), "doubts": [],
                    "score": round(float(sc), 3), "why": [f"matched prompt/category '{name}'"],
                })
        if name and cands:
            with self._lock:
                obj_by_id = dict(self.objects)
                side_dir, side_ranks = self._spatial_side_ranks(list(obj_by_id.values()), name)
                sup_zs = [
                    float(o.top_z)
                    for o in obj_by_id.values()
                    if o.category in _SUPPORT_CATS and float(max(o.size[0], o.size[1])) >= 0.40
                ]
                main_sup_z = max(sup_zs) if sup_zs else None
            # Prefer a unique full vessel track over an overlapping narrow rim fragment.
            matching = [o for o in obj_by_id.values() if o.id not in excluded_ids and self._matches_category(o, name) > 0.2]
            for fragment in matching:
                frag_area = float(fragment.size[0] * fragment.size[1])
                if not _is_container_obj(fragment) or min(float(fragment.size[0]), float(fragment.size[1])) > 0.035:
                    continue
                fuller = [o for o in matching if o.id != fragment.id
                          and float(o.size[0] * o.size[1]) >= max(2.0 * frag_area, 0.012)
                          and np.linalg.norm(o.center[:2] - fragment.center[:2]) <= 0.10]
                if len(fuller) == 1:
                    replacement = fuller[0].id
                    cands = [c for c in cands if c.get("id") != fragment.id]
                    if not any(c.get("id") == replacement for c in cands):
                        summary_by_id = {item["id"]: item for item in objs}
                        whole = summary_by_id.get(replacement)
                        if whole is not None:
                            cands.insert(0, {"id": replacement, "category": whole["category"],
                                "role": whole.get("role"), "extentM": whole["extentM"],
                                "color": whole["color"], "on": whole["on"],
                                "position": whole["position"], "lastSeenAgoS": whole["lastSeenAgoS"],
                                "perceived": dict(fuller[0].categories), "doubts": [],
                                "score": 1.0, "why": [f"whole container track, supported by rim fragment {fragment.id}"]})
            # Prefer VLM-verified objects resting on/above workspace surfaces over unverified under-surface phantoms
            if len(cands) >= 2 or colors:
                adjusted = False
                for c in cands:
                    co = obj_by_id.get(c["id"])
                    if co is None:
                        continue
                    why = list(c.get("why") or [])
                    if co.color in colors:
                        c["score"] = round(float(c.get("score", 0.0)) + 0.65, 3)
                        why.append(f"observed color matches {co.color}")
                        adjusted = True
                    if co.vlm_verified:
                        c["score"] = round(float(c.get("score", 0.0)) + 0.30, 3)
                        why.append("VLM-verified appearance")
                        adjusted = True
                    elif main_sup_z is not None and co.on is None and float(co.center[2]) < main_sup_z - 0.03:
                        c["score"] = round(float(c.get("score", 0.0)) - 0.55, 3)
                        why.append("unverified and below main workspace surface")
                        adjusted = True
                    c["why"] = why
                if adjusted:
                    cands.sort(key=lambda c: -float(c.get("score", 0.0)))
            if side_dir and side_ranks:
                best_eid = max(side_ranks, key=side_ranks.get)
                for c in cands:
                    cid = c["id"]
                    why = list(c.get("why") or [])
                    if cid in side_ranks:
                        bonus = 0.60 * side_ranks[cid]
                        c["score"] = round(float(c.get("score", 0.0)) + bonus, 3)
                        if side_ranks[cid] >= 0.99:
                            why.append(f"spatially {side_dir}most among comparable peers in robot frame")
                        else:
                            why.append(f"spatially further opposite {side_dir} than {best_eid} in robot frame")
                    else:
                        c["score"] = round(float(c.get("score", 0.0)) - 0.50, 3)
                        why.append(f"not a full comparable peer for '{name}'")
                    c["why"] = why
                cands.sort(key=lambda c: -float(c.get("score", 0.0)))
            if vertical_rank:
                for c in cands:
                    co = obj_by_id[c["id"]]
                    if self._matches_category(co, name) > 0.2 and (rank := self._vertical_rank(co)):
                        bonus = 0.80 if rank == vertical_rank else -0.60
                        c["score"] = round(float(c["score"]) + bonus, 3)
                        c["why"].append(f"vertical rank is {rank}")
                cands.sort(key=lambda c: -float(c["score"]))
        if relational:
            by_id = {o["id"]: o for o in objs}
            candidate_ids = {c["id"] for c in cands}
            eligible = {
                o.id for o in self.objects.values() if o.id in by_id and o.id not in excluded_ids
                and (self._matches_category(o, name) > 0.2 if name
                     else o.id in candidate_ids if size
                     else o.category not in _STRUCTURAL_CATS)
            }
            if anchors and not name and not size and operator in ("between", "beside"):
                anchor = self.objects.get(anchors[0])
                eligible = {eid for eid in eligible if anchor is not None and self.objects[eid].category == anchor.category}
            ranked_id, ambiguous = self._referent_rank(list(self.objects.values()), operator, anchors, eligible_ids=eligible)
            if ambiguous:
                for candidate in cands:
                    candidate["ambiguous"] = True
                    candidate["requiresReobserve"] = True
            elif ranked_id is not None:
                winner = next((c for c in cands if c["id"] == ranked_id), None)
                if winner is None:
                    obj = by_id[ranked_id]
                    support = by_id.get(obj.get("on"))
                    winner = reflection.describe(obj, evidence.get(ranked_id), words, cfg, support)
                    if name or size:
                        score, why = reflection.match(obj, evidence.get(ranked_id), name, size, cfg, support)
                        winner.update(score=round(score, 3), why=why)
                else:
                    cands.remove(winner)
                winner["relation"] = {"operator": operator, "anchors": anchors}
                winner.setdefault("why", []).append(f"spatially {operator} {' and '.join(anchors)}")
                cands.insert(0, winner)
        cands = cands[:limit or cfg.candidate_limit]
        contexts = {obj["id"]: obj["spatialContext"] for obj in objs if "spatialContext" in obj}
        for candidate in cands:
            if context := contexts.get(candidate["id"]):
                candidate["spatialContext"] = context
        return cands

    def reflect(self, failure: dict) -> dict:
        if failure.get("arguments") is not None and not isinstance(failure["arguments"], dict):
            raise ValueError("arguments must be an object")
        size = failure.get("size")
        if size is not None and (not isinstance(size, list) or not all(isinstance(v, (int, float)) and v > 0 for v in size)):
            raise ValueError("size must list positive dimensions in metres")
        objs, evidence, words = self._naming_tables()
        result = reflection.reflect(objs, evidence, words, reflection.ReflectionConfig(), failure)
        self._log("reflection", reflection.activity_text(failure, result))
        return result

    # ------------------------------------------------------------------ cameras / gripper pose / visual inspect
    def _camera_intrinsics_map(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for cid, (_, sensor) in self._cameras.items():
            intr = dict(sensor.get("intrinsics") or {})
            out[cid] = {
                "width": int(intr.get("width", 128)),
                "height": int(intr.get("height", 128)),
                "fovy": float(intr.get("fovy", 60.0)),
            }
        if callable(getattr(self.link, "sensors", None)):
            try:
                hdr = self.link.sensors()
                self._ingest_header(hdr)
                for cam in hdr.get("cameras") or []:
                    cid = cam.get("id")
                    intr = cam.get("intrinsics") or {}
                    if cid:
                        prev = out.get(cid, {})
                        out[cid] = {
                            "width": int(intr.get("width", prev.get("width", 128))),
                            "height": int(intr.get("height", prev.get("height", 128))),
                            "fovy": float(intr.get("fovy", prev.get("fovy", 60.0))),
                        }
            except Exception:
                pass
        return out

    def _normalize_camera_views(self, packet: dict, *, include_images: bool) -> tuple[dict, str]:
        raw_ref = str(packet.get("reference_camera") or self._primary_camera)
        raw_views = dict(packet.get("views") or {})
        intr_map = self._camera_intrinsics_map()
        views: dict[str, dict] = {}
        for cid, v in raw_views.items():
            meta = intr_map.get(cid, {})
            w = int(v.get("width") or meta.get("width", 128))
            h = int(v.get("height") or meta.get("height", 128))
            fovy = float(v.get("fovy") or meta.get("fovy", 60.0))
            K = v.get("K") or _intrinsics_matrix(w, h, fovy)
            entry: dict[str, Any] = {
                "width": w,
                "height": h,
                "K": [[float(x) for x in row] for row in K],
                "camera_to_reference": _clean_rigid_transform(v.get("camera_to_reference", np.eye(4))),
            }
            if include_images and "image" in v:
                entry["image"] = v["image"]
            for opt in ("renderNearM", "tipPlaneClearanceM", "depthRangeM", "housingSizeM"):
                if opt in v:
                    entry[opt] = v[opt]
            views[_sanitize_camera_id(cid)] = entry
        if "head_camera" not in views and views:
            ref_clean = _sanitize_camera_id(raw_ref)
            src_key = ref_clean if ref_clean in views else next(iter(views))
            views["head_camera"] = copy.deepcopy(views[src_key])
        return views, raw_ref

    def capture_cameras(self) -> dict:
        packet: dict | None = None
        if callable(getattr(self.link, "cameras", None)):
            try:
                packet = self.link.cameras()
            except HttpError as exc:
                if exc.status not in (404, 405, 501):
                    raise
        if packet is None:
            kin = dict(self.link.kinematics())
            intr_map = self._camera_intrinsics_map()
            views: dict[str, dict] = {}
            for cid, v in (kin.get("views") or {}).items():
                meta = intr_map.get(cid, {})
                w = int(v.get("width") or meta.get("width", 128))
                h = int(v.get("height") or meta.get("height", 128))
                fovy = float(v.get("fovy") or meta.get("fovy", 60.0))
                rgb_arr: np.ndarray | None = None
                if callable(getattr(self.link, "rgbd", None)):
                    try:
                        dec = decode_rgbd(self.link.rgbd(cid))
                        self._last_rgbd[cid] = dec
                        rgb_arr = np.ascontiguousarray(dec["rgb"], dtype=np.uint8)
                        fovy = float(dec.get("fovy") or fovy)
                    except Exception:
                        rgb_arr = None
                if rgb_arr is None and callable(getattr(self.link, "camera_png", None)):
                    png_bytes = self.link.camera_png(width=w, height=h, camera=cid)
                    rgb_arr = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)
                if rgb_arr is None:
                    raise RuntimeError(f"cannot capture RGB image for camera {cid!r}")
                h_act, w_act = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
                buf = io.BytesIO()
                Image.fromarray(rgb_arr).save(buf, format="JPEG", quality=90)
                views[cid] = {
                    "width": w_act,
                    "height": h_act,
                    "K": _intrinsics_matrix(w_act, h_act, fovy),
                    "camera_to_reference": _clean_rigid_transform(v.get("camera_to_reference", np.eye(4))),
                    "image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
                }
            packet = {**kin, "views": views}

        self._ingest_header({"joints": packet.get("joint_encoders"), "stamp": packet.get("stamp")})
        gpose = self._gripper_pose(packet)
        views_norm, _ = self._normalize_camera_views(packet, include_images=True)
        out = {k: v for k, v in packet.items() if key_is_kept(k)}
        out["stamp"] = float(gpose["stamp"])
        out["reference_camera"] = "head_camera"
        out["calibration_source"] = "rig_calibration"
        out["camera_axes"] = "opencv_x_right_y_down_z_forward"
        out["views"] = views_norm
        out["gripper_pose"] = gpose
        return out

    def camera_calibration(self) -> dict:
        packet: dict | None = None
        if callable(getattr(self.link, "camera_calibration", None)):
            try:
                packet = dict(self.link.camera_calibration())
            except HttpError as exc:
                if exc.status not in (404, 405, 501):
                    raise
        if packet is None:
            packet = dict(self.link.kinematics())
        views_norm, _ = self._normalize_camera_views(packet, include_images=False)
        out: dict[str, Any] = {
            "reference_camera": "head_camera",
            "calibration_source": "rig_calibration",
            "camera_axes": "opencv_x_right_y_down_z_forward",
            "views": views_norm,
        }
        if _assembly_enabled():
            if "stamp" in packet:
                out["stamp"] = max(0.0, float(packet["stamp"]))
            if "joint_encoders" in packet:
                out["joint_encoders"] = dict(packet["joint_encoders"])
        return out

    def gripper_pose(self) -> dict:
        packet = self.link.kinematics()
        self._ingest_header({"joints": packet.get("joint_encoders"), "stamp": packet.get("stamp")})
        return self._gripper_pose(packet)

    def _resolve_camera_id(self, cam_req: Any, *, fallback_primary: bool = True) -> str:
        """Resolve raw or sanitized camera name (or 'head_camera'/'auto' alias) to a known runtime camera ID."""
        def _default_cam() -> str:
            if self._primary_camera in self._cameras or self._primary_camera in self._last_rgbd:
                return self._primary_camera
            if self._cameras:
                return next(iter(self._cameras))
            if self._last_rgbd:
                return next(iter(self._last_rgbd))
            raise KeyError("no cameras configured")

        if cam_req is None or (isinstance(cam_req, str) and not cam_req.strip()):
            return _default_cam()
        if not isinstance(cam_req, str):
            raise ValueError("camera must be a string")
        raw = cam_req.strip()
        if raw.lower() == "auto":
            return _default_cam()
        if raw in self._cameras or raw in self._last_rgbd:
            return raw
        for pool in (self._cameras.keys(), self._last_rgbd.keys()):
            for cid in pool:
                if _sanitize_camera_id(cid) == raw:
                    return cid
        if raw == "head_camera" and (self._primary_camera in self._cameras or self._primary_camera in self._last_rgbd):
            return self._primary_camera
        if fallback_primary:
            return _default_cam()
        raise KeyError(f"unknown camera {raw!r}")

    def _fetch_rgbd_frame(self, camera: str | None = None, *, refresh: bool | None = None) -> tuple[str, dict | None]:
        """Resolve camera id and return a live (or cached) RGB-D frame dict."""
        cam_id = self._resolve_camera_id(camera)
        rgbd: dict | None = None
        if refresh is not False and callable(getattr(self.link, "rgbd", None)):
            if refresh is True or cam_id not in self._last_rgbd or refresh is None:
                try:
                    raw_blob = self.link.rgbd(cam_id)
                    rgbd = decode_rgbd(raw_blob)
                    hdr = rgbd.get("header") or {}
                    if hdr:
                        self._ingest_header(hdr)
                    self._last_rgbd[cam_id] = rgbd
                except HttpError as exc:
                    self._raise_if_episode_over(exc)
                    if cam_id not in self._last_rgbd or refresh is True:
                        raise
                except Exception:
                    if cam_id not in self._last_rgbd or refresh is True:
                        raise
        if rgbd is None:
            rgbd = self._last_rgbd.get(cam_id)
        return cam_id, rgbd

    @staticmethod
    def _resolve_pixel_uv(
        raw_u: Any,
        raw_v: Any,
        width: int,
        height: int,
        *,
        normalized: bool | None = None,
    ) -> tuple[int, int]:
        """Parse pixel or normalized ``[0, 1]`` coordinates into integer pixel indices ``(u, v)``."""
        if (
            isinstance(raw_u, bool)
            or isinstance(raw_v, bool)
            or not isinstance(raw_u, (int, float))
            or not isinstance(raw_v, (int, float))
        ):
            raise ValueError("u and v must be numbers")
        fu, fv = float(raw_u), float(raw_v)
        if not (math.isfinite(fu) and math.isfinite(fv)):
            raise ValueError("u and v must be finite numbers")
        is_norm = normalized is True or (
            normalized is None
            and (isinstance(raw_u, float) or isinstance(raw_v, float))
            and 0.0 <= fu <= 1.0
            and 0.0 <= fv <= 1.0
            and (0.0 < fu < 1.0 or 0.0 < fv < 1.0)
        )
        if is_norm:
            return int(round(fu * max(1, width - 1))), int(round(fv * max(1, height - 1)))
        return int(round(fu)), int(round(fv))

    def _camera_projection_params(
        self, cam_id: str, rgbd: dict, w: int, h: int
    ) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        """Return ``(f, cx_px, cy_px, rot_world_from_cam, cam_origin_world)``."""
        fovy_deg = float(rgbd.get("fovy") or self._camera_intrinsics_map().get(cam_id, {}).get("fovy", 60.0))
        f = (h / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
        cx_px, cy_px = (w - 1) / 2.0, (h - 1) / 2.0
        hdr = rgbd.get("header") or {}
        if not hdr and (callable(getattr(self.link, "proprioception", None)) or callable(getattr(self.link, "sensors", None))):
            try:
                hdr = self._read_proprio()
            except Exception:
                hdr = {}
        cam_pose = self._camera_pose(cam_id, joints=hdr.get("joints"), odometry=hdr.get("odometry"))
        rot = matrix_from_quat(cam_pose["q"])
        origin = np.asarray(cam_pose["p"], dtype=np.float64)
        return f, cx_px, cy_px, rot, origin

    def pixel_to_3d(self, request: dict | None = None) -> dict:
        """Unproject pixel or normalized ``(u, v)`` from live/latest RGB-D + camera extrinsics into Steward map coordinates."""
        req = request if isinstance(request, dict) else {}
        if "u" not in req or "v" not in req:
            raise ValueError("u and v pixel coordinates are required")
        raw_u, raw_v = req["u"], req["v"]
        if isinstance(raw_u, bool) or isinstance(raw_v, bool) or not isinstance(raw_u, (int, float)) or not isinstance(raw_v, (int, float)):
            raise ValueError("u and v must be numbers")
        if not (math.isfinite(float(raw_u)) and math.isfinite(float(raw_v))):
            raise ValueError("u and v must be finite numbers")
        cam_id, rgbd = self._fetch_rgbd_frame(req.get("camera"), refresh=req.get("refresh"))
        if rgbd is None or rgbd.get("depth") is None:
            return {
                "ok": False,
                "point_map": None,
                "xyz_world": None,
                "depth_m": None,
                "camera": cam_id,
                "error": f"no RGB-D depth frame available for camera {cam_id!r}",
            }
        depth = np.asarray(rgbd["depth"], dtype=np.float64)
        if depth.ndim != 2:
            raise ValueError(f"depth array for {cam_id!r} must be 2D")
        h, w = int(depth.shape[0]), int(depth.shape[1])
        norm_flag = req.get("normalized")
        if norm_flag is not None and not isinstance(norm_flag, bool):
            raise ValueError("normalized must be a boolean")
        u, v = self._resolve_pixel_uv(raw_u, raw_v, w, h, normalized=norm_flag)
        if not (0 <= u < w and 0 <= v < h):
            return {
                "ok": False,
                "point_map": None,
                "xyz_world": None,
                "depth_m": None,
                "camera": cam_id,
                "error": f"pixel ({u}, {v}) out of bounds for {w}x{h}",
            }
        d = float(depth[v, u])
        if not math.isfinite(d) or d <= 0.02 or d >= 8.0:
            return {
                "ok": False,
                "point_map": None,
                "xyz_world": None,
                "depth_m": (round(d, 4) if math.isfinite(d) else None),
                "camera": cam_id,
                "error": f"invalid depth {d!r} at pixel ({u}, {v})",
            }
        f, cx_px, cy_px, rot, origin = self._camera_projection_params(cam_id, rgbd, w, h)
        local = np.array([d, -(u - cx_px) * d / f, -(v - cy_px) * d / f], dtype=np.float64)
        pt_map = rot @ local + origin
        pt_list = [round(float(x), 4) for x in pt_map]
        return {
            "ok": True,
            "point_map": pt_list,
            "xyz_world": pt_list,
            "depth_m": round(d, 4),
            "pixel": [u, v],
            "camera": cam_id,
        }

    def depth_patch(self, request: dict | None = None) -> dict:
        """Query median depth, 3D world point, surface normal, and mean RGB in a local pixel patch."""
        req = request if isinstance(request, dict) else {}
        if "u" not in req or "v" not in req:
            raise ValueError("u and v coordinates are required")
        raw_r = req.get("radius_px", 6)
        if isinstance(raw_r, bool) or not isinstance(raw_r, (int, float)) or not math.isfinite(float(raw_r)):
            raise ValueError("radius_px must be a finite number")
        r = max(0, min(64, int(round(float(raw_r)))))
        norm_flag = req.get("normalized")
        if norm_flag is not None and not isinstance(norm_flag, bool):
            raise ValueError("normalized must be a boolean")
        cam_id, rgbd = self._fetch_rgbd_frame(req.get("camera"), refresh=req.get("refresh"))
        if rgbd is None or rgbd.get("depth") is None:
            return {
                "ok": False,
                "valid": False,
                "depth_m": None,
                "xyz_world": None,
                "normal_world": None,
                "rgb_mean": None,
                "camera": cam_id,
                "error": f"no RGB-D depth frame available for camera {cam_id!r}",
            }
        depth = np.asarray(rgbd["depth"], dtype=np.float64)
        if depth.ndim != 2:
            raise ValueError(f"depth array for {cam_id!r} must be 2D")
        h, w = int(depth.shape[0]), int(depth.shape[1])
        u, v = self._resolve_pixel_uv(req["u"], req["v"], w, h, normalized=norm_flag)
        if not (0 <= u < w and 0 <= v < h):
            return {
                "ok": False,
                "valid": False,
                "depth_m": None,
                "xyz_world": None,
                "normal_world": None,
                "rgb_mean": None,
                "camera": cam_id,
                "error": f"pixel ({u}, {v}) out of bounds for {w}x{h}",
            }
        v0, v1 = max(0, v - r), min(h, v + r + 1)
        u0, u1 = max(0, u - r), min(w, u + r + 1)
        d_patch = depth[v0:v1, u0:u1]
        valid_mask = np.isfinite(d_patch) & (d_patch > 0.02) & (d_patch < 8.0)
        rgb_arr = rgbd.get("rgb")
        rgb_patch = None
        if rgb_arr is not None:
            rgb_np = np.asarray(rgb_arr, dtype=np.float64)
            if rgb_np.ndim == 3 and rgb_np.shape[0] == h and rgb_np.shape[1] == w and rgb_np.shape[2] >= 3:
                rgb_patch = rgb_np[v0:v1, u0:u1, :3]
        valid_px = int(valid_mask.sum())
        if valid_px == 0:
            rgb_mean = (
                [round(float(x), 1) for x in rgb_patch.reshape(-1, 3).mean(axis=0)]
                if rgb_patch is not None and rgb_patch.size > 0
                else None
            )
            return {
                "ok": False,
                "valid": False,
                "depth_m": None,
                "xyz_world": None,
                "normal_world": None,
                "rgb_mean": rgb_mean,
                "valid_px": 0,
                "pixel": [u, v],
                "radius_px": r,
                "camera": cam_id,
                "error": f"no valid depth pixels in patch around ({u}, {v})",
            }
        d_valid = d_patch[valid_mask]
        depth_m = float(np.median(d_valid))
        f, cx_px, cy_px, rot, origin = self._camera_projection_params(cam_id, rgbd, w, h)
        local_center = np.array([depth_m, -(u - cx_px) * depth_m / f, -(v - cy_px) * depth_m / f], dtype=np.float64)
        xyz_world = rot @ local_center + origin

        # Estimate local surface normal via SVD on inlier patch 3D points
        ys_rel, xs_rel = np.nonzero(valid_mask)
        us_all = (u0 + xs_rel).astype(np.float64)
        vs_all = (v0 + ys_rel).astype(np.float64)
        inlier_tol = max(0.03, 0.05 * depth_m)
        inliers = np.abs(d_valid - depth_m) <= inlier_tol
        if int(inliers.sum()) >= 3:
            d_use, u_use, v_use = d_valid[inliers], us_all[inliers], vs_all[inliers]
        else:
            d_use, u_use, v_use = d_valid, us_all, vs_all

        normal_world: np.ndarray | None = None
        if len(d_use) >= 3:
            pts_local = np.stack(
                [d_use, -(u_use - cx_px) * d_use / f, -(v_use - cy_px) * d_use / f],
                axis=1,
            )
            pts_world = (rot @ pts_local.T).T + origin
            centered = pts_world - pts_world.mean(axis=0, keepdims=True)
            try:
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                cand = vh[-1]
                nrm = float(np.linalg.norm(cand))
                if math.isfinite(nrm) and nrm > 1e-9:
                    cand = cand / nrm
                    if float(np.dot(cand, origin - xyz_world)) < 0.0:
                        cand = -cand
                    normal_world = cand
            except np.linalg.LinAlgError:
                normal_world = None
        if normal_world is None:
            cam_vec = origin - xyz_world
            nrm = float(np.linalg.norm(cam_vec))
            normal_world = (cam_vec / nrm) if nrm > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        rgb_mean = (
            [round(float(x), 1) for x in rgb_patch[valid_mask].mean(axis=0)]
            if rgb_patch is not None
            else None
        )
        return {
            "ok": True,
            "valid": True,
            "camera": cam_id,
            "pixel": [u, v],
            "radius_px": r,
            "valid_px": valid_px,
            "depth_m": round(depth_m, 4),
            "xyz_world": [round(float(x), 4) for x in xyz_world],
            "normal_world": [round(float(x), 4) for x in normal_world],
            "rgb_mean": rgb_mean,
        }

    def color_blobs(self, request: dict | None = None) -> dict:
        """Pure-NumPy salient color blob segmentation from live RGB-D with 3D world projection."""
        req = request if isinstance(request, dict) else {}

        def _num(key: str, default: float, lo: float, hi: float) -> float:
            val = req.get(key, default)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{key} must be a finite number")
            return max(lo, min(hi, float(val)))

        min_sat = _num("min_saturation", 0.35, 0.0, 1.0)
        min_val = _num("min_value", 0.15, 0.0, 1.0)
        min_area = int(round(_num("min_area_px", 15, 1, 100000)))
        top_k = int(round(_num("top_k", 8, 1, 64)))

        raw_hmin = req.get("hue_min")
        raw_hmax = req.get("hue_max")
        hue_min: float | None = None
        hue_max: float | None = None
        if raw_hmin is not None or raw_hmax is not None:
            for k, v in (("hue_min", raw_hmin), ("hue_max", raw_hmax)):
                if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))):
                    raise ValueError(f"{k} must be a finite number")
            h0 = 0.0 if raw_hmin is None else float(raw_hmin)
            h1 = 360.0 if raw_hmax is None else float(raw_hmax)
            # Support normalized [0, 1] fractional hue ranges as well as degrees [0, 360].
            if 0.0 <= h0 <= 1.0 and 0.0 <= h1 <= 1.0 and ((0.0 < h0 < 1.0) or (0.0 < h1 < 1.0)):
                h0 *= 360.0
                h1 *= 360.0
            hue_min = h0 % 360.0
            hue_max = 360.0 if abs(h1 - 360.0) < 1e-6 else (h1 % 360.0)

        cam_id, rgbd = self._fetch_rgbd_frame(req.get("camera"), refresh=req.get("refresh"))
        if rgbd is None or rgbd.get("rgb") is None:
            return {
                "ok": False,
                "camera": cam_id,
                "blobs": [],
                "error": f"no RGB frame available for camera {cam_id!r}",
            }
        rgb = np.asarray(rgbd["rgb"], dtype=np.float64)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError(f"RGB array for {cam_id!r} must be HxWx3")
        rgb = rgb[..., :3]
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        scale = 255.0 if float(rgb.max()) > 1.0 else 1.0
        rgb_u8 = rgb * (255.0 / scale)
        rgb_f = np.clip(rgb / scale, 0.0, 1.0)

        rf, gf, bf = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
        cmax = np.maximum(np.maximum(rf, gf), bf)
        cmin = np.minimum(np.minimum(rf, gf), bf)
        delta = cmax - cmin
        sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
        val = cmax
        hue = np.zeros_like(cmax)
        nz = delta > 1e-6
        r_max = nz & (cmax == rf)
        g_max = nz & (cmax == gf) & ~r_max
        b_max = nz & ~r_max & ~g_max
        hue[r_max] = 60.0 * (((gf[r_max] - bf[r_max]) / delta[r_max]) % 6.0)
        hue[g_max] = 60.0 * (((bf[g_max] - rf[g_max]) / delta[g_max]) + 2.0)
        hue[b_max] = 60.0 * (((rf[b_max] - gf[b_max]) / delta[b_max]) + 4.0)
        hue = np.mod(hue, 360.0)

        mask = (sat >= min_sat) & (val >= min_val)
        if hue_min is not None and hue_max is not None:
            if hue_min <= hue_max:
                mask &= (hue >= hue_min) & (hue <= hue_max)
            else:
                mask &= (hue >= hue_min) | (hue <= hue_max)

        # Row-run connected-component labeling with hue-continuity guard (pure NumPy + Python)
        parent: list[int] = []
        runs: list[tuple[int, int, int, float]] = []  # (y, x0, x1, mean_hue_deg)

        def _find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        def _hue_diff(a: float, b: float) -> float:
            diff = abs(a - b) % 360.0
            return min(diff, 360.0 - diff)

        prev_row_ids: list[int] = []
        hue_rad = np.deg2rad(hue)
        cos_h = np.cos(hue_rad)
        sin_h = np.sin(hue_rad)
        for y in range(h):
            row = mask[y]
            if not row.any():
                prev_row_ids = []
                continue
            padded = np.empty(w + 2, dtype=np.int8)
            padded[0] = 0
            padded[1:-1] = row
            padded[-1] = 0
            edges = np.flatnonzero(np.diff(padded))
            cur_row_ids: list[int] = []
            for idx in range(0, len(edges), 2):
                x0, x1 = int(edges[idx]), int(edges[idx + 1])
                mh = float(np.rad2deg(math.atan2(float(sin_h[y, x0:x1].mean()), float(cos_h[y, x0:x1].mean())))) % 360.0
                rid = len(runs)
                runs.append((y, x0, x1, mh))
                parent.append(rid)
                cur_row_ids.append(rid)
                for pid in prev_row_ids:
                    _, px0, px1, pmh = runs[pid]
                    if px0 < x1 and x0 < px1 and _hue_diff(mh, pmh) <= 35.0:
                        _union(pid, rid)
            prev_row_ids = cur_row_ids

        comp_runs: dict[int, list[tuple[int, int, int]]] = {}
        for rid, (y, x0, x1, _) in enumerate(runs):
            root = _find(rid)
            comp_runs.setdefault(root, []).append((y, x0, x1))

        depth_raw = rgbd.get("depth")
        depth = np.asarray(depth_raw, dtype=np.float64) if depth_raw is not None else None
        has_depth = depth is not None and depth.ndim == 2 and depth.shape == (h, w)
        f = cx_px = cy_px = 0.0
        rot = np.eye(3, dtype=np.float64)
        origin = np.zeros(3, dtype=np.float64)
        if has_depth:
            f, cx_px, cy_px, rot, origin = self._camera_projection_params(cam_id, rgbd, w, h)

        blobs: list[dict[str, Any]] = []
        for rlist in comp_runs.values():
            area_px = sum(x1 - x0 for _, x0, x1 in rlist)
            if area_px < min_area:
                continue
            ys = np.concatenate([np.full(x1 - x0, y, dtype=np.int32) for y, x0, x1 in rlist])
            xs = np.concatenate([np.arange(x0, x1, dtype=np.int32) for _, x0, x1 in rlist])
            u_mean = float(xs.mean())
            v_mean = float(ys.mean())
            depth_m: float | None = None
            xyz_world: list[float] | None = None
            u_out = int(round(u_mean))
            v_out = int(round(v_mean))
            if has_depth and depth is not None:
                d_vals = depth[ys, xs]
                vmask = np.isfinite(d_vals) & (d_vals > 0.02) & (d_vals < 8.0)
                if vmask.any():
                    d_valid = d_vals[vmask]
                    xs_v = xs[vmask]
                    ys_v = ys[vmask]
                    d_med = float(np.median(d_valid))
                    # Pick the valid pixel closest to median depth (tie-break toward centroid)
                    dist_c = np.hypot(xs_v - u_mean, ys_v - v_mean) / float(max(w, h, 1))
                    best_i = int(np.argmin(np.abs(d_valid - d_med) * 100.0 + dist_c))
                    u_out = int(xs_v[best_i])
                    v_out = int(ys_v[best_i])
                    depth_m = round(float(d_valid[best_i]), 4)
                    local = np.array(
                        [float(d_valid[best_i]), -(u_out - cx_px) * float(d_valid[best_i]) / f, -(v_out - cy_px) * float(d_valid[best_i]) / f],
                        dtype=np.float64,
                    )
                    pt_w = rot @ local + origin
                    xyz_world = [round(float(x), 4) for x in pt_w]
            mean_rgb = [round(float(x), 1) for x in rgb_u8[ys, xs].mean(axis=0)]
            mean_h = float(np.rad2deg(math.atan2(float(sin_h[ys, xs].mean()), float(cos_h[ys, xs].mean())))) % 360.0
            mean_s = float(sat[ys, xs].mean())
            mean_v = float(val[ys, xs].mean())
            blobs.append({
                "u": u_out,
                "v": v_out,
                "area_px": int(area_px),
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                "rgb": mean_rgb,
                "hsv": [round(mean_h, 1), round(mean_s, 3), round(mean_v, 3)],
                "depth_m": depth_m,
                "xyz_world": xyz_world,
            })

        blobs.sort(key=lambda b: (-b["area_px"], b["depth_m"] if b["depth_m"] is not None else 99.0))
        return {
            "ok": True,
            "camera": cam_id,
            "width": w,
            "height": h,
            "blobs": blobs[:top_k],
        }

    def _arm_holding_flag(self, header: dict, arm: str | None) -> bool:
        if self.is_dual_arm:
            any_h, left_h, right_h = self._dual_holding_snapshot()
            if arm == "left":
                return bool(left_h)
            if arm == "right":
                return bool(right_h)
            return bool(any_h)
        grip = header.get("gripper") or self.gripper_state
        return bool(grip.get("holding"))

    def move_tcp_delta(self, request: dict | None = None) -> dict:
        """Execute a bounded Cartesian TCP delta (``dx/dy/dz`` or ``dxyz``, ``|d| <= 0.15m``) or bounded step toward ``target_xyz``."""
        req = request if isinstance(request, dict) else {}
        if "owner" in req:
            self._check_control(req.get("owner"))
        raw_arm = req.get("arm", "auto")
        arm: str | None = None
        if raw_arm is not None and _normalize_arm_name(raw_arm) is None:
            raise ValueError(f"unknown arm {raw_arm!r}; expected 'left', 'right', 'L', 'R', or 'auto'")
        if self.is_dual_arm:
            arm = self._select_arm_for_target(None, requested_arm=raw_arm, action="move_tcp_delta")

        has_target = "target_xyz" in req and req["target_xyz"] is not None
        has_dxyz = "dxyz" in req and req["dxyz"] is not None
        has_axes = any(k in req for k in ("dx", "dy", "dz"))
        if not (has_target or has_dxyz or has_axes):
            raise ValueError("one of target_xyz, dxyz, or dx/dy/dz is required")

        target_xyz: list[float] | None = None
        dx = dy = dz = 0.0
        if has_target:
            raw_t = req["target_xyz"]
            if not isinstance(raw_t, (list, tuple)) or len(raw_t) != 3:
                raise ValueError("target_xyz must be a 3-element list [x, y, z]")
            vals_t: list[float] = []
            for v in raw_t:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise ValueError("target_xyz entries must be finite numbers")
                vals_t.append(float(v))
            target_xyz = vals_t
        elif has_dxyz:
            raw_d = req["dxyz"]
            if not isinstance(raw_d, (list, tuple)) or len(raw_d) != 3:
                raise ValueError("dxyz must be a 3-element list [dx, dy, dz]")
            vals_d: list[float] = []
            for v in raw_d:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise ValueError("dxyz entries must be finite numbers")
                vals_d.append(float(v))
            dx, dy, dz = vals_d[0], vals_d[1], vals_d[2]
            norm = math.sqrt(dx * dx + dy * dy + dz * dz)
            if norm > 0.15 + 1e-6:
                raise ValueError(f"TCP delta |d|={norm:.4f}m exceeds safety limit 0.15m")
        else:
            vals: dict[str, float] = {}
            for axis in ("dx", "dy", "dz"):
                raw = req.get(axis, 0.0)
                if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    raise ValueError(f"{axis} must be a finite number")
                fv = float(raw)
                if not math.isfinite(fv):
                    raise ValueError(f"{axis} must be finite")
                vals[axis] = fv
            dx, dy, dz = vals["dx"], vals["dy"], vals["dz"]
            norm = math.sqrt(dx * dx + dy * dy + dz * dz)
            if norm > 0.15 + 1e-6:
                raise ValueError(f"TCP delta |d|={norm:.4f}m exceeds safety limit 0.15m")

        tol_req = req.get("tol", 0.012)
        if isinstance(tol_req, bool) or not isinstance(tol_req, (int, float)) or not math.isfinite(float(tol_req)):
            raise ValueError("tol must be a positive finite number")
        tol = max(0.004, min(0.05, float(tol_req)))
        with self._lock:
            if self.current_job is not None and self.current_job.state == "running":
                raise RuntimeError(f"skill {self.current_job.skill} ({self.current_job.id}) is still running")
        with self._motion_lock:
            self._stop_event.clear()
            steps_before = int(self._episode_step_count)
            try:
                if arm is not None:
                    self.active_arm = arm
                hdr0 = self._read_proprio()
                tcp_before = self._tcp_map_pos(hdr0, arm=arm)
                vj = self._virtual_joints(hdr0.get("joints") or self.joints)
                if target_xyz is not None:
                    goal_tx, goal_ty, goal_tz = target_xyz[0], target_xyz[1], target_xyz[2]
                    rx = goal_tx - float(tcp_before[0])
                    ry = goal_ty - float(tcp_before[1])
                    rz = goal_tz - float(tcp_before[2])
                    rnorm = math.sqrt(rx * rx + ry * ry + rz * rz)
                    max_step = 0.35
                    if rnorm > max_step:
                        scale = max_step / rnorm
                        dx, dy, dz = rx * scale, ry * scale, rz * scale
                    else:
                        dx, dy, dz = rx, ry, rz
                    tx = float(tcp_before[0]) + dx
                    ty = float(tcp_before[1]) + dy
                    tz = float(tcp_before[2]) + dz
                else:
                    tx = float(tcp_before[0]) + dx
                    ty = float(tcp_before[1]) + dy
                    tz = float(tcp_before[2]) + dz
                    goal_tx, goal_ty, goal_tz = tx, ty, tz
                ok, contact_stopped = self._move_world_xyz(
                    tx, ty, tz,
                    wrist_yaw=float(vj["wrist_yaw"]),
                    wrist_roll=float(vj["wrist_roll"]),
                    wrist_pitch=float(vj["wrist_pitch"]),
                    tol=tol,
                    allow_base_drive=False,
                    step_m=0.05,
                    arm=arm,
                )
                hdr1 = self._read_proprio()
                tcp_after = self._tcp_map_pos(hdr1, arm=arm)
                holding = self._arm_holding_flag(hdr1, arm)
                steps_taken = max(0, int(self._episode_step_count) - steps_before)
            except (_EpisodeEnded, _SkillAborted) as exc:
                raise RuntimeError(str(exc)) from None
        delta_achieved = [round(float(a - b), 4) for a, b in zip(tcp_after, tcp_before)]
        goal_err = math.sqrt(
            (float(tcp_after[0]) - goal_tx) ** 2
            + (float(tcp_after[1]) - goal_ty) ** 2
            + (float(tcp_after[2]) - goal_tz) ** 2
        )
        reached = bool(ok) and goal_err <= max(tol * 1.5, 0.02)
        res = {
            "ok": bool(ok),
            "reached": reached,
            "contact_stopped": bool(contact_stopped),
            "delta_requested": [round(dx, 4), round(dy, 4), round(dz, 4)],
            "delta_achieved": delta_achieved,
            "tcp_before": [round(float(v), 4) for v in tcp_before],
            "tcp_after": [round(float(v), 4) for v in tcp_after],
            "holding": bool(holding),
            "steps": int(steps_taken),
            "stamp": round(float(self.stamp), 3),
        }
        if self.is_dual_arm and arm is not None:
            res["arm"] = arm
        return res

    def actuate_gripper(self, request: dict | None = None) -> dict:
        """Directly open or close the gripper (single-arm or selected dual-arm)."""
        req = request if isinstance(request, dict) else {}
        if "owner" in req:
            self._check_control(req.get("owner"))
        action = str(req.get("action") or "").strip().lower()
        if action not in ("open", "close"):
            raise ValueError("action must be 'open' or 'close'")
        raw_arm = req.get("arm", "auto")
        arm: str | None = None
        if raw_arm is not None and _normalize_arm_name(raw_arm) is None:
            raise ValueError(f"unknown arm {raw_arm!r}; expected 'left', 'right', 'L', 'R', or 'auto'")
        if self.is_dual_arm:
            arm = self._select_arm_for_target(None, requested_arm=raw_arm, action="gripper")
        with self._lock:
            if self.current_job is not None and self.current_job.state == "running":
                raise RuntimeError(f"skill {self.current_job.skill} ({self.current_job.id}) is still running")
        with self._motion_lock:
            self._stop_event.clear()
            try:
                if arm is not None:
                    self.active_arm = arm
                grip = self._set_gripper(action, settle_ticks=6, arm=arm)
                hdr = self._read_proprio()
                tcp = self._tcp_map_pos(hdr, arm=arm)
                holding = self._arm_holding_flag(hdr, arm)
                if not holding and action == "open":
                    if self.is_dual_arm:
                        if arm == "left":
                            self.holding_left = None
                        elif arm == "right":
                            self.holding_right = None
                        self.held_id = self.holding_left or self.holding_right
                    else:
                        self.held_id = None
            except (_EpisodeEnded, _SkillAborted) as exc:
                raise RuntimeError(str(exc)) from None
        return {
            "ok": True,
            "action": action,
            "holding": bool(holding if self.is_dual_arm else (grip.get("holding") if isinstance(grip, dict) else holding)),
            "arm": arm if (self.is_dual_arm and arm is not None) else "single",
            "tcp": [round(float(v), 4) for v in tcp],
            "stamp": round(float(self.stamp), 3),
        }

    def base_delta(self, request: dict | None = None) -> dict:
        """Drive mobile base by a bounded delta ``(dx, dy, dyaw)``; returns ``fixed_base`` on fixed-base embodiments."""
        req = request if isinstance(request, dict) else {}
        if "owner" in req:
            self._check_control(req.get("owner"))
        if self.fixed_base:
            odom0 = self.odometry
            cur = [round(float(odom0.get("x", 0.0)), 4), round(float(odom0.get("y", 0.0)), 4), round(float(odom0.get("yaw", 0.0)), 4)]
            return {
                "ok": False,
                "reason": "fixed_base",
                "base_before": cur,
                "base_after": cur,
                "stalled": False,
            }
        vals: dict[str, float] = {}
        for axis in ("dx", "dy", "dyaw"):
            raw = req.get(axis, 0.0)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise ValueError(f"{axis} must be a finite number")
            vals[axis] = float(raw)
        frame = str(req.get("frame", "map") or "map").strip().lower()
        if frame not in ("map", "world", "robot", "base"):
            raise ValueError("frame must be 'map' or 'robot'")
        dx_in, dy_in, dyaw_in = vals["dx"], vals["dy"], vals["dyaw"]
        dist = math.hypot(dx_in, dy_in)
        max_dist = 0.35
        if dist > max_dist:
            scale = max_dist / dist
            dx_in *= scale
            dy_in *= scale
        dyaw_clamped = max(-0.8, min(0.8, dyaw_in))
        with self._lock:
            if self.current_job is not None and self.current_job.state == "running":
                raise RuntimeError(f"skill {self.current_job.skill} ({self.current_job.id}) is still running")
        with self._motion_lock:
            self._stop_event.clear()
            try:
                h0 = self._read_proprio()
                odom0 = h0.get("odometry") or self.odometry
                ox, oy, oyaw = float(odom0.get("x", 0.0)), float(odom0.get("y", 0.0)), float(odom0.get("yaw", 0.0))
                base_before = [round(ox, 4), round(oy, 4), round(oyaw, 4)]
                if frame in ("robot", "base"):
                    c, s = math.cos(oyaw), math.sin(oyaw)
                    dx_w = c * dx_in - s * dy_in
                    dy_w = s * dx_in + c * dy_in
                else:
                    dx_w, dy_w = dx_in, dy_in
                gx, gy, gyaw = ox + dx_w, oy + dy_w, wrap_angle(oyaw + dyaw_clamped)
                reached = self._drive_base(gx, gy, gyaw, max_steps=30, avoid_obstacles=False)
                h1 = self._read_proprio()
                odom1 = h1.get("odometry") or self.odometry
                nx, ny, nyaw = float(odom1.get("x", ox)), float(odom1.get("y", oy)), float(odom1.get("yaw", oyaw))
                base_after = [round(nx, 4), round(ny, 4), round(nyaw, 4)]
            except (_EpisodeEnded, _SkillAborted) as exc:
                raise RuntimeError(str(exc)) from None
        return {
            "ok": bool(reached),
            "base_before": base_before,
            "base_after": base_after,
            "delta_applied": [round(dx_w, 4), round(dy_w, 4), round(dyaw_clamped, 4)],
            "stalled": not bool(reached),
            "stamp": round(float(self.stamp), 3),
        }

    def _gripper_pose(self, packet: dict) -> dict:
        pkt = dict(packet)
        stamp = pkt.get("stamp", self.stamp)
        pkt["stamp"] = max(0.0, float(stamp)) if isinstance(stamp, (int, float)) and math.isfinite(float(stamp)) else max(0.0, float(self.stamp))
        raw_enc = dict(pkt.get("joint_encoders") or {})
        for jt in self.estimator.robot_model["body"]["joints"]:
            if jt["id"] not in raw_enc:
                default_q = float((jt.get("q", {}).get("value") or [0.0])[0])
                raw_enc[jt["id"]] = float(self.joints.get(jt["id"], default_q))
        pkt["joint_encoders"] = raw_enc
        raw_views = dict(pkt.get("views") or {})
        pkt["views"] = {
            cid: {**v, "camera_to_reference": _clean_rigid_transform(v.get("camera_to_reference", np.eye(4)))}
            for cid, v in raw_views.items()
        }
        raw_ref = str(pkt.get("reference_camera") or self._primary_camera)
        vj = self._virtual_joints(raw_enc)
        link_name = self.spec.gripper_link
        if self.is_dual_arm:
            cand_link, _ = self._arm_flange_link_and_bias(self.active_arm)
            if cand_link is not None:
                link_name = cand_link
        res = compute_gripper_pose(self.estimator.robot_model, pkt, link_name, vj)
        raw_g2c = res.get("gripper_to_camera") or {}
        g2c = {_sanitize_camera_id(cid): _clean_rigid_transform(mat) for cid, mat in raw_g2c.items()}
        if "head_camera" not in g2c and g2c:
            ref_clean = _sanitize_camera_id(raw_ref)
            src_key = ref_clean if ref_clean in g2c else next(iter(g2c))
            g2c["head_camera"] = copy.deepcopy(g2c[src_key])
        jp = dict(res.get("joint_positions") or vj)
        jp["lift"] = float(jp.get("lift", self.spec.home_lift))
        jp["reach"] = float(jp.get("reach", self.spec.home_reach))
        return {
            "stamp": float(pkt["stamp"]),
            "pose_source": "joint_encoders_and_robot_model",
            "gripper_frame": "gripper",
            "gripper_link": res.get("gripper_link", self.spec.gripper_link),
            "gripper_axes": "x_forward_y_left_z_up",
            "camera_axes": "opencv_x_right_y_down_z_forward",
            "joint_positions": jp,
            "gripper_to_base": _clean_rigid_transform(res["gripper_to_base"]),
            "gripper_to_camera": g2c,
        }

    def inspect(self, entity: str, px: int = 24) -> dict:
        if not 4 <= px <= 128:
            raise ValueError("px must be between 4 and 128")
        with self._lock:
            obj = self.objects.get(entity)
            if obj is None:
                raise KeyError(f"unknown object {entity!r}")
            pos, size, yaw, top_z = obj.center.copy(), obj.size.copy(), obj.yaw, obj.top_z
        frame = self.link.sensors()
        self._ingest_header(frame)
        cameras = [c["id"] for c in (frame.get("cameras") or [])] or list(self._cameras.keys())
        best = None
        for cam_id in cameras:
            rgbd = decode_rgbd(self.link.rgbd(cam_id))
            cam_pose = self._camera_pose(cam_id, joints=rgbd["header"].get("joints"), odometry=rgbd["header"].get("odometry"))
            rows = top_face(rgbd, cam_pose, pos, size, yaw, top_z, px)
            seen = sum(1 for row in rows for cell in row if cell is not None)
            if best is None or seen > best[0]:
                best = (seen, cam_id, rows)
        seen, cam_id, rows = best
        coverage = round(seen / max(px * px, 1), 3)
        w_rows, w_turn = world_up_face(rows, yaw)
        stats = face_colour_stats(rows)
        return {
            "entity": entity,
            "px": px,
            "camera": cam_id,
            "yawDeg": round(math.degrees(yaw), 1),
            "sizeM": [round(float(v), 3) for v in size],
            "coverage": coverage,
            "sourcePx": px,
            **stats,
            "rows": rows,
            "worldRows": w_rows,
            "worldTurnDeg": w_turn,
            "stamp": self.stamp,
        }

    def screw_holes(self, entity: str) -> dict:
        with self._lock:
            obj = self.objects.get(entity)
            if obj is None:
                raise KeyError(f"unknown object {entity!r}")
            holes = list(obj.screw_holes or [])
        return {
            "entity": entity,
            "tipSource": "observed" if holes else "unknown",
            "holesFaceUp": any(h.get("facing") == "up" for h in holes),
            "holes": holes,
            "stamp": self.stamp,
        }

    def prepare_face_match(self, entities: list[str] | None, reference: str, px: int = 24) -> dict:
        with self._lock:
            if reference not in self.objects:
                raise KeyError(f"unknown entity {reference!r}")
        ref_res = self.inspect(reference, min(max(px, 4), 128))
        targets = list(entities) if entities is not None else [
            oid for oid in self.objects if oid != reference and oid != self.held_id
        ]
        entries = {eid: self.inspect(eid, min(max(px, 4), 32)) for eid in targets if eid in self.objects}
        return {"reference": reference, "ref": ref_res, "entries": entries, "px": px, "stamp": self.stamp}

    def compute_face_match(self, snapshot: dict, cancelled: Any = None) -> dict:
        ref = snapshot["ref"]
        out = []
        for eid, info in snapshot["entries"].items():
            if cancelled is not None and callable(getattr(cancelled, "is_set", None)) and cancelled.is_set():
                break
            match_res = perception_match_face(info["rows"], ref["rows"], top=3)
            out.append({
                "entity": eid,
                "faceCoverage": info.get("coverage", 0.0),
                "matches": match_res.get("matches", []),
            })
        return {"reference": snapshot["reference"], "referenceCoverage": ref.get("coverage", 0.0),
                "results": out, "stamp": snapshot["stamp"]}

    def match_face(self, entities: list[str] | None, reference: str, px: int = 24) -> dict:
        return self.compute_face_match(self.prepare_face_match(entities, reference, px))

    def prepare_novelanything(self, rec_id: str, source_count: int | None = None) -> dict:
        from steward.ego.novelanything_scene import prepare_gripper_scene
        return prepare_gripper_scene(self.estimator.robot_model, self.link.rgb_recording_result(rec_id),
                                     self.link.rgb_pose(), source_count)

    def recording_evidence(self, rec_id: str) -> dict:
        from steward.ego.recording_evidence import recording_evidence
        return recording_evidence(self.estimator.robot_model, self.link.rgb_recording_result(rec_id), self.link.rgb_pose())

    # ------------------------------------------------------------------ annotations / forgets / control / alerts / plan
    def annotate(self, request: dict) -> dict:
        entity, label, aff = request.get("entity"), request.get("label"), request.get("affordances")
        if not isinstance(entity, str):
            raise ValueError("annotate needs an entity id")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError("label must be a non-empty string")
        if aff is not None and (not isinstance(aff, list) or not all(isinstance(a, str) for a in aff)):
            raise ValueError("affordances must be a list of strings")
        with self._lock:
            obj = self.objects.get(entity)
            if obj is None:
                raise KeyError(f"unknown object {entity!r}")
            if label is not None:
                clean = label.strip()
                obj.label = clean
                obj.manual_label = True
                obj.category = clean
                obj.categories[clean] = 1.0
            if aff is not None:
                obj.affordances = list(aff)
        return next(o for o in self.summary()["objects"] if o["id"] == entity)

    def forget(self, request: dict) -> dict:
        entity, reason = request.get("entity"), request.get("reason")
        if not isinstance(entity, str):
            raise ValueError("forget needs an entity id")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("forget needs a reason")
        with self._lock:
            if entity not in self.objects:
                raise KeyError(f"unknown object {entity!r}")
            if entity == self.held_id:
                raise ValueError(f"cannot forget {entity!r} while it is held")
            obj = self.objects.pop(entity)
            rec = {"id": entity, "category": obj.category, "reason": reason.strip(), "t": round(self.stamp, 2)}
            self.dropped_records.append(rec)
            return dict(rec)

    def dropped(self) -> list[dict]:
        with self._lock:
            return list(self.dropped_records)

    def stage_protect(self, request: dict) -> dict:
        clear = bool(request.get("clear"))
        xy = request.get("xy")
        with self._lock:
            if clear:
                before = len(self.stage_anchors)
                if isinstance(xy, (list, tuple)) and len(xy) >= 2:
                    self.stage_anchors = [
                        a for a in self.stage_anchors
                        if math.hypot(a["xy"][0] - float(xy[0]), a["xy"][1] - float(xy[1])) > 0.15
                    ]
                else:
                    self.stage_anchors.clear()
                return {"anchors": list(self.stage_anchors), "cleared": before - len(self.stage_anchors)}
            if not isinstance(xy, (list, tuple)) or len(xy) < 2:
                raise ValueError("stage-protect needs xy=[x, y]")
            anchor = {"xy": [float(xy[0]), float(xy[1])], "role": request.get("role"),
                      "radius": float(request.get("radius") or 0.10)}
            self.stage_anchors.append(anchor)
            return {"anchors": list(self.stage_anchors), "anchor": anchor, "pinned": bool(request.get("pin"))}

    def control(self) -> dict:
        return {"owner": self.control_owner}

    def acquire_control(self, owner: str) -> dict:
        if not owner:
            raise ValueError("control needs an owner name")
        with self._lock:
            if self.control_owner not in (None, owner):
                raise PermissionError(f"the robot is already controlled by {self.control_owner}")
            self.control_owner = owner
        self.stop_motion()
        return self.control()

    def release_control(self, owner: str) -> dict:
        with self._lock:
            if self.control_owner == owner:
                self.control_owner = None
        return self.control()

    def _check_control(self, owner: str | None) -> None:
        if self.control_owner is not None and owner != self.control_owner:
            raise PermissionError(f"the robot is controlled by {self.control_owner}; wait until it releases control")

    def alert(self, message: str, source: str, level: str = "error", goal: str = "",
              step: str = "", diagnosis: str = "") -> dict:
        message = str(message)[:_ALERT_MAX]
        with self._lock:
            plan = self.plan or {}
            for existing in reversed(self.alerts):
                if not existing["acknowledged"] and existing["message"] == message:
                    existing["count"] += 1
                    existing["t"] = round(self.stamp, 2)
                    return dict(existing)
            rec = {
                "id": next(self._alert_ids), "t": round(self.stamp, 2), "level": level,
                "source": source, "message": message, "count": 1, "acknowledged": False,
                "goal": (goal or plan.get("goal", ""))[:_ALERT_MAX],
                "step": (step or plan.get("current", ""))[:_ALERT_MAX],
                "diagnosis": diagnosis[:_ALERT_MAX],
            }
            self.alerts.append(rec)
            del self.alerts[:-50]
        self._log("alert", message)
        return rec

    def alerts_view(self) -> dict:
        with self._lock:
            return {"alerts": [dict(a) for a in self.alerts],
                    "active": [dict(a) for a in self.alerts if not a["acknowledged"]]}

    def acknowledge(self, alert_id: int | None = None) -> dict:
        with self._lock:
            for rec in self.alerts:
                if alert_id is None or rec["id"] == alert_id:
                    rec["acknowledged"] = True
        return self.alerts_view()

    def _log(self, kind: str, text: str) -> None:
        with self._lock:
            self.activity.append({
                "id": next(self._activity_ids), "t": round(self.stamp, 1),
                "kind": kind, "text": str(text)[:_ALERT_MAX],
            })

    def set_plan(self, plan: dict) -> dict:
        goal = plan.get("goal")
        steps = plan.get("steps", [])
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("a plan needs a goal")
        if not isinstance(steps, list) or not all(isinstance(s, dict) and isinstance(s.get("name"), str)
                                                   and s.get("status") in _PLAN_STEP_STATES for s in steps):
            raise ValueError(f"plan steps need name and status in {sorted(_PLAN_STEP_STATES)}")
        rec = {
            "goal": goal[:300],
            "source": str(plan.get("source", "agent"))[:60],
            "steps": [{"name": s["name"][:200], "status": s["status"]} for s in steps[:30]],
            "round": plan.get("round"),
            "current": str(plan.get("current") or "")[:400],
            "difficulty": str(plan.get("difficulty") or "")[:600],
            "state": str(plan.get("state") or "running")[:40],
            "t": round(self.stamp, 2),
        }
        with self._lock:
            self.plan = rec
        return rec

    def plan_view(self, since: int = 0) -> dict:
        with self._lock:
            running = self.current_job.to_dict() if (self.current_job and self.current_job.state == "running") else None
            acts = [dict(a) for a in self.activity if a["id"] > since]
            last_id = self.activity[-1]["id"] if self.activity else 0
            return {"plan": dict(self.plan) if self.plan else None, "skill": running,
                    "activity": acts, "activityLast": last_id, "boot": self.boot, "t": round(self.stamp, 2)}

    def localization_status(self) -> dict:
        return {"enabled": False}

    def localization_preview(self, episode: str | None = None, version: str | None = None) -> dict:
        return {"enabled": False, "frame": None}

    # ------------------------------------------------------------------ geometric planning & receipts
    def _base_footprint_2d(self) -> tuple[float, float, float, float, float]:
        """Return ``(half_len, half_wid, offset_x, offset_y, base_top_z)`` from robot model."""
        try:
            base_link = next((lk for lk in self.estimator.robot_model["body"]["links"] if lk["id"] == "base"), None)
            if base_link is not None:
                cols = base_link.get("geometry", {}).get("collision") or []
                if cols and cols[0].get("kind") == "primitive" and cols[0].get("shape") == "box":
                    sz = cols[0]["size"]
                    p = (cols[0].get("pose") or {}).get("p") or [0.0, 0.0, 0.0]
                    return (
                        0.5 * float(sz[0]),
                        0.5 * float(sz[1]),
                        float(p[0]),
                        float(p[1]),
                        float(p[2]) + 0.5 * float(sz[2]),
                    )
        except Exception:
            pass
        return (0.25, 0.22, 0.0, 0.0, 0.45)

    def _support_footprints_xy(self) -> list[tuple[float, float, float, float, float]]:
        """Return 2D OBBs ``(cx, cy, hx, hy, yaw)`` of base-level tables, counters, and furniture."""
        _, _, _, _, base_top_z = self._base_footprint_2d()
        out: list[tuple[float, float, float, float, float]] = []
        for obj in self.objects.values():
            if obj.id == self.held_id:
                continue
            is_known_support = _cat_matches_any(obj.category, _SUPPORT_CATS) and not _is_shelf_cat(obj.category)
            is_tall_appliance = (
                _cat_matches_any(obj.category, frozenset({
                    "fridge", "refrigerator", "fridge_door", "closed_fridge_door",
                    "open_fridge_door", "oven", "stove", "dishwasher",
                }))
                and float(obj.size.max()) >= 0.35
                and float(min(obj.size[0], obj.size[1])) >= 0.14
                and float(obj.top_z) >= 0.55
            )
            is_furniture = is_known_support or is_tall_appliance or (
                float(obj.size[0]) >= 0.35 and float(obj.size[1]) >= 0.35 and float(obj.top_z) >= 0.30
            )
            if not is_furniture:
                continue
            # Overhead RGB-D often observes only the tabletop surface (~0.75m), hiding legs down to floor.
            floor_standing_support = (is_known_support and float(obj.top_z) <= 1.08 and float(obj.bottom_z) <= 1.05) or (
                is_tall_appliance and float(obj.bottom_z) <= 1.05
            )
            if not floor_standing_support and float(obj.bottom_z) > base_top_z + 0.04:
                continue
            sx, sy, syaw = float(obj.center[0]), float(obj.center[1]), float(obj.yaw)
            hx, hy = max(0.02, 0.5 * float(obj.size[0])), max(0.02, 0.5 * float(obj.size[1]))
            # Hollow concave furniture (e.g. L-shaped kitchen counters) should not block empty floor inside the L
            if obj.points is not None and len(obj.points) >= 24 and max(hx, hy) >= 0.72 and min(hx, hy) >= 0.45:
                c_y, s_y = math.cos(syaw), math.sin(syaw)
                dxy = obj.points[:, :2] - np.array([sx, sy], float)
                lx = c_y * dxy[:, 0] + s_y * dxy[:, 1]
                ly = -s_y * dxy[:, 0] + c_y * dxy[:, 1]
                nx_g = max(3, int(math.ceil((2.0 * hx) / 0.40)))
                ny_g = max(3, int(math.ceil((2.0 * hy) / 0.40)))
                step_x = (2.0 * hx) / nx_g
                step_y = (2.0 * hy) / ny_g
                ix = np.clip(np.floor((lx + hx) / max(step_x, 1e-4)).astype(int), 0, nx_g - 1)
                iy = np.clip(np.floor((ly + hy) / max(step_y, 1e-4)).astype(int), 0, ny_g - 1)
                occ = set(zip(ix.tolist(), iy.tolist()))
                if len(occ) < 0.62 * float(nx_g * ny_g):
                    for cx_i, cy_i in sorted(occ):
                        m = (ix == cx_i) & (iy == cy_i)
                        pts_x = lx[m]
                        pts_y = ly[m]
                        min_x = float(pts_x.min()) - 0.025
                        max_x = float(pts_x.max()) + 0.025
                        min_y = float(pts_y.min()) - 0.025
                        max_y = float(pts_y.max()) + 0.025
                        lcx = 0.5 * (min_x + max_x)
                        lcy = 0.5 * (min_y + max_y)
                        thx = max(0.04, 0.5 * (max_x - min_x))
                        thy = max(0.04, 0.5 * (max_y - min_y))
                        out.append((
                            sx + c_y * lcx - s_y * lcy,
                            sy + s_y * lcx + c_y * lcy,
                            thx,
                            thy,
                            syaw,
                        ))
                    continue
            out.append((sx, sy, hx, hy, syaw))
        return out

    @staticmethod
    def _obb_overlap_2d(
        ax: float, ay: float, ahx: float, ahy: float, ayaw: float,
        bx: float, by: float, bhx: float, bhy: float, byaw: float,
    ) -> bool:
        """Exact 2D Separating Axis Theorem check between two oriented rectangles."""
        ca, sa = math.cos(ayaw), math.sin(ayaw)
        cb, sb = math.cos(byaw), math.sin(byaw)
        dx, dy = bx - ax, by - ay
        axes = ((ca, sa), (-sa, ca), (cb, sb), (-sb, cb))
        for ux, uy in axes:
            dist = abs(dx * ux + dy * uy)
            proj_a = ahx * abs(ca * ux + sa * uy) + ahy * abs(-sa * ux + ca * uy)
            proj_b = bhx * abs(cb * ux + sb * uy) + bhy * abs(-sb * ux + cb * uy)
            if dist > proj_a + proj_b:
                return False
        return True

    @staticmethod
    def _point_clears_obb_2d(
        px: float,
        py: float,
        radius: float,
        sx: float,
        sy: float,
        shx: float,
        shy: float,
        syaw: float,
    ) -> bool:
        """Return True iff circle ``(px, py, radius)`` clears oriented box ``(sx, sy, shx, shy, syaw)``."""
        c, s = math.cos(syaw), math.sin(syaw)
        dx, dy = float(px) - sx, float(py) - sy
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        qx = max(-shx, min(shx, lx))
        qy = max(-shy, min(shy, ly))
        return math.hypot(lx - qx, ly - qy) >= radius

    def _base_sweep_radius(self, clearance: float = 0.05) -> float:
        hl, hw, ox, oy, _ = self._base_footprint_2d()
        return math.hypot(hl + abs(ox), hw + abs(oy)) + clearance

    def _base_clears_supports(
        self,
        bx: float,
        by: float,
        byaw: float,
        supports: list[tuple[float, float, float, float, float]],
        *,
        clearance: float = 0.04,
        rotation_safe: bool = False,
    ) -> bool:
        if not supports:
            return True
        hl, hw, ox, oy, _ = self._base_footprint_2d()
        c, s = math.cos(byaw), math.sin(byaw)
        cx = bx + c * ox - s * oy
        cy = by + s * ox + c * oy
        if rotation_safe:
            r_safe = math.hypot(hl + abs(ox), hw + abs(oy)) + clearance
            return all(
                self._point_clears_obb_2d(cx, cy, r_safe, sx, sy, shx, shy, syaw)
                for sx, sy, shx, shy, syaw in supports
            )
        for sx, sy, shx, shy, syaw in supports:
            if self._obb_overlap_2d(cx, cy, hl + clearance, hw + clearance, byaw, sx, sy, shx, shy, syaw):
                return False
        return True

    def _project_goal_clear_of_supports(
        self,
        gx: float,
        gy: float,
        gyaw: float,
        supports: list[tuple[float, float, float, float, float]],
        *,
        clearance: float = 0.06,
    ) -> tuple[float, float]:
        """Project a colliding navigate goal to the nearest collision-free standoff outside support OBBs."""
        if not supports or self._base_clears_supports(gx, gy, gyaw, supports, clearance=clearance, rotation_safe=False):
            return float(gx), float(gy)
        hl, hw, ox_b, oy_b, _ = self._base_footprint_2d()
        c_b, s_b = math.cos(gyaw), math.sin(gyaw)
        shift_x = c_b * ox_b - s_b * oy_b
        shift_y = s_b * ox_b + c_b * oy_b
        bcx, bcy = float(gx) + shift_x, float(gy) + shift_y
        best_xy: tuple[float, float] | None = None
        best_dist = math.inf
        for sx, sy, shx, shy, syaw in supports:
            if not self._obb_overlap_2d(bcx, bcy, hl + clearance, hw + clearance, gyaw, sx, sy, shx, shy, syaw):
                continue
            c_o, s_o = math.cos(syaw), math.sin(syaw)
            dx_o, dy_o = bcx - sx, bcy - sy
            lx = c_o * dx_o + s_o * dy_o
            ly = -s_o * dx_o + c_o * dy_o
            dyaw = gyaw - syaw
            cd, sd = abs(math.cos(dyaw)), abs(math.sin(dyaw))
            px = cd * hl + sd * hw + clearance + 0.005
            py = sd * hl + cd * hw + clearance + 0.005
            cands_l = (
                (-shx - px, ly),
                (shx + px, ly),
                (lx, -shy - py),
                (lx, shy + py),
                (-shx - px, -shy - py),
                (-shx - px, shy + py),
                (shx + px, -shy - py),
                (shx + px, shy + py),
            )
            for ex_l, ey_l in cands_l:
                wcx = sx + c_o * ex_l - s_o * ey_l
                wcy = sy + s_o * ex_l + c_o * ey_l
                wx, wy = wcx - shift_x, wcy - shift_y
                if not self._base_clears_supports(wx, wy, gyaw, supports, clearance=clearance, rotation_safe=False):
                    continue
                d = math.hypot(wx - gx, wy - gy)
                if d < best_dist:
                    best_dist = d
                    best_xy = (round(wx, 4), round(wy, 4))
        return best_xy if best_xy is not None else (float(gx), float(gy))

    def _plan_base_path_2d(
        self,
        sx_start: float,
        sy_start: float,
        gx: float,
        gy: float,
        supports: list[tuple[float, float, float, float, float]],
        *,
        _allow_escape: bool = True,
    ) -> list[tuple[float, float]]:
        """Compute shortest collision-free 2D base polyline routing cleanly around furniture OBB corners."""
        p0 = (float(sx_start), float(sy_start))
        p1 = (float(gx), float(gy))
        if not supports or math.hypot(p1[0] - p0[0], p1[1] - p0[1]) <= 0.05:
            return [p1]

        r_nom = self._base_sweep_radius(clearance=0.05)
        hl, hw, ox_c, oy_c, _ = self._base_footprint_2d()
        r_min_body = min(hl, hw) + 0.02

        # If start lies inside/too close to a support OBB while goal clears it, back straight out
        # perpendicularly from the nearest face first instead of disabling obstacle avoidance.
        supports_eff = list(supports)
        if _allow_escape:
            for ox, oy, shx, shy, oyaw in supports_eff:
                d0 = self._point_obb_dist_2d(p0[0], p0[1], ox, oy, shx, shy, oyaw)
                d1 = self._point_obb_dist_2d(p1[0], p1[1], ox, oy, shx, shy, oyaw)
                if d0 < r_min_body and d1 > 0.04:
                    c_o, s_o = math.cos(oyaw), math.sin(oyaw)
                    dx_o, dy_o = p0[0] - ox, p0[1] - oy
                    lx = c_o * dx_o + s_o * dy_o
                    ly = -s_o * dx_o + c_o * dy_o
                    esc_r = min(r_nom + 0.02, max(r_min_body + 0.04, d1 - 0.01))
                    face_cands = (
                        (-shx - esc_r, ly),
                        (shx + esc_r, ly),
                        (lx, -shy - esc_r),
                        (lx, shy + esc_r),
                    )
                    best_esc: tuple[float, float] | None = None
                    best_cost = math.inf
                    for ex_l, ey_l in face_cands:
                        wx = ox + c_o * ex_l - s_o * ey_l
                        wy = oy + s_o * ex_l + c_o * ey_l
                        clear_others = all(
                            self._point_clears_obb_2d(wx, wy, r_min_body, sox, soy, sshx, sshy, soyaw)
                            for sox, soy, sshx, sshy, soyaw in supports_eff
                            if not (sox == ox and soy == oy and sshx == shx and sshy == shy)
                        )
                        if not clear_others:
                            continue
                        cost = math.hypot(ex_l - lx, ey_l - ly) + 0.10 * math.hypot(wx - p1[0], wy - p1[1])
                        if cost < best_cost:
                            best_cost = cost
                            best_esc = (wx, wy)
                    if best_esc is not None:
                        tail = self._plan_base_path_2d(
                            best_esc[0], best_esc[1], gx, gy, supports_eff, _allow_escape=False
                        )
                        return [best_esc, *tail]

        # Determine effective safe radius per obstacle so valid narrow-dock endpoints stay outside
        active_obs: list[tuple[float, float, float, float, float, float]] = []
        for ox, oy, shx, shy, oyaw in supports:
            d_end = min(
                self._point_obb_dist_2d(p0[0], p0[1], ox, oy, shx, shy, oyaw),
                self._point_obb_dist_2d(p1[0], p1[1], ox, oy, shx, shy, oyaw),
            )
            eff_r = min(r_nom, d_end - 0.01) if d_end > 0.04 else 0.0
            if eff_r > 0.03:
                active_obs.append((ox, oy, shx, shy, oyaw, eff_r))

        if not active_obs:
            return [p1]

        def _seg_clear(a: tuple[float, float], b: tuple[float, float]) -> bool:
            dist = math.hypot(b[0] - a[0], b[1] - a[1])
            n_samp = max(2, int(math.ceil(dist / 0.06)) + 1)
            for k in range(n_samp):
                t = k / max(1, n_samp - 1)
                px = a[0] + t * (b[0] - a[0])
                py = a[1] + t * (b[1] - a[1])
                for cx_o, cy_o, shx, shy, oyaw, eff_r in active_obs:
                    if not self._point_clears_obb_2d(px, py, eff_r, cx_o, cy_o, shx, shy, oyaw):
                        return False
            return True

        if _seg_clear(p0, p1):
            return [p1]

        nodes: list[tuple[float, float]] = [p0, p1]
        for cx_o, cy_o, shx, shy, oyaw, eff_r in active_obs:
            c_o, s_o = math.cos(oyaw), math.sin(oyaw)
            pad = max(r_nom, eff_r) + 0.04
            ex, ey = shx + pad, shy + pad
            for sx_s, sy_s in ((-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)):
                wx = cx_o + c_o * (sx_s * ex) - s_o * (sy_s * ey)
                wy = cy_o + s_o * (sx_s * ex) + c_o * (sy_s * ey)
                if all(
                    self._point_clears_obb_2d(wx, wy, er - 0.005, ox, oy, hx_i, hy_i, oy_i)
                    for ox, oy, hx_i, hy_i, oy_i, er in active_obs
                ):
                    nodes.append((wx, wy))

        n = len(nodes)
        dists = [math.inf] * n
        prev = [-1] * n
        dists[0] = 0.0
        visited = [False] * n
        for _ in range(n):
            u = -1
            best_d = math.inf
            for idx in range(n):
                if not visited[idx] and dists[idx] < best_d:
                    best_d = dists[idx]
                    u = idx
            if u < 0 or u == 1:
                break
            visited[u] = True
            for v in range(n):
                if visited[v] or v == u:
                    continue
                edge_len = math.hypot(nodes[v][0] - nodes[u][0], nodes[v][1] - nodes[u][1])
                if dists[u] + edge_len < dists[v] and _seg_clear(nodes[u], nodes[v]):
                    dists[v] = dists[u] + edge_len
                    prev[v] = u

        if prev[1] == -1:
            return self._plan_base_grid_2d(p0, p1, active_obs, r_min_body)
        rev: list[tuple[float, float]] = []
        cur = 1
        while cur > 0:
            rev.append(nodes[cur])
            cur = prev[cur]
        rev.reverse()
        return rev

    def _plan_base_grid_2d(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        active_obs: list[tuple[float, float, float, float, float, float]],
        r_min_body: float,
    ) -> list[tuple[float, float]]:
        """2D 8-connected grid Dijkstra fallback when overlapping OBBs block visibility corners."""
        import heapq

        xs = [p0[0], p1[0]]
        ys = [p0[1], p1[1]]
        for ox, oy, shx, shy, _, eff_r in active_obs:
            pad = max(shx, shy) + eff_r + 1.0
            xs.extend((ox - pad, ox + pad))
            ys.extend((oy - pad, oy + pad))
        x_min, x_max = min(xs) - 0.8, max(xs) + 0.8
        y_min, y_max = min(ys) - 0.8, max(ys) + 0.8
        step = max(0.12, (x_max - x_min) / 56.0, (y_max - y_min) / 56.0)
        nx = max(3, int(math.ceil((x_max - x_min) / step)) + 1)
        ny = max(3, int(math.ceil((y_max - y_min) / step)) + 1)

        def to_ij(pt: tuple[float, float]) -> tuple[int, int]:
            return (
                min(nx - 1, max(0, int(round((pt[0] - x_min) / step)))),
                min(ny - 1, max(0, int(round((pt[1] - y_min) / step)))),
            )

        def to_xy(ij: tuple[int, int]) -> tuple[float, float]:
            return (x_min + ij[0] * step, y_min + ij[1] * step)

        s_ij = to_ij(p0)
        g_ij = to_ij(p1)
        for rad_scale in (1.0, 0.72):
            blocked = [[False] * ny for _ in range(nx)]
            for ix in range(nx):
                wx = x_min + ix * step
                for iy in range(ny):
                    if (ix, iy) in (s_ij, g_ij):
                        continue
                    wy = y_min + iy * step
                    for ox, oy, shx, shy, oyaw, eff_r in active_obs:
                        r_req = max(r_min_body, eff_r * rad_scale) if rad_scale < 1.0 else eff_r
                        if not self._point_clears_obb_2d(wx, wy, r_req, ox, oy, shx, shy, oyaw):
                            blocked[ix][iy] = True
                            break

            g_cost: dict[tuple[int, int], float] = {s_ij: 0.0}
            parent: dict[tuple[int, int], tuple[int, int] | None] = {s_ij: None}
            pq: list[tuple[float, tuple[int, int]]] = [(math.hypot(g_ij[0] - s_ij[0], g_ij[1] - s_ij[1]), s_ij)]
            found = False
            while pq:
                _, cur = heapq.heappop(pq)
                if cur == g_ij:
                    found = True
                    break
                cur_g = g_cost[cur]
                for dx_i in (-1, 0, 1):
                    for dy_i in (-1, 0, 1):
                        if dx_i == 0 and dy_i == 0:
                            continue
                        ni, nj = cur[0] + dx_i, cur[1] + dy_i
                        if not (0 <= ni < nx and 0 <= nj < ny) or blocked[ni][nj]:
                            continue
                        nxt = (ni, nj)
                        cand_g = cur_g + (1.41421356 if (dx_i and dy_i) else 1.0)
                        if cand_g < g_cost.get(nxt, math.inf):
                            g_cost[nxt] = cand_g
                            parent[nxt] = cur
                            h = math.hypot(g_ij[0] - ni, g_ij[1] - nj)
                            heapq.heappush(pq, (cand_g + h, nxt))
            if found:
                raw_pts: list[tuple[float, float]] = [p0]
                chain: list[tuple[int, int]] = []
                cur_n: tuple[int, int] | None = g_ij
                while cur_n is not None and cur_n != s_ij:
                    chain.append(cur_n)
                    cur_n = parent.get(cur_n)
                chain.reverse()
                for ij in chain[:-1]:
                    raw_pts.append(to_xy(ij))
                raw_pts.append(p1)

                def _grid_seg_clear(a: tuple[float, float], b: tuple[float, float]) -> bool:
                    d_ab = math.hypot(b[0] - a[0], b[1] - a[1])
                    ns = max(2, int(math.ceil(d_ab / 0.06)) + 1)
                    for k in range(1, ns - 1):
                        t = k / (ns - 1)
                        px = a[0] + t * (b[0] - a[0])
                        py = a[1] + t * (b[1] - a[1])
                        for ox, oy, shx, shy, oyaw, eff_r in active_obs:
                            r_req = max(r_min_body, eff_r * rad_scale) if rad_scale < 1.0 else eff_r
                            if not self._point_clears_obb_2d(px, py, r_req, ox, oy, shx, shy, oyaw):
                                return False
                    return True

                short: list[tuple[float, float]] = []
                idx_a = 0
                while idx_a < len(raw_pts) - 1:
                    next_b = len(raw_pts) - 1
                    while next_b > idx_a + 1 and not _grid_seg_clear(raw_pts[idx_a], raw_pts[next_b]):
                        next_b -= 1
                    short.append(raw_pts[next_b])
                    idx_a = next_b
                return short or [p1]
        return [p1]

    @staticmethod
    def _point_obb_dist_2d(
        px: float, py: float, sx: float, sy: float, shx: float, shy: float, syaw: float
    ) -> float:
        c, s = math.cos(syaw), math.sin(syaw)
        dx, dy = float(px) - sx, float(py) - sy
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        qx = max(-shx, min(shx, lx))
        qy = max(-shy, min(shy, ly))
        return math.hypot(lx - qx, ly - qy)

    def _compute_stand_base(
        self,
        tx: float,
        ty: float,
        *,
        target_z: float | None = None,
        normal_xy: tuple[float, float] | None = None,
        prefer_standoff: bool = False,
        arm: str | None = None,
    ) -> tuple[float, float, float]:
        """Choose a base ``(x, y, yaw)`` placing ``(tx, ty)`` inside reach while avoiding support footprints."""
        if self.fixed_base:
            return self.odometry["x"], self.odometry["y"], self.odometry["yaw"]
        bx, by = self.odometry["x"], self.odometry["y"]
        dx, dy = float(tx) - bx, float(ty) - by
        dist = math.hypot(dx, dy)
        supports = self._support_footprints_xy()
        tool_off = self._arm_tool_offset(arm)
        lat = self._arm_lateral(arm)

        short_horizon = self._episode_horizon() is not None and self._episode_horizon() <= 120
        work_r_min = max(self.spec.reach_min + 0.08, 0.14)
        work_r_max = min(self.spec.reach_max - (0.015 if short_horizon else 0.04), 0.92 if short_horizon else 0.72)
        if self.spec.grid_arm is not None and target_z is not None:
            l_chk = min(max(float(target_z), self.spec.lift_min), self.spec.lift_max)
            valid_r = [r for r in self.spec.grid_arm.axes["reach"] if self.spec.grid_arm.reachable(l_chk, r)]
            if valid_r:
                work_r_min = max(work_r_min, float(min(valid_r)) + 0.04)
                work_r_max = min(work_r_max, float(max(valid_r)) - (0.01 if short_horizon else 0.04))
        if work_r_max < work_r_min:
            work_r_min, work_r_max = self.spec.reach_min, max(self.spec.reach_min, self.spec.reach_max - 0.04)

        eff_min = tool_off + max(self.spec.reach_min + 0.03, 0.08)
        eff_max = tool_off + min(work_r_max, self.spec.reach_max - 0.04)
        l_target = self.spec.home_lift if target_z is None else float(target_z)
        if not prefer_standoff and eff_min <= dist <= eff_max:
            heading, reach, lift = self._target_to_planar(tx, ty, l_target, arm=arm)
            r_c, l_c = self._clamp_reach_lift(reach, lift)
            cur_yaw = float(self.odometry.get("yaw", 0.0))
            in_place_ok = self._base_clears_supports(bx, by, heading, supports, clearance=0.04, rotation_safe=True) or (
                abs(wrap_angle(heading - cur_yaw)) <= 0.45
                and self._base_clears_supports(bx, by, cur_yaw, supports, clearance=0.03, rotation_safe=False)
                and self._base_clears_supports(bx, by, heading, supports, clearance=0.03, rotation_safe=False)
            )
            if (self.spec.grid_arm is None or self.spec.grid_arm.reachable(l_c, r_c)) and in_place_ok:
                return bx, by, heading

        if self.is_dual_arm and not self.fixed_base:
            if target_z is not None and float(target_z) >= 1.32:
                # Stand slightly further back for elevated wall-mounted appliances so the arm clears lower counters/handles
                stand_lo = 0.52
                stand_hi = 0.56
            else:
                stand_lo = min(0.42, max(0.32, eff_max - 0.12))
                stand_hi = min(0.49, max(stand_lo + 0.03, eff_max - 0.03))
        else:
            stand_lo = 0.62 if (not self.fixed_base and self.spec.grid_arm is not None) else 0.59
            stand_hi = 0.67 if (not self.fixed_base and self.spec.grid_arm is not None) else 0.64
        if prefer_standoff and stand_lo <= dist <= (stand_hi + 0.05):
            heading, reach, lift = self._target_to_planar(tx, ty, l_target, arm=arm)
            aligned = True
            if normal_xy is not None:
                nx, ny = float(normal_xy[0]), float(normal_xy[1])
                n_len = math.hypot(nx, ny)
                if n_len > 1e-4:
                    desired_yaw = wrap_angle(math.atan2(-ny / n_len, -nx / n_len))
                    aligned = abs(wrap_angle(heading - desired_yaw)) <= 0.30
            if aligned:
                r_c, l_c = self._clamp_reach_lift(reach, lift)
                if (self.spec.grid_arm is None or self.spec.grid_arm.reachable(l_c, r_c)) and (
                    self._base_clears_supports(bx, by, heading, supports, clearance=0.04, rotation_safe=True)
                ):
                    return bx, by, heading

        opt_stand = min(
            max(stand_lo, tool_off + work_r_min),
            min(stand_hi, eff_max),
        )
        if opt_stand < tool_off + self.spec.reach_min:
            opt_stand = tool_off + 0.5 * (self.spec.reach_min + max(self.spec.reach_min, self.spec.reach_max - 0.04))

        if normal_xy is not None:
            nx, ny = float(normal_xy[0]), float(normal_xy[1])
            n_len = math.hypot(nx, ny)
            yaw_nom = wrap_angle(math.atan2(-ny / n_len, -nx / n_len)) if n_len > 1e-4 else (
                math.atan2(dy, dx) if dist > 1e-4 else self.odometry["yaw"]
            )
            angle_offsets = (0.0,)
        else:
            yaw_nom = math.atan2(dy, dx) if dist > 1e-4 else self.odometry["yaw"]
            has_wall_unit_near = any(
                float(o.top_z) >= 1.25
                and (
                    "cabinet" in str(o.category)
                    or "shelf" in str(o.category)
                    or o.category in ("fridge", "refrigerator")
                )
                and math.hypot(float(o.center[0]) - float(tx), float(o.center[1]) - float(ty)) <= 0.90
                for o in self.objects.values()
            )
            if has_wall_unit_near and not short_horizon:
                angle_offsets = (
                    0.0,
                    0.20,
                    -0.20,
                    0.38,
                    -0.38,
                    0.55,
                    -0.55,
                )
            elif short_horizon:
                angle_offsets = (
                    0.0,
                    0.22,
                    -0.22,
                    0.42,
                    -0.42,
                    math.pi / 4.0,
                    -math.pi / 4.0,
                    math.pi / 2.0,
                    -math.pi / 2.0,
                )
            else:
                angle_offsets = (
                    0.0,
                    0.22,
                    -0.22,
                    0.42,
                    -0.42,
                    math.pi / 4.0,
                    -math.pi / 4.0,
                    math.pi / 2.0,
                    -math.pi / 2.0,
                    3.0 * math.pi / 4.0,
                    -3.0 * math.pi / 4.0,
                    math.pi,
                )

        nom_c, nom_s = math.cos(yaw_nom), math.sin(yaw_nom)
        nom_dock = (
            float(tx) - nom_c * opt_stand + nom_s * lat,
            float(ty) - nom_s * opt_stand - nom_c * lat,
            wrap_angle(yaw_nom),
        )
        if not supports or self._base_clears_supports(nom_dock[0], nom_dock[1], nom_dock[2], supports, clearance=0.05, rotation_safe=True):
            return nom_dock

        # Candidate stand distances outward to arm.reach_max - 0.04 (then inward) to avoid furniture footprints
        cand_stands: list[float] = []
        s_val = opt_stand
        while s_val <= eff_max + 1e-6:
            cand_stands.append(min(s_val, eff_max))
            s_val += 0.04
        if eff_max - cand_stands[-1] > 0.005:
            cand_stands.append(eff_max)
        s_in = opt_stand - 0.04
        while s_in >= eff_min - 1e-6:
            cand_stands.append(max(s_in, eff_min))
            s_in -= 0.04

        clr_passes = ((True, 0.05), (False, 0.05), (False, 0.03))
        if self.is_dual_arm and not self.fixed_base and target_z is not None and float(target_z) >= 1.30:
            clr_passes = ((True, 0.02), (False, 0.0), (False, -0.10))
        for rot_safe, clr_req in clr_passes:
            best_pose: tuple[float, float, float] | None = None
            best_cost = math.inf
            for d_ang in angle_offsets:
                yaw_c = wrap_angle(yaw_nom + d_ang)
                cc, ss = math.cos(yaw_c), math.sin(yaw_c)
                for stand_c in cand_stands:
                    dx_c = float(tx) - cc * stand_c + ss * lat
                    dy_c = float(ty) - ss * stand_c - cc * lat
                    if not self._base_clears_supports(dx_c, dy_c, yaw_c, supports, clearance=clr_req, rotation_safe=rot_safe):
                        continue
                    _, r_try, l_try = self._target_to_planar(tx, ty, l_target, base_xy=(dx_c, dy_c), arm=arm)
                    if r_try > self.spec.reach_max - 0.04 + 1e-4 or r_try < self.spec.reach_min - 1e-4:
                        continue
                    r_c, l_c = self._clamp_reach_lift(r_try, l_try)
                    if self.spec.grid_arm is not None and not self.spec.grid_arm.reachable(l_c, r_c):
                        continue
                    cost = math.hypot(dx_c - bx, dy_c - by) + 0.35 * abs(d_ang) + 0.15 * abs(stand_c - opt_stand)
                    if cost < best_cost:
                        best_cost = cost
                        best_pose = (dx_c, dy_c, yaw_c)
            if best_pose is not None:
                return best_pose

        # If target sits deep over a large tabletop so no dock fully clears all OBBs, pick maximum-standoff
        # valid pose inside reach_max - 0.015 maximizing base clearance from furniture OBBs.
        hl, hw, ox_b, oy_b, _ = self._base_footprint_2d()
        eff_hard_max = tool_off + min(self.spec.reach_max - 0.015, 0.92 if short_horizon else 0.74)
        fb_stands = list(dict.fromkeys([*cand_stands, eff_hard_max]))
        best_fb: tuple[float, float, float] | None = None
        best_fb_score: tuple[float, float] = (-math.inf, -math.inf)
        for d_ang in angle_offsets:
            yaw_c = wrap_angle(yaw_nom + d_ang)
            cc, ss = math.cos(yaw_c), math.sin(yaw_c)
            for stand_c in fb_stands:
                dx_c = float(tx) - cc * stand_c + ss * lat
                dy_c = float(ty) - ss * stand_c - cc * lat
                _, r_try, l_try = self._target_to_planar(tx, ty, l_target, base_xy=(dx_c, dy_c), arm=arm)
                if r_try > self.spec.reach_max - 0.015 + 1e-4 or r_try < self.spec.reach_min - 1e-4:
                    continue
                r_c, l_c = self._clamp_reach_lift(r_try, l_try)
                if self.spec.grid_arm is not None and not self.spec.grid_arm.reachable(l_c, r_c):
                    continue
                bc_x = dx_c + cc * ox_b - ss * oy_b
                bc_y = dy_c + ss * ox_b + cc * oy_b
                min_clr = min(
                    (self._point_obb_dist_2d(bc_x, bc_y, sx_o, sy_o, shx_o, shy_o, syaw_o) - max(hl, hw)
                     for sx_o, sy_o, shx_o, shy_o, syaw_o in supports),
                    default=0.0,
                )
                score = (round(min_clr, 3), -0.35 * abs(d_ang) - 0.1 * math.hypot(dx_c - bx, dy_c - by))
                if score > best_fb_score:
                    best_fb_score = score
                    best_fb = (dx_c, dy_c, yaw_c)
        return best_fb if best_fb is not None else nom_dock

    @staticmethod
    def _narrow_interior_median_xy(pts: np.ndarray | None) -> tuple[float, float] | None:
        """Return unquantized tight interior-mask median XY for narrow/thin objects (min_xy <= 0.032m)."""
        if pts is None or len(pts) < 8:
            return None
        work = pts
        if len(work) >= 12:
            z_cut = float(np.percentile(work[:, 2], 35))
            hi_z = work[work[:, 2] >= z_cut]
            if len(hi_z) >= 8:
                work = hi_z
        xy = work[:, :2]
        med0 = np.median(xy, axis=0)
        centered = xy - med0
        cov = np.cov(centered.T)
        if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
            return float(med0[0]), float(med0[1])
        eigvals, eigvecs = np.linalg.eigh(cov)
        maj_ax = eigvecs[:, int(np.argmax(eigvals))]
        min_ax = eigvecs[:, int(np.argmin(eigvals))]
        p_maj = centered @ maj_ax
        p_min = centered @ min_ax
        maj_lo, maj_hi = float(np.percentile(p_maj, 10)), float(np.percentile(p_maj, 90))
        min_lo, min_hi = float(np.percentile(p_min, 15)), float(np.percentile(p_min, 85))
        interior = xy[
            (p_maj >= maj_lo) & (p_maj <= maj_hi)
            & (p_min >= min_lo) & (p_min <= min_hi)
        ]
        use_xy = interior if len(interior) >= 4 else xy
        med = np.median(use_xy, axis=0)
        return float(med[0]), float(med[1])

    @staticmethod
    def _bilateral_midpoint_xy(pts_2d: np.ndarray, span_min: float = 0.105) -> tuple[float, float] | None:
        """Return symmetric bounding midpoint when continuous bilateral extent straddles center without air gaps."""
        if pts_2d is None or len(pts_2d) < 8:
            return None
        grid_xy = np.round(pts_2d[:, :2] * 100.0).astype(np.int64)
        _, uniq_idx = np.unique(grid_xy, axis=0, return_index=True)
        u = pts_2d[uniq_idx, :2] if len(uniq_idx) >= 6 else pts_2d[:, :2]
        if len(u) < 8:
            return None
        if len(u) >= 24:
            lo_xy = np.percentile(u, 2, axis=0)
            hi_xy = np.percentile(u, 98, axis=0)
        else:
            lo_xy = u.min(axis=0)
            hi_xy = u.max(axis=0)
        if max(float(hi_xy[0] - lo_xy[0]), float(hi_xy[1] - lo_xy[1])) < span_min:
            return None
        u_mid = 0.5 * (lo_xy + hi_xy)
        cov_u = np.cov(u.T)
        eigvals_u, eigvecs_u = np.linalg.eigh(cov_u)
        maj_ax = eigvecs_u[:, int(np.argmax(eigvals_u))]
        proj = (u - u_mid) @ maj_ax
        if (
            int((proj < -0.035).sum()) >= 2
            and int((proj > 0.035).sum()) >= 2
            and int((np.abs(proj) <= 0.025).sum()) >= 2
        ):
            return float(u_mid[0]), float(u_mid[1])
        return None

    def _dense_core(
        self,
        pts: np.ndarray | None,
        cx: float,
        cy: float,
        *,
        allow_compact: bool = True,
        min_tail_span: float = 0.0,
    ) -> tuple[float, float, np.ndarray | None]:
        """Return dense 2D body ``(cx, cy, core_pts)`` rejecting sparse handle/spout/bleed tails."""
        if pts is None or len(pts) < 12:
            return cx, cy, pts
        if allow_compact and min_tail_span <= 0.0 and float(pts[:, 2].max() - pts[:, 2].min()) < 0.135:
            bilat = self._bilateral_midpoint_xy(pts[:, :2])
            if bilat is not None:
                return bilat[0], bilat[1], pts
        sub = pts[:, :2] if len(pts) <= 120 else pts[np.linspace(0, len(pts) - 1, 120, dtype=int), :2]
        dmat = np.hypot(sub[:, 0:1] - sub[None, :, 0], sub[:, 1:2] - sub[None, :, 1])
        counts = (dmat <= 0.040).sum(axis=1)
        near_max = np.nonzero(counts >= int(counts.max()) - max(1, int(0.05 * len(sub))))[0]
        mode_idx = int(near_max[np.argmin(np.hypot(sub[near_max, 0] - cx, sub[near_max, 1] - cy))])
        mode_xy = sub[mode_idx]
        in_core = np.hypot(pts[:, 0] - mode_xy[0], pts[:, 1] - mode_xy[1]) <= 0.048
        core = pts[in_core]
        if len(core) < max(8, int(0.42 * len(pts))):
            return cx, cy, pts
        if min_tail_span > 0.0 and len(pts) > 35:
            span_all = max(
                float(np.percentile(pts[:, 0], 98) - np.percentile(pts[:, 0], 2)),
                float(np.percentile(pts[:, 1], 98) - np.percentile(pts[:, 1], 2)),
            )
        else:
            span_all = max(float(pts[:, 0].max() - pts[:, 0].min()), float(pts[:, 1].max() - pts[:, 1].min()))
        if min_tail_span > 0.0 and span_all <= min_tail_span:
            return cx, cy, pts
        span_core_trim = max(
            float(np.percentile(core[:, 0], 90) - np.percentile(core[:, 0], 10)),
            float(np.percentile(core[:, 1], 90) - np.percentile(core[:, 1], 10)),
        )
        pts_out = pts[~in_core]
        one_sided_tail = True
        if len(pts_out) >= 4:
            rel_out = pts_out[:, :2] - mode_xy
            mean_norm = float(np.linalg.norm(rel_out.mean(axis=0)))
            avg_rad = float(np.mean(np.linalg.norm(rel_out, axis=1)))
            if avg_rad > 1e-4 and (mean_norm / avg_rad) < 0.45:
                one_sided_tail = False
        if min_tail_span == 0.0 and not one_sided_tail:
            return cx, cy, pts
        compact_dense = (
            allow_compact
            and one_sided_tail
            and span_core_trim <= 0.068
            and span_all <= 0.14
            and len(core) >= max(16, int(0.65 * len(pts)))
        )
        tail_ratio = 1.35 if min_tail_span > 0.0 else 1.58
        if (span_all > tail_ratio * max(span_core_trim, 0.02) and span_core_trim <= 0.115) or compact_dense:
            cx_c = 0.5 * (float(np.percentile(core[:, 0], 10)) + float(np.percentile(core[:, 0], 90)))
            cy_c = 0.5 * (float(np.percentile(core[:, 1], 10)) + float(np.percentile(core[:, 1], 90)))
            return cx_c, cy_c, core
        return cx, cy, pts

    def _select_grasp_pose(
        self,
        obj: _TrackedObject,
        *,
        base_xy: tuple[float, float] | None = None,
        arm: str | None = None,
    ) -> tuple[float, float, float, float, bool]:
        """Choose ``(gx, gy, gz, wrist_yaw, is_rim_grasp)`` from live RGB-D points.

        Wide/hollow containers (e.g., bowls, cups, mugs, baskets) are grasped at their closest
        perimeter rim point with jaws straddling the rim wall perpendicularly, rather than
        pinching empty air at the bowl center.
        """
        raw_cx, raw_cy, cz = float(obj.center[0]), float(obj.center[1]), float(obj.center[2])
        is_cont_obj = _is_container_obj(obj)
        has_cavity = obj.interior_z is not None and (float(obj.rim_z if obj.rim_z is not None else obj.top_z) - float(obj.interior_z)) > 0.015
        raw_pts = obj.points
        if raw_pts is not None and len(raw_pts) >= 4:
            pts_mean = raw_pts.mean(axis=0)
            if float(np.linalg.norm(pts_mean[:2] - np.array([raw_cx, raw_cy]))) > max(
                0.14, 0.65 * float(max(obj.size[0], obj.size[1]))
            ):
                raw_pts = None
        raw_z_span = (
            float(raw_pts[:, 2].max() - raw_pts[:, 2].min())
            if (raw_pts is not None and len(raw_pts) >= 4)
            else float(obj.size[2])
        )
        upright_torso_used = False
        torso_yaw = float(obj.yaw)
        if (
            not is_cont_obj
            and not has_cavity
            and raw_pts is not None
            and len(raw_pts) >= 16
            and raw_z_span >= 0.090
        ):
            r_z_lo = float(raw_pts[:, 2].min())
            if raw_z_span >= 0.145:
                torso = raw_pts[
                    (raw_pts[:, 2] >= r_z_lo + 0.22 * raw_z_span)
                    & (raw_pts[:, 2] <= r_z_lo + 0.72 * raw_z_span)
                ]
            else:
                z_hi_frac = 0.96
                mid_seg = raw_pts[
                    (raw_pts[:, 2] >= r_z_lo + 0.22 * raw_z_span)
                    & (raw_pts[:, 2] <= r_z_lo + 0.72 * raw_z_span)
                ]
                top_seg = raw_pts[raw_pts[:, 2] > r_z_lo + 0.72 * raw_z_span]
                if len(mid_seg) >= 6 and len(top_seg) >= 4:
                    mid_w = max(float(np.ptp(mid_seg[:, 0])), float(np.ptp(mid_seg[:, 1])), 1e-4)
                    top_w = max(float(np.ptp(top_seg[:, 0])), float(np.ptp(top_seg[:, 1])))
                    if top_w >= 1.45 * mid_w:
                        z_hi_frac = 0.72
                torso = raw_pts[
                    (raw_pts[:, 2] >= r_z_lo + 0.18 * raw_z_span)
                    & (raw_pts[:, 2] <= r_z_lo + z_hi_frac * raw_z_span)
                ]
            if len(torso) >= max(8, int(0.15 * len(raw_pts))):
                # Use 3D 1cm-voxel density so vertical trunk columns beat flat horizontal outstretched gloves/palms
                grid_xyz = np.round(torso * 100.0).astype(np.int64)
                _, uniq3_idx = np.unique(grid_xyz, axis=0, return_index=True)
                v3_torso = torso[uniq3_idx] if len(uniq3_idx) >= 6 else torso
                sub_3 = v3_torso if len(v3_torso) <= 140 else v3_torso[np.linspace(0, len(v3_torso) - 1, 140, dtype=int)]
                dm_3 = np.linalg.norm(sub_3[:, None, :] - sub_3[None, :, :], axis=2)
                mode_xy = sub_3[int(np.argmax((dm_3 <= 0.042).sum(axis=1))), :2]

                bilat_mid = self._bilateral_midpoint_xy(torso[:, :2]) if raw_z_span < 0.135 else None
                if bilat_mid is not None:
                    cx, cy = bilat_mid
                else:
                    grid_xy = np.round(torso[:, :2] * 100.0).astype(np.int64)
                    _, uniq_idx = np.unique(grid_xy, axis=0, return_index=True)
                    u_torso = torso[uniq_idx, :2] if len(uniq_idx) >= 6 else torso[:, :2]
                    if len(u_torso) >= 8:
                        core_u = u_torso[np.hypot(u_torso[:, 0] - mode_xy[0], u_torso[:, 1] - mode_xy[1]) <= 0.045]
                        span_all_u = max(float(np.ptp(u_torso[:, 0])), float(np.ptp(u_torso[:, 1])))
                        span_core_u = max(float(np.ptp(core_u[:, 0])), float(np.ptp(core_u[:, 1]))) if len(core_u) >= 2 else span_all_u
                        if len(core_u) >= max(6, int(0.50 * len(u_torso))) and span_all_u > 1.42 * max(span_core_u, 1e-4):
                            u_torso = core_u
                    cx = 0.5 * (float(np.percentile(u_torso[:, 0], 20)) + float(np.percentile(u_torso[:, 0], 80)))
                    cy = 0.5 * (float(np.percentile(u_torso[:, 1], 20)) + float(np.percentile(u_torso[:, 1], 80)))
                pts = torso
                upright_torso_used = True
                try:
                    _, _, torso_yaw = box_of(torso)
                except Exception:
                    torso_yaw = float(obj.yaw)
        if not upright_torso_used:
            cx, cy, pts = self._dense_core(
                raw_pts,
                raw_cx,
                raw_cy,
                allow_compact=not (is_cont_obj or has_cavity),
                min_tail_span=0.145 if (is_cont_obj or has_cavity) else 0.0,
            )
        trimmed_core = pts is not raw_pts
        top_z = float(raw_pts[:, 2].max()) if (upright_torso_used and raw_pts is not None) else (float(pts[:, 2].max()) if trimmed_core else float(obj.top_z))
        bottom_z = float(raw_pts[:, 2].min()) if (upright_torso_used and raw_pts is not None) else (float(pts[:, 2].min()) if trimmed_core else float(obj.bottom_z))
        bx, by = (self.odometry["x"], self.odometry["y"]) if base_xy is None else base_xy

        if upright_torso_used:
            dx = float(np.percentile(pts[:, 0], 92) - np.percentile(pts[:, 0], 8))
            dy = float(np.percentile(pts[:, 1], 92) - np.percentile(pts[:, 1], 8))
        elif pts is not None and len(pts) >= 8:
            dx = float(pts[:, 0].max() - pts[:, 0].min())
            dy = float(pts[:, 1].max() - pts[:, 1].min())
        else:
            dx, dy = float(obj.size[0]), float(obj.size[1])
        span_xy = max(dx, dy) if (trimmed_core or upright_torso_used) else max(dx, dy, float(obj.size[0]), float(obj.size[1]))
        short_xy = min(dx, dy) if (trimmed_core or upright_torso_used) else min(dx, dy, float(obj.size[0]), float(obj.size[1]))
        jaw_thresh = max(0.085, float(self.spec.jaw_opening) + 0.005)

        rim_z = float(obj.rim_z) if (obj.rim_z is not None and not trimmed_core) else top_z
        is_wide_cup = ("cup" in str(obj.category).lower() or "mug" in str(obj.category).lower()) and span_xy >= 0.080
        is_cont = _is_container_obj(obj) or is_wide_cup
        is_hollow = ((not trimmed_core) and (not upright_torso_used) and (obj.interior_z is not None) and (rim_z - float(obj.interior_z)) > 0.015) or is_wide_cup
        if not upright_torso_used and pts is not None and len(pts) >= 16:
            r = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            r_max = max(float(np.percentile(r, 85 if trimmed_core else 95)), 1e-4)
            inner = r <= 0.35 * r_max
            outer = r >= 0.55 * r_max
            if int(outer.sum()) >= 4:
                rim_z = max(rim_z, float(np.percentile(pts[outer, 2], 92)))
            if int(inner.sum()) < max(3, int(0.03 * len(pts))) and span_xy > 0.085 and (is_cont or (top_z - bottom_z) <= 0.12):
                is_hollow = True
            elif is_cont and int(inner.sum()) >= 3:
                in_z = float(np.percentile(pts[inner, 2], 35))
                if rim_z - in_z > 0.015:
                    is_hollow = True

        use_rim = (
            short_xy > (jaw_thresh if is_cont else jaw_thresh + 0.025)
            or (is_hollow and span_xy > 0.095)
            or (span_xy > jaw_thresh + 0.020 and is_cont)
        )
        if is_cont and short_xy <= max(0.050, float(self.spec.jaw_opening) - 0.008) and span_xy >= 1.45 * max(short_xy, 1e-3):
            use_rim = False
        if upright_torso_used and short_xy <= jaw_thresh + 0.035 and not is_cont:
            use_rim = False
        if use_rim and pts is not None and len(pts) >= 6:
            z_cut = max(bottom_z + 0.010, rim_z - 0.025)
            rim_pts = pts[pts[:, 2] >= z_cut]
            if len(rim_pts) < 4:
                rim_pts = pts
            r_rim = np.hypot(rim_pts[:, 0] - cx, rim_pts[:, 1] - cy)
            if is_wide_cup and span_xy >= 1.35 * max(short_xy, 1e-3) and len(rim_pts) >= 8:
                # Exclude far thin handle tip so rim grasp lands on the cup bowl wall rather than the handle end
                r_cap_c = float(np.percentile(r_rim, 72))
                bowl_rim = rim_pts[r_rim <= r_cap_c]
                if len(bowl_rim) >= 4:
                    rim_pts = bowl_rim
                    r_rim = np.hypot(rim_pts[:, 0] - cx, rim_pts[:, 1] - cy)
            if len(rim_pts) >= 8:
                r_thresh = max(float(np.percentile(r_rim, 55)), 0.30 * span_xy if span_xy > 0.10 else 0.0)
                outer_rim = rim_pts[r_rim >= r_thresh]
                if len(outer_rim) < 3 and span_xy > 0.10:
                    outer_rim = rim_pts[r_rim >= 0.28 * span_xy]
                if len(outer_rim) < 3:
                    outer_rim = rim_pts[r_rim >= float(np.percentile(r_rim, 55))]
                if len(outer_rim) >= 3:
                    rim_pts = outer_rim
            if len(rim_pts) >= 8:
                sub_r = rim_pts[:, :2]
                d_r = np.hypot(sub_r[:, 0:1] - sub_r[None, :, 0], sub_r[:, 1:2] - sub_r[None, :, 1])
                sup_pts = rim_pts[(d_r <= 0.035).sum(axis=1) >= max(3, int(0.10 * len(rim_pts)))]
                if len(sup_pts) >= 4:
                    rim_pts = sup_pts

            dists = np.hypot(rim_pts[:, 0] - bx, rim_pts[:, 1] - by)
            nearest = rim_pts[int(np.argmin(dists))]
            cluster = rim_pts[np.hypot(rim_pts[:, 0] - nearest[0], rim_pts[:, 1] - nearest[1]) <= 0.025]
            if len(cluster) == 0:
                cluster = nearest[None, :]
            rx = float(np.median(cluster[:, 0]))
            ry = float(np.median(cluster[:, 1]))
            rad_dx, rad_dy = cx - rx, cy - ry
            rad_d = math.hypot(rad_dx, rad_dy)
            if rad_d > 0.030:
                # Center gripper jaw mid-plane cleanly on the rim wall
                rx += 0.008 * (rad_dx / rad_d)
                ry += 0.008 * (rad_dy / rad_d)
                rad_dx, rad_dy = cx - rx, cy - ry
                rad_d = math.hypot(rad_dx, rad_dy)

            rim_drop = 0.024 if (rim_z - bottom_z) <= 0.055 else 0.020
            gz = max(bottom_z + 0.010, rim_z - rim_drop)
            if rim_z - 0.005 >= bottom_z + 0.012:
                gz = min(gz, rim_z - 0.005)
            gz = min(max(gz, self.spec.lift_min), self.spec.lift_max)

            heading, _, _ = self._target_to_planar(rx, ry, gz, base_xy=(bx, by), arm=arm)
            if rad_d > 1e-4:
                phi_rad = math.atan2(rad_dy, rad_dx)
            else:
                phi_rad = heading
            cand1 = wrap_angle(phi_rad - math.pi / 2.0 - heading)
            cand2 = wrap_angle(phi_rad + math.pi / 2.0 - heading)
            wy = cand1 if abs(cand1) <= abs(cand2) else cand2
            wy = min(max(wy, -self.spec.wrist_yaw_max), self.spec.wrist_yaw_max)
            return rx, ry, gz, wy, True

        span_z = top_z - bottom_z
        if upright_torso_used:
            z_pref = bottom_z + 0.56 * span_z
            gz = max(bottom_z + 0.015, min(z_pref, top_z - 0.020))
        else:
            if (self._episode_horizon() or 9999) <= 120 and self.is_dual_arm and 0.020 <= span_z <= 0.105:
                # For short-horizon dual-arm multi-finger hands grasping compact objects, aim at robust lower-equator
                z_pref = max(cz - 0.012, min(cz, bottom_z + 0.025)) if span_z > 0.045 else (cz - 0.012)
                gz = max(bottom_z, min(z_pref, top_z - 0.008))
            else:
                z_pref = (cz - 0.006) if (span_z <= 0.045 and self.is_dual_arm) else ((cz + 0.004) if span_z <= 0.075 else (cz + 0.010))
                if not trimmed_core and span_z <= 0.075 and pts is not None and len(pts) >= 16:
                    z_lo_c = float(np.percentile(pts[:, 2], 5))
                    z_top_c = float(np.percentile(pts[:, 2], 95))
                    if z_top_c - z_lo_c >= 0.025:
                        z_pref = min(z_pref, 0.5 * (z_lo_c + z_top_c) + 0.002, z_top_c - 0.014)
                elif trimmed_core and 0.025 <= span_z <= 0.075:
                    z_pref = min(z_pref, 0.5 * (bottom_z + top_z) + 0.002, top_z - 0.014)
                gz = max(bottom_z + 0.008, min(z_pref, top_z - 0.008))
            if self.fixed_base and self.is_dual_arm and self.spec.lift_min <= 0.01 and span_z <= 0.030:
                # Keep thin tabletop grasps centered on the object body while staying clear of the table surface
                thin_gz = max(bottom_z + 0.004, min(cz, top_z - 0.005))
                thin_floor = (self.spec.lift_min + 0.016) if (short_xy <= 0.028 and span_z <= 0.022) else (self.spec.lift_min + 0.012)
                gz = max(thin_gz, thin_floor)
            elif (
                self.fixed_base
                and self.is_dual_arm
                and self.spec.lift_min <= 0.01
                and 0.030 < span_z <= 0.055
                and bottom_z <= 0.025
                and short_xy <= 0.055
            ):
                # Keep steep-pitch grasps on compact tabletop blocks above the pointed-jaw table-contact floor
                gz = max(gz, min(top_z - 0.008, self.spec.lift_min + 0.027))
        if (
            not upright_torso_used
            and not use_rim
            and pts is not None
            and len(pts) >= 8
            and short_xy <= 0.032
            and span_xy <= 0.20
        ):
            narrow_mid = self._narrow_interior_median_xy(pts)
            if narrow_mid is not None:
                cx, cy = narrow_mid
        gz = min(max(gz, self.spec.lift_min), self.spec.lift_max)
        if self.spec.grid_arm is not None:
            _, r_g, _ = self._target_to_planar(cx, cy, gz, base_xy=(bx, by), arm=arm)
            if not self.spec.grid_arm.reachable(gz, r_g):
                lowered = False
                for dz_step in (0.005, 0.010, 0.015):
                    gz_try = max(self.spec.lift_min, bottom_z + 0.008, gz - dz_step)
                    if self.spec.grid_arm.reachable(gz_try, r_g):
                        gz = gz_try
                        lowered = True
                        break
                if not lowered:
                    gz = max(self.spec.lift_min, bottom_z + 0.012, gz - 0.012)
        wy = 0.0
        obb_long = max(float(obj.size[0]), float(obj.size[1])) if not trimmed_core else span_xy
        obb_short = min(float(obj.size[0]), float(obj.size[1])) if not trimmed_core else short_xy
        eff_long = max(span_xy, obb_long)
        eff_short = min(short_xy, obb_short)
        aspect_elongated = (
            eff_long >= 0.085
            and eff_short <= 0.085
            and eff_long >= 1.50 * max(eff_short, 0.02)
        )
        if eff_short <= 0.105 and (span_xy > jaw_thresh or aspect_elongated):
            heading, _, _ = self._target_to_planar(cx, cy, gz, base_xy=(bx, by), arm=arm)
            yaw_ref = torso_yaw if upright_torso_used else obj.yaw
            c1 = wrap_angle(yaw_ref - heading)
            c2 = wrap_angle(yaw_ref + math.pi - heading)
            wy = c1 if abs(c1) <= abs(c2) else c2
            wy = min(max(wy, -self.spec.wrist_yaw_max), self.spec.wrist_yaw_max)
        return cx, cy, gz, wy, False

    @staticmethod
    def _isolate_handle_cluster(
        protruding: np.ndarray,
        obj_xy: np.ndarray,
        n_xy: np.ndarray,
        link_m: float = 0.024,
    ) -> np.ndarray:
        """Split protruding face points via 3D single-linkage so paired handles don't merge."""
        pts = protruding if len(protruding) <= 240 else protruding[np.linspace(0, len(protruding) - 1, 240, dtype=int)]
        n = len(pts)
        scores = (pts[:, :2] - obj_xy) @ n_xy
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        adj = dmat <= link_m
        visited = [False] * n
        comps: list[list[int]] = []
        for i in range(n):
            if visited[i]:
                continue
            queue = [i]
            visited[i] = True
            comp: list[int] = []
            while queue:
                cur = queue.pop()
                comp.append(cur)
                for nxt in np.nonzero(adj[cur])[0]:
                    ni = int(nxt)
                    if not visited[ni]:
                        visited[ni] = True
                        queue.append(ni)
            comps.append(comp)
        multi = [c for c in comps if len(c) >= 2] or comps
        global_max = float(scores.max())
        def _rank(comp: list[int]) -> tuple[bool, float, float]:
            sub = pts[comp]
            p_max = float(scores[comp].max())
            d_obj = float(np.hypot(np.median(sub[:, 0]) - obj_xy[0], np.median(sub[:, 1]) - obj_xy[1]))
            return (p_max >= global_max - 0.008, -d_obj, p_max)
        best = max(multi, key=_rank)
        return pts[best]

    def _outward_broad_face_normal(
        self, obj: _TrackedObject, minor_n: np.ndarray, robot_n: np.ndarray
    ) -> np.ndarray | None:
        """For thin edge-on leaves (e.g. open door), pick the outer broad face away from neighbor bodies."""
        body_vec = np.zeros(2, float)
        for cand in self.objects.values():
            if cand.id == obj.id or float(cand.size.max()) < 0.35:
                continue
            diff = cand.center[:2] - obj.center[:2]
            dist = float(np.linalg.norm(diff))
            if 0.08 <= dist <= 1.40:
                body_vec += diff / ((dist + 0.10) * dist)
        out_n = np.array(minor_n, float)
        norm_v = float(np.linalg.norm(body_vec))
        if norm_v > 0.05:
            if float(out_n @ body_vec) > 0.0:
                out_n = -out_n
        elif float(out_n @ robot_n) < 0.0:
            out_n = -out_n
        return out_n / max(float(np.linalg.norm(out_n)), 1e-6)

    def _parent_surface_normal(
        self,
        obj: _TrackedObject,
        hx: float,
        hy: float,
        hz: float,
        robot_n: np.ndarray,
    ) -> tuple[float, float] | None:
        """Inherit the broad front-face planar normal from an enclosing appliance/cabinet."""
        obj_is_drawer = _is_drawer_cat(obj.category) and not _is_handle_cat(obj.category)
        best_rank: tuple | None = None
        best_n: tuple[float, float] | None = None
        obj_is_hinged = obj.category in _HINGED_DOOR_CATS
        for allow_bank_align in ((False, True) if obj_is_hinged else (False,)):
            for cand in self.objects.values():
                if cand.id == obj.id or float(cand.size.max()) < 0.25:
                    continue
                if obj_is_drawer and (_is_drawer_cat(cand.category) or float(cand.size.max()) < 0.45):
                    continue
                cpts = cand.points
                if cpts is None or len(cpts) < 12:
                    continue
                pmin = cpts.min(axis=0)
                pmax = cpts.max(axis=0)
                if not allow_bank_align:
                    xy_pad = 0.42 if obj_is_drawer else 0.14
                    if not (
                        pmin[0] - xy_pad <= hx <= pmax[0] + xy_pad
                        and pmin[1] - xy_pad <= hy <= pmax[1] + xy_pad
                        and pmin[2] - 0.12 <= hz <= pmax[2] + 0.12
                    ):
                        continue
                else:
                    if float(cand.size.max()) < 0.40 or cand.category not in ("cabinet", "lower_cabinet", "upper_cabinet", "cabinet_door", "counter"):
                        continue
                    same_tier = abs(float(cand.center[2]) - float(hz)) <= 0.25
                    below_bank = float(pmax[2]) - 0.12 <= float(hz)
                    if not (same_tier or below_bank):
                        continue
                    xy_pad_x = 0.60 if same_tier else 0.30
                    xy_pad_y = 0.35 if same_tier else 0.45
                    if not (
                        pmin[0] - xy_pad_x <= hx <= pmax[0] + xy_pad_x
                        and pmin[1] - xy_pad_y <= hy <= pmax[1] + xy_pad_y
                    ):
                        continue
                cand_normals: list[np.ndarray] = []
                cy_c, sy_c = math.cos(float(cand.yaw)), math.sin(float(cand.yaw))
                for ux_a, uy_a in ((cy_c, sy_c), (-cy_c, -sy_c), (-sy_c, cy_c), (sy_c, -cy_c)):
                    v_a = np.array([ux_a, uy_a], float)
                    if float(v_a @ robot_n) >= (0.55 if allow_bank_align else 0.25):
                        cand_normals.append(v_a)
                d_out = np.array([float(hx) - float(cand.center[0]), float(hy) - float(cand.center[1])], float)
                d_out_norm = float(np.hypot(d_out[0], d_out[1]))
                best_slab_rank: tuple[bool, float, float] | None = None
                norm_c: np.ndarray | None = None
                norm_protrudes = False
                for cand_axis in cand_normals:
                    ax_proj = (cpts[:, :2] - cand.center[:2]) @ cand_axis
                    p_outer = float(np.percentile(ax_proj, 97))
                    slab = cpts[ax_proj >= p_outer - 0.045]
                    if len(slab) < 8:
                        continue
                    fc = slab[:, :2] - slab[:, :2].mean(axis=0)
                    ev, vec = np.linalg.eigh((fc.T @ fc) / len(fc))
                    if ev[1] <= 0.002 or ev[0] >= 0.25 * ev[1]:
                        continue
                    cn = vec[:, 0]
                    if float(cn @ robot_n) < 0.0:
                        cn = -cn
                    cn_u = cn / max(float(np.linalg.norm(cn)), 1e-6)
                    dot_r = float(cn_u @ robot_n)
                    if dot_r < (0.55 if allow_bank_align else 0.30):
                        continue
                    prot = bool(obj_is_drawer and d_out_norm >= 0.04 and float(cn_u @ d_out) >= 0.03)
                    slab_rk = (prot, round(dot_r, 2), float(ev[1]))
                    if best_slab_rank is None or slab_rk > best_slab_rank:
                        best_slab_rank = slab_rk
                        norm_c = cn_u
                        norm_protrudes = prot
                if norm_c is None:
                    c_proj = (cpts[:, :2] - cand.center[:2]) @ robot_n
                    c_front = cpts[c_proj >= np.percentile(c_proj, 55)]
                    if len(c_front) < 8:
                        continue
                    fc = c_front[:, :2] - c_front[:, :2].mean(axis=0)
                    ev, vec = np.linalg.eigh((fc.T @ fc) / len(fc))
                    if ev[1] <= 0.002 or ev[0] >= 0.25 * ev[1]:
                        continue
                    cand_n = vec[:, 0]
                    if float(cand_n @ robot_n) < 0.0:
                        cand_n = -cand_n
                    if float(cand_n @ robot_n) < (0.55 if allow_bank_align else 0.35):
                        continue
                    norm_c = cand_n / max(float(np.linalg.norm(cand_n)), 1e-6)
                rank = (
                    not allow_bank_align,
                    cand.category in _PANEL_APPLIANCE_CATS,
                    not _cat_matches_any(cand.category, _TABLETOP_SUPPORT_CATS),
                    obj.on == cand.id,
                    norm_protrudes,
                    round(float(norm_c @ robot_n), 2),
                    float(cand.size.max()) + (10.0 if obj.on == cand.id else 0.0),
                )
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best_n = (float(norm_c[0]), float(norm_c[1]))
            if best_n is not None:
                return best_n
        return best_n

    def _housing_outward_normal(
        self,
        obj: _TrackedObject,
        hx: float,
        hy: float,
        hz: float,
    ) -> tuple[float, float] | None:
        """Compute outward face normal pointing away from an enclosing non-tabletop housing body."""
        best_rank: tuple[bool, bool, float, float] | None = None
        best_n: tuple[float, float] | None = None
        obj_max = float(obj.size.max())
        for cand in self.objects.values():
            if cand.id == obj.id or cand.category in _STRUCTURAL_CATS:
                continue
            if _cat_matches_any(cand.category, _TABLETOP_SUPPORT_CATS) and float(cand.size[2]) < 0.28:
                continue
            if float(cand.size[2]) < 0.12 or float(min(cand.size[0], cand.size[1])) < 0.12 or float(cand.size.max()) < max(0.14, 1.35 * obj_max):
                continue
            if not (float(cand.bottom_z) - 0.04 <= hz <= float(cand.top_z) + 0.04):
                continue
            cy_c, sy_c = math.cos(float(cand.yaw)), math.sin(float(cand.yaw))
            dx, dy = float(hx) - float(cand.center[0]), float(hy) - float(cand.center[1])
            if math.hypot(dx, dy) < 0.04:
                continue
            lx = cy_c * dx + sy_c * dy
            ly = -sy_c * dx + cy_c * dy
            hx_c = max(0.03, 0.5 * float(cand.size[0]))
            hy_c = max(0.03, 0.5 * float(cand.size[1]))
            edge_gap = max(0.0, abs(lx) - hx_c) + max(0.0, abs(ly) - hy_c)
            if edge_gap > 0.22:
                continue
            rx_n, ry_n = abs(lx) / hx_c, abs(ly) / hy_c
            if max(rx_n, ry_n) < 0.65:
                continue
            if rx_n >= ry_n:
                sgn = 1.0 if lx >= 0.0 else -1.0
                nx, ny = sgn * cy_c, sgn * sy_c
            else:
                sgn = 1.0 if ly >= 0.0 else -1.0
                nx, ny = -sgn * sy_c, sgn * cy_c
            rank = (
                cand.category in _PANEL_APPLIANCE_CATS or cand.category in _OPENABLE_CATS,
                obj.on == cand.id,
                -round(edge_gap, 3),
                float(cand.size.max()),
            )
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_n = (float(nx), float(ny))
        return best_n

    @staticmethod
    def _drawer_front_slab_center(
        pts: np.ndarray,
        front: np.ndarray,
        cz: float,
        n_xy: np.ndarray,
        bottom_z: float,
        top_z: float,
    ) -> tuple[float, float, float]:
        """Compute symmetric tangential midpoint, front-face depth, and safe vertical height for drawer close."""
        t_vec = np.array([-n_xy[1], n_xy[0]], float)
        t_all = pts[:, :2] @ t_vec
        t_fr = front[:, :2] @ t_vec
        t_span_fr = float(np.percentile(t_fr, 95) - np.percentile(t_fr, 5))
        t_span_all = float(np.percentile(t_all, 95) - np.percentile(t_all, 5))
        if len(front) >= 12 and t_span_fr >= 0.55 * max(t_span_all, 0.10):
            t_mid = 0.5 * (float(np.percentile(t_fr, 5)) + float(np.percentile(t_fr, 95)))
        else:
            t_mid = 0.5 * (float(np.percentile(t_all, 5)) + float(np.percentile(t_all, 95)))
        f_vals = front[:, :2] @ n_xy
        p96 = float(np.percentile(f_vals, 96))
        outer = front[f_vals >= p96 - 0.040]
        if len(outer) < 4:
            outer = front
        f_front = float(np.percentile(outer[:, :2] @ n_xy, 88))
        hx = float(t_vec[0] * t_mid + n_xy[0] * f_front)
        hy = float(t_vec[1] * t_mid + n_xy[1] * f_front)
        hz = max(min(float(np.median(outer[:, 2])), cz + 0.02), bottom_z + 0.45 * max(top_z - bottom_z, 0.04))
        return hx, hy, hz

    @staticmethod
    def _obb_slab_front_normal(
        pts: np.ndarray,
        cx: float,
        cy: float,
        obj_yaw: float,
        robot_n: np.ndarray,
    ) -> np.ndarray | None:
        """Fit outward normal on outermost OBB-aligned face slabs, avoiding diagonal corner PCA."""
        c, s = math.cos(obj_yaw), math.sin(obj_yaw)
        axes = (
            np.array([c, s], float),
            np.array([-c, -s], float),
            np.array([-s, c], float),
            np.array([s, -c], float),
        )
        best_n: np.ndarray | None = None
        best_score: tuple[float, float] = (-1.0, -1.0)
        ctr = np.array([cx, cy], float)
        for cand_ax in axes:
            dot_rob = float(cand_ax @ robot_n)
            if dot_rob < 0.35:
                continue
            ax_proj = (pts[:, :2] - ctr) @ cand_ax
            p_out = float(np.percentile(ax_proj, 97))
            slab = pts[ax_proj >= p_out - 0.045]
            if len(slab) < 6:
                continue
            t_ax = np.array([-float(cand_ax[1]), float(cand_ax[0])], float)
            t_span = float(np.ptp(slab[:, :2] @ t_ax))
            if t_span < 0.055:
                continue
            fc = slab[:, :2] - slab[:, :2].mean(axis=0)
            ev, vec = np.linalg.eigh((fc.T @ fc) / len(fc))
            if ev[1] <= 0.0004 or ev[0] >= 0.25 * ev[1]:
                continue
            cn = vec[:, 0]
            if float(cn @ robot_n) < 0.0:
                cn = -cn
            if float(cn @ cand_ax) >= 0.75 and float(cn @ robot_n) >= 0.35:
                score = (round(dot_rob, 2), t_span)
                if score > best_score:
                    best_score = score
                    best_n = cn / max(float(np.linalg.norm(cn)), 1e-6)
        return best_n

    @staticmethod
    def _core_obb_points(
        obj: _TrackedObject,
        margin_xy: float = 0.05,
        margin_z: float = 0.025,
    ) -> np.ndarray | None:
        """Filter out untrimmed 2% mask-bleed tail points beyond the tracked object's core spatial envelope."""
        pts = obj.points
        if pts is None or len(pts) < 12:
            return pts
        dx = pts[:, 0] - float(obj.center[0])
        dy = pts[:, 1] - float(obj.center[1])
        r_max = 0.5 * math.hypot(float(obj.size[0]), float(obj.size[1])) + margin_xy
        keep = (
            ((dx * dx + dy * dy) <= (r_max * r_max))
            & (pts[:, 2] >= float(obj.bottom_z) - margin_z)
            & (pts[:, 2] <= float(obj.top_z) + margin_z)
        )
        return pts[keep] if int(keep.sum()) >= min(12, len(pts)) else pts

    def _select_front_point(
        self,
        obj: _TrackedObject,
        *,
        prefer_protrusion: bool = True,
        base_xy: tuple[float, float] | None = None,
    ) -> tuple[float, float, float, float, float]:
        """Locate ``(hx, hy, hz, nx, ny)`` on the object's front face / handle facing the robot.

        ``(nx, ny)`` is the unit outward surface normal pointing from the object toward the robot
        (or away from the cabinet cavity for thin open edge-on door leaves).
        """
        cx, cy, cz = float(obj.center[0]), float(obj.center[1]), float(obj.center[2])
        bx, by = (self.odometry["x"], self.odometry["y"]) if base_xy is None else base_xy
        rx, ry = bx - cx, by - cy
        r_norm = math.hypot(rx, ry)
        if self.fixed_base and r_norm < 0.25 and math.hypot(*self.spec.pivot) > 0.1:
            # When pivot sits inside the workspace (nonzero base-to-pivot offset), -pivot is the base direction.
            rx, ry = -float(self.spec.pivot[0]) - cx, -float(self.spec.pivot[1]) - cy
            r_norm = math.hypot(rx, ry)
        if r_norm > 1e-4:
            n_xy = np.array([rx / r_norm, ry / r_norm], float)
        else:
            n_xy = np.array([-math.cos(self.odometry["yaw"]), -math.sin(self.odometry["yaw"])], float)

        housing_n: tuple[float, float] | None = None
        if (self.fixed_base and r_norm < 0.25) or (
            self._parent_surface_normal(obj, cx, cy, cz, n_xy) is None
            and (float(obj.size.max()) < 0.22 or _is_drawer_cat(obj.category) or _is_pure_pressable_obj(obj))
        ):
            housing_n = self._housing_outward_normal(obj, cx, cy, cz)
            if housing_n is not None:
                n_xy = np.array(housing_n, float)

        pts = self._core_obb_points(obj)
        if pts is not None and len(pts) >= 6:
            proj = (pts[:, :2] - np.array([cx, cy])) @ n_xy
            if float(obj.size.max()) < 0.14:
                front = pts[proj >= np.percentile(proj, 60)]
                if len(front) == 0:
                    front = pts
                hx = float(np.median(front[:, 0]))
                hy = float(np.median(front[:, 1]))
                hz = float(np.median(front[:, 2]))
                p_nrm = self._parent_surface_normal(obj, hx, hy, hz, n_xy)
                if p_nrm is not None:
                    nx, ny = p_nrm
                elif housing_n is not None:
                    nx, ny = housing_n
                else:
                    nx, ny = float(n_xy[0]), float(n_xy[1])
            else:
                h_max = float(max(obj.size[0], obj.size[1]))
                h_min = max(float(min(obj.size[0], obj.size[1])), 1e-3)
                edge_on_leaf = False
                if len(pts) >= 12:
                    all_c = pts[:, :2] - pts[:, :2].mean(axis=0)
                    cov_all = (all_c.T @ all_c) / len(all_c)
                    ev_all, vec_all = np.linalg.eigh(cov_all)
                    if ev_all[1] > 0.002 and ev_all[0] < 0.25 * ev_all[1]:
                        minor_n = vec_all[:, 0]
                        major_n = vec_all[:, 1]
                        if (
                            not prefer_protrusion
                            and (h_max / h_min) >= 2.2
                            and abs(float(minor_n @ n_xy)) < 0.55
                            and abs(float(major_n @ n_xy)) > 0.65
                        ):
                            out_n = self._outward_broad_face_normal(obj, minor_n, n_xy)
                            if out_n is not None:
                                n_xy = out_n
                                edge_on_leaf = True

                front = pts[proj >= np.percentile(proj, 55)] if not edge_on_leaf else pts
                if len(front) < 4:
                    front = pts
                own_planar = False
                if not edge_on_leaf and len(pts) >= 10:
                    slab_n = self._obb_slab_front_normal(pts, cx, cy, float(obj.yaw), n_xy)
                    if slab_n is not None:
                        n_xy = slab_n
                        own_planar = True
                    else:
                        all_p = pts[:, :2] - pts[:, :2].mean(axis=0)
                        ev_p, vec_p = np.linalg.eigh((all_p.T @ all_p) / len(all_p))
                        if ev_p[1] > 0.002 and ev_p[0] < 0.25 * ev_p[1] and abs(float(vec_p[:, 0] @ n_xy)) >= 0.55:
                            n0 = vec_p[:, 0] if float(vec_p[:, 0] @ n_xy) >= 0.0 else -vec_p[:, 0]
                            src_pts = pts
                        else:
                            n0 = n_xy
                            src_pts = front
                        fp_body = (src_pts[:, :2] - np.array([cx, cy])) @ n0
                        b_lo, b_hi = float(np.percentile(fp_body, 10)), float(np.percentile(fp_body, 72))
                        body_front = src_pts[(fp_body >= b_lo) & (fp_body <= b_hi)]
                        if len(body_front) < 8:
                            body_front = src_pts
                        fc = body_front[:, :2] - body_front[:, :2].mean(axis=0)
                        cov = (fc.T @ fc) / len(fc)
                        eigvals, eigvecs = np.linalg.eigh(cov)
                        if eigvals[1] > 0.002 and eigvals[0] < 0.25 * eigvals[1]:
                            cand_n = eigvecs[:, 0]
                            if float(cand_n @ n_xy) < 0.0:
                                cand_n = -cand_n
                            if float(cand_n @ n_xy) >= 0.55:
                                n_xy = cand_n / max(float(np.linalg.norm(cand_n)), 1e-6)
                                own_planar = True
                if not edge_on_leaf and (
                    not own_planar
                    or float(max(obj.size[0], obj.size[1])) < 0.22
                    or _is_handle_cat(obj.category)
                    or (obj.category in _HINGED_DOOR_CATS and float(min(obj.size[0], obj.size[1])) >= 0.14)
                ):
                    p_nrm = self._parent_surface_normal(obj, cx, cy, cz, n_xy)
                    if p_nrm is not None:
                        n_xy = np.array(p_nrm, float)
                if _is_drawer_cat(obj.category) and not _is_handle_cat(obj.category):
                    robot_dir = np.array([rx / r_norm, ry / r_norm], float) if r_norm > 1e-4 else n_xy
                    if obj.front_normal is not None:
                        fn_arr = np.array(obj.front_normal, float)
                        if float(fn_arr @ robot_dir) > -0.25 and (not prefer_protrusion or float(fn_arr @ n_xy) < 0.70):
                            n_xy = fn_arr
                    elif max(float(obj.size[0]), float(obj.size[1])) / max(min(float(obj.size[0]), float(obj.size[1])), 1e-4) >= 2.8:
                        obj.front_normal = (float(n_xy[0]), float(n_xy[1]))
                f_proj = (pts[:, :2] - np.array([cx, cy])) @ n_xy
                if not prefer_protrusion and (_is_drawer_cat(obj.category) or (not edge_on_leaf and float(np.ptp(f_proj)) >= 0.12)):
                    p95_f = float(np.percentile(f_proj, 95))
                    front = pts[f_proj >= p95_f - 0.055]
                else:
                    front_pct = 45 if edge_on_leaf else 65
                    front = pts[f_proj >= np.percentile(f_proj, front_pct)]
                if len(front) < 4:
                    front = pts
                if prefer_protrusion and not edge_on_leaf and float(obj.size[2]) > 0.35:
                    if _is_drawer_cat(obj.category):
                        band = front[front[:, 2] >= float(obj.top_z) - 0.25]
                    else:
                        band = front[
                            (front[:, 2] >= float(obj.bottom_z) + 0.10)
                            & (front[:, 2] <= float(obj.top_z) - 0.12)
                        ]
                    if len(band) >= 6:
                        front = band
                if prefer_protrusion and not edge_on_leaf and _is_drawer_cat(obj.category) and not _is_handle_cat(obj.category):
                    # Exclude overhanging countertop lips at top_z so p98 locks onto the drawer handle below
                    below_lip = front[front[:, 2] <= float(obj.top_z) - 0.038]
                    if len(below_lip) >= 6 and (float(below_lip[:, 2].max()) - float(below_lip[:, 2].min())) >= 0.045:
                        has_over_counter = any(
                            cand.id != obj.id
                            and _cat_matches_any(cand.category, _TABLETOP_SUPPORT_CATS)
                            and abs(float(cand.bottom_z) - float(obj.top_z)) <= 0.12
                            and float(cand.top_z) >= float(obj.top_z) - 0.02
                            and float(cand.center[0] - 0.5 * max(cand.size[0], cand.size[1]) - 0.12) <= cx <= float(cand.center[0] + 0.5 * max(cand.size[0], cand.size[1]) + 0.12)
                            and float(cand.center[1] - 0.5 * max(cand.size[0], cand.size[1]) - 0.12) <= cy <= float(cand.center[1] + 0.5 * max(cand.size[0], cand.size[1]) + 0.12)
                            for cand in self.objects.values()
                        )
                        fp_raw = (front[:, :2] - np.array([cx, cy])) @ n_xy
                        prot_raw = front[fp_raw >= float(np.percentile(fp_raw, 98)) - 0.015]
                        t_vec_l = np.array([-float(n_xy[1]), float(n_xy[0])], float)
                        prot_span = float(np.ptp(prot_raw[:, :2] @ t_vec_l)) if len(prot_raw) >= 2 else 0.0
                        fp_below = (below_lip[:, :2] - np.array([cx, cy])) @ n_xy
                        below_prot = (float(np.percentile(fp_below, 98)) - float(np.percentile(fp_below, 50))) >= 0.008
                        if (
                            len(prot_raw) >= 2
                            and float(np.median(prot_raw[:, 2])) > float(obj.top_z) - 0.040
                            and (has_over_counter or (prot_span >= 0.24 and below_prot) or float(obj.size[2]) >= 0.155)
                        ):
                            front = below_lip
                fp_front = (front[:, :2] - np.array([cx, cy])) @ n_xy
                p98 = float(np.percentile(fp_front, 98))
                p50 = float(np.percentile(fp_front, 50))
                if prefer_protrusion and not edge_on_leaf and (p98 - p50) >= 0.010:
                    protruding = front[fp_front >= p98 - 0.015]
                    if len(protruding) >= 2:
                        tip = self._isolate_handle_cluster(protruding, np.array([cx, cy], float), n_xy)
                    else:
                        tip = front[fp_front >= float(np.percentile(fp_front, 95))]
                    hz_val = float(np.median(tip[:, 2]))
                    if _is_drawer_cat(obj.category) and not _is_handle_cat(obj.category) and len(tip) >= 6:
                        z_span_tip = float(np.percentile(tip[:, 2], 75)) - float(np.percentile(tip[:, 2], 25))
                        if z_span_tip >= 0.018:
                            hz_val = float(np.percentile(tip[:, 2], 25))
                    hx, hy, hz = float(np.median(tip[:, 0])), float(np.median(tip[:, 1])), hz_val
                    if _is_drawer_cat(obj.category) and not _is_handle_cat(obj.category):
                        t_vec_d = np.array([-n_xy[1], n_xy[0]], float)
                        t_span_d = float(np.ptp(pts[:, :2] @ t_vec_d))
                        lat_err = abs((hx - cx) * float(t_vec_d[0]) + (hy - cy) * float(t_vec_d[1]))
                        if t_span_d >= 0.36 and lat_err > 0.20 * t_span_d:
                            # Reject asymmetric side-wall corner bleed in favor of centered front slab
                            hx, hy, hz_slab = self._drawer_front_slab_center(
                                pts, front, cz, n_xy, float(obj.bottom_z), float(obj.top_z)
                            )
                            hz = obj.handle_z if obj.handle_z is not None else max(hz, hz_slab)
                else:
                    if not prefer_protrusion and _is_drawer_cat(obj.category) and not _is_handle_cat(obj.category) and len(front) >= 4:
                        hx, hy, hz = self._drawer_front_slab_center(
                            pts, front, cz, n_xy, float(obj.bottom_z), float(obj.top_z)
                        )
                    else:
                        hx, hy, hz = float(np.median(front[:, 0])), float(np.median(front[:, 1])), float(np.median(front[:, 2]))
                    if edge_on_leaf:
                        if float(obj.top_z) - float(obj.bottom_z) >= 0.75:
                            hz = min(max(0.90, cz + 0.20), float(obj.top_z) - 0.10)
                        else:
                            hz = cz
                nx, ny = float(n_xy[0]), float(n_xy[1])
        else:
            p_nrm = self._parent_surface_normal(obj, cx, cy, cz, n_xy) if float(obj.size.max()) < 0.22 else None
            if p_nrm is not None:
                n_xy = np.array(p_nrm, float)
            elif housing_n is not None:
                n_xy = np.array(housing_n, float)
            nx, ny = float(n_xy[0]), float(n_xy[1])
            half_d = max(0.0, 0.5 * float(min(obj.size[0], obj.size[1])) - 0.01)
            hx, hy, hz = cx + nx * half_d, cy + ny * half_d, cz

        if obj.top_z - obj.bottom_z > 0.05:
            hz = min(max(hz, float(obj.bottom_z) + 0.02), float(obj.top_z) - 0.02)
        hz = min(max(hz, self.spec.lift_min), self.spec.lift_max)
        return hx, hy, hz, nx, ny

    def _directional_spot_on(self, support: _TrackedObject, align_to: str) -> tuple[float, float] | None:
        """Return a quarter-extent offset inside the support's oriented footprint."""
        direction = {
            "back": (1.0, 0.0), "rear": (1.0, 0.0), "front": (-1.0, 0.0),
            "left": (0.0, 1.0), "right": (0.0, -1.0),
        }.get(align_to)
        if direction is None or not (
            _is_container_obj(support) or _cat_matches_any(support.category, _SUPPORT_CATS | _OPENABLE_CATS)
            or "support-surface" in support.affordances
        ):
            return None
        angle = float(self.odometry["yaw"])
        u, v = direction
        dx = u * math.cos(angle) - v * math.sin(angle)
        dy = u * math.sin(angle) + v * math.cos(angle)
        rel = angle - float(support.yaw)
        along = (abs(u * math.cos(rel) - v * math.sin(rel)), abs(u * math.sin(rel) + v * math.cos(rel)))
        extent = sum(component * float(size) for component, size in zip(along, support.size[:2]))
        edge = min(0.5 * float(size) / component
                   for component, size in zip(along, support.size[:2]) if component > 1e-9)
        shift = min(0.25 * extent, 0.95 * edge)
        return float(support.center[0] + dx * shift), float(support.center[1] + dy * shift)

    def _free_spot_on(self, support: _TrackedObject, held_size: np.ndarray,
                      offset: list[float] | None, clearance: float = 0.015,
                      *, held_id_override: str | None = None) -> tuple[float, float]:
        if offset is not None:
            ox, oy = float(offset[0]), float(offset[1])
            c, s = math.cos(support.yaw), math.sin(support.yaw)
            return float(support.center[0] + c * ox - s * oy), float(support.center[1] + s * ox + c * oy)
        if _is_container_obj(support) or (support.size[0] <= 0.35 and support.size[1] <= 0.35):
            if (
                _is_container_obj(support)
                and float(max(support.size[0], support.size[1])) >= 0.50
                and support.points is not None
                and len(support.points) >= 16
            ):
                # Multi-basin/wide hollow container (e.g. double sink): avoid raised center divider
                pts_c = support.points
                z_lo_c = float(np.percentile(pts_c[:, 2], 40))
                low_pts = pts_c[pts_c[:, 2] <= z_lo_c + 0.025]
                if len(low_pts) >= 8:
                    c_a, s_a = math.cos(support.yaw), math.sin(support.yaw)
                    u_ax = np.array([c_a, s_a], float) if float(support.size[0]) >= float(support.size[1]) else np.array([-s_a, c_a], float)
                    rel_all = (pts_c[:, :2] - support.center[:2]) @ u_ax
                    rel_low = (low_pts[:, :2] - support.center[:2]) @ u_ax
                    mid_all = pts_c[np.abs(rel_all) <= 0.06]
                    neg_low = low_pts[rel_low < -0.06]
                    pos_low = low_pts[rel_low > 0.06]
                    mid_low = low_pts[np.abs(rel_low) <= 0.06]
                    has_divider = (
                        (len(neg_low) >= 4 or len(pos_low) >= 4)
                        and (
                            len(mid_low) < 0.15 * len(low_pts)
                            or (len(mid_all) >= 3 and float(np.median(mid_all[:, 2])) >= z_lo_c + 0.025)
                        )
                    )
                    if has_divider:
                        bx_c, by_c = float(self.odometry["x"]), float(self.odometry["y"])
                        cands_basin = [g for g in (neg_low, pos_low) if len(g) >= 4]
                        if cands_basin:
                            best_g = min(
                                cands_basin,
                                key=lambda g: (
                                    -len(g) if abs(len(neg_low) - len(pos_low)) > max(4, int(0.35 * len(low_pts))) else 0,
                                    math.hypot(float(np.median(g[:, 0])) - bx_c, float(np.median(g[:, 1])) - by_c),
                                ),
                            )
                            return float(np.median(best_g[:, 0])), float(np.median(best_g[:, 1]))
            return float(support.center[0]), float(support.center[1])
        # Search small candidate offsets on a larger surface avoiding objects resting on it
        with self._lock:
            held_set = {x for x in (self.held_id, self.holding_left, self.holding_right, held_id_override) if x is not None}
            occupants = [o for o in self.objects.values()
                         if o.id != support.id and o.id not in held_set
                         and (o.on == support.id or abs(o.bottom_z - support.top_z) < 0.08)]
        is_shelf_sup = _is_shelf_cat(support.category) or (
            float(support.center[2]) >= 1.20
            and float(support.size[2]) <= 0.28
            and float(min(support.size[0], support.size[1])) <= 0.45
        )
        is_recessed_enclosure = is_shelf_sup or (
            support.category in (
                "cabinet", "open_cabinet", "cupboard", "microwave", "fridge", "refrigerator", "oven", "toaster_oven",
            )
            and (float(support.size[2]) >= 0.12 or float(support.top_z) >= 1.20)
        )
        margin = (0.06 if is_recessed_enclosure else 0.04) + 0.5 * float(max(held_size[0], held_size[1]))
        mx_s = (0.11 + 0.5 * float(max(held_size[0], held_size[1]))) if (is_recessed_enclosure and float(support.size[0]) >= 0.55) else margin
        my_s = (0.11 + 0.5 * float(max(held_size[0], held_size[1]))) if (is_recessed_enclosure and float(support.size[1]) >= 0.55) else margin
        hx = max(0.0, float(support.size[0]) / 2.0 - mx_s)
        hy = max(0.0, float(support.size[1]) / 2.0 - my_s)
        bx, by = self.odometry["x"], self.odometry["y"]
        c, s = math.cos(support.yaw), math.sin(support.yaw)
        best = (float(support.center[0]), float(support.center[1]))
        best_score = math.inf
        fnx_s, fny_s = 0.0, -1.0
        if is_recessed_enclosure:
            _, _, _, fnx_s, fny_s = self._select_front_point(support, prefer_protrusion=False)
        grid = (-0.6, -0.3, 0.0, 0.3, 0.6)
        for u in grid:
            for v in grid:
                px = float(support.center[0] + c * (u * hx) - s * (v * hy))
                py = float(support.center[1] + s * (u * hx) + c * (v * hy))
                blocked = any(
                    math.hypot(px - o.center[0], py - o.center[1])
                    < 0.5 * max(held_size[0], held_size[1]) + 0.5 * max(o.size[0], o.size[1]) + clearance
                    for o in occupants
                )
                if blocked:
                    continue
                if is_recessed_enclosure:
                    # On enclosed/recessed cabinet cavities & shelves, prefer interior depth away from the front lip
                    dx_s, dy_s = px - float(support.center[0]), py - float(support.center[1])
                    depth_in = dx_s * (-fnx_s) + dy_s * (-fny_s)
                    lat_off = abs(dx_s * (-fny_s) + dy_s * fnx_s)
                    bay_pen = 0.0
                    if (
                        float(max(support.size[0], support.size[1])) >= 0.50
                        and support.points is not None
                        and len(support.points) >= 16
                    ):
                        # Check lateral column support along shelf width so shadowed rear wall points do not penalize bay center
                        rel_all_s = support.points[:, :2] - support.center[:2]
                        pts_lat = rel_all_s[:, 0] * (-fny_s) + rel_all_s[:, 1] * fnx_s
                        cand_lat = dx_s * (-fny_s) + dy_s * fnx_s
                        near_pts = support.points[np.abs(pts_lat - cand_lat) <= 0.11]
                        if len(near_pts) < 3:
                            bay_pen = 0.50
                        else:
                            # Prefer deep open-bay shelf points over shallow front-plane dividers/closed doors
                            rel_near = near_pts[:, :2] - support.center[:2]
                            near_depth = float(np.median(rel_near[:, 0] * (-fnx_s) + rel_near[:, 1] * (-fny_s)))
                            p70_depth = float(np.percentile(rel_all_s[:, 0] * (-fnx_s) + rel_all_s[:, 1] * (-fny_s), 70))
                            if near_depth < p70_depth - 0.05:
                                bay_pen = 0.35
                    d = abs(depth_in - 0.05) + 1.20 * lat_off + bay_pen
                else:
                    d = math.hypot(px - bx, py - by)
                if d < best_score:
                    best_score = d
                    best = (px, py)
        return best

    def _is_floating_target(
        self,
        sup: _TrackedObject,
        sx: float,
        sy: float,
        *,
        size_override: np.ndarray | None = None,
        center_z: float | None = None,
        bottom_z: float | None = None,
    ) -> bool:
        """True when a compact target marker floats in mid-air above empty space rather than resting on a support."""
        sup_sz = sup.size if size_override is None else size_override
        sup_cz = float(sup.center[2]) if center_z is None else float(center_z)
        sup_bz = float(sup.bottom_z) if bottom_z is None else float(bottom_z)
        if (
            sup.category in _SUPPORT_CATS
            or _is_container_obj(sup)
            or float(sup_sz.max()) > 0.10
        ):
            return False
        short_h_ft = len(self.objects) <= 6 or (self._episode_horizon() is not None and self._episode_horizon() <= 120)
        if short_h_ft and any(w in str(sup.category).lower() for w in ("sphere", "marker", "goal", "target")):
            return True
        below_top: float | None = None
        for cand in self.objects.values():
            if cand.id == sup.id or cand.id == self.held_id or cand.category in _STRUCTURAL_CATS:
                continue
            if float(cand.center[2]) >= sup_cz - 0.01:
                continue
            c_yaw = float(cand.yaw)
            cc, ss = math.cos(c_yaw), math.sin(c_yaw)
            dx, dy = float(sx) - float(cand.center[0]), float(sy) - float(cand.center[1])
            lx, ly = cc * dx + ss * dy, -ss * dx + cc * dy
            if abs(lx) <= 0.5 * float(cand.size[0]) + 0.05 and abs(ly) <= 0.5 * float(cand.size[1]) + 0.05:
                local_z = float(cand.top_z)
                if cand.points is not None and len(cand.points) >= 8:
                    near_p = cand.points[np.hypot(cand.points[:, 0] - sx, cand.points[:, 1] - sy) <= 0.12]
                    if len(near_p) >= 3:
                        local_z = float(np.percentile(near_p[:, 2], 75))
                    elif float(cand.size[0]) >= 0.50 or float(cand.size[1]) >= 0.50:
                        local_z = float(np.median(cand.points[:, 2]))
                if below_top is None or local_z > below_top:
                    below_top = local_z
        if below_top is not None:
            return sup_bz - below_top >= 0.025
        return sup_bz >= 0.030

    def _memory_snapshot(self, skill: str, plan: dict, params: dict) -> world_icl_ledger.Snapshot:
        """Capture tracked state under the runtime lock without issuing sensor or motion calls."""
        target = next((value for key in ("target", "support", "on", "part", "into")
                       if isinstance(value := plan.get(key) or params.get(key), str)), None)
        obj = self.objects.get(target) if target else None
        arm = _normalize_arm_name(plan.get("arm") or params.get("arm"))
        if self.is_dual_arm and arm not in ("left", "right"):
            arm = self.active_arm
        return world_icl_ledger.Snapshot(
            target=target, arm=arm if self.is_dual_arm else None,
            position=tuple(map(float, obj.center)) if obj is not None else None,
            last_seen=float(obj.last_seen) if obj is not None else None,
            base=tuple(float(self.odometry.get(axis, 0)) for axis in ("x", "y", "yaw")),
            holding=self._arm_held(arm) if self.is_dual_arm else self.held_id,
            signature=world_icl_ledger.action_signature(skill, params),
        )

    def predict(self, skill: str, params: dict) -> dict:
        params = dict(params or {})
        self._read_proprio()
        with self._lock:
            now = float(self.stamp)
            rcpt_id = f"rcpt-{next(self._next_rcpt)}"
            max_risk = 0.60 if skill == "pick" else 0.35
            issues: list[str] = []
            blockers: list[dict] = []
            plan: dict[str, Any] = {"skill": skill}
            risk = 0.05
            raw_arm = params.get("arm", "auto")
            norm_arm_req = _normalize_arm_name(raw_arm)
            if params.get("arm") is not None and norm_arm_req is None:
                issues.append(f"unknown arm {raw_arm!r}; expected 'left', 'right', 'L', 'R', or 'auto'")

            if skill not in _DIRECT_SKILLS:
                issues.append(f"unknown skill {skill!r}; known: {', '.join(_DIRECT_SKILLS)}")
            elif skill == "navigate":
                if self.fixed_base:
                    issues.append("fixed base: navigate is not supported on this robot")
                else:
                    tid = params.get("target")
                    if isinstance(tid, str) and tid in self.objects:
                        obj_nav = self.objects[tid]
                        hx, hy, hz, nx, ny = self._select_front_point(obj_nav, prefer_protrusion=False)
                        gx, gy, gyaw = self._compute_stand_base(
                            hx, hy, target_z=hz, normal_xy=(nx, ny), prefer_standoff=True
                        )
                        plan.update({"x": gx, "y": gy, "yaw": gyaw, "dock": [gx, gy],
                                     "path": [[self.odometry["x"], self.odometry["y"]], [gx, gy]]})
                    else:
                        try:
                            gx, gy = float(params["x"]), float(params["y"])
                            gyaw = wrap_angle(float(params["yaw"])) if params.get("yaw") is not None else self.odometry["yaw"]
                            if not (math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw)):
                                raise ValueError("non-finite goal")
                            supports_nav = self._support_footprints_xy()
                            short_h_nav = self._episode_horizon() is not None and self._episode_horizon() <= 120
                            if supports_nav:
                                raw_gx, raw_gy = gx, gy
                                nav_clear = max(0.06, float(self.spec.base_radius) + 0.04) if short_h_nav else 0.06
                                gx, gy = self._project_goal_clear_of_supports(gx, gy, gyaw, supports_nav, clearance=nav_clear)
                                if (
                                    short_h_nav
                                    and math.hypot(gx - raw_gx, gy - raw_gy) > 0.10
                                    and math.hypot(gx - float(self.odometry["x"]), gy - float(self.odometry["y"])) <= 0.25
                                ):
                                    issues.append(
                                        "robot is already flush against the support/table edge; "
                                        "use pick or place directly instead of navigating into the table"
                                    )
                            if not issues:
                                plan.update({"x": gx, "y": gy, "yaw": gyaw, "dock": [gx, gy],
                                             "path": [[self.odometry["x"], self.odometry["y"]], [gx, gy]]})
                        except (KeyError, TypeError, ValueError) as exc:
                            issues.append(f"navigate needs finite x and y ({exc})")

            elif skill == "pick":
                tid = params.get("target")
                if not isinstance(tid, str) or tid not in self.objects:
                    issues.append(f"unknown target {tid!r} in Ego-State")
                elif not issues:
                    obj = self.objects[tid]
                    chosen_arm: str | None = None
                    if self.is_dual_arm:
                        chosen_arm = self._select_arm_for_target(obj.center, requested_arm=raw_arm, action="pick")
                        if norm_arm_req in ("left", "right"):
                            held_sel = self._arm_held(chosen_arm)
                            if held_sel is not None and held_sel != tid:
                                issues.append(f"{chosen_arm} gripper already holds {held_sel}; place or release it first")
                        elif self.holding_left is not None and self.holding_right is not None and tid not in (self.holding_left, self.holding_right):
                            issues.append(
                                f"both grippers already hold objects ({self.holding_left}, {self.holding_right}); place or release one first"
                            )
                    elif self.held_id is not None and self.held_id != tid:
                        issues.append(f"gripper already holds {self.held_id}; place or release it first")

                    if not issues:
                        is_fixed_lever = self._is_lever_like_control(obj) and "graspable" not in (obj.affordances or ())
                        if _is_pure_pressable_obj(obj) or is_fixed_lever:
                            hx, hy, hz, nx, ny = self._resolve_press_target(obj)
                            if self.is_dual_arm and norm_arm_req == "auto":
                                chosen_arm = self._select_arm_for_target((hx, hy, hz), requested_arm=raw_arm, action="press")
                            dock_x, dock_y, _ = self._compute_stand_base(
                                hx, hy, target_z=hz, normal_xy=(nx, ny), prefer_standoff=True, arm=chosen_arm
                            )
                            heading, reach, lift = self._target_to_planar(hx, hy, hz, base_xy=(dock_x, dock_y), arm=chosen_arm)
                            if self.fixed_base:
                                issues.extend(self._check_envelope(reach, lift))
                            if not issues:
                                r_c, l_c = self._clamp_reach_lift(reach, lift)
                                plan.update({
                                    "target": tid,
                                    "targetP": [round(hx, 4), round(hy, 4), round(hz, 4)],
                                    "normal": [round(nx, 4), round(ny, 4)],
                                    "reach": round(r_c, 4),
                                    "lift": round(l_c, 4),
                                    "yaw": round(heading, 4),
                                    "dock": [round(dock_x, 4), round(dock_y, 4)],
                                    "arm": chosen_arm if self.is_dual_arm else params.get("arm"),
                                })
                        elif obj.category in _SUPPORT_CATS and "graspable" not in obj.affordances:
                            issues.append(f"{tid} ({obj.category}) is a support surface, not graspable")
                        elif obj.size.min() > 0.50:
                            issues.append(f"{tid} ({obj.category}, size {obj.size.round(3).tolist()}) is too large to grasp")
                        else:
                            handover_from = self._detect_bimanual_handover_source(tid, chosen_arm)
                            if handover_from is not None and chosen_arm is not None:
                                try:
                                    src_tcp = self._tcp_map_pos(arm=handover_from)
                                except Exception:
                                    src_tcp = obj.center.copy()
                                tx, ty = float(src_tcp[0]), float(src_tcp[1])
                                gz = min(max(float(src_tcp[2]), self.spec.lift_min), self.spec.lift_max)
                                dock_x, dock_y, _ = self._compute_stand_base(tx, ty, target_z=gz, arm=chosen_arm)
                                heading, reach, lift = self._target_to_planar(tx, ty, gz, base_xy=(dock_x, dock_y), arm=chosen_arm)
                                if self.fixed_base and self._check_envelope(reach, lift):
                                    ml = self._arm_mount("left")
                                    mr = self._arm_mount("right")
                                    odom_h = self.odometry
                                    byaw_h = float(odom_h.get("yaw", 0.0))
                                    c_b, s_b = math.cos(byaw_h), math.sin(byaw_h)
                                    mid_lx = 0.5 * (ml[0] + mr[0]) + 0.30
                                    mid_ly = 0.5 * (ml[1] + mr[1])
                                    mx = float(odom_h.get("x", 0.0)) + c_b * mid_lx - s_b * mid_ly
                                    my = float(odom_h.get("y", 0.0)) + s_b * mid_lx + c_b * mid_ly
                                    mz = min(max(max(gz, self.spec.lift_min + 0.10), self.spec.lift_min), self.spec.lift_max)
                                    heading, reach, lift = self._target_to_planar(mx, my, mz, base_xy=(dock_x, dock_y), arm=chosen_arm)
                                    tx, ty, gz = mx, my, mz
                                if self.fixed_base:
                                    issues.extend(self._check_envelope(reach, lift))
                                if not issues:
                                    r_clamped, l_clamped = self._clamp_reach_lift(reach, lift)
                                    risk = 0.08
                                    plan.update({
                                        "target": tid,
                                        "targetP": [round(float(tx), 4), round(float(ty), 4), round(float(gz), 4)],
                                        "approachLift": round(gz, 4),
                                        "reach": round(r_clamped, 4),
                                        "lift": round(l_clamped, 4),
                                        "yaw": round(heading, 4),
                                        "wristYaw": 0.0,
                                        "rimGrasp": False,
                                        "dock": [round(dock_x, 4), round(dock_y, 4)],
                                        "arm": chosen_arm,
                                        "handoverFrom": handover_from,
                                    })
                            else:
                                dock_x, dock_y, _ = self._compute_stand_base(
                                    float(obj.center[0]), float(obj.center[1]), target_z=float(obj.center[2]), arm=chosen_arm
                                )
                                tx, ty, gz, wy, is_rim = self._select_grasp_pose(obj, base_xy=(dock_x, dock_y), arm=chosen_arm)
                                approach_z = _cap_lift(max(obj.top_z + 0.08, gz + 0.06), self.spec)
                                heading, reach, lift = self._target_to_planar(tx, ty, gz, base_xy=(dock_x, dock_y), arm=chosen_arm)
                                if self.fixed_base:
                                    issues.extend(self._check_envelope(reach, lift))
                                    if self.fixed_heading and abs(wrap_angle(heading - self.odometry["yaw"])) > 0.15:
                                        issues.append("target lies off fixed arm heading")
                                if not issues:
                                    r_clamped, l_clamped = self._clamp_reach_lift(reach, lift)
                                    risk = 0.05 if abs(r_clamped - reach) < 0.015 and abs(l_clamped - lift) < 0.015 else 0.18
                                    plan.update({
                                        "target": tid,
                                        "targetP": [round(float(tx), 4), round(float(ty), 4), round(float(gz), 4)],
                                        "approachLift": round(approach_z, 4),
                                        "reach": round(r_clamped, 4),
                                        "lift": round(l_clamped, 4),
                                        "yaw": round(heading, 4),
                                        "wristYaw": round(wy, 4),
                                        "rimGrasp": bool(is_rim),
                                        "dock": [round(dock_x, 4), round(dock_y, 4)],
                                        "arm": chosen_arm if self.is_dual_arm else params.get("arm"),
                                    })

            elif skill == "place":
                on_id = params.get("on") or (params.get("into") if isinstance(params.get("into"), str) else None)
                at_xy = params.get("at")
                into_flag = bool(params.get("into", False))
                est_place_xyz = None
                if isinstance(on_id, str) and on_id in self.objects:
                    est_place_xyz = self.objects[on_id].center
                elif isinstance(at_xy, (list, tuple)) and len(at_xy) >= 2:
                    est_place_xyz = (float(at_xy[0]), float(at_xy[1]), 0.05)

                chosen_arm_p: str | None = None
                if not issues:
                    if self.is_dual_arm:
                        chosen_arm_p = self._select_arm_for_target(est_place_xyz, requested_arm=raw_arm, action="place")
                        if norm_arm_req not in ("left", "right") and isinstance(on_id, str):
                            _other_p = "left" if chosen_arm_p == "right" else "right"
                            if self._arm_held(chosen_arm_p) == on_id and (
                                self._arm_held(_other_p) is not None or self._is_arm_gripper_holding(_other_p)
                            ):
                                chosen_arm_p = _other_p
                        if norm_arm_req in ("left", "right"):
                            holding_now = self._arm_held(chosen_arm_p) is not None or self._is_arm_gripper_holding(chosen_arm_p)
                            if not holding_now:
                                issues.append(f"{chosen_arm_p} gripper is empty; pick an object with {chosen_arm_p} arm before calling place")
                        else:
                            holding_now = (
                                self.holding_left is not None
                                or self.holding_right is not None
                                or self.held_id is not None
                                or self._is_holding_now()
                            )
                            if not holding_now:
                                issues.append("gripper is empty; pick an object before calling place")
                    else:
                        holding_now = self.held_id is not None or self._is_holding_now()
                        if not holding_now:
                            issues.append("gripper is empty; pick an object before calling place")

                if not issues:
                    held_id_use = (self._arm_held(chosen_arm_p) or self.held_id) if (self.is_dual_arm and chosen_arm_p) else self.held_id
                    grasp_local_use = (
                        self._held_grasp_local_by_arm.get(chosen_arm_p)
                        if (self.is_dual_arm and chosen_arm_p)
                        else self._held_grasp_local
                    )
                    held_obj = self.objects.get(held_id_use) if held_id_use else None
                    held_size = held_obj.size if held_obj is not None else np.array([0.05, 0.05, 0.05])
                    held_h = float(held_size[2])
                    if on_id is not None:
                        if not isinstance(on_id, str) or on_id not in self.objects:
                            issues.append(f"unknown support {on_id!r} in Ego-State")
                        else:
                            sup = self.objects[on_id]
                            if (
                                into_flag
                                and sup.interior_z is None
                                and not _is_shelf_cat(sup.category)
                                and min(float(sup.size[0]), float(sup.size[1])) <= 0.12
                                and float(sup.size[2]) >= 0.35
                            ):
                                issues.append(
                                    f"destination {on_id} ({sup.category}) looks like a thin vertical panel "
                                    f"({min(float(sup.size[0]), float(sup.size[1])):.2f}m thick) rather than an "
                                    f"interior shelf or cabinet cavity; choose a shelf/cabinet interior entity"
                                )
                            offset = params.get("offset")
                            directional_spot = (
                                self._directional_spot_on(sup, str(params.get("alignTo") or "").strip().lower())
                                if offset is None else None
                            )
                            if directional_spot is not None:
                                sx, sy = directional_spot
                            else:
                                sx, sy = self._free_spot_on(sup, held_size, offset,
                                                            float(params.get("clearance", 0.015)),
                                                            held_id_override=held_id_use)
                            is_shelf = (
                                _is_shelf_cat(sup.category)
                                or "cabinet shelf" in str(sup.notes or "").lower()
                                or (
                                    _cat_matches_any(sup.category, _TABLETOP_SUPPORT_CATS)
                                    and float(sup.center[2]) >= 1.25
                                    and float(sup.size[2]) <= 0.28
                                )
                            ) and (into_flag or float(sup.top_z) >= 1.20)
                            openable_cavity = (
                                is_shelf
                                or _is_drawer_cat(sup.category)
                                or sup.category in _APPLIANCE_CAVITY_CATS
                                or (sup.category in ("cabinet", "open_cabinet", "upper_cabinet", "lower_cabinet", "cabinet_doors") and (into_flag or sup.interior_z is not None or sup.top_z > 1.35))
                            )
                            flat_dish = _cat_matches_any(sup.category, {"plate", "dish", "saucer", "stove", "burner"})
                            is_container = _is_container_obj(sup) and not flat_dish
                            fits_inside = (
                                float(held_size[:2].max()) <= float(sup.size[:2].max()) * 0.90
                                or (
                                    float(held_size[:2].min()) <= float(sup.size[:2].min()) * 0.85
                                    and float(held_size[:2].max()) <= float(sup.size[:2].max()) * 0.95
                                )
                            )
                            eff_interior_z = sup.interior_z
                            estimated_interior = (
                                params.get("into") is not False
                                and is_container
                                and eff_interior_z is None
                                and float(sup.size[2]) >= 0.08
                                and fits_inside
                            )
                            if estimated_interior:
                                eff_interior_z = max(
                                    float(sup.bottom_z) + 0.025,
                                    float(sup.top_z) - min(0.08, 0.55 * float(sup.size[2])),
                                )
                            auto_into = (
                                params.get("into") is not False
                                and "container" in sup.affordances
                                and sup.interior_z is not None
                                and not flat_dish
                                and sup.top_z - sup.interior_z >= 0.045
                                and fits_inside
                            )
                            use_into = params.get("into") is not False and (
                                into_flag or openable_cavity or auto_into or estimated_interior or (
                                    is_container
                                    and not params.get("alignTo")
                                    and fits_inside
                                    and (sup.interior_z is None or sup.top_z - sup.interior_z >= 0.045)
                                )
                            )
                            interior_drop = use_into and eff_interior_z is not None and (not is_shelf or estimated_interior)
                            center_inside = use_into and is_container and offset is None and directional_spot is None
                            front_normal = None
                            if openable_cavity and not _is_drawer_cat(sup.category):
                                _, _, _, fnx, fny = self._select_front_point(sup, prefer_protrusion=False)
                                front_normal = [round(fnx, 4), round(fny, 4)]
                            if center_inside:
                                sx, sy = float(sup.center[0]), float(sup.center[1])
                            elif (is_shelf or openable_cavity) and front_normal is not None and directional_spot is None:
                                off_p = params.get("offset")
                                has_depth_off = isinstance(off_p, (list, tuple)) and len(off_p) >= 2 and abs(float(off_p[1])) > 0.015
                                if not has_depth_off:
                                    # Tuck deeper into overhang-occluded cabinet shelves & cavities without overshooting back wall
                                    shelf_d = max(0.15, float(min(sup.size[0], sup.size[1])))
                                    inward = min(0.035, 0.12 * shelf_d) if is_shelf else min(0.085, 0.25 * shelf_d)
                                    fnx_t, fny_t = float(front_normal[0]), float(front_normal[1])
                                    cur_in = (sx - float(sup.center[0])) * (-fnx_t) + (sy - float(sup.center[1])) * (-fny_t)
                                    max_in = 0.025 if is_shelf else (0.35 * shelf_d)
                                    add_in = max(0.0, min(inward, max_in - cur_in))
                                    sx -= fnx_t * add_in
                                    sy -= fny_t * add_in
                            if is_shelf and not estimated_interior:
                                if float(sup.size[2]) > 0.16 and sup.points is not None and len(sup.points) >= 8:
                                    # Tall upper-cabinet cavity segmented as cabinet_shelf: use lower shelf floor (p20), not ceiling (p80/top_z)
                                    p20_z = float(np.percentile(sup.points[:, 2], 20))
                                    shelf_surf_z = min(max(p20_z, float(sup.bottom_z) + 0.02), float(sup.bottom_z) + 0.14)
                                elif float(sup.size[2]) > 0.16:
                                    shelf_surf_z = float(sup.bottom_z) + 0.04
                                else:
                                    shelf_surf_z = float(sup.top_z)
                                sz = max(self.spec.lift_min, shelf_surf_z + 0.015 + 0.45 * held_h)
                                approach_z = _cap_lift(sz + 0.05, self.spec)
                            elif use_into and eff_interior_z is not None:
                                rim = sup.rim_z if sup.rim_z is not None else sup.top_z
                                floor_clearance_z = float(eff_interior_z) + 0.025
                                sz = floor_clearance_z + 0.35 * held_h
                                if estimated_interior:
                                    sz = max(floor_clearance_z, min(sz, sup.top_z + 0.03))
                                sz = max(self.spec.lift_min, sz)
                                if openable_cavity and not _is_drawer_cat(sup.category) and sup.top_z - sz >= 0.06:
                                    approach_z = _cap_lift(min(sz + 0.04, sup.top_z - 0.03), self.spec)
                                else:
                                    approach_z = _cap_lift(max(rim + held_h + 0.05, sz + 0.08), self.spec)
                            elif use_into and (_is_container_obj(sup) or openable_cavity):
                                if (not openable_cavity) and float(sup.size[2]) <= 0.035:
                                    sz = max(self.spec.lift_min, sup.top_z + 0.006 + 0.42 * held_h)
                                else:
                                    sz = max(self.spec.lift_min, sup.bottom_z + (0.05 if openable_cavity else 0.03) + 0.40 * held_h)
                                if openable_cavity and not _is_drawer_cat(sup.category) and sup.top_z - sz >= 0.06:
                                    approach_z = _cap_lift(min(sz + 0.04, sup.top_z - 0.03), self.spec)
                                else:
                                    approach_z = _cap_lift(max(sup.top_z + held_h + 0.05, sz + 0.08), self.spec)
                            elif self._is_floating_target(sup, sx, sy):
                                sz = max(self.spec.lift_min, float(sup.center[2]))
                                approach_z = _cap_lift(max(sup.top_z + held_h + 0.04, sz + 0.08), self.spec)
                            else:
                                sup_surf_z = float(sup.top_z)
                                if (
                                    _cat_matches_any(sup.category, _TABLETOP_SUPPORT_CATS)
                                    and float(sup.size[2]) > 0.35
                                    and sup_surf_z > 1.15
                                ):
                                    if sup.points is not None and len(sup.points) >= 8:
                                        low_c = sup.points[sup.points[:, 2] <= 1.08]
                                        if len(low_c) >= 4:
                                            sup_surf_z = float(np.percentile(low_c[:, 2], 85))
                                        else:
                                            sup_surf_z = min(sup_surf_z, 0.96)
                                    else:
                                        sup_surf_z = min(sup_surf_z, 0.96)
                                if flat_dish and _is_container_obj(sup) and float(sup.size[2]) <= 0.035:
                                    sz = max(self.spec.lift_min, sup_surf_z + 0.006 + 0.42 * held_h)
                                else:
                                    sz = max(self.spec.lift_min, sup_surf_z + 0.015 + 0.45 * held_h)
                                approach_z = _cap_lift(max(sup_surf_z + held_h + 0.06, sz + 0.08), self.spec)
                            sz = min(sz, self.spec.lift_max - 0.01 if self.spec.lift_max > self.spec.lift_min + 0.02 else self.spec.lift_max)
                            normal_arg = tuple(front_normal) if front_normal is not None else None
                            shelf_hi_z = _cap_lift(max(approach_z, sz + 0.065), self.spec) if is_shelf else sz
                            dock_z = shelf_hi_z if (is_shelf and not self.fixed_base and self.spec.grid_arm is not None) else sz
                            dock_x, dock_y, _ = self._compute_stand_base(
                                sx, sy, target_z=dock_z, normal_xy=normal_arg, prefer_standoff=(normal_arg is not None), arm=chosen_arm_p
                            )
                            heading, reach, lift = self._target_to_planar(sx, sy, sz, base_xy=(dock_x, dock_y), arm=chosen_arm_p)
                            if is_shelf and front_normal is not None and not self.fixed_base and self.spec.grid_arm is not None:
                                l_app = min(max(float(shelf_hi_z), self.spec.lift_min), self.spec.lift_max)
                                place_pitch_p = 0.35 if approach_z >= 1.25 else 0.0
                                app_valid_r = [
                                    float(rv) for rv in self.spec.grid_arm.axes["reach"]
                                    if self.spec.grid_arm.reachable(l_app, rv, wrist_pitch=place_pitch_p)
                                ]
                                app_r_cap = (max(app_valid_r) - 0.020) if app_valid_r else (self.spec.reach_max - 0.03)
                                if reach > app_r_cap and directional_spot is None and not center_inside:
                                    # Keep high-shelf placement inside GridArm reach at pitched entry/retract height
                                    fnx_s, fny_s = float(front_normal[0]), float(front_normal[1])
                                    pull_out = min(0.06, reach - app_r_cap + 0.01)
                                    sx += fnx_s * pull_out
                                    sy += fny_s * pull_out
                                    heading, reach, lift = self._target_to_planar(sx, sy, sz, base_xy=(dock_x, dock_y), arm=chosen_arm_p)
                            wy_place = round(float(params["yaw"]), 4) if params.get("yaw") is not None else 0.0
                            obj_spot = [round(sx, 4), round(sy, 4), round(sz, 4)]
                            if grasp_local_use is not None and not center_inside:
                                lx_g, ly_g = grasp_local_use
                                target_sx, target_sy = sx, sy
                                cand_h = heading
                                cand_sx, cand_sy = target_sx, target_sy
                                cand_dx, cand_dy = dock_x, dock_y
                                cand_r, cand_l = reach, lift
                                for _ in range(2):
                                    place_yaw = cand_h + wy_place
                                    c_p, s_p = math.cos(place_yaw), math.sin(place_yaw)
                                    cand_sx = target_sx - (c_p * lx_g - s_p * ly_g)
                                    cand_sy = target_sy - (s_p * lx_g + c_p * ly_g)
                                    cand_dx, cand_dy, _ = self._compute_stand_base(
                                        cand_sx, cand_sy, target_z=sz, normal_xy=normal_arg, prefer_standoff=(normal_arg is not None), arm=chosen_arm_p
                                    )
                                    cand_h, cand_r, cand_l = self._target_to_planar(
                                        cand_sx, cand_sy, sz, base_xy=(cand_dx, cand_dy), arm=chosen_arm_p
                                    )
                                if not self.fixed_base or not self._check_envelope(cand_r, cand_l):
                                    sx, sy = cand_sx, cand_sy
                                    dock_x, dock_y = cand_dx, cand_dy
                                    heading, reach, lift = cand_h, cand_r, cand_l
                            if self.fixed_base:
                                issues.extend(self._check_envelope(reach, lift))
                            if not issues:
                                r_c, l_c = self._clamp_reach_lift(reach, lift)
                                plan.update({
                                    "object": held_id_use or "held",
                                    "support": on_id,
                                    "into": use_into,
                                    **({"interiorDrop": True} if interior_drop else {}),
                                    "centerOnSupport": offset is None and directional_spot is None,
                                    "spot": obj_spot,
                                    "gripSpot": [round(sx, 4), round(sy, 4), round(sz, 4)],
                                    "objectSpot": obj_spot,
                                    "approachLift": round(approach_z, 4),
                                    "reach": round(r_c, 4),
                                    "lift": round(l_c, 4),
                                    "yaw": round(heading, 4),
                                    "wristYaw": wy_place,
                                    "roll": float(params.get("roll", math.pi if params.get("flip") else 0.0)),
                                    "dock": [round(dock_x, 4), round(dock_y, 4)],
                                    "arm": chosen_arm_p if self.is_dual_arm else params.get("arm"),
                                    **({"frontNormal": front_normal} if front_normal is not None else {}),
                                })
                    elif isinstance(at_xy, (list, tuple)) and len(at_xy) >= 2:
                        sx, sy = float(at_xy[0]), float(at_xy[1])
                        sz = min(max(self.spec.lift_min + 0.01, 0.02 + 0.45 * held_h), self.spec.lift_max)
                        approach_z = _cap_lift(sz + 0.09, self.spec)
                        dock_x, dock_y, _ = self._compute_stand_base(sx, sy, target_z=sz, arm=chosen_arm_p)
                        heading, reach, lift = self._target_to_planar(sx, sy, sz, base_xy=(dock_x, dock_y), arm=chosen_arm_p)
                        if self.fixed_base:
                            issues.extend(self._check_envelope(reach, lift))
                        if not issues:
                            r_c, l_c = self._clamp_reach_lift(reach, lift)
                            plan.update({
                                "object": held_id_use or "held",
                                "support": None,
                                "into": False,
                                "spot": [round(sx, 4), round(sy, 4), round(sz, 4)],
                                "approachLift": round(approach_z, 4),
                                "reach": round(r_c, 4),
                                "lift": round(l_c, 4),
                                "yaw": round(heading, 4),
                                "dock": [round(dock_x, 4), round(dock_y, 4)],
                                "arm": chosen_arm_p if self.is_dual_arm else params.get("arm"),
                            })
                    else:
                        issues.append("place needs 'on' (entity id) or 'at' ([x, y])")

            elif skill in ("open", "close"):
                tid = params.get("target")
                if not isinstance(tid, str) or tid not in self.objects:
                    issues.append(f"unknown target {tid!r} in Ego-State")
                elif not issues:
                    obj = self.objects[tid]
                    is_lever_ctrl = self._is_lever_control(obj)
                    if is_lever_ctrl:
                        hx, hy, hz, nx, ny = self._resolve_lever_target(obj)
                    else:
                        hx, hy, hz, nx, ny = self._resolve_open_handle(
                            obj, prefer_protrusion=(skill == "open"), allow_sam=False
                        )
                        if skill == "open" and _is_drawer_cat(obj.category):
                            hz = self._drawer_pull_height(obj)
                    chosen_arm_oc: str | None = None
                    if self.is_dual_arm:
                        chosen_arm_oc = self._select_arm_for_target((hx, hy, hz), requested_arm=raw_arm, action=skill)
                        if norm_arm_req in ("left", "right"):
                            held_sel = self._arm_held(chosen_arm_oc)
                            if held_sel is not None:
                                issues.append(
                                    f"{chosen_arm_oc} gripper already holds {held_sel}; place or release it before {skill}ing {tid}"
                                )
                        elif self.holding_left is not None and self.holding_right is not None:
                            issues.append(
                                f"both grippers already hold objects; place or release one before {skill}ing {tid}"
                            )
                    elif self.held_id is not None:
                        issues.append(
                            f"gripper already holds {self.held_id}; place or release it before {skill}ing {tid}"
                        )
                    if not issues:
                        dock_x, dock_y, _ = self._compute_stand_base(
                            hx, hy, target_z=hz, normal_xy=(nx, ny), prefer_standoff=True, arm=chosen_arm_oc
                        )
                        heading, reach, lift = self._target_to_planar(hx, hy, hz, base_xy=(dock_x, dock_y), arm=chosen_arm_oc)
                        if self.fixed_base:
                            issues.extend(self._check_envelope(reach, lift))
                        if not issues:
                            r_c, l_c = self._clamp_reach_lift(reach, lift)
                            plan.update({
                                "target": tid,
                                "targetP": [round(hx, 4), round(hy, 4), round(hz, 4)],
                                "normal": [round(nx, 4), round(ny, 4)],
                                "reach": round(r_c, 4),
                                "lift": round(l_c, 4),
                                "yaw": round(heading, 4),
                                "dock": [round(dock_x, 4), round(dock_y, 4)],
                                **({"controlKind": "lever", "desiredState": ("on" if skill == "open" else "off")} if is_lever_ctrl else {}),
                                **({"arm": chosen_arm_oc} if self.is_dual_arm else {}),
                            })

            elif skill in ("press", "turn_on", "turn_off"):
                tid = params.get("target") or params.get("on")
                if not isinstance(tid, str) or tid not in self.objects:
                    issues.append(f"unknown target {tid!r} in Ego-State")
                elif not issues:
                    obj = self.objects[tid]
                    off = params.get("offset")
                    if isinstance(off, (list, tuple)) and len(off) >= 2:
                        hx, hy, hz, nx, ny = self._select_front_point(obj, prefer_protrusion=False)
                        c_o, s_o = math.cos(obj.yaw), math.sin(obj.yaw)
                        hx = float(obj.center[0] + c_o * float(off[0]) - s_o * float(off[1]))
                        hy = float(obj.center[1] + s_o * float(off[0]) + c_o * float(off[1]))
                        if len(off) >= 3:
                            hz = min(max(float(obj.center[2]) + float(off[2]), self.spec.lift_min), self.spec.lift_max)
                    else:
                        hx, hy, hz, nx, ny = self._resolve_press_target(obj)
                    chosen_arm_pr = (
                        self._select_arm_for_target((hx, hy, hz), requested_arm=raw_arm, action="press")
                        if self.is_dual_arm
                        else None
                    )
                    dock_x, dock_y, _ = self._compute_stand_base(
                        hx, hy, target_z=hz, normal_xy=(nx, ny), prefer_standoff=True, arm=chosen_arm_pr
                    )
                    heading, reach, lift = self._target_to_planar(hx, hy, hz, base_xy=(dock_x, dock_y), arm=chosen_arm_pr)
                    if self.fixed_base:
                        issues.extend(self._check_envelope(reach, lift))
                    if not issues:
                        r_c, l_c = self._clamp_reach_lift(reach, lift)
                        plan.update({
                            "target": tid,
                            "targetP": [round(hx, 4), round(hy, 4), round(hz, 4)],
                            "normal": [round(nx, 4), round(ny, 4)],
                            "reach": round(r_c, 4),
                            "lift": round(l_c, 4),
                            "yaw": round(heading, 4),
                            "dock": [round(dock_x, 4), round(dock_y, 4)],
                            **({"arm": chosen_arm_pr} if self.is_dual_arm else {}),
                        })

            elif skill in ("assemble_onto", "fasten_onto", "insert_screw_into_hole"):
                part = params.get("part") or params.get("target")
                body_id = params.get("body") or params.get("on")
                part_held = isinstance(part, str) and (
                    part == self.held_id
                    or (self.is_dual_arm and part in (self.holding_left, self.holding_right))
                )
                if not isinstance(part, str) or (part not in self.objects and not part_held):
                    issues.append(f"unknown part {part!r}")
                elif not isinstance(body_id, str) or body_id not in self.objects:
                    issues.append(f"unknown body {body_id!r}")
                elif not issues:
                    sup = self.objects[body_id]
                    chosen_arm_a = (
                        self._select_arm_for_target(
                            sup.center,
                            requested_arm=raw_arm,
                            action="place" if part_held else "pick",
                        )
                        if self.is_dual_arm
                        else None
                    )
                    plan.update({
                        "part": part,
                        "body": body_id,
                        "spot": sup.center.tolist(),
                        **({"arm": chosen_arm_a} if self.is_dual_arm else {}),
                    })

            elif skill in ("wipe", "pour"):
                on_id = params.get("on")
                if not isinstance(on_id, str) or on_id not in self.objects:
                    issues.append(f"{skill} needs valid 'on' entity")
                elif not issues:
                    sup = self.objects[on_id]
                    hx, hy, hz, nx, ny = self._select_front_point(sup, prefer_protrusion=False)
                    chosen_arm_wp = (
                        self._select_arm_for_target((hx, hy, hz), requested_arm=raw_arm, action=skill)
                        if self.is_dual_arm
                        else None
                    )
                    plan.update({
                        "on": on_id,
                        "spot": sup.center.tolist(),
                        "targetP": [round(hx, 4), round(hy, 4), round(hz, 4)],
                        "normal": [round(nx, 4), round(ny, 4)],
                        "offset": params.get("offset"),
                        "endOffset": params.get("endOffset"),
                        **({"arm": chosen_arm_wp} if self.is_dual_arm else {}),
                    })
            else:
                # Regrasp / seat / drive / flip pass basic parameter validation cleanly
                plan.update({k: v for k, v in params.items() if k in ("target", "part", "body", "screw", "on")})

            if self._world_ledger is not None and skill in _DIRECT_SKILLS:
                with self._world_ledger.observing():
                    self._world_ledger.consider(skill, self._memory_snapshot(skill, plan, params))
            feasible = len(issues) == 0
            if not feasible:
                risk = 0.95
            receipt = {
                "id": rcpt_id,
                "skill": skill,
                "params": copy.deepcopy(params),
                "risk": round(risk, 3),
                "feasible": feasible,
                "withinRiskLimit": bool(feasible and risk <= max_risk),
                "maxRisk": max_risk,
                "issues": issues,
                "createdAt": round(now, 3),
                "expiresAt": round(now + DEFAULT_RECEIPT_TTL_S, 3),
                "plan": plan,
                "blockers": blockers,
                "used": False,
            }
            self.receipts[rcpt_id] = receipt
            return dict(receipt)

    def receipt(self, receipt_id: str) -> dict:
        with self._lock:
            if receipt_id not in self.receipts:
                raise KeyError(f"unknown receipt {receipt_id!r}")
            r = copy.deepcopy(self.receipts[receipt_id])
            now = float(self.stamp)
            r["now"] = round(now, 3)
            r["expired"] = now > float(r["expiresAt"])
            return r

    def _consume_receipt(self, receipt_id: str) -> dict:
        with self._lock:
            r = self.receipt(receipt_id)
            if r.get("used"):
                raise ValueError(f"receipt {receipt_id} was already executed")
            if not r.get("feasible"):
                raise ValueError(f"receipt {receipt_id} is not feasible: {'; '.join(r.get('issues') or [])}")
            if r.get("expired"):
                raise ValueError(f"receipt {receipt_id} expired at t={r['expiresAt']}")
            if float(r["risk"]) > float(r.get("maxRisk", 0.35)):
                raise ValueError(f"receipt {receipt_id} risk {r['risk']} exceeds maxRisk {r['maxRisk']}")
            self.receipts[receipt_id]["used"] = True
            return copy.deepcopy(r["plan"])

    # ------------------------------------------------------------------ motion primitives & direct execution
    @staticmethod
    def _raise_if_episode_over(exc: HttpError) -> None:
        msg = str(exc)
        if exc.status == 409 and "episode over" in msg.lower():
            raise _EpisodeEnded(msg, succeeded=("success true" in msg.lower())) from None

    def _send_cmd(self, cmd: dict) -> None:
        if self._stop_event.is_set():
            raise _SkillAborted("stopped by operator")
        try:
            res = self.link.command(cmd)
        except HttpError as exc:
            self._raise_if_episode_over(exc)
            raise
        if isinstance(res, dict):
            with self._lock:
                if "t" in res:
                    self.stamp = float(res["t"])
                for sk in ("steps", "simSteps", "sim_steps"):
                    sv = res.get(sk)
                    if isinstance(sv, (int, float)) and int(sv) >= 0:
                        self._episode_step_count = int(sv)
                        break

    def _episode_horizon(self) -> int | None:
        env_h = os.environ.get("STEWARD_EPISODE_HORIZON", "").strip()
        if env_h.isdigit() and int(env_h) > 0:
            return int(env_h)
        return self._episode_horizon_steps

    def _remaining_horizon(self) -> int | None:
        h = self._episode_horizon()
        if h is None or h <= 0:
            return None
        return max(1, int(h) - max(0, int(self._episode_step_count)))

    def _nav_step_cap(self, requested: int = 120) -> int:
        cap = max(1, int(requested))
        h = self._episode_horizon()
        if h is not None and h > 0:
            if h <= 80:
                cap = min(cap, max(8, int(h * 0.25)))
            elif h <= 120:
                cap = min(cap, max(12, int(h * 0.30)))
        return max(1, cap)

    def _skill_port_step_cap(self, skill: str) -> int:
        """Return per-skill cap on real port sim steps (0 when horizon is unknown)."""
        horizon = self._episode_horizon()
        if horizon is None or horizon <= 0:
            return 0
        rem = self._remaining_horizon()
        if horizon <= 120:
            if skill in ("navigate", "look_around"):
                cap = max(6, int(horizon * 0.25))
            else:
                cap = max(12, int(horizon * 0.65))
        else:
            if skill in ("navigate", "look_around"):
                cap = max(80, int(horizon * 0.30))
            else:
                cap = max(240, int(horizon * 0.65))
        if rem is not None and rem > 1:
            cap = min(cap, rem - 1)
        return max(1, int(cap))

    def _skill_budget_limits(self, skill: str) -> tuple[int, float]:
        """Return adaptive (max_clock_ticks, max_sim_elapsed_s) safety ceiling for a single skill invocation."""
        horizon = self._episode_horizon()
        rem = self._remaining_horizon()
        if horizon is not None and horizon <= 120:
            if skill in ("navigate", "look_around"):
                ticks = max(8, int(horizon * 0.25))
            else:
                ticks = max(20, int(horizon * 0.70))
            if rem is not None:
                ticks = min(ticks, rem)
            sim_s = max(8.0, ticks * 0.14)
        else:
            if skill == "look_around":
                ticks = 90
            elif skill == "navigate":
                ticks = 160
            elif horizon is not None:
                ticks = max(320, int(horizon * 0.65))
            else:
                ticks = 500 if skill == "open" else 420
            if rem is not None:
                ticks = min(ticks, rem)
            sim_s = max(24.0, ticks * 0.08)

        env_ticks = os.environ.get("STEWARD_SKILL_MAX_TICKS", "").strip()
        if env_ticks.isdigit() and int(env_ticks) > 0:
            ticks = int(env_ticks)
        env_sim = os.environ.get("STEWARD_SKILL_MAX_SIM_S", "").strip()
        if env_sim:
            try:
                val = float(env_sim)
                if math.isfinite(val) and val > 0.0:
                    sim_s = val
            except ValueError:
                pass
        return max(1, int(ticks)), float(sim_s)

    def _motion_progress_state(self) -> tuple[float, float, float, float, float, float, tuple[tuple[str, float], ...]]:
        with self._lock:
            ox = float(self.odometry.get("x", 0.0))
            oy = float(self.odometry.get("y", 0.0))
            oyaw = float(self.odometry.get("yaw", 0.0))
            j_items = tuple(sorted((str(k), float(v)) for k, v in self.joints.items()))
        try:
            tcp = self._tcp_map_pos(arm=self.active_arm if self.is_dual_arm else None)
            tx, ty, tz = float(tcp[0]), float(tcp[1]), float(tcp[2])
        except Exception:
            tx, ty, tz = ox, oy, 0.0
        return (ox, oy, oyaw, tx, ty, tz, j_items)

    @staticmethod
    def _has_meaningful_motion(
        anchor: tuple[float, float, float, float, float, float, tuple[tuple[str, float], ...]],
        cur: tuple[float, float, float, float, float, float, tuple[tuple[str, float], ...]],
    ) -> bool:
        if math.hypot(cur[0] - anchor[0], cur[1] - anchor[1]) >= 0.005:
            return True
        if abs(wrap_angle(cur[2] - anchor[2])) >= 0.02:
            return True
        if math.sqrt((cur[3] - anchor[3]) ** 2 + (cur[4] - anchor[4]) ** 2 + (cur[5] - anchor[5]) ** 2) >= 0.005:
            return True
        a_j = dict(anchor[6])
        for k, v in cur[6]:
            if k in a_j and abs(v - a_j[k]) >= 0.02:
                return True
        return False

    def _step_clock(self, dt: float = 0.04) -> float:
        if self._stop_event.is_set():
            raise _SkillAborted("stopped by operator")
        if self._skill_budget_active:
            sim_elapsed = max(0.0, float(self.stamp) - float(self._skill_sim_t0))
            if self._skill_port_step_limit > 0:
                port_steps_delta = max(0, int(self._episode_step_count) - int(self._skill_port_steps_start))
                if port_steps_delta >= self._skill_port_step_limit:
                    raise _SkillBudgetExceeded(
                        f"per-skill real sim-step ceiling reached "
                        f"(port_steps_delta={port_steps_delta}/{self._skill_port_step_limit}, "
                        f"ticks={self._skill_clock_ticks}/{self._skill_tick_limit}, "
                        f"sim_elapsed_s={sim_elapsed:.2f}/{self._skill_sim_limit:.2f}s)",
                        ticks=self._skill_clock_ticks,
                        sim_elapsed_s=sim_elapsed,
                        stalled=False,
                        phase=self._skill_phase,
                        port_steps_delta=port_steps_delta,
                    )
            if (
                (self._skill_tick_limit > 0 and self._skill_clock_ticks >= self._skill_tick_limit)
                or (self._skill_sim_limit > 0.0 and sim_elapsed >= self._skill_sim_limit)
            ):
                raise _SkillBudgetExceeded(
                    f"per-skill safety ceiling reached (ticks={self._skill_clock_ticks}/{self._skill_tick_limit}, "
                    f"sim_elapsed_s={sim_elapsed:.2f}/{self._skill_sim_limit:.2f}s)",
                    ticks=self._skill_clock_ticks,
                    sim_elapsed_s=sim_elapsed,
                    stalled=False,
                    phase=self._skill_phase,
                    port_steps_delta=max(0, int(self._episode_step_count) - int(self._skill_port_steps_start)),
                )
            if not self._in_planned_dwell:
                cur_state = self._motion_progress_state()
                if self._skill_progress_anchor is None:
                    self._skill_progress_anchor = cur_state
                    self._skill_stall_ticks = 0
                elif self._has_meaningful_motion(self._skill_progress_anchor, cur_state):
                    self._skill_progress_anchor = cur_state
                    self._skill_stall_ticks = 0
                else:
                    self._skill_stall_ticks += 1
                    env_win = os.environ.get("STEWARD_SKILL_STALL_WINDOW", "").strip()
                    if env_win.isdigit() and int(env_win) > 0:
                        stall_win = int(env_win)
                    elif self.is_dual_arm and not self.fixed_base:
                        stall_win = max(45, int(round(2.5 / max(float(dt), 0.02))))
                    else:
                        stall_win = max(12, int(round(0.75 / max(float(dt), 0.02))))
                    if self._skill_stall_ticks >= stall_win:
                        raise _SkillBudgetExceeded(
                            f"skill stalled with zero meaningful progress for {self._skill_stall_ticks} ticks "
                            f"(total_ticks={self._skill_clock_ticks}, sim_elapsed_s={sim_elapsed:.2f}s)",
                            ticks=self._skill_clock_ticks,
                            sim_elapsed_s=sim_elapsed,
                            stalled=True,
                            phase=self._skill_phase,
                        )
            self._skill_clock_ticks += 1
        if callable(getattr(self.link, "wait_until", None)):
            now = self.stamp
            try:
                t_new = self.link.wait_until(now + dt)
            except HttpError as exc:
                self._raise_if_episode_over(exc)
                raise
            with self._lock:
                self.stamp = float(t_new)
            if (
                self._skill_budget_active
                and self._skill_port_step_limit > 0
                and (self._episode_horizon() or 9999) <= 120
                and callable(getattr(self.link, "proprioception", None))
            ):
                try:
                    self._read_proprio()
                except Exception:
                    pass
            return float(t_new)
        return self.stamp

    @staticmethod
    def _wrist_rot_matrix(wy: float, wp: float, wr: float) -> np.ndarray:
        """SO(3) wrist rotation matrix ``Rz(wy) @ Ry(-wp) @ Rx(wr)`` matching planar wrist Euler angles."""
        cy, sy = math.cos(wy), math.sin(wy)
        cp, sp = math.cos(-wp), math.sin(-wp)
        cr, sr = math.cos(wr), math.sin(wr)
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        return rz @ ry @ rx

    def _tcp_command_matrix(
        self, wp_p: np.ndarray, heading: float, wy: float, wp: float, wr: float
    ) -> list[list[float]]:
        """Build 4x4 robot-base-frame TCP homogeneous transform matrix matching Steward port protocol."""
        tool_down = np.diag([1.0, -1.0, -1.0])
        r_world = matrix_from_quat(quat_from_yaw(float(heading))) @ self._wrist_rot_matrix(wy, wp, wr) @ tool_down
        odom = self.odometry
        byaw = float(odom.get("yaw", 0.0))
        r_base = matrix_from_quat(quat_from_yaw(byaw))
        p_base = r_base.T @ (np.asarray(wp_p, dtype=float) - np.array([float(odom.get("x", 0.0)), float(odom.get("y", 0.0)), 0.0]))
        rot_loc = r_base.T @ r_world
        T = np.eye(4, dtype=float)
        T[:3, :3] = rot_loc
        T[:3, 3] = p_base
        return [[round(float(T[r_i, c_i]), 5) for c_i in range(4)] for r_i in range(4)]

    def _solve_dual_arm_joints(
        self, side: str, wp_p: np.ndarray, wy: float, wp: float, wr: float
    ) -> dict[str, float]:
        """Compute arm-specific joint targets for joint-controlled dual-arm ports (RoboTwin / ALOHA fallback)."""
        chain = self.arm_joints.get(side) or ()
        if not chain:
            return {}
        flange_id, bias = self._arm_flange_link_and_bias(side)
        children, root_id = self._joint_tree
        chain_set = set(chain)
        all_tree_jts = {jt["id"]: jt for plist in children.values() for jt, _ in plist}

        # Case 1: Full URDF chain exists in _joint_tree -> damped least-squares position Jacobian IK
        if flange_id is not None and all(jn in all_tree_jts for jn in chain):
            active_chain: list[str] = []
            for jn in chain:
                active_chain.append(jn)
                if all_tree_jts[jn].get("child") == flange_id:
                    break
            qmap = dict(self.joints)
            q_vec = np.array([float(qmap.get(jn, (all_tree_jts[jn].get("q", {}).get("value") or [0.0])[0])) for jn in active_chain], float)
            tgt = np.asarray(wp_p, dtype=float)
            bias_pose = {"p": bias, "q": [1.0, 0.0, 0.0, 0.0]}

            # Parent pose right before active_chain[0]
            first_jt = all_tree_jts[active_chain[0]]
            base_poses = self._link_poses(joints=qmap, odometry=self.odometry)
            mount_pose = base_poses.get(first_jt["parent"], self._base_pose())
            jt_objs = [all_tree_jts[jn] for jn in active_chain]

            def _fk_pos(qv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                cur = mount_pose
                for jt_o, val in zip(jt_objs, qv):
                    cur = _apply_joint(cur, jt_o, float(val))
                tcp = pose_compose(cur, bias_pose)
                return np.asarray(tcp["p"], float), matrix_from_quat(tcp["q"])

            n_j = len(q_vec)
            eps = 1e-4
            lam2 = 2e-3
            for _ in range(18):
                pos_c, rot_c = _fk_pos(q_vec)
                e_pos = tgt - pos_c
                # Mildly align approach axis downward along -Z
                app_dir = rot_c[:, 0] if any(abs(b) > 1e-4 for b in bias) else rot_c[:, 2]
                e_ori = np.array([0.0, 0.0, -1.0]) - app_dir
                if float(np.linalg.norm(e_pos)) < 0.0015 and float(np.linalg.norm(e_ori)) < 0.05:
                    break
                err = np.concatenate([e_pos, 0.06 * e_ori])
                J = np.zeros((6, n_j), dtype=float)
                for j_i in range(n_j):
                    qp = q_vec.copy()
                    qp[j_i] += eps
                    pp, rp = _fk_pos(qp)
                    J[:3, j_i] = (pp - pos_c) / eps
                    ap = rp[:, 0] if any(abs(b) > 1e-4 for b in bias) else rp[:, 2]
                    J[3:, j_i] = 0.06 * (ap - app_dir) / eps
                dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), err)
                step_lim = 0.25
                dq_norm = float(np.max(np.abs(dq)))
                if dq_norm > step_lim:
                    dq *= step_lim / dq_norm
                q_vec = q_vec + dq
            return {jn: round(float(qv), 5) for jn, qv in zip(active_chain, q_vec)}

        # Case 2: Generic 6-DoF geometric fallback (e.g. ALOHA vx300s_* without local URDF)
        odom = self.odometry
        byaw = float(odom.get("yaw", 0.0))
        c, s = math.cos(byaw), math.sin(byaw)
        dx_w = float(wp_p[0]) - float(odom.get("x", 0.0))
        dy_w = float(wp_p[1]) - float(odom.get("y", 0.0))
        lx = c * dx_w + s * dy_w
        ly = -s * dx_w + c * dy_w
        mx, my, mz = self._arm_mount(side)
        rx, ry, rz = lx - mx, ly - my, float(wp_p[2]) - mz
        waist = math.atan2(ry, rx) if math.hypot(rx, ry) > 1e-4 else 0.0
        l1, l2 = 0.28, 0.28
        r_hor = math.hypot(rx, ry)
        dist = min(l1 + l2 - 0.01, max(0.05, math.hypot(r_hor, rz)))
        cos_elb = max(-1.0, min(1.0, (dist * dist - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
        elbow = -math.acos(cos_elb)
        alpha = math.atan2(rz, r_hor)
        beta = math.atan2(l2 * math.sin(-elbow), l1 + l2 * math.cos(elbow))
        shoulder = alpha + beta
        wrist_angle = -shoulder - elbow + float(wp)
        q_vals = [waist, shoulder, elbow, float(wr), wrist_angle, float(wy) - waist]
        return {jn: round(float(q_vals[i]), 5) for i, jn in enumerate(chain[: len(q_vals)])}

    def _send_dual_arm_pose(
        self,
        side: str,
        wp_p: np.ndarray,
        heading: float,
        wy_goal: float,
        wp_goal: float,
        wr_goal: float,
        wp_r: float,
        wp_l: float,
        *,
        base_cmd: list[float] | None = None,
        keep_orientation: bool = False,
    ) -> None:
        tcp_key = f"tcp_{side}"
        if self._dual_arm_cmd_mode == "tcp":
            if keep_orientation:
                odom = self.odometry
                byaw = float(odom.get("yaw", 0.0))
                r_base = matrix_from_quat(quat_from_yaw(byaw))
                p_base = r_base.T @ (np.asarray(wp_p, dtype=float) - np.array([float(odom.get("x", 0.0)), float(odom.get("y", 0.0)), 0.0]))
                tcp_val: Any = [round(float(p_base[0]), 5), round(float(p_base[1]), 5), round(float(p_base[2]), 5)]
            else:
                tcp_val = self._tcp_command_matrix(wp_p, heading, wy_goal, wp_goal, wr_goal)
            cmd_d: dict[str, Any] = {tcp_key: tcp_val}
            if base_cmd is not None:
                cmd_d["base"] = base_cmd
            try:
                self._send_cmd(cmd_d)
                self._last_cmd_tcp_map[side] = np.asarray(wp_p, dtype=float).copy()
                return
            except HttpError as exc:
                if exc.status not in (400, 422):
                    raise
                msg = str(exc).lower()
                bad_key = any(tok in msg for tok in ("unknown", "unsupported", "unexpected", "unrecognized", "translatable"))
                is_transient_ik = any(tok in msg for tok in ("unreachable", "exceeds", "residual", "reach"))
                if is_transient_ik and side in self.arm_joints:
                    # Target outside port IK reach: fall back to joint IK for this waypoint only; keep tcp mode!
                    j_cmd_fb = self._solve_dual_arm_joints(side, wp_p, wy_goal, wp_goal, wr_goal)
                    cmd_fb: dict[str, Any] = {"joints": j_cmd_fb}
                    if base_cmd is not None:
                        cmd_fb["base"] = base_cmd
                    self._send_cmd(cmd_fb)
                    self._last_cmd_joints[side] = dict(j_cmd_fb)
                    return
                if (
                    not bad_key
                    and tcp_key not in msg
                    and (re.search(r"\b3\b", msg) or any(tok in msg for tok in ("xyz", "length", "shape")))
                ):
                    self._dual_arm_cmd_mode = "tcp_xyz"
                elif side in self.arm_joints:
                    self._dual_arm_cmd_mode = "joints_map"
                else:
                    self._dual_arm_cmd_mode = "planar"

        if self._dual_arm_cmd_mode == "tcp_xyz":
            cmd_xyz: dict[str, Any] = {tcp_key: [round(float(wp_p[0]), 5), round(float(wp_p[1]), 5), round(float(wp_p[2]), 5)]}
            if base_cmd is not None:
                cmd_xyz["base"] = base_cmd
            try:
                self._send_cmd(cmd_xyz)
                self._last_cmd_tcp_map[side] = np.asarray(wp_p, dtype=float).copy()
                return
            except HttpError as exc:
                if exc.status not in (400, 422):
                    raise
                self._dual_arm_cmd_mode = "joints_map" if side in self.arm_joints else "planar"

        if self._dual_arm_cmd_mode == "joints_map":
            j_cmd = self._solve_dual_arm_joints(side, wp_p, wy_goal, wp_goal, wr_goal)
            cmd_j: dict[str, Any] = {"joints": j_cmd}
            if base_cmd is not None:
                cmd_j["base"] = base_cmd
            self._send_cmd(cmd_j)
            self._last_cmd_tcp_map[side] = np.asarray(wp_p, dtype=float).copy()
            self._last_cmd_joints[side] = dict(j_cmd)
            return

        cmd_p: dict[str, Any] = {
            "lift": round(wp_l, 5),
            "reach": round(wp_r, 5),
            "wrist_yaw": round(wy_goal, 5),
            "wrist_roll": round(wr_goal, 5),
            "wrist_pitch": round(wp_goal, 5),
        }
        if base_cmd is not None:
            cmd_p["base"] = base_cmd
        self._send_cmd(cmd_p)
        self._last_cmd_tcp_map[side] = np.asarray(wp_p, dtype=float).copy()

    def _move_planar_pose(
        self,
        target_heading: float,
        target_reach: float,
        target_lift: float,
        *,
        wrist_yaw: float = 0.0,
        wrist_roll: float = 0.0,
        wrist_pitch: float = 0.0,
        base_xy: tuple[float, float] | None = None,
        tol: float = 0.015,
        contact_stop_z: float | None = None,
        contact_stop_xy: tuple[float, float, float, float] | None = None,
        step_m: float = WAYPOINT_STEP_M,
        max_steps_per_wp: int = 35,
        pre_turn: bool = True,
        goal_xyz: tuple[float, float, float] | None = None,
        arm: str | None = None,
        keep_orientation: bool = False,
    ) -> tuple[bool, bool]:
        """Interpolate smooth Cartesian/planar waypoints and wait for arrival or contact-stop."""
        side = self._canon_arm(arm) if self.is_dual_arm else None
        header = self._read_proprio()
        p_cur = self._tcp_map_pos(header, arm=side)
        bx, by = (self.odometry["x"], self.odometry["y"]) if base_xy is None else base_xy
        r_goal, l_goal = self._clamp_reach_lift(target_reach, target_lift)
        pitched_reach_ext = False
        r_req_clamped = min(max(float(target_reach), self.spec.reach_min), self.spec.reach_max)
        if (
            not self.fixed_base
            and self.spec.grid_arm is not None
            and r_req_clamped > r_goal + 0.015
        ):
            r_pitch_max, auto_pitch = self._grid_arm_max_reach(float(target_lift), allow_pitch=True)
            if r_pitch_max > r_goal + 0.015:
                r_try = min(r_req_clamped, r_pitch_max)
                if abs(float(wrist_pitch)) < 1e-4:
                    for cand_p in sorted(float(p) for p in self.spec.grid_arm.axes["pitch"] if float(p) > 0.0):
                        if self.spec.grid_arm.reachable(l_goal, r_try, wrist_pitch=cand_p):
                            wrist_pitch = cand_p
                            break
                    else:
                        wrist_pitch = auto_pitch
                r_goal = r_try
                pitched_reach_ext = True
        h_goal = self.odometry["yaw"] if self.fixed_heading else wrap_angle(target_heading)

        short_h_move = self._episode_horizon() is not None and self._episode_horizon() <= 120
        use_direct_tcp_goal = (
            side is None
            and short_h_move
            and goal_xyz is not None
            and not self.fixed_base
            and self.spec.grid_arm is not None
            and isinstance(header.get("tcp"), (list, tuple))
        )

        # Target in map coords
        if (side is not None or use_direct_tcp_goal) and goal_xyz is not None:
            p_goal = np.array([
                float(goal_xyz[0]),
                float(goal_xyz[1]),
                min(max(float(goal_xyz[2]), self.spec.lift_min), self.spec.lift_max),
            ], float)
        else:
            c, s = math.cos(h_goal), math.sin(h_goal)
            r_eff = self._arm_tool_offset(side) + r_goal
            lat = self._arm_lateral(side)
            p_goal = np.array([bx + c * r_eff - s * lat,
                               by + s * r_eff + c * lat,
                               l_goal], float)
        dist = float(np.linalg.norm(p_goal - p_cur))
        n_wp = max(1, int(math.ceil(dist / max(float(step_m), 0.01))))

        contact_detector = (
            _ContactStopDetector(float(contact_stop_z), self.stamp)
            if contact_stop_z is not None else None
        )
        horiz_detector = (
            _HorizontalContactStopDetector(
                (contact_stop_xy[0], contact_stop_xy[1]),
                (contact_stop_xy[2], contact_stop_xy[3]),
                self.stamp,
            )
            if contact_stop_xy is not None else None
        )
        if (
            side is None
            and pre_turn
            and self.fixed_base
            and not self.fixed_heading
            and contact_detector is None
            and horiz_detector is None
            and abs(wrap_angle(h_goal - float(self.odometry.get("yaw", 0.0)))) > 0.04
        ):
            self._send_cmd({"base": [round(bx, 5), round(by, 5), round(h_goal, 5)]})
            prev_turn_yaw = float(self.odometry.get("yaw", 0.0))
            turn_stall = 0
            for _ in range(45):
                self._step_clock(0.04)
                header = self._read_proprio()
                cur_yaw = float(self.odometry.get("yaw", 0.0))
                if abs(wrap_angle(h_goal - cur_yaw)) <= 0.04:
                    break
                if abs(wrap_angle(cur_yaw - prev_turn_yaw)) < 0.002:
                    turn_stall += 1
                    if turn_stall >= 8:
                        break
                else:
                    turn_stall = 0
                prev_turn_yaw = cur_yaw
            header = self._read_proprio()
            p_cur = self._tcp_map_pos(header, arm=side)
            dist = float(np.linalg.norm(p_goal - p_cur))
            n_wp = max(1, int(math.ceil(dist / max(float(step_m), 0.01))))

        if (not self.fixed_base and self.spec.grid_arm is not None) or (
            self.is_dual_arm and self._dual_arm_cmd_mode == "tcp"
        ):
            yaw_max = max(self.spec.wrist_yaw_max, math.pi)
            roll_max = max(self.spec.wrist_roll_max, math.pi)
            pitch_max = max(self.spec.wrist_pitch_max, 1.45)
            wy_goal = min(max(float(wrist_yaw), -yaw_max), yaw_max)
            wr_goal = min(max(float(wrist_roll), -roll_max), roll_max)
            wp_goal = min(max(float(wrist_pitch), -pitch_max), pitch_max)
        else:
            wy_goal = min(max(float(wrist_yaw), -self.spec.wrist_yaw_max), self.spec.wrist_yaw_max)
            wr_goal = min(max(float(wrist_roll), -self.spec.wrist_roll_max), self.spec.wrist_roll_max)
            wp_goal = min(max(float(wrist_pitch), 0.0), self.spec.wrist_pitch_max)

        reached = True
        contact_stopped = False
        stall = 0
        prev_q: dict[str, float] | None = None
        for k in range(1, n_wp + 1):
            frac = k / n_wp
            wp_p = p_cur + frac * (p_goal - p_cur)
            wp_h, wp_r, wp_l = self._target_to_planar(wp_p[0], wp_p[1], wp_p[2], base_xy=(bx, by), arm=side)
            if pitched_reach_ext:
                wp_r = min(max(float(wp_r), self.spec.reach_min), r_goal)
                wp_l = min(max(float(wp_l), self.spec.lift_min), self.spec.lift_max)
            else:
                wp_r, wp_l = self._clamp_reach_lift(wp_r, wp_l)
            base_cmd: list[float] | None = None
            if not self.fixed_heading and (side is None or not self.fixed_base):
                if (side is None and self.fixed_base) or abs(wrap_angle(wp_h - float(self.odometry.get("yaw", 0.0)))) > 0.03:
                    base_cmd = [round(bx, 5), round(by, 5), round(wp_h, 5)]
            if side is not None:
                if not self.fixed_base:
                    base_cmd = None
                self._send_dual_arm_pose(
                    side, wp_p,
                    float(self.odometry.get("yaw", 0.0)) if (goal_xyz is not None or not self.fixed_base) else wp_h,
                    wy_goal, wp_goal, wr_goal, wp_r, wp_l, base_cmd=base_cmd,
                    keep_orientation=keep_orientation,
                )
                sent_base = base_cmd is not None
            else:
                if use_direct_tcp_goal:
                    cur_bx = float(self.odometry.get("x", bx))
                    cur_by = float(self.odometry.get("y", by))
                    cur_yaw_b = float(self.odometry.get("yaw", 0.0))
                    hdg_w = math.atan2(float(wp_p[1]) - cur_by, float(wp_p[0]) - cur_bx)
                    dyaw_w = wrap_angle(hdg_w - cur_yaw_b)
                    tgt_yaw_b = wrap_angle(cur_yaw_b + max(-0.25, min(0.25, dyaw_w))) if abs(dyaw_w) > 0.06 else cur_yaw_b
                    cb, sb = math.cos(tgt_yaw_b), math.sin(tgt_yaw_b)
                    dx_w, dy_w = float(wp_p[0]) - cur_bx, float(wp_p[1]) - cur_by
                    lx_b = cb * dx_w + sb * dy_w
                    ly_b = -sb * dx_w + cb * dy_w
                    lz_b = float(wp_p[2])
                    tgt_bx, tgt_by = cur_bx, cur_by
                    if lx_b > 1.00 and abs(tgt_yaw_b) < 0.25:
                        nudge_fwd = min(0.04, lx_b - 0.96)
                        tgt_bx = cur_bx + cb * nudge_fwd
                        tgt_by = cur_by + sb * nudge_fwd
                        dx_w, dy_w = float(wp_p[0]) - tgt_bx, float(wp_p[1]) - tgt_by
                        lx_b = cb * dx_w + sb * dy_w
                        ly_b = -sb * dx_w + cb * dy_w
                    wy_eff = wrap_angle(math.atan2(ly_b, max(0.10, lx_b))) + wy_goal if abs(ly_b) > 0.12 else wy_goal
                    r_down = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float)
                    r_w = self._wrist_rot_matrix(wy_eff, wp_goal, wr_goal) @ r_down
                    t_mat = np.eye(4, dtype=float)
                    t_mat[:3, :3] = r_w
                    t_mat[:3, 3] = [lx_b, ly_b, lz_b]
                    cmd_tcp: dict[str, Any] = {
                        "tcp": np.round(t_mat, 5).tolist(),
                        "base": [round(tgt_bx, 5), round(tgt_by, 5), round(tgt_yaw_b, 5)],
                    }
                    self._send_cmd(cmd_tcp)
                    sent_base = False
                else:
                    cmd: dict[str, Any] = {
                        "lift": round(wp_l, 5),
                        "reach": round(wp_r, 5),
                        "wrist_yaw": round(wy_goal, 5),
                        "wrist_roll": round(wr_goal, 5),
                        "wrist_pitch": round(wp_goal, 5),
                    }
                    if base_cmd is not None:
                        cmd["base"] = base_cmd
                    self._send_cmd(cmd)
                    sent_base = "base" in cmd

            is_last = (k == n_wp)
            wp_tol = tol if is_last else max(0.055, tol * 2.5)
            prev_err = math.inf
            stall = 0
            settled_ticks = 0
            wp_converged = False
            stalled_out = False
            last_err = math.inf
            for tick in range(max_steps_per_wp):
                header = self._read_proprio()
                cur_tcp = self._tcp_map_pos(header, arm=side)
                err = float(np.linalg.norm(wp_p - cur_tcp))
                if use_direct_tcp_goal and tick == 2 and err > wp_tol:
                    live_odom = header.get("odometry") or self.odometry
                    lbx = float(live_odom.get("x", bx))
                    lby = float(live_odom.get("y", by))
                    lyaw = float(live_odom.get("yaw", 0.0))
                    cb_l, sb_l = math.cos(lyaw), math.sin(lyaw)
                    ldx, ldy = float(wp_p[0]) - lbx, float(wp_p[1]) - lby
                    llx = cb_l * ldx + sb_l * ldy
                    lly = -sb_l * ldx + cb_l * ldy
                    lwy = wrap_angle(math.atan2(lly, max(0.10, llx))) + wy_goal if abs(lly) > 0.12 else wy_goal
                    lr_down = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float)
                    lt_mat = np.eye(4, dtype=float)
                    lt_mat[:3, :3] = self._wrist_rot_matrix(lwy, wp_goal, wr_goal) @ lr_down
                    lt_mat[:3, 3] = [llx, lly, float(wp_p[2])]
                    self._send_cmd({
                        "tcp": np.round(lt_mat, 5).tolist(),
                        "base": [round(lbx, 5), round(lby, 5), round(lyaw, 5)],
                    })
                last_err = err
                cur_q = header.get("joints") or {}
                if (
                    side is not None
                    and self._dual_arm_cmd_mode == "joints_map"
                    and f"tcp_{side}" not in header
                    and side in self._last_cmd_joints
                    and self._arm_flange_link_and_bias(side)[0] is None
                ):
                    tgt_j = self._last_cmd_joints[side]
                    j_diffs = [
                        abs(float(cur_q[jn]) - float(jv))
                        for jn, jv in tgt_j.items()
                        if jn in cur_q and isinstance(cur_q[jn], (int, float))
                    ]
                    if j_diffs:
                        err = max(err, max(j_diffs))
                        last_err = err
                max_dq = (
                    max((abs(float(cur_q[jn]) - float(prev_q.get(jn, cur_q[jn])))
                         for jn in cur_q if isinstance(cur_q[jn], (int, float))), default=0.0)
                    if prev_q is not None else math.inf
                )
                prev_q = dict(cur_q)
                if contact_detector is not None and is_last and contact_detector.update(self.stamp, float(cur_tcp[2])):
                    contact_stopped = True
                    return True, True
                if horiz_detector is not None and is_last and horiz_detector.update(self.stamp, float(cur_tcp[0]), float(cur_tcp[1])):
                    contact_stopped = True
                    return True, True
                yaw_err = 0.0 if (self.fixed_heading or not sent_base) else abs(wrap_angle(wp_h - float(self.odometry.get("yaw", 0.0))))
                rot_ok = True
                if (
                    is_last
                    and contact_detector is None
                    and horiz_detector is None
                    and not self.fixed_base
                    and self.spec.grid_arm is not None
                    and "wrist_yaw" in cur_q
                    and (abs(wy_goal) > 0.08 or abs(wr_goal) > 0.08 or abs(wp_goal) > 0.08)
                ):
                    vj_cur = self._virtual_joints(cur_q)
                    r_cur = self._wrist_rot_matrix(vj_cur["wrist_yaw"], vj_cur["wrist_pitch"], vj_cur["wrist_roll"])
                    r_goal_m = self._wrist_rot_matrix(wy_goal, wp_goal, wr_goal)
                    cos_ang = max(-1.0, min(1.0, 0.5 * (float(np.trace(r_cur.T @ r_goal_m)) - 1.0)))
                    rot_ok = math.acos(cos_ang) <= (0.55 if use_direct_tcp_goal else 0.14)
                elif (
                    rot_ok
                    and is_last
                    and contact_detector is None
                    and horiz_detector is None
                    and "wrist_yaw" in cur_q
                    and abs(wy_goal) > 0.25
                ):
                    vj_cur = self._virtual_joints(cur_q)
                    if abs(wrap_angle(wy_goal - vj_cur["wrist_yaw"])) > 0.25:
                        rot_ok = False
                if err <= wp_tol and yaw_err <= (0.05 if is_last else 0.15) and rot_ok:
                    wp_converged = True
                    # Break promptly once tightly aligned or encoders settled on final pose
                    if not is_last or (short_h_move and use_direct_tcp_goal):
                        break
                    if err <= 0.005 and (not sent_base or tick >= 1):
                        break
                    if tick >= 1 and (max_dq <= 0.006 or (contact_detector is None and tol >= 0.018 and max_dq <= 0.025)):
                        break
                    settled_ticks += 1
                    if settled_ticks >= 2:
                        break
                else:
                    wp_converged = False
                    settled_ticks = 0
                if abs(prev_err - err) < 0.0025 and max_dq <= 0.015:
                    stall += 1
                    if stall >= (3 if (short_h_move and not self.is_dual_arm) else 8):
                        stalled_out = True
                        if is_last:
                            reached = bool(wp_converged or last_err <= wp_tol)
                        break
                else:
                    stall = 0
                prev_err = err
                self._step_clock(0.08 if (self.is_dual_arm and (self._episode_horizon() or 9999) <= 120) else (0.05 if short_h_move else 0.04))
            if not stalled_out and is_last and not wp_converged:
                reached = False
        return reached, contact_stopped

    def _move_world_xyz(
        self,
        tx: float,
        ty: float,
        tz: float,
        *,
        wrist_yaw: float = 0.0,
        wrist_roll: float = 0.0,
        wrist_pitch: float = 0.0,
        tol: float = 0.015,
        contact_stop_z: float | None = None,
        contact_stop_xy: tuple[float, float, float, float] | None = None,
        allow_base_drive: bool = True,
        step_m: float = WAYPOINT_STEP_M,
        max_steps_per_wp: int = 35,
        arm: str | None = None,
        keep_orientation: bool = False,
    ) -> tuple[bool, bool]:
        if allow_base_drive and not self.fixed_base:
            bx, by, _ = self._compute_stand_base(tx, ty, target_z=tz, arm=arm)
            if math.hypot(bx - self.odometry["x"], by - self.odometry["y"]) > 0.03:
                self._drive_base(bx, by, math.atan2(ty - by, tx - bx))
        heading, reach, lift = self._target_to_planar(tx, ty, tz, arm=arm)
        fixed_grid = (
            self.fixed_base
            and not self.fixed_heading
            and self.spec.grid_arm is not None
            and self.spec.tool_offset <= 0.05
        )
        eff_step = float(step_m)
        if (self._episode_horizon() or 9999) <= 120:
            is_carrying = bool(self.held_id is not None or self.holding_left is not None or self.holding_right is not None)
            eff_step = max(eff_step, 0.24 if (self.is_dual_arm and is_carrying) else 0.45)
        if fixed_grid and abs(wrap_angle(heading - float(self.odometry.get("yaw", 0.0)))) > 0.35:
            eff_step = min(eff_step, 0.055)
        short_h_xyz = (self._episode_horizon() or 9999) <= 120 and not self.fixed_base and self.spec.grid_arm is not None
        return self._move_planar_pose(
            heading, reach, lift,
            wrist_yaw=wrist_yaw, wrist_roll=wrist_roll, wrist_pitch=wrist_pitch,
            tol=tol, contact_stop_z=contact_stop_z, contact_stop_xy=contact_stop_xy,
            step_m=eff_step,
            max_steps_per_wp=max_steps_per_wp,
            pre_turn=(not fixed_grid and not (self.is_dual_arm and not self.fixed_base)),
            goal_xyz=(float(tx), float(ty), float(tz)) if (self.is_dual_arm or short_h_xyz) else None,
            arm=arm,
            keep_orientation=keep_orientation,
        )

    def _drive_base(self, gx: float, gy: float, gyaw: float, max_steps: int = 120, avoid_obstacles: bool = True) -> bool:
        if self.fixed_base:
            return True
        gyaw = wrap_angle(float(gyaw))
        h0 = self._read_proprio()
        odom0 = h0.get("odometry") or self.odometry
        ox, oy, oyaw = float(odom0.get("x", 0.0)), float(odom0.get("y", 0.0)), float(odom0.get("yaw", 0.0))
        if math.hypot(gx - ox, gy - oy) <= 0.025 and abs(wrap_angle(gyaw - oyaw)) <= 0.05:
            return True
        short_horizon = self._episode_horizon() is not None and self._episode_horizon() <= 120
        direct_dist = math.hypot(float(gx) - ox, float(gy) - oy)
        direct_eh = abs(wrap_angle(math.atan2(float(gy) - oy, float(gx) - ox) - oyaw)) if direct_dist > 1e-4 else 0.0
        if avoid_obstacles and not (short_horizon and direct_dist <= 0.45 and direct_eh <= 0.45):
            waypoints = self._plan_base_path_2d(ox, oy, float(gx), float(gy), self._support_footprints_xy())
        else:
            waypoints = [(float(gx), float(gy))]
        steps_left = self._nav_step_cap(max_steps)
        wp_stride = 0.50 if short_horizon else 0.25
        clock_dt = 0.10 if short_horizon else 0.08
        stall_limit = 2 if short_horizon else 4
        for idx, (tx, ty) in enumerate(waypoints):
            self._check_stop()
            is_last = idx == len(waypoints) - 1
            seg_tol = 0.025 if is_last else 0.08
            stall = 0
            chk_rem = math.hypot(float(tx) - ox, float(ty) - oy)
            chk_eyaw = abs(wrap_angle(gyaw - oyaw))
            chk_hdg = math.atan2(float(ty) - oy, float(tx) - ox) if chk_rem > 1e-4 else gyaw
            chk_eh = abs(wrap_angle(chk_hdg - oyaw))
            while steps_left > 0:
                self._check_stop()
                steps_left -= 1
                prev_ox, prev_oy, prev_oyaw = ox, oy, oyaw
                dx, dy = float(tx) - ox, float(ty) - oy
                rem = math.hypot(dx, dy)
                if rem <= wp_stride:
                    wx, wy = float(tx), float(ty)
                    wyaw = gyaw if is_last else oyaw
                else:
                    wx = ox + wp_stride * (dx / rem)
                    wy = oy + wp_stride * (dy / rem)
                    if is_last:
                        dyaw_rem = wrap_angle(gyaw - oyaw)
                        wyaw = wrap_angle(oyaw + max(-0.45, min(0.45, dyaw_rem)))
                    else:
                        wyaw = oyaw
                self._send_cmd({"base": [round(wx, 4), round(wy, 4), round(wyaw, 4)]})
                self._step_clock(clock_dt)
                h = self._read_proprio()
                odom = h.get("odometry") or self.odometry
                nx, ny, nyaw = float(odom.get("x", ox)), float(odom.get("y", oy)), float(odom.get("yaw", oyaw))
                ox, oy, oyaw = nx, ny, nyaw
                rem_now = math.hypot(float(tx) - nx, float(ty) - ny)
                eyaw_now = abs(wrap_angle(gyaw - nyaw))
                if rem_now <= seg_tol and (not is_last or eyaw_now <= 0.05):
                    if is_last:
                        return True
                    break
                step_dyaw = abs(wrap_angle(nyaw - prev_oyaw))
                if rem_now > seg_tol:
                    hdg_now = math.atan2(float(ty) - ny, float(tx) - nx)
                    eh_now = abs(wrap_angle(hdg_now - nyaw))
                    dist_prog = rem_now <= chk_rem - 0.004
                    turn_prog = step_dyaw >= 0.015 and eh_now <= chk_eh - 0.015
                    made_progress = dist_prog or turn_prog
                    if dist_prog:
                        chk_rem = rem_now
                        chk_eh = eh_now
                    elif turn_prog:
                        chk_eh = eh_now
                else:
                    made_progress = eyaw_now <= chk_eyaw - 0.012
                    if made_progress:
                        chk_eyaw = eyaw_now
                if not made_progress:
                    stall += 1
                    if stall >= stall_limit:
                        self._send_cmd({"base": [round(nx, 4), round(ny, 4), round(nyaw, 4)]})
                        return False
                else:
                    stall = 0
        return False

    def _set_gripper(self, action: str, settle_ticks: int = 12, *, arm: str | None = None) -> dict:
        if not self.is_dual_arm and self._episode_horizon() is not None and self._episode_horizon() <= 120:
            settle_ticks = min(int(settle_ticks), 4)
        side = self._canon_arm(arm) if self.is_dual_arm else None
        if side is None:
            self._send_cmd({"gripper": action})
            header = self._read_proprio()
            grip = header.get("gripper") or self.gripper_state
            if grip.get("holding") is None:
                prev_dwell = self._in_planned_dwell
                self._in_planned_dwell = True
                try:
                    for _ in range(settle_ticks):
                        self._step_clock(0.05)
                        header = self._read_proprio()
                        grip = header.get("gripper") or self.gripper_state
                        if grip.get("holding") is not None:
                            break
                finally:
                    self._in_planned_dwell = prev_dwell
            return grip

        g_top_key = f"gripper_{side}"
        g_link = self.arm_grippers.get(side) or ("fl_link6" if side == "left" else "fr_link6")
        if self._dual_grip_mode == "gripper_link":
            self._send_cmd({"gripper": {g_link: action}})
        elif self._dual_grip_mode == "gripper_side_map":
            self._send_cmd({"gripper": {side: action}})
        elif self._dual_grip_mode == "gripper_top":
            self._send_cmd({g_top_key: action})
        else:
            try:
                self._send_cmd({g_top_key: action})
                self._dual_grip_mode = "gripper_top"
            except HttpError as exc:
                if exc.status not in (400, 422):
                    raise
                try:
                    self._send_cmd({"gripper": {side: action}})
                    self._dual_grip_mode = "gripper_side_map"
                except HttpError as exc2:
                    if exc2.status not in (400, 422):
                        raise
                    self._send_cmd({"gripper": {g_link: action}})
                    self._dual_grip_mode = "gripper_link"

        header = self._read_proprio()
        grip = self._extract_side_gripper(header, side) or dict(self.gripper_states.get(side) or {})
        if grip.get("holding") is None:
            prev_dwell = self._in_planned_dwell
            self._in_planned_dwell = True
            try:
                for _ in range(settle_ticks):
                    self._step_clock(0.05)
                    header = self._read_proprio()
                    grip = self._extract_side_gripper(header, side) or dict(self.gripper_states.get(side) or {})
                    if grip.get("holding") is not None:
                        break
            finally:
                self._in_planned_dwell = prev_dwell
        return grip

    def _align_base_lateral(
        self, tx: float, ty: float, *, tol: float = 0.005, max_steps: int = 25, arm: str | None = None
    ) -> bool:
        """Pure lateral base slide eliminating cross-track error ``local_y - arm_lateral``."""
        if self.fixed_base or self.fixed_heading:
            return True
        lat = self._arm_lateral(arm)
        hdr = self._read_proprio()
        odom = hdr.get("odometry") or self.odometry
        bx, by, yaw = float(odom.get("x", 0.0)), float(odom.get("y", 0.0)), float(odom.get("yaw", 0.0))
        c, s = math.cos(yaw), math.sin(yaw)
        local_y = -s * (float(tx) - bx) + c * (float(ty) - by)
        side = local_y - lat
        if abs(side) <= 0.004:
            return True
        gx = bx - s * side
        gy = by + c * side
        self._send_cmd({"base": [round(gx, 5), round(gy, 5), round(yaw, 5)]})
        prev_side = abs(side)
        stall = 0
        for _ in range(max_steps):
            self._step_clock(0.04)
            hdr = self._read_proprio()
            odom = hdr.get("odometry") or self.odometry
            nx, ny, nyaw = float(odom.get("x", 0.0)), float(odom.get("y", 0.0)), float(odom.get("yaw", 0.0))
            cn, sn = math.cos(nyaw), math.sin(nyaw)
            cur_side = (-sn * (float(tx) - nx) + cn * (float(ty) - ny)) - lat
            if abs(cur_side) <= tol:
                return True
            if abs(prev_side - abs(cur_side)) < 0.0005:
                stall += 1
                if stall >= 6:
                    self._send_cmd({"base": [round(nx, 5), round(ny, 5), round(nyaw, 5)]})
                    return False
            else:
                stall = 0
            prev_side = abs(cur_side)
        return False

    def _planar_reach_at(self, tx: float, ty: float, *, arm: str | None = None) -> float:
        """Exact planar ``reach`` to place gripper at ``(tx, ty)`` from current odometry."""
        odom = self.odometry
        bx, by, yaw = float(odom.get("x", 0.0)), float(odom.get("y", 0.0)), float(odom.get("yaw", 0.0))
        c, s = math.cos(yaw), math.sin(yaw)
        local_x = c * (float(tx) - bx) + s * (float(ty) - by)
        return local_x - self._arm_tool_offset(arm)

    def _clamp_xy_to_reach(self, tx: float, ty: float, margin: float = 0.005, *, arm: str | None = None) -> tuple[float, float]:
        """Clamp map-frame ``(tx, ty)`` to stay inside ``reach_max - margin`` around current fixed base."""
        if not self.fixed_base:
            return float(tx), float(ty)
        bx, by, byaw = float(self.odometry.get("x", 0.0)), float(self.odometry.get("y", 0.0)), float(self.odometry.get("yaw", 0.0))
        if self.is_dual_arm:
            mx, my, _ = self._arm_mount(arm)
            c, s = math.cos(byaw), math.sin(byaw)
            ax = bx + c * mx - s * my
            ay = by + s * mx + c * my
            dx, dy = float(tx) - ax, float(ty) - ay
            dist = math.hypot(dx, dy)
            max_r = max(self.spec.reach_min, self.spec.reach_max - margin)
            if dist > max_r and dist > 1e-6:
                scale = max_r / dist
                return ax + dx * scale, ay + dy * scale
            return float(tx), float(ty)
        dx, dy = float(tx) - bx, float(ty) - by
        dist = math.hypot(dx, dy)
        max_r = max(self.spec.reach_min, self.spec.tool_offset + self.spec.reach_max - margin)
        if dist > max_r and dist > 1e-6:
            scale = max_r / dist
            return bx + dx * scale, by + dy * scale
        return float(tx), float(ty)

    def _forward_poke_posture(self, target_z: float) -> tuple[float, float, float]:
        """Forward horizontal gripper posture ``(wrist_yaw, wrist_pitch, wrist_roll)`` avoiding low limits."""
        if self.is_dual_arm and not self.fixed_base:
            return 0.0, 0.0, 0.0
        if not self.fixed_base and self.spec.grid_arm is not None:
            if float(target_z) < 1.15:
                return math.pi, -1.40, 0.0
            return 0.0, 1.40, 0.0
        return 0.0, min(1.40, float(self.spec.wrist_pitch_max)), 0.0

    def _hold_steps(self, duration_s: float, *, step_s: float = 0.05) -> None:
        """Advance simulator lockstep clock over ``duration_s`` seconds."""
        n = max(1, int(round(float(duration_s) / max(float(step_s), 0.01))))
        prev_dwell = self._in_planned_dwell
        self._in_planned_dwell = True
        try:
            for _ in range(n):
                self._step_clock(step_s)
        finally:
            self._in_planned_dwell = prev_dwell

    def _execute_synced_steps(
        self,
        waypoints: list[dict[str, Any]],
        *,
        step_s: float = 0.05,
        settle_ticks: int = 3,
        stop_on_stall: bool = False,
        stop_on_grip_loss: bool = False,
        track_base_tol: float | None = None,
        max_settle_ticks: int = 9,
        arm: str | None = None,
    ) -> bool:
        """Send synchronized ``base`` + planar/TCP joint waypoints step-by-step."""
        side = self._canon_arm(arm) if self.is_dual_arm else None
        prev_xy = (float(self.odometry["x"]), float(self.odometry["y"]))
        stall = 0
        grip_loss = 0
        for idx, wp in enumerate(waypoints):
            cmd: dict[str, Any] = {}
            cmd_xy: tuple[float, float] | None = None
            cmd_yaw: float | None = None
            bx_wp = float(self.odometry.get("x", 0.0))
            by_wp = float(self.odometry.get("y", 0.0))
            yaw_wp = float(self.odometry.get("yaw", 0.0))
            if "base" in wp and not self.fixed_base:
                bx, by, byaw = wp["base"]
                cmd["base"] = [round(float(bx), 5), round(float(by), 5), round(float(byaw), 5)]
                cmd_xy = (float(bx), float(by))
                cmd_yaw = float(byaw)
                bx_wp, by_wp, yaw_wp = float(bx), float(by), float(byaw)
            r_val, l_val = self._clamp_reach_lift(float(wp["reach"]), float(wp["lift"]))
            wy_w = round(float(wp.get("wrist_yaw", 0.0)), 5)
            wr_w = round(float(wp.get("wrist_roll", 0.0)), 5)
            wp_w = round(float(wp.get("wrist_pitch", 0.0)), 5)
            if side is not None:
                c_w, s_w = math.cos(yaw_wp), math.sin(yaw_wp)
                r_eff_w = self._arm_tool_offset(side) + r_val
                lat_w = self._arm_lateral(side)
                wp_p = np.array([bx_wp + c_w * r_eff_w - s_w * lat_w, by_wp + s_w * r_eff_w + c_w * lat_w, l_val], float)
                self._send_dual_arm_pose(side, wp_p, yaw_wp, wy_w, wp_w, wr_w, r_val, l_val, base_cmd=cmd.get("base"))
            else:
                cmd["lift"] = round(l_val, 5)
                cmd["reach"] = round(r_val, 5)
                cmd["wrist_yaw"] = wy_w
                cmd["wrist_roll"] = wr_w
                cmd["wrist_pitch"] = wp_w
                self._send_cmd(cmd)
            min_ticks = max(1, int(settle_ticks))
            cap_ticks = max(min_ticks, int(max_settle_ticks)) if (track_base_tol is not None and cmd_xy is not None) else min_ticks
            cur_xy = prev_xy
            for tk in range(cap_ticks):
                self._step_clock(step_s)
                hdr = self._read_proprio()
                odom = hdr.get("odometry") or self.odometry
                cur_xy = (float(odom.get("x", prev_xy[0])), float(odom.get("y", prev_xy[1])))
                cur_yaw = float(odom.get("yaw", cmd_yaw or 0.0))
                yaw_synced = True if cmd_yaw is None else (abs(wrap_angle(cur_yaw - cmd_yaw)) <= 0.08)
                if (
                    tk + 1 >= min_ticks
                    and (
                        track_base_tol is None
                        or cmd_xy is None
                        or (math.hypot(cur_xy[0] - cmd_xy[0], cur_xy[1] - cmd_xy[1]) <= track_base_tol and yaw_synced)
                    )
                ):
                    break
            if stop_on_stall and idx >= 2 and math.hypot(cur_xy[0] - prev_xy[0], cur_xy[1] - prev_xy[1]) < 0.003:
                stall += 1
                if stall >= 3:
                    return True
            else:
                stall = 0
            if stop_on_grip_loss and idx >= 3:
                g_now = (self._extract_side_gripper(hdr, side) if side else hdr.get("gripper")) or {}
                if g_now.get("holding") is False:
                    grip_loss += 1
                    if grip_loss >= 2:
                        return True
                else:
                    grip_loss = 0
            prev_xy = cur_xy
        return False

    def _best_camera_rois(self, obj: _TrackedObject) -> list[tuple[bool, float, str, dict, int, int, int, int]]:
        """Rank live RGB-D cameras by projected target visibility and return ROI crop boxes."""
        if not self._last_rgbd:
            return []
        proj_pts = obj.points if (obj.points is not None and len(obj.points) >= 4) else np.array([
            obj.center + np.array([sx * obj.size[0], sy * obj.size[1], sz * obj.size[2]], float) * 0.5
            for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
        ])
        cam_cands: list[tuple[bool, float, str, dict, int, int, int, int]] = []
        for cid, rgbd_c in self._last_rgbd.items():
            rgb_c, fovy_c = rgbd_c["rgb"], float(rgbd_c["fovy"])
            header_c = rgbd_c.get("header") or {}
            cam_pose_c = self._camera_pose(cid, joints=header_c.get("joints"), odometry=header_c.get("odometry"))
            rot_c = matrix_from_quat(cam_pose_c["q"])
            origin_c = np.asarray(cam_pose_c["p"], float)
            loc_c = (proj_pts - origin_c) @ rot_c
            ok_c = loc_c[:, 0] > 0.1
            if not ok_c.any():
                continue
            hc, wc = rgb_c.shape[:2]
            fc = (hc / 2.0) / math.tan(math.radians(fovy_c) / 2.0)
            uc = (wc - 1) / 2.0 - loc_c[ok_c, 1] * fc / loc_c[ok_c, 0]
            vc = (hc - 1) / 2.0 - loc_c[ok_c, 2] * fc / loc_c[ok_c, 0]
            in_view = (uc >= 0) & (uc < wc) & (vc >= 0) & (vc < hc)
            if int(in_view.sum()) < 4:
                continue
            u0 = max(0, int(math.floor(float(uc.min()))) - int(0.08 * wc))
            u1 = min(wc, int(math.ceil(float(uc.max()))) + int(0.08 * wc))
            v0 = max(0, int(math.floor(float(vc.min()))) - int(0.08 * hc))
            v1 = min(hc, int(math.ceil(float(vc.max()))) + int(0.08 * hc))
            area_c = max(0, u1 - u0) * max(0, v1 - v0)
            if area_c >= 400:
                cam_cands.append((cid == obj.camera, float(in_view.mean()) * area_c, cid, rgbd_c, v0, v1, u0, u1))
        cam_cands.sort(key=lambda it: (it[1], it[0]), reverse=True)
        return cam_cands

    def _has_panel_parent(self, obj: _TrackedObject) -> bool:
        for cand in self.objects.values():
            if cand.id == obj.id:
                continue
            if cand.category not in _PANEL_APPLIANCE_CATS and cand.category != "control_panel":
                continue
            if (
                abs(float(obj.center[0]) - float(cand.center[0])) <= 0.5 * float(cand.size[0]) + 0.12
                and abs(float(obj.center[1]) - float(cand.center[1])) <= 0.5 * float(cand.size[1]) + 0.12
                and (float(cand.bottom_z) - 0.08) <= float(obj.center[2]) <= (float(cand.top_z) + 0.08)
            ):
                return True
        return False

    @staticmethod
    def _drawer_pull_height(obj: _TrackedObject) -> float:
        """Anchor a drawer pull to the tracked drawer's center height."""
        height = float(obj.center[2])
        if float(obj.size[2]) >= 0.03 and obj.top_z - obj.bottom_z >= 0.02:
            height = min(max(height, float(obj.bottom_z) + 0.01), float(obj.top_z) - 0.01)
        return height

    def _resolve_open_handle(
        self,
        obj: _TrackedObject,
        *,
        prefer_protrusion: bool = True,
        allow_sam: bool = True,
    ) -> tuple[float, float, float, float, float]:
        """Resolve exact handle coordinates on door/drawer leaves using tracked handles or ROI crop."""
        hx, hy, hz, nx, ny = self._select_front_point(obj, prefer_protrusion=prefer_protrusion)
        if not prefer_protrusion or _is_handle_cat(obj.category) or float(obj.size.max()) <= 0.12:
            return hx, hy, hz, nx, ny

        core_pts = self._core_obb_points(obj)
        if core_pts is not None and len(core_pts) >= 4:
            pmin = core_pts.min(axis=0)
            pmax = core_pts.max(axis=0)
        else:
            pmin = obj.center - 0.5 * obj.size
            pmax = obj.center + 0.5 * obj.size
        n_vec = np.array([nx, ny], float)
        is_drawer_obj = _is_drawer_cat(obj.category) and not _is_handle_cat(obj.category)
        is_tall_drawer = is_drawer_obj and float(obj.size[2]) > 0.35
        is_door_obj = obj.category in _HINGED_DOOR_CATS
        is_tall_door = is_door_obj and float(obj.size[2]) > 0.32
        t_vec = np.array([-ny, nx], float)
        if core_pts is not None and len(core_pts) >= 4:
            t_proj = core_pts[:, :2] @ t_vec
            t_lo, t_hi = float(t_proj.min()), float(t_proj.max())
        else:
            t_ctr = float(obj.center[:2] @ t_vec)
            t_half = 0.5 * float(max(obj.size[0], obj.size[1]))
            t_lo, t_hi = t_ctr - t_half, t_ctr + t_half
        t_span = t_hi - t_lo
        if core_pts is not None and len(core_pts) >= 4:
            front_rel_obj = float(np.percentile((core_pts[:, :2] - obj.center[:2]) @ n_vec, 97))
        else:
            front_rel_obj = 0.5 * (abs(float(obj.size[0]) * float(n_vec[0])) + abs(float(obj.size[1]) * float(n_vec[1])))

        def _handle_match_rank(
            pos: np.ndarray, size_v: np.ndarray, sc: float, on_id: str | None, cmin: np.ndarray | None = None, cmax: np.ndarray | None = None, cand_cat: str = ""
        ) -> tuple | None:
            z_pad = 0.04 if (is_tall_drawer or is_tall_door) else 0.015
            depth_rel = float((pos[:2] - obj.center[:2]) @ n_vec)
            t_pos = float(pos[:2] @ t_vec)
            if cmin is not None and cmax is not None:
                overlap_xy = (
                    float(cmax[0]) >= float(pmin[0]) - 0.035 and float(cmin[0]) <= float(pmax[0]) + 0.035
                    and float(cmax[1]) >= float(pmin[1]) - 0.06 and float(cmin[1]) <= float(pmax[1]) + 0.06
                    and float(cmax[2]) >= float(pmin[2]) - z_pad and float(cmin[2]) <= float(pmax[2]) + 0.03
                )
            else:
                overlap_xy = (
                    pmin[0] - 0.035 <= float(pos[0]) <= pmax[0] + 0.035
                    and pmin[1] - 0.035 <= float(pos[1]) <= pmax[1] + 0.035
                    and pmin[2] - z_pad <= float(pos[2]) <= pmax[2] + 0.03
                )
            if not overlap_xy and is_drawer_obj:
                # Drawer front bars can protrude 6-12cm forward of the drawer slab along n_vec
                overlap_xy = (
                    (t_lo - 0.02 <= t_pos <= t_hi + 0.02)
                    and (pmin[2] - z_pad <= float(pos[2]) <= pmax[2] + 0.03)
                    and (max(-0.03, front_rel_obj - 0.09) <= depth_rel <= front_rel_obj + 0.14)
                )
            if is_door_obj and t_span >= 0.30:
                if not (t_lo - 0.005 <= t_pos <= t_hi + 0.005):
                    return None
            if not overlap_xy:
                # Only extend laterally beyond edge for narrow/partial door patches; full panels stay bounded
                lat_ok = (
                    float(max(obj.size[0], obj.size[1])) < 0.30
                    and (pmin[2] - z_pad <= float(pos[2]) <= pmax[2] + 0.03)
                    and math.hypot(float(pos[0]) - float(obj.center[0]), float(pos[1]) - float(obj.center[1])) <= 0.55 * float(max(obj.size[0], obj.size[1])) + 0.06
                )
                front_half = 0.5 * (abs(float(obj.size[0]) * float(n_vec[0])) + abs(float(obj.size[1]) * float(n_vec[1])))
                if not (lat_ok and -0.02 <= depth_rel <= front_half + 0.14):
                    return None
            if depth_rel < (-0.03 if not is_drawer_obj else max(-0.03, front_rel_obj - 0.10)):
                return None
            cz_h = float(pos[2])
            if is_tall_drawer and cz_h < float(obj.top_z) - 0.28:
                return None
            if is_drawer_obj and not is_tall_drawer and cz_h < float(pmin[2]) - 0.012:
                return None
            h_horiz = float(max(size_v[0], size_v[1]))
            h_vert = float(size_v[2])
            is_vert_bar = h_vert > 1.20 * max(h_horiz, 0.01)
            is_horiz_bar = h_horiz > 1.35 * max(h_vert, 0.01) and (
                h_vert < 0.09 or (h_horiz > 1.65 * max(h_vert, 0.01) and h_vert < 0.20)
            )
            if is_drawer_obj and is_vert_bar:
                return None
            if is_drawer_obj and h_horiz < 0.085 and cz_h > float(pmax[2]) - 0.035:
                return None
            if is_tall_door and (is_horiz_bar or (cand_cat == "drawer_handle" and not is_vert_bar)) and cz_h > float(obj.top_z) - 0.15 and float(obj.bottom_z) < cz_h - 0.25:
                return None
            single_bar = (h_horiz <= 0.095) if is_vert_bar else (min(h_horiz, h_vert) <= 0.075)
            orient_ok = is_horiz_bar if is_drawer_obj else (is_vert_bar or not is_tall_door)
            d_obj = float(math.hypot(float(pos[0]) - float(obj.center[0]), float(pos[1]) - float(obj.center[1])))
            return (orient_ok, single_bar, on_id == obj.id, depth_rel >= 0.008, round(float(sc), 2), -d_obj)

        matched_handles: list[tuple[tuple, _TrackedObject]] = []
        self._twin_handle_seps.pop(obj.id, None)
        for cand in self.objects.values():
            if cand.id == obj.id or not _is_handle_cat(cand.category):
                continue
            if cand.points is not None and len(cand.points) >= 3:
                cmin, cmax = cand.points.min(axis=0), cand.points.max(axis=0)
            else:
                cmin, cmax = cand.center - 0.5 * cand.size, cand.center + 0.5 * cand.size
            rk = _handle_match_rank(cand.center, cand.size, cand.confidence, cand.on, cmin, cmax, cand.category)
            if rk is not None:
                matched_handles.append((rk, cand))
        if matched_handles:
            matched_handles.sort(key=lambda item: item[0], reverse=True)
            best_cand = matched_handles[0][1]
            hhx, hhy, hhz, _, _ = self._select_front_point(best_cand, prefer_protrusion=True)
            tx_n, ty_n = -ny, nx
            for _, other in matched_handles[1:]:
                sep_t = (float(other.center[0]) - hhx) * tx_n + (float(other.center[1]) - hhy) * ty_n
                if 0.04 <= abs(sep_t) <= 0.16 and abs(float(other.center[2]) - hhz) <= 0.14:
                    self._twin_handle_seps[obj.id] = float(sep_t)
                    hhx -= math.copysign(0.006, sep_t) * tx_n
                    hhy -= math.copysign(0.006, sep_t) * ty_n
                    break
            return hhx, hhy, hhz, nx, ny

        has_prot = False
        if obj.points is not None and len(obj.points) >= 6:
            fp_n = (obj.points[:, :2] - obj.center[:2]) @ n_vec
            has_prot = (float(np.percentile(fp_n, 98)) - float(np.percentile(fp_n, 50))) >= 0.010

        need_sam = (
            (not has_prot)
            or float(obj.size[2]) > 0.35
            or float(max(obj.size[0], obj.size[1])) > 0.50
            or (is_drawer_obj and not is_tall_drawer and float(obj.size[2]) >= 0.145 and float(hz) >= float(pmax[2]) - 0.040)
            or (self.fixed_base and _cat_matches_any(obj.category, _OPENABLE_CATS))
        )
        if need_sam and allow_sam and self._sam_client() is not None and self._last_rgbd:
            cam_cands = self._best_camera_rois(obj)
            vocab = {**self._prompt_vocab(), **{p: "handle" for p in _OPEN_HANDLE_PROMPTS}}
            sam_handles: list[tuple[tuple, _TrackedObject]] = []
            for _, _, cid, rgbd_c, v0, v1, u0, u1 in cam_cands[:3]:
                rgb_c, depth_c, fovy_c = rgbd_c["rgb"], rgbd_c["depth"], float(rgbd_c["fovy"])
                header_c = rgbd_c.get("header") or {}
                cam_pose_c = self._camera_pose(cid, joints=header_c.get("joints"), odometry=header_c.get("odometry"))
                self_boxes_c = self._body_boxes(joints=header_c.get("joints"), odometry=header_c.get("odometry"))
                try:
                    dets = self._run_sam3_roi_crop(rgb_c, v0, v1, u0, u1, list(_OPEN_HANDLE_PROMPTS), 0.20)
                except Exception:
                    dets = []
                for p_txt, sc, full_m in dets:
                    bp = self._backproject_mask(cam_pose_c, fovy_c, depth_c, rgb_c, full_m, self_boxes_c, None, is_support=False)
                    if bp is None:
                        continue
                    rec = self._compute_instance_record({p_txt: sc}, vocab, bp[0], bp[1], bp[2], float(bp[3][0]), cid)
                    if rec is None or float(rec["size"].max()) > 0.35:
                        continue
                    cmin, cmax = rec["points"].min(axis=0), rec["points"].max(axis=0)
                    rk = _handle_match_rank(rec["center"], rec["size"], float(sc), None, cmin, cmax)
                    if rk is None:
                        continue
                    cand_h = _TrackedObject(
                        id="open-handle", category="handle", categories=rec["categories"], prompts=rec["prompts"],
                        prompt_scores=rec["prompt_scores"], center=rec["center"], size=rec["size"], yaw=rec["yaw"],
                        top_z=rec["top_z"], bottom_z=rec["bottom_z"], interior_z=None, rim_z=None,
                        color=rec["color"], affordances=["pullable"], confidence=rec["confidence"],
                        uncertainty_m=rec["uncertainty_m"], last_seen=self.stamp, camera=cid, points=rec["points"],
                    )
                    sam_handles.append((rk, cand_h))
                if sam_handles:
                    break
            if sam_handles:
                sam_handles.sort(key=lambda item: item[0], reverse=True)
                best_sam_cand = sam_handles[0][1]
                hhx, hhy, hhz, _, _ = self._select_front_point(best_sam_cand, prefer_protrusion=True)
                tx_n, ty_n = -ny, nx
                for _, other_s in sam_handles[1:]:
                    sep_t = (float(other_s.center[0]) - hhx) * tx_n + (float(other_s.center[1]) - hhy) * ty_n
                    if 0.04 <= abs(sep_t) <= 0.16 and abs(float(other_s.center[2]) - hhz) <= 0.14:
                        self._twin_handle_seps[obj.id] = float(sep_t)
                        hhx -= math.copysign(0.006, sep_t) * tx_n
                        hhy -= math.copysign(0.006, sep_t) * ty_n
                        break
                return hhx, hhy, hhz, nx, ny

        if is_drawer_obj and core_pts is not None and len(core_pts) >= 8 and t_span >= 0.14:
            # Restrict protrusion search to central 40% of drawer face below any countertop overhang lip
            t_ctr_d = 0.5 * (t_lo + t_hi)
            t_pts_d = core_pts[:, :2] @ t_vec
            z_cap_d = min(float(obj.top_z) - 0.015, 0.835) if float(obj.top_z) >= 0.78 else float(obj.top_z) - 0.010
            mid_band = core_pts[
                (np.abs(t_pts_d - t_ctr_d) <= 0.20 * t_span)
                & (core_pts[:, 2] >= float(obj.bottom_z) + 0.015)
                & (core_pts[:, 2] <= max(float(obj.bottom_z) + 0.04, z_cap_d))
            ]
            if len(mid_band) >= 6:
                n_proj_m = (mid_band[:, :2] - obj.center[:2]) @ n_vec
                p85_n = float(np.percentile(n_proj_m, 85))
                prot_pts = mid_band[n_proj_m >= p85_n]
                if len(prot_pts) >= 3:
                    med_p = np.median(prot_pts, axis=0)
                    hx, hy, hz = float(med_p[0]), float(med_p[1]), float(med_p[2])

        return hx, hy, hz, nx, ny

    def _refine_panel_button_eye_in_hand(
        self,
        obj: _TrackedObject,
        hx: float,
        hy: float,
        hz: float,
    ) -> tuple[float, float, float] | None:
        """Use eye-in-hand camera at standoff to lock onto labeled START vs STOP keypad controls."""
        if self._sam_client() is None or not callable(getattr(self.link, "rgbd", None)):
            return None
        if not (
            obj.category in _PANEL_APPLIANCE_CATS
            or obj.category in _PANEL_PART_CATS
            or "button" in obj.category
            or "panel" in obj.category
            or self._has_panel_parent(obj)
        ):
            return None
        eye_cam = next((cid for cid in self._cameras if "eye" in cid.lower() or "hand" in cid.lower()), None)
        if eye_cam is None:
            return None
        try:
            rgbd = decode_rgbd(self.link.rgbd(eye_cam))
        except Exception:
            return None
        rgb, depth, fovy = rgbd["rgb"], rgbd["depth"], float(rgbd["fovy"])
        header = rgbd.get("header") or {}
        cam_pose = self._camera_pose(eye_cam, joints=header.get("joints"), odometry=header.get("odometry"))
        self_boxes = self._body_boxes(joints=header.get("joints"), odometry=header.get("odometry"))
        h, w = rgb.shape[:2]
        try:
            dets = self._run_sam3_roi_crop(
                rgb, 0, h, 0, w, ["start button", "stop button", "STOP CLEAR button", "button"], 0.14, target_px=max(512, h, w)
            )
        except Exception:
            return None
        starts = [(float(sc), np.asarray(m, dtype=bool)) for p, sc, m in dets if p == "start button"]
        stops = [(float(sc), np.asarray(m, dtype=bool)) for p, sc, m in dets if p == "stop button"]
        stop_clears = [(float(sc), np.asarray(m, dtype=bool)) for p, sc, m in dets if p == "STOP CLEAR button"]
        gen_btns = [(float(sc), np.asarray(m, dtype=bool)) for p, sc, m in dets if p == "button" and float(sc) >= 0.45]

        # Build deduplicated keypad candidate regions from explicit start hits & sharp button hits
        pool_raw: list[tuple[float, float, np.ndarray]] = []
        for sc_s, m_s in starts:
            if float(sc_s) >= 0.16 and int(m_s.sum()) >= 12:
                pool_raw.append((float(sc_s), 0.0, m_s))
        for sc_b, m_b in gen_btns:
            area_b = int(m_b.sum())
            if area_b < 20 or area_b > int(0.08 * h * w):
                continue
            ys_b, xs_b = np.nonzero(m_b)
            bh_b, bw_b = int(ys_b.max()) - int(ys_b.min()) + 1, int(xs_b.max()) - int(xs_b.min()) + 1
            if bh_b > int(0.18 * h) or bw_b > int(0.32 * w):
                continue
            merged = False
            for idx_p, (ps, pb, pm) in enumerate(pool_raw):
                inter = int(np.logical_and(m_b, pm).sum())
                if inter > 0 and inter / max(min(area_b, int(pm.sum())), 1) >= 0.50:
                    pool_raw[idx_p] = (ps, max(pb, float(sc_b)), pm if ps > 0.0 else m_b)
                    merged = True
                    break
            if not merged:
                pool_raw.append((0.0, float(sc_b), m_b))
        if not pool_raw:
            return None

        # Precompute geometry for bottom-row horizontal keypad pairing (e.g. [START/ENTER | STOP/CLEAR])
        geom_pool: list[tuple[float, float, tuple[int, int, int, int], bool, np.ndarray, float, float]] = []
        for sc_s, sc_b, m_c in pool_raw:
            area_c = int(m_c.sum())
            if sc_s > 0.0 and sc_s < 0.30 and sc_b < 0.45:
                continue
            ys, xs = np.nonzero(m_c)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            not_edge = y0 > 4 and y1 - 1 < h - 2 and x0 > 2 and x1 - 1 < w - 2
            cy_c, cx_c = 0.5 * (y0 + y1), 0.5 * (x0 + x1)
            btn_sc = sc_b
            if btn_sc <= 0.0:
                for gx, gm in gen_btns:
                    inter = int(np.logical_and(m_c, gm).sum())
                    if inter > 0 and inter / max(min(area_c, int(gm.sum())), 1) >= 0.45:
                        btn_sc = max(btn_sc, gx)
            geom_pool.append((sc_s, btn_sc, (y0, y1, x0, x1), not_edge, m_c, cy_c, cx_c))
        if not geom_pool:
            return None

        row_tol = max(6.0, 0.025 * h)
        paired_ys: list[float] = []
        for idx_i, (sc_s, btn_sc, _, not_edge_i, _, cy_i, cx_i) in enumerate(geom_pool):
            if not_edge_i and (btn_sc >= 0.50 or sc_s >= 0.25):
                if any(
                    idx_j != idx_i and not_edge_j and (btn_j >= 0.45 or sc_j >= 0.20)
                    and abs(cy_j - cy_i) <= row_tol
                    and max(10.0, 0.04 * w) <= abs(cx_j - cx_i) <= 0.35 * w
                    for idx_j, (sc_j, btn_j, _, not_edge_j, _, cy_j, cx_j) in enumerate(geom_pool)
                ):
                    paired_ys.append(cy_i)
        unclipped_ys = [g[5] for g in geom_pool if g[3] and (g[1] >= 0.50 or g[0] >= 0.25)]
        max_btn_y = max(paired_ys) if paired_ys else (max(unclipped_ys) if unclipped_ys else max(g[5] for g in geom_pool))

        cands_all: list[tuple[bool, bool, float, float, tuple[int, int, int, int], np.ndarray]] = []
        cands_strict: list[tuple[bool, bool, float, float, tuple[int, int, int, int], np.ndarray]] = []
        for idx_i, (sc_s, btn_sc, bbox, not_edge, m_c, cy_i, cx_i) in enumerate(geom_pool):
            area_c = int(m_c.sum())
            stop_overlap = 0.0
            stop_clr_overlap = 0.0
            for sc_x, m_x in stops:
                inter = int(np.logical_and(m_c, m_x).sum())
                if inter > 0 and inter / max(min(area_c, int(m_x.sum())), 1) >= 0.40:
                    stop_overlap = max(stop_overlap, sc_x)
            for sc_x, m_x in stop_clears:
                inter = int(np.logical_and(m_c, m_x).sum())
                if inter > 0 and inter / max(min(area_c, int(m_x.sum())), 1) >= 0.40:
                    stop_clr_overlap = max(stop_clr_overlap, sc_x)
            has_partner = any(
                idx_j != idx_i and not_edge_j and (btn_j >= 0.45 or sc_j >= 0.20)
                and abs(cy_j - cy_i) <= row_tol
                and max(10.0, 0.04 * w) <= abs(cx_j - cx_i) <= 0.35 * w
                for idx_j, (sc_j, btn_j, _, not_edge_j, _, cy_j, cx_j) in enumerate(geom_pool)
            )
            is_bottom_row = abs(cy_i - max_btn_y) <= row_tol
            is_bottom_pair = bool(not_edge and is_bottom_row and has_partner)
            if sc_s >= 0.30:
                eff_start = sc_s
                margin = sc_s - max(stop_overlap, 0.65 * stop_clr_overlap)
            else:
                eff_start = max(sc_s, (0.50 if is_bottom_pair else 0.35) * btn_sc)
                margin = eff_start - stop_overlap - 0.85 * stop_clr_overlap
            item = (not_edge, is_bottom_pair, margin, eff_start, bbox, m_c)
            cands_all.append(item)
            if sc_s >= 0.30 and (sc_s - stop_overlap >= 0.10):
                cands_strict.append(item)
        cands = cands_strict if cands_strict else cands_all
        if not cands:
            return None

        # Stage 2: tight per-button 256x256 zoomed label check when >=2 keypad buttons compete
        cands.sort(key=lambda it: (it[0], it[1], it[2], it[3]), reverse=True)
        stage1_only = cands[:4]
        distinct_Centers = {
            (round(0.5 * (b[2] + b[3]) / 12.0), round(0.5 * (b[0] + b[1]) / 12.0))
            for _, _, _, _, b, _ in stage1_only
        }
        ranked: list[tuple[tuple, np.ndarray]] = []
        for idx_c, (not_edge, is_bottom_pair, margin, eff_start, (y0, y1, x0, x1), m_s) in enumerate(stage1_only):
            ocr_delta = 0.0
            if len(distinct_Centers) >= 2 and not_edge and (y1 - y0) < int(0.45 * h) and (x1 - x0) < int(0.45 * w):
                pad_y = max(8, int(0.45 * (y1 - y0)))
                pad_x = max(8, int(0.45 * (x1 - x0)))
                cy0, cy1 = max(0, y0 - pad_y), min(h, y1 + pad_y)
                cx0, cx1 = max(0, x0 - pad_x), min(w, x1 + pad_x)
                crop_256 = np.asarray(
                    Image.fromarray(rgb[cy0:cy1, cx0:cx1]).resize((256, 256), Image.Resampling.BICUBIC)
                )
                try:
                    b_dets = self._run_sam3_chunked(
                        crop_256, ["START", "STOP", "START ENTER", "STOP CLEAR"], 0.05, upscale_small=False
                    )
                except Exception:
                    b_dets = []
                sc_start_lbl, sc_stop_lbl = 0.0, 0.0
                for bp_txt, b_sc, b_m in b_dets:
                    bm_arr = np.asarray(b_m, dtype=bool)
                    if bm_arr.shape[:2] != (256, 256):
                        continue
                    frac = float(bm_arr.mean())
                    if not (0.01 <= frac <= 0.85):
                        continue
                    if bp_txt in ("START", "START ENTER"):
                        sc_start_lbl = max(sc_start_lbl, float(b_sc))
                    elif bp_txt in ("STOP", "STOP CLEAR"):
                        sc_stop_lbl = max(sc_stop_lbl, float(b_sc))
                if sc_start_lbl >= 0.15 or sc_stop_lbl >= 0.15:
                    ocr_delta = sc_start_lbl - sc_stop_lbl
            score_comb = round(margin + 0.8 * ocr_delta, 3)
            rk = (not_edge, is_bottom_pair, ocr_delta >= -0.05, score_comb, round(margin, 3), round(eff_start, 3), -idx_c)
            ranked.append((rk, m_s))

        best_m = max(ranked, key=lambda item: item[0])[1]
        bp = self._backproject_mask(cam_pose, fovy, depth, rgb, best_m, self_boxes, None, is_support=False)
        if bp is None or len(bp[0]) < 6:
            return None
        pts = bp[0]
        sx, sy, sz = float(np.median(pts[:, 0])), float(np.median(pts[:, 1])), float(np.median(pts[:, 2]))
        if math.hypot(sx - hx, sy - hy) > 0.22 or abs(sz - hz) > 0.26:
            return None
        sz = min(max(sz, self.spec.lift_min), self.spec.lift_max)
        return sx, sy, sz

    def _resolve_press_target(self, obj: _TrackedObject) -> tuple[float, float, float, float, float]:
        """Resolve button/control coordinates for press targets, zooming into panel appliances if needed."""
        hx, hy, hz, nx, ny = self._select_front_point(obj, prefer_protrusion=False)
        is_panel = obj.category == "control_panel"
        is_appliance = obj.category in _PANEL_APPLIANCE_CATS and float(obj.size.max()) > 0.25
        if not (is_panel or is_appliance):
            return hx, hy, hz, nx, ny

        def _inside_box(c: _TrackedObject) -> bool:
            return (
                abs(float(c.center[0]) - float(obj.center[0])) <= 0.5 * float(obj.size[0]) + 0.10
                and abs(float(c.center[1]) - float(obj.center[1])) <= 0.5 * float(obj.size[1]) + 0.10
                and (float(obj.bottom_z) - 0.08) <= float(c.center[2]) <= (float(obj.top_z) + 0.08)
            )

        def _btn_rank(cand: _TrackedObject, in_panel: bool = True) -> tuple[bool, bool, bool, float, float, int]:
            n_pts = len(cand.points) if cand.points is not None else 0
            return (
                cand.category == "start_button" and float(cand.confidence) >= 0.35,
                in_panel,
                float(cand.confidence) >= 0.45,
                round(float(cand.confidence), 2),
                -float(cand.center[2]),
                n_pts,
            )

        panels_known = [c for c in self.objects.values() if c.id != obj.id and c.category == "control_panel" and _inside_box(c)]
        def _in_known_panel(cand: _TrackedObject) -> bool:
            if not panels_known:
                return True
            return any(
                abs(float(cand.center[0]) - float(p.center[0])) <= 0.5 * float(p.size[0]) + 0.06
                and abs(float(cand.center[1]) - float(p.center[1])) <= 0.5 * float(p.size[1]) + 0.06
                and (float(p.bottom_z) - 0.05) <= float(cand.center[2]) <= (float(p.top_z) + 0.05)
                for p in panels_known
            )

        buttons = [c for c in self.objects.values() if c.id != obj.id and c.category in ("start_button", "button") and _inside_box(c)]
        if buttons:
            best = max(buttons, key=lambda c: _btn_rank(c, _in_known_panel(c)))
            bhx, bhy, bhz, bnx, bny = self._select_front_point(best, prefer_protrusion=False)
            return bhx, bhy, bhz, (nx if math.hypot(bnx, bny) < 1e-4 else bnx), (ny if math.hypot(bnx, bny) < 1e-4 else bny)

        if self._sam_client() is not None and self._last_rgbd:
            cam_cands = self._best_camera_rois(obj)
            vocab = self._prompt_vocab()
            best_btn: tuple[tuple, _TrackedObject] | None = None
            best_panel: tuple[float, dict] | None = None
            for _, _, cid, rgbd_c, v0, v1, u0, u1 in cam_cands[:3]:
                rgb_c, depth_c, fovy_c = rgbd_c["rgb"], rgbd_c["depth"], float(rgbd_c["fovy"])
                header_c = rgbd_c.get("header") or {}
                cam_pose_c = self._camera_pose(cid, joints=header_c.get("joints"), odometry=header_c.get("odometry"))
                self_boxes_c = self._body_boxes(joints=header_c.get("joints"), odometry=header_c.get("odometry"))
                try:
                    dets = self._run_sam3_roi_crop(rgb_c, v0, v1, u0, u1, list(_PANEL_PART_PROMPTS), 0.18)
                except Exception:
                    dets = []
                cand_btns: list[_TrackedObject] = []
                for p_txt, sc, full_m in dets:
                    bp = self._backproject_mask(cam_pose_c, fovy_c, depth_c, rgb_c, full_m, self_boxes_c, None, is_support=False)
                    if bp is None:
                        continue
                    rec = self._compute_instance_record({p_txt: sc}, vocab, bp[0], bp[1], bp[2], float(bp[3][0]), cid)
                    if rec is None:
                        continue
                    cat_r = rec["category"]
                    if cat_r in ("start_button", "button"):
                        cand_t = _TrackedObject(
                            id="panel-btn", category=cat_r, categories=rec["categories"], prompts=rec["prompts"],
                            prompt_scores=rec["prompt_scores"], center=rec["center"], size=rec["size"], yaw=rec["yaw"],
                            top_z=rec["top_z"], bottom_z=rec["bottom_z"], interior_z=None, rim_z=None,
                            color=rec["color"], affordances=["pressable"], confidence=rec["confidence"],
                            uncertainty_m=rec["uncertainty_m"], last_seen=self.stamp, camera=cid, points=rec["points"],
                        )
                        if _inside_box(cand_t):
                            cand_btns.append(cand_t)
                    elif cat_r == "control_panel" and (best_panel is None or sc > best_panel[0]):
                        best_panel = (sc, rec)
                for cb in cand_btns:
                    in_pan = True
                    if best_panel is not None:
                        pr = best_panel[1]
                        in_pan = (
                            abs(float(cb.center[0]) - float(pr["center"][0])) <= 0.5 * float(pr["size"][0]) + 0.06
                            and abs(float(cb.center[1]) - float(pr["center"][1])) <= 0.5 * float(pr["size"][1]) + 0.06
                            and (float(pr["bottom_z"]) - 0.05) <= float(cb.center[2]) <= (float(pr["top_z"]) + 0.05)
                        )
                    rk = _btn_rank(cb, in_pan)
                    if best_btn is None or rk > best_btn[0]:
                        best_btn = (rk, cb)
                if best_btn is not None:
                    break
            if best_btn is not None:
                return self._select_front_point(best_btn[1], prefer_protrusion=False)
            if best_panel is not None:
                rec = best_panel[1]
                pz = min(max(float(rec["bottom_z"]) + 0.15 * max(float(rec["size"][2]), 0.08), self.spec.lift_min), self.spec.lift_max)
                return float(rec["center"][0]), float(rec["center"][1]), pz, nx, ny

        if is_panel:
            pz = min(max(float(obj.bottom_z) + 0.15 * max(float(obj.size[2]), 0.08), self.spec.lift_min), self.spec.lift_max)
            return hx, hy, pz, nx, ny
        panels = [c for c in self.objects.values() if c.id != obj.id and c.category == "control_panel" and _inside_box(c)]
        if panels:
            pan = max(panels, key=lambda c: c.confidence)
            phx, phy, _, pnx, pny = self._select_front_point(pan, prefer_protrusion=False)
            pz = min(max(float(pan.bottom_z) + 0.15 * max(float(pan.size[2]), 0.08), self.spec.lift_min), self.spec.lift_max)
            return phx, phy, pz, (nx if math.hypot(pnx, pny) < 1e-4 else pnx), (ny if math.hypot(pnx, pny) < 1e-4 else pny)
        return hx, hy, hz, nx, ny

    def _classify_open_posture(
        self, obj: _TrackedObject, hx: float, hy: float, hz: float, nx: float, ny: float
    ) -> tuple[bool, float, float, float]:
        """Choose linear drawer vs hinged arc pull and vertical vs horizontal finger pinch."""
        is_door = obj.category in _HINGED_DOOR_CATS
        is_linear = _is_drawer_cat(obj.category) and not is_door
        if obj.category == "drawer_handle" and float(obj.size[2]) > 1.25 * max(float(obj.size[0]), float(obj.size[1]), 0.01):
            is_linear = False
        if not self.fixed_base and self.spec.grid_arm is not None:
            pts = self._core_obb_points(obj)
            is_horiz_bar = False
            if is_linear:
                is_horiz_bar = True
            elif is_door and float(obj.size[2]) >= 0.30 and not _is_handle_cat(obj.category):
                # Tall hinged doors mount vertical handles unless the target handle is clearly near the top rail
                if pts is not None and len(pts) >= 6 and hz >= float(obj.top_z) - 0.12:
                    t_vec = np.array([-ny, nx], float)
                    tip_top = pts[(np.hypot(pts[:, 0] - hx, pts[:, 1] - hy) <= 0.09) & (np.abs(pts[:, 2] - hz) <= 0.07)]
                    if len(tip_top) >= 3 and float(np.ptp(tip_top[:, :2] @ t_vec)) > 1.35 * max(float(np.ptp(tip_top[:, 2])), 0.01):
                        is_horiz_bar = True
            elif pts is not None and len(pts) >= 6:
                proj = (pts[:, :2] - np.array([float(obj.center[0]), float(obj.center[1])])) @ np.array([nx, ny], float)
                p98 = float(np.percentile(proj, 98))
                tip = pts[
                    (proj >= p98 - 0.015)
                    & (np.hypot(pts[:, 0] - hx, pts[:, 1] - hy) <= 0.09)
                    & (np.abs(pts[:, 2] - hz) <= 0.09)
                ]
                if len(tip) < 3:
                    tip = pts[proj >= np.percentile(proj, 95)]
                if len(tip) >= 3:
                    t_vec = np.array([-ny, nx], float)
                    h_span = float(np.ptp((tip[:, :2]) @ t_vec))
                    v_span = float(np.ptp(tip[:, 2]))
                    if h_span > 1.35 * max(v_span, 0.01) and v_span < 0.08:
                        is_horiz_bar = True
            elif not is_door and float(max(obj.size[0], obj.size[1])) > 1.35 * max(float(obj.size[2]), 0.01) and float(obj.size[2]) < 0.08:
                is_horiz_bar = True
            if not is_horiz_bar and _is_handle_cat(obj.category) and float(obj.size[2]) < 0.08:
                with self._lock:
                    for par in self.objects.values():
                        if par.id == obj.id or not (_is_drawer_cat(par.category) and not _is_handle_cat(par.category)):
                            continue
                        if (
                            abs(hx - float(par.center[0])) <= 0.55 * float(par.size[0]) + 0.05
                            and abs(hy - float(par.center[1])) <= 0.55 * float(par.size[1]) + 0.08
                            and (float(par.top_z) - 0.25) <= hz <= (float(par.top_z) + 0.03)
                        ):
                            is_horiz_bar = True
                            break
            if is_horiz_bar and hz <= 0.92 and float(obj.size[2]) <= 0.24 and not _is_handle_cat(obj.category):
                is_linear = True
            if is_horiz_bar:
                return (not is_door), math.pi / 2.0, 0.0, -math.pi / 2.0
            wy_p, wp_p, wr_p = self._forward_poke_posture(hz)
            return False, wy_p, wp_p, wr_p
        wy_legacy = (math.pi / 2.0) if (is_linear and self.spec.wrist_yaw_max >= 1.5) else 0.0
        return is_linear, wy_legacy, 0.0, 0.0

    def _estimate_hinge_and_sign(
        self, obj: _TrackedObject, hx: float, hy: float, nx: float, ny: float
    ) -> tuple[float, float, float]:
        """Locate opposite-edge door hinge ``(hinge_x, hinge_y)`` and outward arc sign ``(+1/-1)``."""
        tx, ty = -ny, nx
        pts = self._core_obb_points(obj)
        twin_sep = getattr(self, "_twin_handle_seps", {}).get(obj.id)
        if pts is not None and len(pts) >= 6:
            t_coords = (pts[:, 0] - hx) * tx + (pts[:, 1] - hy) * ty
            lo, hi = float(np.percentile(t_coords, 3)), float(np.percentile(t_coords, 97))
            ctr_t_all = float((obj.center[0] - hx) * tx + (obj.center[1] - hy) * ty)
            if twin_sep is not None and abs(twin_sep) >= 0.04 and not (abs(ctr_t_all) >= 0.020 and twin_sep * ctr_t_all > 0.0):
                hinge_dir = -1.0 if twin_sep > 0.0 else 1.0
                span_ext = abs(lo) if hinge_dir < 0.0 else abs(hi)
                if (abs(lo) >= 0.15 and abs(hi) >= 0.15) or (hi - lo >= 0.50 and span_ext >= 0.44 and float(obj.size[2]) <= 0.90):
                    dt = hinge_dir * max(0.26, min(0.40, 0.5 * (hi - lo)))
                elif span_ext >= 0.22:
                    dt = hinge_dir * span_ext
                else:
                    dt = hinge_dir * max(0.28, min(0.40, float(max(obj.size[0], obj.size[1]))))
            else:
                ctr_t = float((obj.center[0] - hx) * tx + (obj.center[1] - hy) * ty)
                if abs(ctr_t) >= 0.020:
                    dt = (max(0.28, min(0.40, hi)) if ctr_t > 0.0 else -max(0.28, min(0.40, abs(lo))))
                elif abs(lo) >= 0.15 and abs(hi) >= 0.15:
                    med_t = float(np.median(t_coords))
                    if abs(med_t) >= 0.015:
                        dt = hi if med_t > 0.0 else lo
                    else:
                        dt = lo if abs(lo) >= abs(hi) else hi
                else:
                    dt = lo if abs(lo) >= abs(hi) else hi
                if (
                    float(obj.size[2]) <= 0.90
                    and abs(dt) >= 0.48
                    and abs(lo) >= 0.16
                    and abs(hi) >= 0.16
                ):
                    dt = math.copysign(max(0.26, min(0.40, 0.5 * (hi - lo))), dt)
                elif float(obj.size[2]) <= 0.90 and abs(dt) > 0.44:
                    # Single residential cabinet door leaf is rarely wider than ~0.44m; cap over-merged SAM spans
                    dt = math.copysign(0.40, dt)
            if float(obj.size[2]) <= 0.65 and float(obj.center[2]) >= 1.20:
                hi_cap = 0.26 if (twin_sep is not None) else 0.36
                if abs(dt) > hi_cap:
                    dt = math.copysign(hi_cap, dt)
        else:
            dt = -max(0.40, float(max(obj.size[0], obj.size[1])) * 0.85)
        min_dt = 0.20 if (twin_sep is not None and float(obj.center[2]) >= 1.20) else 0.25
        if abs(dt) < min_dt:
            dt = math.copysign(max(0.24 if twin_sep is not None else 0.40, float(max(obj.size[0], obj.size[1])) * 0.85), dt or -1.0)
        hinge_x = hx + tx * dt
        hinge_y = hy + ty * dt
        vx, vy = hx - hinge_x, hy - hinge_y
        # Tangent at phi=0 for R(phi) @ v is (-vy, vx); choose sign swinging outward toward +n
        arc_sgn = 1.0 if ((-vy) * nx + vx * ny) >= 0.0 else -1.0
        return hinge_x, hinge_y, arc_sgn

    def _drive_clear_to_face(
        self, obj: _TrackedObject, bx: float, by: float, byaw: float, nx: float, ny: float
    ) -> bool:
        """Navigate around thin protruding objects (e.g. open door) instead of colliding through them."""
        ox, oy = float(self.odometry["x"]), float(self.odometry["y"])
        if math.hypot(bx - ox, by - oy) <= 0.03 and abs(wrap_angle(byaw - self.odometry["yaw"])) <= 0.08:
            return True
        dx, dy = bx - ox, by - oy
        seg_l2 = dx * dx + dy * dy
        if seg_l2 > 0.04:
            cx, cy = float(obj.center[0]), float(obj.center[1])
            u = min(1.0, max(0.0, ((cx - ox) * dx + (cy - oy) * dy) / seg_l2))
            perp = math.hypot(ox + u * dx - cx, oy + u * dy - cy)
            if perp < 0.48:
                # Side-step onto the safe outer half-plane (offset along outward normal n) first
                off_dot = (ox - cx) * nx + (oy - cy) * ny
                if off_dot < 0.45:
                    wp_x = ox + (0.58 - off_dot) * nx
                    wp_y = oy + (0.58 - off_dot) * ny
                    self._drive_base(wp_x, wp_y, byaw, max_steps=70)
        return self._drive_base(bx, by, byaw, max_steps=100)

    def _grid_arm_max_reach(self, target_z: float, *, allow_pitch: bool = True) -> tuple[float, float]:
        """Return (max_reachable_r, best_wrist_pitch) from GridArm at target_z."""
        ga = self.spec.grid_arm
        if ga is None:
            return max(self.spec.reach_min, float(self.spec.reach_max) - 0.04), 0.0
        l_chk = min(max(float(target_z), self.spec.lift_min), self.spec.lift_max)
        pitches = [0.0]
        if allow_pitch and "pitch" in ga.axes:
            pitches = sorted({0.0, *(float(p) for p in ga.axes["pitch"] if float(p) >= 0.0)})
        best_r = 0.0
        best_p = 0.0
        for p in pitches:
            vr = [float(r) for r in ga.axes["reach"] if ga.reachable(l_chk, r, wrist_pitch=p)]
            if not vr:
                vr = [
                    float(r)
                    for l_ax in ga.axes["lift"]
                    if abs(float(l_ax) - l_chk) <= 0.06
                    for r in ga.axes["reach"]
                    if ga.reachable(float(l_ax), float(r), wrist_pitch=p)
                ]
            if vr and max(vr) > best_r + 1e-6:
                best_r = max(vr)
                best_p = p
        if best_r <= 0.0:
            return max(self.spec.reach_min, float(self.spec.reach_max) - 0.04), 0.0
        return best_r, best_p

    def _effective_reach_max(self, target_z: float | None = None, *, arm: str | None = None) -> float:
        """Effective planar base-to-target reach limit including tool_offset, lateral offset, and reach grid."""
        work_r_max = max(self.spec.reach_min, float(self.spec.reach_max) - 0.04)
        if self.spec.grid_arm is not None and target_z is not None:
            r_pitch0, _ = self._grid_arm_max_reach(float(target_z), allow_pitch=False)
            if not self.fixed_base:
                r_pitched, _ = self._grid_arm_max_reach(float(target_z), allow_pitch=True)
                work_r_max = max(min(work_r_max, r_pitch0), r_pitched)
            else:
                work_r_max = min(work_r_max, r_pitch0)
        r_eff = self._arm_tool_offset(arm) + work_r_max
        lat = self._arm_lateral(arm)
        if abs(float(lat)) > 1e-4:
            return math.hypot(r_eff, float(lat))
        return r_eff

    def _check_mobile_base_reach(
        self,
        job: _SkillJob,
        skill: str,
        tid: str | None,
        tx: float,
        ty: float,
        tz: float | None,
        drive_ok: bool,
        *,
        arm: str | None = None,
    ) -> bool:
        """Abort manipulation early if base stalled and target stays beyond arm reach + 0.12m slack."""
        if self.fixed_base or drive_ok:
            return True
        bx = float(self.odometry.get("x", 0.0))
        by = float(self.odometry.get("y", 0.0))
        dist_xy = float(math.hypot(float(tx) - bx, float(ty) - by))
        eff_max = float(self._effective_reach_max(tz, arm=arm))
        extra_slack = 0.35 if (self.is_dual_arm and not self.fixed_base) else 0.12
        if dist_xy <= eff_max + extra_slack:
            return True
        dist_r = round(dist_xy, 4)
        eff_r = round(eff_max, 4)
        tgt_lbl = f" on {tid}" if tid else ""
        job.state = "failed"
        job.message = (
            f"{skill} failed{tgt_lbl}: mobile base stalled and target remains out of arm reach "
            f"(base_stalled=True, base_to_target_m={dist_r:.3f}m, arm_reach_max_m={eff_r:.3f}m)"
        )
        job.postcondition = {
            "target": tid,
            "base_stalled": True,
            "base_to_target_m": dist_r,
            "arm_reach_max_m": eff_r,
            "holding": self._arm_holding_check(None, arm),
            **({"arm": arm} if self.is_dual_arm and arm else {}),
        }
        return False

    # ------------------------------------------------------------------ skill workflows
    def _safe_post_motion_reobserve(self, *, run_vlm: bool = False) -> float | None:
        """Re-observe live sensors after a motion skill, letting _EpisodeEnded and _SkillAborted propagate cleanly."""
        if not callable(getattr(self.link, "sensors", None)):
            return None
        try:
            obs = self._refresh_perception(run_crops=False, run_vlm=run_vlm)
            return float(obs.get("t", self.stamp))
        except (_EpisodeEnded, _SkillAborted, _SkillBudgetExceeded):
            raise
        except Exception:
            return None

    def _plan_pick_waypoints(
        self, tx: float, ty: float, gz: float, top_z: float, *, arm: str | None = None
    ) -> tuple[float, float, tuple[float, float, float], tuple[float, float, float]]:
        """Compute reachable approach and clear post-grasp carry waypoints for ``pick``."""
        short_h_plan = self._episode_horizon() is not None and self._episode_horizon() <= 120
        approach_z = _cap_lift(max(top_z + (0.045 if short_h_plan else 0.08), gz + (0.04 if short_h_plan else 0.06)), self.spec)
        if approach_z < gz + 0.02 and self.spec.lift_max > gz + 0.02:
            approach_z = min(self.spec.lift_max, gz + 0.03)
        if not self.fixed_base and gz >= 1.20:
            # Elevated shelf / upper cabinet interior: keep vertical clearance tight to avoid upper ceiling collision
            approach_z = _cap_lift(min(approach_z, max(top_z + 0.045, gz + 0.035)), self.spec)
            carry_z = _cap_lift(max(approach_z, top_z + 0.055, gz + 0.05), self.spec)
        elif short_h_plan:
            carry_z = _cap_lift(max(approach_z, top_z + 0.08, gz + 0.09), self.spec)
        elif not self.fixed_base and self.spec.lift_max - gz >= 0.16:
            carry_z = min(self.spec.lift_max, max(approach_z, top_z + 0.14, gz + 0.16))
        else:
            carry_z = _cap_lift(max(approach_z, gz + 0.10), self.spec)
        _, r_pick, _ = self._target_to_planar(tx, ty, gz, arm=arm)
        dual_tcp = self.is_dual_arm and self._dual_arm_cmd_mode == "tcp"
        if not self.fixed_base and not self.is_dual_arm and self.spec.grid_arm is not None and not self.spec.grid_arm.reachable(gz, r_pick, wrist_pitch=0.0):
            r_pmax, _ = self._grid_arm_max_reach(gz, allow_pitch=True)
            if r_pick <= r_pmax + (0.15 if short_h_plan else 0.02):
                app_z_c = min(max(approach_z, self.spec.lift_min), self.spec.lift_max)
                cry_z_c = min(max(carry_z, self.spec.lift_min), self.spec.lift_max)
                return approach_z, carry_z, (float(tx), float(ty), app_z_c), (float(tx), float(ty), cry_z_c)
        app_reach_ok = self.spec.grid_arm is None or dual_tcp or self.spec.grid_arm.reachable(approach_z, r_pick)
        cry_reach_ok = self.spec.grid_arm is None or dual_tcp or self.spec.grid_arm.reachable(carry_z, r_pick)
        app_tgt_z = approach_z if app_reach_ok else min(approach_z, gz + 0.040)
        if cry_reach_ok or not self.fixed_base:
            cry_tgt_z = carry_z
        else:
            cry_tgt_z = min(carry_z, gz + 0.070)
        app_xyz = self._reachable_lift_target(
            tx, ty, app_tgt_z,
            min_lift=(approach_z - 0.01) if app_reach_ok else (gz + 0.015),
            prefer_lift_weight=1.5,
            arm=arm,
        )
        cry_xyz = self._reachable_lift_target(
            tx, ty, cry_tgt_z,
            min_lift=(carry_z - 0.01) if cry_reach_ok else (gz + 0.045),
            prefer_lift_weight=1.5,
            arm=arm,
        )
        return approach_z, carry_z, app_xyz, cry_xyz

    def _execute_bimanual_handover(
        self,
        job: _SkillJob,
        tid: str,
        src_arm: str,
        dst_arm: str,
        before_pos: np.ndarray,
    ) -> None:
        """Transfer a held object from ``src_arm`` to ``dst_arm`` with coordinated grasp-then-release."""
        src_arm = self._canon_arm(src_arm)
        dst_arm = self._canon_arm(dst_arm)
        hdr0 = self._read_proprio()
        src_tcp = self._tcp_map_pos(hdr0, arm=src_arm)
        dst_tcp = self._tcp_map_pos(hdr0, arm=dst_arm)

        # Inter-arm unit axis y_dir pointing from donor base toward receiver base in world XY
        ml = self._arm_mount("left")
        mr = self._arm_mount("right")
        m_src = self._arm_mount(src_arm)
        m_dst = self._arm_mount(dst_arm)
        odom_h = self.odometry
        byaw_h = float(odom_h.get("yaw", 0.0))
        c_b, s_b = math.cos(byaw_h), math.sin(byaw_h)
        dlx, dly = float(m_dst[0] - m_src[0]), float(m_dst[1] - m_src[1])
        yd_x = c_b * dlx - s_b * dly
        yd_y = s_b * dlx + c_b * dly
        yd_norm = math.hypot(yd_x, yd_y)
        if yd_norm < 1e-4:
            yd_x = float(dst_tcp[0] - src_tcp[0])
            yd_y = float(dst_tcp[1] - src_tcp[1])
            yd_norm = math.hypot(yd_x, yd_y)
        y_dir_x, y_dir_y = (yd_x / yd_norm, yd_y / yd_norm) if yd_norm >= 1e-4 else (0.0, 1.0)

        # Always bring donor arm to a jointly reachable workspace midline pose, offset 0.015m toward donor's side
        half_sep = 0.5 * math.hypot(float(ml[0] - mr[0]), float(ml[1] - mr[1]))
        opposing_mounts = half_sep >= 0.35
        if opposing_mounts:
            # Opposing wide-mount bimanual arms face each other across y_dir: keep midline near mount-axis plane
            # so grippers meet face-to-face with orthogonal jaw roll instead of colliding side-by-side far forward.
            src_lx = c_b * (float(src_tcp[0]) - float(odom_h.get("x", 0.0))) + s_b * (float(src_tcp[1]) - float(odom_h.get("y", 0.0)))
            mid_fwd = min(0.10, max(0.02, src_lx - 0.5 * (ml[0] + mr[0])))
        else:
            mid_fwd = min(0.30, max(0.18, 0.45 * float(self.spec.reach_max)))
        mid_lx = 0.5 * (ml[0] + mr[0]) + mid_fwd
        mid_ly = 0.5 * (ml[1] + mr[1])
        mid_x = float(odom_h.get("x", 0.0)) + c_b * mid_lx - s_b * mid_ly
        mid_y = float(odom_h.get("y", 0.0)) + s_b * mid_lx + c_b * mid_ly
        mx = mid_x - y_dir_x * 0.015
        my = mid_y - y_dir_y * 0.015
        stage_z_floor = self.spec.lift_min + (0.20 if self.spec.lift_min < 0.10 else 0.12)
        mz = min(max(max(float(src_tcp[2]), stage_z_floor), self.spec.lift_min), self.spec.lift_max)
        mx, my = self._clamp_xy_to_reach(mx, my, arm=src_arm)
        mx, my = self._clamp_xy_to_reach(mx, my, arm=dst_arm)
        if opposing_mounts and self._dual_arm_cmd_mode == "tcp":
            wy_src = wrap_angle(math.atan2(y_dir_y, y_dir_x) - byaw_h)
            wr_src = 0.0
            wy_dst = wrap_angle(math.atan2(-y_dir_y, -y_dir_x) - byaw_h)
            wr_dst = -math.pi / 2.0
            tgt_off_y = 0.0
        else:
            wy_src = 0.0
            wr_src = 0.0
            wy_dst = 0.0
            wr_dst = 0.0
            tgt_off_y = 0.018
        if (
            math.hypot(float(src_tcp[0]) - mx, float(src_tcp[1]) - my) > 0.015
            or abs(float(src_tcp[2]) - mz) > 0.015
            or opposing_mounts
        ):
            job.log.append(f"handover: bring [{src_arm}] holding {tid} to midline ({mx:.3f}, {my:.3f}, {mz:.3f})")
            self._move_world_xyz(
                mx, my, mz, wrist_yaw=wy_src, wrist_roll=wr_src,
                tol=0.022, allow_base_drive=False, step_m=0.08 if opposing_mounts else 0.16, arm=src_arm,
            )
            hdr_mid = self._read_proprio()
            src_tcp = self._tcp_map_pos(hdr_mid, arm=src_arm)
            grip_src_mid = self._extract_side_gripper(hdr_mid, src_arm)
            if grip_src_mid is not None and grip_src_mid.get("holding") is False:
                with self._lock:
                    self._set_arm_held(src_arm, None, None)
                    if src_arm in self.gripper_states:
                        self.gripper_states[src_arm]["holding"] = False
                job.state = "failed"
                job.message = (
                    f"bimanual handover of {tid} from {src_arm} to {dst_arm} failed: "
                    f"donor arm dropped object during midline transit (donor_retained=False)"
                )
                job.postcondition = {
                    "held": None,
                    "holding": False,
                    "donorRetained": False,
                    "handover": True,
                    "handoverFrom": src_arm,
                    "arm": dst_arm,
                }
                return

        hx, hy = float(src_tcp[0]), float(src_tcp[1])
        hz = min(max(float(src_tcp[2]), self.spec.lift_min), self.spec.lift_max)
        # Non-colliding standoff (+0.09m) and grasp offset along y_dir from donor TCP
        pre_x, pre_y = self._clamp_xy_to_reach(hx + y_dir_x * 0.09, hy + y_dir_y * 0.09, arm=dst_arm)
        tgt_x, tgt_y = self._clamp_xy_to_reach(hx + y_dir_x * tgt_off_y, hy + y_dir_y * tgt_off_y, arm=dst_arm)
        job.log.append(
            f"bimanual handover {tid}: [{src_arm}] -> [{dst_arm}] at ({tgt_x:.3f}, {tgt_y:.3f}, {hz:.3f})"
        )

        # 1) Open receiving gripper, approach from standoff (+0.09m) to target pose on held object
        self._set_gripper("open", arm=dst_arm)
        self._move_world_xyz(
            pre_x, pre_y, hz, wrist_yaw=wy_dst, wrist_roll=wr_dst,
            tol=0.022, allow_base_drive=False, step_m=0.18, arm=dst_arm,
        )
        self._move_world_xyz(
            tgt_x, tgt_y, hz, wrist_yaw=wy_dst, wrist_roll=wr_dst,
            tol=0.008 if opposing_mounts else 0.015, allow_base_drive=False, step_m=0.08 if opposing_mounts else 0.10, arm=dst_arm,
        )

        # 2) Close receiving gripper firmly, hold 6 settle ticks, and verify receiver possession BEFORE opening donor
        grip_dst = self._set_gripper("close", arm=dst_arm)
        prev_dwell = self._in_planned_dwell
        self._in_planned_dwell = True
        try:
            for _ in range(6):
                self._step_clock(0.04)
        finally:
            self._in_planned_dwell = prev_dwell
        hdr_pre_rel = self._read_proprio()
        grip_pre_rel = self._extract_side_gripper(hdr_pre_rel, dst_arm) or grip_dst
        holding_dst_pre = bool(
            self._arm_holding_check(grip_pre_rel, dst_arm)
            or grip_pre_rel.get("holding") is True
            or grip_dst.get("holding") is True
        )
        if not holding_dst_pre and opposing_mounts:
            # Retry once 1.4cm deeper toward donor along -y_dir in case donor grasped off-center
            self._set_gripper("open", arm=dst_arm)
            retry_x, retry_y = self._clamp_xy_to_reach(tgt_x - y_dir_x * 0.014, tgt_y - y_dir_y * 0.014, arm=dst_arm)
            retry_z = min(max(hz - 0.004, self.spec.lift_min), self.spec.lift_max)
            job.log.append(
                f"bimanual handover {tid}: receiver missed initial pinch, retrying deeper at ({retry_x:.3f}, {retry_y:.3f}, {retry_z:.3f})"
            )
            self._move_world_xyz(
                retry_x, retry_y, retry_z, wrist_yaw=wy_dst, wrist_roll=wr_dst,
                tol=0.008, allow_base_drive=False, step_m=0.06, arm=dst_arm,
            )
            grip_dst = self._set_gripper("close", arm=dst_arm)
            prev_dwell = self._in_planned_dwell
            self._in_planned_dwell = True
            try:
                for _ in range(6):
                    self._step_clock(0.04)
            finally:
                self._in_planned_dwell = prev_dwell
            hdr_pre_rel = self._read_proprio()
            grip_pre_rel = self._extract_side_gripper(hdr_pre_rel, dst_arm) or grip_dst
            holding_dst_pre = bool(
                self._arm_holding_check(grip_pre_rel, dst_arm)
                or grip_pre_rel.get("holding") is True
                or grip_dst.get("holding") is True
            )
            if holding_dst_pre:
                tgt_x, tgt_y, hz = retry_x, retry_y, retry_z
        if not holding_dst_pre:
            self._set_gripper("open", arm=dst_arm)
            self._move_world_xyz(
                pre_x, pre_y, hz, wrist_yaw=wy_dst, wrist_roll=wr_dst,
                tol=0.024, allow_base_drive=False, step_m=0.16, arm=dst_arm,
            )
            with self._lock:
                after_arr = self.objects[tid].center.copy() if tid in self.objects else self._tcp_map_pos(arm=src_arm)
            lifted_dz = round(float(after_arr[2] - before_pos[2]), 4)
            after_pos = [round(float(v), 4) for v in after_arr]
            job.state = "failed"
            job.message = (
                f"bimanual handover of {tid} from {src_arm} to {dst_arm} aborted before donor release: "
                f"receiving gripper did not establish grasp (holding=False, donor_retained=True)"
            )
            job.postcondition = {
                "held": tid,
                "holding": False,
                "donorRetained": True,
                "handover": True,
                "handoverFrom": src_arm,
                "arm": dst_arm,
                "lifted_dz_m": lifted_dz,
                "target_pos_after": after_pos,
            }
            return

        # 3) Open source gripper and retract source arm cleanly away along -y_dir by 0.08m
        self._set_gripper("open", arm=src_arm)
        self._step_clock(0.05)
        ret_x, ret_y = self._clamp_xy_to_reach(hx - y_dir_x * 0.08, hy - y_dir_y * 0.08, arm=src_arm)
        ret_z = min(self.spec.lift_max, hz + 0.04)
        self._move_world_xyz(
            ret_x, ret_y, ret_z, wrist_yaw=wy_src, wrist_roll=wr_src,
            tol=0.024, allow_base_drive=False, step_m=0.14, arm=src_arm,
        )

        # 4) Lift receiving arm by +0.05m and verify actual physical holding after donor retract
        lift_z = min(self.spec.lift_max, hz + 0.05)
        if lift_z > hz + 0.005:
            self._move_world_xyz(
                tgt_x, tgt_y, lift_z, wrist_yaw=wy_dst, wrist_roll=wr_dst,
                tol=0.022, allow_base_drive=False, step_m=0.12, arm=dst_arm,
            )
        self._step_clock(0.05)
        hdr_after = self._read_proprio()
        grip_after = self._extract_side_gripper(hdr_after, dst_arm)
        if grip_after is None:
            holding_dst = bool(self._arm_holding_check(None, dst_arm))
        elif grip_after.get("holding") is False:
            holding_dst = False
        else:
            holding_dst = bool(self._arm_holding_check(grip_after, dst_arm) or grip_after.get("holding") is True)

        with self._lock:
            self._set_arm_held(src_arm, None, None)
            if src_arm in self.gripper_states:
                self.gripper_states[src_arm]["holding"] = False
                self.gripper_states[src_arm]["state"] = "open"
            if holding_dst:
                self._set_arm_held(dst_arm, tid, None)
                if dst_arm in self.gripper_states:
                    self.gripper_states[dst_arm]["holding"] = True
                    self.gripper_states[dst_arm]["state"] = "closed"
                if tid in self.objects:
                    obj_cur = self.objects[tid]
                    new_c = self._tcp_map_pos(hdr_after, arm=dst_arm)
                    delta_p = new_c - obj_cur.center
                    obj_cur.center = new_c
                    obj_cur.top_z += float(delta_p[2])
                    obj_cur.bottom_z += float(delta_p[2])
                    if obj_cur.rim_z is not None:
                        obj_cur.rim_z += float(delta_p[2])
                    if obj_cur.interior_z is not None:
                        obj_cur.interior_z += float(delta_p[2])
                    if obj_cur.points is not None and len(obj_cur.points) > 0:
                        obj_cur.points = obj_cur.points + delta_p
                    obj_cur.on = None
            self.version += 1

        self._safe_post_motion_reobserve(run_vlm=False)
        with self._lock:
            after_arr = self.objects[tid].center.copy() if tid in self.objects else self._tcp_map_pos(arm=dst_arm)
        lifted_dz = round(float(after_arr[2] - before_pos[2]), 4)
        after_pos = [round(float(v), 4) for v in after_arr]
        if holding_dst:
            job.state = "succeeded"
            job.message = (
                f"handed over {tid} from {src_arm} to {dst_arm} "
                f"(holding=True, lifted_dz_m={lifted_dz:.3f}m, target_pos_after={after_pos})"
            )
            job.postcondition = {
                "held": tid,
                "holding": True,
                "handover": True,
                "handoverFrom": src_arm,
                "arm": dst_arm,
                "lifted_dz_m": lifted_dz,
                "target_pos_after": after_pos,
            }
        else:
            self._set_gripper("open", arm=dst_arm)
            job.state = "failed"
            job.message = (
                f"bimanual handover of {tid} from {src_arm} to {dst_arm} failed: receiving gripper empty "
                f"(holding=False, target_pos_after={after_pos})"
            )
            job.postcondition = {
                "held": None,
                "holding": False,
                "handover": True,
                "handoverFrom": src_arm,
                "arm": dst_arm,
                "lifted_dz_m": lifted_dz,
                "target_pos_after": after_pos,
            }

    def _execute_pick(self, job: _SkillJob, plan: dict) -> None:
        tid = plan["target"]
        with self._lock:
            obj = self.objects.get(tid)
            if obj is None:
                raise RuntimeError(f"target {tid} vanished before execution")
            parent = self.objects.get(obj.on) if obj.on else None
            if parent is not None and (parent.category.startswith("closed_") or parent.category == "closed"):
                job.state = "failed"
                job.message = f"enclosure front {parent.id} is closed"
                job.postcondition = {"enclosure_closed": True, "front_track_id": parent.id, "requires_reobserve": True}
                return
            is_fixed_lever = self._is_lever_like_control(obj) and "graspable" not in (obj.affordances or ())
            if _is_pure_pressable_obj(obj) or is_fixed_lever:
                job.log.append(f"routing pick on non-graspable control {tid} -> press/lever actuation")
                self._execute_press(job, "press", plan)
                if isinstance(job.postcondition, dict):
                    job.postcondition["routed_from_pick"] = True
                    job.postcondition["recommended_skill"] = "turn_on/turn_off/press"
                return
            arm: str | None = (
                self._select_arm_for_target(obj.center, requested_arm=plan.get("arm", "auto"), action="pick")
                if self.is_dual_arm
                else None
            )
            if arm is not None:
                self.active_arm = arm
            handover_from = plan.get("handoverFrom") or self._detect_bimanual_handover_source(tid, arm)
            before_pos = obj.center.copy()
            obj_cx, obj_cy = float(obj.center[0]), float(obj.center[1])
            tx, ty, gz, wy, is_rim = self._select_grasp_pose(obj, arm=arm)
            top_z = float(obj.top_z)

        if handover_from is not None and arm is not None and handover_from != arm:
            self._execute_bimanual_handover(job, tid, str(handover_from), arm, before_pos)
            return

        # Quick fresh look at target (zero clock drift) to refine XY/Z/rim if slightly shifted
        if callable(getattr(self.link, "sensors", None)) and (self.stamp - float(obj.last_seen)) > 2.5:
            try:
                self._refresh_perception(run_crops=False, run_vlm=False)
                with self._lock:
                    if tid in self.objects:
                        fresh = self.objects[tid]
                        if np.linalg.norm(fresh.center[:2] - np.array([obj_cx, obj_cy])) <= 0.15:
                            obj_cx, obj_cy = float(fresh.center[0]), float(fresh.center[1])
                            tx, ty, gz, wy, is_rim = self._select_grasp_pose(fresh, arm=arm)
                            top_z = float(fresh.top_z)
            except (_EpisodeEnded, _SkillAborted):
                raise
            except Exception:
                pass

        self._recent_placed = None
        short_h_pick = not self.is_dual_arm and self._episode_horizon() is not None and self._episode_horizon() <= 120
        skip_base_for_pitched = False
        if not self.fixed_base and short_h_pick and self.spec.grid_arm is not None:
            _, r_cur_now, _ = self._target_to_planar(tx, ty, gz, arm=arm)
            r_pmax_now, _ = self._grid_arm_max_reach(gz, allow_pitch=True)
            ang_to_pk = abs(wrap_angle(math.atan2(ty - self.odometry["y"], tx - self.odometry["x"]) - float(self.odometry.get("yaw", 0.0))))
            if r_cur_now <= r_pmax_now + 0.005 or (ang_to_pk <= 0.75 and r_cur_now <= r_pmax_now + 0.15):
                skip_base_for_pitched = True
                if r_cur_now > r_pmax_now - 0.06 and ang_to_pk <= 0.35:
                    # Quick 3-tick straight-ahead nudge flush to table edge before arm approach so Attempt 1 reaches cleanly
                    yaw_n = float(self.odometry.get("yaw", 0.0))
                    bx_n = float(self.odometry.get("x", 0.0)) + math.cos(yaw_n) * 0.055
                    by_n = float(self.odometry.get("y", 0.0)) + math.sin(yaw_n) * 0.055
                    self._send_cmd({"base": [round(bx_n, 4), round(by_n, 4), round(yaw_n, 4)]})
                    for _ in range(3):
                        self._step_clock(0.05)
                    self._read_proprio()
        if not self.fixed_base and not self.is_dual_arm and not skip_base_for_pitched and gz >= 1.20 and self.spec.grid_arm is not None:
            # Do not back away from a counter when an elevated upper-cabinet target is already within reachable arm range
            _, r_elev_now, _ = self._target_to_planar(tx, ty, gz, arm=arm)
            r_elev_max, _ = self._grid_arm_max_reach(gz, allow_pitch=True)
            yaw_e = float(self.odometry.get("yaw", 0.0))
            dx_e, dy_e = tx - float(self.odometry.get("x", 0.0)), ty - float(self.odometry.get("y", 0.0))
            lat_e = abs(-math.sin(yaw_e) * dx_e + math.cos(yaw_e) * dy_e)
            ang_e = abs(wrap_angle(math.atan2(dy_e, dx_e) - yaw_e))
            if self.spec.reach_min + 0.08 <= r_elev_now <= r_elev_max - 0.015 and ang_e <= 0.35 and lat_e <= 0.16:
                skip_base_for_pitched = True
        if not self.fixed_base and not skip_base_for_pitched:
            bx, by, byaw = self._compute_stand_base(tx, ty, target_z=gz, arm=arm)
            drive_d = math.hypot(bx - self.odometry["x"], by - self.odometry["y"])
            drive_ok = True
            if drive_d > 0.03:
                drive_ok = self._drive_base(bx, by, byaw)
                if not self._check_mobile_base_reach(job, "pick", tid, tx, ty, gz, drive_ok, arm=arm):
                    return
                if drive_d > 0.15 and callable(getattr(self.link, "sensors", None)):
                    self._safe_post_motion_reobserve(run_vlm=False)
                with self._lock:
                    if tid in self.objects:
                        fresh = self.objects[tid]
                        if np.linalg.norm(fresh.center[:2] - np.array([obj_cx, obj_cy])) <= 0.15:
                            obj_cx, obj_cy = float(fresh.center[0]), float(fresh.center[1])
                            tx, ty, gz, wy, is_rim = self._select_grasp_pose(fresh, arm=arm)
                            top_z = float(fresh.top_z)
            self._align_base_lateral(tx, ty, arm=arm)
            _, r_chk, _ = self._target_to_planar(tx, ty, gz, arm=arm)
            r_chk_lim = min(self.spec.reach_max - 0.015, self._effective_reach_max(gz, arm=arm) - 0.025) if gz >= 1.20 else (self.spec.reach_max - 0.015)
            if r_chk > r_chk_lim and not (short_h_pick and not drive_ok):
                bx2, by2, byaw2 = self._compute_stand_base(tx, ty, target_z=gz, prefer_standoff=False, arm=arm)
                if math.hypot(bx2 - self.odometry["x"], by2 - self.odometry["y"]) > 0.03:
                    drive_ok2 = self._drive_base(bx2, by2, byaw2)
                    if not self._check_mobile_base_reach(job, "pick", tid, tx, ty, gz, drive_ok2, arm=arm):
                        return
                    self._align_base_lateral(tx, ty, arm=arm)

        approach_z, carry_z, (app_x, app_y, app_z), (cry_x, cry_y, cry_z) = self._plan_pick_waypoints(
            tx, ty, gz, top_z, arm=arm
        )

        pick_wp = 0.0
        pick_wr = 0.0
        if not self.fixed_base and not self.is_dual_arm and self.spec.grid_arm is not None:
            _, r_final, _ = self._target_to_planar(tx, ty, gz, arm=arm)
            if not self.spec.grid_arm.reachable(gz, r_final, wrist_pitch=0.0):
                r_pmax_f, auto_p_f = self._grid_arm_max_reach(gz, allow_pitch=True)
                if short_h_pick and r_final > r_pmax_f - 0.04:
                    pick_wp = min(1.28, auto_p_f)
                else:
                    for cand_p in sorted(float(p) for p in self.spec.grid_arm.axes["pitch"] if float(p) > 0.0):
                        if self.spec.grid_arm.reachable(gz, min(r_final, r_pmax_f), wrist_pitch=cand_p):
                            pick_wp = min(1.28, cand_p)
                            break
                    else:
                        pick_wp = min(1.28, auto_p_f)
            elif gz >= 1.20 and not is_rim:
                pick_wp = 0.65
        if self.is_dual_arm and arm is not None and self._dual_arm_cmd_mode == "tcp" and not is_rim:
            ml_p = self._arm_mount("left")
            mr_p = self._arm_mount("right")
            if 0.5 * math.hypot(float(ml_p[0] - mr_p[0]), float(ml_p[1] - mr_p[1])) >= 0.35:
                m_arm = self._arm_mount(arm)
                m_oth = self._arm_mount("right" if arm == "left" else "left")
                odom_p = self.odometry
                byaw_p = float(odom_p.get("yaw", 0.0))
                in_lx, in_ly = float(m_oth[0] - m_arm[0]), float(m_oth[1] - m_arm[1])
                c_p, s_p = math.cos(byaw_p), math.sin(byaw_p)
                in_wx = c_p * in_lx - s_p * in_ly
                in_wy = s_p * in_lx + c_p * in_ly
                if math.hypot(in_wx, in_wy) >= 1e-4:
                    inward_wy = wrap_angle(math.atan2(in_wy, in_wx) - byaw_p)
                    wy = inward_wy
                    with self._lock:
                        el_obj = self.objects.get(tid)
                    if el_obj is not None:
                        el_long = max(float(el_obj.size[0]), float(el_obj.size[1]))
                        el_short = min(float(el_obj.size[0]), float(el_obj.size[1]))
                        el_h = float(el_obj.size[2])
                        if el_long >= 0.075 and el_short <= 0.045 and el_long >= 1.8 * max(el_short, 0.01):
                            # Align wrist yaw with elongated peg's long axis so opposing jaws straddle the thin cross-section
                            cand_a = wrap_angle(float(el_obj.yaw) - byaw_p)
                            cand_b = wrap_angle(float(el_obj.yaw) + math.pi - byaw_p)
                            wy = cand_a if abs(wrap_angle(cand_a - inward_wy)) <= abs(wrap_angle(cand_b - inward_wy)) else cand_b
                        if el_short <= 0.048 and el_h <= 0.035 and el_long >= 1.8 * max(el_short, 0.01):
                            # Shallow -45 deg pitch keeps pointed jaw tips clear of the table and preserves horizontal
                            # object orientation (wr=0.0) for coaxial bimanual mating without wrist-flip disturbance.
                            pick_wp = -math.radians(45.0)
                            pick_wr = 0.0
                        else:
                            pick_wp = -math.radians(78.0)
                            pick_wr = math.pi
                    else:
                        pick_wp = -math.radians(78.0)
                        pick_wr = math.pi

        job.log.append(
            f"open gripper{f' [{arm}]' if arm else ''} & {'rim-' if is_rim else ''}approach {tid} at "
            f"({app_x:.3f}, {app_y:.3f}, {app_z:.3f}) wy={wy:.2f}"
        )
        short_h_arm = not self.is_dual_arm and self._episode_horizon() is not None and self._episode_horizon() <= 120
        elev_shelf_app = bool(gz >= 1.20 and not short_h_arm and not self.is_dual_arm)
        if elev_shelf_app:
            app_z = min(app_z, 1.495)
            cry_z = min(cry_z, 1.495)
        self._set_gripper("open", arm=arm)
        # If target was only seen at t=0 before physics settled on zero-floor tabletops, refresh its settled pose BEFORE moving arm over it
        if self.is_dual_arm and self.spec.lift_min <= 0.01 and callable(getattr(self.link, "sensors", None)):
            with self._lock:
                pre_settle = self.objects.get(tid)
                need_settle_obs = pre_settle is not None and float(pre_settle.last_seen) <= 0.01
            if need_settle_obs:
                try:
                    if self.stamp <= 0.05:
                        self._step_clock(0.10)
                    self._refresh_perception(run_crops=False, run_vlm=False)
                    with self._lock:
                        fresh_s = self.objects.get(tid)
                        # If gravity drop > match-gate spawned a new ID directly beneath tid, adopt its settled Z
                        if fresh_s is not None and float(fresh_s.last_seen) <= 0.01:
                            drop_cand = None
                            for o_d in self.objects.values():
                                if o_d.id == tid or float(o_d.last_seen) <= 0.05:
                                    continue
                                if (
                                    math.hypot(float(o_d.center[0]) - obj_cx, float(o_d.center[1]) - obj_cy) <= 0.04
                                    and float(o_d.center[2]) < float(fresh_s.center[2]) - 0.015
                                ):
                                    if drop_cand is None or float(o_d.center[2]) < float(drop_cand.center[2]):
                                        drop_cand = o_d
                            if drop_cand is not None:
                                fresh_s.center = drop_cand.center.copy()
                                fresh_s.top_z = float(drop_cand.top_z)
                                fresh_s.bottom_z = float(drop_cand.bottom_z)
                                fresh_s.points = drop_cand.points
                                fresh_s.last_seen = float(drop_cand.last_seen)
                        if fresh_s is not None and np.linalg.norm(fresh_s.center[:2] - np.array([obj_cx, obj_cy])) <= 0.10:
                            obj_cx, obj_cy = float(fresh_s.center[0]), float(fresh_s.center[1])
                            tx, ty, gz, _, is_rim = self._select_grasp_pose(fresh_s, arm=arm)
                            top_z = float(fresh_s.top_z)
                            approach_z, carry_z, (app_x, app_y, app_z), (cry_x, cry_y, cry_z) = self._plan_pick_waypoints(
                                tx, ty, gz, top_z, arm=arm
                            )
                except (_EpisodeEnded, _SkillAborted):
                    raise
                except Exception:
                    pass
        if elev_shelf_app and not self.fixed_base and not is_rim:
            # Horizontal front-entry standoff in front of upper-cabinet shelf to clear cabinet ceiling
            byaw_app = float(self.odometry.get("yaw", 0.0))
            pre_ax = tx - 0.14 * math.cos(byaw_app)
            pre_ay = ty - 0.14 * math.sin(byaw_app)
            pre_az = min(max(gz + 0.015, self.spec.lift_min), min(self.spec.lift_max, 1.495))
            self._move_world_xyz(
                pre_ax, pre_ay, pre_az, wrist_yaw=wy, wrist_pitch=pick_wp, wrist_roll=pick_wr,
                tol=0.022, allow_base_drive=False, step_m=0.22,
                max_steps_per_wp=10, arm=arm,
            )
        else:
            self._move_world_xyz(
                app_x, app_y, app_z, wrist_yaw=wy, wrist_pitch=pick_wp, wrist_roll=pick_wr,
                tol=(0.055 if short_h_arm else 0.020), allow_base_drive=False, step_m=(0.50 if short_h_arm else 0.22),
                max_steps_per_wp=(4 if short_h_arm else (10 if elev_shelf_app else 35)), arm=arm,
            )

        # Pre-descend wrist camera re-centering for small/thin/clipped graspables before lowering arm
        wrist_cam = None
        if arm is not None:
            wrist_cam = next(
                (cid for cid in self._cameras if arm in cid.lower() and any(tok in cid.lower() for tok in ("hand", "wrist", "grip"))),
                None,
            )
        if wrist_cam is None:
            wrist_cam = next((cid for cid in self._cameras if any(tok in cid.lower() for tok in ("hand", "wrist", "grip"))), None)
        with self._lock:
            pre_obj = self.objects.get(tid)
        need_recenter = False
        orig_min_xy = 0.0
        orig_max_xy = 0.0
        orig_clipped = False
        if not is_rim and not short_h_arm and wrist_cam is not None and pre_obj is not None and self._sam_client() is not None and callable(getattr(self.link, "rgbd", None)):
            orig_min_xy = min(float(pre_obj.size[0]), float(pre_obj.size[1]))
            orig_max_xy = max(float(pre_obj.size[0]), float(pre_obj.size[1]))
            for cid_b, (bx0, by0, bx1, by1) in pre_obj.cam_bboxes.items():
                rgbd_b = self._last_rgbd.get(cid_b)
                if rgbd_b is not None:
                    bh_b, bw_b = int(rgbd_b["rgb"].shape[0]), int(rgbd_b["rgb"].shape[1])
                    if bx0 <= 2 or by0 <= 2 or bx1 >= bw_b - 2 or by1 >= bh_b - 2:
                        orig_clipped = True
                        break
            if orig_min_xy < 0.042 or orig_clipped or orig_max_xy <= 0.12:
                need_recenter = True
        if need_recenter and wrist_cam is not None and pre_obj is not None:
            try:
                raw_blob = self.link.rgbd(wrist_cam)
                rgbd_w = decode_rgbd(raw_blob)
                hdr_w = rgbd_w.get("header") or self._read_proprio()
                self._ingest_header(hdr_w)
                cam_pose_w = self._camera_pose(wrist_cam, joints=hdr_w.get("joints"), odometry=hdr_w.get("odometry"))
                self_boxes_w = self._body_boxes(joints=hdr_w.get("joints"), odometry=hdr_w.get("odometry"))
                prompts_w = list(dict.fromkeys([
                    *(str(p) for p in pre_obj.prompts if str(p).strip()),
                    pre_obj.category.replace("_", " "),
                    "can", "bottle", "box", "jar", "cup",
                ]))[:8]
                vocab_w = {p: _prompt_to_category(p) for p in prompts_w}
                dets_w = self._run_sam3_chunked(rgbd_w["rgb"], prompts_w, 0.20)
                merged_w = self._merge_camera_detections(dets_w, vocab_w)
                best_cand: tuple[tuple[int, float], float, float] | None = None
                wh_w, ww_w = int(rgbd_w["rgb"].shape[0]), int(rgbd_w["rgb"].shape[1])
                wide_gate = 0.065 if (orig_min_xy < 0.042 or orig_clipped) else 0.045
                max_allowed_xy = 0.16 if (orig_min_xy < 0.042 or orig_clipped) else max(0.11, 1.35 * orig_max_xy)
                min_shift = 0.008 if (orig_min_xy < 0.042 or orig_clipped) else 0.005
                for p_sc, m_bool in merged_w:
                    cat_w = _prompt_to_category(max(p_sc, key=p_sc.get), vocab_w)
                    if cat_w in _SUPPORT_CATS or cat_w in _STRUCTURAL_CATS:
                        continue
                    bp_w = self._backproject_mask(
                        cam_pose_w, rgbd_w["fovy"], rgbd_w["depth"], rgbd_w["rgb"],
                        m_bool, self_boxes_w, None, is_support=False,
                    )
                    if bp_w is None:
                        continue
                    pts_w, _, _, _ = bp_w
                    cw = pts_w.mean(axis=0)
                    sz_w = pts_w.max(axis=0) - pts_w.min(axis=0)
                    if math.hypot(float(cw[0]) - tx, float(cw[1]) - ty) > wide_gate:
                        continue
                    if not (float(pre_obj.bottom_z) - 0.035 <= float(cw[2]) <= float(pre_obj.top_z) + 0.035):
                        continue
                    min_allowed_xy = min(0.022, max(0.008, 0.55 * orig_min_xy)) if orig_min_xy > 0.0 else 0.012
                    if float(max(sz_w[0], sz_w[1])) > max_allowed_xy or float(min(sz_w[0], sz_w[1])) < min_allowed_xy:
                        continue
                    ys_w, xs_w = np.nonzero(m_bool)
                    is_w_clip = len(xs_w) == 0 or int(xs_w.min()) <= 1 or int(ys_w.min()) <= 1 or int(xs_w.max()) >= ww_w - 2 or int(ys_w.max()) >= wh_w - 2
                    if float(min(sz_w[0], sz_w[1])) <= 0.032:
                        narrow_w = self._narrow_interior_median_xy(pts_w)
                        if narrow_w is not None:
                            nx_c, ny_c = narrow_w
                        else:
                            nx_c, ny_c, _ = self._dense_core(pts_w, float(cw[0]), float(cw[1]))
                    else:
                        nx_c, ny_c, _ = self._dense_core(pts_w, float(cw[0]), float(cw[1]))
                    dist_c = math.hypot(nx_c - tx, ny_c - ty)
                    score_c = (0 if is_w_clip else 1, -dist_c)
                    if best_cand is None or score_c > best_cand[0]:
                        best_cand = (score_c, nx_c, ny_c)
                if best_cand is not None:
                    _, nx_c, ny_c = best_cand
                    if min_shift <= math.hypot(nx_c - tx, ny_c - ty) <= wide_gate:
                        tx, ty = nx_c, ny_c
                        obj_cx, obj_cy = nx_c, ny_c
                        approach_z, carry_z, (app_x, app_y, app_z), (cry_x, cry_y, cry_z) = self._plan_pick_waypoints(
                            tx, ty, gz, top_z, arm=arm
                        )
                        job.log.append(f"wrist-recenter {tid} to ({tx:.3f}, {ty:.3f})")
                        self._move_world_xyz(app_x, app_y, app_z, wrist_yaw=wy, tol=0.015, allow_base_drive=False, step_m=0.14, arm=arm)
            except (_EpisodeEnded, _SkillAborted):
                raise
            except Exception:
                pass

        # Up to 3 grasp attempts (primary + 2 micro-probes; rim miss falls back to dense body core)
        holding = False
        picked_rim = bool(is_rim)
        picked_wy = wy
        grasp_x, grasp_y, grasp_wy = tx, ty, wy
        grasp_byaw = float(self.odometry.get("yaw", 0.0))
        tcp_close_pos = np.array([tx, ty, gz], dtype=float)
        for attempt in range(1, 4):
            with self._lock:
                cur_obj = self.objects.get(tid)
                cur_pts = cur_obj.points if cur_obj is not None else None
                cur_cz = float(cur_obj.center[2]) if cur_obj is not None else gz
            wy_try = wy
            used_rim = bool(is_rim)
            if attempt == 1:
                cur_x, cur_y, cur_gz = tx, ty, gz
            elif attempt == 2:
                # For tall objects viewed from an oblique front camera, probe slightly deeper into +X core;
                # for small tabletop objects on fixed-base dual-arm robots, try orthogonal wrist yaw without slamming table.
                if (
                    self.fixed_base
                    and self.is_dual_arm
                    and not is_rim
                    and cur_obj is not None
                    and float(cur_obj.size[2]) <= 0.055
                ):
                    el_l2 = max(float(cur_obj.size[0]), float(cur_obj.size[1]))
                    el_s2 = min(float(cur_obj.size[0]), float(cur_obj.size[1]))
                    is_thin_elong = el_l2 >= 0.075 and el_s2 <= 0.045 and el_l2 >= 1.8 * max(el_s2, 0.01)
                    if not is_thin_elong and self.spec.lift_min <= 0.01 and float(cur_obj.size[2]) >= 0.028:
                        # Compact tabletop block: keep jaw alignment and lift slightly above table-tip collision floor
                        cur_x, cur_y, cur_gz = tx, ty, max(gz + 0.005, self.spec.lift_min + 0.027)
                    else:
                        if abs(wy) > 0.4 and not is_thin_elong:
                            wy_try = 0.0
                        cur_x, cur_y, cur_gz = tx, ty, max(gz - 0.005, self.spec.lift_min + 0.010)
                else:
                    tall_x_shift = (
                        0.015
                        if (self.fixed_base and self.is_dual_arm and not is_rim and cur_obj is not None and float(cur_obj.size[2]) >= 0.09 and float(min(cur_obj.size[0], cur_obj.size[1])) >= 0.035)
                        else 0.0
                    )
                    cur_x, cur_y, cur_gz = tx + tall_x_shift, ty, gz - (0.010 if is_rim else 0.018)
            elif is_rim:
                is_cont_cur = bool(cur_obj is not None and _is_container_obj(cur_obj))
                cur_x, cur_y, core_pts = self._dense_core(
                    cur_pts, obj_cx, obj_cy,
                    allow_compact=not (is_cont_cur or is_rim),
                    min_tail_span=0.145 if (is_cont_cur or is_rim) else 0.0,
                )
                if is_cont_cur and cur_pts is not None and len(cur_pts) >= 8:
                    g_mid = self._bilateral_midpoint_xy(cur_pts[:, :2], span_min=0.085)
                    if g_mid is not None:
                        cur_x, cur_y = g_mid
                core_cz = float(np.median(core_pts[:, 2])) if (core_pts is not None and len(core_pts) > 0) else cur_cz
                cur_gz = min(gz, core_cz)
                wy_try = 0.0
                used_rim = False
                if not self.fixed_base:
                    self._align_base_lateral(cur_x, cur_y, arm=arm)
                self._move_world_xyz(cur_x, cur_y, approach_z, wrist_yaw=wy_try, tol=0.020, allow_base_drive=False, step_m=0.22, arm=arm)
            elif self.fixed_base:
                tall_x_shift = (
                    0.025
                    if (self.is_dual_arm and cur_obj is not None and float(cur_obj.size[2]) >= 0.09 and float(min(cur_obj.size[0], cur_obj.size[1])) >= 0.035)
                    else 0.0
                )
                if self.is_dual_arm and self.spec.lift_min <= 0.01 and cur_obj is not None and float(cur_obj.size[2]) <= 0.055:
                    cur_x, cur_y, cur_gz = tx, ty, max(self.spec.lift_min + 0.018, gz - 0.006)
                else:
                    cur_x, cur_y, cur_gz = tx + tall_x_shift, ty, gz - 0.032
            else:
                cur_x, cur_y, cur_gz = tx + 0.015, ty, gz - 0.008
            wp_try = pick_wp
            elev_shelf_pick = bool(gz >= 1.20 and not short_h_arm and not self.is_dual_arm)
            if elev_shelf_pick and pick_wp > 0.0 and not used_rim:
                byaw_s = float(self.odometry.get("yaw", 0.0))
                if attempt == 1:
                    # Compensate front-surface depth bias on recessed elevated shelves on Attempt 1
                    fwd_shift = 0.028 if (cur_obj is not None and float(max(cur_obj.size[0], cur_obj.size[1])) >= 0.075) else 0.015
                    cur_x = tx + fwd_shift * math.cos(byaw_s)
                    cur_y = ty + fwd_shift * math.sin(byaw_s)
                    cur_gz = min(cur_gz, cur_cz - 0.008)
                else:
                    wp_try = min(pick_wp, 0.55) if attempt == 2 else min(pick_wp, 0.35)
                    fwd_shift = 0.052 if attempt == 2 else 0.035
                    if cur_obj is not None and float(max(cur_obj.size[0], cur_obj.size[1])) >= 0.075:
                        cur_x = tx + fwd_shift * math.cos(byaw_s)
                        cur_y = ty + fwd_shift * math.sin(byaw_s)
                    cur_gz = cur_cz - 0.016
                    if attempt == 3:
                        wy_try = wrap_angle(wy + math.pi / 2.0)
            if wp_try >= 0.5 and attempt == 1 and not elev_shelf_pick and not self.is_dual_arm:
                cur_gz = max(cur_gz, cur_cz)
            cur_gz = min(max(cur_gz, self.spec.lift_min), self.spec.lift_max)
            job.log.append(f"attempt {attempt}: descend to z={cur_gz:.3f}m, close, lift to z={cry_z:.3f}m")
            self._move_world_xyz(
                cur_x, cur_y, cur_gz, wrist_yaw=wy_try, wrist_pitch=wp_try, wrist_roll=pick_wr,
                tol=(0.030 if short_h_arm else (0.020 if elev_shelf_pick else (0.012 if self.is_dual_arm else 0.014))),
                contact_stop_z=None if elev_shelf_pick else cur_gz,
                allow_base_drive=False, step_m=(0.35 if short_h_arm else (0.14 if self.is_dual_arm else 0.16)),
                max_steps_per_wp=(5 if short_h_arm else (10 if elev_shelf_pick else 35)), arm=arm,
            )
            grip = self._set_gripper("close", arm=arm)
            pre_lift_holding = bool(self._arm_holding_check(grip, arm) or grip.get("holding") is True)
            lift_x = cry_x if (cur_x == tx and cur_y == ty) else cur_x
            lift_y = cry_y if (cur_x == tx and cur_y == ty) else cur_y
            tcp_close_hdr = self._read_proprio()
            tcp_close_pos = self._tcp_map_pos(tcp_close_hdr, arm=arm)
            tcp_close_wy = float((tcp_close_hdr.get("joints") or self.joints).get("wrist_yaw", wy_try))
            tcp_close_byaw = float((tcp_close_hdr.get("odometry") or self.odometry).get("yaw", self.odometry.get("yaw", 0.0)))
            self._move_world_xyz(
                lift_x, lift_y, cry_z, wrist_yaw=wy_try, wrist_pitch=wp_try, wrist_roll=pick_wr,
                tol=(0.050 if short_h_arm else 0.022), allow_base_drive=False, step_m=(0.50 if short_h_arm else 0.18),
                max_steps_per_wp=(3 if short_h_arm else (11 if elev_shelf_pick else 35)), arm=arm,
            )
            hdr_after_lift = self._read_proprio()
            grip = (self._extract_side_gripper(hdr_after_lift, arm) or grip) if arm else (hdr_after_lift.get("gripper") or grip)
            holding = self._arm_holding_check(grip, arm)
            if not holding and pre_lift_holding and grip.get("state") == "closed":
                self._step_clock(0.05)
                hdr_after_lift = self._read_proprio()
                grip = (self._extract_side_gripper(hdr_after_lift, arm) or grip) if arm else (hdr_after_lift.get("gripper") or grip)
                holding = self._arm_holding_check(grip, arm)
            if holding or grip.get("holding") is True:
                holding = True
                picked_rim = used_rim
                picked_wy = wy_try
                grasp_x, grasp_y, grasp_wy, grasp_byaw = (
                    float(tcp_close_pos[0]),
                    float(tcp_close_pos[1]),
                    tcp_close_wy,
                    tcp_close_byaw,
                )
                break
            if attempt < 3:
                self._set_gripper("open", arm=arm)
                if callable(getattr(self.link, "sensors", None)):
                    try:
                        self._refresh_perception(run_crops=False, run_vlm=False)
                        with self._lock:
                            if tid in self.objects:
                                fresh = self.objects[tid]
                                if np.linalg.norm(fresh.center[:2] - np.array([obj_cx, obj_cy])) <= 0.12:
                                    obj_cx, obj_cy = float(fresh.center[0]), float(fresh.center[1])
                                    tx, ty, gz, wy, is_rim = self._select_grasp_pose(fresh, arm=arm)
                    except (_EpisodeEnded, _SkillAborted):
                        raise
                    except Exception:
                        pass
                approach_z, carry_z, (app_x, app_y, app_z), (cry_x, cry_y, cry_z) = self._plan_pick_waypoints(
                    tx, ty, gz, top_z, arm=arm
                )
                if elev_shelf_pick:
                    app_z = min(app_z, 1.495)
                    cry_z = min(cry_z, 1.495)
                self._move_world_xyz(
                    app_x, app_y, app_z, wrist_yaw=wy, wrist_pitch=pick_wp, wrist_roll=pick_wr,
                    tol=0.020, allow_base_drive=False, step_m=0.22,
                    max_steps_per_wp=(10 if elev_shelf_pick else 35), arm=arm,
                )

        if not holding:
            self._set_gripper("open", arm=arm)
            self._safe_post_motion_reobserve(run_vlm=False)
            with self._lock:
                after_arr = self.objects[tid].center.copy() if tid in self.objects else before_pos.copy()
            lifted_dz = round(float(after_arr[2] - before_pos[2]), 4)
            after_pos = [round(float(v), 4) for v in after_arr]
            job.state = "failed"
            job.message = (
                f"grasp missed target {tid}: gripper empty after lift "
                f"(holding=False, lifted_dz_m={lifted_dz:.3f}m, target_pos_after={after_pos})"
            )
            job.postcondition = {
                "held": None,
                "holding": False,
                "lifted_dz_m": lifted_dz,
                "target_pos_after": after_pos,
                **({"arm": arm} if self.is_dual_arm and arm else {}),
            }
            return

        # Ensure mobile pick separates held objects cleanly from cluttered kitchen surfaces when lift headroom allows
        if not self.fixed_base:
            grasp_lift_z = float(tcp_close_pos[2])
            if float(self.spec.lift_max) - grasp_lift_z >= 0.16:
                start_ref_z = max(float(before_pos[2]), grasp_lift_z)
                clear_target_z = min(
                    float(self.spec.lift_max),
                    max(carry_z, top_z + 0.14, start_ref_z + 0.16),
                )
                cur_lift_pos = self._tcp_map_pos(arm=arm)
                clr_x, clr_y, clr_z = self._reachable_lift_target(
                    float(cur_lift_pos[0]),
                    float(cur_lift_pos[1]),
                    clear_target_z,
                    min_lift=min(float(self.spec.lift_max), start_ref_z + 0.14),
                    prefer_lift_weight=1.5,
                    arm=arm,
                )
                if not short_h_arm and not (gz >= 1.20 and not self.is_dual_arm) and clr_z >= float(cur_lift_pos[2]) + 0.015 and float(cur_lift_pos[2]) < clear_target_z - 0.015:
                    job.log.append(f"post-grasp clearance lift to z={clr_z:.3f}m")
                    self._move_world_xyz(
                        clr_x, clr_y, clr_z,
                        wrist_yaw=picked_wy, tol=0.020, allow_base_drive=False, step_m=0.18, arm=arm,
                    )

        with self._lock:
            grasp_local: tuple[float, float] | None = None
            if tid in self.objects:
                obj_cur = self.objects[tid]
                ref_cx, ref_cy = obj_cx, obj_cy
                if not picked_rim and _is_container_obj(obj_cur) and obj_cur.points is not None and len(obj_cur.points) >= 8:
                    ring_mid = self._bilateral_midpoint_xy(obj_cur.points[:, :2], span_min=0.085)
                    if ring_mid is not None:
                        ref_cx, ref_cy = ring_mid
                dx_c, dy_c = ref_cx - grasp_x, ref_cy - grasp_y
                off_d = math.hypot(dx_c, dy_c)
                if off_d <= 0.12 and (picked_rim or off_d >= 0.006):
                    grip_yaw = grasp_byaw + grasp_wy
                    cg, sg = math.cos(grip_yaw), math.sin(grip_yaw)
                    grasp_local = (cg * dx_c + sg * dy_c, -sg * dx_c + cg * dy_c)
                new_c = self._tcp_map_pos(arm=arm)
                delta_p = new_c - obj_cur.center
                obj_cur.center = new_c
                obj_cur.top_z += float(delta_p[2])
                obj_cur.bottom_z += float(delta_p[2])
                if obj_cur.rim_z is not None:
                    obj_cur.rim_z += float(delta_p[2])
                if obj_cur.interior_z is not None:
                    obj_cur.interior_z += float(delta_p[2])
                if obj_cur.points is not None and len(obj_cur.points) > 0:
                    obj_cur.points = obj_cur.points + delta_p
                obj_cur.on = None
            self._set_arm_held(arm, tid, grasp_local)
            if arm is not None:
                self.gripper_states[arm]["holding"] = True
                self.gripper_states[arm]["state"] = "closed"
        self._safe_post_motion_reobserve(run_vlm=False)
        with self._lock:
            after_arr = self.objects[tid].center.copy() if tid in self.objects else self._tcp_map_pos(arm=arm)
        lifted_dz = round(float(after_arr[2] - before_pos[2]), 4)
        after_pos = [round(float(v), 4) for v in after_arr]
        job.state = "succeeded"
        job.message = f"picked {tid} (holding=True, lifted_dz_m={lifted_dz:.3f}m, target_pos_after={after_pos})"
        job.postcondition = {
            "held": tid,
            "holding": True,
            "rimGrasp": bool(picked_rim),
            "lifted_dz_m": lifted_dz,
            "target_pos_after": after_pos,
            **({"arm": arm} if self.is_dual_arm and arm else {}),
        }

    def _execute_bimanual_mate(
        self,
        job: _SkillJob,
        obj_id: str,
        sup_id: str,
        src_arm: str,
        dst_arm: str,
    ) -> None:
        """Align and insert/mate an object held by ``src_arm`` into a target held by ``dst_arm``."""
        src_arm = self._canon_arm(src_arm)
        dst_arm = self._canon_arm(dst_arm)
        hdr0 = self._read_proprio()
        src_tcp = self._tcp_map_pos(hdr0, arm=src_arm)
        dst_tcp = self._tcp_map_pos(hdr0, arm=dst_arm)

        ml = self._arm_mount("left")
        mr = self._arm_mount("right")
        m_src = self._arm_mount(src_arm)
        m_dst = self._arm_mount(dst_arm)
        byaw_h = float(self.odometry.get("yaw", 0.0))
        c_b, s_b = math.cos(byaw_h), math.sin(byaw_h)
        dlx, dly = float(m_dst[0] - m_src[0]), float(m_dst[1] - m_src[1])
        yd_x = c_b * dlx - s_b * dly
        yd_y = s_b * dlx + c_b * dly
        yd_norm = math.hypot(yd_x, yd_y)
        if yd_norm < 1e-4:
            yd_x = float(dst_tcp[0] - src_tcp[0])
            yd_y = float(dst_tcp[1] - src_tcp[1])
            yd_norm = math.hypot(yd_x, yd_y)
        y_dir_x, y_dir_y = (yd_x / yd_norm, yd_y / yd_norm) if yd_norm >= 1e-4 else (0.0, 1.0)

        half_sep = 0.5 * math.hypot(float(ml[0] - mr[0]), float(ml[1] - mr[1]))
        opposing_mounts = half_sep >= 0.35
        mx = 0.5 * (float(src_tcp[0]) + float(dst_tcp[0]))
        my = 0.5 * (float(src_tcp[1]) + float(dst_tcp[1]))
        if opposing_mounts:
            mx = 0.5 * (float(ml[0]) + float(mr[0])) + float(self.odometry.get("x", 0.0))
            my = 0.5 * (float(ml[1]) + float(mr[1])) + float(self.odometry.get("y", 0.0))
            mx = float(np.clip(0.5 * (float(src_tcp[0]) + float(dst_tcp[0])), mx - 0.12, mx + 0.12))
        mz = min(
            max(max(float(src_tcp[2]), float(dst_tcp[2]), 0.11 if opposing_mounts else 0.18), self.spec.lift_min + 0.04),
            0.135 if opposing_mounts else self.spec.lift_max,
        )

        # Preserve horizontal alignment of grasped objects along the inter-arm axis
        wy_src = wrap_angle(math.atan2(y_dir_y, y_dir_x) - byaw_h) if opposing_mounts else 0.0
        wy_dst = wrap_angle(math.atan2(-y_dir_y, -y_dir_x) - byaw_h) if opposing_mounts else 0.0
        mate_wp = -math.radians(45.0) if opposing_mounts else 0.0
        mate_keep_ori = not opposing_mounts

        dst_x, dst_y = self._clamp_xy_to_reach(mx + y_dir_x * 0.06, my + y_dir_y * 0.06, arm=dst_arm)

        job.log.append(
            f"bimanual mate {obj_id} [{src_arm}] -> {sup_id} [{dst_arm}] at ({mx:.3f}, {my:.3f}, {mz:.3f})"
        )
        # 1) Bring receiving arm (holding socket/container) to stable level midline pose
        self._move_world_xyz(
            dst_x, dst_y, mz, wrist_yaw=wy_dst, wrist_roll=0.0, wrist_pitch=mate_wp,
            tol=0.012, allow_base_drive=False, step_m=0.10, arm=dst_arm, keep_orientation=mate_keep_ori,
        )
        dst_now = self._tcp_map_pos(self._read_proprio(), arm=dst_arm)
        align_x, align_y, align_z = float(dst_now[0]), float(dst_now[1]), float(dst_now[2])
        # 2) Compute non-colliding coaxial pre-insert and insert standoffs from object lengths
        with self._lock:
            _o_src = self.objects.get(obj_id)
            _o_dst = self.objects.get(sup_id)
        _src_len = float(_o_src.size[:2].max()) if _o_src is not None else 0.10
        _dst_len = float(_o_dst.size[:2].max()) if _o_dst is not None else 0.10
        _src_h = float(_o_src.size[2]) if _o_src is not None else 0.02
        _dst_h = float(_o_dst.size[2]) if _o_dst is not None else 0.04
        # When opposing-mount arms pick objects from above near their tops, align their vertical midplanes:
        # a thinner src object sits higher relative to its TCP than a thicker dst socket/container.
        dz_midplane = float(np.clip(0.5 * (_src_h - _dst_h), -0.018, 0.018)) if opposing_mounts else 0.0
        pre_sep = min(0.16, max(0.125, 0.5 * (_src_len + _dst_len) + 0.03))
        ins_sep = min(0.044, max(0.032, 0.16 * (_src_len + _dst_len)))
        mid_sep = ins_sep + 0.012
        deep_sep = max(0.014, ins_sep - 0.018)
        retry_sep = mid_sep + 0.022

        # 3) Coaxial alignment + gentle compliant press with micro-wiggle at the socket mouth
        offsets = (
            (0.0, dz_midplane),
            (0.0, dz_midplane - 0.004),
            (0.0, dz_midplane + 0.004),
            (-0.004, dz_midplane),
            (0.004, dz_midplane),
            (0.0, dz_midplane - 0.008),
        )
        # Move to coaxial pre-insert standoff once
        px0, py0 = self._clamp_xy_to_reach(
            align_x - y_dir_x * pre_sep, align_y - y_dir_y * pre_sep, arm=src_arm
        )
        self._move_world_xyz(
            px0, py0, align_z, wrist_yaw=wy_src, wrist_roll=0.0, wrist_pitch=mate_wp,
            tol=0.010, allow_base_drive=False, step_m=0.08, max_steps_per_wp=14, arm=src_arm, keep_orientation=mate_keep_ori,
        )
        # Closed-loop RGB-D visual alignment at pre-insert standoff: measure live (X, Z) offset between held objects
        if opposing_mounts and callable(getattr(self.link, "sensors", None)):
            try:
                self._refresh_perception(run_crops=False, run_vlm=False)
                src_now_v = self._tcp_map_pos(self._read_proprio(), arm=src_arm)
                dst_now_v = self._tcp_map_pos(self._read_proprio(), arm=dst_arm)
                with self._lock:
                    objs_v = [o for o in self.objects.values() if float(self.stamp - o.last_seen) <= 0.5]
                src_obs = min(
                    (o for o in objs_v if np.linalg.norm(o.center - src_now_v) <= 0.10),
                    key=lambda o: float(np.linalg.norm(o.center - src_now_v)),
                    default=None,
                )
                dst_obs = min(
                    (o for o in objs_v if o is not src_obs and np.linalg.norm(o.center - dst_now_v) <= 0.10),
                    key=lambda o: float(np.linalg.norm(o.center - dst_now_v)),
                    default=None,
                )
                if src_obs is not None and dst_obs is not None:
                    corr_x = float(np.clip(float(dst_obs.center[0]) - float(src_obs.center[0]), -0.025, 0.025))
                    corr_z = float(np.clip(float(dst_obs.center[2]) - float(src_obs.center[2]), -0.020, 0.020))
                    align_x += corr_x
                    align_z = min(max(align_z + corr_z, self.spec.lift_min + 0.04), self.spec.lift_max)
                    job.log.append(
                        f"visual pre-mate align: corr_x={corr_x:+.4f}m corr_z={corr_z:+.4f}m "
                        f"(src={src_obs.id}, dst={dst_obs.id})"
                    )
            except (_EpisodeEnded, _SkillAborted):
                raise
            except Exception:
                pass
        for idx_off, (dx_off, dz_off) in enumerate(offsets):
            cur_pre = (ins_sep + 0.026) if idx_off > 0 else (mid_sep + 0.024)
            px, py = self._clamp_xy_to_reach(
                align_x + dx_off - y_dir_x * cur_pre, align_y - y_dir_y * cur_pre, arm=src_arm
            )
            mx_i, my_i = self._clamp_xy_to_reach(
                align_x + dx_off - y_dir_x * ins_sep, align_y - y_dir_y * ins_sep, arm=src_arm
            )
            ix, iy = self._clamp_xy_to_reach(
                align_x + dx_off - y_dir_x * deep_sep, align_y - y_dir_y * deep_sep, arm=src_arm
            )
            iz = min(max(align_z + dz_off, self.spec.lift_min + 0.03), self.spec.lift_max)
            self._move_world_xyz(
                px, py, iz, wrist_yaw=wy_src, wrist_roll=0.0, wrist_pitch=mate_wp,
                tol=0.008, allow_base_drive=False, step_m=0.04, max_steps_per_wp=6, arm=src_arm, keep_orientation=mate_keep_ori,
            )
            # Gentle compliant stage-1 contact at mouth, then micro-wiggle into deep seat without shoving socket
            self._move_world_xyz(
                mx_i, my_i, iz, wrist_yaw=wy_src, wrist_roll=0.0, wrist_pitch=mate_wp,
                tol=0.006, allow_base_drive=False, step_m=0.018, max_steps_per_wp=6, arm=src_arm, keep_orientation=mate_keep_ori,
            )
            self._move_world_xyz(
                ix, iy, iz, wrist_yaw=wy_src, wrist_roll=0.0, wrist_pitch=mate_wp,
                tol=0.005, allow_base_drive=False, step_m=0.014, max_steps_per_wp=6, arm=src_arm, keep_orientation=mate_keep_ori,
            )
            self._step_clock(0.04)
        final_src = self._tcp_map_pos(self._read_proprio(), arm=src_arm)
        final_dst = self._tcp_map_pos(self._read_proprio(), arm=dst_arm)
        sep_m = float(np.linalg.norm(final_src - final_dst))
        job.state = "succeeded"
        job.message = f"mated {obj_id} ({src_arm}) with {sup_id} ({dst_arm}) (tcp_sep_m={sep_m:.3f}m)"
        job.postcondition = {
            "mated": obj_id,
            "with": sup_id,
            "arm": src_arm,
            "other_arm": dst_arm,
            "tcp_sep_m": round(sep_m, 4),
        }

    def _execute_place(self, job: _SkillJob, plan: dict) -> None:
        grip_spot = plan.get("gripSpot") or plan["spot"]
        sx, sy, sz = (float(v) for v in grip_spot)
        obj_spot = plan.get("objectSpot") or plan["spot"]
        ox_tgt, oy_tgt = float(obj_spot[0]), float(obj_spot[1])
        approach_z = float(plan.get("approachLift") or _cap_lift(sz + 0.08, self.spec))
        wy = float(plan.get("wristYaw", 0.0))
        wr = float(plan.get("roll", 0.0))
        sup_id = plan.get("support")
        front_normal = plan.get("frontNormal")
        arm: str | None = (
            self._select_arm_for_target((sx, sy, sz), requested_arm=plan.get("arm", "auto"), action="place")
            if self.is_dual_arm
            else None
        )
        if arm is not None:
            self.active_arm = arm
        prev_held = (self._arm_held(arm) or self.held_id) if arm else self.held_id
        held_grasp_local = self._held_grasp_local_by_arm.get(arm) if arm else self._held_grasp_local
        if self.is_dual_arm and arm is not None and isinstance(sup_id, str):
            other_arm = "left" if arm == "right" else "right"
            if self._arm_held(other_arm) == sup_id:
                self._execute_bimanual_mate(job, prev_held or "held", sup_id, arm, other_arm)
                return
        has_front = isinstance(front_normal, (list, tuple)) and len(front_normal) >= 2
        place_pitch = 0.35 if (has_front and not self.fixed_base and self.spec.grid_arm is not None and approach_z >= 1.25) else 0.0
        drop_pitch = place_pitch if place_pitch > 0.0 else 0.0

        cur_tcp = self._tcp_map_pos(arm=arm)
        transit_z = approach_z
        if not has_front:
            held_set = {x for x in (prev_held, self.holding_left, self.holding_right, self.held_id) if x is not None}
            if not self.fixed_base:
                with self._lock:
                    max_sup_top = max(
                        (float(o.top_z) for o in self.objects.values()
                         if o.id not in held_set and not _is_shelf_cat(o.category)
                         and _cat_matches_any(o.category, _TABLETOP_SUPPORT_CATS)
                         and 0.25 <= float(o.top_z) <= 1.10),
                        default=0.0,
                    )
                    held_h = float(self.objects[prev_held].size[2]) if (prev_held and prev_held in self.objects) else 0.06
                transit_z = _cap_lift(
                    max(approach_z, (max_sup_top + held_h + 0.06) if max_sup_top > 0.25 else 0.0),
                    self.spec,
                )
            else:
                with self._lock:
                    held_obj = self.objects.get(prev_held) if prev_held else None
                    held_max_dim = float(held_obj.size.max()) if held_obj is not None else 0.06
                    max_obs_top = max(
                        (float(o.top_z) for o in self.objects.values()
                         if o.id not in held_set and o.id != sup_id
                         and not _is_shelf_cat(o.category)
                         and not _cat_matches_any(o.category, _TABLETOP_SUPPORT_CATS)
                         and float(o.bottom_z) <= 0.35
                         and 0.05 <= float(o.top_z) <= 0.42),
                        default=0.0,
                    )
                lat_move = math.hypot(sx - float(cur_tcp[0]), sy - float(cur_tcp[1]))
                if lat_move >= 0.14 and (held_max_dim >= 0.08 or max_obs_top >= 0.14):
                    transit_z = _cap_lift(
                        max(approach_z + 0.08, max_obs_top + held_max_dim + 0.05),
                        self.spec,
                    )
            if (self._episode_horizon() or 9999) <= 120 and self.is_dual_arm and isinstance(sup_id, str):
                with self._lock:
                    _sup_t = self.objects.get(sup_id)
                if _sup_t is not None and _is_container_obj(_sup_t):
                    _rim_t = float(_sup_t.rim_z) if _sup_t.rim_z is not None else float(_sup_t.top_z)
                    transit_z = min(transit_z, _cap_lift(_rim_t + 0.055, self.spec))
                    approach_z = min(approach_z, transit_z)
            if self.fixed_base and self.is_dual_arm:
                # Keep fixed-base dual-arm transit comfortably below top-of-envelope IK singularities
                max_safe_z = _cap_lift(sz + 0.10, self.spec)
                transit_z = min(transit_z, max_safe_z)
                approach_z = min(approach_z, max_safe_z)
            if not self.fixed_base and not self.is_dual_arm and cur_tcp[2] >= 1.35 and not has_front:
                # Retract horizontally out of upper cabinet/shelf before any vertical lift or base transit
                cur_r_out = float(self.joints.get("reach", self.spec.reach_min + 0.20))
                ret_r_out = max(self.spec.reach_min + 0.04, cur_r_out - 0.28)
                if cur_r_out - ret_r_out >= 0.05:
                    job.log.append(f"retract out of elevated shelf to reach={ret_r_out:.3f}m at z={float(cur_tcp[2]):.3f}m")
                    self._move_planar_pose(
                        float(self.odometry["yaw"]), ret_r_out, float(cur_tcp[2]),
                        wrist_yaw=wy, wrist_roll=wr, wrist_pitch=0.0, tol=0.025, step_m=0.24, max_steps_per_wp=14, arm=arm,
                    )
                    cur_tcp = self._tcp_map_pos(arm=arm)
            skip_elev_transit_lift = bool(not self.fixed_base and not self.is_dual_arm and cur_tcp[2] >= 1.25 and sz < cur_tcp[2] - 0.15)
            if cur_tcp[2] < transit_z - 0.02 and not skip_elev_transit_lift and not (
                not self.is_dual_arm and self._episode_horizon() is not None and self._episode_horizon() <= 120
                and cur_tcp[2] >= sz - 0.20
            ):
                job.log.append(f"lift clear to z={transit_z:.3f}m before transit")
                self._move_world_xyz(
                    float(cur_tcp[0]), float(cur_tcp[1]), transit_z,
                    wrist_yaw=wy, wrist_roll=wr, tol=0.022, allow_base_drive=False, step_m=0.22, arm=arm,
                )

        short_h_place = self._episode_horizon() is not None and self._episode_horizon() <= 120
        skip_place_base = False
        over_reach_short = False
        drop_x, drop_y = sx, sy
        if not self.fixed_base and short_h_place and self.spec.grid_arm is not None:
            _, r_pl_now, _ = self._target_to_planar(sx, sy, sz, arm=arm)
            r_pl_pmax, auto_pl_p = self._grid_arm_max_reach(sz, allow_pitch=True)
            ang_to_pl = abs(wrap_angle(math.atan2(sy - self.odometry["y"], sx - self.odometry["x"]) - float(self.odometry.get("yaw", 0.0))))
            if r_pl_now <= r_pl_pmax + 0.005 or (ang_to_pl <= 0.75 and r_pl_now <= r_pl_pmax + 0.25):
                skip_place_base = True
                if r_pl_now > r_pl_pmax + 0.02:
                    over_reach_short = True
                    # Clamp drop XY to reachable boundary so descend converges fast, then push-slide finishes the stroke
                    bx_pl, by_pl = float(self.odometry["x"]), float(self.odometry["y"])
                    vx_pl, vy_pl = sx - bx_pl, sy - by_pl
                    vn_pl = max(math.hypot(vx_pl, vy_pl), 1e-6)
                    r_lim_pl = max(0.20, self._arm_tool_offset(arm) + r_pl_pmax - 0.02)
                    drop_x = bx_pl + (vx_pl / vn_pl) * r_lim_pl
                    drop_y = by_pl + (vy_pl / vn_pl) * r_lim_pl
                if r_pl_now > r_pl_pmax - 0.02:
                    place_pitch = min(1.28, auto_pl_p)
                    drop_pitch = min(1.28, auto_pl_p)
                elif not self.spec.grid_arm.reachable(sz, min(r_pl_now, r_pl_pmax), wrist_pitch=0.0) and place_pitch <= 0.0:
                    for cand_p in sorted(float(p) for p in self.spec.grid_arm.axes["pitch"] if float(p) > 0.0):
                        if self.spec.grid_arm.reachable(sz, min(r_pl_now, r_pl_pmax), wrist_pitch=cand_p):
                            place_pitch = min(1.28, cand_p)
                            drop_pitch = min(1.28, cand_p)
                            break
                    else:
                        place_pitch = min(1.28, auto_pl_p)
                        drop_pitch = min(1.28, auto_pl_p)

        if not self.fixed_base and not skip_place_base:
            dock = plan.get("dock")
            if isinstance(dock, (list, tuple)) and len(dock) >= 2:
                bx, by = float(dock[0]), float(dock[1])
                byaw = float(plan.get("yaw", math.atan2(sy - by, sx - bx)))
            else:
                bx, by, byaw = self._compute_stand_base(sx, sy, target_z=sz, arm=arm)
            drive_d = math.hypot(bx - self.odometry["x"], by - self.odometry["y"])
            if drive_d > 0.03:
                drive_ok = self._drive_base(bx, by, byaw)
                if not self._check_mobile_base_reach(job, "place", sup_id, sx, sy, sz, drive_ok, arm=arm):
                    return
            if (
                drive_d > 0.15
                and not has_front
                and plan.get("centerOnSupport")
                and isinstance(sup_id, str)
                and callable(getattr(self.link, "sensors", None))
            ):
                self._safe_post_motion_reobserve(run_vlm=False)
                with self._lock:
                    fresh_sup = self.objects.get(sup_id)
                if (
                    fresh_sup is not None
                    and not _cat_matches_any(fresh_sup.category, _TABLETOP_SUPPORT_CATS)
                    and float(max(fresh_sup.size[0], fresh_sup.size[1])) <= 0.45
                ):
                    nsx, nsy = float(fresh_sup.center[0]), float(fresh_sup.center[1])
                    if math.hypot(nsx - ox_tgt, nsy - oy_tgt) <= 0.14:
                        ox_tgt, oy_tgt = nsx, nsy
                        sx, sy = nsx, nsy
                        if held_grasp_local is not None:
                            lx_g, ly_g = held_grasp_local
                            cand_sx, cand_sy = ox_tgt, oy_tgt
                            for _ in range(2):
                                cand_h = math.atan2(cand_sy - self.odometry["y"], cand_sx - self.odometry["x"])
                                place_yaw = cand_h + wy
                                c_p, s_p = math.cos(place_yaw), math.sin(place_yaw)
                                cand_sx = ox_tgt - (c_p * lx_g - s_p * ly_g)
                                cand_sy = oy_tgt - (s_p * lx_g + c_p * ly_g)
                            sx, sy = cand_sx, cand_sy
            self._align_base_lateral(sx, sy, arm=arm)

        cur_tcp = self._tcp_map_pos(arm=arm)
        if not self.fixed_base and cur_tcp[2] < approach_z - 0.02 and not has_front and not (short_h_place and not self.is_dual_arm):
            job.log.append(f"lift clear to z={approach_z:.3f}m")
            self._move_world_xyz(
                float(cur_tcp[0]), float(cur_tcp[1]), approach_z,
                wrist_yaw=wy, wrist_roll=wr, tol=0.022, allow_base_drive=False, step_m=0.22, arm=arm,
            )

        if has_front:
            fnx, fny = float(front_normal[0]), float(front_normal[1])
            pre_x, pre_y = sx + fnx * 0.20, sy + fny * 0.20
            entry_z = _cap_lift(min(max(approach_z, sz + 0.040), 1.495), self.spec) if approach_z >= 1.25 else approach_z
            job.log.append(f"align in front of opening ({pre_x:.3f}, {pre_y:.3f}, {entry_z:.3f}) wp={place_pitch:.2f}")
            self._move_world_xyz(
                pre_x, pre_y, entry_z,
                wrist_yaw=wy, wrist_roll=wr, wrist_pitch=place_pitch, tol=0.022, allow_base_drive=False, step_m=0.22,
                max_steps_per_wp=(10 if approach_z >= 1.25 else 35), arm=arm,
            )
            if not self.fixed_base and self.spec.grid_arm is not None:
                r_in_hf = self._planar_reach_at(sx, sy, arm=arm)
                if r_in_hf > 0.64 or not self.spec.grid_arm.reachable(entry_z, r_in_hf, wrist_pitch=place_pitch):
                    glide_d = min(0.10, max(0.04, r_in_hf - 0.60))
                    bx_hf = float(self.odometry["x"]) - fnx * glide_d
                    by_hf = float(self.odometry["y"]) - fny * glide_d
                    self._drive_base(bx_hf, by_hf, float(self.odometry["yaw"]), max_steps=20)
            self._move_world_xyz(
                sx, sy, entry_z,
                wrist_yaw=wy, wrist_roll=wr, wrist_pitch=place_pitch, tol=0.020, allow_base_drive=False, step_m=0.14,
                max_steps_per_wp=(10 if approach_z >= 1.25 else 35), arm=arm,
            )
        elif not (short_h_place and sz > cur_tcp[2] + 0.05):
            over_z = max(approach_z, transit_z)
            if self.fixed_base and self.is_dual_arm:
                # Keep fixed-base dual-arm transit comfortably below top-of-envelope IK singularities
                over_z = min(over_z, max(float(cur_tcp[2]), sz + 0.12))
            short_h_place_single = bool(short_h_place and not self.is_dual_arm)
            mv_x, mv_y = (drop_x, drop_y) if over_reach_short else (sx, sy)
            transit_step_m = 0.50 if short_h_place_single else (0.14 if (self.is_dual_arm or (self._episode_horizon() or 9999) <= 120) else 0.22)
            job.log.append(f"move above place spot ({mv_x:.3f}, {mv_y:.3f}, {over_z:.3f})")
            self._move_world_xyz(
                mv_x, mv_y, over_z, wrist_yaw=wy, wrist_roll=wr, wrist_pitch=place_pitch,
                tol=(0.045 if short_h_place_single else 0.020), allow_base_drive=False,
                step_m=transit_step_m,
                max_steps_per_wp=(4 if over_reach_short else (8 if short_h_place_single else 35)), arm=arm,
            )

        with self._lock:
            sup_place_obj = self.objects.get(sup_id) if isinstance(sup_id, str) else None
        is_short_container = bool(
            not has_front
            and not plan.get("interiorDrop")
            and (self._episode_horizon() or 9999) <= 120
            and sup_place_obj is not None
            and _is_container_obj(sup_place_obj)
        )
        drop_z = sz
        if is_short_container:
            rim_top = float(sup_place_obj.rim_z) if sup_place_obj.rim_z is not None else float(sup_place_obj.top_z)
            drop_z = _cap_lift(max(sz, rim_top + 0.025), self.spec)

        short_h_place_single = bool(short_h_place and not self.is_dual_arm)
        mv_dx, mv_dy = (drop_x, drop_y) if over_reach_short else (sx, sy)
        contact_stopped = False
        if not (is_short_container and self.fixed_base and self.is_dual_arm and abs(sy) >= 0.43 and (max(approach_z, transit_z) - drop_z) <= 0.045):
            job.log.append(f"descend to z={drop_z:.3f}m with contact-stop guard")
            _, contact_stopped = self._move_world_xyz(
                mv_dx, mv_dy, drop_z, wrist_yaw=wy, wrist_roll=wr, wrist_pitch=drop_pitch,
                tol=(0.020 if (short_h_place_single or (has_front and approach_z >= 1.25)) else (0.014 if self.is_dual_arm else 0.012)),
                contact_stop_z=None if (short_h_place_single and drop_z > cur_tcp[2] + 0.05) else drop_z,
                allow_base_drive=False,
                step_m=(0.50 if short_h_place_single else 0.14),
                max_steps_per_wp=(5 if over_reach_short else (12 if short_h_place_single else (10 if (has_front and approach_z >= 1.25) else 35))),
                arm=arm,
            )
            if contact_stopped:
                job.log.append("contact stop triggered; releasing cleanly")
        else:
            job.log.append(f"already at short-container drop clearance z={over_z:.3f}m; releasing cleanly")

        rel_hdr = self._read_proprio()
        rel_tcp = self._tcp_map_pos(rel_hdr, arm=arm)
        placed_est = np.array([ox_tgt, oy_tgt, sz], float)
        if held_grasp_local is not None:
            rel_odom = rel_hdr.get("odometry") or self.odometry
            rel_joints = rel_hdr.get("joints") or self.joints
            rel_yaw = float(rel_odom.get("yaw", 0.0)) + float(rel_joints.get("wrist_yaw", wy))
            cr, sr = math.cos(rel_yaw), math.sin(rel_yaw)
            lx_g, ly_g = held_grasp_local
            placed_est[0] = float(rel_tcp[0]) + (cr * lx_g - sr * ly_g)
            placed_est[1] = float(rel_tcp[1]) + (sr * lx_g + cr * ly_g)

        is_floating_marker = False
        if isinstance(sup_id, str):
            with self._lock:
                sup_o = self.objects.get(sup_id)
                if (
                    sup_o is not None
                    and sup_o.on is None
                    and not _cat_matches_any(sup_o.category, _TABLETOP_SUPPORT_CATS | _OPENABLE_CATS)
                    and not _is_shelf_cat(sup_o.category)
                    and float(sup_o.size.max()) <= 0.12
                ):
                    max_tbl = max(
                        (float(o.top_z) for o in self.objects.values()
                         if _cat_matches_any(o.category, _TABLETOP_SUPPORT_CATS) and float(o.top_z) <= 1.15),
                        default=0.0,
                    )
                    if max_tbl > 0.20 and float(sup_o.bottom_z) >= max_tbl + 0.08:
                        is_floating_marker = True

        if is_floating_marker:
            ft_goal = np.array([sx, sy, sz], float)
            if float(np.linalg.norm(rel_tcp - ft_goal)) > 0.018:
                try:
                    self._move_world_xyz(
                        sx, sy, sz, wrist_yaw=wy, wrist_roll=wr, wrist_pitch=drop_pitch,
                        tol=0.012, allow_base_drive=False, step_m=0.40, max_steps_per_wp=12, arm=arm,
                    )
                except _SkillBudgetExceeded:
                    pass
            job.log.append("floating 3D target marker: holding steady at target without dropping")
            steady_ok = 0
            for _ in range(10):
                self._step_clock(0.05)
                h_ft = self._read_proprio()
                tcp_ft = self._tcp_map_pos(h_ft, arm=arm)
                err_ft = float(np.linalg.norm(tcp_ft - ft_goal))
                if err_ft <= 0.020:
                    steady_ok += 1
                    if steady_ok >= 4:
                        break
                else:
                    steady_ok = 0
                    if not self.fixed_base and self.spec.grid_arm is not None:
                        lo_ft = h_ft.get("odometry") or self.odometry
                        lbx_f = float(lo_ft.get("x", self.odometry.get("x", 0.0)))
                        lby_f = float(lo_ft.get("y", self.odometry.get("y", 0.0)))
                        lyaw_f = float(lo_ft.get("yaw", self.odometry.get("yaw", 0.0)))
                        cb_f, sb_f = math.cos(lyaw_f), math.sin(lyaw_f)
                        ldx_f, ldy_f = sx - lbx_f, sy - lby_f
                        llx_f = cb_f * ldx_f + sb_f * ldy_f
                        lly_f = -sb_f * ldx_f + cb_f * ldy_f
                        lwy_f = wrap_angle(math.atan2(lly_f, max(0.10, llx_f))) + wy if abs(lly_f) > 0.12 else wy
                        lr_down_f = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float)
                        lt_f = np.eye(4, dtype=float)
                        lt_f[:3, :3] = self._wrist_rot_matrix(lwy_f, drop_pitch, wr) @ lr_down_f
                        lt_f[:3, 3] = [llx_f, lly_f, float(sz)]
                        self._send_cmd({
                            "tcp": np.round(lt_f, 5).tolist(),
                            "base": [round(lbx_f, 5), round(lby_f, 5), round(lyaw_f, 5)],
                        })
            job.state = "succeeded"
            job.postcondition = {
                "held": prev_held,
                "on": sup_id,
                "spot": [round(ox_tgt, 4), round(oy_tgt, 4), round(sz, 4)],
                "holding_after": True,
                "floating_target_hold": True,
            }
            job.message = (
                f"held {prev_held or 'object'} steady at floating target {sup_id} "
                f"([{ox_tgt:.4f}, {oy_tgt:.4f}, {sz:.4f}])"
            )
            return

        self._set_gripper("open", arm=arm)
        did_push_slide = False
        if (
            short_h_place
            and not has_front
            and not self.fixed_base
            and self.spec.grid_arm is not None
        ):
            dx_rem = ox_tgt - float(rel_tcp[0])
            dy_rem = oy_tgt - float(rel_tcp[1])
            dist_rem = math.hypot(dx_rem, dy_rem)
            if dist_rem >= 0.06:
                ux_p, uy_p = dx_rem / dist_rem, dy_rem / dist_rem
                # Stay clear of pi/2 wrist gimbal singularity while maximizing horizontal finger reach
                push_wp = min(1.44, max(drop_pitch, min(1.44, float(self.spec.wrist_pitch_max))))
                back_x = float(rel_tcp[0]) - ux_p * 0.075
                back_y = float(rel_tcp[1]) - uy_p * 0.075
                push_z = max(self.spec.lift_min, sz - 0.010)
                push_tgt_x = ox_tgt + ux_p * 0.12
                push_tgt_y = oy_tgt + uy_p * 0.12
                job.log.append(
                    f"target beyond static reach ({dist_rem:.3f}m short): executing forward push-slide stroke toward ({ox_tgt:.3f}, {oy_tgt:.3f})"
                )
                try:
                    self._move_world_xyz(
                        back_x, back_y, push_z, wrist_yaw=wy, wrist_roll=wr, wrist_pitch=push_wp,
                        tol=0.025, allow_base_drive=False, step_m=0.50, max_steps_per_wp=4, arm=arm,
                    )
                    self._set_gripper("close", arm=arm)
                    self._move_world_xyz(
                        push_tgt_x, push_tgt_y, push_z, wrist_yaw=wy, wrist_roll=wr, wrist_pitch=push_wp,
                        tol=0.025, allow_base_drive=False, step_m=0.80, max_steps_per_wp=8, arm=arm,
                    )
                    did_push_slide = True
                    rel_hdr = self._read_proprio()
                    rel_tcp = self._tcp_map_pos(rel_hdr, arm=arm)
                    placed_est[0] = float(rel_tcp[0]) + ux_p * 0.03
                    placed_est[1] = float(rel_tcp[1]) + uy_p * 0.03
                except _SkillBudgetExceeded as exc_p:
                    job.log.append(f"push-slide stroke hit budget ({exc_p}); continuing")
                    did_push_slide = True
        with self._lock:
            if prev_held and prev_held in self.objects:
                obj = self.objects[prev_held]
                half_h = float(obj.size[2]) / 2.0
                old_c = obj.center.copy()
                obj.center = placed_est.copy()
                delta_p = obj.center - old_c
                obj.bottom_z = sz - half_h
                obj.top_z = sz + half_h
                if obj.rim_z is not None:
                    obj.rim_z += float(delta_p[2])
                if obj.interior_z is not None:
                    obj.interior_z += float(delta_p[2])
                if obj.points is not None and len(obj.points) > 0:
                    obj.points = obj.points + delta_p
                obj.on = sup_id
                self._recent_placed = (prev_held, float(self.stamp), placed_est.copy(), obj.category)
            self._set_arm_held(arm, None, None)
            if arm is not None:
                self.gripper_states[arm]["holding"] = False
                self.gripper_states[arm]["state"] = "open"
            self._update_relations()
            self.version += 1

        retract_partial = False
        try:
            if has_front:
                fnx, fny = float(front_normal[0]), float(front_normal[1])
                clear_z = _cap_lift(max(approach_z, sz + 0.095), self.spec)
                rx0, ry0 = float(rel_tcp[0]), float(rel_tcp[1])
                ret_x, ret_y = rx0 + fnx * 0.38, ry0 + fny * 0.38
                ret_z = max(self.spec.lift_min, sz - 0.16) if approach_z >= 1.25 else approach_z
                if clear_z > sz + 0.015:
                    lift_clear_z = min(clear_z, sz + 0.085) if sz >= 1.20 else clear_z
                    # Lift straight vertically from actual release XY first so open fingers clear placed rim without dragging
                    self._move_world_xyz(
                        rx0, ry0, lift_clear_z,
                        wrist_yaw=wy, wrist_roll=wr, wrist_pitch=drop_pitch, tol=0.022,
                        allow_base_drive=False, max_steps_per_wp=14, arm=arm,
                    )
                    clear_z = float(self._tcp_map_pos(arm=arm)[2]) if sz >= 1.20 else clear_z
                job.log.append(f"retract horizontally out of opening to ({ret_x:.3f}, {ret_y:.3f})")
                self._move_world_xyz(
                    ret_x, ret_y, clear_z,
                    wrist_yaw=wy, wrist_roll=wr, wrist_pitch=drop_pitch, tol=0.025,
                    allow_base_drive=False, max_steps_per_wp=18, arm=arm,
                )
                if abs(ret_z - clear_z) > 0.05:
                    self._move_world_xyz(
                        ret_x, ret_y, ret_z,
                        wrist_yaw=wy, wrist_roll=wr, wrist_pitch=0.0, tol=0.024, allow_base_drive=False, arm=arm,
                    )
            else:
                if not did_push_slide:
                    ret_clear_z = approach_z
                    ret_x, ret_y = sx, sy
                    if is_short_container and sup_place_obj is not None:
                        rim_top = float(sup_place_obj.rim_z) if sup_place_obj.rim_z is not None else float(sup_place_obj.top_z)
                        ret_clear_z = _cap_lift(max(approach_z, rim_top + 0.14), self.spec)
                        if self.fixed_base and self.is_dual_arm and (self._episode_horizon() or 9999) <= 120 and abs(sy) >= 0.38:
                            # Pull back slightly toward torso while lifting when outstretched near shoulder ceiling
                            ret_x = max(0.20, sx - 0.05)
                            ret_y = sy * 0.75
                            ret_clear_z = min(ret_clear_z, 0.92)
                    job.log.append(f"retract cleanly to z={ret_clear_z:.3f}m")
                    self._move_world_xyz(ret_x, ret_y, ret_clear_z, tol=0.022, allow_base_drive=False, arm=arm)
        except _SkillBudgetExceeded as exc:
            hdr_chk = self._read_proprio()
            grip_chk = (
                (self._extract_side_gripper(hdr_chk, arm) or self.gripper_states.get(arm) or {})
                if arm
                else (hdr_chk.get("gripper") or self.gripper_state)
            )
            still_holding = bool(self._arm_holding_check(grip_chk, arm) or grip_chk.get("holding") is True)
            if still_holding:
                raise
            retract_partial = True
            job.log.append(f"post-release retract stalled ({exc}); object already released (retract_partial=True)")

        pre_reobs_t = float(self.stamp)
        try:
            obs_t = self._safe_post_motion_reobserve(run_vlm=False)
        except _SkillBudgetExceeded:
            if not retract_partial:
                raise
            obs_t = None
        hdr_after = self._read_proprio()
        grip_after = (self._extract_side_gripper(hdr_after, arm) or self.gripper_states.get(arm) or {}) if arm else (hdr_after.get("gripper") or self.gripper_state)
        holding_after = bool(self._arm_holding_check(grip_after, arm) or grip_after.get("holding") is True)
        placed_arr = placed_est.copy()
        actual_on: str | None = None
        observed_placement = False
        with self._lock:
            p_obj = self.objects.get(prev_held) if prev_held else None
            if p_obj is not None and obs_t is not None and p_obj.last_seen > pre_reobs_t + 1e-4:
                placed_arr = p_obj.center.copy()
                observed_placement = True
                actual_on = p_obj.on

            off_target_m: float | None = None
            off_warning = ""
            on_target: bool | None = None
            if isinstance(sup_id, str) and sup_id in self.objects:
                dest_obj = self.objects[sup_id]
                off_target_m = round(float(math.hypot(float(placed_arr[0]) - float(dest_obj.center[0]),
                                                      float(placed_arr[1]) - float(dest_obj.center[1]))), 4)
                half_dx = max(0.03, float(dest_obj.size[0]) / 2.0)
                half_dy = max(0.03, float(dest_obj.size[1]) / 2.0)
                obj_hx = (float(p_obj.size[0]) / 2.0) if p_obj is not None else 0.0
                obj_hy = (float(p_obj.size[1]) / 2.0) if p_obj is not None else 0.0
                tol_x = max(0.035, half_dx - 0.5 * min(obj_hx, half_dx))
                tol_y = max(0.035, half_dy - 0.5 * min(obj_hy, half_dy))
                dx, dy = placed_arr[:2] - dest_obj.center[:2]
                c, sn = math.cos(dest_obj.yaw), math.sin(dest_obj.yaw)
                footprint_inside = abs(dx * c + dy * sn) <= tol_x and abs(dy * c - dx * sn) <= tol_y
                if observed_placement:
                    on_target = bool(actual_on == sup_id and footprint_inside)
                if on_target is False:
                    off_warning = f" OFF_TARGET(actual_on={actual_on!r}, off_target_m={off_target_m:.3f}m)"

        placed_pos = [round(float(v), 4) for v in placed_arr]
        fresh_verified = observed_placement and not holding_after and (sup_id is None or on_target is True)
        # A stationary simulation clock can leave a completed release without fresh visual evidence.
        completed = not retract_partial and not holding_after and obs_t is not None and on_target is not False
        job.state = "succeeded" if completed or fresh_verified else "failed"
        off_str = f", off_target_m={off_target_m:.3f}m" if off_target_m is not None else ""
        retract_str = ", retract_partial=True" if retract_partial else ""
        job.message = (
            f"{'placed' if fresh_verified else 'unverified placement of'} {prev_held or 'object'}" + (f" on {sup_id}" if sup_id else "")
            + f" (holding_after={holding_after}, placed_pos={placed_pos}{off_str}, actual_on={actual_on!r}, verified={fresh_verified}{retract_str}){off_warning}"
        )
        job.postcondition = {
            "released": prev_held,
            "on": sup_id,
            "into": bool(plan.get("into", False)),
            "spot": [round(ox_tgt, 4), round(oy_tgt, 4), round(sz, 4)],
            "gripSpot": [round(sx, 4), round(sy, 4), round(sz, 4)],
            "contactStop": contact_stopped,
            "holding_after": holding_after,
            "verified": fresh_verified,
            **({"requires_reobserve": True} if not fresh_verified else {}),
            "placed_pos": placed_pos,
            "off_target_m": off_target_m,
            "actual_on": actual_on,
            **({"retract_partial": True} if retract_partial else {}),
            **({"on_target": on_target} if on_target is not None else {}),
            **({"arm": arm} if self.is_dual_arm and arm else {}),
        }

    def _fixed_base_top_clear_approach(
        self,
        tx: float,
        ty: float,
        target_z: float,
        clear_z: float,
        *,
        wrist_yaw: float = 0.0,
        wrist_roll: float = 0.0,
        wrist_pitch: float = 0.0,
        tol: float = 0.018,
        arm: str | None = None,
    ) -> float:
        """Lift above obstacle clearance before moving in XY to fixed-base standoff, then descend vertically."""
        top_z = min(self.spec.lift_max, max(float(target_z) + 0.08, float(clear_z)))
        cur = self._tcp_map_pos(arm=arm)
        if math.hypot(tx - float(cur[0]), ty - float(cur[1])) > 0.04 and float(cur[2]) < top_z - 0.02:
            self._move_world_xyz(
                float(cur[0]), float(cur[1]), top_z,
                wrist_yaw=wrist_yaw, wrist_roll=wrist_roll, wrist_pitch=wrist_pitch,
                tol=0.022, allow_base_drive=False, step_m=0.16, arm=arm,
            )
        if top_z > float(target_z) + 0.02:
            self._move_world_xyz(
                tx, ty, top_z,
                wrist_yaw=wrist_yaw, wrist_roll=wrist_roll, wrist_pitch=wrist_pitch,
                tol=0.020, allow_base_drive=False, step_m=0.16, arm=arm,
            )
        self._move_world_xyz(
            tx, ty, target_z,
            wrist_yaw=wrist_yaw, wrist_roll=wrist_roll, wrist_pitch=wrist_pitch,
            tol=tol, allow_base_drive=False, step_m=0.10, arm=arm,
        )
        return top_z

    def _fixed_base_top_clear_retract(
        self,
        from_x: float,
        from_y: float,
        ret_x: float,
        ret_y: float,
        target_z: float,
        top_z: float,
        *,
        wrist_yaw: float = 0.0,
        wrist_roll: float = 0.0,
        wrist_pitch: float = 0.0,
        tol: float = 0.022,
        arm: str | None = None,
    ) -> None:
        """Lift above obstacle clearance before retracting horizontally so open fingers never snag handles."""
        if top_z > float(target_z) + 0.02:
            self._move_world_xyz(
                from_x, from_y, top_z,
                wrist_yaw=wrist_yaw, wrist_roll=wrist_roll, wrist_pitch=wrist_pitch,
                tol=tol, allow_base_drive=False, step_m=0.12, arm=arm,
            )
            self._move_world_xyz(
                ret_x, ret_y, top_z,
                wrist_yaw=wrist_yaw, wrist_roll=wrist_roll, wrist_pitch=wrist_pitch,
                tol=tol, allow_base_drive=False, step_m=0.16, arm=arm,
            )
        else:
            self._move_world_xyz(
                ret_x, ret_y, target_z,
                wrist_yaw=wrist_yaw, wrist_roll=wrist_roll, wrist_pitch=wrist_pitch,
                tol=tol, allow_base_drive=False, step_m=0.14, arm=arm,
            )

    def _execute_open_close(self, job: _SkillJob, skill: str, plan: dict) -> None:
        tid = plan["target"]
        with self._lock:
            obj = self.objects[tid]
            cat = obj.category
            before_pos = obj.center.copy()

        if plan.get("controlKind") == "lever" or self._is_lever_control(obj):
            self._active_motion_tid = tid
            try:
                self._execute_lever_actuation(job, skill, plan, tid, obj)
            finally:
                self._active_motion_tid = None
            return

        if not _cat_matches_any(cat, _OPENABLE_CATS) and _is_pure_pressable_obj(obj):
            self._execute_press(job, skill, plan)
            return

        hx, hy, hz, nx, ny = self._resolve_open_handle(obj, prefer_protrusion=(skill == "open"), allow_sam=False)
        if skill == "open" and _is_drawer_cat(cat):
            hz = self._drawer_pull_height(obj)

        self._active_motion_tid = tid
        try:
            self._run_open_close_impl(job, skill, plan, tid, obj, cat, before_pos, hx, hy, hz, nx, ny)
        finally:
            self._active_motion_tid = None

    def _run_open_close_impl(
        self,
        job: _SkillJob,
        skill: str,
        plan: dict,
        tid: str,
        obj: _TrackedObject,
        cat: str,
        before_pos: np.ndarray,
        hx: float,
        hy: float,
        hz: float,
        nx: float,
        ny: float,
    ) -> None:
        if plan.get("controlKind") == "lever" or self._is_lever_control(obj):
            self._execute_lever_actuation(job, skill, plan, tid, obj)
            return

        arm: str | None = (
            self._select_arm_for_target((hx, hy, hz), requested_arm=plan.get("arm", "auto"), action=skill)
            if self.is_dual_arm
            else None
        )
        if arm is not None:
            self.active_arm = arm

        is_drawer_close = (skill == "close" and _is_drawer_cat(cat))
        is_drawer_open = (skill == "open" and _is_drawer_cat(cat))
        is_upper_door_open = (skill == "open" and hz >= 1.20 and not _is_drawer_cat(cat))
        orig_top_z = float(obj.top_z)
        orig_bottom_z = float(obj.bottom_z)
        drawer_has_pull_band = float(obj.size[2]) >= 0.03 and orig_top_z - orig_bottom_z >= 0.02
        drawer_pull_z = hz

        def _bound_pull_height(height: float) -> float:
            if not is_drawer_open:
                return height
            if not drawer_has_pull_band:
                return drawer_pull_z
            return min(max(height, orig_bottom_z + 0.01), orig_top_z - 0.01)

        def _orient_close_door_normal(door_o: _TrackedObject, cnx: float, cny: float) -> tuple[float, float]:
            """For a thin swung-open cabinet door, push broad face (-n) toward the parent cabinet center, never end-on or outward."""
            if skill != "close" or _is_drawer_cat(door_o.category) or self.fixed_base:
                return cnx, cny
            d_min_xy = float(min(door_o.size[0], door_o.size[1]))
            d_max_xy = float(max(door_o.size[0], door_o.size[1]))
            if not (d_min_xy <= 0.14 and d_max_xy >= 0.16 and float(door_o.size[2]) >= 0.22):
                return cnx, cny
            raw_nx, raw_ny = cnx, cny
            # Compute broad face normal perpendicular to the door's long horizontal axis
            dyaw = float(door_o.yaw)
            if float(door_o.size[0]) >= float(door_o.size[1]):
                long_ax = (math.cos(dyaw), math.sin(dyaw))
                broad_n = (-math.sin(dyaw), math.cos(dyaw))
            else:
                long_ax = (-math.sin(dyaw), math.cos(dyaw))
                broad_n = (math.cos(dyaw), math.sin(dyaw))
            # If current normal is pushing end-on along the door's long axis (zero torque into hinge), switch to broad face normal
            switched_broad = abs(cnx * long_ax[0] + cny * long_ax[1]) > 0.65
            if switched_broad:
                # Start with the sign aligned with raw normal (or robot open side) before comparing cabinet direction
                if broad_n[0] * raw_nx + broad_n[1] * raw_ny < 0.0:
                    broad_n = (-broad_n[0], -broad_n[1])
                cnx, cny = broad_n
            best_cab = None
            best_dist = 0.90
            with self._lock:
                cands = list(self.objects.values())
            for cand in cands:
                if cand.id == door_o.id:
                    continue
                if not (_cat_matches_any(cand.category, frozenset({"cabinet", "upper_cabinet", "lower_cabinet", "cupboard", "open_cabinet"})) or _is_shelf_cat(cand.category)):
                    continue
                if float(max(cand.size[0], cand.size[1])) < 0.45:
                    continue
                if abs(float(cand.center[2]) - float(door_o.center[2])) > 0.45:
                    continue
                dist_c = math.hypot(float(cand.center[0]) - float(door_o.center[0]), float(cand.center[1]) - float(door_o.center[1]))
                if dist_c < best_dist:
                    best_dist = dist_c
                    best_cab = cand
            if best_cab is not None:
                to_cx = float(best_cab.center[0]) - float(door_o.center[0])
                to_cy = float(best_cab.center[1]) - float(door_o.center[1])
                # Explicitly compare both signs (+n vs -n) so arbitrary broad_n sign never traps in a deadzone
                dot_pos = (-cnx) * to_cx + (-cny) * to_cy
                dot_neg = (+cnx) * to_cx + (+cny) * to_cy
                if dot_neg > dot_pos + 0.04:
                    return -cnx, -cny
                if dot_pos > dot_neg + 0.04:
                    return cnx, cny
                # Ambiguous cabinet center: keep sign aligned with raw normal
                if cnx * raw_nx + cny * raw_ny < 0.0:
                    return -cnx, -cny
            return cnx, cny

        orig_nx_raw, orig_ny_raw = nx, ny
        nx, ny = _orient_close_door_normal(obj, nx, ny)
        swung_broad_door = bool(skill == "close" and (nx * orig_nx_raw + ny * orig_ny_raw) < 0.70)
        orig_hx, orig_hy, orig_hz, orig_nx, orig_ny = hx, hy, hz, nx, ny
        door_reach_tol = 0.32 if is_upper_door_open else max(0.45, float(max(obj.size[0], obj.size[1])) + 0.14)

        def _accept_refresh(nhx: float, nhy: float, nhz: float, nnx: float, nny: float) -> bool:
            if not is_drawer_close:
                return math.hypot(nhx - hx, nhy - hy) <= door_reach_tol
            dx_r = nhx - orig_hx
            dy_r = nhy - orig_hy
            lat_shift = abs(dx_r * (-orig_ny) + dy_r * orig_nx)
            nrm_shift = abs(dx_r * orig_nx + dy_r * orig_ny)
            z_shift = abs(nhz - orig_hz)
            n_dot = orig_nx * nnx + orig_ny * nny
            return (lat_shift <= 0.09 and nrm_shift <= 0.18 and z_shift <= 0.08 and n_dot >= 0.70)

        if callable(getattr(self.link, "sensors", None)) and (self.stamp - float(obj.last_seen)) > 2.5:
            try:
                self._refresh_perception(run_crops=False, run_vlm=False)
                with self._lock:
                    cur_obj = self.objects.get(tid)
                if cur_obj is not None:
                    obj = cur_obj
                    nhx, nhy, nhz, nnx, nny = self._resolve_open_handle(
                        obj, prefer_protrusion=(skill == "open"), allow_sam=(skill == "open")
                    )
                    nnx, nny = _orient_close_door_normal(obj, nnx, nny)
                    if _accept_refresh(nhx, nhy, nhz, nnx, nny):
                        hx, hy, hz, nx, ny = nhx, nhy, drawer_pull_z if is_drawer_open else nhz, nnx, nny
            except (_EpisodeEnded, _SkillAborted):
                raise
            except Exception:
                pass

        if skill == "close":
            self._set_gripper("close", arm=arm)

        if not self.fixed_base:
            hz_stand = min(hz, self.spec.lift_max - 0.27) if self.is_dual_arm else hz
            use_standoff = not is_upper_door_open
            bx, by, byaw = self._compute_stand_base(
                hx, hy, target_z=hz_stand, normal_xy=(nx, ny), prefer_standoff=use_standoff, arm=arm
            )
            drive_ok = True
            if skill == "close":
                drive_ok = self._drive_clear_to_face(obj, bx, by, byaw, nx, ny)
            elif math.hypot(bx - self.odometry["x"], by - self.odometry["y"]) > 0.03 or abs(wrap_angle(byaw - self.odometry["yaw"])) > 0.08:
                drive_ok = self._drive_base(bx, by, byaw, max_steps=100)
            if not self._check_mobile_base_reach(job, skill, tid, hx, hy, hz, drive_ok, arm=arm):
                return
            with self._lock:
                cur_obj = self.objects.get(tid)
            if cur_obj is not None:
                obj = cur_obj
                nhx, nhy, nhz, nnx, nny = self._resolve_open_handle(
                    obj, prefer_protrusion=(skill == "open"), allow_sam=(skill == "open")
                )
                nnx, nny = _orient_close_door_normal(obj, nnx, nny)
                shift1 = math.hypot(nhx - hx, nhy - hy)
                if _accept_refresh(nhx, nhy, nhz, nnx, nny):
                    hx, hy, hz, nx, ny = nhx, nhy, drawer_pull_z if is_drawer_open else nhz, nnx, nny
                    if shift1 > 0.06 and skill == "open":
                        nbx, nby, nbyaw = self._compute_stand_base(
                            hx, hy, target_z=hz, normal_xy=(nx, ny), prefer_standoff=use_standoff, arm=arm
                        )
                        drive_ok1 = self._drive_base(nbx, nby, nbyaw, max_steps=100)
                        if not self._check_mobile_base_reach(job, skill, tid, hx, hy, hz, drive_ok1, arm=arm):
                            return
            self._align_base_lateral(hx, hy, arm=arm)
            self._safe_post_motion_reobserve(run_vlm=False)
            with self._lock:
                cur_obj = self.objects.get(tid)
            if cur_obj is not None:
                obj = cur_obj
                before_pos = obj.center.copy()
                nhx, nhy, nhz, nnx, nny = self._resolve_open_handle(
                    obj, prefer_protrusion=(skill == "open"), allow_sam=(skill == "open")
                )
                nnx, nny = _orient_close_door_normal(obj, nnx, nny)
                shift2 = math.hypot(nhx - hx, nhy - hy)
                if _accept_refresh(nhx, nhy, nhz, nnx, nny):
                    hx, hy, hz, nx, ny = nhx, nhy, drawer_pull_z if is_drawer_open else nhz, nnx, nny
                    if shift2 > 0.06 and skill == "open":
                        nbx, nby, nbyaw = self._compute_stand_base(
                            hx, hy, target_z=hz, normal_xy=(nx, ny), prefer_standoff=use_standoff, arm=arm
                        )
                        drive_ok2 = self._drive_base(nbx, nby, nbyaw, max_steps=100)
                        if not self._check_mobile_base_reach(job, skill, tid, hx, hy, hz, drive_ok2, arm=arm):
                            return
                        self._align_base_lateral(hx, hy, arm=arm)
                        if shift2 > 0.08:
                            self._safe_post_motion_reobserve(run_vlm=False)
                            with self._lock:
                                cur_obj2 = self.objects.get(tid)
                            if cur_obj2 is not None:
                                obj = cur_obj2
                                before_pos = obj.center.copy()
                                nh2x, nh2y, nh2z, nn2x, nn2y = self._resolve_open_handle(
                                    obj, prefer_protrusion=True, allow_sam=True
                                )
                                shift3 = math.hypot(nh2x - hx, nh2y - hy)
                                if shift3 <= 0.14:
                                    hx, hy, hz, nx, ny = nh2x, nh2y, drawer_pull_z if is_drawer_open else nh2z, nn2x, nn2y
                                    if shift3 > 0.06:
                                        n2bx, n2by, n2byaw = self._compute_stand_base(
                                            hx, hy, target_z=hz, normal_xy=(nx, ny), prefer_standoff=True, arm=arm
                                        )
                                        drive_ok3 = self._drive_base(n2bx, n2by, n2byaw, max_steps=100)
                                        if not self._check_mobile_base_reach(job, skill, tid, hx, hy, hz, drive_ok3, arm=arm):
                                            return
                                    if shift3 > 0.015:
                                        self._align_base_lateral(hx, hy, arm=arm)
                    elif shift2 > 0.015:
                        self._align_base_lateral(hx, hy, arm=arm)

        before_pos = obj.center.copy()
        yaw_now = float(self.odometry["yaw"])
        reach_at = self._planar_reach_at(hx, hy, arm=arm)
        ux, uy = -nx, -ny
        disp = 0.0
        n_vec = np.array([nx, ny], float)
        before_front_p = (
            float(np.percentile(obj.points[:, :2] @ n_vec, 95))
            if (obj.points is not None and len(obj.points) >= 6) else None
        )
        before_med_p = (
            float(np.percentile(obj.points[:, :2] @ n_vec, 50))
            if (obj.points is not None and len(obj.points) >= 6) else None
        )

        def _measure_disp(is_open: bool) -> float:
            return self._measure_articulation_disp(
                tid,
                before_pos,
                n_vec,
                is_open=is_open,
                cat=cat,
                before_front_p=before_front_p,
                before_med_p=before_med_p,
            )

        def _measure_drawer_protrusion() -> float | None:
            return self._measure_drawer_protrusion_for(tid, n_vec, cat=cat)

        is_hinged_cabinet_door = (
            not _is_drawer_cat(cat)
            and (
                _cat_matches_any(cat, frozenset({"cabinet_door", "cabinet_doors", "open_cabinet_door", "closed_cabinet_door", "door", "cabinet", "upper_cabinet", "lower_cabinet"}))
                or "cabinet" in str(cat).lower()
                or "door" in str(cat).lower()
            )
        )
        remaining_protrusion: float | None = 0.0
        if skill == "close":
            wy_c, wp_c, wr_c = self._forward_poke_posture(hz)
            if self.fixed_base and (not self.fixed_heading or arm is not None):
                tip_ahead = 0.0
                if obj.points is not None and len(obj.points) >= 6:
                    rel_tip = float(np.percentile((obj.points[:, :2] - np.array([hx, hy])) @ n_vec, 99))
                    tip_ahead = max(0.0, min(rel_tip, 0.16))
                pre_x, pre_y = self._clamp_xy_to_reach(hx + nx * (0.14 + tip_ahead), hy + ny * (0.14 + tip_ahead), arm=arm)
                push_x, push_y = self._clamp_xy_to_reach(hx - nx * 0.22, hy - ny * 0.22, arm=arm)
                job.log.append(f"close {tid} (fixed-base xyz): standoff ({pre_x:.3f}, {pre_y:.3f}, {hz:.3f})")
                if self.spec.wrist_pitch_max < 0.25:
                    top_z_c = self._fixed_base_top_clear_approach(
                        pre_x, pre_y, hz, float(obj.top_z) + 0.05,
                        wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.018, arm=arm,
                    )
                    self._move_world_xyz(
                        push_x, push_y, hz,
                        wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.020, allow_base_drive=False, step_m=0.055, arm=arm,
                    )
                    if is_hinged_cabinet_door:
                        cur_tcp_c = self._tcp_map_pos(arm=arm)
                        seat_x, seat_y = self._clamp_xy_to_reach(float(cur_tcp_c[0]) + ux * 0.035, float(cur_tcp_c[1]) + uy * 0.035, arm=arm)
                        job.log.append(f"close {tid}: compliant flush-seat push +0.035m")
                        self._move_world_xyz(
                            seat_x, seat_y, hz,
                            wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c,
                            tol=0.012, contact_stop_xy=(float(cur_tcp_c[0]), float(cur_tcp_c[1]), ux, uy),
                            allow_base_drive=False, step_m=0.020, max_steps_per_wp=14, arm=arm,
                        )
                    self._set_gripper("open", arm=arm)
                    self._fixed_base_top_clear_retract(
                        push_x, push_y, pre_x, pre_y, hz, top_z_c,
                        wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.022, arm=arm,
                    )
                else:
                    self._move_world_xyz(
                        pre_x, pre_y, hz,
                        wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.018, allow_base_drive=False, step_m=0.14, arm=arm,
                    )
                    self._move_world_xyz(
                        push_x, push_y, hz,
                        wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.020, allow_base_drive=False, step_m=0.08, arm=arm,
                    )
                    if is_hinged_cabinet_door:
                        cur_tcp_c = self._tcp_map_pos(arm=arm)
                        seat_x, seat_y = self._clamp_xy_to_reach(float(cur_tcp_c[0]) + ux * 0.035, float(cur_tcp_c[1]) + uy * 0.035, arm=arm)
                        job.log.append(f"close {tid}: compliant flush-seat push +0.035m")
                        self._move_world_xyz(
                            seat_x, seat_y, hz,
                            wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c,
                            tol=0.012, contact_stop_xy=(float(cur_tcp_c[0]), float(cur_tcp_c[1]), ux, uy),
                            allow_base_drive=False, step_m=0.020, max_steps_per_wp=14, arm=arm,
                        )
                    self._set_gripper("open", arm=arm)
                    self._move_world_xyz(
                        pre_x, pre_y, hz,
                        wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.022, allow_base_drive=False, step_m=0.14, arm=arm,
                    )
            else:
                min_r_close = float(self.spec.reach_min)
                if not self.fixed_base and self.spec.grid_arm is not None and hz >= 1.20:
                    l_chk_c = min(max(float(hz), self.spec.lift_min), self.spec.lift_max)
                    vr_c = [float(r) for r in self.spec.grid_arm.axes["reach"] if self.spec.grid_arm.reachable(l_chk_c, r)]
                    if vr_c:
                        min_r_close = max(min_r_close, min(vr_c) + 0.04)
                    min_r_close = max(min_r_close, 0.28)
                    if reach_at < min_r_close + 0.06:
                        step_back = (min_r_close + 0.14) - reach_at
                        bx_sb = float(self.odometry["x"]) + nx * step_back
                        by_sb = float(self.odometry["y"]) + ny * step_back
                        job.log.append(f"close {tid}: backing up {step_back:.2f}m for high-door reach clearance")
                        self._drive_base(bx_sb, by_sb, yaw_now, max_steps=60)
                        yaw_now = float(self.odometry["yaw"])
                        reach_at = self._planar_reach_at(hx, hy, arm=arm)
                pre_r = max(min_r_close, reach_at - 0.14)
                job.log.append(f"close {tid}: poke standoff at ({hx:.3f}, {hy:.3f}, {hz:.3f}) wp={wp_c:.2f}")
                self._move_planar_pose(
                    yaw_now, pre_r, hz,
                    wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.022, step_m=0.25, max_steps_per_wp=20, arm=arm,
                )
                is_mobile_grid = (not self.fixed_base and self.spec.grid_arm is not None)
                push_stroke = 0.18 if is_mobile_grid else (0.34 if not self.fixed_base else 0.24)
                push_arm_r = min(self.spec.reach_max - 0.02, reach_at + push_stroke)
                self._move_planar_pose(
                    yaw_now, push_arm_r, hz,
                    wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c,
                    tol=0.020, step_m=0.06, max_steps_per_wp=22, arm=arm,
                )
                if is_mobile_grid:
                    bx0, by0 = float(self.odometry["x"]), float(self.odometry["y"])
                    n_adv = 8
                    adv_wps = [
                        {
                            "base": [bx0 + ux * (0.045 * k), by0 + uy * (0.045 * k), yaw_now],
                            "reach": push_arm_r,
                            "lift": hz,
                            "wrist_yaw": wy_c,
                            "wrist_roll": wr_c,
                            "wrist_pitch": wp_c,
                        }
                        for k in range(1, n_adv + 1)
                    ]
                    self._execute_synced_steps(
                        adv_wps, step_s=0.05, settle_ticks=3, stop_on_stall=True, arm=arm
                    )
                if is_hinged_cabinet_door:
                    cur_tcp_c = self._tcp_map_pos(arm=arm)
                    cur_r_c = float(self.joints.get("reach", push_arm_r))
                    seat_r = min(self.spec.reach_max - 0.01, cur_r_c + 0.035)
                    job.log.append(f"close {tid}: compliant flush-seat push +0.035m")
                    if seat_r > cur_r_c + 0.010:
                        self._move_planar_pose(
                            yaw_now, seat_r, hz,
                            wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c,
                            tol=0.012,
                            contact_stop_xy=(float(cur_tcp_c[0]), float(cur_tcp_c[1]), ux, uy),
                            step_m=0.020, max_steps_per_wp=14, arm=arm,
                        )
                    elif is_mobile_grid:
                        bx_s, by_s = float(self.odometry["x"]), float(self.odometry["y"])
                        seat_wps = [
                            {
                                "base": [bx_s + ux * (0.0175 * k), by_s + uy * (0.0175 * k), yaw_now],
                                "reach": seat_r,
                                "lift": hz,
                                "wrist_yaw": wy_c,
                                "wrist_roll": wr_c,
                                "wrist_pitch": wp_c,
                            }
                            for k in range(1, 3)
                        ]
                        self._execute_synced_steps(seat_wps, step_s=0.05, settle_ticks=3, stop_on_stall=True, arm=arm)
                self._set_gripper("open", arm=arm)
                self._move_planar_pose(
                    yaw_now, pre_r, hz,
                    wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.025, step_m=0.25, max_steps_per_wp=18, arm=arm,
                )

            self._safe_post_motion_reobserve(run_vlm=False)
            disp = _measure_disp(is_open=False)
            remaining_protrusion = _measure_drawer_protrusion()

            did_flush_follow = False

            def _run_hinged_flush_follow_through(cur_disp: float) -> float:
                nonlocal did_flush_follow
                did_flush_follow = True
                job.log.append(f"close {tid}: partial hinged swing disp={cur_disp:.3f}m; executing automatic flush follow-through")
                with self._lock:
                    cur_obj_f = self.objects.get(tid, obj)
                hx_f, hy_f, hz_f, nx_f, ny_f = hx - nx * cur_disp, hy - ny * cur_disp, hz, nx, ny
                try:
                    nhx_f, nhy_f, nhz_f, nnx_f, nny_f = self._resolve_open_handle(
                        cur_obj_f, prefer_protrusion=False, allow_sam=False
                    )
                    nnx_f, nny_f = _orient_close_door_normal(cur_obj_f, nnx_f, nny_f)
                    if math.hypot(nhx_f - hx, nhy_f - hy) <= 0.45:
                        hx_f, hy_f, hz_f, nx_f, ny_f = nhx_f, nhy_f, nhz_f, nnx_f, nny_f
                except Exception:
                    pass
                self._set_gripper("close", arm=arm)
                bx_fd, by_fd, byaw_fd = self._compute_stand_base(
                    hx_f, hy_f, target_z=hz_f, normal_xy=(nx_f, ny_f), prefer_standoff=True, arm=arm
                )
                self._drive_clear_to_face(cur_obj_f, bx_fd, by_fd, byaw_fd, nx_f, ny_f)
                self._align_base_lateral(hx_f, hy_f, arm=arm)
                yaw_f = float(self.odometry["yaw"])
                r_f = self._planar_reach_at(hx_f, hy_f, arm=arm)
                pre_rf = max(min_r_close, r_f - 0.12)
                push_rf = min(self.spec.reach_max - 0.015, r_f + 0.16)
                ux_f, uy_f = -nx_f, -ny_f
                self._move_planar_pose(
                    yaw_f, pre_rf, hz_f,
                    wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.022, step_m=0.25, max_steps_per_wp=16, arm=arm,
                )
                self._move_planar_pose(
                    yaw_f, push_rf, hz_f,
                    wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.020, step_m=0.07, max_steps_per_wp=18, arm=arm,
                )
                bx_f, by_f = float(self.odometry["x"]), float(self.odometry["y"])
                adv_f = [
                    {
                        "base": [bx_f + ux_f * (0.04 * k), by_f + uy_f * (0.04 * k), yaw_f],
                        "reach": push_rf,
                        "lift": hz_f,
                        "wrist_yaw": wy_c,
                        "wrist_roll": wr_c,
                        "wrist_pitch": wp_c,
                    }
                    for k in range(1, 7)
                ]
                self._execute_synced_steps(adv_f, step_s=0.05, settle_ticks=3, stop_on_stall=True, arm=arm)
                cur_tcp_f = self._tcp_map_pos(arm=arm)
                cur_r_f = float(self.joints.get("reach", push_rf))
                seat_rf = min(self.spec.reach_max - 0.01, cur_r_f + 0.035)
                if seat_rf > cur_r_f + 0.010:
                    self._move_planar_pose(
                        yaw_f, seat_rf, hz_f,
                        wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c,
                        tol=0.012,
                        contact_stop_xy=(float(cur_tcp_f[0]), float(cur_tcp_f[1]), ux_f, uy_f),
                        step_m=0.020, max_steps_per_wp=12, arm=arm,
                    )
                self._set_gripper("open", arm=arm)
                self._move_planar_pose(
                    yaw_f, pre_rf, hz_f,
                    wrist_yaw=wy_c, wrist_roll=wr_c, wrist_pitch=wp_c, tol=0.025, step_m=0.25, max_steps_per_wp=16, arm=arm,
                )
                self._safe_post_motion_reobserve(run_vlm=False)
                return max(cur_disp, _measure_disp(is_open=False))

            # Single-shot automatic flush follow-through when a hinged cabinet door swung partway or started wide-open (broad-face)
            if (
                is_hinged_cabinet_door
                and not self.fixed_base
                and self.spec.grid_arm is not None
                and (0.06 <= disp < 0.22 or (swung_broad_door and disp >= 0.06))
            ):
                disp = _run_hinged_flush_follow_through(disp)

            # Fallback if first push barely moved target or drawer is still visually protruding / unverified
            close_fb_thresh = 0.08 if (_is_drawer_cat(cat) and not self.fixed_base) else 0.02
            drawer_already_flush = _is_drawer_cat(cat) and remaining_protrusion is not None and remaining_protrusion <= 0.015
            protrusion_fb = _is_drawer_cat(cat) and (
                (remaining_protrusion is not None and remaining_protrusion > 0.045)
                or (remaining_protrusion is None and disp < close_fb_thresh)
            )
            if (disp < close_fb_thresh and not drawer_already_flush) or protrusion_fb:
                prot_txt = "unverified" if remaining_protrusion is None else f"{remaining_protrusion:.3f}m"
                job.log.append(
                    f"close {tid}: first push disp={disp:.3f}m protrusion={prot_txt}; "
                    f"grasping handle to push inward"
                )
                with self._lock:
                    cur_obj = self.objects.get(tid, obj)
                ghx, ghy, ghz, gnx, gny = self._resolve_open_handle(
                    cur_obj, prefer_protrusion=True, allow_sam=_is_drawer_cat(cur_obj.category)
                )
                if _is_drawer_cat(cur_obj.category) and not _is_handle_cat(cur_obj.category):
                    if cur_obj.handle_z is not None:
                        ghz = float(cur_obj.handle_z)
                    else:
                        ghz = min(max(ghz, float(cur_obj.bottom_z) + 0.035), float(cur_obj.top_z) - 0.015)
                _, wy_g, wp_g, wr_g = self._classify_open_posture(cur_obj, ghx, ghy, ghz, gnx, gny)
                if self.fixed_base and (not self.fixed_heading or arm is not None):
                    gpre_x, gpre_y = self._clamp_xy_to_reach(ghx + gnx * 0.14, ghy + gny * 0.14, arm=arm)
                    geng_x, geng_y = self._clamp_xy_to_reach(ghx - gnx * 0.018, ghy - gny * 0.018, arm=arm)
                    gpush_x, gpush_y = self._clamp_xy_to_reach(ghx - gnx * 0.22, ghy - gny * 0.22, arm=arm)
                    self._set_gripper("open", arm=arm)
                    if self.spec.wrist_pitch_max < 0.25:
                        top_z_g = self._fixed_base_top_clear_approach(
                            gpre_x, gpre_y, ghz, float(cur_obj.top_z) + 0.05,
                            wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.020, arm=arm,
                        )
                    else:
                        top_z_g = ghz
                        self._move_world_xyz(gpre_x, gpre_y, ghz, wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.020, allow_base_drive=False, step_m=0.16, arm=arm)
                    self._move_world_xyz(geng_x, geng_y, ghz, wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.014, allow_base_drive=False, step_m=0.08, arm=arm)
                    self._set_gripper("close", arm=arm)
                    self._move_world_xyz(gpush_x, gpush_y, ghz, wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.020, allow_base_drive=False, step_m=0.055, arm=arm)
                    self._set_gripper("open", arm=arm)
                    if self.spec.wrist_pitch_max < 0.25:
                        self._fixed_base_top_clear_retract(
                            gpush_x, gpush_y, gpre_x, gpre_y, ghz, top_z_g,
                            wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.024, arm=arm,
                        )
                    else:
                        self._move_world_xyz(gpre_x, gpre_y, ghz, wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.024, allow_base_drive=False, step_m=0.16, arm=arm)
                else:
                    if not self.fixed_base:
                        self._align_base_lateral(ghx, ghy, arm=arm)
                    yaw_g = float(self.odometry["yaw"])
                    reach_g = self._planar_reach_at(ghx, ghy, arm=arm)
                    lead_r = reach_g
                    if _is_drawer_cat(cur_obj.category) and cur_obj.points is not None and len(cur_obj.points) >= 6:
                        gn_vec = np.array([gnx, gny], float)
                        gh_proj = float((np.array([ghx, ghy]) - cur_obj.center[:2]) @ gn_vec)
                        lead_p = float(np.percentile((cur_obj.points[:, :2] - cur_obj.center[:2]) @ gn_vec, 97))
                        if lead_p > gh_proj:
                            lead_r = min(
                                reach_g,
                                self._planar_reach_at(
                                    ghx + gnx * (lead_p - gh_proj),
                                    ghy + gny * (lead_p - gh_proj),
                                    arm=arm,
                                ),
                            )
                    pre_rg = max(self.spec.reach_min, min(reach_g, lead_r) - 0.12)
                    eng_rg = min(self.spec.reach_max, reach_g + 0.015)
                    self._set_gripper("open", arm=arm)
                    self._move_planar_pose(
                        yaw_g, pre_rg, ghz,
                        wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.020, step_m=0.28, max_steps_per_wp=16, arm=arm,
                    )
                    self._move_planar_pose(
                        yaw_g, eng_rg, ghz,
                        wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.014, step_m=0.16, max_steps_per_wp=16, arm=arm,
                    )
                    last_grip_c = self._set_gripper("close", arm=arm)
                    if last_grip_c.get("holding") is False and _is_drawer_cat(cur_obj.category):
                        c_probes: list[tuple[float, float]] = [
                            (max(self.spec.reach_min, lead_r - 0.055), ghz),
                            (eng_rg, min(self.spec.lift_max, ghz + 0.025)),
                        ]
                        seen_c: set[tuple[int, int]] = set()
                        for pr_r, pr_z in c_probes:
                            key_p = (int(round(pr_r * 200)), int(round(pr_z * 200)))
                            if key_p in seen_c:
                                continue
                            seen_c.add(key_p)
                            pre_probe = max(self.spec.reach_min, min(pre_rg, pr_r - 0.075))
                            self._set_gripper("open", arm=arm)
                            self._move_planar_pose(
                                yaw_g, pre_probe, pr_z,
                                wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.020, step_m=0.30, max_steps_per_wp=14, arm=arm,
                            )
                            self._move_planar_pose(
                                yaw_g, pr_r, pr_z,
                                wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.014, step_m=0.18, max_steps_per_wp=14, arm=arm,
                            )
                            last_grip_c = self._set_gripper("close", arm=arm)
                            if last_grip_c.get("holding") is not False:
                                ghz = pr_z
                                reach_g = pr_r
                                break
                    push_ext = 0.34 if (not self.fixed_base and self.spec.grid_arm is None) else 0.28
                    push_rg = min(self.spec.reach_max - 0.015, reach_g + push_ext)
                    self._move_planar_pose(
                        yaw_g, push_rg, ghz,
                        wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.020, step_m=0.06, max_steps_per_wp=22, arm=arm,
                    )
                    if not self.fixed_base:
                        ux_g, uy_g = -gnx, -gny
                        bx_g, by_g = float(self.odometry["x"]), float(self.odometry["y"])
                        push_wps = [
                            {
                                "base": [bx_g + ux_g * (0.04 * k), by_g + uy_g * (0.04 * k), yaw_g],
                                "reach": push_rg,
                                "lift": ghz,
                                "wrist_yaw": wy_g,
                                "wrist_roll": wr_g,
                                "wrist_pitch": wp_g,
                            }
                            for k in range(1, 7)
                        ]
                        self._execute_synced_steps(push_wps, step_s=0.05, settle_ticks=3, stop_on_stall=True, arm=arm)
                    self._set_gripper("open", arm=arm)
                    self._move_planar_pose(
                        yaw_g, pre_rg, ghz,
                        wrist_yaw=wy_g, wrist_roll=wr_g, wrist_pitch=wp_g, tol=0.024, step_m=0.20, max_steps_per_wp=22, arm=arm,
                    )
                self._safe_post_motion_reobserve(run_vlm=False)
                disp = _measure_disp(is_open=False)
                remaining_protrusion = _measure_drawer_protrusion()
                if (
                    is_hinged_cabinet_door
                    and swung_broad_door
                    and not did_flush_follow
                    and not self.fixed_base
                    and self.spec.grid_arm is not None
                    and disp >= 0.06
                ):
                    disp = _run_hinged_flush_follow_through(disp)
        else:
            is_linear, wy_o, wp_o, wr_o = self._classify_open_posture(obj, hx, hy, hz, nx, ny)
            if self.fixed_base and not self.fixed_heading and self.spec.wrist_pitch_max < 0.25 and arm is None:
                top_z = min(self.spec.lift_max, max(hz + 0.14, float(obj.top_z) + 0.05))
                job.log.append(
                    f"open {tid} (fixed-base top-down): handle ({hx:.3f}, {hy:.3f}, {hz:.3f}) n=({nx:.2f},{ny:.2f})"
                )

                def _fixed_top_pull(
                    tx_h: float, ty_h: float, pull_z: float, *, close_grip: bool, seat_depth: float = 0.0,
                ) -> None:
                    tx_c, ty_c = self._clamp_xy_to_reach(tx_h, ty_h, arm=arm)
                    hook_z = min(max(_bound_pull_height(pull_z), self.spec.lift_min), self.spec.lift_max)
                    self._set_gripper("open", arm=arm)
                    self._move_world_xyz(
                        tx_c, ty_c, top_z,
                        wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.018, allow_base_drive=False, step_m=0.16, arm=arm,
                    )
                    self._move_world_xyz(
                        tx_c, ty_c, hook_z,
                        wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.012, allow_base_drive=False, step_m=0.06, arm=arm,
                    )
                    if seat_depth:
                        tx_c, ty_c = self._clamp_xy_to_reach(tx_h - nx * seat_depth, ty_h - ny * seat_depth, arm=arm)
                        self._move_world_xyz(
                            tx_c, ty_c, hook_z,
                            wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.012, allow_base_drive=False, step_m=0.06, arm=arm,
                        )
                    if close_grip:
                        self._set_gripper("close", arm=arm)
                    px_end, py_end = tx_c, ty_c
                    for i in range(1, 7):
                        px_end, py_end = self._clamp_xy_to_reach(tx_c + nx * (0.24 * (i / 6.0)), ty_c + ny * (0.24 * (i / 6.0)), arm=arm)
                        self._move_world_xyz(
                            px_end, py_end, hook_z,
                            wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.016, allow_base_drive=False, step_m=0.08, arm=arm,
                        )
                    self._set_gripper("open", arm=arm)
                    self._move_world_xyz(
                        px_end, py_end, top_z,
                        wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.022, allow_base_drive=False, step_m=0.18, arm=arm,
                    )

                _fixed_top_pull(hx, hy, hz - 0.006, close_grip=True)
                self._safe_post_motion_reobserve(run_vlm=False)
                disp = _measure_disp(is_open=True)
                if is_drawer_open and disp < 0.04:
                    job.log.append(f"open {tid}: closed pull disp={disp:.3f}m; retrying 0.025m deeper")
                    _fixed_top_pull(hx, hy, drawer_pull_z, close_grip=True, seat_depth=0.025)
                    self._safe_post_motion_reobserve(run_vlm=False)
                    disp = max(disp, _measure_disp(is_open=True))
                if disp < 0.08:
                    job.log.append(f"open {tid}: closed pull disp={disp:.3f}m < 0.08m; retrying open-jaw hook")
                    hook_z = drawer_pull_z - 0.006 if is_drawer_open else hz - 0.015
                    _fixed_top_pull(hx - nx * 0.015, hy - ny * 0.015, hook_z, close_grip=False)
                    self._safe_post_motion_reobserve(run_vlm=True)
                    disp = _measure_disp(is_open=True)
                elif disp < 0.125:
                    # Near-threshold partial open: do a short follow-through pull from updated handle position
                    job.log.append(f"open {tid}: partial pull disp={disp:.3f}m < 0.125m; executing follow-through pull")
                    _fixed_top_pull(hx + nx * disp, hy + ny * disp, hz - 0.008, close_grip=True)
                    self._safe_post_motion_reobserve(run_vlm=True)
                    disp = max(disp, _measure_disp(is_open=True))
                else:
                    self._safe_post_motion_reobserve(run_vlm=True)
                if disp < 0.08:
                    job.state = "failed"
                    job.message = (
                        f"open failed on {tid}: handle did not slide "
                        f"(holding=False, handle_displacement_m={disp:.3f}m, partial_warning=True)"
                    )
                    job.postcondition = {
                        "target": tid,
                        "holding": False,
                        "displacementM": round(disp, 3),
                        "handle_displacement_m": round(disp, 4),
                        "partial_warning": True,
                        **({"arm": arm} if self.is_dual_arm and arm else {}),
                    }
                    return
            elif self.fixed_base and (is_drawer_open or not self.fixed_heading or arm is not None):
                pre_x, pre_y = self._clamp_xy_to_reach(hx + nx * 0.12, hy + ny * 0.12, arm=arm)
                job.log.append(f"open {tid} (fixed-base xyz): handle ({hx:.3f}, {hy:.3f}, {hz:.3f})")

                def _fixed_xyz_pull(depth: float, pull_z: float) -> None:
                    eng_x, eng_y = self._clamp_xy_to_reach(hx - nx * depth, hy - ny * depth, arm=arm)
                    self._set_gripper("open", arm=arm)
                    self._move_world_xyz(pre_x, pre_y, pull_z, wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.020, allow_base_drive=False, step_m=0.16, arm=arm)
                    self._move_world_xyz(eng_x, eng_y, pull_z, wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.014, allow_base_drive=False, step_m=0.10, arm=arm)
                    self._set_gripper("close", arm=arm)
                    for i in range(1, 7):
                        px_i, py_i = self._clamp_xy_to_reach(eng_x + nx * (0.24 * (i / 6.0)), eng_y + ny * (0.24 * (i / 6.0)), arm=arm)
                        self._move_world_xyz(px_i, py_i, pull_z, wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.016, allow_base_drive=False, step_m=0.08, arm=arm)
                    self._set_gripper("open", arm=arm)
                    ret_x, ret_y = self._clamp_xy_to_reach(eng_x + nx * 0.34, eng_y + ny * 0.34, arm=arm)
                    self._move_world_xyz(ret_x, ret_y, pull_z, wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.024, allow_base_drive=False, step_m=0.18, arm=arm)

                engage_depth = 0.018
                _fixed_xyz_pull(engage_depth, hz)
                self._safe_post_motion_reobserve(run_vlm=not is_drawer_open)
                disp = _measure_disp(is_open=True)
                if is_drawer_open:
                    if disp < 0.04:
                        job.log.append(f"open {tid}: closed pull disp={disp:.3f}m; retrying 0.025m deeper")
                        _fixed_xyz_pull(engage_depth + 0.025, drawer_pull_z)
                    self._safe_post_motion_reobserve(run_vlm=True)
                    disp = max(disp, _measure_disp(is_open=True))
                if disp < 0.08:
                    job.state = "failed"
                    job.message = (
                        f"open failed on {tid}: handle slipped "
                        f"(holding=False, handle_displacement_m={disp:.3f}m, partial_warning=True)"
                    )
                    job.postcondition = {
                        "target": tid,
                        "holding": False,
                        "displacementM": round(disp, 3),
                        "handle_displacement_m": round(disp, 4),
                        "partial_warning": True,
                        **({"arm": arm} if self.is_dual_arm and arm else {}),
                    }
                    return
            else:
                hinge_info = None
                if not is_linear and not self.fixed_base and self.spec.grid_arm is not None:
                    hinge_info = self._estimate_hinge_and_sign(obj, hx, hy, nx, ny)
                    if abs(wy_o - math.pi) < 0.05 and hinge_info[2] > 0.0:
                        wy_o = -math.pi
                    elif abs(wy_o + math.pi) < 0.05 and hinge_info[2] < 0.0:
                        wy_o = math.pi
                pre_r = max(self.spec.reach_min, reach_at - (0.14 if (not is_linear and not self.fixed_base) else 0.12))
                eng_r = min(self.spec.reach_max, reach_at + (0.024 if is_hinged_cabinet_door else (0.026 if (is_linear and not self.fixed_base) else 0.018)))
                job.log.append(
                    f"open {tid} ({'linear' if is_linear else 'arc'}): handle ({hx:.3f}, {hy:.3f}, {hz:.3f}) "
                    f"wy={wy_o:.2f} wp={wp_o:.2f} wr={wr_o:.2f}"
                )
                self._set_gripper("open", arm=arm)
                self._move_planar_pose(
                    yaw_now, pre_r, hz,
                    wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.020, step_m=0.25, max_steps_per_wp=(18 if is_linear else 28), arm=arm,
                )
                self._move_planar_pose(
                    yaw_now, eng_r, hz,
                    wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.014, step_m=0.14, max_steps_per_wp=(18 if is_linear else 26), arm=arm,
                )
                grip = self._set_gripper("close", arm=arm)
                last_grip = grip
                if grip.get("holding") is False:
                    retry_probes: list[tuple[float, float, float, float, float]] = []
                    if is_linear and not self.fixed_base:
                        lead_r_o = reach_at
                        if obj.points is not None and len(obj.points) >= 6:
                            hn_vec = np.array([nx, ny], float)
                            h_proj = float((np.array([hx, hy]) - obj.center[:2]) @ hn_vec)
                            lead_p = float(np.percentile((obj.points[:, :2] - obj.center[:2]) @ hn_vec, 97))
                            if lead_p > h_proj:
                                lead_r_o = min(
                                    reach_at,
                                    self._planar_reach_at(hx + nx * (lead_p - h_proj), hy + ny * (lead_p - h_proj), arm=arm),
                                )
                        rr_lin = min(self.spec.reach_max, max(reach_at, lead_r_o) + 0.026)
                        if self.spec.grid_arm is None:
                            retry_probes.append((wy_o, wp_o, wr_o, min(self.spec.reach_max, reach_at + 0.028), hz))
                        retry_probes.append((wy_o, wp_o, wr_o, rr_lin, max(self.spec.lift_min, hz - 0.024)))
                        retry_probes.append((wy_o, wp_o, wr_o, rr_lin, min(self.spec.lift_max, hz + 0.016)))
                        if self.spec.grid_arm is None and lead_r_o < reach_at - 0.012:
                            retry_probes.append((wy_o, wp_o, wr_o, max(self.spec.reach_min, lead_r_o - 0.022), hz))
                    elif abs(wr_o) > 0.5:
                        aw_y, aw_p, aw_r = self._forward_poke_posture(hz)
                        if hinge_info is not None and abs(aw_y - math.pi) < 0.05 and hinge_info[2] > 0.0:
                            aw_y = -math.pi
                        retry_probes.append((aw_y, aw_p, aw_r, min(self.spec.reach_max, reach_at + 0.022), hz))
                    elif not self.fixed_base and self.spec.grid_arm is not None:
                        if abs(wp_o) > 0.5:
                            wy_keep = (-math.pi if (hinge_info is not None and abs(wy_o - math.pi) < 0.05 and hinge_info[2] > 0.0) else wy_o)
                            retry_probes.append((wy_keep, wp_o, wr_o, min(self.spec.reach_max, reach_at + 0.038), hz))
                            retry_probes.append((wy_keep, wp_o, wr_o, min(self.spec.reach_max, reach_at + 0.028), max(self.spec.lift_min, hz - 0.026)))
                            retry_probes.append((wy_keep, wp_o, wr_o, min(self.spec.reach_max, reach_at + 0.028), min(self.spec.lift_max, hz + 0.024)))
                        retry_probes.append((math.pi / 2.0, 0.0, -math.pi / 2.0, min(self.spec.reach_max, reach_at + 0.030), hz))
                        retry_probes = retry_probes[:4]
                    else:
                        aw_y = 0.0 if abs(wy_o) > 0.5 else min(math.pi / 2.0, self.spec.wrist_yaw_max)
                        retry_probes.append((aw_y, 0.0, 0.0, min(self.spec.reach_max, reach_at + 0.020), hz))
                    for alt_wy, alt_wp, alt_wr, retry_r, retry_hz in retry_probes:
                        retry_hz = _bound_pull_height(retry_hz)
                        if hinge_info is not None and abs(alt_wy - math.pi) < 0.05 and hinge_info[2] > 0.0:
                            alt_wy = -math.pi
                        self._set_gripper("open", arm=arm)
                        self._move_planar_pose(
                            yaw_now, pre_r, retry_hz,
                            wrist_yaw=alt_wy, wrist_roll=alt_wr, wrist_pitch=alt_wp, tol=0.020, step_m=0.25, max_steps_per_wp=(16 if is_linear else 26), arm=arm,
                        )
                        self._move_planar_pose(
                            yaw_now, retry_r, retry_hz,
                            wrist_yaw=alt_wy, wrist_roll=alt_wr, wrist_pitch=alt_wp, tol=0.014, step_m=0.15, max_steps_per_wp=(16 if is_linear else 26), arm=arm,
                        )
                        last_grip = self._set_gripper("close", arm=arm)
                        wy_o, wp_o, wr_o, hz = alt_wy, alt_wp, alt_wr, retry_hz
                        if last_grip.get("holding") is not False:
                            break

                if last_grip.get("holding") is False:
                    self._set_gripper("open", arm=arm)
                    self._move_planar_pose(
                        yaw_now, pre_r, hz,
                        wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.025, step_m=0.30, max_steps_per_wp=22, arm=arm,
                    )
                    job.state = "failed"
                    job.message = f"open failed on {tid}: missed/slipped handle before pull (holding=False, handle_displacement_m=0.000m)"
                    job.postcondition = {
                        "target": tid,
                        "holding": False,
                        "displacementM": 0.0,
                        "handle_displacement_m": 0.0,
                        "partial_warning": True,
                        **({"arm": arm} if self.is_dual_arm and arm else {}),
                    }
                    return

                last_wy_open = wy_o
                last_yaw_open = yaw_now
                end_px, end_py, end_phi = hx, hy, 0.0
                slipped_early = False
                if is_linear or self.fixed_base or self.spec.grid_arm is None:
                    pull_arm = 0.18 if (not self.fixed_base and self.spec.grid_arm is not None) else 0.24
                    n_arm = 3 if (not self.fixed_base and self.spec.grid_arm is not None) else 6
                    r_cur = self._planar_reach_at(hx, hy, arm=arm)
                    for i in range(1, n_arm + 1):
                        r_step = max(self.spec.reach_min + 0.04, r_cur - pull_arm * (i / n_arm))
                        self._move_planar_pose(
                            yaw_now, r_step, hz,
                            wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.018, step_m=0.10, max_steps_per_wp=12, arm=arm,
                        )
                    if not self.fixed_base and self.spec.grid_arm is not None:
                        bx0, by0 = float(self.odometry["x"]), float(self.odometry["y"])
                        r_hold = max(self.spec.reach_min + 0.04, r_cur - pull_arm)
                        back_wps = [
                            {
                                "base": [bx0 + nx * (0.040 * k), by0 + ny * (0.040 * k), yaw_now],
                                "reach": max(self.spec.reach_min + 0.04, r_hold - 0.004 * k),
                                "lift": hz,
                                "wrist_yaw": wy_o,
                                "wrist_roll": wr_o,
                                "wrist_pitch": wp_o,
                            }
                            for k in range(1, 10)
                        ]
                        self._execute_synced_steps(back_wps, step_s=0.05, settle_ticks=1, track_base_tol=0.045, arm=arm)
                else:
                    hinge_info = hinge_info if hinge_info is not None else self._estimate_hinge_and_sign(obj, hx, hy, nx, ny)
                    hinge_x, hinge_y, arc_sgn = hinge_info
                    vx, vy = hx - hinge_x, hy - hinge_y
                    r0 = min(max(self._planar_reach_at(hx, hy, arm=arm), self.spec.reach_min + 0.08), self.spec.reach_max - 0.04)
                    wy_lim = max(0.75, float(self.spec.wrist_yaw_max))
                    wy_safe = max(0.50, wy_lim - 0.08)
                    base_arc_deg = 118.0 if is_hinged_cabinet_door else 96.0
                    hinge_rad = math.hypot(vx, vy)
                    if is_hinged_cabinet_door and hinge_rad > 0.08:
                        sin_half = min(0.95, 0.35 / (2.0 * hinge_rad))
                        req_deg = math.degrees(2.0 * math.asin(sin_half))
                        base_arc_deg = min(122.0, max(base_arc_deg, req_deg))
                    max_arc_rad = math.radians(base_arc_deg)
                    n_arc = 20 if is_hinged_cabinet_door else 22
                    arc_wps = []
                    end_px, end_py, end_phi = hx, hy, 0.0
                    tool_off_o = self._arm_tool_offset(arm)
                    lat_o = self._arm_lateral(arm)
                    for k in range(1, n_arc + 1):
                        frac = k / n_arc
                        phi = arc_sgn * frac * max_arc_rad
                        cp, sp = math.cos(phi), math.sin(phi)
                        px_k = hinge_x + cp * vx - sp * vy
                        py_k = hinge_y + sp * vx + cp * vy
                        r_k = min(max(self.spec.reach_min + 0.12, r0 - (0.010 if is_hinged_cabinet_door else 0.025) * frac), self.spec.reach_max - 0.06)
                        r_eff = tool_off_o + r_k
                        if abs(wy_o) > 1.8:
                            desired_wy = wy_o + phi
                            wy_arc = min(max(desired_wy, -math.pi), math.pi)
                            byaw_k = wrap_angle(yaw_now + (desired_wy - wy_arc))
                        else:
                            desired_wy = wy_o + phi
                            if abs(desired_wy) <= wy_safe:
                                wy_arc = desired_wy
                                byaw_k = yaw_now
                            else:
                                # Share excess door swing angle beyond wrist_yaw_max into base yaw
                                wy_arc = math.copysign(wy_safe, desired_wy)
                                byaw_k = wrap_angle(yaw_now + (desired_wy - wy_arc))
                        ck, sk = math.cos(byaw_k), math.sin(byaw_k)
                        bx_k = px_k - r_eff * ck + lat_o * sk
                        by_k = py_k - r_eff * sk - lat_o * ck
                        last_wy_open = wy_arc
                        last_yaw_open = byaw_k
                        end_px, end_py, end_phi = px_k, py_k, phi
                        arc_wps.append({
                            "base": [bx_k, by_k, byaw_k],
                            "reach": r_k,
                            "lift": hz,
                            "wrist_yaw": wy_arc,
                            "wrist_roll": wr_o,
                            "wrist_pitch": wp_o,
                        })
                    self._execute_synced_steps(
                        arc_wps,
                        step_s=0.05,
                        settle_ticks=(4 if is_hinged_cabinet_door else 3),
                        stop_on_grip_loss=(not is_hinged_cabinet_door),
                        track_base_tol=(0.022 if is_hinged_cabinet_door else 0.032),
                        max_settle_ticks=(6 if is_hinged_cabinet_door else 8),
                        arm=arm,
                    )

                held_end = self._arm_holding_check(None, arm) if arm else self._is_holding_now()
                self._set_gripper("open", arm=arm)
                if not is_linear and not self.fixed_base and self.spec.grid_arm is not None and abs(end_phi) > 0.15:
                    cp_e, sp_e = math.cos(end_phi), math.sin(end_phi)
                    out_nx = cp_e * nx - sp_e * ny
                    out_ny = sp_e * nx + cp_e * ny
                    self._move_world_xyz(
                        end_px + 0.12 * out_nx,
                        end_py + 0.12 * out_ny,
                        hz,
                        wrist_yaw=last_wy_open,
                        wrist_roll=wr_o,
                        wrist_pitch=wp_o,
                        tol=0.025,
                        allow_base_drive=False,
                        step_m=0.14,
                        arm=arm,
                    )
                else:
                    ret_r = max(self.spec.reach_min, float(self.joints.get("reach", pre_r)) - 0.16)
                    self._move_planar_pose(
                        last_yaw_open, ret_r, hz,
                        wrist_yaw=last_wy_open, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.025, step_m=0.30, max_steps_per_wp=22, arm=arm,
                    )

                self._safe_post_motion_reobserve(run_vlm=False)
                disp = _measure_disp(is_open=True)
                min_open_fail = 0.06 if is_hinged_cabinet_door else (0.105 if is_linear else 0.08)
                if (
                    not held_end
                    and disp < min_open_fail
                    and is_hinged_cabinet_door
                    and not is_linear
                    and not self.fixed_base
                    and self.spec.grid_arm is not None
                    and hinge_info is not None
                ):
                    # One-shot opposite-hinge-side retry when a double-door hinged cabinet slipped due to wrong hinge guess
                    with self._lock:
                        fresh_r2 = self.objects.get(tid)
                    hx2, hy2, hz2 = hx, hy, hz
                    if fresh_r2 is not None:
                        try:
                            nhx2, nhy2, nhz2, _, _ = self._resolve_open_handle(fresh_r2)
                            if math.hypot(nhx2 - hx, nhy2 - hy) <= 0.18:
                                hx2, hy2, hz2 = nhx2, nhy2, nhz2
                        except Exception:
                            pass
                    hx_h, hy_h, sgn_h = hinge_info
                    hinge_x2 = 2.0 * hx2 - hx_h
                    hinge_y2 = 2.0 * hy2 - hy_h
                    arc_sgn2 = -sgn_h
                    job.log.append(
                        f"open {tid}: hinged arc slip (disp={disp:.3f}m); retrying opposite hinge ({hinge_x2:.3f}, {hinge_y2:.3f}) sgn={arc_sgn2:+.0f}"
                    )
                    bx_r2, by_r2, byaw_r2 = self._compute_stand_base(
                        hx2, hy2, target_z=hz2, normal_xy=(nx, ny), prefer_standoff=(not is_upper_door_open), arm=arm
                    )
                    self._drive_base(bx_r2, by_r2, byaw_r2, max_steps=80)
                    self._align_base_lateral(hx2, hy2, arm=arm)
                    yaw_r2 = float(self.odometry["yaw"])
                    r_r2 = self._planar_reach_at(hx2, hy2, arm=arm)
                    pre_r2 = max(self.spec.reach_min, r_r2 - 0.12)
                    eng_r2 = min(self.spec.reach_max, r_r2 + 0.026)
                    wy_r2 = (-math.pi if (abs(wy_o - math.pi) < 0.05 and arc_sgn2 > 0.0) else (math.pi if (abs(wy_o + math.pi) < 0.05 and arc_sgn2 < 0.0) else wy_o))
                    self._set_gripper("open", arm=arm)
                    self._move_planar_pose(
                        yaw_r2, pre_r2, hz2,
                        wrist_yaw=wy_r2, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.020, step_m=0.25, max_steps_per_wp=22, arm=arm,
                    )
                    self._move_planar_pose(
                        yaw_r2, eng_r2, hz2,
                        wrist_yaw=wy_r2, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.014, step_m=0.14, max_steps_per_wp=22, arm=arm,
                    )
                    self._set_gripper("close", arm=arm)
                    vx2, vy2 = hx2 - hinge_x2, hy2 - hinge_y2
                    r0_2 = min(max(self._planar_reach_at(hx2, hy2, arm=arm), self.spec.reach_min + 0.08), self.spec.reach_max - 0.04)
                    wy_lim2 = max(0.75, float(self.spec.wrist_yaw_max))
                    wy_safe2 = max(0.50, wy_lim2 - 0.08)
                    max_arc2 = math.radians(118.0)
                    n_arc2 = 20
                    arc_wps2 = []
                    tool_off2 = self._arm_tool_offset(arm)
                    lat2 = self._arm_lateral(arm)
                    last_wy2, last_yaw2 = wy_r2, yaw_r2
                    end_px2, end_py2, end_phi2 = hx2, hy2, 0.0
                    for k in range(1, n_arc2 + 1):
                        frac = k / n_arc2
                        phi = arc_sgn2 * frac * max_arc2
                        cp, sp = math.cos(phi), math.sin(phi)
                        px_k = hinge_x2 + cp * vx2 - sp * vy2
                        py_k = hinge_y2 + sp * vx2 + cp * vy2
                        r_k = min(max(self.spec.reach_min + 0.12, r0_2 - 0.010 * frac), self.spec.reach_max - 0.06)
                        r_eff = tool_off2 + r_k
                        desired_wy = wy_r2 + phi
                        if abs(wy_r2) > 1.8:
                            wy_arc = min(max(desired_wy, -math.pi), math.pi)
                            byaw_k = wrap_angle(yaw_r2 + (desired_wy - wy_arc))
                        elif abs(desired_wy) <= wy_safe2:
                            wy_arc = desired_wy
                            byaw_k = yaw_r2
                        else:
                            wy_arc = math.copysign(wy_safe2, desired_wy)
                            byaw_k = wrap_angle(yaw_r2 + (desired_wy - wy_arc))
                        ck, sk = math.cos(byaw_k), math.sin(byaw_k)
                        bx_k = px_k - r_eff * ck + lat2 * sk
                        by_k = py_k - r_eff * sk - lat2 * ck
                        last_wy2, last_yaw2 = wy_arc, byaw_k
                        end_px2, end_py2, end_phi2 = px_k, py_k, phi
                        arc_wps2.append({
                            "base": [bx_k, by_k, byaw_k],
                            "reach": r_k,
                            "lift": hz2,
                            "wrist_yaw": wy_arc,
                            "wrist_roll": wr_o,
                            "wrist_pitch": wp_o,
                        })
                    self._execute_synced_steps(
                        arc_wps2, step_s=0.05, settle_ticks=4, stop_on_grip_loss=False,
                        track_base_tol=0.022, max_settle_ticks=6, arm=arm,
                    )
                    held_end = self._arm_holding_check(None, arm) if arm else self._is_holding_now()
                    self._set_gripper("open", arm=arm)
                    cp_e2, sp_e2 = math.cos(end_phi2), math.sin(end_phi2)
                    out_nx2 = cp_e2 * nx - sp_e2 * ny
                    out_ny2 = sp_e2 * nx + cp_e2 * ny
                    self._move_world_xyz(
                        end_px2 + 0.12 * out_nx2, end_py2 + 0.12 * out_ny2, hz2,
                        wrist_yaw=last_wy2, wrist_roll=wr_o, wrist_pitch=wp_o,
                        tol=0.025, allow_base_drive=False, step_m=0.14, arm=arm,
                    )
                    self._safe_post_motion_reobserve(run_vlm=False)
                    disp = max(disp, _measure_disp(is_open=True))
                if (
                    not held_end
                    and disp < min_open_fail
                    and is_linear
                    and not self.fixed_base
                    and self.spec.grid_arm is not None
                ):
                    # One-shot centered bar retry when a drawer handle slipped on first pull
                    z_hi_fb = min(0.835, orig_top_z - 0.018) if orig_top_z >= 0.78 else (orig_top_z - 0.015)
                    hz_fb = (
                        min(z_hi_fb, hz + 0.016)
                        if hz < z_hi_fb - 0.010
                        else max(orig_bottom_z + 0.025, min(z_hi_fb, hz - 0.012))
                    )
                    hz_fb = min(max(hz_fb, self.spec.lift_min), self.spec.lift_max)
                    # Keep front-face depth (advanced by any partial pull disp) while shifting laterally onto obj.center
                    tx_d, ty_d = -ny, nx
                    lat_d = (float(obj.center[0]) - hx) * tx_d + (float(obj.center[1]) - hy) * ty_d
                    pull_adv = min(max(0.0, disp), 0.12)
                    cx_fb = float(hx) + tx_d * lat_d + nx * pull_adv
                    cy_fb = float(hy) + ty_d * lat_d + ny * pull_adv
                    job.log.append(f"open {tid}: linear slip (disp={disp:.3f}m); retrying centered handle ({cx_fb:.3f}, {cy_fb:.3f}, {hz_fb:.3f})")
                    bx_rfb, by_rfb, byaw_rfb = self._compute_stand_base(
                        cx_fb, cy_fb, target_z=hz_fb, normal_xy=(nx, ny), prefer_standoff=True, arm=arm
                    )
                    if math.hypot(bx_rfb - float(self.odometry["x"]), by_rfb - float(self.odometry["y"])) > 0.05:
                        self._drive_base(bx_rfb, by_rfb, byaw_rfb, max_steps=60)
                    self._align_base_lateral(cx_fb, cy_fb, arm=arm)
                    yaw_fb = float(self.odometry["yaw"])
                    r_fb = self._planar_reach_at(cx_fb, cy_fb, arm=arm)
                    pre_fb = max(self.spec.reach_min, r_fb - 0.12)
                    eng_fb = min(self.spec.reach_max, r_fb + 0.028)
                    self._set_gripper("open", arm=arm)
                    self._move_planar_pose(
                        yaw_fb, pre_fb, hz_fb,
                        wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.020, step_m=0.25, max_steps_per_wp=22, arm=arm,
                    )
                    self._move_planar_pose(
                        yaw_fb, eng_fb, hz_fb,
                        wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.014, step_m=0.14, max_steps_per_wp=22, arm=arm,
                    )
                    self._set_gripper("close", arm=arm)
                    pull_fb = 0.18
                    for i in range(1, 5):
                        r_st = max(self.spec.reach_min + 0.04, r_fb - pull_fb * (i / 4.0))
                        self._move_planar_pose(
                            yaw_fb, r_st, hz_fb,
                            wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.018, step_m=0.10, max_steps_per_wp=18, arm=arm,
                        )
                    bx_fb, by_fb = float(self.odometry["x"]), float(self.odometry["y"])
                    r_hold_fb = max(self.spec.reach_min + 0.04, r_fb - pull_fb)
                    back_fb = [
                        {
                            "base": [bx_fb + nx * (0.045 * k), by_fb + ny * (0.045 * k), yaw_fb],
                            "reach": max(self.spec.reach_min + 0.04, r_hold_fb - 0.004 * k),
                            "lift": hz_fb,
                            "wrist_yaw": wy_o,
                            "wrist_roll": wr_o,
                            "wrist_pitch": wp_o,
                        }
                        for k in range(1, 7)
                    ]
                    self._execute_synced_steps(back_fb, step_s=0.05, settle_ticks=3, track_base_tol=0.035, arm=arm)
                    held_end = self._arm_holding_check(None, arm) if arm else self._is_holding_now()
                    self._set_gripper("open", arm=arm)
                    self._move_planar_pose(
                        yaw_fb, max(self.spec.reach_min, r_hold_fb - 0.14), hz_fb,
                        wrist_yaw=wy_o, wrist_roll=wr_o, wrist_pitch=wp_o, tol=0.025, step_m=0.30, max_steps_per_wp=18, arm=arm,
                    )
                    self._safe_post_motion_reobserve(run_vlm=False)
                    disp = _measure_disp(is_open=True)
                if not held_end and disp < min_open_fail:
                    job.state = "failed"
                    job.message = (
                        f"open failed on {tid}: handle slipped "
                        f"(holding=False, handle_displacement_m={disp:.3f}m, partial_warning=True)"
                    )
                    job.postcondition = {
                        "target": tid,
                        "holding": False,
                        "displacementM": round(disp, 3),
                        "handle_displacement_m": round(disp, 4),
                        "partial_warning": True,
                        **({"arm": arm} if self.is_dual_arm and arm else {}),
                    }
                    return

        if skill == "open":
            with self._lock:
                cur_oc = self.objects.get(tid)
                if cur_oc is not None:
                    cur_oc.front_normal = (float(nx), float(ny))
                    cur_oc.handle_z = float(hz)
        disp_r = round(disp, 4)
        if skill == "open":
            is_lin_end, _, _, _ = self._classify_open_posture(obj, hx, hy, hz, nx, ny)
            if is_hinged_cabinet_door:
                min_full_open = 0.28
            else:
                min_full_open = 0.12 if is_lin_end else min(0.26, max(0.12, 0.40 * float(max(obj.size[0], obj.size[1]))))
        else:
            min_full_open = 0.12
        protruding = remaining_protrusion is not None and remaining_protrusion > 0.045
        protrusion_unverified = _is_drawer_cat(cat) and remaining_protrusion is None
        close_full_thresh = min(0.22, max(0.12, 0.50 * float(max(obj.size[0], obj.size[1]))))
        partial_warn = bool(
            (skill == "open" and disp_r < min_full_open)
            or (skill == "close" and (
                disp_r < 0.02
                or protruding
                or (protrusion_unverified and disp_r < 0.08)
                or (is_hinged_cabinet_door and disp_r < close_full_thresh)
            ))
        )
        job.state = "succeeded"
        warn_txt = " (partial_warning=True)" if partial_warn else ""
        note_zero = ""
        if skill == "close" and protruding and remaining_protrusion is not None:
            note_zero = f" [drawer still protruding ~{remaining_protrusion:.3f}m; call close again to push flush]"
        elif skill == "close" and protrusion_unverified and disp_r < 0.08:
            note_zero = " [drawer flushness unverified (missing housing plane) and inward motion insufficient; call close again]"
        elif skill == "close" and is_hinged_cabinet_door and disp_r < close_full_thresh:
            note_zero = f" [hinged door may still be ajar (<{close_full_thresh:.2f}m swing); call close again to push flush]"
        elif skill == "close" and disp_r < 0.02:
            note_zero = " [no movement observed; door may already be closed]"
        elif skill == "open" and partial_warn:
            if disp_r < 0.03:
                note_zero = " [no measurable handle movement; retry with different approach or handle]"
            else:
                note_zero = " [partially opened; call open again to pull further]"
        job.message = f"{skill} {'unverified' if disp_r < 0.01 else 'completed'} on {tid} (handle_displacement_m={disp_r:.3f}m){warn_txt}{note_zero}"
        job.postcondition = {
            "target": tid,
            "handle_displacement_m": disp_r,
            "partial_warning": partial_warn,
            **({"verified": False, "requires_reobserve": True, "recovery_hint": "change grasp site or re-observe the front"} if disp_r < 0.01 else {"verified": True}),
            **({"remaining_protrusion_m": round(remaining_protrusion, 4)} if (remaining_protrusion is not None and remaining_protrusion > 0.0) else {}),
            **({"protrusion_unverified": True} if (skill == "close" and protrusion_unverified) else {}),
            **({"arm": arm} if self.is_dual_arm and arm else {}),
        }

    def _measure_articulation_disp(
        self,
        tid: str,
        before_pos: np.ndarray,
        n_vec: np.ndarray,
        *,
        is_open: bool,
        cat: str,
        before_front_p: float | None = None,
        before_med_p: float | None = None,
    ) -> float:
        """Measure articulation displacement; drawer close uses signed inward motion along ``-n_vec``."""
        with self._lock:
            cur = self.objects.get(tid)
            after_pos = cur.center.copy() if cur is not None else before_pos.copy()
            after_pts = cur.points if cur is not None else None
        if _is_drawer_cat(cat):
            delta_xy = np.asarray(after_pos[:2], float) - np.asarray(before_pos[:2], float)
            axis_v = np.asarray(n_vec, float) if is_open else -np.asarray(n_vec, float)
            c_disp = max(0.0, float(np.dot(delta_xy, axis_v)))
        else:
            c_disp = float(np.linalg.norm(after_pos - before_pos))
        f_disp = 0.0
        if before_front_p is not None and after_pts is not None and len(after_pts) >= 6:
            after_fp = float(np.percentile(after_pts[:, :2] @ n_vec, 95))
            raw_f = max(0.0, (after_fp - before_front_p) if is_open else (before_front_p - after_fp))
            if not is_open and _is_drawer_cat(cat) and before_med_p is not None:
                after_mp = float(np.percentile(after_pts[:, :2] @ n_vec, 50))
                m_disp = max(0.0, before_med_p - after_mp)
                f_disp = min(raw_f, max(c_disp, m_disp) + 0.015)
            else:
                f_disp = raw_f
        if not is_open and not _is_drawer_cat(cat) and before_front_p is not None and c_disp > 0.32 and f_disp < 0.08:
            # Guard against SAM mask jumping laterally to an adjacent closed cabinet door with zero inward closing motion
            return f_disp
        return max(c_disp, f_disp)

    def _measure_drawer_protrusion_for(
        self,
        tid: str,
        n_vec: np.ndarray,
        *,
        cat: str,
    ) -> float | None:
        """Measure drawer protrusion past nearby housing plane, returning ``None`` (unverified) if evidence is missing."""
        if not _is_drawer_cat(cat):
            return 0.0
        with self._lock:
            cur = self.objects.get(tid)
            if cur is None or cur.points is None or len(cur.points) < 6:
                return None
            after_fp = float(np.percentile(cur.points[:, :2] @ n_vec, 95))
            ref_planes: list[float] = []
            for other in self.objects.values():
                if other.id == tid or other.points is None or len(other.points) < 10:
                    continue
                if other.category not in ("cabinet", "counter", "countertop", "island", "cupboard", "drawer"):
                    continue
                if math.hypot(float(other.center[0]) - float(cur.center[0]), float(other.center[1]) - float(cur.center[1])) > 0.90:
                    continue
                if float(other.top_z) < float(cur.bottom_z) - 0.12 or float(other.bottom_z) > float(cur.top_z) + 0.20:
                    continue
                ref_planes.append(float(np.percentile(other.points[:, :2] @ n_vec, 90)))
        if not ref_planes:
            return None
        housing_fp = float(np.median(ref_planes))
        return max(0.0, after_fp - housing_fp)

    @staticmethod
    def _is_lever_like_control(obj: _TrackedObject) -> bool:
        """True for small slender/protruding lever controls (faucets, levers, switches, knobs) that rotate via lateral sweep."""
        cat = str(getattr(obj, "category", "") or "").strip().lower()
        if any(tok in cat for tok in ("button", "keypad", "control_panel")):
            return False
        if cat in _HANDLE_CATS or _cat_matches_any(cat, _OPENABLE_CATS):
            return False
        sx, sy, sz = float(obj.size[0]), float(obj.size[1]), float(obj.size[2])
        max_dim = max(sx, sy, sz)
        min_dim = max(min(sx, sy, sz), 0.005)
        if any(tok in cat for tok in ("lever", "faucet", "knob", "switch", "spigot", "tap")):
            # Tall arched lever fixtures (e.g. kitchen faucets) can reach ~0.48m tall while remaining compact in XY.
            return bool(max(sx, sy) <= 0.32 and sz <= 0.50)
        if max_dim > 0.32 or sz > 0.30:
            return False
        return bool(max_dim >= 0.055 and min_dim <= 0.055 and (max_dim / min_dim) >= 2.2)

    @classmethod
    def _is_lever_control(cls, obj: _TrackedObject) -> bool:
        """True for a grounded fixed lever control (not a graspable loose item or openable door/drawer)."""
        return cls._is_lever_like_control(obj) and (
            _is_pure_pressable_obj(obj) or "graspable" not in (obj.affordances or ())
        )

    def _live_gripper_positions(self) -> list[np.ndarray]:
        """Return live robot gripper/TCP FK positions in map frame for self-contamination filtering."""
        tcps: list[np.ndarray] = []
        sides: tuple[str | None, ...] = ("left", "right") if self.is_dual_arm else (None,)
        for side in sides:
            try:
                p = self._tcp_map_pos(arm=side)
                if p is not None and len(p) >= 3 and np.all(np.isfinite(p[:3])):
                    tcps.append(np.asarray(p[:3], dtype=float))
            except Exception:
                continue
        return tcps

    def _filter_robot_gripper_points(
        self, pts: np.ndarray | None, *, radius_m: float = 0.06
    ) -> np.ndarray | None:
        """Remove candidate 3D points within ``radius_m`` of the robot's own live gripper/TCP FK position."""
        if pts is None or len(pts) == 0:
            return pts
        tcps = self._live_gripper_positions()
        if not tcps:
            return pts
        keep = np.ones(len(pts), dtype=bool)
        for tcp in tcps:
            d = np.linalg.norm(pts[:, :3] - tcp[None, :], axis=1)
            keep &= (d > float(radius_m))
        return pts[keep]

    def _is_point_near_robot_gripper(self, x: float, y: float, z: float, *, radius_m: float = 0.06) -> bool:
        """True if map-frame point ``(x, y, z)`` falls within ``radius_m`` of any live robot gripper/TCP."""
        p = np.array([float(x), float(y), float(z)], dtype=float)
        return any(float(np.linalg.norm(p - tcp)) <= float(radius_m) for tcp in self._live_gripper_positions())

    def _resolve_lever_target(self, obj: _TrackedObject) -> tuple[float, float, float, float, float]:
        """Resolve a reachable contact point on the movable lever handle segment (filtering robot gripper & arched spouts)."""
        hx, hy, hz, nx, ny = self._resolve_press_target(obj)
        raw_pts = obj.points
        pts = self._filter_robot_gripper_points(raw_pts, radius_m=0.06) if raw_pts is not None else None
        if pts is not None and len(pts) >= 4:
            cand = pts
            z_span = max(0.0, float(obj.top_z) - float(obj.bottom_z))
            is_faucet_cat = ("faucet" in str(obj.category).lower() or "tap" in str(obj.category).lower())
            is_lever_handle = any(w in str(obj.category).lower() for w in ("handle", "lever"))
            # Tall arched fixtures (e.g. gooseneck sink faucets) mount the movable lever in the LOWER stem band
            # above the base collar, protruding laterally rather than forward (forward protrusion is the spout tip).
            if z_span > 0.14:
                z_lo_f = float(obj.bottom_z) + 0.04 * z_span
                z_hi_f = float(obj.bottom_z) + 0.48 * z_span
                low_z = cand[(cand[:, 2] >= z_lo_f) & (cand[:, 2] <= z_hi_f)]
                if len(low_z) >= 6:
                    cand = low_z
                else:
                    lower = cand[cand[:, 2] <= float(obj.bottom_z) + 0.58 * z_span]
                    if len(lower) >= 6:
                        cand = lower
            elif (is_faucet_cat or is_lever_handle) and z_span >= 0.08:
                # Skip the wide base collar at bottom_z so contact lands on the elevated lever pin
                above_collar = cand[cand[:, 2] >= float(obj.bottom_z) + max(0.035, 0.35 * z_span)]
                if len(above_collar) >= 4:
                    cand = above_collar
            reach_z = cand[(cand[:, 2] >= self.spec.lift_min) & (cand[:, 2] <= self.spec.lift_max)]
            if len(reach_z) >= 4:
                cand = reach_z
            c_xy = np.median(cand[:, :2], axis=0)
            n_vec = np.array([nx, ny], float)
            t_vec = np.array([-ny, nx], float)
            rel_xy = cand[:, :2] - c_xy
            lat_mag = np.abs(rel_xy @ t_vec)
            fwd_proj = rel_xy @ n_vec
            protrude = lat_mag if (is_faucet_cat or z_span > 0.18) else np.maximum(lat_mag, fwd_proj)
            thresh = float(np.percentile(protrude, 75))
            seg = cand[protrude >= thresh]
            if len(seg) >= 3:
                med = np.median(seg, axis=0)
                hx, hy, hz = float(med[0]), float(med[1]), float(med[2])
            else:
                med = np.median(cand, axis=0)
                hx, hy, hz = float(med[0]), float(med[1]), float(med[2])
        if float(obj.size.max()) > 0.14 and ("faucet" in str(obj.category).lower() or "tap" in str(obj.category).lower()):
            # When targeting a full faucet assembly, snap contact (Y/lateral, Z) to any tracked faucet handle/lever child
            # located in the lower stem half (ignore forward-floating gooseneck spout tips).
            with self._lock:
                handle_peers = [
                    o for o in self.objects.values()
                    if o.id != obj.id
                    and any(w in str(o.category).lower() for w in ("handle", "lever"))
                    and float(o.size.max()) <= 0.14
                    and math.hypot(float(o.center[0]) - float(obj.center[0]), float(o.center[1]) - float(obj.center[1])) <= 0.28
                    and abs(float(o.center[2]) - float(obj.center[2])) <= 0.25
                    and float(o.center[2]) <= float(obj.bottom_z) + 0.42 * max(0.20, float(obj.top_z) - float(obj.bottom_z))
                ]
            if handle_peers:
                hp = min(handle_peers, key=lambda o: math.hypot(float(o.center[0]) - float(obj.center[0]), float(o.center[1]) - float(obj.center[1])))
                n_vec_h = np.array([nx, ny], float)
                t_vec_h = np.array([-ny, nx], float)
                # Anchor directly to the lower-stem handle peer's depth (never +0.02 forward toward spout or behind stem)
                depth_h = float(hp.center[:2] @ n_vec_h)
                lat_h = float(hp.center[:2] @ t_vec_h)
                hx = float(n_vec_h[0] * depth_h + t_vec_h[0] * lat_h)
                hy = float(n_vec_h[1] * depth_h + t_vec_h[1] * lat_h)
                hz = float(hp.center[2])
        if float(obj.size.max()) <= 0.14:
            # Small detections floating forward of a larger faucet stem are typically spout tips;
            # redirect to the rearmost (stem) faucet assembly's lower-band lateral lever handle.
            with self._lock:
                faucet_peers = [
                    o for o in self.objects.values()
                    if o.id != obj.id and ("faucet" in str(o.category).lower() or "tap" in str(o.category).lower())
                    and float(o.size.max()) >= 0.14
                    and math.hypot(float(o.center[0]) - hx, float(o.center[1]) - hy) <= 0.32
                    and abs(float(o.center[2]) - hz) <= 0.25
                ]
            if faucet_peers:
                n_vec_f = np.array([nx, ny], float)
                fp = min(faucet_peers, key=lambda o: float(o.center[:2] @ n_vec_f))
                fwd_excess = float((np.array([hx, hy]) - fp.center[:2]) @ n_vec_f)
                if fwd_excess > 0.075:
                    return self._resolve_lever_target(fp)
        # Ensure lever approach normal faces toward the robot base rather than parallel to a counter/sink wall
        if not self.fixed_base:
            to_rx = float(self.odometry.get("x", 0.0)) - hx
            to_ry = float(self.odometry.get("y", 0.0)) - hy
            to_rn = math.hypot(to_rx, to_ry)
            if to_rn > 0.10:
                to_rx /= to_rn
                to_ry /= to_rn
                if nx * to_rx + ny * to_ry < 0.70:
                    nx, ny = to_rx, to_ry
        hz = min(max(hz, self.spec.lift_min), self.spec.lift_max)
        return hx, hy, hz, nx, ny

    def _execute_lever_actuation(
        self,
        job: _SkillJob,
        skill: str,
        plan: dict,
        tid: str,
        obj: _TrackedObject,
    ) -> None:
        """Dock, refine movable lever handle from close RGB-D, engage, sweep along Cartesian tangent, and verify motion."""
        activate = skill in ("open", "turn_on", "press")
        has_tp = isinstance(plan.get("targetP"), (list, tuple)) and len(plan["targetP"]) >= 3
        has_nrm = isinstance(plan.get("normal"), (list, tuple)) and len(plan["normal"]) >= 2
        if has_tp and has_nrm:
            hx, hy, hz = float(plan["targetP"][0]), float(plan["targetP"][1]), float(plan["targetP"][2])
            nx, ny = float(plan["normal"][0]), float(plan["normal"][1])
        else:
            hx, hy, hz, nx, ny = self._resolve_lever_target(obj)

        arm: str | None = (
            self._select_arm_for_target((hx, hy, hz), requested_arm=plan.get("arm", "auto"), action=skill)
            if self.is_dual_arm
            else None
        )
        if arm is not None:
            self.active_arm = arm

        if not self.fixed_base:
            hz_stand = min(hz, self.spec.lift_max - 0.27) if self.is_dual_arm else hz
            bx, by, byaw = self._compute_stand_base(
                hx, hy, target_z=hz_stand, normal_xy=(nx, ny), prefer_standoff=self.is_dual_arm, arm=arm
            )
            if math.hypot(bx - self.odometry["x"], by - self.odometry["y"]) > 0.03 or abs(wrap_angle(byaw - self.odometry["yaw"])) > 0.08:
                drive_ok = self._drive_base(bx, by, byaw, max_steps=100)
                if not self._check_mobile_base_reach(job, skill, tid, hx, hy, hz, drive_ok, arm=arm):
                    return
            self._align_base_lateral(hx, hy, arm=arm)
            self._safe_post_motion_reobserve(run_vlm=False)
            with self._lock:
                cur_obj = self.objects.get(tid)
            if cur_obj is not None:
                clean_pts = self._filter_robot_gripper_points(cur_obj.points, radius_m=0.06)
                nhx, nhy, nhz, nnx, nny = self._resolve_lever_target(cur_obj)
                gripper_contam = (
                    self._is_point_near_robot_gripper(nhx, nhy, nhz, radius_m=0.06)
                    or (cur_obj.points is not None and len(cur_obj.points) >= 4 and (clean_pts is None or len(clean_pts) < 3))
                )
                fwd_jump = (nhx - hx) * nx + (nhy - hy) * ny
                if gripper_contam:
                    job.log.append(f"{skill} lever {tid}: ignored post-dock re-observation contaminated by robot gripper")
                elif fwd_jump > 0.06 or (nhz - hz) > 0.05:
                    job.log.append(f"{skill} lever {tid}: ignored post-dock spout-tip jump ({nhx:.3f}, {nhy:.3f}, {nhz:.3f})")
                elif math.hypot(nhx - hx, nhy - hy) <= 0.16:
                    obj = cur_obj
                    shift = math.hypot(nhx - hx, nhy - hy)
                    hx, hy, hz, nx, ny = nhx, nhy, nhz, nnx, nny
                    if shift > 0.015:
                        self._align_base_lateral(hx, hy, arm=arm)

        before_center = obj.center.copy()
        before_pts = obj.points.copy() if (obj.points is not None and len(obj.points) >= 6) else None

        sign = 1.0 if activate else -1.0
        tx, ty = -ny * sign, nx * sign
        wy_p, pitch_poke, wr_p = self._forward_poke_posture(hz)
        self._set_gripper("close", arm=arm)

        pre_x, pre_y = hx + nx * 0.10, hy + ny * 0.10
        eng_x, eng_y = hx - nx * 0.015, hy - ny * 0.015
        ret_x, ret_y = hx + nx * 0.14, hy + ny * 0.14
        if self.fixed_base:
            pre_x, pre_y = self._clamp_xy_to_reach(pre_x, pre_y, arm=arm)
            eng_x, eng_y = self._clamp_xy_to_reach(eng_x, eng_y, arm=arm)
            ret_x, ret_y = self._clamp_xy_to_reach(ret_x, ret_y, arm=arm)

        job.log.append(f"{skill} lever {tid}: standoff ({pre_x:.3f}, {pre_y:.3f}, {hz:.3f})")
        if self.fixed_base and self.spec.wrist_pitch_max < 0.25:
            self._fixed_base_top_clear_approach(
                pre_x, pre_y, hz, float(obj.top_z) + 0.05,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke, tol=0.018, arm=arm,
            )
        else:
            self._move_world_xyz(
                pre_x, pre_y, hz,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                tol=0.018, allow_base_drive=False, step_m=0.10, arm=arm,
            )

        job.log.append(f"{skill} lever {tid}: engage ({eng_x:.3f}, {eng_y:.3f}, {hz:.3f})")
        eng_reached, eng_contact = self._move_world_xyz(
            eng_x, eng_y, hz,
            wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
            tol=0.014, contact_stop_xy=(hx, hy, -nx, -ny),
            allow_base_drive=False, step_m=0.035, max_steps_per_wp=14, arm=arm,
        )
        eng_tcp = self._tcp_map_pos(arm=arm)
        eng_xy_err = math.hypot(float(eng_tcp[0]) - hx, float(eng_tcp[1]) - hy)
        eng_z_err = abs(float(eng_tcp[2]) - hz)
        xy_gate = 0.085 if not self.fixed_base else 0.065
        engaged = bool((eng_reached or eng_contact or eng_xy_err <= xy_gate - 0.01) and eng_xy_err <= xy_gate and eng_z_err <= 0.055)
        if not engaged:
            nudge_x, nudge_y = hx - nx * 0.035, hy - ny * 0.035
            if self.fixed_base:
                nudge_x, nudge_y = self._clamp_xy_to_reach(nudge_x, nudge_y, arm=arm)
            nudge_reached, nudge_contact = self._move_world_xyz(
                nudge_x, nudge_y, hz,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                tol=0.014, contact_stop_xy=(hx, hy, -nx, -ny),
                allow_base_drive=False, step_m=0.025, max_steps_per_wp=10, arm=arm,
            )
            eng_tcp = self._tcp_map_pos(arm=arm)
            eng_xy_err = math.hypot(float(eng_tcp[0]) - hx, float(eng_tcp[1]) - hy)
            eng_z_err = abs(float(eng_tcp[2]) - hz)
            engaged = bool((nudge_reached or nudge_contact or eng_xy_err <= xy_gate - 0.01) and eng_xy_err <= xy_gate and eng_z_err <= 0.055)

        tcp_sweep_m = 0.0
        sweep_tcp = eng_tcp.copy()
        if engaged:
            self._hold_steps(0.20, step_s=0.05)
            # Forward-only tangent sweep (0 -> +0.13m) from engaged lever pin to avoid slamming back into the stem
            sweep_len = 0.13
            n_wp = 5
            for k in range(1, n_wp + 1):
                frac = k / float(n_wp)
                wx = hx + tx * (sweep_len * frac) - nx * (0.015 + 0.012 * frac)
                wy = hy + ty * (sweep_len * frac) - ny * (0.015 + 0.012 * frac)
                if self.fixed_base:
                    wx, wy = self._clamp_xy_to_reach(wx, wy, arm=arm)
                self._move_world_xyz(
                    wx, wy, hz,
                    wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                    tol=0.015, allow_base_drive=False, step_m=0.03, max_steps_per_wp=12, arm=arm,
                )
            self._hold_steps(0.35, step_s=0.05)
            sweep_tcp = self._tcp_map_pos(arm=arm)
            tcp_sweep_m = float(np.linalg.norm(sweep_tcp[:2] - eng_tcp[:2]))

        job.log.append(f"{skill} lever {tid}: retract ({ret_x:.3f}, {ret_y:.3f}, {hz:.3f})")
        self._move_world_xyz(
            ret_x, ret_y, hz,
            wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
            tol=0.022, allow_base_drive=False, step_m=0.14, arm=arm,
        )
        self._hold_steps(0.30, step_s=0.05)
        ret_tcp = self._tcp_map_pos(arm=arm)
        retracted_m = round(float(np.linalg.norm(ret_tcp - sweep_tcp)), 4)
        self._safe_post_motion_reobserve(run_vlm=False)

        def _measure_lever_motion(t_dir_x: float, t_dir_y: float) -> float:
            with self._lock:
                after_obj = self.objects.get(tid)
            if after_obj is None:
                return 0.0
            c_shift = float(np.linalg.norm(after_obj.center - before_center))
            t_shift = 0.0
            if before_pts is not None and after_obj.points is not None and len(after_obj.points) >= 6:
                # Focus on points near the engaged lever handle to avoid mask-jitter on tall housings/spouts
                contact_pt = np.array([hx, hy, hz], float)
                b_loc = before_pts[np.linalg.norm(before_pts - contact_pt, axis=1) <= 0.11]
                a_loc = after_obj.points[np.linalg.norm(after_obj.points - contact_pt, axis=1) <= 0.11]
                if len(b_loc) >= 4 and len(a_loc) >= 4:
                    b_use, a_use = b_loc, a_loc
                    c_shift = float(np.linalg.norm(a_loc.mean(axis=0) - b_loc.mean(axis=0)))
                else:
                    b_use, a_use = before_pts, after_obj.points
                t_vec = np.array([t_dir_x, t_dir_y], float)
                b_p90 = float(np.percentile(b_use[:, :2] @ t_vec, 90))
                a_p90 = float(np.percentile(a_use[:, :2] @ t_vec, 90))
                b_p10 = float(np.percentile(b_use[:, :2] @ t_vec, 10))
                a_p10 = float(np.percentile(a_use[:, :2] @ t_vec, 10))
                z_p90 = abs(float(np.percentile(a_use[:, 2], 90)) - float(np.percentile(b_use[:, 2], 90)))
                z_p10 = abs(float(np.percentile(a_use[:, 2], 10)) - float(np.percentile(b_use[:, 2], 10)))
                t_shift = max(abs(a_p90 - b_p90), abs(a_p10 - b_p10), z_p90, z_p10)
            return max(c_shift, t_shift)

        # Verify physical lever motion relative to its fixed housing
        lever_motion_m = _measure_lever_motion(tx, ty)

        # If the first tangent sweep engaged but produced no motion (lever hinged in opposite lateral direction),
        # perform one opposite-tangent sweep fallback before declaring failure.
        if engaged and tcp_sweep_m >= 0.03 and lever_motion_m < 0.012:
            opp_tx, opp_ty = -tx, -ty
            job.log.append(f"{skill} lever {tid}: opposite-tangent fallback ({eng_x:.3f}, {eng_y:.3f}, {hz:.3f})")
            self._move_world_xyz(
                eng_x, eng_y, hz,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                tol=0.015, contact_stop_xy=(hx, hy, -nx, -ny),
                allow_base_drive=False, step_m=0.04, max_steps_per_wp=14, arm=arm,
            )
            opp_eng_tcp = self._tcp_map_pos(arm=arm)
            self._hold_steps(0.15, step_s=0.05)
            sweep_len = 0.13
            n_wp = 5
            for k in range(1, n_wp + 1):
                frac = k / float(n_wp)
                wx = hx + opp_tx * (sweep_len * frac) - nx * (0.015 + 0.012 * frac)
                wy = hy + opp_ty * (sweep_len * frac) - ny * (0.015 + 0.012 * frac)
                if self.fixed_base:
                    wx, wy = self._clamp_xy_to_reach(wx, wy, arm=arm)
                self._move_world_xyz(
                    wx, wy, hz,
                    wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                    tol=0.015, allow_base_drive=False, step_m=0.03, max_steps_per_wp=12, arm=arm,
                )
            self._hold_steps(0.30, step_s=0.05)
            opp_sweep_tcp = self._tcp_map_pos(arm=arm)
            tcp_sweep_m = max(tcp_sweep_m, float(np.linalg.norm(opp_sweep_tcp[:2] - opp_eng_tcp[:2])))
            self._move_world_xyz(
                ret_x, ret_y, hz,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                tol=0.022, allow_base_drive=False, step_m=0.14, arm=arm,
            )
            self._hold_steps(0.25, step_s=0.05)
            ret_tcp = self._tcp_map_pos(arm=arm)
            retracted_m = round(float(np.linalg.norm(ret_tcp - opp_sweep_tcp)), 4)
            self._safe_post_motion_reobserve(run_vlm=False)
            lever_motion_m = _measure_lever_motion(opp_tx, opp_ty)

        # If both horizontal tangent sweeps produced no motion, try a vertical-tilt + forward push arc
        # (handles side-mounted single-lever mixer handles that pivot up/forward rather than left/right).
        if engaged and tcp_sweep_m >= 0.03 and lever_motion_m < 0.012:
            vz_start = max(self.spec.lift_min, hz - 0.020)
            job.log.append(f"{skill} lever {tid}: vertical-tilt fallback ({eng_x:.3f}, {eng_y:.3f}, {vz_start:.3f})")
            self._move_world_xyz(
                pre_x, pre_y, vz_start,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                tol=0.018, allow_base_drive=False, step_m=0.10, arm=arm,
            )
            self._move_world_xyz(
                hx - nx * 0.038, hy - ny * 0.038, vz_start,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                tol=0.015, allow_base_drive=False, step_m=0.04, max_steps_per_wp=14, arm=arm,
            )
            v_eng_tcp = self._tcp_map_pos(arm=arm)
            for k in range(1, 5):
                frac = k / 4.0
                wx = hx - nx * (0.038 + 0.045 * frac)
                wy = hy - ny * (0.038 + 0.045 * frac)
                wz = min(self.spec.lift_max, vz_start + 0.085 * frac)
                if self.fixed_base:
                    wx, wy = self._clamp_xy_to_reach(wx, wy, arm=arm)
                self._move_world_xyz(
                    wx, wy, wz,
                    wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                    tol=0.016, allow_base_drive=False, step_m=0.035, max_steps_per_wp=12, arm=arm,
                )
            self._hold_steps(0.25, step_s=0.05)
            v_end_tcp = self._tcp_map_pos(arm=arm)
            tcp_sweep_m = max(tcp_sweep_m, float(np.linalg.norm(v_end_tcp - v_eng_tcp)))
            self._move_world_xyz(
                ret_x, ret_y, hz,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                tol=0.022, allow_base_drive=False, step_m=0.14, arm=arm,
            )
            self._hold_steps(0.25, step_s=0.05)
            self._safe_post_motion_reobserve(run_vlm=False)
            lever_motion_m = _measure_lever_motion(tx, ty)

        verified = bool(engaged and tcp_sweep_m >= 0.03 and lever_motion_m >= 0.012)
        contact_pos = [round(hx, 4), round(hy, 4), round(hz, 4)]
        job.postcondition = {
            "target": tid,
            "controlKind": "lever",
            "desiredState": "on" if activate else "off",
            "contact_pos": contact_pos,
            "engaged": engaged,
            "tcp_sweep_m": round(tcp_sweep_m, 4),
            "lever_motion_m": round(lever_motion_m, 4),
            "retracted_m": retracted_m,
            "verified": verified,
            **({"arm": arm} if self.is_dual_arm and arm else {}),
        }
        if verified:
            job.state = "succeeded"
            job.message = (
                f"{skill} lever completed on {tid} "
                f"(engaged=True, tcp_sweep_m={tcp_sweep_m:.3f}m, lever_motion_m={lever_motion_m:.3f}m, verified=True)"
            )
        else:
            job.state = "failed"
            reason = (
                f"lever engagement not established (xy_err={eng_xy_err:.3f}m, z_err={eng_z_err:.3f}m)"
                if not engaged
                else f"lever motion unverified after sweep (tcp_sweep_m={tcp_sweep_m:.3f}m, lever_motion_m={lever_motion_m:.3f}m)"
            )
            job.message = f"{skill} lever failed on {tid}: {reason}"

    def _execute_press(self, job: _SkillJob, skill: str, plan: dict) -> None:
        tid = plan.get("target") or plan.get("on")
        if not isinstance(tid, str) or tid not in self.objects:
            raise RuntimeError(f"target {tid!r} missing for {skill}")
        with self._lock:
            obj = self.objects[tid]
            before_press_pos = obj.center.copy()
        if self._is_lever_like_control(obj):
            self._execute_lever_actuation(job, skill, plan, tid, obj)
            return
        has_tp = isinstance(plan.get("targetP"), (list, tuple)) and len(plan["targetP"]) >= 3
        has_nrm = isinstance(plan.get("normal"), (list, tuple)) and len(plan["normal"]) >= 2
        if has_tp and has_nrm:
            hx, hy, hz = float(plan["targetP"][0]), float(plan["targetP"][1]), float(plan["targetP"][2])
            nx, ny = float(plan["normal"][0]), float(plan["normal"][1])
            if (obj.category in _PANEL_APPLIANCE_CATS or obj.category == "control_panel") and not (plan.get("offset")):
                nhx, nhy, nhz, nnx, nny = self._resolve_press_target(obj)
                if math.hypot(nhx - obj.center[0], nhy - obj.center[1]) <= max(float(obj.size.max()), 0.5):
                    hx, hy, hz, nx, ny = nhx, nhy, nhz, nnx, nny
        else:
            hx, hy, hz, nx, ny = self._resolve_press_target(obj)

        arm: str | None = (
            self._select_arm_for_target((hx, hy, hz), requested_arm=plan.get("arm", "auto"), action="press")
            if self.is_dual_arm
            else None
        )
        if arm is not None:
            self.active_arm = arm

        is_mob_dual = bool(self.is_dual_arm and not self.fixed_base)
        elevated_mob_dual = bool(is_mob_dual and hz > 1.32)
        if elevated_mob_dual:
            self._skill_tick_limit = min(self._skill_tick_limit, 260)
            if self._skill_port_step_limit > 0:
                self._skill_port_step_limit = min(self._skill_port_step_limit, 260)

        wy_p, pitch_poke, wr_p = self._forward_poke_posture(hz)
        if elevated_mob_dual:
            # Pre-raise arm in open air BEFORE driving base close to elevated wall appliances,
            # so the hand clears protruding lower oven/counter handles instead of snagging underneath them.
            z_elev_pre = min(max(hz + 0.055, self.spec.lift_min), max(1.62, self.spec.lift_max - 0.22))
            cur_arm_p = self._tcp_map_pos(arm=arm)
            if float(cur_arm_p[2]) < z_elev_pre - 0.15:
                job.log.append(f"{skill} {tid}: pre-raise arm [{arm}] in open air to z={z_elev_pre:.3f}m before docking")
                self._move_world_xyz(
                    float(cur_arm_p[0]), float(cur_arm_p[1]), z_elev_pre,
                    wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                    tol=0.065, allow_base_drive=False, step_m=0.80,
                    max_steps_per_wp=14, arm=arm, keep_orientation=True,
                )

        if not self.fixed_base:
            if elevated_mob_dual:
                # Dock ~0.38m from elevated wall control panel with active shoulder aligned directly to the button
                # (or lower-Z sibling button on the same panel face) so the raised arm pushes cleanly without grazing neighbors.
                byaw = wrap_angle(math.atan2(-ny, -nx))
                arm_lat = float(self._arm_mount(arm)[1]) if arm is not None else 0.0
                c_e, s_e = math.cos(byaw), math.sin(byaw)
                dock_hx, dock_hy = hx, hy
                with self._lock:
                    _sib_dock = [
                        (float(o_s.center[0]), float(o_s.center[1]), float(o_s.center[2]))
                        for o_s in self.objects.values()
                        if o_s.id != tid
                        and (_is_pure_pressable_obj(o_s) or "button" in (o_s.category or "").lower())
                        and 1.35 <= float(o_s.center[2]) < hz - 0.035
                        and abs(float(o_s.center[0]) - hx) <= 0.14
                        and abs(float(o_s.center[1]) - hy) <= 0.22
                    ]
                if _sib_dock:
                    _sib_dock.sort(key=lambda r: r[2])
                    dock_hx, dock_hy = _sib_dock[0][0], _sib_dock[0][1]
                bx = dock_hx + nx * 0.38 + s_e * arm_lat * 0.90
                by = dock_hy + ny * 0.38 - c_e * arm_lat * 0.90
            else:
                hz_stand = min(hz, self.spec.lift_max - 0.27) if self.is_dual_arm else hz
                bx, by, byaw = self._compute_stand_base(
                    hx, hy, target_z=hz_stand, normal_xy=(nx, ny), prefer_standoff=True, arm=arm
                )
            if math.hypot(bx - self.odometry["x"], by - self.odometry["y"]) > 0.03 or abs(wrap_angle(byaw - self.odometry["yaw"])) > 0.08:
                drive_ok_p = self._drive_base(bx, by, byaw, max_steps=35 if elevated_mob_dual else (45 if self.is_dual_arm else 100))
                if not self._check_mobile_base_reach(job, skill, tid, hx, hy, hz, drive_ok_p, arm=arm):
                    return
            if not self.is_dual_arm:
                self._align_base_lateral(hx, hy, arm=arm)

        if not elevated_mob_dual:
            self._set_gripper("close", arm=arm)
        if (self.fixed_base and (not self.fixed_heading or arm is not None)) or is_mob_dual:
            if elevated_mob_dual:
                # Multi-finger humanoid hand above shoulder height: push firmly into the button face (-nx*0.05)
                # and pull clear (+nx*0.18) between sweep heights so the hand never snags on bezels and cleanly retracts >0.15m.
                z_elev_cap = max(1.62, self.spec.lift_max - 0.22)
                hz_cmd = min(max(hz, self.spec.lift_min), z_elev_cap)
                pre_x, pre_y = self._clamp_xy_to_reach(hx + nx * 0.14, hy + ny * 0.14, arm=arm)
                push_x, push_y = self._clamp_xy_to_reach(hx - nx * 0.05, hy - ny * 0.05, arm=arm)
                ret_x, ret_y = self._clamp_xy_to_reach(hx + nx * 0.30, hy + ny * 0.30, arm=arm)
            else:
                z_ext_cap = (self.spec.lift_max - 0.30) if is_mob_dual else self.spec.lift_max
                hz_cmd = min(max(hz, self.spec.lift_min), z_ext_cap)
                push_depth = 0.08 if is_mob_dual else (0.08 if not self.fixed_base else 0.15)
                pre_x, pre_y = self._clamp_xy_to_reach(hx + nx * 0.12, hy + ny * 0.12, arm=arm)
                push_x, push_y = self._clamp_xy_to_reach(hx - nx * push_depth, hy - ny * push_depth, arm=arm)
                ret_x, ret_y = self._clamp_xy_to_reach(hx + nx * 0.22, hy + ny * 0.22, arm=arm)
            if not elevated_mob_dual:
                job.log.append(f"{skill} {tid} (xyz press): standoff ({pre_x:.3f}, {pre_y:.3f}, {hz_cmd:.3f})")
                if self.fixed_base and self.spec.wrist_pitch_max < 0.25:
                    self._fixed_base_top_clear_approach(
                        pre_x, pre_y, hz_cmd, float(obj.top_z) + 0.05,
                        wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke, tol=0.018, arm=arm,
                    )
                else:
                    self._move_world_xyz(
                        pre_x, pre_y, hz_cmd,
                        wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                        tol=0.055 if is_mob_dual else (0.025 if not self.fixed_base else 0.018),
                        allow_base_drive=False, step_m=0.18 if is_mob_dual else 0.14,
                        max_steps_per_wp=22 if is_mob_dual else 35, arm=arm, keep_orientation=is_mob_dual,
                    )
                refined = self._refine_panel_button_eye_in_hand(obj, hx, hy, hz)
                if refined is not None:
                    hx, hy, hz = refined
                    hz_cmd = min(max(hz, self.spec.lift_min), z_ext_cap)
                    pre_x, pre_y = self._clamp_xy_to_reach(hx + nx * 0.12, hy + ny * 0.12, arm=arm)
                    push_x, push_y = self._clamp_xy_to_reach(hx - nx * push_depth, hy - ny * push_depth, arm=arm)
                    ret_x, ret_y = self._clamp_xy_to_reach(hx + nx * 0.22, hy + ny * 0.22, arm=arm)
                    job.log.append(f"{skill} {tid}: eye-in-hand refined start button ({hx:.3f}, {hy:.3f}, {hz_cmd:.3f})")
                    self._move_world_xyz(
                        pre_x, pre_y, hz_cmd,
                        wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                        tol=0.050 if is_mob_dual else (0.022 if not self.fixed_base else 0.016),
                        allow_base_drive=False, step_m=0.18 if is_mob_dual else 0.14,
                        max_steps_per_wp=18 if is_mob_dual else 35, arm=arm, keep_orientation=is_mob_dual,
                    )
            job.log.append(f"{skill} {tid} (xyz press): decisive press to ({push_x:.3f}, {push_y:.3f}, {hz_cmd:.3f}) and hold")
            sweep_pts: list[tuple[float, float, float]] = [(push_x, push_y, hz_cmd)]
            lower_siblings: list[tuple[str, str, float, float, float]] = []
            if elevated_mob_dual:
                with self._lock:
                    for o_sib in self.objects.values():
                        if o_sib.id == tid:
                            continue
                        if not (
                            _is_pure_pressable_obj(o_sib)
                            or "button" in (o_sib.category or "").lower()
                        ):
                            continue
                        oz = float(o_sib.center[2])
                        if 1.35 <= oz < hz - 0.035 and abs(float(o_sib.center[0]) - hx) <= 0.14 and abs(float(o_sib.center[1]) - hy) <= 0.22:
                            lower_siblings.append((o_sib.id, str(o_sib.category), float(o_sib.center[0]), float(o_sib.center[1]), oz))
                lower_siblings.sort(key=lambda r: r[4], reverse=True)
                z_floor_sw = max(self.spec.lift_min + 0.02, 1.42, hz - 0.19)
                if lower_siblings:
                    z_floor_sw = max(self.spec.lift_min + 0.02, 1.42, min(z_floor_sw, lower_siblings[-1][4] - 0.045))
                z_vals = [hz_cmd]
                z_cur_sw = hz_cmd - 0.05
                while z_cur_sw >= z_floor_sw - 1e-4 and len(z_vals) < 5:
                    z_vals.append(round(min(max(z_cur_sw, z_floor_sw), z_elev_cap), 4))
                    z_cur_sw -= 0.05
                if z_vals[-1] > z_floor_sw + 0.020 and len(z_vals) < 5:
                    z_vals.append(round(min(max(z_floor_sw, self.spec.lift_min + 0.02), z_elev_cap), 4))
                sweep_pts = []
                last_sib_xy: tuple[float, float] | None = None
                for zv in z_vals:
                    px_s, py_s = last_sib_xy if last_sib_xy is not None else (push_x, push_y)
                    for _, _, sx_b, sy_b, sz_b in lower_siblings:
                        if abs(sz_b - zv) <= 0.045 and math.hypot(sx_b - hx, sy_b - hy) <= 0.14:
                            px_s, py_s = self._clamp_xy_to_reach(sx_b - nx * 0.07, sy_b - ny * 0.07, arm=arm)
                            last_sib_xy = (px_s, py_s)
                            break
                    sweep_pts.append((px_s, py_s, zv))
            elif is_mob_dual and (hz > z_ext_cap - 0.04 or float(obj.size[2]) > 0.12):
                sweep_pts = [
                    (push_x, push_y, round(max(self.spec.lift_min + 0.02, hz_cmd - dz_s), 4))
                    for dz_s in (0.025, 0.060, 0.095)
                ]
            for s_idx, (px_s, py_s, z_press) in enumerate(sweep_pts):
                if elevated_mob_dual:
                    job.log.append(f"elev sweep[{s_idx}] -> ({px_s:.3f},{py_s:.3f},{z_press:.3f}) ticks={self._skill_clock_ticks}")
                    st_x, st_y = self._clamp_xy_to_reach(px_s + nx * 0.25, py_s + ny * 0.25, arm=arm)
                    self._move_world_xyz(
                        st_x, st_y, z_press,
                        wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke, tol=0.055,
                        allow_base_drive=False, step_m=0.80,
                        max_steps_per_wp=8, arm=arm, keep_orientation=True,
                    )
                elif s_idx > 0:
                    self._move_world_xyz(
                        pre_x, pre_y, z_press,
                        wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke, tol=0.055 if is_mob_dual else 0.025,
                        allow_base_drive=False, step_m=0.18 if is_mob_dual else 0.14,
                        max_steps_per_wp=18 if is_mob_dual else 35, arm=arm, keep_orientation=is_mob_dual,
                    )
                self._move_world_xyz(
                    px_s, py_s, z_press,
                    wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                    tol=0.015 if elevated_mob_dual else (0.035 if is_mob_dual else (0.016 if not self.fixed_base else 0.008)),
                    allow_base_drive=False, step_m=0.80 if elevated_mob_dual else (0.12 if is_mob_dual else 0.08),
                    max_steps_per_wp=18 if elevated_mob_dual else (24 if is_mob_dual else 35), arm=arm, keep_orientation=is_mob_dual,
                )
                if elevated_mob_dual and (z_press <= 1.55 or (s_idx == 0 and hz > 1.60)):
                    self._set_gripper("close", arm=arm)
                    self._set_gripper("open", arm=arm)
                else:
                    self._hold_steps(0.10 if elevated_mob_dual else (0.45 if len(sweep_pts) > 1 else (1.2 if not self.fixed_base else 2.8)), step_s=0.05)
                hz_cmd = z_press
            push_tcp = self._tcp_map_pos(arm=arm)
            contact_confirmed = bool(
                math.hypot(float(push_tcp[0]) - hx, float(push_tcp[1]) - hy) <= 0.12
                and abs(float(push_tcp[2]) - hz_cmd) <= 0.10
            )
            if elevated_mob_dual and sweep_pts:
                last_px, last_py, _ = sweep_pts[-1]
                ret_x, ret_y = self._clamp_xy_to_reach(last_px + nx * 0.35, last_py + ny * 0.35, arm=arm)
            job.log.append(f"{skill} {tid} (xyz press): retract to ({ret_x:.3f}, {ret_y:.3f}, {hz_cmd:.3f})")
            self._move_world_xyz(
                ret_x, ret_y, hz_cmd,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke, tol=0.055 if is_mob_dual else 0.025,
                allow_base_drive=False, step_m=0.80 if elevated_mob_dual else (0.18 if is_mob_dual else 0.16),
                max_steps_per_wp=18 if elevated_mob_dual else (12 if is_mob_dual else 35), arm=arm, keep_orientation=is_mob_dual,
            )
        else:
            yaw_now = float(self.odometry["yaw"])
            reach_at = self._planar_reach_at(hx, hy, arm=arm)
            push_extra = 0.075 if (self.is_dual_arm and not self.fixed_base) else 0.035
            pre_r = max(self.spec.reach_min, reach_at - 0.12)
            push_r = min(self.spec.reach_max, reach_at + push_extra)
            ret_r = max(self.spec.reach_min, reach_at - 0.25)

            job.log.append(f"{skill} {tid}: standoff r={pre_r:.3f}m z={hz:.3f}m wy={wy_p:.2f} wp={pitch_poke:.2f}")
            self._move_planar_pose(
                yaw_now, pre_r, hz,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke, tol=0.020, step_m=0.12, max_steps_per_wp=40, arm=arm,
            )
            refined = self._refine_panel_button_eye_in_hand(obj, hx, hy, hz)
            if refined is not None:
                hx, hy, hz = refined
                if not self.fixed_base:
                    self._align_base_lateral(hx, hy, arm=arm)
                yaw_now = float(self.odometry["yaw"])
                reach_at = self._planar_reach_at(hx, hy, arm=arm)
                wy_p, pitch_poke, wr_p = self._forward_poke_posture(hz)
                pre_r = max(self.spec.reach_min, reach_at - 0.12)
                push_r = min(self.spec.reach_max, reach_at + push_extra)
                ret_r = max(self.spec.reach_min, reach_at - 0.25)
                job.log.append(f"{skill} {tid}: eye-in-hand refined start button ({hx:.3f}, {hy:.3f}, {hz:.3f})")
                self._move_planar_pose(
                    yaw_now, pre_r, hz,
                    wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke, tol=0.018, step_m=0.12, max_steps_per_wp=40, arm=arm,
                )
            job.log.append(f"{skill} {tid}: decisive press to r={push_r:.3f}m and hold 2.8s")
            self._move_planar_pose(
                yaw_now, push_r, hz,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke,
                tol=0.015, contact_stop_xy=None, step_m=0.045, max_steps_per_wp=30, arm=arm,
            )
            self._hold_steps(2.8, step_s=0.05)
            push_tcp = self._tcp_map_pos(arm=arm)
            contact_confirmed = bool(
                math.hypot(float(push_tcp[0]) - hx, float(push_tcp[1]) - hy) <= 0.10
                and abs(float(push_tcp[2]) - hz) <= 0.08
            )
            job.log.append(f"{skill} {tid}: retract to r={ret_r:.3f}m")
            self._move_planar_pose(
                yaw_now, ret_r, hz,
                wrist_yaw=wy_p, wrist_roll=wr_p, wrist_pitch=pitch_poke, tol=0.024, step_m=0.40, max_steps_per_wp=22, arm=arm,
            )
        self._hold_steps(0.45, step_s=0.05)
        ret_tcp = self._tcp_map_pos(arm=arm)
        retracted_m = round(float(np.linalg.norm(ret_tcp - push_tcp)), 4)
        self._safe_post_motion_reobserve(run_vlm=False)
        pressed_pos = [round(hx, 4), round(hy, 4), round(hz, 4)]
        sib_note = ""
        if elevated_mob_dual:
            with self._lock:
                sib_list = [
                    f"{o_s.id} ({o_s.category}, z={float(o_s.center[2]):.3f}m)"
                    for o_s in self.objects.values()
                    if o_s.id != tid
                    and (
                        _is_pure_pressable_obj(o_s)
                        or "button" in (o_s.category or "").lower()
                    )
                    and 1.35 <= float(o_s.center[2]) < hz - 0.035
                    and abs(float(o_s.center[0]) - hx) <= 0.14
                    and abs(float(o_s.center[1]) - hy) <= 0.22
                ]
            if sib_list:
                sib_note = f"; lower-Z sibling controls on same face: {', '.join(sib_list[:4])}"
        with self._lock:
            post_press_obj = self.objects.get(tid)
            displacement_m = (
                float(np.linalg.norm(post_press_obj.center - before_press_pos))
                if post_press_obj is not None else 0.0
            )
        verified = bool(contact_confirmed and displacement_m >= 0.01)
        job.state = "succeeded"
        job.message = (
            f"{skill} completed on {tid} "
            f"(pressed_pos={pressed_pos}, contact_confirmed={contact_confirmed}, displacement_m={displacement_m:.3f}m, "
            f"verified={verified}, retracted_m={retracted_m:.3f}m){sib_note}"
        )
        job.postcondition = {
            "target": tid,
            "pressed_pos": pressed_pos,
            "contact_confirmed": contact_confirmed,
            "displacement_m": round(displacement_m, 4),
            "verified": verified,
            **({"requires_reobserve": True, "recovery_hint": "re-observe the control and confirm its postcondition"} if not verified else {}),
            "retracted_m": retracted_m,
            **({"arm": arm} if self.is_dual_arm and arm else {}),
        }

    def _execute_wipe(self, job: _SkillJob, plan: dict) -> None:
        on_id = plan.get("on")
        if not isinstance(on_id, str) or on_id not in self.objects:
            job.state = "succeeded"
            job.message = "wipe complete"
            return
        with self._lock:
            sup = self.objects[on_id]
        if sup.category in _PURE_PRESSABLE_CATS and not plan.get("endOffset"):
            self._execute_press(job, "press", {"target": on_id, **plan})
            return
        off = plan.get("offset")
        end_off = plan.get("endOffset")
        c, s = math.cos(sup.yaw), math.sin(sup.yaw)
        if isinstance(off, (list, tuple)) and len(off) >= 2:
            sx = float(sup.center[0] + c * float(off[0]) - s * float(off[1]))
            sy = float(sup.center[1] + s * float(off[0]) + c * float(off[1]))
        else:
            sx, sy = float(sup.center[0]), float(sup.center[1])
        if isinstance(end_off, (list, tuple)) and len(end_off) >= 2:
            ex = float(sup.center[0] + c * float(end_off[0]) - s * float(end_off[1]))
            ey = float(sup.center[1] + s * float(end_off[0]) + c * float(end_off[1]))
        else:
            ex, ey = sx + c * 0.12, sy + s * 0.12
        sz = _cap_lift(sup.top_z + 0.015, self.spec)
        z_hi = _cap_lift(sz + 0.08, self.spec)
        arm: str | None = (
            self._select_arm_for_target((sx, sy, sz), requested_arm=plan.get("arm", "auto"), action="wipe")
            if self.is_dual_arm
            else None
        )
        if arm is not None:
            self.active_arm = arm
        self._move_world_xyz(sx, sy, z_hi, tol=0.020, arm=arm)
        self._move_world_xyz(sx, sy, sz, tol=0.015, contact_stop_z=sz, allow_base_drive=False, arm=arm)
        self._move_world_xyz(ex, ey, sz, tol=0.018, allow_base_drive=False, arm=arm)
        self._move_world_xyz(ex, ey, z_hi, tol=0.020, allow_base_drive=False, arm=arm)
        job.state = "succeeded"
        job.message = "wipe complete"
        if self.is_dual_arm and arm:
            job.postcondition = {"arm": arm}

    @staticmethod
    def _explore_found_objects(obs: dict) -> bool:
        vis = obs.get("visible") or []
        return any(
            str(v.get("category") or "").lower() not in _STRUCTURAL_CATS
            for v in vis
        )

    def _execute_explore(self, job: _SkillJob) -> None:
        self._check_stop(abort_on_stop=True)
        obs0 = self._refresh_perception(force=True, run_crops=False, abort_on_stop=True)
        self._check_stop(abort_on_stop=True)
        if self.fixed_base:
            job.state = "succeeded"
            job.message = f"observed {len(self.objects)} objects from fixed view"
            return
        if self._explore_found_objects(obs0) or (
            not callable(getattr(self.link, "sensors", None))
            and any(o.category not in _STRUCTURAL_CATS for o in self.objects.values())
        ):
            job.state = "succeeded"
            job.message = f"look_around complete at current pose; {len(self.objects)} objects in Ego-State"
            return
        ax, ay, start_yaw = float(self.odometry["x"]), float(self.odometry["y"]), float(self.odometry["yaw"])
        for idx, deg in enumerate((35.0, -35.0, 90.0, -90.0)):
            self._check_stop(abort_on_stop=True)
            target_yaw = wrap_angle(start_yaw + math.radians(deg))
            self._drive_base(ax, ay, target_yaw, max_steps=16, avoid_obstacles=False)
            self._check_stop(abort_on_stop=True)
            obs_k = self._refresh_perception(force=True, run_crops=(idx == 3), abort_on_stop=True)
            self._check_stop(abort_on_stop=True)
            if self._explore_found_objects(obs_k):
                job.state = "succeeded"
                job.message = f"look_around complete at {deg:+.0f}deg; {len(self.objects)} objects in Ego-State"
                return
        self._check_stop(abort_on_stop=True)
        self._drive_base(ax, ay, start_yaw, max_steps=16, avoid_obstacles=False)
        self._check_stop(abort_on_stop=True)
        job.state = "succeeded"
        job.message = f"look_around complete; {len(self.objects)} objects in Ego-State"

    def _prepare_arm_for_navigate(self, gx: float, gy: float) -> None:
        """Retract an extended arm along heading and raise held cargo clear of tabletops before driving."""
        if self.fixed_base:
            return
        hdr = self._read_proprio()
        odom = hdr.get("odometry") or self.odometry
        bx = float(odom.get("x", 0.0))
        by = float(odom.get("y", 0.0))
        if math.hypot(float(gx) - bx, float(gy) - by) <= 0.04:
            return
        yaw_now = float(odom.get("yaw", self.odometry.get("yaw", 0.0)))
        vj = self._virtual_joints(hdr.get("joints") or self.joints)
        cur_r, cur_l = float(vj["reach"]), float(vj["lift"])
        wy, wr, wp = float(vj["wrist_yaw"]), float(vj["wrist_roll"]), float(vj["wrist_pitch"])
        nav_arm = self.active_arm if self.is_dual_arm else None
        has_held = (self.holding_left is not None or self.holding_right is not None or self.held_id is not None) if self.is_dual_arm else (self.held_id is not None)
        safe_r = min(cur_r, max(self.spec.reach_min + 0.04, 0.12))
        if has_held or cur_r > max(float(self.spec.home_reach) + 0.05, 0.28):
            if cur_r > safe_r + 0.03:
                target_r, target_l = self._clamp_reach_lift(safe_r, cur_l)
                self._move_planar_pose(
                    yaw_now, target_r, target_l,
                    wrist_yaw=wy, wrist_roll=wr, wrist_pitch=wp,
                    tol=0.025, step_m=0.22, arm=nav_arm,
                )
                hdr = self._read_proprio()
                vj = self._virtual_joints(hdr.get("joints") or self.joints)
                cur_r, cur_l = float(vj["reach"]), float(vj["lift"])
        if has_held:
            held_set = {x for x in (self.held_id, self.holding_left, self.holding_right) if x is not None}
            with self._lock:
                max_sup_top = max(
                    (float(o.top_z) for o in self.objects.values()
                     if o.id not in held_set and not _is_shelf_cat(o.category)
                     and (
                         _cat_matches_any(o.category, _TABLETOP_SUPPORT_CATS)
                         or o.category in ("plate", "tray")
                     )
                     and 0.25 <= float(o.top_z) <= 1.10),
                    default=0.0,
                )
                held_h = max(
                    (float(self.objects[hid].size[2]) for hid in held_set if hid in self.objects),
                    default=0.06,
                )
            carry_z = _cap_lift(
                max(cur_l, (max_sup_top + held_h + 0.06) if max_sup_top > 0.25 else cur_l),
                self.spec,
            )
            r_lift, l_lift = self._clamp_reach_lift(cur_r, carry_z)
            if l_lift > cur_l + 0.025:
                self._move_planar_pose(
                    yaw_now, r_lift, l_lift,
                    wrist_yaw=wy, wrist_roll=wr, wrist_pitch=wp,
                    tol=0.025, step_m=0.22, arm=nav_arm,
                )

    def _execute_job_worker(self, job: _SkillJob, skill: str, plan: dict) -> None:
        t0 = time.monotonic()
        try:
            self._read_proprio()
        except Exception:
            pass
        tick_lim, sim_lim = self._skill_budget_limits(skill)
        port_step_lim = self._skill_port_step_cap(skill)
        before = None
        try:
            with self._motion_lock:
                if self._world_ledger is not None:
                    with self._lock, self._world_ledger.observing():
                        params = self.receipts.get(job.receipt, {}).get("params", {})
                        before = self._memory_snapshot(skill, plan, params)
                self._skill_clock_ticks = 0
                self._skill_tick_limit = tick_lim
                self._skill_sim_t0 = float(self.stamp)
                self._skill_sim_limit = sim_lim
                self._skill_port_steps_start = int(self._episode_step_count)
                self._skill_port_step_limit = port_step_lim
                self._skill_progress_anchor = None
                self._skill_stall_ticks = 0
                self._skill_phase = skill
                self._in_planned_dwell = False
                self._skill_budget_active = True
                if skill == "look_around":
                    self._execute_explore(job)
                elif skill == "navigate":
                    self._prepare_arm_for_navigate(float(plan["x"]), float(plan["y"]))
                    ok = self._drive_base(
                        float(plan["x"]),
                        float(plan["y"]),
                        float(plan["yaw"]),
                        max_steps=self._nav_step_cap(120),
                    )
                    job.state = "succeeded" if ok else "failed"
                    job.message = (
                        f"arrived at [{self.odometry['x']:.3f}, {self.odometry['y']:.3f}], "
                        f"yawDeg={math.degrees(self.odometry['yaw']):.1f}"
                    ) if ok else "base stalled before reaching goal"
                elif skill == "pick":
                    self._execute_pick(job, plan)
                elif skill == "place":
                    self._execute_place(job, plan)
                elif skill in ("open", "close"):
                    self._execute_open_close(job, skill, plan)
                elif skill in ("press", "turn_on", "turn_off"):
                    self._execute_press(job, skill, plan)
                elif skill in ("assemble_onto", "fasten_onto", "insert_screw_into_hole"):
                    part = plan.get("part")
                    body_id = plan.get("body")
                    arm_req = plan.get("arm", "auto")
                    part_held = (part == self.held_id) or (
                        self.is_dual_arm and part in (self.holding_left, self.holding_right)
                    )
                    if not part_held and isinstance(part, str) and part in self.objects:
                        obj = self.objects[part]
                        sub_pick = {"target": part, "lift": float(obj.center[2]), **({"arm": arm_req} if self.is_dual_arm else {})}
                        self._execute_pick(job, sub_pick)
                    if job.state != "failed" and isinstance(body_id, str) and body_id in self.objects:
                        sup = self.objects[body_id]
                        sz = _cap_lift(sup.top_z + 0.03, self.spec)
                        sub_place = {
                            "support": body_id, "into": False,
                            "spot": [float(sup.center[0]), float(sup.center[1]), sz],
                            "approachLift": _cap_lift(sup.top_z + 0.10, self.spec),
                            **({"arm": arm_req} if self.is_dual_arm else {}),
                        }
                        self._execute_place(job, sub_place)
                elif skill == "wipe":
                    self._execute_wipe(job, plan)
                elif skill == "pour":
                    on_id = plan.get("on")
                    if isinstance(on_id, str) and on_id in self.objects:
                        sup = self.objects[on_id]
                        z_hi = _cap_lift(sup.top_z + 0.10, self.spec)
                        arm_p = (
                            self._select_arm_for_target(sup.center, requested_arm=plan.get("arm", "auto"), action="pour")
                            if self.is_dual_arm
                            else None
                        )
                        if arm_p is not None:
                            self.active_arm = arm_p
                        self._move_world_xyz(float(sup.center[0]), float(sup.center[1]), z_hi, wrist_roll=1.8, arm=arm_p)
                        self._move_world_xyz(float(sup.center[0]), float(sup.center[1]), z_hi, wrist_roll=0.0, arm=arm_p)
                    job.state = "succeeded"
                    job.message = "pour complete"
                else:
                    job.state = "succeeded"
                    job.message = f"{skill} executed"
        except _SkillAborted:
            job.state = "stopped"
            job.message = "stopped"
        except _SkillBudgetExceeded as exc:
            self._skill_budget_active = False
            self._in_planned_dwell = False
            try:
                if not self.fixed_base:
                    ox = float(self.odometry.get("x", 0.0))
                    oy = float(self.odometry.get("y", 0.0))
                    oyaw = float(self.odometry.get("yaw", 0.0))
                    self._send_cmd({"base": [round(ox, 4), round(oy, 4), round(oyaw, 4)]})
                self._read_proprio()
            except Exception:
                pass
            holding_now = self._is_holding_now()
            job.state = "failed"
            job.message = f"{skill} aborted by per-skill budget ({exc})"
            job.postcondition = {
                "budget_exceeded": True,
                "stalled": bool(exc.stalled),
                "skill": skill,
                "phase": exc.phase or skill,
                "holding": holding_now,
                "clock_ticks": int(exc.ticks),
                "port_steps_delta": int(exc.port_steps_delta),
                "sim_elapsed_s": round(float(exc.sim_elapsed_s), 3),
            }
        except _EpisodeEnded as ended:
            job.state = "succeeded" if ended.succeeded else "failed"
            job.message = str(ended)
        except Exception as exc:
            job.state = "failed"
            job.message = f"{type(exc).__name__}: {exc}"
            self.last_error = job.message
            self.alert(job.message, "skill")
        finally:
            self._skill_budget_active = False
            with self._lock:
                if job.state == "failed":
                    self._consecutive_skill_failures += 1
                elif job.state == "succeeded":
                    self._consecutive_skill_failures = 0
                if before is not None:
                    with self._world_ledger.observing():
                        after = self._memory_snapshot(skill, plan, params)
                        self._world_ledger.record(skill, before, after, job.state, job.message, job.postcondition)
            job.timing.append({"phase": skill, "wallS": round(time.monotonic() - t0, 3)})
            job.done.set()

    def _start_job(self, skill: str, receipt_id: str, plan: dict) -> dict:
        with self._lock:
            if self.current_job is not None and self.current_job.state == "running":
                raise RuntimeError(f"skill {self.current_job.skill} ({self.current_job.id}) is still running")
            self._stop_event.clear()
            jid = f"job-{next(self._next_job)}"
            job = _SkillJob(id=jid, skill=skill, receipt=receipt_id)
            self.jobs[jid] = job
            self.current_job = job
            t = threading.Thread(
                target=self._execute_job_worker, args=(job, skill, plan),
                name=f"direct-skill-{jid}", daemon=True,
            )
            self._worker_thread = t
            t.start()
            return job.to_dict()

    def run(self, receipt_id: str, owner: str | None = None) -> dict:
        self._check_control(owner)
        plan = self._consume_receipt(receipt_id)
        skill = self.receipts[receipt_id]["skill"]
        params = self.receipts[receipt_id].get("params") or {}
        target = params.get("target") or params.get("on") or ""
        self._log("skill", f"{skill} start" + (f": {target}" if target else ""))
        return self._start_job(skill, receipt_id, plan)

    def explore(self, owner: str | None = None, timeout_s: float = 120.0) -> dict:
        self._check_control(owner)
        return self._start_job("look_around", "look-around", {"timeoutS": timeout_s})

    def job(self, job_id: str) -> dict:
        with self._lock:
            if job_id not in self.jobs:
                raise KeyError(f"unknown job {job_id!r}")
            res = self.jobs[job_id].to_dict()
        return self._attach_atomic_api_to_job(res)

    def wait(self, job_id: str, timeout: float = 120.0) -> dict:
        with self._lock:
            if job_id not in self.jobs:
                raise KeyError(f"unknown job {job_id!r}")
            job = self.jobs[job_id]
        job.done.wait(timeout=max(0.0, float(timeout)))
        res = job.to_dict()
        return self._attach_atomic_api_to_job(res)

    def stop_motion(self) -> dict:
        self._stop_event.set()
        stopped = None
        t = self._worker_thread
        if self.current_job is not None and self.current_job.state == "running":
            stopped = self.current_job.id
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        return {"stopped": stopped}


def key_is_kept(k: str) -> bool:
    return k != "joint_encoders"


# Backward-compatible alias
DirectMacroRuntime = UniversalEgoRuntime
