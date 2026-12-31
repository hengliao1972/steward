"""Two-layer data-driven registry of robot embodiments and simulator conventions."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from steward.ego.graspnet_planner import EmbodimentSpec

_SPECS_DIR = Path(__file__).resolve().parent
_EMBODIMENTS_DIR = _SPECS_DIR / "embodiments"
_SIMULATORS_DIR = _SPECS_DIR / "simulators"
_TASKS_DIR = _SPECS_DIR / "tasks"
_DEFAULT_DOWN_ROT = (
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
)


def _unit_vec3(v: Any, fallback: Tuple[float, float, float]) -> np.ndarray:
    arr = np.asarray(v if v is not None else fallback, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if n < 1e-9:
        arr = np.asarray(fallback, dtype=np.float64)
        n = float(np.linalg.norm(arr))
    return arr / n


def _format_axis(v: np.ndarray) -> str:
    idx = int(np.argmax(np.abs(v)))
    names = ("X", "Y", "Z")
    if float(np.max(np.abs(v))) >= 0.95:
        sign = "+" if float(v[idx]) >= 0.0 else "-"
        return f"{sign}{names[idx]}"
    return "[" + ", ".join(f"{float(c):+.2f}" for c in v) + "]"


def _describe_cam_vec(vx: float, vy: float, vz: float) -> str:
    """Convert an OpenCV camera-frame vector (+x right, +y down, +z forward) to an image direction."""
    r2 = math.hypot(vx, vy)
    if r2 < 0.25:
        return "into-scene (away from camera)" if vz >= 0.0 else "toward camera"
    nx, ny = vx / r2, vy / r2
    if abs(nx) >= 0.90:
        return "image-RIGHT" if nx > 0.0 else "image-LEFT"
    if abs(ny) >= 0.90:
        return "image-DOWN" if ny > 0.0 else "image-UP"
    v_part = "LOWER" if ny > 0.0 else "UPPER"
    h_part = "RIGHT" if nx > 0.0 else "LEFT"
    return f"image-{v_part}-{h_part}"


def compute_finger_gap_m(
    finger_qpos: Sequence[float],
    *,
    mode: str = "opening_sum",
    max_width_m: float = 0.080,
) -> float:
    """Compute physical jaw opening width (m) from raw finger encoder readings.

    Supported modes:
      - ``"opening_sum"``: ``sum(|q|)`` (e.g. Franka Panda, ALOHA, WidowX).
      - ``"angular_custom"``: hinge angles do not supply a metric gap (NaN).
      - ``"closing_sum"``: ``max(0, max_width_m - sum(|q|))`` (e.g. MetaWorld Sawyer).
      - ``"normalized_0_1"``: ``max_width_m * (1 - clamp(mean(q), 0, 1))`` where ``0=open, 1=closed``
        (e.g. Robotiq 2F-85 normalized control).
    """
    m = str(mode).strip().lower()
    if m == "angular_custom":
        # No metric gap follows from hinge angles without a linkage model.
        return math.nan
    if m == "closing_sum":
        return max(0.0, float(max_width_m) - sum(abs(float(q)) for q in finger_qpos))
    if m == "normalized_0_1":
        if not finger_qpos:
            return float(max_width_m)
        mean_q = sum(float(q) for q in finger_qpos) / float(len(finger_qpos))
        clamped = max(0.0, min(1.0, mean_q))
        return float(max_width_m) * (1.0 - clamped)
    return float(sum(abs(float(q)) for q in finger_qpos))


@dataclass(frozen=True)
class Box3D:
    """Axis-aligned bounding box in the TCP/grip_site frame."""

    name: str
    mins: np.ndarray
    maxs: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "mins", np.asarray(self.mins, dtype=np.float64).reshape(3))
        object.__setattr__(self, "maxs", np.asarray(self.maxs, dtype=np.float64).reshape(3))

    def corners(self) -> np.ndarray:
        x0, y0, z0 = self.mins
        x1, y1, z1 = self.maxs
        return np.array(
            [
                [x0, y0, z0],
                [x0, y0, z1],
                [x0, y1, z0],
                [x0, y1, z1],
                [x1, y0, z0],
                [x1, y0, z1],
                [x1, y1, z0],
                [x1, y1, z1],
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class MeshPartSpec:
    """Rigid mesh link in canonical TCP frame for voxel+EDT gripper collision checking."""

    name: str
    path: str
    role: str = "static"  # "static" or "finger"
    T_tcp_mesh: Tuple[Tuple[float, float, float, float], ...] = (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
    slide_axis_tcp: Tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class GripperGeometrySpec:
    """Parametric gripper geometry and finger encoder semantics in grip_site frame (+Z approach, +X opening)."""

    gripper_type: str = "parallel_jaw"
    max_width_m: float = 0.080
    min_width_m: float = 0.0
    finger_thickness_m: float = 0.026
    finger_y_half_m: float = 0.012
    finger_z_min_m: float = -0.045
    finger_z_max_m: float = 0.010
    finger_open_clearance_m: float = 0.010
    flange_to_pinch_m: float = 0.0
    pinch_center_z_m: float = 0.0
    gap_closed_m: float = 0.0
    opening_stroke_m: Optional[float] = None
    finger_qpos_mode: str = "opening_sum"
    min_hold_gap_m: float = 0.008
    width_grasp_check_reliable: bool = True
    hold_feedback_mode: str = "finger_gap"
    static_boxes: Tuple[Box3D, ...] = ()
    collision_meshes: Tuple[MeshPartSpec, ...] = ()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GripperGeometrySpec":
        boxes = tuple(
            Box3D(
                name=str(b["name"]),
                mins=np.asarray(b["mins"], dtype=np.float64),
                maxs=np.asarray(b["maxs"], dtype=np.float64),
            )
            for b in (data.get("static_boxes") or [])
        )
        meshes = tuple(
            MeshPartSpec(
                name=str(m["name"]),
                path=str(m["path"]),
                role=str(m.get("role", "static")),
                T_tcp_mesh=tuple(
                    tuple(float(v) for v in row) for row in (m.get("T_tcp_mesh") or np.eye(4).tolist())
                ),
                slide_axis_tcp=tuple(float(v) for v in (m.get("slide_axis_tcp") or (0.0, 0.0, 0.0))),
            )
            for m in (data.get("collision_meshes") or [])
        )
        raw_stroke = data.get("opening_stroke_m")
        hold_mode = str(data.get("hold_feedback_mode", "finger_gap")).strip().lower()
        if hold_mode not in ("finger_gap", "port_boolean"):
            raise ValueError(
                f"Invalid hold_feedback_mode {hold_mode!r}; expected 'finger_gap' or 'port_boolean'"
            )
        return cls(
            gripper_type=str(data.get("gripper_type", "parallel_jaw")),
            max_width_m=float(data.get("max_width_m", 0.080)),
            min_width_m=float(data.get("min_width_m", 0.0)),
            finger_thickness_m=float(data.get("finger_thickness_m", 0.026)),
            finger_y_half_m=float(data.get("finger_y_half_m", 0.012)),
            finger_z_min_m=float(data.get("finger_z_min_m", -0.045)),
            finger_z_max_m=float(data.get("finger_z_max_m", 0.010)),
            finger_open_clearance_m=float(data.get("finger_open_clearance_m", 0.010)),
            flange_to_pinch_m=float(data.get("flange_to_pinch_m", 0.0)),
            pinch_center_z_m=float(data.get("pinch_center_z_m", 0.0)),
            gap_closed_m=float(data.get("gap_closed_m", 0.0)),
            opening_stroke_m=float(raw_stroke) if raw_stroke is not None else None,
            finger_qpos_mode=str(data.get("finger_qpos_mode", "opening_sum")),
            min_hold_gap_m=float(data.get("min_hold_gap_m", 0.008)),
            width_grasp_check_reliable=bool(data.get("width_grasp_check_reliable", True)),
            hold_feedback_mode=hold_mode,
            static_boxes=boxes,
            collision_meshes=meshes,
        )

    def compute_gap_m(self, finger_qpos: Sequence[float]) -> float:
        return compute_finger_gap_m(
            finger_qpos, mode=self.finger_qpos_mode, max_width_m=self.max_width_m
        )

    def boxes_for_width(self, width_m: float, include_wrist: bool = True) -> List[Box3D]:
        half_open = min(
            0.5 * float(self.max_width_m) - 0.001,
            max(0.018, 0.5 * float(width_m) + float(self.finger_open_clearance_m)),
        )
        half_open = max(0.005, half_open)
        ft = float(self.finger_thickness_m)
        fy = float(self.finger_y_half_m)
        fz0 = float(self.finger_z_min_m)
        fz1 = float(self.finger_z_max_m)
        out: List[Box3D] = [
            Box3D(
                name="left_finger",
                mins=np.array([half_open, -fy, fz0], dtype=np.float64),
                maxs=np.array([half_open + ft, fy, fz1], dtype=np.float64),
            ),
            Box3D(
                name="right_finger",
                mins=np.array([-(half_open + ft), -fy, fz0], dtype=np.float64),
                maxs=np.array([-half_open, fy, fz1], dtype=np.float64),
            ),
        ]
        for b in self.static_boxes:
            if not include_wrist and b.name == "wrist":
                continue
            out.append(b)
        return out

    def world_envelope_at_pose(
        self,
        R_base_tcp: np.ndarray,
        width_m: Optional[float] = None,
        include_wrist: bool = True,
    ) -> Tuple[float, float, float]:
        """Return ``(horiz_radius_m, z_below_m, z_above_m)`` of oriented gripper boxes in base frame."""
        R = np.asarray(R_base_tcp, dtype=np.float64).reshape(3, 3)
        w = float(self.max_width_m if width_m is None else width_m)
        boxes = self.boxes_for_width(w, include_wrist=include_wrist)
        if not boxes:
            return 0.05, 0.025, 0.10
        all_corners = np.vstack([b.corners() for b in boxes])
        world_pts = all_corners @ R.T
        z_below_m = max(0.025, float(-np.min(world_pts[:, 2])))
        z_above_m = max(0.10, float(np.max(world_pts[:, 2])))
        horiz_radius_m = max(0.05, float(np.max(np.linalg.norm(world_pts[:, :2], axis=1))))
        return horiz_radius_m, z_below_m, z_above_m


@dataclass(frozen=True)
class EmbodimentProfile:
    """Full robot-body specification loaded from ``specs/embodiments/*.json``."""

    id: str
    aliases: Tuple[str, ...] = ()
    description: str = ""
    arm_dof: int = 7
    orientation_controllable: bool = True
    mobile_base: bool = False
    bimanual: bool = False
    use_cgn: bool = True
    arms: Tuple[str, ...] = ()
    reference_frame: str = "robot0_base"
    primary_camera: str = "agentview"
    wrist_camera: Optional[str] = "robot0_eye_in_hand"
    extra_cameras: Tuple[str, ...] = ()
    wrist_cam_crop_bottom_frac: float = 0.12
    max_reach_xy_m: float = 0.98
    workspace_xy_bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.06, 0.95), (-0.55, 0.55))
    workspace_z_bounds: Tuple[float, float] = (-0.15, 0.62)
    z_ceiling_m: float = 0.45
    base_exclusion_radius_m: float = 0.24
    base_exclusion_z_min_m: float = 0.04
    shoulder_z_m: float = 0.36
    arm_shoulder_y_m: float = 0.0
    tcp_exclusion_radius_m: float = 0.14
    forearm_capsule_radius_m: float = 0.11
    ws_inner_radius_m: float = 0.16
    inspect_margin_m: float = 0.12
    push_max_radius_m: Optional[float] = None
    bimanual_shared_y_band_m: Optional[Tuple[float, float]] = None
    low_object_top_down_ratio: float = 0.0
    default_down_rotation: Tuple[Tuple[float, float, float], ...] = _DEFAULT_DOWN_ROT
    hold_wide_gap_m: float = 0.015
    hold_flush_gap_m: float = 0.002
    hold_wrist_min_gap_m: float = 0.004
    R_hand_to_tool: Optional[Tuple[Tuple[float, float, float], ...]] = None
    gripper: GripperGeometrySpec = field(default_factory=GripperGeometrySpec)
    source_metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbodimentProfile":
        raw_xy = data.get("workspace_xy_bounds") or [[0.06, 0.95], [-0.55, 0.55]]
        xy_bounds = (
            (float(raw_xy[0][0]), float(raw_xy[0][1])),
            (float(raw_xy[1][0]), float(raw_xy[1][1])),
        )
        raw_z = data.get("workspace_z_bounds") or [-0.15, 0.62]
        z_bounds = (float(raw_z[0]), float(raw_z[1]))
        raw_r = data.get("R_hand_to_tool")
        r_mat = (
            tuple(tuple(float(v) for v in row) for row in raw_r)
            if raw_r is not None
            else None
        )
        raw_down = data.get("default_down_rotation")
        down_mat = (
            tuple(tuple(float(v) for v in row) for row in raw_down)
            if raw_down is not None
            else _DEFAULT_DOWN_ROT
        )
        raw_push_r = data.get("push_max_radius_m")
        raw_shared_y = data.get("bimanual_shared_y_band_m")
        shared_y_band = (
            (float(raw_shared_y[0]), float(raw_shared_y[1]))
            if isinstance(raw_shared_y, (list, tuple)) and len(raw_shared_y) == 2
            else None
        )
        raw_wrist = data.get("wrist_camera")
        wrist_cam = str(raw_wrist) if raw_wrist else None
        return cls(
            id=str(data["id"]),
            aliases=tuple(str(a) for a in (data.get("aliases") or [])),
            description=str(data.get("description", "")),
            arm_dof=int(data.get("arm_dof", 7)),
            orientation_controllable=bool(data.get("orientation_controllable", True)),
            mobile_base=bool(data.get("mobile_base", False)),
            bimanual=bool(data.get("bimanual", False)),
            use_cgn=bool(data.get("use_cgn", True)),
            arms=tuple(str(a) for a in (data.get("arms") or [])),
            reference_frame=str(data.get("reference_frame", "robot0_base")),
            primary_camera=str(data.get("primary_camera", "agentview")),
            wrist_camera=wrist_cam,
            extra_cameras=tuple(str(c) for c in (data.get("extra_cameras") or [])),
            wrist_cam_crop_bottom_frac=float(data.get("wrist_cam_crop_bottom_frac", 0.12)),
            max_reach_xy_m=float(data.get("max_reach_xy_m", 0.98)),
            workspace_xy_bounds=xy_bounds,
            workspace_z_bounds=z_bounds,
            z_ceiling_m=float(data.get("z_ceiling_m", 0.45)),
            base_exclusion_radius_m=float(data.get("base_exclusion_radius_m", 0.24)),
            base_exclusion_z_min_m=float(data.get("base_exclusion_z_min_m", 0.04)),
            shoulder_z_m=float(data.get("shoulder_z_m", 0.36)),
            arm_shoulder_y_m=float(data.get("arm_shoulder_y_m", 0.0)),
            tcp_exclusion_radius_m=float(data.get("tcp_exclusion_radius_m", 0.14)),
            forearm_capsule_radius_m=float(data.get("forearm_capsule_radius_m", 0.11)),
            ws_inner_radius_m=float(data.get("ws_inner_radius_m", 0.16)),
            inspect_margin_m=float(data.get("inspect_margin_m", 0.12)),
            push_max_radius_m=float(raw_push_r) if raw_push_r is not None else None,
            bimanual_shared_y_band_m=shared_y_band,
            low_object_top_down_ratio=float(data.get("low_object_top_down_ratio", 0.0)),
            default_down_rotation=down_mat,
            hold_wide_gap_m=float(data.get("hold_wide_gap_m", 0.015)),
            hold_flush_gap_m=float(data.get("hold_flush_gap_m", 0.002)),
            hold_wrist_min_gap_m=float(data.get("hold_wrist_min_gap_m", 0.004)),
            R_hand_to_tool=r_mat,
            gripper=GripperGeometrySpec.from_dict(data.get("gripper") or {}),
            source_metadata=dict(data.get("source_metadata") or {}),
        )

    def to_planner_spec(self, *, control_dt_s: float = 0.05) -> EmbodimentSpec:
        """Convert this full profile into the lightweight ``EmbodimentSpec`` used by planner/runtime."""
        sboxes = tuple(
            (
                b.name,
                (float(b.mins[0]), float(b.mins[1]), float(b.mins[2])),
                (float(b.maxs[0]), float(b.maxs[1]), float(b.maxs[2])),
            )
            for b in self.gripper.static_boxes
        )
        cmeshes = tuple(
            (m.name, m.path, m.role, m.T_tcp_mesh, m.slide_axis_tcp)
            for m in self.gripper.collision_meshes
        )
        return EmbodimentSpec(
            name=self.id,
            max_width_m=self.gripper.max_width_m,
            finger_thick_m=self.gripper.finger_thickness_m,
            dof=self.arm_dof,
            mobile_base=self.mobile_base,
            bimanual=self.bimanual,
            arms=self.arms,
            bimanual_shared_y_band_m=self.bimanual_shared_y_band_m,
            low_object_top_down_ratio=self.low_object_top_down_ratio,
            ws_x_range=self.workspace_xy_bounds[0],
            ws_y_range=self.workspace_xy_bounds[1],
            ws_max_radius_m=self.max_reach_xy_m,
            ws_z_range=self.workspace_z_bounds,
            z_ceiling_m=self.z_ceiling_m,
            min_hold_gap_m=self.gripper.min_hold_gap_m,
            base_exclusion_radius_m=self.base_exclusion_radius_m,
            base_exclusion_z_min_m=self.base_exclusion_z_min_m,
            shoulder_z_m=self.shoulder_z_m,
            arm_shoulder_y_m=self.arm_shoulder_y_m,
            tcp_exclusion_radius_m=self.tcp_exclusion_radius_m,
            forearm_capsule_radius_m=self.forearm_capsule_radius_m,
            orientation_controllable=self.orientation_controllable,
            width_grasp_check_reliable=self.gripper.width_grasp_check_reliable,
            hold_feedback_mode=self.gripper.hold_feedback_mode,
            use_cgn=self.use_cgn,
            finger_qpos_mode=self.gripper.finger_qpos_mode,
            control_dt_s=float(control_dt_s),
            R_hand_to_tool=self.R_hand_to_tool,
            gripper_type=self.gripper.gripper_type,
            finger_y_half_m=self.gripper.finger_y_half_m,
            finger_z_min_m=self.gripper.finger_z_min_m,
            finger_z_max_m=self.gripper.finger_z_max_m,
            finger_open_clearance_m=self.gripper.finger_open_clearance_m,
            flange_to_pinch_m=self.gripper.flange_to_pinch_m,
            pinch_center_z_m=self.gripper.pinch_center_z_m,
            wrist_cam_crop_bottom_frac=self.wrist_cam_crop_bottom_frac,
            extra_cameras=self.extra_cameras,
            ws_inner_radius_m=self.ws_inner_radius_m,
            inspect_margin_m=self.inspect_margin_m,
            push_max_radius_m=self.push_max_radius_m,
            default_down_rotation=self.default_down_rotation,
            hold_wide_gap_m=self.hold_wide_gap_m,
            hold_flush_gap_m=self.hold_flush_gap_m,
            hold_wrist_min_gap_m=self.hold_wrist_min_gap_m,
            static_boxes=sboxes,
            collision_meshes=cmeshes,
        )


@dataclass(frozen=True)
class SemanticFrameSpec:
    """Benchmark-level spatial semantic frame anchored in base/world coordinates."""

    convention: str = "canonical_front_viewer"
    reference_frame: str = "robot0_base"
    front_vec: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64))
    right_vec: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float64))
    up_vec: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    summary: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "front_vec", _unit_vec3(self.front_vec, (1.0, 0.0, 0.0)))
        object.__setattr__(self, "right_vec", _unit_vec3(self.right_vec, (0.0, 1.0, 0.0)))
        object.__setattr__(self, "up_vec", _unit_vec3(self.up_vec, (0.0, 0.0, 1.0)))

    @property
    def back_vec(self) -> np.ndarray:
        return -self.front_vec

    @property
    def left_vec(self) -> np.ndarray:
        return -self.right_vec

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticFrameSpec":
        return cls(
            convention=str(data.get("convention", "canonical_front_viewer")),
            reference_frame=str(data.get("reference_frame", "robot0_base")),
            front_vec=np.asarray(data.get("front_vec", [1.0, 0.0, 0.0]), dtype=np.float64),
            right_vec=np.asarray(data.get("right_vec", [0.0, 1.0, 0.0]), dtype=np.float64),
            up_vec=np.asarray(data.get("up_vec", [0.0, 0.0, 1.0]), dtype=np.float64),
            summary=str(data.get("summary", "")).strip(),
        )

    def project_to_camera(self, T_base_cam: np.ndarray) -> Dict[str, Any]:
        """Project semantic axes into OpenCV camera frame (+x right, +y down, +z into scene)."""
        T = np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4)
        R_bc = T[:3, :3]
        axes = {
            "front": self.front_vec,
            "back": self.back_vec,
            "left": self.left_vec,
            "right": self.right_vec,
            "up": self.up_vec,
        }
        cam_vecs: Dict[str, List[float]] = {}
        descs: Dict[str, str] = {}
        for name, vec_b in axes.items():
            vc = R_bc.T @ vec_b
            cam_vecs[name] = [float(vc[0]), float(vc[1]), float(vc[2])]
            descs[name] = _describe_cam_vec(float(vc[0]), float(vc[1]), float(vc[2]))

        fvx, fvy = cam_vecs["front"][0], cam_vecs["front"][1]
        rvx, rvy = cam_vecs["right"][0], cam_vecs["right"][1]
        if self.convention.startswith("robot_egocentric"):
            is_canonical = (rvx > 0.70) and (fvy < -0.25) and (abs(fvx) < 0.45)
        else:
            is_canonical = (rvx > 0.70) and (fvy > 0.25) and (abs(fvx) < 0.45)

        def _norm2(x: float, y: float) -> Tuple[float, float]:
            n = math.hypot(x, y)
            return (0.0, 0.0) if n < 1e-6 else (x / n, y / n)

        return {
            "cam_vecs": cam_vecs,
            "descriptions": descs,
            "is_non_canonical": not is_canonical,
            "front_img_2d": _norm2(fvx, fvy),
            "right_img_2d": _norm2(rvx, rvy),
        }

    def camera_prompt_note(
        self,
        T_base_cam: Optional[np.ndarray],
        camera_name: str = "agentview",
        always_include: bool = False,
    ) -> str:
        """Build a concise prompt block mapping task semantic directions onto the camera image."""
        if T_base_cam is None:
            return ""
        try:
            proj = self.project_to_camera(T_base_cam)
        except Exception:
            return ""
        descs = proj["descriptions"]
        f_ax = _format_axis(self.front_vec)
        b_ax = _format_axis(self.back_vec)
        l_ax = _format_axis(self.left_vec)
        r_ax = _format_axis(self.right_vec)
        if proj["is_non_canonical"]:
            return (
                f"IMPORTANT - ROTATED / NON-CANONICAL CAMERA VIEWPOINT ({camera_name}):\n"
                "This camera is NOT viewing from the standard front perspective, so raw screen "
                "left/right/up/down do NOT match task words!\n"
                "Exact mapping of TASK semantic directions in THIS image (and 3D base coordinates):\n"
                f"  - task 'front' ({f_ax}) -> {descs['front']}\n"
                f"  - task 'back'  ({b_ax})  -> {descs['back']}\n"
                f"  - task 'left'  ({l_ax})  -> {descs['left']}\n"
                f"  - task 'right' ({r_ax}) -> {descs['right']}\n"
                "Use these exact semantic directions rather than raw image left/right!"
            )
        if always_include:
            return (
                f"Semantic directions in {camera_name}: "
                f"front ({f_ax})={descs['front']}, back={descs['back']}, "
                f"left ({l_ax})={descs['left']}, right ({r_ax})={descs['right']}."
            )
        return ""


@dataclass(frozen=True)
class SimulatorSpec:
    """Simulator/benchmark protocol and quirk specification loaded from ``specs/simulators/*.json``."""

    id: str
    aliases: Tuple[str, ...] = ()
    description: str = ""
    default_embodiment: str = "franka_panda"
    port_script: Optional[str] = None
    action_interface: str = "tcp_6dof_osc"
    ik_mode: str = "mujoco_6dof"
    control_dt_s: float = 0.05
    wait_dt_s: float = 0.05
    control_freq_hz: float = 20.0
    max_steps: int = 600
    default_resolution: Tuple[int, int] = (128, 128)
    split_counts: Dict[str, int] = field(default_factory=dict)
    primary_camera: str = "agentview"
    wrist_camera: Optional[str] = "robot0_eye_in_hand"
    available_cameras: Tuple[str, ...] = ()
    upright_flip_cameras: Tuple[str, ...] = ()
    semantic_frame: SemanticFrameSpec = field(default_factory=SemanticFrameSpec)
    hidden_goal_tasks: Tuple[str, ...] = ()
    quirks: Tuple[str, ...] = ()
    vlm_prompt_hints: Tuple[str, ...] = ()
    task_text_file: Optional[str] = None
    launch: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimulatorSpec":
        cams = data.get("cameras") or {}
        res = data.get("default_resolution") or [128, 128]
        raw_wrist = cams.get("wrist")
        return cls(
            id=str(data["id"]),
            aliases=tuple(str(a) for a in (data.get("aliases") or [])),
            description=str(data.get("description", "")),
            default_embodiment=str(data.get("default_embodiment", "franka_panda")),
            port_script=str(data["port_script"]) if data.get("port_script") else None,
            action_interface=str(data.get("action_interface", "tcp_6dof_osc")),
            ik_mode=str(data.get("ik_mode", "mujoco_6dof")),
            control_dt_s=float(data.get("control_dt_s", 0.05)),
            wait_dt_s=float(data.get("wait_dt_s", data.get("control_dt_s", 0.05))),
            control_freq_hz=float(data.get("control_freq_hz", 20.0)),
            max_steps=int(data.get("max_steps", 600)),
            default_resolution=(int(res[0]), int(res[1])),
            split_counts={str(k): int(v) for k, v in (data.get("split_counts") or {}).items()},
            primary_camera=str(cams.get("primary", "agentview")),
            wrist_camera=str(raw_wrist) if raw_wrist else None,
            available_cameras=tuple(str(c) for c in (cams.get("available") or [])),
            upright_flip_cameras=tuple(str(c) for c in (cams.get("upright_flip_cameras") or [])),
            semantic_frame=SemanticFrameSpec.from_dict(data.get("semantic_frame") or {}),
            hidden_goal_tasks=tuple(str(t) for t in (data.get("hidden_goal_tasks") or [])),
            quirks=tuple(str(q) for q in (data.get("quirks") or [])),
            vlm_prompt_hints=tuple(str(h) for h in (data.get("vlm_prompt_hints") or [])),
            task_text_file=str(data["task_text_file"]) if data.get("task_text_file") else None,
            launch=dict(data.get("launch") or {}),
        )

    def is_goal_observable(self, task_name: str) -> bool:
        return str(task_name).strip() not in self.hidden_goal_tasks

    def load_task_texts(self) -> Dict[str, str]:
        if not self.task_text_file:
            return {}
        path = Path(self.task_text_file)
        if not path.is_absolute():
            path = _TASKS_DIR / path
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()}


@dataclass(frozen=True)
class RuntimeSpecBundle:
    """Paired robot embodiment profile and simulator convention spec."""

    embodiment: EmbodimentProfile
    simulator: Optional[SimulatorSpec] = None


_EMBODIMENT_BY_ID: Optional[Dict[str, EmbodimentProfile]] = None
_EMBODIMENT_ALIAS: Optional[Dict[str, str]] = None
_SIMULATOR_BY_ID: Optional[Dict[str, SimulatorSpec]] = None
_SIMULATOR_ALIAS: Optional[Dict[str, str]] = None


def reload_specs() -> None:
    """Clear in-memory caches and reload JSON specs on next lookup."""
    global _EMBODIMENT_BY_ID, _EMBODIMENT_ALIAS, _SIMULATOR_BY_ID, _SIMULATOR_ALIAS
    _EMBODIMENT_BY_ID = None
    _EMBODIMENT_ALIAS = None
    _SIMULATOR_BY_ID = None
    _SIMULATOR_ALIAS = None


def _ensure_embodiments() -> Tuple[Dict[str, EmbodimentProfile], Dict[str, str]]:
    global _EMBODIMENT_BY_ID, _EMBODIMENT_ALIAS
    if _EMBODIMENT_BY_ID is not None and _EMBODIMENT_ALIAS is not None:
        return _EMBODIMENT_BY_ID, _EMBODIMENT_ALIAS
    by_id: Dict[str, EmbodimentProfile] = {}
    aliases: Dict[str, str] = {}
    for p in sorted(_EMBODIMENTS_DIR.glob("*.json")):
        prof = EmbodimentProfile.from_dict(json.loads(p.read_text(encoding="utf-8")))
        if prof.id in by_id:
            raise ValueError(f"Duplicate embodiment id {prof.id!r} in {p.name}")
        by_id[prof.id] = prof
        for raw_key in (prof.id, *prof.aliases):
            lk = raw_key.lower()
            prev = aliases.get(lk)
            if prev is not None and prev != prof.id:
                raise ValueError(f"Duplicate embodiment alias {raw_key!r}: {prev!r} vs {prof.id!r}")
            aliases[lk] = prof.id
    _EMBODIMENT_BY_ID = by_id
    _EMBODIMENT_ALIAS = aliases
    return by_id, aliases


def _ensure_simulators() -> Tuple[Dict[str, SimulatorSpec], Dict[str, str]]:
    global _SIMULATOR_BY_ID, _SIMULATOR_ALIAS
    if _SIMULATOR_BY_ID is not None and _SIMULATOR_ALIAS is not None:
        return _SIMULATOR_BY_ID, _SIMULATOR_ALIAS
    by_id: Dict[str, SimulatorSpec] = {}
    aliases: Dict[str, str] = {}
    for p in sorted(_SIMULATORS_DIR.glob("*.json")):
        spec = SimulatorSpec.from_dict(json.loads(p.read_text(encoding="utf-8")))
        if spec.id in by_id:
            raise ValueError(f"Duplicate simulator id {spec.id!r} in {p.name}")
        by_id[spec.id] = spec
        for raw_key in (spec.id, *spec.aliases):
            lk = raw_key.lower()
            prev = aliases.get(lk)
            if prev is not None and prev != spec.id:
                raise ValueError(f"Duplicate simulator alias {raw_key!r}: {prev!r} vs {spec.id!r}")
            aliases[lk] = spec.id
    _SIMULATOR_BY_ID = by_id
    _SIMULATOR_ALIAS = aliases
    return by_id, aliases


def list_embodiments() -> List[str]:
    by_id, _ = _ensure_embodiments()
    return sorted(by_id.keys())


def get_embodiment(name: str) -> EmbodimentProfile:
    by_id, aliases = _ensure_embodiments()
    key = str(name or "").strip().lower()
    if key in aliases:
        return by_id[aliases[key]]
    raise KeyError(f"Unknown embodiment {name!r}; available: {sorted(by_id.keys())}")


def list_simulators() -> List[str]:
    by_id, _ = _ensure_simulators()
    return sorted(by_id.keys())


def get_simulator(name: str) -> SimulatorSpec:
    by_id, aliases = _ensure_simulators()
    key = str(name or "").strip().lower()
    if key in aliases:
        return by_id[aliases[key]]
    raise KeyError(f"Unknown simulator {name!r}; available: {sorted(by_id.keys())}")


def resolve_from_identity(
    identity: Dict[str, Any],
    *,
    benchmark_hint: Optional[str] = None,
) -> RuntimeSpecBundle:
    """Resolve ``(EmbodimentProfile, SimulatorSpec)`` from a robot port ``/identity`` dict."""
    sim_by_id, sim_aliases = _ensure_simulators()
    emb_by_id, emb_aliases = _ensure_embodiments()

    episode = str(identity.get("episode") or "").lower()
    sim_candidates: List[str] = []
    for raw in (benchmark_hint, identity.get("benchmark"), identity.get("suite")):
        s = str(raw or "").strip().lower()
        if s:
            sim_candidates.append(s)
    if episode:
        for prefix in ("libero-plus", "libero-pro", "libero", "metaworld", "robocasa", "robotwin", "steward", "calvin", "maniskill3"):
            if episode.startswith(prefix):
                sim_candidates.append(prefix)
                break

    sim_spec: Optional[SimulatorSpec] = None
    for cand in sim_candidates:
        if cand in sim_aliases:
            sim_spec = sim_by_id[sim_aliases[cand]]
            break
    if sim_spec is None:
        for cand in sim_candidates:
            for alias_k, target_id in sim_aliases.items():
                if cand.startswith(alias_k):
                    sim_spec = sim_by_id[target_id]
                    break
            if sim_spec is not None:
                break

    emb_candidates: List[str] = []
    for raw in (identity.get("body"), identity.get("embodiment"), identity.get("benchmarkRobot")):
        s = str(raw or "").strip().lower()
        if s:
            emb_candidates.append(s)
    if sim_spec is not None:
        emb_candidates.append(sim_spec.default_embodiment.lower())

    emb_prof: Optional[EmbodimentProfile] = None
    for cand in emb_candidates:
        if cand in emb_aliases:
            emb_prof = emb_by_id[emb_aliases[cand]]
            break
    if emb_prof is None:
        emb_prof = emb_by_id["franka_panda"]

    # SimplerEnv /identity names the body, without a benchmark or task.
    # The two robots have distinct cameras and control rates.
    if sim_spec is None and emb_prof.id in {"simplerenv_google_robot", "simplerenv_widowx"}:
        sim_spec = sim_by_id[emb_prof.id]
    return RuntimeSpecBundle(embodiment=emb_prof, simulator=sim_spec)
