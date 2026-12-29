"""General URDF/STL voxel + Euclidean distance transform (EDT) gripper collision checker.

Rasterizes real gripper STL meshes into compact 3D occupancy + metric clearance grids
once per ``(path, T_tcp_mesh, voxel_size_m)`` so 6-DoF grasp screening evaluates hundreds
of candidate poses against 10k+ obstacle points in a few milliseconds without coupling to
any physics engine. Falls back seamlessly to embodiment OBB boxes when meshes are omitted
or unavailable on disk.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

# Type alias matching EmbodimentSpec.collision_meshes (frozen & hashable).
CollisionMeshTuple = Tuple[
    str,
    str,
    str,
    Tuple[Tuple[float, float, float, float], ...],
    Tuple[float, float, float],
]

_STL_TRI_CACHE: Dict[str, np.ndarray] = {}
_PART_CACHE: Dict[Tuple[str, bytes, float, float], "GripperMeshPart"] = {}
_COLLIDER_CACHE: Dict[Tuple[CollisionMeshTuple, ...], Optional["GripperMeshCollider"]] = {}


def _load_stl_triangles(path: Path) -> np.ndarray:
    """Load binary or ASCII STL into float64 array of shape ``(M, 3, 3)``."""
    key = str(path.resolve())
    cached = _STL_TRI_CACHE.get(key)
    if cached is not None:
        return cached
    raw = path.read_bytes()
    tris: Optional[np.ndarray] = None
    if len(raw) >= 84:
        n_tri = struct.unpack_from("<I", raw, 80)[0]
        if 84 + 50 * n_tri == len(raw) and n_tri > 0:
            dt = np.dtype(
                [
                    ("n", "<f4", (3,)),
                    ("v0", "<f4", (3,)),
                    ("v1", "<f4", (3,)),
                    ("v2", "<f4", (3,)),
                    ("attr", "<u2"),
                ]
            )
            arr = np.frombuffer(raw, dtype=dt, count=n_tri, offset=84)
            tris = np.stack([arr["v0"], arr["v1"], arr["v2"]], axis=1).astype(np.float64)
    if tris is None:
        # ASCII STL fallback.
        verts: List[Tuple[float, float, float]] = []
        for line in raw.decode("utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.startswith("vertex "):
                parts = s.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        n_tri = len(verts) // 3
        if n_tri <= 0:
            raise ValueError(f"Empty or unreadable STL mesh: {path}")
        tris = np.asarray(verts[: n_tri * 3], dtype=np.float64).reshape(n_tri, 3, 3)
    _STL_TRI_CACHE[key] = tris
    return tris


def _sample_triangles_surface(tris: np.ndarray, step_m: float, max_samples_per_tri: int = 256) -> np.ndarray:
    """Sample points densely enough on every triangle to avoid holes during voxelization."""
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    e01 = np.linalg.norm(v1 - v0, axis=1)
    e02 = np.linalg.norm(v2 - v0, axis=1)
    e12 = np.linalg.norm(v2 - v1, axis=1)
    max_edge = np.maximum(np.maximum(e01, e02), e12)
    # Bin triangles by subdivision count so sampling is fully vectorized per bin.
    max_side = max(1, int(math.sqrt(max_samples_per_tri)))
    divs = np.clip(np.ceil(max_edge / max(1e-4, step_m)).astype(np.int32), 1, max_side)

    chunks: List[np.ndarray] = [v0, v1, v2]
    for d in np.unique(divs):
        if d <= 1:
            continue
        mask = divs == d
        sub = tris[mask]
        a_list: List[float] = []
        b_list: List[float] = []
        for i in range(int(d) + 1):
            for j in range(int(d) + 1 - i):
                a_list.append(i / float(d))
                b_list.append(j / float(d))
        a = np.asarray(a_list, dtype=np.float64)[None, :, None]
        b = np.asarray(b_list, dtype=np.float64)[None, :, None]
        c = 1.0 - a - b
        pts = c * sub[:, 0:1, :] + a * sub[:, 1:2, :] + b * sub[:, 2:3, :]
        chunks.append(pts.reshape(-1, 3))
    return np.vstack(chunks)


def _extract_hull_points(occ: np.ndarray, origin_m: np.ndarray, voxel_size_m: float, max_pts: int = 96) -> np.ndarray:
    """Extract compact boundary points for fast min-Z envelope evaluation."""
    coords = np.argwhere(occ)
    if coords.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    pts = origin_m[None, :] + (coords.astype(np.float64) + 0.5) * float(voxel_size_m)
    if pts.shape[0] <= max_pts:
        return pts
    # Always preserve the 6 axis extrema + evenly strided interior surface points.
    ext_idx = set()
    for ax in range(3):
        ext_idx.add(int(np.argmin(pts[:, ax])))
        ext_idx.add(int(np.argmax(pts[:, ax])))
    try:
        from scipy.spatial import ConvexHull

        hull = ConvexHull(pts)
        v_pts = pts[hull.vertices]
        if v_pts.shape[0] <= max_pts:
            return v_pts
        step = max(1, v_pts.shape[0] // max_pts)
        keep = sorted(set(range(0, v_pts.shape[0], step)) | {int(np.argmin(v_pts[:, ax])) for ax in range(3)} | {int(np.argmax(v_pts[:, ax])) for ax in range(3)})
        return v_pts[keep[:max_pts]]
    except Exception:
        step = max(1, pts.shape[0] // max_pts)
        keep = sorted(set(range(0, pts.shape[0], step)) | ext_idx)
        return pts[keep[:max_pts]]


@dataclass(frozen=True)
class GripperMeshPart:
    """Voxelized occupancy + metric EDT clearance grid for one rigid gripper link."""

    name: str
    role: str  # "static" or "finger"
    slide_axis_tcp: np.ndarray  # unit (3,) for finger links
    origin_m: np.ndarray  # center-aligned grid min corner (3,)
    voxel_size_m: float
    occ: np.ndarray  # bool (nx, ny, nz)
    edt_m: np.ndarray  # float32 (nx, ny, nz)
    bmin_m: np.ndarray  # occupied tight min corner (3,)
    bmax_m: np.ndarray  # occupied tight max corner (3,)
    grid_max_m: np.ndarray  # padded grid max corner (3,)
    hull_pts: np.ndarray  # (K, 3)


def _build_mesh_part(
    name: str,
    mesh_path: Path,
    role: str,
    T_tcp_mesh: np.ndarray,
    slide_axis_tcp: np.ndarray,
    voxel_size_m: float = 0.003,
    pad_m: float = 0.030,
) -> GripperMeshPart:
    T = np.asarray(T_tcp_mesh, dtype=np.float64).reshape(4, 4)
    key = (str(mesh_path.resolve()), T.tobytes(), float(voxel_size_m), float(pad_m))
    cached = _PART_CACHE.get(key)
    if cached is not None:
        return GripperMeshPart(
            name=name,
            role=role,
            slide_axis_tcp=np.asarray(slide_axis_tcp, dtype=np.float64).reshape(3).copy(),
            origin_m=cached.origin_m,
            voxel_size_m=cached.voxel_size_m,
            occ=cached.occ,
            edt_m=cached.edt_m,
            bmin_m=cached.bmin_m,
            bmax_m=cached.bmax_m,
            grid_max_m=cached.grid_max_m,
            hull_pts=cached.hull_pts,
        )

    tris_local = _load_stl_triangles(mesh_path)
    tris_tcp = tris_local @ T[:3, :3].T + T[:3, 3]
    surf_pts = _sample_triangles_surface(tris_tcp, step_m=0.55 * float(voxel_size_m))

    bmin_m = np.min(surf_pts, axis=0)
    bmax_m = np.max(surf_pts, axis=0)
    origin_m = bmin_m - float(pad_m)
    grid_max_m = bmax_m + float(pad_m)
    dims = np.maximum(1, np.ceil((grid_max_m - origin_m) / float(voxel_size_m)).astype(np.int32))
    # Guard against accidental huge meshes (e.g. wrong scale in mm instead of m).
    if int(np.prod(dims.astype(np.int64))) > 8_000_000:
        raise ValueError(f"Mesh grid too large for {mesh_path}: dims={dims.tolist()}")

    occ = np.zeros(tuple(int(d) for d in dims), dtype=bool)
    ijk = np.floor((surf_pts - origin_m[None, :]) / float(voxel_size_m)).astype(np.int32)
    ijk = np.clip(ijk, 0, dims[None, :] - 1)
    occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    # Fill watertight interior; if non-watertight, leave surface shell intact (still accurate for point clouds).
    filled = binary_fill_holes(occ)
    if int(np.sum(filled)) > int(np.sum(occ)):
        occ = filled

    edt_m = (distance_transform_edt(~occ) * float(voxel_size_m)).astype(np.float32)
    hull_pts = _extract_hull_points(occ, origin_m, float(voxel_size_m))
    part = GripperMeshPart(
        name=name,
        role=role,
        slide_axis_tcp=np.asarray(slide_axis_tcp, dtype=np.float64).reshape(3).copy(),
        origin_m=origin_m,
        voxel_size_m=float(voxel_size_m),
        occ=occ,
        edt_m=edt_m,
        bmin_m=bmin_m,
        bmax_m=bmax_m,
        grid_max_m=origin_m + dims.astype(np.float64) * float(voxel_size_m),
        hull_pts=hull_pts,
    )
    _PART_CACHE[key] = part
    return part


class GripperMeshCollider:
    """Fast point-cloud vs voxelized URDF/STL gripper collision & clearance evaluator."""

    def __init__(self, parts: Sequence[GripperMeshPart]):
        self.parts: Tuple[GripperMeshPart, ...] = tuple(parts)
        self.covered_names = frozenset(p.name for p in self.parts)

    @staticmethod
    def finger_slide_m(width_m: float, spec: object) -> float:
        """Compute per-finger opening displacement matching target width without inflating thin bars."""
        max_w = float(getattr(spec, "max_width_m", 0.080))
        clr = float(getattr(spec, "finger_open_clearance_m", 0.010))
        max_half = max(0.015, 0.5 * max_w - 0.001)
        min_half = min(max_half, 0.013 if float(width_m) < 0.028 else 0.022)
        return float(min(max_half, max(min_half, 0.5 * float(width_m) + clr)))

    def min_world_z(
        self,
        T_base_tcp: np.ndarray,
        width_m: float,
        spec: object,
        *,
        fingers_only: bool = False,
        extra_static_boxes: Sequence[Tuple[str, np.ndarray, np.ndarray]] = (),
    ) -> float:
        T = np.asarray(T_base_tcp, dtype=np.float64).reshape(4, 4)
        R = T[:3, :3]
        t_z = float(T[2, 3])
        q_open = self.finger_slide_m(width_m, spec)
        chunks: List[np.ndarray] = []
        for p in self.parts:
            if fingers_only and p.role != "finger":
                continue
            if p.hull_pts.shape[0] == 0:
                continue
            if p.role == "finger":
                chunks.append(p.hull_pts + q_open * p.slide_axis_tcp[None, :])
            else:
                chunks.append(p.hull_pts)
        if not fingers_only:
            for bname, bmin, bmax in extra_static_boxes:
                if bname in self.covered_names:
                    continue
                x0, y0, z0 = (float(v) for v in bmin)
                x1, y1, z1 = (float(v) for v in bmax)
                chunks.append(
                    np.array(
                        [
                            [x0, y0, z0], [x0, y0, z1], [x0, y1, z0], [x0, y1, z1],
                            [x1, y0, z0], [x1, y0, z1], [x1, y1, z0], [x1, y1, z1],
                        ],
                        dtype=np.float64,
                    )
                )
        if not chunks:
            return t_z
        all_pts = np.vstack(chunks)
        return float(np.min((all_pts @ R.T)[:, 2]) + t_z)

    def check_collision(
        self,
        pts_local: np.ndarray,
        width_m: float,
        spec: object,
        *,
        max_tol_pts: int = 2,
        fingers_only: bool = False,
        extra_static_boxes: Sequence[Tuple[str, np.ndarray, np.ndarray]] = (),
    ) -> Tuple[bool, int, float]:
        pts_base = np.asarray(pts_local, dtype=np.float64).reshape(-1, 3)
        if pts_base.shape[0] == 0:
            return True, 0, 0.15
        q_open = self.finger_slide_m(width_m, spec)
        total_hits = 0
        min_dist = 0.15

        for p in self.parts:
            if fingers_only and p.role != "finger":
                continue
            pts = pts_base - q_open * p.slide_axis_tcp[None, :] if p.role == "finger" else pts_base
            # Check points inside the padded voxel grid via exact occupancy + EDT lookup.
            in_grid = np.all((pts >= p.origin_m) & (pts < p.grid_max_m), axis=1)
            if np.any(in_grid):
                pg = pts[in_grid]
                ijk = np.floor((pg - p.origin_m[None, :]) / p.voxel_size_m).astype(np.int32)
                nx, ny, nz = p.occ.shape
                ix = np.clip(ijk[:, 0], 0, nx - 1)
                iy = np.clip(ijk[:, 1], 0, ny - 1)
                iz = np.clip(ijk[:, 2], 0, nz - 1)
                hits = int(np.sum(p.occ[ix, iy, iz]))
                total_hits += hits
                if hits == 0:
                    d_min_g = float(np.min(p.edt_m[ix, iy, iz]))
                    if d_min_g < min_dist:
                        min_dist = d_min_g
            # Analytical AABB lower bound for points outside the padded grid.
            if not np.all(in_grid):
                po = pts[~in_grid]
                dx = np.maximum(np.maximum(p.bmin_m[0] - po[:, 0], 0.0), po[:, 0] - p.bmax_m[0])
                dy = np.maximum(np.maximum(p.bmin_m[1] - po[:, 1], 0.0), po[:, 1] - p.bmax_m[1])
                dz = np.maximum(np.maximum(p.bmin_m[2] - po[:, 2], 0.0), po[:, 2] - p.bmax_m[2])
                d_out = float(np.sqrt(np.min(dx * dx + dy * dy + dz * dz)))
                if d_out < min_dist:
                    min_dist = d_out

        if not fingers_only:
            for bname, mins, maxs in extra_static_boxes:
                if bname in self.covered_names:
                    continue
                inside = np.all((pts_base >= mins) & (pts_base <= maxs), axis=1)
                total_hits += int(np.sum(inside))
                dx = np.maximum(np.maximum(mins[0] - pts_base[:, 0], 0.0), pts_base[:, 0] - maxs[0])
                dy = np.maximum(np.maximum(mins[1] - pts_base[:, 1], 0.0), pts_base[:, 1] - maxs[1])
                dz = np.maximum(np.maximum(mins[2] - pts_base[:, 2], 0.0), pts_base[:, 2] - maxs[2])
                d_box = float(np.sqrt(np.min(dx * dx + dy * dy + dz * dz)))
                if d_box < min_dist:
                    min_dist = d_box

        collision_free = total_hits <= int(max_tol_pts)
        return collision_free, total_hits, (0.0 if not collision_free else min(min_dist, 0.15))


def get_gripper_mesh_collider(spec: object) -> Optional[GripperMeshCollider]:
    """Lazily build and cache a ``GripperMeshCollider`` for ``spec.collision_meshes``."""
    raw = tuple(getattr(spec, "collision_meshes", ()) or ())
    if not raw:
        return None
    if raw in _COLLIDER_CACHE:
        return _COLLIDER_CACHE[raw]
    parts: List[GripperMeshPart] = []
    try:
        for name, path_s, role, T_raw, slide_raw in raw:
            p = Path(path_s)
            if not p.is_file():
                _COLLIDER_CACHE[raw] = None
                return None
            parts.append(
                _build_mesh_part(
                    name=str(name),
                    mesh_path=p,
                    role=str(role),
                    T_tcp_mesh=np.asarray(T_raw, dtype=np.float64).reshape(4, 4),
                    slide_axis_tcp=np.asarray(slide_raw, dtype=np.float64).reshape(3),
                )
            )
    except Exception:
        _COLLIDER_CACHE[raw] = None
        return None
    collider = GripperMeshCollider(parts) if parts else None
    _COLLIDER_CACHE[raw] = collider
    return collider
