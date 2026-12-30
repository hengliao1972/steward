"""Generic 2D world-frame occupancy grid, A* detour planner, and 3D room landmark memory.

Pure numpy/stdlib robotics module used by mobile-base embodiments (e.g., ``steward-bot``,
``cobot-magic``) for collision-free docking, narrow-gate traversal, and multi-viewpoint memory.
Contains zero task- or scene-specific heuristics.
"""
from __future__ import annotations

import heapq
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _wrap_angle(rad: float) -> float:
    return (float(rad) + math.pi) % (2.0 * math.pi) - math.pi


def base_to_world_xy(pt_base: Sequence[float], odom: Tuple[float, float, float]) -> Tuple[float, float]:
    """Transform a 2D point from current robot base frame into world frame."""
    ox, oy, oyaw = float(odom[0]), float(odom[1]), float(odom[2])
    c, s = math.cos(oyaw), math.sin(oyaw)
    bx, by = float(pt_base[0]), float(pt_base[1])
    return ox + c * bx - s * by, oy + s * bx + c * by


def base_to_world_xyz(pt_base: Sequence[float], odom: Tuple[float, float, float]) -> np.ndarray:
    """Transform a 3D point from current robot base frame into world frame."""
    wx, wy = base_to_world_xy(pt_base, odom)
    return np.array([wx, wy, float(pt_base[2])], dtype=np.float64)


def world_to_base_xy(pt_world: Sequence[float], odom: Tuple[float, float, float]) -> Tuple[float, float]:
    """Transform a 2D point from world frame into current robot base frame."""
    ox, oy, oyaw = float(odom[0]), float(odom[1]), float(odom[2])
    c, s = math.cos(oyaw), math.sin(oyaw)
    dx, dy = float(pt_world[0]) - ox, float(pt_world[1]) - oy
    return c * dx + s * dy, -s * dx + c * dy


def world_to_base_xyz(pt_world: Sequence[float], odom: Tuple[float, float, float]) -> np.ndarray:
    """Transform a 3D point from world frame into current robot base frame."""
    bx, by = world_to_base_xy(pt_world, odom)
    return np.array([bx, by, float(pt_world[2])], dtype=np.float64)


class OccupancyMap2D:
    """World-frame 2D occupancy grid (-1 unknown, 0 free, 1 occupied) with A* and docking."""

    def __init__(
        self,
        *,
        res_m: float = 0.05,
        half_extent_m: float = 10.0,
    ) -> None:
        self.res_m = float(res_m)
        self.half_extent_m = float(half_extent_m)
        self.size = int(round(2.0 * self.half_extent_m / self.res_m))
        self.origin_x = -self.half_extent_m
        self.origin_y = -self.half_extent_m
        self.grid = np.full((self.size, self.size), -1, dtype=np.int8)
        self._inflate_cache: Dict[int, np.ndarray] = {}
        self._occ_dirty = False

    def clear(self) -> None:
        self.grid.fill(-1)
        self._inflate_cache.clear()
        self._occ_dirty = False

    def _world_to_cell(self, wx: float, wy: float) -> Tuple[int, int]:
        ix = int(math.floor((float(wx) - self.origin_x) / self.res_m))
        iy = int(math.floor((float(wy) - self.origin_y) / self.res_m))
        return ix, iy

    def _cell_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        wx = self.origin_x + (float(ix) + 0.5) * self.res_m
        wy = self.origin_y + (float(iy) + 0.5) * self.res_m
        return wx, wy

    def _in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.size and 0 <= iy < self.size

    def mark_occupied_world(self, wx: float, wy: float) -> None:
        ix, iy = self._world_to_cell(wx, wy)
        if self._in_bounds(ix, iy):
            self.grid[iy, ix] = 1
            self._occ_dirty = True

    def mark_free_world(self, wx: float, wy: float) -> None:
        ix, iy = self._world_to_cell(wx, wy)
        if self._in_bounds(ix, iy) and self.grid[iy, ix] != 1:
            self.grid[iy, ix] = 0

    def update_from_cloud(
        self,
        pts_base: Optional[np.ndarray],
        odom_xy_yaw: Tuple[float, float, float],
        *,
        z_min: float = 0.08,
        z_max: float = 1.65,
        max_range_m: float = 5.0,
        min_range_m: float = 0.28,
        ray_clear_stride: int = 8,
    ) -> int:
        """Project obstacle-height base-frame points into the world grid and ray-clear free space."""
        if pts_base is None:
            return 0
        pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] == 0:
            return 0
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
        if pts.shape[0] == 0:
            return 0
        r_xy = np.hypot(pts[:, 0], pts[:, 1])
        keep = (pts[:, 2] >= float(z_min)) & (pts[:, 2] <= float(z_max)) & (r_xy >= float(min_range_m)) & (r_xy <= float(max_range_m))
        obs = pts[keep]
        if obs.shape[0] == 0:
            return 0

        ox, oy, oyaw = float(odom_xy_yaw[0]), float(odom_xy_yaw[1]), float(odom_xy_yaw[2])
        c, s = math.cos(oyaw), math.sin(oyaw)
        wx = ox + c * obs[:, 0] - s * obs[:, 1]
        wy = oy + s * obs[:, 0] + c * obs[:, 1]

        # Mark robot cell free first.
        rix, riy = self._world_to_cell(ox, oy)
        if self._in_bounds(rix, riy):
            self.grid[riy, rix] = 0

        # Ray-clear interior cells on a strided subset (never overwrite hit cells).
        step_m = 0.75 * self.res_m
        for idx in range(0, obs.shape[0], max(1, int(ray_clear_stride))):
            tx, ty = float(wx[idx]), float(wy[idx])
            dist = math.hypot(tx - ox, ty - oy)
            n_samp = max(1, int(math.floor(max(0.0, dist - self.res_m) / step_m)))
            for k in range(1, n_samp):
                frac = (k * step_m) / dist
                ix, iy = self._world_to_cell(ox + frac * (tx - ox), oy + frac * (ty - oy))
                if self._in_bounds(ix, iy) and self.grid[iy, ix] != 1:
                    self.grid[iy, ix] = 0

        # Mark hit cells occupied (vectorized).
        ixs = np.floor((wx - self.origin_x) / self.res_m).astype(np.int64)
        iys = np.floor((wy - self.origin_y) / self.res_m).astype(np.int64)
        inb = (ixs >= 0) & (ixs < self.size) & (iys >= 0) & (iys < self.size)
        ixs, iys = ixs[inb], iys[inb]
        if ixs.size > 0:
            self.grid[iys, ixs] = 1
            self._occ_dirty = True
            self._inflate_cache.clear()
        return int(ixs.size)

    def _inflated_blocked(self, inflation_m: float) -> np.ndarray:
        """Return boolean mask of cells within ``inflation_m`` of any occupied cell."""
        rad_cells = max(0, int(math.ceil(max(0.0, float(inflation_m)) / self.res_m)))
        if self._occ_dirty:
            self._inflate_cache.clear()
            self._occ_dirty = False
        cached = self._inflate_cache.get(rad_cells)
        if cached is not None:
            return cached
        occ = self.grid == 1
        if rad_cells == 0 or not np.any(occ):
            out = occ.copy()
            self._inflate_cache[rad_cells] = out
            return out
        # Exact Euclidean dilation using scipy if available, else fast numpy box+circle shifts.
        out = occ.copy()
        oy, ox = np.nonzero(occ)
        dy_offs = []
        dx_offs = []
        r2 = rad_cells * rad_cells
        for dy in range(-rad_cells, rad_cells + 1):
            for dx in range(-rad_cells, rad_cells + 1):
                if dx * dx + dy * dy <= r2:
                    dy_offs.append(dy)
                    dx_offs.append(dx)
        for dy, dx in zip(dy_offs, dx_offs):
            ny = oy + dy
            nx = ox + dx
            valid = (ny >= 0) & (ny < self.size) & (nx >= 0) & (nx < self.size)
            out[ny[valid], nx[valid]] = True
        self._inflate_cache[rad_cells] = out
        return out

    def is_free(self, wx: float, wy: float, inflation_m: float = 0.30) -> bool:
        ix, iy = self._world_to_cell(wx, wy)
        if not self._in_bounds(ix, iy):
            return False
        blocked = self._inflated_blocked(inflation_m)
        return not bool(blocked[iy, ix])

    def segment_clear(
        self,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        inflation_m: float = 0.30,
    ) -> bool:
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1e-6:
            return self.is_free(x0, y0, inflation_m)
        blocked = self._inflated_blocked(inflation_m)
        n = max(2, int(math.ceil(dist / (0.5 * self.res_m))))
        for k in range(n + 1):
            t = k / float(n)
            ix, iy = self._world_to_cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            if not self._in_bounds(ix, iy) or bool(blocked[iy, ix]):
                return False
        return True

    def _shortcut_path(
        self,
        pts: List[Tuple[float, float]],
        inflation_m: float,
    ) -> List[Tuple[float, float]]:
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1:
                if self.segment_clear(pts[i], pts[j], inflation_m):
                    break
                j -= 1
            out.append(pts[j])
            i = j
        return out

    def _astar(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        inflation_m: float,
        max_expansions: int,
    ) -> Optional[List[Tuple[float, float]]]:
        sx, sy = self._world_to_cell(start_xy[0], start_xy[1])
        gx, gy = self._world_to_cell(goal_xy[0], goal_xy[1])
        if not (self._in_bounds(sx, sy) and self._in_bounds(gx, gy)):
            return None
        blocked = self._inflated_blocked(inflation_m)
        if bool(blocked[gy, gx]):
            return None
        # Allow starting slightly inside an inflated halo (robot already near furniture).
        if (sx, sy) == (gx, gy):
            return [(float(goal_xy[0]), float(goal_xy[1]))]
        if self.segment_clear(start_xy, goal_xy, inflation_m):
            return [(float(goal_xy[0]), float(goal_xy[1]))]

        neighbors = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.41421356), (1, -1, 1.41421356), (-1, 1, 1.41421356), (-1, -1, 1.41421356),
        )
        start = (sx, sy)
        goal = (gx, gy)
        open_heap: List[Tuple[float, float, Tuple[int, int]]] = [
            (math.hypot(gx - sx, gy - sy), 0.0, start)
        ]
        g_score: Dict[Tuple[int, int], float] = {start: 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        closed = set()
        expansions = 0
        while open_heap and expansions < max_expansions:
            _, cur_g, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == goal:
                cells = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    cells.append(cur)
                cells.reverse()
                raw_pts = [self._cell_to_world(c[0], c[1]) for c in cells]
                raw_pts[0] = (float(start_xy[0]), float(start_xy[1]))
                raw_pts[-1] = (float(goal_xy[0]), float(goal_xy[1]))
                short = self._shortcut_path(raw_pts, inflation_m)
                return short[1:] if len(short) > 1 else short
            closed.add(cur)
            expansions += 1
            cx, cy = cur
            for dx, dy, step_cost in neighbors:
                nx, ny = cx + dx, cy + dy
                if not self._in_bounds(nx, ny):
                    continue
                nxt = (nx, ny)
                if nxt in closed:
                    continue
                if bool(blocked[ny, nx]) and nxt != start:
                    continue
                # Prevent diagonal corner-cutting through occupied cells.
                if dx != 0 and dy != 0:
                    if bool(blocked[cy, nx]) or bool(blocked[ny, cx]):
                        continue
                ng = cur_g + step_cost
                if ng < g_score.get(nxt, float("inf")):
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    h = math.hypot(gx - nx, gy - ny)
                    heapq.heappush(open_heap, (ng + h, ng, nxt))
        return None

    def plan_path(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        inflation_m: float = 0.36,
        *,
        tight_inflation_m: Optional[float] = None,
        max_expansions: int = 12000,
    ) -> Optional[List[Tuple[float, float]]]:
        """Plan a collision-free 2D path in world coordinates; optionally retry with tighter inflation for narrow gates."""
        path = self._astar(start_xy, goal_xy, inflation_m, max_expansions)
        if path is not None:
            return path
        if tight_inflation_m is not None and 0.0 < float(tight_inflation_m) < float(inflation_m):
            return self._astar(start_xy, goal_xy, float(tight_inflation_m), max_expansions)
        return None

    def find_docking_pose(
        self,
        target_world_xy: Tuple[float, float],
        robot_world_xy: Tuple[float, float],
        *,
        standoff_m: float = 0.58,
        inflation_m: float = 0.36,
        tight_inflation_m: Optional[float] = 0.28,
        n_angles: int = 24,
    ) -> Optional[Tuple[float, float, float]]:
        """Find a collision-free reachable docking pose ``(x, y, yaw)`` facing ``target_world_xy`` along ``+X``."""
        tx, ty = float(target_world_xy[0]), float(target_world_xy[1])
        rx, ry = float(robot_world_xy[0]), float(robot_world_xy[1])
        cur_bearing = math.atan2(ry - ty, rx - tx)
        radii = (float(standoff_m), float(standoff_m) + 0.08, max(0.35, float(standoff_m) - 0.06))
        candidates: List[Tuple[float, float, float, float]] = []
        for inf_try in ([float(inflation_m)] + ([float(tight_inflation_m)] if tight_inflation_m and tight_inflation_m < inflation_m else [])):
            for rad in radii:
                for k in range(max(8, int(n_angles))):
                    ang = (2.0 * math.pi * k) / float(max(8, int(n_angles)))
                    dx = tx + rad * math.cos(ang)
                    dy = ty + rad * math.sin(ang)
                    if not self.is_free(dx, dy, inf_try):
                        continue
                    euclid = math.hypot(dx - rx, dy - ry)
                    ang_pen = abs(_wrap_angle(ang - cur_bearing)) * 0.15
                    rad_pen = abs(rad - float(standoff_m)) * 0.5
                    candidates.append((euclid + ang_pen + rad_pen, dx, dy, inf_try))
            if candidates:
                candidates.sort(key=lambda item: item[0])
                for _, dx, dy, inf_u in candidates[:8]:
                    path = self.plan_path(
                        (rx, ry),
                        (dx, dy),
                        inf_u,
                        tight_inflation_m=None,
                        max_expansions=6000,
                    )
                    if path is not None:
                        dock_yaw = math.atan2(ty - dy, tx - dx)
                        return (float(dx), float(dy), float(dock_yaw))
                candidates.clear()
        return None


class RoomMemory3D:
    """Persistent world-frame memory of observed object landmarks across mobile-base moves."""

    def __init__(self, *, merge_radius_m: float = 0.35) -> None:
        self.merge_radius_m = float(merge_radius_m)
        self.entries: List[Dict[str, Any]] = []

    def clear(self) -> None:
        self.entries.clear()

    @staticmethod
    def _norm_label(label: str) -> str:
        return " ".join(str(label or "").strip().lower().split())

    def update(
        self,
        objects: Iterable[Any],
        odom_xy_yaw: Tuple[float, float, float],
        step: int,
    ) -> int:
        updated = 0
        for obj in objects:
            lbl = self._norm_label(getattr(obj, "label", ""))
            center = getattr(obj, "center", None)
            if not lbl or center is None:
                continue
            c = np.asarray(center, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(c)):
                continue
            wp = base_to_world_xyz(c, odom_xy_yaw)
            matched = None
            best_d = self.merge_radius_m
            for ent in self.entries:
                if ent["label"] != lbl:
                    continue
                d = float(np.linalg.norm(ent["world_pos"][:2] - wp[:2]))
                if d <= best_d:
                    best_d = d
                    matched = ent
            if matched is not None:
                n = int(matched["seen_count"])
                matched["world_pos"] = (matched["world_pos"] * n + wp) / float(n + 1)
                matched["seen_count"] = n + 1
                matched["last_seen_step"] = int(step)
            else:
                self.entries.append(
                    {
                        "label": lbl,
                        "world_pos": wp.copy(),
                        "seen_count": 1,
                        "last_seen_step": int(step),
                    }
                )
            updated += 1
        return updated

    def lookup(self, query_label: str) -> Optional[Dict[str, Any]]:
        q = self._norm_label(query_label)
        if not q:
            return None
        exact = [e for e in self.entries if e["label"] == q]
        pool = exact if exact else [e for e in self.entries if (q in e["label"] or e["label"] in q)]
        if not pool:
            return None
        best = max(pool, key=lambda e: (int(e["last_seen_step"]), int(e["seen_count"])))
        return {
            "label": best["label"],
            "world_pos": best["world_pos"].copy(),
            "seen_count": int(best["seen_count"]),
            "last_seen_step": int(best["last_seen_step"]),
        }

    def summary_in_base(
        self,
        odom_xy_yaw: Tuple[float, float, float],
        *,
        max_items: int = 16,
    ) -> List[Dict[str, Any]]:
        ordered = sorted(self.entries, key=lambda e: (-int(e["last_seen_step"]), -int(e["seen_count"])))[:max_items]
        out: List[Dict[str, Any]] = []
        for e in ordered:
            bp = world_to_base_xyz(e["world_pos"], odom_xy_yaw)
            out.append(
                {
                    "label": e["label"],
                    "pos_base": [round(float(bp[0]), 3), round(float(bp[1]), 3), round(float(bp[2]), 3)],
                    "world_pos": [round(float(e["world_pos"][0]), 3), round(float(e["world_pos"][1]), 3), round(float(e["world_pos"][2]), 3)],
                    "seen_count": int(e["seen_count"]),
                    "last_seen_step": int(e["last_seen_step"]),
                }
            )
        return out
