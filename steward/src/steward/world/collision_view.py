"""World-space wireframes of the compiled collision geoms shown by the Console."""

from __future__ import annotations

from itertools import product
import math
from weakref import WeakKeyDictionary

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from steward.world.sim import WorldSim

Geom = mujoco.mjtGeom
Wire = tuple[np.ndarray, list[tuple[int, int]]]
_SEGMENTS = 32
_ANGLES = np.arange(_SEGMENTS) * (2 * math.pi / _SEGMENTS)
_CIRCLE = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_MESH_WIRES: WeakKeyDictionary[mujoco.MjModel, dict[int, Wire]] = WeakKeyDictionary()


def _box(half: np.ndarray) -> Wire:
    points = np.array(list(product((-1, 1), repeat=3))) * half
    edges = [(i, i | bit) for i in range(8) for bit in (1, 2, 4) if not i & bit]
    return points, edges


def _rings(profile: list[tuple[float, float]], *, meridians: int) -> Wire:
    points = np.concatenate([
        np.column_stack((_CIRCLE * radius, np.full(_SEGMENTS, height)))
        for radius, height in profile
    ])
    edges = [
        (base + i, base + (i + 1) % _SEGMENTS)
        for base in range(0, len(points), _SEGMENTS)
        for i in range(_SEGMENTS)
    ]
    edges.extend(
        (base + i, base + _SEGMENTS + i)
        for base in range(0, len(points) - _SEGMENTS, _SEGMENTS)
        for i in range(0, _SEGMENTS, _SEGMENTS // meridians)
    )
    return points, edges


def _ellipsoid(half: np.ndarray) -> Wire:
    ring = np.column_stack((_CIRCLE, np.zeros(_SEGMENTS)))
    points = np.concatenate([ring, ring[:, [1, 2, 0]], ring[:, [2, 0, 1]]]) * half
    edges = [
        (base + i, base + (i + 1) % _SEGMENTS)
        for base in range(0, len(points), _SEGMENTS)
        for i in range(_SEGMENTS)
    ]
    return points, edges


def _mesh(model: mujoco.MjModel, mesh_id: int) -> Wire:
    cached = _MESH_WIRES.setdefault(model, {})
    if mesh_id not in cached:
        start = model.mesh_vertadr[mesh_id]
        points = model.mesh_vert[start:start + model.mesh_vertnum[mesh_id]].copy()
        try:
            hull = ConvexHull(points)
            faces = hull.simplices
        except QhullError:
            start = model.mesh_faceadr[mesh_id]
            faces = model.mesh_face[start:start + model.mesh_facenum[mesh_id]]
        edges = {
            tuple(sorted((int(face[i]), int(face[(i + 1) % 3]))))
            for face in faces for i in range(3)
        }
        used = sorted({index for edge in edges for index in edge})
        indices = {index: i for i, index in enumerate(used)}
        cached[mesh_id] = points[used], [(indices[a], indices[b]) for a, b in sorted(edges)]
    return cached[mesh_id]


def _geom_wire(model: mujoco.MjModel, geom: int) -> Wire | None:
    kind = model.geom_type[geom]
    size = model.geom_size[geom]
    if kind == Geom.mjGEOM_BOX:
        return _box(size)
    if kind == Geom.mjGEOM_SPHERE:
        return _ellipsoid(np.full(3, size[0]))
    if kind == Geom.mjGEOM_ELLIPSOID:
        return _ellipsoid(size)
    if kind == Geom.mjGEOM_CYLINDER:
        radius, half_height = size[:2]
        return _rings([(radius, -half_height), (radius, half_height)], meridians=4)
    if kind == Geom.mjGEOM_CAPSULE:
        radius, half_length = size[:2]
        lower = [
            (radius * math.cos(angle), -half_length + radius * math.sin(angle))
            for angle in np.linspace(-math.pi / 2, 0, 5)
        ]
        upper = [(r, -z) for r, z in reversed(lower)]
        return _rings(lower + upper, meridians=4)
    if kind == Geom.mjGEOM_MESH:
        return _mesh(model, int(model.geom_dataid[geom]))
    return None


def collision_wireframe(sim: WorldSim, entity_id: str) -> list[dict]:
    """Read the active collision geoms of an entity from one simulation pose.

    Each result contains world-space vertices and indexed edges. Geometry whose
    contact masks are both disabled is omitted, including suspended carried objects.
    """
    with sim.lock:
        names = sim.build.names.get(entity_id)
        if names is None:
            return []
        model, data = sim.model, sim.data
        wireframes = []
        for name in names.collision_geoms:
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom < 0 or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            wire = _geom_wire(model, geom)
            if wire is None:
                continue
            points, edges = wire
            world = points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            wireframes.append({"points": world.round(5).tolist(), "edges": edges})
        return wireframes
