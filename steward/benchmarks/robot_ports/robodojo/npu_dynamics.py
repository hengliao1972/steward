"""Pack the official dual X5 model and step it using the AscendC contact solver."""
import ctypes
import hashlib
import os
from pathlib import Path

import numpy as np

from physx_stack import matrix, values


def packed_pose(v):
    t = matrix(v)
    return [*t[:3, 3], *t[:3, :3].T.ravel()]


def packed_link(link, index):
    """Fold the mirrored final finger frame into the zero pose and reverse its axis."""
    parent = "base_link" if index == 1 else f"link{min(index-1, 6)}"
    if (link["parent"] != parent or link["slide"] != (index > 6)
            or not np.allclose(matrix(link["child_frame"]), np.diag([1,-1,-1,1]) if index == 8 else np.eye(4))):
        raise ValueError("Unexpected X5 topology or joint frame")
    hull = link["hull"]
    if index > 6:
        # Isolate the flat distal pad. Including the motor housing in the same
        # box would make the grasp surface three times too wide.
        hull = hull[hull[:, 0] >= hull[:, 0].max() - .0151]
    lo, hi = hull.min(axis=0), hull.max(axis=0)
    joint = matrix(link["parent_frame"]) @ np.linalg.inv(matrix(link["child_frame"]))
    return [*packed_pose(values(joint)), *packed_pose(link["mass_pose"]),
            *((lo+hi)/2), *((hi-lo)/2), *link["inertia"], link["mass"], link["axis"], link["low"], link["high"]]


def link_hull(link):
    """Bound support loss by adding the vertex farthest outside the current hull."""
    from scipy.spatial import ConvexHull

    raw = np.asarray(link["hull"], dtype=float)
    points = raw[ConvexHull(raw).vertices]
    if len(points) < 24:
        raise ValueError("Unexpected reduced X5 collision topology")
    # A full dimensional simplex exists along the initial segment, its
    # farthest perpendicular and the farthest point from that triangle.
    a = points[np.argmin(points[:, np.ptp(points, axis=0).argmax()])]
    b = points[np.linalg.norm(points-a, axis=1).argmax()]
    c = points[np.linalg.norm(np.cross(points-a, b-a), axis=1).argmax()]
    d = points[np.abs((points-a) @ np.cross(b-a, c-a)).argmax()]
    vertices = [a, b, c, d]
    while len(vertices) < 24:
        planes = ConvexHull(vertices).equations
        violation = (points @ planes[:, :3].T + planes[:, 3]).max(axis=1)
        vertices.append(points[violation.argmax()])
    vertices = np.asarray(vertices)
    faces = ConvexHull(vertices).simplices
    if len(faces) != 44:
        raise ValueError("Unexpected reduced X5 collision topology")
    center = vertices.mean(axis=0)
    radius = np.linalg.norm(vertices-center, axis=1).max()
    # Three base-24 indices fit exactly into one float32.
    return [*center, radius, *vertices.ravel(), *(faces @ [1, 24, 24*24])]


class NpuWorld:
    """Run exactly ten 4 ms substeps per call. Host reads serve USD, sensors and the evaluator."""
    def __init__(self, device=0, *, garment=False):
        import torch
        import torch_npu  # Registers the Ascend device and stream API.

        if device != 0 or not torch.npu.is_available():
            raise RuntimeError("Select one Ascend card with ASCEND_RT_VISIBLE_DEVICES before starting the port")
        lib = os.getenv("STEWARD_NPU_DYNAMICS")
        if not lib:
            raise ValueError("Set STEWARD_NPU_DYNAMICS to the compiled x5_dynamics.asc library")
        path = Path(lib).resolve(strict=True)
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            library = ctypes.CDLL(str(path))
            self.kernel = library.advance_x5_fold_v1 if garment else library.advance_x5_v4
        except AttributeError as exc:
            raise RuntimeError("Rebuild the X5 dynamics library with build_dynamics.sh") from exc
        self.kernel.argtypes = [ctypes.c_void_p]*(5 if garment else 4)
        self.kernel.restype = None
        self.device = torch.device("npu:0")
        torch.npu.set_device(self.device)
        self.trace = torch.zeros((11, 2, 16), device=self.device) if garment else None
        self.names = []
        self.boxes, self.masses, self.inertias = [], [], []
        self.host = np.zeros(416, np.float32)
        self.host[392::8] = .4  # Wake timers for the three dynamic blocks.
        self.transforms = self.host[34:298].reshape(22, 4, 3)
        self.state = self.model = None

    def body(self, name, pose):
        self.transforms[len(self.names)] = np.reshape(packed_pose(pose), (4, 3))
        self.names.append(name)

    def box(self, name, pose, half, center, mass):
        i = len(self.names)
        if name != ("table" if i == 0 else f"block_{i-1}") or i > 3 or min(half) <= 0:
            raise ValueError("Expected the X5 table followed by three blocks")
        if i and (mass <= 0 or not np.allclose(half, half[0]) or not np.allclose(center, 0)):
            raise ValueError("Expected centered cubic blocks with positive mass")
        if not i and mass:
            raise ValueError("Expected a static table")
        self.body(name, pose)
        self.boxes.extend([*center, *half])
        self.masses.append(1/mass if i else 0.)
        self.inertias.append(1.5/(mass*half[0]**2) if i else 0.)

    def arm(self, prefix, links):
        import torch

        if self.trace is not None and prefix == "L_" and self.names == ["table"]:
            # Preserve the fixed kernel offsets for both arms. No cube bodies are active.
            self.names.extend([None]*3)
            self.boxes.extend([0.]*18)
            self.masses.extend([0.]*3)
            self.inertias.extend([0.]*3)
        if len(links) != 9 or (prefix, len(self.names)) not in (("L_", 4), ("R_", 13)):
            raise ValueError("Expected the two fixed X5 arms in left-right order")
        params = []
        base = 2 if prefix == "L_" else 10
        for i, link in enumerate(links):
            self.body(prefix+link["name"], link["pose"])
            if i:
                self.host[base+i-1] = link["home"]
                if i <= 6 and link["home"] != 0:
                    raise ValueError("Expected the zero-angle X5 reset pose")
                params.extend(packed_link(link, i))
                if i > 6:
                    self.transforms[len(self.names)-1, 0] += (
                        self.transforms[len(self.names)-1, 1+link["axis"]] * link["home"] * (1 if i == 7 else -1))
        if prefix == "L_":
            self.hulls = [value for link in links for value in link_hull(link)]
            self.params = params
            return
        if params != self.params:
            raise ValueError("The two X5 arms must use the same mass properties and colliders")
        model = np.array(self.boxes+self.masses+self.inertias+params+self.hulls, dtype=np.float32)
        if model.shape != (1408,) or not np.isfinite(model).all() or not np.isfinite(self.host).all():
            raise ValueError("Invalid Ascend dynamics buffers")
        self.model = torch.from_numpy(model).to(self.device)
        self.host[388:390] = self.host[[8, 16]]
        self.state = torch.from_numpy(self.host).to(self.device)

    def step(self, target):
        import torch

        values = np.asarray(target, dtype=np.float32)
        if values.shape != (16,) or not np.isfinite(values).all():
            raise ValueError("Expected sixteen finite drive targets")
        action = torch.from_numpy(values).to(self.device)
        args = (self.model, self.state, action)
        if self.trace is not None:
            args += (self.trace,)
        if any(t is None or t.device != self.device or not t.is_contiguous() for t in args):
            raise RuntimeError("Expected contiguous dynamics buffers on the active NPU")
        stream = torch.npu.current_stream(self.device)
        self.kernel(stream.npu_stream, *(t.data_ptr() for t in args))
        updated = self.state.cpu().numpy()
        if updated[1] or updated[0] != self.host[0]+10 or not np.isfinite(updated).all():
            self.close()
            raise RuntimeError(f"Invalid X5 solver result at {updated[0]} ticks, status {updated[1]}")
        self.host[:] = updated

    def frames(self):
        result = {}
        for name, t in zip(self.names, self.transforms, strict=True):
            if name is None:
                continue
            transform = np.eye(4)
            transform[:3, 3] = t[0]
            transform[:3, :3] = t[1:].T
            result[name] = transform
        return result

    def positions(self):
        return self.host[2:18].tolist()

    def drive_openings(self):
        """Return both final rate-limited gripper targets in metres."""
        return self.host[388:390].copy()

    def contacts(self):
        pairs = np.argwhere(self.host[322:388].reshape(3, 22) > 0)
        return sorted(sorted([self.names[a+1], self.names[b]]) for a, b in pairs)

    def close(self):
        self.state = self.model = self.trace = None
