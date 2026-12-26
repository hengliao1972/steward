"""Topology and device buffers shared with the AscendC X5 garment solver."""
import ctypes
import hashlib
import os
from pathlib import Path

import numpy as np


# Fixed buffer strides in cloth_dynamics.asc. Particle capacity also bounds AIV local storage.
CAPACITY = 10560
SPRINGS = 24
SCRATCH = 32 + SPRINGS + 49 * 8
SPLIT = 2
DT = .004 / SPLIT


def topology(vertices, faces):
    """Weld duplicate USD seams, keeping only structural neighbours out of self-contact."""
    points = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or not faces.size or faces.min() < 0 or faces.max() >= len(points)):
        raise ValueError("Expected finite garment points and indexed triangles")
    x, mapping = np.unique(points, axis=0, return_inverse=True)
    mapping = mapping.ravel()
    if len(x) > CAPACITY:
        raise ValueError(f"Cloth has {len(x)} particles, maximum {CAPACITY}")
    edges, bend = {}, []
    for i, j, k in mapping[faces]:
        if i == j or j == k or k == i:
            raise ValueError("Degenerate triangle after welding garment seams")
        for a, b, opposite in ((i, j, k), (j, k, i), (k, i, j)):
            key = min(a, b), max(a, b)
            if key in edges:
                if edges[key] != opposite:
                    bend.append((opposite, edges[key]))
            else:
                edges[key] = opposite
    neighbours = [[] for _ in x]
    model = np.zeros((len(x), 2 + 2 * SPRINGS), dtype=np.float32)
    for col, pairs in enumerate((list(edges), bend)):
        links = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        lengths = np.linalg.norm(x[links[:, 0]] - x[links[:, 1]], axis=1)
        for (a, b), length in zip(links, lengths, strict=True):
            neighbours[a].extend((b, length))
            neighbours[b].extend((a, length))
        for i, row in enumerate(neighbours):
            model[i, col] = len(row) // 2
    if model[:, 0].min() < 2 or model[:, 1].max() > SPRINGS:
        raise ValueError("Isolated particle or unsupported garment spring count")
    for i, row in enumerate(neighbours):
        model[i, 2:2+len(row)] = row
    return x, mapping, model


def coefficients(layout):
    """Convert the X5 layout to SI units and mass-normalized XPBD compliance."""
    record, = layout["Garment"]["Top_Long"]
    config = record["physics"]
    garment = config["garment_config"]
    system = config["particle_system"]
    material = config["particle_material"]
    table = layout["Table"]
    if (not garment["self_collision"] or not system["global_self_collision_enabled"]
            or system["solver_position_iteration_count"] != 32
            or not np.allclose(table["default_ori"], [1, 0, 0, 0])):
        raise ValueError("Expected X5 cloth self-contact, 32 position iterations and a horizontal table")
    mass = garment["particle_mass"]
    floor = table["default_pos"][2] + table["scale"][2] / 2 + system["rest_offset"]
    damping = np.exp(-DT * (material["damping"] + .25 * garment["spring_damping"]))
    # Equal masses, distance springs across adjacent triangles for bending and shear.
    force = 25.
    values = np.array([
        DT, material["gravity_scale"] * 9.81, floor, damping, system["max_velocity"],
        material["friction"], 2 * system["solid_rest_offset"],
        material["friction"] * material["particle_friction_scale"], force * DT**2 / mass / (32 // SPLIT),
        mass / (garment["stretch_stiffness"] * DT**2), mass / (garment["bend_stiffness"] * DT**2),
        1.95, .48,
    ], dtype=np.float32)
    if not np.isfinite(values).all() or min(values[[4, 6, 8, 9, 10]]) <= 0:
        raise ValueError("Invalid garment simulation parameters")
    return values


class NpuCloth:
    """Keep positions, velocities, multipliers, spatial hash and attachments on the selected NPU."""

    def __init__(self, mesh, layout, device):
        import torch

        lib = Path(os.environ["STEWARD_NPU_DYNAMICS"]).resolve().with_name("cloth.so")
        if not lib.is_file():
            raise FileNotFoundError("Run build_dynamics.sh to build cloth.so next to dynamics.so")
        self.digest = hashlib.sha256(lib.read_bytes()).hexdigest()
        self.kernel = ctypes.CDLL(str(lib)).advance_cloth_v1
        self.kernel.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*3
        self.kernel.restype = ctypes.c_int
        self.device = device
        x, self.mapping, model = topology(mesh.vertices, mesh.faces)
        self.n = len(x)
        self.stride = (self.n + 31) // 32 * 32
        state = np.zeros(self.stride * 20, np.float32)
        state[:3*self.n] = x.ravel()
        self.data = torch.from_numpy(state).to(device)
        self.scratch = torch.empty((self.stride, SCRATCH), dtype=torch.float32, device=device)
        self.params = torch.from_numpy(coefficients(layout)).to(device)
        self.model = torch.from_numpy(model).to(device)
        self.counts = [0, 0]
        self.steps = 0
        self.vertices = x[self.mapping]

    def advance(self, motion):
        """Advance 40 ms using device-side flange transforms and physical half openings."""
        import torch

        if motion.shape != (10*SPLIT+1, 2, 16):
            raise ValueError("Expected a full X5 control interval, including its initial pose")
        args = (self.data, self.params, self.model, self.scratch, motion)
        if any(a is None or a.device != self.device or a.dtype != torch.float32 or not a.is_contiguous()
               for a in args):
            raise RuntimeError("Expected contiguous float32 cloth buffers on the active NPU")
        stream = torch.npu.current_stream(self.device)
        status = self.kernel(stream.npu_stream, *(a.data_ptr() for a in args), self.n, 10*SPLIT, 32//SPLIT)
        if status:
            self.close()
            raise RuntimeError("Cloth kernel rejected buffer dimensions or iteration count")
        # Read the committed state once for OpenUSD, material updates and the development evaluator.
        raw = self.data.cpu().numpy()
        m = self.stride
        status = raw[19*m:]
        if not np.isfinite(raw).all() or status.any():
            self.close()
            raise RuntimeError(f"Unstable cloth or contact buffer overflow at step {self.steps}, "
                               f"status [{status.min()}, {status.max()}]")
        side = raw[12*m:16*m].reshape(m, 4)[:self.n, 3]
        self.counts = [int(np.count_nonzero(side == i)) for i in (1, 2)]
        self.vertices = raw[:3*self.n].reshape(-1, 3)[self.mapping]
        self.steps += 1

    def settle(self):
        """Drop the garment for 0.8 seconds with no active gripper."""
        import torch

        idle = torch.zeros((10*SPLIT+1, 2, 16), device=self.device, dtype=torch.float32)
        idle[:, :, 12] = .044
        for _ in range(20):
            self.advance(idle)

    def drive(self, trace):
        """Subdivide each rigid step. The midpoint interpolates the two physical flange poses."""
        import torch

        pairs = torch.stack((trace[:-1], .5*(trace[:-1] + trace[1:])), dim=1)
        self.advance(torch.cat((pairs.reshape(-1, 2, 16), trace[-1:])))

    def attachments(self):
        return [[f"{side}_link6", "target"] for side, count in zip("LR", self.counts) if count]

    def evidence(self):
        return dict(device=str(self.device), kernel_sha256=self.digest, particles=self.n,
                    microsteps=self.steps * 10 * SPLIT, microstep_s=DT, iterations=32//SPLIT,
                    grasp_particles=list(self.counts), grip_model="compliant-pad-attachment")

    def close(self):
        self.data = self.params = self.model = self.scratch = None
