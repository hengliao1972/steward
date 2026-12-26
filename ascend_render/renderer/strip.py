"""Full triangle streams. No Python per-page draws. Bound to the paired C++ ABI."""

import ctypes
import struct

import numpy as np
import torch
import torch_npu  # noqa: F401

from . import ROOT


def dev(x):
    return torch.from_numpy(np.ascontiguousarray(x)).to("npu")


class Scene:
    def __init__(self, items, leaf=128):
        if not 1 <= leaf <= 128:
            raise ValueError("Invalid on-chip page size")
        self.ids = sorted({int(row[0]) for row in items})
        parts, positions, slots = [], [], []
        nodes = []
        self.V = self.T = 0

        def branch(link, v, n, c, f):
            # All triangles are retained. Preorder skip links let the NPU prune empty strips.
            slot = len(nodes)
            nodes.append(None)
            p = v[f.flatten()]
            lo, hi = p.min(0), p.max(0)
            center = (lo + hi) * 0.5
            r = np.sqrt(np.max(((p - center) ** 2).sum(1))) + 0.002
            base, first = self.V, self.T
            nv = 0
            if len(f) > leaf:
                pts = p.reshape(-1, 3, 3).mean(1)
                axis = np.ptp(pts, 0).argmax()
                order = np.argpartition(pts[:, axis], len(f) // 2)
                for sub in np.array_split(f[order], 2):
                    branch(link, v, n, c, sub)
            else:
                select, idx = np.unique(f, return_inverse=True)
                nv = (len(select) + 63) // 64 * 64
                # Pack six planes per vector chunk. Padding adds no triangle indices.
                page = np.pad(select, (0, nv - len(select)), mode="edge")
                attr = c[page, :3] if c[0, 3] < 0 else n[page]
                data = np.column_stack((v[page], attr))
                for chunk in range(0, nv, 256):
                    positions.append(data[chunk : chunk + 256].T.flatten())
                slots.append(np.full(nv, c[0, 3], dtype="f"))
                parts.append(idx.reshape(-1, 3))
                self.V += nv
                self.T += len(f)
            nodes[slot] = struct.pack("<4f6i8x", *center, r, len(nodes), link, base, nv, first, len(f))

        for body, v, n, c, f in items:
            assert v.shape == n.shape == (len(v), 3) and c.shape == (len(v), 4)
            assert np.all(c[:, 3] == c[0, 3]), "one material per geom required"
            assert f.ndim == 2 and f.shape[1] == 3 and f.min() >= 0 and f.max() < len(v)
            assert all(np.isfinite(a).all() for a in (v, n, c))
            branch(self.ids.index(body), v, n, c, f)
        assert self.T == sum(len(i[-1]) for i in items)
        assert self.V < 2**29 and self.T < 2**29
        self.nodes = len(nodes)
        v = dev(np.concatenate(positions).astype("f"))
        c = dev(np.concatenate(slots))
        f = dev(np.concatenate(parts).astype("i"))
        # Interleave screen XY, reciprocal Z, Z, attributes and a spare channel.
        offsets = np.array([14, 15, 11, 10, 3, 4, 5, 0]) * 256
        links = dev(((np.arange(256)[:, None] + offsets) * 4).astype("i").ravel())
        padded = torch.cat([f.flatten(), links[:8]])
        self.args = (v, v, c, links, padded, dev(np.frombuffer(b"".join(nodes), np.uint8).copy()))
        print("triangles, staged vertices, nodes, bodies:", self.T, self.V, self.nodes, len(self.ids))


class Renderer:
    def __init__(self, size):
        if size % 16 or not 32 <= size <= 1024:
            raise ValueError("resolution must be a multiple of 16 in [32,1024]")
        self.size = size
        self.lib = ctypes.CDLL(str(ROOT / "build/native/lib/libspatialrt_steward.so"))
        self.projection = ctypes.CDLL(
            str(ROOT / "build/native/lib/libsteward_project.so")
        ).spatialrt_project_v3
        self.launch = self.lib.spatialrt_batch_v3
        self.launch.argtypes = (
            [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 19 + [ctypes.c_int] * 2
        )
        self.launch.restype = None
        self.projection.argtypes = self.launch.argtypes
        self.projection.restype = None
        self.device = torch.npu.current_device()
        self.params = {}
        self.plans = {}

    @staticmethod
    def assign(jobs, blocks, cost=None):
        lists = [[] for _ in range(blocks)]
        if cost is None:
            for i in range(jobs):
                lists[i % blocks].append(i)
        else:
            import heapq

            pending = [(0, k) for k in range(blocks)]
            for j in np.argsort(-cost):
                t, b = heapq.heappop(pending)
                lists[b].append(int(j))
                heapq.heappush(pending, (t + max(int(cost[j]), 1), b))
        offsets = np.cumsum([blocks + 1] + [len(row) for row in lists]).tolist()
        return np.int32(offsets + [j for row in lists for j in row])

    def rebalance(self):
        # Only integer worker cycle counters cross to the host. Positions,
        # coverage, depth, lighting and pixel data stay entirely on device.
        j = len(self.stats)
        b = min(j, 48)
        weights = self.stats[:, 0].contiguous().cpu().numpy().astype("int64")
        if weights.min() <= 0:
            raise RuntimeError("bad worker timings")
        order = self.assign(j, b, weights)
        self.current.copy_(torch.from_numpy(order))
        return weights

    def draw(self, scene, poses, cameras, second=None, div=0):
        count = len(cameras)
        other, pose2, split = second if second else (scene, poses, count)
        assert (
            cameras.shape == (count, 13)
            and poses.shape[1:] == (len(scene.ids), 7)
            and pose2.shape[1:] == (len(other.ids), 7)
        )
        assert 1 <= count <= 64 and 0 < split <= count and poses.shape[0] >= 1 and pose2.shape[0] >= 1
        assert all(
            x.dtype == torch.float32
            and x.device.type == "npu"
            and x.device.index == self.device
            and x.is_contiguous()
            for x in [poses, pose2, cameras]
        )
        w = self.size
        tiles = w // 16
        strips = div or (tiles + 23) // 24
        assert (tiles + 23) // 24 <= strips <= tiles
        jobs = count * tiles * strips
        blocks = min(jobs, 48)
        key = (count, other.nodes, scene.nodes, len(scene.ids), split, strips)
        if key not in self.params:
            prm = struct.pack(
                "<14i2f", 0, 0, *key[:4], w, w, tiles, tiles, 0, split, strips, blocks, 60.0, 1.0
            )
            self.params[key] = dev(np.frombuffer(prm, np.uint8).copy())
            self.plans[key] = dev(self.assign(jobs, blocks))
        self.current = self.plans[key]
        result = torch.empty((count, 4, w, w), device="npu", dtype=torch.float32)
        stats = torch.empty((jobs, 16), device="npu", dtype=torch.int32)
        a = other.args
        args = (
            self.params[key],
            *scene.args,
            poses,
            cameras,
            self.current,
            result,
            stats,
            *a[:3],
            a[4],
            a[5],
            pose2,
        )
        cache = torch.empty(
            (split * scene.V + (count - split) * other.V, 8), device="npu", dtype=torch.float32
        )
        argv = (
            blocks,
            torch.npu.current_stream().npu_stream,
            *(a.data_ptr() for a in args),
            cache.data_ptr(),
            scene.V,
            other.V,
        )
        self.projection(*argv)
        self.launch(*argv)
        self.stats = stats
        return result.permute(0, 2, 3, 1)


def camera(m, d, cams, size):
    axes = d.cam_xmat[cams].reshape(-1, 3, 3)
    eye = d.cam_xpos[cams]
    f = 0.5 * size / np.tan(np.deg2rad(m.cam_fovy[cams] * 0.5))
    frame = np.column_stack(
        [
            eye * [-100, 100, 100],
            axes[:, :, 0] * [-1, 1, 1],
            axes[:, :, 1] * [-1, 1, 1],
            -axes[:, :, 2] * [-1, 1, 1],
            f,
        ]
    )
    return frame.astype("f")


def pose(d, scene):
    b = scene.ids
    values = np.column_stack([d.xpos[b] * [-100, 100, 100], d.xquat[b][:, [1, 2, 3, 0]] * [1, -1, -1, 1]])
    return values.astype("f")[None]
