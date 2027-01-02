"""Faithful PyTorch port of official NVlabs/contact_graspnet + pure-Python TF V2 checkpoint converter.

Matches ``NVlabs/contact_graspnet`` (``scene_test_2048_bs3_hor_sigma_001/model.ckpt-144144``):
  - ``l0_points = None`` when ``input_normals=False`` (``layer1`` takes 3 channels).
  - ``PointNetSetAbstractionMsg`` concatenates ``[grouped_points, grouped_xyz]``.
  - ``PointNetSetAbstraction`` (``group_all=True``) concatenates ``[xyz, points]``.
  - ``PointNetFeaturePropagation`` concatenates ``[interpolated_points, points1]`` and uses
    Euclidean ``three_nn`` distance clamped to ``1e-10``.
  - ``Conv1d`` / ``Conv2d`` keep ``bias=True`` and ``BatchNorm`` uses ``eps=1e-3``.
"""
from __future__ import annotations

import argparse
import ctypes
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

_TF_LEVELDB_MAGIC = 0xDB4775248B80FB57
_TF_DTYPE_MAP = {
    1: np.float32,
    2: np.float64,
    3: np.int32,
    9: np.int64,
}


# ---------------------------------------------------------------------------
# Pure-Python TensorFlow V2 checkpoint reader (LevelDB SSTable + Snappy)
# ---------------------------------------------------------------------------


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _decode_sstable_block(raw: bytes, offset: int, size: int) -> bytes:
    blk = raw[offset : offset + size]
    ctype = raw[offset + size]
    if ctype == 0:
        return blk
    if ctype == 1:
        import cramjam

        return bytes(cramjam.snappy.decompress_raw(blk))
    raise ValueError(f"Unsupported SSTable block compression type: {ctype}")


def _iter_sstable_entries(block: bytes):
    num_restarts = struct.unpack_from("<I", block, len(block) - 4)[0]
    limit = len(block) - 4 * (num_restarts + 1)
    pos = 0
    prev_key = b""
    while pos < limit:
        shared, pos = _read_varint(block, pos)
        unshared, pos = _read_varint(block, pos)
        vlen, pos = _read_varint(block, pos)
        key = prev_key[:shared] + block[pos : pos + unshared]
        pos += unshared
        val = block[pos : pos + vlen]
        pos += vlen
        prev_key = key
        yield key, val


def _parse_tensor_shape_proto(buf: bytes) -> List[int]:
    dims: List[int] = []
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos)
            sub = buf[pos : pos + ln]
            pos += ln
            sp = 0
            size = 0
            while sp < len(sub):
                st, sp = _read_varint(sub, sp)
                sfn, swt = st >> 3, st & 7
                if sfn == 1 and swt == 0:
                    size, sp = _read_varint(sub, sp)
                elif swt == 0:
                    _, sp = _read_varint(sub, sp)
                elif swt == 2:
                    sln, sp = _read_varint(sub, sp)
                    sp += sln
            dims.append(int(size))
        elif wt == 0:
            _, pos = _read_varint(buf, pos)
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            pos += ln
    return dims


def _parse_bundle_entry_proto(buf: bytes) -> Tuple[int, List[int], int, int, int]:
    dtype = 0
    shape: List[int] = []
    shard = 0
    offset = 0
    size = 0
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 0:
            dtype, pos = _read_varint(buf, pos)
        elif fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos)
            shape = _parse_tensor_shape_proto(buf[pos : pos + ln])
            pos += ln
        elif fn == 3 and wt == 0:
            shard, pos = _read_varint(buf, pos)
        elif fn == 4 and wt == 0:
            offset, pos = _read_varint(buf, pos)
        elif fn == 5 and wt == 0:
            size, pos = _read_varint(buf, pos)
        elif wt == 0:
            _, pos = _read_varint(buf, pos)
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            pos += ln
        elif wt == 5:
            pos += 4
        elif wt == 1:
            pos += 8
    return dtype, shape, shard, offset, size


def read_tf_v2_checkpoint(prefix: str | Path, skip_optimizer: bool = True) -> Dict[str, np.ndarray]:
    """Read a TensorFlow V2 checkpoint prefix (``.index`` + ``.data-00000-of-00001``)."""
    prefix_s = str(prefix)
    index_path = Path(prefix_s + ".index")
    data_path = Path(prefix_s + ".data-00000-of-00001")
    raw_idx = index_path.read_bytes()
    footer = raw_idx[-48:]
    magic = struct.unpack_from("<Q", footer, 40)[0]
    if magic != _TF_LEVELDB_MAGIC:
        raise ValueError(f"Bad SSTable magic {hex(magic)} in {index_path}")
    # Skip metaindex handle (offset, size), then read index handle.
    _, p = _read_varint(footer, 0)
    _, p = _read_varint(footer, p)
    idx_off, p = _read_varint(footer, p)
    idx_sz, p = _read_varint(footer, p)
    idx_blk = _decode_sstable_block(raw_idx, idx_off, idx_sz)

    tensors: Dict[str, np.ndarray] = {}
    with open(data_path, "rb") as df:
        for _, handle in _iter_sstable_entries(idx_blk):
            boff, hp = _read_varint(handle, 0)
            bsz, hp = _read_varint(handle, hp)
            dblk = _decode_sstable_block(raw_idx, boff, bsz)
            for k, v in _iter_sstable_entries(dblk):
                if not k:
                    continue
                name = k.decode("utf-8")
                if skip_optimizer and (
                    "Adam" in name or "beta1_power" in name or "beta2_power" in name or name == "Variable"
                ):
                    continue
                dt, shape, shard, off, sz = _parse_bundle_entry_proto(v)
                if shard != 0:
                    raise ValueError(f"Multi-shard checkpoints not supported (shard={shard} for {name})")
                np_dt = _TF_DTYPE_MAP.get(dt)
                if np_dt is None:
                    raise ValueError(f"Unsupported TF dtype {dt} for {name}")
                df.seek(off)
                buf = df.read(sz)
                arr = np.frombuffer(buf, dtype=np_dt).copy()
                if shape:
                    arr = arr.reshape(shape)
                tensors[name] = arr
    return tensors


# ---------------------------------------------------------------------------
# Optional C99 + OpenMP PointNet++ acceleration (pure-PyTorch fallback)
# ---------------------------------------------------------------------------

_C_P2_LIB: Optional[ctypes.CDLL] = None
_C_P2_CHECKED = False


def _load_c_pointnet2_ops() -> Optional[ctypes.CDLL]:
    """Lazily load local ``_c_pointnet2_ops.so`` if compiled; return ``None`` otherwise."""
    global _C_P2_LIB, _C_P2_CHECKED
    if _C_P2_CHECKED:
        return _C_P2_LIB
    _C_P2_CHECKED = True
    so_path = Path(__file__).with_name("_c_pointnet2_ops.so")
    if not so_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.fps_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.fps_f32.restype = None
        lib.ball_query_multi_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.ball_query_multi_f32.restype = None
        _C_P2_LIB = lib
    except OSError:
        _C_P2_LIB = None
    return _C_P2_LIB


def _c_fps_and_ball_query_multi(
    xyz_t: torch.Tensor,
    npoint: int,
    radius_list: List[float],
    nsample_list: List[int],
    n_obj_pts: int = 0,
) -> Optional[Tuple[torch.Tensor, List[torch.Tensor]]]:
    """Run FPS + multi-scale ball query via C99+OpenMP when available.

    When ``0 < n_obj_pts < N``, reserves up to ``min(n_obj_pts, max(1, S // 4))``
    FPS centroids directly on the leading ``n_obj_pts`` segmented object points
    and fills the remainder via FPS over the trailing background points, while
    computing all ball-query neighborhoods over the full ``N``-point scene.
    """
    lib = _load_c_pointnet2_ops()
    n_scales = len(radius_list)
    if lib is None or n_scales == 0 or n_scales > 8:
        return None
    B, N, _ = xyz_t.shape
    S = min(int(npoint), int(N))
    if B <= 0 or N <= 0 or S <= 0:
        return None

    xyz_np = np.ascontiguousarray(xyz_t.detach().to("cpu", dtype=torch.float32).numpy())
    m_obj = int(n_obj_pts)
    if 0 < m_obj < N:
        s_obj = min(m_obj, max(1, min(S // 4, max(32, int(round(S * (float(m_obj) / float(N)) * 2.5))))))
        s_bg = S - s_obj
        if N - m_obj >= s_bg:
            xyz_obj = np.ascontiguousarray(xyz_np[:, :m_obj, :], dtype=np.float32)
            fps_obj = np.empty((B, s_obj), dtype=np.int64)
            lib.fps_f32(
                xyz_obj.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int(B),
                ctypes.c_int(m_obj),
                ctypes.c_int(s_obj),
                fps_obj.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            )
            if s_bg > 0:
                xyz_bg = np.ascontiguousarray(xyz_np[:, m_obj:, :], dtype=np.float32)
                fps_bg = np.empty((B, s_bg), dtype=np.int64)
                lib.fps_f32(
                    xyz_bg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int(B),
                    ctypes.c_int(N - m_obj),
                    ctypes.c_int(s_bg),
                    fps_bg.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                )
                fps_np = np.ascontiguousarray(np.concatenate([fps_obj, fps_bg + m_obj], axis=1), dtype=np.int64)
            else:
                fps_np = fps_obj
        else:
            fps_np = np.empty((B, S), dtype=np.int64)
            lib.fps_f32(
                xyz_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int(B),
                ctypes.c_int(N),
                ctypes.c_int(S),
                fps_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            )
    else:
        fps_np = np.empty((B, S), dtype=np.int64)
        lib.fps_f32(
            xyz_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(B),
            ctypes.c_int(N),
            ctypes.c_int(S),
            fps_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )

    b_idx = np.arange(B, dtype=np.int64)[:, None]
    new_xyz_np = np.ascontiguousarray(xyz_np[b_idx, fps_np], dtype=np.float32)

    radii_np = np.ascontiguousarray(radius_list, dtype=np.float32)
    nsamples_np = np.ascontiguousarray(nsample_list, dtype=np.int32)
    sizes = [B * S * int(k) for k in nsample_list]
    offsets_np = np.zeros(n_scales, dtype=np.int64)
    total = 0
    for i, sz in enumerate(sizes):
        offsets_np[i] = total
        total += sz
    out_flat_np = np.empty((total,), dtype=np.int64)
    lib.ball_query_multi_f32(
        xyz_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        new_xyz_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(B),
        ctypes.c_int(N),
        ctypes.c_int(S),
        radii_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nsamples_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(n_scales),
        offsets_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_flat_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )

    dev = xyz_t.device
    fps_idx = torch.from_numpy(fps_np).to(dev)
    idx_list: List[torch.Tensor] = []
    for i, k in enumerate(nsample_list):
        start = int(offsets_np[i])
        end = start + sizes[i]
        arr = out_flat_np[start:end].reshape(B, S, int(k))
        idx_list.append(torch.from_numpy(arr).to(dev))
    return fps_idx, idx_list


# ---------------------------------------------------------------------------
# PointNet++ ops (faithful to NVlabs/contact_graspnet)
# ---------------------------------------------------------------------------


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Compute pairwise squared Euclidean distance between ``src [B,N,C]`` and ``dst [B,M,C]``."""
    dist = -2.0 * torch.matmul(src, dst.transpose(1, 2))
    dist = dist + torch.sum(src * src, dim=-1, keepdim=True)
    dist = dist + torch.sum(dst * dst, dim=-1).unsqueeze(1)
    return dist.clamp(min=0.0)


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather ``points [B,N,C]`` at indices ``idx [B,S]`` or ``[B,S,K]``."""
    device = points.device
    B = points.shape[0]
    view_shape = [B] + [1] * (idx.ndim - 1)
    repeat_shape = [1] + list(idx.shape[1:])
    batch_idx = torch.arange(B, dtype=torch.long, device=device).view(view_shape).expand(B, *idx.shape[1:])
    _ = repeat_shape
    return points[batch_idx, idx, :]


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Deterministic FPS (starts at index 0) returning ``[B, npoint]`` indices."""
    device = xyz.device
    B, N, _ = xyz.shape
    npoint = min(int(npoint), int(N))
    centroids = torch.zeros((B, npoint), dtype=torch.long, device=device)
    distance = torch.full((B, N), 1e10, dtype=xyz.dtype, device=device)
    farthest = torch.zeros((B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = torch.argmax(distance, dim=-1)
    return centroids


def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """Ball query picking first ``nsample`` in-order points inside ``radius`` (matching official TF)."""
    B, N, _ = xyz.shape
    _, S, _ = new_xyz.shape
    k = int(nsample)
    group_idx = torch.arange(N, dtype=torch.long, device=xyz.device).view(1, 1, N).repeat(B, S, 1)
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > float(radius) * float(radius)] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :k]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat(1, 1, k)
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    group_idx[group_idx == N] = 0
    return group_idx


class _Conv2dBN(nn.Module):
    def __init__(self, in_c: int, out_c: int, bn_eps: float = 1e-3):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=1, bias=True)
        self.bn = nn.BatchNorm2d(out_c, eps=bn_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class _Conv1dBN(nn.Module):
    def __init__(self, in_c: int, out_c: int, bn_eps: float = 1e-3):
        super().__init__()
        self.conv = nn.Conv1d(in_c, out_c, kernel_size=1, bias=True)
        self.bn = nn.BatchNorm1d(out_c, eps=bn_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class PointNetSAMsgNvidia(nn.Module):
    """Official NVLabs ``pointnet_sa_module_msg`` (concat order: ``[grouped_points, grouped_xyz]``)."""

    def __init__(
        self,
        npoint: int,
        radius_list: List[float],
        nsample_list: List[int],
        in_channel: int,
        mlp_list: List[List[int]],
    ):
        super().__init__()
        self.npoint = int(npoint)
        self.radius_list = [float(r) for r in radius_list]
        self.nsample_list = [int(k) for k in nsample_list]
        self.blocks = nn.ModuleList()
        for mlp in mlp_list:
            layers: List[nn.Module] = []
            last_c = in_channel + 3
            for out_c in mlp:
                layers.append(_Conv2dBN(last_c, int(out_c)))
                last_c = int(out_c)
            self.blocks.append(nn.Sequential(*layers))

    def forward(
        self,
        xyz: torch.Tensor,
        points: torch.Tensor | None,
        n_obj_pts: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # xyz: [B, 3, N], points: [B, D, N] or None
        xyz_t = xyz.transpose(1, 2).contiguous()  # [B, N, 3]
        points_t = points.transpose(1, 2).contiguous() if points is not None else None
        c_res = _c_fps_and_ball_query_multi(
            xyz_t,
            self.npoint,
            self.radius_list,
            self.nsample_list,
            n_obj_pts=n_obj_pts,
        )
        if c_res is not None:
            fps_idx, idx_list = c_res
        else:
            N = xyz_t.shape[1]
            S = min(int(self.npoint), int(N))
            m_obj = int(n_obj_pts)
            if 0 < m_obj < N:
                s_obj = min(m_obj, max(1, min(S // 4, max(32, int(round(S * (float(m_obj) / float(N)) * 2.5))))))
                s_bg = S - s_obj
                if N - m_obj >= s_bg:
                    fps_obj = farthest_point_sample(xyz_t[:, :m_obj, :], s_obj)
                    if s_bg > 0:
                        fps_bg = farthest_point_sample(xyz_t[:, m_obj:, :], s_bg) + m_obj
                        fps_idx = torch.cat([fps_obj, fps_bg], dim=1)
                    else:
                        fps_idx = fps_obj
                else:
                    fps_idx = farthest_point_sample(xyz_t, S)
            else:
                fps_idx = farthest_point_sample(xyz_t, S)
            new_xyz_tmp = index_points(xyz_t, fps_idx)
            idx_list = [
                query_ball_point(r, k, xyz_t, new_xyz_tmp)
                for r, k in zip(self.radius_list, self.nsample_list)
            ]
        new_xyz = index_points(xyz_t, fps_idx)  # [B, S, 3]
        outs: List[torch.Tensor] = []
        for i, idx in enumerate(idx_list):
            grouped_xyz = index_points(xyz_t, idx) - new_xyz.unsqueeze(2)  # [B, S, K, 3]
            if points_t is not None:
                grouped_pts = index_points(points_t, idx)  # [B, S, K, D]
                # Official NVLabs concat order: [grouped_points, grouped_xyz]
                feat = torch.cat([grouped_pts, grouped_xyz], dim=-1)
            else:
                feat = grouped_xyz
            # TF NHWC [B, S, K, C] -> PyTorch NCHW [B, C, S, K] (1x1 conv is layout-equivariant)
            feat = feat.permute(0, 3, 1, 2).contiguous()
            feat = self.blocks[i](feat)
            pooled = torch.max(feat, dim=3)[0]  # [B, C', S]
            outs.append(pooled)
        return new_xyz.transpose(1, 2).contiguous(), torch.cat(outs, dim=1)


class PointNetSAAllNvidia(nn.Module):
    """Official NVLabs ``pointnet_sa_module(group_all=True)`` (concat order: ``[xyz, points]``)."""

    def __init__(self, in_channel: int, mlp: List[int]):
        super().__init__()
        layers: List[nn.Module] = []
        last_c = in_channel + 3
        for out_c in mlp:
            layers.append(_Conv2dBN(last_c, int(out_c)))
            last_c = int(out_c)
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz: torch.Tensor, points: torch.Tensor | None) -> Tuple[torch.Tensor, torch.Tensor]:
        B = xyz.shape[0]
        new_xyz = torch.zeros((B, 3, 1), dtype=xyz.dtype, device=xyz.device)
        if points is not None:
            # Official NVLabs sample_and_group_all concat order: [xyz, points]
            feat = torch.cat([xyz, points], dim=1)  # [B, 3+D, N]
        else:
            feat = xyz
        feat = feat.unsqueeze(2)  # [B, 3+D, 1, N]
        feat = self.mlp(feat)
        pooled = torch.max(feat, dim=3)[0]  # [B, mlp[-1], 1]
        return new_xyz, pooled


class PointNetFPNvidia(nn.Module):
    """Official NVLabs ``pointnet_fp_module`` (concat order: ``[interpolated_points, points1]``)."""

    def __init__(self, in_channel: int, mlp: List[int]):
        super().__init__()
        layers: List[nn.Module] = []
        last_c = in_channel
        for out_c in mlp:
            layers.append(_Conv1dBN(last_c, int(out_c)))
            last_c = int(out_c)
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        xyz1: torch.Tensor,
        xyz2: torch.Tensor,
        points1: torch.Tensor | None,
        points2: torch.Tensor,
    ) -> torch.Tensor:
        xyz1_t = xyz1.transpose(1, 2).contiguous()  # [B, N, 3]
        xyz2_t = xyz2.transpose(1, 2).contiguous()  # [B, S, 3]
        points2_t = points2.transpose(1, 2).contiguous()  # [B, S, C2]
        B, N, _ = xyz1_t.shape
        S = xyz2_t.shape[1]
        if S == 1:
            interp = points2_t.expand(B, N, points2_t.shape[2])
        else:
            # Official TF three_nn returns Euclidean distance, clamped at 1e-10.
            d2 = square_distance(xyz1_t, xyz2_t)
            k = min(3, S)
            top_d2, idx = torch.topk(d2, k=k, dim=-1, largest=False, sorted=True)
            dist = torch.sqrt(top_d2 + 1e-20).clamp(min=1e-10)
            recip = 1.0 / dist
            weight = recip / torch.sum(recip, dim=2, keepdim=True)
            interp = torch.sum(index_points(points2_t, idx) * weight.unsqueeze(-1), dim=2)
        if points1 is not None:
            points1_t = points1.transpose(1, 2).contiguous()
            # Official NVLabs concat order: [interpolated_points, points1]
            new_pts = torch.cat([interp, points1_t], dim=-1)
        else:
            new_pts = interp
        return self.mlp(new_pts.transpose(1, 2).contiguous())


class ContactGraspnetNvidia(nn.Module):
    """Exact PyTorch equivalent of NVlabs/contact_graspnet ``pointnet2_grasp_direct.py``."""

    def __init__(self, global_config: dict):
        super().__init__()
        self.global_config = global_config
        mc = global_config["MODEL"]
        dc = global_config["DATA"]
        self.input_normals = bool(dc.get("input_normals", False))
        self.offset_bins = np.asarray(dc["labels"]["offset_bins"], dtype=np.float32)

        sa0 = mc["pointnet_sa_modules_msg"][0]
        sa1 = mc["pointnet_sa_modules_msg"][1]
        sa2 = mc["pointnet_sa_modules_msg"][2]
        sa_all = mc["pointnet_sa_module"]
        fp0 = mc["pointnet_fp_modules"][0]["mlp"]
        fp1 = mc["pointnet_fp_modules"][1]["mlp"]
        fp2 = mc["pointnet_fp_modules"][2]["mlp"]

        c0_in = 3 if self.input_normals else 0
        self.layer1 = PointNetSAMsgNvidia(sa0["npoint"], sa0["radius_list"], sa0["nsample_list"], c0_in, sa0["mlp_list"])
        c1 = sum(int(m[-1]) for m in sa0["mlp_list"])
        self.layer2 = PointNetSAMsgNvidia(sa1["npoint"], sa1["radius_list"], sa1["nsample_list"], c1, sa1["mlp_list"])
        c2 = sum(int(m[-1]) for m in sa1["mlp_list"])
        self.layer3 = PointNetSAMsgNvidia(sa2["npoint"], sa2["radius_list"], sa2["nsample_list"], c2, sa2["mlp_list"])
        c3 = sum(int(m[-1]) for m in sa2["mlp_list"])
        self.layer4 = PointNetSAAllNvidia(c3, sa_all["mlp"])
        c4 = int(sa_all["mlp"][-1])

        self.fa_layer1 = PointNetFPNvidia(c4 + c3, fp0)
        self.fa_layer2 = PointNetFPNvidia(int(fp0[-1]) + c2, fp1)
        self.fa_layer3 = PointNetFPNvidia(int(fp1[-1]) + c1, fp2)
        h_in = int(fp2[-1])

        self.fc1 = _Conv1dBN(h_in, 128)
        self.fc3 = nn.Conv1d(128, 3, kernel_size=1, bias=True)

        self.fc1_app = _Conv1dBN(h_in, 128)
        self.fc3_app = nn.Conv1d(128, 3, kernel_size=1, bias=True)

        self.fc1_off = _Conv1dBN(h_in, 128)
        self.fc2_off = nn.Conv1d(128, len(self.offset_bins) - 1, kernel_size=1, bias=True)

        self.fc1_seg = _Conv1dBN(h_in, 128)
        self.fc2_seg = nn.Conv1d(128, 1, kernel_size=1, bias=True)

        self.register_buffer("bin_vals", torch.from_numpy(self._compute_bin_vals(global_config)))

    @staticmethod
    def _compute_bin_vals(global_config: dict) -> np.ndarray:
        bins_bounds = np.asarray(global_config["DATA"]["labels"]["offset_bins"], dtype=np.float64)
        mode = global_config["TEST"]["bin_vals"]
        if mode == "max":
            bin_vals = (bins_bounds[1:] + bins_bounds[:-1]) / 2.0
            bin_vals[-1] = bins_bounds[-1]
        elif mode == "mean":
            bin_vals = bins_bounds[1:]
        else:
            raise NotImplementedError(f"Unsupported TEST.bin_vals={mode!r}")
        if not global_config["TEST"]["allow_zero_margin"]:
            cap = float(global_config["DATA"]["gripper_width"]) - float(global_config["TEST"]["extra_opening"])
            bin_vals = np.minimum(bin_vals, cap)
        return bin_vals.astype(np.float32)

    @staticmethod
    def build_6d_grasp(
        approach_dirs: torch.Tensor,
        base_dirs: torch.Tensor,
        contact_pts: torch.Tensor,
        thickness: torch.Tensor,
        gripper_depth: float = 0.1034,
    ) -> torch.Tensor:
        y_dirs = torch.linalg.cross(approach_dirs, base_dirs, dim=-1)
        grasp_R = torch.stack([base_dirs, y_dirs, approach_dirs], dim=3)  # [B, N, 3, 3]
        grasp_t = contact_pts + 0.5 * thickness.unsqueeze(-1) * base_dirs - gripper_depth * approach_dirs
        B, N, _ = contact_pts.shape
        ones = torch.ones((B, N, 1, 1), dtype=contact_pts.dtype, device=contact_pts.device)
        zeros = torch.zeros((B, N, 1, 3), dtype=contact_pts.dtype, device=contact_pts.device)
        bottom = torch.cat([zeros, ones], dim=3)
        return torch.cat([torch.cat([grasp_R, grasp_t.unsqueeze(-1)], dim=3), bottom], dim=2)

    def forward(self, point_cloud: torch.Tensor, n_obj_pts: int = 0) -> dict:
        # point_cloud: [B, N, 3] (or 6 if input_normals)
        pc = point_cloud.transpose(1, 2).contiguous()
        l0_xyz = pc[:, :3, :]
        l0_points = pc[:, 3:6, :] if self.input_normals else None

        l1_xyz, l1_points = self.layer1(l0_xyz, l0_points, n_obj_pts=n_obj_pts)
        l2_xyz, l2_points = self.layer2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.layer3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.layer4(l3_xyz, l3_points)

        l3_points = self.fa_layer1(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fa_layer2(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fa_layer3(l1_xyz, l2_xyz, l1_points, l2_points)

        feat = l1_points
        pred_points = l1_xyz.transpose(1, 2).contiguous()  # [B, N1, 3]

        base_dirs = F.normalize(self.fc3(self.fc1(feat)), p=2, dim=1).transpose(1, 2).contiguous()
        app_raw = self.fc3_app(self.fc1_app(feat)).transpose(1, 2).contiguous()
        dot = torch.sum(base_dirs * app_raw, dim=2, keepdim=True)
        approach_dirs = F.normalize(app_raw - dot * base_dirs, p=2, dim=2)

        offset_logits = self.fc2_off(self.fc1_off(feat))  # [B, K, N1]
        offset_idx = torch.argmax(offset_logits, dim=1)  # [B, N1]
        offset_pred = self.bin_vals[offset_idx]  # [B, N1]

        seg_logits = self.fc2_seg(self.fc1_seg(feat))  # [B, 1, N1]
        pred_scores = torch.sigmoid(seg_logits).transpose(1, 2).contiguous()  # [B, N1, 1]

        pred_grasps_cam = self.build_6d_grasp(approach_dirs, base_dirs, pred_points, offset_pred)
        return {
            "pred_grasps_cam": pred_grasps_cam,
            "pred_scores": pred_scores,
            "pred_points": pred_points,
            "offset_pred": offset_pred,
        }


# ---------------------------------------------------------------------------
# Weight conversion from official TF checkpoint to ContactGraspnetNvidia
# ---------------------------------------------------------------------------


def _assign_conv_bn(
    sd: Dict[str, torch.Tensor],
    used: set,
    tf_vars: Dict[str, np.ndarray],
    pt_prefix: str,
    tf_prefix: str,
    is_conv2d: bool,
) -> None:
    w_name = f"{tf_prefix}/weights"
    b_name = f"{tf_prefix}/biases"
    w = tf_vars[w_name]
    b = tf_vars[b_name]
    used.update((w_name, b_name))
    if is_conv2d:
        # TF [kh, kw, in_c, out_c] -> PT [out_c, in_c, kh, kw]
        sd[f"{pt_prefix}.conv.weight"] = torch.from_numpy(np.transpose(w, (3, 2, 0, 1)).copy())
    else:
        # TF [1, in_c, out_c] or [1, 1, in_c, out_c] -> PT [out_c, in_c, 1]
        in_c, out_c = w.shape[-2], w.shape[-1]
        sd[f"{pt_prefix}.conv.weight"] = torch.from_numpy(w.reshape(in_c, out_c).T[:, :, None].copy())
    sd[f"{pt_prefix}.conv.bias"] = torch.from_numpy(b.copy())
    for pt_s, tf_s in (
        ("weight", "gamma"),
        ("bias", "beta"),
        ("running_mean", "moving_mean"),
        ("running_var", "moving_variance"),
    ):
        tname = f"{tf_prefix}/bn/{tf_s}"
        sd[f"{pt_prefix}.bn.{pt_s}"] = torch.from_numpy(tf_vars[tname].copy())
        used.add(tname)


def _assign_conv1d_nobn(
    sd: Dict[str, torch.Tensor],
    used: set,
    tf_vars: Dict[str, np.ndarray],
    pt_prefix: str,
    tf_prefix: str,
) -> None:
    w_name = f"{tf_prefix}/weights"
    b_name = f"{tf_prefix}/biases"
    w = tf_vars[w_name]
    b = tf_vars[b_name]
    used.update((w_name, b_name))
    in_c, out_c = w.shape[-2], w.shape[-1]
    sd[f"{pt_prefix}.weight"] = torch.from_numpy(w.reshape(in_c, out_c).T[:, :, None].copy())
    sd[f"{pt_prefix}.bias"] = torch.from_numpy(b.copy())


def convert_tf_ckpt_to_pt(ckpt_dir: Path, ckpt_name: str = "model.ckpt-144144", out_path: Path | None = None) -> Path:
    """Convert official NVLabs TF V2 checkpoint in ``ckpt_dir`` to PyTorch ``model.pt``."""
    cfg_path = ckpt_dir / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model = ContactGraspnetNvidia(cfg)
    tf_vars = read_tf_v2_checkpoint(ckpt_dir / ckpt_name, skip_optimizer=True)

    sd: Dict[str, torch.Tensor] = {"bin_vals": model.bin_vals.clone()}
    used: set = set()
    mc = cfg["MODEL"]

    for li in range(3):
        mlp_list = mc["pointnet_sa_modules_msg"][li]["mlp_list"]
        for bi, mlp in enumerate(mlp_list):
            for ji in range(len(mlp)):
                _assign_conv_bn(
                    sd, used, tf_vars, f"layer{li + 1}.blocks.{bi}.{ji}", f"layer{li + 1}/conv{bi}_{ji}", is_conv2d=True
                )

    for ji in range(len(mc["pointnet_sa_module"]["mlp"])):
        _assign_conv_bn(sd, used, tf_vars, f"layer4.mlp.{ji}", f"layer4/conv{ji}", is_conv2d=True)

    for li in range(3):
        mlp = mc["pointnet_fp_modules"][li]["mlp"]
        for ji in range(len(mlp)):
            _assign_conv_bn(
                sd, used, tf_vars, f"fa_layer{li + 1}.mlp.{ji}", f"fa_layer{li + 1}/conv_{ji}", is_conv2d=False
            )

    for name in ("fc1", "fc1_app", "fc1_off", "fc1_seg"):
        _assign_conv_bn(sd, used, tf_vars, name, name, is_conv2d=False)

    for name in ("fc3", "fc3_app", "fc2_off", "fc2_seg"):
        _assign_conv1d_nobn(sd, used, tf_vars, name, name)

    unmapped = sorted(set(tf_vars.keys()) - used)
    if unmapped:
        raise RuntimeError(f"Unmapped TF variables ({len(unmapped)}): {unmapped[:10]}")

    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing_real = [k for k in missing if not k.endswith("num_batches_tracked")]
    if missing_real or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing_real}, unexpected={unexpected}")

    out_file = out_path if out_path is not None else (ckpt_dir / "model.pt")
    torch.save({"model": sd, "source_ckpt": ckpt_name, "config": cfg}, str(out_file))
    print(
        f"[convert] Converted {len(used)} TF tensors -> {out_file} "
        f"(missing_real=0, unexpected=0, unmapped=0)",
        flush=True,
    )
    return out_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--ckpt-name", default="model.ckpt-144144")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    convert_tf_ckpt_to_pt(Path(args.ckpt_dir), args.ckpt_name, Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
