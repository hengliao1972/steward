"""General, zero-hardcoding visual-only mesh LOD builder for MuJoCo MJCF scenes.

Decimates high-poly visual meshes (e.g., Unitree G1 CAD STLs) while guaranteeing
zero modification to collision geometry, mass/inertia, joints, actuators,
keyframes, or physics contact parameters:

  1. Compiles the source MJCF with MuJoCo and maps every XML `<geom>` 1-to-1 to
     its compiled geom ID using MuJoCo's exact body-local DFS ordering (verified
     against body name, geom name, and mesh name).
  2. Classifies a geom as collision iff `contype != 0 or conaffinity != 0`, and
     visual-only iff `contype == 0 and conaffinity == 0`.
  3. Checks inertia safety: if `compiler.inertiafromgeom` is enabled and a
     visual-only geom lies on a body lacking explicit `<inertial>` (or when
     `inertiafromgeom="true"`) inside `inertiagrouprange` without zero
     `density`/`mass`, that geom is skipped so body inertia cannot drift.
  4. Never edits any collision-referenced mesh (or mesh referenced by
     `<flexcomp>`, `<skin>`, `<contact>`, `<sensor>`, or a skipped visual geom).
     When a mesh is shared between visual and collision users, clones an
     independent `<mesh name="<name>_vis_lod" ...>` appended at the END of
     `<asset>` (preserving all original mesh IDs `0..nmesh-1`) and redirects
     ONLY the eligible visual-only `<geom>` elements to it.
  5. Writes decimated meshes to fresh content-addressed filenames inside a
     separate output directory (default `lod_scene/`), refusing to overwrite or
     nest inside the source scene directory (`frozen/`).
  6. Prefers installed third-party decimation libraries when available
     (`fast_simplification`, `pyfqmr`, `open3d`, `pymeshlab`), falling back to a
     built-in pure NumPy+SciPy iterative batched independent-set Garland-Heckbert
     QEM decimator with boundary/non-manifold protection, sparse manifold link-
     condition checks, and vectorized normal-flip rejection.
  7. Optionally verifies bit-identical physics between original and LOD compiled
     `MjModel`s (default on) and full `ctrl.npz` rollouts (`--ctrl-npz`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import scipy.sparse as sp
import trimesh


DEFAULT_EXTENSIONS = (".stl", ".obj", ".ply", ".off")
SUPPORTED_BACKENDS = (
    "auto",
    "fast_simplification",
    "pyfqmr",
    "open3d",
    "pymeshlab",
    "qem_numpy",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Decimation backends
# ---------------------------------------------------------------------------

def detect_available_backends() -> list[str]:
    found: list[str] = []
    for name in ("fast_simplification", "pyfqmr", "open3d", "pymeshlab"):
        try:
            __import__(name)
            found.append(name)
        except Exception:
            pass
    found.append("qem_numpy")
    return found


def resolve_backend(requested: str) -> str:
    if requested not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported backend {requested!r}; choose from {SUPPORTED_BACKENDS}")
    avail = detect_available_backends()
    if requested == "auto":
        return avail[0]
    if requested not in avail:
        raise RuntimeError(f"Requested backend {requested!r} is not installed (available: {avail})")
    return requested


def _quadric_sym_eval(Q: np.ndarray, p: np.ndarray) -> np.ndarray:
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return (
        Q[..., 0] * x * x
        + 2.0 * Q[..., 1] * x * y
        + 2.0 * Q[..., 2] * x * z
        + 2.0 * Q[..., 3] * x
        + Q[..., 4] * y * y
        + 2.0 * Q[..., 5] * y * z
        + 2.0 * Q[..., 6] * y
        + Q[..., 7] * z * z
        + 2.0 * Q[..., 8] * z
        + Q[..., 9]
    )


def decimate_qem_numpy(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_faces: int,
    *,
    area_weight: bool = True,
    boundary_weight: float = 10.0,
    nonmanifold_weight: float = 100.0,
    max_round_frac: float = 0.30,
    normal_flip_cos: float = 0.10,
    min_normal_flip_cos: float = 0.0,
    preserve_link: bool = True,
    max_rms_err_m: float = 0.001,
    max_iters: int = 160,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Batched independent-set Garland-Heckbert QEM edge-collapse in NumPy+SciPy.

    Note: `max_rms_err_m` bounds the per-collapse area-weighted RMS residual
    `scale * sqrt(cost / (W_u + W_v))` against accumulated plane quadrics (not
    an exact Hausdorff surface-distance bound).
    """
    V = np.asarray(vertices, dtype=np.float64).copy()
    F = np.asarray(faces, dtype=np.int64).copy()
    if V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3:
        raise ValueError(f"Expected V (N,3) and F (M,3), got {V.shape} and {F.shape}")
    if target_faces < 0 or max_rms_err_m < 0.0:
        raise ValueError(f"target_faces ({target_faces}) and max_rms_err_m ({max_rms_err_m}) must be >= 0")
    if len(V) == 0 or len(F) == 0:
        return V, F, {"iters": 0, "stop_reason": "empty_mesh"}
    if not np.all(np.isfinite(V)):
        raise ValueError("Input mesh contains non-finite vertex coordinates")
    if int(F.min()) < 0 or int(F.max()) >= len(V):
        raise ValueError("Input mesh contains out-of-range face vertex indices")
    orig_faces = int(len(F))
    if orig_faces <= target_faces or target_faces < 4:
        return V, F, {"iters": 0, "stop_reason": "already_below_target"}

    vmin = V.min(axis=0)
    vmax = V.max(axis=0)
    scale = float(np.max(vmax - vmin))
    if not math.isfinite(scale) or scale < 1e-12:
        return V, F, {"iters": 0, "stop_reason": "degenerate_scale"}
    center = 0.5 * (vmin + vmax)
    V = (V - center) / scale

    valid = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
    F = F[valid]
    if len(F) <= target_faces:
        return V * scale + center, F, {"iters": 0, "stop_reason": "already_below_target"}

    nV = len(V)
    if nV > 2_000_000_000:
        raise ValueError(f"Mesh vertex count {nV} exceeds int64 edge-key capacity")

    # Initial plane quadrics per vertex
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cr, axis=1)
    good = norms > 1e-15
    F = F[good]
    v0 = v0[good]
    cr = cr[good]
    norms = norms[good]
    if len(F) <= target_faces:
        return V * scale + center, F, {"iters": 0, "stop_reason": "already_below_target"}

    n = cr / norms[:, None]
    d = -np.einsum("ij,ij->i", n, v0)
    w = (0.5 * norms) if area_weight else np.ones(len(F), dtype=np.float64)
    a, b, c = n[:, 0], n[:, 1], n[:, 2]
    Kp = np.stack([a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d], axis=1) * w[:, None]

    Q = np.zeros((nV, 10), dtype=np.float64)
    W_acc = np.zeros(nV, dtype=np.float64)
    np.add.at(Q, F[:, 0], Kp)
    np.add.at(Q, F[:, 1], Kp)
    np.add.at(Q, F[:, 2], Kp)
    np.add.at(W_acc, F[:, 0], w)
    np.add.at(W_acc, F[:, 1], w)
    np.add.at(W_acc, F[:, 2], w)

    # Boundary & non-manifold edge penalty planes (computed once on initial mesh)
    all_e0 = np.vstack([
        np.sort(F[:, [0, 1]], axis=1),
        np.sort(F[:, [1, 2]], axis=1),
        np.sort(F[:, [2, 0]], axis=1),
    ])
    all_f0 = np.concatenate([np.arange(len(F), dtype=np.int64)] * 3)
    keys0 = all_e0[:, 0] * nV + all_e0[:, 1]
    _, idx0, cnt0 = np.unique(keys0, return_index=True, return_counts=True)

    bnd_mask = cnt0 == 1
    if np.any(bnd_mask):
        bi = idx0[bnd_mask]
        bu, bv, bf = all_e0[bi, 0], all_e0[bi, 1], all_f0[bi]
        ev_vec = V[bv] - V[bu]
        elen = np.linalg.norm(ev_vec, axis=1)
        ok = elen > 1e-12
        bu, bv, bf, ev_vec, elen = bu[ok], bv[ok], bf[ok], ev_vec[ok], elen[ok]
        bn = np.cross(ev_vec, n[bf])
        bn_len = np.linalg.norm(bn, axis=1)
        ok2 = bn_len > 1e-12
        bu, bv, bn, bn_len, elen = bu[ok2], bv[ok2], bn[ok2], bn_len[ok2], elen[ok2]
        if len(bu) > 0:
            bn = bn / bn_len[:, None]
            bd = -np.einsum("ij,ij->i", bn, V[bu])
            bw = boundary_weight * (elen * elen if area_weight else np.ones_like(elen))
            ba, bb, bc = bn[:, 0], bn[:, 1], bn[:, 2]
            Kb = np.stack([
                ba * ba, ba * bb, ba * bc, ba * bd,
                bb * bb, bb * bc, bb * bd,
                bc * bc, bc * bd,
                bd * bd,
            ], axis=1) * bw[:, None]
            np.add.at(Q, bu, Kb)
            np.add.at(Q, bv, Kb)
            np.add.at(W_acc, bu, bw)
            np.add.at(W_acc, bv, bw)

    nm_mask = cnt0 > 2
    if np.any(nm_mask):
        ni = idx0[nm_mask]
        for vv in (all_e0[ni, 0], all_e0[ni, 1]):
            p = V[vv]
            Kn = np.zeros((len(vv), 10), dtype=np.float64)
            Kn[:, 0] = 1.0
            Kn[:, 4] = 1.0
            Kn[:, 7] = 1.0
            Kn[:, 3] = -p[:, 0]
            Kn[:, 6] = -p[:, 1]
            Kn[:, 8] = -p[:, 2]
            Kn[:, 9] = np.einsum("ij,ij->i", p, p)
            np.add.at(Q, vv, Kn * nonmanifold_weight)

    # Track whether initial mesh already has duplicate undirected triangles or duplicate directed half-edges
    def _has_dup_sorted_faces(fa: np.ndarray) -> bool:
        if len(fa) <= 1:
            return False
        sf = np.sort(fa, axis=1)
        ord_f = np.lexsort((sf[:, 2], sf[:, 1], sf[:, 0]))
        sf = sf[ord_f]
        return bool(np.any(np.all(sf[1:] == sf[:-1], axis=1)))

    def _has_dup_directed_he(fa: np.ndarray) -> bool:
        if len(fa) == 0:
            return False
        he = np.vstack([fa[:, [0, 1]], fa[:, [1, 2]], fa[:, [2, 0]]])
        hk = he[:, 0] * nV + he[:, 1]
        hk.sort()
        return bool(np.any(hk[1:] == hk[:-1]))

    enforce_no_dup_faces = not _has_dup_sorted_faces(F)
    enforce_winding = not _has_dup_directed_he(F)

    # Track blocked edge keys (sorted int64); invalidated whenever either endpoint collapses
    blocked_keys = np.empty(0, dtype=np.int64)
    blocked_cleared_this_cos = False
    cur_flip_cos = float(normal_flip_cos)
    cur_preserve_link = bool(preserve_link)
    cand_mult = 6
    n_iters = 0
    stop_reason = "max_iters"

    def _add_blocked(existing: np.ndarray, new_keys: np.ndarray) -> np.ndarray:
        if len(new_keys) == 0:
            return existing
        if len(existing) == 0:
            return np.unique(new_keys)
        return np.unique(np.concatenate([existing, new_keys]))

    for it in range(max_iters):
        nf = len(F)
        if nf <= target_faces:
            stop_reason = "target_reached"
            break
        n_iters = it + 1
        need = max(1, (nf - target_faces + 1) // 2)
        round_cap = max(1, int(min(need, max(4, round(nf * max_round_frac / 2.0)))))

        all_e = np.vstack([
            np.sort(F[:, [0, 1]], axis=1),
            np.sort(F[:, [1, 2]], axis=1),
            np.sort(F[:, [2, 0]], axis=1),
        ])
        keys = all_e[:, 0] * nV + all_e[:, 1]
        ukeys, idx_first, ecounts = np.unique(keys, return_index=True, return_counts=True)

        # Skip non-manifold edges (count > 2) and currently blocked edges
        keep_e = ecounts <= 2
        if len(blocked_keys) > 0:
            pos = np.searchsorted(blocked_keys, ukeys)
            in_blk = (pos < len(blocked_keys)) & (blocked_keys[np.minimum(pos, len(blocked_keys) - 1)] == ukeys)
            keep_e &= ~in_blk

        if not np.any(keep_e):
            if len(blocked_keys) > 0 and not blocked_cleared_this_cos:
                blocked_keys = np.empty(0, dtype=np.int64)
                blocked_cleared_this_cos = True
                cand_mult = max(cand_mult, E)
                continue
            if cur_flip_cos > min_normal_flip_cos + 1e-9 and nf > target_faces * 1.05:
                cur_flip_cos = max(min_normal_flip_cos, cur_flip_cos - 0.10)
                blocked_keys = np.empty(0, dtype=np.int64)
                blocked_cleared_this_cos = False
                cand_mult = 6
                continue
            stop_reason = "no_valid_edges"
            break

        ek = ukeys[keep_e]
        eu = all_e[idx_first[keep_e], 0]
        ev = all_e[idx_first[keep_e], 1]
        ec = ecounts[keep_e]
        E = len(eu)

        # Closed-form symmetric 3x3 QEM solve: A x = -b
        Qe = Q[eu] + Q[ev]
        a00, a01, a02 = Qe[:, 0], Qe[:, 1], Qe[:, 2]
        a11, a12, a22 = Qe[:, 4], Qe[:, 5], Qe[:, 7]
        b0, b1, b2 = -Qe[:, 3], -Qe[:, 6], -Qe[:, 8]
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01
        det = a00 * c00 + a01 * c01 + a02 * c02
        tr = np.maximum(np.abs(a00) + np.abs(a11) + np.abs(a22), 1e-18)
        solvable = np.abs(det) > 1e-9 * (tr * tr * tr)

        pu, pv = V[eu], V[ev]
        pm = 0.5 * (pu + pv)
        p_opt = pm.copy()
        if np.any(solvable):
            invd = 1.0 / det[solvable]
            px = (c00[solvable] * b0[solvable] + c01[solvable] * b1[solvable] + c02[solvable] * b2[solvable]) * invd
            py = (c01[solvable] * b0[solvable] + c11[solvable] * b1[solvable] + c12[solvable] * b2[solvable]) * invd
            pz = (c02[solvable] * b0[solvable] + c12[solvable] * b1[solvable] + c22[solvable] * b2[solvable]) * invd
            p_sol = np.stack([px, py, pz], axis=1)
            elen_s = np.linalg.norm(pv[solvable] - pu[solvable], axis=1)
            dist_s = np.linalg.norm(p_sol - pm[solvable], axis=1)
            in_rng = np.all(np.isfinite(p_sol), axis=1) & (dist_s <= np.maximum(1.5 * elen_s, 1e-6))
            sol_idx = np.flatnonzero(solvable)[in_rng]
            p_opt[sol_idx] = p_sol[in_rng]

        c_opt = _quadric_sym_eval(Qe, p_opt)
        c_u = _quadric_sym_eval(Qe, pu)
        c_v = _quadric_sym_eval(Qe, pv)
        c_m = _quadric_sym_eval(Qe, pm)
        costs = np.stack([c_opt, c_u, c_v, c_m], axis=1)
        best_k = np.argmin(costs, axis=1)
        cost = np.maximum(costs[np.arange(E), best_k], 0.0)
        p_best = p_opt
        m1 = best_k == 1
        p_best[m1] = pu[m1]
        m2 = best_k == 2
        p_best[m2] = pv[m2]
        m3 = best_k == 3
        p_best[m3] = pm[m3]

        elen2 = np.einsum("ij,ij->i", pv - pu, pv - pu)
        cost_rank = cost + 1e-18 * elen2

        # Optional physical RMS orthogonal error guard:
        # rms_err_world = scale * sqrt(cost / (W_acc[u] + W_acc[v]))
        if max_rms_err_m > 0.0:
            we = np.maximum(W_acc[eu] + W_acc[ev], 1e-30)
            rms_err_sq = (scale * scale) * (cost / we)
            err_ok = rms_err_sq <= (max_rms_err_m * max_rms_err_m)
            if not np.any(err_ok):
                stop_reason = "max_rms_err_reached"
                break
            eu = eu[err_ok]
            ev = ev[err_ok]
            ec = ec[err_ok]
            ek = ek[err_ok]
            p_best = p_best[err_ok]
            cost_rank = cost_rank[err_ok]
            E = len(eu)

        cand_n = min(E, max(round_cap * cand_mult, 1024))
        # Strict deterministic tie-breaking by (cost_rank, edge_key)
        order_all = np.lexsort((ek, cost_rank))
        cand = order_all[:cand_n]

        cu, cv, cc, cp, ck = eu[cand], ev[cand], ec[cand], p_best[cand], ek[cand]

        # Enforce manifold link condition BEFORE independent-set selection so invalid
        # edges do not shadow valid neighbor edges.
        if cur_preserve_link:
            au_all = all_e[idx_first, 0]
            av_all = all_e[idx_first, 1]
            is_bnd_v = np.zeros(nV, dtype=bool)
            bnd_e_cur = ecounts == 1
            if np.any(bnd_e_cur):
                is_bnd_v[au_all[bnd_e_cur]] = True
                is_bnd_v[av_all[bnd_e_cur]] = True
            rows = np.concatenate([au_all, av_all])
            cols = np.concatenate([av_all, au_all])
            adj = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(nV, nV))
            common = np.asarray(adj[cu].multiply(adj[cv]).sum(axis=1)).ravel()
            # Boundary edge (cc==1): 1 common neighbor; interior edge (cc==2): 2 common neighbors
            # AND forbid pinching an interior edge whose endpoints are both on the boundary.
            link_ok = (common == cc) & ~((cc == 2) & is_bnd_v[cu] & is_bnd_v[cv])
            if not np.all(link_ok):
                blocked_keys = _add_blocked(blocked_keys, ck[~link_ok])
            cu, cv, cc, cp, ck = cu[link_ok], cv[link_ok], cc[link_ok], cp[link_ok], ck[link_ok]
            if len(cu) == 0:
                if cand_n < E:
                    cand_mult = min(cand_mult * 4, E)
                continue

        # Also avoid collapsing an interior vertex onto a boundary vertex in a way that
        # pulls a boundary edge without penalty; already guarded by boundary quadric.

        # Vertex-disjoint independent set via rank minimum (deterministic, cheapest-first)
        ranks = np.arange(len(cu), dtype=np.int64)
        v_best = np.full(nV, len(cu), dtype=np.int64)
        np.minimum.at(v_best, cu, ranks)
        np.minimum.at(v_best, cv, ranks)
        win = (v_best[cu] == ranks) & (v_best[cv] == ranks)
        if not np.any(win):
            if cand_n < E:
                cand_mult = min(cand_mult * 4, E)
                continue
            stop_reason = "no_independent_edges"
            break

        wi = np.flatnonzero(win)
        if len(wi) > round_cap:
            wi = wi[:round_cap]
        wu, wv, wp, wk = cu[wi], cv[wi], cp[wi], ck[wi]

        # Vectorized normal-flip, duplicate-face (e.g. tetrahedron collapse), and
        # half-edge winding-consistency validation loop (runs until convergence).
        W = len(wu)
        active = np.ones(W, dtype=bool)
        fv0, fv1, fv2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        old_cr = np.cross(fv1 - fv0, fv2 - fv0)
        old_len = np.linalg.norm(old_cr, axis=1)
        sole_flip_mask = np.zeros(W, dtype=bool)

        for _chk in range(W + 1):
            act_idx = np.flatnonzero(active)
            if len(act_idx) == 0:
                break
            remap = np.arange(nV, dtype=np.int64)
            remap[wv[act_idx]] = wu[act_idx]
            V_try = V.copy()
            V_try[wu[act_idx]] = wp[act_idx]
            v_owner = np.full(nV, -1, dtype=np.int64)
            v_owner[wu[act_idx]] = act_idx
            v_owner[wv[act_idx]] = act_idx

            F_try = remap[F]
            o0, o1, o2 = v_owner[F[:, 0]], v_owner[F[:, 1]], v_owner[F[:, 2]]
            touched = (o0 >= 0) | (o1 >= 0) | (o2 >= 0)
            valid_try = (
                (F_try[:, 0] != F_try[:, 1])
                & (F_try[:, 1] != F_try[:, 2])
                & (F_try[:, 2] != F_try[:, 0])
            )
            non_deg = touched & valid_try
            bad_face_mask = np.zeros(len(F), dtype=bool)

            if np.any(non_deg):
                ti = np.flatnonzero(non_deg)
                nf0, nf1, nf2 = V_try[F_try[ti, 0]], V_try[F_try[ti, 1]], V_try[F_try[ti, 2]]
                new_cr = np.cross(nf1 - nf0, nf2 - nf0)
                new_len = np.linalg.norm(new_cr, axis=1)
                dot = np.einsum("ij,ij->i", old_cr[ti], new_cr)
                flipped = (new_len < 1e-16) | (dot <= cur_flip_cos * old_len[ti] * new_len)
                if np.any(flipped):
                    bad_face_mask[ti[flipped]] = True

            # Reject collapses that create duplicate undirected triangles (e.g. collapsing a
            # closed 4-face tetrahedron into a double-sided triangle) or duplicate directed
            # half-edges (winding inconsistency) when the input mesh was free of them.
            if (enforce_no_dup_faces or enforce_winding) and np.any(valid_try):
                vi_try = np.flatnonzero(valid_try)
                Fn = F_try[vi_try]
                if enforce_no_dup_faces and len(Fn) > 1:
                    sf = np.sort(Fn, axis=1)
                    ord_f = np.lexsort((sf[:, 2], sf[:, 1], sf[:, 0]))
                    sf_s = sf[ord_f]
                    dup_adj = np.all(sf_s[1:] == sf_s[:-1], axis=1)
                    if np.any(dup_adj):
                        di = np.flatnonzero(dup_adj)
                        dup_local = np.unique(np.concatenate([ord_f[di], ord_f[di + 1]]))
                        bad_face_mask[vi_try[dup_local]] = True
                if enforce_winding and len(Fn) > 0:
                    he_f = np.concatenate([vi_try, vi_try, vi_try])
                    he_u = np.concatenate([Fn[:, 0], Fn[:, 1], Fn[:, 2]])
                    he_v = np.concatenate([Fn[:, 1], Fn[:, 2], Fn[:, 0]])
                    hk = he_u * nV + he_v
                    ord_h = np.argsort(hk)
                    hk_s = hk[ord_h]
                    dup_h = hk_s[1:] == hk_s[:-1]
                    if np.any(dup_h):
                        hi = np.flatnonzero(dup_h)
                        dup_hf = np.unique(np.concatenate([he_f[ord_h[hi]], he_f[ord_h[hi + 1]]]))
                        bad_face_mask[dup_hf] = True

            if not np.any(bad_face_mask):
                break
            fi = np.flatnonzero(bad_face_mask)
            fo0, fo1, fo2 = o0[fi], o1[fi], o2[fi]
            # Mark sole-owner rejected collapses so we block them until neighborhood changes
            n_own = (fo0 >= 0).astype(np.int8) + (fo1 >= 0).astype(np.int8) + (fo2 >= 0).astype(np.int8)
            sole = n_own == 1
            if np.any(sole):
                so = np.maximum(np.maximum(fo0[sole], fo1[sole]), fo2[sole])
                sole_flip_mask[so] = True
            bad_owners = np.concatenate([fo0, fo1, fo2])
            active[bad_owners[bad_owners >= 0]] = False

        act_idx = np.flatnonzero(active)
        if np.any(sole_flip_mask):
            blocked_keys = _add_blocked(blocked_keys, wk[sole_flip_mask])

        if len(act_idx) == 0:
            # Also block all multi-owner rejected collapses if nothing succeeded at all
            blocked_keys = _add_blocked(blocked_keys, wk[~active])
            if cand_n < E:
                cand_mult = min(cand_mult * 4, E)
            continue

        # Apply accepted collapses
        au_w, av_w, ap_w = wu[act_idx], wv[act_idx], wp[act_idx]
        remap = np.arange(nV, dtype=np.int64)
        remap[av_w] = au_w
        V[au_w] = ap_w
        Q[au_w] = Q[au_w] + Q[av_w]
        W_acc[au_w] = W_acc[au_w] + W_acc[av_w]
        F = remap[F]
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]

        # Unblock any previously blocked edge whose endpoint (or merged vertex) changed
        blocked_cleared_this_cos = False
        if len(blocked_keys) > 0:
            dirty = np.zeros(nV, dtype=bool)
            dirty[au_w] = True
            dirty[av_w] = True
            bu_k = blocked_keys // nV
            bv_k = blocked_keys % nV
            blocked_keys = blocked_keys[~(dirty[bu_k] | dirty[bv_k])]

        if len(act_idx) >= max(4, round_cap // 3):
            cand_mult = 6
        elif cand_n < E:
            cand_mult = min(cand_mult * 2, max(64, E // max(1, round_cap)))

    used_v = np.unique(F)
    inv = np.empty(nV, dtype=np.int64)
    inv[used_v] = np.arange(len(used_v), dtype=np.int64)
    V_out = V[used_v] * scale + center
    F_out = inv[F]
    return V_out, F_out, {
        "iters": n_iters,
        "stop_reason": stop_reason,
        "final_flip_cos": round(cur_flip_cos, 3),
    }


def _decimate_array(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_faces: int,
    backend: str,
    *,
    max_rms_err_m: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if backend == "fast_simplification":
        import fast_simplification  # type: ignore

        vo, fo = fast_simplification.simplify(
            np.ascontiguousarray(vertices, dtype=np.float32),
            np.ascontiguousarray(faces, dtype=np.int32),
            target_count=int(target_faces),
            agg=7,
        )
        return np.asarray(vo, dtype=np.float64), np.asarray(fo, dtype=np.int64), {}
    if backend == "pyfqmr":
        import pyfqmr  # type: ignore

        simp = pyfqmr.Simplify()
        simp.setMesh(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32))
        simp.simplify_mesh(target_count=int(target_faces), aggressiveness=7, preserve_border=True, verbose=0)
        vo, fo, _ = simp.getMesh()
        return np.asarray(vo, dtype=np.float64), np.asarray(fo, dtype=np.int64), {}
    if backend == "open3d":
        import open3d as o3d  # type: ignore

        om = o3d.geometry.TriangleMesh()
        om.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
        om.triangles = o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32))
        om2 = om.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
        return np.asarray(om2.vertices, dtype=np.float64), np.asarray(om2.triangles, dtype=np.int64), {}
    if backend == "pymeshlab":
        import pymeshlab  # type: ignore

        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)))
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=int(target_faces),
            preservenormal=True,
            preserveboundary=True,
            preservetopology=True,
            planarquadric=True,
        )
        cm = ms.current_mesh()
        return np.asarray(cm.vertex_matrix(), dtype=np.float64), np.asarray(cm.face_matrix(), dtype=np.int64), {}
    if backend == "qem_numpy":
        return decimate_qem_numpy(vertices, faces, int(target_faces), max_rms_err_m=float(max_rms_err_m))
    raise ValueError(f"Unknown backend: {backend}")


def _decimate_file_job(args: tuple[str, int, str, float]) -> dict[str, Any]:
    src_path_s, target_faces, backend, max_rms_err_m = args
    src_path = Path(src_path_s)
    t0 = time.perf_counter()
    tm = trimesh.load(str(src_path), force="mesh", process=True)
    if not isinstance(tm, trimesh.Trimesh):
        raise RuntimeError(f"Loaded {src_path} is not a Trimesh: {type(tm).__name__}")
    orig_v = np.asarray(tm.vertices, dtype=np.float64)
    orig_f = np.asarray(tm.faces, dtype=np.int64)
    orig_n = int(len(orig_f))
    if orig_n <= target_faces:
        return {
            "src_path": src_path_s,
            "skipped": True,
            "orig_faces": orig_n,
            "new_faces": orig_n,
            "stl_bytes": None,
            "seconds": round(time.perf_counter() - t0, 4),
            "meta": {"reason": "already_below_target"},
        }
    vo, fo, meta = _decimate_array(orig_v, orig_f, target_faces, backend, max_rms_err_m=max_rms_err_m)
    if len(fo) == 0 or len(fo) >= orig_n:
        return {
            "src_path": src_path_s,
            "skipped": True,
            "orig_faces": orig_n,
            "new_faces": orig_n,
            "stl_bytes": None,
            "seconds": round(time.perf_counter() - t0, 4),
            "meta": {"reason": "no_reduction"},
        }
    tm_out = trimesh.Trimesh(vertices=vo, faces=fo, process=False)
    # Recompute exact outward face normals from preserved winding (do NOT flip winding)
    stl_bytes = tm_out.export(file_type="stl")
    if not isinstance(stl_bytes, (bytes, bytearray)):
        stl_bytes = bytes(stl_bytes)
    bbox_err_mm = float(np.max(np.abs(tm_out.bounds - tm.bounds)) * 1000.0)
    return {
        "src_path": src_path_s,
        "skipped": False,
        "orig_faces": orig_n,
        "new_faces": int(len(fo)),
        "orig_verts": int(len(orig_v)),
        "new_verts": int(len(vo)),
        "orig_watertight": bool(tm.is_watertight),
        "orig_winding_consistent": bool(tm.is_winding_consistent),
        "watertight": bool(tm_out.is_watertight),
        "winding_consistent": bool(tm_out.is_winding_consistent),
        "bbox_err_mm": round(bbox_err_mm, 4),
        "stl_bytes": bytes(stl_bytes),
        "seconds": round(time.perf_counter() - t0, 4),
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# MJCF parsing & safety analysis
# ---------------------------------------------------------------------------

@dataclass
class XmlGeomEntry:
    geom_id: int
    body_name: str | None
    body_has_inertial: bool
    elem: ET.Element
    class_chain: tuple[str, ...]
    mesh_name: str | None
    is_collision: bool
    group: int


def _parse_default_tag_attrs(root: ET.Element, tag: str) -> dict[str, dict[str, str]]:
    """Map default class name -> merged child `tag` default attributes along inheritance."""
    out: dict[str, dict[str, str]] = {}

    def walk(def_el: ET.Element, parent_attrs: dict[str, str]) -> None:
        merged = dict(parent_attrs)
        g = def_el.find(tag)
        if g is not None:
            merged.update(g.attrib)
        cname = def_el.get("class")
        if cname:
            out[cname] = dict(merged)
        else:
            out[""] = dict(merged)
        for ch in def_el.findall("default"):
            walk(ch, merged)

    for top_def in root.findall("default"):
        walk(top_def, {})
    return out


def _parse_default_geom_attrs(root: ET.Element) -> dict[str, dict[str, str]]:
    """Map default class name -> merged geom default attributes along inheritance."""
    return _parse_default_tag_attrs(root, "geom")


def _collect_xml_geoms_mujoco_order(root: ET.Element) -> list[tuple[str | None, bool, ET.Element, tuple[str, ...]]]:
    """Traverse `<worldbody>` in MuJoCo's exact geom-ID order (body-local, then child bodies)."""
    wb_list = root.findall("worldbody")
    if not wb_list:
        raise RuntimeError("Missing <worldbody> in MJCF")

    out: list[tuple[str | None, bool, ET.Element, tuple[str, ...]]] = []

    def collect_direct_geoms(el: ET.Element, bname: str | None, has_ine: bool, active_childclass: str | None) -> None:
        for ch in el:
            if ch.tag == "geom":
                gcls = ch.get("class") or active_childclass
                chain = (gcls,) if gcls else ()
                out.append((bname, has_ine, ch, chain))
            elif ch.tag == "frame":
                cc = ch.get("childclass") or active_childclass
                collect_direct_geoms(ch, bname, has_ine, cc)

    def collect_child_bodies(el: ET.Element, active_childclass: str | None) -> None:
        for ch in el:
            if ch.tag == "body":
                cc = ch.get("childclass") or active_childclass
                has_ine = ch.find("inertial") is not None
                walk_body(ch, ch.get("name"), has_ine, cc)
            elif ch.tag == "frame":
                cc = ch.get("childclass") or active_childclass
                collect_child_bodies(ch, cc)

    def walk_body(el: ET.Element, bname: str | None, has_ine: bool, active_childclass: str | None) -> None:
        collect_direct_geoms(el, bname, has_ine, active_childclass)
        collect_child_bodies(el, active_childclass)

    for wb in wb_list:
        walk_body(wb, "world", True, wb.get("childclass"))
    return out


def _is_zero_str(val: str | None) -> bool:
    if val is None:
        return False
    try:
        return float(val) == 0.0
    except ValueError:
        return False


def _geom_may_affect_inertia(
    entry: XmlGeomEntry,
    default_geom_attrs: dict[str, dict[str, str]],
    inertiafromgeom: str,
    igr_lo: int,
    igr_hi: int,
) -> bool:
    if entry.body_name == "world" and entry.body_has_inertial:
        # Worldbody itself is static
        return False
    if inertiafromgeom == "false":
        return False
    if inertiafromgeom == "auto" and entry.body_has_inertial:
        return False
    if not (igr_lo <= entry.group <= igr_hi):
        return False
    # Check resolved mass / density (MuJoCo: explicit mass takes precedence over density)
    eff: dict[str, str] = {}
    if "" in default_geom_attrs:
        eff.update(default_geom_attrs[""])
    for cls in entry.class_chain:
        if cls in default_geom_attrs:
            eff.update(default_geom_attrs[cls])
    eff.update(entry.elem.attrib)
    if eff.get("mass") is not None:
        return not _is_zero_str(eff.get("mass"))
    if _is_zero_str(eff.get("density")):
        return False
    return True


def _obj_has_texcoords(path: Path) -> bool:
    if path.suffix.lower() != ".obj":
        return False
    try:
        with path.open("rb") as f:
            for line in f:
                if line.startswith(b"vt "):
                    return True
    except OSError:
        return True
    return False


def _resolve_compiler_dirs(root: ET.Element, src_dir: Path) -> dict[str, str]:
    comp = root.find("compiler")
    if comp is None:
        return {
            "assetdir": "",
            "meshdir": "",
            "texturedir": "",
            "strippath": "false",
            "inertiafromgeom": "auto",
            "inertiagrouprange": "0 5",
        }
    assetdir = comp.get("assetdir", "")
    return {
        "assetdir": assetdir,
        "meshdir": comp.get("meshdir", assetdir),
        "texturedir": comp.get("texturedir", assetdir),
        "strippath": comp.get("strippath", "false").lower(),
        "inertiafromgeom": comp.get("inertiafromgeom", "auto").lower(),
        "inertiagrouprange": comp.get("inertiagrouprange", "0 5"),
    }


def _resolve_asset_file(file_attr: str, src_dir: Path, sub_dir: str) -> Path:
    p = Path(file_attr)
    if p.is_absolute():
        return p
    base = (src_dir / sub_dir) if sub_dir else src_dir
    return base / p


def _compiled_mesh_surface_area(m: mj.MjModel, mid: int) -> float:
    """Compute exact scaled surface area (m^2) of compiled MuJoCo mesh `mid`."""
    fadr = int(m.mesh_faceadr[mid])
    fnum = int(m.mesh_facenum[mid])
    vadr = int(m.mesh_vertadr[mid])
    vnum = int(m.mesh_vertnum[mid])
    if fnum <= 0 or vnum <= 0:
        return 0.0
    verts = m.mesh_vert[vadr: vadr + vnum]
    faces = m.mesh_face[fadr: fadr + fnum]
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    return float(0.5 * np.sum(np.linalg.norm(cr, axis=1)))


def _choose_target_counts(
    eligible_faces: dict[str, int],
    eligible_areas: dict[str, float],
    *,
    ratio: float | None,
    target_tris: int | None,
    fixed_vis_tris: int,
    min_target_faces: int,
    budget_mode: str = "area",
    area_power: float = 0.75,
) -> tuple[dict[str, int], float]:
    """Allocate target face count per eligible mesh name.

    - `proportional`: allocates proportionally to original face count.
    - `area` (default): allocates proportionally to `surface_area ** area_power`
      (clamped to `[min(nf, min_target_faces), nf]`) via bisection so total
      triangles match the requested budget without starving large low-density
      links (e.g., arms/torso) in favor of over-tessellated small CAD parts.
    """
    if not eligible_faces:
        return {}, 1.0
    total_elig = sum(eligible_faces.values())
    if ratio is not None:
        total_vis = total_elig + int(fixed_vis_tris)
        budget = max(0, int(round(total_vis * float(ratio))) - int(fixed_vis_tris))
    else:
        assert target_tris is not None
        budget = max(0, int(target_tris) - int(fixed_vis_tris))

    if budget_mode == "proportional":
        weights = {mname: float(nf) for mname, nf in eligible_faces.items()}
    elif budget_mode == "area":
        pos_areas = [a for a in eligible_areas.values() if a > 1e-12]
        fallback_area = float(np.median(pos_areas)) if pos_areas else 1e-4
        weights = {
            mname: (max(eligible_areas.get(mname, 0.0), 1e-8) if eligible_areas.get(mname, 0.0) > 1e-12 else fallback_area) ** float(area_power)
            for mname in eligible_faces
        }
    else:
        raise ValueError(f"Unsupported budget_mode {budget_mode!r}; choose 'area' or 'proportional'")

    min_sum = sum(min(nf, min_target_faces) for nf in eligible_faces.values())
    feasible_budget = min(total_elig, max(min_sum, int(budget)))
    if feasible_budget >= total_elig:
        scale_c = float("inf")
    elif feasible_budget <= min_sum:
        scale_c = 0.0
    else:
        lo = 0.0
        hi = 1.0
        while sum(min(nf, max(min(nf, min_target_faces), int(round(hi * weights[mn])))) for mn, nf in eligible_faces.items()) < feasible_budget:
            hi *= 2.0
            if hi > 1e18:
                break
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            s = sum(
                min(nf, max(min(nf, min_target_faces), int(round(mid * weights[mn]))))
                for mn, nf in eligible_faces.items()
            )
            if s > feasible_budget:
                hi = mid
            else:
                lo = mid
        scale_c = lo

    targets: dict[str, int] = {}
    fracs: dict[str, float] = {}
    lows: dict[str, int] = {mn: min(nf, min_target_faces) for mn, nf in eligible_faces.items()}
    for mname, nf in eligible_faces.items():
        if math.isinf(scale_c):
            targets[mname] = nf
            fracs[mname] = 0.0
        elif scale_c == 0.0:
            targets[mname] = lows[mname]
            fracs[mname] = 0.0
        else:
            raw = scale_c * weights[mname]
            clamped = min(float(nf), max(float(lows[mname]), raw))
            t = int(round(clamped))
            t = max(lows[mname], min(nf, t))
            targets[mname] = t
            fracs[mname] = clamped - math.floor(clamped)

    # Exact deterministic integer remainder distribution so sum(targets) == feasible_budget
    diff = feasible_budget - sum(targets.values())
    if diff > 0:
        inc_order = sorted(eligible_faces.keys(), key=lambda mn: (-fracs[mn], mn))
        while diff > 0:
            progressed = False
            for mn in inc_order:
                if diff == 0:
                    break
                if targets[mn] < eligible_faces[mn]:
                    targets[mn] += 1
                    diff -= 1
                    progressed = True
            if not progressed:
                break
    elif diff < 0:
        dec_order = sorted(eligible_faces.keys(), key=lambda mn: (fracs[mn], mn))
        while diff < 0:
            progressed = False
            for mn in dec_order:
                if diff == 0:
                    break
                if targets[mn] > lows[mn]:
                    targets[mn] -= 1
                    diff += 1
                    progressed = True
            if not progressed:
                break

    eff_ratio = sum(targets.values()) / max(1, total_elig)
    return targets, eff_ratio


def _unique_name(base: str, taken: set[str], suffix: str = "_vis_lod") -> str:
    cand = f"{base}{suffix}"
    idx = 1
    while cand in taken:
        cand = f"{base}{suffix}_{idx}"
        idx += 1
    taken.add(cand)
    return cand


def _place_asset(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


# ---------------------------------------------------------------------------
# Physics parity verification
# ---------------------------------------------------------------------------

def _bytes_equal(a0: np.ndarray, a1: np.ndarray) -> bool:
    """Strict bit-level equality (distinguishes +0.0 vs -0.0 and NaN payloads)."""
    if a0.shape != a1.shape or a0.dtype != a1.dtype:
        return False
    b0 = np.ascontiguousarray(a0).view(np.uint8)
    b1 = np.ascontiguousarray(a1).view(np.uint8)
    return bool(np.array_equal(b0, b1))


def _explicit_pair_geom_ids(m: mj.MjModel) -> set[int]:
    """Geom IDs referenced in explicit `<contact><pair>` entries (can collide even with contype=conaffinity=0)."""
    out: set[int] = set()
    for pi in range(int(m.npair)):
        out.add(int(m.pair_geom1[pi]))
        out.add(int(m.pair_geom2[pi]))
    return out


def _sensor_protected_geom_ids(m: mj.MjModel) -> tuple[set[int], bool]:
    """Geom IDs referenced directly by compiled sensors (plus whether any rangefinder exists)."""
    out: set[int] = set()
    has_rf = False
    for si in range(int(m.nsensor)):
        if int(m.sensor_type[si]) == int(mj.mjtSensor.mjSENS_RANGEFINDER):
            has_rf = True
        if int(m.sensor_objtype[si]) == int(mj.mjtObj.mjOBJ_GEOM) and int(m.sensor_objid[si]) >= 0:
            out.add(int(m.sensor_objid[si]))
        if int(m.sensor_reftype[si]) == int(mj.mjtObj.mjOBJ_GEOM) and int(m.sensor_refid[si]) >= 0:
            out.add(int(m.sensor_refid[si]))
    return out, has_rf


def verify_model_physics_parity(orig_xml: Path, lod_xml: Path) -> dict[str, Any]:
    """Verify bit-level equality across listed physics fields of original and LOD compiled MjModels."""
    m0 = mj.MjModel.from_xml_path(str(orig_xml))
    m1 = mj.MjModel.from_xml_path(str(lod_xml))
    diffs: list[str] = []

    def check_scalar(attr: str, v0: Any, v1: Any) -> None:
        if isinstance(v0, float) and isinstance(v1, float):
            if not _bytes_equal(np.array([v0], dtype=np.float64), np.array([v1], dtype=np.float64)):
                diffs.append(f"{attr}: {v0!r} != {v1!r} (bits differ)")
        elif v0 != v1:
            diffs.append(f"{attr}: {v0!r} != {v1!r}")

    def check_arr(name: str, a0: np.ndarray, a1: np.ndarray) -> None:
        if not _bytes_equal(a0, a1):
            max_abs = None
            if a0.shape == a1.shape and np.issubdtype(a0.dtype, np.number) and a0.size > 0:
                max_abs = float(np.max(np.abs(a0.astype(np.float64) - a1.astype(np.float64))))
            diffs.append(f"{name}: shape {a0.shape} vs {a1.shape}, max_abs_diff={max_abs}")

    for sc in ("nq", "nv", "nu", "na", "nbody", "njnt", "ngeom", "neq", "ntendon", "nexclude", "npair", "nsensor", "nkey"):
        check_scalar(sc, getattr(m0, sc), getattr(m1, sc))
    if hasattr(m0, "nflex"):
        check_scalar("nflex", m0.nflex, m1.nflex)

    for sc in ("timestep", "integrator", "cone", "solver", "iterations", "noslip_iterations", "impratio", "tolerance", "density", "viscosity"):
        if hasattr(m0.opt, sc):
            check_scalar(f"opt.{sc}", getattr(m0.opt, sc), getattr(m1.opt, sc))
    check_arr("opt.gravity", np.asarray(m0.opt.gravity), np.asarray(m1.opt.gravity))
    check_scalar("stat.meanmass", float(m0.stat.meanmass), float(m1.stat.meanmass))
    check_scalar("stat.meaninertia", float(m0.stat.meaninertia), float(m1.stat.meaninertia))

    # Original mesh IDs 0..m0.nmesh-1 must keep identical names
    if m1.nmesh < m0.nmesh:
        diffs.append(f"nmesh shrank: {m0.nmesh} -> {m1.nmesh}")
    else:
        for mid in range(int(m0.nmesh)):
            n0 = mj.mj_id2name(m0, mj.mjtObj.mjOBJ_MESH, mid)
            n1 = mj.mj_id2name(m1, mj.mjtObj.mjOBJ_MESH, mid)
            if n0 != n1:
                diffs.append(f"mesh_id[{mid}] name shifted: {n0!r} -> {n1!r}")
                break

    if diffs:
        return {"model_physics_bit_identical": False, "diffs": diffs}

    for arr_name in (
        "body_mass", "body_inertia", "body_ipos", "body_iquat", "body_subtreemass",
        "body_pos", "body_quat", "body_parentid", "body_invweight0",
        "jnt_type", "jnt_qposadr", "jnt_dofadr", "jnt_bodyid", "jnt_limited",
        "jnt_range", "jnt_axis", "jnt_pos", "jnt_solref", "jnt_solimp", "jnt_stiffness", "jnt_margin",
        "dof_armature", "dof_damping", "dof_frictionloss", "dof_invweight0", "dof_solref", "dof_solimp",
        "actuator_trntype", "actuator_dyntype", "actuator_gaintype", "actuator_biastype",
        "actuator_trnid", "actuator_ctrllimited", "actuator_forcelimited",
        "actuator_ctrlrange", "actuator_forcerange", "actuator_gainprm", "actuator_biasprm",
        "actuator_gear", "actuator_dynprm",
        "qpos0", "qpos_spring",
        "geom_contype", "geom_conaffinity", "geom_type", "geom_bodyid", "geom_condim",
        "geom_priority", "geom_solmix", "geom_solref", "geom_solimp", "geom_friction",
        "geom_margin", "geom_gap", "geom_group", "geom_fluid",
        "exclude_signature", "pair_signature", "pair_dim", "pair_geom1", "pair_geom2",
        "pair_solref", "pair_solimp", "pair_friction", "pair_margin", "pair_gap",
    ):
        if hasattr(m0, arr_name):
            check_arr(arr_name, np.asarray(getattr(m0, arr_name)), np.asarray(getattr(m1, arr_name)))

    if m0.nkey > 0:
        for arr_name in ("key_qpos", "key_qvel", "key_act", "key_mpos", "key_mquat", "key_ctrl"):
            if hasattr(m0, arr_name):
                check_arr(arr_name, np.asarray(getattr(m0, arr_name)), np.asarray(getattr(m1, arr_name)))

    # Collision geoms (mask OR explicit <contact><pair>) + sensor-referenced/fluid geoms
    pair_ids = _explicit_pair_geom_ids(m0)
    sens_ids, _ = _sensor_protected_geom_ids(m0)
    col_mask = (m0.geom_contype != 0) | (m0.geom_conaffinity != 0)
    for gi in pair_ids | sens_ids:
        col_mask[gi] = True
    if hasattr(m0, "geom_fluid") and m0.geom_fluid.shape[1] > 0:
        col_mask |= (m0.geom_fluid[:, 0] != 0)
    col_ids = np.flatnonzero(col_mask)
    for arr_name in ("geom_dataid", "geom_pos", "geom_quat", "geom_size", "geom_rbound", "geom_aabb"):
        a0 = np.asarray(getattr(m0, arr_name))[col_ids]
        a1 = np.asarray(getattr(m1, arr_name))[col_ids]
        check_arr(f"{arr_name}[collision]", a0, a1)

    col_mesh_ids = sorted({
        int(m0.geom_dataid[g]) for g in col_ids
        if m0.geom_type[g] == mj.mjtGeom.mjGEOM_MESH and m0.geom_dataid[g] >= 0
    })
    for mid in col_mesh_ids:
        v0 = m0.mesh_vert[m0.mesh_vertadr[mid]: m0.mesh_vertadr[mid] + m0.mesh_vertnum[mid]]
        v1 = m1.mesh_vert[m1.mesh_vertadr[mid]: m1.mesh_vertadr[mid] + m1.mesh_vertnum[mid]]
        f0 = m0.mesh_face[m0.mesh_faceadr[mid]: m0.mesh_faceadr[mid] + m0.mesh_facenum[mid]]
        f1 = m1.mesh_face[m1.mesh_faceadr[mid]: m1.mesh_faceadr[mid] + m1.mesh_facenum[mid]]
        check_arr(f"mesh_vert[{mid}]", v0, v1)
        check_arr(f"mesh_face[{mid}]", f0, f1)
        check_arr(f"mesh_pos[{mid}]", m0.mesh_pos[mid], m1.mesh_pos[mid])
        check_arr(f"mesh_quat[{mid}]", m0.mesh_quat[mid], m1.mesh_quat[mid])
        ga0 = int(m0.mesh_graphadr[mid])
        ga1 = int(m1.mesh_graphadr[mid])
        if (ga0 >= 0) != (ga1 >= 0):
            diffs.append(f"mesh_graphadr[{mid}]: {ga0} vs {ga1}")
        elif ga0 >= 0:
            # Convex hull graph header: [numvert, numface, ...]
            gn0 = int(m0.mesh_graph[ga0])
            gf0 = int(m0.mesh_graph[ga0 + 1])
            gn1 = int(m1.mesh_graph[ga1])
            gf1 = int(m1.mesh_graph[ga1 + 1])
            if (gn0, gf0) != (gn1, gf1):
                diffs.append(f"mesh_graph[{mid}] header: {(gn0, gf0)} vs {(gn1, gf1)}")
            else:
                g0_sz = 2 + 3 * gn0 + 6 * gf0
                check_arr(f"mesh_graph[{mid}]", m0.mesh_graph[ga0: ga0 + g0_sz], m1.mesh_graph[ga1: ga1 + g0_sz])

    return {
        "model_physics_bit_identical": len(diffs) == 0,
        "collision_geom_count": int(len(col_ids)),
        "collision_mesh_count": int(len(col_mesh_ids)),
        "nmesh_orig": int(m0.nmesh),
        "nmesh_lod": int(m1.nmesh),
        "diffs": diffs[:50],
        "diff_count": len(diffs),
    }


def verify_rollout_parity(
    orig_xml: Path,
    lod_xml: Path,
    ctrl_npz: Path,
    *,
    keyframe: str = "stand",
    settle_seconds: float = 3.0,
) -> dict[str, Any]:
    """Run full ctrl.npz + settle rollout on both models and check bit-level parity of listed state fields."""
    if settle_seconds < 0.0 or not math.isfinite(settle_seconds):
        raise ValueError(f"settle_seconds must be finite and >= 0, got {settle_seconds}")
    m0 = mj.MjModel.from_xml_path(str(orig_xml))
    m1 = mj.MjModel.from_xml_path(str(lod_xml))
    d0 = mj.MjData(m0)
    d1 = mj.MjData(m1)

    for label_xml, m, d in ((orig_xml, m0, d0), (lod_xml, m1, d1)):
        if keyframe and keyframe.lower() != "none":
            kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
            if kid < 0:
                raise ValueError(f"Keyframe {keyframe!r} not found in {label_xml}")
            mj.mj_resetDataKeyframe(m, d, kid)
        else:
            mj.mj_resetData(m, d)
        mj.mj_forward(m, d)

    ctrl_path = ctrl_npz.resolve(strict=True)
    ctrl_sha = sha256_file(ctrl_path)
    npz = np.load(str(ctrl_path))
    ctrl_seq = np.asarray(npz["ctrl"], dtype=np.float64)
    if ctrl_seq.ndim != 2 or len(ctrl_seq) == 0 or ctrl_seq.shape[1] != m0.nu:
        raise ValueError(f"ctrl shape {ctrl_seq.shape} incompatible with m.nu={m0.nu} (or empty)")
    if not np.all(np.isfinite(ctrl_seq)):
        raise ValueError(f"ctrl.npz contains non-finite values: {ctrl_path}")

    dt = float(m0.opt.timestep)
    settle_steps = int(round(settle_seconds / dt))
    total_steps = len(ctrl_seq) + settle_steps
    last_ctrl = ctrl_seq[-1].copy()

    max_dqpos = 0.0
    max_dqvel = 0.0
    max_pen0 = 0.0
    max_pen1 = 0.0
    max_dncon = 0
    qpos_bit_eq = _bytes_equal(d0.qpos, d1.qpos)
    qvel_bit_eq = _bytes_equal(d0.qvel, d1.qvel)
    aux_bit_eq = True
    contact_bit_eq = True
    nan_detected = False
    steps_executed = 0
    t0 = time.perf_counter()

    for step in range(total_steps):
        u = ctrl_seq[step] if step < len(ctrl_seq) else last_ctrl
        d0.ctrl[:] = u
        d1.ctrl[:] = u
        mj.mj_step(m0, d0)
        mj.mj_step(m1, d1)
        steps_executed = step + 1

        if not (
            np.all(np.isfinite(d0.qpos)) and np.all(np.isfinite(d1.qpos))
            and np.all(np.isfinite(d0.qvel)) and np.all(np.isfinite(d1.qvel))
        ):
            nan_detected = True
            qpos_bit_eq = False
            qvel_bit_eq = False
            break
        if not _bytes_equal(d0.qpos, d1.qpos):
            qpos_bit_eq = False
            dq = float(np.max(np.abs(d0.qpos - d1.qpos)))
            if dq > max_dqpos:
                max_dqpos = dq
        if not _bytes_equal(d0.qvel, d1.qvel):
            qvel_bit_eq = False
            dv = float(np.max(np.abs(d0.qvel - d1.qvel)))
            if dv > max_dqvel:
                max_dqvel = dv
        if not _bytes_equal(np.array([d0.time], dtype=np.float64), np.array([d1.time], dtype=np.float64)) or not _bytes_equal(d0.warning.number, d1.warning.number):
            aux_bit_eq = False
        if m0.na > 0 and not _bytes_equal(d0.act, d1.act):
            aux_bit_eq = False
        if m0.nmocap > 0 and not (_bytes_equal(d0.mocap_pos, d1.mocap_pos) and _bytes_equal(d0.mocap_quat, d1.mocap_quat)):
            aux_bit_eq = False
        dn = abs(int(d0.ncon) - int(d1.ncon))
        if dn > max_dncon:
            max_dncon = dn
        if dn != 0 or (
            d0.ncon > 0
            and not (
                _bytes_equal(d0.contact.dist[: d0.ncon], d1.contact.dist[: d1.ncon])
                and _bytes_equal(d0.contact.geom[: d0.ncon], d1.contact.geom[: d1.ncon])
                and _bytes_equal(d0.contact.pos[: d0.ncon], d1.contact.pos[: d1.ncon])
            )
        ):
            contact_bit_eq = False
        if d0.ncon > 0:
            p0 = float(max(0.0, -float(np.min(d0.contact.dist[: d0.ncon]))))
            if p0 > max_pen0:
                max_pen0 = p0
        if d1.ncon > 0:
            p1 = float(max(0.0, -float(np.min(d1.contact.dist[: d1.ncon]))))
            if p1 > max_pen1:
                max_pen1 = p1

    pen_bit_eq = (max_pen0 == max_pen1) and (max_dncon == 0) and contact_bit_eq
    bit_identical = bool(
        qpos_bit_eq and qvel_bit_eq and aux_bit_eq and pen_bit_eq
        and not nan_detected and steps_executed == total_steps
    )
    return {
        "PHYSICS_BIT_IDENTICAL": bit_identical,
        "parity_scope": "open_loop_ctrl_replay_bytes_eq(qpos,qvel,time,act,mocap,warning,ncon,contact.dist/geom/pos)",
        "ctrl_sha256": ctrl_sha,
        "dt": dt,
        "keyframe": keyframe,
        "nan_detected": bool(nan_detected),
        "action_steps": int(len(ctrl_seq)),
        "settle_steps": int(settle_steps),
        "total_steps": int(total_steps),
        "steps_executed": int(steps_executed),
        "max_abs_dqpos": float(max_dqpos),
        "max_abs_dqvel": float(max_dqvel),
        "max_abs_dncon": int(max_dncon),
        "max_pen_orig_mm": float(max_pen0 * 1000.0),
        "max_pen_lod_mm": float(max_pen1 * 1000.0),
        "max_pen_bit_identical": bool(pen_bit_eq),
        "contact_dist_bit_identical": bool(contact_bit_eq),
        "aux_state_bit_identical": bool(aux_bit_eq),
        "rollout_seconds": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_visual_lod(
    scene_xml: Path,
    out_dir: Path,
    *,
    ratio: float | None = None,
    target_tris: int | None = None,
    min_faces: int = 800,
    min_target_faces: int = 600,
    budget_mode: str = "area",
    area_power: float = 0.75,
    max_rms_err_mm: float = 1.0,
    backend: str = "auto",
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS,
    allow_textured: bool = False,
    asset_mode: str = "copy",
    workers: int = 1,
    overwrite: bool = False,
    write_sha256sums: bool = True,
    verify_model_parity: bool = True,
    ctrl_npz: Path | None = None,
    keyframe: str = "stand",
    settle_seconds: float = 3.0,
    report_json: Path | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    src_xml = scene_xml.resolve(strict=True)
    src_dir = src_xml.parent
    out_dir = out_dir.resolve()

    if out_dir == src_dir or out_dir.is_relative_to(src_dir) or src_dir.is_relative_to(out_dir):
        raise ValueError(
            f"Refusing to write LOD scene overlapping source directory: out_dir={out_dir}, src_dir={src_dir}"
        )
    if out_dir.name == "frozen" or "frozen" in out_dir.parts[-1:]:
        raise ValueError(f"Refusing to write LOD scene to a directory named 'frozen': {out_dir}")
    if ratio is None and target_tris is None:
        ratio = 0.10
    if ratio is not None and target_tris is not None:
        raise ValueError("Specify only one of --ratio or --target-tris")
    if ratio is not None and not (0.0 < ratio < 1.0):
        raise ValueError(f"--ratio must be in (0, 1), got {ratio}")
    if asset_mode not in ("copy", "symlink", "keep_external"):
        raise ValueError(f"Unsupported asset_mode {asset_mode!r}")

    chosen_backend = resolve_backend(backend)
    avail_backends = detect_available_backends()

    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists (pass --overwrite): {out_dir}")
    if max_rms_err_mm < 0.0 or not math.isfinite(max_rms_err_mm):
        raise ValueError(f"--max-rms-err-mm must be finite and >= 0, got {max_rms_err_mm}")
    if min_faces < 0 or min_target_faces < 4:
        raise ValueError(f"Invalid min_faces={min_faces} or min_target_faces={min_target_faces} (must be >= 4)")
    if ctrl_npz is not None:
        if settle_seconds < 0.0 or not math.isfinite(settle_seconds):
            raise ValueError(f"settle_seconds must be finite and >= 0, got {settle_seconds}")
        ctrl_npz = ctrl_npz.resolve(strict=True)
    if report_json is not None:
        rep_raw = Path(os.path.normpath(os.path.abspath(str(report_json))))
        if rep_raw.is_symlink():
            raise ValueError(f"Refusing to write report_json through symlink: {rep_raw}")
        rep_alias = rep_raw.parent.resolve(strict=False) / rep_raw.name
        if rep_alias.is_symlink():
            raise ValueError(f"Refusing to write report_json through symlink: {rep_alias}")
        rep_norm = rep_alias.resolve(strict=False)
        for cand_r in (rep_raw, rep_alias, rep_norm):
            if cand_r == src_xml or cand_r.is_relative_to(src_dir):
                raise ValueError(f"Refusing to write report_json inside source directory: {cand_r}")
            if cand_r in (out_dir / src_xml.name, out_dir / "SHA256SUMS"):
                raise ValueError(f"Refusing to write report_json over reserved output artifact: {cand_r}")

    tree = ET.parse(src_xml)
    root = tree.getroot()
    if root.tag != "mujoco":
        raise RuntimeError(f"Expected <mujoco> root tag, got <{root.tag}>")

    # Guard against structural MJCF tags that break 1-to-1 XML-to-MjModel geom indexing
    for bad_tag in ("include", "attach", "replicate", "model"):
        if root.find(f".//{bad_tag}") is not None:
            raise RuntimeError(
                f"Unsupported <{bad_tag}> directive in {src_xml}; flatten/freeze MJCF before running visual_mesh_lod."
            )

    comp_info = _resolve_compiler_dirs(root, src_dir)
    if comp_info["strippath"] == "true":
        raise RuntimeError(
            f"Unsupported compiler strippath='true' in {src_xml}; resolve/freeze asset paths before running visual_mesh_lod."
        )
    if comp_info["meshdir"] and Path(comp_info["meshdir"]).is_absolute():
        raise RuntimeError(
            f"Unsupported absolute compiler meshdir={comp_info['meshdir']!r} in {src_xml}; use relative meshdir or explicit file paths."
        )
    # Verify relative meshdir / texturedir / assetdir do not escape out_dir (prevents '../frozen/assets' traversal)
    for dkey in ("assetdir", "meshdir", "texturedir"):
        dval = comp_info[dkey]
        if dval and not Path(dval).is_absolute():
            cand_d = (out_dir / dval).resolve()
            if not cand_d.is_relative_to(out_dir) or cand_d.is_relative_to(src_dir):
                raise ValueError(f"Refusing compiler {dkey}={dval!r} escaping output directory: {cand_d}")
    igr_parts = comp_info["inertiagrouprange"].split()
    igr_lo, igr_hi = (int(igr_parts[0]), int(igr_parts[1])) if len(igr_parts) == 2 else (0, 5)
    default_geom_attrs = _parse_default_geom_attrs(root)
    default_mesh_attrs = _parse_default_tag_attrs(root, "mesh")

    # Compile source MJCF
    m = mj.MjModel.from_xml_path(str(src_xml))
    raw_xml_geoms = _collect_xml_geoms_mujoco_order(root)
    if len(raw_xml_geoms) != m.ngeom:
        raise RuntimeError(
            f"XML geom count ({len(raw_xml_geoms)}) != compiled MjModel.ngeom ({m.ngeom}); aborting for safety."
        )

    explicit_pair_geoms = _explicit_pair_geom_ids(m)
    sensor_protected_geoms, has_rangefinder = _sensor_protected_geom_ids(m)
    fluid_protected_geoms: set[int] = set()
    if hasattr(m, "geom_fluid") and m.geom_fluid.shape[1] > 0:
        fluid_protected_geoms = set(int(g) for g in np.flatnonzero(m.geom_fluid[:, 0] != 0))

    geom_entries: list[XmlGeomEntry] = []
    for gi, (bname, has_ine, ge, chain) in enumerate(raw_xml_geoms):
        mbn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gi]))
        mgn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi)
        mmn = (
            mj.mj_id2name(m, mj.mjtObj.mjOBJ_MESH, int(m.geom_dataid[gi]))
            if m.geom_type[gi] == mj.mjtGeom.mjGEOM_MESH and m.geom_dataid[gi] >= 0
            else None
        )
        if bname != mbn or ge.get("name") != mgn:
            raise RuntimeError(
                f"Geom index mismatch at gi={gi}: xml=({bname}, {ge.get('name')}) vs mj=({mbn}, {mgn})"
            )
        if ge.get("mesh") is not None and ge.get("mesh") != mmn:
            raise RuntimeError(
                f"Geom mesh mismatch at gi={gi}: xml={ge.get('mesh')!r} vs mj={mmn!r}"
            )
        is_col = bool(
            int(m.geom_contype[gi]) != 0
            or int(m.geom_conaffinity[gi]) != 0
            or (gi in explicit_pair_geoms)
        )
        geom_entries.append(
            XmlGeomEntry(
                geom_id=gi,
                body_name=bname,
                body_has_inertial=has_ine,
                elem=ge,
                class_chain=chain,
                mesh_name=mmn,
                is_collision=is_col,
                group=int(m.geom_group[gi]),
            )
        )

    # Catalog XML <mesh> elements
    mesh_elems: dict[str, ET.Element] = {}
    asset_el = root.find("asset")
    if asset_el is not None:
        for me in asset_el.findall("mesh"):
            f_attr = me.get("file", "")
            mname = me.get("name") or (Path(f_attr).stem if f_attr else "")
            if mname:
                mesh_elems[mname] = me
    all_asset_mesh_names = set(mesh_elems.keys())

    # Detect non-geom mesh references (flexcomp, skin, contact, sensor, equality, etc.)
    non_geom_mesh_refs: set[str] = set()
    for el in root.iter():
        if el.tag in ("mesh", "geom"):
            continue
        for k, v in el.attrib.items():
            if v in all_asset_mesh_names and ("mesh" in k or k in ("file", "objname", "name1", "name2")):
                non_geom_mesh_refs.add(v)

    # Partition geom users per mesh
    mesh_col_geoms: dict[str, list[XmlGeomEntry]] = {}
    mesh_vis_elig_geoms: dict[str, list[XmlGeomEntry]] = {}
    mesh_vis_inertia_skip: dict[str, list[XmlGeomEntry]] = {}
    mesh_vis_sensor_skip: dict[str, list[XmlGeomEntry]] = {}
    for ge_entry in geom_entries:
        if ge_entry.mesh_name is None:
            continue
        mn = ge_entry.mesh_name
        if ge_entry.is_collision:
            mesh_col_geoms.setdefault(mn, []).append(ge_entry)
        elif ge_entry.geom_id in sensor_protected_geoms or ge_entry.geom_id in fluid_protected_geoms:
            mesh_vis_sensor_skip.setdefault(mn, []).append(ge_entry)
        else:
            if _geom_may_affect_inertia(
                ge_entry, default_geom_attrs, comp_info["inertiafromgeom"], igr_lo, igr_hi
            ):
                mesh_vis_inertia_skip.setdefault(mn, []).append(ge_entry)
            else:
                mesh_vis_elig_geoms.setdefault(mn, []).append(ge_entry)

    # Decide which meshes are eligible for visual decimation
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    eligible_faces: dict[str, int] = {}
    eligible_areas: dict[str, float] = {}
    eligible_src_path: dict[str, Path] = {}
    skip_reasons: dict[str, str] = {}
    fixed_vis_tris = 0

    for mname, vis_list in mesh_vis_elig_geoms.items():
        mid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_MESH, mname)
        nf = int(m.mesh_facenum[mid]) if mid >= 0 else 0
        me = mesh_elems.get(mname)
        if me is None:
            skip_reasons[mname] = "missing_xml_mesh"
            fixed_vis_tris += nf
            continue
        f_attr = me.get("file")
        if not f_attr:
            skip_reasons[mname] = "inline_vertex_mesh"
            fixed_vis_tris += nf
            continue
        resolved = _resolve_asset_file(f_attr, src_dir, comp_info["meshdir"]).resolve()
        if not resolved.is_file():
            skip_reasons[mname] = "missing_file"
            fixed_vis_tris += nf
            continue
        if resolved.suffix.lower() not in ext_set:
            skip_reasons[mname] = f"unsupported_ext:{resolved.suffix.lower()}"
            fixed_vis_tris += nf
            continue
        if not allow_textured and ((mid >= 0 and int(m.mesh_texcoordnum[mid]) > 0) or _obj_has_texcoords(resolved)):
            skip_reasons[mname] = "has_texcoords"
            fixed_vis_tris += nf
            continue
        if nf <= min_faces:
            skip_reasons[mname] = "below_min_faces"
            fixed_vis_tris += nf
            continue
        eligible_faces[mname] = nf
        eligible_areas[mname] = _compiled_mesh_surface_area(m, mid) if mid >= 0 else 0.0
        eligible_src_path[mname] = resolved

    # Also account for original meshes kept alive by protected visual geoms (even if also eligible via another geom)
    protected_vis_meshes = set(mesh_vis_inertia_skip.keys()) | set(mesh_vis_sensor_skip.keys())
    for mname in protected_vis_meshes:
        mid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_MESH, mname)
        nf = int(m.mesh_facenum[mid]) if mid >= 0 else 0
        if mname not in mesh_vis_elig_geoms:
            fixed_vis_tris += nf
            skip_reasons[mname] = (
                "sensor_or_fluid_protected_visual_geom"
                if mname in mesh_vis_sensor_skip
                else "inertia_contributing_visual_geom"
            )
        elif mname in eligible_faces:
            # Original mesh will remain as a unique visual mesh alongside its cloned _vis_lod
            fixed_vis_tris += nf

    targets, eff_ratio = _choose_target_counts(
        eligible_faces,
        eligible_areas,
        ratio=ratio,
        target_tris=target_tris,
        fixed_vis_tris=fixed_vis_tris,
        min_target_faces=min_target_faces,
        budget_mode=budget_mode,
        area_power=area_power,
    )

    # Deduplicate decimation jobs by (resolved_file_sha256, target_faces)
    file_hash_cache: dict[Path, str] = {}
    unique_jobs: dict[tuple[str, int, float], tuple[str, int, str, float]] = {}
    mesh_job_key: dict[str, tuple[str, int, float]] = {}
    for mname, tgt in sorted(targets.items()):
        sp_path = eligible_src_path[mname]
        if tgt >= eligible_faces[mname]:
            skip_reasons[mname] = "target_ge_orig"
            continue
        fh = file_hash_cache.get(sp_path)
        if fh is None:
            fh = sha256_file(sp_path)
            file_hash_cache[sp_path] = fh
        # Convert world-space max_rms_err_mm into local mesh units using resolved (default + explicit) scale
        eff_mesh: dict[str, str] = {}
        if "" in default_mesh_attrs:
            eff_mesh.update(default_mesh_attrs[""])
        mcls = mesh_elems[mname].get("class")
        if mcls and mcls in default_mesh_attrs:
            eff_mesh.update(default_mesh_attrs[mcls])
        eff_mesh.update(mesh_elems[mname].attrib)
        me_sc = eff_mesh.get("scale")
        max_sc = 1.0
        if me_sc:
            vals = [abs(float(x)) for x in me_sc.split()]
            if vals and max(vals) > 1e-12:
                max_sc = max(vals)
        local_err_m = max(1e-15, (float(max_rms_err_mm) * 0.001) / max_sc) if max_rms_err_mm > 0.0 else 0.0
        jk = (fh, int(tgt), local_err_m)
        mesh_job_key[mname] = jk
        if jk not in unique_jobs:
            unique_jobs[jk] = (str(sp_path), int(tgt), chosen_backend, local_err_m)

    # Run decimation jobs (up to `workers` processes)
    job_results: dict[tuple[str, int, float], dict[str, Any]] = {}
    t_dec0 = time.perf_counter()
    if unique_jobs:
        ordered_keys = sorted(unique_jobs.keys())
        ordered_args = [unique_jobs[k] for k in ordered_keys]
        if workers <= 1 or len(ordered_args) == 1:
            for k, a in zip(ordered_keys, ordered_args):
                job_results[k] = _decimate_file_job(a)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers)) as ex:
                for k, res in zip(ordered_keys, ex.map(_decimate_file_job, ordered_args)):
                    job_results[k] = res
    decimate_wall_s = round(time.perf_counter() - t_dec0, 3)

    # Prepare transactional staging directory; swap into out_dir only after parity verification passes
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.tmp_", dir=str(out_dir.parent))).resolve()
    try:
        mesh_subdir = comp_info["meshdir"]
        if mesh_subdir:
            lod_mesh_dir = (stage_dir / mesh_subdir).resolve()
            lod_rel_prefix = ""
        else:
            lod_mesh_dir = (stage_dir / "assets").resolve()
            lod_rel_prefix = "assets/"
        if not lod_mesh_dir.is_relative_to(stage_dir) or lod_mesh_dir.is_relative_to(src_dir):
            raise ValueError(f"Refusing LOD mesh output path outside staging directory: {lod_mesh_dir}")
        lod_mesh_dir.mkdir(parents=True, exist_ok=True)

        # Copy/link existing referenced asset files (mesh, texture incl. 6-face cube/skybox, hfield, skin)
        tex_file_attrs = ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")

        # Helper that checks containment WITHOUT dereferencing an already-created leaf symlink
        # and prevents source assets from colliding with reserved generated output relative paths
        # (including custom report_json nested inside out_dir subdirectories).
        reserved_relpaths: set[str] = {src_xml.name, "SHA256SUMS", "lod_report.json"}
        if report_json is not None:
            rep_raw_in = Path(os.path.normpath(os.path.abspath(str(report_json))))
            rep_alias_in = rep_raw_in.parent.resolve(strict=False) / rep_raw_in.name
            rep_norm_in = rep_alias_in.resolve(strict=False)
            for cand_rep in (rep_raw_in, rep_alias_in, rep_norm_in):
                if cand_rep.is_relative_to(out_dir):
                    reserved_relpaths.add(cand_rep.relative_to(out_dir).as_posix())

        def _checked_stage_path(raw_path: Path, label: str, *, allow_reserved: bool = False) -> Path:
            norm = Path(os.path.normpath(str(raw_path)))
            if not norm.is_relative_to(stage_dir) or norm.is_relative_to(src_dir):
                raise ValueError(f"Refusing {label} escaping output dir: {norm}")
            rel_posix = norm.relative_to(stage_dir).as_posix()
            if not allow_reserved and rel_posix in reserved_relpaths:
                raise ValueError(f"Refusing {label} colliding with reserved output path: {rel_posix!r}")
            return norm

        def _assert_safe_generated_write(path: Path) -> None:
            if path.is_symlink() or path.exists():
                raise ValueError(f"Refusing to overwrite existing file/symlink at generated output path: {path}")

        external_src_files: set[Path] = {src_xml}

        def _materialize_existing_assets() -> None:
            for el in root.iter():
                if el.tag not in ("mesh", "texture", "hfield", "skin"):
                    continue
                attrs = tex_file_attrs if el.tag == "texture" else ("file",)
                sub = comp_info["texturedir"] if el.tag == "texture" else comp_info["meshdir"]
                for attr_name in attrs:
                    f_attr = el.get(attr_name)
                    if not f_attr:
                        continue
                    if Path(f_attr).is_absolute():
                        src_p = Path(f_attr).resolve()
                        if src_p.is_file():
                            external_src_files.add(src_p)
                        if asset_mode == "keep_external":
                            continue
                        if not src_p.is_file():
                            continue
                        fh = file_hash_cache.get(src_p)
                        if fh is None:
                            fh = sha256_file(src_p)
                            file_hash_cache[src_p] = fh
                        dst_rel = f"assets/{fh}{src_p.suffix.lower()}"
                        dst_p = _checked_stage_path(stage_dir / dst_rel, f"asset {f_attr!r}")
                        _place_asset(src_p, dst_p, asset_mode)
                        if not sub:
                            el.set(attr_name, dst_rel)
                        else:
                            rel_from_sub = Path(os.path.relpath(dst_p, (stage_dir / sub).resolve())).as_posix()
                            el.set(attr_name, rel_from_sub)
                    else:
                        src_p = _resolve_asset_file(f_attr, src_dir, sub)
                        if src_p.is_file():
                            external_src_files.add(src_p.resolve())
                        dst_p = _checked_stage_path(_resolve_asset_file(f_attr, stage_dir, sub), f"relative asset path {f_attr!r}")
                        if src_p.is_file():
                            _place_asset(src_p, dst_p, asset_mode)

            # Also copy any auxiliary license files at src_dir top level
            for lic in src_dir.glob("*LICENSE*"):
                if lic.is_file() and lic.name not in reserved_relpaths:
                    _place_asset(lic, stage_dir / lic.name, "copy")

        _materialize_existing_assets()

        if report_json is not None:
            rep_res = report_json.resolve()
            if rep_res in external_src_files:
                raise ValueError(f"Refusing to overwrite external referenced source asset with report_json: {rep_res}")

        # Apply decimated meshes to XML (append cloned shared meshes at END of <asset>)
        if asset_el is None and mesh_job_key:
            asset_el = ET.Element("asset")
            root.append(asset_el)

        taken_mesh_names = set(all_asset_mesh_names)
        clones_to_append: list[ET.Element] = []
        mesh_report: list[dict[str, Any]] = []
        written_lod_files: dict[str, str] = {}
        n_cloned = 0
        n_replaced_vis_only = 0
        n_geoms_updated = 0

        for mname in sorted(mesh_job_key.keys()):
            jk = mesh_job_key[mname]
            res = job_results[jk]
            if res["skipped"] or res["stl_bytes"] is None:
                skip_reasons[mname] = res["meta"].get("reason", "skipped")
                continue
            stl_bytes: bytes = res["stl_bytes"]
            lod_hash = sha256_bytes(stl_bytes)
            lod_fname = f"lod_{lod_hash[:24]}.stl"
            if lod_fname not in written_lod_files:
                dst_lod = _checked_stage_path(lod_mesh_dir / lod_fname, f"LOD file {lod_fname!r}", allow_reserved=False)
                _assert_safe_generated_write(dst_lod)
                dst_lod.write_bytes(stl_bytes)
                written_lod_files[lod_fname] = lod_hash
            lod_file_attr = f"{lod_rel_prefix}{lod_fname}"

            orig_me = mesh_elems[mname]
            # Check inherited content_type from <default><mesh> so switching to .stl cannot inherit e.g. model/obj
            inh_ct = ""
            if "" in default_mesh_attrs and default_mesh_attrs[""].get("content_type"):
                inh_ct = default_mesh_attrs[""]["content_type"]
            orig_cls = orig_me.get("class")
            if orig_cls and orig_cls in default_mesh_attrs and default_mesh_attrs[orig_cls].get("content_type"):
                inh_ct = default_mesh_attrs[orig_cls]["content_type"]
            needs_stl_ct = bool(inh_ct and inh_ct.lower() not in ("model/stl", "model/vnd.stl"))

            is_shared = (
                bool(mesh_col_geoms.get(mname))
                or bool(mesh_vis_inertia_skip.get(mname))
                or bool(mesh_vis_sensor_skip.get(mname))
                or (mname in non_geom_mesh_refs)
            )
            vis_list = mesh_vis_elig_geoms[mname]

            if is_shared:
                new_mname = _unique_name(mname, taken_mesh_names, suffix="_vis_lod")
                clone_me = copy.deepcopy(orig_me)
                clone_me.set("name", new_mname)
                clone_me.set("file", lod_file_attr)
                if needs_stl_ct:
                    clone_me.set("content_type", "model/stl")
                else:
                    clone_me.attrib.pop("content_type", None)
                clone_me.attrib.pop("vertex", None)
                clone_me.attrib.pop("face", None)
                clone_me.attrib.pop("texcoord", None)
                clones_to_append.append(clone_me)
                for ge_entry in vis_list:
                    ge_entry.elem.set("mesh", new_mname)
                    n_geoms_updated += 1
                action = "cloned_vis_lod"
                n_cloned += 1
            else:
                # Visual-only mesh with no collision / inertia-skipped / sensor-protected / non-geom users
                orig_me.set("name", mname)
                orig_me.set("file", lod_file_attr)
                if needs_stl_ct:
                    orig_me.set("content_type", "model/stl")
                else:
                    orig_me.attrib.pop("content_type", None)
                new_mname = mname
                action = "replaced_vis_only"
                n_replaced_vis_only += 1
                n_geoms_updated += len(vis_list)

            meta = res.get("meta") or {}
            mesh_report.append({
                "mesh": mname,
                "lod_mesh": new_mname,
                "action": action,
                "is_shared_with_collision": bool(mesh_col_geoms.get(mname)),
                "vis_geom_count": len(vis_list),
                "col_geom_count": len(mesh_col_geoms.get(mname, [])),
                "orig_faces": int(res["orig_faces"]),
                "target_faces": int(targets[mname]),
                "new_faces": int(res["new_faces"]),
                "ratio": round(res["new_faces"] / max(1, res["orig_faces"]), 4),
                "bbox_err_mm": res["bbox_err_mm"],
                "orig_watertight": res.get("orig_watertight"),
                "orig_winding_consistent": res.get("orig_winding_consistent"),
                "watertight": res["watertight"],
                "winding_consistent": res["winding_consistent"],
                "stop_reason": meta.get("stop_reason"),
                "iters": meta.get("iters"),
                "final_flip_cos": meta.get("final_flip_cos"),
                "seconds": res["seconds"],
                "lod_file": lod_file_attr,
            })

        if asset_el is not None:
            for cl in clones_to_append:
                asset_el.append(cl)

        stage_xml = stage_dir / src_xml.name
        _assert_safe_generated_write(stage_xml)
        tree.write(stage_xml, encoding="utf-8")

        # Compute exact visual triangle counts (unique & rendered instances) before and after
        m_lod = mj.MjModel.from_xml_path(str(stage_xml))

        def _vis_tri_stats(mm: mj.MjModel) -> dict[str, int]:
            uniq_vis_ids: set[int] = set()
            rend_vis_tris = 0
            rend_vis_grp012_tris = 0
            p_ids = _explicit_pair_geom_ids(mm)
            for g in range(mm.ngeom):
                if mm.geom_type[g] != mj.mjtGeom.mjGEOM_MESH or mm.geom_dataid[g] < 0:
                    continue
                mid = int(mm.geom_dataid[g])
                nf = int(mm.mesh_facenum[mid])
                if mm.geom_contype[g] == 0 and mm.geom_conaffinity[g] == 0 and g not in p_ids:
                    uniq_vis_ids.add(mid)
                    rend_vis_tris += nf
                    if mm.geom_group[g] in (0, 1, 2):
                        rend_vis_grp012_tris += nf
            return {
                "total_asset_tris": int(mm.mesh_facenum.sum()),
                "unique_visual_tris": int(sum(int(mm.mesh_facenum[i]) for i in uniq_vis_ids)),
                "rendered_visual_tris": int(rend_vis_tris),
                "rendered_visual_grp012_tris": int(rend_vis_grp012_tris),
            }

        stats_before = _vis_tri_stats(m)
        stats_after = _vis_tri_stats(m_lod)

        parity = verify_model_physics_parity(src_xml, stage_xml) if verify_model_parity else None
        if verify_model_parity and parity is not None and not parity["model_physics_bit_identical"]:
            raise RuntimeError(
                f"LOD model failed bit-identical physics parity check! diffs={parity['diffs'][:10]}"
            )

        sha_info: dict[str, Any] | None = None
        if write_sha256sums:
            lines: list[str] = []
            for p in sorted(stage_dir.rglob("*")):
                if p.is_file() and p.name != "SHA256SUMS" and p.name != "lod_report.json":
                    rel = p.relative_to(stage_dir).as_posix()
                    lines.append(f"{sha256_file(p)}  {rel}")
            sums_path = stage_dir / "SHA256SUMS"
            _assert_safe_generated_write(sums_path)
            sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            sha_info = {"path": str(out_dir / "SHA256SUMS"), "file_count": len(lines), "sha256": sha256_file(sums_path)}

        # Run optional rollout parity inside staging BEFORE promoting out_dir or deleting backup
        rollout_parity: dict[str, Any] | None = None
        if ctrl_npz is not None:
            rollout_parity = verify_rollout_parity(
                src_xml,
                stage_xml,
                ctrl_npz,
                keyframe=keyframe,
                settle_seconds=settle_seconds,
            )
            if not rollout_parity["PHYSICS_BIT_IDENTICAL"]:
                raise RuntimeError(
                    f"LOD model failed rollout parity in staging; refusing to publish {out_dir}. "
                    f"max_abs_dqpos={rollout_parity['max_abs_dqpos']}, max_abs_dqvel={rollout_parity['max_abs_dqvel']}"
                )

        # Atomically promote staging dir to out_dir (preserving existing out_dir on failure)
        backup_dir: Path | None = None
        if out_dir.exists():
            backup_dir = out_dir.parent / f".{out_dir.name}.bak_{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            out_dir.rename(backup_dir)
        try:
            stage_dir.rename(out_dir)
        except Exception:
            if backup_dir is not None and backup_dir.exists() and not out_dir.exists():
                backup_dir.rename(out_dir)
            raise
        cleanup_warning: str | None = None
        if backup_dir is not None and backup_dir.exists():
            try:
                shutil.rmtree(backup_dir)
            except OSError as exc:
                cleanup_warning = f"New output published to {out_dir}, but failed to remove backup {backup_dir}: {exc}"
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    out_xml = out_dir / src_xml.name
    rms_guard_active = bool(chosen_backend == "qem_numpy" and max_rms_err_mm > 0.0)
    warnings_list: list[str] = []
    if cleanup_warning is not None:
        warnings_list.append(cleanup_warning)
    if max_rms_err_mm > 0.0 and chosen_backend != "qem_numpy":
        warnings_list.append(
            f"Backend {chosen_backend!r} does not enforce max_rms_err_mm={max_rms_err_mm}; only qem_numpy enforces it."
        )
    if has_rangefinder:
        warnings_list.append(
            "Scene contains mjSENS_RANGEFINDER; visual mesh LOD can alter raycast/rangefinder distances."
        )
    if allow_textured:
        warnings_list.append(
            "--allow-textured was enabled; decimated outputs are exported as STL without UV coordinates."
        )

    report: dict[str, Any] = {
        "src_xml": str(src_xml),
        "out_xml": str(out_xml),
        "out_dir": str(out_dir),
        "backend_requested": backend,
        "backend_used": chosen_backend,
        "backends_available": avail_backends,
        "ratio_requested": ratio,
        "target_tris_requested": target_tris,
        "budget_mode": budget_mode,
        "area_power": float(area_power),
        "max_rms_err_mm": float(max_rms_err_mm),
        "rms_err_guard_active": rms_guard_active,
        "effective_ratio": round(eff_ratio, 6),
        "min_faces": int(min_faces),
        "min_target_faces": int(min_target_faces),
        "asset_mode": asset_mode,
        "workers": int(workers),
        "warnings": warnings_list,
        "explicit_pair_geom_count": len(explicit_pair_geoms),
        "sensor_protected_geom_count": len(sensor_protected_geoms),
        "fluid_protected_geom_count": len(fluid_protected_geoms),
        "has_rangefinder_sensor": has_rangefinder,
        "triangles_before": stats_before,
        "triangles_after": stats_after,
        "unique_visual_reduction_pct": round(
            100.0 * (1.0 - stats_after["unique_visual_tris"] / max(1, stats_before["unique_visual_tris"])), 2
        ),
        "rendered_visual_reduction_pct": round(
            100.0 * (1.0 - stats_after["rendered_visual_tris"] / max(1, stats_before["rendered_visual_tris"])), 2
        ),
        "unique_decimation_jobs": len(unique_jobs),
        "meshes_decimated": len(mesh_report),
        "meshes_cloned_shared": n_cloned,
        "meshes_replaced_vis_only": n_replaced_vis_only,
        "visual_geoms_updated": n_geoms_updated,
        "meshes_skipped": len(skip_reasons),
        "skip_reasons": skip_reasons,
        "decimate_wall_seconds": decimate_wall_s,
        "total_wall_seconds": round(time.perf_counter() - t_start, 3),
        "model_parity": parity,
        "rollout_parity": rollout_parity,
        "sha256sums": sha_info,
        "meshes": mesh_report,
    }
    return report


def _default_out_dir(scene_xml: Path) -> Path:
    src_dir = scene_xml.resolve().parent
    if src_dir.name == "frozen" or src_dir.name.startswith("frozen_"):
        return src_dir.parent / "lod_scene"
    return src_dir.parent / f"{src_dir.name}_lod_scene"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene_xml", type=Path, help="Input MJCF scene XML (never modified)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Independent output directory (default: sibling lod_scene/)")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--ratio", type=float, default=None, help="Target triangle retention ratio in (0, 1), e.g. 0.10")
    grp.add_argument("--target-tris", type=int, default=None, help="Target total unique visual triangles, e.g. 60000")
    ap.add_argument("--min-faces", type=int, default=800, help="Skip meshes with <= this many faces (default: 800)")
    ap.add_argument("--min-target-faces", type=int, default=600, help="Minimum faces per decimated mesh (default: 600)")
    ap.add_argument(
        "--budget-mode",
        choices=("area", "proportional"),
        default="area",
        help="Triangle budget allocation: 'area' (surface-area weighted, default) or 'proportional'",
    )
    ap.add_argument("--area-power", type=float, default=0.75, help="Exponent for area-weighted allocation (default: 0.75)")
    ap.add_argument(
        "--max-rms-err-mm",
        type=float,
        default=1.0,
        help="Stop collapsing a mesh's edges once area-weighted RMS plane error exceeds this (mm; 0 disables, default: 1.0)",
    )
    ap.add_argument("--backend", choices=SUPPORTED_BACKENDS, default="auto", help="Decimation backend (default: auto)")
    ap.add_argument("--allow-textured", action="store_true", help="Also decimate meshes with UV texcoords")
    ap.add_argument(
        "--asset-mode",
        choices=("copy", "symlink", "keep_external"),
        default="copy",
        help="How to handle untouched existing assets (default: copy)",
    )
    ap.add_argument("--workers", type=int, default=1, help="Parallel worker processes for mesh decimation (default: 1)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing non-source output directory")
    ap.add_argument("--no-sha256sums", action="store_true", help="Skip writing SHA256SUMS")
    ap.add_argument("--no-verify-model-parity", action="store_true", help="Skip compiled MjModel physics parity check")
    ap.add_argument("--ctrl-npz", type=Path, default=None, help="Optional ctrl.npz for full bit-identical rollout parity check")
    ap.add_argument("--keyframe", type=str, default="stand", help="Keyframe name for rollout parity check (default: stand)")
    ap.add_argument("--settle-seconds", type=float, default=3.0, help="Post-action settle seconds for rollout parity check")
    ap.add_argument("--report-json", type=Path, default=None, help="Report JSON path (default: <out-dir>/lod_report.json)")
    args = ap.parse_args(argv)

    out_dir = args.out_dir if args.out_dir is not None else _default_out_dir(args.scene_xml)
    out_dir_resolved = out_dir.resolve()
    src_xml_resolved = args.scene_xml.resolve()
    src_dir_resolved = src_xml_resolved.parent
    raw_rep = args.report_json if args.report_json is not None else out_dir_resolved / "lod_report.json"
    rep_raw_cli = Path(os.path.normpath(os.path.abspath(str(raw_rep))))
    if rep_raw_cli.is_symlink():
        raise ValueError(f"Refusing to write --report-json through symlink: {rep_raw_cli}")
    rep_path = rep_raw_cli.parent.resolve(strict=False) / rep_raw_cli.name
    if rep_path.is_symlink():
        raise ValueError(f"Refusing to write --report-json through symlink: {rep_path}")
    rep_resolved = rep_path.resolve(strict=False)
    if rep_resolved == src_xml_resolved or rep_resolved.is_relative_to(src_dir_resolved):
        raise ValueError(f"Refusing to write --report-json inside source scene directory: {rep_resolved}")
    report = build_visual_lod(
        args.scene_xml,
        out_dir,
        ratio=args.ratio,
        target_tris=args.target_tris,
        min_faces=args.min_faces,
        min_target_faces=args.min_target_faces,
        budget_mode=args.budget_mode,
        area_power=args.area_power,
        max_rms_err_mm=args.max_rms_err_mm,
        backend=args.backend,
        allow_textured=args.allow_textured,
        asset_mode=args.asset_mode,
        workers=args.workers,
        overwrite=args.overwrite,
        write_sha256sums=not args.no_sha256sums,
        verify_model_parity=not args.no_verify_model_parity,
        ctrl_npz=args.ctrl_npz,
        keyframe=args.keyframe,
        settle_seconds=args.settle_seconds,
        report_json=rep_path,
    )

    if rep_path.is_symlink():
        raise ValueError(f"Refusing to write report_json through symlink: {rep_path}")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    # Create temporary file exclusively via mkstemp (O_CREAT|O_EXCL, unpredictable name, never follows symlink)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{rep_path.name}.", suffix=".tmp", dir=str(rep_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        if rep_path.is_symlink():
            raise ValueError(f"Refusing to write report_json through symlink: {rep_path}")
        os.replace(tmp_path, rep_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    summary = {
        "out_xml": report["out_xml"],
        "backend_used": report["backend_used"],
        "unique_visual_tris": f"{report['triangles_before']['unique_visual_tris']} -> {report['triangles_after']['unique_visual_tris']} (-{report['unique_visual_reduction_pct']}%)",
        "rendered_visual_tris": f"{report['triangles_before']['rendered_visual_tris']} -> {report['triangles_after']['rendered_visual_tris']} (-{report['rendered_visual_reduction_pct']}%)",
        "meshes_decimated": report["meshes_decimated"],
        "meshes_cloned_shared": report["meshes_cloned_shared"],
        "meshes_replaced_vis_only": report["meshes_replaced_vis_only"],
        "decimate_wall_seconds": report["decimate_wall_seconds"],
        "total_wall_seconds": report["total_wall_seconds"],
        "model_physics_bit_identical": (report["model_parity"] or {}).get("model_physics_bit_identical"),
        "PHYSICS_BIT_IDENTICAL": (report.get("rollout_parity") or {}).get("PHYSICS_BIT_IDENTICAL"),
        "report_json": str(rep_path),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.ctrl_npz is not None and not report["rollout_parity"]["PHYSICS_BIT_IDENTICAL"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
