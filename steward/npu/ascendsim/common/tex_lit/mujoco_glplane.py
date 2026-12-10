# mujoco_glplane.py - MuJoCo PLANE tessellation for per-vertex (Gouraud) lighting: planes are lit at MuJoCo's own grid vertices (render_context.c makePlane), not at the pack's 4 corners.
# Export part = numpy + mujoco (CPU); render part = pure torch. Does NOT modify mujoco_glfixed.py: install() wraps its box_gl_corners.
# Reuse: export_planes(m, pack) -> dict (save with np.savez next to glprims); load_planes(path, gp, dev) merges into a glprims dict; install() once per process; then mujoco_glfixed.shade_gl /
#        render_lit_msaa / mujoco_glfixed_lb.render_lit_msaa_alpha light planes at the GL grid. Also exports the scene's single reflective plane/box (see mujoco_glrefl.py).
"""MuJoCo 3.3.2 render_context.c makePlane (one display list per plane geom, used when mjvGeom.dataid >= 0; otherwise a numquads x numquads unit grid scaled by size[0], size[1]):
   size[k] > 0 : sz2 = max(size[2], size[k]/(mjMAXPLANEGRID-2)); nn = floor(size[k]/sz2) rounded down to even; pad = size[k] - nn*sz2; nn += 2;
                 lines: -size, -size+pad, then steps of 2*sz2, last cell = pad  (so size 3, spacing 0.125 -> 24 cells of 0.25 m plus two zero-width pad cells)
   size[k] == 0 (infinite): sX = 2/texrepeat[k] if the material has texrepeat > 0 else 2.1*zfar/(MAXG-2); d = (2.1*zfar + 2*sX)/MAXG; lines d*x - d*MAXG/2, x = 0..MAXG  (zfar = vis.map.zfar*extent)
   quads (v0..v3) = (x,y), (x+1,y), (x+1,y+1), (x,y+1), normal +z; the driver splits a quad into (v0,v1,v2) + (v0,v2,v3) (diag=1, DEFAULT: LIBERO floor 50.4 dB vs 49.4 for diag=0) or (v0,v1,v3) + (v1,v2,v3) (diag=0, the box rule of mujoco_glfixed)."""
import json
import numpy as np
try:
    import torch
except Exception:                                       # export side only needs numpy + mujoco
    torch = None


# ------------------------------------------------------------------ export side (numpy + mujoco)
def _plane_lines(m, g, maxg):
    import mujoco
    sz = m.geom_size[g]; zfar = float(m.vis.map.zfar) * float(m.stat.extent); out = []
    for k in range(2):
        if sz[k] > 0:
            sz2 = max(float(sz[2]), float(sz[k]) / (maxg - 2)); nn = int(np.floor(sz[k] / max(sz2, 1e-15))); nn -= nn % 2
            pad = float(sz[k]) - nn * sz2; nn += 2; gl = np.zeros(nn + 1)
            for x in range(nn):
                if x == 0: left = -float(sz[k]); right = left + pad
                else: left = -float(sz[k]) + pad + (x - 1) * sz2 * 2; right = left + (pad if x == nn - 1 else sz2 * 2)
                gl[x] = left; gl[x + 1] = max(left, right)
        else:
            mid = int(m.geom_matid[g]); tr = float(m.mat_texrepeat[mid, k]) if mid >= 0 else 0.0
            sX = 2.0 / tr if tr > 0 else 2.1 * zfar / (maxg - 2); d = (2.1 * zfar + 2 * sX) / maxg
            gl = d * np.arange(maxg + 1) - d * (maxg // 2)
        out.append(gl)
    return out


def _vis_rgba(m, g):
    """mjvGeom rgba rule: material rgba when a material is set and the geom rgba is the default (0.5, 0.5, 0.5, 1)."""
    mid = int(m.geom_matid[g]); r = np.asarray(m.geom_rgba[g], np.float64)
    return np.asarray(m.mat_rgba[mid], np.float64) if (mid >= 0 and np.allclose(r, [0.5, 0.5, 0.5, 1.0])) else r


def export_planes(m, pack):
    """pack = dict / npz with tri_geom (geom id per triangle, -1-site for sites). -> dict of arrays:
    tri_plane (T,) index into the plane tables or -1; plane_c / plane_R (geom pos / rotation in the body frame); plane_g (P, 2, MAXG+1) model grid lines (padded by repeating the last line), plane_n (P, 2) cell counts;
    plane_gu / plane_nu: the numquads unit grid scaled by size (MuJoCo's path when dataid < 0); refl_*: the FIRST reflective non-transparent plane / box among the pack's geoms in model order (MuJoCo allows one)."""
    import mujoco
    maxg = int(getattr(mujoco, "mjMAXPLANEGRID", 200)); nq = int(m.vis.quality.numquads)
    tg = np.asarray(pack["tri_geom"]); T = len(tg); tri_plane = -np.ones(T, np.int32)
    C, R, G, Nn, GU, NU, gid = [], [], [], [], [], [], []
    def q2m(q):
        M = np.zeros(9); mujoco.mju_quat2Mat(M, np.asarray(q, np.float64)); return M.reshape(3, 3)
    gids = sorted(int(c) for c in np.unique(tg) if c >= 0)
    for g in gids:
        if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE): continue
        lines = _plane_lines(m, g, maxg); gg = np.zeros((2, maxg + 1)); gu = np.zeros((2, nq + 1)); n2 = []; nu = []
        for k in range(2):
            l = lines[k]; gg[k, :len(l)] = l; gg[k, len(l):] = l[-1]; n2.append(len(l) - 1)
            s = float(m.geom_size[g, k]) if m.geom_size[g, k] > 0 else float(lines[k][-1]); gu[k] = np.linspace(-s, s, nq + 1); nu.append(nq)
        tri_plane[tg == g] = len(C); C.append(np.array(m.geom_pos[g], np.float64)); R.append(q2m(m.geom_quat[g])); G.append(gg); Nn.append(n2); GU.append(gu); NU.append(nu); gid.append(g)
    refl = dict(refl_geom=np.int64(-1), refl_c=np.zeros(3), refl_R=np.eye(3), refl_h=np.zeros(3), refl_r=np.float64(0), refl_type=np.int64(-1))
    for g in gids:
        t = int(m.geom_type[g]); mid = int(m.geom_matid[g])
        if t not in (int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_BOX)) or mid < 0: continue
        if float(m.mat_reflectance[mid]) <= 0 or _vis_rgba(m, g)[3] < 0.995: continue
        refl = dict(refl_geom=np.int64(g), refl_c=np.array(m.geom_pos[g], np.float64), refl_R=q2m(m.geom_quat[g]), refl_h=np.array(m.geom_size[g], np.float64),
                    refl_r=np.float64(m.mat_reflectance[mid]), refl_type=np.int64(t)); break
    P = len(C)
    out = dict(tri_plane=tri_plane, plane_geom=np.array(gid, np.int64), plane_c=np.array(C).reshape(P, 3), plane_R=np.array(R).reshape(P, 3, 3), plane_g=np.array(G).reshape(P, 2, maxg + 1),
               plane_n=np.array(Nn, np.int64).reshape(P, 2), plane_gu=np.array(GU).reshape(P, 2, nq + 1), plane_nu=np.array(NU, np.int64).reshape(P, 2), maxg=np.int64(maxg))
    out.update(refl); return out


# ------------------------------------------------------------------ render side (torch)
def load_planes(path, gp, dev="cuda"):
    """merge the plane tables of export_planes (npz at path) into a glprims dict gp (mujoco_glfixed.load_glprims). Missing file -> no planes. gp['plane_mode'] = 'model' (default) | 'unit' | 'off'."""
    import os
    f64 = torch.float64
    if not (path and os.path.exists(path)): gp["tri_plane"] = None; return gp
    z = np.load(path)
    for k in ("plane_c", "plane_R", "plane_g", "plane_gu", "refl_c", "refl_R", "refl_h"): gp[k] = torch.tensor(z[k], dtype=f64, device=dev)
    for k in ("tri_plane", "plane_n", "plane_nu"): gp[k] = torch.tensor(z[k].astype(np.int64), device=dev)
    for k in ("refl_geom", "refl_type"): gp[k] = int(z[k])
    gp["refl_r"] = float(z["refl_r"]); gp.setdefault("plane_mode", "model"); gp.setdefault("plane_diag", 1)
    return gp


def plane_gl_corners(gp, tc, Xo):
    """for pixels on planes: (is_plane (N,), P (N,3,3) entity-local GL vertices, n (N,3), w (N,3)) of the GL grid triangle covering the pixel (None tables if no plane)."""
    tpl = gp.get("tri_plane")
    if tpl is None or gp.get("plane_mode", "model") == "off" or gp["plane_c"].shape[0] == 0: return None, None, None, None
    pl = tpl[tc]; isp = pl >= 0
    if not bool(isp.any()): return isp, None, None, None
    pp = pl.clamp(min=0); R = gp["plane_R"][pp]; c = gp["plane_c"][pp]
    if gp.get("plane_mode", "model") == "unit": g = gp["plane_gu"][pp]; nn = gp["plane_nu"][pp]
    else: g = gp["plane_g"][pp]; nn = gp["plane_n"][pp]
    p = torch.einsum("nji,nj->ni", R, Xo - c)                                         # plane-frame coordinates (x, y, ~0)
    cells, fr = [], []
    for k in range(2):
        u = p[:, k].contiguous(); gk = g[:, k].contiguous()
        i = (torch.searchsorted(gk, u[:, None], right=True)[:, 0] - 1).clamp(min=0); i = torch.minimum(i, nn[:, k] - 1)
        g0 = torch.gather(gk, 1, i[:, None])[:, 0]; g1 = torch.gather(gk, 1, (i + 1)[:, None])[:, 0]; w = g1 - g0
        cells.append((g0, g1)); fr.append(torch.where(w > 1e-15, (u - g0) / torch.where(w > 1e-15, w, torch.ones_like(w)), torch.zeros_like(w)).clamp(0, 1))
    a, b = fr; one = torch.ones_like(a); zero = torch.zeros_like(a)
    if int(gp.get("plane_diag", 0)) == 0:                                                 # (v0,v1,v3) if a+b<=1 else (v2,v1,v3)
        t = a + b <= 1
        ca = [torch.where(t, zero, one), one, zero]; cb = [torch.where(t, zero, one), zero, one]
        w = [torch.where(t, 1 - a - b, a + b - 1), torch.where(t, a, 1 - b), torch.where(t, b, 1 - a)]
    else:                                                                                 # (v0,v1,v2) if a>=b else (v0,v2,v3)
        t = a >= b
        ca = [zero, torch.where(t, one, one), torch.where(t, one, zero)]; cb = [zero, torch.where(t, zero, one), one]
        w = [torch.where(t, 1 - a, 1 - b), torch.where(t, a - b, a), torch.where(t, b, b - a)]
    P = []
    for k in range(3):
        x = cells[0][0] + ca[k] * (cells[0][1] - cells[0][0]); y = cells[1][0] + cb[k] * (cells[1][1] - cells[1][0])
        q = torch.stack([x, y, torch.zeros_like(x)], 1); P.append(c + torch.einsum("nij,nj->ni", R, q))
    return isp, torch.stack(P, 1), R[:, :, 2], torch.stack(w, 1).clamp(0, 1)


_ORIG = {}


def install():
    """make mujoco_glfixed.shade_gl light plane pixels at the GL grid (wraps GLF.box_gl_corners; idempotent; inert for glprims dicts without plane tables)."""
    import mujoco_glfixed as GLF
    if "box" in _ORIG: return
    _ORIG["box"] = GLF.box_gl_corners

    def box_plane_gl_corners(gp, tc, Xo, quads=None):
        isb, Pb, nb, wb = _ORIG["box"](gp, tc, Xo, quads)
        isp, Pp, npl, wp = plane_gl_corners(gp, tc, Xo)
        if Pp is None: return isb, Pb, nb, wb
        if Pb is None: return isp, Pp, npl, wp
        m = isp[:, None]
        return isb | isp, torch.where(m[:, :, None], Pp, Pb), torch.where(m, npl, nb), torch.where(m, wp, wb)
    GLF.box_gl_corners = box_plane_gl_corners
