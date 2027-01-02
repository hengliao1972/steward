"""Geometry of a live SAPIEN 2 scene: entity table plus one triangle pack.

The visual meshes are taken as the simulator loads them, with no simplification. Albedo of
textured parts is the mean of the visible pixels of one native capture at setup, because
SAPIEN 2.2 cannot read a render texture back.
"""

import numpy as np
from transforms3d.quaternions import quat2mat


def pose7(p):
    return np.concatenate([p.p, p.q]).astype(np.float32)


def pmat(p, *, visual=False):
    """Match the SAPIEN 2 visual node's raw quaternion cast for SimplerEnv."""
    matrix = np.eye(4)
    if visual:
        # The arena uses (0.707, 0.707, 0, 0). Normalizing this as a physics
        # pose displaces the table and changes visibility along its edges.
        w, x, y, z = np.asarray(p.q, dtype=np.float32)
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float32)
        matrix[:3, :3] = np.eye(3, dtype=np.float32) + 2 * (w * cross + cross @ cross)
    else:
        matrix[:3, :3] = quat2mat(p.q)
    matrix[:3, 3] = p.p
    return matrix


class Geometry:
    """Every actor and link with a visible mesh: entity table plus a triangle pack."""

    def __init__(self, scene, *, benchmark="simplerenv"):
        is_ms2 = benchmark == "maniskill2"
        ents = []
        for a in scene.get_all_actors():
            ents.append((a, "actor", ""))
        for art in scene.get_all_articulations():
            for l in art.get_links():
                ents.append((l, "link", art.name))
        V, F, vobj, tobj, tbase, ttex = [], [], [], [], [], []
        self.ents, self.handles = [], []
        nv = 0
        for a, kind, art in ents:
            vbs = a.get_visual_bodies()
            parts = []
            for vb in vbs:
                L = pmat(vb.local_pose, visual=not is_ms2); sc = np.asarray(vb.scale, np.float64) if vb.type == "mesh" else None
                for sh in vb.get_render_shapes():
                    v = np.asarray(sh.mesh.vertices, np.float64); f = np.asarray(sh.mesh.indices, np.int64).reshape(-1, 3)
                    if len(f) == 0:
                        continue
                    if vb.type == "mesh":
                        v = v * sc
                    elif vb.type == "box":
                        v = v * np.asarray(vb.half_lengths, np.float64)
                    elif vb.type == "sphere":
                        v = v * float(vb.radius)
                    elif vb.type == "capsule":      # unit capsule: radius 1, half length 1, along x; non-uniform scaling is an approximation
                        r, hl = float(vb.radius), float(vb.half_length)
                        v = v.copy(); cap = np.sign(v[:, 0]) * (np.abs(v[:, 0]) - 1.0).clip(min=0)
                        v[:, 0] = np.sign(v[:, 0]) * np.minimum(np.abs(v[:, 0]), 1.0) * hl + cap * r; v[:, 1:] *= r
                    v = v @ L[:3, :3].T + L[:3, 3]
                    m = sh.material
                    has_tex = m.diffuse_texture is not None
                    parts.append((v, f, np.asarray(m.base_color[:3], np.float64), has_tex, vb.type))
            if not parts:
                continue
            k = len(self.ents)
            vis_types = sorted(set(p[4] for p in parts))
            is_plane = is_ms2 and [vb.type for vb in vbs] == ["plane"]
            hidden = is_ms2 and "goal" in a.name
            ntri = 0
            for v, f, bc, ht, _ in parts:
                if is_plane:
                    v = v * 10.0
                if hidden:
                    f = f[:0]
                V.append(v); F.append(f + nv); nv += len(v)
                vobj.append(np.full(len(v), k)); tobj.append(np.full(len(f), k))
                tbase.append(np.repeat(bc[None], len(f), 0)); ttex.append(np.full(len(f), ht))
                ntri += len(f)
            ent = dict(name=a.name, kind=kind, articulation=art, sim_id=int(a.id), tris=int(ntri),
                       vis_types=vis_types, textured=bool(any(p[3] for p in parts)))
            if is_plane:
                ent["plane_scaled"] = 10.0
            if hidden:
                ent["hidden"] = True
            self.ents.append(ent)
            self.handles.append(a)
        self.V = np.concatenate(V); self.F = np.concatenate(F).astype(np.int32)
        self.vobj = np.concatenate(vobj).astype(np.int32); self.tobj = np.concatenate(tobj).astype(np.int32)
        self.tbase = np.concatenate(tbase).astype(np.float32); self.ttex = np.concatenate(ttex)
        self.id2ent = {e["sim_id"]: k for k, e in enumerate(self.ents)}
        self.asum = np.zeros((len(self.ents), 3)); self.acnt = np.zeros(len(self.ents))

    def poses(self):
        return np.stack([pose7(a.get_pose()) for a in self.handles])

    def accumulate_albedo(self, seg, alb):
        ids = np.unique(seg)
        for i in ids:
            k = self.id2ent.get(int(i))
            if k is None:
                continue
            m = seg == i
            self.asum[k] += alb[m].sum(0); self.acnt[k] += m.sum()

    def finish(self, near):
        ta = self.tbase.copy()
        for k, e in enumerate(self.ents):
            vis = self.asum[k] / max(self.acnt[k], 1)
            e["albedo_visible_mean"] = vis.tolist(); e["albedo_visible_px"] = int(self.acnt[k])
            if e["textured"] and self.acnt[k] >= 30:      # textures cannot be read back (SAPIEN 2.2 RenderTexture has no download call), so textured
                # triangles take the mean visible colour from the simulator's albedo buffer
                ta[(self.tobj == k) & self.ttex] = vis
        return dict(V=self.V, F=self.F, vobj=self.vobj, tri_obj=self.tobj, tri_albedo=ta.astype(np.float32),
                    obj_inst=np.arange(len(self.ents), dtype=np.int32), near=np.float64(near))
