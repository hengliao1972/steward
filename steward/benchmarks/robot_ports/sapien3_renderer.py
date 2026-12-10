"""Live SAPIEN 3 scene exporter and Ascend NPU T2/T3 renderer sidecar (ManiSkill3 & RoboTwin).

Exports visual geometry, UVs, vertex/face normals, PBR material factors/textures, and scene lights
from any live SAPIEN 3 ``sapien.Scene`` and serves:
  - ``npu_tex`` (T2): Ascend NPU textured clay via ``proxy2real_render.loaders.sapien`` (SAPIEN3)
  - ``tex_lit`` (T3): Ascend NPU visibility + SAPIEN 3 PBR deferred lit shader (trilinear mip
    textures, roughness/metallic/normal maps, directional/point lights, GGX specular, gamma 1/2.2)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shlex
import struct
import subprocess
import sys
import tempfile
import traceback

import numpy as np

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _pmat(pose) -> np.ndarray:
    return np.asarray(pose.to_transformation_matrix(), np.float64)


def _texture_image(tex):
    """Extract uint8 RGB/single-channel texture array + metadata from a SAPIEN 3 RenderTexture."""
    fn = getattr(tex, "filename", None)
    srgb = bool(getattr(tex, "is_srgb", True))
    mips = int(getattr(tex, "mipmap_levels", 1) or 1)
    if fn and os.path.isfile(fn):
        from PIL import Image

        with Image.open(fn) as im:
            img = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
        return img, fn, srgb, mips
    raw = np.asarray(tex.download())
    img = raw.reshape(raw.shape[0], raw.shape[1], -1)
    if np.issubdtype(raw.dtype, np.floating):
        img = np.clip(img * 255.0 + 0.5, 0.0, 255.0)
    elif raw.dtype != np.uint8:
        img = img / (np.iinfo(raw.dtype).max / 255.0)
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    img = np.ascontiguousarray(img[..., :3].astype(np.uint8))
    return img, None, srgb, mips


def _shape_parts(vs):
    """Convert one SAPIEN 3 render shape into parts: ``(V_local, F, uv, cn, material)``."""
    import trimesh

    tn = type(vs).__name__
    L = _pmat(vs.local_pose)
    parts_raw = []
    if tn in ("RenderShapeTriangleMesh", "RenderShapeBox") and hasattr(vs, "parts"):
        sc = np.asarray(vs.scale if tn == "RenderShapeTriangleMesh" else vs.half_size, np.float64)
        for part in vs.parts:
            v = np.asarray(part.vertices, np.float64) * sc
            f = np.asarray(part.triangles, np.int64)
            if not len(f):
                continue
            uv = vn = None
            for fn_name in ("get_vertex_uv", "get_uv"):
                if hasattr(part, fn_name):
                    try:
                        uv = np.asarray(getattr(part, fn_name)(), np.float64)
                    except Exception:
                        uv = None
                    break
            for fn_name in ("get_vertex_normal", "get_normal"):
                if hasattr(part, fn_name):
                    try:
                        vn = np.asarray(getattr(part, fn_name)(), np.float64)
                    except Exception:
                        vn = None
                    break
            parts_raw.append((v, f, uv, vn, sc, part.material))
    else:
        if tn == "RenderShapeBox":
            m = trimesh.creation.box(extents=2.0 * np.asarray(vs.half_size, np.float64))
        elif tn == "RenderShapeSphere":
            m = trimesh.creation.icosphere(subdivisions=3, radius=float(vs.radius))
        elif tn in ("RenderShapeCapsule", "RenderShapeCylinder"):
            r_, hl = float(vs.radius), float(vs.half_length)
            m = (trimesh.creation.capsule(height=2.0 * hl, radius=r_, count=[16, 16])
                 if tn == "RenderShapeCapsule"
                 else trimesh.creation.cylinder(radius=r_, height=2.0 * hl, sections=48))
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0]))
        elif tn == "RenderShapePlane":
            s = np.asarray(vs.scale, np.float64)
            v = np.array([[0, -1, -1], [0, 1, -1], [0, 1, 1], [0, -1, 1]], np.float64) * s
            m = trimesh.Trimesh(vertices=v, faces=[[0, 1, 2], [0, 2, 3]], process=False)
        else:
            return [], tn
        parts_raw.append((np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64),
                          None, None, np.ones(3, np.float64), vs.material))

    out = []
    for v, f, uv, vn, sc, mt in parts_raw:
        if uv is None or uv.shape != (len(v), 2):
            uv = np.zeros((len(v), 2), np.float64)
        fnrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        fnrm = fnrm / (np.linalg.norm(fnrm, axis=1, keepdims=True) + 1e-30)
        if vn is None or vn.shape != v.shape or not np.isfinite(vn).all() or (np.linalg.norm(vn, axis=1) < 0.5).any():
            if tn == "RenderShapeSphere":
                cn = v[f] / (np.linalg.norm(v[f], axis=2, keepdims=True) + 1e-30)
            else:
                cn = np.repeat(fnrm[:, None], 3, axis=1)
        else:
            cn = (vn / np.where(np.abs(sc) > 1e-12, sc, 1.0))[f]
            cn = cn / (np.linalg.norm(cn, axis=2, keepdims=True) + 1e-30)
        vw = v @ L[:3, :3].T + L[:3, 3]
        cn = cn @ L[:3, :3].T
        cn = cn / (np.linalg.norm(cn, axis=2, keepdims=True) + 1e-30)
        out.append((vw, f, uv[f].astype(np.float32), cn.astype(np.float32), mt))
    return out, tn


class Sapien3LiveExport:
    """Snapshot of a live SAPIEN 3 scene's geometry, materials, textures, and lights."""

    def __init__(self, scene, *, hidden_ids=(), skip_names=(), near: float = 0.01):
        import sapien

        hidden = set(int(x) for x in hidden_ids)
        skip = set(skip_names)
        self.scene = scene
        self.near = float(near)
        self.handles = []
        self.entities = []
        self.textures = []  # list of (img_u8, fn, srgb, mips)
        self.notes = []
        tex_index = {}

        def _add_tex(tex, default_srgb: bool) -> int:
            if tex is None:
                return -1
            try:
                img, fn, srgb, mips = _texture_image(tex)
            except Exception as exc:
                self.notes.append(f"texture download failed: {exc!r}")
                return -1
            srgb_use = srgb if default_srgb else False
            key = (fn or hashlib.md5(img.tobytes()).hexdigest(), srgb_use)
            if key not in tex_index:
                tex_index[key] = len(self.textures)
                self.textures.append((img, fn, srgb_use, mips))
            return tex_index[key]

        V, F, vobj, tobj, base_all, uv_all, cn_all = [], [], [], [], [], [], []
        tb_all, tr_all, tm_all, tn_all, te_all = [], [], [], [], []
        rough_all, metal_all, spec_all, emis_all = [], [], [], []
        nv = 0

        for e in scene.entities:
            if e.name in skip or int(e.per_scene_id) in hidden:
                continue
            rb = e.find_component_by_type(sapien.render.RenderBodyComponent)
            if rb is None or float(getattr(rb, "visibility", 1.0)) <= 0:
                continue
            parts, kinds = [], set()
            for vs in rb.render_shapes:
                ps, tn = _shape_parts(vs)
                kinds.add(tn)
                if not ps:
                    self.notes.append(f"skipped {tn} on {e.name}")
                parts.extend(ps)
            if not parts:
                continue
            k = len(self.entities)
            ntri = 0
            for v, f, cuv, cn, mt in parts:
                n = len(f)
                rgba = np.asarray(mt.base_color, np.float32).reshape(-1)
                if rgba.size == 3:
                    rgba = np.append(rgba, 1.0)
                rgba = rgba[:4]
                emis = np.asarray(getattr(mt, "emission", [0.0, 0.0, 0.0]), np.float32).reshape(-1)[:3]
                if emis.size < 3:
                    emis = np.zeros(3, np.float32)
                ib = _add_tex(getattr(mt, "base_color_texture", None), True)
                ir = _add_tex(getattr(mt, "roughness_texture", None), False)
                im = _add_tex(getattr(mt, "metallic_texture", None), False)
                inm = _add_tex(getattr(mt, "normal_texture", None), False)
                ie = _add_tex(getattr(mt, "emission_texture", None), True)

                V.append(v)
                F.append(f + nv)
                nv += len(v)
                vobj.append(np.full(len(v), k, np.int32))
                tobj.append(np.full(n, k, np.int32))
                base_all.append(np.repeat(rgba[None], n, axis=0))
                uv_all.append(cuv)
                cn_all.append(cn)
                tb_all.append(np.full(n, ib, np.int16))
                tr_all.append(np.full(n, ir, np.int16))
                tm_all.append(np.full(n, im, np.int16))
                tn_all.append(np.full(n, inm, np.int16))
                te_all.append(np.full(n, ie, np.int16))
                rough_all.append(np.full(n, float(getattr(mt, "roughness", 0.5)), np.float32))
                metal_all.append(np.full(n, float(getattr(mt, "metallic", 0.0)), np.float32))
                spec_all.append(np.full(n, float(getattr(mt, "specular", 0.5)), np.float32))
                emis_all.append(np.repeat(emis[None], n, axis=0))
                ntri += n

            is_link = e.find_component_by_type(sapien.physx.PhysxArticulationLinkComponent) is not None
            self.entities.append(dict(
                name=e.name, kind="link" if is_link else "actor",
                sim_id=int(e.per_scene_id), tris=int(ntri), vis_types=sorted(kinds),
            ))
            self.handles.append(e)

        self.V = np.concatenate(V)
        self.F = np.concatenate(F).astype(np.int32)
        self.vobj = np.concatenate(vobj).astype(np.int32)
        self.tri_obj = np.concatenate(tobj).astype(np.int32)
        self.base = np.concatenate(base_all).astype(np.float32)
        self.uv = np.concatenate(uv_all).astype(np.float32)
        self.cn = np.concatenate(cn_all).astype(np.float32)
        self.tb = np.concatenate(tb_all).astype(np.int16)
        self.tr = np.concatenate(tr_all).astype(np.int16)
        self.tm = np.concatenate(tm_all).astype(np.int16)
        self.tn = np.concatenate(tn_all).astype(np.int16)
        self.te = np.concatenate(te_all).astype(np.int16)
        self.rough = np.concatenate(rough_all).astype(np.float32)
        self.metal = np.concatenate(metal_all).astype(np.float32)
        self.spec = np.concatenate(spec_all).astype(np.float32)
        self.emis = np.concatenate(emis_all).astype(np.float32)

        self.lights = []
        for e in scene.entities:
            for comp in e.components:
                ltn = type(comp).__name__
                if "Light" not in ltn:
                    continue
                pm = _pmat(comp.pose) if hasattr(comp, "pose") else _pmat(e.pose)
                entry = dict(
                    type=ltn,
                    color=np.asarray(comp.color, np.float64)[:3].tolist(),
                    direction_world=(pm[:3, :3] @ np.array([1.0, 0.0, 0.0])).tolist(),
                    position_world=pm[:3, 3].tolist(),
                )
                self.lights.append(entry)
        self.ambient = np.asarray(scene.ambient_light, np.float64)[:3].tolist()

    def poses(self) -> np.ndarray:
        return np.stack([
            np.concatenate([np.asarray(e.pose.p, np.float64), np.asarray(e.pose.q, np.float64)])
            for e in self.handles
        ])

    def write(self, root: Path, task: str, name: str, cam_name: str,
              width: int, height: int, K: np.ndarray, cam2world_cv: np.ndarray) -> tuple[Path, Path, str]:
        pairs = root / "pairs"
        scenes = root / "scenes"
        ep_id = f"{task}/{name}"
        ep_dir = pairs / ep_id
        sc_dir = scenes / task
        ep_dir.mkdir(parents=True, exist_ok=True)
        sc_dir.mkdir(parents=True, exist_ok=True)

        np.savez(
            ep_dir / "pack.npz",
            V=self.V, F=self.F, vobj=self.vobj, tri_obj=self.tri_obj,
            tri_albedo=self.base[:, :3],
            obj_inst=np.arange(len(self.entities), dtype=np.int32),
            near=np.float64(self.near),
        )
        np.save(ep_dir / "ent_pose.npy", self.poses()[None].astype(np.float32))

        tex_dict = {f"tex_{i}": img for i, (img, _fn, _srgb, _mips) in enumerate(self.textures)}
        np.savez(sc_dir / "template.npz", base=self.base, uv=self.uv, tb=self.tb, **tex_dict)
        np.savez(
            sc_dir / "lit_extra.npz",
            cn=self.cn, tr=self.tr, tm=self.tm, tn=self.tn, te=self.te,
            rough=self.rough, metal=self.metal, spec=self.spec, emis=self.emis,
        )
        tri0 = np.cumsum([0] + [e["tris"] for e in self.entities])[:-1]
        tmpl = dict(
            task=task,
            entities=[dict(name=e["name"], tris=e["tris"], tri0=int(t0)) for e, t0 in zip(self.entities, tri0)],
            textures=[dict(srgb=srgb, mips=mips, file=fn, shape=list(img.shape))
                      for img, fn, srgb, mips in self.textures],
        )
        (sc_dir / "template.json").write_text(json.dumps(tmpl))
        (sc_dir / "lights.json").write_text(json.dumps(dict(lights=self.lights, ambient=self.ambient)))

        K = np.asarray(K, np.float64)
        c2w_gl = np.asarray(cam2world_cv, np.float64) @ GL_TO_CV
        meta = dict(
            format="bench_pairs-maniskill3-1", task=task, name=name, num_frames=1,
            entities=self.entities,
            cam=dict(name=cam_name, width=int(width), height=int(height), K=K.tolist(), near=self.near),
            frames=[dict(cam2world_gl=c2w_gl.tolist(), K=K.tolist())],
            tris=int(len(self.F)), verts=int(len(self.V)), notes=self.notes,
        )
        (ep_dir / "meta.json").write_text(json.dumps(meta))
        return pairs, scenes, ep_id


# ------------------------------------------------------------------ worker-side SAPIEN 3 PBR T3 shader
def _build_sapien3_lit_shader(pack_path: Path, scene_dir: Path, device):
    import torch

    f32 = torch.float32

    def _srgb_to_lin(x):
        return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    class _Sapien3LitShader:
        def __init__(self):
            self.dev = device

            def _t(arr, dt=None):
                a = np.ascontiguousarray(arr)
                return torch.as_tensor(a, device=device, dtype=dt) if dt else torch.as_tensor(a, device=device)

            with np.load(pack_path, allow_pickle=False) as pk:
                self.V = _t(pk["V"].astype(np.float32), f32)
                self.F = _t(pk["F"].astype(np.int64), torch.long)
                self.vobj = _t(pk["vobj"].astype(np.int64), torch.long)
                self.tobj = _t(pk["tri_obj"].astype(np.int64), torch.long)
            with np.load(scene_dir / "template.npz", allow_pickle=False) as tp:
                self.base = _t(tp["base"][:, :3].astype(np.float32), f32)
                self.uv = _t(tp["uv"].astype(np.float32), f32)
                self.tb = _t(tp["tb"].astype(np.int64), torch.long)
                tmpl = json.loads((scene_dir / "template.json").read_text())
                tex_meta = tmpl.get("textures", [])
                self.ntex = len(tex_meta)
                if self.ntex > 0:
                    bufs, loff, lh, lw, nlev, engmips = [], [], [], [], [], []
                    off = 0
                    for i, meta in enumerate(tex_meta):
                        x = _t(tp[f"tex_{i}"].astype(np.float32), f32).div_(255.0)
                        if x.ndim == 2:
                            x = x[..., None]
                        if x.shape[2] == 1:
                            x = x.repeat(1, 1, 3)
                        x = x[..., :3]
                        if meta.get("srgb", True):
                            x = _srgb_to_lin(x)
                        o, hh, ww = [], [], []
                        while True:
                            h_, w_ = x.shape[:2]
                            o.append(off)
                            hh.append(h_)
                            ww.append(w_)
                            bufs.append(x.reshape(-1, 3))
                            off += h_ * w_
                            if min(h_, w_) == 1 or len(o) >= 12 or (h_ % 2) or (w_ % 2):
                                break
                            x = torch.nn.functional.avg_pool2d(x.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
                        nlev.append(len(o))
                        engmips.append(max(1, int(meta.get("mips", 1) or 1)))
                        loff.append(o)
                        lh.append(hh)
                        lw.append(ww)
                    L = max(nlev)
                    pad = lambda rows: _t(np.array([r + [r[-1]] * (L - len(r)) for r in rows], np.int64), torch.long)
                    self.buf = torch.cat(bufs, dim=0)
                    self.loff = pad(loff)
                    self.lh = pad(lh)
                    self.lw = pad(lw)
                    self.nlev = _t(np.array(nlev, np.int64), torch.long)
                    self.engmips = _t(np.array(engmips, np.int64), torch.long)
            with np.load(scene_dir / "lit_extra.npz", allow_pickle=False) as ex:
                self.cn = _t(ex["cn"].astype(np.float32), f32)
                self.tr = _t(ex["tr"].astype(np.int64), torch.long)
                self.tm = _t(ex["tm"].astype(np.int64), torch.long)
                self.tn = _t(ex["tn"].astype(np.int64), torch.long)
                self.te = _t(ex["te"].astype(np.int64), torch.long)
                self.rough = _t(ex["rough"].astype(np.float32), f32)
                self.metal = _t(ex["metal"].astype(np.float32), f32)
                self.spec = _t(ex["spec"].astype(np.float32), f32)
                self.emis = _t(ex["emis"].astype(np.float32), f32)

            self.has_r = self.ntex > 0 and bool((self.tr >= 0).any().item())
            self.has_m = self.ntex > 0 and bool((self.tm >= 0).any().item())
            self.has_n = self.ntex > 0 and bool((self.tn >= 0).any().item())
            self.has_e = self.ntex > 0 and bool((self.te >= 0).any().item())
            if self.has_n:
                p0, p1, p2 = self.V[self.F[:, 0]], self.V[self.F[:, 1]], self.V[self.F[:, 2]]
                e1, e2 = p1 - p0, p2 - p0
                d1, d2 = self.uv[:, 1] - self.uv[:, 0], self.uv[:, 2] - self.uv[:, 0]
                det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
                ok = det.abs() > 1e-12
                safe = torch.where(ok, det, torch.ones_like(det))
                self.Tg = ((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / safe[:, None]) * ok[:, None]
                self.Bg = ((e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / safe[:, None]) * ok[:, None]
            else:
                self.Tg = self.Bg = None

            lj = json.loads((scene_dir / "lights.json").read_text())
            self.ambient = _t(np.array((lj.get("ambient") or [0.0, 0.0, 0.0])[:3], np.float32), f32)
            self.lights = []
            for lg in lj.get("lights", []):
                ltype = str(lg.get("type", ""))
                col = _t(np.array(lg["color"][:3], np.float32), f32)
                if "Directional" in ltype:
                    d = torch.nn.functional.normalize(_t(np.array(lg["direction_world"][:3], np.float32), f32), dim=0)
                    self.lights.append(("dir", col, -d))
                elif "Point" in ltype or "Spot" in ltype:
                    pos = _t(np.array(lg["position_world"][:3], np.float32), f32)
                    self.lights.append(("point", col, pos))
            self._rays_cache = {}

        def _rays(self, K, H: int, W: int):
            key = (K, H, W)
            res = self._rays_cache.get(key)
            if res is None:
                fx, fy, cx, cy = K
                yy, xx = torch.meshgrid(
                    torch.arange(H, device=self.dev, dtype=f32),
                    torch.arange(W, device=self.dev, dtype=f32),
                    indexing="ij",
                )
                res = ((xx.reshape(-1) + 0.5 - cx) / fx, (yy.reshape(-1) + 0.5 - cy) / fy)
                self._rays_cache[key] = res
            return res

        def _bilin(self, tt, lev, uv):
            th, tw, to = self.lh[tt, lev], self.lw[tt, lev], self.loff[tt, lev]
            u = uv[:, 0] - torch.floor(uv[:, 0])
            v = uv[:, 1] - torch.floor(uv[:, 1])
            x = u * tw.to(f32) - 0.5
            y = v * th.to(f32) - 0.5
            x0 = torch.floor(x)
            y0 = torch.floor(y)
            ax = (x - x0)[:, None]
            ay = (y - y0)[:, None]
            x0i = x0.long()
            y0i = y0.long()
            xa = torch.remainder(x0i, tw)
            xb = torch.remainder(x0i + 1, tw)
            ya = torch.remainder(y0i, th)
            yb = torch.remainder(y0i + 1, th)
            b = self.buf
            return ((b[to + ya * tw + xa] * (1.0 - ax) + b[to + ya * tw + xb] * ax) * (1.0 - ay)
                    + (b[to + yb * tw + xa] * (1.0 - ax) + b[to + yb * tw + xb] * ax) * ay)

        def _sample(self, tt, uv, dux, duy, maxlev):
            tw0, th0 = self.lw[tt, 0].to(f32), self.lh[tt, 0].to(f32)
            rho = torch.maximum(
                torch.sqrt((dux[:, 0] * tw0) ** 2 + (dux[:, 1] * th0) ** 2),
                torch.sqrt((duy[:, 0] * tw0) ** 2 + (duy[:, 1] * th0) ** 2),
            )
            lod = torch.minimum(torch.log2(rho.clamp(min=1e-8)).clamp(min=0.0), (maxlev - 1).to(f32))
            l0 = torch.floor(lod).long()
            l1 = torch.minimum(l0 + 1, maxlev - 1)
            frac = (lod - l0.to(f32))[:, None]
            return self._bilin(tt, l0, uv) * (1.0 - frac) + self._bilin(tt, l1, uv) * frac

        @torch.no_grad()
        def shade(self, zbuf, tid, hit, poses_np, Twc_np, K, H: int, W: int):
            fx, fy, cx, cy = (float(v) for v in K)
            zbuf = zbuf.reshape(-1).to(f32)
            tid = tid.reshape(-1).long()
            hit = hit.reshape(-1).bool()

            Mi = torch.as_tensor(np.ascontiguousarray(poses_np, np.float32), device=self.dev, dtype=f32)
            Twc = torch.as_tensor(np.ascontiguousarray(Twc_np, np.float32), device=self.dev, dtype=f32)
            Rwc = Twc[:3, :3]
            cam_p = Twc[:3, 3]

            P = Mi[self.vobj]
            Vw = torch.einsum("nij,nj->ni", P[:, :3, :3], self.V) + P[:, :3, 3]
            Vc = (Vw - cam_p) @ Rwc

            tc = tid.clamp(min=0)
            o = self.tobj[tc]
            rx, ry = self._rays((fx, fy, cx, cy), H, W)
            zz = torch.where(hit, zbuf, torch.ones_like(zbuf))
            Ft = self.F[tc]
            pa = Vc[Ft[:, 0]]
            e0 = Vc[Ft[:, 1]] - pa
            e1 = Vc[Ft[:, 2]] - pa
            d00 = (e0 * e0).sum(1)
            d01 = (e0 * e1).sum(1)
            d11 = (e1 * e1).sum(1)
            den = d00 * d11 - d01 * d01
            good = den.abs() > 1e-12
            dens = torch.where(good, den, torch.ones_like(den))
            nrm = torch.cross(e0, e1, dim=1)
            npa = (nrm * pa).sum(1)

            def bary(rx_, ry_, z=None):
                if z is None:
                    dn = nrm[:, 0] * rx_ + nrm[:, 1] * ry_ + nrm[:, 2]
                    z = npa / torch.where(dn.abs() > 1e-12, dn, torch.ones_like(dn))
                e2 = torch.stack([rx_ * z, ry_ * z, z], dim=1) - pa
                d20 = (e2 * e0).sum(1)
                d21 = (e2 * e1).sum(1)
                return (d11 * d20 - d01 * d21) / dens, (d00 * d21 - d01 * d20) / dens

            w1, w2 = bary(rx, ry, zz)
            third = torch.full_like(den, 1.0 / 3.0)
            c1 = torch.where(good, w1.clamp(0.0, 1.0), third)
            c2 = torch.where(good, w2.clamp(0.0, 1.0), third)
            c0 = torch.where(good, (1.0 - c1 - c2).clamp(0.0, 1.0), third)
            Pc = torch.stack([rx * zz, ry * zz, zz], dim=1)

            cuv = self.uv[tc]
            uv = c0[:, None] * cuv[:, 0] + c1[:, None] * cuv[:, 1] + c2[:, None] * cuv[:, 2]
            base = self.base[tc]
            rough, metal, spec = self.rough[tc], self.metal[tc], self.spec[tc]
            emis = self.emis[tc]

            if self.ntex > 0:
                w1x, w2x = bary(rx + 1.0 / fx, ry)
                w1y, w2y = bary(rx, ry + 1.0 / fy)
                w1p, w2p = bary(rx, ry)
                gm = (good & hit)[:, None]
                dWx = torch.stack([w1x - w1p, w2x - w2p], dim=1) * gm
                dWy = torch.stack([w1y - w1p, w2y - w2p], dim=1) * gm
                dux = dWx[:, 0:1] * (cuv[:, 1] - cuv[:, 0]) + dWx[:, 1:2] * (cuv[:, 2] - cuv[:, 0])
                duy = dWy[:, 0:1] * (cuv[:, 1] - cuv[:, 0]) + dWy[:, 1:2] * (cuv[:, 2] - cuv[:, 0])

                tb = self.tb[tc]
                has_b = (tb >= 0) & hit
                tt_b = tb.clamp(min=0)
                maxl = torch.minimum(self.nlev[tt_b], self.engmips[tt_b])
                alb = torch.where(has_b[:, None], self._sample(tt_b, uv, dux, duy, maxl), base)
                if self.has_r:
                    trr = self.tr[tc]
                    z0 = torch.zeros_like(trr)
                    rough = torch.where((trr >= 0) & hit, self._bilin(trr.clamp(min=0), z0, uv)[:, 0], rough)
                if self.has_m:
                    tmm = self.tm[tc]
                    z0 = torch.zeros_like(tmm)
                    metal = torch.where((tmm >= 0) & hit, self._bilin(tmm.clamp(min=0), z0, uv)[:, 0], metal)
                if self.has_e:
                    tee = self.te[tc]
                    z0 = torch.zeros_like(tee)
                    emis = torch.where(((tee >= 0) & hit)[:, None], self._bilin(tee.clamp(min=0), z0, uv), emis)
            else:
                alb = base

            Rw = Mi[:, :3, :3][o]
            cn = self.cn[tc]
            nl = c0[:, None] * cn[:, 0] + c1[:, None] * cn[:, 1] + c2[:, None] * cn[:, 2]
            nw = torch.nn.functional.normalize(torch.einsum("nij,nj->ni", Rw, nl), dim=1)
            if self.has_n and self.Tg is not None:
                tnn = self.tn[tc]
                has_n = (tnn >= 0) & hit
                z0 = torch.zeros_like(tnn)
                ns = self._bilin(tnn.clamp(min=0), z0, uv)
                tw = torch.nn.functional.normalize(torch.einsum("nij,nj->ni", Rw, self.Tg[tc]), dim=1)
                bw = torch.nn.functional.normalize(torch.einsum("nij,nj->ni", Rw, self.Bg[tc]), dim=1)
                tv = ns * 2.0 - 1.0
                nn = torch.nn.functional.normalize(tw * tv[:, 0:1] + bw * tv[:, 1:2] + nw * tv[:, 2:3], dim=1)
                good_n = has_n & (tw.abs().sum(1) > 0) & (bw.abs().sum(1) > 0)
                nw = torch.where(good_n[:, None], nn, nw)

            Xw = Pc @ Rwc.T + cam_p
            Vd = torch.nn.functional.normalize(cam_p - Xw, dim=1)
            nw = torch.where(((nw * Vd).sum(1) < 0)[:, None], -nw, nw)

            dA = alb * (1.0 - metal)[:, None]
            F0 = (0.08 * spec * (1.0 - metal))[:, None] + alb * metal[:, None]
            NoV = (nw * Vd).sum(1).clamp(1e-6, 1.0)
            a_ = rough * rough
            a2 = a_ * a_
            k = (a_ + 2.0 * rough + 1.0) / 8.0
            dif = torch.zeros_like(alb)
            spc = torch.zeros_like(alb)
            for kind, E, lp in self.lights:
                if kind == "dir":
                    ld = lp.unsqueeze(0).expand_as(Xw)
                    att = 1.0
                else:
                    lvec = lp.unsqueeze(0) - Xw
                    dd = lvec.norm(dim=1, keepdim=True).clamp(min=1e-4)
                    ld = lvec / dd
                    att = 1.0 / (dd * dd)
                Hh = torch.nn.functional.normalize(ld + Vd, dim=1)
                NoL = (nw * ld).sum(1).clamp(0.0, 1.0)
                NoH = (nw * Hh).sum(1).clamp(1e-6, 1.0)
                VoH = (Vd * Hh).sum(1).clamp(1e-6, 1.0)
                Fr = F0 + (1.0 - F0) * torch.pow(2.0, (-5.55473 * VoH - 6.98316) * VoH)[:, None]
                n0 = NoH * NoH * (a2 - 1.0) + 1.0
                nom = (4.0 * math.pi * n0 * n0 * (NoV * (1.0 - k) + k) * (NoL * (1.0 - k) + k)).clamp(1e-6, 4.0 * math.pi)
                dif = dif + dA * E.unsqueeze(0) * (NoL / math.pi)[:, None] * att
                spc = spc + Fr * (a2 / nom * NoL)[:, None] * E.unsqueeze(0) * att

            col = emis + dif + spc + self.ambient.unsqueeze(0) * alb
            lit = ((col.clamp(0.0, 1.0) ** (1.0 / 2.2)) * 255.0 * hit[:, None]).add(0.5).clamp(0.0, 255.0).to(torch.uint8)
            depth = torch.where(hit, zbuf, torch.zeros_like(zbuf))
            return lit.view(H, W, 3), depth.view(H, W)

    return _Sapien3LitShader()


# ------------------------------------------------------------------ framed pickle IPC
def _send(stream, obj) -> None:
    raw = pickle.dumps(obj, protocol=4)
    stream.write(struct.pack("<Q", len(raw)) + raw)
    stream.flush()


def _recv(stream):
    head = stream.read(8)
    if not head:
        return None
    if len(head) < 8:
        raise EOFError("Truncated SAPIEN3 renderer packet header")
    length, = struct.unpack("<Q", head)
    data = stream.read(length)
    if len(data) != length:
        raise EOFError("Truncated SAPIEN3 renderer packet")
    return pickle.loads(data)


def _worker_main() -> None:
    protocol = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        from steward_npu.renderer_tex import paths

        sys.path.insert(0, str(paths.t2_source_dir()))
        import torch
        import torch_npu  # noqa: F401
        from proxy2real_render.ascrip_kernels.layout import BATCH_MAX_VIEWS
        from proxy2real_render.loaders.sapien import Episode
        from proxy2real_render.pipeline import Renderer
        from proxy2real_render.scene import CameraView, Frame, pose7_to_mat

        init = _recv(sys.stdin.buffer)
        if init is None:
            return
        mode = str(init.get("mode", "npu_tex"))
        cull = float(init.get("cull", 1.0))
        vendor = Path(init["vendor"])
        if not (vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
            raise RuntimeError(f"Compiled operators not found in {vendor}")
        if torch.npu.device_count() != 1:
            raise ValueError("Expected exactly one visible assigned Ascend device")
        torch.npu.set_device(0)
        torch.set_num_threads(2)

        episode = Episode(Path(init["pairs_root"]), Path(init["scenes_root"]), init["episode_id"],
                          benchmark="maniskill3")
        renderer = Renderer(episode, vendor)
        lit_shader = (_build_sapien3_lit_shader(episode.geometry, episode.scene.parent, torch.device("npu:0"))
                      if mode == "tex_lit" else None)
        _send(protocol, {
            "ready": True, "mode": mode, "device": "npu:0",
            "render_mode": f"{episode.render_mode}_{mode.upper()}" if mode != "npu_tex" else episode.render_mode,
            "physical_card": os.environ.get("NPU_DEVICE"),
        })

        index = 0
        while True:
            msg = _recv(sys.stdin.buffer)
            if msg is None:
                return
            poses = pose7_to_mat(np.asarray(msg["poses"], dtype=np.float64), normalize=False)
            views_in = msg["views"]
            # Group requested views by (height, width) because one ACLNN batch renders a single resolution
            by_size = {}
            for name, entry in views_in.items():
                hw = (int(entry["H"]), int(entry["W"]))
                by_size.setdefault(hw, []).append((name, entry))

            out_frames = {}
            with torch.no_grad():
                for (h, w), items in by_size.items():
                    for i in range(0, len(items), BATCH_MAX_VIEWS):
                        chunk = items[i:i + BATCH_MAX_VIEWS]
                        cviews = tuple(
                            CameraView(
                                name, tuple(float(v) for v in entry["K"]),
                                np.asarray(entry["Twc"], dtype=np.float64),
                                h, w, cull=cull, near=float(entry.get("near", episode.near if hasattr(episode, "near") else 0.01)),
                            )
                            for name, entry in chunk
                        )
                        images = renderer.render(renderer.prepare_views(Frame(index, poses, cviews)))
                        renderer.synchronize()
                        for (name, entry), img in zip(chunk, images, strict=True):
                            if lit_shader is not None:
                                tri_dev = img.triangle_raw.reshape(-1)
                                hit_dev = tri_dev != np.iinfo(np.int32).max
                                zbuf_np = img.depth_raw_bits.cpu().numpy().astype(np.int32, copy=False).view(np.float32)
                                zbuf_dev = torch.as_tensor(np.ascontiguousarray(zbuf_np), device=tri_dev.device, dtype=torch.float32)
                                lit_rgb, lit_depth = lit_shader.shade(
                                    zbuf_dev, tri_dev, hit_dev, poses,
                                    np.asarray(entry["Twc"], dtype=np.float64),
                                    tuple(float(v) for v in entry["K"]), h, w,
                                )
                                renderer.synchronize()
                                rgb = lit_rgb.cpu().numpy().reshape(h, w, 3)
                                depth = lit_depth.cpu().numpy().reshape(h, w)
                            else:
                                rgb = img.rgb.cpu().numpy().reshape(h, w, 3)
                                tri = img.triangle_raw.cpu().numpy().reshape(h, w)
                                depth = img.depth_raw_bits.cpu().numpy().astype(np.int32, copy=False).view(np.float32).reshape(h, w)
                                depth = np.where(tri != np.iinfo(np.int32).max, depth, 0.0).astype(np.float32)
                            out_frames[name] = (
                                (np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(), "u1", rgb.shape),
                                (np.ascontiguousarray(depth, dtype=np.float32).tobytes(), "<f4", depth.shape),
                            )
            _send(protocol, {"frames": out_frames})
            index += 1
    except Exception:
        traceback.print_exc()
        try:
            _send(protocol, {"error": traceback.format_exc()[-3000:]})
        except Exception:
            pass
        raise SystemExit(1)


class Sapien3Renderer:
    """Host-side handle for SAPIEN 3 NPU T2 (``npu_tex``) and T3 (``tex_lit``) rendering."""

    def __init__(self, scene, first_cam: dict, *, mode: str = "npu_tex",
                 hidden_ids=(), skip_names=(), cull: float = 1.0,
                 task: str = "live", name: str = "live_000", workdir: str | None = None):
        self.mode = mode
        self.root = Path(tempfile.mkdtemp(
            prefix="sapien3_npu_render_",
            dir=workdir or os.environ.get("SAPIEN3_NPU_RENDER_WORK"),
        ))
        self.export = Sapien3LiveExport(
            scene, hidden_ids=hidden_ids, skip_names=skip_names, near=float(first_cam.get("near", 0.01)),
        )
        pairs, scenes, ep_id = self.export.write(
            self.root, task, name, first_cam["name"], first_cam["W"], first_cam["H"],
            first_cam["K_mat"], first_cam["Twc"],
        )

        npu_src = os.environ.get("STEWARD_NPU_SRC")
        vendor = os.environ.get("STEWARD_NPU_TEX_VENDOR")
        if not npu_src:
            cand = Path(__file__).resolve().parents[2] / "npu" / "src"
            if cand.is_dir():
                npu_src = str(cand)
        if not npu_src or not vendor:
            if npu_src and npu_src not in sys.path:
                sys.path.insert(0, npu_src)
            import steward_npu
            from steward_npu.renderer_tex import paths

            npu_src = npu_src or str(Path(steward_npu.__file__).resolve().parents[1])
            vendor = vendor or str(paths.vendor_dir())
        py = os.environ.get("STEWARD_NPU_PYTHON") or sys.executable
        cann = os.environ.get("ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/cann-8.5.2")
        card = os.environ.get("NPU_DEVICE")
        if card is None or card == "":
            raise RuntimeError("NPU_DEVICE must name one physical NPU card index")

        cmd = (
            "set -eo pipefail; "
            "unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD VK_ICD_FILENAMES MUJOCO_GL PYOPENGL_PLATFORM ASCEND_VISIBLE_DEVICES; "
            f"source {shlex.quote(cann + '/set_env.sh')}; "
            f"export ASCEND_RT_VISIBLE_DEVICES={shlex.quote(str(card))}; "
            f"export LD_LIBRARY_PATH={shlex.quote(str(Path(py).resolve().parents[1] / 'lib'))}:${{LD_LIBRARY_PATH:-}}:/usr/local/Ascend/driver/lib64; "
            f"export PYTHONPATH={shlex.quote(npu_src + ':' + str(Path(__file__).resolve().parent))}; "
            "export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1; "
            f"source {shlex.quote(vendor + '/bin/set_env.bash')}; "
            f"exec {shlex.quote(py)} -u {shlex.quote(str(Path(__file__).resolve()))} --worker"
        )
        self._proc = subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        _send(self._proc.stdin, {
            "pairs_root": str(pairs), "scenes_root": str(scenes), "episode_id": ep_id,
            "mode": mode, "cull": cull, "vendor": vendor,
        })
        resp = _recv(self._proc.stdout)
        if not resp or "error" in resp or not resp.get("ready"):
            self.close()
            raise RuntimeError(f"SAPIEN 3 NPU renderer failed to initialize: {resp}")
        self.runtime = resp

    def render_views(self, views: dict) -> dict:
        """Render ``{cam: {K: (fx,fy,cx,cy), Twc: 4x4, H: int, W: int, near: float}}`` -> ``{cam: (rgb, depth_m)}``."""
        poses = self.export.poses()
        _send(self._proc.stdin, {"poses": poses, "views": views})
        resp = _recv(self._proc.stdout)
        if not resp or "error" in resp:
            raise RuntimeError(f"SAPIEN 3 NPU renderer error: {resp}")
        out = {}
        for name, ((rb, rdt, rsh), (db, ddt, dsh)) in resp["frames"].items():
            rgb = np.frombuffer(rb, dtype=np.dtype(rdt)).reshape(rsh).copy()
            depth = np.frombuffer(db, dtype=np.dtype(ddt)).reshape(dsh).copy()
            out[name] = (rgb, depth)
        return out

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        self._proc = None
        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except Exception:
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.stdout and not proc.stdout.closed:
            proc.stdout.close()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
