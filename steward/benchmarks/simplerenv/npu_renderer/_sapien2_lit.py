"""SAPIEN 2 PBR deferred lit shader on top of visibility (z-buffer + visible triangle IDs).

Runs on Ascend NPU (``torch_npu``), CUDA, or CPU using pure PyTorch tensor operations.
Implements the SAPIEN 2 deferred PBR lighting model (ambient + directional/point lights, GGX specular,
level-0 bilinear diffuse/emission/roughness/metallic/normal textures, vertex/flat normals, normal maps,
gamma 1/2.2), matching the reference SAPIEN 2 lit renderer.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def _srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _tri_tangents(V: torch.Tensor, F: torch.Tensor, uvc: torch.Tensor):
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = uvc[:, 1] - uvc[:, 0], uvc[:, 2] - uvc[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = det.abs() > 1e-12
    safe = torch.where(ok, det, torch.ones_like(det))
    tg = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / safe[:, None]
    bg = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / safe[:, None]
    return tg * ok[:, None], bg * ok[:, None]


def _normal_map(n0, Rw, tg_px, bg_px, ns, has):
    tw = torch.nn.functional.normalize(torch.einsum("nij,nj->ni", Rw, tg_px), dim=1)
    bw = torch.nn.functional.normalize(torch.einsum("nij,nj->ni", Rw, bg_px), dim=1)
    t = ns * 2.0 - 1.0
    nn = torch.nn.functional.normalize(tw * t[:, 0:1] + bw * t[:, 1:2] + n0 * t[:, 2:3], dim=1)
    good = has & (tw.abs().sum(1) > 0) & (bw.abs().sum(1) > 0)
    return torch.where(good[:, None], nn, n0)


def _load_rgb(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


class Sapien2LitShader:
    """Deferred PBR shading pass for a SAPIEN 2 scene (SimplerEnv / ManiSkill2)."""

    def __init__(self, pairs_dir: Path, scene_dir: Path, device: torch.device, *, far: float = 0.0):
        self.device = device
        self.far = float(far or 0.0)
        f32 = torch.float32

        def _t(arr, dtype=None):
            arr = np.ascontiguousarray(arr)
            return torch.as_tensor(arr, device=device, dtype=dtype) if dtype else torch.as_tensor(arr, device=device)

        with np.load(pairs_dir / "pack.npz", allow_pickle=False) as pk:
            self.V = _t(pk["V"].astype(np.float32), f32)
            self.F = _t(pk["F"].astype(np.int64), torch.long)
            self.vobj = _t(pk["vobj"].astype(np.int64), torch.long)
            self.tobj = _t(pk["tri_obj"].astype(np.int64), torch.long)
        with np.load(scene_dir / "texpack.npz", allow_pickle=False) as tp:
            uv = _t(tp["uv"].astype(np.float32), f32)
            vn = _t(tp["vn"].astype(np.float32), f32)
            frame = tp.get("normal_frame")
            self.uvc = uv[self.F]
            self.vnc = vn[self.F]
            self.tflat = _t(tp["tri_flat"].astype(bool), torch.bool) | (self.vnc.norm(dim=2).amin(1) < 0.5)
            tm_path = None
            for cand in ("tri_mat_resolved2.npy", "tri_mat_resolved.npy"):
                p = scene_dir / cand
                if p.is_file():
                    tm_path = p
                    break
            tm_np = np.load(tm_path) if tm_path is not None else tp["tri_mat"]
            tm = _t(tm_np.astype(np.int64), torch.long)

        mat_path = None
        for cand in ("materials_resolved2.json", "materials_resolved.json", "materials.json"):
            p = scene_dir / cand
            if p.is_file():
                mat_path = p
                break
        mats = json.loads(mat_path.read_text())["materials"]
        lights_json = json.loads((scene_dir / "lights.json").read_text())

        self.base = _t(np.array([m["base_color"][:3] for m in mats], np.float32), f32)[tm]
        self.rough = _t(np.array([m["roughness"] for m in mats], np.float32), f32)[tm]
        self.metal = _t(np.array([m["metallic"] for m in mats], np.float32), f32)[tm]
        self.spec = _t(np.array([m["specular"] for m in mats], np.float32), f32)[tm]
        self.emis = _t(np.array([(m.get("emission") or [0, 0, 0])[:3] for m in mats], np.float32), f32)[tm]

        files = {}
        slots = {k: [] for k in ("diffuse", "emis_tex", "rough_tex", "metal_tex", "normal_tex")}
        linear_slots = ("rough_tex", "metal_tex", "normal_tex")
        for slot, lst in slots.items():
            is_lin = slot in linear_slots
            for m in mats:
                d = m.get(slot)
                if d is None:
                    lst.append(-1)
                    continue
                fn = d.get("file") or ""
                if fn and not os.path.isabs(fn):
                    cand = scene_dir / fn
                    if cand.is_file():
                        fn = str(cand)
                if not fn or not os.path.isfile(fn):
                    lst.append(-1)
                    continue
                key = (fn, is_lin)
                if key not in files:
                    files[key] = len(files)
                lst.append(files[key])

        bufs, loff, lh, lw = [], [], [], []
        off = 0
        for fn, is_lin in files:
            im = _t(_load_rgb(fn), f32).div_(255.0)
            if not is_lin:
                im = _srgb_to_linear(im)
            h_, w_ = im.shape[:2]
            loff.append(off)
            lh.append(h_)
            lw.append(w_)
            bufs.append(im.reshape(-1, 3))
            off += h_ * w_
        self.ntex = len(files)
        if self.ntex:
            self.buf = torch.cat(bufs, dim=0)
            self.loff = _t(np.array(loff, np.int64), torch.long)
            self.lh = _t(np.array(lh, np.int64), torch.long)
            self.lw = _t(np.array(lw, np.int64), torch.long)

        self.ttex = _t(np.array(slots["diffuse"] + [-1], np.int64), torch.long)[tm]
        self.etex = _t(np.array(slots["emis_tex"] + [-1], np.int64), torch.long)[tm]
        self.rtex = _t(np.array(slots["rough_tex"] + [-1], np.int64), torch.long)[tm]
        self.mtex = _t(np.array(slots["metal_tex"] + [-1], np.int64), torch.long)[tm]
        self.ntex_ = _t(np.array(slots["normal_tex"] + [-1], np.int64), torch.long)[tm]
        self.has_etex = bool((self.etex >= 0).any().item())
        self.has_r = bool((self.rtex >= 0).any().item())
        self.has_m = bool((self.mtex >= 0).any().item())
        self.has_n = bool((self.ntex_ >= 0).any().item())
        if self.has_n:
            self.Tg, self.Bg = _tri_tangents(self.V, self.F, self.uvc)
            if frame is not None:
                self.Tg *= _t(np.where(frame & 1, -1., 1.)[:, None], f32)
                self.Bg *= _t(np.where(frame & 2, -1., 1.)[:, None], f32)
        else:
            self.Tg = self.Bg = None

        self.ambient = _t(np.array((lights_json.get("ambient") or [0.0, 0.0, 0.0])[:3], np.float32), f32)
        self.lights = []
        for lg in lights_json.get("lights", []):
            ltype = str(lg.get("type", ""))
            color = _t(np.array(lg["color"][:3], np.float32), f32)
            if "Directional" in ltype and "direction" in lg:
                d = torch.nn.functional.normalize(_t(np.array(lg["direction"][:3], np.float32), f32), dim=0)
                self.lights.append(("dir", color, -d))
            elif "Point" in ltype and "position" in lg:
                pos = _t(np.array(lg["position"][:3], np.float32), f32)
                self.lights.append(("point", color, pos))
        self._grid_cache = {}

    def _pixels(self, H: int, W: int):
        key = (H, W)
        grid = self._grid_cache.get(key)
        if grid is None:
            yy, xx = torch.meshgrid(
                torch.arange(H, device=self.device, dtype=torch.float32),
                torch.arange(W, device=self.device, dtype=torch.float32),
                indexing="ij",
            )
            grid = (xx.reshape(-1) + 0.5, yy.reshape(-1) + 0.5)
            self._grid_cache[key] = grid
        return grid

    def _sample0(self, uv: torch.Tensor, tc: torch.Tensor, tsel: torch.Tensor):
        t = tsel[tc]
        has = t >= 0
        tt = t.clamp(min=0)
        th, tw, to = self.lh[tt], self.lw[tt], self.loff[tt]
        u = uv[:, 0] - torch.floor(uv[:, 0])
        v = uv[:, 1] - torch.floor(uv[:, 1])
        x = u * tw.to(torch.float32) - 0.5
        y = v * th.to(torch.float32) - 0.5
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
        buf = self.buf
        c00 = buf[to + ya * tw + xa]
        c01 = buf[to + ya * tw + xb]
        c10 = buf[to + yb * tw + xa]
        c11 = buf[to + yb * tw + xb]
        col = (c00 * (1.0 - ax) + c01 * ax) * (1.0 - ay) + (c10 * (1.0 - ax) + c11 * ax) * ay
        return col, has

    @torch.no_grad()
    def shade(self, zbuf: torch.Tensor, tid: torch.Tensor, hit: torch.Tensor,
              poses_np: np.ndarray, Twc_np: np.ndarray, intrinsics: tuple[float, float, float, float],
              H: int, W: int):
        """Shade one view on-device from ACLNN visibility ``(zbuf, tid, hit)`` -> ``(rgb_u8, depth_f32, hit_mask)``."""
        f32 = torch.float32
        fx, fy, cx, cy = (float(v) for v in intrinsics)
        zbuf = zbuf.reshape(-1).to(f32)
        tid = tid.reshape(-1).long()
        hit = hit.reshape(-1).bool()
        if self.far > 0.0:
            hit = hit & (zbuf <= self.far)

        Mi = torch.as_tensor(np.ascontiguousarray(poses_np, np.float32), device=self.device, dtype=f32)
        Twc = torch.as_tensor(np.ascontiguousarray(Twc_np, np.float32), device=self.device, dtype=f32)
        Rwc = Twc[:3, :3]
        cam_p = Twc[:3, 3]

        P = Mi[self.vobj]
        Vw = torch.einsum("nij,nj->ni", P[:, :3, :3], self.V) + P[:, :3, 3]
        Vc = (Vw - cam_p) @ Rwc

        tc = tid.clamp(min=0)
        o = self.tobj[tc]
        px, py = self._pixels(H, W)
        zz = torch.where(hit, zbuf, torch.ones_like(zbuf))
        Pc = torch.stack([(px - cx) / fx * zz, (py - cy) / fy * zz, zz], dim=1)

        Ft = self.F[tc]
        pa = Vc[Ft[:, 0]]
        e0 = Vc[Ft[:, 1]] - pa
        e1 = Vc[Ft[:, 2]] - pa
        e2 = Pc - pa
        d00 = (e0 * e0).sum(1)
        d01 = (e0 * e1).sum(1)
        d11 = (e1 * e1).sum(1)
        d20 = (e2 * e0).sum(1)
        d21 = (e2 * e1).sum(1)
        den = d00 * d11 - d01 * d01
        good = den.abs() > 1e-12
        safe_den = torch.where(good, den, torch.ones_like(den))
        third = torch.full_like(den, 1.0 / 3.0)
        w1 = torch.where(good, ((d11 * d20 - d01 * d21) / safe_den).clamp(0.0, 1.0), third)
        w2 = torch.where(good, ((d00 * d21 - d01 * d20) / safe_den).clamp(0.0, 1.0), third)
        w0 = (1.0 - w1 - w2).clamp(0.0, 1.0)

        cuv = self.uvc[tc]
        uv0 = w0[:, None] * cuv[:, 0] + w1[:, None] * cuv[:, 1] + w2[:, None] * cuv[:, 2]

        rough, metal, spec = self.rough[tc], self.metal[tc], self.spec[tc]
        if self.ntex and self.has_r:
            c_, h_ = self._sample0(uv0, tc, self.rtex)
            rough = torch.where(h_, c_[:, 1], rough)
        if self.ntex and self.has_m:
            c_, h_ = self._sample0(uv0, tc, self.mtex)
            metal = torch.where(h_, c_[:, 2], metal)
        rough = rough * hit
        metal = metal * hit
        spec = spec * hit

        if self.ntex:
            c_, h_ = self._sample0(uv0, tc, self.ttex)
            alb_l = torch.where(h_[:, None], c_, self.base[tc]) * hit[:, None]
        else:
            alb_l = self.base[tc] * hit[:, None]
        if self.ntex and self.has_etex:
            c_, h_ = self._sample0(uv0, tc, self.etex)
            emis_l = torch.where(h_[:, None], c_, self.emis[tc]) * hit[:, None]
        else:
            emis_l = self.emis[tc] * hit[:, None]

        cn = self.vnc[tc]
        nl = w0[:, None] * cn[:, 0] + w1[:, None] * cn[:, 1] + w2[:, None] * cn[:, 2]
        Ro = Mi[o][:, :3, :3]
        nw = torch.einsum("nij,nj->ni", Ro, nl)
        nf_cam = torch.nn.functional.normalize(torch.cross(e0, e1, dim=1), dim=1)
        nface = nf_cam @ Rwc.T
        X = Pc @ Rwc.T + cam_p
        Vd = torch.nn.functional.normalize(cam_p - X, dim=1)
        nface = torch.where(((nface * Vd).sum(1) < 0)[:, None], -nface, nface)
        nw = torch.where(
            self.tflat[tc][:, None] | (nw.norm(dim=1, keepdim=True) < 1e-6),
            nface,
            torch.nn.functional.normalize(nw, dim=1),
        )
        if self.ntex and self.has_n and self.Tg is not None:
            c_, h_ = self._sample0(uv0, tc, self.ntex_)
            nw = _normal_map(nw, Ro, self.Tg[tc], self.Bg[tc], c_, h_ & hit)

        dalb = alb_l * (1.0 - metal)[:, None]
        F0 = (0.08 * spec * (1.0 - metal))[:, None] + alb_l * metal[:, None]
        a_ = rough * rough
        a2 = a_ * a_
        k = (a_ + 2.0 * rough + 1.0) / 8.0
        NoV = (nw * Vd).sum(1).clamp(1e-6, 1.0)
        ddiff = torch.zeros_like(alb_l)
        dspec = torch.zeros_like(alb_l)
        for kind, E, lp in self.lights:
            if kind == "dir":
                ld = lp.unsqueeze(0).expand_as(X)
                att = 1.0
            else:
                lvec = lp.unsqueeze(0) - X
                dd = lvec.norm(dim=1, keepdim=True).clamp(min=1e-4)
                ld = lvec / dd
                att = 1.0 / (dd * dd)
            Hh = ld + Vd
            h2 = (Hh * Hh).sum(1, keepdim=True)
            Hh = torch.where(h2 < 1e-6, torch.zeros_like(Hh), Hh / h2.clamp(min=1e-12).sqrt())
            NoH = (nw * Hh).sum(1).clamp(1e-6, 1.0)
            VoH = (Vd * Hh).sum(1).clamp(1e-6, 1.0)
            NoL = (nw * ld).sum(1).clamp(0.0, 1.0)
            Fr = F0 + (1.0 - F0) * torch.pow(2.0, (-5.55473 * VoH - 6.98316) * VoH)[:, None]
            n0 = NoH * NoH * (a2 - 1.0) + 1.0
            nom = (4.0 * math.pi * n0 * n0 * (NoV * (1.0 - k) + k) * (NoL * (1.0 - k) + k)).clamp(1e-6, 4.0 * math.pi)
            ddiff = ddiff + (NoL / math.pi)[:, None] * E * att
            dspec = dspec + Fr * (a2 / nom * NoL)[:, None] * E * att

        lin = emis_l + dalb * ddiff + dspec + self.ambient * alb_l
        lit = ((lin.clamp(0.0, 1.0) ** (1.0 / 2.2)) * 255.0 * hit[:, None]).add(0.5).clamp(0.0, 255.0).to(torch.uint8)
        depth = torch.where(hit, zbuf, torch.zeros_like(zbuf))
        return lit.view(H, W, 3), depth.view(H, W), hit.view(H, W)
