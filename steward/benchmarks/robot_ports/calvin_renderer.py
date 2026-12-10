"""Live PyBullet scene exporter and Ascend NPU T2/T3 renderer sidecar for CALVIN.

Supports arbitrary camera resolutions (including official 200x200 and 400x400) for both:
  - ``npu_tex`` (T2): Ascend NPU textured clay via ``proxy2real_render.loaders.calvin``
  - ``tex_lit`` (T3): Ascend NPU visibility + PyBullet-GL half-Lambert, specular, trilinear mip
    textures, and orthographic 4096^2 PCF shadow map
"""
from __future__ import annotations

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

# PyBullet EGL plugin default lighting and shadow-map parameters
LIGHT_POS = np.array([-5.0, -40.0, 200.0], dtype=np.float64)
SM_RES = 4096
SM_WORLD = 10.0
SM_NEAR = 1.0
SM_FAR = 300.0
SM_INT = 0.3
SHINY = 41.0
SPEC = 0.5
AMB = 0.5


def _plane_space1(n: np.ndarray) -> np.ndarray:
    if abs(float(n[2])) > 0.7071067811865475:
        a = n[1] * n[1] + n[2] * n[2]
        k = 1.0 / math.sqrt(a)
        return np.array([0.0, -n[2] * k, n[1] * k], dtype=np.float64)
    a = n[0] * n[0] + n[1] * n[1]
    k = 1.0 / math.sqrt(a)
    return np.array([-n[1] * k, n[0] * k, 0.0], dtype=np.float64)


def _fnormals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 1e-20, n / np.maximum(ln, 1e-20), 0.0)


def _prim_mesh_np(p, gt: int, dims, cyl_sections: int = 64):
    """Pure-numpy fallback primitive mesh generator (used when ``trimesh`` is not installed)."""
    if gt == p.GEOM_BOX:
        hx, hy, hz = float(dims[0]) * 0.5, float(dims[1]) * 0.5, float(dims[2]) * 0.5
        v = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ], dtype=np.float64)
        f = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ], dtype=np.int64)
    elif gt == p.GEOM_SPHERE:
        r = float(dims[0])
        stacks, slices = 16, 24
        vs, fs = [], []
        for i in range(stacks + 1):
            phi = math.pi * i / stacks
            sp, cp = math.sin(phi), math.cos(phi)
            for j in range(slices):
                th = 2.0 * math.pi * j / slices
                vs.append([r * sp * math.cos(th), r * sp * math.sin(th), r * cp])
        for i in range(stacks):
            for j in range(slices):
                jn = (j + 1) % slices
                a, b = i * slices + j, i * slices + jn
                c, d = (i + 1) * slices + j, (i + 1) * slices + jn
                fs.append([a, c, b])
                fs.append([b, c, d])
        v, f = np.asarray(vs, np.float64), np.asarray(fs, np.int64)
    elif gt == p.GEOM_CYLINDER:
        h, r = float(dims[0]), float(dims[1])
        n = cyl_sections
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        cx, cy = r * np.cos(ang), r * np.sin(ang)
        bot = np.stack([cx, cy, np.full(n, -0.5 * h)], axis=1)
        top = np.stack([cx, cy, np.full(n, 0.5 * h)], axis=1)
        v = np.vstack([bot, top, [[0.0, 0.0, -0.5 * h], [0.0, 0.0, 0.5 * h]]])
        cb, ct = 2 * n, 2 * n + 1
        fs = []
        for i in range(n):
            j = (i + 1) % n
            fs.append([i, j, n + j])
            fs.append([i, n + j, n + i])
            fs.append([cb, j, i])
            fs.append([ct, n + i, n + j])
        f = np.asarray(fs, np.int64)
    elif gt == p.GEOM_CAPSULE:
        h, r = float(dims[0]), float(dims[1])
        rings, slices = 8, 24
        vs = []
        for i in range(rings + 1):
            phi = 0.5 * math.pi * i / rings
            z = 0.5 * h + r * math.cos(phi)
            rr = r * math.sin(phi)
            for j in range(slices):
                th = 2.0 * math.pi * j / slices
                vs.append([rr * math.cos(th), rr * math.sin(th), z])
        for i in range(rings + 1):
            phi = 0.5 * math.pi + 0.5 * math.pi * i / rings
            z = -0.5 * h + r * math.cos(phi)
            rr = r * math.sin(phi)
            for j in range(slices):
                th = 2.0 * math.pi * j / slices
                vs.append([rr * math.cos(th), rr * math.sin(th), z])
        rows = 2 * (rings + 1)
        fs = []
        for i in range(rows - 1):
            for j in range(slices):
                jn = (j + 1) % slices
                a, b = i * slices + j, i * slices + jn
                c, d = (i + 1) * slices + j, (i + 1) * slices + jn
                fs.append([a, c, b])
                fs.append([b, c, d])
        v, f = np.asarray(vs, np.float64), np.asarray(fs, np.int64)
    else:
        return None
    cn = (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))[f]
    return v, f, cn


def _prim_mesh(p, gt: int, dims, cyl_sections: int = 64):
    try:
        import trimesh
    except ImportError:
        return _prim_mesh_np(p, gt, dims, cyl_sections=cyl_sections)

    if gt == p.GEOM_BOX:
        m = trimesh.creation.box(extents=dims[:3])
    elif gt == p.GEOM_SPHERE:
        m = trimesh.creation.icosphere(subdivisions=3, radius=dims[0])
    elif gt == p.GEOM_CYLINDER:
        m = trimesh.creation.cylinder(radius=dims[1], height=dims[0], sections=cyl_sections)
    elif gt == p.GEOM_CAPSULE:
        m = trimesh.creation.capsule(height=dims[0], radius=dims[1], count=[32, 32])
    else:
        return None
    v = np.asarray(m.vertices, np.float64)
    f = np.asarray(m.faces, np.int64)
    cn = (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))[f]
    return v, f, cn


def _load_obj_np(fn: str):
    from PIL import Image

    vs, vts, vns, faces = [], [], [], []
    mtllibs = []
    with open(fn, "r", errors="ignore") as fobj:
        for line in fobj:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("v "):
                parts = s.split()
                vs.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif s.startswith("vt "):
                parts = s.split()
                vts.append((float(parts[1]), float(parts[2])))
            elif s.startswith("vn "):
                parts = s.split()
                vns.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif s.startswith("mtllib "):
                mtllibs.append(s.split(None, 1)[1].strip())
            elif s.startswith("f "):
                toks = s.split()[1:]
                tri_verts = []
                for tok in toks:
                    sp = tok.split("/")
                    vi = int(sp[0])
                    vi = vi - 1 if vi > 0 else len(vs) + vi
                    ti = -1
                    if len(sp) > 1 and sp[1]:
                        ti = int(sp[1])
                        ti = ti - 1 if ti > 0 else len(vts) + ti
                    ni = -1
                    if len(sp) > 2 and sp[2]:
                        ni = int(sp[2])
                        ni = ni - 1 if ni > 0 else len(vns) + ni
                    tri_verts.append((vi, ti, ni))
                for k in range(1, len(tri_verts) - 1):
                    faces.append((tri_verts[0], tri_verts[k], tri_verts[k + 1]))

    if not faces:
        return []
    key_map = {}
    out_v, out_vt, out_vn, out_f = [], [], [], []
    has_vt = len(vts) > 0 and any(c[1] >= 0 for tri in faces for c in tri)
    has_vn = len(vns) > 0 and any(c[2] >= 0 for tri in faces for c in tri)
    for tri in faces:
        f_idx = []
        for key in tri:
            idx = key_map.get(key)
            if idx is None:
                idx = len(out_v)
                key_map[key] = idx
                out_v.append(vs[key[0]])
                if has_vt:
                    out_vt.append(vts[key[1]] if key[1] >= 0 else (0.0, 0.0))
                if has_vn:
                    out_vn.append(vns[key[2]] if key[2] >= 0 else (0.0, 0.0, 1.0))
            f_idx.append(idx)
        out_f.append(f_idx)

    img = None
    base_dir = os.path.dirname(fn)
    cand_mtls = [os.path.join(base_dir, m) for m in mtllibs] + [os.path.splitext(fn)[0] + ".mtl"]
    for mtl in cand_mtls:
        if not os.path.isfile(mtl):
            continue
        with open(mtl, "r", errors="ignore") as mf:
            for line in mf:
                if line.strip().startswith("map_Kd"):
                    tp = os.path.normpath(os.path.join(os.path.dirname(mtl), line.strip().split(None, 1)[1].strip()))
                    if os.path.isfile(tp):
                        img = Image.open(tp).convert("RGB")
                        break
        if img is not None:
            break

    V = np.asarray(out_v, np.float64)
    F = np.asarray(out_f, np.int64)
    uv = np.asarray(out_vt, np.float64) if has_vt else None
    vn = np.asarray(out_vn, np.float64) if has_vn else None
    return [(V, F, uv, vn, img, None)]


def _load_stl_np(fn: str):
    with open(fn, "rb") as fobj:
        data = fobj.read()
    if len(data) >= 84:
        ntri, = struct.unpack_from("<I", data, 80)
        if 84 + ntri * 50 == len(data) and ntri > 0:
            dt = np.dtype([("n", "<3f4"), ("v", "<3f4", (3,)), ("attr", "<u2")])
            arr = np.frombuffer(data, dtype=dt, count=ntri, offset=84)
            V = arr["v"].reshape(-1, 3).astype(np.float64)
            F = np.arange(len(V), dtype=np.int64).reshape(-1, 3)
            return [(V, F, None, None, None, None)]
    # ASCII STL fallback
    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not verts:
        return []
    V = np.asarray(verts, np.float64)
    F = np.arange((len(V) // 3) * 3, dtype=np.int64).reshape(-1, 3)
    return [(V, F, None, None, None, None)]


def _mesh_parts_tex(fn: str):
    try:
        import trimesh
    except ImportError:
        low = fn.lower()
        if low.endswith(".obj"):
            return _load_obj_np(fn)
        if low.endswith(".stl"):
            return _load_stl_np(fn)
        raise ImportError(f"trimesh is required to load mesh format {fn!r}")

    sc = trimesh.load(fn, force="scene", process=False)
    has_vn = fn.lower().endswith(".obj") and any(l.startswith("vn ") for l in open(fn, errors="ignore"))
    out = []
    for g in sc.dump(concatenate=False) if hasattr(sc, "dump") else [sc]:
        v = np.asarray(g.vertices, np.float64)
        f = np.asarray(g.faces, np.int64)
        uv = None
        img = None
        face_col = None
        vis = getattr(g, "visual", None)
        if vis is not None and vis.kind == "texture":
            mat = vis.material
            if vis.uv is not None:
                uv = np.asarray(vis.uv, np.float64)
            im = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)
            if im is not None:
                img = im
            else:
                dc = getattr(mat, "diffuse", None)
                if dc is None:
                    dc = getattr(mat, "baseColorFactor", None)
                if dc is not None:
                    face_col = np.tile(np.asarray(dc[:3], np.float64) / 255.0, (len(f), 1))
        elif vis is not None and vis.kind == "face":
            face_col = np.asarray(vis.face_colors[:, :3], np.float64) / 255.0
        vn = None
        if has_vn and hasattr(g, "_cache") and "vertex_normals" in g._cache.cache:
            cand = np.asarray(g._cache.cache["vertex_normals"], np.float64)
            if cand.shape == v.shape:
                vn = cand
        out.append((v, f, uv, vn, img, face_col))
    return out


def _body_link_names(p, uid: int, cid: int):
    bi = p.getBodyInfo(uid, physicsClientId=cid)
    base = bi[0].decode() or "base"
    body = bi[1].decode() or f"body{uid}"
    lnames = {-1: base}
    for j in range(p.getNumJoints(uid, physicsClientId=cid)):
        lnames[j] = p.getJointInfo(uid, j, physicsClientId=cid)[12].decode()
    return body, lnames


def _link_pose7(p, uid: int, link: int, cid: int) -> np.ndarray:
    """World pose of the URDF link frame as ``[px, py, pz, qw, qx, qy, qz]``."""
    if link < 0:
        pos, orn = p.getBasePositionAndOrientation(uid, physicsClientId=cid)
        di = p.getDynamicsInfo(uid, -1, physicsClientId=cid)
        ip, io = p.invertTransform(di[3], di[4])
        pos, orn = p.multiplyTransforms(pos, orn, ip, io)
    else:
        ls = p.getLinkState(uid, link, computeForwardKinematics=True, physicsClientId=cid)
        pos, orn = ls[4], ls[5]
    # PyBullet quaternion is (x, y, z, w); pose7 convention is (w, x, y, z)
    return np.array([pos[0], pos[1], pos[2], orn[3], orn[0], orn[1], orn[2]], dtype=np.float64)


def camera_params(p, env, cam_obj, cid: int) -> dict:
    """Live ``K`` (fx, fy, cx, cy), ``Twc`` (4x4 OpenCV), ``H``, ``W``, ``near``, ``far`` for one CALVIN camera."""
    w, h = int(cam_obj.width), int(cam_obj.height)
    near, far = float(cam_obj.nearval), float(cam_obj.farval)
    fov = float(cam_obj.fov)
    fy = 0.5 * h / math.tan(math.radians(fov) / 2.0)
    aspect = float(getattr(cam_obj, "aspect", w / float(h)))
    fx = fy * (w / float(h)) / aspect if aspect > 0 else fy
    if cam_obj.name == "static":
        view = p.computeViewMatrix(
            cameraEyePosition=list(cam_obj.look_from),
            cameraTargetPosition=list(cam_obj.look_at),
            cameraUpVector=list(cam_obj.up_vector),
            physicsClientId=cid,
        )
    else:
        robot_uid = env.robot.robot_uid
        jmap = {p.getJointInfo(robot_uid, j, physicsClientId=cid)[12].decode(): j
                for j in range(p.getNumJoints(robot_uid, physicsClientId=cid))}
        lk = jmap.get("gripper_cam", getattr(cam_obj, "gripper_cam_link", -1))
        pos, orn = p.getLinkState(robot_uid, lk, physicsClientId=cid)[:2]
        R = np.array(p.getMatrixFromQuaternion(orn), np.float64).reshape(3, 3)
        pos_a = np.asarray(pos, np.float64)
        view = p.computeViewMatrix(pos_a.tolist(), (pos_a + R[:, 1]).tolist(), (-R[:, 2]).tolist(),
                                   physicsClientId=cid)
    vw2c = np.array(view, np.float64).reshape(4, 4).T
    twc = np.linalg.inv(vw2c) @ GL_TO_CV
    return {
        "K": (float(fx), float(fy), w / 2.0, h / 2.0),
        "Twc": twc,
        "H": h,
        "W": w,
        "near": near,
        "far": far,
    }


class CalvinLiveExport:
    """Exports a live CALVIN PyBullet scene to ``bench_pairs-v1`` + ``texpack.npz`` and tracks live poses/colors."""

    def __init__(self, env, p, cid: int, cams: dict):
        self.env, self.p, self.cid, self.cams = env, p, cid, cams
        uids = [p.getBodyUniqueId(i, physicsClientId=cid) for i in range(p.getNumBodies(physicsClientId=cid))]
        uids.sort()
        robot_uid = env.robot.robot_uid
        obj_uids = {o.uid for o in getattr(env.scene, "movable_objects", {}).values()} if isinstance(
            getattr(env.scene, "movable_objects", None), dict
        ) else {o.uid for o in getattr(env.scene, "movable_objects", [])}

        Vs, Fs, vobj, tobj, ta, tg = [], [], [], [], [], []
        UV, CN, TID, BASE = [], [], [], []
        ent_key, ent_names, ent_cls = [], [], []
        tex_paths, tex_imgs = [], []
        nv = 0
        vs_i = 0

        for uid in uids:
            body, lnames = _body_link_names(p, uid, cid)
            for vd in p.getVisualShapeData(uid, physicsClientId=cid):
                link, gt, dims, fn, lpos, lorn, rgba = vd[1], vd[2], vd[3], vd[4], vd[5], vd[6], vd[7]
                if rgba[3] < 0.01:
                    continue
                R = np.array(p.getMatrixFromQuaternion(lorn), np.float64).reshape(3, 3)
                t = np.asarray(lpos, np.float64)
                key = (uid, link)
                if key not in ent_key:
                    ent_key.append(key)
                    is_cyl = (uid != robot_uid and body.startswith("body") and gt == p.GEOM_CYLINDER)
                    ename = "robot_base_cylinder/base" if is_cyl else f"{body}/{lnames[link]}"
                    ent_names.append(ename)
                    ent_cls.append(1 if (uid == robot_uid or is_cyl) else (2 if uid in obj_uids else 0))
                e = ent_key.index(key)

                if gt == p.GEOM_MESH:
                    fn_s = fn.decode() if isinstance(fn, bytes) else str(fn)
                    sc_ = np.asarray(dims[:3], np.float64)
                    mp = _mesh_parts_tex(fn_s)
                    img0 = next((m[4] for m in mp if m[4] is not None), None)
                    tid_file = -1
                    if img0 is not None:
                        mtlf = os.path.splitext(fn_s)[0] + ".mtl"
                        tp = None
                        if os.path.isfile(mtlf):
                            for line in open(mtlf, errors="ignore"):
                                if line.strip().startswith("map_Kd"):
                                    tp = os.path.normpath(os.path.join(os.path.dirname(fn_s),
                                                                       line.split(None, 1)[1].strip()))
                                    break
                        tp = tp or f"{fn_s}#embedded"
                        if tp not in tex_paths:
                            tex_paths.append(tp)
                            tex_imgs.append(np.ascontiguousarray(np.asarray(img0.convert("RGB"), np.uint8)))
                        tid_file = tex_paths.index(tp)
                    for V, F, uv, vn, _im, face_col in mp:
                        if len(F) == 0:
                            continue
                        Vl = (V * sc_) @ R.T + t
                        cn = vn[F] if vn is not None else np.repeat(_fnormals(V * sc_, F)[:, None], 3, 1)
                        cn = cn @ R.T
                        cuv = uv[F] if (uv is not None and tid_file >= 0) else np.zeros((len(F), 3, 2))
                        col = (np.tile([1.0, 1.0, 1.0], (len(F), 1)) if face_col is None else face_col) * np.asarray(
                            rgba[:3], np.float64
                        )
                        Vs.append(Vl)
                        Fs.append(F + nv)
                        vobj.append(np.full(len(V), e))
                        tobj.append(np.full(len(F), e))
                        ta.append(col)
                        tg.append(np.full(len(F), vs_i))
                        UV.append(cuv)
                        CN.append(cn)
                        TID.append(np.full(len(F), tid_file if uv is not None else -1))
                        BASE.append(np.tile(np.asarray(rgba, np.float64), (len(F), 1)))
                        nv += len(V)
                else:
                    prim = _prim_mesh(p, gt, dims)
                    if prim is None:
                        continue
                    V, F, cn = prim
                    Vs.append(V @ R.T + t)
                    Fs.append(F + nv)
                    vobj.append(np.full(len(V), e))
                    tobj.append(np.full(len(F), e))
                    ta.append(np.tile(np.asarray(rgba[:3], np.float64), (len(F), 1)))
                    tg.append(np.full(len(F), vs_i))
                    UV.append(np.zeros((len(F), 3, 2)))
                    CN.append(cn @ R.T)
                    TID.append(np.full(len(F), -1))
                    BASE.append(np.tile(np.asarray(rgba, np.float64), (len(F), 1)))
                    nv += len(V)
                vs_i += 1

        self.ent_key = ent_key
        self.ent_names = ent_names
        self.ent_cls = np.array(ent_cls, dtype=np.int32)
        near = float(min(float(c.nearval) for c in cams.values()))
        self.V = np.concatenate(Vs)
        self.F = np.concatenate(Fs).astype(np.int32)
        self.vobj = np.concatenate(vobj).astype(np.int32)
        self.tri_obj = np.concatenate(tobj).astype(np.int32)
        self.tri_albedo = np.concatenate(ta).astype(np.float32)
        self.tri_geom = np.concatenate(tg).astype(np.int32)
        self.uv = np.concatenate(UV).astype(np.float32)
        cn_all = np.concatenate(CN)
        cn_all /= np.maximum(np.linalg.norm(cn_all, axis=-1, keepdims=True), 1e-12)
        self.corner_n = cn_all.astype(np.float32)
        self.tri_tex = np.concatenate(TID).astype(np.int32)
        self.tri_rgba = np.concatenate(BASE).astype(np.float32)
        self.tex_imgs = tex_imgs
        self.near = near

        # Base entity RGB palette + live light tracking
        self._base_rgb = np.ones((len(ent_names), 3), dtype=np.float32)
        owners, first = np.unique(self.tri_obj, return_index=True)
        self._base_rgb[owners] = self.tri_rgba[first, :3]
        ek = {k: i for i, k in enumerate(ent_key)}
        self._lights = []
        raw_lights = getattr(env.scene, "lights", None)
        if isinstance(raw_lights, dict):
            raw_lights = list(raw_lights.values())
        for lg in (raw_lights or []):
            idx = ek.get((lg.uid, lg.link_id), -1)
            if idx >= 0:
                self._lights.append((idx, lg))

    def poses(self) -> np.ndarray:
        return np.stack([_link_pose7(self.p, uid, link, self.cid) for uid, link in self.ent_key])

    def ent_rgb(self) -> np.ndarray:
        rgb = self._base_rgb.copy()
        for idx, lg in self._lights:
            # calvin_env's Light.state is a LightState enum (always truthy); its value is 0 (off) or 1 (on)
            state = getattr(lg, "state", 0)
            on = bool(getattr(state, "value", state))
            col = getattr(lg, "color_on" if on else "color_off", None)
            if col is not None:
                rgb[idx] = np.asarray(col[:3], dtype=np.float32)
        return rgb

    def write(self, root: Path) -> tuple[Path, Path, str]:
        """Write ``bench_pairs-v1`` + ``texpack.npz`` into ``root`` and return ``(pairs_root, scenes_root, ep_id)``."""
        pairs = root / "pairs"
        scenes = root / "scenes"
        suite, task, demo = "live", "live", "live_000"
        ep_id = f"{suite}/{task}/{demo}"
        geom_dir = pairs / "geom" / "live_scene"
        ep_dir = pairs / ep_id
        tex_dir = scenes / "live_scene"
        geom_dir.mkdir(parents=True, exist_ok=True)
        ep_dir.mkdir(parents=True, exist_ok=True)
        tex_dir.mkdir(parents=True, exist_ok=True)

        pack_path = geom_dir / "pack.npz"
        np.savez_compressed(
            pack_path,
            V=self.V, F=self.F, vobj=self.vobj, tri_obj=self.tri_obj,
            tri_albedo=self.tri_albedo, tri_geom=self.tri_geom,
            obj_inst=np.arange(len(self.ent_names), dtype=np.int32),
            ent_names=np.array(self.ent_names), ent_cls=self.ent_cls,
            near=np.float64(self.near),
        )
        tp = dict(
            uv=self.uv, corner_n=self.corner_n, tri_tex=self.tri_tex,
            tri_rgba=self.tri_rgba, tri_part=self.tri_geom, ntex=np.int32(len(self.tex_imgs)),
        )
        for i, im in enumerate(self.tex_imgs):
            tp[f"tex{i}"] = im
        np.savez_compressed(tex_dir / "texpack.npz", **tp)

        np.save(ep_dir / "ent_pose.npy", self.poses()[None].astype(np.float32))
        cams_meta = {}
        cams_arrays = {}
        for name, cobj in self.cams.items():
            cp = camera_params(self.p, self.env, cobj, self.cid)
            fx, fy, cx, cy = cp["K"]
            Kmat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            cams_meta[name] = dict(H=cp["H"], W=cp["W"], near=cp["near"], far=cp["far"])
            cams_arrays[f"{name}/K"] = Kmat
            cams_arrays[f"{name}/Twc_cv"] = cp["Twc"][None]
        np.savez(ep_dir / "cams.npz", **cams_arrays)
        meta = dict(
            format="bench_pairs-v1", bench="calvin", suite=suite, task=task, demo=demo,
            pack="geom/live_scene/pack.npz", num_frames=1,
            entities=[{"name": n} for n in self.ent_names],
            cams=cams_meta, lights=[],
        )
        (ep_dir / "meta.json").write_text(json.dumps(meta))
        return pairs, scenes, ep_id


# ------------------------------------------------------------------ worker-side T3 lit + shadow shader
def _build_calvin_lit_shader(pack_path: Path, texpack_path: Path, device):
    import torch

    f32 = torch.float32

    class _CalvinLitShader:
        def __init__(self):
            z = np.load(pack_path, allow_pickle=False)
            t = np.load(texpack_path, allow_pickle=False)
            self.dev = device

            def _t(x, dt):
                return torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=device)

            self.V = _t(z["V"].astype(np.float32), f32)
            self.F = _t(z["F"].astype(np.int64), torch.long)
            self.vobj = _t(z["vobj"].astype(np.int64), torch.long)
            self.tobj = _t(z["tri_obj"].astype(np.int64), torch.long)
            self.V_cpu = torch.as_tensor(np.ascontiguousarray(z["V"].astype(np.float32)), dtype=f32)
            self.F_cpu = torch.as_tensor(np.ascontiguousarray(z["F"].astype(np.int64)), dtype=torch.long)
            self.vobj_cpu = torch.as_tensor(np.ascontiguousarray(z["vobj"].astype(np.int64)), dtype=torch.long)
            self.tobj_cpu = torch.as_tensor(np.ascontiguousarray(z["tri_obj"].astype(np.int64)), dtype=torch.long)

            ent_names = [str(x) for x in z["ent_names"]]
            self.plane_ent = ent_names.index("plane/planeLink") if "plane/planeLink" in ent_names else -1
            self.vm_cpu = self.vobj_cpu != self.plane_ent
            self.Fk_cpu = self.F_cpu[self.tobj_cpu != self.plane_ent]

            self.uv = _t(t["uv"].astype(np.float32), f32)
            self.cn = _t(t["corner_n"].astype(np.float32), f32)
            self.ttex = _t(t["tri_tex"].astype(np.int64), torch.long)

            bufs, loff, lh, lw, nl = [], [], [], [], []
            off = 0
            ntex = int(t["ntex"])
            L = 12
            for i in range(ntex):
                im = _t(t[f"tex{i}"].astype(np.float32), f32).permute(2, 0, 1)[None] / 255.0
                oo, hh, ww = [], [], []
                while True:
                    h_, w_ = im.shape[2:]
                    oo.append(off)
                    hh.append(h_)
                    ww.append(w_)
                    bufs.append(im[0].permute(1, 2, 0).reshape(-1, 3))
                    off += h_ * w_
                    if (h_ == 1 and w_ == 1) or len(oo) == L:
                        break
                    im = torch.nn.functional.interpolate(im, size=(max(h_ // 2, 1), max(w_ // 2, 1)), mode="area")
                nl.append(len(oo))
                pad = L - len(oo)
                loff.append(oo + [oo[-1]] * pad)
                lh.append(hh + [hh[-1]] * pad)
                lw.append(ww + [ww[-1]] * pad)
            self.ntex = ntex
            if ntex > 0:
                self.buf = torch.cat(bufs, dim=0)
                self.loff = _t(np.array(loff, np.int64), torch.long)
                self.lh = _t(np.array(lh, np.int64), torch.long)
                self.lw = _t(np.array(lw, np.int64), torch.long)
                self.nlev = _t(np.array(nl, np.int64), torch.long)

            ld = LIGHT_POS / np.linalg.norm(LIGHT_POS)
            up = _plane_space1(ld)
            f_axis = -ld
            sx = np.cross(f_axis, up)
            sx /= np.linalg.norm(sx)
            uy = np.cross(sx, f_axis)
            lm = np.stack([sx, uy, f_axis]).astype(np.float32)
            self.LM = _t(lm, f32)
            self.Leye = _t(LIGHT_POS.astype(np.float32), f32)
            self.LM_cpu = torch.as_tensor(lm, dtype=f32)
            self.Leye_cpu = torch.as_tensor(LIGHT_POS.astype(np.float32), dtype=f32)
            self.Ld = _t(ld.astype(np.float32), f32)
            self.Lpos = _t(LIGHT_POS.astype(np.float32), f32)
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
                rx = (xx.reshape(-1) + 0.5 - cx) / fx
                ry = (yy.reshape(-1) + 0.5 - cy) / fy
                res = (rx, ry)
                self._rays_cache[key] = res
            return res

        def _bil(self, tt, lev, u, v):
            th, tw, to = self.lh[tt, lev], self.lw[tt, lev], self.loff[tt, lev]
            x = u * tw.to(f32) - 0.5
            y = (1.0 - v) * th.to(f32) - 0.5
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
            bf = self.buf
            return ((bf[to + ya * tw + xa] * (1.0 - ax) + bf[to + ya * tw + xb] * ax) * (1.0 - ay)
                    + (bf[to + yb * tw + xa] * (1.0 - ax) + bf[to + yb * tw + xb] * ax) * ay)

        def _shadow_map_cpu(self, poses_np: np.ndarray):
            P = torch.as_tensor(np.ascontiguousarray(poses_np, np.float32), dtype=f32)[self.vobj_cpu]
            Vw = torch.einsum("nij,nj->ni", P[:, :3, :3], self.V_cpu) + P[:, :3, 3]
            Lv = (Vw - self.Leye_cpu) @ self.LM_cpu.T
            tu = (Lv[:, 0] / SM_WORLD * 0.5 + 0.5) * SM_RES
            tv = (Lv[:, 1] / SM_WORLD * 0.5 + 0.5) * SM_RES
            z01 = (Lv[:, 2] - SM_NEAR) / (SM_FAR - SM_NEAR)
            x0 = int(torch.floor(tu[self.vm_cpu].min()).item()) - 2
            y0 = int(torch.floor(tv[self.vm_cpu].min()).item()) - 2
            w = max(1, int(torch.ceil(tu[self.vm_cpu].max()).item()) + 2 - x0)
            h = max(1, int(torch.ceil(tv[self.vm_cpu].max()).item()) + 2 - y0)
            tu = tu - x0
            tv = tv - y0
            Fk = self.Fk_cpu
            ua, ub, uc = tu[Fk[:, 0]], tu[Fk[:, 1]], tu[Fk[:, 2]]
            va, vb, vc = tv[Fk[:, 0]], tv[Fk[:, 1]], tv[Fk[:, 2]]
            area = (ub - ua) * (vc - va) - (uc - ua) * (vb - va)
            xs = torch.clamp(torch.ceil(torch.minimum(ua, torch.minimum(ub, uc)) - 0.5), min=0).long()
            xe = torch.clamp(torch.floor(torch.maximum(ua, torch.maximum(ub, uc)) - 0.5), max=w - 1).long()
            ys = torch.clamp(torch.ceil(torch.minimum(va, torch.minimum(vb, vc)) - 0.5), min=0).long()
            ye = torch.clamp(torch.floor(torch.maximum(va, torch.maximum(vb, vc)) - 0.5), max=h - 1).long()
            bw, bh = xe - xs + 1, ye - ys + 1
            idx = torch.nonzero((area < 0) & (bw > 0) & (bh > 0)).flatten()
            if idx.numel() == 0:
                sm = torch.ones((h * w,), dtype=f32, device=self.dev)
                return dict(z=sm, x0=x0, y0=y0, w=w, h=h)
            bw, bh, xs, ys = bw[idx], bh[idx], xs[idx], ys[idx]
            cnt = bw * bh
            tri = torch.repeat_interleave(torch.arange(idx.numel()), cnt)
            off = torch.cumsum(cnt, 0) - cnt
            loc = torch.arange(int(cnt.sum().item())) - off[tri]
            w_ = bw[tri]
            x = xs[tri] + loc % w_
            y = ys[tri] + loc // w_
            g = idx[tri]
            px = x.to(f32) + 0.5
            py = y.to(f32) + 0.5
            inv = 1.0 / area[g]
            w0 = ((ub[g] - px) * (vc[g] - py) - (uc[g] - px) * (vb[g] - py)) * inv
            w1 = ((uc[g] - px) * (va[g] - py) - (ua[g] - px) * (vc[g] - py)) * inv
            w2 = 1.0 - w0 - w1
            m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            g = g[m]
            zz = w0[m] * z01[Fk[g, 0]] + w1[m] * z01[Fk[g, 1]] + w2[m] * z01[Fk[g, 2]]
            sm = torch.full((h * w,), 1.0, dtype=f32).scatter_reduce(
                0, y[m] * w + x[m], zz, "amin", include_self=True,
            )
            sm = (torch.round(sm.clamp(0.0, 1.0) * 65535.0) / 65535.0).to(self.dev)
            return dict(z=sm, x0=x0, y0=y0, w=w, h=h)

        def _visibility(self, sm: dict, X: torch.Tensor) -> torch.Tensor:
            Lv = (X - self.Leye) @ self.LM.T
            x = (Lv[:, 0] / SM_WORLD * 0.5 + 0.5) * SM_RES - sm["x0"] - 0.5
            y = (Lv[:, 1] / SM_WORLD * 0.5 + 0.5) * SM_RES - sm["y0"] - 0.5
            ref = (Lv[:, 2] - SM_NEAR) / (SM_FAR - SM_NEAR)
            x0 = torch.floor(x)
            y0 = torch.floor(y)
            ax = x - x0
            ay = y - y0
            x0i = x0.long()
            y0i = y0.long()
            w, h = sm["w"], sm["h"]

            def tap(xi, yi):
                inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
                st = sm["z"][yi.clamp(0, h - 1) * w + xi.clamp(0, w - 1)]
                return torch.where(inside, (ref <= st).to(f32), torch.ones_like(ref))

            return ((tap(x0i, y0i) * (1.0 - ax) + tap(x0i + 1, y0i) * ax) * (1.0 - ay)
                    + (tap(x0i, y0i + 1) * (1.0 - ax) + tap(x0i + 1, y0i + 1) * ax) * ay)

        @torch.no_grad()
        def shade(self, zbuf, tid, hit, poses_np, ent_rgb_np, Twc_np, K, H: int, W: int, far: float):
            fx, fy, cx, cy = (float(v) for v in K)
            zbuf = zbuf.reshape(-1).to(f32)
            tid = tid.reshape(-1).long()
            hit = hit.reshape(-1).bool() & (zbuf <= float(far))

            Mi = torch.as_tensor(np.ascontiguousarray(poses_np, np.float32), device=self.dev, dtype=f32)
            Twc = torch.as_tensor(np.ascontiguousarray(Twc_np, np.float32), device=self.dev, dtype=f32)
            ent_rgb = torch.as_tensor(np.ascontiguousarray(ent_rgb_np, np.float32), device=self.dev, dtype=f32)
            Rwc = Twc[:3, :3]
            cam_p = Twc[:3, 3]

            P = Mi[self.vobj]
            Vw = torch.einsum("nij,nj->ni", P[:, :3, :3], self.V) + P[:, :3, 3]
            Vc = (Vw - cam_p) @ Rwc

            rx, ry = self._rays((fx, fy, cx, cy), H, W)
            tc = tid.clamp(min=0)
            ent = self.tobj[tc]
            Fg = self.F[tc]
            pa = Vc[Fg[:, 0]]
            e0 = Vc[Fg[:, 1]] - pa
            e1 = Vc[Fg[:, 2]] - pa
            zz = torch.where(hit, zbuf, torch.ones_like(zbuf))
            q = torch.stack([rx * zz, ry * zz, zz], dim=1)
            d00 = (e0 * e0).sum(1)
            d01 = (e0 * e1).sum(1)
            d11 = (e1 * e1).sum(1)
            den = d00 * d11 - d01 * d01
            good = den.abs() > 1e-12
            dn = torch.where(good, den, torch.ones_like(den))

            def bary(pt):
                e2 = pt - pa
                d20 = (e2 * e0).sum(1)
                d21 = (e2 * e1).sum(1)
                return (d11 * d20 - d01 * d21) / dn, (d00 * d21 - d01 * d20) / dn

            n = torch.cross(e0, e1, dim=1)
            dpl = (n * pa).sum(1)

            def onplane(rx_, ry_):
                dd = n[:, 0] * rx_ + n[:, 1] * ry_ + n[:, 2]
                dd = torch.where(dd.abs() > 1e-12, dd, torch.full_like(dd, 1e-12))
                zq = dpl / dd
                return torch.stack([rx_ * zq, ry_ * zq, zq], dim=1)

            w1, w2 = bary(q)
            third = torch.full_like(w1, 1.0 / 3.0)
            w1c = torch.where(good, w1.clamp(0.0, 1.0), third)
            w2c = torch.where(good, w2.clamp(0.0, 1.0), third)
            w0c = (1.0 - w1c - w2c).clamp(0.0, 1.0)
            cuv = self.uv[tc]
            uv = w0c[:, None] * cuv[:, 0] + w1c[:, None] * cuv[:, 1] + w2c[:, None] * cuv[:, 2]

            if self.ntex > 0:
                def uvf(a1, a2):
                    return (1.0 - a1 - a2)[:, None] * cuv[:, 0] + a1[:, None] * cuv[:, 1] + a2[:, None] * cuv[:, 2]

                a1, a2 = bary(onplane(rx, ry))
                u0 = uvf(a1, a2)
                a1x, a2x = bary(onplane(rx + 1.0 / fx, ry))
                dux = torch.where((good & hit)[:, None], uvf(a1x, a2x) - u0, torch.zeros_like(u0))
                a1y, a2y = bary(onplane(rx, ry + 1.0 / fy))
                duy = torch.where((good & hit)[:, None], uvf(a1y, a2y) - u0, torch.zeros_like(u0))
                t = self.ttex[tc]
                has = (t >= 0) & hit
                tt = t.clamp(min=0)
                tw0, th0 = self.lw[tt, 0].to(f32), self.lh[tt, 0].to(f32)
                rx_ = torch.sqrt((dux[:, 0] * tw0) ** 2 + (dux[:, 1] * th0) ** 2)
                ry_ = torch.sqrt((duy[:, 0] * tw0) ** 2 + (duy[:, 1] * th0) ** 2)
                lod = torch.log2(torch.maximum(rx_, ry_).clamp(min=1e-8)).clamp(min=0.0)
                mx = self.nlev[tt] - 1
                l0 = torch.minimum(torch.floor(lod).long(), mx)
                l1 = torch.minimum(l0 + 1, mx)
                frac = (lod - l0.to(f32)).clamp(0.0, 1.0)[:, None]
                u_ = uv[:, 0] - torch.floor(uv[:, 0])
                v_ = uv[:, 1] - torch.floor(uv[:, 1])
                col = self._bil(tt, l0, u_, v_) * (1.0 - frac) + self._bil(tt, l1, u_, v_) * frac
                alb = torch.where(has[:, None], col, torch.ones_like(col)) * ent_rgb[ent] * hit[:, None]
            else:
                alb = ent_rgb[ent] * hit[:, None]

            Ro = Mi[ent][:, :3, :3]
            cn = self.cn[tc]
            nl = w0c[:, None] * cn[:, 0] + w1c[:, None] * cn[:, 1] + w2c[:, None] * cn[:, 2]
            nw = torch.nn.functional.normalize(torch.einsum("nij,nj->ni", Ro, nl), dim=1)
            X = q @ Rwc.T + cam_p
            ndl = (nw * self.Ld).sum(1).clamp(-1.0, 1.0)
            sm = self._shadow_map_cpu(poses_np)
            vis = self._visibility(sm, X)
            vis = torch.where(ndl < 0.0, torch.zeros_like(vis), vis)
            I = (0.5 + 0.5 * ndl) * ((1.0 - SM_INT) + SM_INT * vis)
            sl = torch.nn.functional.normalize(self.Lpos - X, dim=1)
            sc = torch.nn.functional.normalize(cam_p - X, dim=1)
            refl = 2.0 * (nw * sl).sum(1, keepdim=True) * nw - sl
            sp = torch.where(ndl >= 0.0, (sc * refl).sum(1).clamp(min=0.0) ** SHINY * SPEC,
                             torch.zeros_like(ndl)) * vis
            diff = alb * (I * (1.0 - AMB) + AMB)[:, None]
            spc = alb * sp[:, None]
            lit = torch.round((diff + spc).clamp(0.0, 1.0) * 255.0).to(torch.uint8) * hit[:, None]
            depth = torch.where(hit, zbuf, torch.zeros_like(zbuf))
            return lit.view(H, W, 3), depth.view(H, W)

    return _CalvinLitShader()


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
        raise EOFError("Truncated CALVIN renderer packet header")
    length, = struct.unpack("<Q", head)
    data = stream.read(length)
    if len(data) != length:
        raise EOFError("Truncated CALVIN renderer packet")
    return pickle.loads(data)


def _worker_main() -> None:
    protocol = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        from steward_npu.renderer_tex import paths

        sys.path.insert(0, str(paths.t2_source_dir()))
        import torch
        import torch_npu  # noqa: F401
        from proxy2real_render.loaders.calvin import Episode
        from proxy2real_render.pipeline import Renderer
        from proxy2real_render.scene import CameraView, Frame, pose7_to_mat

        init = _recv(sys.stdin.buffer)
        if init is None:
            return
        mode = str(init.get("mode", "npu_tex"))
        vendor = Path(init["vendor"])
        if not (vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
            raise RuntimeError(f"Compiled operators not found in {vendor}")
        if torch.npu.device_count() != 1:
            raise ValueError("Expected exactly one visible assigned Ascend device")
        torch.npu.set_device(0)
        torch.set_num_threads(2)

        episode = Episode(Path(init["pairs_root"]), Path(init["scenes_root"]), init["episode_id"])
        renderer = Renderer(episode, vendor)
        lit_shader = _build_calvin_lit_shader(episode.geometry, episode.scene, torch.device("npu:0")) if mode == "tex_lit" else None
        _send(protocol, {"ready": True, "mode": mode, "device": "npu:0",
                         "physical_card": os.environ.get("NPU_DEVICE")})

        index = 0
        while True:
            msg = _recv(sys.stdin.buffer)
            if msg is None:
                return
            h, w = int(msg["H"]), int(msg["W"])
            near, far = float(msg["near"]), float(msg["far"])
            K = tuple(float(v) for v in msg["K"])
            twc = np.asarray(msg["Twc"], dtype=np.float64)
            poses = pose7_to_mat(np.asarray(msg["ep"], dtype=np.float64), normalize=False)
            ent_rgb = np.asarray(msg["ent_rgb"], dtype=np.float32)
            view = CameraView(str(msg["cam"]), K, twc, h, w, cull=1.0, near=near, far=far)
            frame = Frame(index, poses, (view,), entity_rgb=ent_rgb)
            with torch.no_grad():
                output, = renderer.render(renderer.prepare_views(frame))
                renderer.synchronize()
                if lit_shader is not None:
                    tri_dev = output.triangle_raw.reshape(-1)
                    hit_dev = tri_dev != np.iinfo(np.int32).max
                    zbuf_np = output.depth_raw_bits.cpu().numpy().astype(np.int32, copy=False).view(np.float32)
                    zbuf_dev = torch.as_tensor(np.ascontiguousarray(zbuf_np), device=tri_dev.device, dtype=torch.float32)
                    lit_rgb, lit_depth = lit_shader.shade(zbuf_dev, tri_dev, hit_dev, poses, ent_rgb, twc, K, h, w, far)
                    renderer.synchronize()
                    rgb = lit_rgb.cpu().numpy().reshape(h, w, 3)
                    depth = lit_depth.cpu().numpy().reshape(h, w)
                else:
                    rgb = output.rgb.cpu().numpy().reshape(h, w, 3)
                    tri = output.triangle_raw.cpu().numpy().reshape(h, w)
                    depth = output.depth_raw_bits.cpu().numpy().astype(np.int32, copy=False).view(np.float32).reshape(h, w)
                    hit = (tri != np.iinfo(np.int32).max) & (depth <= far)
                    depth = np.where(hit, depth, 0.0).astype(np.float32)
            _send(protocol, {
                "rgb": (np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(), "u1", rgb.shape),
                "depth": (np.ascontiguousarray(depth, dtype=np.float32).tobytes(), "<f4", depth.shape),
            })
            index += 1
    except Exception:
        traceback.print_exc()
        try:
            _send(protocol, {"error": traceback.format_exc()[-3000:]})
        except Exception:
            pass
        raise SystemExit(1)


class CalvinRenderer:
    """Host-side handle for CALVIN NPU T2 (``npu_tex``) and T3 (``tex_lit``) rendering."""

    def __init__(self, env, p, cid: int, cams: dict, *, mode: str = "npu_tex"):
        self.env, self.p, self.cid, self.cams = env, p, cid, cams
        self.mode = mode
        self.root = Path(tempfile.mkdtemp(prefix="calvin_npu_render_", dir=os.environ.get("CV_NPU_RENDER_WORK")))
        self.export = CalvinLiveExport(env, p, cid, cams)
        pairs, scenes, ep_id = self.export.write(self.root)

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
            "mode": mode, "vendor": vendor,
        })
        resp = _recv(self._proc.stdout)
        if not resp or "error" in resp or not resp.get("ready"):
            self.close()
            raise RuntimeError(f"CALVIN NPU renderer failed to initialize: {resp}")
        self.runtime = resp

    def render(self, cam_name: str):
        cp = camera_params(self.p, self.env, self.cams[cam_name], self.cid)
        _send(self._proc.stdin, {
            "cam": cam_name, "ep": self.export.poses(), "ent_rgb": self.export.ent_rgb(),
            "K": cp["K"], "Twc": cp["Twc"], "H": cp["H"], "W": cp["W"],
            "near": cp["near"], "far": cp["far"],
        })
        resp = _recv(self._proc.stdout)
        if not resp or "error" in resp:
            raise RuntimeError(f"CALVIN NPU renderer error: {resp}")
        rgb_b, rgb_dt, rgb_sh = resp["rgb"]
        dep_b, dep_dt, dep_sh = resp["depth"]
        rgb = np.frombuffer(rgb_b, dtype=np.dtype(rgb_dt)).reshape(rgb_sh).copy()
        depth = np.frombuffer(dep_b, dtype=np.dtype(dep_dt)).reshape(dep_sh).copy()
        return rgb, depth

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
