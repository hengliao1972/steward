"""Live SAPIEN 3 scene exporter and Ascend NPU T2/T3 renderer sidecar (ManiSkill3 & RoboTwin).

Exports visual geometry, UVs, vertex/face normals, PBR material factors/textures, and scene lights
from any live SAPIEN 3 ``sapien.Scene`` and serves:
  - ``npu_tex`` (T2): Ascend NPU textured clay via ``proxy2real_render.loaders.sapien`` (SAPIEN3)
  - ``t4``: fused PBR with embedded glTF roughness and metallic channel selection.
  - ``tex_lit`` (T3): Ascend NPU visibility + SAPIEN 3 PBR deferred lit shader (trilinear mip
    textures, roughness/metallic/normal maps, directional/point lights, GGX specular, gamma 1/2.2)
"""
from __future__ import annotations

import atexit
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import select
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace
import uuid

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


def _gltf_scalar_maps(roughness, metallic):
    """Recreate the G and B image views that SAPIEN downloads as one unswizzled glTF texture."""
    r, m = _texture_image(roughness), _texture_image(metallic)
    if not r[1] and not m[1] and np.array_equal(r[0], m[0]):
        return tuple((np.repeat(r[0][..., i:i + 1], 3, axis=2), None, False, tex[3])
                     for i, tex in ((1, r), (2, m)))
    return r, m


def _image_texture(image, *, srgb, channel=None, factor=1.0):
    """Expose a PIL texture with the channel layout expected by the T4 sampler."""
    if image is None:
        return None

    def download():
        data = np.asarray(image.convert("RGB"), dtype=np.uint8)
        if channel is not None:
            # The fused shader reads the red channel and replaces the scalar factor.
            data = data[..., channel:channel + 1]
            if factor != 1.0:
                data = np.rint(data * factor).clip(0, 255).astype(np.uint8)
        return data

    return SimpleNamespace(download=download, is_srgb=srgb)


def _file_material(mesh, color, texture, gltf):
    """Preserve GLB material factors and linear data maps separately from sRGB color."""
    image = texture[1] if texture is not None else None
    source = getattr(mesh.visual, "material", None) if gltf else None
    rgba = color if color is not None else ([1, 1, 1, 1] if image is not None else [.16, .16, .16, 1])
    material = SimpleNamespace(base_color=rgba, base_color_texture=_image_texture(image, srgb=True),
                               roughness=.57, metallic=0.)
    if source is not None:
        rough = getattr(source, "roughnessFactor", None)
        metal = getattr(source, "metallicFactor", None)
        material.roughness = 1.0 if rough is None else float(rough)
        material.metallic = 1.0 if metal is None else float(metal)
        packed = getattr(source, "metallicRoughnessTexture", None)
        material.roughness_texture = _image_texture(packed, srgb=False, channel=1, factor=material.roughness)
        material.metallic_texture = _image_texture(packed, srgb=False, channel=2, factor=material.metallic)
        material.normal_texture = _image_texture(getattr(source, "normalTexture", None), srgb=False)
    return material


@lru_cache(maxsize=48)
def _file_mesh_parts(filename):
    """Read file-backed SAPIEN mesh parts without accessing native GPU buffers."""
    import trimesh

    if filename.suffix.lower() == ".dae":
        from collada_materials import read_dae

        notes = set()
        parts = read_dae(filename, notes, set())
        return parts, sorted(notes)

    scene = trimesh.load(filename, force="scene", process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        source = scene.geometry[key]
        mesh = source.copy().apply_transform(transform)
        if filename.suffix.lower() in (".glb", ".gltf"):
            # A plain trimesh copy drops authored normals from its cache.
            normals = source.vertex_normals @ np.linalg.inv(transform[:3, :3])
            mesh.vertex_normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
        material = getattr(mesh.visual, "material", None)
        rgba = getattr(material, "baseColorFactor", None)
        if rgba is not None:
            rgba = np.asarray(rgba, dtype=np.float32) / 255
        image = getattr(material, "baseColorTexture", None)
        uv = getattr(mesh.visual, "uv", None)
        texture = None
        if uv is not None:
            corners = np.asarray(uv, dtype=np.float32)[mesh.faces]
            if filename.suffix.lower() in (".glb", ".gltf"):
                # trimesh inverts glTF V on import. T4 reads the unflipped image rows.
                corners[..., 1] = 1.0 - corners[..., 1]
            texture = (corners, image)
        parts.append((mesh, rgba, texture))
    return parts, ()


def _shape_parts(vs, *, file_meshes=False, notes=None):
    """Convert one SAPIEN 3 render shape into parts: ``(V_local, F, uv, cn, material)``."""
    import trimesh

    tn = type(vs).__name__
    L = _pmat(vs.local_pose)
    parts_raw = []
    if file_meshes and tn == "RenderShapeTriangleMesh":
        filename = Path(getattr(vs, "filename", None) or "")
        if not filename.is_file():
            raise FileNotFoundError(f"SAPIEN file mesh mode requires a readable triangle mesh source: {filename}")
        scale = np.asarray(vs.scale, np.float64)
        file_parts, file_notes = _file_mesh_parts(filename.resolve())
        if notes is not None:
            notes.extend(note for note in file_notes if note not in notes)
        for mesh, color, texture in file_parts:
            v = np.asarray(mesh.vertices, dtype=np.float64) * scale
            f = np.asarray(mesh.faces, dtype=np.int64)
            uv = texture[0] if texture is not None else None
            gltf = filename.suffix.lower() in (".glb", ".gltf")
            material = _file_material(mesh, color, texture, gltf)
            normals = np.asarray(mesh.vertex_normals, np.float64) if gltf else None
            parts_raw.append((v, f, uv, normals, scale, material))
    elif file_meshes and tn == "RenderShapeBox":
        half_size = np.asarray(vs.half_size, np.float64)
        mesh = trimesh.creation.box(extents=2.0 * half_size)
        vertices = np.asarray(mesh.vertices)[mesh.faces].reshape(-1, 3)
        faces = np.arange(len(vertices)).reshape(-1, 3)
        uv = np.empty((len(faces), 3, 2), dtype=np.float64)
        for index, normal in enumerate(mesh.face_normals):
            axes = np.flatnonzero(np.abs(normal) < 0.5)
            uv[index] = (vertices[faces[index]][:, axes] / half_size[axes] + 1) / 2
        parts_raw.append((vertices, faces, uv.reshape(-1, 2), None, np.ones(3), vs.material))
    elif tn in ("RenderShapeTriangleMesh", "RenderShapeBox") and hasattr(vs, "parts"):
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
        if uv is None:
            uv = np.zeros((len(f), 3, 2), np.float32)
        elif uv.shape == (len(v), 2):
            uv = uv[f]
        elif uv.shape != (len(f), 3, 2):
            if not file_meshes:
                uv = np.zeros((len(f), 3, 2), np.float32)
            else:
                raise ValueError(f"Unexpected render mesh UV shape {uv.shape}")
        fnrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        fnrm = fnrm / (np.linalg.norm(fnrm, axis=1, keepdims=True) + 1e-30)
        if vn is None or vn.shape != v.shape:
            if tn == "RenderShapeSphere":
                cn = v[f] / (np.linalg.norm(v[f], axis=2, keepdims=True) + 1e-30)
            else:
                cn = np.repeat(fnrm[:, None], 3, axis=1)
        else:
            valid = np.isfinite(vn).all(axis=1) & (np.linalg.norm(vn, axis=1) >= 0.5)
            cn = (vn / np.where(np.abs(sc) > 1e-12, sc, 1.0))[f]
            cn = np.where(valid[f, None], cn, fnrm[:, None])
            cn = cn / (np.linalg.norm(cn, axis=2, keepdims=True) + 1e-30)
        vw = v @ L[:3, :3].T + L[:3, 3]
        cn = cn @ L[:3, :3].T
        cn = cn / (np.linalg.norm(cn, axis=2, keepdims=True) + 1e-30)
        out.append((vw, f, uv.astype(np.float32), cn.astype(np.float32), mt))
    return out, tn


def _entity_poses(handles) -> np.ndarray:
    if not handles:
        return np.zeros((0, 7), dtype=np.float64)
    return np.stack([
        np.concatenate([np.asarray(e.pose.p, np.float64), np.asarray(e.pose.q, np.float64)])
        for e in handles
    ])


class Sapien3LiveExport:
    """Snapshot of a live SAPIEN 3 scene's geometry, materials, textures, and lights."""

    def __init__(self, scene, *, hidden_ids=(), skip_names=(), near: float = 0.01,
                 gltf_materials=False, file_meshes=False, full_color_mips=False):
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
            if full_color_mips and default_srgb:
                mips = max(img.shape[:2]).bit_length()
            return _store_tex(img, fn, srgb if default_srgb else False, mips)

        def _store_tex(img, fn, srgb_use, mips):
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
                ps, tn = _shape_parts(vs, file_meshes=file_meshes, notes=self.notes)
                kinds.add(tn)
                if not ps:
                    self.notes.append(f"skipped {tn} on {e.name}")
                gltf = (gltf_materials and not file_meshes
                        and str(getattr(vs, "filename", "")).lower().endswith((".glb", ".gltf")))
                parts.extend((part, gltf) for part in ps)
            if not parts:
                continue
            k = len(self.entities)
            ntri = 0
            for (v, f, cuv, cn, mt), gltf in parts:
                n = len(f)
                rgba = np.asarray(mt.base_color, np.float32).reshape(-1)
                if rgba.size == 3:
                    rgba = np.append(rgba, 1.0)
                rgba = rgba[:4]
                emis = np.asarray(getattr(mt, "emission", [0.0, 0.0, 0.0]), np.float32).reshape(-1)[:3]
                if emis.size < 3:
                    emis = np.zeros(3, np.float32)
                ib = _add_tex(getattr(mt, "base_color_texture", None), True)
                rt, mt_tex = getattr(mt, "roughness_texture", None), getattr(mt, "metallic_texture", None)
                if gltf and rt is not None and mt_tex is not None and rt != mt_tex:
                    ir, im = (_store_tex(img, fn, False, levels)
                              for img, fn, _, levels in _gltf_scalar_maps(rt, mt_tex))
                else:
                    ir = _add_tex(rt, False)
                    im = _add_tex(mt_tex, False)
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

        if V:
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
        else:
            self.V = np.zeros((0, 3), dtype=np.float64)
            self.F = np.zeros((0, 3), dtype=np.int32)
            self.vobj = np.zeros((0,), dtype=np.int32)
            self.tri_obj = np.zeros((0,), dtype=np.int32)
            self.base = np.zeros((0, 4), dtype=np.float32)
            self.uv = np.zeros((0, 3, 2), dtype=np.float32)
            self.cn = np.zeros((0, 3, 3), dtype=np.float32)
            self.tb = np.zeros((0,), dtype=np.int16)
            self.tr = np.zeros((0,), dtype=np.int16)
            self.tm = np.zeros((0,), dtype=np.int16)
            self.tn = np.zeros((0,), dtype=np.int16)
            self.te = np.zeros((0,), dtype=np.int16)
            self.rough = np.zeros((0,), dtype=np.float32)
            self.metal = np.zeros((0,), dtype=np.float32)
            self.spec = np.zeros((0,), dtype=np.float32)
            self.emis = np.zeros((0, 3), dtype=np.float32)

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
                    shadow=bool(getattr(comp, "shadow", False)),
                    shadow_half_size=float(getattr(comp, "shadow_half_size", 0.0) or 0.0),
                )
                self.lights.append(entry)
        self.ambient = np.asarray(scene.ambient_light, np.float64)[:3].tolist()

    def poses(self) -> np.ndarray:
        return _entity_poses(self.handles)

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


# ------------------------------------------------------------------ framed pickle IPC
def _send(stream, obj) -> None:
    raw = pickle.dumps(obj, protocol=4)
    stream.write(struct.pack("<Q", len(raw)) + raw)
    stream.flush()


def _recv(stream, *, read=None):
    read = stream.read if read is None else read
    head = read(8)
    if not head:
        return None
    if len(head) < 8:
        raise EOFError("Truncated SAPIEN3 renderer packet header")
    length, = struct.unpack("<Q", head)
    data = read(length)
    if len(data) != length:
        raise EOFError("Truncated SAPIEN3 renderer packet")
    return pickle.loads(data)


def _request(proc: subprocess.Popen, msg: dict, timeout: float):
    deadline = time.monotonic() + timeout
    in_fd, out_fd = proc.stdin.fileno(), proc.stdout.fileno()
    raw = pickle.dumps(msg, protocol=4)
    packet = memoryview(struct.pack("<Q", len(raw)) + raw)
    while packet:
        if not select.select([], [in_fd], [], max(0.0, deadline - time.monotonic()))[1]:
            raise TimeoutError(f"SAPIEN 3 NPU worker did not accept {msg['op']} within {timeout:g}s")
        try:
            packet = packet[os.write(in_fd, packet):]
        except BlockingIOError:
            continue

    def read(n):
        data = bytearray()
        while len(data) < n:
            if not select.select([out_fd], [], [], max(0.0, deadline - time.monotonic()))[0]:
                raise TimeoutError(f"SAPIEN 3 NPU worker did not answer {msg['op']} within {timeout:g}s")
            try:
                chunk = os.read(out_fd, min(n - len(data), 65536))
            except BlockingIOError:
                continue
            if not chunk:
                break
            data.extend(chunk)
        return data

    return _recv(proc.stdout, read=read)


def _worker_main() -> None:
    protocol = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    shm_cache = None
    try:
        from collections import OrderedDict
        import gc

        from steward_npu.renderer_tex import paths
        from steward_npu.sim_bridge import DeferredPBRShader, ShmWriterCache, build_directional_shadow_camera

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
        vendor = Path(init["vendor"])
        if not (vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
            raise RuntimeError(f"Compiled operators not found in {vendor}")
        if torch.npu.device_count() != 1:
            raise ValueError("Expected exactly one visible assigned Ascend device")
        torch.npu.set_device(0)
        torch.set_num_threads(2)

        int32_max = np.iinfo(np.int32).max
        max_scenes = max(1, int(os.environ.get("SAPIEN3_NPU_MAX_SCENES", "1")))
        scenes: OrderedDict = OrderedDict()
        shm_cache = ShmWriterCache()
        active_key: str | None = None

        def _load_scene(req: dict) -> dict:
            nonlocal active_key
            mode = str(req.get("mode", "npu_tex"))
            cull = float(req.get("cull", 1.0))
            cache_key = str(req.get("scene_key") or f"{req['pairs_root']}:{req['episode_id']}:{mode}")
            full_key = f"{cache_key}|{mode}|{cull:.6g}"
            if full_key in scenes:
                scenes.move_to_end(full_key)
                episode, _renderer, lit_shader, render_mode, _cull = scenes[full_key]
                active_key = full_key
                return {
                    "ready": True,
                    "mode": mode,
                    "device": "npu:0",
                    "render_mode": render_mode,
                    "physical_card": os.environ.get("NPU_DEVICE"),
                    "worker_scene_hit": True,
                    "using_ascendc": bool(lit_shader.using_ascendc) if lit_shader is not None else False,
                    "full_key": full_key,
                }
            while len(scenes) >= max_scenes:
                old_key = next(iter(scenes))
                old_val = scenes[old_key]
                if old_val[2] is not None:
                    old_val[2].close()
                old_val[1].close()
                del scenes[old_key], old_val
                gc.collect()
                torch.npu.empty_cache()

            episode = Episode(
                Path(req["pairs_root"]), Path(req["scenes_root"]), req["episode_id"], benchmark="maniskill3"
            )
            renderer = Renderer(episode, vendor, geometry_only=(mode == "tex_lit"))
            lit_shader = (
                DeferredPBRShader(
                    None,
                    episode.scene.parent,
                    torch.device("npu:0"),
                    shared_geometry=renderer.scene,
                    vendor=vendor,
                    cann_path=renderer.cann_path,
                )
                if mode == "tex_lit"
                else None
            )
            render_mode = f"{episode.render_mode}_{mode.upper()}" if mode != "npu_tex" else episode.render_mode
            scenes[full_key] = (episode, renderer, lit_shader, render_mode, cull)
            active_key = full_key
            return {
                "ready": True,
                "mode": mode,
                "device": "npu:0",
                "render_mode": render_mode,
                "physical_card": os.environ.get("NPU_DEVICE"),
                "worker_scene_hit": False,
                "using_ascendc": bool(lit_shader.using_ascendc) if lit_shader is not None else False,
                "full_key": full_key,
            }

        # Support both persistent (op=="init") and legacy (immediate scene init) handshakes
        if init.get("op") == "init":
            _send(protocol, {"ready": True, "device": "npu:0", "physical_card": os.environ.get("NPU_DEVICE")})
        else:
            _send(protocol, _load_scene(init))

        index = 0
        while True:
            msg = _recv(sys.stdin.buffer)
            if msg is None:
                return
            op = msg.get("op", "render")
            if op == "load":
                _send(protocol, _load_scene(msg))
                continue

            scene_key = msg.get("scene_key") or active_key
            if scene_key not in scenes:
                if "load_req" in msg and msg["load_req"] is not None:
                    _load_scene(msg["load_req"])
                else:
                    raise KeyError(f"Scene {scene_key!r} is not loaded in worker")
            episode, renderer, lit_shader, _render_mode, cull = scenes[scene_key]
            poses = pose7_to_mat(np.asarray(msg["poses"], dtype=np.float64), normalize=False)
            views_in = msg["views"]
            fused = bool(views_in and lit_shader is not None)
            shm_name = msg.get("shm_name")
            shm_layout = msg.get("shm_layout")
            use_shadows = bool(msg.get("shadows", False))
            shadow_size = int(msg.get("shadow_size", 1024))
            shadow_bias = float(msg.get("shadow_bias", 0.008))
            shadow_strength = float(msg.get("shadow_strength", 1.0))
            shadow_half_extent = float(msg.get("shadow_half_extent", 2.0))

            # Group requested views by (height, width) because one ACLNN batch renders a single resolution
            by_size = {}
            for name, entry in views_in.items():
                hw = (int(entry["H"]), int(entry["W"]))
                by_size.setdefault(hw, []).append((name, entry))

            out_frames = {}
            with torch.no_grad():
                shadow_map = None
                light_vp = None
                shadow_light_idx = -1
                if (
                    lit_shader is not None
                    and use_shadows
                    and shadow_size >= 3
                    and lit_shader.primary_shadow_light_idx >= 0
                    and lit_shader.primary_shadow_dir_world is not None
                ):
                    focus_pts = []
                    for _cname, centry in views_in.items():
                        twc_c = np.asarray(centry["Twc"], dtype=np.float64)
                        focus_pts.append(twc_c[:3, 3] + 0.7 * twc_c[:3, 2])
                    scene_center = np.mean(focus_pts, axis=0) if focus_pts else np.zeros(3, dtype=np.float64)
                    twc_l, k_l, near_l, light_vp = build_directional_shadow_camera(
                        lit_shader.primary_shadow_dir_world,
                        scene_center,
                        half_extent=shadow_half_extent,
                        shadow_size=shadow_size,
                    )
                    shadow_view = CameraView(
                        "__shadow_dir0__",
                        k_l,
                        twc_l,
                        shadow_size,
                        shadow_size,
                        cull=0.0,
                        near=near_l,
                        cull_exempt=True,
                    )
                    shadow_img = renderer.render_shadow(renderer.prepare_views(Frame(index, poses, (shadow_view,))))
                    shadow_map = DeferredPBRShader.depth_bits_to_float(shadow_img.depth_raw_bits)
                    shadow_light_idx = lit_shader.primary_shadow_light_idx

                for (h, w), items in by_size.items():
                    for i in range(0, len(items), BATCH_MAX_VIEWS):
                        chunk = items[i:i + BATCH_MAX_VIEWS]
                        cviews = tuple(
                            CameraView(
                                name,
                                tuple(float(v) for v in entry["K"]),
                                np.asarray(entry["Twc"], dtype=np.float64),
                                h,
                                w,
                                cull=cull,
                                near=float(entry.get("near", episode.near if hasattr(episode, "near") else 0.01)),
                            )
                            for name, entry in chunk
                        )
                        images = renderer.render(
                            renderer.prepare_views(Frame(index, poses, cviews)),
                            skip_color=(lit_shader is not None),
                        )
                        if lit_shader is not None:
                            zbuf_batch = torch.stack([img.depth_raw_bits for img in images], dim=0)
                            tid_batch = torch.stack([img.triangle_raw for img in images], dim=0)
                            twc_batch = np.stack([np.asarray(entry["Twc"], dtype=np.float32) for _, entry in chunk])
                            k_batch = tuple(tuple(float(v) for v in entry["K"]) for _, entry in chunk)
                            before = lit_shader.ascendc_batches
                            lit_rgb_b, lit_depth_b = lit_shader.shade_batch(
                                zbuf_batch,
                                tid_batch,
                                poses,
                                twc_batch,
                                k_batch,
                                h,
                                w,
                                shadow_map=shadow_map,
                                light_vp=light_vp,
                                shadow_light_idx=shadow_light_idx,
                                shadow_bias=shadow_bias,
                                shadow_strength=shadow_strength,
                            )
                            fused = fused and lit_shader.ascendc_batches == before + 1
                            renderer.synchronize()
                            for vi, (name, _entry) in enumerate(chunk):
                                if shm_name and shm_layout:
                                    _lh, _lw, rgb_off, depth_off = shm_layout[name]
                                    shm_cache.write_frame(shm_name, rgb_off, depth_off, lit_rgb_b[vi], lit_depth_b[vi], h, w)
                                else:
                                    rgb = lit_rgb_b[vi].cpu().numpy().reshape(h, w, 3)
                                    depth = lit_depth_b[vi].cpu().numpy().reshape(h, w)
                                    out_frames[name] = (
                                        (np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(), "u1", rgb.shape),
                                        (np.ascontiguousarray(depth, dtype=np.float32).tobytes(), "<f4", depth.shape),
                                    )
                        else:
                            depths_dev = [
                                torch.where(
                                    img.triangle_raw != int32_max,
                                    DeferredPBRShader.depth_bits_to_float(img.depth_raw_bits),
                                    torch.zeros((h, w), device=img.rgb.device, dtype=torch.float32),
                                )
                                for img in images
                            ]
                            renderer.synchronize()
                            for (name, _entry), img, depth_dev in zip(chunk, images, depths_dev, strict=True):
                                if shm_name and shm_layout:
                                    _lh, _lw, rgb_off, depth_off = shm_layout[name]
                                    shm_cache.write_frame(shm_name, rgb_off, depth_off, img.rgb, depth_dev, h, w)
                                else:
                                    rgb = img.rgb.cpu().numpy().reshape(h, w, 3)
                                    depth = depth_dev.cpu().numpy().reshape(h, w)
                                    out_frames[name] = (
                                        (np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(), "u1", rgb.shape),
                                        (np.ascontiguousarray(depth, dtype=np.float32).tobytes(), "<f4", depth.shape),
                                    )
            response = {"ok": True} if shm_name else {"frames": out_frames}
            response["using_ascendc"] = fused
            response["shadows_active"] = shadow_map is not None
            _send(protocol, response)
            index += 1
    except Exception:
        traceback.print_exc()
        try:
            _send(protocol, {"error": traceback.format_exc()[-3000:]})
        except Exception:
            pass
        raise SystemExit(1)
    finally:
        for _val in locals().get("scenes", {}).values():
            if len(_val) > 2 and _val[2] is not None:
                try:
                    _val[2].close()
                except Exception:
                    pass
            try:
                _val[1].close()
            except Exception:
                pass
        if shm_cache is not None:
            shm_cache.close()


_WORKER_LOCK = threading.RLock()
_RESIDENT_WORKERS: dict[tuple[str, str, str, str], tuple[subprocess.Popen, int]] = {}


def _reset_workers_after_fork() -> None:
    global _WORKER_LOCK
    _WORKER_LOCK = threading.RLock()
    _RESIDENT_WORKERS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_workers_after_fork)


def _shutdown_resident_workers() -> None:
    my_pid = os.getpid()
    with _WORKER_LOCK:
        for proc, owner_pid in list(_RESIDENT_WORKERS.values()):
            if owner_pid == my_pid:
                _terminate_proc(proc)
        _RESIDENT_WORKERS.clear()


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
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
        try:
            proc.stdout.close()
        except Exception:
            pass


atexit.register(_shutdown_resident_workers)


_SUBPIXELS = ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25))
_LINEAR_RGB = (np.arange(256, dtype=np.float32) / 255.0) ** 2.2


def _sample_views(views):
    """Keep a center depth sample and group equal offsets into three-camera batches."""
    samples = dict(views)
    for index, (dx, dy) in enumerate(_SUBPIXELS):
        for name, view in views.items():
            fx, fy, cx, cy = view["K"]
            samples[f"{name}__ssaa_{index}"] = dict(view, K=(fx, fy, cx + dx, cy + dy))
    return samples


def _resolve_samples(views, frames):
    """Average subpixel color in approximate linear light, retaining the center depth."""
    result = {}
    for name in views:
        total = np.zeros(frames[name][0].shape, dtype=np.float32)
        for index in range(len(_SUBPIXELS)):
            total += _LINEAR_RGB[frames[f"{name}__ssaa_{index}"][0]]
        rgb = np.rint(255.0 * (total / len(_SUBPIXELS)) ** (1.0 / 2.2)).astype(np.uint8)
        result[name] = (rgb, frames[name][1])
    return result


def _t4_option(name):
    value = os.environ.get(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


class Sapien3Renderer:
    """Host-side handle for SAPIEN 3 NPU T2 (``npu_tex``) and T3 (``tex_lit``) rendering."""

    def __init__(self, scene, first_cam: dict, *, mode: str = "npu_tex",
                 hidden_ids=(), skip_names=(), cull: float = 1.0,
                 task: str = "live", name: str = "live_000", workdir: str | None = None,
                 shadows: bool | None = None, shadow_size: int | None = None,
                 shadow_bias: float | None = None, shadow_strength: float | None = None,
                 shadow_half_extent: float | None = None):
        self._owner_pid = os.getpid()
        self._render_lock = threading.RLock()
        self._proc = None
        self._request_timeout = float(os.environ.get("SAPIEN3_NPU_REQUEST_TIMEOUT_S", "180"))
        if not math.isfinite(self._request_timeout) or self._request_timeout <= 0:
            raise ValueError("SAPIEN3_NPU_REQUEST_TIMEOUT_S must be positive and finite")
        self.mode = mode
        file_meshes = mode == "t4" and _t4_option("SAPIEN3_NPU_FILE_MESHES")
        full_color_mips = mode == "t4" and _t4_option("SAPIEN3_NPU_FULL_COLOR_MIPS")
        ssaa = os.environ.get("STEWARD_T4_RGB_SSAA", "1") if mode == "t4" else "1"
        if ssaa not in ("1", "2"):
            raise ValueError("STEWARD_T4_RGB_SSAA must be 1 or 2")
        self.rgb_samples = int(ssaa) ** 2
        if mode == "t4":
            mode = "tex_lit"
        self._resident = os.environ.get("SAPIEN3_NPU_RESIDENT_WORKER", "1") != "0"
        self.shadows = (
            os.environ.get("SAPIEN3_NPU_SHADOWS", "0") not in ("", "0", "false", "False")
            if shadows is None
            else bool(shadows)
        )
        self.shadow_size = int(os.environ.get("SAPIEN3_NPU_SHADOW_SIZE", "1024")) if shadow_size is None else int(shadow_size)
        self.shadow_bias = float(os.environ.get("SAPIEN3_NPU_SHADOW_BIAS", "0.008")) if shadow_bias is None else float(shadow_bias)
        self.shadow_strength = float(os.environ.get("SAPIEN3_NPU_SHADOW_STRENGTH", "1.0")) if shadow_strength is None else float(shadow_strength)
        self.shadow_half_extent = float(os.environ.get("SAPIEN3_NPU_SHADOW_HALF_EXTENT", "2.0")) if shadow_half_extent is None else float(shadow_half_extent)

        npu_src = os.environ.get("STEWARD_NPU_SRC")
        vendor = os.environ.get("STEWARD_NPU_TEX_VENDOR")
        if not npu_src:
            cand = Path(__file__).resolve().parents[2] / "npu" / "src"
            if cand.is_dir():
                npu_src = str(cand)
        if npu_src and npu_src not in sys.path:
            sys.path.insert(0, npu_src)
        if not npu_src or not vendor:
            import steward_npu
            from steward_npu.renderer_tex import paths

            npu_src = npu_src or str(Path(steward_npu.__file__).resolve().parents[1])
            vendor = vendor or str(paths.vendor_dir())

        from steward_npu.sim_bridge import SceneCache, ShmFrameBuffer, compute_fast_sapien_key

        self._shm = ShmFrameBuffer()
        cache_base = Path(workdir or os.environ.get("SAPIEN3_NPU_RENDER_WORK") or tempfile.gettempdir())
        cache_dir = Path(os.environ.get("SAPIEN3_NPU_CACHE_DIR") or (cache_base / "sapien3_scene_cache"))
        cache = SceneCache(cache_dir)
        near = float(first_cam.get("near", 0.01))
        include_lit = (mode == "tex_lit")
        # The native fingerprint also reads SAPIEN mesh parts. File export uses content keys.
        fast_key, fast_handles = None, []
        if not file_meshes:
            fast_key, fast_handles = compute_fast_sapien_key(
                scene, hidden_ids=hidden_ids, skip_names=skip_names, near=near, include_lit=include_lit
            )
        if self.mode == "t4" and fast_key is not None:
            fast_key = hashlib.sha256(f"t4-gltf-v1:mips={int(full_color_mips)}:{fast_key}".encode()).hexdigest()
        ep_slot_name = f"{name}_p{os.getpid()}_{uuid.uuid4().hex[:8]}"
        episode_args = dict(
            task=task, name=ep_slot_name, cam_name=first_cam["name"], width=first_cam["W"], height=first_cam["H"],
            K=first_cam["K_mat"], cam2world_cv=first_cam["Twc"], include_lit=include_lit,
        )
        fast_hit = (
            cache.refresh_episode(fast_key, poses=_entity_poses(fast_handles), **episode_args)
            if fast_key is not None
            else None
        )
        if fast_hit is not None:
            pairs, scenes, ep_id, cache_key, from_cache = fast_hit
            # Lightweight pose-only proxy avoids 35s CPU mesh re-extraction on cache hits!
            class _CachedExportProxy:
                def __init__(self, handles, near_val, meta_path: Path):
                    self.handles = handles
                    self.near = near_val
                    meta = json.loads(meta_path.read_text())
                    self.entities = meta.get("entities", [])
                    self.notes = meta.get("notes", [])
                    self.F = np.empty((int(meta.get("tris", 0)), 3), dtype=np.int32)
                    self.textures = [None] * len(json.loads((scenes / task / "template.json").read_text()).get("textures", []))

                def poses(self) -> np.ndarray:
                    return _entity_poses(self.handles)

            self.export = _CachedExportProxy(fast_handles, near, pairs / ep_id / "meta.json")
        else:
            self.export = Sapien3LiveExport(
                scene, hidden_ids=hidden_ids, skip_names=skip_names, near=near, gltf_materials=self.mode == "t4",
                file_meshes=file_meshes, full_color_mips=full_color_mips,
            )
            pairs, scenes, ep_id, cache_key, from_cache = cache.get_or_write(
                self.export, override_key=fast_key, **episode_args,
            )
        self.root = pairs.parent
        self._private_ep_dir: Path | None = pairs / ep_id
        self._scene_key = f"{cache_key}|{mode}|{float(cull):.6g}"
        self._load_req = {
            "op": "load",
            "pairs_root": str(pairs),
            "scenes_root": str(scenes),
            "episode_id": ep_id,
            "scene_key": cache_key,
            "mode": mode,
            "cull": float(cull),
            "vendor": vendor,
        }

        py = os.environ.get("STEWARD_NPU_PYTHON") or sys.executable
        cann = os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH") or "/usr/local/Ascend/cann-8.5.2"
        driver_lib = os.environ.get("ASCEND_DRIVER_LIB_PATH", "/usr/local/Ascend/driver/lib64")
        card = os.environ.get("NPU_DEVICE")
        try:
            if card is None or card == "":
                raise RuntimeError("NPU_DEVICE must name one physical NPU card index")

            backend = "ascendc" if self.mode == "t4" else os.environ.get("STEWARD_NPU_PBR_BACKEND", "")
            worker_key = (str(card), str(vendor), str(py), backend)
            my_pid = os.getpid()
            with _WORKER_LOCK:
                entry = _RESIDENT_WORKERS.get(worker_key) if self._resident else None
                proc = None
                if entry is not None:
                    cand_proc, owner_pid = entry
                    if owner_pid == my_pid and cand_proc.poll() is None:
                        proc = cand_proc
                    else:
                        _RESIDENT_WORKERS.pop(worker_key, None)

                if proc is None:
                    cmd = (
                        "set -eo pipefail; "
                        "unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD VK_ICD_FILENAMES MUJOCO_GL PYOPENGL_PLATFORM ASCEND_VISIBLE_DEVICES; "
                        f"source {shlex.quote(cann + '/set_env.sh')}; "
                        f"export ASCEND_RT_VISIBLE_DEVICES={shlex.quote(str(card))}; "
                        f"export LD_LIBRARY_PATH={shlex.quote(str(Path(py).resolve().parents[1] / 'lib'))}:${{LD_LIBRARY_PATH:-}}:{shlex.quote(driver_lib)}; "
                        f"export PYTHONPATH={shlex.quote(npu_src + ':' + str(Path(__file__).resolve().parent))}${{PYTHONPATH:+:$PYTHONPATH}}; "
                        "export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1; "
                        f"source {shlex.quote(vendor + '/bin/set_env.bash')}; "
                        f"exec {shlex.quote(py)} -u {shlex.quote(str(Path(__file__).resolve()))} --worker"
                    )
                    proc = subprocess.Popen(
                        ["bash", "-c", cmd], env=dict(os.environ, STEWARD_NPU_PBR_BACKEND=backend),
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                    )
                    try:
                        os.set_blocking(proc.stdin.fileno(), False)
                        os.set_blocking(proc.stdout.fileno(), False)
                        init_resp = _request(proc, {"op": "init", "vendor": vendor}, self._request_timeout)
                        if not init_resp or "error" in init_resp or not init_resp.get("ready"):
                            raise RuntimeError(f"SAPIEN 3 NPU worker failed to start: {init_resp}")
                    except BaseException:
                        _terminate_proc(proc)
                        raise
                    if self._resident:
                        _RESIDENT_WORKERS[worker_key] = (proc, my_pid)

                self._proc = proc
                self._worker_key = worker_key
                resp = _request(proc, self._load_req, self._request_timeout)
                if not resp or "error" in resp or not resp.get("ready"):
                    raise RuntimeError(f"SAPIEN 3 NPU renderer failed to initialize: {resp}")
        except BaseException:
            self.close(force_kill=True)
            raise
        resp["disk_cache_hit"] = from_cache
        self.runtime = resp
        self.runtime.update(
            mesh_source="file" if file_meshes else "sapien",
            rgb_samples=self.rgb_samples, depth_sample="center", full_color_mips=full_color_mips,
            shadow_size=self.shadow_size if self.shadows else 0,
        )

    def render_views(self, views: dict) -> dict:
        """Render ``{cam: {K: (fx,fy,cx,cy), Twc: 4x4, H: int, W: int, near: float}}`` -> ``{cam: (rgb, depth_m)}``."""
        if os.getpid() != self._owner_pid:
            raise RuntimeError("Cannot render with an inherited SAPIEN 3 NPU renderer after fork")
        with self._render_lock:
            if self._proc is None:
                raise RuntimeError("SAPIEN 3 NPU renderer is closed")
            poses = self.export.poses()
            sample_views = _sample_views(views) if self.rgb_samples == 4 else views
            shm_name, shm_layout = self._shm.ensure_layout(sample_views)
            with _WORKER_LOCK:
                try:
                    resp = _request(self._proc, {
                        "op": "render",
                        "scene_key": self._scene_key,
                        "load_req": self._load_req,
                        "poses": poses,
                        "views": sample_views,
                        "shm_name": shm_name,
                        "shm_layout": shm_layout,
                        "shadows": self.shadows,
                        "shadow_size": self.shadow_size,
                        "shadow_bias": self.shadow_bias,
                        "shadow_strength": self.shadow_strength,
                        "shadow_half_extent": self.shadow_half_extent,
                    }, self._request_timeout)
                    if not resp or "error" in resp or not resp.get("ok"):
                        raise RuntimeError(f"SAPIEN 3 NPU renderer error: {resp}")
                    if self.mode == "t4" and resp["using_ascendc"] is not True:
                        raise RuntimeError("T4 requires SapienBatchPbrShade on every capture")
                    self.runtime.update(
                        using_ascendc=resp["using_ascendc"],
                        shadows_active=resp["shadows_active"],
                    )
                    count = "ascendc_captures" if resp["using_ascendc"] else "other_captures"
                    self.runtime[count] = self.runtime.get(count, 0) + 1
                except BaseException:
                    self.close(force_kill=True)
                    raise
            frames = self._shm.read_frames(shm_layout)
            return _resolve_samples(views, frames) if self.rgb_samples == 4 else frames

    def close(self, *, force_kill: bool = False) -> None:
        """Release this handle and stop its worker when requested."""
        if os.getpid() != self._owner_pid:
            return
        with self._render_lock:
            with _WORKER_LOCK:
                proc = self._proc
                self._proc = None
                if proc is not None and (force_kill or not self._resident):
                    if self._resident:
                        entry = _RESIDENT_WORKERS.get(self._worker_key)
                        if entry is not None and entry[0] is proc:
                            del _RESIDENT_WORKERS[self._worker_key]
                    _terminate_proc(proc)
            self._shm.close()
            ep_dir = getattr(self, "_private_ep_dir", None)
            self._private_ep_dir = None
            if ep_dir is not None:
                try:
                    shutil.rmtree(ep_dir, ignore_errors=True)
                except Exception:
                    pass


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
