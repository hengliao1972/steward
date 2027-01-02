"""Materials, UVs, normals and lights of a live SAPIEN 2 scene, aligned 1:1 with the triangle pack.

Writes, next to the pack of the same episode:
  texpack.npz     per-vertex UV and normals, per-triangle material index, flat-shading flag and render-shape index
  materials.json  per material: base colour, roughness, metallic, specular, emission, ior, transmission and the
                  texture file names (pixels are read from those asset files, not from the renderer)
  lights.json     ambient, every light, the shader directory and the shadow settings
  export.json     a done marker with the checks against the pack
"""

import json
import os
import time

import numpy as np

from ._geometry import pmat


def g(o, n, d=None):
    try:
        return getattr(o, n)
    except Exception:
        return d


def tolist(x):
    try:
        return np.asarray(x, np.float64).tolist()
    except Exception:
        return None


def export(u, src, dst, meta, *, benchmark="simplerenv"):
    """``u``: the live unwrapped environment. ``src``: the pack directory. ``dst``: where to write."""
    t0 = time.time()
    is_ms2 = benchmark == "maniskill2"
    scene = u._scene

    ents = [(a, "actor", "") for a in scene.get_all_actors()]
    for art in scene.get_all_articulations():
        ents += [(l, "link", art.name) for l in art.get_links()]
    V, F, UV, VN, TM, TF, TP = [], [], [], [], [], [], []
    mats, matkey = [], {}
    want_frames = os.getenv("SAPIEN_NPU_NORMAL_FRAMES") == "1"
    flips = []
    any_frame = False
    nv = 0; k = 0; npart = 0; ent_names = []


    def texinfo(t, fn):
        if t is None:
            return None
        return dict(file=str(fn or g(t, "filename", "") or ""), w=int(g(t, "width", 0)), h=int(g(t, "height", 0)), ch=int(g(t, "channels", 0)),
                    address_mode=str(g(t, "address_mode", "")), filter_mode=str(g(t, "filter_mode", "")), mip=int(g(t, "mipmap_levels", 0) or 0))


    for a, kind, art in ents:
        parts = []
        for vb in a.get_visual_bodies():
            L = pmat(vb.local_pose, visual=not is_ms2); sc = np.asarray(vb.scale, np.float64) if vb.type == "mesh" else None
            for si, sh in enumerate(vb.get_render_shapes()):
                v = np.asarray(sh.mesh.vertices, np.float64); f = np.asarray(sh.mesh.indices, np.int64).reshape(-1, 3)
                if len(f) == 0:
                    continue
                n = np.asarray(sh.mesh.normals, np.float64).reshape(-1, 3)
                uv = np.asarray(sh.mesh.uvs, np.float64).reshape(-1, 2)
                if len(n) != len(v): n = np.zeros_like(v)
                if len(uv) != len(v): uv = np.zeros((len(v), 2))
                if vb.type == "mesh":
                    v = v * sc; n = n / sc
                elif vb.type == "box":
                    hl_ = np.asarray(vb.half_lengths, np.float64); v = v * hl_; n = n / hl_
                elif vb.type == "sphere":
                    v = v * float(vb.radius)
                elif vb.type == "capsule":
                    r, hl = float(vb.radius), float(vb.half_length)
                    v = v.copy(); cap = np.sign(v[:, 0]) * (np.abs(v[:, 0]) - 1.0).clip(min=0)
                    v[:, 0] = np.sign(v[:, 0]) * np.minimum(np.abs(v[:, 0]), 1.0) * hl + cap * r; v[:, 1:] *= r
                v = v @ L[:3, :3].T + L[:3, 3]
                n = n @ L[:3, :3].T; n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
                m = sh.material
                md = dict(base_color=tolist(m.base_color), roughness=float(m.roughness), metallic=float(m.metallic), specular=float(m.specular),
                          emission=tolist(g(m, "emission")), ior=float(g(m, "ior", 0) or 0), transmission=float(g(m, "transmission", 0) or 0),
                          diffuse=texinfo(m.diffuse_texture, g(m, "diffuse_texture_filename")), rough_tex=texinfo(g(m, "roughness_texture"), g(m, "roughness_texture_filename")),
                          metal_tex=texinfo(g(m, "metallic_texture"), g(m, "metallic_texture_filename")), normal_tex=texinfo(g(m, "normal_texture"), g(m, "normal_texture_filename")),
                          emis_tex=texinfo(g(m, "emission_texture"), g(m, "emission_texture_filename")), trans_tex=texinfo(g(m, "transmission_texture"), g(m, "transmission_texture_filename")))
                has_embedded_tex = any(
                    md[slot] is not None and not md[slot]["file"]
                    for slot in ("diffuse", "rough_tex", "metal_tex", "normal_tex", "emis_tex", "trans_tex")
                )
                # Embedded (.glb) textures carry an empty filename in SAPIEN 2, so distinct
                # entities with same-sized embedded atlases would otherwise collapse into one
                # material and inherit ``first_entity``'s image during ``_textures.resolve``.
                key = (a.name if has_embedded_tex else None, json.dumps(md, sort_keys=True))
                if key not in matkey:
                    matkey[key] = len(mats); md["first_entity"] = a.name; md["first_vb"] = str(g(vb, "name", "")); md["vb_type"] = vb.type; md["shape_idx"] = si
                    md["uv_range"] = [uv.min(0).tolist(), uv.max(0).tolist()]; mats.append(md)
                if want_frames:
                    bits = None
                    if md["normal_tex"] is not None:
                        from steward_npu.sim_bridge.normal_frame import orientation

                        tangent = np.asarray(g(sh.mesh, "tangents", []))
                        bitangent = np.asarray(g(sh.mesh, "bitangents", []))
                        if tangent.shape == bitangent.shape == v.shape:
                            xyz = np.asarray(sh.mesh.vertices, np.float64)
                            bits = orientation(xyz[f], uv[f], tangent[f], bitangent[f])
                            any_frame |= bool(bits.any())
                    if not (is_ms2 and "goal" in a.name):
                        flips.append((len(f), bits))
                parts.append((v, f, uv, n, matkey[key], bool(g(vb, "shade_flat", False))))
        if not parts:
            continue
        is_plane = [vb.type for vb in a.get_visual_bodies()] == ["plane"]
        hidden = is_ms2 and "goal" in a.name
        if is_ms2 and is_plane:      # ManiSkill2 ground plane is drawn with render_half_size 10 m
            parts = [(v * 10.0, f, uv, n, mi, fl) for v, f, uv, n, mi, fl in parts]
        for v, f, uv, n, mi, fl in parts:
            if hidden:
                f = f[:0]            # ManiSkill2 goal markers are hidden in the observation
            V.append(v); F.append(f + nv); nv += len(v); UV.append(uv); VN.append(n)
            TM.append(np.full(len(f), mi)); TF.append(np.full(len(f), fl)); TP.append(np.full(len(f), npart)); npart += 1
        ent_names.append(a.name); k += 1
    V = np.concatenate(V); F = np.concatenate(F).astype(np.int32)
    pack = np.load(os.path.join(src, "pack.npz"))
    chk = dict(nv=int(len(V)), nt=int(len(F)), pack_nv=int(len(pack["V"])), pack_nt=int(len(pack["F"])))
    chk["shape_ok"] = bool(V.shape == pack["V"].shape and F.shape == pack["F"].shape)
    if chk["shape_ok"]:
        chk["v_maxdiff"] = float(np.abs(V - pack["V"]).max()); chk["f_equal"] = bool((F == pack["F"]).all())
        tm = np.concatenate(TM); untex = np.array([m["diffuse"] is None for m in mats])[tm]
        bc = np.array([m["base_color"][:3] for m in mats])[tm]
        chk["untex_color_maxdiff"] = float(np.abs(bc[untex] - pack["tri_albedo"][untex]).max()) if untex.any() else 0.0
    names_meta = [e["name"] for e in meta.get("entities", meta.get("ents", []))] if isinstance(meta.get("entities", meta.get("ents", None)), list) else None
    chk["ent_names_equal"] = (names_meta == ent_names) if names_meta is not None else None
    chk["ok"] = bool(chk["shape_ok"] and chk.get("v_maxdiff", 1) < 1e-5 and chk.get("f_equal", False))

    lights = []
    for Lg in scene.get_all_lights():
        d = dict(type=type(Lg).__name__, color=tolist(Lg.color), shadow=bool(g(Lg, "shadow", False)))
        for nme in ("direction", "position", "shadow_near", "shadow_far", "shadow_half_size", "fov"):
            val = g(Lg, nme)
            if val is not None:
                d[nme] = tolist(val) if nme in ("direction", "position") else float(val)
        p = g(Lg, "pose")
        if p is not None:
            d["pose"] = np.concatenate([p.p, p.q]).tolist()
        lights.append(d)
    LJ = dict(ambient=tolist(scene.ambient_light), lights=lights, enable_shadow=bool(g(u, "enable_shadow", False)), shader_dir=str(g(u, "shader_dir", "")),
              renderer_kwargs=str(g(u, "_renderer_kwargs", "")), bg_name=str(g(u, "bg_name", "")), scene_name=str(g(u, "scene_name", "")),
              urdf_version=str(g(u, "urdf_version", "")), rgb_overlay_path=str(g(u, "rgb_overlay_path", "")))
    os.makedirs(dst, exist_ok=True)
    tmp = os.path.join(dst, "texpack.tmp.npz")
    extra = {}
    if any_frame:
        extra["normal_frame"] = np.concatenate([
            np.zeros(count, np.uint8) if bits is None else bits for count, bits in flips
        ])
        if len(extra["normal_frame"]) != len(F):
            raise ValueError("Normal frame and geometry pack disagree")
    np.savez_compressed(tmp, **extra, uv=np.concatenate(UV).astype(np.float32), vn=np.concatenate(VN).astype(np.float32), tri_mat=np.concatenate(TM).astype(np.int32),
                        tri_flat=np.concatenate(TF), tri_part=np.concatenate(TP).astype(np.int32))
    os.replace(tmp, os.path.join(dst, "texpack.npz"))
    json.dump(dict(materials=mats, entities=ent_names), open(os.path.join(dst, "materials.json"), "w"))
    json.dump(LJ, open(os.path.join(dst, "lights.json"), "w"))
    chk.update(src=src, n_mat=len(mats), n_tex=sum(m["diffuse"] is not None for m in mats),
               n_tex_nofile=sum(m["diffuse"] is not None and not m["diffuse"]["file"] for m in mats), sec=round(time.time() - t0, 1))
    json.dump(chk, open(os.path.join(dst, "export.json"), "w"))
    return chk
