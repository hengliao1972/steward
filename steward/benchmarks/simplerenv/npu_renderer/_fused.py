"""Translate resolved SAPIEN 2 scene data to the shared deferred shader layout once per episode."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def convert(geo, src):
    out = src / "fused"
    out.mkdir(exist_ok=True)
    with np.load(geo) as geometry:
        faces = geometry["F"]
        vertices = geometry["V"]
    with np.load(src / "texpack.npz") as data:
        frame = data.get("normal_frame")
        t = {name: data[name] for name in ("tri_mat", "uv", "vn", "tri_flat")}
    mid = next(
        (np.load(src / n) for n in ["tri_mat_resolved2.npy", "tri_mat_resolved.npy"] if (src / n).exists()),
        t["tri_mat"],
    )
    mats = next(
        json.loads((src / n).read_text())["materials"]
        for n in ["materials_resolved2.json", "materials_resolved.json", "materials.json"]
        if (src / n).exists()
    )

    def field(key):
        return np.asarray([m[key] for m in mats], np.float32)[mid]

    uv = t["uv"][faces]
    cn = t["vn"][faces]
    flat = t["tri_flat"].astype(bool) | (np.linalg.norm(cn, axis=2).min(axis=1) < 0.5)
    tri = vertices[faces[flat]]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cn[flat] = (normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8))[:, None, :]
    tex = {}
    meta = []
    ids = {}

    def slot(key):
        result = []
        for m in mats:
            f = (m.get(key) or {}).get("file", "")
            path = src / f
            if not f or not path.is_file():
                result.append(-1)
                continue
            srgb = key in ("diffuse", "emis_tex")
            if (path, srgb) not in ids:
                i = ids[path, srgb] = len(ids)
                with Image.open(path) as image:
                    im = np.array(image.convert("RGB"))
                tex[f"tex_{i}"] = im
                meta.append(dict(srgb=srgb, mips=1, shape=list(im.shape)))
            result.append(ids[path, srgb])
        return np.array(result, np.int32)[mid]

    tb, tr, tm, tn, te = map(slot, ["diffuse", "rough_tex", "metal_tex", "normal_tex", "emis_tex"])
    if frame is not None:
        from steward_npu.sim_bridge.normal_frame import oriented_image

        for code in (1, 2, 3):
            mask = (frame == code) & (tn >= 0)
            for source in np.unique(tn[mask]):
                tn[mask & (tn == source)] = len(meta)
                tex[f"tex_{len(meta)}"] = oriented_image(tex[f"tex_{source}"], code)
                meta.append(meta[source].copy())
    if os.getenv("SX_NPU_S2_NORMALS") == "1" and np.any(tn >= 0):
        # Normal and roughness slots may share the same linear image. Tag the
        # normal ID per triangle, never the texture or another material slot.
        nearest = np.array([(m.get("normal_tex") or {}).get("filter_mode") == "nearest"
                            for m in mats], dtype=bool)[mid] & (tn >= 0)
        vendor = Path(os.environ.get("STEWARD_NPU_TEX_VENDOR", "")).resolve()
        record = vendor.parent.parent.parent / "build_record.json"
        if not record.is_file() or not json.loads(record.read_text()).get("sapien2_normal_sha256"):
            raise ValueError("SX_NPU_S2_NORMALS needs a --sapien2-normals build and explicit vendor")
        # Bit 29 preserves surface orientation. Bit 30 independently selects
        # nearest filtering. Negative IDs remain the no-texture sentinel.
        tn[tn >= 0] |= 1 << 29
        tn[nearest] |= 1 << 30
    np.savez(out / "template.npz", base=field("base_color"), uv=uv, tb=tb, **tex)
    np.savez(
        out / "lit_extra.npz",
        cn=cn,
        tr=tr,
        tm=tm,
        tn=tn,
        te=te,
        rough=field("roughness"),
        metal=field("metallic"),
        spec=field("specular"),
        emis=np.array([(m.get("emission") or [0] * 3)[:3] for m in mats])[mid],
    )
    (out / "template.json").write_text(json.dumps(dict(textures=meta)))
    lights = json.loads((src / "lights.json").read_text())
    for light in lights["lights"]:
        for prop in ["direction", "position"]:
            if prop in light:
                light[prop + "_world"] = light[prop]
    (out / "lights.json").write_text(json.dumps(lights))
    return out
