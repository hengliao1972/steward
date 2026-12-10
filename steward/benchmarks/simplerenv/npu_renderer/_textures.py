"""Fill in the texture file of materials that SAPIEN reports without a file name (images embedded in a .glb).

Reads the glb container directly (JSON chunk plus BIN chunk, no third-party code) and accepts a material only
when the glb holds exactly one image of the material's reported size; otherwise it raises.
  arena     -> <asset dir>/hab2_bench_assets/stages/<scene name>.glb
  link_X    -> the visual mesh of link_X in the robot URDF of the episode's urdf_version
  object    -> <asset dir>/custom/models/<entity>/textured.glb
Writes materials_resolved.json next to materials.json (same content plus the file names and notes); images go to
``texdir`` named <md5 of the image bytes>_<w>x<h>.<ext>.
"""

import hashlib
import io
import json
import os
import struct
import xml.etree.ElementTree as ET

from PIL import Image


def resolve(scene_dir, data, desc, texdir):
    """``data``: the SimplerEnv asset directory. ``desc``: the robot description directory."""
    os.makedirs(texdir, exist_ok=True)
    M = json.load(open(os.path.join(scene_dir, "materials.json")))
    L = json.load(open(os.path.join(scene_dir, "lights.json")))


    def glb_images(fn):
        b = open(fn, "rb").read()
        magic, _ver, _n = struct.unpack_from("<4sII", b, 0)
        assert magic == b"glTF", fn
        off, js, binc = 12, None, None
        while off < len(b):
            ln, typ = struct.unpack_from("<I4s", b, off)
            chunk = b[off + 8: off + 8 + ln]
            if typ == b"JSON":
                js = json.loads(chunk)
            elif typ == b"BIN\x00":
                binc = chunk
            off += 8 + ln
        out = []
        for im in js.get("images", []):
            bv = js["bufferViews"][im["bufferView"]]
            raw = binc[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
            out.append((raw, im.get("mimeType", "image/png")))
        return out


    urdf_v = L.get("urdf_version") or "None"
    urdfs = [f for f in os.listdir(desc) if f.endswith(".urdf")]
    want = ("google_robot_meta_sim_fix_wheel_fix_fingertip.urdf" if urdf_v in ("None", "")
            else f"google_robot_meta_sim_fix_wheel_fix_fingertip_{urdf_v}.urdf")
    assert want in urdfs, (want, urdfs)
    link_mesh = {}
    for link in ET.parse(os.path.join(desc, want)).getroot().iter("link"):
        v = link.find("visual/geometry/mesh")
        if v is not None:
            link_mesh[link.get("name")] = os.path.join(desc, v.get("filename"))

    notes = []
    for m in M["materials"]:
        for slot in ("diffuse", "emis_tex"):
            t = m.get(slot)
            if t is None or t.get("file"):
                continue
            ent = m["first_entity"]
            if ent == "arena":
                glb = os.path.join(data, "hab2_bench_assets/stages", L["scene_name"] + ".glb")
            elif ent in link_mesh:
                glb = link_mesh[ent]
            else:  # scene objects: <asset dir>/custom/models/<entity>/textured.glb
                glb = os.path.join(data, "custom/models", ent, "textured.glb")
            if not glb or not glb.endswith(".glb") or not os.path.isfile(glb):
                raise RuntimeError(f"no glb for {ent}: {glb}")
            cands = []
            for raw, mime in glb_images(glb):
                im = Image.open(io.BytesIO(raw))
                if im.size == (t["w"], t["h"]):
                    cands.append((raw, mime))
            if len(cands) != 1:
                raise RuntimeError(f"{ent}: {len(cands)} images of size {t['w']}x{t['h']} in {glb}")
            raw, mime = cands[0]
            ext = {"image/png": "png", "image/jpeg": "jpg"}[mime]
            fn = os.path.join(os.path.abspath(texdir), "%s_%dx%d.%s" % (hashlib.md5(raw).hexdigest()[:16], t["w"], t["h"], ext))
            if not os.path.exists(fn):
                open(fn, "wb").write(raw)
            t["file"] = fn
            notes.append(dict(entity=ent, slot=slot, glb=glb, file=fn))
    M["resolve"] = dict(tool="npu_renderer (the single image of the reported size in the glb)", urdf=want, filled=notes)
    json.dump(M, open(os.path.join(scene_dir, "materials_resolved.json"), "w"))
    return notes


def resolve_maniskill2(scene_dir, texdir):
    """Write ``materials_resolved.json`` for a ManiSkill2 scene (most tabletop assets carry explicit files or none)."""
    os.makedirs(texdir, exist_ok=True)
    M = json.load(open(os.path.join(scene_dir, "materials.json")))
    notes = []
    for m in M["materials"]:
        for slot in ("diffuse", "emis_tex", "rough_tex", "metal_tex", "normal_tex"):
            t = m.get(slot)
            if t is None:
                continue
            fn = t.get("file") or ""
            if fn and os.path.isfile(fn):
                continue
            if slot in ("diffuse", "emis_tex") and not fn:
                # ManiSkill2 tabletop primitives rarely have embedded textures; drop unresolvable empty slot cleanly
                m[slot] = None
                notes.append(dict(entity=m.get("first_entity", ""), slot=slot, dropped=True))
    M["resolve"] = dict(tool="npu_renderer (maniskill2)", filled=notes)
    with open(os.path.join(scene_dir, "materials_resolved.json"), "w") as f:
        json.dump(M, f)
    return notes
