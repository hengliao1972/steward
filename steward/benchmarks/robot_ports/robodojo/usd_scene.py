"""OpenUSD mesh and material import for the CPU development suite."""
from dataclasses import replace
import io
import json
import re

import numpy as np
from PIL import Image
from pxr import Ar, Usd, UsdGeom, UsdShade

from cpu import Cpu
from dojo_tasks import object_records
from physx_stack import Mesh, matrix, robot, stage_for
from physx_view import View
from steward.ego.lite_port_motion import rigid


def triangulate(counts):
    """Fan indices in face-corner space, retaining seams on indexed USD primvars."""
    if not len(counts) or counts.min() < 3:
        raise ValueError("Expected polygons with at least three corners")
    if counts.max() == 3:
        return np.arange(len(counts)*3, dtype=np.int32).reshape(-1, 3)
    start = np.cumsum(counts)-counts
    first = np.repeat(start, counts-2)
    second = np.arange(len(first))+1+np.repeat(2*np.arange(len(counts)), counts-2)
    return np.stack((first, second, second+1), axis=1)


def read_texture(path):
    asset = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(path))
    if not asset:
        raise ValueError(f"Cannot resolve USD texture {path}")
    with Image.open(io.BytesIO(asset.GetBuffer())) as image:
        image.thumbnail((512, 512))
        return np.array(image.convert("RGB"))


def mdl_color(node):
    """Read literal tints on named vMaterials presets without executing MDL code."""
    value = node.GetAttribute("info:mdl:sourceAsset").Get()
    preset = node.GetAttribute("info:mdl:sourceAsset:subIdentifier").Get()
    if not value or not value.resolvedPath or not preset:
        return None
    source = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(value.resolvedPath))
    text = bytes(source.GetBuffer()).decode("utf8", errors="replace")
    _, _, body = text.partition(f"export material {preset}(")
    match = re.search(r"color_(?:2|diffuse):\s*color\(([\d.,f\s]+)\)", body.split("export material")[0])
    if match:
        tint = [float(n.strip().rstrip("f")) for n in match[1].split(",")]
        if len(tint) == 3:
            return tuple(np.clip(tint, 0, 1)**(1/2.2))
    return None


def material(prim):
    bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPrim()
    color = (.72, .72, .72)
    display = UsdGeom.Mesh(prim).GetDisplayColorAttr().Get()
    if display:
        color = tuple(display[0])
    if bound:
        presets = {"Laminate_Oak": (.78, .57, .34), "Wood_Tiles_Ash_Cubes": (.63, .44, .24),
                   "Marble_Smooth": (.95, .94, .91), "Copper": (.85, .46, .29)}
        color = presets.get(bound.GetName(), color)
        for node in Usd.PrimRange(bound):
            color = mdl_color(node) or color
            for attr in ("inputs:diffuseColor", "inputs:base_color_factor", "inputs:diffuse_color_constant"):
                constant = node.GetAttribute(attr).Get()
                if constant is not None:
                    color = tuple(np.clip(constant[:3], 0, 1)**(1/2.2))
            asset = node.GetAttribute("inputs:diffuse_texture").Get()
            if node.GetName() == "baseColorTex":
                asset = node.GetAttribute("inputs:texture").Get()
            if node.GetName() in {"tex_base_color", "diffuseTexture", "Image_Texture", "图像纹理"}:
                asset = node.GetAttribute("inputs:file").Get()
            if asset and asset.resolvedPath:
                return (1., 1., 1.), read_texture(asset.resolvedPath)
    return color, None


def texture_coordinates(owner, uv):
    """Apply the USD texture transform, including unit conversion for the conveyor photo."""
    bound = UsdShade.MaterialBindingAPI(owner).ComputeBoundMaterial()[0].GetPrim()
    if not bound:
        return uv
    for node in Usd.PrimRange(bound):
        if node.GetAttribute("info:id").Get() != "UsdTransform2d":
            continue
        scale = node.GetAttribute("inputs:scale").Get() or (1., 1.)
        angle = np.deg2rad(node.GetAttribute("inputs:rotation").Get() or 0.)
        offset = node.GetAttribute("inputs:translation").Get() or (0., 0.)
        c, s = np.cos(angle), np.sin(angle)
        return ((uv*scale) @ np.array([[c, s], [-s, c]])+offset).astype("f")
    return uv


def load_parts(path, scale):
    stage = stage_for(path)
    cache = UsdGeom.XformCache()
    parts = {}
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or "/collision" in str(prim.GetPath()).lower():
            continue
        geo = UsdGeom.Mesh(prim)
        if geo.ComputeVisibility() == UsdGeom.Tokens.invisible or geo.GetPurposeAttr().Get() in ("guide", "proxy"):
            continue
        transform = np.array(cache.GetLocalToWorldTransform(prim))
        points = np.asarray(geo.GetPointsAttr().Get())
        xyz = (points @ transform[:3, :3]+transform[3, :3])*scale
        counts = np.asarray(geo.GetFaceVertexCountsAttr().Get())
        corners = triangulate(counts)
        faces = np.asarray(geo.GetFaceVertexIndicesAttr().Get())[corners]
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        subsets = UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()
        assignment = np.zeros(len(counts), np.int32)
        for i, subset in enumerate(subsets, 1):
            assignment[np.asarray(subset.GetIndicesAttr().Get())] = i
        groups = np.repeat(assignment, counts-2)
        for i, owner in enumerate([prim]+[s.GetPrim() for s in subsets]):
            mask = groups == i if subsets else slice(None)
            if subsets and not mask.any():
                continue
            color, texture = material(owner)
            uv = None
            if texture is not None and st:
                coords = np.array(st.ComputeFlattened())
                uv = coords[corners[mask] if st.GetInterpolation() == "faceVarying" else faces[mask]]
                uv = texture_coordinates(owner, uv)
            elif texture is not None:
                color = tuple(texture.mean(axis=(0, 1))/255.)
                texture = None
            indices = faces[mask]
            if subsets:
                used, flat = np.unique(indices.ravel(), return_inverse=True)
                vertices, indices = xyz[used], flat.reshape(-1, 3)
            else:
                vertices = xyz
            parts[str(owner.GetPath())] = Mesh(vertices.astype("f"), indices, color, uv, texture)
    if not parts:
        raise ValueError(f"No render meshes in {path}")
    return parts


def moving_part(category, path, name):
    if category == "SpringButton" and "/E_button_" in path:
        return name
    if category == "toaster" and "/link_" in path:
        return "lever"
    if category == "egg_holder" and "/E_lid_" in path:
        return "carton"
    if category == "laptop" and "/E_displayer_" in path:
        return "screen"
    return None


class UsdCpu(Cpu):
    """Use live CPU body transforms with the USD visuals. Collision and scoring stay in Cpu."""
    renderer = "mujoco-cpu-usd-tex-lit"

    def __init__(self, profile, assets, task, layout):
        super().__init__(profile, assets, task, layout)
        saved = json.loads(layout.read_bytes())
        base = task.removesuffix("_random")
        if base == "general_pickup":
            target = self.goal.items["target"]
            self.instruction = f"Lift only the {target.category.replace('_', ' ')} at least 10 cm."
        elif base == "classify_objects":
            self.instruction = "Sort the objects by category, one category per basket. Return both arms to their initial poses."
        elif base == "classify_objects_by_language":
            groups = [self.goal.items[f"cat{i}_0"].category.replace("_", " ") for i in range(3)]
            self.instruction = ("Sort into the left, middle and right baskets respectively, " + ", ".join(groups)
                                + ". Return both arms to their initial poses.")
        meshes, cache = {}, {}
        self.fixed, self.moving = {}, {}
        if saved.get("Table"):
            table = saved["Table"]
            self.fixed["table"] = matrix(table["default_pos"]+table["default_ori"])
        for name, obj, folder in object_records(assets, saved, include_stand=True):
            category = folder.parent.name
            if category in {"camera_stand", "conveyor", "photo"}:
                self.fixed[name] = matrix(obj["default_pos"]+obj["default_ori"])
            file = folder / ("object.usd" if category in {"camera_stand", "photo"} else "object.usdz")
            key = file, tuple(obj["scale"])
            if key not in cache:
                cache[key] = load_parts(*key)
            for i, (path, mesh) in enumerate(cache[key].items()):
                joint = moving_part(category, path, name)
                body = name
                if joint:
                    body = name+"@part"
                    link = self.model.joint(joint).bodyid[0]
                    self.moving[body] = link, np.linalg.inv(self.transform(link)) @ self.transform(name)
                meshes[f"{body}#{i}"] = replace(mesh)
        _, arm = robot(stage_for(assets / "Robots/x5/ARX.usd"))
        for side in "LR":
            meshes.update({side+"_"+name: mesh for name, mesh in arm.items()})
        self.bodies = {name.split("#")[0] for name in meshes} - self.fixed.keys() - self.moving.keys()
        self.view = View(meshes, assets, saved)
        self.last_step = -1

    def transform(self, key):
        body = self.data.body(key)
        return rigid(body.xpos, body.xmat.reshape(3, 3))

    def capture(self, name, spec):
        if self.last_step != self.steps:
            self.frames = dict(self.fixed)
            self.frames.update({key: self.transform(key) for key in self.bodies})
            self.frames.update({key: self.transform(i) @ offset for key, (i, offset) in self.moving.items()})
            self.last_step = self.steps
        return self.view.render(self.frames, self.camera(name), spec)
