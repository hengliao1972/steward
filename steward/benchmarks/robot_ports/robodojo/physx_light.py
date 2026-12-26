"""Base-color sampling and lighting for the RoboDojo CPU pilot."""
from pathlib import Path

import cv2
import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from physx_stack import Mesh, matrix, stage_for


def ground_top(ground, maps):
    """Visible +Z face of RoboDojo's seven-metre ground cube, with face-varying UVs."""
    if ground["geometry"] != "cube" or ground["axis"] != "Z":
        raise ValueError("The X5 Fineline ground requires a Z-up cube")
    half = ground["thickness"] / 2
    # Ground._create_cube_ground authors scale before translate. USD scales
    # the translation too, including the half-thickness offset.
    offset = np.array(ground["default_pos"]) - [0., 0., half]
    # Subdivide to keep the visible region in front of each wrist's near plane.
    u, v = np.meshgrid(np.linspace(0, 1, 15), np.linspace(0, 1, 15))
    uv = np.column_stack((u.ravel(), v.ravel()))
    local = np.column_stack((uv * 2 - 1, np.ones(uv.shape[0])))
    vertices = (local + offset) * [3.5, 3.5, half]
    first = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()
    stride = u.shape[1]
    faces = first[:, None] + [0, 1, stride + 1, 0, stride + 1, stride]
    faces = faces.reshape(-1, 3)
    return Mesh(vertices, faces, (1., 1., 1.), uv[faces], maps, finish="Fineline")


def room_texture(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Missing room texture {path.name}")
    return cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)[:, :, ::-1]


def read_room(assets, layout, *, material_inputs=False):
    config = layout["Room"]
    directory = assets / "Room" / config["default"]
    stage = stage_for(directory / ("simple_room_nolight.usd" if config["default"] == "Simple_Room_nolight"
                                   else "base0.usd"))
    result, textures = {}, {}
    transform = matrix(config["default_pos"]+config["default_rot"])
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPrim()
        if material.GetName() == "Glass":
            continue
        if material not in textures:
            shader = material.GetChild("Shader")
            value = shader.GetAttribute("inputs:diffuse_texture").Get()
            if not value:
                color = shader.GetAttribute("inputs:diffuse_color_constant").Get()
                textures[material] = np.uint8(np.clip(np.array(color), 0, 1)*255).reshape(1, 1, 3)
            else:
                texture = room_texture(Path(value.resolvedPath))
                brightness = shader.GetAttribute("inputs:albedo_brightness").Get()
                if material_inputs and brightness is not None:
                    texture = np.uint8(np.clip(texture * brightness**(1/2.2), 0, 255))
                textures[material] = texture
        geo = UsdGeom.Mesh(prim)
        if not np.all(np.asarray(geo.GetFaceVertexCountsAttr().Get()) == 3):
            raise ValueError("Expected triangulated room geometry")
        m = np.asarray(cache.GetLocalToWorldTransform(prim))
        v = (np.asarray(geo.GetPointsAttr().Get()) @ m[:3, :3]+m[3, :3])*config["scale"]
        xyz = v @ transform[:3, :3].T + transform[:3, 3]
        indices = np.asarray(geo.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        st = np.asarray(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").ComputeFlattened())[indices]
        texture = textures[material]
        if material_inputs:
            shader = material.GetChild("Shader")
            scale = shader.GetAttribute("inputs:texture_scale").Get()
            if scale is not None:
                st = st*np.asarray(scale)
        result[f"room_{len(result)}"] = Mesh(xyz, indices, (1., 1., 1.), st, texture, finish=material.GetName())
    ground = layout.get("Ground", {})
    if material_inputs and ground.get("materials", {}).get("default") == "material_0564":
        from fineline import fineline_maps
        result["room_ground"] = ground_top(ground, fineline_maps(assets / "Material" / "material_0564"))
    return result


def normalized(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-9)


class Lighting:
    """Approximate the USD dome with low-resolution diffuse and glossy environment maps."""

    def __init__(self, assets, layout):
        sky = layout["Background"]
        path = assets / "Background" / sky["category_name"]
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"Missing HDR map {path}")
        env = cv2.resize(raw, (256, 128), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        env = env/np.maximum(env.mean(), .0001)*(sky["intensity"]/1000.)
        self.sky = env
        self.glossy = cv2.GaussianBlur(env, (0, 0), 3)
        self.diffuse = cv2.GaussianBlur(env, (0, 0), 18)
        # Choose the dominant upper-hemisphere source for a single depth shadow map.
        y, x = np.unravel_index(self.glossy[:50].mean(axis=2).argmax(), (50, 256))
        theta, phi = (x/256-.5)*2*np.pi, max(.65, (.5-y/128)*np.pi)
        self.sun = np.array([np.sin(theta)*np.cos(phi), np.cos(theta)*np.cos(phi), np.sin(phi)])

    @staticmethod
    def lookup(image, dirs):
        u = np.arctan2(dirs[..., 0], dirs[..., 1])/(2*np.pi)+.5
        v = .5-np.arcsin(np.clip(dirs[..., 2], -1, 1))/np.pi
        return cv2.remap(image, (u*256).astype("f"), (v*127).astype("f"), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)

    def shade(self, rgb, normals, rays, shadow, ids, gloss):
        view = -normalized(rays)
        nv = np.sum(view*normals, axis=-1, keepdims=True)
        normals = np.where(nv < 0, -normals, normals)
        reflection = 2*np.abs(nv)*normals-view
        spec = self.lookup(self.glossy, reflection)
        ambient = self.lookup(self.diffuse, normals)
        facing = np.maximum(normals @ self.sun, 0)[..., None]
        direct = .57*facing*(1-shadow[..., None]*.88)
        light = .29+.26*np.sqrt(np.minimum(ambient, 4))+direct
        linear = (rgb.astype("f")/255)**2.2*light + gloss*spec*(1-shadow[..., None]*.6)
        background = self.lookup(self.sky, normalized(rays))
        linear = np.where((ids < 0)[..., None], background, linear)
        return np.rint(255*np.clip(linear, 0, 1)**(1/2.2)).astype(np.uint8)
