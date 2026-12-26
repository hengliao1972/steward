"""Material and lighting pass for the dual X5 PhysX scene."""
import re

import cv2
import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from fineline import ground_lighting, rear_aperture
from physx_light import normalized
from physx_stack import mesh_in, stage_for
from physx_view import View


def apply_material(mesh, prim, fallback=None):
    """Read linear UsdPreviewSurface or glTF parameters, including flattened X5 instances."""
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    shader = material.GetPrim().GetChild("Shader") if material else None
    if material and not shader:
        shader = next((s for s in material.GetPrim().GetChildren() if s.IsA(UsdShade.Shader)), None)
    if not shader:
        shader = fallback
    if not shader:
        return
    for color, metal, rough in (("diffuseColor", "metallic", "roughness"),
                                ("base_color_factor", "metallic_factor", "roughness_factor")):
        value = shader.GetAttribute("inputs:"+color).Get()
        if value is not None:
            mesh.color = tuple(np.clip(value[:3], 0, 1)**(1/2.2))
            for key, field in ((metal, "metallic"), (rough, "roughness")):
                parameter = shader.GetAttribute("inputs:"+key).Get()
                if parameter is not None:
                    setattr(mesh, field, float(np.clip(parameter, 0., 1.)))
            return


def add_housings(root, meshes):
    """Attach visual meshes to the fixed camera links without adding collision bodies."""
    housing = root.GetChild("camera").GetChild("visuals").GetChild("camera").GetChild("World")
    silver = housing.GetChild("Looks").GetChild("ID10").GetChild("ID10")
    for name, mesh in meshes.items():
        visual = root.GetChild(name).GetChild("visuals").GetChild(name)
        # The flattened link3 references a prototype of the camera finish.
        apply_material(mesh, visual.GetChild("node_STL_BINARY_").GetChild("mesh"), silver if name == "link3" else None)
    for name in ("camera_base", "camera"):
        body = root.GetChild(name)
        visual = body.GetChild("visuals").GetChild(name).GetChild("World").GetChild("mesh")
        meshes[name] = mesh_in(visual, body, (.7, .7, .7))
        apply_material(meshes[name], visual, silver)


def stand_meshes(path, scale):
    stage = stage_for(path)
    parts = {}
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Mesh(prim).ComputeVisibility() == "invisible":
            continue
        mesh = mesh_in(prim, stage.GetDefaultPrim(), (.6, .6, .6))
        mesh.vertices *= scale
        apply_material(mesh, prim)
        parts["camera_stand#"+str(prim.GetPath())] = mesh
    if not parts:
        raise ValueError("No visible meshes in the X5 stand")
    return parts


class TableFinish:
    """Mahogany OmniPBR inputs in material_0122. The ORM and normal maps store linear data."""

    def __init__(self, folder, scale):
        self.scale = np.array(scale[:2])
        mdl = (folder / "Mahogany_Planks.mdl").read_text(encoding="utf8")
        tint = re.search(r"diffuse_tint:\s*color\(([^)]+)\)", mdl)
        if not tint:
            raise ValueError("Expected a diffuse tint on the stacking table")
        self.tint = np.broadcast_to([float(v.strip().rstrip("f")) for v in tint[1].split(",")], (3,))
        self.normal = self.read(folder / "Mahogany_Planks_N.png")
        self.orm = self.read(folder / "Mahogany_Planks_ORM.png")

    @staticmethod
    def read(path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Missing table map {path}")
        return cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()

    def sample(self, points, mask):
        # Use tabletop coordinates for the two linear maps. Base color follows the mesh UVs.
        uv = points[:, :2] / self.scale * [1, -1]+.5
        coords = np.zeros((*mask.shape, 2), dtype="f")
        coords[mask] = uv*self.normal.shape[0]-.5

        def lookup(texture):
            pixels = cv2.remap(texture, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            return pixels[mask].astype("f")/255.

        return lookup(self.normal)*2-1, lookup(self.orm)


def contact_map(depth, density):
    """Ambient occlusion on a plane four meters from the projection camera."""
    heights = depth-4.
    strength = np.zeros_like(depth)
    for elevation, spread, opacity in ((.009, .005, 1.6), (.055, .016, 1.), (.23, .054, .82)):
        footprint = ((depth > 0) & (heights < elevation)).astype("f")
        strength += cv2.GaussianBlur(footprint, (0, 0), spread*density)*opacity
    return np.exp(-strength)


class StudioView(View):
    """Shade the moving PhysX geometry with the studio dome and material-dependent reflections."""

    contact_size = 768

    def __init__(self, meshes, assets, layout):
        super().__init__(meshes, assets, layout, material_inputs=True)
        table = layout["Table"]
        self.table_height = table["scale"][2]/2
        self.finish = TableFinish(assets / "Material" / table["default"], table["scale"])
        self.metal = np.array([m.metallic for m in self.meshes.values()], dtype="f")
        self.rough = np.array([m.roughness for m in self.meshes.values()], dtype="f")
        # The studio's key light appears on the left in the X5 head and wrist views.
        self.light.sun[0] *= -1
        self.light.sky = self.light.sky[:, ::-1].copy()
        self.sharp = cv2.GaussianBlur(self.light.sky, (0, 0), 1.1)
        self.broad = cv2.GaussianBlur(self.light.sky, (0, 0), 13)
        self.overhead = self.light.sky[:12].mean(axis=(0, 1))
        self.wood = np.array([m.finish == "WoodWall" for m in self.meshes.values()])
        self.parquet = np.array([m.finish == "ParquetFloor" for m in self.meshes.values()])
        if "room_ground" in self.meshes:
            self.window = rear_aperture(self.meshes)
            self.floor_key = normalized(.5 * self.light.sun + [0., .5, .12])
        self.blocks = np.array([name.startswith("block_") for name in self.meshes])

    def shadow_map(self, poses):
        # From below the desk the closest surface is the underside of each occluder.
        # Project it onto the tabletop, broadening its footprint with height.
        size = self.contact_size
        camera = poses[self.table_id].copy()
        camera[:3, 3] += camera[:3, 2]*(self.table_height-4.)
        lens = (2*size, 2*size, size/2, size/2)
        depth, _ = self.project(camera, poses, lens, size, size, self.table_id)
        self.contact = contact_map(depth, size/2)
        return super().shadow_map(poses)

    def visibility(self, xyz, ids):
        # Partition the shadow by blocker distance so a raised arm casts a soft penumbra.
        light, depth = self.shadow
        p = (xyz-light[:3, 3]) @ light[:3, :3]
        uv = p[..., :2]*2400./np.maximum(p[..., 2:], .01)+383.5
        z = cv2.remap(depth, uv.astype("f"), None, cv2.INTER_NEAREST)
        gap = p[..., 2]-z
        mask = (ids <= self.table_id) & (z > 0) & (gap > .002)
        shadow = np.zeros_like(z)
        for limit, sigma, opacity in ((.08, 3.2, .84), (.29, 11, .62), (np.inf, 22, .29)):
            band = (mask & (gap < limit)).astype("f")
            shadow += opacity*cv2.GaussianBlur(band, (0, 0), sigma)
            mask &= gap >= limit
        return np.minimum(shadow, 1.)

    def shade(self, rgb, normals, rays, xyz, ids, poses, ground):
        normals = normals.astype("f")
        base = (rgb.astype("f")/255)**2.2
        rough = self.rough[ids, None]
        metal = self.metal[ids, None]
        table = poses[self.table_id]
        top = (ids == self.table_id) & ((normals @ table[:3, 2]) > .99)
        if top.any():
            points = (xyz[top]-table[:3, 3]) @ table[:3, :3]
            micro, orm = self.finish.sample(points, top)
            micro[:, :2] *= .39
            normals[top] = normalized(micro) @ table[:3, :3].T
            # Approximate the warm response of the mahogany MDL in linear RGB.
            base[top] *= self.finish.tint * [1., .71, .69]
            rough[top] = orm[:, 1:2]
            metal[top] = orm[:, 2:3]

        view = -normalized(rays.astype("f"))
        nv = np.sum(view*normals, axis=-1, keepdims=True)
        normals = np.where(nv < 0, -normals, normals)
        nv = np.abs(nv).clip(0, 1)
        reflection = 2*nv*normals-view
        fine = self.light.lookup(self.sharp, reflection)
        broad = self.light.lookup(self.broad, reflection)
        blend = np.clip((rough-.18)/.17, 0, 1)
        env = fine*(1-blend)+broad*blend
        shadow = self.visibility(xyz, ids)[..., None]
        facing = np.maximum(normals @ self.light.sun, 0)[..., None]
        diffuse = .40+.82*facing*(1-.68*shadow)
        diffuse[top] *= 2.72
        block = self.blocks[ids]
        diffuse[block] = .66+.62*facing[block]*(1-.4*shadow[block])
        room = ids > self.table_id
        floor = self.parquet[ids]
        wood = self.wood[ids]
        diffuse[room] = .45
        diffuse[wood] = .20
        diffuse[floor] = .115
        f0 = .04*(1-metal)+base*metal
        fresnel = f0+(np.maximum(1-rough, f0)-f0)*(1-nv)**5
        spec = fresnel*env*(1-.55*shadow)*.30
        spec[top] *= [1., .95, .87]
        spec[room] *= .45
        spec[block] *= 1.65
        spec[floor] = fresnel[floor]*(fine[floor]*.22+broad[floor]*.06)
        if ground is not None:
            y, x, grain = ground
            n = normalized(grain[:, 3:6] * 2 - 1)
            v = view[y, x]
            reflected = 2 * (n * v).sum(-1, keepdims=True) * n - v
            diffuse[y, x], spec[y, x] = ground_lighting(xyz[y, x], reflected, n, v, grain,
                                                       self.window, self.floor_key)
        if top.any():
            # Smooth the pole of the lat-long dome over the rough wood surface.
            up = np.maximum(reflection[top, 2:3], 0)
            spec[top] += .05*self.overhead*up**6*(1-.5*shadow[top])*[1., 1., .79]
        polished = metal[..., 0] > .7
        spec[polished] *= .42
        diffuse[polished] *= .18
        linear = base*(1-metal)*diffuse + spec
        # Compress studio highlights without clipping metallic edges to white.
        bright = np.maximum(linear-.46, 0)
        linear += bright/(1+bright/.54)-bright
        if top.any():
            size = self.contact_size
            uv = (points[:, :2]+1)*(size/2)-.5
            coords = np.full((*ids.shape, 2), -1., "f")
            coords[top] = uv
            occlusion = cv2.remap(self.contact, coords, None, cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=1.)
            linear *= occlusion[..., None]
        miss = ids < 0
        if miss.any():
            linear[miss] = self.light.lookup(self.light.sky, -view)[miss]
        image = np.rint(255*np.clip(linear, 0, 1)**(1/2.2)).astype(np.uint8)
        return smooth_edges(image)


def smooth_edges(image):
    """Reduce high-contrast stair steps in RGB without filtering sensor depth."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    weight = np.clip((contrast.astype("f")-22)/100, 0, .8)[..., None]
    softened = cv2.GaussianBlur(image, (3, 3), .74)
    return np.rint(image*(1-weight)+softened*weight).astype(np.uint8)
