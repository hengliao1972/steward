"""Steward CPU rasterization with USD base-color textures and metric camera depth."""
import cv2
import numpy as np
from PIL import Image

from physx_stack import Mesh
from physx_light import Lighting, read_room


def table_mesh(table, assets):
    vertices, faces, uv = [], [], []
    for i in range(3):
        for sign in (-1, 1):
            start = len(vertices)
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                vertices.append(np.roll([u, v, sign], i))
                uv.append([(u+1)/2, (v+1)/2])
            faces.extend([[start, start+1, start+2], [start, start+2, start+3]])
    folder = assets / "Material" / table["default"]
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
                   and ("basecolor" in p.stem.lower() or p.stem.lower().endswith("_diff")))
    if files:
        with Image.open(files[0]) as image:
            texture = np.asarray(image.convert("RGB"))
    else:
        # Procedural MDL finishes have no base-color image.
        texture = np.full((1, 1, 3), [143, 139, 133], np.uint8)
    return Mesh(np.array(vertices)*table["scale"]/2, np.array(faces), (1., 1., 1.), np.array(uv)[faces], texture)


def sample(mesh, indices, points):
    """Recover perspective-correct UVs on the winning triangles in object space."""
    a, b, c = mesh.vertices[mesh.faces[indices]].transpose(1, 0, 2)
    x, y, z = b-a, c-a, points-a

    def dot(v, w):
        return np.einsum("ij,ij->i", v, w)

    xx, yy, xy, xz, yz = dot(x, x), dot(y, y), dot(x, y), dot(x, z), dot(y, z)
    den = np.maximum(xx*yy-xy*xy, 1.e-30)
    beta, gamma = (yy*xz-xy*yz)/den, (xx*yz-xy*xz)/den
    weights = np.stack([1-beta-gamma, beta, gamma], axis=-1)
    uv = np.einsum("ni,nij->nj", weights, mesh.uv[indices])
    h, w = mesh.texture.shape[:2]
    x = (uv[:, 0]*w-.5) % w
    y = ((1-uv[:, 1])*h-.5) % h
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = (x0+1) % w, (y0+1) % h
    dx, dy = (x-x0)[:, None], (y-y0)[:, None]
    return ((1-dy)*((1-dx)*mesh.texture[y0, x0]+dx*mesh.texture[y0, x1]) +
            dy*((1-dx)*mesh.texture[y1, x0]+dx*mesh.texture[y1, x1]))


class View:
    def __init__(self, meshes, assets, layout, *, material_inputs=False):
        from _dojo_raster import raster
        self.raster = raster
        self.light = Lighting(assets, layout)
        self.table_id = len(meshes)
        self.meshes = dict(meshes)
        if layout.get("Table"):
            self.meshes["table"] = table_mesh(layout["Table"], assets)
        for name, mesh in self.meshes.items():
            if mesh.texture is not None:
                edge = 768 if name == "table" else 256
                mesh.texture = cv2.resize(mesh.texture, (edge, edge), interpolation=cv2.INTER_AREA)
        self.meshes.update(read_room(assets, layout, material_inputs=material_inputs))
        self.last_frames = None
        self.offsets = {}
        vertices, faces, ends = [], [], []
        nv, nf = 0, 0
        for name, mesh in self.meshes.items():
            vertices.append(np.asarray(mesh.vertices, "f"))
            faces.append(np.asarray(mesh.faces, np.int32)+nv)
            self.offsets[name] = nf
            nv += len(mesh.vertices)
            nf += len(mesh.faces)
            ends.append((nv, nf))
        self.ends = np.asarray(ends, np.int32)
        self.vertices = np.concatenate(vertices)
        self.faces = np.concatenate(faces)
        self.gloss = np.array([.08 if name.startswith(("L_", "R_")) else .022 for name in self.meshes])
        self.colors = np.array([m.color for m in self.meshes.values()])

    def project(self, camera, poses, intrinsics, height, width, count=None):
        transforms = np.linalg.inv(camera) @ poses
        return self.raster(self.vertices, self.faces, transforms, self.ends[:count], intrinsics, height, width)

    def shadow_map(self, poses):
        # Render only the arm and blocks from the dome's primary light, once per simulation state.
        direction = self.light.sun
        right = np.cross(direction, [0., 1., 0.])
        right /= np.linalg.norm(right)
        light = np.eye(4)
        light[:3, :3] = np.column_stack((right, np.cross(-direction, right), -direction))
        light[:3, 3] = np.array([0., -.05, .765]) + direction*5
        depth, _ = self.project(light, poses, (2400., 2400., 384., 384.), 768, 768, self.table_id)
        return light, depth

    def visibility(self, xyz, ids):
        light, depth = self.shadow
        local = (xyz-light[:3, 3]) @ light[:3, :3]
        x, y = np.moveaxis(np.rint(local[..., :2]*2400/np.maximum(local[..., 2:], .01)+383.5).astype(int), 2, 0)
        z = depth[y.clip(0, 767), x.clip(0, 767)]
        shadow = ((x >= 0) & (x < 768) & (y >= 0) & (y < 768) & (z > 0)
                  & (local[..., 2] > z+.003) & (ids <= self.table_id)).astype("f")
        near = cv2.GaussianBlur(shadow, (0, 0), 1.6)
        far = cv2.GaussianBlur(shadow, (0, 0), 6)
        return np.where(local[..., 2]-z < .055, near, far)

    def render(self, frames, camera, spec):
        h, w = spec["height"], spec["width"]
        k = spec["K"]
        intrinsics = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        poses = np.stack([np.eye(4) if name.startswith("room_") else frames[name.split("#")[0]]
                          for name in self.meshes])
        if frames is not self.last_frames:
            self.shadow = self.shadow_map(poses)
            self.last_frames = frames
        depth, triangles = self.project(camera, poses, intrinsics, h, w)
        ids = np.searchsorted(self.ends[:, 1], triangles, side="right")
        ids[triangles < 0] = -1
        rgb = np.rint(self.colors[ids]*255).astype(np.uint8)
        v = self.vertices[self.faces[triangles]]
        normals = np.cross(v[:, :, 1]-v[:, :, 0], v[:, :, 2]-v[:, :, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1.e-20)
        normals = np.einsum("...ij,...j->...i", poses[ids, :3, :3], normals)
        yy, xx = np.indices(depth.shape)
        rays = np.stack([(xx+.5-k[0, 2])/k[0, 0], (yy+.5-k[1, 2])/k[1, 1], np.ones_like(xx)], axis=-1)
        rays = rays @ camera[:3, :3].T
        xyz = camera[:3, 3]+rays*depth[..., None]
        ground = None
        for i, (name, mesh) in enumerate(self.meshes.items()):
            if mesh.texture is None:
                continue
            y, x = np.nonzero(ids == i)
            if not len(y):
                continue
            local = poses[i]
            points = (xyz[y, x]-local[:3, 3]) @ local[:3, :3]
            texels = sample(mesh, triangles[y, x]-self.offsets[name], points)
            rgb[y, x] = np.rint(texels[:, :3]).astype(np.uint8)
            if name == "room_ground":
                ground = (y, x, texels / 255)
        rgb = self.shade(rgb, normals, rays, xyz, ids, poses, ground)
        millimeters = np.where((depth > 0) & (depth < 65.535), np.rint(depth*1000), 0)
        return rgb, millimeters.astype(np.uint16)

    def shade(self, rgb, normals, rays, xyz, ids, poses, ground):
        return self.light.shade(rgb, normals, rays, self.visibility(xyz, ids), ids, self.gloss[ids, None])
