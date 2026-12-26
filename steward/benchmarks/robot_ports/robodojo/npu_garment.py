"""Dynamic X5 garment meshes and recorded-camera RGB-D capture through Ascend T2."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade
import torch

from port import camera_specs
from npu_view import NpuView
from physx_stack import Mesh, matrix, pose, rigid, robot, stage_for, stand_path
from physx_surface import add_housings, stand_meshes


@dataclass(kw_only=True)
class GarmentMesh(Mesh):
    roughness_map: np.ndarray


def _material(path, uv):
    """Resolve the layout override applied to both garment material subsets."""
    stage = Usd.Stage.Open(str(path.resolve(strict=True)))
    shader = next(p for p in stage.Traverse() if p.IsA(UsdShade.Shader)
                  and p.GetAttribute("info:id").Get() == "UsdPreviewSurface")

    def source(node, attr):
        connection, = node.GetAttribute("inputs:" + attr).GetConnections()
        return stage.GetPrimAtPath(connection.GetPrimPath())

    def texture(attr, mode):
        node = source(shader, attr)
        path = node.GetAttribute("inputs:file").Get().resolvedPath
        transform = source(node, "st")
        scale = np.asarray(transform.GetAttribute("inputs:scale").Get())
        shift = np.asarray(transform.GetAttribute("inputs:translation").Get())
        if transform.GetAttribute("inputs:rotation").Get() not in (0., None):
            raise ValueError("Unexpected garment UV rotation")
        with Image.open(path) as image:
            pixels = np.array(image.convert(mode))
        return pixels, (uv * scale + shift).astype(np.float32)

    color, coords = texture("diffuseColor", "RGB")
    rough, rough_coords = texture("roughness", "L")
    if not np.array_equal(coords, rough_coords):
        raise ValueError("Expected shared garment color and roughness coordinates")
    return color, coords, rough


def load_garment(assets, layout):
    """Read Top_Long in physics point order, with world-space positions and per-corner UVs."""
    record, = layout["Garment"]["Top_Long"]
    folder = Path(assets) / "Object/RoboDojo/Garment/Top_Long" / f"{record['category_idx']:05d}"
    stage = stage_for(folder / "object.usdz")
    prim = stage.GetPrimAtPath("/World/mesh")
    mesh = UsdGeom.Mesh(prim)
    if not mesh or not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("Expected a triangular Top_Long garment at /World/mesh")
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
    st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if not st or st.GetInterpolation() != "faceVarying":
        raise ValueError("Expected per-corner Top_Long UVs")
    uv = np.array(st.ComputeFlattened(), dtype=np.float32).reshape(len(faces), 3, 2)
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    xyz = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
    world = matrix(record["default_pos"] + record["default_ori"])
    xyz = (xyz * record["scale"]) @ world[:3, :3].T + world[:3, 3]
    path = Path(assets) / record["visual"]["visual_usd_path"].removeprefix("$Robodojo_ASSETS/")
    color, uv, rough = _material(path, uv)
    return GarmentMesh(xyz.astype(np.float32), faces, (1., 1., 1.), uv, color,
                       roughness=rough.mean()/255., finish="Top_Long", roughness_map=rough)


def _replace_vertices(scene, mesh, chunk_size):
    """Refresh T2 positions and all affected culling spheres, including a mixed final chunk."""
    vertices = scene["V"]
    vertices[:len(mesh.vertices)].copy_(torch.as_tensor(mesh.vertices, device=vertices.device))
    count = (len(mesh.faces) + chunk_size - 1) // chunk_size
    faces = scene["Fg"][:chunk_size * count]
    padding = count * chunk_size - len(faces)
    if padding:
        faces = torch.cat((faces, faces[-1:].expand(padding, 3)))
    points = vertices.index_select(0, faces.flatten().int()).reshape(count, chunk_size * 3, 3)
    center = .5 * (points.amin(dim=1) + points.amax(dim=1))
    scene["cc"][:count].copy_(center)
    scene["cr"][:count].copy_((points - center[:, None]).norm(dim=2).amax(dim=1))


class GarmentView:
    """One deforming world-space target followed by the rigid stand and the two X5 arms."""

    def __init__(self, assets, layout, rig, device):
        assets = Path(assets)
        self.rig = rig
        self.specs = camera_specs(rig.profile)
        self.mesh = load_garment(assets, layout)
        meshes = {"target": self.mesh}
        stand, = layout["Geometry"]["camera_stand"]
        meshes.update(stand_meshes(stand_path(assets, stand), stand["scale"]))
        stage = stage_for(assets / "Robots/x5/ARX.usd")
        _, visuals = robot(stage)
        add_housings(stage.GetDefaultPrim(), visuals)
        self.links = [side + "_" + name for side in "LR" for name in visuals]
        meshes.update({key: visuals[key[2:]] for key in self.links})
        table = layout["Table"]
        self.fixed = {"target": np.eye(4), "footprint": np.eye(4),
                      "table": matrix(table["default_pos"] + table["default_ori"]),
                      "camera_stand": matrix(stand["default_pos"] + stand["default_ori"])}
        optical = rigid(r=np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]))
        self.mounts = {c["id"]: (c["body"], pose(c["mount"]) @ optical) for c in rig.profile["cameras"]}
        self.frames = self._frames(rig.profile["arms"][0]["home"])
        self.updates = 0
        self.view = NpuView(meshes, assets, layout, device)

    def _frames(self, joints):
        home = self.rig.profile["arms"][0]["home"]
        if isinstance(joints, dict):
            if joints.keys() != home.keys():
                raise ValueError("Expected the X5 joint names from the rig home pose")
            joints = [joints[key] for key in home]
        values = np.asarray(joints, dtype=float)
        if values.shape != (len(home),) or not np.isfinite(values).all():
            raise ValueError("Expected one finite value per X5 joint, including both fingers")
        q = dict(zip(home, values, strict=True))
        return self.fixed | {key: self.rig.fk(key, q) for key in self.links}

    @torch.no_grad()
    def update(self, vertices, joints):
        """Apply world-space meters in USD order and joint values in rig home order."""
        if self.view.renderer is None:
            raise RuntimeError("NPU view has been closed")
        from proxy2real_render.ascrip_kernels.layout import CHUNK_SIZE

        vertices = np.asarray(vertices, dtype=np.float32)
        if vertices.shape != self.mesh.vertices.shape or not np.isfinite(vertices).all():
            raise ValueError("Expected finite world-space garment vertices in USD order")
        frames = self._frames(joints)
        self.mesh.vertices[:] = vertices
        _replace_vertices(self.view.renderer.scene, self.mesh, CHUNK_SIZE)
        self.view.shader.update_garment(self.mesh)
        self.view.previous = None
        self.frames = frames
        self.updates += 1

    def render(self, cam, *, K=None, world_from_optical=None):
        """Return RGB uint8 and optical depth uint16 in mm. Overrides apply to this capture only."""
        spec = self.specs[cam]
        if K is not None:
            k = np.asarray(K, dtype=float)
            if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
                    or not np.allclose(k[2], [0, 0, 1]) or k[0, 1] != 0 or k[1, 0] != 0):
                raise ValueError("Expected a 3x3 pinhole camera matrix")
            spec = dict(spec, K=k)
        if world_from_optical is None:
            body, mount = self.mounts[cam]
            camera = self.frames[body] @ mount
        else:
            camera = np.asarray(world_from_optical, dtype=float)
            if (camera.shape != (4, 4) or not np.isfinite(camera).all()
                    or not np.allclose(camera[3], [0, 0, 0, 1])):
                raise ValueError("Expected a 4x4 world-from-optical transform")
        return self.view.render(self.frames, camera, spec)

    def evidence(self):
        return dict(self.view.evidence(), garment_updates=self.updates, garment_vertices=len(self.mesh.vertices),
                    garment_triangles=len(self.mesh.faces))

    def close(self):
        self.view.close()
