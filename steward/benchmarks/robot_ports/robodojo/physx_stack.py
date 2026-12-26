"""Experimental OpenUSD to PhysX CPU adapter, limited to the dual X5 stack_blocks scene."""
from dataclasses import dataclass
import io
import json

import numpy as np
from PIL import Image
from pxr import Ar, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from steward.ego.lite_port_motion import pose, rigid, rotation, xyzq


def matrix(x):
    return rigid(x[:3], rotation(x[3:]))


def values(m):
    result = xyzq(m)
    return result["p"] + result["q"]


def frame(prim, translation, orientation):
    p = prim.GetAttribute("physics:"+translation).Get()
    q = prim.GetAttribute("physics:"+orientation).Get()
    return [*p, q.GetReal(), *q.GetImaginary()]


def stage_for(path):
    stage = Usd.Stage.Open(str(path.resolve(strict=True)))
    if UsdGeom.GetStageUpAxis(stage) != "Z" or not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1):
        raise ValueError(f"Expected a Z-up meter asset at {path}")
    return stage


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    color: tuple
    uv: np.ndarray | None = None
    texture: np.ndarray | None = None
    metallic: float = 0.
    roughness: float = .5
    finish: str = ""


def mesh_in(prim, root, color):
    """Convert USD row-vector transforms and indices to the parent rigid body's frame."""
    mesh = UsdGeom.Mesh(prim)
    if not mesh or not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError(f"Expected triangle mesh at {prim.GetPath()}")
    cache = UsdGeom.XformCache()
    local = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(root).GetInverse())
    xyz = np.asarray(mesh.GetPointsAttr().Get()) @ local[:3, :3] + local[3, :3]
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    return Mesh(xyz.astype(np.float32), faces, color)


def block_mesh(stage):
    root = stage.GetDefaultPrim()
    visual = root.GetChild("visual")
    collision = root.GetChild("collision")
    if (not root.HasAPI(UsdPhysics.RigidBodyAPI) or
            not UsdPhysics.CollisionAPI(collision).GetCollisionEnabledAttr().Get() or
            UsdPhysics.MeshCollisionAPI(collision).GetApproximationAttr().Get() != "boundingCube"):
        raise ValueError("Expected the official boundingCube block collider")
    points = mesh_in(collision, root, ()).vertices
    lo, hi = points.min(axis=0), points.max(axis=0)
    mesh = mesh_in(visual, root, (1., 1., 1.))
    st = UsdGeom.PrimvarsAPI(visual).GetPrimvar("st")
    if st.GetInterpolation() != "faceVarying":
        raise ValueError("Expected per-corner UV coordinates")
    mesh.uv = np.asarray(st.ComputeFlattened()).reshape(len(mesh.faces), 3, 2)
    shader = root.GetChild("Looks").GetChild("mat0").GetChild("baseColorTex")
    path = shader.GetAttribute("inputs:texture").Get().resolvedPath
    asset = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(path))
    with Image.open(io.BytesIO(asset.GetBuffer())) as image:
        mesh.texture = np.asarray(image.convert("RGB"))
    return mesh, (hi-lo)/2, (hi+lo)/2


def robot(stage):
    """Read both visual and collision meshes, physical mass properties and joint frames."""
    root = stage.GetDefaultPrim()
    links, meshes = [], {}
    for i in range(9):
        name = f"link{i}" if i else "base_link"
        body = root.GetChild(name)
        if not body.HasAPI(UsdPhysics.MassAPI):
            raise ValueError(f"Missing X5 mass properties for {name}")
        shape = body.GetChild("collisions").GetChild(name).GetChild("node_STL_BINARY_")
        # The standalone SDK cooks one hull for link3, whose USD requests decomposition.
        expected = "convexDecomposition" if name == "link3" else "convexHull"
        if UsdPhysics.MeshCollisionAPI(shape).GetApproximationAttr().Get() != expected:
            raise ValueError(f"Unexpected X5 collider for {name}")
        hull = mesh_in(shape.GetChild("mesh"), body, ()).vertices
        visual = body.GetChild("visuals").GetChild(name).GetChild("node_STL_BINARY_").GetChild("mesh")
        color = (.18, .22, .26) if i > 6 else (.78, .81, .83)
        meshes[name] = mesh_in(visual, body, color)
        record = dict(name=name, hull=np.unique(hull, axis=0), mass=body.GetAttribute("physics:mass").Get(),
                      inertia=list(body.GetAttribute("physics:diagonalInertia").Get()),
                      mass_pose=frame(body, "centerOfMass", "principalAxes"))
        if i:
            joint = root.GetChild("joints").GetChild(f"joint{i}")
            parent = joint.GetRelationship("physics:body0").GetTargets()[0].name
            child = joint.GetRelationship("physics:body1").GetTargets()[0].name
            if child != name or not joint.IsA(UsdPhysics.PrismaticJoint if i > 6 else UsdPhysics.RevoluteJoint):
                raise ValueError(f"Unexpected X5 joint {i}")
            factor = 1 if i > 6 else np.pi/180
            record.update(parent=parent, slide=i > 6, axis="XYZ".index(joint.GetAttribute("physics:axis").Get()),
                          parent_frame=frame(joint, "localPos0", "localRot0"),
                          child_frame=frame(joint, "localPos1", "localRot1"),
                          low=factor*joint.GetAttribute("physics:lowerLimit").Get(),
                          high=factor*joint.GetAttribute("physics:upperLimit").Get())
        links.append(record)
    return links, meshes


def stand_path(assets, stand):
    return assets / "Object/RoboDojo/Geometry/camera_stand" / f"{stand['category_idx']:05d}" / "object.usd"


def load_scene(world, profile, assets, layout):
    blocks = sorted(layout["Rigid"]["block"], key=lambda b: b["label"])
    if set(layout["Rigid"]) != {"block"} or [b["label"] for b in blocks] != [f"block_{i}" for i in range(3)]:
        raise ValueError("PhysX pilot expects exactly three blocks")
    table = layout["Table"]
    if table["default"] != "material_0122":
        raise ValueError("Unexpected table material in the stacking layout")
    half = np.array(table["scale"])/2
    world.box("table", table["default_pos"] + table["default_ori"], half, [0.]*3, 0.)
    meshes = {}
    for block in blocks:
        if block["scale"] != [1, 1, 1]:
            raise ValueError("Scaled blocks are unsupported")
        path = assets / "Object/RoboDojo/Rigid/block" / f"{block['category_idx']:05d}" / "object.usdz"
        mesh, size, center = block_mesh(stage_for(path))
        key = block["label"]
        world.box(key, block["default_pos"] + block["default_ori"], size, center, block["physics"]["mass"])
        meshes[key] = mesh
        if key == "block_0":
            threshold = float(size[0])
    from physx_surface import stand_meshes
    stand, = layout["Geometry"]["camera_stand"]
    meshes.update(stand_meshes(stand_path(assets, stand), stand["scale"]))
    meshes.update(load_arms(world, profile, assets))
    return meshes, threshold


def load_arms(world, profile, assets):
    """Register both X5 chains and return their local visual meshes."""
    meshes = {}
    from physx_surface import add_housings
    stage = stage_for(assets / "Robots/x5/ARX.usd")
    chain, visuals = robot(stage)
    add_housings(stage.GetDefaultPrim(), visuals)
    mounts = {link["body"]: pose(link["origin"]) for link in profile["links"]}
    for side in "LR":
        transforms = {"base_link": mounts[side+"_base_link"]}
        records = []
        for i, link in enumerate(chain):
            name = link["name"]
            if i:
                transforms[name] = (transforms[link["parent"]] @ matrix(link["parent_frame"])
                                    @ np.linalg.inv(matrix(link["child_frame"])))
            home = profile["arms"][0]["home"].get(f"{side}_joint{i}", 0.)
            records.append(dict(link, pose=values(transforms[name]), home=home))
        meshes.update({side+"_"+key: mesh for key, mesh in visuals.items()})
        world.arm(side+"_", records)
    return meshes


class StackScene:
    official = False
    steps = 0
    success = False
    limit = 550
    instruction = "Stack all three blocks in one tower, release them and return both arms to their initial poses."

    def __init__(self, profile, assets, task, layout, world_factory, view_factory):
        if task != "stack_blocks":
            raise ValueError("The X5 dynamics pilot supports only stack_blocks")
        self.configure(profile)
        self.world = world_factory()
        try:
            saved = json.loads(layout.read_bytes())
            meshes, self.xy = load_scene(self.world, profile, assets, saved)
            stand = saved["Geometry"]["camera_stand"][0]
            self.stand = matrix(stand["default_pos"] + stand["default_ori"])
            self.refresh()
            self.home = {s: self.frames[s+"_link6"] for s in "LR"}
            self.view = view_factory(meshes, assets, saved)
        except BaseException:
            self.close()
            raise

    def configure(self, profile):
        self.arm = profile["arms"][0]
        self.scale = profile["gripper"]["scale"]
        self.joints = [f"{s}_joint{i}" for s in "LR" for i in range(1, 9)]
        self.cameras = {c["id"]: c for c in profile["cameras"]}
        self.fixed = [link for link in profile["links"] if "camera" in link["body"]]

    def refresh(self):
        self.frames = self.body_frames()
        self.frames["footprint"] = np.eye(4)
        self.frames["camera_stand"] = self.stand
        for link in self.fixed:
            self.frames[link["body"]] = self.frames[link["parent"]] @ pose(link["origin"])

    def state(self):
        positions = self.world.positions()
        if not np.isfinite(positions).all():
            raise RuntimeError("Invalid X5 encoder state")
        return dict(zip(self.joints, positions, strict=True))

    def camera(self, name):
        c = self.cameras[name]
        optical = rigid(r=np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]))
        return self.frames[c["body"]] @ pose(c["mount"]) @ optical

    def capture(self, name, spec):
        return self.view.render(self.frames, self.camera(name), spec)

    def at_origin(self, side):
        a, b = self.frames[side+"_link6"], self.home[side]
        angle = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
        return np.max(np.abs(a[:3, 3]-b[:3, 3])) <= .15 and angle <= np.deg2rad(20)

    def drive(self, action):
        target = []
        for tag in ("left", "right"):
            target.extend(action[tag+"_arm_joint_state"])
            opening = np.interp(action[tag+"_ee_joint_state"][0], [0, 1], self.scale)
            target.extend([opening, opening])
        self.world.step(target)
        self.refresh()
        self.steps += 1

    def step(self, action):
        self.drive(action)
        points = sorted([self.frames[f"block_{i}"][:3, 3] for i in range(3)], key=lambda p: p[2])
        stacked = all(np.linalg.norm((b-a)[:2]) <= self.xy and b[2]-a[2] >= .005
                      for a, b in zip(points, points[1:]))
        self.success = bool(stacked and all(self.at_origin(s) for s in "LR"))

    @property
    def done(self):
        return self.success or self.steps >= self.limit

    def close(self):
        self.world.close()


class PhysxStack(StackScene):
    renderer = "physx-cpu-steward-tex-lit"

    def __init__(self, profile, assets, task, layout, *, match_x5=False):
        import _dojo_physx as sdk
        from physx_surface import StudioView
        factory = (lambda: sdk.World(match_x5=True)) if match_x5 else sdk.World
        super().__init__(profile, assets, task, layout, factory, StudioView)

    def body_frames(self):
        return {k: matrix(v) for k, v in self.world.poses().items()}
