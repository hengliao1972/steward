"""Manage the Kit-free SimulationApp lifecycle and the standalone PhysX CPU backend."""
from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt

from physx_stack import PhysxStack, matrix, stand_path


def load_application(renderer):
    checkout = os.environ.get("STEWARD_ISAAC51_SOURCE")
    if not checkout:
        raise ValueError("Set STEWARD_ISAAC51_SOURCE to the patched Isaac Sim 5.1 checkout")
    source = Path(checkout).resolve(strict=True) / "source"
    package = source / "python_packages/isaacsim"
    if 'STEWARD_ISAAC51_CPU' not in (package / "__init__.py").read_text(encoding="utf8"):
        raise ValueError("Apply isaac51_cpu.patch before selecting the Kit-free entry point")
    app = source / "extensions/isaacsim.simulation_app/isaacsim/simulation_app/simulation_app.py"
    if renderer not in app.read_text(encoding="utf8"):
        raise ValueError(f"Apply the current isaac51_cpu.patch to a clean checkout for {renderer}")
    if "isaacsim" in sys.modules and not getattr(sys.modules["isaacsim"], "_steward_cpu", False):
        raise RuntimeError("Start the Kit-free port in its own interpreter")
    os.environ["STEWARD_ISAAC51_CPU"] = "1"
    sys.path.insert(0, str(package.parent))
    from isaacsim import SimulationApp

    path = source / "extensions/isaacsim.core.utils/python/impl/numpy/rotations.py"
    spec = importlib.util.spec_from_file_location("isaac51_rotations", path)
    rotations = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rotations)
    return SimulationApp, rotations


class Scene:
    """A live USD stage, never written back to the referenced SFS assets."""
    def __init__(self, profile, assets, task, path, rotations, factory):
        self.engine = factory(profile, assets, task, path)
        self.context = self
        self.pending = None
        self.rotations = rotations
        try:
            layout = json.loads(path.read_bytes())
            self.stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(self.stage, 1.)
            self.stage.SetTimeCodesPerSecond(25)
            self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, "/World").GetPrim())
            self.ops = {}
            for side in "LR":
                arm = self.reference(side, assets / "Robots/x5/ARX.usd")
                for name in self.engine.frames:
                    if name.startswith(side+"_"):
                        self.ops[name] = UsdGeom.Xformable(arm.GetChild(name[2:])).MakeMatrixXform()
            self.cloth = None
            if task == "fold_clothes":
                garment, = layout["Garment"]["Top_Long"]
                file = assets / "Object/RoboDojo/Garment/Top_Long" / f"{garment['category_idx']:05d}" / "object.usdz"
                target = self.reference("target", file)
                self.cloth = UsdGeom.Mesh(target.GetChild("mesh"))
                if not self.cloth:
                    raise ValueError("Missing garment mesh in the X5 stage")
                # The deformable solver emits world coordinates, already including the USD transform.
                self.cloth.ClearXformOpOrder()
                self.cloth.SetResetXformStack(True)
            for block in layout.get("Rigid", {}).get("block", []):
                key = block["label"]
                file = assets / "Object/RoboDojo/Rigid/block" / f"{block['category_idx']:05d}" / "object.usdz"
                self.ops[key] = UsdGeom.Xformable(self.reference(key, file)).MakeMatrixXform()
            stand = layout["Geometry"]["camera_stand"][0]
            mount = UsdGeom.Xformable(self.reference("camera_stand", stand_path(assets, stand)))
            self.ops["camera_stand"] = mount.MakeMatrixXform()
            mount.AddScaleOp().Set(Gf.Vec3f(*stand["scale"]))
            table = UsdGeom.Cube.Define(self.stage, "/World/table")
            table.GetSizeAttr().Set(1.)
            self.ops["table"] = table.MakeMatrixXform()
            table.AddScaleOp().Set(Gf.Vec3f(*layout["Table"]["scale"]))
            room = layout["Room"]
            room_file = "simple_room_nolight.usd" if room["default"] == "Simple_Room_nolight" else "base0.usd"
            shell = self.reference("room", assets / "Room" / room["default"] / room_file)
            transform = matrix(room["default_pos"] + room["default_rot"]) @ np.diag(room["scale"]+[1.])
            UsdGeom.Xformable(shell).MakeMatrixXform().Set(Gf.Matrix4d(transform.T.tolist()))
            self.sync()
        except BaseException:
            self.close()
            raise

    def reference(self, name, path):
        prim = self.stage.DefinePrim("/World/"+name)
        if not prim.GetReferences().AddReference(str(path.resolve(strict=True))) or not prim.IsDefined():
            raise ValueError(f"Could not reference {path.name}")
        return prim

    def sync(self):
        if self.cloth is not None:
            points = self.engine.vertices
            self.cloth.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
            bounds = np.stack([points.min(axis=0), points.max(axis=0)])
            self.cloth.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))
        transforms = np.stack([self.engine.frames[key] for key in self.ops])
        quats = self.rotations.rot_matrices_to_quats(transforms[:, :3, :3])
        transforms[:, :3, :3] = self.rotations.quats_to_rot_matrices(quats)
        for op, transform in zip(self.ops.values(), transforms, strict=True):
            op.Set(Gf.Matrix4d(transform.T.tolist()))

    def get_stage(self):
        return self.stage

    def is_running(self):
        return self.stage is not None and not self.engine.done

    def update(self):
        if not self.is_running() or self.pending is None:
            raise RuntimeError("Expected an active episode and one X5 action")
        action, self.pending = self.pending, None
        self.engine.step(action)
        self.sync()

    def close(self):
        self.stage = self.cloth = None
        self.ops = {}
        self.engine.close()


class KitFree:
    """Kit-free SimulationApp lifecycle, with no native RTX or Isaac Lab reward claims."""
    official = False
    limit = PhysxStack.limit
    instruction = PhysxStack.instruction

    def __init__(self, profile, assets, task, path, renderer, factory):
        application, rotations = load_application(renderer)
        self.application = application({
            "headless": True,
            "renderer": renderer,
            "scene_factory": lambda: Scene(profile, assets, task, path, rotations, factory),
        })
        self.engine = self.application.app.engine

    @property
    def success(self):
        return self.engine.success

    @property
    def steps(self):
        return self.engine.steps

    @property
    def done(self):
        return not self.application.is_running()

    def step(self, action):
        self.application.app.pending = action
        self.application.update()

    def state(self):
        return self.engine.state()

    def camera(self, name):
        return self.engine.camera(name)

    def capture(self, name, spec):
        return self.engine.capture(name, spec)

    def close(self):
        self.application.close()


class IsaacCpu(KitFree):
    renderer = PhysxStack.renderer

    def __init__(self, profile, assets, task, path, *, match_x5=False):
        factory = partial(PhysxStack, match_x5=match_x5)
        super().__init__(profile, assets, task, path, "StewardCPU", factory)
