"""Kit-free X5 fold_clothes episode with separate rigid and deformable AscendC passes."""
import json

import numpy as np

from dojo_tasks import TASKS
from fold_goal import FoldGoal
from npu_cloth import NpuCloth
from npu_dynamics import NpuWorld
from npu_garment import GarmentView
from physx_stack import StackScene, load_arms, matrix
from steward.ego.lite_port_motion import Rig


class NpuFold(StackScene):
    """The rigid arm trace drives compliant garment attachments at the physical pad locations."""

    def __init__(self, profile, assets, task, path, *, device):
        layout = json.loads(path.read_bytes())
        if layout.get("Rigid") or set(layout["Garment"]) != {"Top_Long"}:
            raise ValueError("The X5 folding pilot requires one Top_Long garment without rigid clutter")
        self.limit, self.instruction = TASKS["fold_clothes"]
        self.configure(profile)
        self.goal = FoldGoal(assets, layout)
        self.world = NpuWorld(device, garment=True)
        try:
            table = layout["Table"]
            self.world.box("table", table["default_pos"] + table["default_ori"],
                           np.array(table["scale"])/2, [0.]*3, 0.)
            load_arms(self.world, profile, assets)
            stand, = layout["Geometry"]["camera_stand"]
            self.stand = matrix(stand["default_pos"] + stand["default_ori"])
            self.refresh()
            self.home = {s: self.frames[s+"_link6"] for s in "LR"}
            self.view = GarmentView(assets, layout, Rig("robodojo-arx-x5"), self.world.device)
            self.cloth = NpuCloth(self.view.mesh, layout, self.world.device)
            self.cloth.settle()
            self.view.update(self.vertices, self.state())
        except BaseException:
            self.close()
            raise

    @property
    def vertices(self):
        return self.cloth.vertices

    def body_frames(self):
        return self.world.frames()

    def capture(self, name, spec):
        return self.view.render(name, K=spec["K"], world_from_optical=self.camera(name))

    def step(self, action):
        self.drive(action)
        self.cloth.drive(self.world.trace)
        q = self.state()
        self.view.update(self.vertices, q)
        self.success = self.goal.update(self.vertices, q, [self.at_origin(s) for s in "LR"])

    @property
    def done(self):
        return self.goal.violation or super().done

    def close(self):
        try:
            if hasattr(self, "view"):
                self.view.close()
        finally:
            if hasattr(self, "cloth"):
                self.cloth.close()
            self.world.close()
