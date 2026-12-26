"""Steward's RoboCasa OpenCabinet seed 257. Only grasp starts with a countertop object."""

import json
import sys
import zipfile

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from renderer import ROOT

sys.path.insert(0, str(ROOT.parent / "steward/src"))
from steward.authoring.imported_kitchens import cabinet_goal
from steward.scene.imported_mjcf import ImportedMjcf
from steward.world import pandaomron_drive
from steward.world.sim import WorldSim

from physics import optimize


class Compat:
    """The original drive uses the new mj_fullM argument order."""

    def __getattr__(self, name):
        return getattr(mj, name)

    def mj_fullM(self, model, data, dst):
        return mj.mj_fullM(model, dst, data.qM)


def create(task, scene="open-cabinet"):
    if mj.__version__ != "3.5.0":
        raise RuntimeError("The native controller requires MuJoCo 3.5.0")
    pandaomron_drive.mujoco = Compat()
    folder = ROOT / ("bundle/robocasa365-" + scene)
    if not folder.exists():
        with zipfile.ZipFile(ROOT / "source.zip") as archive:
            archive.extractall(folder.parent)
    model = ImportedMjcf.load(folder)
    goal = cabinet_goal(json.loads((folder / "reference.json").read_bytes())) if task != "probe" else None
    if task == "grasp":
        model.initial["qpos"]["door_obj_joint0"][:3] = [0.292, -5.425, 0.952]
    w = WorldSim(
        json.loads((folder / "scene.json").read_bytes()),
        imported_model=model,
        appearance="textured",
        goal=goal if task == "doors" else None,
        freeze_idle=True,
    )
    mj.mj_forward(w.model, w.data)
    optimize(w)
    return w, goal["outcomes"][0]["all"] if goal else []


def actions(w, task):
    """Servo in world coordinates using only the public 12-D control inputs."""
    drive = w._pandaomron_drive
    org = drive.origin
    rot = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0.0]])

    def move(n, pos, grip=1, base=0, h=0, side=0, orientation=rot):
        for _ in range(n):
            a = np.zeros(12)
            a[6:] = grip, base, side, 0, h, 1
            A = org.xmat.reshape(3, 3).T
            a[:3] = np.clip((A @ (pos - org.xpos) - drive.target_position) * 20, -0.32, 0.32)
            delta = Rotation.from_matrix(A @ orientation @ drive.target_rotation.T)
            a[3:6] = np.clip(delta.as_rotvec() * 2, -0.18, 0.18)
            yield a

    if task == "grasp":
        down = np.diag([-1.0, 1.0, -1.0])
        yield from move(24, [0.4, -5.425, 1.13], -1, orientation=down)
        for n, z, grip in [(25, 0.96, -1), (15, 0.949, -1), (14, 0.949, 1), (12, 1.06, 1), (36, 1.14, 1)]:
            yield from move(n, [0.3, -5.427, z], grip, orientation=down)
        return

    # Pull the left handle and slide the closed fingers behind the door.
    yield from move(14, [0.55, -5.5446, 1.55], -1, -0.53, 1)
    yield from move(14, [0.55, -5.5446, 1.55], -1, 0, 1)
    yield from move(20, [0.446, -5.5446, 1.55], -1)
    yield from move(16, [0.446, -5.5446, 1.55])
    for i in range(1, 4):
        t = i * 0.075
        pos = [
            0.43 + 0.589 * np.sin(t) + 0.016 * np.cos(t),
            -6.1336 + 0.589 * np.cos(t) - 0.016 * np.sin(t),
            1.55,
        ]
        yield from move(4, pos, base=-0.45, orientation=Rotation.from_rotvec([0, 0, -t]).as_matrix() @ rot)
    yield from move(10, [0.583, -5.555, 1.55], -1)
    yield from move(11, [0.665, -5.548, 1.55], -1)
    yield from move(10, [0.68, -5.443, 1.55])
    yield from move(14, [0.516, -5.443, 1.55])
    yield from move(8, [0.517, -5.534, 1.55])
    for i in range(1, 7):
        t = 0.2 + i * 0.12
        yield from move(5, [0.43 + 0.505 * np.sin(t), -6.1336 + 0.505 * np.cos(t), 1.55], base=-0.44)
    for i in range(11):
        yield from move(5, [0.93, org.xpos[1] - 0.09, 1.54], base=-0.25 if i < 2 else 0, side=0.72)

    # Clear the opened leaf before crossing to push the right door from inside.
    yield from move(17, [1.25, -6.28, 1.54], base=-0.48)
    yield from move(35, [1.29, -5.6, 1.54], side=-0.76)
    yield from move(35, [0.72, -5.60, 1.55], base=0.68)
    yield from move(25, [0.315, -5.62, 1.55])
    yield from move(20, [0.315, -5.38, 1.55])
    yield from move(10, [0.398, -5.38, 1.55])
    for i in range(1, 10):
        t = i * 0.105
        yield from move(
            6, [0.43 + 0.53 * np.sin(t), -4.8368 - 0.53 * np.cos(t), 1.55], base=-0.46 if i <= 7 else 0
        )
    for i in range(4):
        yield from move(5, [0.94, org.xpos[1] + 0.09, 1.54], base=-0.32 if i < 2 else 0, side=-0.7)
    yield from move(12, [1.1, -5.10, 1.55], side=0.37)
    yield from move(18, [1.1, -5.3, 1.55])
