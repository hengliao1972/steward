import ctypes
from pathlib import Path

import mujoco as mj
import numpy as np
from steward.world.pandaomron_drive import PandaOmronDrive


class FastDrive(PandaOmronDrive):
    def __init__(self, *args):
        super().__init__(*args)
        if mj.__version__ != "3.5.0":
            raise RuntimeError("Rebuild for the installed MuJoCo ABI")
        self.lib = ctypes.CDLL(str(Path(__file__).parent / "build/controller.so"))
        self.fn = self.lib.control
        self.fn.argtypes = [ctypes.c_void_p] * 5
        self.fn.restype = ctypes.c_int
        self.ix = np.int32(
            [
                self.tool.id,
                self.origin.id,
                *self.arm_dofs,
                *self.arm_qpos,
                *self.arm_actuators,
                self.torso_dof,
                self.torso_position,
                self.torso_actuator,
                *self.base_actuators,
                *self.finger_actuators,
            ]
        )
        assert self.ix.shape == (31,)
        self.par = np.empty(25)
        self.tmp = np.empty(self.model.nv**2 + 12 * self.model.nv)
        self.ptrs = (
            self.model._address,
            self.data._address,
            self.ix.ctypes.data,
            self.par.ctypes.data,
            self.tmp.ctypes.data,
        )
        self.fallback = 0
        m = self.model
        # Negative extents mean no filtering. Keep unbounded planes active.
        self.bounds = -np.ones((m.nbody, 6))
        self.mask = np.empty((3, m.nbody), dtype=np.int32)
        self.world_box = np.empty_like(self.bounds)
        for i in range(m.nbody):
            lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
            for g in range(m.body_geomadr[i], m.body_geomadr[i] + m.body_geomnum[i]):
                if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                    continue
                if m.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE:
                    break
                R = np.empty(9)
                mj.mju_quat2Mat(R, m.geom_quat[g])
                R = R.reshape(3, 3)
                center = m.geom_pos[g] + R @ m.geom_aabb[g, :3]
                extent = abs(R) @ m.geom_aabb[g, 3:] + abs(m.geom_margin[g]) + 0.001
                lo = np.minimum(lo, center - extent)
                hi = np.maximum(hi, center + extent)
            else:
                if np.any(lo > hi):
                    continue
                self.bounds[i, :3] = (lo + hi) * 0.5
                # Keep a 3 cm guard band around each body for sleeping contacts.
                self.bounds[i, 3:] = (hi - lo) * 0.5 + 0.03
        self.first = self.lib.bounded_step1
        self.first.argtypes = [ctypes.c_void_p] * 5
        self.first.restype = None
        self.first_args = (
            *self.ptrs[:2],
            self.bounds.ctypes.data,
            self.mask.ctypes.data,
            self.world_box.ctypes.data,
        )

    def step(self):
        if not self.model.opt.enableflags & int(mj.mjtEnableBit.mjENBL_SLEEP):
            return super().step()
        self.first(*self.first_args)
        if self.pending is not None:
            self._setpoints(*self.pending)
            self.pending = None
        if self.target_position is not None:
            self._drive()
        mj.mj_step2(self.model, self.data)

    def _setpoints(self, action, base_only):
        super()._setpoints(action, base_only)
        self.par[:3] = self.target_position
        self.par[3:12] = self.target_rotation.ravel()
        self.par[12:19] = self.rest_arm
        self.par[19] = self.torso
        self.par[20:23] = self.base
        self.par[23:] = self.gripper

    def _drive(self):
        if not self.fn(*self.ptrs):
            self.fallback += 1
            super()._drive()


def optimize(w, sleep=True):
    if w._pandaomron_drive is not None:
        raise ValueError("Install before first action")
    if sleep:
        w.model.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_SLEEP)
        w.model.opt.sleep_tolerance = 0.0001
    ini = w._imported_model.initial
    w._pandaomron_drive = FastDrive(w.model, w.data, ini.get("arm_rest_qpos"), ini.get("arm_initial_goal"))
