"""Initialize the patched Panda from its asset's home key, never from a saved rollout."""
import os

import mujoco
import numpy as np


def initial_data(model):
    data = mujoco.MjData(model)
    if os.environ.get("R2S_FIX_COMPILER") != "1":
        return data
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "arm_home")
    if key < 0:
        return data

    # Only the first nine joints of the pinned model belong to the Panda.
    expected = [f"arm_joint{i}" for i in range(1, 8)] + ["arm_finger_joint1", "arm_finger_joint2"]
    if model.njnt < 9 or [model.joint(i).name for i in range(9)] != expected:
        raise ValueError("Unexpected robot joint order for arm_home")
    if not np.allclose(model.key_qpos[key, 9:], model.qpos0[9:], rtol=0, atol=1e-10):
        raise ValueError("arm_home would change an object's initial pose")
    mujoco.mj_resetDataKeyframe(model, data, key)
    return data
