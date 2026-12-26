"""Offline checks for matching the two contact recordings."""
import numpy as np
import pytest

from check_contacts import CASES, JOINTS, plan, validate
from port import Rig


@pytest.mark.parametrize("name", CASES)
def test_commands_fix_motion_length_and_both_fingers(name):
    rig = Rig("robodojo-arx-x5")
    start = np.asarray([rig.arm["home"][j] for j in JOINTS])
    block = dict(label="block_0", default_pos=[-.25, -.01, .78])
    targets = plan(rig, name, {"Rigid": {"block": [block]}}, start)
    n = len(targets)
    states = dict(case=np.array(name), layout_sha256=np.array("layout"), targets=targets,
                  joints=np.zeros((n+1, 16)), blocks=np.tile(np.eye(4), (n+1, 3, 1, 1)),
                  tools=np.tile(np.eye(4), (n+1, 2, 1, 1)))
    validate(states, name, "layout")
    with pytest.raises(ValueError, match="layout"):
        validate(states, name, "other")
    with pytest.raises(ValueError, match="blocks"):
        validate({**states, "blocks": states["blocks"][1:]}, name, "layout")
    targets[-1, 7] += .01
    with pytest.raises(ValueError, match="finger"):
        validate(states, name, "layout")
    targets[-1, 7] = np.nan
    with pytest.raises(ValueError, match="targets"):
        validate(states, name, "layout")
