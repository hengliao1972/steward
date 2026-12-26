"""A kit part that rolled onto its side is still that part: a car wheel standing on its rim on the
floor measures as the flat prototype turned a quarter turn and must not fall to 'unknown'."""
import numpy as np
import pytest

from steward.assembly_profile import enabled as _assembly_enabled
from steward.ego.classify import classify

DARK = np.array([0.15, 0.15, 0.15])


def top(size, bottom, color=DARK):
    probs = classify(np.array(size, float), bottom, color, 0.0, bottom_seen=True)
    return max(probs, key=probs.get)


def test_flat_wheel_on_a_table_is_a_car_wheel():
    assert top([0.05, 0.05, 0.016], 0.75) == "car_wheel"


def test_standing_wheel_on_the_floor_is_a_car_wheel():
    assert top([0.05, 0.016, 0.05], 0.0) == "car_wheel"


@pytest.mark.skipif(not _assembly_enabled(), reason='the kitchen kit tolerates a larger screw extent')
def test_standing_wheel_with_depth_voxel_noise_is_a_car_wheel():
    assert top([0.06, 0.02, 0.055], 0.0) == "car_wheel"


def test_screw_on_the_floor_is_still_a_toy_screw():
    assert top([0.016, 0.016, 0.022], 0.0) == "toy_screw"


def test_floor_allowance_does_not_turn_tableware_into_kit_parts():
    assert top([0.11, 0.085, 0.095], 0.0) != "car_wheel"
    assert top([0.24, 0.24, 0.02], 0.75) == "plate"
