"""Check paused frames and explicit history resets against independent T2 captures."""

from contextlib import closing
from itertools import islice

import numpy as np

from tasks import actions, create
from views import Cameras


def snapshot(cameras, data):
    return tuple(x.cpu().numpy() for x in cameras.capture(data)[0])


def check():
    world, _ = create("grasp")
    options = dict(backend="t2", ss=1, segmentation=True)
    with closing(Cameras(world, **options)) as cameras:
        for action in islice(actions(world, "grasp"), 13):
            world.step_pandaomron(action)
            paused = snapshot(cameras, world.data)
        for _ in range(5):
            for actual, expected in zip(snapshot(cameras, world.data), paused):
                np.testing.assert_array_equal(actual, expected)
        cameras.reset_history()
        reset = snapshot(cameras, world.data)

    # Start from the same initial light pose as the continuous capture.
    world, _ = create("grasp")
    with closing(Cameras(world, temporal=False, **options)) as cameras:
        for action in islice(actions(world, "grasp"), 13):
            world.step_pandaomron(action)
        independent = snapshot(cameras, world.data)
    for actual, expected in zip(reset, independent):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(paused[1:], independent[1:]):
        np.testing.assert_array_equal(actual, expected)
    print("PASS T2 pause, reset, depth and segmentation")


if __name__ == "__main__":
    check()
