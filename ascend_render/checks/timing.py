"""Timing and output naming shared by task benchmarks and scene probes."""

from time import perf_counter

import numpy as np


def output_tag(name, pipeline, backend, ss, segmentation, host=False):
    if pipeline:
        name += "-pipeline"
    if backend != "strip" or segmentation or ss != 2:
        name += f"-{backend}-ss{ss}" + ("-seg" if segmentation else "")
    return name + ("-host" if host else "")


def run_sequence(world, cameras, actions, *, pipeline, host=False, observe=None):
    """Time a warmed-up rollout. In pipeline mode each interval ends at frame completion."""
    data = world.data
    for _ in range(3):
        cameras.capture(data)
    rows = []

    def finish():
        nonlocal tick
        outputs = cameras.finish((len(rows) - 1) % 10 == 0)
        if host:
            outputs = [tuple(x.cpu() for x in frame) for frame in outputs]
        now = perf_counter()
        rows[-1]["ms"] = (now - tick) * 1000
        tick = now
        return outputs

    start = tick = step = perf_counter()
    for i, action in enumerate(actions):
        obs = world.step_pandaomron(action)
        mid = perf_counter()
        # Only the next physics step may overlap the previous frame.
        if pipeline and i:
            finish()
        cameras.submit(data)
        assert np.isfinite(obs).all()
        row = dict(physics_ms=(mid - step) * 1000)
        if observe:
            row.update(observe())
        rows.append(row)
        if not pipeline:
            images = finish()
        step = perf_counter()
    if not rows:
        raise ValueError("Expected at least one action")
    if pipeline:
        images = finish()
    elapsed = perf_counter() - start
    assert abs(world.time - 0.05 * len(rows)) < 1e-7 and not world._renderers
    return rows, elapsed, images
