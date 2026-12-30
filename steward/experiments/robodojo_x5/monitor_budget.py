"""Recompute observer costs at the recorded carry pose, before the next motion."""

import numpy as np

from controller import carry, clearance, hang, witness
from tests.archive import read, saved


def observer_costs(directory):
    """Yield step and protected-path cost. No candidate is different from a zero cost."""
    paths = sorted(directory.glob("carry-*.json"))
    if not paths:
        return
    perception = read(directory / "perception.json")
    hooks = {key: arrays(hook) for key, hook in perception["hooks"].items()}
    env = clearance.shaft_samples(hooks.values())
    plans = [read(p) for p in directory.glob("?" * 32 + ".json")]
    for path in paths:
        step = read(path)["step"]
        available = [p for p in plans if p["receipt"]["version"] <= step]
        pick = latest(available, ("pick",))
        held = latest(available, ("observe", "hang"))
        params = held["receipt"]["params"]
        if held["receipt"]["version"] < pick["receipt"]["version"]:
            raise ValueError("unbound observer plan")
        if params.get("graspId", pick["receipt"]["id"]) != pick["receipt"]["id"]:
            raise ValueError("changed grasp")
        b = saved(directory, step)
        a = params["arm"]
        if not 1.5 < b.gap[a] < 32:
            continue
        mug = arrays(perception["mugs"][params["target"]])
        hook = hooks[params["hook"]]
        grasp = arrays(pick["path"])
        eye, radial = hang.local_frame(mug, grasp)
        entry, screen = carry.staging(b, a, mug, grasp, hook, np.array(held["path"][1][1]), env)
        if screen["offsetMM"] != read(path)["offsetMM"]:
            raise ValueError(f"cannot reproduce staging at {directory.name}/{step}")
        plan = witness.staging_candidate(
            b,
            a,
            hook,
            eye,
            np.cross(radial, [1.0, 0.0, 0.0]),
            entry,
            [pose for _, pose in hang.adjusted(entry, hook, eye)],
            env,
            radial=radial,
        )
        if plan:
            yield step, int(plan[1])


def latest(plans, skills):
    return max(
        (p for p in plans if p["receipt"]["skill"] in skills), key=lambda p: p["receipt"]["version"]
    )


def arrays(record):
    return {k: np.asarray(v) if isinstance(v, list) else v for k, v in record.items()}
