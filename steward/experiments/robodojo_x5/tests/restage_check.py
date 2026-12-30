"""Check the proposed retreat at an archived stop. Does not simulate the ensuing image."""

import numpy as np

from controller.clearance import shaft_samples
from controller.servo import Reading, restage

from .archive import attempts, read, root, saved


def fixture():
    d = root / "spatial-02/layout-00"
    f = read(d / "step-0336/spatial.json")
    a, m, g, k, _ = list(attempts(d))[-1]
    b = saved(d, f["step"])
    b.spatial = f
    k.update(tip=np.array(f["hookTipMM"]), axis=np.array(f["axis"]))
    env = shaft_samples(
        [
            {k: np.array(z) for k, z in v.items()}
            for v in read(d / "perception.json")["hooks"].values()
        ]
    )
    return (
        b,
        a,
        k,
        env,
        Reading(b.step, np.array(f["centerTCP"]), -f["outside_mm"], f["lateral_mm"], b.gap[a]),
    )


def check_plan():
    b, a, k, env, z = fixture()
    log = {}

    class PlanOnly(Exception):
        pass

    def record(name, P):
        diff = 1000 * (P[:3, 3] - b.tcp[a][:3, 3])
        log.update(
            step=b.step,
            stage=name,
            estimatedOutsideMM=-z.travel,
            lateralMotionMM=float(np.linalg.norm(np.cross(diff, k["axis"]))),
            rotationChange=float(np.linalg.norm(P[:3, :3] - b.tcp[a][:3, :3])),
            executed=False,
        )
        raise PlanOnly()

    try:
        restage(b, a, k, env, z, None, record, lambda name, **kw: log.update(kw))
    except PlanOnly:
        return log
    raise AssertionError("missing motion proposal")
