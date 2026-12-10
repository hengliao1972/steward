"""Narrow a generated profile's arm envelope to the (lift, reach) cells a benchmark port measured as held
(cv_reach_probe.py JSON): only the ceiling is narrowed. At each reach, cells above the highest lift the probe held
there at every heading are dropped (between probe nodes the lower ceiling applies; beyond the probed reaches nothing
is kept, below them the first node's ceiling applies); lower cells keep the model's value. The probe file and its
sha256 are recorded in the profile.

usage: mask_envelope.py PROFILE_IN PROBE_JSON PROFILE_OUT
"""
import base64
import bisect
import hashlib
import json
import sys

import numpy as np

src, probe_path, dst = sys.argv[1:4]
p = json.load(open(src))
probe = json.load(open(probe_path))
env = p["arms"][0]["envelope"]
grid = env["grid"]


def axis(spec):
    lo, hi, step = (float(v) for v in spec)
    return [lo + k * step for k in range(int(round((hi - lo) / step)) + 1)]


ax = {k: [float(v) for v in grid[k]] for k in ("yaw", "roll", "pitch")}
reach, lift = axis(grid["reach"]), axis(grid["lift"])
shape = (len(ax["yaw"]), len(ax["roll"]), len(ax["pitch"]), len(reach), len(lift))
bits = np.unpackbits(np.frombuffer(base64.b64decode(env["reachable"]), dtype=np.uint8))[:int(np.prod(shape))]
bm = bits.reshape(shape).astype(bool)
pr, pl = probe["reach"], probe["lift"]
held = np.all(np.asarray(probe["held"], bool), axis=0)  # [reach, lift], held at every heading


def nodes(values, x):
    i = bisect.bisect_left(values, x - 1e-9)
    if i < len(values) and abs(values[i] - x) < 1e-9:
        return [i]
    return [i - 1, i] if 0 < i < len(values) else None


# Only the ceiling is taken from the probe: a low cell can fail the probe because the hand meets the table there,
# which says nothing about the arm's reach. ceiling[reach node] = highest probed lift held at every heading.
ceiling = []
for i in range(len(pr)):
    tops = []
    for hrow in np.asarray(probe["held"], bool):
        idx = np.flatnonzero(hrow[i])
        tops.append(pl[idx.max()] if idx.size else -1.0)
    ceiling.append(min(tops))
before = int(bm.sum())
for ri, r in enumerate(reach):
    rn = nodes(pr, r)
    cap = min(ceiling[k] for k in rn) if rn is not None else (ceiling[0] if r < pr[0] else -1.0)
    for li, h in enumerate(lift):
        if h > cap + 1e-9:
            bm[:, :, :, ri, li] = False
env["reachable"] = base64.b64encode(np.packbits(bm.ravel()).tobytes()).decode("ascii")
env["measured"] = {"probe": probe.get("rule"), "file": probe_path.split("/")[-1],
                   "sha256": hashlib.sha256(open(probe_path, "rb").read()).hexdigest(), "cells_before": before,
                   "cells_after": int(bm.sum())}
json.dump(p, open(dst, "w"), indent=1)
print(dst, "cells", before, "->", int(bm.sum()))
