"""Measure a cup's vertical motion from its visible side wall in front RGB-D."""

import numpy as np


def wall(b, m, translation):
    # Look below the rim so the moving fingers cannot stand in for the cup.
    c = np.asarray(m["center"])
    r = float(m["radius"])
    p = b.cloud("front").reshape(-1, 3)
    delta = p - c - translation
    mask = (np.abs(delta[:, 0]) < r + 10) & (np.abs(delta[:, 1]) < r + 10)
    sub = delta[mask]
    rho = np.linalg.norm(sub[:, :2], axis=1)
    z = sub[:, 2] + c[2]
    good = (abs(rho - r) < 9) & (z > 5) & (z < c[2] - 10)
    pts = sub[good]
    if len(pts) < 65:
        return None
    angle = np.arctan2(pts[:, 1], pts[:, 0])
    counts = np.histogram(angle, bins=16, range=(-np.pi, np.pi))[0]
    lo, hi = np.percentile(pts[:, 2], [10, 90])
    if hi - lo < 0.38 * c[2] or np.sum(counts >= 6) < 3:
        return None
    return dict(
        count=len(pts),
        sectors=np.flatnonzero(counts >= 6).tolist(),
        bottom=float(lo + c[2] + translation[2]),
        span=float(hi - lo),
    )


def capture(b, a, m, origin):
    shift = 1000 * (b.tcp[a][:3, 3] - origin)
    return dict(
        step=b.step,
        episode=b.episode,
        shift=shift.tolist(),
        gap=b.gap[a],
        wall=wall(b, m, shift),
        stationary=wall(b, m, np.zeros(3)) if shift[2] > 60 else None,
    )


def follows(frames):
    if len(frames) != 4:
        return False
    base, probe, high, hold = frames
    if any(
        r["episode"] != base["episode"] or not r["wall"] or not 1.5 < r["gap"] < 32 for r in frames
    ) or any(y["step"] <= x["step"] for x, y in zip(frames, frames[1:])):
        return False
    if not (
        12 < probe["shift"][2] < 24
        and high["shift"][2] > 60
        and abs(high["shift"][2] - hold["shift"][2]) < 2
        and abs(high["gap"] - hold["gap"]) < 1.5
    ):
        return False
    # Reject apparent motion when the original cup-sized surface is still there.
    if high["stationary"] or hold["stationary"]:
        return False
    for r in frames[1:]:
        if len(set(r["wall"]["sectors"]) & set(base["wall"]["sectors"])) < 2:
            return False
        if np.linalg.norm(r["shift"][:2]) > 5:
            return False
        dz = (
            r["wall"]["bottom"]
            - base["wall"]["bottom"]
            + 0.5 * (r["wall"]["span"] - base["wall"]["span"])
        )
        if not (dz > 8 and abs(dz - r["shift"][2]) < (8 if r is probe else 13)):
            return False
    return abs(hold["wall"]["bottom"] - high["wall"]["bottom"]) < 5
