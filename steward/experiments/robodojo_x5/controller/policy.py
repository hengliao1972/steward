"""Tabletop upright mug lift in the XR-Harness X5 simulation. Lengths in mm."""

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from rap.adapters.robodojo import pyrua_planner as planner
from scipy.optimize import least_squares

from .device import check, kin, mm, world


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    arm: Literal["left", "right"]
    target: str = Field(min_length=1, max_length=50)
    lift_mm: int = Field(default=100, ge=50, le=130, strict=True)


def fit_rim(points):
    p = points[np.isfinite(points).all(axis=1)]
    p = p[(p[:, 2] > 4) & (p[:, 2] < 160)]
    check(len(p) > 150, "insufficient visible mug surface")
    h = np.percentile(p[:, 2], 98.5)
    check(35 < h < 145, "not an upright mug")
    top = p[np.abs(p[:, 2] - h) < 3.5, :2]
    check(len(top) > 35, "insufficient rim points")
    guess = np.median(p[:, :2], axis=0)

    def residual(a):
        return np.linalg.norm(top - a[:2], axis=1) - a[2]

    x = least_squares(residual, [*guess, 38], loss="soft_l1", f_scale=2).x
    good = np.abs(residual(x)) < 4
    angles = np.arctan2(*(top[good] - x[:2]).T)
    coverage = int((np.histogram(angles, bins=12, range=(-np.pi, np.pi))[0] > 0).sum())
    check(24 < x[2] < 65 and coverage >= 8 and good.mean() > 0.5, "uncertain rim estimate")
    center = np.r_[x[:2], h]
    dr = p[:, :2] - x[:2]
    # Excess radial extent away from the rim suggests a handle.
    over = dr[(np.linalg.norm(dr, axis=1) > x[2] + 7) & (p[:, 2] < h)]
    handle = np.median(over, axis=0) if len(over) > 15 else np.zeros(2)
    handle = handle / max(1, np.linalg.norm(handle))
    return dict(
        center=center,
        radius=float(x[2]),
        coverage=coverage,
        inlier_fraction=float(good.mean()),
        handle_dir=handle,
        median_z=float(np.median(p[:, 2])),
    )


def pose(xyz, angle):
    P = np.eye(4)
    P[:3, :3] = kin.orientation(90, angle, 0)
    P[:3, 3] = world(xyz)
    return P


def route(b, arm, q, P):
    T = np.array(b.spec["tcp_frames"][arm]["T_eef_tcp"])
    qs, name, info = planner.plan(
        arm,
        q,
        P @ np.linalg.inv(T),
        np.zeros(6),
        tcp_transform=T,
        goal_policy="exact",
        require_arrival=True,
    )
    limits = np.array(kin.JOINT_LIMITS)
    check(
        np.isfinite(qs).all()
        and (qs >= limits[:, 0] - 1e-5).all()
        and (qs <= limits[:, 1] + 1e-5).all(),
        "joint limit",
    )
    check(all(not kin.clearance_violations(arm, v) for v in qs), "table clearance")
    poses = np.array([kin.fk(arm, v) @ T for v in qs])
    env = getattr(b, "rack_env", None)
    if env is not None:
        from .clearance import wrist_clearance

        for pose_at_step in poses:
            check(min(wrist_clearance(pose_at_step, env)) >= 2, "wrist near observed rack")
    ts = poses[:, :3, 3]
    check(np.linalg.norm(ts[-1] - P[:3, 3]) < 0.003, "FK endpoint")
    idle = "right" if arm == "left" else "left"
    check(np.linalg.norm(ts - b.tcp[idle][:3, 3], axis=1).min() > 0.15, "idle TCP proximity")
    return qs, dict(
        route=name,
        steps=len(qs),
        min_tcp_height_mm=round(float((min(ts[:, 2]) - kin.TABLE_Z) * 1000), 2),
    )


def candidates(b, t, model):
    c, r, h = model["center"], model["radius"], model["handle_dir"]
    # Pinch a single rim, with one finger inside the cup, leaving the handle clear.
    # Center on the estimated wall and put more of the jaw pad below the rim.
    # Compute the contact before planning so reach, handle projection and exit
    # checks all use the same grasp frame. Keep at least half the height below.
    deeper = getattr(b, "steady_lift", False)
    depth = min(36, c[2] * 0.48) if deeper else min(28, c[2] * 0.40)
    inset = 2.0 if deeper else 4.0
    options = []
    for angle in range(-180, 180, 30):
        axis = kin.orientation(90, angle, 0)[:2, 1]
        for sign in (1, -1):
            n = axis * sign
            if n @ h > 0.48:
                continue
            xy = c[:2] + (r - inset) * n
            approach = np.linalg.norm(xy - np.array(mm(b.tcp[t.arm][:3, 3]))[:2])
            score = approach + 20 * abs(n @ h) + 0.055 * abs(angle)
            options.append((score, angle, sign, xy))
    for score, angle, sign, xy in sorted(options, key=lambda x: x[0]):
        contact = np.r_[xy, c[2] - depth]
        targets = [contact + [0, 0, 90], contact, contact + [0, 0, t.lift_mm + 14]]
        yield dict(yaw=angle, sign=sign, points=targets, score=float(score))
