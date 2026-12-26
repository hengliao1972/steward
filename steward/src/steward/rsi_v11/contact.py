"""PandaOmron contact motions using only onboard depth, encoders and odometry."""

import math

import numpy as np

from steward.ego.rsi_objects import _cloud
from steward.ego.motion_errors import SkillFailed
from steward.ego.perception import decode_rgbd

VIEWS = ("robot0_agentview_left", "robot0_agentview_right")
MOTIONS = ("upper_button", "base_button", "next_button", "lever_down", "swing_shut",
           "drawer_front", "drawer_right", "drawer_left", "drawer_lower")


def pivot_mount(camera, torso):
    """Express the support-mounted camera relative to the mobile base pivot."""
    mount = camera["mount"]
    offset = [.21, 0., .70 + torso]
    return {"p": [p + d for p, d in zip(mount["p"], offset, strict=True)], "q": mount["q"]}


def panel(points, band):
    """Estimate the worktop and the raised controls on its closest appliance."""
    x, y, z = points.reshape(-1, 3).T
    near = (x > .45) & (x < 1.05) & (abs(y) < .48)
    hist, edges = np.histogram(z[near], bins=np.arange(.82, .99, .005))
    plane = float(edges[hist.argmax()] + .0025) if max(hist) > 25 else .92
    low, high = {"upper": (.195, .315), "low": (.031, .155), "lever": (.118, .17)}[band]
    visible = (x > .385) & (x < .965) & (abs(y) < .29) & (z > plane + low) & (z < plane + high)
    if visible.sum() < 6:
        raise SkillFailed("Panel not visible in the selected height band. Inspect the side views.")
    x, y, z = (a[visible] for a in (x, y, z))
    front = float(np.percentile(x, 2))
    mid = float(np.mean(np.percentile(y[x < front + .05], [3, 97])))
    peaks = []
    for i in np.argsort(x):
        if x[i] > front + .038:
            break
        if any(math.hypot(y[i] - a[2], z[i] - a[3]) < .023 for a in peaks):
            continue
        distance = np.hypot(y - y[i], z - z[i])
        ring = (distance > .016) & (distance < .033) & (x < x[i] + .042)
        if ring.sum() < 3:
            continue
        prominence = np.median(x[ring]) - x[i]
        if x[distance < .018].min() < x[i] - .001 or prominence < .0016:
            continue
        tip = (distance < .014) & (x < x[i] + min(.005, .55 * prominence))
        peaks.append((float(prominence), float(x[i]), float(np.mean(y[tip])), float(np.mean(z[tip]))))
    return plane, front, mid, sorted(peaks, reverse=True)


def drawer(points):
    """Find the closest broad vertical front in the central depth strip."""
    x, y, z = points.reshape(-1, 3).T
    region = (abs(y) < .245) & (x > .32) & (x < 1.32) & (z > .24) & (z < 1.14)
    x, y, z = (a[region] for a in (x, y, z))
    for edge in np.arange(.32, 1.31, .015):
        face = (x > edge) & (x < edge + .05)
        if face.sum() < 24:
            continue
        across = np.unique((y[face] / .03).round())
        bottom, top = np.percentile(z[face], [8, 92])
        if len(across) >= 6 and across.min() < 3 and across.max() > -3 and top - bottom > .043:
            return (float(np.median(x[face])), float(np.clip((bottom + top) * .5, .42, 1.04)),
                    float(np.clip(np.median(y[face]), -.14, .14)))
    return None


def displacement(origin, now):
    """Measure planar movement along the initial forward and left axes."""
    x, y, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)
    u, v, angle = now
    return c * (u - x) + s * (v - y), -s * (u - x) + c * (v - y), angle - yaw


class Contact:
    """Execute one closed-hand motion per block on the official 20 Hz simulator port."""

    def __init__(self, controls):
        self.controls = controls
        self.link = controls.runtime.link
        self.candidates = []

    def points(self):
        clouds = []
        for camera in VIEWS:
            self.controls._check_active()
            frame = decode_rgbd(self.link.rgbd_snapshot(camera))
            if frame["camera"] != camera:
                raise SkillFailed("Incorrect camera supplied for contact.")
            mount = self.controls.runtime.camera_mounts[camera]
            offset = frame["header"]["joints"]["mobilebase0_joint_torso_height"]
            pose = dict(mount, p=[*mount["p"][:2], mount["p"][2] + offset])
            clouds.append(_cloud(frame["depth"], frame["fovy"], pose))
        return np.hstack(clouds)

    def base(self):
        pose = self.link.sensors()["odometry"]
        return pose["x"], pose["y"], pose["yaw"]

    def command(self, cmd):
        self.controls._check_active()
        self.link.command(cmd)

    def wait(self, ticks):
        self.controls._check_active()
        self.link.wait_until(t=self.link.proprioception()["stamp"] + .05 * ticks)

    def slide(self, forward, left, ticks):
        self.command({"tcpHold": True})
        x, y, yaw = self.base()
        c, s = math.cos(yaw), math.sin(yaw)
        self.command({"base": [x + c * forward - s * left, y + s * forward + c * left, yaw]})
        self.wait(ticks)
        self.command({"base": list(self.base())})

    def arm(self, x, y, z, pitch, ticks):
        c = math.cos(.5 * pitch) / math.sqrt(2)
        s = math.sin(.5 * pitch) / math.sqrt(2)
        self.command({"tcp": {"action": "move_tcp", "frame": "base",
                              "position": [float(x), float(y), float(z)], "orientation": [s, c, c, s]}})
        self.wait(ticks)

    def close(self):
        self.command({"gripper": "close"})
        self.wait(2)

    def push(self, mode, evidence):
        self.close()
        self.slide(-.39 if mode == "drawer_lower" else -.61, 0, 55)
        side = {"drawer_left": .44, "drawer_right": -.44}.get(mode, 0.)
        if side:
            self.slide(0, side, 38)
        origin = self.base()
        face = drawer(self.points())
        if not face:
            raise SkillFailed("No drawer front measured after backing away. Recheck the view and side.")
        evidence["frontBefore"] = face
        x, z, y = face
        if mode == "drawer_lower":
            z = max(.47, z - .14)
        reach = float(np.clip(x - .16, .41, .66))
        length = float(np.clip(x - reach + .39, .25, .76))
        self.arm(reach, y, 1.03, .08, 23)
        self.arm(reach, y, z, .08, 39)
        self.slide(length, 0, int(length * 80 + 9))
        self.arm(.84, y, z, .08, 28)
        after = drawer(self.points())
        evidence["frontAfter"] = after
        if after:
            evidence["frontDisplacementM"] = round(after[0] + displacement(origin, self.base())[0] - x, 3)

    def sweep(self):
        self.close()
        self.slide(-.44, 0, 47)
        self.slide(0, .63, 56)
        self.arm(.59, 0, 1.48, 1.18, 24)
        self.slide(.315, 0, 32)
        self.arm(.548, -.29, 1.49, 1.18, 25)
        self.slide(0, -.43, 38)
        self.arm(.875, -.217, 1.5, 1.18, 36)
        self.arm(.54, -.08, 1.42, 1.18, 24)

    def operate(self, mode, evidence):
        """Measure anew except for a request to press the next untried control."""
        if mode != "next_button":
            self.candidates.clear()
        if mode.startswith("drawer_"):
            return self.push(mode, evidence)
        if mode == "swing_shut":
            return self.sweep()
        if mode != "next_button":
            band = {"upper_button": "upper", "lever_down": "lever"}.get(mode, "low")
            plane, front, mid, peaks = panel(self.points(), band)
            if mode == "lever_down":
                _, x, y, z = peaks[0] if peaks else (0., front, mid, plane + .145)
                evidence["lever"] = [x, y, z]
                self.close()
                self.arm(x - .107, y, z + .115, .2, 23)
                self.arm(x - .009, y, z + .050, .04, 22)
                self.arm(x - .009, y, z - .101, .04, 32)
                self.arm(x - .23, y, z + .016, .2, 20)
                return
            self.origin = self.base()
            self.upper = band == "upper"
            if not self.upper:
                peaks.sort(key=lambda a: a[0] - .054 * abs(a[2] - mid) - .029 * abs(a[3] - plane - .085), reverse=True)
            for _, x, y, z in peaks + [(0., front, mid, plane + h) for h in (.09, .06, .125)]:
                if not any(math.hypot(y - u, z - v) < .023 for _, u, v in self.candidates):
                    self.candidates.append((x, y, z))
            self.close()
            if front < .72:
                back = float(np.clip(.74 - front, .07, .32))
                if .18 <= back <= .22:
                    back = .20
                self.slide(-back, 0, round(back * 65) + 16)
        if not self.candidates:
            raise SkillFailed("No untried panel control. Measure the appliance again.")
        pitch = 1.22 if self.upper else .87
        for _ in range(min(2, len(self.candidates))):
            x, y, z = self.candidates.pop(0)
            dx, dy, angle = displacement(self.origin, self.base())
            c, s = math.cos(angle), math.sin(angle)
            x, y = c * (x - dx) + s * (y - dy), -s * (x - dx) + c * (y - dy)
            evidence.setdefault("buttons", []).append([x, y, z])
            self.arm(x - .16, y, z, pitch, 30)
            self.arm(x + .054, y, z, pitch, 22)
            self.arm(max(.48, x - .286), y, max(1.16, z + .103), pitch, 23)
