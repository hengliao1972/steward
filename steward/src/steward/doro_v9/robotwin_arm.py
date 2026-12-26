"""Fixed-base RoboTwin kinematics for Doro feedback, block previews and execution."""

from functools import cache
import xml.etree.ElementTree as xml

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from steward.doro_v9 import ROBOTWIN
from steward.embodiments import generated_profile


def _numbers(values):
    return " ".join(map(str, values))


@cache
def _model():
    """Share the immutable arm model. Each controller owns its own joint and contact data."""
    profile = generated_profile(ROBOTWIN)
    if not profile:
        raise ValueError(f"Missing body profile for {ROBOTWIN}")
    kin = profile["kinematics"]
    groups = kin["groups"]
    # Previews update the port's L/R aliases. The native arm readings still describe the initial pose.
    encoders = {name: f"{side}_joint{i}" for side, group in groups.items()
                for i, name in enumerate(group["joints"], 1)}
    encoders.update({name: name for group in groups.values() for name in group["fingers"]})
    root = xml.Element("mujoco")
    xml.SubElement(root, "compiler", angle="radian", autolimits="true", balanceinertia="true")
    assets = xml.SubElement(root, "asset")
    bodies = {None: xml.SubElement(root, "worldbody")}
    pending = profile["links"].copy()
    while pending:
        ready = [link for link in pending if link["parent"] in bodies]
        if not ready:
            raise ValueError(f"Disconnected {ROBOTWIN} links: {[link['body'] for link in pending]}")
        for link in ready:
            pending.remove(link)
            name, origin = link["body"], link["origin"]
            body = xml.SubElement(bodies[link["parent"]], "body", name=name,
                                  pos=_numbers(origin["p"]), quat=_numbers(origin["q"]))
            bodies[name] = body
            for joint in link["joints"]:
                key = joint["name"]
                if key in encoders:
                    kind = {"prismatic": "slide", "revolute": "hinge"}[joint["type"]]
                    xml.SubElement(body, "joint", name=key, type=kind, axis=_numbers(joint["axis"]),
                                   pos=_numbers(joint["anchor"]), range=_numbers(kin["joints"][key]["limits"]))
            for index, geom in enumerate(kin["collision"].get(name, [])):
                if geom["type"] == "convex":
                    mesh = f"{name}_{index}"
                    xml.SubElement(assets, "mesh", name=mesh, vertex=_numbers(np.ravel(geom["vertices"])))
                    xml.SubElement(body, "geom", type="mesh", mesh=mesh)
                elif geom["type"] == "box":
                    xml.SubElement(body, "geom", type="box", pos=_numbers(geom["p"]),
                                   quat=_numbers(geom["q"]), size=_numbers(geom["size"]))
                else:
                    raise ValueError(f"Unsupported {ROBOTWIN} collision geometry on {name}: {geom['type']}")
    contact = xml.SubElement(root, "contact")
    for left, right in kin["collisionExclude"]["pairs"]:
        if left in bodies and right in bodies:
            xml.SubElement(contact, "exclude", body1=left, body2=right)
    for side, group in groups.items():
        tcp = kin["tcp"][group["tcp"]]
        if tcp["q"] != [1, 0, 0, 0] or len(group["joints"]) != 6:
            raise ValueError(f"Unsupported {ROBOTWIN} arm calibration for {side}")
        # Tool +Z follows flange +X. The fingers open along +Y.
        xml.SubElement(bodies[tcp["link"]], "site", name=side, pos=_numbers(tcp["p"]),
                       quat="0.7071067812 0 0.7071067812 0")
    model = mj.MjModel.from_xml_string(xml.tostring(root, encoding="unicode"))
    if model.nq != len(encoders) or model.nq != 16:
        raise ValueError(f"Expected two six-joint {ROBOTWIN} arms with four finger encoders")
    names = [encoders[model.joint(i).name] for i in range(model.njnt)]
    return model, names


class RoboTwinArm:
    """Solve one arm while holding the other arm and both grippers at their sampled positions."""

    def __init__(self):
        self.model, self.names = _model()
        self.data = mj.MjData(self.model)
        self.jacobian = np.empty((6, self.model.nv))

    def pose(self, step, joints, *, solve):
        """Return the current pinch pose or the six alias setpoints for a feasible motion."""
        side = step["arm"]
        self.data.qpos[:] = [joints[name] for name in self.names]
        self.site = self.model.site(side).id
        names = [f"{side}_joint{i}" for i in range(1, 7)]
        self.ids = np.array([self.names.index(name) for name in names])
        start = self.data.qpos[self.ids].copy()
        if not solve:
            position, rotation = self._fk(start)
            return {"p": position.tolist(), "q": np.roll(Rotation.from_matrix(rotation).as_quat(), 1).tolist()}
        goal = Rotation.from_quat(np.roll(step["orientation"], -1)).as_matrix()
        result = self._solve(side, start, np.asarray(step["position"]), goal)
        return dict(zip(names, result.tolist(), strict=True))

    def _fk(self, angles):
        self.data.qpos[self.ids] = angles
        mj.mj_fwdPosition(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def _clear(self, start, end):
        for t in np.linspace(0, 1, 13):
            self._fk(start + t * (end - start))
            if any(contact.dist < -0.0005 for contact in self.data.contact):
                return False
        return True

    def _solve(self, side, start, wanted, goal):
        first_link = self.model.jnt_bodyid[self.ids[0]]
        pivot = self.model.body_pos[self.model.body_parentid[first_link], :2]
        wrist = wanted[:2] - 0.15 * goal[:2, 2] - pivot
        yaw = np.arctan2(wrist[1], wrist[0])
        sign = 1 if side == "L" else -1
        # Keep the positive-elbow branch inside the body's joint ranges.
        lower = np.maximum(self.model.jnt_range[self.ids, 0], [-3, -0.04, 0, -3, -2.6, -3.6])
        upper = np.minimum(self.model.jnt_range[self.ids, 1], [3, 3.25, 3.4, 3, 2.6, 3.6])

        def residual(angles):
            position, rotation = self._fk(angles)
            return np.r_[position - wanted, 0.07 * (rotation - goal).ravel()]

        def jacobian(angles):
            _, rotation = self._fk(angles)
            jac = self.jacobian
            mj.mj_jacSite(self.model, self.data, jac[:3], jac[3:], self.site)
            omega = jac[3:, self.ids].T
            angular = np.cross(omega[:, None, :], rotation.T[None, :, :]).transpose(0, 2, 1).reshape(6, 9)
            return np.vstack((jac[:3, self.ids], 0.07 * angular.T))

        seeds = [start, [yaw, 2.1, 1.6, -1.05, 0, 0], [yaw, 2.3, 1.8, -1.1, 0, sign * 2.9],
                 [yaw, 1.65, 1.3, -1.5, 0.25, -sign * 2.8], [yaw, 2.8, 2.15, -0.8, -0.3, 1.5],
                 [yaw, 2.7, 2.2, -0.9, 0.3, -1.5]]
        best, reason = float("inf"), "reach or orientation"
        for seed in seeds:
            fit = least_squares(residual, np.clip(seed, lower, upper), jac=jacobian,
                                bounds=(lower, upper), max_nfev=65)
            position, rotation = self._fk(fit.x)
            error = np.linalg.norm(position - wanted)
            best = min(best, error)
            if error > 0.003 or np.linalg.norm(rotation - goal) > 0.052:
                continue
            if self._clear(start, fit.x):
                return fit.x
            reason = "self collision along motion"
        raise ValueError(f"{side} arm {reason}, nearest position error {best * 1000:.1f} mm. "
                         "Use a closer pose, an intermediate waypoint or another wrist angle.")
