"""Generate Steward's X5 profile from the unmodified RoboDojo robot and sensor files."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def pose(pos=(0, 0, 0), rotation=None):
    rot = rotation if rotation is not None else Rotation.identity()
    return dict(p=list(pos), q=np.roll(rot.as_quat(), 1).round(12).tolist())


def generate(source, assets):
    sources = []

    def read(name):
        data = ((assets if name.startswith("Robots/") else source) / name).read_bytes()
        sources.append(dict(path=name, sha256=hashlib.sha256(data).hexdigest()))
        return data

    robot = yaml.safe_load(read("Robots/x5/robot_config.yml"))
    urdf = ET.fromstring(read("Robots/x5/X5A.urdf"))
    mounts = yaml.safe_load(read("env_cfg/robot/dual_x5.yml"))["robots"]
    head = yaml.safe_load(read("env_cfg/camera/camera_config.yml"))["cam_head"]["camera"]
    templates = ast.parse(read("env_cfg/camera/template.py"))
    optics = {n.targets[0].id: ast.literal_eval(n.value) for n in templates.body
              if isinstance(n, ast.Assign) and n.targets[0].id in {"D435", "GEMINI_345LG"}}
    optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    cameras, links, tips = [], [], {}
    arm = dict(id="arm", model="arx_x5", mounts={}, chains={}, limits={}, home={})

    def camera(name, parent, config, sensor):
        width, height = sensor["resolution"]
        f = width * sensor["focal_length"] / sensor["horizontal_aperture"]
        # RoboDojo utils.rotations.euler_angles_to_quat defaults to intrinsic XYZ.
        usd = Rotation.from_euler("XYZ", config["ori"], degrees=True).as_matrix()
        mount = pose(config["pos"], Rotation.from_matrix(usd @ np.diag([1, -1, -1]) @ optical.T))
        cameras.append(dict(id=name, body=parent, mount=mount, width=width, height=height,
                            fovy=math.degrees(2 * math.atan(height / (2 * f))), rateHz=25))

    links.append(dict(body="footprint", parent=None, origin=pose(), joints=[], boxes=[]))
    camera("cam_head", "footprint", head, optics["GEMINI_345LG"])
    for side, name, mount in zip("LR", ("left", "right"), mounts, strict=True):
        prefix = side + "_"
        pos = mount["default_root_pos"]
        rot = Rotation.from_quat(np.roll(mount["default_root_rot"], -1))
        base = prefix + robot["base_link"]
        arm["mounts"][side] = dict(link=base, p=pos, rpy=rot.as_euler("xyz").tolist())
        links.append(dict(body=base, parent="footprint", origin=pose(pos, rot), joints=[], boxes=[]))
        arm["chains"][side] = [prefix + j for j in robot["arm_joints_name"]]
        tips["tcp_" + side] = dict(link=prefix + robot["ee_link"], **pose([robot["gripper_bias"], 0, 0]))
        for j in urdf.findall("joint"):
            origin = j.find("origin")
            xyz, rpy = [list(map(float, origin.get(k).split())) for k in ("xyz", "rpy")]
            joints = []
            if j.get("type") != "fixed":
                key = prefix + j.get("name")
                limits = [float(j.find("limit").get(k)) for k in ("lower", "upper")]
                arm["limits"][key] = limits
                arm["home"][key] = 0.0 if key in arm["chains"][side] else limits[1]
                joints.append(dict(name=key, type=j.get("type"), axis=list(map(float, j.find("axis").get("xyz").split())),
                                   anchor=[0, 0, 0]))
            links.append(dict(body=prefix + j.find("child").get("link"), parent=prefix + j.find("parent").get("link"),
                              origin=pose(xyz, Rotation.from_euler("xyz", rpy)), joints=joints, boxes=[]))
        wrist = robot["camera"][0]
        camera("cam_" + name + "_wrist", prefix + wrist["link"], wrist, optics["D435"])

    mesh = read("Robots/x5/meshes/base_link.STL")
    vertices = np.frombuffer(mesh, dtype=[("n", "<3f"), ("v", "<9f"), ("attribute", "<u2")], offset=84)
    points = np.vstack([rot.apply(vertices["v"].reshape(-1, 3)) + m["default_root_pos"] for m in mounts])
    lo, hi = points.min(0), points.max(0)
    base = dict(footprint=(hi-lo)[:2].tolist(), centre=((hi+lo)/2)[:2].tolist(), pivot=[0, 0],
                height=hi[2]-lo[2], groundClearance=lo[2], fixedRoot=True, fixedHeading=True, mobile=False)
    arm["flange"] = dict(grasp_bias_m=robot["gripper_bias"], approach_in_link=[1., 0., 0.])
    grippers = {side: dict(flange=tips["tcp_"+side]["link"], fingers=[side+"_joint7", side+"_joint8"])
                for side in "LR"}
    return dict(id="robodojo-arx-x5", display="RoboDojo dual ARX X5",
                description="Two fixed X5 arms, six revolute joints and a parallel gripper per arm.",
                generated=dict(package=dict(name="RoboDojo", root="."), sources=sources), base=base, links=links, arms=[arm], cameras=cameras,
                gripper=dict(openingM=2*robot["gripper_scale"][1], scale=robot["gripper_scale"], arms=grippers),
                kinematics=dict(tcp=tips))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[3] / "embodiments/generated/robodojo-arx-x5.yaml"
    output.write_text(json.dumps(generate(args.source, args.assets), indent=2) + "\n", encoding="utf8")
