"""Generate a Steward body profile from a benchmark robot's own model files.

Writes ``steward/embodiments/generated/<id>.yaml`` (JSON text, which is also YAML): the base box about the point the
base turns about, the arm mount, the planar-arm workspace solved on the robot's real kinematics, the gripper opening,
and the path (relative to its package's root, never a host path) and sha256 of every file read. Steward builds the body from that file (``steward.assets.generated``);
the file is never edited by hand. A profile whose recorded source digests differ from the files read now is not
overwritten without ``--regenerate``.

Robots (each loader composes the model exactly as its benchmark does):
  robocasa-panda-omron  robosuite's PandaOmron (Panda arm, Omron mobile base, Panda gripper); needs robosuite on
                        PYTHONPATH as the benchmark lane sets it.
  robotwin-aloha-agilex RoboTwin's aloha-agilex (URDF + embodiment config.yml from the RoboTwin tree the lane
                        loads, ``--model-root``): fixed-root dual-arm robot whose arms Steward drives as a Piper pair;
                        the profile gives the base box, both arm mounts, the gripper and the real arm's tool-down
                        workspace (``robotwin_aloha_agilex``).
  simplerenv-google-robot  SimplerEnv's Google robot (ManiSkill2-real2sim URDF, SAPIEN 2); its own loader and
                        envelope solver on SAPIEN's Pinocchio model (embodiment_google_robot.py), run with the lane's
                        interpreter and paths.
  libero-mounted-panda  LIBERO's MountedPanda (Panda arm on robosuite's Rethink mount, Panda gripper), a fixed root;
                        needs LIBERO and its robosuite on PYTHONPATH as the benchmark sets them.

The workspace: for every cell (wrist yaw, wrist roll, wrist pitch, reach, lift) damped least squares on the compiled
MuJoCo model (torso joint and arm joints free, inside their limits) from deterministic seeds; a cell is reachable
when the grasp site is within ``POS_TOL`` and its axes within ``ROT_TOL`` of the cell's pose, and no robot geom
touches another one that it does not touch at the home posture. Cells next to a reachable cell are retried from
the neighbours' solutions. The same model files give the same bitmap.

Usage (on the machine holding the benchmark tree, CPU only):
  python embodiment_from_model.py robocasa-panda-omron --out DIR [--gripper-probe probe.json] [--workers 8]
  python embodiment_from_model.py robotwin-aloha-agilex --model-root ROBOTWIN_TREE --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:  # the MJCF robots need MuJoCo; the SAPIEN robot (simplerenv-google-robot) runs without it
    import mujoco
except ImportError:  # noqa: F401 -- only the SAPIEN loader is usable then
    mujoco = None

GENERATOR_VERSION = 3
POS_TOL = 0.002  # m
ROT_TOL = math.radians(2.0)
GRID_STEP = 0.02  # m, lift and reach
YAWS = (-math.pi / 2, 0.0, math.pi / 2)
ROLLS = (-math.pi / 2, 0.0, math.pi / 2, math.pi)
PITCHES = (0.0,)
IK_ITERS = 200
N_RANDOM_SEEDS = 2


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_relative(path: str | Path, root: str | Path) -> str:
    """``path`` relative to the package root ``root``, with ``/`` separators. Profiles record no host path: the same
    package installed elsewhere gives the same profile. A path outside ``root`` is an error."""
    rel = Path(os.path.realpath(path)).relative_to(Path(os.path.realpath(root)))
    return rel.as_posix()


@dataclass
class RobotSpec:
    """What the generic steps need to know about one composed robot model.

    Frames: ``base_body`` is the body the port reports the base pose of (the port's base frame); the planar arm's lift
    is the grasp site's height above that body's origin, as the port measures it. ``tool_down`` is the grasp site's
    rotation in the base frame with the wrist at zero yaw, roll and pitch (the port's wrist-zero convention)."""

    id: str
    display: str
    xml: str
    base_body: str
    yaw_joint: str | None  # the base's yaw joint: its anchor is the pivot; None for a base that does not turn
    torso_joint: str | None
    arm_joints: list[str]
    mount_body: str
    tcp_site: str
    finger_joints: list[str]
    home: dict[str, float]
    tool_down: list[list[float]]
    sources: list[dict]
    package: dict
    cameras: list[dict] = field(default_factory=list)
    lateral_target: str = "mount"  # the grasp point's lateral position: the mount's
    fixed_root: bool = False  # the root never moves (a table-mounted arm): the base heading is the arm's plane about
    #                           the first arm joint's vertical axis, and the base never drives
    passive_joints: list[str] = field(default_factory=list)  # reported by the port, moved by the simulator only
    #                           (MetaWorld's arm follows its mocap-driven hand): the self mask uses them, no plan does
    gripper_opening_m: float | None = None  # optional override for non-prismatic (e.g. 4-bar linkage) grippers
    gripper_opening_source: str | None = None


# ---------------------------------------------------------------- loaders
def load_robocasa_panda_omron() -> RobotSpec:
    """PandaOmron composed with robosuite's own classes, as ``robosuite.robots.Robot.load_model`` composes it."""
    import robosuite
    from robosuite.models.bases import robot_base_factory
    from robosuite.models.grippers import gripper_factory
    from robosuite.models.robots import create_robot
    from robosuite.utils.mjcf_utils import xml_path_completion

    robot = create_robot("PandaOmron", idn=0)
    robot.add_base(base=robot_base_factory(robot.default_base, idn=0))
    robot.update_joints()
    robot.update_actuators()
    for arm in robot.arms:
        robot.add_gripper(gripper_factory(robot.default_gripper[arm], idn="_".join(("0", arm))), robot.eef_name[arm])
    xml, camera_sources = robocasa_cameras(robot.get_xml(), robot.name)
    size = robocasa_image_size()
    files = {"arm": "robots/panda/robot.xml", "base": "bases/omron_mobile_base.xml",
             "gripper": "grippers/panda_gripper.xml"}
    root = Path(robosuite.__file__).parent
    sources = [{"role": role, "path": package_relative(xml_path_completion(rel), root),
                "sha256": sha256(xml_path_completion(rel))} for role, rel in files.items()]
    p = root / "models" / "robots" / "compositional.py"
    sources.append({"role": "composition", "path": package_relative(p, root), "sha256": sha256(p)})
    sources += camera_sources
    arm_joints = [f"robot0_joint{i}" for i in range(1, 8)]
    home = dict(zip(arm_joints, (float(v) for v in robot.init_qpos)))
    home["mobilebase0_joint_torso_height"] = float(robot.init_torso_qpos[0])
    return RobotSpec(
        id="robocasa-panda-omron", display="RoboCasa PandaOmron (generated from robosuite's model)", xml=xml,
        base_body="mobilebase0_base", yaw_joint="mobilebase0_joint_mobile_yaw",
        torso_joint="mobilebase0_joint_torso_height", arm_joints=arm_joints, mount_body="robot0_link0",
        tcp_site="gripper0_right_grip_site",
        finger_joints=["gripper0_right_finger_joint1", "gripper0_right_finger_joint2"], home=home,
        tool_down=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], sources=sources,
        package={"name": "robosuite", "version": robosuite.__version__},
        # RoboCasa's official observation cameras (``robocasa.utils.env_utils.create_env``'s default camera_names).
        cameras=[{"id": n, "model": n, **size[n]} for n in ("robot0_agentview_left", "robot0_agentview_right",
                                                             "robot0_eye_in_hand")])


def robocasa_cameras(xml: str, robot_name: str) -> tuple[str, list[dict]]:
    """``xml`` with the robot cameras RoboCasa's kitchen mounts on this robot, added the way
    ``Kitchen.edit_model_xml`` adds them (no camera randomisation, no co-training cameras: the lane's settings), and the
    sources that define them."""
    import xml.etree.ElementTree as ET

    import robocasa
    from robocasa.utils.camera_utils import get_robot_cam_configs

    root = ET.fromstring(xml)
    for name, cfg in get_robot_cam_configs(robot_name, use_cotraining_cameras=False).items():
        parent = cfg.get("parent_body")
        body = next((b for b in root.iter("body") if b.get("name") == parent), None) if parent else None
        if body is None:  # world cameras and cameras on bodies this robot lacks are not the robot's
            continue
        cam = next((c for c in body.findall("camera") if c.get("name") == name), None)
        if cam is None:
            cam = ET.SubElement(body, "camera", mode="fixed", name=name)
        if "sensorsize" in cfg.get("camera_attribs", {}) and "fovy" in cam.attrib:
            del cam.attrib["fovy"]
        cam.set("pos", " ".join(str(v) for v in cfg["pos"]))
        cam.set("quat", " ".join(str(v) for v in cfg["quat"]))
        for k, v in cfg.get("camera_attribs", {}).items():
            cam.set(k, v)
    rc_root = Path(robocasa.__file__).parent
    sources = [{"role": role, "path": package_relative(rc_root / rel, rc_root), "sha256": sha256(rc_root / rel)}
               for role, rel in (("cameras", "utils/camera_utils.py"),
                                 ("camera mounting", "environments/kitchen/kitchen.py"),
                                 ("camera image size", "wrappers/gym_wrapper.py"))]
    return ET.tostring(root, encoding="unicode"), sources


def robocasa_image_size() -> dict:
    """The image size RoboCasa's benchmark evaluation renders every camera at: ``RoboCasaGymEnv`` (the gym env the
    evaluation builds) passes ``PandaOmronKeyConverter.get_camera_config()``'s sizes to ``create_env``, whose own
    default (128x128) it overrides."""
    from robocasa.wrappers.gym_wrapper import PandaOmronKeyConverter

    names, cams, widths, heights = PandaOmronKeyConverter.get_camera_config()
    per = {c: (widths[k] if isinstance(widths, (list, tuple)) else widths,
               heights[k] if isinstance(heights, (list, tuple)) else heights) for k, c in enumerate(cams)}
    return {c: {"width": int(w), "height": int(h),
                "sizeSource": "robocasa/wrappers/gym_wrapper.py PandaOmronKeyConverter.get_camera_config "
                              "(RoboCasaGymEnv passes it to create_env; create_env's own default is 128x128)"}
            for c, (w, h) in per.items()}


def radian_angles(xml: str) -> str:
    """``xml`` compiled with angles in radians, as robosuite's world model (``MujocoWorldBase``) compiles every robot:
    a robot's own file carries no ``<compiler angle>`` and MuJoCo's default is degrees."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml)
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.set("angle", "radian")
    return ET.tostring(root, encoding="unicode")


# Reference scenes for the fixed external camera in each LIBERO arena.
LIBERO_ARENAS = {"table": ("libero_goal", 0), "floor": ("libero_object", 0),
                 "living-room": ("libero_10", 0), "study": ("libero_10", 5)}
LIBERO_IMAGE = {"width": 128, "height": 128,
                "sizeSource": "LIBERO libero/configs/data/default.yaml img_h/img_w (evaluate.py camera_heights/widths)"}


def libero_world_cameras(xml: str, arena: str) -> tuple[str, list[dict]]:
    """``xml`` with LIBERO's world camera ``agentview`` added to the robot's root body at its pose relative to that
    root in ``arena`` (the root never moves, so a world-fixed camera is fixed to it), read from a benchmark task
    LIBERO builds in that arena. The source record identifies the reference task."""
    import xml.etree.ElementTree as ET

    import mujoco as mj
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite, tid = LIBERO_ARENAS[arena]
    task = benchmark.get_benchmark_dict()[suite]().get_task(tid)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=8, camera_widths=8)
    env.reset()
    m, d = env.env.sim.model._model, env.env.sim.data._data
    c, b = m.camera("agentview").id, m.body("robot0_base").id
    Rb = d.xmat[b].reshape(3, 3)
    p = Rb.T @ (d.cam_xpos[c] - d.xpos[b])
    q = np.zeros(4)
    mj.mju_mat2Quat(q, (Rb.T @ d.cam_xmat[c].reshape(3, 3)).flatten())
    fovy = float(m.cam_fovy[c])
    env.close()
    root = ET.fromstring(xml)
    body = next(e for e in root.iter("body") if e.get("name") == "robot0_base")
    ET.SubElement(body, "camera", name="agentview", mode="fixed", pos=" ".join(f"{v:.6f}" for v in p),
                  quat=" ".join(f"{v:.8f}" for v in q), fovy=f"{fovy:.4f}")
    return ET.tostring(root, encoding="unicode"), [{"role": f"agentview ({arena} arena, {suite} task {tid})",
                                                    "path": os.path.realpath(bddl), "sha256": sha256(bddl)}]


def load_libero_mounted_panda(arena: str = "table") -> RobotSpec:
    """LIBERO's MountedPanda composed as ``robosuite.robots.SingleArm.load_model`` composes it (robot, default mount,
    default gripper), with its root where LIBERO's table scenes put it (``base_xpos_offset``: on the floor plane, the
    mount raising the arm). The base frame is the robot's root body robot0_base at that composition's origin: the floor under the arm's first
    joint, so lift is the grasp site's height above the floor."""
    import robosuite
    from libero.libero.envs.robots import mounted_panda
    from robosuite.models.grippers import gripper_factory
    from robosuite.models.mounts import mount_factory
    from robosuite.utils.mjcf_utils import xml_path_completion

    robot = mounted_panda.MountedPanda(idn=0)
    robot.add_mount(mount=mount_factory(robot.default_mount, idn=0))
    robot.add_gripper(gripper_factory(robot.default_gripper, idn=0))
    robot.set_base_xpos((0.0, 0.0, 0.0))
    xml, camera_sources = libero_world_cameras(radian_angles(robot.get_xml()), arena)
    files = {"arm": "robots/panda/robot.xml", "mount": "mounts/rethink_mount.xml",
             "gripper": "grippers/panda_gripper.xml"}
    sources = [{"role": role, "path": os.path.realpath(xml_path_completion(rel)),
                "sha256": sha256(xml_path_completion(rel))} for role, rel in files.items()]
    sources.append({"role": "robot class", "path": os.path.realpath(mounted_panda.__file__),
                    "sha256": sha256(mounted_panda.__file__)})
    p = Path(robosuite.__file__).parent / "models" / "robots" / "manipulators" / "manipulator_model.py"
    sources.append({"role": "composition", "path": os.path.realpath(p), "sha256": sha256(p)})
    sources += camera_sources
    arm_joints = [f"robot0_joint{i}" for i in range(1, 8)]
    return RobotSpec(
        id="libero-mounted-panda" + ("" if arena == "table" else f"-{arena}"),
        display=f"LIBERO MountedPanda, {arena} arena (generated from LIBERO's robot model)", xml=xml,
        # LIBERO's evaluation cameras (OffScreenRenderEnv's default camera_names) at the evaluation size
        cameras=[{"id": n, "model": n, **LIBERO_IMAGE} for n in ("agentview", "robot0_eye_in_hand")],
        # the robot's own root body, at the composition origin (MuJoCo's world body cannot be a link of the profile)
        base_body="robot0_base", yaw_joint=None, torso_joint=None, arm_joints=arm_joints, mount_body="robot0_link0",
        tcp_site="gripper0_grip_site", finger_joints=["gripper0_finger_joint1", "gripper0_finger_joint2"],
        home=dict(zip(arm_joints, (float(v) for v in robot.init_qpos))),
        tool_down=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], sources=sources,
        package={"name": "robosuite", "version": robosuite.__version__,
                 "root": os.path.realpath(Path(robosuite.__file__).parent)}, fixed_root=True)


def exclude_near_ancestors(mjcf_root, base: str, depth: int = 3) -> int:
    """Add ``<contact><exclude>`` for every body of the robot (the subtree of ``base`` in the MJCF tree) and each of its
    ancestors up to ``depth`` levels up: those pairs are joined at a joint or by a fixed link, and their boxed meshes
    overlap at every posture (MuJoCo itself filters only parent and child). Returns the number of pairs added."""
    import xml.etree.ElementTree as ET

    top = next(e for e in mjcf_root.iter("body") if e.get("name") == base)
    pairs = []

    def walk(el, chain):
        for child in el.findall("body"):
            name = child.get("name")
            pairs.extend((a, name) for a in chain[-depth:])
            walk(child, chain + [name])

    walk(top, [base])
    contact = mjcf_root.find("contact")
    if contact is None:
        contact = ET.SubElement(mjcf_root, "contact")
    for a, b in pairs:
        ET.SubElement(contact, "exclude", body1=a, body2=b)
    return len(pairs)


METAWORLD_TASK = "bin-picking-v3"  # a benchmark task whose composed model supplies the robot (all v3 tasks share it)
METAWORLD_IMAGE = {"width": 480, "height": 480,
                   "sizeSource": "AscendSim MetaWorld archives (meta.json H/W); MetaWorld names no evaluation camera"}


METAWORLD_LIMIT_TASKS = ("bin-picking-v3", "shelf-place-v3", "basketball-v3", "assembly-v3")  # mw_macro_port.TASK_TEXT


def load_metaworld_sawyer() -> RobotSpec:
    """MetaWorld v3's Sawyer as a task composes it (``ALL_V3_ENVIRONMENTS[task]``, the model file includes
    ``objects/assets/xyz_base.xml``): the composed model saved back to MJCF, cut to the robot's root body ``base``
    (table, objects, the mocap body and its weld removed: the port drives the hand by MetaWorld's own action, the
    profile only needs the arm's kinematics). Added: the world camera ``corner`` on ``base`` at its pose relative to
    it (the root never moves) and the grasp site ``tcp`` on ``hand`` at MetaWorld's TCP point (``env.tcp_center``,
    the pads' midpoint) with z down and y along the pads' closing axis, at the reset posture."""
    import tempfile
    import xml.etree.ElementTree as ET

    import metaworld
    from metaworld.env_dict import ALL_V3_ENVIRONMENTS

    env = ALL_V3_ENVIRONMENTS[METAWORLD_TASK](render_mode=None)
    env.set_task(metaworld.MT1(METAWORLD_TASK, seed=0).train_tasks[0])
    env.reset()
    m, d = env.model, env.data
    arm_joints = [f"right_j{i}" for i in range(7)]
    home = {n: float(d.qpos[m.jnt_qposadr[m.joint(n).id]]) for n in arm_joints}
    pb, Rb = d.body("base").xpos.copy(), d.body("base").xmat.reshape(3, 3).copy()
    ph, Rh = d.body("hand").xpos.copy(), d.body("hand").xmat.reshape(3, 3).copy()
    z = np.array([0.0, 0.0, -1.0])
    y = d.body("leftpad").xpos - d.body("rightpad").xpos
    y = y - z * float(y @ z)
    y /= np.linalg.norm(y)
    Rw = np.stack([np.cross(y, z), y, z], axis=1)  # grasp site axes in the world (columns)
    q_site = np.zeros(4)
    mujoco.mju_mat2Quat(q_site, (Rh.T @ Rw).flatten())
    p_site = Rh.T @ (np.asarray(env.tcp_center, float) - ph)
    cam = m.camera("corner").id
    q_cam = np.zeros(4)
    # MetaWorld's corner camera is rolled upside down (image up points down in the world); the MetaWorld port serves
    # it turned by 180 degrees (mw_macro_port.upright), so the profile mounts it turned about its optical axis
    R_cam = d.cam_xmat[cam].reshape(3, 3) @ (np.diag([-1.0, -1.0, 1.0]) if d.cam_xmat[cam][7] < 0 else np.eye(3))
    mujoco.mju_mat2Quat(q_cam, (Rb.T @ R_cam).flatten())
    p_cam = Rb.T @ (d.cam_xpos[cam] - pb)
    fovy = float(m.cam_fovy[cam])
    model_file = Path(env.model_name)
    # gripperPOV is a "track" camera (position follows its body, orientation fixed in the world from the model's zero
    # posture); the mocap keeps the hand's orientation, so its pose relative to its body at the reset posture holds
    # MetaWorld moves the hand by a mocap weld (position only, orientation held): the profile's planning joints are
    # three slides of the hand in the base frame, limited to the mocap box (env.mocap_low/high)
    p_hand = Rb.T @ (ph - pb)
    q_hand = np.zeros(4)
    mujoco.mju_mat2Quat(q_hand, (Rb.T @ Rh).flatten())
    # the mocap box differs per task (bin-picking clips z at 0.07, others at 0.05): the union over the tasks the
    # MetaWorld port names
    lo_w = np.asarray(getattr(env, "mocap_low", env.hand_low), float)
    hi_w = np.asarray(getattr(env, "mocap_high", env.hand_high), float)
    for t in METAWORLD_LIMIT_TASKS:
        e2 = ALL_V3_ENVIRONMENTS[t](render_mode=None)
        lo_w = np.minimum(lo_w, np.asarray(getattr(e2, "mocap_low", e2.hand_low), float))
        hi_w = np.maximum(hi_w, np.asarray(getattr(e2, "mocap_high", e2.hand_high), float))
        e2.close()
    if np.abs(Rb - np.eye(3)).max() > 1e-6:
        raise ValueError("MetaWorld base is rotated: the gantry axes assume the base frame is the world's")
    slide_lo, slide_hi = lo_w - pb, hi_w - pb  # the slides are the hand's position in the base frame
    gc = m.camera("gripperPOV").id
    gb = int(m.cam_bodyid[gc])
    Rg = d.xmat[gb].reshape(3, 3)
    p_gpov = Rg.T @ (d.cam_xpos[gc] - d.xpos[gb])
    q_gpov = np.zeros(4)
    mujoco.mju_mat2Quat(q_gpov, (Rg.T @ d.cam_xmat[gc].reshape(3, 3)).flatten())
    with tempfile.NamedTemporaryFile("r", suffix=".xml") as f:
        mujoco.mj_saveLastXML(f.name, m)
        root = ET.fromstring(open(f.name).read())
    env.close()
    for cam_el in root.iter("camera"):
        if cam_el.get("name") == "gripperPOV":
            cam_el.set("mode", "fixed")
            cam_el.set("pos", " ".join(f"{v:.6f}" for v in p_gpov))
            cam_el.set("quat", " ".join(f"{v:.8f}" for v in q_gpov))
            for k in ("xyaxes", "zaxis", "euler", "axisangle", "target"):
                cam_el.attrib.pop(k, None)
    comp = root.find("compiler")
    dirs = {}
    for key in ("assetdir", "meshdir", "texturedir"):
        value = comp.get(key) if comp is not None else None
        dirs[key] = (model_file.parent / value) if value else None
        if comp is not None and value:
            del comp.attrib[key]
    for el in root.iter():
        rel = el.get("file")
        if rel is None or os.path.isabs(rel):
            continue
        folder = dirs["meshdir"] if el.tag in ("mesh", "skin", "hfield") else dirs["texturedir"] if el.tag == "texture" else None
        el.set("file", os.path.realpath((folder or dirs["assetdir"] or model_file.parent) / rel))
    world = root.find("worldbody")
    for child in list(world):
        if not (child.tag == "body" and child.get("name") == "base"):
            world.remove(child)
    for tag in ("equality", "contact", "sensor", "keyframe"):
        for el in root.findall(tag):
            root.remove(el)
    base = world.find("body")
    # MetaWorld disables contacts on the Sawyer's links except the hand (contype/conaffinity 0 on the arm meshes,
    # directly or through their default class); the profile's link shapes are its collision geoms, so every geom of
    # the robot is made a collision geom here
    for geom in base.iter("geom"):
        geom.set("contype", "1")
        geom.set("conaffinity", "1")
    # those geoms (meshes, boxed by the profile) overlap along the shoulder chain at every posture
    exclude_near_ancestors(root, "base")
    parent_of = {c: p for p in base.iter("body") for c in p.findall("body")}
    hand_el = next(e for e in base.iter("body") if e.get("name") == "hand")
    parent_of[hand_el].remove(hand_el)
    arm_bodies = [e.get("name") for e in base.iter("body")]
    gantry = ET.SubElement(base, "body", name="mw_gantry", pos="0 0 0")
    for name, axis, k in (("mw_x", "1 0 0", 0), ("mw_y", "0 1 0", 1), ("mw_z", "0 0 1", 2)):
        ET.SubElement(gantry, "joint", name=name, type="slide", axis=axis, limited="true",
                      range=f"{slide_lo[k]:.6f} {slide_hi[k]:.6f}")
    hand_el.set("pos", "0 0 0")
    hand_el.set("quat", " ".join(f"{v:.8f}" for v in q_hand))
    for k in ("euler", "axisangle", "xyaxes", "zaxis"):
        hand_el.attrib.pop(k, None)
    gantry.append(hand_el)
    contact = root.find("contact")
    for hb in [e.get("name") for e in gantry.iter("body")]:
        for ab in arm_bodies:  # the arm follows the hand by the weld; only the hand is planned
            ET.SubElement(contact, "exclude", body1=ab, body2=hb)
    ET.SubElement(base, "camera", name="corner", mode="fixed", pos=" ".join(f"{v:.6f}" for v in p_cam),
                  quat=" ".join(f"{v:.8f}" for v in q_cam), fovy=f"{fovy:.4f}")
    hand = next(e for e in root.iter("body") if e.get("name") == "hand")
    ET.SubElement(hand, "site", name="tcp", pos=" ".join(f"{v:.6f}" for v in p_site),
                  quat=" ".join(f"{v:.8f}" for v in q_site), size="0.005", rgba="0 0 0 0")
    import metaworld.envs as mw_envs

    base_xml = Path(mw_envs.__file__).parent.parent / "assets" / "objects" / "assets" / "xyz_base.xml"
    sources = [{"role": f"task model ({METAWORLD_TASK})", "path": os.path.realpath(model_file), "sha256": sha256(model_file)}]
    if base_xml.exists():
        sources.append({"role": "sawyer (xyz_base)", "path": os.path.realpath(base_xml), "sha256": sha256(base_xml)})
    return RobotSpec(
        id="metaworld-sawyer", display="MetaWorld v3 Sawyer (generated from MetaWorld's robot model)",
        xml=ET.tostring(root, encoding="unicode"),
        cameras=[{"id": n, "model": n, **METAWORLD_IMAGE} for n in ("corner", "gripperPOV")],
        base_body="base", yaw_joint=None, torso_joint=None, arm_joints=["mw_x", "mw_y", "mw_z"],
        mount_body="right_arm_base_link", tcp_site="tcp", finger_joints=["r_close", "l_close"],
        home={**home, "mw_x": float(p_hand[0]), "mw_y": float(p_hand[1]), "mw_z": float(p_hand[2])},
        passive_joints=arm_joints,
        tool_down=[[round(float(v), 6) for v in row] for row in (Rb.T @ Rw)], sources=sources,
        package={"name": "metaworld", "version": getattr(metaworld, "__version__", "3"),
                 "root": os.path.realpath(Path(metaworld.__file__).parent)}, fixed_root=True)


VLABENCH_EPISODE = ("track_1_in_distribution", "select_fruit", 0)  # an official episode that composes the robot
VLABENCH_SCENE_CAMERAS = ("forward", "left")
FRANKA_LIMITS = {"joint1": (-2.8973, 2.8973), "joint2": (-1.7628, 1.7628), "joint3": (-2.8973, 2.8973),
                 "joint4": (-3.0718, -0.0698), "joint5": (-2.8973, 2.8973), "joint6": (-0.0175, 3.7525),
                 "joint7": (-2.8973, 2.8973)}
VLABENCH_IMAGE = {"width": 480, "height": 480,
                  "sizeSource": "VLABench env.get_observation() rgb (480x480)"}


def load_vlabench_franka() -> RobotSpec:
    """VLABench's Franka as an official evaluation episode composes it (``load_env(task, episode_config, ...)``, the
    evaluator's call): the robot's MJCF model exported with its assets (dm_control ``mjcf.export_with_assets``), its
    root body ``link0``. Added: the scene cameras ``forward`` and ``left`` on ``link0`` at their poses relative to it in
    that episode (the root never moves). The hand camera is left out: at the evaluation size it sees mostly the fingers,
    which the kernel would have to segment out of every view. The grasp site is VLABench's own ``end_effector`` site."""
    import tempfile
    import xml.etree.ElementTree as ET

    from dm_control import mjcf

    root_dir = os.environ["VLABENCH_ROOT"]
    from VLABench.envs import load_env
    import VLABench.robots  # noqa: F401
    import VLABench.tasks  # noqa: F401

    track, task, ep = VLABENCH_EPISODE
    track_file = os.path.join(root_dir, "configs/evaluation/tracks", f"{track}.json")
    with open(track_file) as f:
        cfg = json.load(f)[task][ep]
    env = load_env(task, episode_config=cfg, random_init=False, eval=False, run_mode="eval")
    env.reset()
    ph, robot = env.physics, env.robot
    arm_joints = [f"joint{i}" for i in range(1, 8)]
    q = np.array(robot.get_qpos(ph), float).reshape(-1)[:7]
    home = dict(zip(arm_joints, (float(v) for v in q)))
    b = ph.bind(robot.link_base)
    pb, Rb = np.array(b.xpos, float), np.array(b.xmat, float).reshape(3, 3)
    s = ph.bind(robot.end_effector_site)
    Rs = np.array(s.xmat, float).reshape(3, 3)
    names = [ph.model.id2name(i, "camera") for i in range(ph.model.ncam)]
    scene_cams = {}
    for cam in VLABENCH_SCENE_CAMERAS:
        c = names.index(cam)
        q_cam = np.zeros(4)
        mujoco.mju_mat2Quat(q_cam, (Rb.T @ np.asarray(ph.data.cam_xmat[c]).reshape(3, 3)).flatten())
        scene_cams[cam] = (Rb.T @ (np.asarray(ph.data.cam_xpos[c]) - pb), q_cam, float(ph.model.cam_fovy[c]))
    out = tempfile.mkdtemp(prefix="vlabench_franka_")
    mjcf.export_with_assets(robot.mjcf_model, out, out_file_name="robot.xml")
    tree = ET.parse(os.path.join(out, "robot.xml"))
    root = tree.getroot()
    for el in root.iter():
        rel = el.get("file")
        if rel is not None and not os.path.isabs(rel):
            el.set("file", os.path.join(out, rel))
    comp = root.find("compiler")
    if comp is not None:
        for key in ("assetdir", "meshdir", "texturedir"):
            comp.attrib.pop(key, None)
    # VLABench's panda.xml leaves the arm joints unlimited (their ranges are commented out there); the profile plans
    # within the Franka limits those comments keep (joint4's and joint6's ranges are the ones written there)
    for el in root.iter("joint"):
        rng = FRANKA_LIMITS.get(el.get("name"))
        if rng is not None:
            el.set("range", f"{rng[0]} {rng[1]}")
            el.set("limited", "true")
    link0 = next(e for e in root.iter("body") if e.get("name") == "link0")
    exclude_near_ancestors(root, "link0")
    for cam, (p_cam, q_cam, fovy) in scene_cams.items():
        ET.SubElement(link0, "camera", name=cam, mode="fixed", pos=" ".join(f"{v:.6f}" for v in p_cam),
                      quat=" ".join(f"{v:.8f}" for v in q_cam), fovy=f"{fovy:.4f}")
    robot_xml = os.path.join(root_dir, "assets/robots/franka/robot.xml")
    sources = [{"role": f"evaluation episode ({track}/{task}/{ep})", "path": os.path.realpath(track_file),
                "sha256": sha256(track_file)}]
    if os.path.exists(robot_xml):
        sources.append({"role": "franka", "path": os.path.realpath(robot_xml), "sha256": sha256(robot_xml)})
    return RobotSpec(
        id="vlabench-franka", display="VLABench Franka (generated from VLABench's robot model)",
        xml=ET.tostring(root, encoding="unicode"),
        cameras=[{"id": n, "model": n, **VLABENCH_IMAGE} for n in VLABENCH_SCENE_CAMERAS],
        base_body="link0", yaw_joint=None, torso_joint=None, arm_joints=arm_joints, mount_body="link0",
        tcp_site="end_effector", finger_joints=["finger_joint1", "finger_joint2"], home=home,
        tool_down=[[round(float(v), 6) for v in row] for row in (Rb.T @ Rs)], sources=sources,
        package={"name": "VLABench", "version": "native_fixtures", "root": os.path.realpath(root_dir)}, fixed_root=True)


CALVIN_IMAGE = {"width": 400, "height": 400,
                "sizeSource": "CALVIN static camera (merged_config 200x200) raised to 400 as the CALVIN port serves it"}


def load_calvin_panda() -> RobotSpec:
    """CALVIN env D's Panda: the URDF the env loads (``robot.filename`` of the task_D_D validation config,
    ``$CALVIN_BASE/calvin_policy_candidate/config/merged_config.yaml``) compiled by MuJoCo's URDF importer (collision
    meshes, every link kept: ``fusestatic`` off), its root ``panda_link0``. The env puts the root at
    ``scene.robot_base_position`` with orientation 0, so the scene's static camera is fixed to the root: it is added on
    ``panda_link0`` from the config's look_from / look_at / up / fov. The TCP is CALVIN's ``tcp`` link (tcp_link_id 15);
    home is ``scene.robot_initial_joint_positions``."""
    import tempfile
    import xml.etree.ElementTree as ET

    import yaml

    cfg_path = os.path.join(os.environ["CALVIN_BASE"], "calvin_policy_candidate/config/merged_config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    scene, robot, cam = cfg["scene"], cfg["robot"], cfg["cameras"]["static"]
    urdf = os.path.join(os.environ["CALVIN_ENV_ROOT"], "data", robot["filename"])
    folder = os.path.dirname(os.path.realpath(urdf))
    with open(urdf) as f:
        text = f.read().replace("package://", folder + "/")
    root = ET.fromstring(text)
    ext = ET.SubElement(root, "mujoco")
    # visual geoms kept (no contact): the self mask needs what the camera sees, e.g. the hand camera's box, which has
    # no collision geometry
    ET.SubElement(ext, "compiler", strippath="false", fusestatic="false", discardvisual="false")
    m0 = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    with tempfile.NamedTemporaryFile("r", suffix=".xml") as f:
        mujoco.mj_saveLastXML(f.name, m0)
        mj = ET.fromstring(open(f.name).read())
    if any(np.abs(np.asarray(scene["robot_base_orientation"], float)) > 1e-9):
        raise ValueError("CALVIN robot base orientation is not 0: the static camera mount needs the base rotation")
    base_p = np.asarray(scene["robot_base_position"], float)
    look_from, look_at, up = (np.asarray(cam[k], float) for k in ("look_from", "look_at", "up_vector"))
    z = (look_at - look_from) / np.linalg.norm(look_at - look_from)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    R_mj = np.stack([x, np.cross(z, x), z], axis=1) @ np.diag([1.0, -1.0, -1.0])  # OpenCV axes -> MuJoCo camera axes
    q_cam = np.zeros(4)
    mujoco.mju_mat2Quat(q_cam, R_mj.flatten())
    link0 = next(e for e in mj.iter("body") if e.get("name") == "panda_link0")
    ET.SubElement(link0, "camera", name="static", mode="fixed", pos=" ".join(f"{v:.6f}" for v in (look_from - base_p)),
                  quat=" ".join(f"{v:.8f}" for v in q_cam), fovy=f"{float(cam['fov']):.4f}")
    tcp = next(e for e in mj.iter("body") if e.get("name") == "tcp")
    ET.SubElement(tcp, "site", name="tcp_site", pos="0 0 0", size="0.005", rgba="0 0 0 0")
    exclude_near_ancestors(mj, "panda_link0")
    xml = ET.tostring(mj, encoding="unicode")
    arm_joints = [f"panda_joint{i}" for i in range(1, 8)]
    home = dict(zip(arm_joints, (float(v) for v in scene["robot_initial_joint_positions"])))
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for n, v in home.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_forward(m, d)
    Rb = d.xmat[m.body("panda_link0").id].reshape(3, 3)
    Rt = d.site_xmat[m.site("tcp_site").id].reshape(3, 3)
    sources = [{"role": "robot urdf", "path": os.path.realpath(urdf), "sha256": sha256(urdf)},
               {"role": "env config (task_D_D validation)", "path": os.path.realpath(cfg_path), "sha256": sha256(cfg_path)}]
    return RobotSpec(
        id="calvin-panda", display="CALVIN env D Panda (generated from CALVIN's robot URDF)", xml=xml,
        cameras=[{"id": "static", "model": "static", **CALVIN_IMAGE}],
        base_body="panda_link0", yaw_joint=None, torso_joint=None, arm_joints=arm_joints, mount_body="panda_link0",
        tcp_site="tcp_site", finger_joints=["panda_finger_joint1", "panda_finger_joint2"], home=home,
        tool_down=[[round(float(v), 6) for v in row] for row in (Rb.T @ Rt)], sources=sources,
        package={"name": "calvin_env", "version": "task_D_D", "root": os.path.realpath(os.environ["CALVIN_ENV_ROOT"])},
        fixed_root=True)


def load_maniskill2_panda() -> RobotSpec:
    """ManiSkill2's Panda (``assets/descriptions/panda_v2.urdf`` of the ManiSkill2 tree ``$MS2_ROOT``) compiled by
    MuJoCo's URDF importer (collision meshes, every link kept), root ``panda_link0``; TCP ``panda_hand_tcp`` (the link
    ManiSkill2's controllers and success checks use). The scene camera is fixed to the root (the root never moves): its
    pose in the root frame and its field of view are read from ``$MS2_CAMERA_JSON`` (``cameras_in_root`` that the
    ManiSkill2 port records at reset, from the env's own ``camera_param``). Home: ``$MS2_HOME`` (the reset qpos the
    port records, ``joints``)."""
    import tempfile
    import xml.etree.ElementTree as ET

    root_dir = os.environ["MS2_ROOT"]
    urdf = os.path.join(root_dir, "assets/descriptions/panda_v2.urdf")
    folder = os.path.dirname(os.path.realpath(urdf))
    with open(urdf) as f:
        root = ET.fromstring(f.read())
    for el in root.iter("mesh"):
        fn = el.get("filename")
        if fn and not os.path.isabs(fn):
            el.set("filename", os.path.join(folder, fn))
    ext = ET.SubElement(root, "mujoco")
    ET.SubElement(ext, "compiler", strippath="false", fusestatic="false", discardvisual="true")
    m0 = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    with tempfile.NamedTemporaryFile("r", suffix=".xml") as f:
        mujoco.mj_saveLastXML(f.name, m0)
        mj = ET.fromstring(open(f.name).read())
    with open(os.environ["MS2_CAMERA_JSON"]) as f:
        rec = json.load(f)
    link0 = next(e for e in mj.iter("body") if e.get("name") == "panda_link0")
    cams = []
    for name, c in rec["cameras_in_root"].items():
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (np.asarray(c["R_cv"], float) @ np.diag([1.0, -1.0, -1.0])).flatten())
        ET.SubElement(link0, "camera", name=name, mode="fixed", pos=" ".join(f"{v:.6f}" for v in c["p"]),
                      quat=" ".join(f"{v:.8f}" for v in q), fovy=f"{float(c['fovy']):.4f}")
        cams.append({"id": name, "model": name, "width": int(c["width"]), "height": int(c["height"]),
                     "sizeSource": "ManiSkill2 task sensor camera (obs_mode rgbd)"})
    tcp = next(e for e in mj.iter("body") if e.get("name") == "panda_hand_tcp")
    ET.SubElement(tcp, "site", name="tcp_site", pos="0 0 0", size="0.005", rgba="0 0 0 0")
    exclude_near_ancestors(mj, "panda_link0")
    xml = ET.tostring(mj, encoding="unicode")
    arm_joints = [f"panda_joint{i}" for i in range(1, 8)]
    home = {n: float(rec["joints"][n]) for n in arm_joints}
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for n, v in home.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_forward(m, d)
    Rb = d.xmat[m.body("panda_link0").id].reshape(3, 3)
    Rt = d.site_xmat[m.site("tcp_site").id].reshape(3, 3)
    cam_json = os.environ["MS2_CAMERA_JSON"]
    sources = [{"role": "robot urdf", "path": os.path.realpath(urdf), "sha256": sha256(urdf)},
               {"role": "camera poses and reset qpos (port record)", "path": os.path.realpath(cam_json),
                "sha256": sha256(cam_json)}]
    return RobotSpec(
        id="maniskill2-panda", display="ManiSkill2 Panda (generated from ManiSkill2's robot URDF)", xml=xml,
        cameras=cams, base_body="panda_link0", yaw_joint=None, torso_joint=None, arm_joints=arm_joints,
        mount_body="panda_link0", tcp_site="tcp_site", finger_joints=["panda_finger_joint1", "panda_finger_joint2"],
        home=home, tool_down=[[round(float(v), 6) for v in row] for row in (Rb.T @ Rt)], sources=sources,
        package={"name": "mani_skill2", "version": "0.5", "root": os.path.realpath(root_dir)}, fixed_root=True)


def load_molmospaces_franka() -> RobotSpec:
    """MolmoSpaces Franka FR3 + Robotiq 2F-85 (``robots/franka_droid/model.xml`` under ``$MLSPACES_ASSETS_DIR``),
    prefixed with ``robot_0/`` to match ``molmospaces_port.py``. Camera pose and reset qpos are read from
    ``$MS_CAMERA_JSON`` (recorded from the live episode)."""
    import xml.etree.ElementTree as ET

    assets_root = Path(os.environ["MLSPACES_ASSETS_DIR"]).resolve()
    robot_dir = assets_root / "robots" / "franka_droid"
    model_xml = robot_dir / "model.xml"
    grip_xml = robot_dir / "robotiq_2f85_v4" / "2f85.xml"
    with open(os.environ["MS_CAMERA_JSON"]) as f:
        rec = json.load(f)

    # Compose franka_droid + attached robotiq_2f85_v4 under robot_0/ via MuJoCo MjSpec.
    wrapper = mujoco.MjSpec()
    child = mujoco.MjSpec.from_file(str(model_xml))
    frame = wrapper.worldbody.add_frame()
    frame.attach_body(child.body("fr3_link0"), "robot_0/", "")
    raw_xml = wrapper.to_xml()
    mj = ET.fromstring(raw_xml)

    # Resolve mesh file paths so mujoco.MjModel.from_xml_string compiles without cwd dependency.
    assets_dir = robot_dir / "assets"
    grip_assets_dir = robot_dir / "robotiq_2f85_v4" / "assets"
    comp = mj.find("compiler")
    if comp is not None:
        for key in ("assetdir", "meshdir", "texturedir"):
            comp.attrib.pop(key, None)
    for el in mj.iter("mesh"):
        fn = el.get("file")
        if fn and not os.path.isabs(fn):
            name = el.get("name") or ""
            if "gripper/" in name and (grip_assets_dir / fn).is_file():
                el.set("file", str((grip_assets_dir / fn).resolve()))
            elif (assets_dir / fn).is_file():
                el.set("file", str((assets_dir / fn).resolve()))
            elif (grip_assets_dir / fn).is_file():
                el.set("file", str((grip_assets_dir / fn).resolve()))

    link0 = next(e for e in mj.iter("body") if e.get("name") == "robot_0/fr3_link0")
    cams = []
    for name, c in rec["cameras_in_root"].items():
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(c["R_mj"], float).flatten())
        ET.SubElement(
            link0,
            "camera",
            name=name,
            mode="fixed",
            pos=" ".join(f"{v:.6f}" for v in c["p"]),
            quat=" ".join(f"{v:.8f}" for v in q),
            fovy=f"{float(c['fovy']):.4f}",
        )
        cams.append({
            "id": name,
            "model": name,
            "width": int(c["width"]),
            "height": int(c["height"]),
            "sizeSource": "MolmoSpaces official benchmark renderer framebuffer",
        })

    exclude_near_ancestors(mj, "robot_0/fr3_link0", depth=3)
    contact = mj.find("contact")
    if contact is None:
        contact = ET.SubElement(mj, "contact")
    gripper_bodies = [
        e.get("name") for e in mj.iter("body")
        if (e.get("name") or "").startswith("robot_0/gripper/")
    ]
    for gb in gripper_bodies:
        ET.SubElement(contact, "exclude", body1="robot_0/fr3_link7", body2=gb)
    for a in gripper_bodies:
        for b in gripper_bodies:
            if a < b:
                ET.SubElement(contact, "exclude", body1=a, body2=b)

    xml = ET.tostring(mj, encoding="unicode")
    arm_joints = [f"robot_0/fr3_joint{i}" for i in range(1, 8)]
    finger_joints = ["robot_0/gripper/left_driver_joint", "robot_0/gripper/right_driver_joint"]
    passive_joints = [
        "robot_0/gripper/left_spring_link_joint",
        "robot_0/gripper/left_follower",
        "robot_0/gripper/right_spring_link_joint",
        "robot_0/gripper/right_follower_joint",
    ]
    home = {n: float(rec["joints"][n]) for n in arm_joints}
    sources = [
        {"role": "robot model", "path": package_relative(model_xml, assets_root), "sha256": sha256(model_xml)},
        {"role": "gripper model", "path": package_relative(grip_xml, assets_root), "sha256": sha256(grip_xml)},
    ]
    tool_down = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    opening_m = float(rec.get("gripper_opening_m", 0.087))
    return RobotSpec(
        id="molmospaces-franka",
        display="MolmoSpaces Franka FR3 + Robotiq 2F-85 (generated from MolmoSpaces's franka_droid model)",
        xml=xml,
        cameras=cams,
        base_body="robot_0/fr3_link0",
        yaw_joint=None,
        torso_joint=None,
        arm_joints=arm_joints,
        mount_body="robot_0/fr3_link0",
        tcp_site="robot_0/gripper/grasp_site",
        finger_joints=finger_joints,
        passive_joints=passive_joints,
        home=home,
        tool_down=tool_down,
        sources=sources,
        package={"name": "molmo_spaces", "version": str(rec.get("package_version", "0.2.9"))},
        fixed_root=True,
        gripper_opening_m=opening_m,
        gripper_opening_source="Robotiq 2F-85 inter-finger pad distance at open posture",
    )


LOADERS = {"robocasa-panda-omron": load_robocasa_panda_omron, "libero-mounted-panda": load_libero_mounted_panda,
           "libero-mounted-panda-floor": lambda: load_libero_mounted_panda("floor"),
           "libero-mounted-panda-living-room": lambda: load_libero_mounted_panda("living-room"),
           "libero-mounted-panda-study": lambda: load_libero_mounted_panda("study"),
           "metaworld-sawyer": load_metaworld_sawyer, "vlabench-franka": load_vlabench_franka,
           "calvin-panda": load_calvin_panda, "maniskill2-panda": load_maniskill2_panda,
           "molmospaces-franka": load_molmospaces_franka}
PROFILE_BUILDERS: dict = {}  # robots whose profile is not built from a composed MuJoCo model (``robotwin_aloha_agilex``)
SAPIEN_ROBOTS = {"simplerenv-google-robot": "embodiment_google_robot"}  # robot id -> loader module beside this file


# ---------------------------------------------------------------- model helpers
def encode_envelope(bitmap: np.ndarray) -> str:
    """Base64 of the packed ``[yaw, roll, pitch, reach, lift]`` bitmap (``steward.ego.grid_arm.decode_envelope``)."""
    import base64

    return base64.b64encode(np.packbits(np.asarray(bitmap, dtype=bool).ravel()).tobytes()).decode("ascii")


def compile_model(xml: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(xml)


def jid(m, name: str) -> int:
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    if i < 0:
        raise KeyError(f"model has no joint {name!r}")
    return i


def home_data(m, spec: RobotSpec) -> mujoco.MjData:
    d = mujoco.MjData(m)
    for name, q in spec.home.items():
        d.qpos[m.jnt_qposadr[jid(m, name)]] = q
    mujoco.mj_forward(m, d)
    return d


def base_frame(m, d, spec: RobotSpec) -> tuple[np.ndarray, np.ndarray]:
    b = m.body(spec.base_body).id
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def subtree(m, root: int) -> set[int]:
    out = {root}
    for b in range(m.nbody):
        a = b
        while a > 0 and a not in out:
            a = m.body_parentid[a]
        if a in out:
            out |= {b}
    return out


def moving_bodies(m, joints: list[str]) -> set[int]:
    """Bodies that move with any of ``joints``."""
    out: set[int] = set()
    for name in joints:
        out |= subtree(m, int(m.jnt_bodyid[jid(m, name)]))
    return out


def geom_box(m, d, g: int, p0: np.ndarray, R0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Min and max corner, in the base frame, of geom ``g``'s bounding box."""
    c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
    R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    world = corners @ R.T + p
    local = (world - p0) @ R0
    return local.min(axis=0), local.max(axis=0)


def base_geometry(m, d, spec: RobotSpec) -> dict:
    """Pivot and the AABB, in the base frame, of every collision geom that moves with neither the arm nor the torso
    lift (the column the arm rides on is the torso's, not the base's)."""
    p0, R0 = base_frame(m, d, spec)
    arm = moving_bodies(m, spec.arm_joints + ([spec.torso_joint] if spec.torso_joint else []))
    lo, hi, used = np.full(3, np.inf), np.full(3, -np.inf), []
    # a model whose base geoms all have collisions disabled (MetaWorld's Sawyer) is boxed by its visual geoms
    for colliding_only in (True, False):
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in arm or (not colliding_only and m.geom_bodyid[g] == 0):
                continue
            if colliding_only and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            a, b = geom_box(m, d, g, p0, R0)
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
            used.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}")
        if used:
            break
    if spec.yaw_joint is not None:
        pivot = (d.xanchor[jid(m, spec.yaw_joint)] - p0) @ R0
    else:
        pivot = np.zeros(3)
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {"pivot": [r(pivot[0]), r(pivot[1])], "footprint": [r(hi[0] - lo[0]), r(hi[1] - lo[1])],
            "centre": [r((hi[0] + lo[0]) / 2), r((hi[1] + lo[1]) / 2)], "height": r(hi[2] - max(lo[2], 0.0)),
            "groundClearance": r(max(lo[2], 0.0)), "mobile": spec.yaw_joint is not None, "collisionGeoms": sorted(used),
            **({"fixedRoot": True} if spec.fixed_root else {})}


def hand_box(m, spec: RobotSpec) -> dict:
    """The box, around the grasp site, of every collision geom that moves with the last arm joint (wrist flange, hand
    and fingers, the fingers fully open), with the tool pointing down at zero wrist angles: metres ahead of and
    behind the site along the arm's reach, to its left and right, and below and above it. A reach sweeps this box."""
    d = home_data(m, spec)
    for name in spec.finger_joints:
        j = jid(m, name)
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
            lo, hi = m.jnt_range[j]
            d.qpos[m.jnt_qposadr[j]] = hi if abs(hi) >= abs(lo) else lo
    mujoco.mj_forward(m, d)
    site = m.site(spec.tcp_site).id
    sp, sR = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
    to_base = np.array(spec.tool_down)
    hand = subtree(m, int(m.jnt_bodyid[jid(m, spec.arm_joints[-1])]))
    lo, hi, used = np.full(3, np.inf), np.full(3, -np.inf), []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in hand or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h + c
        world = corners @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        local = ((world - sp) @ sR) @ to_base.T
        lo, hi = np.minimum(lo, local.min(axis=0)), np.maximum(hi, local.max(axis=0))
        used.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}")
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {"ahead": r(hi[0]), "behind": r(-lo[0]), "left": r(hi[1]), "right": r(-lo[1]), "above": r(hi[2]),
            "below": r(-lo[2]), "frame": f"{spec.tcp_site}, tool down, zero wrist angles", "collisionGeoms": sorted(used)}


def arm_mount(m, d, spec: RobotSpec, pivot: list[float]) -> dict:
    p0, R0 = base_frame(m, d, spec)
    p = (d.xpos[m.body(spec.mount_body).id] - p0) @ R0
    return {"body": spec.mount_body, "p_in_base": [round(float(v), 4) for v in p],
            "tool_offset": round(float(p[0] - pivot[0]), 4), "lateral": round(float(p[1] - pivot[1]), 4)}


def home_tcp(m, d, spec: RobotSpec, mount: dict, pivot: list[float]) -> dict:
    """The grasp site at the home posture in planar-arm terms: reach ahead of the mount along the base heading,
    lift above the base frame origin (forward kinematics of ``spec.home``)."""
    p0, R0 = base_frame(m, d, spec)
    p = (d.site_xpos[m.site(spec.tcp_site).id] - p0) @ R0
    return {"reach": round(float(p[0] - pivot[0] - mount["tool_offset"]), 4), "lift": round(float(p[2]), 4),
            "joints": {n: spec.home[n] for n in spec.arm_joints if n in spec.home}}


def gripper_opening(m, spec: RobotSpec) -> float:
    """Full jaw opening: the sum of the prismatic finger joints' strokes, or ``spec.gripper_opening_m`` for
    non-prismatic linkage grippers."""
    if spec.gripper_opening_m is not None:
        return round(float(spec.gripper_opening_m), 4)
    total = 0.0
    for name in spec.finger_joints:
        j = jid(m, name)
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE:
            raise ValueError(f"finger joint {name} is not prismatic")
        total += float(m.jnt_range[j][1] - m.jnt_range[j][0])
    return round(total, 4)


def _rot(axis: str, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def cell_rotation(spec: RobotSpec, yaw: float, roll: float, pitch: float) -> np.ndarray:
    """Grasp-site rotation in the base frame at the wrist angles (the port's ``Rz(yaw) Rx(roll) tool_down``). ``pitch``
    tilts the tool forward with Steward's ``wrist_pitch`` sign (the tool tip moves toward +x, ``asin(m[2, 0]) = pitch``
    for ``m = R @ tool_down.T``), i.e. a rotation of ``-pitch`` about the base y axis."""
    return _rot("z", yaw) @ _rot("y", -pitch) @ _rot("x", roll) @ np.array(spec.tool_down)


# ---------------------------------------------------------------- IK worker
_W: dict = {}


def _init_worker(spec_dict: dict) -> None:
    spec = RobotSpec(**spec_dict)
    m = compile_model(spec.xml)
    d = home_data(m, spec)
    joints = ([spec.torso_joint] if spec.torso_joint else []) + spec.arm_joints
    ids = [jid(m, n) for n in joints]
    allowed = _contact_pairs(m, d)
    _W.update(spec=spec, m=m, d=d, home_qpos=d.qpos.copy(), qadr=[m.jnt_qposadr[j] for j in ids],
              dofs=[m.jnt_dofadr[j] for j in ids], rng=np.array([m.jnt_range[j] for j in ids]),
              site=m.site(spec.tcp_site).id, allowed=allowed, frame=base_frame(m, d, spec))


def _contact_pairs(m, d) -> set[tuple[int, int]]:
    mujoco.mj_forward(m, d)
    return {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in d.contact[:d.ncon]}


def _solve(target_p: np.ndarray, target_R: np.ndarray, seed: np.ndarray) -> np.ndarray | None:
    w = _W
    m, d, qadr, dofs, rng, site = w["m"], w["d"], w["qadr"], w["dofs"], w["rng"], w["site"]
    d.qpos[:] = w["home_qpos"]
    d.qpos[qadr] = np.clip(seed, rng[:, 0], rng[:, 1])
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    err = np.zeros(6)
    quat = np.zeros(4)
    for _ in range(IK_ITERS):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        err[:3] = target_p - d.site_xpos[site]
        dR = target_R @ d.site_xmat[site].reshape(3, 3).T
        mujoco.mju_mat2Quat(quat, dR.flatten())
        if quat[0] < 0:
            quat = -quat
        angle = 2.0 * math.acos(min(1.0, quat[0]))
        err[3:] = quat[1:] / max(np.linalg.norm(quat[1:]), 1e-12) * angle
        if np.linalg.norm(err[:3]) < POS_TOL * 0.5 and angle < ROT_TOL * 0.5:
            break
        mujoco.mj_jacSite(m, d, jacp, jacr, site)
        J = np.vstack([jacp, jacr])[:, dofs]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        dq *= min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))
        d.qpos[qadr] = np.clip(d.qpos[qadr] + dq, rng[:, 0], rng[:, 1])
    mujoco.mj_forward(m, d)  # FK re-check of the final posture, and its contacts
    pos_err = float(np.linalg.norm(target_p - d.site_xpos[site]))
    dR = target_R @ d.site_xmat[site].reshape(3, 3).T
    rot_err = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))
    if pos_err > POS_TOL or rot_err > ROT_TOL:
        return None
    for c in d.contact[:d.ncon]:
        if tuple(sorted((int(c.geom1), int(c.geom2)))) not in w["allowed"] and c.dist < 0:
            return None
    return d.qpos[qadr].copy()


def _target(cell: tuple[float, float, float, float, float], tool_offset: float, lateral: float,
            pivot: list[float]) -> tuple[np.ndarray, np.ndarray]:
    yaw, roll, pitch, reach, lift = cell
    p0, R0 = _W["frame"]
    local = np.array([pivot[0] + tool_offset + reach, pivot[1] + lateral, lift])
    return p0 + R0 @ local, R0 @ cell_rotation(_W["spec"], yaw, roll, pitch)


def _seeds(index: int, extra: list[np.ndarray]) -> list[np.ndarray]:
    rng = _W["rng"]
    home = np.array([_W["home_qpos"][a] for a in _W["qadr"]])
    gen = np.random.default_rng(index)
    return extra + [home] + [rng[:, 0] + gen.random(len(rng)) * (rng[:, 1] - rng[:, 0]) for _ in range(N_RANDOM_SEEDS)]


def _column(job: tuple) -> tuple[tuple[int, int, int, int], list[np.ndarray | None]]:
    """Every lift of one (yaw, roll, pitch, reach) column, bottom up, each cell seeded by the last solution."""
    key, angles, reach, lifts, geom, shoulder = job
    out: list[np.ndarray | None] = []
    last = None
    for k, lift in enumerate(lifts):
        if shoulder is not None and _beyond(shoulder, reach, lift):
            out.append(None)
            continue
        p, R = _target((*angles, reach, lift), *geom)
        q = None
        for seed in _seeds(hash_index(key, k), [last] if last is not None else []):
            q = _solve(p, R, seed)
            if q is not None:
                break
        out.append(q)
        if q is not None:
            last = q
    return key, out


def _retry(job: tuple) -> tuple[tuple, np.ndarray | None]:
    idx, cell, seeds, geom = job
    p, R = _target(cell, *geom)
    for seed in seeds:
        q = _solve(p, R, seed)
        if q is not None:
            return idx, q
    return idx, None


def hash_index(key: tuple, k: int) -> int:
    return int.from_bytes(hashlib.sha256(repr((key, k)).encode()).digest()[:8], "little")


def grid_axis(lo: float, hi: float, step: float) -> list[float]:
    lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
    return [round(lo + k * step, 6) for k in range(int(round((hi - lo) / step)) + 1)]


def solve_envelope(spec: RobotSpec, tool_offset: float, lateral: float, pivot: list[float],
                   lift_range: tuple[float, float], reach_range: tuple[float, float], workers: int,
                   step: float = GRID_STEP, shoulder: tuple | None = None) -> tuple[dict, np.ndarray, dict, dict]:
    """``(grid, bitmap, stats, solutions)``; ``solutions`` maps a reachable cell's index to its joint vector (torso
    first, then the arm joints)."""
    lifts, reaches = grid_axis(*lift_range, step), grid_axis(*reach_range, step)
    geom = (tool_offset, lateral, pivot)
    bitmap = np.zeros((len(YAWS), len(ROLLS), len(PITCHES), len(reaches), len(lifts)), dtype=bool)
    sol: dict[tuple[int, ...], np.ndarray] = {}
    jobs = [((a, b, c, r), (YAWS[a], ROLLS[b], PITCHES[c]), reaches[r], lifts, geom, shoulder)
            for a in range(len(YAWS)) for b in range(len(ROLLS)) for c in range(len(PITCHES)) for r in range(len(reaches))]
    spec_dict = spec.__dict__
    with multiprocessing.get_context("fork").Pool(workers, _init_worker, (spec_dict,)) as pool:
        for key, column in pool.imap(_column, jobs, chunksize=1):
            for k, q in enumerate(column):
                if q is not None:
                    bitmap[(*key, k)] = True
                    sol[(*key, k)] = q
        first = int(bitmap.sum())
        retried = 0
        for _round in range(3):  # cells next to reachable ones, seeded from the neighbours' solutions
            jobs, shape = [], bitmap.shape
            for idx in zip(*np.nonzero(~bitmap)):
                nbrs = []
                for axis in (3, 4):
                    for dlt in (-1, 1):
                        n = list(idx)
                        n[axis] += dlt
                        if 0 <= n[axis] < shape[axis] and tuple(n) in sol:
                            nbrs.append(sol[tuple(n)])
                a, b, c, r, k = idx
                if nbrs and not (shoulder is not None and _beyond(shoulder, reaches[r], lifts[k])):
                    jobs.append((tuple(idx), (YAWS[a], ROLLS[b], PITCHES[c], reaches[r], lifts[k]), nbrs, geom))
            found = 0
            for idx, q in pool.imap(_retry, jobs, chunksize=16):
                retried += 1
                if q is not None:
                    bitmap[idx] = True
                    sol[idx] = q
                    found += 1
            if not found:
                break
    grid = {"yaw": [round(v, 6) for v in YAWS], "roll": [round(v, 6) for v in ROLLS],
            "pitch": list(PITCHES), "lift": [lifts[0], lifts[-1], step], "reach": [reaches[0], reaches[-1], step]}
    stats = {"cells": int(bitmap.size), "reachable": int(bitmap.sum()), "first_pass": first, "retried": retried}
    return grid, bitmap, stats, sol


def columns_summary(grid: dict, bitmap: np.ndarray) -> list[list[float]]:
    """``[reach, lowest lift, highest lift]`` of the tool-down (yaw 0, roll 0, pitch 0) slice."""
    lifts = [grid["lift"][0] + k * grid["lift"][2] for k in range(bitmap.shape[4])]
    reaches = [grid["reach"][0] + k * grid["reach"][2] for k in range(bitmap.shape[3])]
    s = bitmap[grid["yaw"].index(0.0), grid["roll"].index(0.0), 0]
    out = []
    for r, row in enumerate(s):
        ks = np.nonzero(row)[0]
        if ks.size:
            out.append([round(reaches[r], 4), round(lifts[ks.min()], 4), round(lifts[ks.max()], 4)])
    return out


def kinematic_extent(spec: RobotSpec, tool_offset: float, pivot: list[float]) -> tuple:
    """Lift and reach intervals that bound the grasp site (grid bounds), and the shoulder test used to skip cells no
    posture reaches: ``(lift_range, reach_range, shoulder)`` where ``shoulder = (x, z_lo, z_hi, length)`` in pivot
    terms (reach, lift) is the first arm joint's anchor, swept by the torso, and the chain length beyond it."""
    m = compile_model(spec.xml)
    d = home_data(m, spec)
    p0, R0 = base_frame(m, d, spec)
    anchors = [(d.xanchor[jid(m, n)] - p0) @ R0 for n in spec.arm_joints]
    tcp = (d.site_xpos[m.site(spec.tcp_site).id] - p0) @ R0
    pts = anchors + [tcp]
    length = float(sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])))
    for n in spec.arm_joints:  # a slide's travel adds to the chain (bound, not exact)
        j = jid(m, n)
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
            length += float(np.abs(m.jnt_range[j]).max())
    rise = 0.0
    if spec.torso_joint:
        lo, hi = m.jnt_range[jid(m, spec.torso_joint)]
        home = spec.home.get(spec.torso_joint, 0.0)
        rise_lo, rise = float(lo - home), float(hi - home)
    else:
        rise_lo = 0.0
    sx, sz = float(anchors[0][0] - pivot[0] - tool_offset), float(anchors[0][2])
    shoulder = (sx, sz + rise_lo, sz + rise, length)
    return (0.0, sz + rise + length), (0.0, sx + length), shoulder


def _beyond(shoulder: tuple, reach: float, lift: float, lateral: float = 0.0) -> bool:
    sx, z_lo, z_hi, length = shoulder
    dz = 0.0 if z_lo <= lift <= z_hi else min(abs(lift - z_lo), abs(lift - z_hi))
    return math.hypot(reach - sx, dz) > length + 1e-6


# ---------------------------------------------------------------- profile
def _collision(m, g: int) -> bool:
    return not (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0)


def _box(lo: np.ndarray, hi: np.ndarray) -> dict:
    return {"min": [round(float(v), 4) for v in lo], "max": [round(float(v), 4) for v in hi]}


def standing_parts(m, d, spec: RobotSpec) -> list[dict]:
    """Every collision geom that moves with no arm joint (the base and what the torso carries: column, arm mount), as
    its bounding box in the base frame over the torso's whole range (a prismatic torso sweeps between its two ends)."""
    arm = moving_bodies(m, spec.arm_joints)
    torso = [] if spec.torso_joint is None else list(m.jnt_range[jid(m, spec.torso_joint)])
    p0, R0 = base_frame(m, d, spec)
    boxes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for q in torso or [None]:
        if q is not None:
            d.qpos[m.jnt_qposadr[jid(m, spec.torso_joint)]] = q
            mujoco.mj_forward(m, d)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in arm or not _collision(m, g):
                continue
            a, b = geom_box(m, d, g, p0, R0)
            lo, hi = boxes.get(g, (a, b))
            boxes[g] = (np.minimum(lo, a), np.maximum(hi, b))
    for name, q in spec.home.items():
        d.qpos[m.jnt_qposadr[jid(m, name)]] = q
    mujoco.mj_forward(m, d)
    return [{"geom": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}", **_box(*boxes[g])}
            for g in sorted(boxes)]


def travel_pose(m, spec: RobotSpec, base: dict, grid: dict, bitmap: np.ndarray, solutions: dict) -> dict | None:
    """The arm's travel (stow) pose: of the tool-down cells (wrist yaw 0, roll 0, pitch 0) whose solved posture keeps
    every collision geom of the arm and gripper, and the grasp site, inside the base footprint in plan, the one whose highest arm part is
    lowest (then the lower lift, then the shorter reach). Returns the cell, its posture and the arm's bounding box in
    the base frame, or None when no tool-down posture stays inside the footprint."""
    d = mujoco.MjData(m)
    joints = ([spec.torso_joint] if spec.torso_joint else []) + spec.arm_joints
    qadr = [m.jnt_qposadr[jid(m, n)] for n in joints]
    arm = moving_bodies(m, spec.arm_joints)
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm and _collision(m, g)]
    cx, cy = base["centre"]
    fx, fy = base["footprint"][0] / 2, base["footprint"][1] / 2
    lifts = [grid["lift"][0] + k * grid["lift"][2] for k in range(bitmap.shape[4])]
    reaches = [grid["reach"][0] + k * grid["reach"][2] for k in range(bitmap.shape[3])]
    a, b = grid["yaw"].index(0.0), grid["roll"].index(0.0)
    best = None
    for (ya, ro, pi, r, k), q in solutions.items():
        if (ya, ro, pi) != (a, b, 0):
            continue
        for name, v in spec.home.items():
            d.qpos[m.jnt_qposadr[jid(m, name)]] = v
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)
        p0, R0 = base_frame(m, d, spec)
        tcp = (d.site_xpos[m.site(spec.tcp_site).id] - p0) @ R0
        lo, hi = tcp.copy(), tcp.copy()
        for g in geoms:
            u, w = geom_box(m, d, g, p0, R0)
            lo, hi = np.minimum(lo, u), np.maximum(hi, w)
        if lo[0] < cx - fx or hi[0] > cx + fx or lo[1] < cy - fy or hi[1] > cy + fy:
            continue
        key = (round(float(hi[2]), 6), lifts[k], reaches[r])
        if best is None or key < best[0]:
            best = (key, r, k, q, lo, hi)
    if best is None:
        return None
    _, r, k, q, lo, hi = best
    return {"lift": round(lifts[k], 4), "reach": round(reaches[r], 4), "top_m": round(float(hi[2]), 4),
            "joints": {n: round(float(v), 6) for n, v in zip(joints, q)}, **_box(lo, hi),
            "rule": "tool-down cell whose arm stays inside the footprint in plan, lowest arm top"}


_JOINT_TYPES = ({int(mujoco.mjtJoint.mjJNT_HINGE): "revolute", int(mujoco.mjtJoint.mjJNT_SLIDE): "prismatic"}
                if mujoco else {})  # the SAPIEN and URDF loaders run without MuJoCo
MOUNT_TO_MJ = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # mount x forward; MuJoCo camera -z


def _quat(R: np.ndarray) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).flatten())
    return [round(float(v), 6) for v in q]


def body_links(m, spec: RobotSpec, pivot: list[float]) -> list[dict]:
    """Every body of the robot from ``base_body`` down, for the self-mask: its parent, its frame on the parent at the
    model's zero posture (the base body's on the pivot frame), the joints it moves on and the box of each visual geom
    (what a camera sees of it) in its own frame. Each joint must be one the port reports (torso, arm, fingers)."""
    root = m.body(spec.base_body).id
    reported = set(([spec.torso_joint] if spec.torso_joint else []) + spec.arm_joints + spec.finger_joints
                   + spec.passive_joints)
    r = lambda v: [round(float(x), 5) for x in v]  # noqa: E731
    out = []
    for b in sorted(subtree(m, root)):
        joints = []  # in MuJoCo's order: each moves the body's frame as left by the ones before it
        for j in range(int(m.body_jntadr[b]), int(m.body_jntadr[b]) + int(m.body_jntnum[b])) if b != root else ():
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if name not in reported or int(m.jnt_type[j]) not in _JOINT_TYPES:
                raise ValueError(f"body {m.body(b).name} moves on joint {name}, which the port does not report")
            joints.append({"name": name, "type": _JOINT_TYPES[int(m.jnt_type[j])], "axis": r(m.jnt_axis[j]),
                           "anchor": r(m.jnt_pos[j])})
        if b == root:
            origin = {"p": r([-pivot[0], -pivot[1], 0.0]), "q": [1.0, 0.0, 0.0, 0.0]}
        else:
            origin = {"p": r(m.body_pos[b]), "q": r(m.body_quat[b])}
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        visual = [g for g in geoms if not _collision(m, g)] or geoms
        boxes = []
        for g in visual:
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            boxes.append({"geom": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}",
                          "p": r(m.geom_pos[g] + Rg.reshape(3, 3) @ c), "q": r(m.geom_quat[g]), "size": r(2 * h)})
        out.append({"body": m.body(b).name, "parent": None if b == root else m.body(int(m.body_parentid[b])).name,
                    "origin": origin, "joints": joints, "boxes": boxes})
    return out


def hull_vertices(v: np.ndarray) -> list[list[float]]:
    """The vertices of the convex hull of ``v`` (N x 3), all of them: the hull MuJoCo collides is the full one,
    so the collision geometry is the model mesh's own hull (rounded to 1e-6 m)."""
    from scipy.spatial import ConvexHull

    v = np.asarray(v, dtype=float)
    return [[round(float(x), 6) for x in p] for p in v[ConvexHull(v).vertices]]


_GEOM_TYPES = {2: "sphere", 3: "capsule", 5: "cylinder", 6: "box"}  # mjtGeom ids kept as primitives; others -> box


def mjcf_collision(m, bodies: set[int]) -> dict[str, list[dict]]:
    """Each body's collision geoms (contype or conaffinity set), in the body frame, MuJoCo size convention (half
    sizes; sphere [r], capsule/cylinder [r, half-length]). A mesh becomes its convex hull (``vertices`` in the body
    frame); an ellipsoid the box of its bounding box in the geom frame (MuJoCo's own ``geom_aabb``)."""
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    out: dict[str, list[dict]] = {}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b not in bodies or not _collision(m, g):
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        typ = int(m.geom_type[g])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        if typ in _GEOM_TYPES:
            n = {2: 1, 3: 2, 5: 2, 6: 3}[typ]
            prim = {"geom": name, "type": _GEOM_TYPES[typ], "size": r(m.geom_size[g][:n]), "p": r(m.geom_pos[g]),
                    "q": r(m.geom_quat[g])}
        elif typ == 7:  # mesh: its convex hull (MuJoCo collides a mesh as its hull), vertices in the body frame
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            vb = v @ R.reshape(3, 3).T + m.geom_pos[g]
            prim = {"geom": name, "type": "convex", "vertices": hull_vertices(vb),
                    "from": "mesh " + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid) or str(mid))}
        else:
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            prim = {"geom": name, "type": "box", "size": r(h), "p": r(m.geom_pos[g] + R.reshape(3, 3) @ c),
                    "q": r(m.geom_quat[g]), "from": f"mjtGeom {typ} bounding box"}
        out.setdefault(m.body(b).name, []).append(prim)
    return out


def mjcf_self_mask(m, bodies: set[int]) -> dict[str, list[list[float]]]:
    """Each body's visual outline for the self mask: the convex hull, in the body frame, of the vertices of its
    visual-only geoms (no contype or conaffinity; meshes by their vertices, other types by the corners of MuJoCo's
    ``geom_aabb``). Bodies whose visual geoms are also their collision geoms are left out. The rendered robot is its
    visual geometry; collision geometry can be smaller (VLABench's fingers collide as fitted spheres)."""
    pts: dict[int, list[np.ndarray]] = {}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b not in bodies or _collision(m, g):
            continue
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R = R.reshape(3, 3)
        if int(m.geom_type[g]) == 7:
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
        else:
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h + c
        pts.setdefault(b, []).append(v @ R.T + m.geom_pos[g])
    return {m.body(b).name: hull_vertices(np.vstack(v)) for b, v in sorted(pts.items())}


def mjcf_kinematics(m, spec: RobotSpec, pivot: list[float]) -> dict:
    """The ``kinematics`` section of an MJCF robot: every joint of the robot's bodies (type, position limits as the
    model states them, reference ``qpos0``, coupling by joint equalities), the planar base joints when the base
    turns (their anchors are the pivot), the joint groups Steward plans with, the grasp site as the TCP, collision
    geometry and the body pairs the model excludes from contact (``<contact><exclude>``; MuJoCo also never collides a
    body with its parent). Velocity limits are not in the model (``null``)."""
    root = m.body(spec.base_body).id
    bodies = subtree(m, root)
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    joints = {}
    for j in range(m.njnt):
        b = int(m.jnt_bodyid[j])
        if b not in bodies or int(m.jnt_type[j]) not in _JOINT_TYPES:
            continue
        name = m.joint(j).name
        limited = bool(m.jnt_limited[j])
        joints[name] = {"type": _JOINT_TYPES[int(m.jnt_type[j])],
                        "limits": r(m.jnt_range[j]) if limited else None,
                        "limitKind": "bounded" if limited else ("continuous" if int(m.jnt_type[j]) == 3 else "unbounded"),
                        "ref": round(float(m.qpos0[m.jnt_qposadr[j]]), 9), "velocity": None}
    for e in range(m.neq):
        if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT) and m.eq_active0[e]:
            a, b = m.joint(int(m.eq_obj1id[e])).name, m.joint(int(m.eq_obj2id[e])).name
            if a in joints and b in joints:
                c = m.eq_data[e]
                joints[a]["mimic"] = {"joint": b, "polycoef": r(c[:5])}
    base = None
    planar = [m.joint(j).name for j in range(int(m.body_jntadr[root]), int(m.body_jntadr[root]) + int(m.body_jntnum[root]))]
    kinds = [(int(m.jnt_type[jid(m, n)]), tuple(np.round(m.jnt_axis[jid(m, n)], 6))) for n in planar]
    # a base that only turns (its yaw hinge, no planar slides) keeps that hinge as an ordinary joint of the model
    if spec.yaw_joint and any(k[0] == int(mujoco.mjtJoint.mjJNT_SLIDE) for k in kinds):
        x = next(n for n, k in zip(planar, kinds) if k == (int(mujoco.mjtJoint.mjJNT_SLIDE), (1.0, 0.0, 0.0)))
        y = next(n for n, k in zip(planar, kinds) if k == (int(mujoco.mjtJoint.mjJNT_SLIDE), (0.0, 1.0, 0.0)))
        if planar != [x, y, spec.yaw_joint] or kinds[2] != (int(mujoco.mjtJoint.mjJNT_HINGE), (0.0, 0.0, 1.0)):
            raise ValueError(f"base joints {planar} are not slide x, slide y, yaw z in that order")
        for n in planar:
            if np.abs(m.jnt_pos[jid(m, n)][:2] - np.asarray(pivot)).max() > 1e-6:
                raise ValueError(f"base joint {n} is not anchored at the pivot {pivot}")
            joints[n] = {"type": _JOINT_TYPES[int(m.jnt_type[jid(m, n)])], "limits": None,
                         "limitKind": "continuous" if n == spec.yaw_joint else "unbounded",
                         "ref": round(float(m.qpos0[m.jnt_qposadr[jid(m, n)]]), 9), "velocity": None}
        base = {"planar": {"x": x, "y": y, "yaw": spec.yaw_joint},
                "frame": f"the frame {spec.base_body} hangs in, moved to the pivot (the planar joints' anchor); "
                         "x, y slide along its axes, yaw turns about its z through the pivot"}
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, spec.tcp_site)
    if site < 0:
        raise KeyError(f"model has no site {spec.tcp_site!r}")
    tcp = {"tcp": {"link": m.body(int(m.site_bodyid[site])).name, "p": r(m.site_pos[site]), "q": r(m.site_quat[site]),
                   "source": f"site {spec.tcp_site}"}}
    group = ([spec.torso_joint] if spec.torso_joint else []) + list(spec.arm_joints)
    groups = {"arm": {"joints": group, "tcp": "tcp", "base": bool(base), "fingers": list(spec.finger_joints)}}
    exclude = []
    for k in range(m.nexclude):
        sig = int(m.exclude_signature[k])
        a, b = sig >> 16, sig & 0xFFFF  # MuJoCo: (body1 << 16) + body2
        if a in bodies and b in bodies:
            exclude.append([m.body(a).name, m.body(b).name])
    return {"frame": "base: the profile's base frame (pivot on the floor)", "joints": joints, "base": base,
            "groups": groups, "tcp": tcp, "home": dict(spec.home), "collision": mjcf_collision(m, bodies),
            "selfMask": mjcf_self_mask(m, bodies),
            "collisionExclude": {"pairs": sorted(exclude), "source": "model <contact><exclude>",
                                 "implicit": "a body never collides with its parent (MuJoCo filterparent)"}}


def camera_mounts(m, spec: RobotSpec, links: list[dict]) -> list[dict]:
    """The robot's cameras Steward uses (``spec.cameras``): the body each rides, its mount on that body (x forward,
    z up) and its vertical field of view, read from the compiled model."""
    bodies = {link["body"] for link in links}
    out = []
    for cam in spec.cameras:
        c = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam["model"])
        if c < 0:
            raise KeyError(f"model has no camera {cam['model']!r}")
        body = m.body(int(m.cam_bodyid[c])).name
        if body not in bodies:
            raise ValueError(f"camera {cam['model']} rides {body}, which is not a body of the robot")
        Rc = np.zeros(9)
        mujoco.mju_quat2Mat(Rc, m.cam_quat[c])
        out.append({"id": cam["id"], "model": cam["model"], "body": body,
                    "mount": {"p": [round(float(v), 5) for v in m.cam_pos[c]],
                              "q": _quat(Rc.reshape(3, 3) @ MOUNT_TO_MJ.T)},
                    "fovy": round(float(m.cam_fovy[c]), 4),
                    **{k: cam[k] for k in ("width", "height", "sizeSource") if k in cam}})
    return out


def build_profile(spec: RobotSpec, workers: int, gripper_probe: dict | None = None, step: float = GRID_STEP) -> dict:
    m = compile_model(spec.xml)
    d = home_data(m, spec)
    base = base_geometry(m, d, spec)
    links = body_links(m, spec, base["pivot"])
    mount = arm_mount(m, d, spec, base["pivot"])
    lift_range, reach_range, shoulder = kinematic_extent(spec, mount["tool_offset"], base["pivot"])
    grid, bitmap, stats, solutions = solve_envelope(spec, mount["tool_offset"], mount["lateral"], base["pivot"], lift_range,
                                         reach_range, workers, step, shoulder)
    composed = hashlib.sha256(spec.xml.encode()).hexdigest()
    joints = ([spec.torso_joint] if spec.torso_joint else []) + spec.arm_joints
    gripper = {
        "openingM": gripper_opening(m, spec),
        "openingSource": spec.gripper_opening_source or ("finger joint ranges " + ", ".join(spec.finger_joints)),
    }
    probe = None
    if gripper_probe:
        gripper.update(speedMps=gripper_probe["speedMps"], speedSource="probe")
        probe = {k: gripper_probe[k] for k in ("script", "sha256", "sim", "run") if k in gripper_probe}
    return {
        "id": spec.id, "display": spec.display,
        "generated": {"generator": "steward/tools/embodiment_from_model.py", "generator_version": GENERATOR_VERSION,
                      "sources": spec.sources, "package": spec.package, "composed_sha256": composed,
                      "mujoco": mujoco.__version__, "numpy": np.__version__,
                      "ik": {"pos_tol_m": POS_TOL, "rot_tol_rad": round(ROT_TOL, 6), "iters": IK_ITERS,
                             "random_seeds": N_RANDOM_SEEDS, **stats},
                      "gripper_probe": probe},
        "base": {**base, "frame": spec.base_body, "yaw_joint": spec.yaw_joint,
                 "standing": standing_parts(m, d, spec)},
        "torso": ({"joint": spec.torso_joint, "range_m": [round(float(v), 4) for v in m.jnt_range[jid(m, spec.torso_joint)]],
                   "home_m": spec.home.get(spec.torso_joint, 0.0)} if spec.torso_joint else None),
        "arms": [{"id": "arm", "model": "grid", "chain": spec.arm_joints,
                  "limits": {n: [round(float(v), 4) for v in m.jnt_range[jid(m, n)]] for n in joints},
                  "home": {n: spec.home[n] for n in joints if n in spec.home},
                  "mount": mount, "tcp": {"site": spec.tcp_site, "tool_down": spec.tool_down},
                  "tool_offset": mount["tool_offset"], "lateral": mount["lateral"],
                  **({"home_tcp": home_tcp(m, d, spec, mount, base["pivot"])} if spec.fixed_root else {}),
                  "lift_reference": f"grasp-site height above the {spec.base_body} origin",
                  "travel": travel_pose(m, spec, base, grid, bitmap, solutions),
                  "hand_box": hand_box(m, spec),
                  "envelope": {"grid": grid, "reachable": encode_envelope(bitmap),
                               "columns": columns_summary(grid, bitmap)}}],
        "gripper": gripper,
        "links": links,
        "cameras": camera_mounts(m, spec, links),
        "kinematics": mjcf_kinematics(m, spec, base["pivot"]),
    }


def write_profile(profile: dict, out_dir: Path, regenerate: bool) -> Path:
    out = Path(out_dir) / f"{profile['id']}.yaml"
    if out.exists():
        old = json.loads(out.read_text())
        old_src = {(s["path"], s["sha256"]) for s in old["generated"]["sources"]}
        new_src = {(s["path"], s["sha256"]) for s in profile["generated"]["sources"]}
        if old_src != new_src and not regenerate:
            raise SystemExit(f"{out}: its source digests differ from the files read now; pass --regenerate")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dump(profile), encoding="utf-8")
    return out


def dump(profile: dict) -> str:
    return json.dumps(profile, indent=1, sort_keys=False) + "\n"


# ---------------------------------------------------------------- RoboTwin aloha-agilex (URDF)
# RoboTwin loads the embodiment's URDF named in its config.yml with a fixed root at ``robot_pose``
# (envs/robot/robot.py). The profile is read from those two files and the collision meshes they name; nothing is
# compiled in another simulator. Arms are the subtrees that start at the link carrying a revolute joint (the mount);
# the base box is every other collision geom (the chassis); the pivot is the midpoint of the drive wheels (continuous
# joints on the chassis whose axes are horizontal).
RT_EMBODIMENT = "aloha-agilex"
RT_REACH = (-0.10, 0.80)  # m ahead of the mount: workspace grid bounds (the arm is ~0.6 m long)
RT_LIFT = (0.0, 1.60)  # m above the floor
RT_SEEDS = 3  # deterministic random seeds per cell besides zero and the column's last solution


def _rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    return _rot("z", y) @ _rot("y", p) @ _rot("x", r)


def _axis_rotation(axis: np.ndarray, a: float) -> np.ndarray:
    x, y, z = axis / np.linalg.norm(axis)
    c, s, t = math.cos(a), math.sin(a), 1 - math.cos(a)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def _floats(text: str | None, default: str) -> np.ndarray:
    return np.array([float(v) for v in (text or default).split()])


class Urdf:
    """Kinematic tree, joint limits and collision geometry of a URDF file."""

    def __init__(self, path: Path):
        import xml.etree.ElementTree as ET

        self.path = Path(path)
        root = ET.parse(self.path).getroot()
        self.links = {link.get("name"): link for link in root.findall("link")}
        self.joints: dict[str, dict] = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = _rpy_matrix(*_floats(o.get("rpy"), "0 0 0"))
                T[:3, 3] = _floats(o.get("xyz"), "0 0 0")
            a, lim = j.find("axis"), j.find("limit")
            self.joints[j.get("name")] = {
                "name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"),
                "child": j.find("child").get("link"), "T": T, "axis": _floats(a.get("xyz") if a is not None else None, "1 0 0"),
                "limits": ([float(lim.get("lower", 0)), float(lim.get("upper", 0))] if lim is not None else None)}
        self.by_child = {j["child"]: j for j in self.joints.values()}
        self.root = next(name for name in self.links if name not in self.by_child)

    def chain(self, link: str) -> list[dict]:
        out = []
        while link != self.root:
            j = self.by_child[link]
            out.append(j)
            link = j["parent"]
        return out[::-1]

    @staticmethod
    def motion(j: dict, q: float) -> np.ndarray:
        M = np.eye(4)
        if j["type"] in ("revolute", "continuous"):
            M[:3, :3] = _axis_rotation(j["axis"], q)
        elif j["type"] == "prismatic":
            M[:3, 3] = j["axis"] * q
        return M

    def link_T(self, link: str, q: dict | None = None) -> np.ndarray:
        T = np.eye(4)
        for j in self.chain(link):
            T = T @ j["T"] @ self.motion(j, (q or {}).get(j["name"], 0.0))
        return T

    def anchor_T(self, joint: str, q: dict | None = None) -> np.ndarray:
        """The joint's own frame (axis and anchor) at ``q``."""
        j = self.joints[joint]
        return self.link_T(j["parent"], q) @ j["T"]

    def subtree(self, link: str) -> set[str]:
        out, todo = set(), [link]
        while todo:
            name = todo.pop()
            out.add(name)
            todo += [j["child"] for j in self.joints.values() if j["parent"] == name]
        return out

    def mesh_path(self, filename: str) -> Path:
        return Path(os.path.normpath(self.path.parent / filename))


def read_stl(path: Path) -> np.ndarray:
    """Vertices of a binary or ASCII STL file."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        if len(data) == 84 + 50 * n:
            rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
            return rec["v"].reshape(-1, 3).astype(float)
    verts = [line.split()[1:4] for line in data.decode("ascii", "replace").splitlines() if line.strip().startswith("vertex")]
    return np.array(verts, dtype=float)


def collision_aabb(urdf: Urdf, link: str, T_link: np.ndarray, meshes: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """Axis-aligned boxes (min, max) of ``link``'s collision geoms with the link at ``T_link``."""
    out = []
    for col in urdf.links[link].findall("collision"):
        o = col.find("origin")
        T = np.eye(4)
        if o is not None:
            T[:3, :3] = _rpy_matrix(*_floats(o.get("rpy"), "0 0 0"))
            T[:3, 3] = _floats(o.get("xyz"), "0 0 0")
        T = T_link @ T
        g = col.find("geometry")[0]
        R, c = T[:3, :3], T[:3, 3]
        if g.tag == "box":
            h = np.abs(R) @ (_floats(g.get("size"), "0 0 0") / 2)
        elif g.tag == "cylinder":
            r, half, a = float(g.get("radius")), float(g.get("length")) / 2, R[:, 2]
            h = r * np.sqrt(np.clip(1 - a * a, 0, 1)) + half * np.abs(a)
        elif g.tag == "sphere":
            h = np.full(3, float(g.get("radius")))
        elif g.tag == "mesh":
            path = urdf.mesh_path(g.get("filename"))
            if path not in meshes:
                meshes[path] = read_stl(path)
            v = meshes[path] * _floats(g.get("scale"), "1 1 1") @ R.T + c
            out.append((v.min(axis=0), v.max(axis=0)))
            continue
        else:
            raise ValueError(f"{urdf.path}: collision geometry {g.tag} of {link} is not handled")
        out.append((c - h, c + h))
    return out


def read_dae(path: Path) -> np.ndarray:
    """Vertices of a COLLADA file in metres and in the file's root frame: every ``instance_geometry`` of the visual
    scene, moved by its nodes' ``matrix``/``translate``/``rotate``/``scale`` and scaled by the asset unit (Z_UP only)."""
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    up = root.find(f"{ns}asset/{ns}up_axis")
    if up is not None and up.text.strip() != "Z_UP":
        raise ValueError(f"{path}: up axis {up.text.strip()} is not handled")
    unit = root.find(f"{ns}asset/{ns}unit")
    scale = float(unit.get("meter", "1")) if unit is not None else 1.0
    geoms = {}
    for g in root.iter(f"{ns}geometry"):
        mesh = g.find(f"{ns}mesh")
        if mesh is None:
            continue
        sources = {src.get("id"): src for src in mesh.findall(f"{ns}source")}
        pos = mesh.find(f"{ns}vertices/{ns}input[@semantic='POSITION']")
        arr = sources[pos.get("source").lstrip("#")].find(f"{ns}float_array")
        geoms[g.get("id")] = np.array(arr.text.split(), dtype=float).reshape(-1, 3)

    def node_T(node) -> np.ndarray:
        T = np.eye(4)
        for el in node:
            tag = el.tag[len(ns):]
            v = np.array(el.text.split(), dtype=float) if el.text else None
            M = np.eye(4)
            if tag == "matrix":
                M = v.reshape(4, 4)
            elif tag == "translate":
                M[:3, 3] = v
            elif tag == "rotate":
                M[:3, :3] = _axis_rotation(v[:3] / np.linalg.norm(v[:3]), math.radians(v[3]))
            elif tag == "scale":
                M[:3, :3] = np.diag(v)
            else:
                continue
            T = T @ M
        return T

    out = []

    def walk(node, T) -> None:
        T = T @ node_T(node)
        for inst in node.findall(f"{ns}instance_geometry"):
            v = geoms[inst.get("url").lstrip("#")]
            out.append(v @ T[:3, :3].T + T[:3, 3])
        for child in node.findall(f"{ns}node"):
            walk(child, T)

    for scene in root.iter(f"{ns}visual_scene"):
        for node in scene.findall(f"{ns}node"):
            walk(node, np.eye(4))
    if not out:
        raise ValueError(f"{path}: no geometry in the visual scene")
    return np.concatenate(out) * scale


def visual_boxes(urdf: Urdf, link: str, meshes: dict) -> list[dict]:
    """One box per visual geom of ``link``: the axis-aligned bounds of its mesh in the link frame."""
    out = []
    for k, vis in enumerate(urdf.links[link].findall("visual")):
        o = vis.find("origin")
        T = np.eye(4)
        if o is not None:
            T[:3, :3] = _rpy_matrix(*_floats(o.get("rpy"), "0 0 0"))
            T[:3, 3] = _floats(o.get("xyz"), "0 0 0")
        g = vis.find("geometry")[0]
        if g.tag != "mesh":
            raise ValueError(f"{urdf.path}: visual geometry {g.tag} of {link} is not handled")
        path = urdf.mesh_path(g.get("filename"))
        if path not in meshes:
            meshes[path] = read_dae(path) if path.suffix.lower() == ".dae" else read_stl(path)
        v = meshes[path] * _floats(g.get("scale"), "1 1 1") @ T[:3, :3].T + T[:3, 3]
        lo, hi = v.min(axis=0), v.max(axis=0)
        out.append({"geom": f"{link}/visual{k}", "p": [round(float(x), 5) for x in (lo + hi) / 2],
                    "q": [1.0, 0.0, 0.0, 0.0], "size": [round(float(x), 5) for x in hi - lo]})
    return out


def urdf_links(urdf: Urdf, pivot: np.ndarray, floor: float, meshes: dict) -> list[dict]:
    """Every link of the robot for the self-mask, in the ``links`` form of :func:`body_links`: its parent, its frame on
    the parent at zero posture (the root's on the pivot frame at the floor), the joint it moves on (named as the robot
    reports it) and its visual boxes. A continuous joint is a revolute one without limits."""
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    kinds = {"revolute": "revolute", "continuous": "revolute", "prismatic": "prismatic"}
    order, todo = [], [urdf.root]
    while todo:
        name = todo.pop(0)
        order.append(name)
        todo += sorted(j["child"] for j in urdf.joints.values() if j["parent"] == name)
    out = []
    for name in order:
        j = urdf.by_child.get(name)
        if j is None:
            origin = {"p": r([-pivot[0], -pivot[1], floor]), "q": [1.0, 0.0, 0.0, 0.0]}
            joints = []
        else:
            origin = {"p": r(j["T"][:3, 3]), "q": r(_quat_of(j["T"][:3, :3]))}
            if j["type"] == "fixed":
                joints = []
            elif j["type"] in kinds:
                joints = [{"name": j["name"], "type": kinds[j["type"]], "axis": r(j["axis"]), "anchor": [0.0, 0.0, 0.0]}]
            else:
                raise ValueError(f"{urdf.path}: joint {j['name']} of type {j['type']} is not handled")
        out.append({"body": name, "parent": j["parent"] if j else None, "origin": origin, "joints": joints,
                    "boxes": visual_boxes(urdf, name, meshes)})
    return out


def _quat_of(R: np.ndarray) -> list[float]:
    """Unit quaternion (w, x, y, z), w >= 0, of rotation matrix ``R`` (numpy only: the URDF loaders run without
    MuJoCo)."""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s_ = math.sqrt(t + 1.0) * 2
        q = [0.25 * s_, (R[2, 1] - R[1, 2]) / s_, (R[0, 2] - R[2, 0]) / s_, (R[1, 0] - R[0, 1]) / s_]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s_ = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s_
        q[1 + i] = 0.25 * s_
        q[1 + j] = (R[j, i] + R[i, j]) / s_
        q[1 + k] = (R[k, i] + R[i, k]) / s_
    q = np.asarray(q) / np.linalg.norm(q)
    return [float(v) for v in (q if q[0] >= 0 else -q)]


RT_CAMERAS = {"head_camera": "head_camera"}  # RoboTwin's official static camera (envs/camera/camera.py: head_camera)
RT_WRIST_CAMERAS = {"left_camera": "left_camera", "right_camera": "right_camera"}  # official wrist cameras: their links
RT_TASK_CONFIG = "task_config/demo_clean.yml"  # the official task config naming the wrist camera type


def robotwin_cameras(cfg: dict, cam_cfg: dict, root_body: str, wrist_type: str | None = None,
                     urdf: "Urdf | None" = None) -> list[dict]:
    """RoboTwin's official cameras: the static head camera (``static_camera_list``), which stands fixed to the robot's
    root, its pose taken into the root frame (``robot_pose``) the way RoboTwin builds it from ``forward`` and ``left``
    (x forward, y left, z up); and, with ``wrist_type``, the wrist cameras, which RoboTwin poses at the URDF links of
    the same name every render (``Robot.left_camera`` / ``right_camera``; ``_update_render``). Image size and vertical
    field of view (degrees) come from the camera type."""
    rp = np.asarray(cfg["robot_pose"][0], float)  # x y z qw qx qy qz
    w, x, y, z = rp[3:7] / np.linalg.norm(rp[3:7])
    T_W_root = np.eye(4)
    T_W_root[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T_W_root[:3, 3] = rp[:3]
    statics = {c["name"]: (i, c) for i, c in enumerate(cfg["static_camera_list"])}
    out = []
    for cid, name in RT_CAMERAS.items():
        i, c = statics[name]
        f = np.asarray(c["forward"], float)
        f /= np.linalg.norm(f)
        left = np.asarray(c["left"], float)
        left -= f * (left @ f)
        left /= np.linalg.norm(left)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.stack([f, left, np.cross(f, left)], 1), c["position"]
        T = np.linalg.inv(T_W_root) @ T
        it = cam_cfg[c["type"]]
        out.append({"id": cid, "model": name, "key": f"static_camera_list[{i}]", "type": c["type"], "body": root_body,
                    "mount": {"p": [round(float(v), 5) for v in T[:3, 3]], "q": [round(v, 6) for v in _quat_of(T[:3, :3])]},
                    "fovy": float(it["fovy"]), "width": int(it["w"]), "height": int(it["h"])})
    if wrist_type:
        it = cam_cfg[wrist_type]
        for cid, link in RT_WRIST_CAMERAS.items():
            if urdf is not None and link not in urdf.links:
                raise ValueError(f"wrist camera link {link} is not in the URDF")
            out.append({"id": cid, "model": cid, "type": wrist_type, "body": link,
                        "mount": {"p": [0.0, 0.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0]},
                        "fovy": float(it["fovy"]), "width": int(it["w"]), "height": int(it["h"])})
    return out


SRDF_STRUCTURAL = ("Adjacent", "Default")  # disabled pairs that are model facts; "Never" is a sampling verdict


def srdf_disabled(path: Path) -> list[list[str]]:
    """The SRDF's disabled pairs whose reason is structural (adjacent links, in contact at the default posture).
    Pairs disabled as "Never" (MoveIt's sampling found no contact) stay checked: the simulator still collides them,
    e.g. when the arms cross."""
    import xml.etree.ElementTree as ET

    return sorted(sorted([d.get("link1"), d.get("link2")]) for d in ET.parse(path).getroot().findall("disable_collisions")
                  if d.get("reason") in SRDF_STRUCTURAL)


def urdf_collision(urdf: Urdf, meshes: dict) -> dict[str, list[dict]]:
    """Each link's collision geoms in the link frame: a mesh as its convex hull (``vertices``), other shapes as the
    link-frame bounding box (``collision_aabb``)."""
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    out: dict[str, list[dict]] = {}
    for link in urdf.links:
        cols = urdf.links[link].findall("collision")
        boxes = collision_aabb(urdf, link, np.eye(4), meshes)
        for k, col in enumerate(cols):
            g = col.find("geometry")[0]
            if g.tag == "mesh":
                o = col.find("origin")
                T = np.eye(4)
                if o is not None:
                    T[:3, :3] = _rpy_matrix(*_floats(o.get("rpy"), "0 0 0"))
                    T[:3, 3] = _floats(o.get("xyz"), "0 0 0")
                v = meshes[urdf.mesh_path(g.get("filename"))] * _floats(g.get("scale"), "1 1 1") @ T[:3, :3].T + T[:3, 3]
                out.setdefault(link, []).append({"geom": f"{link}/collision{k}", "type": "convex",
                                                 "vertices": hull_vertices(v), "from": g.get("filename")})
            else:
                lo, hi = boxes[k]
                out.setdefault(link, []).append({"geom": f"{link}/collision{k}", "type": "box", "size": r((hi - lo) / 2),
                                                 "p": r((hi + lo) / 2), "q": [1.0, 0.0, 0.0, 0.0], "from": g.tag})
    return out


def _sapien_joint_frames(urdf_path: Path, joints: list[str]) -> tuple[dict[str, np.ndarray], str]:
    """Each joint's frame in its child link as SAPIEN's URDF loader builds it (``pose_in_child``), with the version."""
    import sapien

    scene = sapien.Scene()
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    ent = loader.load(str(urdf_path))
    out = {}
    for n in joints:
        out[n] = np.asarray(ent.find_joint_by_name(n).get_pose_in_child().to_transformation_matrix(), dtype=float)
    return out, sapien.__version__


def robotwin_kinematics(model_root: Path, profile: dict | None = None) -> dict:
    """The ``kinematics`` section and official cameras of RoboTwin's aloha-agilex from its config.yml, URDF and SRDF:
    joints (URDF limits as stated; ``continuous`` joints unbounded), mimic fingers (config ``gripper_name``), one
    group per arm (``arm_joints_name``), RoboTwin's TCP and end-effector frames on ``move_group`` (rotation
    ``global_trans_matrix @ delta_matrix``, TCP ``gripper_bias`` along its x: ``Robot._trans_endpose``), collision
    boxes from the URDF's collision geoms and the SRDF's disabled pairs."""
    import yaml

    model_root = Path(model_root)
    edir = model_root / "assets" / "embodiments" / RT_EMBODIMENT
    cfg_path = edir / "config.yml"
    cfg = yaml.safe_load(cfg_path.read_text())
    urdf = Urdf(edir / cfg["urdf_path"])
    srdf_path = edir / cfg["srdf_path"]
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    joints = {}
    for j in urdf.joints.values():
        if j["type"] == "fixed":
            continue
        bounded = j["type"] in ("revolute", "prismatic") and j["limits"] is not None
        joints[j["name"]] = {"type": "prismatic" if j["type"] == "prismatic" else "revolute",
                             "limits": r(j["limits"]) if bounded else None,
                             "limitKind": "bounded" if bounded else "continuous", "ref": 0.0, "velocity": None}
    for side, grip in zip(("L", "R"), cfg["gripper_name"]):
        for n, mult, off in grip.get("mimic", []):
            joints[n]["mimic"] = {"joint": grip["base"], "multiplier": float(mult), "offset": float(off),
                                  "source": "config.yml gripper_name"}
    M = np.asarray(cfg["global_trans_matrix"], float) @ np.asarray(cfg["delta_matrix"], float)
    jframes, sapien_version = _sapien_joint_frames(urdf.path, cfg["ee_joints"])
    tcp, groups = {}, {}
    for side, names, ee, grip, eej in zip(("L", "R"), cfg["arm_joints_name"], cfg["move_group"], cfg["gripper_name"],
                                          cfg["ee_joints"]):
        if urdf.joints[names[-1]]["child"] != ee or urdf.joints[eej]["child"] != ee:
            raise ValueError(f"arm {side}: its last joint and ee joint {eej} must move the move group link {ee}")
        # RoboTwin's ee frame is the ee JOINT's global pose (child link pose x the joint's pose in the child, as
        # SAPIEN's URDF loader sets it), turned by M; the TCP adds gripper_bias along that frame's x
        J = jframes[eej]
        for kind, dis, how in (("tcp", float(cfg["gripper_bias"]), "is_endpose=True"),
                               ("ee", float(cfg["gripper_bias"]) - 0.12, "is_endpose=False")):
            R = J[:3, :3] @ M
            tcp[f"{kind}_{side}"] = {"link": ee, "p": r(J[:3, 3] + R @ [dis, 0.0, 0.0]), "q": r(_quat_of(R)),
                                     "source": f"Robot._trans_endpose({how}): joint {eej} frame (SAPIEN {sapien_version} "
                                               "URDF loader) @ global_trans_matrix @ delta_matrix, bias along x"}
        fingers = [grip["base"]] + [n for n, _m, _o in grip.get("mimic", [])]
        groups[side] = {"joints": list(names), "tcp": f"tcp_{side}", "base": False, "fingers": fingers}
    home = {}
    for names, hs in zip(cfg["arm_joints_name"], cfg.get("homestate") or []):
        home.update(dict(zip(names, (float(v) for v in hs))))
    meshes: dict = {}
    collision = urdf_collision(urdf, meshes)
    cam_path = model_root / "task_config" / "_camera_config.yml"
    task_path = model_root / RT_TASK_CONFIG
    wrist = yaml.safe_load(task_path.read_text())["camera"]["wrist_camera_type"]
    cameras = robotwin_cameras(cfg, yaml.safe_load(cam_path.read_text()), urdf.root, wrist, urdf)
    files = [(cfg_path, "embodiment-config"), (urdf.path, "urdf"), (cam_path, "camera-config")]
    added = [(srdf_path, "srdf"), (task_path, "task-config"), *[(mp, "collision-mesh") for mp in sorted(meshes)]]
    src = lambda pairs: [{"role": role, "path": os.path.relpath(f, model_root), "sha256": sha256(f)}  # noqa: E731
                         for f, role in pairs]
    kin = {"frame": "base: the profile's base frame (pivot on the floor)", "joints": joints, "base": None,
           "groups": groups, "tcp": tcp, "home": home, "collision": collision,
           "collisionExclude": {"pairs": srdf_disabled(srdf_path),
                                "source": f"SRDF {cfg['srdf_path']} (reasons {', '.join(SRDF_STRUCTURAL)})",
                                "implicit": "SAPIEN never collides a link with its parent"}}
    return {"kinematics": kin, "cameras": cameras, "sources": src(files), "addedSources": src(added)}


def _rt_flange_solve(job: tuple) -> tuple[int, list]:
    """Tool-down flange IK for every lift of one reach column (bottom up, each cell seeded by the last solution)."""
    r_index, x, y, lifts, chain, approach, seeds = job
    out, last = [], None
    for k, z in enumerate(lifts):
        q = None
        rng = np.random.default_rng(hash_index(("rt", r_index), k))
        tries = ([last] if last is not None else []) + seeds + [rng.uniform(-math.pi, math.pi, len(chain["joints"]))
                                                                 for _ in range(RT_SEEDS)]
        for seed in tries:
            q = _flange_ik(chain, approach, np.array([x, y, z]), np.asarray(seed, float))
            if q is not None:
                break
        out.append(None if q is None else [round(float(v), 6) for v in q])
        if q is not None:
            last = q
    return r_index, out


def _flange_fk(chain: dict, q: np.ndarray) -> tuple[np.ndarray, list]:
    T, frames = chain["T0"].copy(), []
    for (Tj, axis), a in zip(chain["joints"], q):
        T = T @ Tj
        frames.append((T[:3, 3].copy(), T[:3, :3] @ axis))
        T = T @ np.block([[_axis_rotation(axis, a), np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
    return T, frames


def _flange_ik(chain: dict, approach: np.ndarray, target: np.ndarray, q: np.ndarray) -> np.ndarray | None:
    """Damped least squares on position and approach axis (pointing down); the turn about it is free."""
    down = np.array([0.0, 0.0, -1.0])
    for _ in range(IK_ITERS):
        T, frames = _flange_fk(chain, q)
        a = T[:3, :3] @ approach
        e = np.concatenate([target - T[:3, 3], np.cross(a, down)])
        if np.linalg.norm(e[:3]) < POS_TOL * 0.5 and math.acos(max(-1.0, min(1.0, float(a @ down)))) < ROT_TOL * 0.5:
            break
        J = np.zeros((6, len(q)))
        for i, (o, w) in enumerate(frames):
            J[:3, i], J[3:, i] = np.cross(w, T[:3, 3] - o), w
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q = q + dq * min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))
    T, _ = _flange_fk(chain, q)
    a = T[:3, :3] @ approach
    if np.linalg.norm(target - T[:3, 3]) > POS_TOL or math.acos(max(-1.0, min(1.0, float(a @ down)))) > ROT_TOL:
        return None
    return (q + math.pi) % (2 * math.pi) - math.pi


def robotwin_aloha_agilex(model_root: Path, workers: int = 4) -> dict:
    """Profile of RoboTwin's aloha-agilex as RoboTwin loads it from ``model_root`` (the RoboTwin tree of the lane)."""
    import yaml

    model_root = Path(model_root)
    edir = model_root / "assets" / "embodiments" / RT_EMBODIMENT
    cfg_path = edir / "config.yml"
    cfg = yaml.safe_load(cfg_path.read_text())
    urdf = Urdf(edir / cfg["urdf_path"])
    loader = model_root / "envs" / "robot" / "robot.py"
    root_pose = [float(v) for v in cfg["robot_pose"][0]]  # x y z qw qx qy qz in the world, root fixed
    floor = root_pose[2]

    arm_roots = {j["parent"] for j in urdf.joints.values() if j["type"] == "revolute"}
    arm_links = set().union(*(urdf.subtree(link) for link in arm_roots))
    chassis = [name for name in urdf.links if name not in arm_links]
    meshes: dict = {}
    boxes, used = [], []
    for name in chassis:
        b = collision_aabb(urdf, name, urdf.link_T(name), meshes)
        boxes += b
        used += [name] * len(b)
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    fixed_to_root = {name for name in chassis if all(j["type"] == "fixed" for j in urdf.chain(name))}
    drive = sorted(j["name"] for j in urdf.joints.values() if j["type"] == "continuous" and j["parent"] in fixed_to_root
                   and abs((urdf.anchor_T(j["name"])[:3, :3] @ j["axis"])[2]) < 0.1)
    pivot = (np.mean([urdf.anchor_T(n)[:3, 3] for n in drive], axis=0) if drive else np.zeros(3))[:2]
    r4 = lambda v: round(float(v), 4)  # noqa: E731
    base = {"pivot": [0.0, 0.0], "pivot_in_root": [r4(pivot[0]), r4(pivot[1])], "drive_joints": drive,
            "footprint": [r4(hi[0] - lo[0]), r4(hi[1] - lo[1])],
            "centre": [r4((hi[0] + lo[0]) / 2 - pivot[0]), r4((hi[1] + lo[1]) / 2 - pivot[1])],
            "front": r4(hi[0] - pivot[0]), "height": r4(hi[2] + floor - max(lo[2] + floor, 0.0)),
            "groundClearance": r4(max(lo[2] + floor, 0.0)), "mobile": False, "frame": urdf.root,
            "root_pose_world": root_pose, "collisionLinks": sorted(set(used))}

    def in_pivot(T: np.ndarray) -> dict:
        R = T[:3, :3]
        p = T[:3, 3] - np.array([pivot[0], pivot[1], -floor])
        rpy = [math.atan2(R[2, 1], R[2, 2]), math.asin(max(-1.0, min(1.0, -R[2, 0]))), math.atan2(R[1, 0], R[0, 0])]
        return {"p": [r4(v) for v in p], "rpy": [round(float(v), 6) for v in rpy]}

    M = np.asarray(cfg["global_trans_matrix"], float) @ np.asarray(cfg["delta_matrix"], float)
    approach = M[:, 0]  # RoboTwin's end-effector frame is link6 turned by M; its x axis is the approach
    mounts, chains, limits, shoulders, grippers = {}, {}, {}, {}, {}
    for side, names, ee, grip in zip(("L", "R"), cfg["arm_joints_name"], cfg["move_group"], cfg["gripper_name"]):
        mount = urdf.joints[names[0]]["parent"]
        mounts[side] = {"link": mount, **in_pivot(urdf.link_T(mount))}
        chains[side] = names
        limits.update({n: urdf.joints[n]["limits"] for n in names})
        shoulders[side] = {"joint": names[1], "p": in_pivot(urdf.anchor_T(names[1]))["p"]}
        fingers = [(grip["base"], 1.0, 0.0)] + [(n, float(m), float(o)) for n, m, o in grip.get("mimic", [])]
        travel = [(urdf.joints[n]["limits"], m, o) for n, m, o in fingers]
        hi_cmd = float(cfg["gripper_scale"][1])
        grippers[side] = {"flange": ee, "fingers": [n for n, _m, _o in fingers],
                          "opening_cmd_m": r4(sum(min(max(hi_cmd * m + o, lim[0]), lim[1]) for lim, m, o in travel)),
                          "opening_range_m": r4(sum(lim[1] - lim[0] for lim, _m, _o in travel))}
    left = mounts["L"]
    # RoboTwin never moves the root (``robot_pose``): a fixed root. No joint between the root and an arm mount turns
    # about the vertical, so the arms' plane cannot turn either (a fixed heading).
    turning = [j["name"] for side in mounts for j in urdf.chain(mounts[side]["link"])
               if j["type"] in ("revolute", "continuous") and abs((urdf.anchor_T(j["name"])[:3, :3] @ j["axis"])[2]) > 0.9]
    base["fixedRoot"] = not base["mobile"]
    base["fixedHeading"] = base["fixedRoot"] and not turning
    # The grasp point at RoboTwin's home posture (``homestate`` of the left arm, all zeros when the config has none, as
    # RoboTwin's ``Robot`` reads it): RoboTwin's TCP (the flange plus ``gripper_bias`` along the approach axis) in
    # planar-arm terms, reach ahead of the left mount, lift above the floor.
    home_q = dict(zip(chains["L"], (float(v) for v in cfg.get("homestate", [[0.0] * len(chains["L"])])[0])))
    T_home = np.eye(4)
    T_home[:3, 3] = [-pivot[0], -pivot[1], floor]
    T_home = T_home @ urdf.link_T(cfg["move_group"][0], home_q)
    p_home = T_home[:3, 3] + T_home[:3, :3] @ approach * float(cfg["gripper_bias"])
    home_tcp = {"reach": r4(p_home[0] - left["p"][0]), "lift": r4(p_home[2]), "joints": home_q,
                "source": "homestate of the left arm, forward kinematics of the URDF"}

    # Tool-down workspace of the left arm's flange (fl_link6 origin, approach axis down, turn about it free) in the
    # vertical plane through the mount, ahead of the mount: the real arm's own kinematics, no collisions.
    names = chains["L"]
    T0 = np.eye(4)
    T0[:3, 3] = [-pivot[0], -pivot[1], floor]
    T0 = T0 @ urdf.link_T(urdf.joints[names[0]]["parent"])
    chain = {"T0": T0, "joints": [(urdf.joints[n]["T"], urdf.joints[n]["axis"]) for n in names]}
    if urdf.joints[names[-1]]["child"] != cfg["move_group"][0]:
        raise ValueError("the left chain does not end at the move group link")
    lifts, reaches = grid_axis(*RT_LIFT, GRID_STEP), grid_axis(*RT_REACH, GRID_STEP)
    seeds = [np.zeros(len(names))]
    jobs = [(i, left["p"][0] + r, left["p"][1], lifts, chain, approach, seeds) for i, r in enumerate(reaches)]
    bitmap = np.zeros((len(reaches), len(lifts)), dtype=bool)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for i, column in pool.imap(_rt_flange_solve, jobs):
            bitmap[i] = [q is not None for q in column]
    columns = []
    for i, row in enumerate(bitmap):
        ks = np.nonzero(row)[0]
        if ks.size:
            columns.append([reaches[i], lifts[ks.min()], lifts[ks.max()]])
    collision_meshes = sorted(meshes)
    visual_meshes: dict = {}
    links = urdf_links(urdf, pivot, floor, visual_meshes)
    cam_path = model_root / "task_config" / "_camera_config.yml"
    refreshed = robotwin_kinematics(model_root)
    cameras = refreshed["cameras"]
    files = [cfg_path, urdf.path, loader, cam_path, *collision_meshes, *sorted(visual_meshes)]
    roles = ["embodiment-config", "urdf", "loader", "camera-config", *["collision-mesh"] * len(collision_meshes),
             *["visual-mesh"] * len(visual_meshes)]
    # Paths are relative to --model-root (the lane's RoboTwin tree, as the lane resolves them); the digests pin the files.
    sources = [{"role": role, "path": os.path.relpath(f, model_root), "sha256": sha256(f)} for role, f in zip(roles, files)]
    sources += refreshed["addedSources"]
    return {
        "id": "robotwin-aloha-agilex", "display": "RoboTwin aloha-agilex (generated from RoboTwin's model)",
        "description": "RoboTwin's fixed-root aloha-agilex: its chassis box, both arm mounts where the URDF puts them, "
                       "driven as Steward's Piper pair",
        "generated": {"generator": "steward/tools/embodiment_from_model.py", "generator_version": GENERATOR_VERSION,
                      "sources": sources, "package": {"name": "RoboTwin", "root": "--model-root",
                                                      "embodiment": RT_EMBODIMENT},
                      "numpy": np.__version__, "yaml": yaml.__version__,
                      "ik": {"pos_tol_m": POS_TOL, "rot_tol_rad": round(ROT_TOL, 6), "iters": IK_ITERS,
                             "random_seeds": RT_SEEDS, "constraint": "flange position + approach axis down",
                             "cells": int(bitmap.size), "reachable": int(bitmap.sum())},
                      "gripper_probe": None},
        "base": base,
        "torso": None,
        "arms": [{"id": "arm", "model": "piper", "mounts": mounts, "chains": chains, "limits": limits,
                  "shoulders": shoulders, "tool_offset": left["p"][0], "lateral": left["p"][1], "home_tcp": home_tcp,
                  "flange": {"link": cfg["move_group"][0], "approach_in_link": [r4(v) for v in approach],
                             "grasp_bias_m": float(cfg["gripper_bias"])},
                  "envelope": {"point": "flange, approach axis down", "plane": "through the left mount, along x",
                               "grid": {"reach": [reaches[0], reaches[-1], GRID_STEP],
                                        "lift": [lifts[0], lifts[-1], GRID_STEP]},
                               "reachable": encode_envelope(bitmap), "columns": columns}}],
        "gripper": {"openingM": grippers["L"]["opening_cmd_m"],
                    "openingSource": "finger travel at RoboTwin's gripper_scale open command, within the joint ranges",
                    "arms": grippers},
        "links": links,
        "cameras": cameras,
        "kinematics": refreshed["kinematics"],
    }


PROFILE_BUILDERS["robotwin-aloha-agilex"] = robotwin_aloha_agilex


def piper_deploy(profile: dict) -> tuple[dict, dict]:
    """The deployment tip and the task heights of a Piper-pair profile (``steward.ego.generated_piper.deploy_tip`` and
    ``body_heights``), solved with Steward's Piper arm standing on the profile's mounts; needs Steward's ``src`` on
    PYTHONPATH."""
    from steward.assets.agilex_profile import load_agilex_profile
    from steward.ego.agilex import configured_arm
    from steward.ego.generated_piper import body_heights, deploy_tip, piper_body

    settings = load_agilex_profile()
    arm, _floors = configured_arm(piper_body(profile, settings), settings)
    template = Path(settings["template"])
    piper_model = {"path": os.path.join("steward", template.relative_to(template.parents[3]).as_posix()),
                   "sha256": sha256(template)}
    deploy = {**deploy_tip(profile, arm), "piper_model": piper_model}
    heights = body_heights({**profile, "arms": [{**profile["arms"][0], "deploy": deploy}, *profile["arms"][1:]]},
                           arm, float(settings["motion"]["retract_reach"]))
    return deploy, {**heights, "piper_model": piper_model}


def refresh_kinematics(robot: str, profile: dict, model_root: str | None) -> dict:
    """``{"kinematics", "cameras", "sources", "addedSources"}`` of ``robot`` read from its model files now, for
    ``--kinematics-only``: ``sources`` are the files the existing profile must already record, ``addedSources`` new
    files this section reads (they are appended to the profile's sources)."""
    if robot in LOADERS:
        spec = LOADERS[robot]()
        recorded = {x["path"] for x in profile["generated"]["sources"]}
        m = compile_model(spec.xml)
        links = body_links(m, spec, profile["base"]["pivot"])
        return {"kinematics": mjcf_kinematics(m, spec, profile["base"]["pivot"]),
                "cameras": camera_mounts(m, spec, links),
                "sources": [x for x in spec.sources if x["path"] in recorded],
                "addedSources": [x for x in spec.sources if x["path"] not in recorded]}
    if robot in PROFILE_BUILDERS:
        if not model_root:
            raise SystemExit(f"{robot} needs --model-root")
        return robotwin_kinematics(Path(model_root), profile)
    import importlib
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    return importlib.import_module(SAPIEN_ROBOTS[robot]).refresh_kinematics(sys.modules[__name__], profile)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("robot", choices=sorted({*LOADERS, *PROFILE_BUILDERS, *SAPIEN_ROBOTS}))
    ap.add_argument("--model-root", help="the benchmark tree the lane loads (robots built by PROFILE_BUILDERS)")
    ap.add_argument("--out", required=True, help="directory to write <id>.yaml into")
    ap.add_argument("--gripper-probe", help="JSON from the brain-free stroke probe (speedMps, script, sha256, sim, run)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--hand-box-only", action="store_true",
                    help="recompute only arms[0].hand_box of the existing profile (its sources must match)")
    ap.add_argument("--kinematics-only", action="store_true",
                    help="recompute only the kinematics and cameras sections of the existing profile from the model "
                         "files (every source it recorded must match the files read now)")
    args = ap.parse_args(argv)
    if args.kinematics_only:
        out = Path(args.out) / f"{args.robot}.yaml"
        profile = json.loads(out.read_text())
        fresh = refresh_kinematics(args.robot, profile, args.model_root)
        # digests, not paths: a loader may name the same file by a host path the profile stores package-relative
        recorded = {s["sha256"] for s in profile["generated"]["sources"]}
        stale = [s["path"] for s in fresh.pop("sources") if s["sha256"] not in recorded]
        if stale:
            raise SystemExit(f"{out}: {stale} differ from the files it records; regenerate it whole")
        profile["generated"]["sources"] += [s for s in fresh.pop("addedSources", []) if s["sha256"] not in recorded]
        profile["generated"]["kinematics_refresh"] = {"generator_version": GENERATOR_VERSION}
        profile["cameras"], profile["kinematics"] = fresh["cameras"], fresh["kinematics"]
        out.write_text(dump(profile), encoding="utf-8")
        print(out)
        return 0
    if args.hand_box_only:
        spec = LOADERS[args.robot]()
        out = Path(args.out) / f"{spec.id}.yaml"
        profile = json.loads(out.read_text())
        if {(s["path"], s["sha256"]) for s in profile["generated"]["sources"]} != \
                {(s["path"], s["sha256"]) for s in spec.sources}:
            raise SystemExit(f"{out}: its source digests differ from the files read now; regenerate it whole")
        arm = profile["arms"][0]
        box = hand_box(compile_model(spec.xml), spec)
        profile["arms"][0] = {**{k: v for k, v in arm.items() if k not in ("envelope", "hand_box")},
                              "hand_box": box, "envelope": arm["envelope"]}
        out.write_text(dump(profile), encoding="utf-8")
        print(out)
        return 0
    probe = json.loads(Path(args.gripper_probe).read_text()) if args.gripper_probe else None
    if args.robot in PROFILE_BUILDERS:
        if not args.model_root:
            ap.error(f"{args.robot} needs --model-root")
        profile = PROFILE_BUILDERS[args.robot](Path(args.model_root), args.workers)
        if profile["arms"][0].get("model") == "piper":
            profile["arms"][0]["deploy"], profile["arms"][0]["heights"] = piper_deploy(profile)
    elif args.robot in SAPIEN_ROBOTS:
        import importlib
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        profile = importlib.import_module(SAPIEN_ROBOTS[args.robot]).build_profile(sys.modules[__name__], GRID_STEP)
        if probe:
            profile["gripper"].update(speedMps=probe["speedMps"], speedSource="probe")
            profile["generated"]["gripper_probe"] = {k: probe[k] for k in ("script", "sha256", "sim", "run") if k in probe}
    else:
        profile = build_profile(LOADERS[args.robot](), args.workers, probe)
    print(write_profile(profile, Path(args.out), args.regenerate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
