"""SceneState → MuJoCo MJCF converter shared by WSim (World State) and ESim (Ego-State).

Only ``Est.value`` is read, so the same converter builds an exact world model or one sample of
an ego belief. Mapping:

* ``RigidTree.root``: ``fixed`` → body welded to the world; ``free`` → ``freejoint``;
  ``planar`` → slide-x, slide-y and hinge-z joints whose positions are absolute x, y and yaw.
* ``Link`` → ``body``; ``geometry.collision`` → colliding ``geom``; ``geometry.visual`` →
  non-colliding massless ``geom`` in group 1; ``geometry.observed`` is never simulated.
* ``Joint`` → ``hinge`` / ``slide`` / ``ball`` (``fixed`` welds the child body).
* ``Joint.actuator`` and ``RigidTree.rootActuator`` → ``position`` / ``velocity`` / ``motor``.
* Camera ``Sensor`` → ``camera``. A sensor mount frame looks along +x with +z up; the
  converter rotates it into MuJoCo's camera convention (looks along -z, +y up).

Deformable bodies are rejected: Phase 0 does not simulate them.
"""

from __future__ import annotations

from steward.assembly_profile import enabled as _assembly_enabled


import base64
import hashlib
import math
if _assembly_enabled():
    import os
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco

from steward.assets.open_meshes import fitted_plate, read_mesh
from steward.math3d import quat_from_matrix, quat_mul, yaw_from_quat
from steward.scene.finish import finish_kind, finish_png
from steward.scene.fasteners import active_welds, features, records, weld_pairs
from steward.scene.schema import Entity, RigidTree, SceneState

_MOUNT_TO_CAMERA = quat_from_matrix(np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
_JOINT_KIND = {"revolute": "hinge", "prismatic": "slide", "ball": "ball"}
_DEFAULT_AXIS = {"revolute": [0.0, 0.0, 1.0], "prismatic": [1.0, 0.0, 0.0]}


@dataclass
class EntityNames:
    """MuJoCo element names generated for one entity."""

    root_joints: list[str] = field(default_factory=list)
    bodies: dict[str, str] = field(default_factory=dict)
    joints: dict[str, str] = field(default_factory=dict)
    actuators: dict[str, str] = field(default_factory=dict)
    actuator_joints: dict[str, str] = field(default_factory=dict)
    cameras: dict[str, str] = field(default_factory=dict)
    collision_geoms: list[str] = field(default_factory=list)
    root_body: str | None = None
    ignored_extent_geoms: set[str] = field(default_factory=set)
    collision_colours: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class MjcfBuild:
    xml: str
    names: dict[str, EntityNames]
    initial_qpos: dict[str, list[float]]
    assets: dict[str, bytes] = field(default_factory=dict)
    """In-memory files the XML references (texture images and meshes)."""
    shadows: bool = False
    """Whether the renderer should cast the key light. Flat appearance leaves this off."""
    fastener_welds: dict[tuple[str, str], str] = field(default_factory=dict)

    initial_qvel: dict[str, list[float]] = field(default_factory=dict)
    initial_ctrl: dict[str, float] = field(default_factory=dict)
    initial_warmstart: dict[str, list[float]] = field(default_factory=dict)

    def compile(self) -> mujoco.MjModel:
        import mujoco

        model = mujoco.MjModel.from_xml_string(self.xml, self.assets or None)
        # Optional anti-creep: MuJoCo noslip solver iterations. Off by default (unchanged behaviour).
        if _assembly_enabled():
            import os as _os
            _n = int(_os.environ.get("STEWARD_NOSLIP", "0") or 0)
            if _n > 0:
                model.opt.noslip_iterations = _n
        else:
            import os
            noslip = int(os.environ.get("STEWARD_NOSLIP", "0") or 0)
            if noslip > 0:
                model.opt.noslip_iterations = noslip
        return model

    def apply_initial(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Set initial joint positions and hold position actuators at them."""
        import mujoco

        for name, values in self.initial_qpos.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            adr = model.jnt_qposadr[jid]
            data.qpos[adr : adr + len(values)] = values
        for names in self.names.values():
            for key, act_name in names.actuators.items():
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
                if model.actuator_biastype[aid] == mujoco.mjtBias.mjBIAS_AFFINE:
                    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, names.actuator_joints[key])
                    data.ctrl[aid] = data.qpos[model.jnt_qposadr[jid]]
        for name, values in self.initial_qvel.items():
            data.joint(name).qvel[:] = values
        for name, value in self.initial_ctrl.items():
            data.actuator(name).ctrl[0] = value
        mujoco.mj_forward(model, data)
        for name, values in self.initial_warmstart.items():
            adr = int(model.joint(name).dofadr[0])
            data.qacc_warmstart[adr:adr + len(values)] = values


def camera_xyaxes(pos: list[float], target: list[float]) -> str:
    """MJCF ``xyaxes`` for a camera at ``pos`` looking at ``target`` with world +z up."""
    fwd = np.asarray(target, float) - np.asarray(pos, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return " ".join(f"{v:.6f}" for v in [*right, *up])


def build_mjcf(
    scene: SceneState,
    *,
    timestep: float = 0.002,
    extra_cameras: list[dict] | None = None,
    offscreen: tuple[int, int] = (1280, 960),
    model_name: str = "steward",
    appearance: str = "flat",
    fasteners: bool = False,
) -> MjcfBuild:
    """Compile ``scene``. ``appearance`` ``flat`` is uniform colour and a fill light; ``textured``
    dresses listed asset colours with a procedural finish and a key light that casts shadows.
    ``fasteners`` reserves World-only welds; Ego never consumes World fastener records.
    XML construction requires no MuJoCo installation; compilation does."""
    if appearance not in ("flat", "textured"):
        raise ValueError(f"appearance must be 'flat' or 'textured', not {appearance!r}")
    root = ET.Element("mujoco", model=model_name)
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=f"{timestep}", integrator="implicitfast")
    visual = ET.SubElement(root, "visual")
    # MuJoCo renders nothing larger than the offscreen buffer: it grows to the largest camera in the scene.
    sizes = [(s["intrinsics"]["width"], s["intrinsics"]["height"]) for ent in scene.entities
             if isinstance(ent.body, RigidTree) for link in ent.rigid.links for s in link.sensors if "intrinsics" in s]
    offscreen = (max([offscreen[0], *(w for w, _h in sizes)]), max([offscreen[1], *(h for _w, h in sizes)]))
    ET.SubElement(visual, "global", offwidth=str(offscreen[0]), offheight=str(offscreen[1]))
    world = ET.SubElement(root, "worldbody")
    if appearance == "textured":
        # Ambient stays high so the key light's shadow is a shade, not a black wedge that splits a
        # surface into a region the segmenter no longer names. The counter face stays as bright as
        # the flat render; the wall finish is what separates them.
        ET.SubElement(visual, "headlight", ambient="0.72 0.72 0.72", diffuse="0.40 0.40 0.40")
        ET.SubElement(world, "light", name="sun", directional="true", castshadow="true", pos="0 0 5",
                      dir="0.45 0.28 -1", diffuse="0.58 0.55 0.48")
        ET.SubElement(world, "light", name="fill", directional="true", castshadow="false", pos="0 0 3",
                      dir="-0.55 -0.2 -1", diffuse="0.36 0.38 0.42")
    else:
        ET.SubElement(visual, "headlight", ambient="0.35 0.35 0.35", diffuse="0.5 0.5 0.5")
        ET.SubElement(world, "light", name="sun", directional="true", pos="0 0 6", dir="0.3 0.2 -1",
                      diffuse="0.6 0.6 0.6")
    for cam in extra_cameras or []:
        ET.SubElement(
            world, "camera", name=cam["name"], pos=_fmt(cam["pos"]), xyaxes=camera_xyaxes(cam["pos"], cam["target"]),
            fovy=f"{cam.get('fovy', 60)}",
        )
    actuators = ET.SubElement(root, "actuator")
    textures = _Textures(ET.Element("asset"))
    names: dict[str, EntityNames] = {}
    initial: dict[str, list[float]] = {}
    equalities = ET.SubElement(root, "equality")
    for ent in scene.entities:
        if not isinstance(ent.body, RigidTree):
            raise NotImplementedError(f"entity {ent.id}: deformable bodies are not simulated in Phase 0")
        names[ent.id] = _emit_entity(world, actuators, ent, initial, textures, appearance)
        for coupling in ent.body.couplings:
            ET.SubElement(equalities, "joint", joint1=names[ent.id].joints[coupling["joint1"]],
                          joint2=names[ent.id].joints[coupling["joint2"]],
                          polycoef=_fmt([coupling["offset"], coupling["multiplier"], 0, 0, 0]))
    fastener_welds = {}
    if fasteners and scene.mode == "world":
        active = active_welds(scene)
        pairs = weld_pairs(features(scene))
        if pairs:
            for i, pair in enumerate(pairs):
                a, b = pair
                name = f"fastener-{i}"
                fastener_welds[pair] = name
                rel = active.get(pair, {"p": [0, 0, 0], "q": [1, 0, 0, 0]})
                ET.SubElement(equalities, "weld", name=name,
                              body1=next(iter(names[a].bodies.values())),
                              body2=next(iter(names[b].bodies.values())),
                              active="true" if pair in active else "false",
                              relpose=_fmt([*rel["p"], *rel["q"]]), solref="0.004 1",
                              solimp="0.99 0.999 0.001", torquescale="0.1")
        # The solid marker has no bore: embedded screws retain mass, not collision.
        for screw in records(scene):
            bodies = set(names[screw].bodies.values())
            for body in world.iter("body"):
                if body.get("name") in bodies:
                    for geom in body.findall("geom"):
                        geom.set("contype", "0")
                        geom.set("conaffinity", "0")
    if not len(equalities):
        root.remove(equalities)
    if len(actuators) == 0:
        root.remove(actuators)
    if len(textures.element):
        root.insert(list(root).index(world), textures.element)
    ET.indent(root)
    return MjcfBuild(xml=ET.tostring(root, encoding="unicode"), names=names, initial_qpos=initial,
                     assets=textures.files, shadows=appearance == "textured", fastener_welds=fastener_welds)


@dataclass
class _Textures:
    """Cube textures for boxes with a top-face image: the image on +z, a plain colour elsewhere.
    Identical images and colours share one file. Referenced meshes are embedded in the build."""

    element: ET.Element
    files: dict[str, bytes] = field(default_factory=dict)
    materials: dict[tuple, str] = field(default_factory=dict)
    meshes: dict[tuple, str] = field(default_factory=dict)

    def mesh(self, ref: str, scale: list[float] | None = None) -> str:
        """Load a local mesh once per compilation, retaining its bytes in the build.

        ``scale`` is the MuJoCo mesh asset scale (applied when the mesh is loaded). The cache
        key includes scale so the same file can appear at two sizes in one model. Unscaled
        meshes keep a content-only digest so existing names stay stable.
        """
        key = (ref, None if scale is None else tuple(float(s) for s in scale))
        if key not in self.meshes:
            path = Path(ref)
            content = read_mesh(path)
            digest = hashlib.sha256(content).hexdigest() if scale is None else hashlib.sha256(
                content + repr(key[1]).encode()).hexdigest()
            name = "mesh-" + digest + "-" + path.suffix.lstrip(".")
            filename = name + path.suffix
            if filename not in self.files:
                self.files[filename] = content
                attrs = {"name": name, "file": filename}
                if scale is not None:
                    attrs["scale"] = _fmt(scale)
                ET.SubElement(self.element, "mesh", **attrs)
            self.meshes[key] = name
        return self.meshes[key]

    def texture_2d(self, path: str) -> str:
        """Register a 2D image as a MuJoCo material for UV-mapped mesh geoms; return its name."""
        content = Path(path).read_bytes()
        digest = hashlib.sha256(content).hexdigest()[:16]
        key = ("tex2d", digest)
        if key in self.materials:
            return self.materials[key]
        suffix = Path(path).suffix.lower() or ".png"
        filename = f"tex2d-{digest}{suffix}"
        self.files[filename] = content
        name = f"m{len(self.materials)}"
        ET.SubElement(self.element, "texture", name=name, type="2d", file=filename)
        # Scanned UV atlases must not be remapped as if the texture were uniform.
        ET.SubElement(self.element, "material", name=name, texture=name, texuniform="false",
                      rgba="1 1 1 1")
        self.materials[key] = name
        return name

    def finish(self, rgba: list[float]) -> str | None:
        """Material name for a procedural finish of ``rgba``, or ``None`` when it stays flat."""
        kind = finish_kind(rgba)
        if kind is None:
            return None
        colour = tuple(round(float(c), 4) for c in rgba[:3])
        key = (f"finish-{kind}", colour)
        if key in self.materials:
            return self.materials[key]
        name = f"m{len(self.materials)}"
        filename = f"{name}.png"
        self.files[filename] = finish_png(kind, rgba)
        ET.SubElement(self.element, "texture", name=name, type="cube", fileup=filename, filedown=filename,
                      fileleft=filename, fileright=filename, filefront=filename, fileback=filename)
        ET.SubElement(self.element, "material", name=name, texture=name, rgba="1 1 1 1", specular="0.06",
                      shininess="0.15")
        self.materials[key] = name
        return name

    def material(self, png_b64: str, rgba: list[float]) -> str:
        colour = tuple(round(float(c), 4) for c in rgba[:3])
        key = (hashlib.sha1(png_b64.encode()).hexdigest()[:16], colour)
        if key in self.materials:
            return self.materials[key]
        top = f"tex-{key[0]}.png"
        image = self.files.setdefault(top, base64.b64decode(png_b64))
        width, height = struct.unpack(">II", image[16:24])  # PNG IHDR: every cube face has the image's size
        side = f"side-{width}x{height}-" + "".join(f"{int(c * 255):02x}" for c in colour) + ".png"
        if side not in self.files:
            self.files[side] = _solid_png(colour, width, height)
        name = f"m{len(self.materials)}"
        ET.SubElement(self.element, "texture", name=name, type="cube", fileup=side, filedown=side, fileleft=side,
                      fileright=side, filefront=top, fileback=side)
        ET.SubElement(self.element, "material", name=name, texture=name, rgba="1 1 1 1")
        self.materials[key] = name
        return name

def _solid_png(colour: tuple[float, ...], width: int, height: int) -> bytes:
    """A PNG of one RGB colour."""
    raw = b"".join(b"\x00" + bytes(int(c * 255) for c in colour) * width for _ in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _emit_entity(world: ET.Element, actuators: ET.Element, ent: Entity, initial: dict,
                 textures: _Textures, appearance: str) -> EntityNames:
    tree = ent.rigid
    names = EntityNames()
    pose = ent.pose.value
    root_type = tree.root.value
    root_link = tree.links[0]
    body_name = f"{ent.id}/{root_link.id}"
    if root_type == "planar":
        body = ET.SubElement(world, "body", name=body_name, pos=_fmt([0.0, 0.0, pose["p"][2]]))
        root_axes = [("root_x", "slide", "1 0 0"), ("root_y", "slide", "0 1 0"), ("root_yaw", "hinge", "0 0 1")]
        values = [pose["p"][0], pose["p"][1], yaw_from_quat(pose["q"])]
        gains = (tree.root_actuator or {}).get("gains", {})
        for i, (key, kind, axis) in enumerate(root_axes):
            jname = f"{ent.id}::{key}"
            attrs = {"name": jname, "type": kind, "axis": axis}
            if "damping" in gains:
                attrs["damping"] = f"{gains['damping'][i]}"
            ET.SubElement(body, "joint", **attrs)
            names.root_joints.append(jname)
            initial[jname] = [values[i]]
            if tree.root_actuator is not None:
                act = {**tree.root_actuator, "gains": {"kp": gains.get("kp", [0, 0, 0])[i]}}
                limits = tree.root_actuator.get("limits", {})
                if "effort" in limits:
                    act["limits"] = {"effort": limits["effort"][i]}
                names.actuators[key] = _emit_actuator(actuators, f"{ent.id}::{key}", jname, act, None)
                names.actuator_joints[key] = jname
    else:
        body = ET.SubElement(world, "body", name=body_name, pos=_fmt(pose["p"]), quat=_fmt(pose["q"]))
        if root_type == "free":
            jname = f"{ent.id}::root"
            ET.SubElement(body, "freejoint", name=jname)
            names.root_joints.append(jname)
    names.bodies[root_link.id] = body_name
    covered = appearance == "textured" and _entity_has_mesh(ent)
    _emit_link(body, ent, root_link.id, names, textures, appearance, covered)
    _emit_children(body, actuators, ent, root_link.id, names, initial, textures, appearance, covered)
    return names


def _entity_has_mesh(ent: Entity) -> bool:
    for link in ent.rigid.links:
        for geom in link.geometry.get("visual", []):
            if geom.get("kind") == "mesh":
                return True
    return False


def _emit_children(parent_el: ET.Element, actuators: ET.Element, ent: Entity, parent_id: str, names: EntityNames,
                   initial: dict, textures: _Textures, appearance: str, covered: bool) -> None:
    tree = ent.rigid
    for joint in tree.joints:
        if joint.parent != parent_id:
            continue
        origin = joint.origin.value
        body_name = f"{ent.id}/{joint.child}"
        body = ET.SubElement(parent_el, "body", name=body_name, pos=_fmt(origin["p"]), quat=_fmt(origin["q"]))
        names.bodies[joint.child] = body_name
        jtype = joint.type.value
        if jtype != "fixed":
            jname = f"{ent.id}::{joint.id}"
            attrs = {"name": jname, "type": _JOINT_KIND[jtype]}
            if joint.anchor is not None:
                attrs["pos"] = _fmt(joint.anchor.value)
            if jtype != "ball":
                attrs["axis"] = _fmt(joint.axis.value if joint.axis else _DEFAULT_AXIS[jtype])
            if joint.limits is not None:
                attrs["range"] = _fmt([joint.limits.value["lo"], joint.limits.value["hi"]])
            dyn = joint.dynamics.value if joint.dynamics else {}
            for key, attr in (("damping", "damping"), ("friction", "frictionloss"), ("stiffness", "stiffness"),
                              ("springRef", "springref")):
                if key in dyn:
                    attrs[attr] = f"{dyn[key]}"
            if joint.actuator and "armature" in joint.actuator.get("gains", {}):
                attrs["armature"] = f"{joint.actuator['gains']['armature']}"
            ET.SubElement(body, "joint", **attrs)
            names.joints[joint.id] = jname
            q0 = list(joint.q.value)
            if q0:
                initial[jname] = q0
            if joint.actuator is not None:
                lim = joint.limits.value if joint.limits else None
                names.actuators[joint.id] = _emit_actuator(actuators, jname, jname, joint.actuator, lim)
                names.actuator_joints[joint.id] = jname
        _emit_link(body, ent, joint.child, names, textures, appearance, covered)
        _emit_children(body, actuators, ent, joint.child, names, initial, textures, appearance, covered)


def _emit_actuator(actuators: ET.Element, name: str, joint: str, act: dict, limits: dict | None) -> str:
    kind = act["kind"]
    gains = act.get("gains", {})
    effort = act.get("limits", {}).get("effort")
    attrs = {"name": name, "joint": joint}
    if kind == "position":
        attrs["kp"] = f"{gains.get('kp', 100.0)}"
        if "kv" in gains:
            attrs["kv"] = str(gains["kv"])
        if limits is not None:
            attrs["ctrlrange"] = _fmt([limits["lo"], limits["hi"]])
        if effort is not None:
            attrs["forcerange"] = _fmt([-effort, effort])
        ET.SubElement(actuators, "position", **attrs)
    elif kind == "velocity":
        attrs["kv"] = f"{gains.get('kv', 10.0)}"
        if effort is not None:
            attrs["forcerange"] = _fmt([-effort, effort])
        ET.SubElement(actuators, "velocity", **attrs)
    elif kind == "torque":
        attrs["gear"] = f"{act.get('gear', 1.0)}"
        if effort is not None:
            attrs["ctrlrange"] = _fmt([-effort, effort])
        ET.SubElement(actuators, "motor", **attrs)
    else:
        raise ValueError(f"unknown actuator kind {kind!r}")
    return name


def _emit_link(body: ET.Element, ent: Entity, link_id: str, names: EntityNames, textures: _Textures,
               appearance: str, covered: bool = False) -> None:
    link = ent.rigid.link(link_id)
    material = link.material.value if link.material else {}
    collision = link.geometry.get("collision", [])
    # Imported MJCF meshes have no ``when`` and stay visible in both appearances.
    raw_visual = [g for g in link.geometry.get("visual", []) if g.get("when") in (None, appearance)]
    if appearance == "textured":
        meshes = [g for g in raw_visual if g.get("kind") == "mesh"]
        # A scanned body covers a part that has no picture of its own, such as the second scissor
        # blade. A drawer that brings its own front mesh and interior boxes is drawn: the boxes are
        # marked ``when="textured"`` so the flat picture stays the collision primitives.
        if meshes:
            visual = meshes + [g for g in raw_visual if g.get("kind") != "mesh"]
        elif covered:
            visual = []
        else:
            visual = raw_visual
    else:
        visual = raw_visual
    mass = link.inertial.value.get("mass") if link.inertial else None
    inertia = link.inertial.value if link.inertial else {}
    explicit_inertia = "diagonal" in inertia
    if explicit_inertia:
        at = inertia["pose"]
        ET.SubElement(body, "inertial", pos=_fmt(at["p"]), quat=_fmt(at["q"]),
                      mass=str(mass), diaginertia=_fmt(inertia["diagonal"]))
    volumes = [_volume(g) for g in collision] if not explicit_inertia else [0.0] * len(collision)
    total_volume = sum(volumes) or 1.0
    body_name = body.get("name")
    # Textured mode draws open meshes but keeps the fitted primitives for contact. A scanned
    # distance field made the kitchen tens of times slower.
    for k, g in enumerate(collision):
        attrs = _geom_attrs(g, textures, appearance)
        attrs["name"] = f"{body_name}::c{k}"
        if "friction" in material:
            attrs["friction"] = f"{material['friction']} 0.005 0.0001"
        if "contactTime" in material:
            # Stiffer contact (MuJoCo solref time constant): carried contents follow a moving container.
            attrs["solref"] = f"{max(float(material['contactTime']), 0.004)} 1"
        if explicit_inertia:
            attrs["mass"] = "0"
        elif mass is not None:
            attrs["mass"] = f"{mass * volumes[k] / total_volume}"
        elif "density" in material:
            attrs["density"] = f"{material['density']}"
        if "rgba" not in attrs:
            if "rgba" in g and "texture" not in g:
                # An RGB finish uses a neutral material tint. Ideal detections need the original colour.
                names.collision_colours[attrs["name"]] = g["rgba"]
            attrs["rgba"] = "0.6 0.6 0.6 1" if visual else "0.7 0.7 0.7 1"
        if visual or covered:
            attrs["group"] = "3"
        ET.SubElement(body, "geom", **attrs)
        names.collision_geoms.append(attrs["name"])
    for k, g in enumerate(visual):
        if link.name == "plate" and g["kind"] == "mesh" and len(collision) == 1 and collision[0].get("shape") == "cylinder":
            g = fitted_plate(g, collision[0]["size"][1])
        attrs = _geom_attrs(g, textures, appearance)
        attrs.update(name=f"{body_name}::v{k}", contype="0", conaffinity="0", group="1", density="0")
        if collision and g.get("when") == "textured":
            # Fitted scans can protrude beyond the physical contact and task measurement surface.
            names.ignored_extent_geoms.add(attrs["name"])
        ET.SubElement(body, "geom", **attrs)
    if _assembly_enabled():
        if finger_visual_enabled() and _is_fixed_jaw_gripper(ent, link_id):
            # Observer-only moving copies of the fixed jaw boxes (STEWARD_FINGER_VISUAL=1). They are
            # massless, never collide and sit in the hidden group, so physics and every robot camera
            # are unchanged; WorldSim swaps them in for free-camera (observer) renders only.
            for k, g in enumerate(visual):
                if _is_jaw_box(g):
                    attrs = _geom_attrs(g, textures, appearance)
                    attrs.update(name=f"{body_name}::{FINGER_DISPLAY_TAG}{k}", contype="0", conaffinity="0",
                                 group=str(FINGER_DISPLAY_GROUP), density="0")
                    ET.SubElement(body, "geom", **attrs)
    if not collision and mass is not None and not explicit_inertia:
        inertia = max(mass * 0.005, 1e-5)
        ET.SubElement(body, "inertial", pos="0 0 0", mass=f"{mass}", diaginertia=_fmt([inertia] * 3))
    for sensor in link.sensors:
        if sensor.get("kind") in ("rgb", "depth", "rgbd"):
            mount = sensor["mount"]
            cam_name = f"{ent.id}::{sensor['id']}"
            fovy = sensor.get("intrinsics", {}).get("fovy", 60.0)
            ET.SubElement(body, "camera", name=cam_name, pos=_fmt(mount["p"]),
                          quat=_fmt(quat_mul(mount["q"], _MOUNT_TO_CAMERA)), fovy=f"{fovy}")
            names.cameras[sensor["id"]] = cam_name


if _assembly_enabled():
    FINGER_DISPLAY_TAG = "fd"   # geom name "<body>::fd<k>" pairs with the fixed visual "<body>::v<k>"
    FINGER_DISPLAY_GROUP = 4    # same as world.sim.HIDDEN_GROUP: not drawn by default visualisation options


    def finger_visual_enabled() -> bool:
        """World-side display switch; default off (the model is then byte-identical to before)."""
        return os.environ.get("STEWARD_FINGER_VISUAL", "0") == "1"


    def _is_jaw_box(g: dict) -> bool:
        """A jaw part of a fixed-finger gripper: a box off the link's y = 0 plane."""
        return (g.get("kind") == "primitive" and g.get("shape") == "box" and len(g.get("size", [])) == 3
                and abs((g.get("pose") or {}).get("p", [0, 0, 0])[1]) > 1e-9)


    def _is_fixed_jaw_gripper(ent: Entity, link_id: str) -> bool:
        """A robot's grasp-point link without finger joints (those animate through real joints)."""
        if ent.role != "robot":
            return False
        link = ent.rigid.link(link_id)
        if not any(a.value == "grasp-point" for a in link.affordances):
            return False
        return not any(j.parent == link_id and j.type.value == "prismatic" for j in ent.rigid.joints)


def _geom_attrs(g: dict, textures: _Textures, appearance: str) -> dict:
    if g["kind"] == "mesh":
        at = g.get("pose") or {"p": [0, 0, 0], "q": [1, 0, 0, 0]}
        attrs = {"type": "mesh", "mesh": textures.mesh(g["ref"], g.get("scale")),
                 "pos": _fmt(at["p"]), "quat": _fmt(at["q"])}
        if g.get("textureFile"):
            attrs["material"] = textures.texture_2d(g["textureFile"])
        if "rgba" in g:
            attrs["rgba"] = _fmt(g["rgba"])
        elif "material" not in attrs:
            attrs["rgba"] = "0.7 0.7 0.7 1"
        return attrs
    if g["kind"] != "primitive":
        raise NotImplementedError(f"{g['kind']} geometry is not simulated in Phase 0")
    shape, size = g["shape"], g["size"]
    if shape in ("box", "ellipsoid"):
        mj_size = [s / 2.0 for s in size]
    elif shape == "sphere":
        mj_size = [size[0]]
    elif shape in ("cylinder", "capsule"):
        mj_size = [size[0], size[1] / 2.0]
    else:
        mj_size = [size[0] / 2.0, size[1] / 2.0, 0.1]
    at = g.get("pose") or {"p": [0, 0, 0], "q": [1, 0, 0, 0]}
    attrs = {"type": shape, "size": _fmt(mj_size), "pos": _fmt(at["p"]), "quat": _fmt(at["q"])}
    if "rgba" in g:
        attrs["rgba"] = _fmt(g["rgba"])
    if "texture" in g:
        attrs["material"] = textures.material(g["texture"], g.get("rgba", [0.7, 0.7, 0.7, 1.0]))
        attrs.pop("rgba", None)
    elif appearance == "textured" and "rgba" in g:
        finish = textures.finish(g["rgba"])
        if finish is not None:
            attrs["material"] = finish
            attrs.pop("rgba", None)
    return attrs


def _volume(g: dict) -> float:
    if g["kind"] == "mesh":
        raise ValueError("mesh collision geometry requires explicit link mass, pose and diagonal inertia")
    s = g["size"]
    shape = g["shape"]
    if shape == "box":
        return s[0] * s[1] * s[2]
    if shape == "sphere":
        return 4.0 / 3.0 * math.pi * s[0] ** 3
    if shape == "cylinder":
        return math.pi * s[0] ** 2 * s[1]
    if shape == "capsule":
        return math.pi * s[0] ** 2 * s[1] + 4.0 / 3.0 * math.pi * s[0] ** 3
    if shape == "ellipsoid":
        return 4.0 / 3.0 * math.pi * (s[0] / 2) * (s[1] / 2) * (s[2] / 2)
    return 1.0


def _fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)
