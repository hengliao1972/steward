"""Compile installed MJCF scene assets for the existing Steward WorldSim."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

from steward.scene.mjcf import EntityNames, MjcfBuild, camera_xyaxes
from steward.scene.schema import SceneState


def read_bundle_file(directory: Path, name: str, expected: str) -> bytes:
    directory = directory.resolve()
    path = (directory / name).resolve()
    if Path(name).name != name or path.parent != directory:
        raise ValueError(f"Invalid imported model asset path {name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Imported model asset checksum differs: {name}")
    return data


@dataclass(frozen=True)
class ImportedMjcf:
    """A local assembled model, its Steward bindings and named initial state."""

    xml: str
    assets: dict[str, bytes]
    bindings: dict[str, dict]
    initial: dict

    @classmethod
    def load(cls, directory: Path) -> "ImportedMjcf":
        directory = directory.resolve()
        manifest = json.loads((directory / "manifest.json").read_text())
        contents = {name: read_bundle_file(directory, name, expected)
                    for name, expected in manifest["files"].items()}
        xml = contents.pop("model.xml").decode()
        bindings = json.loads(contents.pop("bindings.json"))
        initial = json.loads(contents.pop("initial.json"))
        contents.pop("scene.json")
        contents.pop("reference.json")
        contents.pop("navigation.json", None)
        shared = directory.parent / "resources"
        if shared.resolve() != shared:
            raise ValueError(f"Invalid imported model resource directory {shared}")
        for name, expected in manifest.get("resources", {}).items():
            if name in contents:
                raise ValueError(f"Duplicate imported model resource {name}")
            contents[name] = read_bundle_file(shared, name, expected)
        root = ET.fromstring(xml)
        for element in root.iter():
            required = element.get("file")
            if element.tag == "include" or (required is not None and required not in contents):
                raise ValueError(f"Imported model contains an unpackaged reference: {required}")
        for compiler in root.findall("compiler"):
            if any(attr in compiler.attrib for attr in ("assetdir", "meshdir", "texturedir")):
                raise ValueError("Imported model requires a compiler asset directory")
        return cls(xml, contents, bindings, initial)

    def build(self, scene: SceneState, overview: list[dict], appearance: str) -> MjcfBuild:
        if appearance not in {"flat", "textured"}:
            raise ValueError(f"Invalid imported model appearance {appearance!r}")
        root = ET.fromstring(self.xml)
        world = root.find("worldbody")
        if world is None:
            raise ValueError("Imported model has no worldbody")
        # The source reset hides gripper diagnostic sites before collecting policy images.
        for site in world.iter("site"):
            if site.get("name", "").startswith("gripper0_right_"):
                rgba = site.get("rgba", "0.5 0.5 0.5 1").split()
                rgba[3] = "0"
                site.set("rgba", " ".join(rgba))
        for camera in overview:
            ET.SubElement(world, "camera", name=camera["name"],
                          pos=" ".join(map(str, camera["pos"])),
                          xyaxes=camera_xyaxes(camera["pos"], camera["target"]),
                          fovy=str(camera.get("fovy", 60)))
        visual = root.find("visual")
        if visual is None:
            visual = ET.SubElement(root, "visual")
        global_visual = visual.find("global")
        if global_visual is None:
            global_visual = ET.SubElement(visual, "global")
        global_visual.attrib.update(offwidth="1280", offheight="960")
        if appearance == "flat":
            for material in root.iter("material"):
                material.attrib.pop("texture", None)
                for layer in material.findall("layer"):
                    material.remove(layer)
        names = {entity.id: EntityNames(**self.bindings[entity.id]) for entity in scene.entities}
        xml_bodies = {element.get("name"): element for element in world.iter("body")}
        for entity_id, binding in names.items():
            missing = {binding.root_body, *binding.bodies.values()} - xml_bodies.keys()
            if missing:
                raise ValueError(f"Missing bodies for {entity_id}: {', '.join(sorted(missing))}")
            # RoboCasa's Fixture._remove_element parks retired geometry above the scene.
            # Preserve it in the compiled model while excluding it from entity bounds.
            binding.ignored_extent_geoms.update(
                geom.attrib["name"]
                for body in set(binding.bodies.values())
                for geom in xml_bodies[body].findall("geom")
                if geom.get("name") and geom.get("type") == "box"
                and geom.get("pos", "").split() == ["0", "0", "10"]
                and geom.get("size", "").split() == ["0.01", "0.01", "0.01"]
                and geom.get("rgba", "").split() == ["0", "0", "0", "0"]
            )
        return MjcfBuild(
            xml=ET.tostring(root, encoding="unicode"),
            names=names,
            initial_qpos=self.initial["qpos"],
            assets=self.assets,
            shadows=appearance == "textured",
            initial_qvel=self.initial["qvel"],
            initial_ctrl=self.initial["ctrl"],
            initial_warmstart=self.initial.get("warmstart", {}),
        )
