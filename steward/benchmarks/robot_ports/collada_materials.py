"""Load RoboTwin COLLADA scene transforms and per-primitive diffuse materials."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh


@lru_cache(maxsize=48)
def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGBA")


def node_matrix(node):
    matrix = np.eye(4)
    for child in node:
        kind = child.tag.rsplit("}", 1)[-1]
        if kind not in {"matrix", "translate", "rotate", "scale"}:
            continue
        values = np.fromstring(child.text, sep=" ")
        step = np.eye(4)
        if kind == "matrix":
            step = values.reshape(4, 4)
        elif kind == "translate":
            step[:3, 3] = values
        elif kind == "scale":
            step[:3, :3] = np.diag(values)
        else:
            axis = values[:3] / np.linalg.norm(values[:3])
            step[:3, :3] = Rotation.from_rotvec(axis * np.deg2rad(values[3])).as_matrix()
        matrix = matrix @ step
    return matrix


def read_dae(path, notes, used_textures):
    doc = ET.parse(path).getroot()
    ns = {"d": doc.tag.split("}")[0][1:]}
    images = {image.get("id"): image.findtext("d:init_from", namespaces=ns)
              for image in doc.findall("d:library_images/d:image", ns)}
    effects = {}
    for effect in doc.findall("d:library_effects/d:effect", ns):
        profile = effect.find("d:profile_COMMON", ns)
        if profile is None:
            continue
        params = {p.get("sid"): p for p in profile.findall("d:newparam", ns)}
        diffuse = profile.find("d:technique/*/d:diffuse", ns)
        color, image_name = None, None
        if diffuse is not None:
            rgba = diffuse.findtext("d:color", namespaces=ns)
            if rgba:
                color = tuple(np.fromstring(rgba, sep=" "))
            texture = diffuse.find("d:texture", ns)
            if texture is not None:
                reference = texture.get("texture")
                sampler = params.get(reference)
                if sampler is not None:
                    surface = params.get(sampler.findtext("d:sampler2D/d:source", namespaces=ns))
                    if surface is not None:
                        reference = surface.findtext("d:surface/d:init_from", namespaces=ns)
                image_name = images.get(reference)
        effects[effect.get("id")] = color, image_name
    materials = {
        material.get("id"): effects.get(material.find("d:instance_effect", ns).get("url")[1:])
        for material in doc.findall("d:library_materials/d:material", ns)
        if material.find("d:instance_effect", ns) is not None
    }

    geometries = {}
    for geometry in doc.findall("d:library_geometries/d:geometry", ns):
        mesh = geometry.find("d:mesh", ns)
        if mesh is None:
            continue
        sources = {source.get("id"): source for source in mesh.findall("d:source", ns)}
        vertices = {vertex.get("id"): vertex for vertex in mesh.findall("d:vertices", ns)}
        arrays = {}
        parts = []
        geometries[geometry.get("id")] = parts

        def source_array(reference):
            key = reference[1:]
            if key not in arrays:
                source = sources[key]
                accessor = source.find("d:technique_common/d:accessor", ns)
                stride = int(accessor.get("stride", "1"))
                offset = int(accessor.get("offset", "0"))
                count = int(accessor.get("count"))
                data = np.fromstring(source.findtext("d:float_array", namespaces=ns), sep=" ", dtype=np.float32)
                arrays[key] = data[offset:offset + count * stride].reshape(count, stride)
            return arrays[key]

        for primitive in mesh.findall("d:triangles", ns) + mesh.findall("d:polylist", ns):
            inputs = primitive.findall("d:input", ns)
            width = max(int(item.get("offset", 0)) for item in inputs) + 1
            vertex_input = next(item for item in inputs if item.get("semantic") == "VERTEX")
            position = next(item for item in vertices[vertex_input.get("source")[1:]].findall("d:input", ns)
                            if item.get("semantic") == "POSITION")
            indices = np.fromstring(primitive.findtext("d:p", namespaces=ns), sep=" ", dtype=np.int32).reshape(-1, width)
            counts = primitive.findtext("d:vcount", namespaces=ns)
            if counts is not None and not np.all(np.fromstring(counts, dtype=np.int32, sep=" ") == 3):
                raise ValueError(f"Expected triangular polygons in {path.name}")
            points = source_array(position.get("source"))[:, :3]
            faces = indices[:, int(vertex_input.get("offset", 0))].reshape(-1, 3)
            uv_input = next((item for item in inputs if item.get("semantic") == "TEXCOORD"), None)
            uv = None
            if uv_input is not None:
                coords = source_array(uv_input.get("source"))[:, :2]
                uv = coords[indices[:, int(uv_input.get("offset", 0))]].reshape(-1, 3, 2)
            parts.append((primitive.get("material"), points, faces, uv))

    basis = np.eye(4)
    axis = doc.findtext("d:asset/d:up_axis", default="Y_UP", namespaces=ns)
    if axis == "Y_UP":
        basis[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    elif axis == "X_UP":
        basis[:3, :3] = Rotation.from_euler("y", -90, degrees=True).as_matrix()
    unit = doc.find("d:asset/d:unit", ns)
    if unit is not None:
        basis[:3, :3] *= float(unit.get("meter", "1"))
    node_index = {node.get("id"): node for node in doc.findall(".//d:node", ns) if node.get("id")}
    scene_id = doc.find("d:scene/d:instance_visual_scene", ns).get("url")[1:]
    scene = next(item for item in doc.findall("d:library_visual_scenes/d:visual_scene", ns)
                 if item.get("id") == scene_id)
    groups = defaultdict(list)

    def visit(node, parent):
        world = parent @ node_matrix(node)
        flip = np.linalg.det(world[:3, :3]) < 0
        for instance in node.findall("d:instance_geometry", ns):
            bindings = {item.get("symbol"): item.get("target")[1:]
                        for item in instance.findall("d:bind_material/d:technique_common/d:instance_material", ns)}
            for symbol, points, faces, uv in geometries.get(instance.get("url")[1:], []):
                material = bindings.get(symbol, symbol)
                color, image_name = materials.get(material) or (None, None)
                image = None
                if image_name:
                    image_path = path.parent / unquote(image_name)
                    if image_path.is_file():
                        image = load_image(image_path)
                        used_textures.add(image_path.name)
                        if uv is None:
                            extrema = image.getextrema()
                            if any(low != high for low, high in extrema):
                                notes.add(f"{path.name}: {image_path.name} sampled at its center because the mesh has no UVs")
                            uv = np.full((len(faces), 3, 2), 0.5, dtype=np.float32)
                    else:
                        notes.add(f"{path.name}: missing texture {image_name}")
                if flip:
                    faces = faces[:, ::-1]
                    if uv is not None:
                        uv = uv[:, ::-1]
                mesh = trimesh.Trimesh(vertices=trimesh.transform_points(points, world), faces=faces, process=False)
                groups[(color, image_name if image is not None else None)].append((mesh, uv, image))
        for child in node.findall("d:node", ns):
            visit(child, world)
        for child in node.findall("d:instance_node", ns):
            visit(node_index[child.get("url")[1:]], world)

    visit(scene, basis)
    result = []
    for (color, _), parts in groups.items():
        mesh = trimesh.util.concatenate([part[0] for part in parts])
        if not np.isfinite(mesh.bounds).all() or np.abs(mesh.bounds).max() > 3:
            raise ValueError(f"Unexpected robot mesh bounds in {path.name}: {mesh.bounds.tolist()}")
        image = parts[0][2]
        texture = (np.concatenate([part[1] for part in parts]), image) if image is not None else None
        result.append((mesh, color, texture))
    if not result:
        raise ValueError(f"No renderable COLLADA geometry in {Path(path).name}")
    return result
