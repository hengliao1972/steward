"""Prepare linear RGB textures and per-triangle attributes for SAPIEN T2."""

import numpy as np
from PIL import Image
import torch

from ..ascrip_kernels.layout import SAPIEN2, SAPIEN_MATERIAL_FIELDS
from .mujoco_materials import _tensor, _texture_atlas, prepare_geometry


def _linear_image(array, srgb, device):
    if array.ndim == 2:
        array = array[..., None]
    if array.ndim != 3 or array.shape[2] not in (1, 3, 4) or array.dtype != np.uint8:
        raise ValueError("Expected a byte texture with one, three or four channels")
    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    color = _tensor(array[..., :3], torch.float32, device).div_(255.0)
    if srgb:
        color = torch.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    return color


def _sapien2(episode, pack, data, device):
    faces = pack["F"]
    uv = data["uv"]
    material_ids = (data["tri_mat"] if episode.triangle_materials is None
                    else np.load(episode.triangle_materials))
    materials = episode.materials["materials"]
    if (uv.shape != (len(pack["V"]), 2) or material_ids.shape != (len(faces),)
            or np.any(material_ids < -1) or np.any(material_ids >= len(materials))):
        raise ValueError(f"Invalid material arrays in {episode.scene}")

    textures = {}
    mat_slots = np.full((len(materials), 2), -1, np.int32)
    for i, pair in enumerate(episode.material_textures):
        for slot, path in enumerate(pair):
            if path is not None:
                mat_slots[i, slot] = textures.setdefault(path, len(textures))
    images = []
    for path in textures:
        with Image.open(path) as image:
            images.append(_linear_image(np.asarray(image.convert("RGB")), True, device))
    base = np.asarray([m["base_color"][:3] for m in materials], np.float32)[material_ids]
    emission = np.asarray([(m["emission"] or (0, 0, 0))[:3] for m in materials], np.float32)[material_ids]
    slots = mat_slots[material_ids].copy()
    slots[material_ids == -1] = -1
    uv = uv[faces]
    points = pack["V"][faces]
    area = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    ab, ac = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    uv_area = 0.5 * np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    density = np.sqrt(uv_area / np.maximum(area.astype(np.float32), 1e-12))
    return base, emission, uv, density, slots, images


def _sapien3(episode, data, device):
    base = data["base"][:, :3]
    uv = data["uv"]
    base_slots = data["tb"]
    textures = episode.materials["textures"]
    if base_slots.shape != (len(base),) or np.any(base_slots < -1) or np.any(base_slots >= len(textures)):
        raise ValueError(f"Invalid texture slots in {episode.scene}")
    remap = np.full(len(textures) + 1, -1, np.int32)
    images = []
    for slot in np.unique(base_slots[base_slots >= 0]):
        remap[slot] = len(images)
        images.append(_linear_image(data[f"tex_{slot}"], bool(textures[slot]["srgb"]), device))
    slots = np.stack((remap[base_slots], np.full_like(base_slots, -1)), axis=1)
    return base, np.zeros_like(base), uv, np.zeros(len(base), np.float32), slots, images


def prepare_scene(episode, device, *, geometry_only: bool = False):
    with np.load(episode.geometry) as pack:
        if geometry_only and getattr(episode, "retain_geometry", False):
            # Keep the decoded host arrays only through material setup and culling.
            if hasattr(episode, "geometry_read"):
                pack = episode.geometry_read.result()
            else:
                pack = {k: pack[k] for k in ("V", "F", "vobj", "obj_inst", "near")}
            episode.host_geometry = pack
        geometry, near = prepare_geometry(pack, episode, device, "obj_inst")
        if geometry_only:
            triangles = len(geometry["Fg"])
            return dict(
                **geometry,
                sapien_version=episode.sapien_version,
                ex=torch.zeros(triangles, dtype=torch.int8, device=device),
            ), near
        with np.load(episode.scene) as data:
            if episode.sapien_version == SAPIEN2:
                base, emission, uv, density, slots, images = _sapien2(episode, pack, data, device)
            else:
                base, emission, uv, density, slots, images = _sapien3(episode, data, device)
    triangles = len(geometry["Fg"])
    if uv.shape != (triangles, 3, 2) or base.shape != (triangles, 3):
        raise ValueError(f"Material and geometry triangle counts differ in {episode.scene}")
    attributes = np.concatenate((base, emission, uv.reshape(triangles, 6), density[:, None]), axis=1)
    assert attributes.shape[1] == SAPIEN_MATERIAL_FIELDS
    atlas = _texture_atlas(images, [], device, sapien_version=episode.sapien_version)
    return dict(
        **geometry, **atlas, sapien_version=episode.sapien_version,
        ex=torch.zeros(triangles, dtype=torch.int8, device=device),
        attributes=_tensor(attributes, torch.float32, device),
        tex_ids=_tensor(slots, torch.int32, device),
    ), near
