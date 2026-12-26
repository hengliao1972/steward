"""Build scene-local device geometry and MODE1 material tables."""

import json
import os
import threading

import numpy as np
import torch
import torch.nn.functional as F

from ..ascrip_kernels.layout import SAPIEN3
from ..ascrip_kernels.stage02_chunk_cull.reference import chunk_spheres
from .mujoco import LIBERO_FAMILY


def _tensor(array, dtype, device):
    return torch.tensor(np.ascontiguousarray(array), dtype=dtype, device=device)


def _mip_levels(image, sapien_version=None, *, max_levels=None):
    levels = [image.permute(2, 0, 1)[None]]
    while max(levels[-1].shape[2:]) > 1 and (max_levels is None or len(levels) < max_levels):
        height, width = levels[-1].shape[2:]
        size = max(height // 2, 1), max(width // 2, 1)
        if sapien_version is not None:
            if min(height, width) == 1 or len(levels) == 12:
                break
            if height % 2 == 0 and width % 2 == 0:
                levels.append(F.avg_pool2d(levels[-1], 2))
                continue
            if sapien_version == SAPIEN3:
                break
        levels.append(F.interpolate(levels[-1], size=size, mode="area"))
    return levels


def _stored_textures(data, texture_store, device):
    images, slots = [], []
    textures = {}
    for sha, kind, (height, width) in zip(data["tex_sha"].tolist(), data["tex_type"].tolist(),
                                         data["tex_hw"].tolist(), strict=True):
        if sha not in textures:
            if sum(image.numel() for image in textures.values()) > 3.6e9:
                textures.clear()
            image = np.load(texture_store / f"{sha}.npy")[..., :3]
            textures[sha] = torch.tensor(image, device=device).float().div_(255.0)
        image = textures[sha]
        first = len(images)
        if kind == 0 or height == width:
            slots.append([first] * 6)
            images.append(image)
        else:
            slots.append(list(range(first, first + 6)))
            images.extend(image[i * width:(i + 1) * width] for i in range(6))
    return images, slots


def _embedded_textures(data, device):
    meta = json.loads(str(data["tex_meta"]))
    images = [_tensor(data[f"tex_{i}"], torch.float32, device).div_(255.0)
              for i in range(meta["n_images"])]
    slots = []
    for texture in meta["textures"]:
        indices = texture["slots"]
        if len(indices) not in (1, 6) or any(not 0 <= i < len(images) for i in indices):
            raise ValueError(f"Invalid texture image slots {indices}")
        slots.append(indices * 6 if len(indices) == 1 else indices)
    return images, slots


def _texture_atlas(images, slots, device, *, sapien_version=None, max_levels=None):
    pyramids = [_mip_levels(image, sapien_version, max_levels=max_levels) for image in images]
    pitch = max((len(levels) for levels in pyramids), default=1)
    pixels, offsets, heights, widths, counts = [], [], [], [], []
    offset = 0
    for levels in pyramids:
        row_offsets, row_heights, row_widths = [], [], []
        for level in levels:
            height, width = level.shape[2:]
            pixels.append(level[0].permute(1, 2, 0).reshape(-1, 3))
            row_offsets.append(offset)
            row_heights.append(height)
            row_widths.append(width)
            offset += height * width
        padding = pitch - len(levels)
        offsets.append(row_offsets + [row_offsets[-1]] * padding)
        heights.append(row_heights + [row_heights[-1]] * padding)
        widths.append(row_widths + [row_widths[-1]] * padding)
        counts.append(len(levels))
    return dict(
        buf=torch.cat(pixels).contiguous() if pixels else torch.ones((1, 3), device=device),
        loff=_tensor(offsets or [[0]], torch.int64, device),
        lh=_tensor(heights or [[1]], torch.int64, device),
        lw=_tensor(widths or [[1]], torch.int64, device),
        nlev=_tensor(counts or [1], torch.int64, device),
        slots=_tensor(slots or [[0] * 6], torch.int64, device),
    )


def prepare_geometry(data, episode, device, entity_field):
    if episode.poses.shape[1] != len(data[entity_field]):
        raise ValueError("The trajectory and geometry pack have different entity counts")
    vertices = _tensor(data["V"], torch.float32, device)
    faces = _tensor(data["F"], torch.int64, device)
    owners = _tensor(data["vobj"], torch.int64, device)
    geom_path = episode.geometry.resolve()
    sphere_cache = geom_path.with_name(f"{geom_path.stem}_chunk_spheres.npz")
    try:
        st = geom_path.stat()
        geom_size, geom_mtime = int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        geom_size, geom_mtime = -1, -1
    centers = radii = chunk_owners = None
    if sphere_cache.is_file() and geom_size >= 0:
        try:
            with np.load(sphere_cache, allow_pickle=False) as sc:
                if (
                    int(sc["num_faces"]) == len(faces)
                    and int(sc["num_verts"]) == len(vertices)
                    and int(sc["geom_size"]) == geom_size
                    and int(sc["geom_mtime"]) == geom_mtime
                ):
                    centers = _tensor(sc["cc"], torch.float32, device)
                    radii = _tensor(sc["cr"], torch.float32, device)
                    chunk_owners = _tensor(sc["cent"], torch.int64, device)
        except Exception:
            centers = radii = chunk_owners = None
    if centers is None:
        centers, radii, chunk_owners = chunk_spheres(vertices, faces, owners)
        if geom_size >= 0:
            try:
                tmp_cache = sphere_cache.with_name(
                    f".{geom_path.stem}_spheres_{os.getpid()}_{threading.get_ident()}.npz"
                )
                np.savez(
                    tmp_cache,
                    num_faces=np.int64(len(faces)),
                    num_verts=np.int64(len(vertices)),
                    geom_size=np.int64(geom_size),
                    geom_mtime=np.int64(geom_mtime),
                    cc=centers.cpu().numpy(),
                    cr=radii.cpu().numpy(),
                    cent=chunk_owners.cpu().numpy(),
                )
                tmp_cache.replace(sphere_cache)
            except OSError:
                pass
    return dict(V=vertices, Fg=faces, vobj=owners, cent=chunk_owners.contiguous(),
                cc=centers.contiguous(), cr=radii.contiguous()), float(data["near"])


def prepare_scene(episode, device, *, geometry_only=False):
    with np.load(episode.geometry) as data:
        geometry, near = prepare_geometry(data, episode, device, "ent_cls")
    vertices, faces = geometry["V"], geometry["Fg"]
    if geometry_only and episode.benchmark == "steward":
        # Deferred MuJoCo shading owns the atlas. Steward visibility exempts no faces.
        return dict(**geometry, ex=torch.zeros(len(faces), dtype=torch.int8, device=device)), near
    with np.load(episode.scene) as data:
        if episode.texture_store is None:
            images, slots = _embedded_textures(data, device)
            rgba = _tensor(data["tri_rgba"], torch.float32, device)
            mode = _tensor(data["tri_mode"], torch.int32, device)
            tex = _tensor(data["tri_tex"], torch.int32, device)
            uv = _tensor(data["tri_uv"], torch.float32, device)
            directions = _tensor(data["tri_dir"], torch.float32, device)
        else:
            images, slots = _stored_textures(data, episode.texture_store, device)
            item = _tensor(data["tri_item"], torch.int64, device)
            item_mode = _tensor(data["item_mode"], torch.int64, device)[item]
            transform = _tensor(data["item_M"], torch.float32, device)[item]
            directions = torch.einsum("tij,tcj->tci", transform[:, :, :3], vertices[faces]) + transform[:, None, :, 3]
            uv = torch.where((item_mode == 1)[:, None, None], _tensor(data["tri_uv"], torch.float32, device),
                             directions[..., :2])
            rgba = _tensor(data["item_rgba"], torch.float32, device)[item]
            mode = torch.where(item_mode == 3, torch.full_like(item_mode, 2), (item_mode > 0).long()).int()
            tex = _tensor(data["item_tex"], torch.int64, device)[item].int()
        if any(len(values) != len(faces) for values in (rgba, mode, tex, uv, directions)):
            raise ValueError(f"Material and geometry triangle counts differ in {episode.scene}")

    materials = _texture_atlas(images, slots, device)
    materials.update(
        rgba=rgba.reshape(-1, 4).contiguous(), mode=mode.contiguous(), tex=tex.contiguous(),
        uv=uv.reshape(-1, 6).contiguous(), dir=directions.reshape(-1, 9).contiguous(),
    )
    if int((materials["lw"] * materials["lh"]).max()) >= 2**31:
        raise ValueError("Texture level exceeds int32 texel addressing")
    if episode.benchmark in LIBERO_FAMILY:
        exempt = (materials['rgba'][:, 3] < 0.995).to(torch.int8).contiguous()
    else:
        exempt = torch.zeros(len(faces), dtype=torch.int8, device=device)
    return dict(**geometry, ex=exempt, **materials), near
