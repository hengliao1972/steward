"""Bake the X5 ground's Wood_Tiles_Fineline default (Brick Bond Master)."""
from pathlib import Path

import cv2
import numpy as np


def fineline_maps(folder: Path) -> np.ndarray:
    """Return 1024² uint8 RGB, tangent normal, coat roughness and gap visibility."""
    size = 1024

    def read(file, *, ids=False):
        image = cv2.imread(str(folder / file), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Missing Fineline texture {file}")
        # Averaging board IDs would create spurious planks at every joint.
        method = cv2.INTER_NEAREST_EXACT if ids else cv2.INTER_AREA
        pixels = cv2.resize(image, (size, size), interpolation=method)
        return pixels[..., ::-1].astype(np.float32) / 255

    # MDL uses the board ID and wrap flags to vary grain per board.
    board, wrap, rotation = read("brickbond_R_id_G_offs_B_rotation.png", ids=True).transpose(2, 0, 1)

    def sequence(seed):
        return (seed * 1664525 + 1013904223) % 65536

    dx = -((wrap >= .25) & (wrap < .75)).astype(np.int32)
    dy = -(wrap >= .5).astype(np.int32)
    first = sequence((254 * board).astype(np.int32) + sequence(dx + sequence(dy)))
    second = sequence(first)
    du, dv, shade = (seed.astype(np.float32) / 65535 for seed in (first, second, sequence(second)))
    angle = 2 * np.pi * (rotation + .015 * (shade - .5))
    c, s = np.cos(angle), np.sin(angle)
    u = (np.arange(size, dtype=np.float32) + .5) / size
    v = 1 - u[:, None]
    x = (4 * (c * u + s * v) + du) * size - .5
    y = (1 - 4 * (c * v - s * u) - dv) * size - .5

    def wood(file):
        return cv2.remap(read(file), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    wear, gap, damage = read("brickbond_R_edgewear_G_gaps_B_gaps_rough.jpg").transpose(2, 0, 1)
    rough, dents, spots = read("tiles_wood_R_rough_G_dents_B_spots.jpg").transpose(2, 0, 1)
    coat = .4 * wear + .075 * damage + .2 * rough + .15 * (spots + 1 - dents)
    gain = (.3 + .35 * gap) ** (1 / 2.2) * (.865 + .135 * shade)
    color = wood("fineline_diff.jpg") * gain[..., None]

    # Blend the two tangent-space slopes before normalizing. Orange peel is off.
    normal = read("brickbond_norm.png") * 2 - 1
    detail = wood("fineline_norm.jpg")[..., :2] * 2 - 1
    normal[..., 0] = .4 * normal[..., 0] + .05 * (c * detail[..., 0] - s * detail[..., 1])
    normal[..., 1] = .4 * normal[..., 1] + .05 * (s * detail[..., 0] + c * detail[..., 1])
    normal[..., 2] = 1
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    visibility = .3 + .7 * gap
    maps = np.concatenate((color, normal * .5 + .5, coat[..., None], visibility[..., None]), axis=2)
    return np.rint(maps.clip(0, 1) * 255).astype(np.uint8)


def rear_aperture(meshes):
    """Far-wall panel and its inner frame from the Z-up Simple_Room_nolight meshes."""
    panels = [m.vertices for m in meshes.values() if m.finish == "WoodWall"]
    if not panels:
        raise ValueError("Missing Simple_Room rear panel")
    front = max(panels, key=lambda p: np.ptp(p[:, 0]))
    far_y = front[:, 1].mean()
    mid_z = front[:, 2].mean()
    jambs = []
    for m in meshes.values():
        if m.finish != "WhitePlastic":
            continue
        lo, hi = m.vertices.min(axis=0), m.vertices.max(axis=0)
        if lo[1] < far_y < hi[1] and lo[2] < mid_z < hi[2]:
            jambs.append((lo[0], hi[0]))
    left = [b for a, b in jambs if b < 0]
    right = [a for a, b in jambs if a > 0]
    if not left or not right:
        raise ValueError("Missing Simple_Room rear window frame")
    return float(far_y), float(max(left)), float(min(right))


def ground_lighting(xyz, reflected, normal, view, grain, window, floor_key):
    """Evaluate the X5 ground on NumPy arrays or Ascend tensors with unit directions."""
    pane_y, left, right = window
    toward = reflected[..., 1:2]
    hit_x = xyz[..., :1] + reflected[..., :1] * ((pane_y - xyz[..., 1:2]) / toward.clip(.01, 1.))
    distance = (right - left) * .5 - abs(hit_x - .5 * (left + right))
    aperture = (.5 + distance / .04).clip(0, 1) * (toward > 0)
    cosine = (reflected * floor_key).sum(-1)[..., None].clip(0, 1)
    incidence = abs((normal * view).sum(-1)[..., None]).clip(0., 1.)
    coat = .03 + .97 * (1 - incidence)**5
    # Approximate the finite light and the broad return from the side wall.
    direct = .45 * cosine**10 * (1 - grain[..., 6:7]**2) * aperture
    bounce = .04 * (.5 + .5 * reflected[..., :1])**2
    spec = (direct + .01 * cosine**4) * (.55 + 4.4 * coat).clip(.72, 1.45) + bounce
    ambient = (1.1 + .5 * xyz[..., :1]).clip(.35, 2.4)
    return ambient, spec * grain[..., 7:8]
