"""Experimental MuJoCo T4 materials for the Ascend C deferred shader.

Uses T2 visibility on the selected export. Cube faces are selected at triangle centroids.
World-space spots retain their cone and attenuation. Gouraud uses separate passes for shadow-casting lights.
"""

import json

import numpy as np

from . import paths


def _textures(tex):
    uv, texture_ids = tex["tri_uv"], tex["tri_tex"]
    # tri_tex indexes the texture table. One cube may occupy six image slots.
    groups = [item["slots"] for item in json.loads(str(tex["tex_meta"]))["textures"]]
    slots = np.full_like(texture_ids, -1, dtype=np.int32)
    textured = texture_ids >= 0
    slots[textured] = np.asarray([group[0] for group in groups], dtype=np.int32)[texture_ids[textured]]
    cube = np.flatnonzero(tex["tri_mode"] == 2)
    if cube.size:
        vectors = tex["tri_dir"][cube]
        center = vectors.mean(axis=1)
        axis = np.abs(center).argmax(axis=1)
        faces = axis * 2 + (center[np.arange(len(axis)), axis] < 0)
        for i, coords in enumerate(((-3, -2), (3, -2), (1, 3), (1, -3), (1, -2), (-1, -2))):
            rows = cube[faces == i]
            if not rows.size:
                continue
            v = vectors[faces == i]
            scale = np.maximum(np.abs(v[:, :, i // 2]), 1e-5)
            uv[rows] = .5 + .5 * np.stack([v[:, :, abs(c) - 1] * np.sign(c) for c in coords], -1) / scale[:, :, None]
            slots[rows] = [groups[int(s)][i] for s in texture_ids[rows]]
    used = np.unique(slots[slots >= 0])
    images = [(tex[f"tex_{i}"], None, False, 12) for i in used]
    return uv, np.where(slots >= 0, np.searchsorted(used, slots), -1).astype(np.int16), images


def _lights(data, *, gouraud=False):
    scale = 1.0 if gouraud else np.pi
    head = data["headlight"]
    lights = []
    ambient = np.zeros(3)
    if head["active"]:
        ambient += head["ambient"]
        lights.append(dict(type="Directional", direction_world=[0., 0., 1.],
                           color=(scale * np.array(head["diffuse"])).tolist()))
    for light in data["lights"]:
        if not light["active"]:
            continue
        if light["bodyid"] or light["mode"] or light["type"] not in ("spot", "directional", "point"):
            raise ValueError(f"T4 requires fixed world lights, check {light['name']}")
        color = (scale * np.array(light["diffuse"])).tolist()
        if light["directional"]:
            ambient += light["ambient"]
            lights.append(dict(type="Directional", direction_world=light["dir_local"], color=color))
        else:
            spot = light["type"] == "spot"
            lights.append(dict(type="Spot" if spot else "Point", position_world=light["pos_local"],
                               direction_world=light["dir_local"], color=color, ambient=light["ambient"],
                               cutoff_deg=light["cutoff_deg"] if spot else 180.0, exponent=light["exponent"],
                               mujoco_attenuation=light["attenuation"]))
    if gouraud:
        sources = ([head] if head["active"] else []) + [lamp for lamp in data["lights"] if lamp["active"]]
        for target, source in zip(lights, sources, strict=True):
            target["mujoco_specular"] = source["specular"]
        if not lights:
            ambient[:] = 0.3
    return lights, ambient.tolist(), head["active"]


def snapshot(geometry, textures, *, gouraud=False):
    """Convert the MuJoCo exporter arrays without changing triangle or body order."""
    from steward_npu.sim_bridge import SceneSnapshot

    with np.load(geometry) as geo, np.load(textures) as tex:
        names, owners = geo["ent_names"], geo["tri_obj"]
        counts = np.bincount(owners, minlength=len(names))
        entities = [dict(name=str(name), tris=int(n)) for name, n in zip(names, counts, strict=True)]
        mat, base = tex["tri_mat"], tex["tri_rgba"]
        uv, slots, images = _textures(tex)
        empty = np.full_like(slots, -1)
        lights, ambient, headlight = _lights(json.loads(str(tex["lights"])), gouraud=gouraud)
        shininess = np.clip(mat[:, 1], 0, 1)
        scene = SceneSnapshot(
            entities=entities, V=geo["V"].astype(np.float32), F=geo["F"], vobj=geo["vobj"], tri_obj=owners,
            base=base, uv=uv, cn=tex["tri_n"], tb=slots, tr=empty, tm=empty, tn=empty, te=empty,
            rough=shininess if gouraud else (2 / (2 + 128 * shininess)) ** .25, metal=np.zeros_like(mat[:, 0]),
            spec=mat[:, 0], emis=mat[:, 3:4] * base[:, :3], textures=images, lights=lights,
            ambient=ambient, near=float(geo["near"]),
        )
    scene.validate()
    return scene, headlight


class MujocoPBR:
    """One fused shader per exported scene. The camera headlight follows each view."""

    def __init__(self, geometry, textures, vendor, shading):
        from steward_npu.sim_bridge import DeferredPBRShader, SceneCache
        from steward_npu.sim_bridge.pbr_shader import MAX_PBR_LIGHTS

        if shading not in ("gouraud", "ggx"):
            raise ValueError("Unknown MuJoCo T4 shading mode")
        gouraud = shading == "gouraud"
        with np.load(textures) as tex:
            if bool(tex.get("mujoco_gouraud", False)) != gouraud:
                raise ValueError("MuJoCo T4 export does not match the selected shading mode")
        scene, self.headlight = snapshot(geometry, textures, gouraud=gouraud)
        if len(scene.lights) > MAX_PBR_LIGHTS:
            raise ValueError(f"T4 supports at most {MAX_PBR_LIGHTS} lights")
        _, scenes, _, _, _ = SceneCache(paths.cache_dir() / "pbr").get_or_write(
            scene, task="mujoco", name="model", cam_name="cam", width=1, height=1,
            K=np.eye(3), cam2world_cv=np.eye(4), include_lit=True,
        )
        self.shader = DeferredPBRShader(geometry, scenes / "mujoco", "npu:0", vendor=vendor,
                                        mujoco_modulate=True, mujoco_gouraud=gouraud)
        if not self.shader.using_ascendc:
            raise RuntimeError("T4 requires SapienBatchPbrShade")

        self.layers = None
        self.skybox = None
        if gouraud:
            import torch

            from .mujoco_layers import MujocoLayers
            from .mujoco_shadows import ShadowPasses

            self.layers = MujocoLayers(self.shader, geometry, textures)
            with np.load(textures) as tex:
                self.shadows = ShadowPasses(self.shader, json.loads(str(tex["lights"])))
                if "sky_cube" in tex:
                    self.skybox = tex["sky_cube"]
                self.sky = torch.as_tensor(tex["sky_rgb"], device=self.shader.dev) if "sky_rgb" in tex else None

    def shade(self, renderer, image, poses, view):
        """Return device RGB for one view, preserving the T2 depth and geometry IDs."""
        camera = np.asarray(view["world_from_camera"], np.float32)[None]
        if self.headlight:
            direction = view.get("headlight_dir") if self.layers is not None else None
            forward = camera[0, :3, 2] if direction is None else np.asarray(direction, np.float32)
            self.shader.set_headlight(-forward)
        self.passes = ["front"]
        if self.layers is None:
            return self._shade_pass(image, poses, camera, view)
        self.shadows.update(renderer, poses)

        def shade(target, eye):
            return self.shadows.apply(target, eye[0], view["intrinsics"],
                                      lambda: self._shade_pass(target, poses, eye, view), self.passes)

        rgb = shade(image, camera)

        def draw(eye, drop, mirror):
            from proxy2real_render.scene import CameraView, Frame

            self.passes.append("mirror" if mirror else "opaque")
            cull = float(view.get("cull", 1.0))
            extra = CameraView("layer", tuple(view["intrinsics"]), eye, view["height"], view["width"],
                               cull=-cull if mirror else cull, near=float(view["near"]))
            # The resident ACL batch binds the face buffer by address. Degenerate
            # faces omit triangles without renumbering IDs or rebuilding the batch.
            faces = renderer.scene["Fg"]
            try:
                faces.copy_(self.shader.F.masked_fill(drop[:, None], 0))
                layer = renderer.render(renderer.prepare_views(Frame(0, poses, (extra,))), skip_color=True)[0]
            finally:
                faces.copy_(self.shader.F)
            return shade(layer, eye[None])

        rgb = self.layers.compose(rgb, image.triangle_raw, poses, camera[0], draw)
        if self.sky is not None:
            import torch

            miss = (image.triangle_raw < 0) | (image.triangle_raw >= self.shader.num_tris)
            rgb = torch.where(miss[..., None], self.sky, rgb)
        return rgb

    def _shade_pass(self, image, poses, camera, view):
        before = self.shader.ascendc_batches
        rgb, _ = self.shader.shade_batch(image.depth_raw_bits[None], image.triangle_raw[None], poses,
                                         camera, (tuple(view["intrinsics"]),), view["height"], view["width"])
        if self.shader.ascendc_batches != before + 1:
            raise RuntimeError("T4 did not run the fused shader")
        return rgb[0]
