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


def _shell_opacity(alpha):
    """Approximate two alpha blends through the near and far sides of a glass shell."""
    return 1. - (1. - alpha).square()


class MujocoPBR:
    """One fused shader per exported scene. The camera headlight follows each view."""

    def __init__(self, geometry, textures, vendor, shading, *, room_shadows=False, room_msaa4=False, shadow_limit=4096):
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

        self.room_msaa4 = room_msaa4
        self.glass_masks = None
        self.opaque_faces = None
        self.shell_alpha = None
        self.geometry = geometry
        self.layers = None
        self.skybox = None
        if gouraud:
            import torch

            from .mujoco_layers import MujocoLayers
            from .mujoco_shadows import ShadowPasses

            self.layers = MujocoLayers(self.shader, geometry, textures)
            with np.load(textures) as tex:
                self.shadows = ShadowPasses(self.shader, json.loads(str(tex["lights"])),
                                            shadow_limit=shadow_limit,
                                            room_geometry=geometry if room_shadows else None,
                                            room_msaa4=room_msaa4,
                                            room_materials=(tex["tri_matid"], tex["tri_rgba"][:, 3])
                                            if room_shadows else None)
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

        def shade(target, eye, needed=None):
            return self.shadows.apply(target, eye[0], view["intrinsics"],
                                      lambda: self._shade_pass(target, poses, eye, view, needed), self.passes)

        rgb = shade(image, camera)

        def draw(eye, drop, mirror, needed=None):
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
            return shade(layer, eye[None], needed)

        opacity = self.shadows.opacity
        if view.get("msaa4") and self.layers.alpha is not None:
            opacity = _shell_opacity(self.layers.alpha)
        rgb = self.layers.compose(rgb, image.triangle_raw, poses, camera[0], draw, opacity_override=opacity,
                                  mask_layers=renderer.gl8)
        if self.sky is not None:
            import torch

            miss = (image.triangle_raw < 0) | (image.triangle_raw >= self.shader.num_tris)
            rgb = torch.where(miss[..., None], self.sky, rgb)
        return rgb

    def sample_images(self, renderer, poses, views):
        """Rasterize neighboring samples with a batch separate from depth and shadow maps."""
        from proxy2real_render.scene import Frame

        if len(views) == 3 and not self.room_msaa4:
            return renderer.render_samples(renderer.prepare_views(Frame(0, poses, views)))
        images = []
        for start in range(0, len(views), 2):
            pair = views[start:start + 2]
            if self.room_msaa4 and self.shadows.split is not None:
                images.extend(self.shadows.split.render(renderer, poses, pair))
                continue
            batch = renderer.prepare_views(Frame(0, poses, pair))
            if len(pair) == 2:
                images.extend(renderer.render_samples(batch))
            else:
                images.extend(renderer.render(batch, skip_color=True))
        return images

    def shade_samples(self, renderer, poses, views, message, opaque, *, center=None, front_images=None):
        """Shade RGB samples together, reusing center geometry when it is also a color sample."""
        import torch
        from proxy2real_render.scene import Frame

        camera = np.asarray(message["world_from_camera"], np.float32)
        # GL multisampling evaluates lighting at the pixel center for each covered primitive.
        # Keep MolmoSpaces on its independently calibrated room rays.
        intrinsics = (tuple(view.intrinsics for view in views) if self.room_msaa4
                      else (tuple(message["intrinsics"]),) * len(views))
        if self.room_msaa4:
            self.shadows.update(renderer, poses)
        elif self.shadows.casters:
            results, ids, passes = [], [], []
            for view in views:
                image = renderer.render(renderer.prepare_views(Frame(0, poses, (view,))), skip_color=True)[0]
                results.append(self.shade(renderer, image, poses, dict(message, intrinsics=view.intrinsics)))
                ids.append(image.triangle_raw)
                passes.extend(self.passes)
            self.passes = passes
            return torch.stack(results), torch.stack(ids)

        if self.headlight:
            direction = message.get("headlight_dir")
            self.shader.set_headlight(-camera[:3, 2] if direction is None else -np.asarray(direction, np.float32))
        self.passes = ["front"]

        sparse_room = self.room_msaa4 and message.get("adaptive_room", False) and renderer.gl8
        # The body transforms are identical for every color sample and light pass.
        device_poses = torch.as_tensor(np.asarray(poses, np.float32), device=self.shader.dev)

        def raster(eye, mirror, *, front=False, needed=None):
            from dataclasses import replace

            # Use one center sample behind glass. Keep mirrors at full color resolution.
            group = (center[0],) if center is not None and not front and not mirror else views
            images = [center[1]] if center is not None and front and views[0] is center[0] else []
            remaining = group[len(images):]
            if mirror:
                remaining = tuple(replace(v, world_from_camera=eye, cull=-v.cull) for v in remaining)
            if front and front_images is not None:
                images = front_images
            elif front and sparse_room:
                images.extend(self.sample_images(renderer, poses, remaining))
            elif sparse_room and not mirror and self.shadows.split is not None:
                images.extend(self.shadows.split.render(renderer, poses, remaining, layer="opaque"))
            elif self.room_msaa4 or len(views) < 3:
                for v in remaining:
                    images.extend(renderer.render(renderer.prepare_views(Frame(0, poses, (v,))), skip_color=True))
            else:
                images.extend(self.sample_images(renderer, poses, remaining))
            ids = torch.stack([frame.triangle_raw for frame in images])
            depths = torch.stack([frame.depth_raw_bits for frame in images])
            eyes = np.repeat(np.asarray(eye, np.float32)[None], len(group), axis=0)
            device_eyes = torch.as_tensor(eyes, device=self.shader.dev)
            rays = intrinsics if group is views else (group[0].intrinsics,)

            def draw_batch(lit=None):
                # The fused shader uses analytic texture derivatives. A missing
                # neighbor cannot change the LOD of a retained sample.
                active = needed
                if lit is not None:
                    active = lit if active is None else lit & active
                shade_ids = ids if active is None else ids.masked_fill(~active, 2147483647)
                before = self.shader.ascendc_batches
                rgb, _ = self.shader.shade_batch_tensors(
                    depths, shade_ids, None, device_poses, device_eyes, rays, message["height"], message["width"])
                if self.shader.ascendc_batches != before + 1:
                    raise RuntimeError("T4 did not run the fused multisample shader")
                return rgb

            if self.room_msaa4:
                from types import SimpleNamespace

                batch = SimpleNamespace(depth_raw_bits=depths, triangle_raw=ids)
                return self.shadows.apply(batch, eye, rays, draw_batch, self.passes,
                                          mask_light=sparse_room), ids
            return draw_batch(), ids

        background_rgb = None

        def draw(eye, drop, mirror, needed=None):
            nonlocal background_rgb
            self.passes.append("mirror" if mirror else "opaque")
            if not mirror and opaque is not None:
                background, _ = opaque
                background_rgb = self._shade_pass(background, poses, eye[None], message, needed)
                return background_rgb
            faces = renderer.scene["Fg"]
            try:
                if sparse_room and not mirror:
                    if self.opaque_faces is None:
                        self.opaque_faces = self.shader.F.masked_fill(drop[:, None], 0)
                    faces.copy_(self.opaque_faces)
                else:
                    faces.copy_(self.shader.F.masked_fill(drop[:, None], 0))
                color, ids = raster(eye, mirror, needed=needed)
                if self.room_msaa4 and not mirror:
                    return color, (ids < 0) | (ids >= self.shader.num_tris)
                return color
            finally:
                faces.copy_(self.shader.F)

        rgb, ids = raster(camera, False, front=True)
        alpha = self.layers.alpha
        opacity = self.shadows.opacity if self.room_msaa4 else None
        if alpha is not None and opacity is None:
            if self.shell_alpha is None:
                self.shell_alpha = _shell_opacity(alpha)
            opacity = self.shell_alpha
        rgb = self.layers.compose(rgb, ids, poses, camera, draw, opacity_override=opacity,
                                  room_msaa4=self.room_msaa4, mask_layers=renderer.gl8,
                                  mask_background=renderer.gl8 and (center is not None or opaque is not None))
        if background_rgb is not None and alpha is not None:
            weights = alpha[ids.long().clamp(0, len(alpha) - 1)]
            glass = (weights > .15) & (weights < .4) & (ids >= 0) & (ids < len(alpha))
            # Reserve extra passes for close-ups where tinted shells cover over one eighth of the view.
            if bool(glass.sum() * 8 > ids.numel()):
                rgb = self._glass(renderer, poses, views, message, opaque[0], background_rgb, rgb, glass, camera)
        if self.sky is not None:
            misses = (ids < 0) | (ids >= self.shader.num_tris)
            rgb = torch.where(misses[..., None], self.sky, rgb)
        return rgb, ids

    def _glass(self, renderer, poses, views, message, opaque, background, rgb, glass, camera):
        """Composite overlapping translucent shells against opaque visibility, back faces first."""
        from dataclasses import replace
        import torch
        from proxy2real_render.scene import Frame

        if self.glass_masks is None:
            with np.load(self.geometry) as pack:
                geom = pack["tri_geom"]
            alpha = self.layers.alpha.cpu().numpy()
            self.glass_masks = []
            for part in np.unique(geom[(alpha > .15) & (alpha < .4)]):
                keep = geom == part
                opacity = float(alpha[keep][0])
                # Omit chunks containing no faces from this pane. Mixed chunks
                # still pass through the original culler and the exact face mask.
                radii = renderer.scene["cr"]
                active = np.logical_or.reduceat(keep, np.arange(0, len(keep), 64))
                if len(active) != len(radii):
                    raise ValueError("Unexpected GL8 chunk layout")
                inactive = torch.as_tensor(~active, device=self.shader.dev)
                pane = radii.masked_fill(inactive, -1e30)
                self.glass_masks.append((torch.as_tensor(~keep, device=self.shader.dev), opacity, pane))
        if len(self.glass_masks) < 2:
            return rgb
        faces = renderer.scene["Fg"]
        view = replace(views[0], intrinsics=tuple(message["intrinsics"]))
        result = background.float()
        self.passes.append("glass")
        radii = renderer.scene["cr"]
        original = radii.clone()
        try:
            for back in (True, False):
                for drop, opacity, pane in self.glass_masks:
                    radii.copy_(pane)
                    faces.copy_(self.shader.F.masked_fill(drop[:, None], 0))
                    v = replace(view, cull=-view.cull) if back else view
                    batch = renderer.prepare_views(Frame(0, poses, (v,)))
                    layer = renderer.render(batch, skip_color=True)[0]
                    vis = layer.depth_raw_bits[None] < opaque.depth_raw_bits
                    if not bool(vis.any()):
                        continue
                    color = self._shade_pass(layer, poses, camera[None], message)
                    # Approximate repeated draws through nested walls with a fractional extra layer.
                    mix = 1. - (1. - opacity) ** (4. / 3.)
                    result = torch.where(vis[..., None], torch.lerp(result, color.float(), mix), result)
        finally:
            radii.copy_(original)
            faces.copy_(self.shader.F)
        return torch.where(glass[..., None], result.round().to(torch.uint8), rgb)

    def _shade_pass(self, image, poses, camera, view, needed=None):
        ids = image.triangle_raw[None]
        if needed is not None:
            ids = ids.masked_fill(~needed, 2147483647)
        before = self.shader.ascendc_batches
        rgb, _ = self.shader.shade_batch(image.depth_raw_bits[None], ids, poses,
                                         camera, (tuple(view["intrinsics"]),), view["height"], view["width"])
        if self.shader.ascendc_batches != before + 1:
            raise RuntimeError("T4 did not run the fused shader")
        return rgb[0]
