"""Per-episode RGB-D observation adapter for the SimplerEnv background overlay."""

from collections import OrderedDict

import cv2
import numpy as np


def foreground_ids(sim):
    excluded = {"ground", "goal_site", "", "arena", *sim.rgb_always_overlay_objects}
    ids = {a.id for a in sim.get_actors() if a.name not in excluded}
    ids.update(link.id for link in sim.agent.robot.get_links())
    for art in sim._scene.get_all_articulations():
        if art is not sim.agent.robot and art.name not in sim.rgb_always_overlay_objects:
            ids.update(link.id for link in art.get_links())
    return ids


class FastRGBD:
    """Build the final wrapped images once. Keep the uncomposited render cache immutable."""

    def __init__(self, sim, renderer):
        self.sim = sim
        self.renderer = renderer
        self.scene = sim._scene
        self.cameras = sim._cameras
        self.photo = sim.rgb_overlay_img
        self.names = tuple(sim.rgb_overlay_cameras)
        self.exclusions = tuple(sim.rgb_always_overlay_objects)
        if sim._obs_mode != "image" or sim.rgb_overlay_mode != "background" or self.photo is None:
            raise ValueError("SX_FAST_RGBD requires image observations and a background photo")
        if any(set(c.texture_names) != {"Color", "Position", "Segmentation"} for c in self.cameras.values()):
            raise ValueError("SX_FAST_RGBD requires Color, Position and Segmentation")
        ids = foreground_ids(sim)
        # A table indexed by actor ID, covering the renderer's entire ID domain.
        last = int(renderer.actor_ids.max())
        if renderer.actor_ids.min() < 0 or last > 1_000_000:
            raise ValueError("Invalid or sparse actor IDs")
        self.lookup = np.zeros(max(last + 1, 256), dtype=np.uint8)
        for i in ids:
            if 0 < i <= last:
                self.lookup[i] = 1
        self.photos = {}
        for uid in self.names:
            cam = self.cameras[uid].camera
            # Official overlay writes into a float32 Color texture *before* RGB quantization.
            color = cv2.resize(self.photo, (cam.width, cam.height)).astype(np.float32)
            self.photos[uid] = np.clip(color * 255, 0, 255).astype(np.uint8)

    def image(self, uid, frame):
        raw, depth, actor = frame
        if uid in self.photos:
            if len(self.lookup) == 256:
                keep = cv2.LUT(actor.astype(np.uint8), self.lookup)
            else:
                keep = self.lookup[actor]
            rgb = cv2.copyTo(raw, keep, self.photos[uid].copy())
        else:
            rgb = raw.copy()
        seg = np.zeros((*actor.shape, 4), dtype=np.uint32)
        # Preserve the adapter's actor-level convention, including channel 0.
        seg[..., 0] = seg[..., 1] = actor
        return OrderedDict(rgb=rgb, depth=depth.copy()[..., None], Segmentation=seg)

    def __call__(self):
        sim = self.sim
        if (sim._scene is not self.scene or sim._cameras is not self.cameras
                or sim.rgb_overlay_img is not self.photo or sim.rgb_overlay_mode != "background"
                or tuple(sim.rgb_overlay_cameras) != self.names
                or tuple(sim.rgb_always_overlay_objects) != self.exclusions):
            raise RuntimeError("Scene or overlay changed, rebuild the SimplerEnv renderer")
        sim.update_render()
        frames = self.renderer.render_all() if getattr(self.renderer, "pipeline", False) else {
            uid: self.renderer.render(uid) for uid in self.cameras
        }
        return OrderedDict(
            agent=sim._get_obs_agent(),
            extra=sim._get_obs_extra(),
            camera_param=sim.get_camera_params(),
            image=OrderedDict((uid, self.image(uid, frames[uid])) for uid in self.cameras),
        )
