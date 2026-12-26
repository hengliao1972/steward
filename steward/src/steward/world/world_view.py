"""World State view for the Steward console, rendered off the simulation thread.

The renderer keeps a private copy of the WSim model and data. Each frame copies the simulation
state under the WSim lock and renders the copy outside it, so the view never holds up physics or
sensor rendering. A changed entity set (the WSim recompiled its model) replaces the copy. Every
method must run on one thread, the view loop's, which owns the OpenGL renderers.
"""

from __future__ import annotations

from steward.assembly_profile import enabled as _assembly_enabled


import copy
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field

import mujoco

from steward.glrender import close_renderer, encode_image, free_camera
from steward.viewloop import ViewSettings
from steward.world.rendering import world_renderer
if _assembly_enabled():
    from steward.world.sim import HIDDEN_GROUP, WorldSim, shown_fingers
else:
    from steward.world.sim import HIDDEN_GROUP, WorldSim


@dataclass
class _ViewModel:
    model: mujoco.MjModel
    data: mujoco.MjData
    shadows: bool
    renderers: dict[tuple[int, int], mujoco.Renderer] = field(default_factory=dict)


class WorldViewRenderer:
    """Render the live pose using a private model for each requested appearance."""

    def __init__(self, sim: Callable[[], WorldSim | None], appearance: Callable[[], str]):
        self._sim = sim
        self._appearance = appearance
        self._source: mujoco.MjModel | None = None
        self._models: dict[str, _ViewModel] = {}

    def _view_model(self, sim: WorldSim, appearance: str) -> _ViewModel:
        with sim.lock:
            source = sim.model
            if self._source is not source:
                self.close()
                self._source = source
            cached = self._models.get(appearance)
            if cached is not None:
                return cached
            if appearance == sim.appearance:
                model, shadows, build = copy.deepcopy(source), sim.build.shadows, None
            else:
                build = sim.world_view_build(appearance)
        if build is not None:
            model, shadows = build.compile(), build.shadows
            # Appearance can change the geom and light tables. The kinematic tree must stay ordered
            # identically so the live poses can be copied without transplanting physics state.
            if (model.nq != source.nq or model.nmocap != source.nmocap or model.nbody != source.nbody
                    or model.njnt != source.njnt
                    or any(model.body(i).name != source.body(i).name for i in range(model.nbody))
                    or any(model.joint(i).name != source.joint(i).name
                           or model.jnt_type[i] != source.jnt_type[i] for i in range(model.njnt))):
                raise ValueError("World State appearance changed the kinematic tree")
        view = _ViewModel(model, mujoco.MjData(model), shadows)
        self._models[appearance] = view
        return view

    def render(self, settings: ViewSettings) -> tuple[bytes, str, dict]:
        """Render World State with the configured camera and display appearance."""
        sim = self._sim()
        if sim is None:
            raise RuntimeError("no episode is loaded")
        appearance = self._appearance()
        view = self._view_model(sim, appearance)
        model, data = view.model, view.data
        with sim.lock:
            if self._source is not sim.model:
                raise RuntimeError("world changed while preparing the view")
            model.body_pos[:] = sim.model.body_pos
            model.body_quat[:] = sim.model.body_quat
            if appearance == sim.appearance:
                model.geom_group[:] = sim.model.geom_group
                mujoco.mj_copyData(data, model, sim.data)
            else:
                data.qpos[:] = sim.data.qpos
                data.mocap_pos[:] = sim.data.mocap_pos
                data.mocap_quat[:] = sim.data.mocap_quat
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_camlight(model, data)
                for state, geom_ids in sim.cleaning.surfaces.values():
                    for mark, gid in zip(state["marks"], geom_ids, strict=True):
                        if mark["clean"]:
                            other = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, sim.model.geom(gid).name)
                            if other >= 0:
                                model.geom_group[other] = HIDDEN_GROUP
            template = sim.template
            walls = sim.cutaway_wall_bodies(settings.camera)
            fingers = sim.finger_display() if _assembly_enabled() else []
            if fingers and appearance != sim.appearance:
                fingers = [
                    (display, fixed, shift)
                    for d, f, shift in fingers
                    if (display := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, sim.model.geom(d).name)) >= 0
                    and (fixed := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, sim.model.geom(f).name)) >= 0
                ]
            t = sim.time
        key = (settings.width, settings.height)
        if key not in view.renderers:
            view.renderers[key] = world_renderer(model, settings.height, settings.width, scene=template)
        renderer = view.renderers[key]
        saved = {gid: int(model.geom_group[gid]) for gid, body in enumerate(model.geom_bodyid) if body in walls}
        try:
            for gid in saved:
                model.geom_group[gid] = HIDDEN_GROUP
            with shown_fingers(model, data, fingers) if _assembly_enabled() else nullcontext():
                renderer.update_scene(data, camera=free_camera(settings.camera))
                renderer.scene.flags[int(mujoco.mjtRndFlag.mjRND_SHADOW)] = view.shadows
                pixels = renderer.render()
        finally:
            for gid, group in saved.items():
                model.geom_group[gid] = group
        return encode_image(pixels, "jpeg"), "image/jpeg", {"t": round(t, 3), "appearance": appearance}

    def close(self) -> None:
        for view in self._models.values():
            for renderer in view.renderers.values():
                close_renderer(renderer)
        self._models.clear()
        self._source = None
