"""Render the official cameras of a live SAPIEN 2 scene on an Ascend NPU.

The device work is done by the renderer already in this repository (``steward/npu``): its vendored
renderer package and the operator package built from it. This module adds only what that renderer
does not have, a live SAPIEN 2 scene source; the MuJoCo equivalent is
``steward_npu.renderer_tex``.

``Renderer(sim)`` builds the geometry and material pack of the scene once, from the simulator's own
visual meshes and the asset files, and then renders each frame from the live entity poses and the
live camera pose and intrinsics. The image is unlit textured clay, so it differs from SAPIEN's own
lit rasteriser; depth and the actor-level segmentation follow the simulator.

Environment (the first three are ``steward/npu``'s own):
  NPU_DEVICE               physical NPU card index (required)
  STEWARD_NPU_PYTHON       python with torch and torch_npu for the sidecar (default: this python)
  STEWARD_NPU_TEX_VENDOR   compiled operator package (default: the one under steward/npu/ascendsim)
  SX_NPU_RENDER_WORK       where the scene pack is written (default: a temp directory)
"""

import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from . import _materials, _textures
from ._bridge import Bridge
from ._geometry import Geometry, pose7  # noqa: F401 (pose7 is re-exported for callers)

# SAPIEN reports a camera pose in OpenGL axes; the renderer takes the OpenCV convention
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _asset_dirs():
    """The SimplerEnv asset directory and the robot description directory, from the installed package."""
    import mani_skill2_real2sim as ms2

    return Path(ms2.ASSET_DIR), Path(ms2.PACKAGE_ASSET_DIR) / "descriptions" / "googlerobot_description"


def _intrinsics(camera):
    K = np.asarray(camera.get_intrinsic_matrix(), np.float64)
    return [float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])]


class Renderer:
    """One renderer for a live SAPIEN 2 environment: serves T2 (``npu_tex``) and T3 (``tex_lit``)."""

    def __init__(self, sim, *, mode="npu_tex", benchmark="simplerenv", cull=1.0, cameras=None):
        self.sim = sim
        self.mode = mode
        self.benchmark = benchmark
        scene = sim._scene
        root = Path(tempfile.mkdtemp(prefix="sx_npu_render_", dir=os.environ.get("SX_NPU_RENDER_WORK")))
        self.root = root
        # the loader checks that meta.json names this episode, and keeps the pack format tag
        task, name = "live", "live_000"
        self.episode_id = f"live/{task}/{name}" if benchmark == "simplerenv" else f"{task}/{name}"
        pairs, scenes = root / "pairs", root / "scenes"
        src, dst = pairs / self.episode_id, scenes / self.episode_id
        src.mkdir(parents=True)
        self.geometry = Geometry(scene, benchmark=benchmark)
        cam_handles = cameras if cameras is not None else sim._cameras
        self._cam_handles = cam_handles
        cam_objs = {uid: handle.camera for uid, handle in cam_handles.items()}
        first_uid, first = next(iter(cam_objs.items()))
        if benchmark == "simplerenv":
            # one native capture at setup: the albedo of the textured parts (SAPIEN cannot read a texture back)
            scene.update_render()
            first.take_picture()
            segmentation = first.get_uint32_texture("Segmentation")[..., 1].astype(np.uint16)
            albedo = first.get_albedo_rgba()[..., :3].astype(np.float64)
            self.geometry.accumulate_albedo(segmentation, albedo)
        pack = self.geometry.finish(first.near)
        np.savez_compressed(src / "pack.npz", **pack)
        np.save(src / "ent_pose.npy", self.geometry.poses()[None].astype(np.float32))
        K = np.asarray(first.get_intrinsic_matrix(), np.float64)
        meta = dict(format=f"bench_pairs-{benchmark}-1", task=task, mode="live", ep=0, name=name,
                    num_frames=1, robot=getattr(sim, "robot_uid", "panda"),
                    cam=dict(name=first_uid, width=int(first.width), height=int(first.height), K=K.tolist(),
                             near=float(first.near), far=float(first.far)),
                    entities=self.geometry.ents, tris=int(len(pack["F"])), verts=int(len(pack["V"])),
                    frames=[dict(cam2world_gl=np.asarray(first.get_model_matrix(), np.float64).tolist(),
                                 K=K.tolist(), sim_step=0)])
        (src / "meta.json").write_text(json.dumps(meta))
        dst.mkdir(parents=True)
        checks = _materials.export(sim, str(src), str(dst), meta, benchmark=benchmark)
        if not checks.get("ok"):
            raise RuntimeError(f"scene export does not match the geometry pack: {checks}")
        if benchmark == "simplerenv":
            asset_dir, description_dir = _asset_dirs()
            _textures.resolve(str(dst), str(asset_dir), str(description_dir), str(scenes / "_textures"))
        else:
            _textures.resolve_maniskill2(str(dst), str(scenes / "_textures"))
        fused = benchmark == "simplerenv" and mode == "tex_lit" and os.getenv("SX_NPU_FUSED") == "1"
        self.pipeline = fused and os.getenv("SX_PIPELINE") == "1"
        if fused:
            from ._fused import convert

            convert(src / "pack.npz", dst)
        self.actor_ids = np.concatenate([[0], [int(e["sim_id"]) for e in self.geometry.ents]]).astype(np.int32)
        self.intrinsics = {uid: _intrinsics(camera) for uid, camera in cam_objs.items()}
        # one worker per image size: a worker renders a single resolution
        sizes = {}
        for uid, camera in cam_objs.items():
            sizes.setdefault((int(camera.height), int(camera.width)), []).append(uid)

        npu_src = os.environ.get("STEWARD_NPU_SRC")
        vendor = os.environ.get("STEWARD_NPU_TEX_VENDOR")
        if not npu_src:
            cand = Path(__file__).resolve().parents[3] / "npu" / "src"
            if cand.is_dir():
                npu_src = str(cand)
        if not npu_src or not vendor:
            if npu_src and npu_src not in sys.path:
                sys.path.insert(0, npu_src)
            import steward_npu
            from steward_npu.renderer_tex import paths

            npu_src = npu_src or str(Path(steward_npu.__file__).resolve().parents[1])
            vendor = vendor or str(paths.vendor_dir())

        # the sidecar starts under its own python, so it is told where steward_npu is
        os.environ.setdefault("STEWARD_NPU_SRC", npu_src)
        os.environ.setdefault("STEWARD_NPU_PYTHON", sys.executable)
        far_clip = float(first.far) if benchmark == "maniskill2" else 0.0
        self.bridges, self.runtime = {}, {}
        self.restore = None
        try:
            for (height, width), uids in sizes.items():
                init = {"pairs_root": str(pairs), "scenes_root": str(scenes), "episode_id": self.episode_id,
                        "benchmark": benchmark, "mode": mode, "far": far_clip, "fused": fused, "pipeline": self.pipeline,
                        "cameras": uids, "height": height, "width": width, "cull": cull,
                        "texture_map": None, "vendor": vendor,
                        "intrinsics": {uid: self.intrinsics[uid] for uid in uids}}
                bridge = Bridge(str(Path(__file__).with_name("run_worker.sh")), init, wait=not fused)
                for uid in uids:
                    self.bridges[uid] = bridge
            for size, uids in sizes.items():
                self.runtime[size] = self.bridges[uids[0]].await_ready()
        except BaseException:
            self.close()
            raise
        self.index = 0
        self.frame_ms = []
        self._cache = {}

    def _views(self, bridge):
        views = {}
        for name in bridge.cameras:
            camera = self._cam_handles[name].camera
            views[name] = {"intrinsics": _intrinsics(camera),
                           "world_from_camera": (np.asarray(camera.get_model_matrix(), np.float64)
                                                 @ GL_TO_CV).tolist()}
        return views

    def _capture(self, bridges):
        poses = self.geometry.poses()
        pose_key = poses.tobytes()
        pending = []
        for bridge in bridges:
            views = self._views(bridge)
            key = (pose_key, json.dumps(views, sort_keys=True))
            cached = self._cache.get(id(bridge))
            if cached is not None and cached[0] == key:
                continue
            started = time.perf_counter()
            bridge.submit(0, self.index, poses, views)
            self.index += 1
            pending.append((bridge, key, started))

        # Each resolution has its own worker and frame buffer. Consume every
        # response before the simulator can advance or reuse either buffer.
        for bridge, key, started in pending:
            frames, _timing = bridge.receive()
            self.frame_ms.append(1000 * (time.perf_counter() - started))
            self._cache[id(bridge)] = (key, dict(zip(bridge.cameras, frames, strict=True)))

    def _frame(self, uid):
        rgb, depth, segmentation = self._cache[id(self.bridges[uid])][1][uid]
        return (np.ascontiguousarray(rgb), np.ascontiguousarray(depth, dtype=np.float32),
                self.actor_ids[segmentation])

    def capture_report(self):
        """Describe completed RGB-D batches and each participating worker."""
        workers = []
        for bridge in dict.fromkeys(self.bridges.values()):
            if id(bridge) not in self._cache:
                raise RuntimeError("Missing SAPIEN 2 frames for a camera group")
            info = bridge.runtime
            if (info.get("physical_card") != os.environ["NPU_DEVICE"]
                    or info.get("cameras") != list(bridge.cameras) or info.get("fallback")):
                raise RuntimeError("Unexpected SAPIEN 2 camera worker")
            workers.append({key: info[key] for key in (
                "mode", "benchmark", "device", "ready", "using_ascendc", "cameras", "resolution",
            )})
        return dict(pipeline=os.environ["STEWARD_RENDER_PIPELINE"], captures=len(self.frame_ms),
                    pipelined=self.pipeline, workers=workers)

    def render_all(self):
        """Capture all resolutions from the same live pose snapshot."""
        self._capture(dict.fromkeys(self.bridges.values()))
        return {uid: self._frame(uid) for uid in self.bridges}

    def render(self, uid):
        """RGB uint8, metric depth float32, actor IDs int32."""
        self._capture([self.bridges[uid]])
        return self._frame(uid)

    def close(self):
        if self.restore is not None:
            self.restore()
            self.restore = None
        failures = []
        for bridge in set(self.bridges.values()):
            bridge.close()
            if bridge.init.get("fused") and bridge.worker.returncode:
                failures.append(bridge.worker.returncode)
        self.bridges.clear()
        if failures:
            raise RuntimeError(f"Fused render worker exit codes: {failures}")
