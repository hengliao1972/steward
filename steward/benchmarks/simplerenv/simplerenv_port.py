"""Steward robot port for SimplerEnv: a translator between Steward's HTTP robot port and one official SimplerEnv
Google Robot or WidowX visual-matching episode.

The episode is built and reset exactly as SimplerEnv's official evaluator does it
(``simpler_env/evaluation/maniskill2_evaluator.py``: ``build_maniskill2_env(env_name, **additional_env_build_kwargs,
obs_mode="rgbd", robot, sim_freq, control_mode, control_freq, max_episode_steps, scene_name,
camera_cfgs={"add_segmentation": True}, rgb_overlay_path)`` then ``env.reset(options={"robot_init_options": ...,
"obj_init_options": ...})``), with the episode grid of the official scripts:

  Google Robot (``simplerenv-google-robot``, 3 Hz, 80 steps, ``overhead_camera`` 640x512):
    coke_h / coke_v / coke_s          scripts/rt1_pick_coke_can_visual_matching.sh  (4 urdf versions x 5 x 5)
    move_near                         scripts/rt1_move_near_visual_matching.sh      (4 urdf versions x 60 episodes)

  WidowX 250s (``simplerenv-widowx``, 5 Hz, 60 / 120 steps, ``3rd_view_camera`` 640x480):
    widowx_spoon_on_towel             PutSpoonOnTableClothInScene-v0                   (24 episodes)
    widowx_carrot_on_plate            PutCarrotOnPlateInScene-v0                       (24 episodes)
    widowx_stack_cube                 StackGreenCubeOnYellowCubeBakedTexInScene-v0     (24 episodes)
    widowx_put_eggplant_in_basket     PutEggplantInBasketScene-v0                      (24 episodes)

The port only translates:

  /sensors, /sensors/rgbd, /camera/rgb   the official observation: ``overhead_camera`` / ``3rd_view_camera`` RGB
                                         (with SimplerEnv's real-image overlay) and depth; proprioception (official
                                         qpos and tcp_pose) re-expressed in Steward's planar terms plus the real joints
  /sensors/kinematics                    joint encoders; the official camera is its own reference camera (single camera)
  /identity                              the real robot: ``simplerenv-google-robot`` or ``simplerenv-widowx``
  /command                               Planar arm, base-frame TCP pose (4x4) or delta, and gripper -> official action
                                         (``ee_align`` / ``ee_align2`` pose delta + gripper); a base command that only
                                         turns the heading turns the vertical plane the planar targets are expressed in
                                         (the real root stays fixed); a base translation and anything else get HTTP 400
  /clock/wait                            whole official env.step calls at 3 Hz (Google) or 5 Hz (WidowX); after
                                         max_episode_steps HTTP 409
  evaluator channel                      info["success"] of every env.step, to $STEWARD_EVAL_FD if set, else
                                         <out>/eval.json (success only in the final record: at max_episode_steps or
                                         on SIGTERM)

The port adds no motion, camera, gain, retry or clamp. ADAPTER_AUDIT.md (staging) lists every translation it makes.

Rendering (``STEWARD_BENCH_RENDERER``):
  native        SAPIEN 2's own renderer: the NVIDIA Vulkan driver on GPU hosts, Mesa lavapipe (CPU Vulkan) on
                CPU-only and NPU hosts (select the driver with ``VK_ICD_FILENAMES``)
  npu_tex       the official camera's textures (Color, Position, Segmentation) drawn on an Ascend NPU by
                ``npu_renderer`` (this directory), over the renderer vendored in ``steward/npu``
                (optional package, NPU hosts) at the camera's own pose, intrinsics and size; SimplerEnv's own
                observation code, overlay included, runs on them unchanged (see RENDERER_INTERFACE.md). Not
                comparable with official native numbers.

Run:  python simplerenv_port.py --key coke_h --idx 12 --port 20961 --out OUT
      python simplerenv_port.py --key widowx_spoon_on_towel --idx 0 --port 20961 --out OUT
Environment (defaults in brackets):
  STEWARD_BODY [auto by --key]             body profile id (simplerenv-google-robot | simplerenv-widowx)
  SX_ROBOT [auto]                          auto | google_robot | widowx (also ``--robot``)
  STEWARD_PROFILE_DIR [auto]               directory holding <id>.yaml; auto = the first ``steward/embodiments/generated``
                                           or ``embodiments/generated`` found walking up from this file
  STEWARD_EVAL_FD [unset]                  evaluator pipe; unset = <out>/eval.json
  SIMPLER_ASSET_DIR [unset]                optional override for ``MS2_REAL2SIM_ASSET_DIR`` before importing ms2
  SIMPLER_OVERLAY_DIR [<ManiSkill2_real2sim ASSET_DIR>/real_inpainting]   official real-image overlays
  SX_FRAME_DT [0.25]                       sim seconds between evaluation video frames; 0 = no frames
  STEWARD_BENCH_RENDERER [native]          native | npu_tex | tex_lit | torch_render | module:factory
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import signal
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

# Allow overriding SimplerEnv asset dir even when launcher wrappers pre-set MS2_REAL2SIM_ASSET_DIR.
if os.environ.get("SIMPLER_ASSET_DIR"):
    os.environ["MS2_REAL2SIM_ASSET_DIR"] = os.environ["SIMPLER_ASSET_DIR"]

if __name__ == "__main__" and not os.getenv("STEWARD_RENDER_REQUESTED"):
    import sys

    ports = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robot_ports")
    if os.path.isfile(os.path.join(ports, "renderer_factory.py")):
        sys.path.insert(0, ports)
        from renderer_factory import configure_port

        configure_port("simplerenv")
    elif os.getenv("STEWARD_BENCH_RENDERER") == "auto":
        import warnings

        warnings.warn("Standalone SimplerEnv uses native rendering", RuntimeWarning)
        os.environ["STEWARD_BENCH_RENDERER"] = "native"

import numpy as np
from transforms3d.quaternions import mat2quat, quat2mat

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- official episode grid (SimplerEnv scripts/*.sh and simpler_env/evaluation) --------------------------------
GOOGLE = dict(robot="google_robot_static", control_freq=3, sim_freq=513, max_episode_steps=80,
              # simpler_env/utils/env/env_builder.py get_robot_control_mode("google_robot_static", ...)
              control_mode="arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner")
WIDOWX = dict(control_freq=5, sim_freq=500,
              control_mode="arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos")
URDF_VERSIONS = [None, "recolor_tabletop_visual_matching_1", "recolor_tabletop_visual_matching_2",
                 "recolor_cabinet_visual_matching_1"]  # urdf_version_arr, in script order
COKE_OPTIONS = {"coke_h": "lr_switch", "coke_v": "laid_vertically", "coke_s": "upright"}
WIDOWX_TASKS = {
    "widowx_spoon_on_towel": dict(
        env_name="PutSpoonOnTableClothInScene-v0", robot="widowx", max_episode_steps=60,
        scene_name="bridge_table_1_v1", overlay="bridge_real_eval_1.png",
        robot_xy=(0.147, 0.028), robot_rpy=(0.0, 0.0, 0.0),
    ),
    "widowx_carrot_on_plate": dict(
        env_name="PutCarrotOnPlateInScene-v0", robot="widowx", max_episode_steps=60,
        scene_name="bridge_table_1_v1", overlay="bridge_real_eval_1.png",
        robot_xy=(0.147, 0.028), robot_rpy=(0.0, 0.0, 0.0),
    ),
    "widowx_stack_cube": dict(
        env_name="StackGreenCubeOnYellowCubeBakedTexInScene-v0", robot="widowx", max_episode_steps=60,
        scene_name="bridge_table_1_v1", overlay="bridge_real_eval_1.png",
        robot_xy=(0.147, 0.028), robot_rpy=(0.0, 0.0, 0.0),
    ),
    "widowx_put_eggplant_in_basket": dict(
        env_name="PutEggplantInBasketScene-v0", robot="widowx_sink_camera_setup", max_episode_steps=120,
        scene_name="bridge_table_1_v2", overlay="bridge_sink.png",
        robot_xy=(0.127, 0.06), robot_rpy=(0.0, 0.0, 0.0),
    ),
}
KEYS = ("coke_h", "coke_v", "coke_s", "move_near", *WIDOWX_TASKS)


def episodes(key: str) -> list[dict]:
    """Episodes of one official script, in the order the script and evaluator loop over them."""
    out = []
    if key in COKE_OPTIONS:  # rt1_pick_coke_can_visual_matching.sh
        for u in URDF_VERSIONS:
            for ox in np.linspace(-0.35, -0.12, 5):  # --obj-init-x -0.35 -0.12 5
                for oy in np.linspace(-0.02, 0.42, 5):  # --obj-init-y -0.02 0.42 5
                    out.append({**GOOGLE, "env_name": "GraspSingleOpenedCokeCanInScene-v0",
                                "scene_name": "google_pick_coke_can_1_v4", "overlay": "google_coke_can_real_eval_1.png",
                                "robot_xy": (0.35, 0.20), "robot_rpy": (0.0, 0.0, 0.0),
                                "obj": {"init_xy": [float(ox), float(oy)]},
                                "kw": {COKE_OPTIONS[key]: True, "urdf_version": u}})
    elif key == "move_near":  # rt1_move_near_visual_matching.sh
        for u in URDF_VERSIONS:
            for e in range(0, 60):  # --obj-variation-mode episode --obj-episode-range 0 60
                out.append({**GOOGLE, "env_name": "MoveNearGoogleBakedTexInScene-v0",
                            "scene_name": "google_pick_coke_can_1_v4", "overlay": "google_move_near_real_eval_1.png",
                            "robot_xy": (0.35, 0.21), "robot_rpy": (0.0, 0.0, -0.09),
                            "obj": {"episode_id": e}, "kw": {"urdf_version": u}})
    elif key in WIDOWX_TASKS:
        task = WIDOWX_TASKS[key]
        for e in range(0, 24):
            out.append({**WIDOWX, **task, "obj": {"episode_id": e}, "kw": {}})
    else:
        raise KeyError(f"key must be one of {KEYS}")
    return out


def overlay_dir() -> str:
    if os.environ.get("SIMPLER_OVERLAY_DIR"):
        return os.environ["SIMPLER_OVERLAY_DIR"]
    from mani_skill2_real2sim import ASSET_DIR
    return os.path.join(str(ASSET_DIR), "real_inpainting")


def build_env(ep: dict):
    """maniskill2_evaluator.run_maniskill2_eval_single_episode: env build and reset, unchanged."""
    import sapien.core as sapien
    from transforms3d.euler import euler2quat
    import mani_skill2_real2sim.envs  # noqa: F401  (registers the envs)
    from simpler_env.utils.env.env_builder import build_maniskill2_env

    env = build_maniskill2_env(
        ep["env_name"], **ep["kw"], obs_mode="rgbd", robot=ep["robot"], sim_freq=ep["sim_freq"],
        control_mode=ep["control_mode"], control_freq=ep["control_freq"],
        max_episode_steps=ep["max_episode_steps"] * (IDLE_HORIZON_FACTOR if STEP_COUNT == "motion" else 1),
        scene_name=ep["scene_name"], camera_cfgs={"add_segmentation": True},
        rgb_overlay_path=os.path.join(overlay_dir(), ep["overlay"]))
    # argparse.py: robot_init_quats = (Pose(q=euler2quat(r, p, y)) * Pose(q=robot_init_rot_quat_center)).q, center 0 0 0 1
    q = (sapien.Pose(q=euler2quat(*ep["robot_rpy"])) * sapien.Pose(q=[0, 0, 0, 1])).q
    opts = {"robot_init_options": {"init_xy": np.array(ep["robot_xy"]), "init_rot_quat": q},
            "obj_init_options": ({"init_xy": np.array(ep["obj"]["init_xy"])} if "init_xy" in ep["obj"]
                                 else {"episode_id": ep["obj"]["episode_id"]})}
    obs, _info = env.reset(options=opts)
    return env, obs


# ---- renderer --------------------------------------------------------------------------------------------------
def _parse_renderer_spec(raw: str | None = None) -> tuple[str, str]:
    """Return ``(canonical_mode, raw_spec)``. Lazily uses ``robot_ports.renderer_factory`` if present."""
    spec = (raw if raw is not None else os.environ.get("STEWARD_BENCH_RENDERER", "native")).strip() or "native"
    if spec.lower() == "t4":
        raise SystemExit("SimplerEnv does not support T4. Select native, npu_tex, tex_lit or a plugin.")
    try:
        import sys

        rp_dir = os.path.join(os.path.dirname(HERE), "robot_ports")
        if rp_dir not in sys.path:
            sys.path.append(rp_dir)
        from renderer_factory import parse_renderer  # type: ignore[import-not-found]
        parsed = parse_renderer(spec)
        if isinstance(parsed, tuple) and len(parsed) == 2:
            kind, canon = parsed
            return ("tex_lit" if kind == "torch_render" else kind), canon
    except Exception:
        pass
    low = spec.lower()
    if low == "native":
        return "native", "native"
    if low in ("npu_tex", "t2", "npu"):
        return "npu_tex", spec
    if low in ("tex_lit", "t3", "lit", "torch_render"):
        return "tex_lit", spec
    if ":" in spec:
        return "plugin", spec
    raise SystemExit(f"STEWARD_BENCH_RENDERER={spec!r}: expected native, npu_tex, tex_lit, torch_render, or module:factory")


def _load_plugin(spec: str, env):
    import importlib
    import inspect

    mod_name, fn_name = spec.split(":", 1)
    fn = getattr(importlib.import_module(mod_name), fn_name)
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values()
              if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    if len(params) >= 2:
        return fn(env, list(env.unwrapped._cameras))
    return fn(env)


def renderer_name() -> str:
    mode, spec = _parse_renderer_spec()
    return spec if mode == "plugin" else mode


class NpuRenderCamera:
    """Stands in for one official ManiSkill2 camera (same uid, SAPIEN camera, pose, intrinsics and size); only the
    textures come from the selected renderer. ``get_params`` is the official camera's."""

    def __init__(self, official, renderer):
        self._official, self._renderer = official, renderer
        self.uid, self.camera, self.texture_names = official.uid, official.camera, official.texture_names
        self.captures = 0

    def take_picture(self):
        pass  # drawn on get_images, from the poses of that moment

    def get_images(self, take_picture=False):
        out = self._renderer.render(self.uid) if hasattr(self._renderer, "render") else self._renderer(self.uid)
        if len(out) == 3:
            rgb, depth, actor = out
        else:
            rgb, depth = out
            actor = np.zeros(depth.shape, dtype=np.int32)
        depth = np.asarray(depth, dtype=np.float32)
        h, w = depth.shape
        hit = depth > 0
        images = {}
        if "Color" in self.texture_names:
            color = np.ones((h, w, 4), np.float32)
            color[..., :3] = np.asarray(rgb, dtype=np.float32) / 255.0
            images["Color"] = color
        if "Position" in self.texture_names:
            # SAPIEN's Position texture: camera-space point (OpenGL axes); depth = -z; w = 1 where nothing is hit
            fx, fy, cx, cy = (lambda K: (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))(np.asarray(self.camera.get_intrinsic_matrix()))
            u, v = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
            pos = np.zeros((h, w, 4), np.float32)
            pos[..., 0] = (u - cx) / fx * depth
            pos[..., 1] = -(v - cy) / fy * depth
            pos[..., 2] = -depth
            pos[..., 3] = np.where(hit, 0.0, 1.0)
            images["Position"] = pos
        if "Segmentation" in self.texture_names:
            seg = np.zeros((h, w, 4), np.uint32)
            seg[..., 0] = seg[..., 1] = np.asarray(actor, dtype=np.uint32)  # actor-level ids in both channels
            images["Segmentation"] = seg
        # Count completed observations even when an unchanged scene reuses the worker's previous frame.
        self.captures += 1
        return images

    def get_params(self):
        return self._official.get_params()

    def __getattr__(self, name):
        return getattr(self._official, name)


def _refresh_obs(env):
    import gymnasium as gym

    U = env.unwrapped
    chain, e = [], env
    while isinstance(e, gym.Wrapper):
        chain.append(e)
        e = e.env
    obs = U.get_obs()
    for w in reversed(chain):
        if isinstance(w, gym.ObservationWrapper):
            obs = w.observation(obs)
    return obs


def _collect_scene_render_parts(scene) -> list[tuple[str, int, int, int]]:
    """Collect ``(entity_name, shape_idx, verts, tris)`` in exact ``_materials.export`` part order."""
    ents = [(a, "actor", "") for a in scene.get_all_actors()]
    for art in scene.get_all_articulations():
        ents += [(l, "link", art.name) for l in art.get_links()]
    parts = []
    for actor, _kind, _art in ents:
        ent_parts = []
        for vb in actor.get_visual_bodies():
            for si, sh in enumerate(vb.get_render_shapes()):
                idx = np.asarray(sh.mesh.indices, np.int64).reshape(-1, 3)
                if len(idx) == 0:
                    continue
                verts = np.asarray(sh.mesh.vertices, np.float64)
                ent_parts.append((actor.name, si, int(len(verts)), int(len(idx))))
        parts.extend(ent_parts)
    return parts


def _glb_image_records(glb_path: str):
    """Extract embedded GLB images and per-primitive ``(verts, tris) -> (baseColor_img, emissive_img)``."""
    import hashlib
    import struct

    raw_bytes = open(glb_path, "rb").read()
    magic, _ver, _length = struct.unpack_from("<4sII", raw_bytes, 0)
    if magic != b"glTF":
        raise RuntimeError(f"not a glb container: {glb_path}")
    off, js, binc = 12, None, None
    while off < len(raw_bytes):
        chunk_len, chunk_type = struct.unpack_from("<I4s", raw_bytes, off)
        chunk = raw_bytes[off + 8: off + 8 + chunk_len]
        if chunk_type == b"JSON":
            js = json.loads(chunk)
        elif chunk_type == b"BIN\x00":
            binc = chunk
        off += 8 + chunk_len
    from PIL import Image

    imgs = []
    for im in (js or {}).get("images", []):
        bv = js["bufferViews"][im["bufferView"]]
        blob = binc[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
        size = Image.open(io.BytesIO(blob)).size
        mime = im.get("mimeType", "image/png")
        imgs.append((blob, mime, size, hashlib.md5(blob).hexdigest()[:16]))

    textures = (js or {}).get("textures", [])
    materials = (js or {}).get("materials", [])
    accessors = (js or {}).get("accessors", [])

    def _tex_img(tex_ref):
        if not isinstance(tex_ref, dict) or "index" not in tex_ref:
            return None
        ti = tex_ref["index"]
        if ti < 0 or ti >= len(textures):
            return None
        return textures[ti].get("source")

    prim_map: dict[tuple[int, int], list[dict]] = {}
    for mesh in (js or {}).get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes") or {}
            pos_i = attrs.get("POSITION")
            idx_i = prim.get("indices")
            if pos_i is None or idx_i is None:
                continue
            nv = int(accessors[pos_i]["count"])
            nt = int(accessors[idx_i]["count"]) // 3
            mi = prim.get("material")
            mat = materials[mi] if mi is not None and 0 <= mi < len(materials) else {}
            pbr = mat.get("pbrMetallicRoughness") or {}
            prim_map.setdefault((nv, nt), []).append({
                "diffuse": _tex_img(pbr.get("baseColorTexture")),
                "emis_tex": _tex_img(mat.get("emissiveTexture")),
            })
    return imgs, prim_map


def _resolve_widowx_textures(scene_dir: str, data: str, texdir: str, parts_info: list[tuple[str, int, int, int]]):
    """Resolve embedded multi-image GLB materials cleanly per render shape for WidowX scenes."""
    os.makedirs(texdir, exist_ok=True)
    with open(os.path.join(scene_dir, "materials.json")) as f:
        M = json.load(f)
    with open(os.path.join(scene_dir, "lights.json")) as f:
        L = json.load(f)
    tp_path = os.path.join(scene_dir, "texpack.npz")
    mats = M["materials"]

    part_shape: dict[int, tuple[str, int, int, int]] = {}
    if os.path.isfile(tp_path):
        with np.load(tp_path) as tp:
            tp_arr = {k: tp[k].copy() for k in tp.files}
        tri_mat = tp_arr["tri_mat"]
        tri_part = tp_arr["tri_part"]
        seen_mat_part: dict[int, int] = {}
        changed_tm = False
        for pid in np.unique(tri_part):
            pid_int = int(pid)
            mask = tri_part == pid
            mi = int(tri_mat[mask][0])
            md = mats[mi]
            has_emb = any(md.get(s) is not None and not md[s].get("file") for s in ("diffuse", "emis_tex"))
            if not has_emb:
                continue
            if mi not in seen_mat_part:
                seen_mat_part[mi] = pid_int
                if 0 <= pid_int < len(parts_info):
                    part_shape[mi] = parts_info[pid_int]
            elif seen_mat_part[mi] != pid_int:
                new_mi = len(mats)
                clone = json.loads(json.dumps(md))
                mats.append(clone)
                tri_mat[mask] = new_mi
                changed_tm = True
                if 0 <= pid_int < len(parts_info):
                    part_shape[new_mi] = parts_info[pid_int]
        if changed_tm:
            tp_arr["tri_mat"] = tri_mat
            tmp = os.path.join(scene_dir, "texpack.tmp.npz")
            np.savez_compressed(tmp, **tp_arr)
            os.replace(tmp, tp_path)

    glb_cache = {}
    notes = []
    for mi, m in enumerate(mats):
        for slot in ("diffuse", "emis_tex"):
            t = m.get(slot)
            if t is None or t.get("file"):
                continue
            ent = m["first_entity"]
            if ent == "arena":
                glb = os.path.join(data, "hab2_bench_assets/stages", L["scene_name"] + ".glb")
            else:
                glb = os.path.join(data, "custom/models", ent, "textured.glb")
            if not os.path.isfile(glb):
                raise RuntimeError(f"no glb for {ent}: {glb}")
            if glb not in glb_cache:
                glb_cache[glb] = _glb_image_records(glb)
            imgs, prim_map = glb_cache[glb]
            picked = None
            sinfo = part_shape.get(mi)
            if sinfo is not None:
                _ename, _si, nv, nt = sinfo
                for rec in prim_map.get((nv, nt), ()):
                    img_idx = rec.get(slot)
                    if img_idx is not None and 0 <= img_idx < len(imgs):
                        cand = imgs[img_idx]
                        if cand[2] == (t["w"], t["h"]):
                            picked = cand
                            break
            if picked is None:
                cands = [im for im in imgs if im[2] == (t["w"], t["h"])]
                if len(cands) != 1:
                    raise RuntimeError(f"{ent}: {len(cands)} images of size {t['w']}x{t['h']} in {glb}")
                picked = cands[0]
            raw, mime, _sz, md5 = picked
            ext = {"image/png": "png", "image/jpeg": "jpg"}[mime]
            fn = os.path.join(os.path.abspath(texdir), f"{md5}_{t['w']}x{t['h']}.{ext}")
            if not os.path.exists(fn):
                with open(fn, "wb") as f:
                    f.write(raw)
            t["file"] = fn
            notes.append(dict(entity=ent, slot=slot, glb=glb, file=fn))
    M["resolve"] = dict(tool="simplerenv_port (widowx multi-image glb resolver)", filled=notes)
    with open(os.path.join(scene_dir, "materials_resolved.json"), "w") as f:
        json.dump(M, f)
    return notes


def use_npu_renderer(env, *, mode: str = "npu_tex"):
    """Swap every official camera for its NPU stand-in (``npu_tex`` T2 or ``tex_lit`` T3) and refresh obs."""
    from npu_renderer import Renderer, _textures

    U = env.unwrapped
    if str(getattr(U, "robot_uid", "")).startswith("widowx"):
        parts_info = _collect_scene_render_parts(U._scene)
        orig_resolve = _textures.resolve

        def _widowx_resolve(scene_dir, data, desc, texdir):
            return _resolve_widowx_textures(scene_dir, data, texdir, parts_info)

        _textures.resolve = _widowx_resolve
        try:
            renderer = Renderer(U, mode=mode, benchmark="simplerenv")
        finally:
            _textures.resolve = orig_resolve
    else:
        renderer = Renderer(U, mode=mode, benchmark="simplerenv")
    U._cameras = {uid: NpuRenderCamera(cam, renderer) for uid, cam in U._cameras.items()}
    return renderer, _refresh_obs(env)


def use_plugin_renderer(env, spec: str):
    """Swap every official camera for a ``module:factory`` plugin renderer and refresh obs."""
    U = env.unwrapped
    renderer = _load_plugin(spec, env)
    U._cameras = {uid: NpuRenderCamera(cam, renderer) for uid, cam in U._cameras.items()}
    return renderer, _refresh_obs(env)


# ---- body profile ---------------------------------------------------------------------------------------------
def find_profile(body: str) -> str:
    root = os.environ.get("STEWARD_PROFILE_DIR")
    if root:
        path = os.path.join(root, body + ".yaml")
        if not os.path.isfile(path):
            raise SystemExit(f"no profile {path}")
        return path
    d = HERE
    while True:
        for rel in (("steward", "embodiments", "generated"), ("embodiments", "generated")):
            path = os.path.join(d, *rel, body + ".yaml")
            if os.path.isfile(path):
                return path
        parent = os.path.dirname(d)
        if parent == d:
            raise SystemExit(f"profile {body}.yaml not found above {HERE}; set STEWARD_PROFILE_DIR")
        d = parent


def _load_profile(body: str) -> tuple[str, dict]:
    path = find_profile(body)
    with open(path) as f:  # generated profiles are JSON text (also valid YAML)
        prof = json.load(f)
    if prof.get("id") != body:
        raise SystemExit(f"{path}: id {prof.get('id')!r} != {body!r}")
    if not prof["base"].get("fixedRoot"):
        raise SystemExit(f"this port supports fixed-root profiles only ({body})")
    return path, prof


PLANAR = ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch")  # Steward planar-arm targets this port translates
# Steward turns a fixed root "in place": a base command that only changes the heading. The real root does not
# move; the heading is the direction of the vertical plane the planar-arm targets are expressed in, about the
# profile pivot, and it turns at this rate. A base command that translates is refused.
HEADING_SPEED = 0.8  # rad/s
BASE_TRANSLATION_TOL = 0.02  # m
FINGERS = ("joint_finger_right", "joint_finger_left")
FINGER_EMPTY = 1.07  # rad: where the Google Robot's fingers stop when they close on nothing (measured in this env)
FINGER_MARGIN = 0.08  # rad short of FINGER_EMPTY that counts as stopped on an object
WIDOWX_FINGERS = ("left_finger", "right_finger")
WIDOWX_FINGER_CLOSED_REF = 0.015  # m: URDF lower limit where WidowX fingers meet on nothing
WIDOWX_HOLD_GAP = 0.0025  # m total residual gap across both fingers that counts as holding an object
WIDOWX_FINGER_SETTLE = 0.0004  # m total gap change over one 5 Hz control step below which fingers stopped
WIDOWX_GRIP_SETTLE_STEPS = 8
# Step counting. "all" (default): every env.step counts against the official max_episode_steps, as in the official
# evaluator. "motion": a step counts only while the robot is commanded to move (arm short of its target, heading
# turning, gripper changing); steps in which it stands still while Steward observes are simulated but not counted,
# the way the official evaluator does not charge a policy for its inference time. The simulation itself then runs
# for at most IDLE_HORIZON_FACTOR times the official step count. Scores under "motion" are not official numbers.
STEP_COUNT = os.environ.get("SX_STEP_COUNT", "all")
if STEP_COUNT not in ("all", "motion"):
    raise SystemExit(f"SX_STEP_COUNT must be 'all' or 'motion', got {STEP_COUNT!r}")
IDLE_HORIZON_FACTOR = 10
ARM_AT_TARGET_M, ARM_AT_TARGET_RAD = 0.003, 0.02  # pose error under which the arm counts as standing at its target
GRIP_SETTLE_STEPS = 6  # official control steps a gripper command may take before it returns (2 s at 3 Hz)
FINGER_SETTLE = 0.01  # rad: mean finger change over one control step below which the fingers have stopped
TOOL_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])  # TCP approach axis -> world down
EVAL_W, EVAL_H = 320, 256  # overhead camera frame in the evaluation video (official 640x512, halved)


class Unsupported(ValueError):
    """A Steward command with no translation into the official action space (HTTP 400)."""


class EpisodeOver(RuntimeError):
    """The official max_episode_steps are done (HTTP 409)."""


def _rotvec(R):
    """Axis-angle vector of a rotation matrix."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(np.asarray(R, dtype=float)).as_rotvec()


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class EvalSink:
    def __init__(self, out: str):
        self.out = out
        fd = os.environ.get("STEWARD_EVAL_FD")
        self.f = os.fdopen(int(fd), "w", buffering=1) if fd else None

    def write(self, rec: dict) -> None:
        if self.f is not None:
            try:
                self.f.write(json.dumps(rec) + "\n")
            except OSError:
                pass
            return
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))


class SimplerPort:
    """Translator between Steward's robot port and one official SimplerEnv episode (official controller, camera)."""

    def __init__(self, key: str, idx: int, out: str, frame_dt: float = 0.25, robot: str | None = None):
        self.key, self.idx, self.out, self.frame_dt = key, idx, out, frame_dt
        grid = episodes(key)
        if type(idx) is not int or not 0 <= idx < len(grid):
            raise ValueError(f"Expected {key} idx in [0, {len(grid)})")
        self.ep = grid[idx]
        self.robot_kind = "widowx" if str(self.ep["robot"]).startswith("widowx") else "google_robot"
        req_robot = (robot if robot is not None else os.environ.get("SX_ROBOT", "auto")).strip().lower() or "auto"
        if req_robot not in ("auto", "google_robot", "widowx"):
            raise SystemExit(f"unsupported --robot / SX_ROBOT {req_robot!r}; expected 'auto', 'google_robot', or 'widowx'")
        if req_robot != "auto" and req_robot != self.robot_kind:
            raise SystemExit(
                f"requested robot {req_robot!r} disagrees with task {key!r} (official robot {self.ep['robot']!r})"
            )
        default_body = "simplerenv-widowx" if self.robot_kind == "widowx" else "simplerenv-google-robot"
        env_body = os.environ.get("STEWARD_BODY", "").strip()
        target_body = env_body or default_body
        if env_body == "simplerenv-google-robot" and self.robot_kind == "widowx":
            raise SystemExit(f"STEWARD_BODY={env_body!r} cannot run WidowX task {key!r}; use 'simplerenv-widowx' or unset")
        if env_body == "simplerenv-widowx" and self.robot_kind != "widowx":
            raise SystemExit(f"STEWARD_BODY={env_body!r} cannot run Google Robot task {key!r}; use 'simplerenv-google-robot' or unset")
        self.profile_path, self.body = _load_profile(target_body)
        self.body_id = str(self.body["id"])
        self.is_widowx = self.robot_kind == "widowx"
        early = os.environ.get("SX_STOP_ON_SUCCESS", "0")
        if early not in ("0", "1") or (early == "1" and (self.is_widowx or STEP_COUNT != "all")):
            raise SystemExit("SX_STOP_ON_SUCCESS must be 0 or 1; 1 requires Google Robot with SX_STEP_COUNT=all")
        self.stop_on_success = early == "1"
        arm_p = self.body["arms"][0]
        self.tool_offset = float(arm_p["tool_offset"])
        self.lateral = float(arm_p["lateral"])
        self.pivot = (float(self.body["base"]["pivot"][0]), float(self.body["base"]["pivot"][1]))
        self.tool_down = np.asarray((arm_p.get("tcp") or {}).get("tool_down") or TOOL_DOWN, dtype=float)
        self.frame_base_link = self.body["base"].get("frame") == "base_link"
        self.fingers = WIDOWX_FINGERS if self.is_widowx else FINGERS
        camera, = self.body["cameras"]
        self.cam = camera["id"]
        self.eval_w, self.eval_h = (320, 240) if self.is_widowx else (EVAL_W, EVAL_H)

        os.makedirs(out, exist_ok=True)
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
        self.sink = EvalSink(out)
        self.env, self.obs = build_env(self.ep)
        self.renderer_mode, self.renderer_spec = _parse_renderer_spec()
        self.renderer = self.renderer_spec if self.renderer_mode == "plugin" else self.renderer_mode
        self.npu_render = None
        if self.renderer_mode in ("npu_tex", "tex_lit"):
            self.npu_render, self.obs = use_npu_renderer(self.env, mode=self.renderer_mode)
        elif self.renderer_mode == "plugin":
            self.npu_render, self.obs = use_plugin_renderer(self.env, self.renderer_spec)
        U = self.U = self.env.unwrapped
        self.S = U._scene
        self.instruction = U.get_language_instruction()
        self.max_steps = int(self.ep["max_episode_steps"])
        self.over = False
        self.dt = 1.0 / float(self.ep["control_freq"])
        self.cam_obj = U._cameras[self.cam].camera
        if (self.cam_obj.width, self.cam_obj.height) != (camera["width"], camera["height"]):
            raise ValueError(f"Camera size disagrees with {self.body_id} profile for {self.cam}")
        self.robot = U.agent.robot
        self.joint_names = [j.name for j in self.robot.get_active_joints()]
        self.finger_idx = [self.joint_names.index(n) for n in self.fingers]
        root = self.robot.get_pose()  # fixed root (google_robot_static on floor, widowx on tabletop)
        self.root_p, self.root_R = np.asarray(root.p, float), quat2mat(root.q)
        yaw0 = math.atan2(self.root_R[1, 0], self.root_R[0, 0])
        self.R0 = _rz(yaw0)  # Steward's planar frame: the root's heading, about the profile pivot
        self.p0 = self.root_p + self.root_R @ np.array([self.pivot[0], self.pivot[1], 0.0])
        if not self.frame_base_link:
            self.p0[2] = 0.0
        self.arm_goal, self.arm_cmd = None, {}
        self.grip_steps = WIDOWX_GRIP_SETTLE_STEPS if self.is_widowx else 2
        self.finger_prev = self._finger_metric() if self.is_widowx else 0.0
        self.heading, self.heading_target = 0.0, 0.0  # of the planar-arm plane, relative to the root's own heading
        self.closed, self.grip_pending = False, 0.0
        self.t, self.steps, self.sim_steps = 0.0, 0, 0  # steps: counted against max_steps; sim_steps: every env.step
        self.success_now = False
        self.n_frames, self.next_frame, self.telemetry_frames = 0, 0.0, 0
        if self.frame_dt > 0:
            self._frame()
        self._dump()

    # ---- robot-side state (official proprioception, re-expressed in Steward's planar terms) --------------------
    def _finger_metric(self) -> float:
        q = np.asarray(self.obs["agent"]["qpos"], float)[self.finger_idx]
        if self.is_widowx:
            return float((q - WIDOWX_FINGER_CLOSED_REF).sum())
        return float(q.mean())

    def _tcp(self):
        tp = np.asarray(self.obs["extra"]["tcp_pose"], float)  # official obs: world p (3) + q wxyz (4)
        return tp[:3], quat2mat(tp[3:])

    def _plane(self) -> np.ndarray:
        """Rotation of the planar-arm plane: the root's heading turned by the commanded heading."""
        return self.R0 @ _rz(self.heading)

    def _arm_goal(self):
        if isinstance(self.arm_goal, tuple):
            return self.arm_goal
        v = self.arm_cmd
        Rp = self._plane()
        p = self.p0 + Rp @ np.array([self.tool_offset + v["reach"], self.lateral, 0.0])
        p[2] = self.p0[2] + v["lift"] if self.frame_base_link else v["lift"]
        return p, Rp @ _rz(v["wrist_yaw"]) @ _ry(-v["wrist_pitch"]) @ _rx(v["wrist_roll"]) @ self.tool_down

    def virtual_joints(self) -> dict:
        p_w, R_w = self._tcp()
        Rp = self._plane()
        p = Rp.T @ (p_w - self.p0)
        Rt = Rp.T @ R_w @ self.tool_down.T
        lift = float(p[2]) if self.frame_base_link else float(p_w[2])
        return {"lift": lift, "reach": float(p[0] - self.tool_offset),
                "wrist_yaw": float(math.atan2(Rt[1, 0], Rt[0, 0])), "wrist_roll": float(math.atan2(Rt[2, 1], Rt[2, 2])),
                "wrist_pitch": float(math.asin(max(-1.0, min(1.0, Rt[2, 0]))))}

    def joints(self) -> dict:
        out = self.virtual_joints()
        out.update({n: float(q) for n, q in zip(self.joint_names, np.asarray(self.obs["agent"]["qpos"], float))})
        return out

    def gripper(self) -> dict:
        """Steward's port protocol reads ``holding`` to tell a grasp from a miss. It is taken from the official
        proprioception only: the gripper is commanded closed, the finger joints have stopped and they stopped short
        of where they meet on nothing."""
        q = np.asarray(self.obs["agent"]["qpos"], float)[self.finger_idx]
        metric = self._finger_metric()
        if self.is_widowx:
            settled = self.grip_steps >= 3 and abs(metric - self.finger_prev) < WIDOWX_FINGER_SETTLE
            holding = bool(self.closed and settled and metric > WIDOWX_HOLD_GAP)
        else:
            settled = self.grip_steps >= 2 and abs(metric - self.finger_prev) < FINGER_SETTLE
            holding = bool(self.closed and settled and metric < FINGER_EMPTY - FINGER_MARGIN)
        return {"state": "closed" if self.closed else "open", "holding": holding, "fingerQpos": [float(x) for x in q]}

    def identity(self) -> dict:
        return {"robotId": "robot-1", "embodiment": self.body_id, "tcpControl": "delta"}

    def proprioception(self) -> dict:
        g = self.gripper()
        p, R = self._tcp()
        goal = self._arm_goal() if self.arm_goal is not None else None
        # Expose the measured pose in both formats used by the native runtime.
        tcp = np.eye(4)
        tcp[:3, 3] = self.root_R.T @ (p - self.root_p)
        tcp[:3, :3] = self.root_R.T @ R
        return {"tcp": tcp.tolist(),
                "tcpInBase": {"p": tcp[:3, 3].tolist(), "q": mat2quat(tcp[:3, :3]).tolist()},
                "tcpAtTarget": goal is not None and bool(np.linalg.norm(goal[0] - p) <= ARM_AT_TARGET_M
                    and np.linalg.norm(_rotvec(goal[1] @ R.T)) <= ARM_AT_TARGET_RAD),
                "stamp": float(self.t), "episode": f"simplerenv-{self.key}-{self.idx}", "joints": self.joints(),
                "grippers": {"gripper": g}, "gripper": g}

    def intrinsics(self) -> dict:
        K = np.asarray(self.obs["camera_param"][self.cam]["intrinsic_cv"], dtype=float)
        return {"width": int(self.cam_obj.width), "height": int(self.cam_obj.height),
                "fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
                "fovy": math.degrees(2 * math.atan(self.cam_obj.height / (2 * K[1, 1])))}

    def kinematics(self) -> dict:
        """Robot kinematics packet: joint encoders and the official camera, which is its own reference camera."""
        # The Bridge sink and tabletop rigs share a camera ID but have different mounts.
        # Convert the observation's OpenCV extrinsic to the fixed robot frame.
        world_to_cam = np.asarray(self.obs["camera_param"][self.cam]["extrinsic_cv"], dtype=float)
        base_to_world = np.eye(4)
        base_to_world[:3, :3], base_to_world[:3, 3] = self.root_R, self.root_p
        cam_to_base = np.linalg.inv(world_to_cam @ base_to_world)
        return {"stamp": float(self.t), "reference_camera": self.cam, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "views": {self.cam: {**self.intrinsics(), "camera_to_reference": np.eye(4).tolist(),
                                     "camera_to_base": cam_to_base.tolist()}}}

    def sensors(self) -> dict:
        frame = self.proprioception()
        # fixed root: no translation; the yaw is the planar-arm plane's heading in the root's own frame
        frame["odometry"] = {"x": 0.0, "y": 0.0, "yaw": float(self.heading), "sigma": {"pos": 0.0, "yaw": 0.0}}
        frame["cameras"] = [{"id": self.cam, "intrinsics": self.intrinsics()}]
        frame["imaging"], frame["masks"] = "rgbd", False
        return frame

    def telemetry(self, body) -> None:
        self.telemetry_frames += 1

    # ---- imaging: the official observation ---------------------------------------------------------------------
    def image(self, cam):
        cam = cam or self.cam
        if cam != self.cam:
            raise KeyError(f"no camera {cam!r}; official camera: {self.cam}")
        im = self.obs["image"][cam]  # obs_mode rgbd, with SimplerEnv's real-image overlay
        return np.ascontiguousarray(im["rgb"], dtype=np.uint8), np.asarray(im["depth"], dtype=np.float32)[..., 0]

    def rgbd(self, cam) -> bytes:
        rgb, metres = self.image(cam)
        mm = np.rint(metres * 1000.0)
        depth_mm = np.where((mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16)  # uint16 mm; 0 = outside its range
        header = self.sensors()
        header.pop("imaging", None)
        buf = io.BytesIO()
        np.savez_compressed(buf, camera=np.array(self.cam), rgb=rgb, depth=depth_mm,
                            fovy=np.float32(self.intrinsics()["fovy"]), header=np.array(json.dumps(header)))
        return buf.getvalue()

    def camera_png(self, cam, width=None, height=None) -> bytes:
        from PIL import Image

        rgb, _ = self.image(cam)
        img = Image.fromarray(rgb)
        width, height = int(width or img.size[0]), int(height or img.size[1])  # default: the official size
        if img.size != (width, height):  # the official image, resized for the caller; nothing is re-rendered
            img = img.resize((width, height))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # ---- commands: Steward's planar targets -> the official action ---------------------------------------------
    def command(self, cmd: dict) -> dict:
        if set(cmd) == {"tcpHold"}:
            self.arm_goal = None
            return {"ok": True, "t": float(self.t)}
        if set(cmd) == {"tcp"}:
            # The native grasp planner sends an absolute TCP pose in the fixed
            # robot base. Work-block commands instead specify a base-frame delta.
            # Both become world targets for the official controller in _action.
            from scipy.spatial.transform import Rotation
            step = cmd["tcp"]
            if isinstance(step, dict):
                if step.get("action") != "move_tcp_delta" or step.get("frame") != "base":
                    raise Unsupported("Expected move_tcp_delta in the fixed root frame")
                try:
                    dp = np.asarray(step.get("translation"), float)
                    dr = np.asarray(step.get("rotation"), float)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise Unsupported("Invalid TCP delta") from exc
                if dp.shape != (3,) or dr.shape != (3,) or not (np.isfinite(dp).all() and np.isfinite(dr).all()):
                    raise Unsupported("Invalid TCP delta")
                p, R = self._tcp()
                target = (p + self.root_R @ dp, Rotation.from_rotvec(self.root_R @ dr).as_matrix() @ R)
            else:
                try:
                    T = np.asarray(step, float)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise Unsupported("Invalid TCP pose") from exc
                if (T.shape != (4, 4) or not np.isfinite(T).all()
                        or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6, rtol=0)):
                    raise Unsupported("Expected a finite 4x4 TCP pose in the fixed root frame")
                R = T[:3, :3]
                # The planner rounds each matrix element to five decimal places.
                if not np.allclose(R.T @ R, np.eye(3), atol=5e-5, rtol=0) or np.linalg.det(R) <= 0:
                    raise Unsupported("Invalid TCP rotation")
                target = (self.root_p + self.root_R @ T[:3, 3], self.root_R @ Rotation.from_matrix(R).as_matrix())
            self.arm_cmd = {}
            self.arm_goal = target
            return {"ok": True, "t": float(self.t)}
        joints = dict(cmd.get("joints") or {})
        unknown = sorted(set(cmd) - {*PLANAR, "joints", "gripper", "base"}) + sorted(set(joints) - set(PLANAR))
        if unknown:
            raise Unsupported(f"not translatable to SimplerEnv's official action ({self.body_id}, "
                              f"7-D end-effector delta + gripper): {unknown}")
        if "base" in cmd:
            bx, by, byaw = (float(v) for v in cmd["base"])
            if math.hypot(bx, by) > BASE_TRANSLATION_TOL:
                raise Unsupported(f"the root is fixed: a base translation of ({bx:.3f}, {by:.3f}) m is not translatable "
                                  f"to SimplerEnv's official action; only the heading turns")
            self.heading_target = (byaw + math.pi) % (2 * math.pi) - math.pi
            if not self.arm_cmd:  # the arm keeps its planar pose while the plane turns
                self.arm_cmd = {k: self.virtual_joints()[k] for k in PLANAR}
                self.arm_goal = True
        planar = {k: float(cmd[k]) for k in PLANAR if k in cmd}
        planar.update({k: float(v) for k, v in joints.items()})
        if planar:
            v = {**self.virtual_joints(), **self.arm_cmd, **planar}
            self.arm_cmd = {k: v[k] for k in PLANAR}
            self.arm_goal = True
        if "gripper" in cmd:
            g = cmd["gripper"]
            val = next(iter(g.values())) if isinstance(g, dict) else g
            if val not in ("open", "close"):
                raise Unsupported(f"unsupported gripper command: {val!r}")
            closed = val == "close"
            changed = closed != self.closed
            if changed:
                if not self.is_widowx:
                    self.grip_pending = 1.0 if closed else -1.0
                self.grip_steps = 0
            self.closed = closed
            if changed:
                # Steward reads `holding` one clock tick after a gripper command; the official gripper takes several
                # control steps to close. The command therefore returns when the fingers have stopped (all counted
                # against the episode).
                max_gsteps = WIDOWX_GRIP_SETTLE_STEPS if self.is_widowx else GRIP_SETTLE_STEPS
                min_gsteps = 3 if self.is_widowx else 2
                settle_tol = WIDOWX_FINGER_SETTLE if self.is_widowx else FINGER_SETTLE
                for _ in range(max_gsteps):
                    self.wait_until(None, self.dt, 600.0)
                    metric = self._finger_metric()
                    if self.grip_steps >= min_gsteps and abs(metric - self.finger_prev) < settle_tol:
                        break
        return {"ok": True, "t": float(self.t)}

    def _action(self) -> np.ndarray:
        """One official 7-D action: Google Robot (``ee_align`` delta pose + delta gripper) or WidowX (``ee_align2``
        target-delta pose + absolute normalized gripper ``-1`` close / ``+1`` open)."""
        a = np.zeros(7)
        e = (self.heading_target - self.heading + math.pi) % (2 * math.pi) - math.pi
        self.heading += max(-HEADING_SPEED * self.dt, min(HEADING_SPEED * self.dt, e))
        if self.arm_goal is not None:
            p_t, R_t = self._arm_goal()
            if self.is_widowx:
                arm_ctrl = self.U.agent.controller.controllers["arm"]
                prev = arm_ctrl._target_pose
                cur = arm_ctrl.compute_fk(arm_ctrl.qpos)
                pg_r = self.root_R.T @ (p_t - self.root_p)
                Rg_r = self.root_R.T @ R_t
                dR = Rg_r @ quat2mat(prev.q).T
                rv = _rotvec(dR)
                dp = pg_r - (np.asarray(cur.p, float) + dR @ (np.asarray(prev.p, float) - np.asarray(cur.p, float)))
                a[:3], a[3:6] = dp, rv
            else:
                p_c, R_c = self._tcp()
                a[:3] = self.root_R.T @ (p_t - p_c)
                a[3:6] = self.root_R.T @ _rotvec(R_t @ R_c.T)
        if self.is_widowx:
            a[6] = -1.0 if self.closed else 1.0
            self.grip_pending = 0.0
        else:
            a[6], self.grip_pending = self.grip_pending, 0.0
        return a

    def _moving(self) -> bool:
        """The robot is commanded to move in the step about to be taken (see STEP_COUNT)."""
        min_gsteps = 3 if self.is_widowx else 2
        if self.grip_pending or self.grip_steps < min_gsteps or abs(self.heading_target - self.heading) > 1e-3:
            return True
        if self.arm_goal is None:
            return False
        p_t, R_t = self._arm_goal()
        p_c, R_c = self._tcp()
        return bool(np.linalg.norm(p_t - p_c) > ARM_AT_TARGET_M or np.linalg.norm(_rotvec(R_t @ R_c.T)) > ARM_AT_TARGET_RAD)

    def wait_until(self, until, seconds, wall_timeout) -> float:
        """Advance the episode in whole official control steps (env.step at 3 Hz / 5 Hz), lockstep with Steward's clock."""
        target = (self.t if until is None else until) + seconds
        deadline = time.monotonic() + wall_timeout
        while self.t < target - 1e-9:
            if self.over:
                self._dump()
                raise EpisodeOver(f"episode ended after {self.steps} control steps")
            self.finger_prev = self._finger_metric()
            moving = self._moving()
            self.obs, _r, _term, trunc, info = self.env.step(self._action())
            self.sim_steps += 1
            if STEP_COUNT == "all" or moving:
                self.steps += 1
            self.grip_steps += 1
            self.over = bool(np.asarray(trunc).reshape(-1)[0]) or self.steps >= self.max_steps
            self.t = self.sim_steps * self.dt
            self._score(info)
            if self.over:
                self._dump()
            if self.frame_dt > 0 and self.t >= self.next_frame:
                self._frame()
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
        self._dump()
        return float(self.t)

    # ---- evaluator channel (never on the robot port) ------------------------------------------------------------
    def _score(self, info):
        self.success_now = bool(np.asarray(info.get("success", False)).reshape(-1)[0])
        # A single wait can span several control steps. Stop before another action changes the verdict.
        if self.stop_on_success and self.success_now and 1 <= self.steps == self.sim_steps <= self.max_steps:
            self.over = True

    def _google_t3_runtime(self):
        """Report only verified worker fields for the RGB-D camera actually observed by the robot."""
        cameras = self.U._cameras
        bridges = self.npu_render.bridges
        card = os.environ.get("NPU_DEVICE", "")
        if (not card.isascii() or not card.isdecimal() or self.cam != "overhead_camera"
                or self.cam not in cameras or cameras.keys() != bridges.keys() or self.npu_render.index < 1):
            raise RuntimeError("Missing SimplerEnv Google Robot T3 camera or device")
        # The worker groups cameras by resolution. Auxiliary views can have a different size.
        for uid, camera in cameras.items():
            bridge = bridges[uid]
            runtime = bridge.runtime
            if (runtime.get("physical_card") != card or runtime.get("ready") is not True
                    or runtime.get("device") != "npu:0" or runtime.get("benchmark") != "simplerenv"
                    or runtime.get("mode") != "tex_lit" or runtime.get("render_mode") != "SAPIEN2_TEXCLAY_TEX_LIT"
                    or runtime.get("fallback", False) is not False or runtime.get("cameras") != list(bridge.cameras)
                    or uid not in bridge.cameras or camera.uid != uid
                    or runtime.get("resolution") != [bridge.height, bridge.width]
                    or (camera.camera.height, camera.camera.width) != (bridge.height, bridge.width)
                    or (uid in self.obs["image"] and camera.captures < 1)):
                raise RuntimeError(f"Unverified SimplerEnv T3 worker for {uid}")
        runtime = bridges[self.cam].runtime
        image = self.obs["image"][self.cam]
        if (runtime["resolution"] != [512, 640] or image["rgb"].shape != (512, 640, 3)
                or image["depth"].shape != (512, 640, 1)):
            raise RuntimeError("Unverified SimplerEnv Google Robot T3 observation")
        return dict(ready=True, device=runtime["device"], physical_card=card, mode=runtime["mode"],
                    resolution=runtime["resolution"], camera=self.cam, captures=cameras[self.cam].captures, fallback=False)

    def _dump(self, final=False):
        final = final or self.over
        rec = {"key": self.key, "idx": self.idx, "env_name": self.ep["env_name"], "robot": self.ep["robot"],
               "kw": self.ep["kw"], "lang": self.instruction, "max_steps": self.max_steps,
               "control_hz": self.ep["control_freq"], "steps": self.steps, "sim_steps": self.sim_steps,
               "horizon_steps": self.max_steps,
               "step_count": STEP_COUNT, "sim_t": round(self.t, 3), "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": self.body_id, "renderer": self.renderer,
               "official_comparable": self.renderer == "native" and STEP_COUNT == "all" and not self.stop_on_success,
               "wall": time.time()}
        if self.stop_on_success:
            rec["stop_on_success"] = True
        if self.renderer == "tex_lit" and not self.is_widowx:
            rec["renderer_runtime"] = self._google_t3_runtime()
        success = {"success": self.success_now}
        if self.sink.f is not None:
            self.sink.write({**rec, **success, "final": final})
            return
        # on disk only the final record carries success (the agent may be able to read the run directory)
        self.sink.write({**rec, **(success if final else {}), "final": final})

    def _frame(self):
        from PIL import Image

        self.next_frame = self.t + self.frame_dt
        Image.fromarray(self.image(None)[0]).resize((self.eval_w, self.eval_h)).save(
            os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=85)
        self.n_frames += 1


# ---- HTTP robot port ------------------------------------------------------------------------------------------
def serve(backend, host: str, port: int, banner: str = "") -> None:
    def wait(q, b):
        b = b or {}
        return {"t": backend.wait_until(float(b["until"]) if "until" in b else None, float(b.get("seconds", 0.0)),
                                        float(b.get("timeoutS", 5.0)))}

    def telemetry(q, b):
        backend.telemetry(b)
        return {"accepted": True}

    routes = {
        ("GET", "/identity"): lambda q, b: backend.identity(),
        ("GET", "/sensors"): lambda q, b: backend.sensors(),
        ("GET", "/sensors/proprioception"): lambda q, b: backend.proprioception(),
        ("GET", "/sensors/kinematics"): lambda q, b: backend.kinematics(),
        ("GET", "/sensors/rgbd"): lambda q, b: (backend.rgbd(q.get("camera")), "application/octet-stream"),
        ("GET", "/camera/rgb"): lambda q, b: (backend.camera_png(q.get("camera"), q.get("width"), q.get("height")),
                                              "image/png"),
        ("POST", "/command"): lambda q, b: backend.command(b or {}),
        ("POST", "/telemetry"): telemetry,
        ("POST", "/clock/wait"): wait,
        ("POST", "/clock/release"): lambda q, b: {"ok": True},
        ("POST", "/clock/renew"): lambda q, b: {"ok": True},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, body, ctype):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle(self, method):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            n = int(self.headers.get("Content-Length") or 0)
            b = json.loads(self.rfile.read(n) or b"null") if n else None
            fn = routes.get((method, url.path))
            if fn is None:
                return self._send(404, json.dumps({"error": f"no route {method} {url.path}"}).encode(), "application/json")
            try:
                out = fn(q, b)
            except TimeoutError as exc:
                return self._send(504, json.dumps({"error": str(exc)}).encode(), "application/json")
            except Unsupported as exc:
                return self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            except EpisodeOver as exc:
                return self._send(409, json.dumps({"error": str(exc)}).encode(), "application/json")
            except KeyError as exc:
                return self._send(404, json.dumps({"error": str(exc)}).encode(), "application/json")
            except Exception as exc:  # noqa: BLE001
                return self._send(500, json.dumps({"error": repr(exc)[:500]}).encode(), "application/json")
            if isinstance(out, tuple):
                return self._send(200, out[0], out[1])
            self._send(200, json.dumps(out).encode(), "application/json")

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    server = HTTPServer((host, port), Handler)  # single thread: the renderer belongs to this thread
    print(f"robot port up on {host}:{port} {banner}", flush=True)
    server.serve_forever()



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--key", required=True, choices=KEYS)
    ap.add_argument("--idx", type=int, default=0, help="episode index in the official script's order")
    ap.add_argument("--robot", choices=("auto", "google_robot", "widowx"), default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20961)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = SimplerPort(a.key, a.idx, a.out, float(os.environ.get("SX_FRAME_DT", "0.25")), robot=a.robot)

    def _final(signum, frame):
        bot._dump(final=True)
        if getattr(bot, "npu_render", None) is not None and hasattr(bot.npu_render, "close"):
            try:
                bot.npu_render.close()
            except Exception:
                pass
        os._exit(0)

    signal.signal(signal.SIGTERM, _final)
    serve(bot, a.host, a.port, banner=f"key={a.key} idx={a.idx} body={bot.body_id} lang={bot.instruction!r}")


if __name__ == "__main__":
    main()
