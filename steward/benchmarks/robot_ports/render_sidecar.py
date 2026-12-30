"""Render sidecar for MuJoCo robot ports: runs an isolated renderer on a recompile of the episode's model.

Some benchmark environments pin MuJoCo 2.3.7 or a different NumPy major version than the NPU/PyTorch renderer.
The port keeps the official simulation and sends this process the episode's compiled XML once, then per frame the
kinematic state (``qpos``, ``mocap_pos``, ``mocap_quat``). This process recompiles the XML with its own MuJoCo,
applies the state, runs ``mj_forward``, and renders RGB + metric depth. Physics and success stay in the official
process.

Modes (``--mode``):
  - ``t4``           : T2 visibility with Ascend C deferred PBR.
  - ``npu_tex``      : ``steward_npu.renderer_tex.TexNpuRenderer`` (unlit textured clay + metric depth on NPU).
  - ``tex_lit``      : PyTorch lit rasterizer in ``steward/npu/ascendsim/common/tex_lit`` (Gouraud Blinn-Phong lights,
                       shadows, textures, reflections, transparency, and metric depth on NPU, CUDA GPU, or CPU).
  - ``torch_render`` : ``torch_render.mujoco.Renderer`` with fallback to ``TexNpuRenderer`` (default).

Environment variables:
  - ``LB_SIDE_HIDE_GROUPS``       : comma-separated geom groups to hide (default ``"0"``).
  - ``LB_SIDE_HIDE_SITES``        : ``1``/``true``/``yes`` to hide all site groups.
  - ``ASCENDSIM_COMMON_LIB``      : optional; a ``common/lib`` directory whose ``torch_render/core`` replaces the
                                    rasterizer in ``steward/npu/ascendsim/common/tex_lit``.
  - ``STEWARD_TEX_LIT_DEVICE``    : optional device override for ``tex_lit`` (``npu`` / ``cuda`` / ``cpu``).
  - ``STEWARD_TEX_LIT_AA``        : ``1``/``true``/``yes`` to enable 4x MSAA in ``tex_lit`` (default 1-spp).
  - ``STEWARD_TEX_LIT_CULL``      : back-face culling sign in ``tex_lit`` (default ``"1.0"``).
  - ``STEWARD_TEX_LIT_SHADOW_SIZE``: optional shadow map resolution override in ``tex_lit``.

Protocol on stdin/stdout: 8-byte little-endian length, then a pickled message.
  {"op": "init", "xml": str}                                                       -> {"nq", "nmocap", "mujoco", "mode"}
  {"op": "init", "mjb_path": str} or {"op": "init", "mjb_bytes": bytes}            -> {"nq", "nmocap", "mujoco", "mode"}
  {"op": "init", "pack_dir": str, "nq": int, "nmocap": int, "near": float, "far": float}
  {"op": "render", "qpos", "mocap_pos", "mocap_quat", "cam", "width", "height",
   optional "cam_pose": {"pos", "mat", "fovy"}, optional "ent_xpos"/"ent_xmat"/"ent_xquat"}
                                                                                   -> {"rgb", "depth"} as (bytes, dtype, shape)
"""
from __future__ import annotations

import argparse
from functools import partial
import copy
import json
import os
import pickle
import struct
import sys
import tempfile
import traceback


def _read(f):
    head = f.read(8)
    if len(head) < 8:
        return None
    return pickle.loads(f.read(struct.unpack("<Q", head)[0]))


def _write(f, obj):
    raw = pickle.dumps(obj, protocol=4)
    f.write(struct.pack("<Q", len(raw)) + raw)
    f.flush()


def _ensure_steward_npu_path() -> None:
    """Walk up from this file to locate ``steward/npu/src`` if ``steward_npu`` is not already on ``sys.path``."""
    try:
        __import__("steward_npu")
        return
    except ImportError:
        pass
    cur = os.path.dirname(os.path.abspath(__file__))
    while True:
        for rel in (("steward", "npu", "src"), ("npu", "src")):
            cand = os.path.join(cur, *rel)
            if os.path.isdir(os.path.join(cand, "steward_npu")):
                if cand not in sys.path:
                    sys.path.insert(0, cand)
                return
        parent = os.path.dirname(cur)
        if parent == cur:
            return
        cur = parent


def _ensure_ascendsim_lib_paths() -> None:
    """Add ``tex_lit`` rasterizer modules from ``ASCENDSIM_COMMON_LIB`` / ``ASCENDSIM_LIB`` or the vendored tree."""
    lib_root = (os.environ.get("ASCENDSIM_COMMON_LIB") or os.environ.get("ASCENDSIM_LIB") or "").strip()
    if lib_root:
        if os.path.isdir(os.path.join(lib_root, "common", "lib")):
            lib_root = os.path.join(lib_root, "common", "lib")
        os.environ.setdefault("ASCENDSIM_LIB", lib_root)
        for rel in ("torch_render/core", "bench_full", "bench_probe", "raster_cpu", "raster_torch"):
            sub = os.path.join(lib_root, rel)
            if os.path.isdir(sub) and sub not in sys.path:
                sys.path.insert(0, sub)
    cur = os.path.dirname(os.path.abspath(__file__))
    while True:
        for rel in (
            ("steward", "npu", "ascendsim", "common", "tex_lit"),
            ("npu", "ascendsim", "common", "tex_lit"),
        ):
            cand = os.path.join(cur, *rel)
            if os.path.isdir(cand):
                if cand not in sys.path:
                    sys.path.append(cand)
                return
        parent = os.path.dirname(cur)
        if parent == cur:
            return
        cur = parent


def _load_mj_renderer_cls(mode: str):
    if mode in ("npu_tex", "t4"):
        _ensure_steward_npu_path()
        from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer

        return partial(TexNpuRenderer, t4=True) if mode == "t4" else TexNpuRenderer
    if mode == "torch_render":
        try:
            from torch_render.mujoco import Renderer

            return Renderer
        except ImportError:
            _ensure_steward_npu_path()
            from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer

            return TexNpuRenderer
    raise ValueError(f"unsupported renderer class mode: {mode!r}")


_TEX_LIT_RUNTIME = None


def _init_tex_lit_runtime():
    """Import PyTorch and the ``tex_lit`` lit rasterizer once per sidecar process."""
    global _TEX_LIT_RUNTIME
    if _TEX_LIT_RUNTIME is not None:
        return _TEX_LIT_RUNTIME

    if os.environ.get("NPU_DEVICE", "").isdecimal() and not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = os.environ["NPU_DEVICE"]

    _ensure_ascendsim_lib_paths()
    import torch

    req_dev = os.environ.get("STEWARD_TEX_LIT_DEVICE", "").strip().lower()
    if req_dev:
        if req_dev.startswith("npu"):
            import torch_npu  # noqa: F401

            torch.npu.set_device(0)
        dev = req_dev
    else:
        dev = None
        try:
            import torch_npu  # noqa: F401

            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.set_device(0)
                frac = os.environ.get("STEWARD_NPU_TEX_MEMORY_FRACTION", "").strip()
                if frac:
                    torch.npu.set_per_process_memory_fraction(float(frac), 0)
                dev = "npu:0"
        except Exception:  # noqa: BLE001
            dev = None
        if dev is None:
            dev = "cuda" if torch.cuda.is_available() else "cpu"

    dev_type = torch.device(dev).type
    gdt = torch.float32 if dev_type == "npu" else torch.float64

    try:
        import mjx_dump as MX
        import mujoco_cull_exempt as CE
        import mujoco_export as TE
        import mujoco_glfast as GF
        import mujoco_glfast_lb4 as GFL4
        import mujoco_glfixed as GLF
        import mujoco_glfixed_fast as GFF
        import mujoco_glfixed_lb as GLB
        import mujoco_glplane as GPL
        import mujoco_glrefl as GRF
        import mujoco_glreflect as GR
        import mujoco_lit_torch_amv as LT
        import mujoco_tex_torch as TT
        import rast_torch5 as RT5
    except ImportError as exc:
        raise RuntimeError(
            "tex_lit could not import its rasterizer modules from steward/npu/ascendsim/common/tex_lit "
            "(or from ASCENDSIM_COMMON_LIB when set)"
        ) from exc

    GPL.install()
    CE.install()

    if dev_type == "npu":
        for mod in (GLF, GF, GFF, GFL4, GRF, GR, LT):
            mod.f64 = torch.float32

    depth_capture = {"active": False, "zb": None}
    orig_vis_ms = GFF.vis_ms

    def _vis_ms_wrapper(*args, **kwargs):
        if dev_type == "npu":
            if "dtype" in kwargs:
                if kwargs["dtype"] == torch.float64:
                    kwargs["dtype"] = torch.float32
            elif len(args) >= 13:
                args = list(args)
                if args[12] == torch.float64:
                    args[12] = torch.float32
                args = tuple(args)
            else:
                kwargs["dtype"] = torch.float32
        zb, ti = orig_vis_ms(*args, **kwargs)
        need_tid = kwargs.get("need_tid", args[14] if len(args) >= 15 else True)
        if depth_capture["active"] and need_tid and depth_capture["zb"] is None:
            depth_capture["zb"] = zb
        return zb, ti

    GFF.vis_ms = _vis_ms_wrapper

    _TEX_LIT_RUNTIME = {
        "torch": torch,
        "dev": dev,
        "dev_type": dev_type,
        "gdt": gdt,
        "MX": MX,
        "TE": TE,
        "RT5": RT5,
        "TT": TT,
        "LT": LT,
        "GLF": GLF,
        "GLB": GLB,
        "GPL": GPL,
        "GFF": GFF,
        "GFL4": GFL4,
        "CE": CE,
        "depth_capture": depth_capture,
    }
    return _TEX_LIT_RUNTIME


class _TexLitBackend:
    """Live MuJoCo scene renderer using the PyTorch lit rasterizer (RGB + metric depth)."""

    def __init__(self, model, option, *, pack_dir: str | None = None, far: float | None = None):
        self.rt = _init_tex_lit_runtime()
        self.m = model
        self.option = option
        self.pack_dir = pack_dir
        self.far_override = float(far) if far is not None else None
        self._ready = False
        self.aux = None
        self.pk = None
        self.tp = None
        self.L = None
        self.env = None
        self.exempt = None
        self.st = {}
        self.mst = {}
        self.cull = float(os.environ.get("STEWARD_TEX_LIT_CULL", "1.0"))
        use_aa = os.environ.get("STEWARD_TEX_LIT_AA", "0").strip().lower() in ("1", "true", "yes")
        self.pattern = self.rt["GLF"].MSAA4_FLIPY if use_aa else ((0.5, 0.5),)
        shadow_env = os.environ.get("STEWARD_TEX_LIT_SHADOW_SIZE", "").strip()
        self.shadow_size = int(shadow_env) if shadow_env else None

    def _finish_scene(self, pack, tp, L, env, gp, ent_bodies) -> None:
        import numpy as np

        rt = self.rt
        torch, dev, dev_type, gdt = rt["torch"], rt["dev"], rt["dev_type"], rt["gdt"]
        GLF, GLB = rt["GLF"], rt["GLB"]

        if self.shadow_size is not None:
            gp["quality"]["shadowsize"] = self.shadow_size
        elif dev_type == "npu" and int(gp.get("quality", {}).get("shadowsize", 0)) > 4096:
            gp["quality"]["shadowsize"] = 4096
        if dev_type == "npu":
            for k, v in list(gp.items()):
                if torch.is_tensor(v) and v.dtype == torch.float64:
                    gp[k] = v.to(torch.float32)

        def _t(x, dt=torch.float32):
            return torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=dev)

        pk = {
            "V": _t(pack["V"], gdt),
            "F": _t(pack["F"], torch.long),
            "vobj": _t(pack["vobj"], torch.long),
            "tobj": _t(pack["tri_obj"], torch.long),
            "ta": _t(pack["tri_albedo"], torch.float32),
            "nent": len(pack["ent_cls"]),
            "tris": len(pack["F"]),
            "near": float(pack["near"]),
            "tri_geom": pack["tri_geom"],
            "gp": gp,
        }
        pk["oi"] = torch.arange(pk["nent"], device=dev)

        GLF.gl_mesh_normals(tp, pk, pk["gp"])
        if dev_type == "npu":
            tp["n_gl"] = torch.nan_to_num(tp["n_gl"], nan=0.0, posinf=0.0, neginf=0.0)
        pk["ntrans"] = GLB.prep_alpha(tp, pk)

        self.aux = {"ent_bodies": np.asarray(ent_bodies, dtype=np.int64)}
        self.pk = pk
        self.tp = tp
        self.L = L
        self.env = env
        self.exempt = tp["rgba"][:, 3] < 0.995
        self._ready = True

    def _build_from_pack_dir(self) -> None:
        import numpy as np

        rt = self.rt
        dev = rt["dev"]
        TT, LT, GLF, GPL = rt["TT"], rt["LT"], rt["GLF"], rt["GPL"]

        td = self.pack_dir
        pack = dict(np.load(os.path.join(td, "pack.npz"), allow_pickle=False))
        tpath = os.path.join(td, "texpack.npz")
        gpath = os.path.join(td, "glprims.npz")
        ppath = os.path.join(td, "glplane.npz")
        ent_bodies = np.load(os.path.join(td, "ent_bodies.npy"))
        with np.load(tpath, allow_pickle=False) as tz:
            lights_raw = str(tz["lights"])
        tp = TT.load_texpack(tpath, dev)
        tp["lights_json"] = json.loads(lights_raw)
        L, env = LT.parse_lights(tp, dev)
        gp = GLF.load_glprims(gpath, dev, len(pack["F"]))
        GPL.load_planes(ppath, gp, dev)
        self._finish_scene(pack, tp, L, env, gp, ent_bodies)

    def _build_scene(self, data) -> None:
        if self.pack_dir is not None:
            self._build_from_pack_dir()
            return

        import mujoco
        import numpy as np

        rt = self.rt
        dev = rt["dev"]
        MX, TE, TT, LT = rt["MX"], rt["TE"], rt["TT"], rt["LT"]
        GLF, GPL = rt["GLF"], rt["GPL"]

        mc = copy.deepcopy(self.m)
        vopt = mujoco.MjvOption()
        vopt.geomgroup[:] = self.option.geomgroup
        vopt.sitegroup[:] = self.option.sitegroup
        MX.hide_invisible(mc, vopt)
        pack, _pinfo, aux = MX.build_pack(mc, vopt)
        tex, _ = TE.build_texpack(mc, vopt, pack)
        tex["lights"] = np.array(json.dumps(TE.export_lights(mc, data)))
        gp_np = GLF.export_glprims(mc, pack)
        pl_np = GPL.export_planes(mc, {"tri_geom": pack["tri_geom"]})

        with tempfile.TemporaryDirectory(prefix="steward_texlit_") as td:
            tpath = os.path.join(td, "texpack.npz")
            gpath = os.path.join(td, "glprims.npz")
            ppath = os.path.join(td, "glplane.npz")
            TE.save_texpack(tpath, tex)
            GLF.save_glprims(gpath, gp_np)
            np.savez(ppath, **pl_np)
            tp = TT.load_texpack(tpath, dev)
            tp["lights_json"] = json.loads(str(tex["lights"]))
            L, env = LT.parse_lights(tp, dev)
            gp = GLF.load_glprims(gpath, dev, len(pack["F"]))
            GPL.load_planes(ppath, gp, dev)

        self._finish_scene(pack, tp, L, env, gp, aux["ent_bodies"])

    def _poses(self, data, ent_xpos=None, ent_xmat=None):
        import numpy as np

        rt = self.rt
        if ent_xpos is not None and ent_xmat is not None:
            xmat = np.asarray(ent_xmat, dtype=np.float64).reshape(-1, 3, 3)
            xpos = np.asarray(ent_xpos, dtype=np.float64).reshape(-1, 3)
        else:
            eb = self.aux["ent_bodies"]
            xmat = np.asarray(data.xmat[eb], dtype=np.float64).reshape(-1, 3, 3)
            xpos = np.asarray(data.xpos[eb], dtype=np.float64)
        p7 = rt["MX"].mat2pose7(xmat, xpos)
        mats = rt["MX"].pose7_to_mat(p7)
        return rt["torch"].as_tensor(np.ascontiguousarray(mats), dtype=rt["gdt"], device=rt["dev"])

    def _cam(self, data, cam, height: int, width: int, cam_pose: dict | None = None):
        import mujoco
        import numpy as np

        if cam_pose is not None:
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = np.asarray(cam_pose["mat"], dtype=np.float64).reshape(3, 3)
            T[:3, 3] = np.asarray(cam_pose["pos"], dtype=np.float64).reshape(3)
            fovy = float(cam_pose["fovy"])
        else:
            if isinstance(cam, (int, np.integer)):
                cid = int(cam)
            else:
                cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, str(cam))
            if cid < 0 or cid >= self.m.ncam:
                raise KeyError(f"unknown camera {cam!r}")
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = np.asarray(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
            T[:3, 3] = np.asarray(data.cam_xpos[cid], dtype=np.float64)
            fovy = float(self.m.cam_fovy[cid])
        Twc = T @ np.diag([1.0, -1.0, -1.0, 1.0])
        fy = 0.5 * height / np.tan(np.deg2rad(fovy) / 2.0)
        K = (float(fy), float(fy), width / 2.0, height / 2.0)
        return self.rt["torch"].as_tensor(Twc, dtype=self.rt["gdt"], device=self.rt["dev"]), K

    def render(self, data, cam, width: int, height: int, *, cam_pose: dict | None = None,
               ent_xpos=None, ent_xmat=None):
        import numpy as np

        if not self._ready:
            self._build_scene(data)

        rt = self.rt
        torch, dev_type, gdt = rt["torch"], rt["dev_type"], rt["gdt"]
        cap = rt["depth_capture"]
        rt["CE"].set_exempt(self.exempt)
        poses = self._poses(data, ent_xpos=ent_xpos, ent_xmat=ent_xmat)
        Twc, K = self._cam(data, cam, height, width, cam_pose=cam_pose)

        cap["zb"] = None
        cap["active"] = True
        try:
            with torch.no_grad():
                sh = rt["GFL4"].render_lit_fast_lb4(
                    rt["RT5"],
                    rt["TT"],
                    self.tp,
                    self.pk["gp"],
                    self.L,
                    self.env,
                    self.pk,
                    poses,
                    Twc,
                    K,
                    height,
                    width,
                    pattern=self.pattern,
                    cull=self.cull,
                    state=self.st,
                    mstate=self.mst,
                    static_ent=None,
                    vdt=gdt,
                )
                rgb_t = torch.round(sh["lit"].clamp(0.0, 1.0) * 255.0).to(torch.uint8)
                zb = cap["zb"]
                far = (
                    self.far_override
                    if self.far_override is not None
                    else float(self.m.vis.map.zfar) * float(self.m.stat.extent)
                )
                if zb is not None:
                    z = zb[0].view(height, width) if zb.shape[0] == 1 else zb.amin(0).view(height, width)
                    depth_t = torch.where(torch.isfinite(z), z, torch.full_like(z, far)).to(torch.float32)
                else:
                    depth_t = torch.full((height, width), far, dtype=torch.float32, device=rgb_t.device)
                rgb = np.ascontiguousarray(rgb_t.cpu().numpy(), dtype=np.uint8)
                depth = np.ascontiguousarray(depth_t.cpu().numpy(), dtype=np.float32)
                if dev_type == "cuda":
                    torch.cuda.synchronize()
                elif dev_type == "npu":
                    torch.npu.synchronize()
        finally:
            cap["active"] = False
            cap["zb"] = None

        return rgb, depth


class _PackNpuTexBackend:
    """NPU textured-clay backend initialized from a pre-exported scene pack directory."""

    def __init__(self, pack_dir: str, near: float, far: float, *, t4=False):
        self.t4 = t4
        import numpy as np

        _ensure_steward_npu_path()
        from steward_npu.renderer_tex import tex_renderer as tr

        self.tr = tr
        self.pack_path = os.path.join(pack_dir, "pack.npz")
        self.texpack_path = os.path.join(pack_dir, "texpack.npz")
        ent_bodies = np.load(os.path.join(pack_dir, "ent_bodies.npy"))
        self.entities = int(len(ent_bodies))
        self.near = float(near)
        self.far = float(far)
        self.key = f"t4:{os.path.basename(pack_dir)}" if t4 else f"sidecar_pack_{pack_dir}"

    def render(self, ent_xpos, ent_xquat, cam_pose: dict, width: int, height: int, *, camera_name=None):
        import numpy as np

        tr = self.tr
        with tr._lock:
            worker = tr._get_worker(t4=self.t4)
            tr._load_scene(worker, self.key, self.pack_path, self.texpack_path, self.entities, t4=self.t4)
            xpos = np.asarray(ent_xpos, dtype=np.float64).reshape(-1, 3)
            xquat = np.asarray(ent_xquat, dtype=np.float64).reshape(-1, 4)
            poses = np.concatenate([xpos, xquat], axis=1)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = np.asarray(cam_pose["mat"], dtype=np.float64).reshape(3, 3)
            T[:3, 3] = np.asarray(cam_pose["pos"], dtype=np.float64).reshape(3)
            Twc = T @ np.diag([1.0, -1.0, -1.0, 1.0])
            fy = 0.5 * height / np.tan(np.deg2rad(float(cam_pose["fovy"])) / 2.0)
            intrinsics = (float(fy), float(fy), width / 2.0, height / 2.0)
            pixels = int(width) * int(height)
            block = tr._block(pixels)
            edge_aa = self.t4 and tr.edge_aa_enabled(camera_name)
            reply = worker.request({
                "op": "render",
                "edge_aa": edge_aa,
                "key": self.key,
                "poses": poses,
                "intrinsics": intrinsics,
                "world_from_camera": Twc,
                "headlight_dir": tr._headlight_dir(cam_pose.get("free_camera_headlight", False)) if self.t4 else None,
                "near": self.near,
                "far": self.far,
                "width": int(width),
                "height": int(height),
                "cull": tr._cull(),
                "shm": block.name,
            })
            if self.t4:
                tr._require_t4(reply, edge_aa=edge_aa)
                self.last_timing = {"worker": reply["timing"]}
            rgb = np.ndarray((height, width, 3), np.uint8, block.buf, 0).copy()
            depth = np.ndarray((height, width), np.float32, block.buf, pixels * 3).copy()
            return rgb, depth


def main():
    ap = argparse.ArgumentParser(description="Isolated render sidecar for MuJoCo robot ports.")
    ap.add_argument("--mode", default="torch_render", choices=("npu_tex", "tex_lit", "torch_render", "t4"))
    args = ap.parse_args()

    rin, rout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # library prints must not corrupt the reply stream

    if os.environ.get("NPU_DEVICE", "").isdecimal() and not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = os.environ["NPU_DEVICE"]
    # Sidecar uses NPU/PyTorch rendering only; never load OpenGL/OSMesa on import.
    os.environ["MUJOCO_GL"] = "disable"
    os.environ.pop("PYOPENGL_PLATFORM", None)

    import mujoco
    import numpy as np

    renderer_cls = None if args.mode == "tex_lit" else _load_mj_renderer_cls(args.mode)
    if args.mode == "tex_lit":
        _init_tex_lit_runtime()

    m = d = None
    renderers = {}
    tex_lit_backend = None
    pack_npu_backend = None
    option = mujoco.MjvOption()
    # geom groups the benchmark's own renderer hides: robosuite hides group 0 (collision geoms; the default);
    # dm_control (VLABench) and MetaWorld show groups 0-2, so their ports set LB_SIDE_HIDE_GROUPS to ""
    for g in (x for x in os.environ.get("LB_SIDE_HIDE_GROUPS", "0").split(",") if x.strip()):
        option.geomgroup[int(g)] = 0
    if os.environ.get("LB_SIDE_HIDE_SITES", "").strip().lower() in ("1", "true", "yes"):
        option.sitegroup[:] = 0

    while True:
        msg = _read(rin)
        if msg is None:
            return
        try:
            if msg["op"] == "init":
                renderers.clear()
                tex_lit_backend = None
                pack_npu_backend = None
                m = d = None
                if "pack_dir" in msg:
                    if args.mode == "tex_lit":
                        tex_lit_backend = _TexLitBackend(
                            None, option, pack_dir=msg["pack_dir"], far=float(msg["far"])
                        )
                    else:
                        pack_npu_backend = _PackNpuTexBackend(
                            msg["pack_dir"], near=float(msg["near"]), far=float(msg["far"]), t4=args.mode == "t4"
                        )
                    info = {
                        "nq": int(msg["nq"]),
                        "nmocap": int(msg["nmocap"]),
                        "mujoco": mujoco.__version__,
                        "mode": args.mode,
                        "init_source": "pack_dir",
                    }
                    if tex_lit_backend is not None:
                        info["device"] = tex_lit_backend.rt["dev"]
                    _write(rout, info)
                    continue

                if "mjb_path" in msg:
                    m = mujoco.MjModel.from_binary_path(msg["mjb_path"])
                elif "mjb_bytes" in msg:
                    with tempfile.NamedTemporaryFile("wb", suffix=".mjb", delete=False) as t:
                        t.write(msg["mjb_bytes"])
                        tmp_path = t.name
                    try:
                        m = mujoco.MjModel.from_binary_path(tmp_path)
                    finally:
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
                else:
                    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as t:
                        t.write(msg["xml"])
                        tmp_path = t.name
                    try:
                        m = mujoco.MjModel.from_xml_path(tmp_path)
                    finally:
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
                d = mujoco.MjData(m)
                tex_lit_backend = _TexLitBackend(m, option) if args.mode == "tex_lit" else None
                info = {
                    "nq": int(m.nq),
                    "nmocap": int(m.nmocap),
                    "mujoco": mujoco.__version__,
                    "mode": args.mode,
                }
                if tex_lit_backend is not None:
                    info["device"] = tex_lit_backend.rt["dev"]
                _write(rout, info)
                continue

            w, h = int(msg["width"]), int(msg["height"])
            cam_pose = msg.get("cam_pose")
            if pack_npu_backend is not None:
                if cam_pose is None:
                    raise ValueError("pack_dir render requires cam_pose")
                rgb, depth = pack_npu_backend.render(
                    msg["ent_xpos"], msg["ent_xquat"], cam_pose, w, h, camera_name=msg["cam"]
                )
            elif tex_lit_backend is not None and m is None:
                if cam_pose is None:
                    raise ValueError("pack_dir render requires cam_pose")
                rgb, depth = tex_lit_backend.render(
                    None,
                    msg["cam"],
                    w,
                    h,
                    cam_pose=cam_pose,
                    ent_xpos=msg["ent_xpos"],
                    ent_xmat=msg["ent_xmat"],
                )
            else:
                d.qpos[:] = msg["qpos"]
                if m.nmocap:
                    d.mocap_pos[:] = msg["mocap_pos"]
                    d.mocap_quat[:] = msg["mocap_quat"]
                mujoco.mj_forward(m, d)
                if tex_lit_backend is not None:
                    rgb, depth = tex_lit_backend.render(d, msg["cam"], w, h, cam_pose=cam_pose)
                else:
                    key = (w, h)
                    r = renderers.get(key)
                    if r is None:
                        r = renderers[key] = renderer_cls(m, height=h, width=w)
                        if args.mode == "t4" and msg.get("camera_sampling"):
                            r.camera_sampling = msg["camera_sampling"]
                        if args.mode == "t4" and "shadow_limit" in msg:
                            r.shadow_limit = msg["shadow_limit"]
                        if args.mode == "t4" and msg.get("project_cubes", False):
                            r.project_cubes = True
                    if cam_pose is not None and args.mode == "t4":
                        r.update_from_pose(d, cam_pose, scene_option=option, camera_name=msg["cam"])
                    elif cam_pose is not None:
                        if m.ncam > 0:
                            prev_fovy = float(m.cam_fovy[0])
                            prev_pos = d.cam_xpos[0].copy()
                            prev_mat = d.cam_xmat[0].copy()
                            try:
                                m.cam_fovy[0] = float(cam_pose["fovy"])
                                d.cam_xpos[0] = np.asarray(cam_pose["pos"], dtype=np.float64).reshape(3)
                                d.cam_xmat[0] = np.asarray(cam_pose["mat"], dtype=np.float64).reshape(9)
                                r.update_scene(d, camera=0, scene_option=option)
                            finally:
                                m.cam_fovy[0] = prev_fovy
                                d.cam_xpos[0] = prev_pos
                                d.cam_xmat[0] = prev_mat
                        else:
                            prev_gfov = float(m.vis.global_.fovy)
                            m.vis.global_.fovy = float(cam_pose["fovy"])
                            try:
                                free_cam = mujoco.MjvCamera()
                                free_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                                r.update_scene(d, camera=free_cam, scene_option=option)
                                mat = np.asarray(cam_pose["mat"], dtype=np.float64).reshape(3, 3)
                                pos = np.asarray(cam_pose["pos"], dtype=np.float64).reshape(3)
                                for glcam in r.scene.camera:
                                    glcam.pos = pos
                                    glcam.forward = -mat[:, 2]
                                    glcam.up = mat[:, 1]
                            finally:
                                m.vis.global_.fovy = prev_gfov
                    else:
                        r.update_scene(d, camera=msg["cam"], scene_option=option)
                    r.disable_depth_rendering()
                    rgb = np.asarray(r.render())
                    r.enable_depth_rendering()
                    depth = np.asarray(r.render())
                    r.disable_depth_rendering()
            # arrays travel as (bytes, dtype, shape): a client under another numpy major cannot unpickle ndarrays
            result = {
                k: (np.ascontiguousarray(v).tobytes(), v.dtype.str, v.shape)
                for k, v in (("rgb", rgb), ("depth", depth))
            }
            if args.mode == "t4":
                result["worker"] = (pack_npu_backend or r).last_timing["worker"]
            _write(rout, result)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            _write(rout, {"error": f"{type(exc).__name__}: {exc}"[:3000]})


if __name__ == "__main__":
    main()
