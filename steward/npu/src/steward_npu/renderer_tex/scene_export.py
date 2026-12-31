"""CPU side: export a compiled MjModel to the T2 scene format, cache it, and derive per-frame inputs.

Runs in the simulation process and needs only NumPy and MuJoCo.
"""

import copy
import hashlib
import importlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import paths
from .codes import code_from_triangle_geom, segmentation_from_code  # noqa: F401 (re-export)

FORMAT_VERSION = "steward-npu-tex-1"
_lock = threading.RLock()
_exporter = None


def _load_exporter():
    """Import the AscendSim MuJoCo exporter modules from the AscendSim checkout."""
    global _exporter
    if _exporter is None:
        directory = paths.exporter_dir()
        missing = [name for name in paths.EXPORTER_FILES if not (directory / name).is_file()]
        if missing:
            raise RuntimeError(f"AscendSim exporter files missing in {directory}: {missing}")
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
        # mj_dump first, so the exporter modules all resolve from this directory
        importlib.import_module("mj_dump")
        mjx_dump = importlib.import_module("mjx_dump")
        mujoco_export = importlib.import_module("mujoco_export")
        digest = hashlib.sha256()
        for name in paths.EXPORTER_FILES:
            digest.update((directory / name).read_bytes())
        _exporter = (mjx_dump, mujoco_export, digest.hexdigest()[:16])
    return _exporter


def _option_groups(option):
    return (tuple(int(x) for x in option.geomgroup), tuple(int(x) for x in option.sitegroup))


def _hash_arrays(digest, model, names):
    for name in names:
        value = getattr(model, name, None)
        if value is None:
            continue
        array = np.ascontiguousarray(value)
        digest.update(name.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.reshape(-1).view(np.uint8))


# Small per-geom arrays: checked every frame so that run-time edits (colour, visibility) re-export.
DYNAMIC_FIELDS = ("geom_rgba", "geom_group", "geom_size", "geom_pos", "geom_quat", "geom_matid",
                  "site_rgba", "site_group", "site_size", "site_pos", "site_quat", "mat_rgba",
                  "mat_texid", "mat_texrepeat", "mat_texuniform")
# Large or structural arrays: hashed once per model object.
STATIC_FIELDS = ("geom_type", "geom_bodyid", "geom_dataid", "site_type", "site_bodyid", "site_matid",
                 "mesh_vertadr", "mesh_vertnum", "mesh_faceadr", "mesh_facenum", "mesh_vert", "mesh_face",
                 "mesh_normal", "mesh_normaladr", "mesh_normalnum", "mesh_facenormal",
                 "mesh_texcoord", "mesh_texcoordadr", "mesh_texcoordnum", "mesh_facetexcoord",
                 "mat_specular", "mat_shininess", "mat_reflectance", "mat_emission",
                 "tex_type", "tex_height", "tex_width", "tex_nchannel",
                 "tex_adr", "tex_data", "body_parentid", "body_jntadr", "body_jntnum", "jnt_type")


def dynamic_signature(model, option, *, lighting=True) -> str:
    digest = hashlib.sha1()
    _hash_arrays(digest, model, DYNAMIC_FIELDS)
    if lighting:
        _hash_arrays(digest, model, ("light_active", "light_type", "light_directional", "light_bodyid",
                                     "light_mode", "light_pos", "light_dir", "light_diffuse", "light_ambient",
                                     "light_cutoff", "light_exponent", "light_attenuation", "light_castshadow"))
        if np.any(model.light_bodyid):
            _hash_arrays(digest, model, ("body_pos", "body_quat", "body_mocapid", "body_weldid"))
        if np.any(model.light_castshadow):
            _hash_arrays(digest, model.vis.map, ("znear",))
        _hash_arrays(digest, model.vis.headlight, ("active", "ambient", "diffuse", "specular"))
        _hash_arrays(digest, model, ("light_specular", "mat_reflectance", "mat_shininess", "mat_specular", "mat_emission"))
        _hash_arrays(digest, model.vis.quality, ("numquads", "shadowsize", "numslices", "numstacks"))
        _hash_arrays(digest, model.vis.map, ("zfar", "shadowclip", "shadowscale"))
        _hash_arrays(digest, model.stat, ("extent",))
    digest.update(repr(_option_groups(option)).encode())
    return digest.hexdigest()


def static_signature(model) -> str:
    digest = hashlib.sha256()
    digest.update(repr((model.nbody, model.ngeom, model.nsite, model.nmesh, model.ntex, model.nmat)).encode())
    _hash_arrays(digest, model, STATIC_FIELDS)
    return digest.hexdigest()


@dataclass
class SceneExport:
    key: str
    directory: Path
    ent_bodies: np.ndarray
    near: float
    triangles: int
    export_s: float
    from_cache: bool
    depth_sites: tuple[int, ...] = ()

    @property
    def pack(self) -> Path:
        return self.directory / "pack.npz"

    @property
    def texpack(self) -> Path:
        return self.directory / "texpack.npz"


def inherited_shininess(scene):
    """Resolve invalid exponents from the preceding opaque draw on the export copy."""
    last = None
    values = {}
    for geom in scene.geoms[:scene.ngeom]:
        if geom.rgba[3] < .995:
            continue
        shininess = float(geom.shininess)
        if 0 <= shininess <= 1:
            last = shininess
        elif shininess < 0 and geom.matid >= 0:
            values.setdefault(int(geom.matid), set()).add(last)
    return tuple(sorted((mat, next(iter(ids))) for mat, ids in values.items()
                        if len(ids) == 1 and None not in ids))


def legacy_uv_bindings(model, scene):
    """Resolve opaque UV meshes on MuJoCo 3.2.2 without editing the simulation.

    For explicit mesh UVs that renderer binds a 2D target even for a cube texture.
    GL leaves the last 2D binding active. Skip ambiguous uses of a shared material.
    """
    previous = None
    uses = {}
    for geom in scene.geoms[:scene.ngeom]:
        mat = int(geom.matid)
        if mat < 0:
            continue
        texture = int(model.mat_texid[mat, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])
        if texture < 0:
            continue
        kind = model.tex_type[texture]
        if kind == mujoco.mjtTexture.mjTEXTURE_2D:
            if geom.rgba[3] >= .995:
                previous = texture
        elif kind == mujoco.mjtTexture.mjTEXTURE_CUBE:
            explicit = geom.texcoord and geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.rgba[3] >= .995
            uses.setdefault(mat, set()).add(previous if explicit else None)
    return tuple(sorted((mat, next(iter(ids))) for mat, ids in uses.items()
                        if len(ids) == 1 and None not in ids))


def export_model(model, option, cache_root=None, *, static_key=None, gouraud=False, deferred=False, gl8=False,
                 bindings=(), shininess=(), project_cubes=False) -> SceneExport:
    """Export ``model`` as seen with ``option``; reuse an existing cache entry with the same key."""
    mjx_dump, mujoco_export, exporter_hash = _load_exporter()
    if gl8 and not gouraud:
        raise ValueError("GL8 export requires Gouraud shading")
    variant = "gl12-gl8" if gl8 else "gl12" if gouraud else "ggx" if deferred else "base"
    if project_cubes and gl8:
        variant += ":cube-plane-1024-v2"
    if shininess:
        variant += ":shine:" + repr(shininess)
    if bindings:
        variant += ":uv:" + repr(bindings)
    key = hashlib.sha256("|".join((FORMAT_VERSION, variant, mujoco.__version__, exporter_hash,
                                   static_key or static_signature(model),
                                   dynamic_signature(model, option))).encode()).hexdigest()[:24]
    root = Path(cache_root or paths.cache_dir())
    directory = root / key
    meta_path = directory / "meta.json"
    with _lock:
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            return SceneExport(key, directory, np.load(directory / "ent_bodies.npy"), meta["near"],
                               meta["triangles"], 0.0, True, tuple(meta.get("depth_sites", ())))
        started = time.perf_counter()
        work = copy.deepcopy(model)  # hide_invisible edits geom groups; keep the live model untouched
        for mat, value in shininess:
            work.mat_shininess[mat] = value
        for mat, texture in bindings:
            work.mat_texid[mat, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = texture
        vopt = mujoco.MjvOption()
        vopt.geomgroup[:] = option.geomgroup
        vopt.sitegroup[:] = option.sitegroup
        mjx_dump.hide_invisible(work, vopt)
        options = {"deferred": True} if gouraud or deferred else {}
        if gouraud:
            options["cylinder_slices"] = int(model.vis.quality.numslices)
        pack, info, aux = mjx_dump.build_pack(work, vopt, **options)
        texpack, _ = mujoco_export.build_texpack(work, vopt, pack, **options)
        sites, site_pack = (), None
        if gouraud:
            from .mujoco_gl import prepare_display_lists
            from .mujoco_sites import depth_site_pack

            sites, site_pack = depth_site_pack(model, option, mjx_dump, pack["near"], gl8=gl8)
            prepare_display_lists(work, pack, texpack)
            if project_cubes and gl8:
                from .mujoco_gl import _bake_cross_faces

                _bake_cross_faces(texpack)
        tmp = root / f".tmp_{key}_{os.getpid()}_{threading.get_ident()}"
        tmp.mkdir(parents=True, exist_ok=True)
        np.savez(tmp / "pack.npz", **pack)
        np.savez(tmp / "texpack.npz", **texpack)
        if sites:
            np.savez(tmp / "depth_sites.npz", **site_pack)
        np.save(tmp / "ent_bodies.npy", np.asarray(aux["ent_bodies"], np.int64))
        elapsed = time.perf_counter() - started
        (tmp / "meta.json").write_text(json.dumps({
            "format": FORMAT_VERSION, "mujoco": mujoco.__version__, "exporter_sha256_16": exporter_hash,
            "near": float(pack["near"]), "triangles": int(len(pack["F"])), "entities": int(info["entities"]),
            "skipped": info["skipped"], "depth_sites": sites, "export_s": elapsed}, indent=1))
        try:
            os.replace(tmp, directory)
        except OSError:  # another process published the same key first
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)
        return SceneExport(key, directory, np.asarray(aux["ent_bodies"], np.int64), float(pack["near"]),
                           int(len(pack["F"])), elapsed, False, sites)


def entity_poses(data, ent_bodies) -> np.ndarray:
    """World pose (xyz + wxyz) of every exported entity body."""
    return np.concatenate([data.xpos[ent_bodies], data.xquat[ent_bodies]], axis=1)


def camera_from_scene(scene, width, height):
    """Pinhole intrinsics (fx, fy, cx, cy) and OpenCV world-from-camera matrix of ``scene.camera[0]``.

    Uses the OpenGL frustum produced by ``mjv_updateScene``, so fixed, tracking and free cameras
    and per-frame clip-plane changes are all handled the same way as the native renderer.
    """
    # Mono rendering uses the average of the two eye cameras (mjv_averageCamera); camera[0]
    # alone is shifted by half the inter-pupillary distance.
    cams = [scene.camera[0], scene.camera[1]]
    mean = lambda name: np.mean([np.asarray(getattr(c, name), np.float64) for c in cams], axis=0)
    near = float(mean("frustum_near"))
    half_width = float(mean("frustum_width"))
    center = float(mean("frustum_center"))
    top, bottom = float(mean("frustum_top")), float(mean("frustum_bottom"))
    if cams[0].orthographic:
        raise ValueError("Orthographic cameras are not supported by the T2 backend")
    if half_width <= 0:  # 0 means "use the viewport aspect ratio" (MuJoCo mjvGLCamera)
        half_width = 0.5 * (top - bottom) * width / height
    fx = width * near / (2.0 * half_width)
    fy = height * near / (top - bottom)
    cx = width * (half_width - center) / (2.0 * half_width)
    cy = height * top / (top - bottom)
    forward = mean("forward")
    forward /= np.linalg.norm(forward)
    up = mean("up")
    up -= forward * float(up @ forward)
    up /= np.linalg.norm(up)
    right = np.cross(forward, up)
    world_from_camera = np.eye(4)
    world_from_camera[:3, 0] = right
    world_from_camera[:3, 1] = -up
    world_from_camera[:3, 2] = forward
    world_from_camera[:3, 3] = mean("pos")
    return (fx, fy, cx, cy), world_from_camera, near, float(mean("frustum_far"))
