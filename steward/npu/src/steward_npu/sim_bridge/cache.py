"""Content-hash disk cache for SAPIEN 3 / USD scene exports.

Concurrency-safe additive layout using per-key ``fcntl.flock`` locks:
  - Static scene arrays (``shared/pack.npz``, ``shared/template.npz``,
    ``shared/lit_extra.npz``, ``shared/template.json``, ``shared/lights.json``)
    are written once atomically and NEVER deleted when additional episodes or
    tasks share the same static geometry.
  - Episode poses and calibration are refreshed under the same per-key lock.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

CACHE_FORMAT_VERSION = "sim-bridge-s3-4"
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
_LOCK = threading.RLock()


def _file_stat_sig(path_str: str | None) -> str:
    if not path_str:
        return ""
    try:
        st = os.stat(path_str)
        return f"{path_str}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return str(path_str)


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(os.path.relpath(src, dst.parent), dst)
        except FileExistsError:
            pass


def _hash_array(h, arr: np.ndarray) -> None:
    h.update(f"{arr.shape}:{arr.dtype}".encode())
    data = memoryview(np.ascontiguousarray(arr).reshape(-1)).cast("B")
    chunk_bytes = 1 << 20
    for start in range(0, len(data), chunk_bytes):
        h.update(data[start:start + chunk_bytes])


def compute_fast_sapien_key(
    scene: Any,
    *,
    hidden_ids=(),
    skip_names=(),
    near: float = 0.01,
    include_lit: bool = False,
) -> tuple[str | None, list[Any]]:
    """Compute a pre-export cache key directly from a live SAPIEN 3 scene.

    Hashes entity visibility, shape transforms, disk asset stat signatures, material
    factors (including specular & emission), texture stat signatures (sRGB + mipmaps),
    and scene lighting. In-memory mesh arrays are hashed by content. Returns
    ``(None, [])`` when a texture cannot be fingerprinted without full export.
    """
    import sapien

    hidden = set(int(x) for x in hidden_ids)
    skip = set(skip_names)
    h = hashlib.sha256()
    h.update(f"{CACHE_FORMAT_VERSION}|fast|lit={int(include_lit)}|near={float(near):.8g}".encode())
    handles: list[Any] = []

    def _hash_material_and_textures(mt: Any, parent_fn_sig: str, part_idx: int) -> bool:
        h.update(np.asarray(mt.base_color, np.float32).tobytes())
        h.update(
            f"{float(getattr(mt, 'roughness', 0.5)):.6g}:"
            f"{float(getattr(mt, 'metallic', 0.0)):.6g}:"
            f"{float(getattr(mt, 'specular', 0.5)):.6g}".encode()
        )
        h.update(np.asarray(getattr(mt, "emission", [0.0, 0.0, 0.0]), np.float32).tobytes())
        for tattr in (
            "base_color_texture",
            "roughness_texture",
            "metallic_texture",
            "normal_texture",
            "emission_texture",
        ):
            tex = getattr(mt, tattr, None)
            if tex is None:
                h.update(f"{tattr}:none".encode())
                continue
            tfn = getattr(tex, "filename", None)
            srgb = bool(getattr(tex, "is_srgb", True))
            mips = int(getattr(tex, "mipmap_levels", 1) or 1)
            if tfn:
                h.update(f"{tattr}:{_file_stat_sig(tfn)}:{srgb}:{mips}".encode())
            elif parent_fn_sig:
                # Embedded texture inside a file-backed asset: bind to parent stat + part index + texture dims
                h.update(
                    f"{tattr}:emb:{parent_fn_sig}:p{part_idx}:"
                    f"{getattr(tex, 'width', 0)}x{getattr(tex, 'height', 0)}:{srgb}:{mips}".encode()
                )
            else:
                # Unbacked in-memory texture: cannot safely fast-hash without full export
                return False
        return True

    for e in scene.entities:
        if e.name in skip or int(e.per_scene_id) in hidden:
            continue
        rb = e.find_component_by_type(sapien.render.RenderBodyComponent)
        if rb is None or float(getattr(rb, "visibility", 1.0)) <= 0:
            continue
        shapes = list(rb.render_shapes)
        if not shapes:
            continue
        shape_valid = False
        h.update(f"E:{e.name}:{len(shapes)}".encode())
        for vs in shapes:
            tn = type(vs).__name__
            h.update(tn.encode())
            lp = vs.local_pose
            h.update(np.asarray(lp.p, np.float64).tobytes())
            h.update(np.asarray(lp.q, np.float64).tobytes())
            fn = getattr(vs, "filename", None)
            fn_sig = _file_stat_sig(fn)
            if fn_sig:
                h.update(fn_sig.encode())
            for attr in ("scale", "half_size", "radius", "half_length"):
                val = getattr(vs, attr, None)
                if val is not None:
                    h.update(np.asarray(val, np.float64).tobytes())
            if tn in ("RenderShapeTriangleMesh", "RenderShapeBox") and hasattr(vs, "parts"):
                for p_idx, part in enumerate(vs.parts):
                    tris = np.asarray(part.triangles)
                    if not len(tris):
                        continue
                    shape_valid = True
                    verts = np.asarray(part.vertices, np.float32)
                    h.update(f"P{p_idx}:{verts.shape}:{tris.shape}".encode())
                    if not fn_sig:
                        _hash_array(h, verts)
                        _hash_array(h, tris)
                        for methods in (("get_vertex_uv", "get_uv"), ("get_vertex_normal", "get_normal")):
                            getter = next((getattr(part, name) for name in methods if hasattr(part, name)), None)
                            if getter is None:
                                continue
                            try:
                                values = getter()
                            except Exception:
                                return None, []
                            h.update(methods[0].encode())
                            _hash_array(h, np.asarray(values, dtype=np.float64))
                    if not _hash_material_and_textures(part.material, fn_sig, p_idx):
                        return None, []
            elif tn in (
                "RenderShapeBox",
                "RenderShapeSphere",
                "RenderShapeCapsule",
                "RenderShapeCylinder",
                "RenderShapePlane",
            ):
                shape_valid = True
                if not _hash_material_and_textures(vs.material, fn_sig, 0):
                    return None, []
        if shape_valid:
            handles.append(e)

    h.update(np.asarray(scene.ambient_light, np.float64)[:3].tobytes())
    for e in scene.entities:
        for comp in e.components:
            ltn = type(comp).__name__
            if "Light" not in ltn:
                continue
            pm = np.asarray((comp.pose if hasattr(comp, "pose") else e.pose).to_transformation_matrix(), np.float64)
            h.update(ltn.encode())
            h.update(np.asarray(comp.color, np.float64)[:3].tobytes())
            h.update(pm.tobytes())
            h.update(json.dumps([
                bool(getattr(comp, "shadow", False)),
                float(getattr(comp, "shadow_half_size", 0.0) or 0.0),
            ]).encode())
    return h.hexdigest()[:24], handles


def compute_scene_fingerprint(export: Any, *, include_lit: bool) -> str:
    """Compute a deterministic content hash for a ``Sapien3LiveExport`` / ``SceneSnapshot``."""
    h = hashlib.sha256()
    h.update(f"{CACHE_FORMAT_VERSION}|lit={int(include_lit)}|near={export.near:.8g}".encode())
    h.update(json.dumps(export.entities, sort_keys=True).encode())
    # Light entries include shadow enablement and the authored shadow half-size.
    h.update(json.dumps(export.lights, sort_keys=True).encode())
    h.update(json.dumps(export.ambient, sort_keys=True).encode())

    arrays = [
        ("V", export.V),
        ("F", export.F),
        ("vobj", export.vobj),
        ("tri_obj", export.tri_obj),
        ("base", export.base),
        ("uv", export.uv),
        ("tb", export.tb),
    ]
    if include_lit:
        arrays.extend(sorted(getattr(export, "corner_data", {}).items()))
        arrays.extend([
            ("cn", export.cn),
            ("tr", export.tr),
            ("tm", export.tm),
            ("tn", export.tn),
            ("te", export.te),
            ("rough", export.rough),
            ("metal", export.metal),
            ("spec", export.spec),
            ("emis", export.emis),
        ])
    for name, arr in arrays:
        h.update(name.encode())
        _hash_array(h, arr)

    for img, fn, srgb, mips in export.textures:
        h.update(f"tex:{_file_stat_sig(fn)}:{srgb}:{mips}".encode())
        _hash_array(h, img)
    return h.hexdigest()[:24]


class SceneCache:
    """Concurrency-safe additive content-addressed cache compatible with ``loaders.sapien``."""

    def __init__(self, cache_root: str | Path | None = None) -> None:
        if cache_root is None:
            env_dir = os.environ.get("SAPIEN3_NPU_CACHE_DIR")
            if env_dir:
                cache_root = Path(env_dir)
            else:
                base = os.environ.get("SAPIEN3_NPU_RENDER_WORK") or "/tmp"
                cache_root = Path(base) / "sapien3_scene_cache"
        self.root = Path(cache_root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _atomic_write_bytes(path: Path, data: bytes) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    @staticmethod
    def _atomic_savez(path: Path, **arrays) -> None:
        tmp = path.with_name(f".{path.stem}_{os.getpid()}_{threading.get_ident()}.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, path)

    def lookup(
        self,
        key: str,
        *,
        task: str,
        name: str,
        include_lit: bool,
    ) -> tuple[Path, Path, str, str, bool] | None:
        """Check whether static assets AND ``task/name`` metadata are already ready on disk."""
        entry_dir = self.root / key
        shared = entry_dir / "shared"
        pairs = entry_dir / "pairs"
        scenes = entry_dir / "scenes"
        ep_id = f"{task}/{name}"
        ep_dir = pairs / ep_id
        sc_dir = scenes / task
        if not (shared / ".static_ok").is_file():
            return None
        if include_lit and not all((d / "lit_extra.npz").is_file() for d in (shared, sc_dir)):
            return None
        episode_ready = all((ep_dir / name).is_file() for name in ("meta.json", "pack.npz", "ent_pose.npy"))
        task_ready = all((sc_dir / name).is_file() for name in ("template.json", "template.npz", "lights.json"))
        if episode_ready and task_ready:
            return pairs, scenes, ep_id, key, True
        return None

    @contextmanager
    def _write_lock(self, key: str):
        with _LOCK, (self.root / f".lock_{key}").open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield

    def _write_episode_state(
        self, ep_dir, poses, meta, *, cam_name, width, height, K, cam2world_cv,
    ) -> None:
        K_arr = np.asarray(K, np.float64)
        c2w_gl = np.asarray(cam2world_cv, np.float64) @ GL_TO_CV
        meta["cam"] = dict(
            name=cam_name, width=int(width), height=int(height), K=K_arr.tolist(), near=meta["cam"]["near"],
        )
        meta["frames"] = [dict(cam2world_gl=c2w_gl.tolist(), K=K_arr.tolist())]

        poses = np.asarray(poses)
        if poses.shape != (len(meta["entities"]), 7) or not np.isfinite(poses).all():
            raise ValueError("Expected one finite world pose per cached entity")
        tmp_pose = ep_dir / f".ent_pose_{os.getpid()}_{threading.get_ident()}.npy"
        np.save(tmp_pose, poses[None].astype(np.float32))
        os.replace(tmp_pose, ep_dir / "ent_pose.npy")
        self._atomic_write_bytes(ep_dir / "meta.json", json.dumps(meta).encode())

    def refresh_episode(
        self, key: str, *, task: str, name: str, include_lit: bool, poses,
        cam_name: str, width: int, height: int, K: np.ndarray, cam2world_cv: np.ndarray,
    ) -> tuple[Path, Path, str, str, bool] | None:
        """Update a complete fast-key hit (or materialize a fresh episode dir from static cache)."""
        with self._write_lock(key):
            hit = self.lookup(key, task=task, name=name, include_lit=include_lit)
            if hit is not None:
                pairs, _, episode_id, _, _ = hit
                ep_dir = pairs / episode_id
                meta = json.loads((ep_dir / "meta.json").read_text())
                self._write_episode_state(
                    ep_dir, poses, meta, cam_name=cam_name, width=width, height=height, K=K, cam2world_cv=cam2world_cv,
                )
                return hit

            # Allow isolated per-worker episode names to reuse static geometry without re-extraction.
            entry_dir = self.root / key
            shared = entry_dir / "shared"
            meta_base_path = shared / "meta_base.json"
            if not (shared / ".static_ok").is_file() or not meta_base_path.is_file():
                return None
            if include_lit and not (shared / "lit_extra.npz").is_file():
                return None

            base_meta = json.loads(meta_base_path.read_text())
            pairs = entry_dir / "pairs"
            scenes = entry_dir / "scenes"
            ep_id = f"{task}/{name}"
            ep_dir = pairs / ep_id
            sc_dir = scenes / task
            ep_dir.mkdir(parents=True, exist_ok=True)
            sc_dir.mkdir(parents=True, exist_ok=True)
            _link_or_copy(shared / "template.npz", sc_dir / "template.npz")
            _link_or_copy(shared / "lights.json", sc_dir / "lights.json")
            if include_lit:
                _link_or_copy(shared / "lit_extra.npz", sc_dir / "lit_extra.npz")
            if not (sc_dir / "template.json").is_file():
                tri0 = np.cumsum([0] + [int(e["tris"]) for e in base_meta["entities"]])[:-1]
                tmpl = dict(
                    task=task,
                    entities=[
                        dict(name=e["name"], tris=int(e["tris"]), tri0=int(t0))
                        for e, t0 in zip(base_meta["entities"], tri0)
                    ],
                    textures=base_meta.get("textures", []),
                )
                self._atomic_write_bytes(sc_dir / "template.json", json.dumps(tmpl).encode())
            _link_or_copy(shared / "pack.npz", ep_dir / "pack.npz")
            meta = dict(
                format="bench_pairs-maniskill3-1",
                task=task,
                name=name,
                num_frames=1,
                entities=base_meta["entities"],
                cam=dict(near=base_meta["near"]),
                tris=int(base_meta["tris"]),
                verts=int(base_meta["verts"]),
                notes=base_meta.get("notes", []),
                cache_key=key,
                export_s=0.0,
            )
            self._write_episode_state(
                ep_dir, poses, meta, cam_name=cam_name, width=width, height=height, K=K, cam2world_cv=cam2world_cv,
            )
            return pairs, scenes, ep_id, key, True

    def get_or_write(
        self,
        export: Any,
        *,
        task: str,
        name: str,
        cam_name: str,
        width: int,
        height: int,
        K: np.ndarray,
        cam2world_cv: np.ndarray,
        include_lit: bool,
        override_key: str | None = None,
    ) -> tuple[Path, Path, str, str, bool]:
        """Return ``(pairs_root, scenes_root, episode_id, cache_key, from_cache)`` without deleting sibling episodes."""
        key = override_key or compute_scene_fingerprint(export, include_lit=include_lit)
        entry_dir = self.root / key
        shared = entry_dir / "shared"
        pairs = entry_dir / "pairs"
        scenes = entry_dir / "scenes"
        ep_id = f"{task}/{name}"
        ep_dir = pairs / ep_id
        sc_dir = scenes / task
        with self._write_lock(key):
            started = time.perf_counter()
            shared.mkdir(parents=True, exist_ok=True)
            ep_dir.mkdir(parents=True, exist_ok=True)
            sc_dir.mkdir(parents=True, exist_ok=True)
            static_reused = (shared / ".static_ok").is_file()
            if not static_reused:
                self._atomic_savez(
                    shared / "pack.npz",
                    V=export.V.astype(np.float32, copy=False),
                    F=export.F,
                    vobj=export.vobj,
                    tri_obj=export.tri_obj,
                    tri_albedo=export.base[:, :3],
                    obj_inst=np.arange(len(export.entities), dtype=np.int32),
                    near=np.float64(export.near),
                )
                tex_dict = {f"tex_{i}": img for i, (img, _fn, _srgb, _mips) in enumerate(export.textures)}
                self._atomic_savez(shared / "template.npz", base=export.base, uv=export.uv, tb=export.tb, **tex_dict)
                self._atomic_write_bytes(
                    shared / "lights.json",
                    json.dumps(dict(lights=export.lights, ambient=export.ambient)).encode(),
                )
            if not static_reused or not (shared / "meta_base.json").is_file():
                self._atomic_write_bytes(
                    shared / "meta_base.json",
                    json.dumps(dict(
                        entities=export.entities,
                        near=export.near,
                        tris=int(len(export.F)),
                        verts=int(len(export.V)),
                        notes=export.notes,
                        textures=[
                            dict(srgb=srgb, mips=mips, file=fn, shape=list(img.shape))
                            for img, fn, srgb, mips in export.textures
                        ],
                    )).encode(),
                )
            if not static_reused:
                self._atomic_write_bytes(shared / ".static_ok", key.encode())
            if include_lit and not (shared / "lit_extra.npz").is_file():
                self._atomic_savez(
                    shared / "lit_extra.npz",
                    cn=export.cn,
                    tr=export.tr,
                    tm=export.tm,
                    tn=export.tn,
                    te=export.te,
                    rough=export.rough,
                    metal=export.metal,
                    spec=export.spec,
                    emis=export.emis, **getattr(export, "corner_data", {}),
                )
            # Wire scene task directory additively (never remove sibling tasks/episodes!)
            _link_or_copy(shared / "template.npz", sc_dir / "template.npz")
            _link_or_copy(shared / "lights.json", sc_dir / "lights.json")
            if include_lit:
                _link_or_copy(shared / "lit_extra.npz", sc_dir / "lit_extra.npz")
            if not (sc_dir / "template.json").is_file():
                tri0 = np.cumsum([0] + [e["tris"] for e in export.entities])[:-1]
                tmpl = dict(
                    task=task,
                    entities=[
                        dict(name=e["name"], tris=e["tris"], tri0=int(t0))
                        for e, t0 in zip(export.entities, tri0)
                    ],
                    textures=[
                        dict(srgb=srgb, mips=mips, file=fn, shape=list(img.shape))
                        for img, fn, srgb, mips in export.textures
                    ],
                )
                self._atomic_write_bytes(sc_dir / "template.json", json.dumps(tmpl).encode())
            # Wire episode directory additively
            _link_or_copy(shared / "pack.npz", ep_dir / "pack.npz")
            meta = dict(
                format="bench_pairs-maniskill3-1",
                task=task,
                name=name,
                num_frames=1,
                entities=export.entities,
                cam=dict(near=export.near),
                tris=int(len(export.F)),
                verts=int(len(export.V)),
                notes=export.notes,
                cache_key=key,
                export_s=round(time.perf_counter() - started, 3),
            )
            self._write_episode_state(
                ep_dir, export.poses(), meta,
                cam_name=cam_name, width=width, height=height, K=K, cam2world_cv=cam2world_cv,
            )
            return pairs, scenes, ep_id, key, static_reused
