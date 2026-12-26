"""Resolve read-only World assets independently of writable episodes and fitted meshes."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from steward import benchmark_download as catalog

_VISUAL = Path(__file__).resolve().parents[3] / "assets" / "visual"
_PREFIXES = ("/home/steward-benchmarks/", "/mnt/sfs_steward/steward-benchmarks/")


def visual_source(family: str) -> Path:
    """Resolve at use time so the CLI's --bench-root applies to asset generators too."""
    root = catalog.installation()
    if root:
        source = root / catalog.WORLD / "assets" / "visual" / family
        if source.is_dir():
            return source
    return _VISUAL / family


def visual_cache(source: Path, name: str | None = None, *, content: bytes = b"", parameters: tuple = ()) -> Path:
    """Separate derived files by installation, source bytes and exact fitting parameters."""
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    digest = hashlib.sha256(os.fsencode(source.resolve()))
    digest.update(b"\0" + repr(parameters).encode() + b"\0")
    digest.update(content)
    key = digest.hexdigest()[:32]
    cache = (base / "steward" / "meshes" / key / "visual" / source.name).resolve()
    mount = catalog.installation()
    if mount and cache.is_relative_to(mount.resolve()):
        raise ValueError("Set XDG_CACHE_HOME outside the read-only benchmark installation")
    return catalog._path(cache, name) if name is not None else cache


def write_mesh(path: Path, content: bytes) -> None:
    """Publish complete OBJ files even when multiple episodes start simultaneously."""
    with catalog._write(path) as output:
        output.write(content)


def mounted_variants() -> set[str]:
    """Include only published open-object scenarios available on this installation."""
    root = catalog.installation()
    if not root:
        return set()
    records = root / catalog.WORLD / "data" / "scenarios"
    published = json.loads(catalog.PINS.read_bytes())["worlds"]
    return {p.stem for p in records.glob("open-*.json") if p.stem in published}


def _asset_path(root: Path, value: str) -> str:
    for prefix in _PREFIXES:
        if value.startswith(prefix):
            relative = value[len(prefix):]
            if (relative.startswith((catalog.WORLD + "assets/", catalog.WORLD + "data/imports/"))
                    or relative == catalog.WORLD + "src/steward/assets/lab_rack/packet.obj"):
                return str(catalog._path(root, relative))
    return value


def read_world_scene(path: Path) -> dict:
    """Relocate published mesh and texture paths without changing saved scenes or tasks."""
    scene = json.loads(path.read_bytes())
    root = catalog.installation()
    if not root:
        return scene
    root = root.resolve()
    for ent in scene.get("entities", []):
        for link in ent.get("body", {}).get("links", []):
            for group in ("visual", "collision"):
                for geom in link.get("geometry", {}).get(group, []):
                    if geom.get("kind") != "mesh":
                        continue
                    for field in ("ref", "textureFile"):
                        if geom.get(field):
                            geom[field] = _asset_path(root, geom[field])
    return scene
