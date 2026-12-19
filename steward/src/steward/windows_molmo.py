"""Expose the pinned MolmoSpaces cache to its offline Windows resource manager."""

from functools import partialmethod
import gzip
import json
import os
from pathlib import Path
import re
import tempfile


_CACHE = "assets/molmospaces/cache/"


def portable_path(name):
    """Escape iTHOR floor-plan prefixes before the common archive path checks."""
    if not name.startswith(_CACHE):
        return name
    return re.sub(r"(FP[0-9]+):", r"\1%3A", name)


def portable_file(name, data):
    """Keep the cache path index and file references in sync, preserving MuJoCo identifiers."""
    if not name.startswith(_CACHE):
        return data

    def escape(raw):
        return re.sub(rb"(FP[0-9]+):", rb"\1%3A", raw)

    if name.endswith("/mjthor_resources_combined_meta.json.gz"):
        paths = gzip.decompress(data)
        converted = escape(paths)
        return gzip.compress(converted, mtime=0) if converted != paths else data
    if not name.endswith((".xml", ".obj", ".json")) or b"FP" not in data:
        return data
    if name.endswith(".xml"):
        return re.sub(rb"""\bfile\s*=\s*(?:"[^"]*"|'[^']*')""", lambda m: escape(m[0]), data)
    if name.endswith(".obj"):
        return re.sub(rb"(?m)^mtllib .+", lambda m: escape(m[0]), data)
    return re.sub(rb'"[^"\n]+\.(?:obj|xml|png|mtl|npz)"', lambda m: escape(m[0]), data)


def prepare():
    """Publish installed versions only after Steward linked the release's local assets."""
    import mujoco
    from benchmark_download import _extended
    from molmospaces_resources.constants import LOCAL_MANIFEST_NAME
    from molmospaces_resources.manager import ResourceManager

    cache = Path(os.environ["MLSPACES_CACHE_DIR"])
    assets = Path(os.environ["MLSPACES_ASSETS_DIR"])
    versions = json.loads((cache / LOCAL_MANIFEST_NAME).read_bytes())
    installed = {}
    for kind, sources in versions.items():
        installed[kind] = {}
        for source, choices in sources.items():
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError(f"expected one published version of {kind}/{source}")
            version = choices[0]
            if not (cache / kind / source / version).is_dir() or not (assets / kind / source).is_dir():
                raise FileNotFoundError(f"missing MolmoSpaces assets for {kind}/{source}/{version}")
            installed[kind][source] = version
    for filename in ("material-database.json", "material_to_textures.json"):
        index = assets / "objects/thor" / filename
        if not index.is_file():
            raise FileNotFoundError(f"missing MolmoSpaces index {index}")

    # The cache manifest lists available versions. The active install selects one per source.
    manifest = assets / LOCAL_MANIFEST_NAME
    if not manifest.is_file() or json.loads(manifest.read_bytes()) != installed:
        with tempfile.NamedTemporaryFile(dir=assets, delete=False) as file:
            temporary = Path(file.name)
            file.write(json.dumps(installed).encode())
        try:
            temporary.replace(manifest)
        finally:
            temporary.unlink(missing_ok=True)
    os.environ["MLSPACES_CACHE_LOCK"] = "False"

    # Steward already materialized every cache path via directory or hard links.
    ResourceManager.install_packages = partialmethod(ResourceManager.install_packages, skip_linking=True)

    from_file = mujoco.MjSpec.from_file

    def load_scene(filename, *args, **kwargs):
        spec = from_file(filename, *args, **kwargs)
        base = Path(filename).absolute().parent
        if base.is_relative_to(assets / "scenes"):
            # MuJoCo normalizes backslashes, including the Windows long-path prefix.
            # Serve just the affected resources through its in-memory filesystem.
            for item in (*spec.meshes, *spec.textures):
                if item.file:
                    path = os.path.abspath(base / item.file)
                    if len(path) >= 260:
                        spec.assets[item.file] = _extended(Path(path)).read_bytes()
        return spec

    mujoco.MjSpec.from_file = staticmethod(load_scene)
