"""Resolve current World data and release-pinned benchmark runtimes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from functools import lru_cache
import gzip
import hashlib
from http.client import HTTPException
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener, getproxies_environment
import zipfile


BASE = "https://linxlab-research.com/steward_data/steward-benchmarks/"
PINS = Path(__file__).with_name("benchmark_downloads.json")
SPLIT_PATHS = {v: f"config/benchmark-splits.{v}.json" for v in ("v1", "v2", "v2.1", "v2.2")}
PACKAGED_SPLIT = Path(__file__).with_name("benchmark-splits.v2.1.json")
# The taxonomy and the v2.1 validation matrix pin the task list under "split".
PACKAGED_PINS = {"v2.1": "split", "v2.2": "splitV22"}
LIBERO = "53b6776952c61959f75ac9a9e413f0cd383ab7a9b98f24a899e50b61ec315fb6"
WORLD = "sources/steward/"
MOUNT = Path("/mnt/sfs_steward/steward-benchmarks")
MANISKILL_PYTHON = {"maniskill2": "STEWARD_MANISKILL2_PYTHON", "maniskill3": "STEWARD_MANISKILL3_PYTHON"}
# Removing the paired Worlds changed only the World list. Keep the verified simulator
# archives and still check the active pins before selecting any cached scenario.
_COMPATIBLE_CACHES = {"9ff760d3f8a931b6": "cb6505404a5b7a0f"}
# Follow the same explicit proxy environment as the command-line download client.
_open = build_opener(ProxyHandler(getproxies_environment())).open


class DownloadError(Exception):
    """A required file could not be installed. No episode should start."""


def installation():
    """Prefer the operator's installation, then a mounted catalog."""
    configured = os.getenv("STEWARD_BENCH_ROOT")
    if configured:
        return Path(configured)
    return MOUNT if (MOUNT / "scenarios").is_dir() else None


@lru_cache(maxsize=1)
def _retired_worlds(pins: Path) -> set[str]:
    worlds = json.loads(pins.read_bytes())["worlds"]
    return {name + "-open" for name in worlds if not name.startswith("open-")}.difference(worlds)


def retired_world(name: str) -> bool:
    """Identify former paired World names without reserving arbitrary private -open names."""
    return name.endswith("-open") and name in _retired_worlds(PINS)


def bundle_scenes(bundle):
    """Read lightweight catalog data without touching SFS or downloading archives."""
    return json.loads(PINS.read_bytes())["bundles"][bundle]["scenes"]


@lru_cache(maxsize=16)
def _install_bundle(root, digest):
    # A single episode resolves the same bundle from World, authoring and Ego.
    _unpack(root, digest)


def bundle_directory(bundle, scene):
    """Resolve a pinned native scene and its sibling resources as one unit."""
    spec = json.loads(PINS.read_bytes())["bundles"][bundle]
    expected = spec["scenes"][scene]["manifest"]
    relative = f"{WORLD}assets/{bundle}/{scene}"
    root = installation()
    if root:
        directory = _path(root.resolve(), relative)
        if _valid(directory / "manifest.json", expected):
            return directory
        if os.getenv("STEWARD_BENCH_ROOT"):
            raise DownloadError(f"missing or outdated {directory}/manifest.json")
    cache = DownloadCache()
    _install_bundle(cache.root, spec["archive"])
    directory = _path(cache.root, relative)
    if not _valid(directory / "manifest.json", expected):
        raise DownloadError(f"invalid bundle manifest for {scene}")
    return directory


def published_world(name):
    """Read a named World from one installation or its public SFS mirror."""
    if name not in json.loads(PINS.read_bytes())["worlds"]:
        return None
    root = installation()
    if root:
        data = (root / WORLD / "data").resolve()
        record = _path(data, f"scenarios/{name}.json")
        if record.is_file():
            scene = json.loads(record.read_bytes())["scene"]
            return record, _path(data, f"scenes/{scene}.json")
        raise DownloadError(f"missing installed World record: {record}")
    return DownloadCache().world(name)


def _extended(path):
    """Use Win32 extended paths for long published BDDL and initial-state filenames."""
    if sys.platform != "win32" or str(path).startswith("\\\\?\\"):
        return path
    value = str(path.absolute())
    return Path("\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value)


def _path(root, name):
    if (any(part in ("", ".", "..") for part in name.split("/")) or "\\" in name or ":" in name
            or "\x00" in name):
        raise DownloadError(f"unsafe benchmark path {name!r}")
    path = root / name
    if sys.platform == "win32" and len(str(path)) >= 248:
        path = _extended(path)
        root = _extended(root)
    if not path.resolve().is_relative_to(root):
        raise DownloadError(f"benchmark path escapes cache: {name!r}")
    return path


@contextmanager
def _write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as stream:
            yield stream
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def _fetch(root, local, source, digest, compressed=False, cancel=None):
    path = _path(root, local)
    _path(root, source)
    if _valid(path, digest):
        return path
    for attempt in range(3):
        if cancel and cancel.is_set():
            raise DownloadError("benchmark preparation cancelled")
        try:
            with _open(BASE + quote(source), timeout=25) as response, _write(path) as stream:
                reader = gzip.GzipFile(fileobj=response) if compressed else response
                checksum = hashlib.sha256()
                while block := reader.read(1024 * 1024):
                    if cancel and cancel.is_set():
                        raise DownloadError("benchmark preparation cancelled")
                    checksum.update(block)
                    stream.write(block)
                if checksum.hexdigest() != digest:
                    raise DownloadError(f"SHA-256 mismatch for {source}, check the published benchmark version")
            return path
        except (HTTPException, OSError, EOFError) as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code not in (408, 429) and exc.code < 500):
                raise DownloadError(f"cannot download {source}: {exc}") from exc
            time.sleep(0.5 * (attempt + 1))


def _materialize(path, data):
    if not path.exists() or path.read_bytes() != data:
        with _write(path) as stream:
            stream.write(data)


def _snapshot(local, digest):
    return local, f"downloads/{digest}.gz", digest, True


def _unpack(root, digest, cancel=None):
    if cancel and cancel.is_set():
        raise DownloadError("benchmark preparation cancelled")
    rel = f"downloads/{digest}.zip"
    archive = _fetch(root, rel, rel, digest, cancel=cancel)
    with zipfile.ZipFile(archive) as files:
        for item in files.infolist():
            if cancel and cancel.is_set():
                raise DownloadError("benchmark preparation cancelled")
            name = item.filename
            if sys.platform == "win32" and name.startswith("assets/molmospaces/cache/"):
                from steward.windows_molmo import portable_file, portable_path

                dest = _path(root, portable_path(name))
                data = portable_file(name, files.read(item))
            else:
                dest = _path(root, name)
                data = files.read(item)
            if item.filename.startswith(WORLD + "data/scenes/"):
                prefix = json.dumps(root.as_posix() + "/", ensure_ascii=False)[1:-1]
                for old in ("/home/steward-benchmarks/", "/mnt/sfs_steward/steward-benchmarks/"):
                    data = data.replace(old.encode(), prefix.encode())
            _materialize(dest, data)


def _libero(root, name, cancel=None):
    if name != "libero-plus":
        archive = _fetch(root, "downloads/libero.zip", "downloads/libero-8f1084e3.zip", LIBERO, cancel=cancel)
        with zipfile.ZipFile(archive) as files:
            for item in files.infolist():
                if cancel and cancel.is_set():
                    raise DownloadError("benchmark preparation cancelled")
                rel = item.filename.partition("/")[2]
                if rel.startswith("libero/libero/") and not item.is_dir():
                    _materialize(_path(root, "sources/LIBERO-master/" + rel), files.read(item))
    package = {"libero": "LIBERO-master/libero/libero", "libero-plus": "LIBERO-plus/libero/libero",
               "libero-pro": "LIBERO-PRO/liberopro/liberopro"}[name]
    base = root / "sources" / package
    config = {"benchmark_root": str(base), "bddl_files": str(_extended(base / "bddl_files")),
              "init_states": str(_extended(base / "init_files")), "assets": str(base / "assets"),
              "datasets": str(root / "datasets")}
    _materialize(root / "config" / name / "config.yaml", json.dumps(config).encode())


def _link_assets(link, target, cancel=None):
    """Prefer an alias. NTFS hard links also work without developer mode."""
    if link.is_symlink():
        return
    if not link.exists():
        try:
            link.symlink_to(target, target_is_directory=True)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
    directory = _extended(link.parent / target)
    link = _extended(link)
    if not directory.is_dir():
        raise DownloadError(f"missing asset directory {directory}")
    for path in directory.rglob("*"):
        if cancel and cancel.is_set():
            raise DownloadError("benchmark preparation cancelled")
        if path.is_file():
            alias = link / path.relative_to(directory)
            alias.parent.mkdir(parents=True, exist_ok=True)
            if not alias.exists():
                alias.hardlink_to(path)
            elif not alias.samefile(path):
                # A repaired cache file has a new file ID. Retarget the alias atomically.
                with tempfile.TemporaryDirectory(dir=alias.parent) as staging:
                    replacement = Path(staging) / "link"
                    replacement.hardlink_to(path)
                    replacement.replace(alias)


def packaged_split(digest, version="v2.1"):
    """Read a pinned partition independent of checkout line endings."""
    path = PACKAGED_SPLIT.with_name(Path(SPLIT_PATHS[version]).name)
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise DownloadError(f"SHA-256 mismatch for packaged {version} split manifest")
    return data


def _packaged_versions(pins):
    """Older releases used the unversioned split pin for v1 or v2."""
    if "splitV2" not in pins:
        return {}
    return {version: pins[key] for version, key in PACKAGED_PINS.items() if key in pins}


def split_manifest(root, version):
    """Use bundled revisions only for a recognized installation of the published catalog."""
    pins = json.loads(PINS.read_bytes())
    previous = root / SPLIT_PATHS["v2"]
    if version is None or version in PACKAGED_PINS:
        available = _packaged_versions(pins)
        requested = version or next(reversed(available), None)
        if requested and requested not in available:
            raise DownloadError(f"this release does not include a {requested} split manifest")
        # An explicitly selected file takes precedence, including a corrupt one.
        order = sorted(available, key=lambda v: v == requested, reverse=True)
        for installed in order:
            path = root / SPLIT_PATHS[installed]
            if os.path.lexists(path):
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != available[installed]:
                    raise DownloadError(f"SHA-256 mismatch for installed {installed} split manifest")
                if installed == requested:
                    return installed, raw
                return requested, packaged_split(available[requested], requested)
        if available and _valid(previous, pins["splitV2"]):
            return requested, packaged_split(available[requested], requested)
    if version is None:
        version = "v2" if os.path.lexists(previous) else "v1"
    return version, (root / SPLIT_PATHS[version]).read_bytes()


class DownloadCache:
    """Keep executable adapters pinned while tracking the current World files."""

    def __init__(self):
        data = PINS.read_bytes()
        self.pins = json.loads(data)
        # Changing only the partition must not invalidate gigabytes of v1 simulator archives.
        if "splitV1" in self.pins:
            assets = self.pins.copy()
            assets.pop("worldRuntime", None)
            assets.pop("splitV2", None)
            assets.pop("splitV22", None)
            assets["split"] = assets.pop("splitV1")
            data = (json.dumps(assets, indent=2) + "\n").encode()
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        key = hashlib.sha256(data).hexdigest()[:16]
        self.root = (base / "steward" / "benchmarks" / _COMPATIBLE_CACHES.get(key, key)).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._installed = set()
        self.split_version = None

    def catalog(self, split, version=None):
        """Fetch small catalogs only, including the split manifest when requested."""
        if split:
            versions = {"v1": self.pins.get("splitV1", self.pins["split"])}
            if "splitV1" in self.pins:
                versions["v2"] = self.pins.get("splitV2", self.pins["split"])
            versions.update(_packaged_versions(self.pins))
            version = version or next(reversed(versions))
            if version not in versions:
                raise DownloadError(f"this release does not include a {version} split manifest")
            digest = versions[version]
            if version in PACKAGED_PINS:
                _materialize(self.root / SPLIT_PATHS[version], packaged_split(digest, version))
            else:
                _fetch(self.root, *_snapshot(SPLIT_PATHS[version], digest))
            self.split_version = version
        return [_fetch(self.root, *_snapshot(key, digest)) for key, digest in self.pins["catalog"].items()
                if not split or key != "scenarios/steward-open.toml"]

    def _world_root(self, name, cancel=None, progress=None):
        if name not in self.pins["worlds"]:
            raise DownloadError(f"no published World for {name}")
        if "worldRuntime" in self.pins:
            from steward.world_download import sync_world

            return sync_world(self.root, name, cancel, progress)
        _unpack(self.root, self.pins["worlds"][name], cancel)
        return self.root

    def world(self, name):
        """Resolve both paths inside the same completed snapshot."""
        root = self._world_root(name)
        record = _path(root, WORLD + f"data/scenarios/{name}.json")
        return record, _path(root, WORLD + "data/scenes/" + json.loads(record.read_bytes())["scene"] + ".json")

    def portable(self, name, spec):
        """Use the local simulator Python and never copy the host's ARM interpreters or drivers."""
        env = spec.setdefault("env", {})
        required = spec.get("requires", [])
        spec["python"] = sys.executable
        if sys.platform != "win32" and name in MANISKILL_PYTHON and (python := os.getenv(MANISKILL_PYTHON[name])):
            if not Path(python).is_absolute():
                raise DownloadError(f"{MANISKILL_PYTHON[name]} must be an absolute Python path")
            spec["python"] = python
        for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "VK_ICD_FILENAMES", "__EGL_VENDOR_LIBRARY_FILENAMES",
                    "LIBGL_DRIVERS_PATH", "MAGICK_HOME"):
            env.pop(key, None)
        if name not in self.pins["groups"]:
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            spec["requires"] = [path for path in required
                                if not path.startswith((WORLD + "src/", WORLD + "assets", WORLD + "data/imports"))]
            if sys.platform != "linux":
                env.pop("PYOPENGL_PLATFORM", None)
                env.pop("MUJOCO_GL", None)
            return
        spec["requires"] = [p for p in required
                            if not p.startswith("envs/magick/") and not p.endswith("/site-packages/sapien")]
        for key, value in env.items():
            env[key] = value.replace("/home/steward-benchmarks/", "{root}/")
        paths = [p for p in env.get("PYTHONPATH", "").split(":") if p.startswith("{root}/sources/")]
        extra = {"maniskill2": "ms2", "maniskill3": "ms3", "libero-pro": "pro", "aloha": "aloha/site"}
        if name in extra:
            paths.append("{root}/envs/" + extra[name])
        env["PYTHONPATH"] = os.pathsep.join(paths)

        if sys.platform == "win32":
            from steward.windows_benchmark import RUNTIMES, configure

            if name in RUNTIMES:
                configure(name, spec)

    def prepare(self, name, cancel=None, progress=None):
        """Prepare the shared runtime or return a standalone snapshot for a live World."""
        if "worldRuntime" in self.pins and name in self.pins["worlds"]:
            snapshot = self._world_root(name, cancel, progress)
            for path, digest in self.pins["worldRuntime"].items():
                source = _fetch(self.root, "downloads/" + digest, path, digest, cancel=cancel)
                _materialize(_path(snapshot, path), source.read_bytes())
            return snapshot
        if name in self._installed:
            return
        if name not in self.pins["groups"]:
            self.world(name)
        else:
            private = sys.platform == "win32" and name == "maniskill3"
            if sys.platform != "win32" and name in MANISKILL_PYTHON and (python := os.getenv(MANISKILL_PYTHON[name])):
                if not Path(python).is_absolute() or not Path(python).is_file() or not os.access(python, os.X_OK):
                    raise DownloadError(f"check {MANISKILL_PYTHON[name]}: cannot execute {python}")
            elif not private and name in ("robotwin", "simplerenv", *MANISKILL_PYTHON) and find_spec("sapien") is None:
                if name in MANISKILL_PYTHON:
                    raise DownloadError(f"{name} requires SAPIEN. Set {MANISKILL_PYTHON[name]} to the absolute "
                                        "path of a Python interpreter with a compatible SAPIEN installation.")
                raise DownloadError(f"{name} requires a compatible SAPIEN installation in {sys.executable}")
            with ThreadPoolExecutor(max_workers=4) as pool:
                work = [pool.submit(_unpack, self.root, digest, cancel) for digest in self.pins["groups"][name]]
                try:
                    for count, task in enumerate(as_completed(work), 1):
                        task.result()
                        if progress:
                            progress(count, len(work))
                finally:
                    for task in work:
                        task.cancel()
            if name in ("libero", "libero-plus", "libero-pro"):
                _libero(self.root, name, cancel)
            if name == "vlabench":
                link = self.root / "sources/VLABench/VLABench/assets/scene"
                _link_assets(link, "scenes", cancel)
            if name == "molmospaces":
                for version in (self.root / "assets/molmospaces/cache").glob("*/*/*"):
                    if version.is_dir():
                        link = self.root / "assets/ml-live" / version.parent.parent.name / version.parent.name
                        link.parent.mkdir(parents=True, exist_ok=True)
                        _link_assets(link, version, cancel)
        if cancel and cancel.is_set():
            raise DownloadError("benchmark preparation cancelled")
        self._installed.add(name)
