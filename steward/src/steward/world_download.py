"""Mirror the public SFS data for a World. Executable adapters remain release-pinned."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request
import warnings

from steward import benchmark_download as cdn

_PREFIXES = ("/home/steward-benchmarks/", "/mnt/sfs_steward/steward-benchmarks/")
_DATA = cdn.WORLD + "data/"
_PACKET = cdn.WORLD + "src/steward/assets/lab_rack/packet.obj"
_MAX_JSON = 16 * 1024 * 1024
_MAX_ASSET = 512 * 1024 * 1024


class _Unavailable(cdn.DownloadError):
    """No response from the public installation."""


def _check(cancel):
    if cancel and cancel.is_set():
        raise cdn.DownloadError("benchmark preparation cancelled")


def _request(path, consume, cancel, *, head=False):
    """Retry interrupted reads. An HTTP rejection never authorizes an offline rollback."""
    for attempt in range(3):
        _check(cancel)
        request = Request(cdn.BASE + quote(path), headers={"Cache-Control": "no-cache"},
                          method="HEAD" if head else "GET")
        try:
            with cdn._open(request, timeout=25) as response:
                if getattr(response, "status", 200) != 200:
                    raise cdn.DownloadError(f"unexpected response for {path}")
                return consume(response)
        except HTTPError as exc:
            exc.close()
            if head and exc.code in (405, 501):
                return None
            if attempt == 2 or (exc.code not in (408, 429) and exc.code < 500):
                raise cdn.DownloadError(f"cannot fetch SFS file {path}: {exc}") from exc
        except (HTTPException, OSError) as exc:
            if attempt == 2:
                raise _Unavailable(f"cannot reach SFS file {path}: {exc}") from exc
        time.sleep(0.5 * (attempt + 1))


def _check_size(response, size, path):
    length = response.headers.get("Content-Length")
    if not size or (length is not None and length != str(size)):
        raise cdn.DownloadError(f"incomplete SFS file {path}")


def _json_bytes(path, cancel):
    def consume(response):
        data = response.read(_MAX_JSON + 1)
        _check_size(response, len(data), path)
        if len(data) > _MAX_JSON:
            raise cdn.DownloadError(f"oversized World JSON: {path}")
        return data

    return _request(path, consume, cancel)


def _object(data, name):
    try:
        obj = json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise cdn.DownloadError(f"invalid JSON in {name}") from exc
    if not isinstance(obj, dict):
        raise cdn.DownloadError(f"expected an object in {name}")
    return obj


def _scene_id(record, name):
    scenario = _object(record, name)
    scene = scenario.get("scene")
    if (scenario.get("name") != name or not isinstance(scene, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", scene)
            or not isinstance(scenario.get("task"), str) or not isinstance(scenario.get("robots"), list)):
        raise cdn.DownloadError(f"invalid SFS scenario: {name}")
    return scene


def _references(scene):
    """Yield every file field, including collision meshes and textures."""
    if not isinstance(scene.get("entities"), list) or not scene["entities"]:
        raise cdn.DownloadError("missing World entities")

    def visit(node):
        if isinstance(node, list):
            for child in node:
                yield from visit(child)
        elif isinstance(node, dict):
            for key, value in node.items():
                if key in ("ref", "textureFile") and value is not None:
                    if not isinstance(value, str):
                        raise cdn.DownloadError(f"invalid World {key}")
                    yield node, key, value
                else:
                    yield from visit(value)

    yield from visit(scene["entities"])


def _relative(value):
    for prefix in _PREFIXES:
        if value.startswith(prefix):
            path = value.removeprefix(prefix)
            if (path == _PACKET or path.startswith((_DATA + "imports/", cdn.WORLD + "assets/visual/"))):
                if (re.fullmatch(r"[a-zA-Z0-9_./-]+\.(obj|msh|png)", path)
                        and all(part not in ("", ".", "..") for part in path.split("/"))):
                    return path
    raise cdn.DownloadError(f"unexpected World resource: {value!r}")


def _stamp(response):
    headers = response.headers
    etag = headers.get("ETag")
    if etag and not etag.startswith("W/") and headers.get("Content-Length"):
        return [etag, headers.get("Last-Modified"), headers["Content-Length"]]
    return None


def _file(root, source, digest):
    # Mesh winding and plate height corrections depend on the scan family and basename.
    return cdn._path(root, f"files/{digest}/" + source.removeprefix(cdn.WORLD))


def _asset(root, source, cancel):
    """Revalidate the remote object and verify cached bytes even on a matching ETag."""
    ref = cdn._path(root, "refs/" + sha256(source.encode()).hexdigest())
    if ref.is_file():
        try:
            previous = json.loads(ref.read_bytes())
        except ValueError:
            previous = None
        if isinstance(previous, dict) and previous.get("stamp") and re.fullmatch("[0-9a-f]{64}", str(previous.get("sha"))):
            digest = previous["sha"]
            path = _file(root, source, digest)
            if cdn._valid(path, digest) and _request(source, _stamp, cancel, head=True) == previous["stamp"]:
                return path

    def download(response):
        checksum, size = sha256(), 0
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with temp.open("wb") as stream:
                while block := response.read(1024 * 1024):
                    _check(cancel)
                    size += len(block)
                    if size > _MAX_ASSET:
                        raise cdn.DownloadError(f"oversized World resource: {source}")
                    checksum.update(block)
                    stream.write(block)
            _check_size(response, size, source)
            digest = checksum.hexdigest()
            target = _file(root, source, digest)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not cdn._valid(target, digest):
                os.replace(temp, target)
            cdn._materialize(ref, json.dumps({"sha": digest, "stamp": _stamp(response)}).encode())
            return target
        finally:
            temp.unlink(missing_ok=True)

    return _request(source, download, cancel)


def _version(record, scene):
    return sha256(sha256(record).digest() + sha256(scene).digest()).hexdigest()


def _offline(root, name, pointer, cause):
    """Only reuse a complete, previously synchronized version when disconnected."""
    if not pointer.is_file():
        raise cause
    version = pointer.read_text(encoding="ascii")
    if not re.fullmatch("[0-9a-f]{64}", version):
        raise cdn.DownloadError(f"invalid cached version for {name}")
    snapshot = cdn._path(root, f"versions/{version}")
    record = cdn._path(snapshot, _DATA + f"scenarios/{name}.json").read_bytes()
    scene_id = _scene_id(record, name)
    scene = cdn._path(snapshot, _DATA + f"scenes/{scene_id}.json").read_bytes()
    if _version(record, scene) != version:
        raise cdn.DownloadError(f"damaged cached World: {name}")
    for value in {v for _, _, v in _references(_object(scene, scene_id))}:
        path = Path(value)
        try:
            digest, *parts = path.resolve().relative_to((root / "files").resolve()).parts
        except ValueError as exc:
            raise cdn.DownloadError(f"invalid cached resource for {name}: {value}") from exc
        source = _relative(_PREFIXES[0] + cdn.WORLD + "/".join(parts))
        if (not re.fullmatch(r"[0-9a-f]{64}", digest)
                or path != _file(root, source, digest) or not cdn._valid(path, digest)):
            raise cdn.DownloadError(f"invalid cached resource for {name}: {value}")
    warnings.warn(f"SFS unavailable, using verified cached World {name} ({version[:12]})", stacklevel=2)
    return snapshot


def sync_world(root: Path, name: str, cancel=None, progress=None) -> Path:
    """Publish a complete immutable scene and instruction pair after resolving all its files."""
    if cdn.retired_world(name):
        raise cdn.DownloadError(f"no published World for {name}")
    # Emit a consistent path prefix even when only some resources exceed MAX_PATH.
    root = cdn._extended(cdn._path(root, "world-data"))
    root.mkdir(parents=True, exist_ok=True)
    pointer = cdn._path(root, "current/" + name)
    task_file = _DATA + f"scenarios/{name}.json"
    try:
        record = _json_bytes(task_file, cancel)
    except _Unavailable as exc:
        return _offline(root, name, pointer, exc)
    scene_file = _DATA + f"scenes/{_scene_id(record, name)}.json"
    original = _json_bytes(scene_file, cancel)
    scene = _object(original, scene_file)
    references = [(obj, key, _relative(value)) for obj, key, value in _references(scene)]
    files = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        work = {pool.submit(_asset, root, source, cancel): source for source in {r[2] for r in references}}
        try:
            for completed, future in enumerate(as_completed(work), 1):
                files[work[future]] = future.result()
                if progress:
                    progress(completed, len(work))
        finally:
            for future in work:
                future.cancel()
    for obj, key, source in references:
        obj[key] = str(files[source])
    if record != _json_bytes(task_file, cancel) or original != _json_bytes(scene_file, cancel):
        raise cdn.DownloadError(f"SFS changed while loading {name}, retry to use the new version")
    data = json.dumps(scene, ensure_ascii=False, separators=(",", ":")).encode()
    version = _version(record, data)
    snapshot = cdn._path(root, "versions/" + version)
    cdn._materialize(cdn._path(snapshot, scene_file), data)
    cdn._materialize(cdn._path(snapshot, task_file), record)
    _check(cancel)
    cdn._materialize(pointer, version.encode())
    return snapshot
