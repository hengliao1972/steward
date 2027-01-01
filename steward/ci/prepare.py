"""Stage the reviewed v2.2 split and verified ARM64 benchmark archives for offline CI."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import zipfile

import cases

ROOT = Path("/home/steward-benchmarks")
SOURCE = Path("/mnt/sfs_steward/steward-benchmarks/downloads")
LIBERO = "53b6776952c61959f75ac9a9e413f0cd383ab7a9b98f24a899e50b61ec315fb6"


def checked(name, digest):
    data = (SOURCE / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected archive {name}")
    return data


def unpack(digest):
    with zipfile.ZipFile(BytesIO(checked(digest + ".zip", digest))) as archive:
        archive.extractall(ROOT)


def install_split(pins, raw):
    """Check the reviewed split against both the release pins and the installed CI matrix."""
    data = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != pins["splitV22"]:
        raise ValueError("Bad checksum for benchmark-splits.v2.2.json")
    cases.validate(data)
    target = ROOT / "config/benchmark-splits.v2.2.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def install_worlds(pins):
    # World archives share the adapter, configuration and some meshes. Extract serially.
    data = ROOT / "sources/steward/data"
    for row in cases.CASES["steward"].values():
        name = row["task"]
        unpack(pins["worlds"][name])
        record = json.loads((data / "scenarios" / f"{name}.json").read_bytes())
        scene = data / "scenes" / (record["scene"] + ".json")
        if record.get("name") != name or not record.get("task", "").strip() or not scene.is_file():
            raise ValueError(f"Missing published task or scene for {name}")
    for path, digest in pins["worldRuntime"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bad checksum for {path}")


def install(pins, raw):
    install_split(pins, raw)
    for name, digest in pins["catalog"].items():
        data = gzip.decompress((SOURCE / (digest + ".gz")).read_bytes())
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Bad checksum for {name}")
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    base = ROOT / "sources/LIBERO-master"
    with zipfile.ZipFile(BytesIO(checked("libero-8f1084e3.zip", LIBERO))) as archive:
        for item in archive.infolist():
            rel = item.filename.partition("/")[2]
            if rel.startswith("libero/libero/") and not item.is_dir():
                dest = base / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(item))
    base /= "libero/libero"
    config = dict(benchmark_root=base, init_states=base / "init_files", bddl_files=base / "bddl_files",
                  assets=base / "assets", datasets=ROOT / "datasets")
    (ROOT / "config/libero").mkdir(exist_ok=True)
    (ROOT / "config/libero/config.yaml").write_text(json.dumps(config, default=str))
    for name in cases.CASES:
        if name == "steward":
            continue
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(unpack, pins["groups"][name]))
        print("Installed", name, flush=True)
    install_worlds(pins)
    print("Installed Steward validation scenarios", flush=True)


if __name__ == "__main__":
    install(json.loads(Path(sys.argv[1]).read_bytes()), Path(sys.argv[2]).read_bytes())
