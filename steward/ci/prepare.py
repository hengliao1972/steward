"""Install the pinned v2 benchmark data from the local read-only distribution on ARM64."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import zipfile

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


def install(pins):
    for name, digest in {**pins["catalog"], "config/benchmark-splits.v2.json": pins["split"]}.items():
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
    for name in ("libero", "robotwin", "robocasa"):
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(unpack, pins["groups"][name]))
        print("Installed", name, flush=True)


if __name__ == "__main__":
    install(json.loads(Path(sys.argv[1]).read_bytes()))
