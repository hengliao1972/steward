"""Project the SFS file manifest into pinned, per-benchmark download indexes.

Run from steward-benchmarks with a private output directory. Publish the content-addressed
indexes under downloads/ and ship benchmark_downloads.json with the matching client.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
import tomllib
import zipfile


PORTS = "adapters/benchmarks/robot_ports/"
WORLD = "sources/steward/"
ROOTS = ("/home/steward-benchmarks/", "/mnt/sfs_steward/steward-benchmarks/")
PLUS = ("assets/verified-plus/inspire/hdd/project/embodied-multimodality/public/syfei/"
        "libero_new/release/dataset/LIBERO-plus-0/assets/")

# The public index skips directory symlinks. Materialize their targets at portable paths.
TREES = {
    "libero": {},
    "libero-plus": {"sources/LIBERO-plus/libero/": "", PLUS: "sources/LIBERO-plus/libero/libero/assets/"},
    "libero-pro": {"sources/LIBERO-PRO/liberopro/": "", "envs/pro/adapter/": ""},
    "metaworld": {},
    "aloha": {"envs/aloha/site/gym_aloha/": ""},
    "calvin": {"assets/calvin/": "", "sources/calvin_env/": ""},
    "vlabench": {"sources/VLABench/VLABench/": "", "assets/verified-vlab/assets/": "sources/VLABench/VLABench/assets/"},
    "maniskill2": {"envs/ms2/mani_skill2/": ""},
    "maniskill3": {"envs/ms3/mani_skill/": ""},
    "robotwin": {"sources/RoboTwin/": "", "assets/verified-objects/objects/": "sources/RoboTwin/assets/objects/"},
    "molmospaces": {
        "assets/nltk_data/": "", "assets/molmospaces/cache/": "",
        "assets/verified-molmo/molmospaces-bench-v1_ithor.tar/ithor/FrankaPickHardBench/"
        "FrankaPickHardBench_20260206_json_benchmark/": "assets/molmospaces/FrankaPickHardBench/",
    },
    "robocasa": {
        "sources/robocasa/robocasa/": "", "sources/robosuite-master/robosuite/": "sources/robosuite/robosuite/",
        **{"assets/" + origin + "/": "sources/robocasa/robocasa/models/assets/" + target + "/"
           for origin, target in (("lw-fixtures/fixtures", "fixtures"), ("verified-textures/textures", "textures"),
                                  ("verified-generative_textures/generative_textures", "generative_textures"),
                                  ("verified-aigen_objs/aigen_objs", "objects/aigen_objs"),
                                  ("verified-objaverse/objaverse", "objects/objaverse"))},
    },
    "simplerenv": {"sources/SimplerEnv/ManiSkill2_real2sim/mani_skill2_real2sim/": "",
                   "sources/SimplerEnv/simpler_env/": ""},
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def world_names(primary, supplemental):
    """Preserve the catalog order while omitting paired copies still present on SFS."""
    base = tomllib.loads(Path(primary).read_text(encoding="utf-8"))["scene"]
    extra = tomllib.loads(Path(supplemental).read_text(encoding="utf-8"))["scene"]
    paired = {name + "-open" for name in base}
    return [*base, *(name for name in extra if name not in paired)]


def world_files(name):
    """Include only the meshes, textures and scene records referenced by this World."""
    scenario = WORLD + f"data/scenarios/{name}.json"
    scene = WORLD + "data/scenes/" + json.loads(Path(scenario).read_text())["scene"] + ".json"
    paths = {"adapters/steward/episode.py", WORLD + "config/misnames.toml", scenario, scene}
    for path in re.findall(r'"(/[^"]+)"', Path(scene).read_text()):
        base = next(prefix for prefix in ROOTS if path.startswith(prefix + WORLD))
        paths.add(path.removeprefix(base))
    return paths


def pack(output, paths):
    """Coalesce small files into independently verifiable, retryable downloads."""
    import tempfile
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
        path = Path(stream.name)
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for dest, (source, digest) in paths:
                data = Path(source).read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"stale manifest entry {source}")
                archive.writestr(zipfile.ZipInfo(dest), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
    digest = sha(path)
    path.replace(output / (digest + ".zip"))
    return digest


def kitchen_bundle(output):
    """Ship the four native worlds together. Ego also reads the Open Cabinet robot."""
    base = Path(WORLD, "assets", "robocasa365")
    paths = {base / item for item in ("NOTICE.md", "sources.json", "robosuite-LICENSE")}
    scenes = {}
    for manifest in sorted(base.glob("robocasa365-*/manifest.json")):
        directory = manifest.parent
        record = json.loads(manifest.read_bytes())
        paths.add(manifest)
        for section, folder in (("files", directory), ("resources", base / "resources")):
            for name, digest in record[section].items():
                path = folder / name
                if Path(name).name != name or path.is_symlink() or sha(path) != digest:
                    raise ValueError(f"invalid kitchen file {path}")
                paths.add(path)
        reference = json.loads((directory / "reference.json").read_bytes())
        scenes[directory.name] = {"manifest": sha(manifest), "task": reference["initial"]["instruction"]}
    if "robocasa365-open-cabinet" not in scenes:
        raise ValueError("missing PandaOmron reference kitchen")
    archive = pack(output, [(str(p), (p, sha(p))) for p in sorted(paths)])
    return {"archive": archive, "scenes": scenes}


def batches(entries):
    """Bound requests by both file count and uncompressed bytes."""
    current, size = [], 0
    for dest, entry in sorted(entries.items()):
        current.append((dest, entry))
        size += Path(entry[0]).stat().st_size
        if len(current) >= 2048 or size >= 128 * 1024 * 1024:
            yield current
            current, size = [], 0
    if current:
        yield current


def snapshot(output, path, *, normalize_lf=False):
    """Write one content-addressed catalog snapshot and return the uncompressed digest."""
    data = Path(path).read_bytes()
    if normalize_lf:
        data = data.replace(b"\r\n", b"\n")
    digest = hashlib.sha256(data).hexdigest()
    (output / (digest + ".gz")).write_bytes(gzip.compress(data, compresslevel=4, mtime=0))
    return digest


def split_snapshots(output):
    """Keep the taxonomy's task revision and the RGB-D revision independently addressable."""
    current = Path(__file__).resolve().parents[1] / "src/steward/benchmark-splits.v2.1.json"
    return {"split": snapshot(output, current, normalize_lf=True),
            "splitV22": snapshot(output, current.with_name("benchmark-splits.v2.2.json"), normalize_lf=True),
            "splitV2": snapshot(output, "config/benchmark-splits.v2.json"),
            "splitV1": snapshot(output, "config/benchmark-splits.v1.json")}


def build(output):
    output.mkdir(exist_ok=True)
    catalogs = ["scenarios/" + name + ".toml" for name in ("benchmark-scenes", "steward", "steward-open")]
    pins = {"catalog": {p: snapshot(output, p) for p in catalogs}, **split_snapshots(output),
            "worldRuntime": {p: sha(p) for p in ("adapters/steward/episode.py", WORLD + "config/misnames.toml")},
            "groups": {}, "worlds": {}, "bundles": {"robocasa365": kitchen_bundle(output)}}
    groups = {name: {} for name in TREES}
    # Read the manifest on the publishing host. Clients only need the requested shard.
    files = json.loads(Path("../manifest.json").read_bytes())
    prefixes = [(prefix, target or prefix, groups[name]) for name, trees in TREES.items()
                for prefix, target in trees.items()]
    for key, item in files.items():
        if not key.startswith("steward-benchmarks/"):
            continue
        path = key.removeprefix("steward-benchmarks/")
        if "__pycache__" in path or path.endswith((".pyc", ".log", ".so")):
            continue
        for prefix, target, dest in prefixes:
            if path.startswith(prefix):
                dest[target + path[len(prefix):]] = [path, item["sha256"]]
                break
    specs = tomllib.loads(Path(catalogs[0]).read_text())["scene"]
    for name, spec in specs.items():
        if name in ("robocasa", "simplerenv"):
            paths = set(Path("adapters/benchmarks", name).glob("*.py"))
            paths.add(Path("adapters/benchmarks", name, "run_smoke.sh"))
        else:
            paths = {Path(PORTS, f) for f in ("run_smoke.sh", "planar_bridge.py", "libero_port.py",
                     "renderer_factory.py", "render_sidecar.py", "sapien3_renderer.py", "calvin_renderer.py",
                     name.replace("-", "_") + "_port.py")}
        if name == "libero-pro":
            # The published corrections replace scene descriptions and initial states in pairs.
            package = Path("sources/LIBERO-PRO/liberopro/liberopro")
            paths.update(package.glob("bddl_files/*/*.bddl"))
            paths.update(package.glob("init_files/*/*.pruned_init"))
        if name == "calvin":
            paths.add(Path("assets/calvin/jobs.json"))
        if name in ("maniskill3", "robotwin"):
            paths.update(p for p in Path("config", name).rglob("*") if p.is_file())
        if "STEWARD_PROFILE_PATH" in spec["env"] and name != "maniskill3":
            bodies = {spec["body"], *spec.get("suite_bodies", {}).values()}
            if name in ("libero", "libero-plus", "libero-pro"):
                bodies.update(("libero-mounted-panda-living-room", "libero-mounted-panda-study"))
            for body in bodies:
                paths.add(Path("adapters/embodiments/generated", body + ".yaml"))
        for path in paths:
            groups[name][str(path)] = [str(path), sha(path)]

    def world(name):
        return pack(output, [(p, (p, sha(p))) for p in sorted(world_files(name))])

    with ThreadPoolExecutor(16) as pool:
        names = world_names(*catalogs[1:])
        pins["worlds"].update(zip(names, pool.map(world, names)))
        print("worlds", len(pins["worlds"]))
        for name, entries in sorted(groups.items(), key=lambda item: len(item[1])):
            pins["groups"][name] = list(pool.map(lambda batch: pack(output, batch), batches(entries)))
            print(name, len(entries), len(pins["groups"][name]))
            (output / "progress.json").write_text(json.dumps(pins, indent=2) + "\n")
    (output / "benchmark_downloads.json").write_text(json.dumps(pins, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kitchens-only", action="store_true",
                        help="refresh only the native RoboCasa365 archive and preserve other release pins")
    args = parser.parse_args()
    if args.kitchens_only:
        args.output.mkdir(exist_ok=True)
        current = Path(__file__).resolve().parents[1] / "src/steward/benchmark_downloads.json"
        pins = json.loads(current.read_bytes())
        pins.setdefault("bundles", {})["robocasa365"] = kitchen_bundle(args.output)
        (args.output / "benchmark_downloads.json").write_text(json.dumps(pins, indent=2) + "\n")
    else:
        build(args.output)
