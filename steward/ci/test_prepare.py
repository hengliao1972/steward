"""Exercise the offline installer with the reviewed matrix and private miniature archives."""

import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import cases
import prepare

SOURCE = Path(__file__).resolve().parents[1] / "src/steward"
SPLIT = (SOURCE / "benchmark-splits.v2.2.json").read_bytes().replace(b"\r\n", b"\n")
PINS = json.loads((SOURCE / "benchmark_downloads.json").read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


class OfflineInstall(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp) / "bench"
        self.downloads = Path(tmp) / "downloads"
        self.downloads.mkdir()
        self.enterContext(patch.multiple(prepare, ROOT=self.root, SOURCE=self.downloads))

    def archive(self, files):
        path = self.downloads / "fixture.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        sha = digest(path.read_bytes())
        path.rename(self.downloads / (sha + ".zip"))
        return sha

    def test_installs_selected_worlds_and_five_external_adapters_with_v22(self):
        catalog = b"version = 1\n"
        (self.downloads / (digest(catalog) + ".gz")).write_bytes(gzip.compress(catalog))
        libero = self.archive({"src/libero/libero/assets/table.xml": b"table"})
        (self.downloads / (libero + ".zip")).rename(self.downloads / "libero-8f1084e3.zip")
        self.enterContext(patch.object(prepare, "LIBERO", libero))
        groups = ("robotwin", "libero", "robocasa", "metaworld", "simplerenv")
        runtime = {"adapters/steward/episode.py": b"adapter", "sources/steward/config/misnames.toml": b""}
        worlds = {}
        for case in cases.CASES["steward"].values():
            name = case["task"]
            record = json.dumps({"name": name, "scene": name + "-v3", "task": "Move the mug"})
            worlds[name] = self.archive({
                **runtime, f"sources/steward/data/scenarios/{name}.json": record,
                f"sources/steward/data/scenes/{name}-v3.json": b"{}",
            })
        pins = {
            "splitV22": PINS["splitV22"], "catalog": {"scenarios/benchmark-scenes.toml": digest(catalog)},
            "groups": {g: [self.archive({f"adapters/{g}.py": b"adapter"})] for g in groups},
            "worlds": worlds, "worldRuntime": {name: digest(data) for name, data in runtime.items()},
        }
        prepare.install(pins, SPLIT.replace(b"\n", b"\r\n"))
        self.assertEqual((self.root / "config/benchmark-splits.v2.2.json").read_bytes(), SPLIT)
        self.assertFalse((self.root / "config/benchmark-splits.v2.json").exists())
        self.assertEqual((self.root / "scenarios/benchmark-scenes.toml").read_bytes(), catalog)
        self.assertTrue((self.root / "sources/LIBERO-master/libero/libero/assets/table.xml").is_file())
        for name in groups:
            self.assertTrue((self.root / f"adapters/{name}.py").is_file())
        scenarios = self.root / "sources/steward/data/scenarios"
        self.assertEqual({p.stem for p in scenarios.glob("*.json")}, set(worlds))
        pins["worldRuntime"]["adapters/steward/episode.py"] = digest(b"different")
        with self.assertRaisesRegex(ValueError, "Bad checksum for adapters/steward/episode.py"):
            prepare.install_worlds(pins)

    def test_rejects_an_unreviewed_split_even_with_a_matching_release_pin(self):
        raw = SPLIT + b" "
        with self.assertRaisesRegex(ValueError, "Bad checksum"):
            prepare.install_split(PINS, raw)
        with self.assertRaisesRegex(ValueError, "Review validation cases"):
            prepare.install_split({"splitV22": digest(raw)}, raw)
        self.assertFalse(self.root.exists())

    def test_rejects_missing_scene_and_corrupt_archive(self):
        name = next(iter(cases.CASES["steward"].values()))["task"]
        record = json.dumps({"name": name, "scene": name, "task": "Move the mug"})
        sha = self.archive({f"sources/steward/data/scenarios/{name}.json": record})
        with self.assertRaisesRegex(ValueError, "Missing published task or scene"):
            prepare.install_worlds({"worlds": {name: sha}})
        (self.downloads / (sha + ".zip")).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Unexpected archive"):
            prepare.unpack(sha)
