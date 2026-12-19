"""VLABench installer and rendering regressions without a network or simulator."""

import hashlib
from io import BytesIO
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from steward import benchmark_download, windows_rrt


def test_planner_installs_only_verified_source_and_license(monkeypatch, tmp_path):
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        prefix = f"rrt-algorithms-{windows_rrt.RRT_REVISION}/"
        archive.writestr(prefix + "rrt_algorithms/rrt/rrt.py", b"class RRT: pass")
        archive.writestr(prefix + "setup.py", b"raise RuntimeError")
        archive.writestr(prefix + "LICENSE", b"license")
    payload = data.getvalue()
    monkeypatch.setattr(benchmark_download, "_open", lambda url, timeout: BytesIO(payload))
    with pytest.raises(ValueError, match="SHA-256"):
        windows_rrt.install_vlabench(tmp_path)
    assert not (tmp_path / "Lib").exists()
    monkeypatch.setattr(windows_rrt, "RRT_SHA256", hashlib.sha256(payload).hexdigest())
    windows_rrt.install_vlabench(tmp_path)
    site = tmp_path / "Lib/site-packages"
    assert (site / "rrt_algorithms/rrt/rrt.py").read_bytes() == b"class RRT: pass"
    assert (site / "rrt_algorithms/LICENSE").read_bytes() == b"license"
    assert not (site / "setup.py").exists()


def test_vlabench_extends_long_asset_names_in_the_adapter(monkeypatch, tmp_path):
    io = SimpleNamespace(GetResource=lambda name, mode: (name, mode))
    monkeypatch.setitem(sys.modules, "dm_control.utils", SimpleNamespace(io=io))
    monkeypatch.setitem(sys.modules, "benchmark_download", benchmark_download)
    seen = []
    monkeypatch.setattr(benchmark_download, "_extended", lambda path: seen.append(path) or path)
    windows_rrt.prepare_vlabench()
    assert io.GetResource("table.xml") == ("table.xml", "rb")
    book = tmp_path / ("a" * 140) / ("b" * 130 + ".xml")
    assert io.GetResource(book.as_posix(), "r") == (book.resolve(), "r")
    assert seen == [book.resolve()]
