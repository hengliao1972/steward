"""Install the VLABench motion planner and support long MuJoCo asset names on Windows."""

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile


RRT_REVISION = "14e47963780affe3ff3bb9fc33a4b14e1a733e85"
RRT_SHA256 = "9a44287b0624ce5330cb71e4e6a007b918d392b6c03195f6d48558eacc646f29"


def install_vlabench(destination: Path) -> None:
    """Install the complete Python package, including the rrt subdirectory omitted from wheels."""
    from steward.benchmark_download import _materialize, _open, _path

    url = f"https://codeload.github.com/motion-planning/rrt-algorithms/zip/{RRT_REVISION}"
    with _open(url, timeout=30) as response:
        data = response.read(1024 * 1024)
    if hashlib.sha256(data).hexdigest() != RRT_SHA256:
        raise ValueError("VLABench rrt-algorithms archive failed SHA-256 verification")
    site = destination.resolve() / "Lib/site-packages"
    prefix = f"rrt-algorithms-{RRT_REVISION}/"
    with ZipFile(BytesIO(data)) as archive:
        for member in archive.namelist():
            relative = member.removeprefix(prefix)
            if relative.startswith("rrt_algorithms/") and relative.endswith(".py"):
                _materialize(_path(site, relative), archive.read(member))
        _materialize(_path(site, "rrt_algorithms/LICENSE"), archive.read(prefix + "LICENSE"))


def prepare_vlabench() -> None:
    """Read the long book filenames in the published VLABench XML, mesh and texture assets."""
    from dm_control.utils import io
    from benchmark_download import _extended

    read = io.GetResource

    def read_asset(name, mode="rb"):
        if len(str(name)) >= 260:
            name = _extended(Path(name).resolve())
        return read(name, mode)

    io.GetResource = read_asset
