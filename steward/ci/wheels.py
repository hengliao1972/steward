"""Select the locked Linux CPython 3.11 wheels for one trusted build target."""

from pathlib import Path
import re
import sys
import tomllib


def select(lock, arch):
    if arch not in ("x86_64", "aarch64"):
        raise ValueError("Unsupported architecture")
    exclude = {"steward", "colorama"}
    if arch == "aarch64":
        exclude.update({"usd-core", "mujoco-usd", "newton-usd-schemas"})
    for package in lock["package"]:
        if package["name"] in exclude or package.get("resolution-markers") == ["python_full_version >= '3.12'"]:
            continue
        for wheel in package["wheels"]:
            url = wheel["url"]
            if not re.fullmatch(r"https://files\.pythonhosted\.org/packages/[a-f0-9/]+/[A-Za-z0-9._+-]+\.whl", url):
                raise ValueError("Unexpected wheel URL")
            if not any(tag in url for tag in ("-cp311-", "-py3-", "-py2.py3-")):
                continue
            if not (url.endswith("-any.whl") or ("manylinux" in url and arch in url)):
                continue
            digest = wheel["hash"].removeprefix("sha256:")
            if not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError("Missing wheel digest")
            print(digest, url)
            break
        else:
            raise ValueError(f"No supported wheel for {package['name']}")


if __name__ == "__main__":
    select(tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), sys.argv[2])
