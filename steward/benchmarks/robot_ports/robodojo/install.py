"""Register an independent RoboDojo asset directory with Steward benchmark."""
import argparse
import json
from pathlib import Path
import sys


def literal(path):
    """Protect literal path components from benchmark placeholder expansion."""
    return str(path.resolve(strict=True)).replace("{", "{{").replace("}", "}}")


def install(root, python=sys.executable, source=None, assets=None, *, extensions=None, isaac_source=None,
            npu_dynamics=None):
    directory = root / "scenarios"
    directory.mkdir(parents=True, exist_ok=True)
    assets = assets or (source / "Assets" if source else root / "Assets")
    assets = assets.resolve(strict=True)
    command = ["{python}", literal(Path(__file__).with_name("port.py")), "--assets", literal(assets),
               "--task", "{task}", "--seed", "{seed}", "--layout", "{layout}", "--backend", "{backend}"]
    if source:
        command.extend(["--source", literal(source)])
    # Resolving bin/python through the symlink would bypass the virtual environment.
    interpreter = Path(python).absolute()
    if not interpreter.is_file():
        raise FileNotFoundError(interpreter)
    env = {}
    for key, folder in (("PYTHONPATH", extensions), ("STEWARD_ISAAC51_SOURCE", isaac_source)):
        if folder is not None:
            if not folder.is_dir():
                raise NotADirectoryError(folder)
            env[key] = literal(folder)
    if npu_dynamics is not None:
        if not npu_dynamics.is_file():
            raise FileNotFoundError(npu_dynamics)
        env["STEWARD_NPU_DYNAMICS"] = literal(npu_dynamics)
    environment = "\n".join(f"{key} = {json.dumps(value)}" for key, value in env.items())
    path = directory / "robodojo.toml"
    text = f'''version = 1
[scene.robodojo]
body = "robodojo-arx-x5"
python = {json.dumps(str(interpreter))}
port = {json.dumps(command)}
smoke = {json.dumps(command)}
requires = {json.dumps([str(assets / "Robots/x5"), str(assets / "Eval_Layout/RoboDojo/arx_x5")])}
[scene.robodojo.env]
{environment}
[scene.robodojo.params]
task = "stack_blocks"
seed = "0"
layout = "0"
backend = "cpu"
'''
    if path.exists() and path.read_text(encoding="utf8") == text:
        return path
    with path.open("x", encoding="utf8") as f:
        f.write(text)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--assets", type=Path, help="Shared read-only Assets directory")
    parser.add_argument("--source", type=Path, help="Official RoboDojo checkout for the Isaac backend")
    parser.add_argument("--extensions", type=Path, help="Directory containing the compiled CPU extensions")
    parser.add_argument("--isaac-source", type=Path, help="Patched Isaac Sim 5.1 checkout for isaac-cpu or isaac-npu")
    parser.add_argument("--npu-dynamics", type=Path, help="Compiled dynamics shared library for isaac-npu")
    args = parser.parse_args()
    print(install(args.root, args.python, args.source, args.assets,
                  extensions=args.extensions, isaac_source=args.isaac_source, npu_dynamics=args.npu_dynamics))
