"""Run one published ManiSkill split entry under the isolated RSI 8.3.1 profile."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

from steward import benchmark
from steward.cli import STEWARD_DIR, _chat_config, _start_ego
from steward.ego.identity import EgoIdentity, EgoTarget
from steward.world.chat import HarnessChat

import tabletop

HERE = Path(__file__).resolve().parent
BUNDLE = Path("@steward/dsh-bundle-rsi")


def apply_patch(directory, name):
    """Patch a private copy. A mismatch stops the run before the controller starts."""
    sources = json.loads((HERE / "sources.json").read_text())
    def check(phase):
        for filename, hashes in sources.items():
            path = directory / filename
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() != hashes[phase]:
                raise ValueError(f"Unexpected {phase} digest for {path}. Check the installed RSI and benchmark versions.")

    check("before")
    subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(HERE / name)],
        cwd=directory,
        check=True,
    )
    check("after")


def prepare(root, home, out):
    """Create a fresh run directory and isolate editable profile and adapter files."""
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / "frames").mkdir()
    source = home / "profiles/rsi"
    profile = out / "rsi/profiles/rsi"
    profile.mkdir(parents=True)
    for filename in ["package.json", "cordis.yml", "cordis.patch.yml"]:
        shutil.copyfile(source / filename, profile / filename)
    installed = (source / "node_modules" / BUNDLE).resolve(strict=True)
    bundle = profile / "node_modules" / BUNDLE
    bundle.mkdir(parents=True)
    for item in installed.iterdir():
        if item.is_file():
            shutil.copyfile(item, bundle / item.name)
    (bundle / "node_modules").symlink_to((installed / "node_modules").resolve(strict=True), target_is_directory=True)
    apply_patch(bundle, "rsi.patch")
    shutil.copyfile(HERE / "tabletop.mjs", bundle / "tabletop.mjs")
    ports = out / "ports"
    ports.mkdir()
    for filename in ["libero_port.py", "maniskill3_port.py", "planar_bridge.py", "renderer_factory.py"]:
        shutil.copyfile(root / "adapters/benchmarks/robot_ports" / filename, ports / filename)
    apply_patch(ports, "port.patch")
    return ports / "planar_bridge.py"


def control(url, out, calibration, body):
    """Run a single DSH turn and persist the environment verdict even if the model stops."""
    from bridge import connect

    config = _chat_config(argparse.Namespace(
        controller="rsi", rsi_harness=out / "rsi", rsi_policy=HERE / "policy.txt",
        rsi_experience=HERE / "experience.txt", rsi_max_model_calls=100,
    ))
    with ExitStack() as stack:
        link = connect(url)
        stack.callback(link.release_control)
        runtime, api = _start_ego(url, 0, out / "ego", 5, body=body, action_cameras=True, robot_link=link)
        stack.callback(runtime.stop)
        stack.callback(api.stop)
        for _ in range(100):
            if runtime._snapshot or runtime._capture_error:
                break
            time.sleep(.1)
        if runtime._capture_error or not runtime._snapshot:
            raise RuntimeError(f"Initial camera capture unavailable: {runtime._capture_error}")
        tabletop.install(runtime, calibration)
        camera = runtime.observe_camera("base_camera")
        (out / "camera-diagnostic.json").write_text(json.dumps(camera["surfaceLandmarks"]["tabletop"], indent=2) + chr(10))
        config.ego_api = api.url
        chat = HarnessChat(config, lambda: "")
        stack.callback(chat.stop)
        chat.bind_robot(EgoTarget(api.url, EgoIdentity.read(api.url)))
        initial = benchmark._score(out)
        chat.send("robot", initial["lang"], controller="rsi", model="deepseek-flash", reasoning_effort="low")
        memory = chat.agents["robot"].rsi_task.memory
        stopped = False
        terminal = None
        while True:
            busy, error, session = chat.turn_status("robot")
            score = benchmark._score(out)
            if not busy:
                break
            if score["success"] or score["steps"] >= score["horizon_steps"]:
                if terminal is None:
                    terminal = time.monotonic()
                if not stopped and time.monotonic() - terminal > 4:
                    chat.stop_turn("robot")
                    stopped = True
            time.sleep(.25)
        link.pause(True)
        calls = sum(json.loads(line)["type"] == "model_call" for line in memory.read_text().splitlines()) if memory.exists() else None
        result = dict(revision="8.3.1", session=session, model="deepseek-flash", modelRequests=calls,
                      controllerError=bool(error), evaluation=benchmark._score(out))
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        if error:
            raise RuntimeError(f"RSI stopped during the episode. Inspect the local session under {out}.")
        if calls is None or not 1 <= calls <= 100:
            raise RuntimeError(f"Cannot confirm the call count in {memory}.")
        return result


def main():
    """Resolve a benchmark manifest row and launch the installed simulation environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--harness", type=Path, default=STEWARD_DIR / "var/dsh/rsi")
    parser.add_argument("--bench-root", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root, scenes, _ = benchmark._catalog(args)
    cases = benchmark._select(root, scenes, args.split, "maniskill3")
    if not 0 <= args.index < len(cases):
        parser.error(f"Index must be between 0 and {len(cases) - 1}.")
    row = cases[args.index]
    out = args.output.absolute()
    adapter = prepare(root, args.harness, out)
    (out / "case.json").write_text(json.dumps(row, indent=2) + "\n")
    if args.prepare_only:
        return
    spec = scenes["maniskill3"]
    port = benchmark._free_port()
    command, env = benchmark._camera_command("maniskill3", root, spec, row["params"], port, out, 192)
    command[command.index("adapters/benchmarks/robot_ports/planar_bridge.py")] = str(adapter)
    env.update(STEWARD_MANISKILL_INTERACTIVE="1", STEWARD_BRIDGE_TRACE="1")
    os.environ.update(RSI_PANDA_URDF=str(root / "envs/ms3/mani_skill/assets/robots/panda/panda_v2.urdf"),
                      RSI_VERSION="v8", RSI_MODEL="deepseek-flash", RSI_MAX_MODEL_CALLS="100")
    with benchmark._adapter(command, root, env, out / "run.log") as proc:
        url = benchmark._connect(proc, out, port, spec["body"], 360)
        benchmark._check_initial("maniskill3", row["params"], benchmark._score(out))
        print(json.dumps(control(url, out, env["STEWARD_PROFILE_PATH"], spec["body"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
