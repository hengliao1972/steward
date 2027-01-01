"""Discover trusted benchmark adapters and run isolated episodes from a pinned split."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from contextlib import ExitStack, contextmanager, suppress
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from steward.benchmark_download import SPLIT_PATHS, DownloadCache, DownloadError, installation, retired_world, split_manifest
from steward.net import HttpError
from steward.render_policy import AUTO_PORTS, VERSIONS, check_render_report, configure
from steward.trajectory import default_root

SPLITS = ("train", "validation", "test")
DEFAULT_BENCH_TIMEOUT = 900
PREVIEW_CAMERAS = {
    "calvin": ("static", "gripper"),
    "maniskill2": ("base_camera", "hand_camera"),
    "maniskill3": ("base_camera",),
}


class BenchmarkError(Exception):
    """A deployment, adapter or evaluator failure leaves the episode unscored."""


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def add_options(parser: argparse.ArgumentParser) -> None:
    """Add external episode options to the existing scenario launcher."""
    group = parser.add_argument_group("external scenarios (--scenario bench:NAME)")
    parser.add_argument("--renderer", choices=VERSIONS, help="auto prefers T5 for supported MuJoCo ports and T4 for RoboTwin on an assigned NPU, explicit versions are strict")
    parser.add_argument("--bench-root", type=Path, help="trusted asset and adapter root (STEWARD_BENCH_ROOT)")
    group.add_argument("--bench-mode", choices=("smoke", "serve", "ego", "agent"),
                       help="test connectivity (default), serve the robot port, start Ego, or run one task")
    group.add_argument("--bench-set", action="append", metavar="NAME=VALUE", help="override an episode selector")
    group.add_argument("--bench-timeout", type=int,
                       help=f"startup or smoke timeout in seconds (default {DEFAULT_BENCH_TIMEOUT})")
    group.add_argument("--split", choices=SPLITS, help="select a benchmark partition")
    _version_option(group)
    group.add_argument("--save-trajectory", action="store_true",
                       help="save RGB-D and controls for successful split episodes (agent or port-only serve, off by default)")
    group.add_argument("--save-failed-trajectory", action="store_true",
                       help="also save scored, incomplete episodes with control steps (requires --save-trajectory, off by default)")
    group.add_argument("--trajectory-root", type=Path,
                       help="dataset directory for --save-trajectory (default: trajectory_dataset in the checkout)")
    select = group.add_mutually_exclusive_group()
    select.add_argument("--index", type=int, help="zero-based scene within this benchmark and split (default 0)")
    select.add_argument("--all", action="store_true", help="run all selected split entries sequentially")


def _version_option(parser):
    parser.add_argument("--split-version", choices=tuple(SPLIT_PATHS),
                        help="partition for --split (published default v2.2, use v2.1 to replay the 128x128 LIBERO test)")


def add_list_options(parser: argparse.ArgumentParser) -> None:
    """Allow listing the exact selectors used by a split run."""
    _version_option(parser)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--benchmark", help="benchmark name, or steward for the built-in collection")


def _catalog(args):
    path = args.bench_root or installation()
    cache = None if path else DownloadCache()
    root = cache.root if cache else Path(path).resolve()
    version = getattr(args, "split_version", None)
    if version and not args.split:
        raise BenchmarkError("--split-version requires --split")
    catalogs = cache.catalog(args.split, version) if cache else sorted((root / "scenarios").glob("*.toml"))
    scenes = {}
    for file in catalogs:
        # The standalone open-object Worlds do not have split assignments.
        if args.split and file.name == "steward-open.toml":
            continue
        with file.open("rb") as stream:
            data = tomllib.load(stream)
        if type(data.get("version")) is not int or data["version"] != 1 or not isinstance(data.get("scene"), dict):
            raise BenchmarkError(f"{file} needs version 1 and [scene.NAME] entries")
        for name, spec in data["scene"].items():
            # The mounted and pinned TOML catalogs can still include old paired Worlds.
            if file.name == "steward-open.toml" and retired_world(name):
                continue
            if name in scenes or not re.fullmatch("[a-z][a-z0-9_-]*", name):
                raise BenchmarkError(f"{file} has a duplicate or invalid scenario {name}")
            if not isinstance(spec, dict) or set(spec) - {"body", "python", "port", "smoke", "env", "params",
                                                          "requires", "port_only", "suite_bodies"}:
                raise BenchmarkError(f"check the fields of {file} scene {name}")
            for key in ("port", "smoke", "requires"):
                items = spec.get(key, [] if key == "requires" else None)
                if (not isinstance(items, list) or (not items and key != "requires")
                        or not all(isinstance(x, str) and x for x in items)):
                    raise BenchmarkError(f"{file} scene {name} needs a string array for {key}")
            for key in ("body", "python"):
                if not isinstance(spec.get(key), str) or not spec[key]:
                    raise BenchmarkError(f"{file} scene {name} needs {key}")
            for key in ("env", "params", "suite_bodies"):
                fields = spec.get(key, {})
                if not isinstance(fields, dict) or not all(isinstance(v, str) for v in fields.values()):
                    raise BenchmarkError(f"{file} scene {name} needs string values in {key}")
            if not isinstance(spec.get("port_only", False), bool):
                raise BenchmarkError(f"{file} scene {name} needs a boolean port_only")
            if set(spec.get("params", {})) & {"root", "python", "body", "port", "out", "host"}:
                raise BenchmarkError(f"{file} scene {name} uses a reserved selector")
            if set(spec.get("env", {})) & {"PORT", "OUT", "STEWARD_BODY", "PYTHON", "STEWARD_BENCH_RENDERER"}:
                raise BenchmarkError(f"{file} scene {name} overrides a managed environment variable")
            if cache:
                cache.portable(name, spec)
            if "adapters/steward/episode.py" in spec["port"]:
                env = spec.setdefault("env", {})
                env["STEWARD_BENCH_ROOT"] = "{root}"
                env["PYTHONUTF8"] = "1"
                if not cache:
                    env["PYTHONPATH"] = os.pathsep.join(filter(None, (
                        str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH"))))
                # SFS records can select a newer scene revision than the catalog.
                spec["requires"] = [p for p in spec.get("requires", [])
                                    if not p.startswith("sources/steward/data/scenes/")]
            if name in ("libero-pro", "libero-plus") and spec["python"] == f"envs/{name}/bin/python":
                common = "envs/libero/bin/python"
                if not (root / spec["python"]).exists() and (root / common).is_file():
                    spec["python"] = common
            scenes[name] = spec
    if not scenes:
        raise BenchmarkError(f"install a scenario manifest under {root / 'scenarios'}")
    return root, scenes, cache


def _missing(root, spec):
    if spec.get("install"):
        return [spec["install"]]
    paths = [spec["python"], *spec.get("requires", [])]
    return [item for item in paths if not (root / item).exists()]


def list_scenarios(args) -> int:
    """List selectors or explicitly install a published Windows simulator."""
    if args.action == "install":
        from steward.windows_benchmark import install

        try:
            if args.bench_root or installation() or args.split:
                raise ValueError("install only supports the published catalog without a split")
            install(args.benchmark)
            return 0
        except (OSError, ValueError, HTTPException, subprocess.CalledProcessError) as exc:
            print(f"steward benchmark install: {exc}", file=sys.stderr)
            return 2
    try:
        root, scenes, cache = _catalog(args)
        if args.split:
            rows = _select(root, scenes, args.split, args.benchmark,
                           cache.split_version if cache else args.split_version)
            missing = {}
            for row in rows:
                name = row["scenario"].removeprefix("bench:")
                if name not in missing:
                    missing[name] = _missing(root, scenes[name])
                print(json.dumps(row | {"missing": missing[name]}))
            return 0
        if args.benchmark:
            raise BenchmarkError("--benchmark requires --split")
    except (OSError, ValueError, BenchmarkError, DownloadError) as exc:
        print(f"steward benchmark: {exc}", file=sys.stderr)
        return 2
    for name, spec in scenes.items():
        print(json.dumps({"scenario": f"bench:{name}", "body": spec["body"], "params": spec.get("params", {}),
                          "portOnly": spec.get("port_only", False), "missing": _missing(root, spec)}))
    return 0


def _parameters(spec, overrides):
    params = spec.get("params", {}).copy()
    seen = set()
    for pair in overrides or []:
        key, _, value = pair.partition("=")
        if key not in params or key in seen or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value):
            raise BenchmarkError(f"invalid or repeated selector {key!r}, check steward benchmark list")
        if params[key].isdecimal() and not value.isdecimal():
            raise BenchmarkError(f"{key} must be a nonnegative integer")
        params[key] = value
        seen.add(key)
    return params


def _roles(data, groups, scenes):
    """Check exclusive collection roles before reading any split selectors."""
    if "steward" in scenes:
        raise BenchmarkError("steward is reserved for the built-in collection")
    if data["version"] == 1:
        holdout = data.get("holdout")
        if not isinstance(holdout, str) or holdout not in groups or holdout == "steward":
            raise BenchmarkError("expected one external holdout")
        return {holdout}, set(), set()

    def names(role):
        entries = data.get(role)
        if (not isinstance(entries, list)
                or any(not isinstance(n, str) or n not in groups or n not in scenes for n in entries)
                or len(set(entries)) != len(entries)):
            raise BenchmarkError(f"invalid {role} in split manifest")
        return set(entries)

    holdouts, archived, ports = names("holdouts"), names("archived"), names("port_only")
    if holdouts & archived or holdouts & ports or archived & ports:
        raise BenchmarkError("a benchmark cannot have multiple split roles")
    if ports != {name for name, spec in scenes.items() if spec.get("port_only")}:
        raise BenchmarkError("port_only must match the adapter catalog")
    return holdouts, archived, ports


def _observation(data, group, label, index, entry):
    """Resolve camera settings before converting a LIBERO test index to a port-local index."""
    protocol = data["observation_protocol"]
    profile = protocol["profiles"][group]
    if group == "libero" and label == "test":
        for rule in data["libero_test"]["protocol"]["image_resolution_overrides"]:
            if rule["split"] != label or index not in rule["indices"]:
                continue
            if any(entry.get(k) != v for k, v in rule["match"].items()):
                raise BenchmarkError(f"invalid camera override for {group}/{label}/{index}")
            width, height = rule["image_resolution"]
            cameras = [dict(c, width=width, height=height) for c in profile["cameras"]]
            profile = dict(profile, cameras=cameras, env=profile["env"] | rule["env"])
    return {"observation": profile, "taxonomyRevision": protocol["task_manifest_sha256"]}


def _select(root, scenes, split, benchmark, version=None):
    """Validate every collection before returning any row, even for a single index."""
    version, raw = split_manifest(root, version)
    data = json.loads(raw)
    expected = {"v1": 1, "v2": 2, "v2.1": "2.1", "v2.2": "2.2"}[version]
    if (not isinstance(data, dict) or type(data.get("version")) is not type(expected) or data["version"] != expected
            or not isinstance(data.get("benchmarks"), dict)):
        raise BenchmarkError(f"invalid benchmark split manifest: {SPLIT_PATHS[version]}")
    groups = data["benchmarks"]
    holdouts, archived, ports = _roles(data, groups, scenes)
    digest = hashlib.sha256(raw).hexdigest()
    test_only = holdouts | ports
    seen, covered, rows = set(), set(), []
    source_counts = {"libero-pro": 0, "libero-plus": 0}
    for group, partitions in groups.items():
        if not isinstance(partitions, dict) or set(partitions) != set(SPLITS):
            raise BenchmarkError(f"expected train, validation and test arrays for {group}")
        for label in SPLITS:
            entries = partitions[label]
            empty = (group in archived or (group in test_only and label != "test")
                     or (version == "v2" and group == "libero" and label == "test"))
            if not isinstance(entries, list) or bool(entries) == empty:
                raise BenchmarkError(f"invalid {label} partition for {group} in {version}")
            for index, entry in enumerate(entries):
                if not isinstance(entry, dict) or not all(isinstance(v, str) for v in entry.values()):
                    raise BenchmarkError(f"invalid scene in {group}/{label}/{index}")
                libero_test = version in ("v2.1", "v2.2") and group == "libero" and label == "test"
                name = entry.get("scenario") if group == "steward" or libero_test else group
                if name not in scenes or (group == "steward" and (set(entry) != {"scenario"} or name in groups)):
                    raise BenchmarkError(f"unexpected scene {name!r} in {group}/{label}")
                fixed = {} if group == "steward" else entry
                collection, position, extra = group, index, {}
                if libero_test:
                    # One canonical test order, with local indices for the two adapter-specific views.
                    local = source_counts[name]
                    source_counts[name] += 1
                    fixed = {k: entry[k] for k in ("suite", "task-id", "init")}
                    extra = {"liberoIndex": index, "sourceIndex": local, "taskName": entry["task_name"],
                             "perturbation": entry["perturbation"]}
                    if "difficulty" in entry:
                        extra["difficulty"] = int(entry["difficulty"])
                    if benchmark != "libero":
                        collection, position = name, local
                spec = scenes[name]
                params = _parameters(spec, [f"{k}={v}" for k, v in fixed.items()])
                key = (name, tuple(sorted(params.items())))
                if key in seen:
                    raise BenchmarkError(f"duplicate split scene {name} {params}")
                seen.add(key)
                covered.add(name)
                if (split is None or label == split) and benchmark in (None, group, name):
                    if version == "v2.2":
                        extra.update(_observation(data, group, label, index, entry))
                    rows.append({"scenario": "bench:" + name, "benchmark": collection, "split": label,
                                 "splitVersion": version, "holdout": libero_test or group in holdouts,
                                 "index": position, "params": params,
                                 "fixed": sorted(fixed), "manifestSha256": digest, **extra})
    if missing := scenes.keys() - covered - archived:
        raise BenchmarkError(f"unassigned benchmark scenes: {', '.join(sorted(missing))}")
    if not rows:
        reason = ""
        if benchmark in archived:
            reason = " (archived)"
        elif benchmark in test_only or (version in ("v2.1", "v2.2") and benchmark in source_counts):
            reason = " (test-only)"
        raise BenchmarkError(f"no scenes for {benchmark!r} in {version}/{split}{reason}")
    return rows


def console_catalog():
    """List validated split selectors and unpartitioned Worlds without installing simulator assets."""
    root, scenes, cache = _catalog(argparse.Namespace(bench_root=None, split=True))
    rows = _select(root, scenes, None, None, cache.split_version if cache else None)
    groups = {}
    for row in rows:
        group = row["benchmark"]
        name = row["scenario"].removeprefix("bench:")
        spec = scenes[name]
        if group not in groups:
            groups[group] = {"splits": {}, "portOnly": spec.get("port_only", False),
                             "missing": [] if cache or group == "steward" else _missing(root, spec)}
        entries = groups[group]["splits"].setdefault(row["split"], [])
        item = {"name": name, "params": row["params"], "index": row["index"]}
        if "observation" in row and spec.get("native"):
            item.update(observation=row["observation"], splitVersion=row["splitVersion"])
        if "liberoIndex" in row:
            item.update(taskName=row["taskName"], liberoIndex=row["liberoIndex"])
        entries.append(item)
    _, complete, _ = _catalog(argparse.Namespace(bench_root=None, split=None))
    extra = sorted(complete.keys() - scenes.keys())
    if extra:
        worlds = groups.setdefault("steward", {"splits": {}, "portOnly": False, "missing": []})
        worlds["splits"]["open"] = [{"name": name, "params": complete[name].get("params", {})} for name in extra]
    if cache:
        for name, group in groups.items():
            spec = scenes.get(name, {})
            if spec.get("native"):
                group["preview"] = True
                if spec.get("install"):
                    group["install"] = spec["install"]
            elif sys.platform == "win32" and name in cache.pins["groups"]:
                group["linuxDependency"] = "MPLib 0.2.1" if name == "robotwin" else "SAPIEN 2"
    if sys.platform == "linux":
        for name, cameras in PREVIEW_CAMERAS.items():
            if name not in groups:
                continue
            spec = scenes[name]
            params = spec.get("params", {})
            if name == "calvin":
                if "job" not in params:
                    continue
            elif spec["body"] != name + "-panda" or "env" not in params or not params.get("seed", "").isdecimal():
                continue
            groups[name].update(preview=True, previewCameras=list(cameras))
    catalog = {"revision": rows[0]["manifestSha256"], "groups": groups, "requiresLinux": os.name != "posix"}
    if "taxonomyRevision" in rows[0]:
        catalog["taxonomyRevision"] = rows[0]["taxonomyRevision"]
    return catalog


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def _adapter(command, root, env, log):
    with log.open("xb") as output:
        proc = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
        try:
            yield proc
        finally:
            with suppress(ProcessLookupError):
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                elif proc.poll() is None:
                    proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            with suppress(ProcessLookupError):
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)


def _score(out, *, initial=False):
    record = json.loads((out / "eval.json").read_text(encoding="utf-8"))
    # SimplerEnv withholds success until its last control step.
    if initial and isinstance(record, dict) and record.get("final") is False and "env_name" in record:
        return record
    if not isinstance(record, dict) or not isinstance(record.get("success"), bool):
        raise BenchmarkError("missing boolean success in eval.json")
    if "settling_error" in record:
        raise BenchmarkError(f"RoboCasa settling failed ({record['settling_error']}). See {out / 'run.log'}")
    return record


def _check_alive(proc):
    if proc.poll() is not None:
        raise BenchmarkError(f"robot port exited unexpectedly ({proc.returncode})")


def _connect(proc, out, port, body, timeout, cancel=None):
    deadline = time.monotonic() + timeout
    with (out / "run.log").open(encoding="utf-8", errors="replace") as log:
        while time.monotonic() < deadline:
            if cancel and cancel.is_set():
                raise BenchmarkError("benchmark preparation cancelled")
            _check_alive(proc)
            line = log.readline()
            ready = re.match(r"^robot port up on 127\.0\.0\.1:([0-9]{1,5})(?:\s|$)", line)
            if ready and 0 < int(ready[1]) <= 65535 and port in (0, int(ready[1])):
                port = int(ready[1])
                break
            if not line:
                time.sleep(.05)
        else:
            raise BenchmarkError("robot port startup timed out")
    url = f"http://127.0.0.1:{port}"
    remaining = max(.01, deadline - time.monotonic())
    with urlopen(url + "/identity", timeout=min(10, remaining) if cancel else remaining) as response:
        identity = json.load(response)
    if not isinstance(identity, dict) or identity.get("embodiment") != body:
        raise BenchmarkError(f"robot port did not identify as {body}")
    return url


def _drive(args, proc, out, url, body, mode, capture=None):
    from steward import rsi_v11
    from steward.cli import SEGMENTATION_CONFIG, _chat_config, _segmenter, _start_ego
    from steward.world.chat import robot_settings

    with ExitStack() as stack:
        info = {"robot": url, "body": body}
        chat_config = _chat_config(args) if mode == "agent" else None
        if mode != "serve":
            rsi = mode == "agent" and getattr(args, "controller", None) == "rsi"
            settings = robot_settings(chat_config.env_file) if rsi else {}
            v11 = rsi and rsi_v11.builtin_version(body, settings) == "v11"
            kitchen = v11 and body == rsi_v11.ROBOCASA
            if (sys.platform == "win32" and not rsi and body not in ("metaworld-sawyer", "robodojo-arx-x5")
                    and args.segmentation_config is None):
                from steward.windows_benchmark import depth_segmenter
                segmenter = depth_segmenter()
            else:
                default = rsi_v11.SEGMENTATION if kitchen else SEGMENTATION_CONFIG
                config = str(default) if args.segmentation_config is None else args.segmentation_config
                segmenter = _segmenter(config, args.root)
            options = {}
            if rsi:
                options["body_controls"] = True
            if kitchen:
                from threading import Event
                from steward.world.maniskill_control import _agent_link

                # RoboCasa publishes the native verdict atomically before the motion request returns.
                link = _agent_link(url, Event(), task_completed=lambda: _score(out)["success"])
                options.update(action_cameras=True, robot_link=link)
            elif v11 and body == rsi_v11.ROBOTWIN:
                from steward.ego.runtime import CommandStepLink

                # RoboTwin advances on joint and gripper commands. Clock waits only change the timestamp.
                options["robot_link"] = CommandStepLink(url, task_completed=lambda: _score(out)["success"])
            runtime, api = _start_ego(url, args.api_port, out / "ego", args.bind_wait, segmenter, body=body, **options)
            if capture and rsi:
                runtime.capture_observation = capture.save_observation
            stack.callback(runtime.stop)
            if kitchen:
                stack.callback(options["robot_link"].release_control)
            stack.callback(api.stop)
            info["egoApi"] = api.url
        print(json.dumps(info), flush=True)
        if mode == "serve" and capture:
            while True:
                _check_alive(proc)
                score = _score(out)
                if not isinstance(score.get("horizon_steps"), int) or not isinstance(score.get("steps"), int):
                    raise BenchmarkError("recording a robot port requires a step counter and horizon")
                if score["success"] or score["steps"] >= score["horizon_steps"]:
                    return {"status": "passed" if score["success"] else "incomplete", "eval": score}
                time.sleep(.1)
        if mode != "agent":
            proc.wait()
            _check_alive(proc)
        return _drive_agent(proc, out, api, chat_config, on_chat=capture.attach if capture else None)


def _drive_agent(proc, out, api, config, stop=None, on_chat=None):
    """Dispatch the adapter instruction once to a dedicated Ego session and read its official score."""
    from steward.world.chat import HarnessChat

    with ExitStack() as stack:
        initial = _score(out, initial=True)
        task = initial.get("lang") or initial.get("instruction")
        if not isinstance(task, str) or not task.strip():
            raise BenchmarkError("adapter did not supply an episode instruction")
        if getattr(config, "controller", None) == "rsi":
            if not config.rsi_home or not (config.rsi_home / "profiles/rsi").is_dir():
                raise BenchmarkError("select an installed RSI profile with --rsi-harness")
        elif not config or not config.robot_home or not (config.robot_home / "profiles/ego").is_dir():
            raise BenchmarkError("select an installed Ego profile with --robot-harness")
        config.ego_api = api.url
        chat = HarnessChat(config, lambda: "")
        stack.callback(chat.stop)
        if hasattr(chat, "bind_robot"):
            from steward.ego.identity import EgoIdentity, EgoTarget

            chat.bind_robot(EgoTarget(api.url, EgoIdentity.read(api.url)))
        if stop is not None and stop.is_set():
            return {"status": "stopped"}
        if on_chat is not None:
            on_chat(chat)
        chat.send("robot", task)
        while True:
            _check_alive(proc)
            busy, error, session = chat.turn_status("robot")
            if not busy:
                if error:
                    raise BenchmarkError(f"Ego task failed: {error}")
                break
            if stop is None:
                time.sleep(.2)
            elif stop.wait(.2):
                chat.stop_turn("robot")
                return {"status": "stopped", "sessionId": session}
    _check_alive(proc)
    if initial.get("final") is False and "env_name" in initial:
        # The SimplerEnv adapter publishes its final record when the port stops.
        return {"status": "awaiting_score", "sessionId": session}
    score = _score(out)
    return {"status": "passed" if score["success"] else "incomplete", "sessionId": session, "eval": score}


_LIBERO_ROOMS = {"LIVING_ROOM_SCENE": "libero-mounted-panda-living-room",
                 "STUDY_SCENE": "libero-mounted-panda-study"}


def _libero_task_name(root, entry):
    """Read the base suite's ordered task names without importing simulator code into Steward."""
    if "liberoIndex" in entry:
        return entry["taskName"]
    params = entry["params"]
    name = entry.get("name") or entry.get("scenario", "").removeprefix("bench:")
    if name != "libero" or params.get("suite") not in ("libero_10", "libero_90"):
        return ""
    path = root / "sources/LIBERO-master/libero/libero/benchmark/libero_suite_task_map.py"
    if not path.is_file():
        return ""
    try:
        module = ast.parse(path.read_bytes(), filename=str(path))
        for node in module.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "libero_task_map"
                                                    for t in node.targets):
                task = ast.literal_eval(node.value)[params["suite"]][int(params["task-id"])]
                if isinstance(task, str):
                    return task
        raise ValueError("missing literal task name")
    except (SyntaxError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise BenchmarkError(f"cannot resolve LIBERO camera mount from {path} for {params}") from exc


def episode_body(root, spec, entry):
    """Select the camera mount for the arena while respecting explicit suite profiles."""
    body = spec.get("suite_bodies", {}).get(entry["params"].get("suite"), spec["body"])
    if body == "libero-mounted-panda":
        task = _libero_task_name(root, entry)
        for prefix, profile in _LIBERO_ROOMS.items():
            if task.startswith(prefix):
                return profile
    return body


def _robodojo_npu_runtime(env):
    """Preserve activated Ascend paths and card visibility. Registered paths take priority."""
    keys = ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH",
            "ASCEND_CUSTOM_OPP_PATH", "ASCEND_AICPU_PATH", "ASCEND_CACHE_PATH", "ASCEND_WORK_PATH",
            "TOOLCHAIN_HOME", "TORCH_DEVICE_BACKEND_AUTOLOAD", "STEWARD_ISAAC51_SOURCE",
            "STEWARD_NPU_DYNAMICS", "STEWARD_NPU_TEX_VENDOR", "STEWARD_ASCENDSIM_DIR", "STEWARD_NPU_TEX_CACHE")
    for key in keys:
        if key in os.environ:
            env.setdefault(key, os.environ[key])
    roots = [Path(env[k]).resolve() for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH")
             if env.get(k)]
    cann = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            if p and Path(p).is_absolute() and any(Path(p).resolve().is_relative_to(r) for r in roots)]
    if cann:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [env.get("PYTHONPATH"), *cann]))


def _command(root, spec, params, body, port, out, renderer, *, smoke=False):
    """Resolve a port or a POSIX smoke script using the same isolated environment on both entry points."""
    interpreter = str(root / spec["python"])
    values = dict(params, root=str(root), python=interpreter, body=body)
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "SYSTEMROOT",
                                     "USERPROFILE", "TEMP", "TMP", "WINDIR") if k in os.environ}
    env.update({"PYTHON": interpreter, "PORT": str(port), "OUT": str(out), "STEWARD_BODY": body,
                "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1",
                "STEWARD_BENCH_RENDERER": renderer})
    try:
        env.update({k: v.format_map(values) for k, v in spec.get("env", {}).items()})
        command = [arg.format_map(values) for arg in spec["smoke" if smoke else "port"]]
    except (KeyError, IndexError, AttributeError) as exc:
        raise BenchmarkError(f"invalid manifest placeholder {exc}") from exc
    if body == "robodojo-arx-x5" and params.get("backend") == "isaac-npu":
        _robodojo_npu_runtime(env)
    if body in _LIBERO_ROOMS.values() and not Path(env.get("STEWARD_PROFILE_PATH", "")).is_file():
        from steward.assets.generated import GENERATED_DIR

        env["STEWARD_PROFILE_PATH"] = str(GENERATED_DIR / f"{body}.yaml")
    if spec.get("native"):
        from steward.windows_benchmark import command as native_command
        command = native_command(spec["native"], command)
        if interpreter == sys.executable and os.getenv("PYTHONPATH"):
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (env.get("PYTHONPATH"), os.environ["PYTHONPATH"])))
    if not smoke:
        command += ["--port", str(port), "--out", str(out)]
    return command, env


def _select_camera_size(env, entry):
    """Apply pinned v2.2 settings per episode. Older splits retain caller overrides."""
    if "observation" in entry:
        env.update(entry["observation"]["env"])
        return
    if "liberoIndex" in entry:
        env.setdefault("LB_IMG", "128")
    for key in ("LB_IMG", "RC_CAMERA_SIZE", "MS_IMG", "MS3_IMG", "MS3_FETCH_IMG", "CV_IMG", "RT_CAMERA_TYPE"):
        if key in os.environ:
            env[key] = os.environ[key]


def _check_camera_size(entry, score):
    """Reject inconsistent sensor reports before accepting an episode score."""
    cameras = entry.get("observation", {}).get("cameras")
    if not cameras or ("camera_size" not in score and "liberoIndex" not in entry):
        return
    expected = [cameras[0]["width"], cameras[0]["height"]]
    if score.get("camera_size") != expected:
        raise BenchmarkError(f"v2.2 expected camera_size {expected}, got {score.get('camera_size')}")


def check_libero_test(entry, score):
    """Refuse an adapter whose task order or initial state differs from the fixed test list."""
    if "taskName" not in entry:
        return
    params = entry["params"]
    if (score.get("task") != entry["taskName"] or score.get("suite") != params["suite"]
            or str(score.get("task_id")) != params["task-id"] or str(score.get("init")) != params["init"]):
        raise BenchmarkError(f"LIBERO {entry.get('splitVersion', 'v2.1')} task mismatch, "
                             f"expected {params['suite']}/{entry['taskName']} at init 0")
    _check_camera_size(entry, score)


def _episode(args, root, spec, out, result):
    from steward import rsi_v11

    mode, params = result["mode"], result["params"]
    body = episode_body(root, spec, result)
    result["body"] = body
    if mode in ("agent", "ego"):
        from steward.embodiments import EMBODIMENTS

        if body not in EMBODIMENTS:
            raise BenchmarkError(f"install a Steward runtime with the {body} body profile or use serve mode")
    port = _free_port()
    native = spec.get("native")
    requested = result["renderer"]
    if body == "robodojo-arx-x5":
        native = "robodojo"
        backend = params.get("backend", "cpu")
        renderers = {"cpu": "mujoco-cpu", "cpu-usd": "mujoco-cpu-usd-tex-lit", "isaac": "isaac-rtx",
                     "physx": "physx-cpu-steward-tex-lit", "isaac-cpu": "physx-cpu-steward-tex-lit",
                     "isaac-npu": "ascend-t2-isaac-npu"}
        if backend not in renderers:
            raise BenchmarkError(f"Unknown RoboDojo backend {backend}")
        # RoboDojo binds rendering to its simulation backend, including in native smoke tests.
        version = {"isaac-npu": "t2", "isaac": "native"}.get(backend, "cpu")
        if requested not in ("auto", "native", version, renderers[backend]):
            raise BenchmarkError(f"RoboDojo backend {backend} cannot provide renderer {requested}")
        result["renderer"] = renderers[backend]
    command, env = _command(root, spec, params, body, port, out, result["renderer"], smoke=mode == "smoke" and not native)
    _select_camera_size(env, result)
    group = result["scenario"].removeprefix("bench:")
    if mode == "smoke" and body != "robodojo-arx-x5" and requested not in ("auto", "native"):
        raise BenchmarkError("Catalog smoke scripts do not guarantee a renderer. Select serve, ego or agent")
    for key in ("STEWARD_T3_SOURCE", "STEWARD_NPU_PYTHON", "STEWARD_NPU_TEX_PYTHON", "STEWARD_MUJOCO_COVERAGE",
                "STEWARD_MUJOCO_SHADING", "STEWARD_RENDER_SIDECAR", "STEWARD_ASCENDSIM_DIR", "ASCEND_HOME_PATH",
                "ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH", "STEWARD_NPU_TEX_CACHE", "STEWARD_NPU_TEX_VENDOR",
                "ASCEND_TOOLKIT_HOME", "STEWARD_T4_RGB_SSAA", "STEWARD_NPU_TEX_CULL"):
        # RoboDojo resolves its backend-specific environment in _command.
        if body != "robodojo-arx-x5" and key in os.environ:
            env[key] = os.environ[key]
    repo = Path(__file__).resolve().parents[3]
    if body == "robodojo-arx-x5":
        name = result["renderer"]
        env["STEWARD_RENDER_REQUESTED"] = requested
    else:
        name = configure(group, "native" if mode == "smoke" else requested, env, repo)
    if name != "native" and not native:
        for i, arg in enumerate(command):
            if arg.startswith("adapters/benchmarks/") and arg.endswith(".py"):
                local = repo / "steward" / arg.removeprefix("adapters/")
                if local.is_file():
                    command[i] = str(local)
    result.update(renderer_requested=requested, renderer=name, renderer_pipeline=env.get("STEWARD_RENDER_PIPELINE", name))
    timeout = args.bench_timeout if args.bench_timeout is not None else DEFAULT_BENCH_TIMEOUT
    if timeout <= 0:
        raise BenchmarkError("--bench-timeout must be positive")
    with ExitStack() as stack:
        settle = (mode == "agent" and result["benchmark"] == "robocasa"
                  and getattr(args, "controller", None) == "rsi" and rsi_v11.selected(body, os.environ))
        capture = raw = None
        if getattr(args, "save_trajectory", False):
            raw = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".capture-", dir=out)))
        if raw is not None or settle:
            from steward.trajectory import live

            if raw is not None:
                capture = live.Capture(raw / "vision")
            recording = result
            if "liberoIndex" in result:
                recording = result | {"benchmark": result["scenario"].removeprefix("bench:"), "index": result["sourceIndex"]}
            command, env = live.instrument(command, env, recording["benchmark"], raw, settle=settle)
        with _adapter(command, root, env, out / "run.log") as proc:
            if mode == "smoke":
                if native:
                    from steward.windows_benchmark import smoke as native_smoke

                    deadline = time.monotonic() + timeout
                    url = _connect(proc, out, port, body, timeout)
                    if "liberoIndex" in result:
                        check_libero_test(result, _score(out, initial=True))
                    native_smoke(url, out, native, deadline)
                elif proc.wait(timeout=timeout) != 0:
                    raise BenchmarkError(f"smoke test exited with status {proc.returncode}")
                smoke = json.loads((out / "smoke.json").read_text(encoding="utf-8"))
                if not isinstance(smoke, dict) or smoke.get("pass") is not True:
                    raise BenchmarkError("adapter did not confirm a successful smoke test")
                return {"status": "smoke_passed"}
            url = _connect(proc, out, port, body, timeout)
            if "liberoIndex" in result:
                check_libero_test(result, _score(out, initial=True))
            outcome = _drive(args, proc, out, url, body, mode, capture)
        if outcome["status"] == "awaiting_score":
            score = _score(out)
            if score.get("final") is not True:
                raise BenchmarkError("missing final evaluator verdict")
            _check_camera_size(result, score)
            pipeline = result["renderer_pipeline"]
            if group.replace("-", "_") in AUTO_PORTS and pipeline in ("t4", "t5"):
                try:
                    check_render_report(group, pipeline, score)
                except ValueError as exc:
                    if requested != "auto":
                        raise BenchmarkError(str(exc)) from exc
                    result.update(renderer_verified=False, official_comparable=False, renderer_error=str(exc))
                else:
                    result["renderer_verified"] = True
            if score.get("renderer"):
                result["renderer"] = score["renderer"]
            outcome.update(status="passed" if score["success"] else "incomplete", eval=score)
        if capture is not None:
            save_failure = outcome["status"] == "incomplete" and args.save_failed_trajectory
            if outcome["status"] != "passed" and not save_failure:
                outcome["trajectory"] = {"status": "skipped", "reason": outcome["status"]}
            elif save_failure and outcome["eval"].get("steps", outcome["eval"].get("take_action_cnt")) == 0:
                outcome["trajectory"] = {"status": "skipped", "reason": "no_control_steps"}
            else:
                try:
                    target = (args.trajectory_root or default_root()).resolve()
                    outcome["trajectory"] = live.publish(target, out, raw, recording | outcome, capture)
                except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as exc:
                    outcome["trajectory"] = {"status": "error", "error": f"Trajectory export failed: {exc}"}
        return outcome


def _check_initial(name, params, initial):
    """Check the port's actual reset state against the catalog before showing its views."""
    selector = "job" if name == "calvin" else "env"
    if (not isinstance(initial, dict) or initial.get(selector) != params[selector]
            or initial.get("cameras") != list(PREVIEW_CAMERAS[name])
            or initial.get("steps") != 0 or not isinstance(initial.get("success"), bool)
            or (selector == "env" and initial.get("seed") != int(params["seed"]))):
        raise BenchmarkError("请检查场景初态、随机种子和预览相机配置")


def _camera_command(name, root, spec, params, port, out, size):
    """Use the robot port's sensors without recording a video of every simulation step."""
    command, env = _command(root, spec, params, spec["body"], port, out, "native")
    prefix = {"calvin": "CV", "maniskill2": "MS", "maniskill3": "MS3"}[name]
    env[prefix + "_CAMERAS"] = ",".join(PREVIEW_CAMERAS[name])
    env[prefix + "_IMG"] = str(size)
    env[prefix + "_FRAME_DT"] = "0"
    return command, env


def run_scenario(args) -> int:
    """Preflight the selection, then run each adapter in a private directory."""
    try:
        name = args.scenario.removeprefix("bench:") if args.scenario else None
        mode = args.bench_mode or "smoke"
        if args.trajectory_root is not None and not args.save_trajectory:
            raise BenchmarkError("--trajectory-root requires --save-trajectory")
        if args.save_failed_trajectory and not args.save_trajectory:
            raise BenchmarkError("--save-failed-trajectory requires --save-trajectory")
        if args.save_trajectory:
            if mode not in ("agent", "serve") or not args.split or sys.platform != "linux":
                raise BenchmarkError("--save-trajectory requires Linux, --split and --bench-mode agent "
                                     "(serve for port-only benchmarks)")
            from steward.trajectory.live import check_dependencies

            check_dependencies()
        root, scenes, cache = _catalog(args)
        if args.split:
            rows = _select(root, scenes, args.split, name, cache.split_version if cache else args.split_version)
            if args.all and name is None and mode == "agent" and (rows[0]["splitVersion"] != "v1" or args.save_trajectory):
                rows = [row for row in rows if not scenes[row["scenario"].removeprefix("bench:")].get("port_only")]
                if not rows:
                    raise BenchmarkError("no agent-enabled episodes in this split")
            if not args.all:
                if name is None:
                    raise BenchmarkError("select --scenario bench:NAME or use --all")
                if args.index is not None:
                    rows = [row for row in rows if row["index"] == args.index]
                    if not rows:
                        raise BenchmarkError(f"index {args.index} is outside {name}/{args.split}")
                rows = rows[:1]
            elif mode in ("ego", "serve"):
                raise BenchmarkError("interactive modes require a single scene")
        else:
            if args.all or args.index is not None:
                raise BenchmarkError("--all and --index require --split")
            if name not in scenes:
                raise BenchmarkError("unknown external scenario, use steward benchmark list")
            rows = [{"scenario": args.scenario, "params": scenes[name].get("params", {})}]
        if (args.batch_report or args.body or args.phase or args.seed or not args.dispatch_task
                or args.freeze_idle or args.speed != 1 or args.odom_drift or args.localization_config
                or args.localization_experiment or args.apply_localization):
            raise BenchmarkError("external episodes use --bench-set and --bench-mode instead of World settings")
        checked = set()
        for row in rows:
            name = row["scenario"].removeprefix("bench:")
            spec = scenes[name]
            if args.save_trajectory and mode == "serve" and not spec.get("port_only"):
                raise BenchmarkError("select --bench-mode agent to record this benchmark")
            if mode in ("agent", "ego") and spec.get("port_only"):
                raise BenchmarkError(f"{row['scenario']} has no Ego body profile, select smoke or serve")
            if any(pair.partition("=")[0] in row.get("fixed", ()) for pair in args.bench_set or ()):
                raise BenchmarkError("cannot override a split selector, choose the scene with --index")
            row["params"] = _parameters({"params": row["params"]}, args.bench_set)
            if (os.name != "posix" and spec.get("body") != "robodojo-arx-x5"
                    and (not cache or name in cache.pins["groups"]) and not spec.get("native")):
                raise BenchmarkError(f"{name} requires a Linux adapter")
            if spec.get("install"):
                raise BenchmarkError(f"install Windows dependencies with: {spec['install']}")
            if not cache and row["scenario"] not in checked:
                if missing := _missing(root, spec):
                    raise BenchmarkError(f"install prerequisites under {root}: {', '.join(missing)}")
                checked.add(row["scenario"])
        runs = Path(args.root).resolve() / "batches" / "benchmarks"
        runs.mkdir(parents=True, exist_ok=True)
        if args.split:
            runs = Path(tempfile.mkdtemp(prefix=args.split + "-", dir=runs))
            print(f"Split run: {runs}", flush=True)
        failed = 0
        for row in rows:
            name = row["scenario"].removeprefix("bench:")
            run_root = root
            if cache:
                run_root = cache.prepare(name) or root
                if missing := _missing(run_root, scenes[name]):
                    raise BenchmarkError(f"download incomplete for {name}: {', '.join(missing)}")
            out = Path(tempfile.mkdtemp(prefix=name + "-", dir=runs))
            renderer = getattr(args, "renderer", None) or os.getenv("STEWARD_BENCH_RENDERER", "auto")
            status = _run_one(args, run_root, scenes[name], out, row | {"mode": mode, "renderer": renderer})
            if status == 130:
                return status
            failed += status != 0
        if args.split:
            summary = {"split": args.split, "splitVersion": rows[0]["splitVersion"],
                       "total": len(rows), "failed": failed,
                       "manifestSha256": rows[0]["manifestSha256"]}
            (runs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(summary))
        return int(failed > 0)
    except (OSError, ValueError, BenchmarkError, DownloadError) as exc:
        print(f"steward: {exc}", file=sys.stderr)
        return 2


def _run_one(args, root, spec, out, result):
    print(f"Benchmark run: {out}", flush=True)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        result.update(_episode(args, root, spec, out, result))
    except KeyboardInterrupt:
        result.update(status="stopped")
    except (OSError, ValueError, RuntimeError, HttpError, HTTPException, BenchmarkError, subprocess.TimeoutExpired) as exc:
        result.update(status="error", error=f"{exc}. Check {out} for adapter logs")
    finally:
        signal.signal(signal.SIGTERM, previous)
    try:
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"steward: could not save {out / 'result.json'} ({exc}), inspect the adapter logs", file=sys.stderr)
        return 1
    print(json.dumps(result), flush=True)
    if result.get("trajectory", {}).get("status") == "error":
        print("steward: " + result["trajectory"]["error"], file=sys.stderr)
        return 1
    return {"passed": 0, "smoke_passed": 0, "stopped": 130}.get(result["status"], 1)
