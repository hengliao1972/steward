"""Discover trusted benchmark adapters and run isolated episodes from a pinned split."""

from __future__ import annotations

import argparse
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

from steward.benchmark_download import SPLIT_PATHS, DownloadCache, DownloadError, installation
from steward.net import HttpError
from steward.trajectory import default_root

SPLITS = ("train", "validation", "test")


class BenchmarkError(Exception):
    """A deployment, adapter or evaluator failure leaves the episode unscored."""


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def add_options(parser: argparse.ArgumentParser) -> None:
    """Add external episode options to the existing scenario launcher."""
    group = parser.add_argument_group("external scenarios (--scenario bench:NAME)")
    parser.add_argument("--bench-root", type=Path, help="trusted asset and adapter root (STEWARD_BENCH_ROOT)")
    group.add_argument("--bench-mode", choices=("smoke", "serve", "ego", "agent"),
                       help="test connectivity (default), serve the robot port, start Ego, or run one task")
    group.add_argument("--bench-set", action="append", metavar="NAME=VALUE", help="override an episode selector")
    group.add_argument("--bench-timeout", type=int, help="startup or smoke timeout in seconds (default 900)")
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
                        help="partition for --split (default v2, or v1 for v1-only installations)")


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
        # Open variants do not have independent split assignments.
        if args.split and file.name == "steward-open.toml":
            continue
        with file.open("rb") as stream:
            data = tomllib.load(stream)
        if type(data.get("version")) is not int or data["version"] != 1 or not isinstance(data.get("scene"), dict):
            raise BenchmarkError(f"{file} needs version 1 and [scene.NAME] entries")
        for name, spec in data["scene"].items():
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
            raise BenchmarkError(f"invalid {role} in v2 split manifest")
        return set(entries)

    holdouts, archived, ports = names("holdouts"), names("archived"), names("port_only")
    if holdouts & archived or holdouts & ports or archived & ports:
        raise BenchmarkError("a benchmark cannot have multiple split roles")
    if ports != {name for name, spec in scenes.items() if spec.get("port_only")}:
        raise BenchmarkError("port_only must match the adapter catalog")
    return holdouts, archived, ports


def _select(root, scenes, split, benchmark, version=None):
    """Validate every collection before returning any row, even for a single index."""
    if version is None:
        version = "v2" if os.path.lexists(root / SPLIT_PATHS["v2"]) else "v1"
    path = root / SPLIT_PATHS[version]
    raw = path.read_bytes()
    data = json.loads(raw)
    if (not isinstance(data, dict) or type(data.get("version")) is not int or f"v{data['version']}" != version
            or not isinstance(data.get("benchmarks"), dict)):
        raise BenchmarkError(f"invalid benchmark split manifest: {path}")
    groups = data["benchmarks"]
    holdouts, archived, ports = _roles(data, groups, scenes)
    digest = hashlib.sha256(raw).hexdigest()
    test_only = holdouts | ports
    seen, covered, rows = set(), set(), []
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
                name = entry.get("scenario") if group == "steward" else group
                if name not in scenes or (group == "steward" and (set(entry) != {"scenario"} or name in groups)):
                    raise BenchmarkError(f"unexpected scene {name!r} in {group}/{label}")
                fixed = {} if group == "steward" else entry
                spec = scenes[name]
                params = _parameters(spec, [f"{k}={v}" for k, v in fixed.items()])
                key = (name, tuple(sorted(params.items())))
                if key in seen:
                    raise BenchmarkError(f"duplicate split scene {name} {params}")
                seen.add(key)
                covered.add(name)
                if (split is None or label == split) and benchmark in (None, group, name):
                    rows.append({"scenario": "bench:" + name, "benchmark": group, "split": label,
                                 "splitVersion": version, "holdout": group in holdouts,
                                 "index": index, "params": params,
                                 "fixed": sorted(fixed), "manifestSha256": digest})
    if missing := scenes.keys() - covered - archived:
        raise BenchmarkError(f"unassigned benchmark scenes: {', '.join(sorted(missing))}")
    if not rows:
        reason = ""
        if benchmark in archived:
            reason = " (archived)"
        elif benchmark in test_only:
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
        entries.append({"name": name, "params": row["params"], "index": row["index"]})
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
    return {"revision": rows[0]["manifestSha256"], "groups": groups, "requiresLinux": os.name != "posix"}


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
            if line.rstrip().split()[:5] == ["robot", "port", "up", "on", f"127.0.0.1:{port}"]:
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
    from steward.cli import SEGMENTATION_CONFIG, _chat_config, _segmenter, _start_ego

    with ExitStack() as stack:
        info = {"robot": url, "body": body}
        if mode != "serve":
            if sys.platform == "win32" and body != "metaworld-sawyer" and args.segmentation_config is None:
                from steward.windows_benchmark import depth_segmenter
                segmenter = depth_segmenter()
            else:
                config = str(SEGMENTATION_CONFIG) if args.segmentation_config is None else args.segmentation_config
                segmenter = _segmenter(config, args.root)
            options = {}
            if mode == "agent" and getattr(args, "controller", None) == "doro-bot":
                options["body_controls"] = True
            runtime, api = _start_ego(url, args.api_port, out / "ego", args.bind_wait, segmenter, body=body, **options)
            stack.callback(runtime.stop)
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
        return _drive_agent(proc, out, api, _chat_config(args), on_chat=capture.attach if capture else None)


def _drive_agent(proc, out, api, config, stop=None, on_chat=None):
    """Dispatch the adapter instruction once to a dedicated Ego session and read its official score."""
    from steward.world.chat import HarnessChat

    with ExitStack() as stack:
        initial = _score(out, initial=True)
        task = initial.get("lang") or initial.get("instruction")
        if not isinstance(task, str) or not task.strip():
            raise BenchmarkError("adapter did not supply an episode instruction")
        if getattr(config, "controller", None) == "doro-bot":
            if not config.doro_home or not (config.doro_home / "profiles/doro").is_dir():
                raise BenchmarkError("select an installed Doro profile with --doro-harness")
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
    if spec.get("native"):
        from steward.windows_benchmark import command as native_command
        command = native_command(spec["native"], command)
        if interpreter == sys.executable and os.getenv("PYTHONPATH"):
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (env.get("PYTHONPATH"), os.environ["PYTHONPATH"])))
    if not smoke:
        command += ["--port", str(port), "--out", str(out)]
    return command, env


def _episode(args, root, spec, out, result):
    mode, params = result["mode"], result["params"]
    body = spec.get("suite_bodies", {}).get(params.get("suite"), spec["body"])
    result["body"] = body
    if mode in ("agent", "ego"):
        from steward.embodiments import EMBODIMENTS

        if body not in EMBODIMENTS:
            raise BenchmarkError(f"install a Steward runtime with the {body} body profile or use serve mode")
    port = _free_port()
    native = spec.get("native")
    command, env = _command(root, spec, params, body, port, out, result["renderer"], smoke=mode == "smoke" and not native)
    timeout = args.bench_timeout if args.bench_timeout is not None else 900
    if timeout <= 0:
        raise BenchmarkError("--bench-timeout must be positive")
    with ExitStack() as stack:
        capture = None
        if getattr(args, "save_trajectory", False):
            from steward.trajectory import live

            raw = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".capture-", dir=out)))
            capture = live.Capture()
            command, env = live.instrument(command, env, result["benchmark"], raw)
        with _adapter(command, root, env, out / "run.log") as proc:
            if mode == "smoke":
                if native:
                    from steward.windows_benchmark import smoke as native_smoke

                    deadline = time.monotonic() + timeout
                    url = _connect(proc, out, port, body, timeout)
                    native_smoke(url, out, native, deadline)
                elif proc.wait(timeout=timeout) != 0:
                    raise BenchmarkError(f"smoke test exited with status {proc.returncode}")
                smoke = json.loads((out / "smoke.json").read_text(encoding="utf-8"))
                if not isinstance(smoke, dict) or smoke.get("pass") is not True:
                    raise BenchmarkError("adapter did not confirm a successful smoke test")
                return {"status": "smoke_passed"}
            url = _connect(proc, out, port, body, timeout)
            outcome = _drive(args, proc, out, url, body, mode, capture)
        if outcome["status"] == "awaiting_score":
            score = _score(out)
            if score.get("final") is not True:
                raise BenchmarkError("missing final evaluator verdict")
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
                    outcome["trajectory"] = live.publish(target, out, raw, result | outcome, capture)
                except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as exc:
                    outcome["trajectory"] = {"status": "error", "error": f"Trajectory export failed: {exc}"}
        return outcome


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
            if args.all and name is None and mode == "agent" and (rows[0]["splitVersion"] == "v2" or args.save_trajectory):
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
            if os.name != "posix" and (not cache or name in cache.pins["groups"]) and not spec.get("native"):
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
            if cache:
                cache.prepare(name)
                if missing := _missing(root, scenes[name]):
                    raise BenchmarkError(f"download incomplete for {name}: {', '.join(missing)}")
            out = Path(tempfile.mkdtemp(prefix=name + "-", dir=runs))
            status = _run_one(args, root, scenes[name], out, row | {"mode": mode, "renderer": "native"})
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
