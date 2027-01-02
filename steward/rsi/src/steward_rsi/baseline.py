"""Replay the fixed V0 validation set or run one LIBERO training episode for RSI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
from contextlib import closing
from pathlib import Path

from .bench_driver import DriverConfig, resolve_repo_root, run_episode
from .config import BUNDLED_LIBRARY
from .t4_run import T4Run

SPLIT_SHA256 = "ee05797f17a333e95d53bdb9098a9567e33ee1fd11dd229ebb48395da41d5107"
LIBRARY_SHA256 = "912cf54d0d0d627386bb0e2e260a23c050cf52e2e23d014eafcea78a464b0ea4"
KITCHEN_SEEDS = {6: 0, 9: 1, 11: 6, 16: 10, 41: 2, 48: 4}
VALIDATION = {
    "robotwin": (0, 1, 2, 3, 6, 7),
    "libero": (1, 10, 11, 21, 22, 24),
    "robocasa": tuple(KITCHEN_SEEDS),
}


_PORTS = {
    "robotwin": "robot_ports/robotwin_port.py",
    "libero": "robot_ports/planar_bridge.py",
    "robocasa": "robocasa/robocasa_port.py",
}


def _renderer(group, mode):
    if mode == "t5" and group == "robotwin":
        raise ValueError("No T5 renderer for robotwin")
    return {"native": "native", "t2": "npu_tex", "t3": "t3_pre93" if group == "robotwin" else "tex_lit",
            "t4": "t4", "t5": "t4", "t6": "t4"}[mode]


def _comparison_port(repo, group, mode, command, env):
    """Use the same checkout for all four adapter implementations, keeping installed assets and interpreters."""
    relative = _PORTS[group]
    entry = f"adapters/benchmarks/{relative}"
    local = repo / "steward/benchmarks" / relative
    if command.count(entry) != 1 or not local.is_file():
        raise ValueError(f"Expected {entry} in the catalog and {local} in the checkout")
    command[command.index(entry)] = str(local)
    from steward.render_policy import configure

    for key in ("PYTHONPATH", "LB_SIDE_PYTHONPATH"):
        if key in os.environ and key not in env:
            env[key] = os.environ[key]
    configure(group, mode, env, repo)


def _check_renderer(group, mode, report):
    """Reject missing or mismatched adapter evidence before publishing comparison scores."""
    if mode in ("t4", "t5", "t6"):
        from steward.render_policy import check_render_report

        return check_render_report(group, mode, report)
    actual = report.get("renderer")
    expected = _renderer(group, mode)
    if group == "robotwin":
        if expected == "native":
            expected = "native SAPIEN 3"
        if not isinstance(actual, dict):
            raise ValueError("Missing RoboTwin renderer report")
        runtime = actual.get("runtime") or {}
        actual = actual.get("renderer")
        if mode == "t3" and not runtime.get("t3_blob"):
            raise ValueError("Missing pre-fusion T3 source identifier")
    elif mode != "native":
        runtime = report.get("renderer_runtime") or {}
        if runtime.get("captures", 0) < 1 or runtime.get("mode") != expected:
            raise ValueError(f"Missing {mode} camera observations")
        if mode == "t3" and runtime.get("device") != "npu:0":
            raise ValueError("T3 comparison requires an NPU sidecar")
    if actual != expected:
        raise ValueError(f"Expected {expected}, got {actual}")


def _check_episode(cfg, requested, report):
    mode = cfg.port_env.get("STEWARD_RENDER_PIPELINE") if requested == "auto" else requested
    if mode:
        _check_renderer(cfg.bench, "native" if mode == "cpu" else mode, report)


def plan(args: argparse.Namespace) -> list[DriverConfig]:
    """Resolve only the pinned split and adapter parameters. No results are read during selection."""
    from steward import benchmark

    training = args.train_index is not None
    requested = getattr(args, "renderer", None) or os.getenv("STEWARD_BENCH_RENDERER", "auto")
    mode = requested if requested != "auto" or os.getenv("NPU_DEVICE", "").isdecimal() else None
    if mode is None:
        import warnings
        warnings.warn("NPU rendering needs NPU_DEVICE, using the installed native adapter", RuntimeWarning)
    selected = getattr(args, "benchmark", None)
    split = "train" if training else "validation"
    root, scenes, _ = benchmark._catalog(argparse.Namespace(bench_root=args.bench_root, split=split, split_version="v2"))
    library = BUNDLED_LIBRARY.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(library).hexdigest() != LIBRARY_SHA256:
        raise ValueError("The bundled library does not match V0")
    repo = resolve_repo_root(args.repo_root)
    configs = []
    for group, indices in ({"libero": (args.train_index,)} if training else VALIDATION).items():
        if selected and selected != group:
            continue
        rows = benchmark._select(root, scenes, split, group, "v2")
        spec = scenes[group]
        for index in indices:
            if not 0 <= index < len(rows):
                raise ValueError(f"Invalid {group} {split} index {index}")
            row = rows[index]
            if row["manifestSha256"] != SPLIT_SHA256 or row["index"] != index or row["split"] != split:
                raise ValueError(f"Unexpected v2 selection for {group}/{index}")
            override = [f"seed={KITCHEN_SEEDS[index]}"] if group == "robocasa" else []
            if training:
                override = [f"init={args.init}"]
            params = benchmark._parameters(row, override)
            if not training and (params.get("key", "0") != "0" or params.get("init", "0") != "0"):
                raise ValueError(f"Changed V0 initial state for {group}/{index}")
            task = f"{params['suite']}/{params['task-id']}" if group == "libero" else params["task"]
            body = benchmark.episode_body(root, spec, row)
            command, resolved = benchmark._command(root, spec, params, body, "{port}", "{out}", "native")
            port_keys = {*spec.get("env", {}), "STEWARD_BODY", "STEWARD_BENCH_RENDERER", "STEWARD_PROFILE_PATH"}
            env = {key: value for key, value in resolved.items() if key in port_keys}
            if mode:
                _comparison_port(repo, group, mode, command, env)
            elif group == "robotwin":
                from steward.render_policy import ROBOTWIN_DEFAULTS

                env.update(ROBOTWIN_DEFAULTS)
            if env["STEWARD_BENCH_RENDERER"] == "t4" and group in ("libero", "robocasa"):
                # Preserve the interpreter that the port would use to launch a standalone worker.
                effective = {**os.environ, **env}
                side = effective.get("LB_SIDE_PY") if effective.get("STEWARD_RENDER_SIDECAR") != "0" else None
                env["STEWARD_NPU_TEX_PYTHON"] = (effective.get("STEWARD_NPU_TEX_PYTHON")
                                                  or effective.get("STEWARD_NPU_PYTHON") or side or resolved["PYTHON"])
            argv = ["env", "-C", str(root), *command]
            robotwin_seed = None
            if group == "robotwin":
                seeds = root / "config" / "robotwin" / "clean-50" / task / "seed.txt"
                robotwin_seed = int(seeds.read_text(encoding="utf-8").split()[int(params["key"])])
            configs.append(DriverConfig(
                bench=group, task=task, repo_root=repo, port=args.port,
                out_dir=args.out if training else args.out / f"{group}-{index:02}",
                seed=int(params.get("seed", params.get("key", params.get("init", 0)))),
                body_override=body, port_env=env, port_cmd_template=shlex.join(argv),
                seg_config=args.seg_config or repo / "steward/config/segmentation.toml",
                dsh_template=args.dsh_template, dsh_bin=args.dsh_bin,
                baseline_params=None if training else params, robotwin_seed=robotwin_seed,
            ))
    return configs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-root", type=Path, required=True, help="Installed Steward benchmark catalog and assets")
    parser.add_argument("--out", type=Path, required=True, help="Fresh validation directory or RSI episode directory")
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--port", type=int, default=18660)
    parser.add_argument("--seg-config", type=Path)
    parser.add_argument("--dsh-template", type=Path, default=os.environ.get("DSH_HOME"))
    parser.add_argument("--dsh-bin", default="")
    parser.add_argument("--train-index", type=int, help="Use one v2 LIBERO train index inside a configured RSI run")
    parser.add_argument("--init", type=int, help="LIBERO train initial state")
    parser.add_argument("--renderer", choices=("auto", "cpu", "native", "t2", "t3", "t4", "t5", "t6"),
                        default=os.getenv("STEWARD_BENCH_RENDERER", "auto"),
                        help="Select training or validation renderer. Pin a version for strict comparisons")
    parser.add_argument("--benchmark", choices=tuple(VALIDATION), help="Run only six cases from one benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the selections without running them")
    args = parser.parse_args()
    if (args.train_index is None) != (args.init is None):
        parser.error("--train-index and --init must be supplied together")
    if args.train_index is not None and args.benchmark:
        parser.error("--benchmark applies to validation only")
    if args.renderer in ("t2", "t3", "t4", "t5", "t6") and not os.environ.get("NPU_DEVICE", "").isdecimal():
        parser.error("Set NPU_DEVICE to one physical card for renderer comparisons")
    args.out = args.out.resolve()
    configs = plan(args)
    for cfg in configs:
        print(cfg.bench, cfg.task, cfg.seed, cfg.body_override,
              cfg.port_env.get("STEWARD_RENDER_PIPELINE", cfg.port_env.get("STEWARD_BENCH_RENDERER", "native")))
    if args.dry_run:
        return 0
    if args.train_index is not None:
        cfg = configs[0]
        rc = run_episode(cfg)
        if not rc:
            report = json.loads((cfg.out_dir / "eval.json").read_bytes())
            _check_episode(cfg, args.renderer, report)
        return rc
    if any(os.environ.get(name) for name in ("STEWARD_RSI_BRIDGE_URL", "STEWARD_RSI_MODEL_PATCH")):
        parser.error("Run the fixed validation set outside an existing RSI controller session")
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        parser.error("Set DEEPSEEK_API_KEY before running the validation suite")
    args.out.mkdir(parents=True, exist_ok=False)
    with closing(T4Run()) as session:
        return _validate(args, configs, session)


def _validate(args, configs, session):
    results = []
    for cfg in configs:
        rc = session.episode(cfg, run_episode)
        if rc:
            print(f"Stopped at {cfg.out_dir.name}, inspect {cfg.out_dir / 'driver.json'}")
            return rc
        report = json.loads((cfg.out_dir / "eval.json").read_bytes())
        reason = report.get("endReason")
        if (report.get("infra_error") or type(report.get("success")) is not bool
                or reason not in {"success", "agent_done", "horizon_done", "timeout"}
                or report["success"] != (reason == "success")):
            raise ValueError(f"Invalid verdict in {cfg.out_dir}")
        _check_episode(cfg, args.renderer, report)
        results.append(dict(case=cfg.out_dir.name, task=cfg.task, params=cfg.baseline_params,
                            success=report["success"], reason=reason, renderer=report.get("renderer"),
                            renderer_runtime=report.get("renderer_runtime")))
    passed = sum(row["success"] for row in results)
    summary = dict(passed=passed, total=len(results), split_sha256=SPLIT_SHA256,
                   library_sha256=LIBRARY_SHA256, world_icl=os.environ.get("STEWARD_WORLD_ICL", "shadow"),
                   renderer=args.renderer, adapters="checkout" if "STEWARD_RENDER_REQUESTED" in configs[0].port_env else "installed",
                   episodes=results)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{passed}/{len(results)} ({passed / len(results):.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
