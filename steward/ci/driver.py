"""Run the reviewed validation selector with Steward's external benchmark driver."""

from argparse import Namespace
import json
import os
from pathlib import Path
import shlex
import sys

# This entry point runs only inside the disposable container.
sys.path.insert(0, str(Path(__file__).parent))
import cases


def configuration(group, index, checkout, root):
    from steward import benchmark
    from steward_rsi.bench_driver import DriverConfig

    case = cases.CASES[group][index]
    args = Namespace(bench_root=root, split=case["split"], split_version=case["split_version"])
    root, scenes, _ = benchmark._catalog(args)
    row = benchmark._select(root, scenes, args.split, group, args.split_version)[index]
    overrides = [f"{k}={v}" for k, v in case["params"].items() if k not in row["fixed"]]
    params = benchmark._parameters(row, overrides)
    cases.check_selection(group, index, dict(row, mode="agent", params=params))
    common = dict(
        repo_root=checkout.parent, out_dir=Path("/tmp/results/episode"), port=18660,
        seg_config=checkout / "config/segmentation.toml", dsh_template=Path(os.environ["DSH_HOME"]),
    )
    if group == "steward":
        return DriverConfig(
            **common, bench="steward_bot", task=case["task"], seed=int(params["seed"]),
            extra_port_args=["--controller", "robot-1"],
            port_env=dict(STEWARD_BENCH_ROOT=str(root), STEWARD_BENCH_RENDERER="native",
                          STEWARD_ASSEMBLY_PROFILE="off", MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa"),
        )

    spec = scenes[group]
    body = spec.get("suite_bodies", {}).get(params.get("suite"), spec["body"])
    values = dict(params, root=str(root), python=str(root / spec["python"]), body=body)
    env = {k: v.format_map(values) for k, v in spec.get("env", {}).items()}
    env.update(STEWARD_BODY=body, STEWARD_BENCH_RENDERER="native")
    benchmark._select_camera_size(env, row)
    argv = ["env", "-C", str(root), *(a.format_map(values) for a in spec["port"])]
    if group == "metaworld":
        taxonomy = json.loads((checkout / "src/steward/world/scene_taxonomy.json").read_bytes())
        env["MW_LANG"] = cases.label(taxonomy, case)["description"].strip()
        if not env["MW_LANG"]:
            raise ValueError("Missing MetaWorld instruction")
    elif group == "simplerenv":
        if body != "simplerenv-google-robot":
            raise ValueError("Expected the SimplerEnv Google Robot")
        # Keep the port's stop condition in sync with the submitted episode driver.
        script = "benchmarks/simplerenv/simplerenv_port.py"
        argv[argv.index("adapters/" + script)] = str(checkout / script)
        # The CI simulator supplies its own SAPIEN 2 runtime and Vulkan loader.
        for name in ("LD_PRELOAD", "LD_LIBRARY_PATH", "VK_ICD_FILENAMES", "PYTHONPATH"):
            env.pop(name, None)
        env.update(SX_STEP_COUNT="all", SX_STOP_ON_SUCCESS="1")
    seed_field = {"libero": "init", "robotwin": "key", "robocasa": "seed",
                  "metaworld": "variant", "simplerenv": "idx"}[group]
    # The episode driver formats only the two trailing arguments. Paths can contain literal braces.
    command = shlex.join(argv).replace("{", "{{").replace("}", "}}")
    return DriverConfig(
        **common, bench=group, task=params["key"] if group == "simplerenv" else case["task"],
        seed=int(params[seed_field]), body_override=body, port_env=env,
        port_cmd_template=command + " --port {port} --out {out}",
    )


def score(cfg, result):
    """Require a usable World goal and verify the final SimplerEnv verdict against its counters."""
    if cfg.bench in {"libero", "robocasa", "robotwin"} and result.get("camera_size") != [640, 480]:
        return 1, {}
    if cfg.bench == "steward_bot":
        if result.get("task") != cfg.task or result.get("seed") != cfg.seed:
            return 1, {}
        if result.get("endReason") != "timeout":
            status, total = result.get("status"), result.get("goal_total")
            if (status not in {"passed", "incomplete", "violated"} or type(total) is not int or total <= 0
                    or result.get("worker_rc") != 0 or result.get("success") != (status == "passed")):
                return 1, {}
    code = cases.verdict(result)
    if cfg.bench == "simplerenv":
        metrics = dict(steps=result.get("steps"), sim_steps=result.get("sim_steps"), limit=result.get("horizon_steps"))
        metrics.update({key: result.get(key) for key in cases.SIMPLER_FLAGS})
        if (result.get("stop_on_success") is not True or result.get("official_comparable") is not False
                or not cases.valid_simpler_metrics(metrics, code)
                or type(result.get("max_steps")) is not int or result["max_steps"] != metrics["limit"]):
            return 1, {}
    else:
        metrics = {
            "steps": result.get("steps", result.get("take_action_cnt")),
            "limit": result.get("horizon_steps", result.get("step_lim")),
        }
    return code, metrics


def run(group, index):
    checkout = Path("/tmp/steward")
    sys.path.extend([str(checkout / "src"), str(checkout / "rsi/src")])
    from steward_rsi.bench_driver import run_episode

    cfg = configuration(group, index, checkout, Path("/home/steward-benchmarks"))
    code = run_episode(cfg)
    result = json.loads((cfg.out_dir / "eval.json").read_bytes())
    reason = result["endReason"]
    if code or result.get("infra_error"):
        print("Driver failure:", reason, flush=True)
        for name in ("port.log", "ego.log", "dsh.stderr.log"):
            path = cfg.out_dir / "logs" / name
            if path.is_file():
                print(path.read_bytes()[-1200:].decode(errors="replace"))
        return 1
    verdict, metrics = score(cfg, result)
    print("STEWARD_METRICS " + json.dumps(metrics), flush=True)
    return verdict


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1], int(sys.argv[2])))
