"""Run one benchmark episode using a robot port, Ego and an isolated DSH home.

Built-in Steward scenarios use the batch report from steward.cli up. External
ports own the success verdict. Their eval.json is finalized after shutdown.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

from .bench_score import INFRA_END_REASONS
from .openai_bridge import (CONTROLLER_KEY_ENV, PROXY_PLACEHOLDER_KEY, BridgeConfig, OpenAIBridgeServer,
                            harness_model_patch, install_harness_model_patch)
from .runner import copy_harness, masked_env

INSTRUCTION_MARKER = "操作员任务："
DEFAULT_VLM_BASE_URL = "https://api.deepseek.com/v1"
CONTROLLER_BASE_URL_ENV = "STEWARD_RSI_CONTROLLER_BASE_URL"
_PLACEHOLDER_KEYS = frozenset({"", "ci-placeholder", "EMPTY", "empty", "none", "None", PROXY_PLACEHOLDER_KEY})
_OVERRIDABLE_PORT_FLAGS = frozenset({"--split", "--track"})

# Episode end reasons. Infra reasons invalidate the episode (never scored as a policy failure)
# and make the driver exit nonzero; cancellation exits 130.
END_SUCCESS = "success"
END_HORIZON = "horizon_done"
END_AGENT_DONE = "agent_done"
END_TIMEOUT = "timeout"
END_CANCELLED = "cancelled"
RC_INFRA = 1
RC_CANCELLED = 130
_GOOGLE_EPISODES = {"coke_h": 100, "coke_v": 100, "coke_s": 100, "move_near": 240}
_GOOGLE_STEPS = 80


class DriverCancelled(Exception):
    """Raised inside startup waits when SIGINT/SIGTERM asked the driver to stop."""


@dataclasses.dataclass(frozen=True)
class PortSpec:
    """Declarative launch specification for one benchmark port adapter."""

    script: str
    args: tuple[str, ...]
    default_body: str
    profile_yaml: str = ""
    cwd_rel: str = "steward/benchmarks/robot_ports"
    split_task_flag: str = ""
    mode: str = "port"  # "port" (3-process port->ego->dsh) | "steward_up" (direct steward.cli up --batch-report)
    suite_bodies: tuple[tuple[str, str], ...] = ()


# LIBERO floor-arena suites (matches steward/config/examples/benchmark-scenes.toml suite_bodies).
_LIBERO_SUITE_BODIES: tuple[tuple[str, str], ...] = (
    ("libero_object", "libero-mounted-panda-floor"),
    ("libero_object_lan", "libero-mounted-panda-floor"),
    ("libero_object_swap", "libero-mounted-panda-floor"),
    ("libero_object_object", "libero-mounted-panda-floor"),
    ("libero_object_task", "libero-mounted-panda-floor"),
)


# Strictly declarative adapter registry (selected by --bench adapter ID, never task/seed branching).
PORT_SPECS: dict[str, PortSpec] = {
    "metaworld": PortSpec(
        script="steward/benchmarks/robot_ports/planar_bridge.py",
        args=("metaworld_port", "--task", "{task}", "--variant", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="metaworld-sawyer",
        profile_yaml="steward/embodiments/generated/metaworld-sawyer.yaml",
    ),
    "aloha": PortSpec(
        script="steward/benchmarks/robot_ports/aloha_port.py",
        args=("--task", "{task}", "--seed", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="aloha-viperx",
    ),
    "maniskill3": PortSpec(
        script="steward/benchmarks/robot_ports/planar_bridge.py",
        args=("maniskill3_port", "--env", "{task}", "--robot", "panda", "--seed", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="maniskill3-panda",
        profile_yaml="steward/embodiments/generated/maniskill3-panda.yaml",
    ),
    "maniskill3_fetch": PortSpec(
        script="steward/benchmarks/robot_ports/maniskill3_port.py",
        args=("--env", "{task}", "--robot", "fetch", "--seed", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="maniskill3-fetch",
    ),
    "maniskill3_g1": PortSpec(
        script="steward/benchmarks/robot_ports/maniskill3_port.py",
        args=("--env", "{task}", "--robot", "unitree_g1", "--seed", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="maniskill3-g1",
    ),
    "maniskill2": PortSpec(
        script="steward/benchmarks/robot_ports/planar_bridge.py",
        args=("maniskill2_port", "--env", "{task}", "--seed", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="maniskill2-panda",
        profile_yaml="steward/embodiments/generated/maniskill2-panda.yaml",
    ),
    "maniskill2_mobile": PortSpec(
        script="steward/benchmarks/robot_ports/maniskill2_port.py",
        args=("--env", "{task}", "--robot", "mobile_panda", "--seed", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="maniskill2-mobile-panda",
    ),
    "robotwin": PortSpec(
        script="steward/benchmarks/robot_ports/robotwin_port.py",
        args=("--task", "{task}", "--key", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="robotwin-aloha-agilex",
    ),
    "robocasa": PortSpec(
        script="steward/benchmarks/robocasa/robocasa_port.py",
        args=("--task", "{task}", "--robot", "panda_omron", "--split", "target", "--seed", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="robocasa-panda-omron",
        cwd_rel="steward/benchmarks/robocasa",
    ),
    "robocasa_gr1": PortSpec(
        script="steward/benchmarks/robocasa/robocasa_port.py",
        args=("--task", "{task}", "--robot", "gr1", "--split", "target", "--seed", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="robocasa-gr1",
        cwd_rel="steward/benchmarks/robocasa",
    ),
    "simplerenv": PortSpec(
        script="steward/benchmarks/simplerenv/simplerenv_port.py",
        args=("--key", "{task}", "--idx", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="simplerenv-google-robot",
        cwd_rel="steward/benchmarks/simplerenv",
    ),
    "simplerenv_widowx": PortSpec(
        script="steward/benchmarks/simplerenv/simplerenv_port.py",
        args=("--robot", "widowx", "--key", "{task}", "--idx", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="simplerenv-widowx",
        cwd_rel="steward/benchmarks/simplerenv",
    ),
    "libero": PortSpec(
        script="steward/benchmarks/robot_ports/planar_bridge.py",
        args=("libero_port", "--suite", "{task}", "--init", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="libero-mounted-panda",
        profile_yaml="steward/embodiments/generated/{body}.yaml",
        split_task_flag="--task-id",
        suite_bodies=_LIBERO_SUITE_BODIES,
    ),
    "libero_plus": PortSpec(
        script="steward/benchmarks/robot_ports/planar_bridge.py",
        args=("libero_plus_port", "--suite", "{task}", "--init", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="libero-mounted-panda",
        profile_yaml="steward/embodiments/generated/{body}.yaml",
        split_task_flag="--task-id",
        suite_bodies=_LIBERO_SUITE_BODIES,
    ),
    "libero_pro": PortSpec(
        script="steward/benchmarks/robot_ports/planar_bridge.py",
        args=("libero_pro_port", "--suite", "{task}", "--init", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="libero-mounted-panda",
        profile_yaml="steward/embodiments/generated/{body}.yaml",
        split_task_flag="--task-id",
        suite_bodies=_LIBERO_SUITE_BODIES,
    ),
    "calvin": PortSpec(
        script="steward/benchmarks/robot_ports/planar_bridge.py",
        args=("calvin_port", "--job", "{task}", "--port", "{port}", "--out", "{out}"),
        default_body="calvin-panda",
        profile_yaml="steward/embodiments/generated/calvin-panda.yaml",
    ),
    "vlabench": PortSpec(
        script="steward/benchmarks/robot_ports/planar_bridge.py",
        args=("vlabench_port", "--task", "{task}", "--episode", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="vlabench-franka",
        profile_yaml="steward/embodiments/generated/vlabench-franka.yaml",
    ),
    "molmospaces": PortSpec(
        script="steward/benchmarks/robot_ports/molmospaces_port.py",
        args=("--episode", "{seed}", "--port", "{port}", "--out", "{out}"),
        default_body="molmospaces-rby1m",
    ),
    "steward_bot": PortSpec(
        script="",
        args=(),
        default_body="steward-bot",
        cwd_rel="steward",
        mode="steward_up",
    ),
}


@dataclasses.dataclass
class DriverConfig:
    bench: str
    task: str
    seed: int
    out_dir: Path
    port: int
    repo_root: Path
    port_python: str = ""
    steward_python: str = ""
    dsh_bin: str = ""
    dsh_template: Path | None = None
    seg_config: Path | None = None
    ego_engine: str = "universal"
    body_override: str = ""
    instruction: str = ""
    port_cmd_template: str = ""
    extra_port_args: list[str] = dataclasses.field(default_factory=list)
    port_env: dict[str, str] = dataclasses.field(default_factory=dict)
    wall_s: float = 1800.0
    startup_timeout_s: float = 240.0
    stop_on_success: bool = True
    model_patch: Path | None = None
    baseline_params: dict[str, str] | None = None
    robotwin_seed: int | None = None
    t4_fd: int | None = None

    def __post_init__(self) -> None:
        if self._google_80 and (type(self.seed) is not int or not 0 <= self.seed < _GOOGLE_EPISODES.get(self.task, 0)):
            raise ValueError("Expected a SimplerEnv Google Robot key and a valid zero-based idx")
        if self._google_80:
            mode = self.port_env.get("SX_STOP_ON_SUCCESS", "0")
            if mode not in ("0", "1") or (mode == "1" and not self.stop_on_success):
                raise ValueError("Invalid SimplerEnv stop-on-success configuration")
        if not all(math.isfinite(t) and t > 0 for t in (self.wall_s, self.startup_timeout_s)):
            raise ValueError("wall and startup timeouts must be finite and positive")
        offset = 2 if self.bench == "steward_bot" and not self.port_cmd_template else 1
        if not 1 <= self.port <= 65535 - offset:
            raise ValueError(f"base port must leave {offset} adjacent port(s) available")
        if self.seg_config is not None and not self.seg_config.is_file():
            raise FileNotFoundError(self.seg_config)
        if self.model_patch is not None and not self.model_patch.is_file():
            raise FileNotFoundError(self.model_patch)

    @property
    def _google_80(self) -> bool:
        """Only an explicit Google Robot body uses the validated 80-step SimplerEnv grid."""
        return (self.bench == "simplerenv" and self.body_override == "simplerenv-google-robot"
                and (self.baseline_params is None or set(self.baseline_params) == {"key", "idx"}))


def resolve_repo_root(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "steward" / "benchmarks").is_dir():
            return parent
    return Path.cwd().resolve()


def _merge_port_args(default_args: list[str], extra_args: list[str]) -> list[str]:
    """Append ``extra_args`` while replacing any overridable default flag (e.g. ``--split``)."""
    overridden: set[str] = set()
    for arg in extra_args:
        flag = arg.split("=", 1)[0]
        if flag in _OVERRIDABLE_PORT_FLAGS:
            overridden.add(flag)
    if not overridden:
        return [*default_args, *extra_args]
    filtered: list[str] = []
    i = 0
    while i < len(default_args):
        token = default_args[i]
        flag = token.split("=", 1)[0]
        if flag in overridden:
            i += 1 if "=" in token else 2
            continue
        filtered.append(token)
        i += 1
    return [*filtered, *extra_args]


def _simpler_settings(cfg: DriverConfig) -> dict:
    """Read public simulator settings from the same checkout as the robot port."""
    name = {"simplerenv": "simplerenv_google_robot", "simplerenv_widowx": "simplerenv_widowx"}.get(cfg.bench)
    if not name:
        return {}
    path = cfg.repo_root / "steward/src/steward/ego/specs/simulators" / f"{name}.json"
    return json.loads(path.read_bytes()) if path.is_file() else {}


def build_port_command(cfg: DriverConfig) -> tuple[list[str], Path, dict[str, str], str]:
    """Return ``(argv, cwd, extra_env, default_body)`` for the benchmark robot port process."""
    settings = _simpler_settings(cfg) if not cfg.port_cmd_template else {}
    launch = settings.get("launch", {})
    port_py = cfg.port_python or (os.environ.get(launch["python_env_var"]) if launch else None) or sys.executable
    if launch:
        task = launch["tasks"].get(cfg.task)
        if task is None or type(cfg.seed) is not int or not 0 <= cfg.seed < task["episodes"]:
            raise ValueError(f"Invalid {cfg.bench} task or idx: {cfg.task!r}, {cfg.seed!r}")
    fmt = {
        "python": port_py,
        "bench": cfg.bench,
        "task": cfg.task,
        "seed": cfg.seed,
        "port": cfg.port,
        "out": str(cfg.out_dir),
        "repo_root": str(cfg.repo_root),
    }
    if cfg.port_cmd_template:
        argv = [arg.format(**fmt) for arg in shlex.split(cfg.port_cmd_template)]
        if not argv:
            raise ValueError("--port-cmd must contain an executable")
        return argv, cfg.repo_root, dict(cfg.port_env), cfg.body_override or ""

    spec = PORT_SPECS.get(cfg.bench)
    if spec is None:
        known = ", ".join(sorted(PORT_SPECS))
        raise ValueError(f"unknown --bench {cfg.bench!r} (known: {known}; or pass --port-cmd)")

    script_path = cfg.repo_root / spec.script
    split_args: list[str] = []
    if spec.split_task_flag and ":" in cfg.task:
        task_head, task_tail = cfg.task.split(":", 1)
        fmt["task"] = task_head
        split_args = [spec.split_task_flag, task_tail]
    suite_body = dict(spec.suite_bodies).get(str(fmt["task"]), spec.default_body)
    body = cfg.body_override or suite_body
    base_args = [a.format(**fmt) for a in spec.args]
    merged_args = _merge_port_args(base_args, [*split_args, *cfg.extra_port_args])
    argv = [port_py, str(script_path), *merged_args]
    cwd = cfg.repo_root / spec.cwd_rel
    extra_env = dict(cfg.port_env)
    if launch:
        if body != spec.default_body:
            raise ValueError(f"{cfg.bench} expects {spec.default_body}, got {body}")
        for key, value in launch["env"].items():
            extra_env.setdefault(key, value)
        extra_env.setdefault("STEWARD_BODY", body)
        extra_env.setdefault("STEWARD_BENCH_RENDERER", launch["default_renderer"])
    if spec.profile_yaml:
        profile_rel = spec.profile_yaml.format(body=body)
        extra_env.setdefault("STEWARD_BODY", body)
        extra_env.setdefault("STEWARD_PROFILE_PATH", str(cfg.repo_root / profile_rel))
    return argv, cwd, extra_env, body


def build_ego_command(cfg: DriverConfig, *, body: str, robot_url: str, ego_port: int) -> list[str]:
    """Build the ``python -m steward.cli ego`` command targeting ``robot_url``."""
    steward_py = cfg.steward_python or sys.executable
    cmd = [
        steward_py, "-m", "steward.cli",
        "--root", str(cfg.out_dir / "steward_root"),
        "ego",
        "--body", body,
        "--robot-url", robot_url,
        "--api-port", str(ego_port),
        "--out-dir", str(cfg.out_dir / "ego_obs"),
    ]
    seg = cfg.seg_config
    if seg is None:
        env_seg = os.environ.get("STEWARD_SEGMENTATION_CONFIG", "").strip()
        if env_seg:
            seg = Path(env_seg)
    if seg is not None and seg.is_file():
        cmd += ["--segmentation-config", str(seg)]
    return cmd


def _agentic_dir() -> Path:
    """The experiment and official runner use the same versioned tool and prompt files."""
    return Path(__file__).resolve().parents[3] / "experiments" / "agentic"


def ego_runtime_patch(ego_url: str, owner: str = "operator", timeout_ms: int | None = None,
                      *, engine: str = "universal") -> str:
    """Bind the episode owner and use the same native tool set as R24."""
    tools = ""
    if engine == "universal":
        tools = runpy.run_path(str(_agentic_dir() / "lite_policy.py"))["tool_overlay"]()
    if timeout_ms is None:
        raw_t = os.environ.get("STEWARD_EGO_CLIENT_TIMEOUT_MS", "").strip()
        if raw_t:
            try:
                parsed = int(raw_t)
                if parsed >= 1000:
                    timeout_ms = parsed
            except ValueError:
                pass
    if timeout_ms is None and engine == "universal":
        timeout_ms = 220_000
    extra = f"    timeoutMs: {int(timeout_ms)}\n" if timeout_ms is not None else ""
    return (
        "- id: steward-ego-runtime\n"
        "  config:\n"
        f"    endpoint: {json.dumps(ego_url)}\n"
        f"    owner: {owner}\n"
        f"{extra}{tools}"
    )


def resolve_dsh_bin(cfg: DriverConfig) -> str:
    if cfg.dsh_bin:
        return cfg.dsh_bin
    for candidate in (
        cfg.repo_root / "steward" / "dsh" / "node_modules" / ".bin" / "dsh",
        cfg.repo_root / "steward" / "dsh" / "bin" / "dsh",
    ):
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("dsh")
    if found:
        return found
    raise FileNotFoundError("dsh binary not found; build steward/dsh or pass --dsh-bin")


def _http_json(method: str, url: str, body: dict | None = None, timeout_s: float = 5.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - loopback port
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _wait_http(url: str, proc: subprocess.Popen, timeout_s: float, label: str,
               should_stop: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Poll ``url`` until it answers, ``proc`` exits, the startup timeout passes or a stop is requested.

    Raises :class:`DriverCancelled` as soon as ``should_stop()`` is true, so a cancelled driver
    reaches its ``finally`` cleanup well before the outer runner's SIGKILL grace expires.
    """
    deadline = time.monotonic() + timeout_s
    last_err = "no response"
    while time.monotonic() < deadline:
        if should_stop is not None and should_stop():
            raise DriverCancelled(f"stop requested while waiting for {label}")
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"{label} exited early with rc={rc}")
        try:
            response = _http_json("GET", url, timeout_s=min(3.0, max(0.05, deadline - time.monotonic())))
            if not isinstance(response, dict):
                raise ValueError(f"{label} did not return a JSON object")
            return response
        except (OSError, ValueError) as exc:
            last_err = str(exc)
            time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
    if should_stop is not None and should_stop():
        raise DriverCancelled(f"stop requested while waiting for {label}")
    raise TimeoutError(f"{label} did not become ready at {url} within {timeout_s:.0f}s ({last_err})")


def _read_eval_json(out_dir: Path) -> dict[str, Any]:
    ev_path = out_dir / "eval.json"
    if not ev_path.is_file():
        return {}
    try:
        obj = json.loads(ev_path.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def _google_report(cfg: DriverConfig, report: dict[str, Any],
                   phase: Literal["initial", "running", "final"]) -> dict[str, Any]:
    """Check the Google Robot episode, including the configured scoring rule and renderer."""
    env = cfg.port_env
    selection = (env.get("STEWARD_BENCH_RENDERER"), env.get("STEWARD_RENDER_PIPELINE"),
                 env.get("STEWARD_RENDER_REQUESTED"))
    t3 = selection == ("tex_lit", "t3", "t3")
    if t3:
        card = env.get("NPU_DEVICE")
        runtime = report.get("renderer_runtime")
        if (not isinstance(card, str) or not card.isascii() or not card.isdecimal()
                or env.get("STEWARD_RENDER_FALLBACK") or env.get("STEWARD_RENDER_FAILURE")
                or not isinstance(runtime, dict) or runtime.get("ready") is not True
                or runtime.get("fallback") is not False or runtime.get("device") != "npu:0"
                or runtime.get("physical_card") != card or runtime.get("mode") != "tex_lit"
                or runtime.get("camera") != "overhead_camera" or runtime.get("resolution") != [512, 640]
                or any(type(d) is not int for d in runtime["resolution"])
                or type(runtime.get("captures")) is not int or runtime["captures"] < 1):
            raise ValueError(f"Unverified SimplerEnv T3 renderer in {phase} report")
    elif "t3" in selection or "tex_lit" in selection:
        raise ValueError("Incomplete SimplerEnv T3 renderer selection")
    early = env.get("SX_STOP_ON_SUCCESS") == "1"
    if report.get("stop_on_success", False) is not early:
        raise ValueError(f"Unexpected SimplerEnv stop_on_success in {phase} report")
    expected = dict(key=cfg.task, idx=cfg.seed, body=cfg.body_override, robot="google_robot_static",
                    env_name=("MoveNearGoogleBakedTexInScene-v0" if cfg.task == "move_near"
                              else "GraspSingleOpenedCokeCanInScene-v0"),
                    control_hz=3, max_steps=_GOOGLE_STEPS, renderer="tex_lit" if t3 else "native",
                    step_count="all", official_comparable=not (t3 or early))
    for key, value in expected.items():
        if type(report.get(key)) is not type(value) or report[key] != value:
            raise ValueError(f"Unexpected SimplerEnv {key} in {phase} report")
    steps, final = report.get("steps"), report.get("final")
    if (report.get("infra_error") or type(steps) is not int or not 0 <= steps <= _GOOGLE_STEPS
            or type(report.get("sim_steps")) is not int or report["sim_steps"] != steps
            or type(final) is not bool or (steps == _GOOGLE_STEPS and not final)):
        raise ValueError(f"Invalid SimplerEnv steps or final flag in {phase} report")
    if phase == "initial" and (steps or final or not isinstance(report.get("lang"), str) or not report["lang"].strip()):
        raise ValueError("Expected a fresh SimplerEnv Google Robot episode with an instruction")
    if ((phase == "final" and not final) or (final and type(report.get("success")) is not bool)
            or (not final and "success" in report)):
        raise ValueError(f"Missing or unexpected SimplerEnv verdict in {phase} report")
    at_limit = steps == _GOOGLE_STEPS
    adapted = dict(report, horizon_steps=_GOOGLE_STEPS, done=at_limit)
    if final:
        passed = report["success"] and (at_limit or (early and steps > 0))
        adapted.update(port_snapshot=report["success"], end_at_80=at_limit, success=passed)
    return adapted


def build_robot_prompt(cfg: DriverConfig, ego_url: str, instruction: str) -> str:
    """Use the promoted Explorer instructions for measured ports and the body brief elsewhere."""
    if cfg.ego_engine == "universal" and cfg.bench in {
        "libero", "libero_plus", "libero_pro", "robotwin", "robocasa", "robodojo", "simplerenv", "simplerenv_widowx",
    }:
        root = _agentic_dir()
        policy = runpy.run_path(str(root / "lite_policy.py"))
        template = (root / "universal" / "prompt.txt").read_text(encoding="utf-8")
        hints = _simpler_settings(cfg).get("vlm_prompt_hints", [])
        if hints:
            template = template.rstrip() + "\n" + "\n".join(hints) + "\n"
        return policy["render"](instruction, template, "", bidirectional=True, wall_s=cfg.wall_s)
    steward_py = cfg.steward_python or sys.executable
    helper = (
        "import sys; "
        "from steward.ego.identity import EgoIdentity; "
        "from steward.world.chat import robot_brief; "
        "ident = EgoIdentity.read(sys.argv[1]); "
        "sys.stdout.write(robot_brief(ident))"
    )
    env = dict(os.environ)
    src_dir = str(cfg.repo_root / "steward" / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    try:
        proc = subprocess.run(
            [steward_py, "-c", helper, ego_url],
            capture_output=True, text=True, timeout=20, env=env, check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            prefix = proc.stdout
            if INSTRUCTION_MARKER not in prefix:
                prefix = prefix.rstrip() + "\n\n" + INSTRUCTION_MARKER
            return prefix + instruction
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Using the generic robot brief: {exc}", file=sys.stderr)
    return (
        "你是当前连接的机器人。先用 ego_state 了解场景，动作先用 ego_predict 检查，再用 skill_run 执行，完成后核实结果。\n\n"
        f"{INSTRUCTION_MARKER}{instruction}"
    )


def build_steward_up_command(cfg: DriverConfig, *, dsh_home: Path, report_path: Path) -> list[str]:
    """Build the ``python -m steward.cli up --batch-report`` command for built-in Steward scenes."""
    steward_py = cfg.steward_python or cfg.port_python or sys.executable
    cmd = [
        steward_py, "-m", "steward.cli",
        "--root", str(cfg.out_dir / "data"),
        "up",
        "--scenario", cfg.task,
        "--phase", "phase1-sam",
        "--seed", str(cfg.seed),
        "--wca-port", str(cfg.port),
        "--robot-port", str(cfg.port + 1),
        "--api-port", str(cfg.port + 2),
        "--world-harness", "",
        "--robot-harness", str(dsh_home),
        "--no-pause-on-perception-fault",
        "--batch-report", str(report_path),
    ]
    seg = cfg.seg_config
    if seg is None:
        env_seg = os.environ.get("STEWARD_SEGMENTATION_CONFIG", "").strip()
        if env_seg:
            seg = Path(env_seg)
    if seg is not None and seg.is_file():
        cmd += ["--segmentation-config", str(seg)]
    cmd += list(cfg.extra_port_args)
    return cmd


def _resolve_model_patch(cfg: DriverConfig) -> Path | None:
    model_patch_path = cfg.model_patch
    if model_patch_path is None:
        raw_mp = os.environ.get("STEWARD_RSI_MODEL_PATCH", "").strip()
        if raw_mp:
            model_patch_path = Path(raw_mp)
    if model_patch_path is not None and not model_patch_path.is_file():
        raise FileNotFoundError(model_patch_path)
    return model_patch_path


def _prepare_dsh_home(cfg: DriverConfig) -> Path:
    dsh_template = cfg.dsh_template or (cfg.repo_root / "steward" / "var" / "dsh" / "robot-1")
    dsh_home = cfg.out_dir / "dsh_home"
    copy_harness(dsh_template, dsh_home)

    model_patch_path = _resolve_model_patch(cfg)
    if model_patch_path is not None:
        install_harness_model_patch(dsh_home, model_patch_path.read_text(encoding="utf-8"))
    return dsh_home


def _dsh_child_env(base_env: Mapping[str, str], *, dsh_home: Path, proxy_active: bool) -> dict[str, str]:
    """Build the environment for ``dsh``, scrubbing real upstream keys when the RSI proxy is active."""
    d_env = dict(base_env)
    d_env["DSH_HOME"] = str(dsh_home)
    if proxy_active or (d_env.get("STEWARD_RSI_BRIDGE_URL") or "").strip():
        d_env.pop("STEWARD_VLM_API_KEY", None)
        d_env.pop("DEEPSEEK_API_KEY", None)
    return d_env


class _ManagedGroup:
    """Process group pinned by an un-reaped anchor child until teardown finishes.

    ``anchor`` creates ``pgid = anchor.pid`` (``process_group=0``) and blocks on its private stdin
    pipe without ever being polled or reaped during the episode. Because the kernel cannot recycle
    a PGID while its anchor leader remains un-reaped, :meth:`cleanup` can safely ``os.killpg``
    surviving renderer/worker descendants even after ``proc`` exited and was reaped by
    ``proc.poll()``, and once ``anchor`` is finally reaped ``closed`` forbids any further signal.
    """

    def __init__(self) -> None:
        cat_bin = shutil.which("cat") or "/bin/cat"
        self.anchor = subprocess.Popen(
            [cat_bin],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            process_group=0,
        )
        self.pgid = self.anchor.pid
        self.proc: subprocess.Popen | None = None
        self.closed = False

    def spawn(self, *args: Any, **kwargs: Any) -> subprocess.Popen:
        kwargs.pop("start_new_session", None)
        kwargs["process_group"] = self.pgid
        try:
            self.proc = subprocess.Popen(*args, **kwargs)
        except BaseException:
            self.cleanup(grace_s=1.0)
            raise
        return self.proc

    def cleanup(self, *, grace_s: float = 10.0) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            proc_was_running = self.proc is not None and self.proc.poll() is None
            try:
                os.killpg(self.pgid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            if proc_was_running and self.proc is not None:
                try:
                    self.proc.wait(timeout=grace_s)
                except subprocess.TimeoutExpired:
                    pass
            elif self.proc is not None:
                time.sleep(min(0.2, max(0.05, grace_s)))
            # self.anchor is still un-reaped, so self.pgid is guaranteed to belong only to us.
            try:
                os.killpg(self.pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            if self.proc is not None and self.proc.poll() is None:
                self.proc.wait()
        finally:
            if self.anchor.stdin is not None:
                try:
                    self.anchor.stdin.close()
                except OSError:
                    pass
            try:
                self.anchor.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    self.anchor.kill()
                except OSError:
                    pass
                self.anchor.wait()


def _real_key(value: str | None) -> str:
    v = (value or "").strip()
    return "" if v in _PLACEHOLDER_KEYS else v


def resolve_vlm_env(env: dict[str, str]) -> dict[str, str]:
    """Ensure ``VlmGrounder`` receives a real API key and upstream base URL (in place).

    - ``STEWARD_VLM_API_KEY``: kept when it is a real key; otherwise the first real key of
      ``DEEPSEEK_API_KEY`` / ``OPENAI_API_KEY`` (the RSI proxy placeholder and ``EMPTY`` never count).
    - ``STEWARD_VLM_BASE_URL``: kept when set; otherwise, when a key is available, the real
      controller upstream (``STEWARD_RSI_CONTROLLER_BASE_URL``), a non-proxy ``OPENAI_BASE_URL``,
      or ``https://api.deepseek.com/v1``.
    """
    key = _real_key(env.get("STEWARD_VLM_API_KEY"))
    if not key:
        for name in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
            key = _real_key(env.get(name))
            if key:
                break
    if key:
        env["STEWARD_VLM_API_KEY"] = key
    else:
        env.pop("STEWARD_VLM_API_KEY", None)
    if not (env.get("STEWARD_VLM_BASE_URL") or "").strip() and key:
        base = (env.get(CONTROLLER_BASE_URL_ENV) or "").strip()
        if not base:
            openai_base = (env.get("OPENAI_BASE_URL") or "").strip()
            bridge = (env.get("STEWARD_RSI_BRIDGE_URL") or "").strip()
            if openai_base and openai_base != bridge:
                base = openai_base
        env["STEWARD_VLM_BASE_URL"] = base or DEFAULT_VLM_BASE_URL
    return env


def _base_child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("PYTHONHASHSEED", "0")
    if extra:
        env.update(extra)
    env.setdefault("STEWARD_EGO_HTTP_BUDGET_S", "11.5")
    return resolve_vlm_env(env)


def dry_run_plan(cfg: DriverConfig) -> dict[str, Any]:
    """Return a JSON-serializable execution plan without starting any subprocess."""
    spec = PORT_SPECS.get(cfg.bench)
    if spec is not None and spec.mode == "steward_up" and not cfg.port_cmd_template:
        dsh_home = cfg.out_dir / "dsh_home"
        report_path = cfg.out_dir / "steward_report.json"
        up_cmd = build_steward_up_command(cfg, dsh_home=dsh_home, report_path=report_path)
        return {
            "mode": "steward_up",
            "bench": cfg.bench,
            "task": cfg.task,
            "seed": cfg.seed,
            "outDir": str(cfg.out_dir),
            "wcaPort": cfg.port,
            "robotPort": cfg.port + 1,
            "apiPort": cfg.port + 2,
            "stewardUpCmd": up_cmd,
            "reportPath": str(report_path),
            "portEnv": masked_env(dict(cfg.port_env)),
            "egoEngine": cfg.ego_engine,
            "wallS": cfg.wall_s,
        }
    port_argv, port_cwd, port_env, default_body = build_port_command(cfg)
    ego_port = cfg.port + 1
    robot_url = f"http://127.0.0.1:{cfg.port}"
    ego_url = f"http://127.0.0.1:{ego_port}"
    ego_argv = build_ego_command(cfg, body=default_body or "auto", robot_url=robot_url, ego_port=ego_port)
    return {
        "mode": "port",
        "bench": cfg.bench,
        "task": cfg.task,
        "seed": cfg.seed,
        "outDir": str(cfg.out_dir),
        "portUrl": robot_url,
        "egoUrl": ego_url,
        "portCmd": port_argv,
        "portCwd": str(port_cwd),
        "portEnv": masked_env(port_env),
        "egoCmd": ego_argv,
        "egoEngine": cfg.ego_engine,
        "wallS": cfg.wall_s,
    }


def _write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _publish_clock(path: Path, ev: dict, seconds: float) -> None:
    """Pass only the public step and time budgets to Ego. Keep the verdict in the driver."""
    steps = ev.get("steps", ev.get("take_action_cnt"))
    limit = ev.get("horizon_steps", ev.get("step_lim"))
    if type(steps) is int and type(limit) is int and 0 <= steps <= limit and limit > 0:
        _write_json_atomic(path, {"physicsSteps": steps, "horizonSteps": limit,
                                  "remainingSeconds": max(0, int(seconds))})


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _install_stop_handlers() -> tuple[Callable[[], bool], Callable[[], None]]:
    """Route SIGINT/SIGTERM to a flag; return ``(stop_requested, restore)``."""
    state = {"stop": False}

    def _on_sig(_signum, _frame):
        state["stop"] = True

    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    def _restore() -> None:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)

    return (lambda: state["stop"]), _restore


def _steward_up_outcome(report: dict[str, Any] | None, worker_rc: int | None,
                        stop_reason: str | None) -> dict[str, Any]:
    """Apply the batch status rules to one Steward worker."""
    if report is None:
        outcome: dict[str, Any] = {"status": "error", "error": "no usable episode report; see logs/steward_up.log"}
    else:
        outcome = dict(report)
        outcome.setdefault("status", "error")
    if worker_rc and outcome.get("status") != "error":
        outcome.update(status="error", error="worker exited during the episode or cleanup; see logs/steward_up.log")
    if stop_reason:
        outcome["status"] = stop_reason
    return outcome


def _run_steward_up_episode(cfg: DriverConfig) -> int:
    """Run a built-in Steward scenario via ``steward.cli up --batch-report`` and normalize ``eval.json``.

    Status rules match ``steward batch``: ``success`` only when the
    worker's own report says ``passed``, the worker exited cleanly, and the driver neither timed
    out nor was cancelled. A missing report or a crashed worker is an infra error: ``eval.json``
    then carries ``infra_error`` and no ``success`` field (so it is never scored), and the driver
    exits nonzero.
    """
    t0 = time.monotonic()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = cfg.out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    report_path = cfg.out_dir / "steward_report.json"
    stop_flag = report_path.with_name("stop")
    eval_path = cfg.out_dir / "eval.json"
    for stale in (stop_flag, report_path, eval_path):
        _unlink_quiet(stale)

    stop_requested, restore_signals = _install_stop_handlers()
    up_group: _ManagedGroup | None = None
    proc: subprocess.Popen | None = None
    stop_reason: str | None = None
    driver_error = ""
    try:
        dsh_home = _prepare_dsh_home(cfg)
        up_argv = build_steward_up_command(cfg, dsh_home=dsh_home, report_path=report_path)
        env = _base_child_env(cfg.port_env)
        env["STEWARD_EGO_ENGINE"] = cfg.ego_engine
        env["STEWARD_RENDER_FAILURE_FILE"] = str(cfg.out_dir.resolve() / "renderer-failure.txt")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        src_dir = str(cfg.repo_root / "steward" / "src")
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
        cwd = cfg.repo_root / "steward"
        if not cwd.is_dir():
            cwd = cfg.repo_root
        up_group = _ManagedGroup()
        with (logs_dir / "steward_up.log").open("w", encoding="utf-8") as ulog:
            proc = up_group.spawn(
                up_argv, cwd=cwd, env=env,
                stdin=subprocess.DEVNULL, stdout=ulog, stderr=subprocess.STDOUT,
            )
        deadline = t0 + cfg.wall_s
        grace_deadline: float | None = None
        while proc.poll() is None:
            now = time.monotonic()
            if stop_reason is None and (stop_requested() or now >= deadline):
                stop_reason = END_CANCELLED if stop_requested() else END_TIMEOUT
                stop_flag.touch()
                grace_deadline = now + 25.0
            if grace_deadline is not None and now >= grace_deadline:
                break
            time.sleep(0.25)
    except (OSError, RuntimeError, ValueError) as exc:
        driver_error = f"{type(exc).__name__}: {exc}"
    finally:
        if up_group is not None:
            up_group.cleanup(grace_s=10.0)
        restore_signals()

    worker_rc = proc.returncode if proc is not None else None
    report: dict[str, Any] | None = None
    if report_path.is_file():
        try:
            loaded = json.loads(report_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, dict):
                report = loaded
        except (OSError, ValueError):
            report = None
    outcome = _steward_up_outcome(report, worker_rc, stop_reason)
    status = str(outcome.get("status") or "error")
    goal = outcome.get("goal") if isinstance(outcome.get("goal"), dict) else {}

    if driver_error:
        end_reason = "driver_error"
    elif stop_reason:
        end_reason = stop_reason
    elif status == "passed":
        end_reason = END_SUCCESS
    elif report is None:
        end_reason = "missing_report"
    elif status == "error":
        end_reason = "worker_error"
    else:
        end_reason = END_AGENT_DONE
    infra = end_reason in INFRA_END_REASONS

    requested = cfg.port_env.get("STEWARD_BENCH_RENDERER", os.getenv("STEWARD_BENCH_RENDERER", "auto"))
    effective = cfg.port_env.get("STEWARD_RENDER_BACKEND") or os.getenv("STEWARD_RENDER_BACKEND") or requested
    if effective == "auto":
        effective = "t4" if cfg.port_env.get("NPU_DEVICE", os.getenv("NPU_DEVICE", "")).isdecimal() else "native"
    if effective == "mujoco":
        effective = "native"
    failure = cfg.out_dir / "renderer-failure.txt"
    eval_obj: dict[str, Any] = {
        "benchmark": cfg.bench,
        "task": cfg.task,
        "seed": cfg.seed,
        "renderer_requested": cfg.port_env.get("STEWARD_RENDER_REQUESTED", requested),
        "renderer_pipeline": cfg.port_env.get("STEWARD_RENDER_PIPELINE", effective),
        "renderer": "mixed" if failure.exists() else effective,
        "status": status,
        "goal_satisfied": goal.get("satisfied"),
        "goal_total": goal.get("total"),
        "sim_time_s": outcome.get("simTimeS"),
        "worker_rc": worker_rc,
        "endReason": end_reason,
    }
    if infra:
        eval_obj["infra_error"] = True
        eval_obj["error"] = driver_error or str(outcome.get("error") or end_reason)
    else:
        success = status == "passed" and not worker_rc and stop_reason is None
        eval_obj["success"] = success
        eval_obj["official_comparable"] = eval_obj["renderer"] in ("native", "cpu")
        if not success:
            eval_obj["failure_reason"] = status
    _write_json_atomic(eval_path, eval_obj)
    if end_reason == END_CANCELLED:
        return RC_CANCELLED
    if infra:
        return RC_INFRA
    return 0


def _classify_port_end(*, stopped: bool, timed_out: bool, ev: dict[str, Any],
                       dsh_rc: int | None, port_rc: int | None, ego_rc: int | None,
                       strict_endpoint: bool = False) -> str | None:
    """Return the end reason for the current loop iteration, or ``None`` to keep waiting."""
    if stopped:
        return END_CANCELLED
    if ev.get("infra_error"):
        return "worker_error"
    if strict_endpoint:
        # A simultaneous deadline or worker failure takes precedence over a fixed-step verdict.
        if port_rc not in (None, 0):
            return "port_crash"
        if ego_rc is not None:
            return "ego_crash"
        if dsh_rc not in (None, 0):
            return "dsh_crash"
        if timed_out:
            return END_TIMEOUT
    if ev.get("success") is True:
        return END_SUCCESS
    steps = ev.get("steps", ev.get("take_action_cnt"))
    limit = ev.get("horizon_steps", ev.get("step_lim"))
    at_limit = isinstance(steps, int) and isinstance(limit, int) and 0 < limit <= steps
    if port_rc is not None and port_rc != 0:
        return "port_crash"
    if ev.get("done") is True or at_limit:
        return END_HORIZON
    if port_rc is not None:
        return "port_crash"
    if ego_rc is not None:
        return "ego_crash"
    if dsh_rc is not None:
        return END_AGENT_DONE if dsh_rc == 0 else "dsh_crash"
    if timed_out:
        return END_TIMEOUT
    return None


def run_episode(cfg: DriverConfig) -> int:
    """Execute one complete benchmark episode (port -> ego -> dsh, or steward_up) with cleanup.

    Exit codes: ``0`` for a scored episode (success, horizon, agent finished, or timeout),
    ``130`` when cancelled, ``1`` for infra failures (startup failure, or the port / ego / dsh
    process dying mid-episode). Infra failures also mark ``eval.json`` with ``infra_error`` and
    ``endReason`` so an ``eval.json`` the port wrote at init is never scored as a policy failure.
    """
    for name in ("dsh_home", "ego_obs", "eval.json", "driver.json", "steward_report.json", "stop"):
        if (cfg.out_dir / name).exists():
            raise FileExistsError(f"{cfg.out_dir} contains {name}. Choose a fresh --out directory.")
    if os.name != "posix":
        raise ValueError("bench-driver execution requires POSIX process groups. Use --dry-run to inspect a plan.")
    spec = PORT_SPECS.get(cfg.bench)
    if spec is not None and spec.mode == "steward_up" and not cfg.port_cmd_template:
        return _run_steward_up_episode(cfg)
    return _run_port_episode(cfg)


def _episode_memory(cfg: DriverConfig, instruction: str, env: dict[str, str]) -> tuple[str, int | None, tuple[str, ...]]:
    """Retrieve after port initialization unless an enclosing RSI run already owns injection."""
    from types import SimpleNamespace

    from .bench_runner import BenchmarkEpisodePlan, prepare_world_icl
    from .config import BUNDLED_LIBRARY, WorldIclConfig
    from .world_icl.library import WorkflowLibraryStore

    enabled = env.get("STEWARD_WORLD_ICL", "").strip().lower() not in ("0", "false", "off")
    if cfg.baseline_params is None:
        if cfg.ego_engine != "universal":
            return "", None, ()
        if enabled and ("STEWARD_WORLD_ICL_ACTIVATION" in env or "STEWARD_WORLD_ICL_GUIDANCE" in env):
            return "", None, ()
        if not enabled and env.get("STEWARD_WORLD_ICL_ACTIVATION") in ("always", "auto", "on_demand"):
            # A parent run may disable the ledger while still supplying controller guidance.
            return "", None, ()
    memory = WorldIclConfig(enabled=enabled)
    plan = BenchmarkEpisodePlan(0, 0, 0, cfg.bench, cfg.task, cfg.seed, "native", cfg.out_dir, cfg.port,
                                {"STEWARD_RSI_INSTRUCTION": instruction}, "")
    library = WorkflowLibraryStore(BUNDLED_LIBRARY, bootstrap_foundation=False).load() if enabled else None
    return prepare_world_icl(SimpleNamespace(world_icl=memory), plan, env, None, library)


def _validate_selection(cfg: DriverConfig, report: dict) -> None:
    """Verify the port actually loaded the requested V0 task before contacting the controller."""
    if cfg.bench == "robodojo":
        if (report.get("official") is not False or report.get("steps") != 0 or report.get("done") is not False
                or report.get("development_success") is not False or report.get("renderer") != "mujoco-cpu"):
            raise ValueError("Expected a fresh RoboDojo CPU episode")
        actual = {key: str(report.get(key)) for key in ("task", "seed", "layout", "renderer", "layout_sha256")}
    elif cfg.bench == "metaworld":
        if report.get("steps") != 0 or report.get("success") is not False:
            raise ValueError("Expected a fresh MetaWorld episode")
        actual = {"task": report.get("task"), "variant": str(report.get("variant"))}
    elif cfg.bench in {"libero", "libero_pro", "libero_plus"}:
        actual = {"suite": report.get("suite"), "task-id": str(report.get("task_id")), "init": str(report.get("init"))}
    elif cfg._google_80:
        _google_report(cfg, report, "initial")
        actual = {"key": report["key"], "idx": str(report["idx"])}
    elif cfg.bench == "robotwin":
        actual = {"task": report.get("task"), "key": str(report.get("key"))}
        if report.get("seed") != cfg.robotwin_seed:
            raise ValueError("RoboTwin seed does not match the selected clean episode")
        if report.get("task_config") != "demo_clean":
            raise ValueError("Expected the RoboTwin demo_clean configuration")
    else:
        actual = {"task": report.get("task"), "split": report.get("split"), "seed": str(report.get("seed"))}
    if actual != cfg.baseline_params:
        raise ValueError(f"Benchmark selector mismatch: expected {cfg.baseline_params}, got {actual}")


def _render_policy(repo):
    # Standalone RSI wheels use the policy from the same checkout as the ports.
    path = repo / "steward/src/steward/render_policy.py"
    if path.is_file():
        return runpy.run_path(str(path))
    from steward import render_policy

    return vars(render_policy)


def _verify_rendering(cfg, report):
    """Mark recoveries and reject unverified results from pinned renderer comparisons."""
    pipeline = cfg.port_env.get("STEWARD_RENDER_PIPELINE")
    if pipeline not in ("t4", "t5"):
        return
    policy = _render_policy(cfg.repo_root)
    if cfg.bench.replace("-", "_") not in policy["AUTO_PORTS"]:
        return
    try:
        policy["check_render_report"](cfg.bench, pipeline, report)
    except ValueError as exc:
        report.update(renderer_verified=False, renderer_error=str(exc))
        if cfg.port_env.get("STEWARD_RENDER_REQUESTED") != "auto" or cfg.baseline_params is not None:
            report.update(infra_error=True, error=str(exc))
    else:
        report["renderer_verified"] = True


def _run_port_episode(cfg: DriverConfig) -> int:
    """Run the external adapter and record the verdict after all workers stop."""
    t0 = time.monotonic()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = cfg.out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    port_argv, port_cwd, port_extra_env, default_body = build_port_command(cfg)
    ego_port = cfg.port + 1
    robot_url = f"http://127.0.0.1:{cfg.port}"
    ego_url = f"http://127.0.0.1:{ego_port}"
    _unlink_quiet(cfg.out_dir / "eval.json")

    stop_requested, restore_signals = _install_stop_handlers()
    port_group: _ManagedGroup | None = None
    ego_group: _ManagedGroup | None = None
    dsh_group: _ManagedGroup | None = None
    port_proc: subprocess.Popen | None = None
    ego_proc: subprocess.Popen | None = None
    dsh_proc: subprocess.Popen | None = None
    acquired = False
    bridge: OpenAIBridgeServer | None = None
    end_reason = "port_startup_failed"
    error = ""
    dsh_rc: int | None = None
    endpoint_steps: int | None = None

    try:
        p_env = _base_child_env(port_extra_env)
        # Custom commands opt in by supplying a renderer. Already resolved T5 uses the T4 wire name.
        if "STEWARD_RENDER_REQUESTED" not in port_extra_env and (
                not cfg.port_cmd_template or "STEWARD_BENCH_RENDERER" in port_extra_env):
            requested = p_env.get("STEWARD_BENCH_RENDERER", "auto")
            if requested in ("auto", "cpu", "t2", "t3", "t4", "t5"):
                configure = _render_policy(cfg.repo_root)["configure"]
                configure(cfg.bench, requested, p_env, cfg.repo_root)
                selection = {k: p_env[k] for k in ("STEWARD_RENDER_PIPELINE", "STEWARD_BENCH_RENDERER", "STEWARD_RENDER_REQUESTED")}
                cfg = dataclasses.replace(cfg, port_env={**cfg.port_env, **selection})
        if cfg.baseline_params is not None:
            for key in ("DEEPSEEK_API_KEY", "STEWARD_VLM_API_KEY", "OPENAI_API_KEY", CONTROLLER_KEY_ENV):
                p_env.pop(key, None)
        if cfg.t4_fd is not None:
            p_env["STEWARD_T4_FD"] = str(cfg.t4_fd)
        port_group = _ManagedGroup()
        with (logs_dir / "port.log").open("w", encoding="utf-8") as plog:
            port_proc = port_group.spawn(
                port_argv, cwd=port_cwd, env=p_env,
                pass_fds=() if cfg.t4_fd is None else (cfg.t4_fd,),
                stdin=subprocess.DEVNULL, stdout=plog, stderr=subprocess.STDOUT,
            )
        identity = _wait_http(f"{robot_url}/identity", port_proc, cfg.startup_timeout_s, "robot port",
                              should_stop=stop_requested)
        body = cfg.body_override or str(identity.get("embodiment") or default_body or "steward-bot")

        # Wait briefly for port to populate initial eval.json (instruction/lang)
        instruction = cfg.instruction.strip()
        if not instruction:
            for _ in range(10):
                if stop_requested():
                    raise DriverCancelled("stop requested before ego start")
                ev0 = _read_eval_json(cfg.out_dir)
                instruction = str(ev0.get("lang") or ev0.get("instruction") or "").strip()
                if instruction:
                    break
                time.sleep(0.2)
        if cfg.baseline_params is not None:
            _validate_selection(cfg, _read_eval_json(cfg.out_dir))
            if not instruction:
                raise ValueError("Missing validation instruction")
        initial = None
        if cfg._google_80:
            if identity.get("embodiment") != body:
                raise ValueError("Unexpected SimplerEnv robot identity")
            initial = _google_report(cfg, _read_eval_json(cfg.out_dir), "initial")
        if not instruction:
            instruction = cfg.task

        end_reason = "ego_startup_failed"
        ego_argv = build_ego_command(cfg, body=body, robot_url=robot_url, ego_port=ego_port)
        e_env = _base_child_env()
        e_env["STEWARD_EGO_ENGINE"] = cfg.ego_engine
        budget_file = cfg.out_dir / "public-budget.json"
        if cfg.ego_engine == "universal":
            # The port identity need not carry the operator's language. Give the
            # grasp selector the same public instruction as the controller.
            e_env["STEWARD_EGO_INSTRUCTION"] = instruction
            _unlink_quiet(budget_file)
            _publish_clock(budget_file, initial or _read_eval_json(cfg.out_dir), cfg.wall_s)
            e_env["STEWARD_PUBLIC_BUDGET_FILE"] = str(budget_file.resolve())
        overlay, version, ids = _episode_memory(cfg, instruction, e_env)
        if cfg.baseline_params is not None:
            e_env.update(STEWARD_VLM_BASE_URL=DEFAULT_VLM_BASE_URL, STEWARD_VLM_API_KEY=os.environ["DEEPSEEK_API_KEY"],
                         STEWARD_VLM_MODEL="deepseek-flash", STEWARD_VLM_REASONING_EFFORT="low",
                         STEWARD_VLM_RESCAN_REASONING_EFFORT="low", STEWARD_VLM_TIMEOUT_S="36",
                         STEWARD_VLM_BUDGET_S="36", STEWARD_STARTUP_VLM_BUDGET_S="55",
                         STEWARD_LIVE_OBSERVE_BUDGET_S="45", STEWARD_EGO_HTTP_BUDGET_S="55")
            if e_env["STEWARD_WORLD_ICL"] != "0":
                # MetaWorld was added after V0. A taxonomy instruction may match no
                # library cards. Still verify the version and the live Ego guidance.
                if version != 3 or bool(ids) != bool(overlay) or (not ids and cfg.bench not in {"metaworld", "simplerenv", "simplerenv_widowx"}):
                    raise ValueError("Missing V0 workflow cards for the port instruction")
        src_dir = str(cfg.repo_root / "steward" / "src")
        e_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{e_env['PYTHONPATH']}" if e_env.get("PYTHONPATH") else src_dir
        ego_group = _ManagedGroup()
        with (logs_dir / "ego.log").open("w", encoding="utf-8") as elog:
            ego_proc = ego_group.spawn(
                ego_argv, cwd=cfg.repo_root / "steward", env=e_env,
                stdin=subprocess.DEVNULL, stdout=elog, stderr=subprocess.STDOUT,
            )
        # Ego's first perception scan can take >120 s (RoboCasa: 3 cameras x SAM 3 chunks).
        _wait_http(f"{ego_url}/ego/summary", ego_proc, cfg.startup_timeout_s, "steward ego",
                   should_stop=stop_requested)

        end_reason = "driver_error"
        if cfg.baseline_params is not None:
            if ids or (cfg.bench in {"metaworld", "simplerenv", "simplerenv_widowx"} and e_env["STEWARD_WORLD_ICL"] != "0"):
                status = _http_json("GET", f"{ego_url}/ego/world_icl")
                guide = _http_json("GET", f"{ego_url}/ego/world_icl/guidance")
                expected = json.loads((cfg.out_dir / "wicl_guidance.json").read_bytes())
                if (not status.get("enabled") or status.get("mode") != "shadow"
                        or status.get("activation") != "always" or guide.get("cards") != expected["cards"]):
                    raise ValueError("Ego did not load the expected V0 guidance")
            bridge = OpenAIBridgeServer(BridgeConfig(
                upstream_base_url=DEFAULT_VLM_BASE_URL, model="deepseek-flash", api_key=os.environ["DEEPSEEK_API_KEY"],
                reasoning_effort="medium", system_overlay=overlay.strip(), world_icl_version=version,
                world_icl_library_version=version, world_icl_ids=ids,
            )).start()
            patch = cfg.out_dir / "controller_patch.yml"
            patch.write_text(harness_model_patch(bridge.base_url, "deepseek-flash", reasoning_effort="medium",
                                                 context_window=1_048_576, max_tokens=32_768), encoding="utf-8")
            cfg = dataclasses.replace(cfg, model_patch=patch)
        dsh_home = _prepare_dsh_home(cfg)

        ego_patch_path = cfg.out_dir / "ego_patch.yml"
        ego_patch_path.write_text(
            ego_runtime_patch(ego_url, owner="operator", engine=cfg.ego_engine,
                              timeout_ms=60_000 if bridge and cfg.ego_engine != "universal" else None),
            encoding="utf-8",
        )

        _http_json("POST", f"{ego_url}/ego/control", {"action": "acquire", "owner": "operator"}, timeout_s=5.0)
        acquired = True

        dsh_bin = resolve_dsh_bin(cfg)
        prompt = build_robot_prompt(cfg, ego_url, instruction)
        if overlay and bridge is None:
            if cfg.ego_engine == "universal":
                prompt += "\n\n" + overlay
            else:
                prompt = overlay + "\n\n" + prompt
        (cfg.out_dir / "driver_prompt.txt").write_text(prompt, encoding="utf-8")
        if stop_requested():
            raise DriverCancelled("stop requested before dsh start")

        d_env = _dsh_child_env(
            os.environ,
            dsh_home=dsh_home,
            proxy_active=(_resolve_model_patch(cfg) is not None),
        )
        d_env["STEWARD_EGO_ENGINE"] = cfg.ego_engine
        if bridge is not None:
            d_env[CONTROLLER_KEY_ENV] = PROXY_PLACEHOLDER_KEY
            d_env["OPENAI_API_KEY"] = PROXY_PLACEHOLDER_KEY
        dsh_cwd = dsh_home / "workspace"
        dsh_cwd.mkdir(parents=True, exist_ok=True)
        dsh_cmd = [dsh_bin, "--profile", "ego", "--patch", str(ego_patch_path), "--json", "-"]

        dsh_group = _ManagedGroup()
        with (logs_dir / "dsh.jsonl").open("w", encoding="utf-8") as d_out, \
             (logs_dir / "dsh.stderr.log").open("w", encoding="utf-8") as d_err:
            dsh_proc = dsh_group.spawn(
                dsh_cmd, cwd=dsh_cwd, env=d_env,
                stdin=subprocess.PIPE, stdout=d_out, stderr=d_err,
                text=True, encoding="utf-8", errors="replace",
            )
        assert dsh_proc.stdin is not None
        try:
            dsh_proc.stdin.write(prompt)
            dsh_proc.stdin.close()
        except BrokenPipeError:
            # The next poll records the exit status of a harness that closed stdin.
            pass

        # The wall budget covers the agent's episode, not the port/ego startup scans.
        deadline = time.monotonic() + cfg.wall_s
        while True:
            ev = _read_eval_json(cfg.out_dir)
            if cfg._google_80 and (ev or cfg.port_env.get("STEWARD_RENDER_PIPELINE") == "t3"):
                try:
                    ev = _google_report(cfg, ev, "running")
                except ValueError as exc:
                    end_reason, error = "worker_error", str(exc)
                    break
            if cfg.ego_engine == "universal":
                _publish_clock(budget_file, ev, deadline - time.monotonic())
            if (cfg.bench == "robodojo" and ev.get("official") is False
                    and ev.get("development_success") is True and ev.get("done") is True):
                # Stop on the CPU verdict without changing the port's official score on disk.
                ev["success"] = True
            if not cfg.stop_on_success:
                ev.pop("success", None)
            reason = _classify_port_end(
                stopped=stop_requested(),
                timed_out=time.monotonic() >= deadline,
                ev=ev,
                dsh_rc=dsh_proc.poll(),
                port_rc=port_proc.poll(),
                ego_rc=ego_proc.poll(),
                strict_endpoint=cfg._google_80,
            )
            if reason is not None:
                end_reason = reason
                if cfg._google_80 and reason in (END_SUCCESS, END_HORIZON):
                    endpoint_steps = ev["steps"]
                break
            time.sleep(0.5)
        dsh_rc = dsh_proc.poll()
    except DriverCancelled:
        end_reason = END_CANCELLED
    except (RuntimeError, OSError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if acquired:
            try:
                _http_json("POST", f"{ego_url}/ego/control", {"action": "release", "owner": "operator"}, timeout_s=3.0)
            except (OSError, ValueError) as exc:
                print(f"Could not release Ego control before shutdown: {exc}", file=sys.stderr)
        # Stop dsh and ego first, the port last, then read eval.json only after the port is reaped.
        for grp in (dsh_group, ego_group, port_group):
            if grp is not None:
                grp.cleanup(grace_s=10.0)
        if bridge is not None:
            bridge.stop()
        restore_signals()

    ev = _read_eval_json(cfg.out_dir)
    if cfg._google_80:
        try:
            ev = _google_report(cfg, ev, "final")
            if end_reason in (END_SUCCESS, END_HORIZON) and (
                    ev["steps"] != endpoint_steps or (end_reason == END_HORIZON and not ev["end_at_80"])
                    or (cfg.stop_on_success and ev["success"] != (end_reason == END_SUCCESS))):
                raise ValueError("SimplerEnv verdict changed during shutdown")
        except ValueError as exc:
            if end_reason not in INFRA_END_REASONS:
                end_reason = "worker_error" if ev else "missing_report"
            error = error or str(exc)
            ev = dict(ev, infra_error=True, error=error)
        if end_reason in INFRA_END_REASONS or end_reason == END_TIMEOUT:
            ev["success"] = False
    if end_reason not in INFRA_END_REASONS and not ev.get("infra_error"):
        _verify_rendering(cfg, ev)
        if ev.get("infra_error"):
            end_reason, error = "worker_error", ev["error"]
    if ev.get("success") is True and end_reason not in INFRA_END_REASONS and not ev.get("infra_error"):
        end_reason = END_SUCCESS
    if end_reason not in INFRA_END_REASONS and not ("success" in ev or "success_ever" in ev):
        end_reason = "missing_report"
    infra = end_reason in INFRA_END_REASONS or bool(ev.get("infra_error"))
    driver_record: dict[str, Any] = {
        "endReason": end_reason,
        "infraError": infra,
        "error": error,
        "dshRc": dsh_rc,
        "portRc": port_proc.returncode if port_proc is not None else None,
        "egoRc": ego_proc.returncode if ego_proc is not None else None,
        "wallS": round(time.monotonic() - t0, 2),
    }
    if cfg.ego_engine == "universal":
        from .universal_evidence import summarize_universal

        driver_record["universalProtocol"] = summarize_universal(cfg.out_dir / "ego_obs")
    _write_json_atomic(cfg.out_dir / "driver.json", driver_record)
    marked = dict(ev) if ev else {"benchmark": cfg.bench, "task": cfg.task, "seed": cfg.seed}
    marked["endReason"] = end_reason
    if cfg._google_80:
        passed = end_reason == END_SUCCESS and ev.get("success") is True and not infra
        marked.update(success_within_80=passed, success_at_80=passed and ev.get("end_at_80") is True)
    if "STEWARD_RENDER_REQUESTED" in cfg.port_env:
        marked["renderer_requested"] = cfg.port_env["STEWARD_RENDER_REQUESTED"]
    if "STEWARD_RENDER_PIPELINE" in cfg.port_env:
        marked["renderer_pipeline"] = cfg.port_env["STEWARD_RENDER_PIPELINE"]
    if "STEWARD_RENDER_FAILURE" in cfg.port_env:
        marked.update(renderer="cpu", official_comparable=False,
                      renderer_runtime={"fallback": cfg.port_env["STEWARD_RENDER_FAILURE"], "t4_captures": 0})
    if infra:
        marked["infra_error"] = True
        marked.setdefault("error", error or end_reason)
    _write_json_atomic(cfg.out_dir / "eval.json", marked)
    if end_reason == END_CANCELLED:
        return RC_CANCELLED
    if infra:
        return RC_INFRA
    return 0
