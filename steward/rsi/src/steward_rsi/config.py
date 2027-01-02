"""Read and validate ``rsi.toml``.

Relative paths in the file are resolved against the directory that holds the file. API keys are
wrapped in :class:`Secret`, whose ``repr``/``str`` never show the value.
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from pathlib import Path

PROVIDERS = ("claude", "openai", "deepseek")
CONTROLLER_PROVIDERS = ("deepseek_env", "openai_compat")
BACKENDS = ("gpu", "npu")
TASK_BACKENDS = ("toy_assembly", "benchmark")
TASKS = ("car", "airplane")
RENDERERS = ("auto", "cpu", "t2", "t3", "t4", "t5", "t6", "native", "npu_tex", "tex_lit", "torch_render")
BUNDLED_LIBRARY = Path(__file__).with_name("data") / "world_icl_v2_unified.json"
WORLD_ICL_MODES = ("inject_only", "rehearse", "full")
WORLD_ICL_ACTIVATIONS = ("on_demand", "auto", "always", "off")
WORLD_ICL_STAGES = ("a", "b")
WORLD_ICL_ANCHOR_MODES = ("zero_demo", "s1_replay", "auto")
WORLD_ICL_ANCHOR_POLICIES = ("stratified", "all_passing")

PROVIDER_DEFAULTS = {
    "claude": {"model": "claude-opus-5-5", "base_url": "https://api.anthropic.com",
               "api_key_env": "ANTHROPIC_API_KEY", "effort": "high", "send_images": True},
    "openai": {"model": "REPLACE_WITH_OPENAI_MODEL", "base_url": "https://api.openai.com/v1",
               "api_key_env": "OPENAI_API_KEY", "effort": "high", "send_images": True},
    "deepseek": {"model": "deepseek-flash", "base_url": "https://api.deepseek.com",
                 "api_key_env": "DEEPSEEK_API_KEY", "effort": "high", "send_images": True,
                 "max_tokens": 32000},
}


class ConfigError(ValueError):
    """The configuration file is missing, unreadable or has an invalid value."""


class Secret:
    """An API key. Only :meth:`reveal` returns the value; printing the object shows ``<redacted>``."""

    __slots__ = ("_value",)

    def __init__(self, value: str):
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Secret(<redacted>)"

    __str__ = __repr__

    def __bool__(self) -> bool:
        return bool(self._value)


@dataclasses.dataclass
class ProviderConfig:
    name: str
    model: str
    base_url: str
    api_key_env: str
    api_key: Secret
    effort: str
    send_images: bool
    max_images: int
    max_tokens: int
    timeout_s: float
    max_retries: int
    thinking: str  # Claude only: "" (omit) or "adaptive"
    anthropic_version: str


@dataclasses.dataclass
class MachineConfig:
    backend: str
    devices: list[int]
    episodes_per_device: int
    wall_minutes: float
    python: str
    base_port: int
    segmentation_configs: list[str]
    env: dict[str, str]


@dataclasses.dataclass
class ControllerConfig:
    provider: str = "deepseek_env"  # "deepseek_env" (legacy steward/.env) or "openai_compat"
    model: str = ""
    base_url: str = ""
    api_key_env: str = ""
    api_key: Secret = dataclasses.field(default_factory=lambda: Secret(""))
    reasoning_effort: str = ""
    timeout_s: float = 300.0
    record_traces: bool = True


@dataclasses.dataclass
class BenchmarkJobConfig:
    benchmark: str
    task: str
    seeds: list[int]
    command: str
    renderer: str = "auto"
    env: dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class GateConfig:
    min_net_gain: int = 1
    max_group_drop: int = 1
    max_infra_fail_rate: float = 0.25
    holdout_seeds: list[int] = dataclasses.field(default_factory=list)
    protected_paths: list[str] = dataclasses.field(default_factory=lambda: [
        "steward/dsh/",
        "steward/benchmarks/",
        "steward/src/steward/world/",
        "steward/src/steward/scene/",
        "steward/src/steward/authoring/",
    ])


@dataclasses.dataclass
class TaskConfig:
    name: str
    task_file: Path
    seeds: list[int]
    threshold_mm: float
    strict_mm: float
    start_state_dir: Path | None
    kit_body: str
    phase: str
    backend: str = "toy_assembly"
    renderer: str = "auto"
    jobs: list[BenchmarkJobConfig] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class WorldIclConfig:
    enabled: bool = True
    mode: str = "inject_only"  # "inject_only" | "rehearse" | "full"
    stage: str = "b"  # "a" (Playbook-only) | "b" (Playbook + Semantic Workflow Library Cards)
    anchor_mode: str = "zero_demo"  # "zero_demo" | "s1_replay"
    playbook_path: Path | None = None
    library_path: Path | None = BUNDLED_LIBRARY
    max_rehearsal_tries: int = 2
    max_rehearsal_episodes: int = 8
    max_rehearsal_anchors: int = 6
    anchor_policy: str = "stratified"  # "stratified" | "all_passing"
    global_token_budget: int = 1200
    scoped_token_budget: int = 700
    library_top_k: int = 2
    library_token_budget: int = 750
    library_min_match_score: float = 1.50
    compact_card_only: bool = True
    card_only_rehearsal: bool = False
    min_rehearsal_flips: int = 0  # 0 = auto (1 for skill/card-scoped edits, 2 for GLOBAL playbook edits)
    strict_lint: bool = True
    bootstrap_foundation: bool = False
    ego_ledger: bool = True
    scopes: list[str] = dataclasses.field(default_factory=list)
    ego_ledger_mode: str = "shadow"  # "shadow" (record and warn, never veto) | "block" | "off"
    activation: str = "always"  # "on_demand" | "auto" | "always" | "off"
    mandatory_anchor_benchmarks: tuple[str, ...] = ()

    def ledger_env(self, active: bool) -> str:
        """``STEWARD_WORLD_ICL`` value for an episode: ``"0"`` unless World-ICL is active for it."""
        if not active or self.activation == "off" or not self.ego_ledger or self.ego_ledger_mode == "off":
            return "0"
        return "shadow" if self.ego_ledger_mode == "shadow" else "1"

    def activation_env(self, active: bool) -> str:
        """``STEWARD_WORLD_ICL_ACTIVATION`` value for an episode: ``"off"`` when inactive."""
        if not active or self.activation == "off":
            return "off"
        return self.activation


@dataclasses.dataclass
class RunConfig:
    sample_every_s: float
    frame_every_min: float
    startup_timeout_s: float
    build_timeout_s: float
    isolate_harness: bool
    robot_harness_template: Path
    pause_on_perception_fault: bool


@dataclasses.dataclass
class Config:
    path: Path
    advisor: ProviderConfig
    machine: MachineConfig
    task: TaskConfig
    run: RunConfig
    repo_root: Path
    output_dir: Path
    language: str
    controller: ControllerConfig = dataclasses.field(default_factory=ControllerConfig)
    gate: GateConfig = dataclasses.field(default_factory=GateConfig)
    world_icl: WorldIclConfig = dataclasses.field(default_factory=WorldIclConfig)

    @property
    def steward_dir(self) -> Path:
        return self.repo_root / "steward"


def _section(data: dict, name: str) -> dict:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise ConfigError(f"[{name}] must be a table")
    return value


def _get(table: dict, key: str, kind, default, where: str):
    value = table.get(key, default)
    if value is None:
        return None
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ConfigError(f"{where}.{key} must be {kind.__name__}, got {type(value).__name__}")
    return value


def _path(base: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(os.path.expanduser(value))
    return path if path.is_absolute() else (base / path).resolve()


def provider_config(data: dict, name: str) -> ProviderConfig:
    """Read a selected provider's model, endpoint and request options."""
    defaults = PROVIDER_DEFAULTS[name]
    table = _section(data, name)
    where = f"[{name}]"
    max_images = _get(table, "max_images", int, 6, where)
    if max_images < 0:
        raise ConfigError(f"{where}.max_images must be >= 0")
    thinking = _get(table, "thinking", str, "", where)
    if thinking not in ("", "adaptive"):
        raise ConfigError(f'{where}.thinking must be "" or "adaptive"')
    return ProviderConfig(
        name=name,
        model=_get(table, "model", str, defaults["model"], where),
        base_url=_get(table, "base_url", str, defaults["base_url"], where).rstrip("/"),
        api_key_env=_get(table, "api_key_env", str, defaults["api_key_env"], where),
        api_key=Secret(_get(table, "api_key", str, "", where)),
        effort=_get(table, "effort", str, defaults["effort"], where),
        send_images=_get(table, "send_images", bool, defaults["send_images"], where),
        max_images=max_images,
        max_tokens=_get(table, "max_tokens", int, defaults.get("max_tokens", 16000), where),
        timeout_s=_get(table, "timeout_s", float, 300.0, where),
        max_retries=_get(table, "max_retries", int, 3, where),
        thinking=thinking,
        anthropic_version=_get(table, "anthropic_version", str, "2023-06-01", where),
    )


def parse(data: dict, path: Path) -> Config:
    """Validate an already-decoded TOML document; ``path`` locates relative paths."""
    base = path.parent.resolve()
    advisor_table = _section(data, "advisor")
    provider = _get(advisor_table, "provider", str, "deepseek", "[advisor]")
    if provider not in PROVIDERS:
        raise ConfigError(f"[advisor].provider must be one of {', '.join(PROVIDERS)}; got {provider!r}")
    language = _get(advisor_table, "language", str, "English", "[advisor]")

    paths = _section(data, "paths")
    repo_root = _path(base, _get(paths, "repo_root", str, "../..", "[paths]"))
    output_dir = _path(base, _get(paths, "output_dir", str, "runs", "[paths]"))

    m = _section(data, "machine")
    backend = _get(m, "backend", str, "gpu", "[machine]")
    if backend not in BACKENDS:
        raise ConfigError(f"[machine].backend must be gpu or npu; got {backend!r}")
    devices = _get(m, "devices", list, [0, 1, 2, 3], "[machine]")
    if not devices or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in devices):
        raise ConfigError("[machine].devices must be a non-empty list of non-negative integers")
    if len(set(devices)) != len(devices):
        raise ConfigError("[machine].devices must not repeat a device")
    per_device = _get(m, "episodes_per_device", int, 1, "[machine]")
    if per_device < 1:
        raise ConfigError("[machine].episodes_per_device must be >= 1")
    wall = _get(m, "wall_minutes", float, 75.0, "[machine]")
    if wall <= 0:
        raise ConfigError("[machine].wall_minutes must be > 0")
    seg = _get(m, "segmentation_configs", list, [], "[machine]")
    if seg and len(seg) != len(devices):
        raise ConfigError("[machine].segmentation_configs must be empty or have one entry per device")
    env = _get(m, "env", dict, {}, "[machine]")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise ConfigError("[machine].env values must be strings")
    base_port = _get(m, "base_port", int, 31000, "[machine]")
    if not 1024 <= base_port <= 65000:
        raise ConfigError("[machine].base_port must be between 1024 and 65000")
    python = _get(m, "python", str, "", "[machine]") or str(repo_root / "steward" / ".venv" / "bin" / "python")
    machine = MachineConfig(backend=backend, devices=devices, episodes_per_device=per_device, wall_minutes=wall,
                            python=str(_path(base, python)) if "/" in python else python,
                            base_port=base_port, segmentation_configs=[str(_path(base, s)) for s in seg], env=env)

    t = _section(data, "task")
    task_backend = _get(t, "backend", str, "toy_assembly", "[task]")
    if task_backend not in TASK_BACKENDS:
        raise ConfigError(f"[task].backend must be one of {', '.join(TASK_BACKENDS)}; got {task_backend!r}")
    name = _get(t, "name", str, "airplane" if task_backend == "toy_assembly" else "benchmark", "[task]")
    if task_backend == "toy_assembly" and name not in TASKS:
        raise ConfigError(f"[task].name must be car or airplane; got {name!r}")
    renderer = _get(t, "renderer", str, "auto", "[task]")
    if renderer not in RENDERERS and ":" not in renderer:
        raise ConfigError(f"[task].renderer must be one of {', '.join(RENDERERS)} or module:factory; got {renderer!r}")
    default_task_file = str(Path(__file__).resolve().parent / "tasks" / f"{name}.md")
    seeds = _get(t, "seeds", list, [0, 1, 2, 3], "[task]")
    if not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ConfigError("[task].seeds must be a non-empty list of integers")
    threshold = _get(t, "threshold_mm", float, 20.0, "[task]")
    strict = _get(t, "strict_mm", float, 6.0, "[task]")
    if threshold <= 0 or strict <= 0:
        raise ConfigError("[task].threshold_mm and strict_mm must be > 0")

    jobs: list[BenchmarkJobConfig] = []
    raw_jobs = _section(data, "benchmark").get("jobs", []) if isinstance(data.get("benchmark"), dict) else []
    if raw_jobs:
        if not isinstance(raw_jobs, list):
            raise ConfigError("[benchmark].jobs must be a list of tables")
        for idx, item in enumerate(raw_jobs):
            if not isinstance(item, dict):
                raise ConfigError(f"benchmark.jobs[{idx}] must be a table")
            where = f"benchmark.jobs[{idx}]"
            j_bench = _get(item, "benchmark", str, "", where).strip()
            j_task = _get(item, "task", str, "default", where).strip()
            j_cmd = _get(item, "command", str, "", where).strip()
            if not j_bench or not j_cmd:
                raise ConfigError(f"{where} requires non-empty benchmark and command")
            j_seeds = _get(item, "seeds", list, list(seeds), where)
            if not j_seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in j_seeds):
                raise ConfigError(f"{where}.seeds must be a non-empty list of integers")
            j_renderer = _get(item, "renderer", str, renderer, where)
            if j_renderer not in RENDERERS and ":" not in j_renderer:
                raise ConfigError(f"{where}.renderer is invalid: {j_renderer!r}")
            j_env = _get(item, "env", dict, {}, where)
            if not all(isinstance(k, str) and isinstance(v, str) for k, v in j_env.items()):
                raise ConfigError(f"{where}.env values must be strings")
            jobs.append(BenchmarkJobConfig(benchmark=j_bench, task=j_task, seeds=j_seeds,
                                           command=j_cmd, renderer=j_renderer, env=j_env))
    if task_backend == "benchmark" and not jobs:
        raise ConfigError('[task].backend = "benchmark" requires at least one [[benchmark.jobs]] entry')

    task_file_raw = _get(t, "task_file", str, "", "[task]")
    task_file = _path(base, task_file_raw or default_task_file)
    task = TaskConfig(name=name, task_file=task_file,
                      seeds=seeds, threshold_mm=threshold, strict_mm=strict,
                      start_state_dir=_path(base, _get(t, "start_state_dir", str, "", "[task]")),
                      kit_body=_get(t, "kit_body", str, "", "[task]"),
                      phase=_get(t, "phase", str, "phase1-sam", "[task]"),
                      backend=task_backend, renderer=renderer, jobs=jobs)

    c = _section(data, "controller")
    c_provider = _get(c, "provider", str, "deepseek_env", "[controller]")
    if c_provider not in CONTROLLER_PROVIDERS:
        raise ConfigError(f"[controller].provider must be one of {', '.join(CONTROLLER_PROVIDERS)}; got {c_provider!r}")
    c_base = _get(c, "base_url", str, "", "[controller]").rstrip("/")
    if c_provider == "openai_compat" and not c_base:
        raise ConfigError('[controller].base_url is required when [controller].provider = "openai_compat"')
    controller = ControllerConfig(
        provider=c_provider,
        model=_get(c, "model", str, "", "[controller]"),
        base_url=c_base,
        api_key_env=_get(c, "api_key_env", str, "", "[controller]"),
        api_key=Secret(_get(c, "api_key", str, "", "[controller]")),
        reasoning_effort=_get(c, "reasoning_effort", str, "", "[controller]"),
        timeout_s=_get(c, "timeout_s", float, 300.0, "[controller]"),
        record_traces=_get(c, "record_traces", bool, True, "[controller]"),
    )

    g = _section(data, "gate")
    holdout = _get(g, "holdout_seeds", list, [], "[gate]")
    if not all(isinstance(s, int) and not isinstance(s, bool) for s in holdout):
        raise ConfigError("[gate].holdout_seeds must be a list of integers")
    default_protected = GateConfig().protected_paths
    protected = _get(g, "protected_paths", list, default_protected, "[gate]")
    if not all(isinstance(p, str) for p in protected):
        raise ConfigError("[gate].protected_paths must be a list of strings")
    gate = GateConfig(
        min_net_gain=_get(g, "min_net_gain", int, 1, "[gate]"),
        max_group_drop=_get(g, "max_group_drop", int, 1, "[gate]"),
        max_infra_fail_rate=_get(g, "max_infra_fail_rate", float, 0.25, "[gate]"),
        holdout_seeds=holdout,
        protected_paths=protected,
    )

    r = _section(data, "run")
    template = _get(r, "robot_harness_template", str, "", "[run]")
    run = RunConfig(sample_every_s=_get(r, "sample_every_s", float, 30.0, "[run]"),
                    frame_every_min=_get(r, "frame_every_min", float, 10.0, "[run]"),
                    startup_timeout_s=_get(r, "startup_timeout_s", float, 900.0, "[run]"),
                    build_timeout_s=_get(r, "build_timeout_s", float, 1800.0, "[run]"),
                    isolate_harness=_get(r, "isolate_harness", bool, True, "[run]"),
                    robot_harness_template=_path(base, template) if template
                    else repo_root / "steward" / "var" / "dsh" / "robot-1",
                    pause_on_perception_fault=_get(r, "pause_on_perception_fault", bool, False, "[run]"))

    w = _section(data, "world_icl")
    w_enabled = _get(w, "enabled", bool, True, "[world_icl]")
    learn = _get(w, "learn", bool, False, "[world_icl]")
    w_mode = _get(w, "mode", str, "full" if learn else "inject_only", "[world_icl]")
    if w_mode not in WORLD_ICL_MODES:
        raise ConfigError(f"[world_icl].mode must be one of {', '.join(WORLD_ICL_MODES)}; got {w_mode!r}")
    w_act = _get(w, "activation", str, "always", "[world_icl]").strip().lower()
    if w_act not in WORLD_ICL_ACTIVATIONS:
        raise ConfigError(
            f"[world_icl].activation must be one of {', '.join(WORLD_ICL_ACTIVATIONS)}; got {w_act!r}"
        )
    w_stage = _get(w, "stage", str, "b", "[world_icl]").strip().lower()
    if w_stage not in WORLD_ICL_STAGES:
        raise ConfigError(f"[world_icl].stage must be one of {', '.join(WORLD_ICL_STAGES)}; got {w_stage!r}")
    w_anchor = _get(w, "anchor_mode", str, "zero_demo", "[world_icl]").strip().lower()
    if w_anchor not in WORLD_ICL_ANCHOR_MODES:
        raise ConfigError(
            f"[world_icl].anchor_mode must be one of {', '.join(WORLD_ICL_ANCHOR_MODES)}; got {w_anchor!r}"
        )
    w_tries = _get(w, "max_rehearsal_tries", int, 2, "[world_icl]")
    if w_tries < 1:
        raise ConfigError("[world_icl].max_rehearsal_tries must be >= 1")
    w_max_eps = _get(w, "max_rehearsal_episodes", int, 8, "[world_icl]")
    if w_max_eps < 1:
        raise ConfigError("[world_icl].max_rehearsal_episodes must be >= 1")
    w_max_anchors = _get(w, "max_rehearsal_anchors", int, 6, "[world_icl]")
    if w_max_anchors < 1:
        raise ConfigError("[world_icl].max_rehearsal_anchors must be >= 1")
    w_anchor_policy = _get(w, "anchor_policy", str, "stratified", "[world_icl]").strip().lower()
    if w_anchor_policy not in WORLD_ICL_ANCHOR_POLICIES:
        raise ConfigError(
            f"[world_icl].anchor_policy must be one of {', '.join(WORLD_ICL_ANCHOR_POLICIES)}; got {w_anchor_policy!r}"
        )
    w_g_budget = _get(w, "global_token_budget", int, 1200, "[world_icl]")
    w_s_budget = _get(w, "scoped_token_budget", int, 700, "[world_icl]")
    w_l_budget = _get(w, "library_token_budget", int, 750, "[world_icl]")
    if w_g_budget < 100 or w_s_budget < 100 or w_l_budget < 100:
        raise ConfigError("[world_icl] token budgets must be >= 100")
    w_top_k = _get(w, "library_top_k", int, 2, "[world_icl]")
    if w_top_k < 1:
        raise ConfigError("[world_icl].library_top_k must be >= 1")
    w_min_match = float(_get(w, "library_min_match_score", float, 1.50, "[world_icl]"))
    if w_min_match < 0.0:
        raise ConfigError("[world_icl].library_min_match_score must be >= 0.0")
    w_compact_card_only = _get(w, "compact_card_only", bool, True, "[world_icl]")
    w_card_only_reh = _get(w, "card_only_rehearsal", bool, False, "[world_icl]")
    w_min_flips = _get(w, "min_rehearsal_flips", int, 0, "[world_icl]")
    if w_min_flips < 0:
        raise ConfigError("[world_icl].min_rehearsal_flips must be >= 0")
    w_scopes = _get(w, "scopes", list, [], "[world_icl]")
    if not all(isinstance(s, str) for s in w_scopes):
        raise ConfigError("[world_icl].scopes must be a list of strings")
    w_mandatory_anchors = _get(w, "mandatory_anchor_benchmarks", list, [], "[world_icl]")
    if not all(isinstance(b, str) and b.strip() for b in w_mandatory_anchors):
        raise ConfigError("[world_icl].mandatory_anchor_benchmarks must be a list of non-empty strings")
    w_ledger_raw = w.get("ego_ledger", "shadow")
    if isinstance(w_ledger_raw, bool):
        w_ledger_mode = "block" if w_ledger_raw else "off"
    elif isinstance(w_ledger_raw, str) and w_ledger_raw.strip().lower() in ("block", "shadow", "off"):
        w_ledger_mode = w_ledger_raw.strip().lower()
    else:
        raise ConfigError('[world_icl].ego_ledger must be true, false, "block", "shadow" or "off"')
    w_pb_raw = _get(w, "playbook_path", str, "", "[world_icl]")
    w_lib_raw = _get(w, "library_path", str, "", "[world_icl]")
    bundled = w_enabled and w_stage == "b" and not (w_lib_raw or w_pb_raw or w.get("bootstrap_foundation"))
    world_icl = WorldIclConfig(
        enabled=w_enabled,
        mode=w_mode,
        stage=w_stage,
        anchor_mode=w_anchor,
        playbook_path=_path(base, w_pb_raw) if w_pb_raw else None,
        library_path=_path(base, w_lib_raw) if w_lib_raw else (BUNDLED_LIBRARY if bundled else None),
        max_rehearsal_tries=w_tries,
        max_rehearsal_episodes=w_max_eps,
        max_rehearsal_anchors=w_max_anchors,
        anchor_policy=w_anchor_policy,
        global_token_budget=w_g_budget,
        scoped_token_budget=w_s_budget,
        library_top_k=w_top_k,
        library_token_budget=w_l_budget,
        library_min_match_score=w_min_match,
        compact_card_only=w_compact_card_only,
        card_only_rehearsal=w_card_only_reh,
        min_rehearsal_flips=w_min_flips,
        strict_lint=_get(w, "strict_lint", bool, True, "[world_icl]"),
        bootstrap_foundation=_get(w, "bootstrap_foundation", bool, not bundled, "[world_icl]"),
        ego_ledger=w_ledger_mode != "off",
        ego_ledger_mode=w_ledger_mode,
        activation=w_act,
        scopes=w_scopes,
        mandatory_anchor_benchmarks=tuple(b.strip() for b in w_mandatory_anchors),
    )

    if controller.provider == "openai_compat" and task.backend != "benchmark" and not run.isolate_harness:
        raise ConfigError('[controller].provider = "openai_compat" writes the model into each episode\'s '
                          'Harness copy and needs [run].isolate_harness = true')
    return Config(path=path, advisor=provider_config(data, provider), machine=machine, task=task, run=run,
                  repo_root=repo_root, output_dir=output_dir, language=language,
                  controller=controller, gate=gate, world_icl=world_icl)


def load(path: str | os.PathLike) -> Config:
    """Read ``path`` and return the validated configuration."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path} (copy rsi.example.toml to rsi.toml)")
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path} is not valid TOML: {error}") from None
    return parse(data, path)


def resolve_api_key(provider: ProviderConfig, environ: dict | None = None) -> tuple[Secret, str]:
    """Return the key and where it came from (``"rsi.toml"`` or ``"env:NAME"``).

    A key written in the file takes precedence over the environment variable. The error message
    names the variable, never a value.
    """
    environ = os.environ if environ is None else environ
    if provider.api_key:
        return provider.api_key, "rsi.toml"
    value = environ.get(provider.api_key_env, "") if provider.api_key_env else ""
    if value:
        return Secret(value), f"env:{provider.api_key_env}"
    raise ConfigError(f"no API key for advisor {provider.name}: set [{provider.name}].api_key in rsi.toml "
                      f"or export {provider.api_key_env or '<api_key_env>'}")


def resolve_controller_key(controller: ControllerConfig, environ: dict | None = None) -> tuple[Secret, str]:
    """Resolve an optional controller API key without failing for local unauthenticated servers."""
    environ = os.environ if environ is None else environ
    if controller.api_key:
        return controller.api_key, "rsi.toml"
    if controller.api_key_env:
        value = environ.get(controller.api_key_env, "")
        if value:
            return Secret(value), f"env:{controller.api_key_env}"
        return Secret(""), f"unset:{controller.api_key_env}"
    return Secret(""), "none"
