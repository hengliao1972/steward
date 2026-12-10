"""Generic multi-card GPU/NPU batch runner for external benchmark ports and harnesses.

Used when ``[task].backend = "benchmark"``. Each ``[[benchmark.jobs]]`` entry expands over its
``seeds`` and runs in an isolated episode directory with its own card assignment, port base,
renderer selector (``STEWARD_BENCH_RENDERER``), and process group.

When ``[controller].provider = "openai_compat"``, the runner starts a per-episode recording
proxy (:class:`~steward_rsi.openai_bridge.OpenAIBridgeServer`) in front of ``[controller].base_url``
and records ``trace.jsonl`` for SFT export. The job command receives:

- ``STEWARD_RSI_BRIDGE_URL`` / ``OPENAI_BASE_URL``: the proxy's OpenAI base URL (ends in ``/v1``);
- ``OPENAI_MODEL``: ``[controller].model``;
- ``STEWARD_RSI_MODEL_PATCH``: a Harness ``cordis.patch.yml`` file selecting the proxy as the
  default model (pass it to ``dsh --patch`` or copy it into the Harness home);
- ``STEWARD_RSI_CONTROLLER_KEY`` / ``OPENAI_API_KEY``: a placeholder; the proxy holds the real key.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

from .config import Config, resolve_controller_key
from .openai_bridge import (CONTROLLER_KEY_ENV, PROXY_PLACEHOLDER_KEY, BridgeConfig, OpenAIBridgeServer,
                            harness_model_patch)
from .runner import PORT_STRIDE, check_round_dir, device_env, masked_env, stop_group


@dataclasses.dataclass
class BenchmarkEpisodePlan:
    index: int
    slot: int
    device: int
    benchmark: str
    task: str
    seed: int
    renderer: str
    dir: Path
    port: int
    env_set: dict[str, str]
    command: str

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["env_set"] = masked_env(self.env_set)
        return json.loads(json.dumps(d, default=str))


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text).strip("_") or "task"


def plan_benchmark(cfg: Config, round_dir: Path) -> list[BenchmarkEpisodePlan]:
    """Expand ``[[benchmark.jobs]]`` into per-episode execution plans across configured devices."""
    m = cfg.machine
    slots = len(m.devices) * m.episodes_per_device
    plans: list[BenchmarkEpisodePlan] = []
    index = 0
    for job in cfg.task.jobs:
        for seed in job.seeds:
            slot = index % slots
            device = m.devices[slot // m.episodes_per_device]
            port = m.base_port + PORT_STRIDE * slot
            ep_name = f"ep{index:03d}-{_slug(job.benchmark)}-{_slug(job.task)}-s{seed}"
            ep_dir = round_dir / ep_name
            env = {
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "4",
                "OPENBLAS_NUM_THREADS": "4",
                "MKL_NUM_THREADS": "4",
                "STEWARD_BENCH_RENDERER": job.renderer,
                "STEWARD_RSI_BENCHMARK": job.benchmark,
                "STEWARD_RSI_TASK": job.task,
                "STEWARD_RSI_SEED": str(seed),
                "STEWARD_RSI_OUT": str(ep_dir),
                "STEWARD_RSI_PORT": str(port),
                "STEWARD_RECEIPT_LOG_DIR": str(ep_dir / "receipts"),
                **device_env(cfg, device),
                **m.env,
                **job.env,
            }
            if cfg.controller.provider == "openai_compat" and cfg.controller.model:
                env["OPENAI_MODEL"] = cfg.controller.model
            if m.segmentation_configs:
                env["STEWARD_SEGMENTATION_CONFIG"] = m.segmentation_configs[m.devices.index(device)]
            fmt = {
                "benchmark": job.benchmark,
                "task": job.task,
                "seed": seed,
                "device": device,
                "port": port,
                "out": str(ep_dir),
                "renderer": job.renderer,
                "python": m.python,
                "repo_root": str(cfg.repo_root),
            }
            cmd = job.command.format(**fmt)
            plans.append(BenchmarkEpisodePlan(
                index=index, slot=slot, device=device, benchmark=job.benchmark, task=job.task,
                seed=seed, renderer=job.renderer, dir=ep_dir, port=port, env_set=env, command=cmd,
            ))
            index += 1
    return plans


def dry_run_benchmark_text(cfg: Config, plans: list[BenchmarkEpisodePlan]) -> str:
    m = cfg.machine
    lines = [
        f"task_backend=benchmark machine={m.backend} devices={m.devices} "
        f"episodes_per_device={m.episodes_per_device} wall_minutes={m.wall_minutes} "
        f"episodes={len(plans)} controller={cfg.controller.provider}",
        f"cwd: {cfg.repo_root}",
    ]
    if cfg.controller.provider == "openai_compat":
        lines.append(f"controller_upstream: {cfg.controller.base_url} model={cfg.controller.model or '<passthrough>'}")
    for p in plans:
        lines += [
            "",
            f"[{p.index}] {p.dir.name}  benchmark={p.benchmark} task={p.task} seed={p.seed} "
            f"device={p.device} port={p.port} renderer={p.renderer}",
            "  env: " + " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(masked_env(p.env_set).items())),
            f"  cmd: {p.command}",
        ]
    return "\n".join(lines) + "\n"


def _run_one(cfg: Config, p: BenchmarkEpisodePlan, stop_event: threading.Event,
             pids_file: Path, pids_lock: threading.Lock) -> dict:
    t0 = time.monotonic()
    p.dir.mkdir(parents=True, exist_ok=True)
    (p.dir / "logs").mkdir(exist_ok=True)
    (p.dir / "receipts").mkdir(exist_ok=True)
    log_path = p.dir / "logs" / "runner.log"
    env = dict(os.environ)
    env.update(p.env_set)

    bridge: OpenAIBridgeServer | None = None
    if cfg.controller.provider == "openai_compat":
        key, _ = resolve_controller_key(cfg.controller)
        trace_path = (p.dir / "trace.jsonl") if cfg.controller.record_traces else None
        bridge = OpenAIBridgeServer(BridgeConfig(
            upstream_base_url=cfg.controller.base_url,
            model=cfg.controller.model,
            api_key=key.reveal(),
            reasoning_effort=cfg.controller.reasoning_effort,
            timeout_s=cfg.controller.timeout_s,
            trace_path=trace_path,
        )).start()
        patch_path = p.dir / "controller_patch.yml"
        patch_path.write_text(harness_model_patch(bridge.base_url, cfg.controller.model,
                                                  api_key_env=CONTROLLER_KEY_ENV), encoding="utf-8")
        env.update({
            "STEWARD_RSI_BRIDGE_URL": bridge.base_url,
            "OPENAI_BASE_URL": bridge.base_url,
            "STEWARD_RSI_MODEL_PATCH": str(patch_path),
            CONTROLLER_KEY_ENV: PROXY_PLACEHOLDER_KEY,
            "OPENAI_API_KEY": PROXY_PLACEHOLDER_KEY,
        })

    end_reason = "completed"
    rc = -1
    proc: subprocess.Popen | None = None
    deadline = t0 + cfg.machine.wall_minutes * 60.0
    try:
        with log_path.open("w", encoding="utf-8") as logf:
            proc = subprocess.Popen(
                ["bash", "-c", p.command],
                cwd=cfg.repo_root,
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            with pids_lock:
                with pids_file.open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps({"episode": p.dir.name, "pid": proc.pid, "pgid": proc.pid}) + "\n")
            while True:
                rc = proc.poll()
                if rc is not None:
                    if rc != 0:
                        end_reason = f"exit_{rc}"
                    break
                if stop_event.is_set():
                    end_reason = "interrupted"
                    stop_group(proc.pid)
                    break
                if time.monotonic() >= deadline:
                    end_reason = "wall_limit"
                    stop_group(proc.pid)
                    break
                time.sleep(0.25)
    finally:
        if proc is not None and proc.poll() is None:
            stop_group(proc.pid)
        if bridge is not None:
            bridge.stop()

    wall_s = round(time.monotonic() - t0, 2)
    record = {
        "run": p.dir.name,
        "benchmark": p.benchmark,
        "task": p.task,
        "seed": p.seed,
        "device": p.device,
        "port": p.port,
        "renderer": p.renderer,
        "returncode": rc,
        "endReason": end_reason,
        "wallS": wall_s,
        "hasTrace": (p.dir / "trace.jsonl").is_file(),
    }
    (p.dir / "episode.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def execute_benchmark(cfg: Config, plans: list[BenchmarkEpisodePlan], round_dir: Path) -> list[dict]:
    """Run all planned benchmark episodes respecting per-device concurrency and wall limits."""
    check_round_dir(round_dir)
    round_dir.mkdir(parents=True, exist_ok=True)
    (round_dir / "plan.json").write_text(
        json.dumps([p.to_dict() for p in plans], indent=1) + "\n", encoding="utf-8"
    )
    pids_file = round_dir / "pids.jsonl"
    pids_lock = threading.Lock()
    stop_event = threading.Event()
    slots = len(cfg.machine.devices) * cfg.machine.episodes_per_device
    slot_queues: dict[int, list[BenchmarkEpisodePlan]] = {s: [] for s in range(slots)}
    for p in plans:
        slot_queues[p.slot].append(p)

    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)

    def _on_signal(_signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    results: list[dict] = []
    try:
        def _worker(slot_plans: list[BenchmarkEpisodePlan]) -> list[dict]:
            out = []
            for ep in slot_plans:
                if stop_event.is_set():
                    break
                out.append(_run_one(cfg, ep, stop_event, pids_file, pids_lock))
            return out

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, slots)) as pool:
            futs = [pool.submit(_worker, q) for q in slot_queues.values() if q]
            for fut in concurrent.futures.as_completed(futs):
                results.extend(fut.result())
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)

    results.sort(key=lambda r: r["run"])
    return results
