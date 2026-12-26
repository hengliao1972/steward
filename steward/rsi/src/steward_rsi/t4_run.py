"""One private Ascend worker for sequential MuJoCo validation episodes on Linux."""

import os
import socket
import subprocess
import sys
import warnings
from dataclasses import replace


_MUJOCO_PORTS = frozenset({
    "libero", "libero_plus", "libero_pro", "robocasa", "metaworld", "aloha", "vlabench", "molmospaces",
})


class T4Run:
    """The controller owns the worker. Only the current port inherits a task socket."""

    def __init__(self):
        self.worker = None
        self.control = None
        self.profile = None

    def _start(self, cfg):
        env = {**os.environ, **cfg.port_env}
        for key in ("DEEPSEEK_API_KEY", "STEWARD_VLM_API_KEY", "OPENAI_API_KEY", "STEWARD_RSI_CONTROLLER_KEY"):
            env.pop(key, None)
        card = env.get("NPU_DEVICE", "")
        if not card.isdecimal():
            raise ValueError("T4 requires one NPU_DEVICE")
        env["ASCEND_RT_VISIBLE_DEVICES"] = card
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        if env.get("STEWARD_RENDER_SIDECAR") != "0":
            for name in ("PYTHONPATH", "LD_LIBRARY_PATH"):
                if env.get("LB_SIDE_" + name):
                    env[name] = env["LB_SIDE_" + name]
        python = env.get("STEWARD_NPU_TEX_PYTHON") or env.get("STEWARD_NPU_PYTHON") or sys.executable
        profile = (python, {k: v for k, v in env.items()
                            if k.startswith(("STEWARD_NPU_", "ASCEND_", "STEWARD_ASCENDSIM_", "STEWARD_MUJOCO_"))
                            or k in ("PYTHONPATH", "LD_LIBRARY_PATH", "NPU_DEVICE")})
        if self.worker is not None and self.profile == profile:
            if self.worker.poll() is not None:
                raise RuntimeError(f"T4 worker exited with code {self.worker.returncode}")
            return
        self.close()
        self.control, peer = socket.socketpair()
        with peer:
            self.worker = subprocess.Popen(
                [python, "-m", "steward_npu.renderer_tex.worker", "--session"],
                cwd=cfg.repo_root, env=env, stdin=peer, stdout=subprocess.DEVNULL,
            )
        self.profile = profile

    def episode(self, cfg, run_episode):
        if cfg.bench not in _MUJOCO_PORTS or cfg.port_env.get("STEWARD_BENCH_RENDERER") != "t4":
            self.close()
            return run_episode(cfg)
        try:
            self._start(cfg)
            client, peer = socket.socketpair()
            try:
                with peer:
                    if socket.send_fds(self.control, [b"T"], [peer.fileno()]) != 1:
                        raise RuntimeError("Could not send the T4 task channel to the worker")
            except BaseException:
                client.close()
                raise
        except (OSError, RuntimeError) as exc:
            self.close()
            if cfg.port_env.get("STEWARD_RENDER_FALLBACK") != "cpu":
                raise
            warnings.warn(f"T4 session unavailable ({exc}), using CPU for this episode", RuntimeWarning)
            env = dict(cfg.port_env, STEWARD_BENCH_RENDERER="native", STEWARD_RENDER_FAILURE=type(exc).__name__)
            return run_episode(replace(cfg, port_env=env))
        with client:
            return run_episode(replace(cfg, t4_fd=client.fileno()))

    def close(self):
        if self.control is not None:
            self.control.close()
            self.control = None
        if self.worker is not None:
            try:
                self.worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.worker.terminate()
                try:
                    self.worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.worker.kill()
                    self.worker.wait()
            self.worker = None
