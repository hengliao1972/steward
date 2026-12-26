"""Exercise the real task channels and load protocol with CPU stand-ins for Ascend."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _worker():
    from steward_npu.renderer_tex import worker

    assert "DEEPSEEK_API_KEY" not in os.environ
    modules = {name: Mock() for name in ("torch", "torch_npu", "proxy2real_render.pipeline",
                                         "proxy2real_render.scene", "steward_npu.renderer_tex.mujoco_pbr")}
    modules["torch"].npu.get_device_properties.return_value.total_memory = 1 << 30
    with patch.dict(sys.modules, modules):
        worker.main()


def _client():
    from steward_npu.renderer_tex import tex_renderer as tr

    worker = tr._get_worker(t4=True)
    try:
        print(json.dumps(tr._load_scene(worker, "t4:" + sys.argv[2], "pack.npz", "texpack.npz", 1, t4=True)))
    finally:
        tr.shutdown_worker()


@dataclass
class _Config:
    repo_root: Path
    port_env: dict
    bench: str = "libero"
    t4_fd: int | None = None


@unittest.skipUnless(hasattr(socket, "send_fds"), "Linux descriptor passing")
class T4SessionTests(unittest.TestCase):
    def test_independent_clients_share_one_resident_scene_and_release_on_error(self):
        with patch.object(sys, "path", [str(ROOT / "rsi/src"), *sys.path]):
            from steward_rsi.t4_run import T4Run

        popen = subprocess.Popen
        script = str(Path(__file__).resolve())

        def start(command, **kwargs):
            if command[1] == script:
                return popen(command, **kwargs)
            self.assertEqual(command[1:], ["-m", "steward_npu.renderer_tex.worker", "--session"])
            return popen([sys.executable, script, "--session"], **kwargs)

        def task(cfg):
            env = {**os.environ, **cfg.port_env, "STEWARD_T4_FD": str(cfg.t4_fd)}
            child = subprocess.run([sys.executable, script, "client", key], pass_fds=(cfg.t4_fd,), env=env,
                                   cwd=cfg.repo_root, stdout=subprocess.PIPE, timeout=30, check=True)
            return json.loads(child.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vendor = root / "op_api/lib"
            vendor.mkdir(parents=True)
            (vendor / "libcust_opapi.so").touch()
            np.savez(root / "pack.npz", tri_geom=np.array([0, 1]))
            cfg = _Config(root, dict(NPU_DEVICE="0", STEWARD_NPU_TEX_VENDOR=tmp, STEWARD_BENCH_RENDERER="t4",
                                     DEEPSEEK_API_KEY="test", PYTHONPATH=os.pathsep.join(
                                         (str(ROOT / "npu/src"), os.getenv("PYTHONPATH", "")))))
            with self.assertRaisesRegex(ValueError, "cancel"), closing(T4Run()) as run, patch("subprocess.Popen", start):
                pids = set()
                for cfg.bench, key, hit in (("libero", "A", False), ("libero_plus", "A", True),
                                            ("libero_pro", "B", False), ("metaworld", "A", False),
                                            ("aloha", "C", False), ("vlabench", "D", False),
                                            ("molmospaces", "E", False)):
                    timing = run.episode(cfg, task)
                    self.assertEqual(timing["resident_hit"], hit)
                    self.assertEqual(timing["worker_pid"], run.worker.pid)
                    pids.add(run.worker.pid)
                self.assertEqual(len(pids), 1)
                previous = run.worker
                cfg.port_env["STEWARD_NPU_HBM_BUDGET_MB"] = "512"
                cfg.bench = "robocasa"
                self.assertFalse(run.episode(cfg, task)["resident_hit"])
                self.assertEqual(previous.returncode, 0)
                proc = run.worker
                self.assertIsNot(proc, previous)
                raise ValueError("cancel")
            self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["--session"]:
        _worker()
    elif sys.argv[1:2] == ["client"]:
        _client()
    else:
        unittest.main()
