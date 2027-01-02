"""Exercise renderer selection before an adapter acquires a simulator or a device."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
PORTS = ROOT / "benchmarks/robot_ports"


@pytest.mark.parametrize(("group", "expected"), [
    ("libero", "t4"), ("libero-plus", "t4"), ("libero_pro", "t4"), ("robocasa", "t4"),
    ("metaworld", "t4"), ("aloha", "t4"), ("vlabench", "t4"), ("molmospaces", "t4"),
    ("robotwin", "t4"), ("calvin", "native"),
])
def test_port_auto_matches_launcher(monkeypatch, tmp_path, group, expected):
    monkeypatch.syspath_prepend(str(PORTS))
    import renderer_factory as rf

    icd = tmp_path / "lvp.json"
    icd.write_text(json.dumps({"ICD": {"library_path": "libvulkan_lvp.so"}}))
    env = dict(NPU_DEVICE="2", STEWARD_LAVAPIPE_ICD=str(icd))
    with patch.dict(os.environ, env, clear=True), patch.object(sys, "platform", "linux"):
        if expected == "native":
            with pytest.warns(RuntimeWarning, match="no automatic"):
                rf.configure_port(group)
        else:
            rf.configure_port(group)
        assert os.environ["STEWARD_BENCH_RENDERER"] == expected
        assert os.environ["STEWARD_RENDER_REQUESTED"] == "auto"
        if expected == "t4":
            assert os.environ["STEWARD_RENDER_PIPELINE"] == ("t4" if group == "robotwin" else "t5")
        assert (os.getenv("STEWARD_RENDER_FALLBACK") == "cpu") == (expected == "t4")
        rf.configure_port(group)
        assert os.environ["STEWARD_RENDER_REQUESTED"] == "auto"


@pytest.mark.parametrize(("version", "expected"), [
    ("t2", "npu_tex"), ("t3", "t3_pre93"), ("t4", "t4"), ("t6", "t4"), ("tex_lit", "tex_lit"), ("native", "native"),
])
def test_direct_pins_clear_inherited_recovery(monkeypatch, version, expected):
    monkeypatch.syspath_prepend(str(PORTS))
    import renderer_factory as rf

    env = dict(NPU_DEVICE="1", STEWARD_BENCH_RENDERER=version, STEWARD_RENDER_FALLBACK="cpu")
    with patch.dict(os.environ, env, clear=True):
        rf.configure_port("robotwin")
        assert os.environ["STEWARD_BENCH_RENDERER"] == expected
        assert "STEWARD_RENDER_FALLBACK" not in os.environ
        assert os.environ["STEWARD_RENDER_PIPELINE"] == version


def test_direct_t5_rejects_unsupported_port(monkeypatch):
    monkeypatch.syspath_prepend(str(PORTS))
    import renderer_factory as rf

    env = dict(NPU_DEVICE="1", STEWARD_BENCH_RENDERER="t5")
    with patch.dict(os.environ, env, clear=True), pytest.raises(ValueError, match="No T5"):
        rf.configure_port("robotwin")


def test_direct_missing_device_warns_and_uses_native(monkeypatch):
    monkeypatch.syspath_prepend(str(PORTS))
    import renderer_factory as rf

    with patch.dict(os.environ, {}, clear=True), pytest.warns(RuntimeWarning, match="NPU_DEVICE"):
        rf.configure_port("libero")
        assert os.environ["STEWARD_BENCH_RENDERER"] == "native"


@pytest.mark.parametrize("profile", ["api", "4b", "180b_quant"])
def test_eight_card_jobs_inherit_task_version(profile):
    config = tomllib.loads((ROOT / f"rsi/profiles/npu_8card_{profile}.toml").read_text(encoding="utf-8"))
    assert config["task"]["renderer"] == "auto"
    for job in config["benchmark"]["jobs"]:
        assert "renderer" not in job and "STEWARD_BENCH_RENDERER" not in job.get("env", {})


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Ascend launcher")
@pytest.mark.parametrize("version", ["auto", "t3"])
def test_shell_passes_default_or_pin_without_starting_services(tmp_path, version):
    jobs = tmp_path / "jobs.txt"
    jobs.write_text('echo "$STEWARD_BENCH_RENDERER $NPU_DEVICE"\n')
    env = dict(PATH=os.environ["PATH"], RENDER_CARDS="2")
    if version != "auto":
        env["STEWARD_BENCH_RENDERER"] = version
    subprocess.run(["bash", str(PORTS / "launch_npu_8card.sh"), "--jobs-file", str(jobs), "--no-sam3",
                    "--out-dir", str(tmp_path)], env=env, check=True, timeout=15)
    assert (tmp_path / "logs/job_1_card2.log").read_text().strip() == f"{version} 2"


@pytest.mark.parametrize(("backend", "expected"), [
    ("cpu", "mujoco-cpu"), ("cpu-usd", "mujoco-cpu-usd-tex-lit"), ("isaac-npu", "ascend-t2-isaac-npu"),
])
def test_robodojo_smoke_keeps_backend_renderer_and_rejects_t4(tmp_path, monkeypatch, backend, expected):
    from argparse import Namespace
    from contextlib import nullcontext

    from steward import benchmark, windows_benchmark

    result = dict(scenario="bench:robodojo", params={"backend": backend}, mode="smoke", renderer="auto")
    spec = dict(body="robodojo-arx-x5", python="python", port=["port.py"])
    args = Namespace(bench_timeout=10)
    monkeypatch.setattr(benchmark, "_free_port", lambda: 12345)
    monkeypatch.setattr(benchmark, "_connect", lambda *args: "http://localhost")
    monkeypatch.setattr(windows_benchmark, "smoke", lambda *args: None)
    (tmp_path / "smoke.json").write_text('{"pass":true}')

    def adapter(command, root, env, log):
        assert env["STEWARD_BENCH_RENDERER"] == expected
        assert env["STEWARD_RENDER_REQUESTED"] == "auto"
        return nullcontext()

    monkeypatch.setattr(benchmark, "_adapter", adapter)
    assert benchmark._episode(args, tmp_path, spec, tmp_path, result)["status"] == "smoke_passed"
    assert result["renderer"] == expected and result["renderer_requested"] == "auto"
    with pytest.raises(benchmark.BenchmarkError, match="cannot provide renderer t4"):
        benchmark._episode(args, tmp_path, spec, tmp_path, dict(result, renderer="t4"))
