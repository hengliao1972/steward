"""Exercise the optional simulator recorder and the real CLI with a tiny deterministic port."""

import json
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from steward.cli import main
from steward.net import HttpError
from steward.world.benchmark_console import BenchmarkConsole

from steward import benchmark

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the simulator recording adapter runs on Linux")

PORT = """
import argparse,json,os
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from types import SimpleNamespace
import numpy as np

class RoboCasaPort:
    def __init__(self):
        self.steps=0
        self.success_step=None
        self.d=SimpleNamespace(time=0.)
        self.cameras={k:(16,16) for k in ("left","right","hand")}
    def sensors(self):
        return {"cameras":[{"id":k,"intrinsics":{"height":16,"width":16,"fovy":60}} for k in self.cameras]}
    def kinematics(self):
        return {"reference_camera":"left","camera_axes":"opencv","views":{
            k:{"camera_to_reference":np.eye(4).tolist()} for k in self.cameras}}
    def proprioception(self):
        return {"joints":{"x":1},"tcpInBase":{"p":[0,0,self.steps],"q":[1,0,0,0]},
                "gripper":{"state":"closed","holding":False,"fingerQpos":[0,0]}}
    def image(self,cam):
        return np.full((16,16,3),self.steps*100,dtype=np.uint8),np.full((16,16),self.steps+0.5)
    def command(self,cmd):
        return {"ok":True}
    def _action(self):
        return np.arange(12,dtype=float)+self.steps
    def _score(self):
        self.success_step=self.steps if self.steps==2 and os.environ['TEST_SUCCESS']=='1' else None
    def drive(self):
        for cmd in [{"gripper":"close"},{"base":[1,0,0]}]:
            self.command(cmd)
            self._action()
            self.steps+=1
            self.d.time+=0.05
            self._score()
        self.command({"base":[0,0,0]})

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path)
    ap.add_argument("--port",type=int)
    args=ap.parse_args()
    port=RoboCasaPort()
    np.save(args.out/"state0.npy",np.array([1.,2.]))
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=="/drive":port.drive()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"embodiment":"robocasa-panda-omron","steps":port.steps,
                                         "success_step":port.success_step}).encode())
    server=HTTPServer(("127.0.0.1",args.port),Handler)
    print("robot port up on 127.0.0.1:"+str(args.port),flush=True)
    server.serve_forever()

if __name__=="__main__":main()
"""


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    folder = tmp_path / "adapters"
    folder.mkdir()
    (folder / "robocasa_port.py").write_text(PORT)
    out = tmp_path / "runs"
    root = tmp_path / "data"
    spec = {"python": sys.executable, "body": "robocasa-panda-omron", "port": ["{python}", "-u", "robocasa_port.py"]}
    monkeypatch.setattr(benchmark, "_catalog", lambda args: (folder, {"robocasa": spec}, None))
    monkeypatch.setattr(
        benchmark,
        "_select",
        lambda *args: [
            {
                "scenario": "bench:robocasa",
                "benchmark": "robocasa",
                "split": "train",
                "splitVersion": "v2",
                "index": 0,
                "params": {"task": "Example", "split": "pretrain", "seed": "3"},
                "manifestSha256": "abc",
            }
        ],
    )
    monkeypatch.setattr(benchmark, "default_root", lambda: root)

    def drive(args, proc, log, url, body, mode, capture):
        if capture:
            chat = SimpleNamespace(controller="robot-1")
            capture.attach(chat)
            chat.benchmark_tools.append(
                (
                    time.monotonic_ns(),
                    {"type": "tool_call", "callId": "id", "tool": "place", "input": {"object": "cup"}},
                )
            )
        with benchmark.urlopen(url + "/drive", timeout=5) as response:
            assert response.status == 200
            score = json.load(response)
        success = score["success_step"] is not None
        if capture:
            chat.benchmark_tools.append(
                (time.monotonic_ns(), {"type": "tool_result", "callId": "id", "status": "completed", "result": "ok"})
            )
        return {
            "status": "passed" if success else "incomplete",
            "eval": {
                "success": success,
                "official_comparable": True,
                "steps": score["steps"],
                "success_step": score["success_step"],
                "task": "Example",
                "split": "pretrain",
                "seed": 3,
                "style_id": 1,
                "layout_id": 2,
                "lang": "Arrange the cup",
                "body": body,
                "horizon_steps": 10,
                "control_freq": 20,
            },
        }

    monkeypatch.setattr(benchmark, "_drive", drive)

    def launch(*options, success=True):
        spec["env"] = {"TEST_SUCCESS": str(int(success))}
        rc = main(
            [
                "--root",
                str(out),
                "up",
                "--scenario",
                "bench:robocasa",
                "--split",
                "train",
                "--bench-mode",
                "agent",
                "--bench-timeout",
                "10",
                *options,
            ]
        )
        files = list(out.rglob("result.json"))
        result = json.loads(max(files, key=lambda f: f.stat().st_mtime_ns).read_text()) if files else {}
        assert not list(out.rglob(".capture-*"))
        return rc, result

    return launch, root


def test_no_recorder_or_dataset_by_default(run, monkeypatch, capsys):
    launch, root = run
    monkeypatch.setenv("PATH", "")
    rc, result = launch()
    assert rc == 0 and "trajectory" not in result and not root.exists()
    assert launch("--save-failed-trajectory")[0] == 2
    assert "--save-failed-trajectory requires --save-trajectory" in capsys.readouterr().err
    assert launch("--trajectory-root", str(root))[0] == 2
    assert launch("--save-trajectory")[0] == 2
    assert not root.exists()


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_live_agent_writes_only_verified_successes_and_keeps_same_minute_siblings(run, monkeypatch, tmp_path):
    import numpy as np
    from steward.trajectory import dataset

    launch, root = run
    monkeypatch.setattr(dataset, "save_minute", lambda: "2026-12-21T10:02+08:00")
    for flags in (["--save-trajectory"], ["--save-trajectory", "--trajectory-root", str(root)]):
        rc, result = launch(*flags)
        assert rc == 0 and result["trajectory"]["status"] == "saved"
    items = dataset.rows(root / "manifest.jsonl")
    assert [x["ordinal"] for x in items] == [1, 2]
    assert items[0]["episode_id"] != items[1]["episode_id"]
    for item in items:
        ep = root / item["path"]
        assert ep.parent == root / "robocasa_train/Example" and ep.name == "20261221-1002_" + item["episode_id"]
        assert len(list(ep.iterdir())) == 7
        with np.load(ep / "trajectory.npz", allow_pickle=False) as z:
            assert z["action"].shape == (2, 12)
            assert z["depth_mm"][:, 0, 0, 0].tolist() == [500, 1500, 2500]
            assert z["success"].tolist() == [False, False, True]
        tree = dataset.read(ep / "annotations.json")
        assert tree["terminal_command_rows"] == [2]
        assert {n["level"] for n in tree["segments"]} == {"task", "subtask", "skill", "primitive"}
        assert tree["segments"][1]["tool_rows"] == [0]
        assert dataset.rows(ep / "tool_calls.jsonl")[0]["feedback"] == "ok"
    dataset.verify(root)
    other = tmp_path / "other"
    rc, result = launch("--save-trajectory", "--trajectory-root", str(other), success=False)
    assert rc == 1 and result["trajectory"]["status"] == "skipped" and not other.exists()


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_opt_in_appends_failed_attempts_without_changing_scores(run):
    import numpy as np
    from steward.trajectory import dataset

    launch, root = run
    flags = ["--save-trajectory", "--save-failed-trajectory"]
    assert launch(*flags)[0] == 0
    rc, result = launch(*flags, success=False)
    assert rc == 1 and result["status"] == "incomplete" and result["eval"]["success"] is False
    assert result["trajectory"]["status"] == "saved"
    rows = dataset.rows(root / "manifest.jsonl")
    assert [(r["ordinal"], r["success"]) for r in rows] == [(1, True), (2, False)]
    ep = root / rows[1]["path"]
    assert str(ep) == result["trajectory"]["path"] and ep.parent == (root / rows[0]["path"]).parent
    meta = dataset.read(ep / "metadata.json")
    assert meta["success"] is False and meta["success_step"] is None
    tree = dataset.read(ep / "annotations.json")
    assert tree["segments"][0]["success"] is False
    assert tree["segments"][1]["task_success_at_end"] is False
    assert dataset.rows(ep / "tool_calls.jsonl")[0]["tool"] == "place"
    with np.load(ep / "trajectory.npz", allow_pickle=False) as trajectory:
        assert trajectory["success"].tolist() == [False, False, False]
        assert trajectory["action"].shape == (2, 12)
    dataset.verify(root)
    with pytest.raises(ValueError, match="success step"):
        dataset.verify_episode(ep, meta | {"success_step": 2})


@pytest.mark.parametrize("outcome", [{"status": "stopped"}, {"status": "incomplete", "eval": {"steps": 0}}])
def test_failure_opt_in_skips_stopped_or_empty_runs(run, monkeypatch, outcome):
    launch, root = run
    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(benchmark, "_drive", lambda *args: outcome)
    rc, result = launch("--save-trajectory", "--save-failed-trajectory")
    assert rc != 0 and result["trajectory"]["status"] == "skipped" and not root.exists()


def test_failure_opt_in_does_not_publish_an_agent_error(run, monkeypatch):
    launch, root = run
    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(benchmark, "_drive", Mock(side_effect=benchmark.BenchmarkError("agent unavailable")))
    rc, result = launch("--save-trajectory", "--save-failed-trajectory")
    assert rc == 1 and result["status"] == "error" and not root.exists()


@pytest.mark.parametrize(
    "score", [{"success": True, "official_comparable": True}, {"success": False, "official_comparable": False}]
)
def test_failure_opt_in_rejects_inconsistent_or_unofficial_scores(run, monkeypatch, score):
    launch, root = run
    monkeypatch.setattr(shutil, "which", lambda name: name)
    outcome = {"status": "incomplete", "eval": score | {"steps": 2}}
    monkeypatch.setattr(benchmark, "_drive", lambda *args: outcome)
    rc, result = launch("--save-trajectory", "--save-failed-trajectory")
    assert rc == 1 and result["status"] == "incomplete" and result["trajectory"]["status"] == "error"
    assert "invalid official result" in result["trajectory"]["error"] and not root.exists()


def test_recording_error_preserves_verdict_without_publishing(run, monkeypatch):
    from steward.trajectory import dataset

    launch, root = run
    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(dataset, "encode", Mock(side_effect=OSError("encoder unavailable")))
    rc, result = launch("--save-trajectory")
    assert rc == 1 and result["eval"]["success"] and result["status"] == "passed"
    assert result["trajectory"]["status"] == "error"
    assert not list(root.iterdir())


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_failed_manifest_update_keeps_the_original_episode_and_index(run, monkeypatch):
    from steward.trajectory import dataset

    launch, root = run
    assert launch("--save-trajectory")[0] == 0
    manifest = root / "manifest.jsonl"
    before = manifest.read_bytes()
    write = dataset.write

    def fail_index(path, content):
        if path == manifest:
            raise OSError("Cannot replace manifest")
        write(path, content)

    monkeypatch.setattr(dataset, "write", fail_index)
    rc, result = launch("--save-trajectory")
    assert rc == 1 and result["trajectory"]["status"] == "error"
    assert manifest.read_bytes() == before and len(dataset.scan(root)) == 1
    assert not list(root.glob(".stage-*"))
    dataset.verify(root)


def test_doro_tool_feedback_matches_the_evaluated_instruction(tmp_path):
    from steward.trajectory import dataset, live

    memory = tmp_path / "task.jsonl"
    instruction = "Close the left drawer."
    task = {"type": "task", "version": "v9"}
    request = {"type": "input", "message": [{"type": "text", "text": instruction}]}
    call = {"type": "tool-call", "id": "c1", "name": "Execute", "arguments": '{"step":1}'}
    decision = {"type": "decision", "step": 1, "content": [call]}
    reply = {
        "type": "feedback",
        "call": "c1",
        "status": "completed",
        "content": [{"type": "image", "data": "omitted"}, {"type": "text", "text": '{"started":0,"finished":0.1}'}],
    }
    dataset.write(memory, dataset.as_lines([task, request, {"type": "model_call"}, decision, reply]))
    capture = live.Capture()
    agent = SimpleNamespace(doro_task=SimpleNamespace(memory=memory), doro_outcome={"model": "test"})
    capture.attach(SimpleNamespace(controller="doro-bot", agents={"robot": agent}))
    frames = [{"time": i * 0.05, "monotonic_ns": i * 50_000_000} for i in range(3)]
    with pytest.raises(ValueError, match="instruction differs"):
        capture.decisions(frames, "Close the right drawer.")
    calls, events, info = capture.decisions(frames, instruction)
    assert info == {"controller": "doro-bot", "version": "v9", "model": "test", "calls": 1}
    assert calls[0]["arguments"] == {"step": 1}
    assert calls[0]["feedback"] == reply["content"][1]["text"]
    assert events == [{"row": 0, "start_step": 0, "end_step": 2, "timing": "simulation_clock"}]
    with pytest.raises(ValueError, match="sensitive"):
        live.clean({"feedback": "Authorization: Bearer secret"})


def test_libero_instrumentation_preserves_planar_bridge_and_scene_selectors(tmp_path):
    from steward.trajectory import live

    command = [sys.executable, "-u", "adapters/planar_bridge.py", "libero_port", "--task-id", "8"]
    args, env = live.instrument(command, {"LB_IMG": "128"}, "libero", tmp_path)
    assert args[:2] + args[3:] == command
    assert env == {"LB_IMG": "128", "STEWARD_CAPTURE_DIR": str(tmp_path)}
    with pytest.raises(ValueError, match="standard"):
        live.instrument([sys.executable, "other_port.py"], {}, "libero", tmp_path)


def test_console_accepts_only_boolean_opt_in_for_supported_agent_runs(tmp_path, monkeypatch):
    panel = BenchmarkConsole(tmp_path)
    monkeypatch.setattr(
        panel,
        "catalog",
        lambda: {
            "groups": {"libero": {"splits": {"train": [{}]}, "missing": [], "portOnly": False}},
            "requiresLinux": False,
            "revision": "abc",
        },
    )
    req = {"benchmark": "libero", "split": "train", "mode": "agent", "revision": "abc", "index": 0}
    for bad in (
        {"saveTrajectory": 1},
        {"saveFailedTrajectory": True},
        {"saveTrajectory": False, "saveFailedTrajectory": True},
        {"saveTrajectory": True, "saveFailedTrajectory": 1},
        {"saveTrajectory": True, "mode": "smoke"},
        {"saveTrajectory": True, "benchmark": "calvin"},
    ):
        with pytest.raises(HttpError):
            panel.start(req | bad)

    def completed(args, **kwargs):
        failed = "--save-failed-trajectory" in args
        row = {"scenario": "bench:libero", "status": "incomplete" if failed else "passed"}
        if "--save-trajectory" in args:
            row["trajectory"] = {"status": "saved", "path": "ok"}
        kwargs["stdout"].write((json.dumps(row) + "\n").encode())
        return SimpleNamespace(poll=lambda: int(failed), returncode=int(failed))

    popen = Mock(side_effect=completed)
    monkeypatch.setattr(benchmark.subprocess, "Popen", popen)
    for opt in (
        {},
        {"saveTrajectory": False},
        {"saveTrajectory": True},
        {"saveTrajectory": True, "saveFailedTrajectory": False},
        {"saveTrajectory": True, "saveFailedTrajectory": True},
    ):
        panel.start(req | opt)
        assert ("--save-trajectory" in popen.call_args.args[0]) == bool(opt.get("saveTrajectory"))
        assert ("--save-failed-trajectory" in popen.call_args.args[0]) == bool(opt.get("saveFailedTrajectory"))
        status = panel.status()
        assert status["status"] == ("incomplete" if opt.get("saveFailedTrajectory") else "passed")
        if opt.get("saveTrajectory"):
            assert status["trajectory"]["path"] == "ok"
        else:
            assert "trajectory" not in status
