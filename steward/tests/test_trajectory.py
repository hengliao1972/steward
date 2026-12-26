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

    agent_chat = None

    def drive(args, proc, log, url, body, mode, capture):
        if capture:
            chat = agent_chat or SimpleNamespace(controller="robot-1")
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

    def launch(*options, success=True, chat=None):
        nonlocal agent_chat
        agent_chat = chat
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


@pytest.fixture
def doro_memory(tmp_path):
    import zstandard
    from steward.trajectory import dataset

    home = tmp_path / "runs/example/doro-bot"
    memory = home / "doro-memory/task.jsonl"
    memory.parent.mkdir(parents=True)
    session = home / "sessions/project/session-1/session.v4.jsonl.zstd"
    session.parent.mkdir(parents=True)
    prompt = {"content": [{"type": "text", "text": "Control the robot.\n\nTrack every background job id you start."}]}
    tools = [{"name": "Observe", "parameters": {"type": "object"}}]
    events = [
        {"type": "system/message", "data": {"message": prompt}},
        {"type": "user/message", "data": {"content": [{"type": "text", "text": "/mnt/private"}]}},
        {"type": "request/header", "data": {"header": {"tools": tools}}},
    ]
    session.write_bytes(zstandard.compress(dataset.as_lines(events).encode()))
    image = {"type": "image", "attachment": {"mediaType": "image/jpeg"}}
    call = {"type": "tool-call", "id": "a", "name": "Observe", "arguments": '{"camera":"left"}'}
    reply = {"type": "feedback", "call": "a", "status": "error", "content": [{"type": "text", "text": "retry"}]}
    log = [
        {"type": "task", "version": "v9", "session": "session-1", "turn": 1},
        {"type": "model_call"},
        {"type": "input", "message": [{"type": "text", "text": "Task: Arrange the cup"}]},
        {"type": "decision", "step": 1, "content": [{"type": "text", "text": "Looking."}, call]},
        reply,
        {"type": "model_call"},
        {"type": "decision", "step": 2, "content": [call | {"id": "b"}, call | {"id": "c"}]},
        reply | {"call": "b", "status": "completed", "content": [{"type": "text", "text": "ok"}, image]},
        reply | {"call": "c"},
        {"type": "model_call"},
        {"type": "decision", "step": 3, "content": []},
    ]
    dataset.write(memory, dataset.as_lines(log))
    return memory


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_doro_recording_keeps_all_feedback_and_exports_assistant_targets(run, doro_memory, monkeypatch, capsys):
    from steward.trajectory import dataset

    launch, root = run
    agent = SimpleNamespace(doro_task=SimpleNamespace(memory=doro_memory), doro_outcome={"model": "test"})
    chat = SimpleNamespace(controller="doro-bot", agents={"robot": agent})
    assert launch("--save-trajectory", chat=chat)[0] == 0
    assert launch("--save-trajectory", "--save-failed-trajectory", success=False, chat=chat)[0] == 1
    first, second = dataset.rows(root / "manifest.jsonl")
    assert first["success"] and not second["success"]
    ep = root / first["path"]
    sample = dataset.read(ep / "conversation.json")
    messages = sample["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant", "tool", "tool"]
    assert [m["content"] for m in messages] == [
        "Control the robot.",
        "Task: Arrange the cup",
        "Looking.",
        "retry",
        None,
        "ok",
        "retry",
    ]
    assert [c["id"] for c in messages[4]["tool_calls"]] == ["b", "c"]
    assert set(sample) == {"messages"}
    assert dataset.read(root / second["path"] / "conversation.json") == sample
    tools = dataset.read(root / first["dataset"] / "tools.json")
    assert tools == [{"type": "function", "function": {"name": "Observe", "parameters": {"type": "object"}}}]
    dataset.verify(root)
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["dataset", "--root", str(root), "select", "--sft"])
    dataset.main()
    assert json.loads(capsys.readouterr().out) == {"messages": messages[:5], "tools": tools}
    messages[-1]["tool_call_id"] = "b"
    dataset.write(ep / "conversation.json", dataset.emit(sample))
    with pytest.raises(ValueError, match="feedback"):
        dataset.verify_episode(ep, dataset.read(ep / "metadata.json"), video=False)


def test_backfill_preserves_final_text_and_refuses_a_different_recording(doro_memory, tmp_path):
    from steward.trajectory import dataset, live

    log = dataset.rows(doro_memory)
    log[-1]["content"] = [{"type": "text", "text": "Done."}]
    dataset.write(doro_memory, dataset.as_lines(log))
    calls, version, count = live.doro_calls(log, "Arrange the cup")
    folder = tmp_path / "libero_train/task/episode"
    folder.mkdir(parents=True)
    dataset.write(folder / "tool_calls.jsonl", dataset.as_lines(calls))
    meta = {
        "version": version,
        "calls": count,
        "episode_id": "abc",
        "source_run": "example",
        "instruction": "Arrange the cup",
    }
    with dataset.import_conversation(tmp_path / "runs", folder, meta) as written:
        assert written
    output = folder / "conversation.json"
    original = dataset.read(output)
    assert original["messages"][-1] == {"role": "assistant", "content": "Done."}
    with dataset.import_conversation(tmp_path / "runs", folder, meta) as written:
        assert not written
    log[-1]["content"][0]["text"] = "Different."
    dataset.write(doro_memory, dataset.as_lines(log))
    with (
        pytest.raises(ValueError, match="conversation changed"),
        dataset.import_conversation(tmp_path / "runs", folder, meta),
    ):
        pytest.fail("conflicting conversation accepted")
    assert dataset.read(output) == original


def test_shared_tools_never_override_an_earlier_episode(doro_memory, tmp_path):
    from steward.trajectory import conversation, dataset, live

    log = dataset.rows(doro_memory)
    calls, version, count = live.doro_calls(log, "Arrange the cup")
    meta = {"version": version, "calls": count, "instruction": "Arrange the cup"}
    sample = conversation.build(doro_memory.parent.parent, log, meta)
    split = tmp_path / "libero_train"
    first, second = split / "task/first", split / "task/second"
    first.mkdir(parents=True)
    second.mkdir()
    tools = split / "tools.json"
    with (
        pytest.raises(OSError, match="publish failed"),
        dataset.publish_conversation(first, split, meta, calls, sample),
    ):
        raise OSError("publish failed")
    assert not tools.exists() and not (first / "conversation.json").exists()
    with dataset.publish_conversation(first, split, meta, calls, sample):
        assert dataset.load_conversation(first, meta, calls) == sample
    other = sample | {"tools": [*sample["tools"], {"type": "function", "function": {"name": "Exit"}}]}
    with (
        pytest.raises(ValueError, match="tool definitions differ"),
        dataset.publish_conversation(second, split, meta, calls, other),
    ):
        pytest.fail("conflicting tools accepted")
    assert not (second / "conversation.json").exists()
    assert dataset.load_conversation(first, meta, calls) == sample
    tools.unlink()
    with pytest.raises(ValueError, match="missing or invalid shared tools"):
        dataset.load_conversation(first, meta, calls)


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


def adapters():
    import tomllib
    from pathlib import Path

    project = Path(__file__).resolve().parents[1]
    catalog = tomllib.loads((project / "config/examples/benchmark-scenes.toml").read_text())["scene"]
    pins = json.loads((project / "src/steward/benchmark_downloads.json").read_text())
    assert set(catalog) == set(pins["groups"])
    return catalog | {
        "steward": {
            "port": ["python", "-u", "adapters/steward/episode.py", "puzzle-cat"],
            "body": "steward-bot",
            "params": {"seed": "0"},
        }
    }


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="requires FFmpeg")
@pytest.mark.parametrize("name,spec", adapters().items(), ids=list(adapters()))
def test_catalog_recordings_preserve_native_actions_and_views(name, spec, tmp_path, monkeypatch):
    """Exercise the adapter hooks, evaluator mapping, video encoding and index for every catalog entry."""
    import numpy as np
    from steward.trajectory import LIBERO_FAMILY, dataset, live
    from steward.trajectory.port import Frames, Recording, TwinRecording

    raw = tmp_path / "raw"
    raw.mkdir()
    argv, env = live.instrument(spec["port"], {}, name, raw)
    assert argv[:2] + argv[3:] == spec["port"]
    monkeypatch.setenv("STEWARD_CAPTURE_DIR", env["STEWARD_CAPTURE_DIR"])
    params = spec["params"]
    width = {
        "robocasa": 12,
        "metaworld": 4,
        "aloha": 14,
        "robotwin": 14,
        "calvin": 8,
        "vlabench": 9,
        "molmospaces": 8,
        "maniskill3": 10,
    }.get(name, 7)
    cameras = {"head": (16, 16), "wrist": (12, 20) if name == "calvin" else (16, 16)}

    class Port:
        def __init__(self):
            self.steps, self.t, self.success_step, self.success_now = 0, 0.0, None, False
            self.robot = SimpleNamespace(apply_action=lambda x: None)
            self.task = SimpleNamespace(_apply_action=lambda x: None)
            self.env = SimpleNamespace(step=lambda x: None, eval_success=False)

        def sensors(self):
            return {"cameras": [{"id": c, "intrinsics": {"height": h, "width": w}} for c, (h, w) in cameras.items()]}

        def kinematics(self):
            return {
                "reference_camera": "head",
                "camera_axes": "opencv",
                "views": {c: {"camera_to_reference": np.eye(4).tolist()} for c in cameras},
            }

        camera_calibration = kinematics

        def proprioception(self):
            body = {"joints": {"q": self.steps}}
            if name in ("robotwin", "aloha"):
                body.update(
                    grippers={"L": {"state": "open"}, "R": {"state": "closed"}}, endpose={"left": [1], "right": [2]}
                )
            else:
                body["gripper"] = {"state": "open", "holding": False}
            return body

        def image(self, cam):
            return np.full((*cameras[cam], 3), self.steps, np.uint8), np.full(cameras[cam], 0.25)

        def capture(self):
            return {c: (self.image(c)[0], self.image(c)[1] * 1000) for c in cameras}

        def _action(self):
            return np.arange(width)

        def _take(self, action):
            self.advance()
            return True

        def _dump(self):
            pass

        def advance(self):
            self.steps += 1
            self.t += self.steps / 10 if name in ("robotwin", "steward") else 0.1
            self.success_now = self.env.eval_success = self.steps == 2
            self.success_step = 2 if self.success_now else None

        def command(self, cmd):
            for _ in range(2):
                if name == "robotwin":
                    self._take(np.arange(width))
                    continue
                if name == "calvin":
                    self.robot.apply_action(((0, 1, 2), (3, 4, 5, 6), 7))
                elif name == "aloha":
                    self.env.step(np.arange(width))
                elif name == "molmospaces":
                    self.task._apply_action({"arm": np.arange(7), "gripper": [7]})
                else:
                    self._action()
                self.advance()
            self._dump()

    capture = live.Capture()
    capture.attach(SimpleNamespace(controller="robot-1"))
    capture.events.append((time.monotonic_ns(), {"type": "tool_call", "callId": "c", "tool": "move"}))
    cmd = {"joints": {"q": 2}}
    if name == "steward":
        bot = Port()
        stream = Frames(bot.sensors(), bot.kinematics())
        stream.record(0, bot.proprioception(), bot.capture().__getitem__, None, False)
        stream.command(0, cmd)
        for _ in range(2):
            bot.advance()
            stream.record(bot.t, bot.proprioception(), bot.capture().__getitem__, list(range(width)), False)
    else:
        mixin = TwinRecording if name == "robotwin" else Recording
        bot = type("Recorded", (mixin, Port), {"port_name": name.replace("-", "_") + "_port"})()
        bot.command(cmd)
    capture.events.append((time.monotonic_ns(), {"type": "tool_result", "callId": "c", "status": "completed"}))
    ev = {
        "task": params.get("task", params.get("env", "pick / item")),
        "success": True,
        "steps": 2,
        "success_step": 2,
        "official_comparable": True,
        "horizon_steps": 10,
        "lang": "Pick up the object",
        "body": spec["body"],
    }
    if name in LIBERO_FAMILY:
        ev.update(suite=params["suite"], init=int(params["init"]), task_id=int(params["task-id"]), control_freq=10)
    elif name == "robocasa":
        ev.update(split=params["split"], seed=int(params["seed"]), layout_id=1, style_id=2, control_freq=10)
    elif name == "steward":
        ev = {"scenario": "puzzle-cat", "seed": 0, "scored": True, "success": True, "steps": 150, "lang": ev["lang"]}
    elif name == "robotwin":
        ev = {
            "task": params["task"],
            "instruction": ev["lang"],
            "take_action_cnt": 2,
            "step_lim": 10,
            "success": True,
            "official_comparable": True,
            "embodiment": spec["body"],
        }
    elif name == "simplerenv":
        ev = {
            "env_name": "WidowX",
            "lang": ev["lang"],
            "max_steps": 10,
            "control_hz": 10,
            "steps": 2,
            "final": True,
            "official_comparable": True,
            "success": True,
        }
    run = {
        "benchmark": name,
        "body": spec["body"],
        "params": params,
        "splitVersion": "v1" if name == "maniskill2" else "v2",
        "split": "test" if spec.get("port_only") else "train",
        "index": 0,
        "status": "passed",
        "eval": ev,
        "mode": "serve" if spec.get("port_only") else "agent",
        "manifestSha256": "abc",
        "scenario": "bench:" + ev.get("scenario", name),
    }
    root = tmp_path / "dataset"
    live.publish(root, tmp_path, raw, run, capture)
    (row,) = dataset.rows(root / "manifest.jsonl")
    folder = root / row["path"]
    meta = dataset.read(folder / "metadata.json")
    assert meta["params"] == params and meta["action_dim"] == width and meta["initial_state_source"] == "joints[0]"
    assert row["dataset"] == name + "_" + run["split"] and row["success"]
    assert len(dataset.rows(folder / "tool_calls.jsonl")) == (0 if name == "aloha" else 1)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["action"], [np.arange(width)] * 2)
        assert z["success"].tolist() == [False, False, True]
        if name == "calvin":
            assert z[meta["depth_keys"]["wrist"]].shape == (3, 12, 20)
        else:
            assert z["depth_mm"][:, 0, 0, 0].tolist() == [250] * 3
        if name in ("robotwin", "aloha"):
            assert json.loads(z["grippers_json"][0])["L"]["state"] == "open"
            assert json.loads(z["endpose_json"][0])["right"] == [2]
        if name == "molmospaces":
            assert meta["action_channels"] == {"arm": 7, "gripper": 1}
        if name in ("robotwin", "steward"):
            assert meta["timing"] == "variable" and meta["evaluator_steps"] == (150 if name == "steward" else 2)
    with pytest.raises(ValueError, match="action size"):
        dataset.verify_episode(folder, meta | {"action_dim": width + 1}, video=False)


def test_simplerenv_waits_for_the_final_verdict(tmp_path):
    from steward.trajectory import live

    pending = {"env_name": "Example", "lang": "Pick", "final": False, "steps": 1}
    (tmp_path / "eval.json").write_text(json.dumps(pending))
    assert benchmark._score(tmp_path, initial=True)["lang"] == "Pick"
    with pytest.raises(benchmark.BenchmarkError, match="boolean success"):
        benchmark._score(tmp_path)
    run = {
        "benchmark": "simplerenv",
        "params": {},
        "status": "passed",
        "eval": pending | {"success": True, "official_comparable": True},
    }
    with pytest.raises(ValueError, match="official result"):
        live.evaluation(run, [])


@pytest.mark.parametrize("success,steps", [(True, 2), (False, 10)])
def test_port_recording_ends_on_success_or_horizon(success, steps, tmp_path, monkeypatch):
    terminal = {"steps": steps, "horizon_steps": 10, "success": success}
    monkeypatch.setattr(benchmark, "_score", Mock(side_effect=[dict(terminal, success=False, steps=0), terminal]))
    proc = SimpleNamespace(poll=lambda: None)
    result = benchmark._drive(None, proc, tmp_path, "http://127.0.0.1:1", "aloha", "serve", object())
    assert result == {"status": "passed" if success else "incomplete", "eval": terminal}


@pytest.mark.parametrize(
    "group,scenario,mode",
    [
        ("steward", "puzzle-cat", "agent"),
        ("aloha", "aloha", "serve"),
        ("calvin", "calvin", "agent"),
    ],
)
def test_console_routes_recordings_to_the_selected_port(tmp_path, monkeypatch, group, scenario, mode):
    panel = BenchmarkConsole(tmp_path)
    spec = {"splits": {"test": [{"name": scenario}]}, "portOnly": mode == "serve", "missing": []}
    monkeypatch.setattr(panel, "catalog", lambda: {"groups": {group: spec}, "revision": "v2", "requiresLinux": False})
    proc = Mock(returncode=None)
    proc.poll.side_effect = lambda: proc.returncode

    def launch(args, stdout, **kwargs):
        assert args[args.index("--scenario") + 1] == "bench:" + scenario
        assert args[args.index("--bench-mode") + 1] == mode and "--save-trajectory" in args
        stdout.write(b'{"robot": "http://127.0.0.1:1234"}\n')
        row = {"scenario": "bench:" + scenario, "status": "passed", "trajectory": {"status": "saved"}}
        stdout.write((json.dumps(row) + "\n").encode())
        stdout.flush()
        return proc

    monkeypatch.setattr(benchmark.subprocess, "Popen", launch)
    panel.start(
        {"benchmark": group, "split": "test", "index": 0, "mode": mode, "revision": "v2", "saveTrajectory": True}
    )
    if mode == "serve":
        assert panel.status()["robot"] == "http://127.0.0.1:1234"
    proc.returncode = 0
    assert panel.status()["trajectory"]["status"] == "saved"


def test_batch_recording_uses_the_catalog_and_skips_port_only_episodes(tmp_path, monkeypatch):
    catalog = adapters()
    rows = [
        {
            "scenario": "bench:" + name,
            "benchmark": name,
            "split": "test",
            "index": 0,
            "splitVersion": "v2",
            "params": scene["params"],
            "manifestSha256": "abc",
        }
        for name, scene in catalog.items()
        if name in ("metaworld", "aloha", "calvin")
    ]
    monkeypatch.setattr(benchmark, "_catalog", lambda args: (tmp_path, catalog, None))
    monkeypatch.setattr(benchmark, "_select", lambda *args: rows)
    monkeypatch.setattr(benchmark, "_missing", lambda *args: [])
    monkeypatch.setattr(shutil, "which", lambda name: name)
    started = []

    def start(args, root, spec, out, row):
        started.append((row["benchmark"], args.save_trajectory))
        return 0

    monkeypatch.setattr(benchmark, "_run_one", start)
    rc = main(["--root", str(tmp_path), "up", "--split", "test", "--all", "--bench-mode", "agent", "--save-trajectory"])
    assert rc == 0 and started == [("metaworld", True), ("calvin", True)]


def test_world_initial_calibration_includes_wrist_cameras_on_moving_links():
    import numpy as np
    from steward.trajectory.port import WorldRecording

    world = WorldRecording()
    world.rid = "robot-1"
    positions = {"head_camera": [2, 0, 1], "L_wrist_camera": [3, 0, 1], "R_wrist_camera": [2, 1, 1]}
    data = SimpleNamespace(cam=lambda name: SimpleNamespace(xmat=np.eye(3), xpos=positions[name]))
    world.sim = SimpleNamespace(data=data, robot_camera_name=lambda rid, name: name)
    result = world._initial_calibration([{"id": k} for k in positions])
    assert set(result["views"]) == set(positions)
    assert result["views"]["L_wrist_camera"]["camera_to_reference"][0][3] == 1
    assert result["views"]["R_wrist_camera"]["camera_to_reference"][1][3] == -1
