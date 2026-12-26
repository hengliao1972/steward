"""Run a fresh RSI profile and retain the native LIBERO verdict for one v2 case."""

import argparse
import json
import os
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from environment import ST, case, port_env
from steward import benchmark
from steward.batch import _copy_harness
from steward.cli import SEGMENTATION_CONFIG, _chat_config, _segmenter
from steward.rsi import DEFAULT_MAX_MODEL_CALLS
from steward.ego.bodies import declared_arm, declared_base, prepare_body
from steward.ego.rsi_runtime import RSIEgoRuntime
from steward.ego.identity import EgoIdentity, EgoTarget
from steward.ego.server import ego_api
from steward.trajectory import dataset, live
from steward.world.chat import HarnessChat
from steward.world.maniskill_control import _agent_link

HERE = Path(__file__).resolve().parent
LIMIT = DEFAULT_MAX_MODEL_CALLS
MODEL = "deepseek-flash"


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def control(url, out, body, version, capture):
    """Bind the calibrated cameras and record the same exposure returned to Observe."""
    mount = json.loads((out / "mount.json").read_text())

    config = _chat_config(argparse.Namespace(
        controller="rsi", rsi_harness=out / "home", rsi_max_model_calls=LIMIT,
        rsi_policy=HERE / "policy.txt" if version == "v10" else None, turn_budget_s=3600,
    ))
    with ExitStack() as stack:
        link = _agent_link(url, threading.Event())
        stack.callback(link.release_control)
        identity = link.require_body(body)
        setup = prepare_body(body, base_footprint=declared_base(identity), arm_envelope=declared_arm(identity))
        for segment in setup.model["body"]["links"]:
            for sensor in segment.get("sensors", []):
                if sensor["id"] == "agentview":
                    sensor["mount"] = mount
        segmenter = _segmenter(str(SEGMENTATION_CONFIG), out)
        runtime = RSIEgoRuntime(link, setup.model, setup.config, out_dir=None, arm=setup.arm, segmenter=segmenter)
        runtime.capture_observation = capture.save_observation
        if version == "v10":
            runtime.camera_mounts["agentview"] = mount
            runtime.executor.config.grasp_wait_s = .65
            runtime.config.block_settle_s = 2.5
        runtime.start()
        stack.callback(runtime.stop)
        api = ego_api(runtime, port=0, bind_wait_s=5, robot_identity=identity, body_controls=True).start()
        stack.callback(api.stop)
        deadline = time.monotonic() + 2 * segmenter.client.service.timeout_s + 10
        while not runtime._snapshot and not runtime._capture_error:
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for the first segmented LIBERO snapshot")
            time.sleep(.1)
        if runtime._capture_error:
            raise RuntimeError(f"Initial capture failed {runtime._capture_error}")
        config.ego_api = api.url
        chat = HarnessChat(config, lambda: "")
        stack.callback(chat.stop)
        chat.bind_robot(EgoTarget(api.url, EgoIdentity.read(api.url)))
        capture.attach(chat)
        instruction = benchmark._score(out)["lang"]
        chat.send("robot", instruction, controller="rsi", model=MODEL, reasoning_effort="low")
        memory = chat.agents["robot"].rsi_task.memory
        print("started", instruction, flush=True)
        terminal = None
        stopped = False
        while True:
            busy, error, session = chat.turn_status("robot")
            score = benchmark._score(out)
            if not busy:
                break
            if score["success"] or score["steps"] >= score["horizon_steps"]:
                if terminal is None:
                    terminal = time.monotonic()
                if not stopped and time.monotonic() - terminal > 5:
                    chat.stop_turn("robot")
                    stopped = True
            time.sleep(.25)
        link.pause(True)
        write(out / "events.json", capture.events)
        calls = sum(json.loads(s)["type"] == "model_call" for s in memory.read_text().splitlines()) if memory.exists() else 0
        result = dict(version=version, session=session, memory=str(memory), model=MODEL, modelRequests=calls,
                      controllerError=bool(error), stoppedAtTerminal=stopped, evaluation=benchmark._score(out))
        write(out / "result.json", result)
        if error and terminal is None:
            raise RuntimeError(f"Controller stopped prematurely {error}")
        if not 1 <= calls <= LIMIT:
            raise RuntimeError(f"Missing or out-of-budget requests in {memory}")
        return result


def run(out, split, index, version):
    """Keep every attempt isolated through the native reset and terminal score."""
    row = case(split, index)
    row["collectionDate"] = os.environ.get("RSI_COLLECTION_DATE") or dataset.save_minute()[:10]
    (out / "raw").mkdir(parents=True)
    write(out / "case.json", row)
    _copy_harness(ST / "var/dsh/rsi", out / "home", "rsi")
    os.environ.pop("RSI_EXPERIENCE_FILE", None)
    port = 0
    command = ["/usr/bin/python3", "-u", str(HERE / "port.py"), str(out), str(port)]
    os.environ.update(RSI_VERSION=version, RSI_MODEL=MODEL, RSI_MAX_MODEL_CALLS=str(LIMIT))
    for key in list(os.environ):
        if key.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            os.environ.pop(key)
    capture = live.Capture(out / "raw/vision")
    with benchmark._adapter(command, ST, port_env(out, row["body"]), out / "run.log") as proc:
        url = benchmark._connect(proc, out, port, row["body"], 360)
        first = benchmark._score(out)
        if first["steps"] or not first["official_comparable"] or first["success"]:
            raise RuntimeError("Invalid LIBERO initial state")
        result = control(url, out, row["body"], version, capture)
    score = result["evaluation"]
    print("verdict", score["success"], score["steps"], result["modelRequests"], flush=True)
    if version == "v10":
        row.update(eval=score, status="passed" if score["success"] else "incomplete")
        saved = live.publish(ST.parent / "trajectory_dataset", out, out / "raw", row, capture)
        write(out / "saved.json", saved)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]), sys.argv[4])
