"""Load recorded camera snapshots without any connection to the simulator."""

import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest import skipUnless

import numpy as np
from PIL import Image

from controller.device import Camera
from controller.sense import unproject

root = Path(os.environ["X5_ARCHIVES"]) if os.environ.get("X5_ARCHIVES") else None
requires_archives = skipUnless(root is not None, "set X5_ARCHIVES for recorded RGB-D tests")


def read(file):
    return json.loads(file.read_text())


def saved(d, step):
    p = d / f"step-{step:04}"
    frames = read(p / "sensors.json")
    b = SimpleNamespace(
        step=step,
        spec=read(d / "calibration.json"),
        q={},
        tcp={},
        gap={},
        cam={},
        img={},
        dir=p,
        done=False,
    )
    for a in ("left", "right"):
        arm = frames["arms"]["arm." + a]
        b.q[a] = np.array(arm["joints_pos"])
        b.tcp[a] = np.array(arm["T_world_tcp"])
        b.episode = arm["episode_id"]
        b.gap[a] = frames["state"][a]["gap_mm"]
    for v in ["front", "left", "right"]:
        c = b.spec["camera_calibration"]["camera." + ("front" if v == "front" else v + "_wrist")]
        C = np.array(c["mount"]["T_parent_camera"])
        if v != "front":
            C = b.tcp[v] @ C
        K = np.array(c["K"])
        K[:2, 2] -= 0.5
        b.cam[v] = Camera.from_cv(K, C, 640, 480)
        b.img[v] = Image.open(p / (v + ".png")).convert("RGB")

    @lru_cache(None)
    def cloud(v="front"):
        return unproject(np.load(p / (v + "-depth.npy")), b.cam[v])

    b.cloud = cloud
    return b


def attempts(d):
    plan = sorted(
        (read(f) for f in d.glob("?" * 32 + ".json")), key=lambda x: x["receipt"]["version"]
    )
    per = read(d / "perception.json")
    for log in sorted(d.glob("hang-*.json"), key=lambda f: int(f.stem.split("-")[1])):
        events = read(log)
        i = max(
            j
            for j, q in enumerate(plan)
            if q["receipt"]["skill"] == "hang" and q["receipt"]["version"] < events[0]["step"]
        )
        job = plan[i]["receipt"]["params"]
        pick = next(
            q
            for q in reversed(plan[:i])
            if q["receipt"]["skill"] == "pick"
            and q["receipt"].get("plan", {}).get("target", q["receipt"]["params"]["target"])
            == job["target"]
        )
        g = pick["path"]
        g["points"] = np.array(g["points"])
        m = {k: np.array(x) for k, x in per["mugs"][job["target"]].items()}
        k = {k: np.array(x) for k, x in per["hooks"][job["hook"]].items()}
        yield pick["receipt"]["params"]["arm"], m, g, k, events
