"""Isolated RoboDojo evaluation. No shell, raw RAP or external tools exposed to the policy."""

import io
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import grpc
import numpy as np
from deploy import stack
from google.protobuf.json_format import MessageToDict as unpack
from PIL import Image
from rap.adapters.robodojo import pyrua_kinematics as kin
from rap.protocol import rap_pb2 as pb
from rap.protocol import rap_pb2_grpc as rpc


@dataclass(frozen=True)
class Camera:
    """Pinhole at pixel centers, camera axes right, up and backward."""

    pose: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def position(self):
        return self.pose[:3, 3]

    @classmethod
    def from_cv(cls, K, T, width, height):
        return cls(
            T @ np.diag([1.0, -1.0, -1.0, 1.0]), K[0, 0], K[1, 1], K[0, 2], K[1, 2], width, height
        )


ARMS = ("left", "right")
VIEWS = {"front": "head", "left": "left_wrist", "right": "right_wrist"}
ORIGIN = np.array([0.0, 0.0, kin.TABLE_Z])


def world(p):
    v = np.array(p, float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("xyz must have 3 finite components")
    return v / 1000 + ORIGIN


def mm(p):
    return np.round((np.array(p) - ORIGIN) * 1000, 2).tolist()


def dump(p, d):
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False, default=lambda x: x.tolist()))


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class Device:
    def __init__(self, out):
        self.out = out
        self.c = stack.read(Path(os.environ["XR_HARNESS_ROOT"]) / "var/site.json")
        self.channel = grpc.insecure_channel(
            "127.0.0.1:50059", options=[("grpc.max_receive_message_length", 16 * 1024**2)]
        )
        self.client = rpc.RAPStub(self.channel)
        self.episode = None
        self.writes = 0
        self.ready()

    def ready(self):
        d = stack.platform_request(self.c, "/cerebellum/system0")
        check(
            d["execution"] == "spark-robodojo"
            and d["motion_addr"] == "127.0.0.1:50059"
            and not stack.platform_request(self.c, "/healthz")["busy"],
            "invalid or busy XR target",
        )
        cfg = self.client.Describe(pb.DescribeRequest(), timeout=10)
        check(
            cfg.runtime_id == "spark-robodojo" and cfg.healthy and not cfg.busy,
            "simulation not ready",
        )

    def read(self, pairs, score=False):
        req = pb.ReadRequest(targets=[pb.TargetRef(instance_id=a, capability=b) for a, b in pairs])
        if score:
            req.options.update({"include_score": True})
        it = self.client.Read(req, timeout=20)
        try:
            return list(next(it).samples)
        finally:
            it.cancel()

    def env(self, key="state", score=False):
        return unpack(self.read([("environment", key)], score)[0].values)

    def state(self):
        raise NotImplementedError("simulation must validate its episode")

    def send(self, targets, system=False):
        self.ready()
        if not system:
            if hasattr(self, "check_stage"):
                self.check_stage(targets)
            s = self.state()
            check(
                not s["done"] and s["steps"] == self.step, "unexpected movement or terminal episode"
            )
            for t in targets:
                check(
                    (t["instance_id"], t["capability"])
                    in {
                        (a + b, k)
                        for b in ARMS
                        for a, k in [
                            ("arm.", "move_eef"),
                            ("hand.gripper.", "move_joints"),
                            ("arm.", "return_home"),
                        ]
                    },
                    "not a simulation effector",
                )
        params = {
            "op": "call",
            "params": {"machine_id": "spark-robodojo", "targets": targets},
            "confirm": True,
        }
        req = dict(
            jsonrpc="2.0",
            id="ds-eval",
            method="tools/call",
            params={"name": "rap", "arguments": params},
        )
        self.writes += 1
        f = self.out / ("dispatch-%03d.json" % self.writes)
        dump(f, dict(request=params))
        reply = stack.platform_request(self.c, "/cerebellum/mcp", req, timeout=230)
        dump(f, dict(request=params, response=reply))
        r = reply.get("result", {}).get("content", [{}])[0].get("text", "")
        try:
            r = json.loads(r)
        except ValueError:
            r = dict(ok=False, error=r[:240])
        return r

    def observe(self):
        for attempt in range(4):
            try:
                return self._snapshot()
            except (grpc.RpcError, RuntimeError):
                if attempt == 3:
                    raise
                time.sleep(0.35)

    def _snapshot(self):
        s = self.state()
        self.step = int(s["steps"])
        self.done = s["done"]
        self.dir = self.out / f"step-{self.step:04}"
        self.dir.mkdir(exist_ok=True)
        if not hasattr(self, "spec"):
            spec = self.env("description")
            self.spec = {k: spec[k] for k in ("tcp_frames", "camera_calibration", "control_dt_s")}
            dump(self.out / "calibration.json", self.spec)
        pairs = (
            [(k + a, "state") for a in ARMS for k in ["arm.", "hand.gripper."]]
            + [("camera." + v, "rgb") for v in VIEWS.values() if v != "head"]
            + [("camera.front", "rgb")]
        )
        pairs.extend(("camera." + v, "depth") for v in ("front", "left_wrist", "right_wrist"))
        samples = self.read(pairs)
        check(
            len(samples) == 10
            and len({(v.clock_id, v.timestamp_unix_ns) for v in samples}) == 1
            and samples[0].clock_id == "robodojo:unix",
            "RGB-D + proprioception require common capture",
        )
        self.depth = {}
        self.clouds = {}
        self.capture = int(samples[0].timestamp_unix_ns)
        arms = {}
        self.img = {}
        self.cam = {}
        self.tcp = {}
        self.q = {}
        self.gap = {}
        self.grip = {}
        for v in samples:
            key = v.target.instance_id
            if v.data:
                name = key.split(".")[1].split("_")[0]
                if v.target.capability == "depth":
                    check(v.encoding == "npy", "unexpected depth type")
                    arr = np.load(io.BytesIO(v.data), allow_pickle=False)
                    check(arr.shape == (480, 640), "unexpected depth shape")
                    self.depth[name] = arr
                    np.save(self.dir / (name + "-depth.npy"), arr)
                    continue
                self.img[name] = Image.open(io.BytesIO(v.data)).convert("RGB")
                (self.dir / (name + ".png")).write_bytes(v.data)
            else:
                arms[key] = unpack(v.values)
        check(set(self.depth) == set(self.img) == set(VIEWS), "incomplete RGB-D")
        for a in ARMS:
            v = arms["arm." + a]
            g = arms["hand.gripper." + a]
            check(
                v["episode_id"] == self.episode
                and int(v["simulation_step"]) == int(s["physics_steps"]),
                "stale capture",
            )
            self.tcp[a] = np.array(v["T_world_tcp"])
            self.q[a] = np.array(v["joints_pos"])
            self.grip[a] = g["commanded_position"]
            self.gap[a] = round(g["physical"]["jaw_opening_m"] * 1000, 2)
        for n, v in VIEWS.items():
            d = self.spec["camera_calibration"]["camera." + ("front" if n == "front" else v)]
            T = np.array(d["mount"]["T_parent_camera"])
            check(
                d["mount"]["parent_frame"] == ("environment_world" if n == "front" else n + ".tcp"),
                "bad frame",
            )
            if n != "front":
                T = self.tcp[n] @ T
            K = np.array(d["K"])
            K[:2, 2] -= 0.5
            self.cam[n] = Camera.from_cv(K, T, 640, 480)
        check(self.state()["steps"] == self.step, "snapshot changed")
        dump(
            self.dir / "sensors.json",
            dict(
                arms=arms,
                state=self.summary(),
                timestamp_ns=samples[0].timestamp_unix_ns,
                clock=samples[0].clock_id,
            ),
        )

    def summary(self):
        return dict(
            control_step=self.step,
            remaining=800 - self.step,
            **{
                a: dict(
                    tcp=mm(self.tcp[a][:3, 3]),
                    pyr=np.round(kin.angles(self.tcp[a][:3, :3]), 2).tolist(),
                    gap_mm=self.gap[a],
                    command=self.grip[a],
                )
                for a in ARMS
            },
        )
