"""Exercise the three agentic location routes with synthetic robot packets and a local SAM stub."""

import base64
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[1]
sys.path[:0] = [str(TREE / "src"), str(HERE), str(HERE / "hooks")]

import bridge
from lite.test_lite_integration import FakePort
from steward.ego import point_location, server
from steward.ego.universal_lite import UniversalLiteRuntime
from steward.ego.universal_plus import UniversalPlusRuntime
from steward.net import HttpError

ENGINES = (bridge.Bridge, UniversalPlusRuntime, UniversalLiteRuntime)
CONTROL = ("GET", "/ego/control")
LOCATE = ("POST", "/ego/perception/locate")
FRONT = "robot0_agentview_left"
WRIST = "robot0_eye_in_hand"


class CameraPort(FakePort):
    def __init__(self):
        super().__init__("robocasa-panda-omron")
        self.reads = []

    def sensors(self):
        calibration = [[4, 0, 1], [0, 5, 1], [0, 0, 1]]
        return dict(super().sensors(), episode="offline", stamp=1 + len(self.reads),
                    cameras=[dict(id=name, intrinsic_cv=calibration) for name in (FRONT, WRIST)])

    def rgbd(self, camera):
        self.reads.append(camera)
        packet = io.BytesIO()
        rgb = np.full((3, 4, 3), len(self.reads), dtype=np.uint8)
        depth = np.full((3, 4), 1000 if camera == FRONT else 500, dtype=np.uint16)
        np.savez(packet, rgb=rgb, depth=depth, header=json.dumps(self.sensors()),
                 camera=camera, fovy=90., instance_mask=np.full((3, 4), 99))
        return packet.getvalue()

    def public(self, port, path, obj=None, raw=False):
        if path == "/identity":
            return self.identity()
        if path == "/sensors":
            return self.sensors()
        if path.startswith("/sensors/rgbd?camera=") and raw:
            return self.rgbd(path.split("=")[1])
        if path == "/sensors/kinematics":
            return dict(stamp=self.sensors()["stamp"], reference_camera=FRONT,
                        views={self.reads[-1]: dict(camera_to_reference=np.eye(4).tolist())})
        raise AssertionError(path)


def segment(port, rgb, target):
    mask = np.zeros((3, 4), dtype=np.uint8)
    mask[1, 2] = 1
    stream = io.BytesIO()
    Image.fromarray(mask).save(stream, format="PNG")
    return json.dumps(dict(ok=True, target=target, width=4, height=3, trace_id="a" * 32,
                           rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                           mask=base64.b64encode(stream.getvalue()).decode("ascii"),
                           review="confirmed", rounds=2, accepted_round=2, point_xy=[2, 1],
                           sam_calls=2, vlm_calls=3, quality=0.9, reason=None)).encode()


@contextmanager
def runtime(engine, enabled=True):
    with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, STEWARD_SOURCE=str(TREE)):
        if enabled:
            os.environ["STEWARD_POINT_SAM_PORT"] = "19876"
        else:
            os.environ.pop("STEWARD_POINT_SAM_PORT", None)
        port = CameraPort()
        if engine is bridge.Bridge:
            with patch.object(bridge, "public", port.public), patch.object(bridge.Segmenter, "from_files"):
                rt = engine(folder, 0, "robocasa")
                try:
                    yield rt, port, rt.api("/ego/control", {}), lambda b: rt.api(LOCATE[1], b)
                finally:
                    rt.hooks.close()
        else:
            rt = engine(port, body=port.body, out_dir=Path(folder))
            try:
                with patch.object(server, "JsonServer", side_effect=lambda handlers, **kw: handlers):
                    routes = server.ego_api(rt)
                yield rt, port, routes[CONTROL]({}, {}), lambda b: routes[LOCATE]({}, b)
            finally:
                rt.stop()


class TestPointLocation(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(point_location, "_request", side_effect=AssertionError("unexpected inference")))

    def test_current_camera_and_calibration(self):
        for engine in ENGINES:
            with self.subTest(engine=engine.__name__), runtime(engine) as (rt, port, control, locate):
                self.assertTrue(control["pointSegmentation"])
                self.assertIn(WRIST, control["rgbdCameras"])
                with patch.object(point_location, "_request", side_effect=segment) as request:
                    for i, camera in enumerate((FRONT, WRIST), 1):
                        body = {"target": "kettle"}
                        if camera == WRIST:
                            body["camera"] = camera
                        result = locate(body)
                        self.assertEqual(request.call_count, i)
                        service, rgb, target = request.call_args.args
                        self.assertEqual((service, target), (19876, "kettle"))
                        np.testing.assert_array_equal(rgb, np.full((3, 4, 3), i, dtype=np.uint8))
                        self.assertEqual((result["camera"], result["stamp"]), (camera, i + 1))
                        self.assertEqual((result["target"], result["status"]), ("kettle", "confirmed"))
                        self.assertEqual(result["bbox_xyxy"], [2, 1, 3, 2])
                        self.assertEqual(result["mask"], dict(size_hw=[3, 4], counts=[6, 1, 5]))
                        self.assertEqual(result["position_camera_m"], [0.25 / i, 0., 1. / i])
                        self.assertTrue(np.isfinite(result["position_odom_m"]).all())
                        json.dumps(result, allow_nan=False)
                self.assertEqual(port.reads, [FRONT, WRIST])
                self.assertEqual(port.commands, [])
                self.assertEqual((rt if engine is bridge.Bridge else rt.cells).sam_cells, 0)
                if engine is not bridge.Bridge:
                    self.assertFalse(rt.inputs)

    def test_disabled_hides_capability_and_rejects_requests(self):
        for engine in ENGINES:
            with self.subTest(engine=engine.__name__), runtime(engine, False) as (_, port, control, locate):
                self.assertFalse(control.get("pointSegmentation"))
                with self.assertRaises(ValueError if engine is bridge.Bridge else KeyError):
                    locate({"target": "kettle"})
                self.assertFalse(port.reads)

    def test_motion_blocks_capture(self):
        for engine in ENGINES:
            with self.subTest(engine=engine.__name__), runtime(engine) as (rt, port, _, locate):
                if engine is bridge.Bridge:
                    rt.worker = threading.current_thread()
                elif engine is UniversalLiteRuntime:
                    rt.lite.idle.clear()
                else:
                    rt.binding.atomic = True
                with self.assertRaisesRegex((ValueError, HttpError), "running job|motion"):
                    locate({"target": "kettle"})
                self.assertFalse(port.reads)

    def test_trial_end_during_feedback_discards_result(self):
        for engine in ENGINES:
            with self.subTest(engine=engine.__name__), runtime(engine) as (rt, port, _, locate):
                def finish_trial(*args):
                    (rt.out_dir / "terminal.json").write_text("{}")
                    return segment(*args)

                with patch.object(point_location, "_request", side_effect=finish_trial):
                    with self.assertRaisesRegex((ValueError, HttpError), "during localization"):
                        locate({"target": "kettle"})
                self.assertEqual(port.reads, [FRONT])
                self.assertFalse((rt.out_dir / "locations.jsonl").exists())

    def test_unknown_camera_rejected_before_capture(self):
        for engine in ENGINES:
            with self.subTest(engine=engine.__name__), runtime(engine) as (_, port, _, locate):
                with self.assertRaisesRegex((ValueError, HttpError), "RGB-D cameras"):
                    locate({"target": "kettle", "camera": "absent"})
                self.assertFalse(port.reads)


if __name__ == "__main__":
    unittest.main()
