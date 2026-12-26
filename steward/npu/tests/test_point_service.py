"""CPU tests for the loopback point service. No checkpoint, NPU or external VLM required."""

import base64
import hashlib
import http.client
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from steward_npu.perception.point_feedback import MODEL, infer
from steward_npu.perception.point_geometry import as_png
from steward_npu.perception.point_service import LocalVision, PointServer, ServiceError

RGB = np.arange(28 * 28 * 3, dtype=np.uint8).reshape(28, 28, 3)
IMAGE = base64.b64encode(as_png(RGB)).decode("ascii")
POINT = '{"point_2d":[90,90]}'
LEFT = "[36,36,180,180]"
RIGHT = "[288,36,432,180]"


class LocalModels:
    """Replay VLM replies. Return each prompt rectangle as a candidate on the original RGB."""

    def __init__(self, *answers):
        self.answers = iter(answers)
        self.prompts = []
        self.frames = []

    def identify(self, png, question):
        return dict(model=MODEL, seconds=0.1, answer=next(self.answers))

    def health(self):
        return None

    def predict(self, rgb, point, box, negative):
        self.frames.append(rgb)
        self.prompts.append((point, box, negative))
        masks = np.zeros((1, *rgb.shape[:2]), np.uint8)
        x0, y0, x1, y1 = box
        masks[0, y0:y1, x0:x1] = 1
        return masks, np.array([0.91])


class PointFeedbackTests(unittest.TestCase):
    def test_rejection_relocates_on_original_rgb_and_comparison_swaps_order(self):
        models = LocalModels(POINT, LEFT, "No", "No", RIGHT, "No.", "No.", "right", "left")
        mask, evidence = infer(RGB, "kettle", models, models)
        self.assertEqual(evidence["review"], "relative")
        self.assertEqual(evidence["accepted_round"], 2)
        self.assertEqual(evidence["vlm_calls"], 9)
        self.assertEqual(evidence["sam_calls"], 2)
        self.assertTrue(all(frame is RGB for frame in models.frames))
        self.assertEqual(models.prompts[1], ((19, 5), (16, 2, 24, 10), (5, 5)))
        self.assertEqual(int(mask[5, 5]), 0)
        self.assertEqual(int(mask[5, 19]), 1)

    def test_fixed_side_preference_and_repeat_do_not_confirm(self):
        models = LocalModels(POINT, LEFT, "no", "no", RIGHT, "no", "no", "left", "left", RIGHT)
        mask, evidence = infer(RGB, "mug", models, models)
        self.assertEqual(evidence["review"], "abstain")
        self.assertEqual(evidence["reason"], "repeated rejected area")
        self.assertFalse(mask.any())
        self.assertEqual(len(models.prompts), 2)

    def test_box_recovery_discloses_mixed_votes(self):
        models = LocalModels('{"point_2d": [900,500]}', "unclear", LEFT, "yes", "no")
        _, evidence = infer(RGB, "shoe", models, models)
        self.assertEqual(evidence["review"], "mixed")
        self.assertEqual(evidence["rounds"][0]["origin"], "box_recovery")
        self.assertEqual(models.prompts[0][0], (5, 5))

    def test_initial_failure_counts_toward_three_decodes(self):
        models = LocalModels(
            POINT, "[90,90,91,91]", LEFT, "no", "no", RIGHT, "no", "no", "left", "left"
        )
        mask, evidence = infer(RGB, "potato", models, models)
        self.assertEqual(evidence["rounds"][0]["decision"], "no eligible candidate")
        self.assertEqual(evidence["rounds"][1]["origin"], "box_recovery")
        self.assertEqual(len(models.prompts), 3)
        self.assertFalse(mask.any())

    def test_thirteenth_vlm_call_ends_an_unfinished_review(self):
        models = LocalModels(
            "invalid", "(90,90)", RIGHT, LEFT, "no", "no", RIGHT, "no", "no",
            "left", "left", "[36,288,180,432]", "yes",
        )
        mask, evidence = infer(RGB, "potato", models, models)
        self.assertEqual(evidence["reason"], "feedback budget reached")
        self.assertEqual(evidence["vlm_calls"], 13)
        self.assertFalse(mask.any())

    def test_wrong_model_stops_before_segmentation(self):
        vision = LocalVision(36997)
        with patch("http.client.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"model":"other","answer":"[]","seconds":0.3}'
            with self.assertRaises(ServiceError) as caught:
                vision.identify(b"bytes", "target")
            self.assertEqual(caught.exception.status, 502)
            connection.assert_called_once_with("127.0.0.1", 36997, timeout=8)
            connection.return_value.close.assert_called_once()


class PointServiceTests(unittest.TestCase):
    def setUp(self):
        self.models = LocalModels(POINT, LEFT, "Yes.", "Yes!", "[]")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.trace = Path(temp.name)
        self.server = PointServer(0, 3, self.models, self.models, self.trace)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, payload=None):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        try:
            if payload is None:
                conn.request("GET", "/health")
            else:
                conn.request("POST", "/locate", json.dumps(payload).encode(),
                             {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_original_pixel_hash_and_binary_png_are_preserved_with_private_trace(self):
        status, health = self.request()
        self.assertEqual(status, 200)
        self.assertEqual(health, dict(ok=True, ready=True, busy=False, device=3, model=MODEL))
        for review in ("confirmed", "abstain"):
            status, result = self.request(dict(target="coffee machine button", image=IMAGE))
            self.assertEqual(status, 200)
            self.assertEqual(result["review"], review)
            self.assertEqual(result["rgb_sha256"], hashlib.sha256(RGB.tobytes()).hexdigest())
            self.assertNotIn("answer", result)
            self.assertNotIn(str(self.trace), json.dumps(result))
            trace = self.trace / result["trace_id"]
            evidence = json.loads((trace / "evidence.json").read_text())
            self.assertEqual(evidence["review"], review)
            self.assertEqual((trace / "mask.png").read_bytes(), base64.b64decode(result["mask"]))
            mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(result["mask"]))))
            self.assertEqual(mask.shape, RGB.shape[:2])
            if review == "confirmed":
                self.assertEqual(result["point_xy"], [5, 5])
                self.assertEqual(result["box_xyxy"], [2, 2, 10, 10])
                self.assertEqual(mask.sum(), 64)
                self.assertTrue((trace / "r1-cutout.png").is_file())
            else:
                self.assertEqual(result["reason"], "target not visible")
                self.assertIsNone(result["point_xy"])
                self.assertFalse(mask.any())

    def test_malformed_inputs_are_rejected_before_inference(self):
        for payload in (
            dict(target="shoe", image=IMAGE, url="http://localhost"),
            dict(target="shoe", image="not a png"),
            dict(target="shoe\nquestion", image=IMAGE),
            dict(target="s" * 96, image=IMAGE),
            dict(target="shoe", image=base64.b64encode(as_png(RGB[:, :, 0])).decode()),
        ):
            status, result = self.request(payload)
            self.assertEqual(status, 400)
            self.assertFalse(result["ok"])
        self.assertEqual(list(self.trace.iterdir()), [])

    def test_timeout_keeps_owner_until_worker_finishes(self):
        release = threading.Event()
        self.server.deadline = 0.05

        def stalled(*_):
            release.wait(3)
            return dict(model=MODEL, answer="[]", seconds=0)

        with patch.object(self.models, "identify", stalled):
            try:
                payload = dict(target="mug", image=IMAGE)
                self.assertEqual(self.request(payload)[0], 504)
                self.assertTrue(self.request()[1]["busy"])
                self.assertEqual(self.request(payload)[0], 429)
            finally:
                release.set()
            self.assertTrue(self.server.busy.acquire(timeout=2))
            self.server.busy.release()
