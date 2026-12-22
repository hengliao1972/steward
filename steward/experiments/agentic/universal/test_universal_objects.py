"""No network, no simulator state, real Universal perception fusion and prediction."""
import json
import types
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from steward.ego.universal_runtime import UniversalEgoRuntime
from steward.ego.universal_objects import attach


class PublicPort:
    stamp = 0.
    detections = ()

    def proprioception(self):
        return dict(stamp=self.stamp, joints={}, odometry={"x": 0., "y": 0., "yaw": 0.}, grippers={})

    def sensors(self):
        return dict(self.proprioception(), detections=self.detections)


class TestOverlay(unittest.TestCase):
    def setUp(self):
        self.port = PublicPort()
        self.rt = UniversalEgoRuntime(self.port)
        self.reg = attach(self.rt)
        self.row = dict(key="part", label="object", center_m=[.65, 0., .81], size_m=[.045, .039, .08])

    def write(self, *rows, frame="obs_1", stamp=None):
        stamp = self.port.stamp if stamp is None else stamp
        s = dict(stamp=stamp, camera=self.rt._primary_camera)
        return self.reg.commit(list(rows), frame, stamp, s)

    def test_native_prediction_and_renewal(self):
        self.assertIs(attach(self.rt), self.reg)
        row, = self.write(self.row)
        row["center_m"][0] = 10
        target = row["id"]
        before = self.rt.predict("pick", dict(target=target))
        self.assertTrue(before["feasible"])
        self.assertAlmostEqual(before["plan"]["targetP"][0], .65)
        updated, = self.write(dict(self.row, center_m=[.62, 0., .81]), frame="obs_2")
        self.assertEqual(target, updated["id"])
        self.assertAlmostEqual(self.rt.predict("pick", dict(target=target))["plan"]["targetP"][0], .62)
        with self.assertRaises(ValueError):
            self.rt._consume_receipt(before["id"])
        self.reg.invalidate()
        self.assertFalse(self.rt.predict("pick", dict(target=target))["feasible"])
        self.assertTrue(self.reg.snapshot()[0]["requires_measurement"])
        with self.assertRaises(ValueError):
            self.write(self.row, frame="obs_2")
        again, = self.write(self.row, frame="obs_3")
        self.assertEqual(target, again["id"])
        json.dumps(self.reg.snapshot(), allow_nan=False)

    def test_native_refresh_preserves_published_geometry(self):
        # Create an uncorrected native object from a public camera observation.
        self.port.detections = [dict(category="can", size=[.045, .039, .08],
                                     pose={"p":[0., 0., .8], "q":[1., 0., 0., 0.]})]
        observed = self.rt.observe()
        item = observed["objects"][0]
        pos = list(item["position"])
        pos[0] += .012
        ref = item["id"]
        self.write(dict(self.row, label="can", id=ref, center_m=pos))
        refreshed = self.rt.observe()
        self.assertEqual(refreshed["objects"][0]["id"], ref)
        np.testing.assert_allclose(refreshed["objects"][0]["position"], pos, atol=.0006)
        np.testing.assert_allclose(self.rt.objects[ref].center, pos)
        self.assertIsNone(self.rt.objects[ref].points)
        self.rt.forget({"entity":ref, "reason":"explicit removal"})
        self.rt._fuse_frame_instances([], self.rt.stamp)
        self.assertNotIn(ref, self.rt.objects)
        self.assertEqual(self.reg.snapshot(), [])

    def test_bad_batch_and_held_id(self):
        for invalid in [dict(self.row, key="other", id="e:99"),
                        dict(self.row, key="other", size_m=[1.,float("nan"),1.]),
                        dict(self.row, key="other", center_m=[0.,1.]), self.row]:
            with self.assertRaises(ValueError):
                self.write(self.row, invalid)
            self.assertFalse(self.rt.objects)
            self.assertEqual(self.reg.revision, 0)
        out, = self.write(self.row)
        self.assertEqual(out["id"], "e:1")
        self.rt.holding_left = out["id"]
        self.reg.invalidate()
        self.assertIn(out["id"], self.rt.objects)
        self.assertEqual(self.reg.snapshot()[0]["state"], "held")
        with self.assertRaises(ValueError):
            self.write(self.row, frame="obs_2")
        self.rt.holding_left = None
        self.reg.invalidate()
        self.assertNotIn(out["id"], self.rt.objects)

    def test_running_and_stale_writes(self):
        self.rt.current_job = types.SimpleNamespace(state="running")
        with self.assertRaises(ValueError):
            self.write(self.row)
        self.rt.current_job = None
        self.rt.stamp = .5
        with self.assertRaises(ValueError):
            self.write(self.row, stamp=.25)

    def test_unchanged_other_runtime_and_concurrent_updates(self):
        other = UniversalEgoRuntime(self.port)
        self.assertFalse(hasattr(other, "_python_measurements"))
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda i:self.write(dict(self.row, key=f"k_{i}")), range(12)))
        self.assertEqual(len({r[0]["id"] for r in results}), 12)
        self.assertEqual(len(self.rt.objects), 12)
        self.assertFalse(other.objects)


if __name__ == "__main__":
    unittest.main()
