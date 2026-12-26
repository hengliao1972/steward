"""One native revision from worker bytes through real Lite branches and replication."""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import baseline96
import core96
import trial
from lite import test_lite_motion as motion
from lite import test_lite_integration as integration
from promotion96 import no_exposure
from steward.ego import lite_motion


class TestNativeRevision(unittest.TestCase):
    def setUp(self):
        # Source-only checkouts do not include generated JS. The Linux worker hashes
        # its real DSH build. Stub only that asset for this offline Python fixture.
        bundle = trial.SRC / "dsh/packages/dsh-tool-ego/lib/index.js"
        if not bundle.is_file():
            read = Path.read_bytes
            fake = patch.object(Path, "read_bytes", lambda p: b"fake-DSH" if p == bundle else read(p))
            fake.start()
            self.addCleanup(fake.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rev = self.root / "r01"
        self.rev.mkdir()
        env = patch.dict(os.environ, STEWARD_EGO_ENGINE="universal_lite",
                         RSI_LITE_BIDIRECTIONAL="1", RSI_NATIVE_CORE="1", RSI_REV=str(self.rev))
        env.start()
        self.addCleanup(env.stop)
        for k in ("RSI_BASELINE","STEWARD_LITE_LEGACY_SKILLS"):
            os.environ.pop(k, None)
        self.base = baseline96.load_baseline()
        self.assertEqual(self.base["core"], core96.DEFAULT_SOURCE)
        self.policy = dict(self.base, core=core96.DEFAULT_SOURCE.replace("return 8", "return 6 if grip else 8"))

    def use(self, policy):
        for name, data in baseline96._contents(policy).items():
            (self.rev / name).write_bytes(data)
        _, info = trial.policy()
        self.assertEqual(info["policySha256"], baseline96.policysha(policy))
        self.assertTrue(info["nativeCore"])
        return trial.native_rules(info), info

    def test_receipt_and_explicit_override(self):
        ref, a = self.use(self.base)
        candidate, b = self.use(self.policy)
        self.assertEqual(a["sources"], b["sources"])
        self.assertNotEqual(a["policySha256"],b["policySha256"])
        self.assertEqual(a["files"]["guidance.txt"],b["files"]["guidance.txt"])
        self.assertEqual(b["files"][core96.NAME], hashlib.sha256(self.policy["core"].encode()).hexdigest())
        with patch.object(lite_motion, "call"):
            for rules, expected in ((ref,8),(candidate,6)):
                lm = motion.setup("libero-mounted-panda")
                lm.rt.core_rules = rules
                job = lm.atomic("gripper", {"action":"open"})
                self.assertEqual(job["postcondition"]["ticks"], expected)
                job = lm.atomic("gripper", {"action":"close","ticks":3})
                self.assertEqual(job["postcondition"]["ticks"], 3)
                self.assertEqual(rules.summary()["plan"], {"calls":1,"changed":int(expected!=8)})
                self.assertEqual(lm.rt.link.command.call_count,2)

    def test_source_changed_and_no_revision(self):
        _, version = self.use(self.base)
        (self.rev / core96.NAME).write_text(self.policy["core"],encoding="utf8")
        with self.assertRaises(ValueError):
            trial.native_rules(version)
        os.environ.pop("RSI_REV")
        with self.assertRaises(ValueError):
            trial.policy()

    def test_actual_commit(self):
        cand = dict(self.base, core=core96.DEFAULT_SOURCE.replace("return confidence",
            "return confidence * 0.5 if 2 * sigma_m >= size_m else confidence"))
        fixture = integration.TestLiteIntegration()
        self.addCleanup(fixture.doCleanups)
        rt = fixture.runtime()
        rt.core_rules, _ = self.use(cand)
        row = dict(key="sample",label="object",center_m=[.4,.02,.08],size_m=[.08,.03,.05],confidence=.8)
        sample = dict(stamp=.5,camera=rt._primary_camera)
        m, = rt.corrections.commit([row],"f1",.5,sample)
        self.assertEqual(m["confidence"], .4)
        self.assertEqual(rt.core_rules.summary()["estimate"], {"calls":1,"changed":1})

    def test_tail_and_repeats(self):
        candidate = dict(self.base,core=core96.DEFAULT_SOURCE.replace("return 4", "return 2"))
        rules, _ = self.use(candidate)
        self.assertEqual(rules.execute(1,False,False,True),1)
        same = {"x":{"native_core":rules.summary()}}
        self.assertEqual(same["x"]["native_core"]["execute"]["changed"],0)
        self.assertEqual(rules.execute(8,False,False,True),2)
        diff = {"x":{"native_core":rules.summary()}}
        self.assertEqual(no_exposure(self.base,candidate,same,diff,same),{"x"})
        self.assertEqual(no_exposure(self.base,candidate,same,diff,diff),set())
        self.assertEqual(no_exposure(self.base,self.policy,same,diff,diff),{"x"})
        self.assertEqual(no_exposure(self.base,candidate,same,diff,{"x":{}}),{"x"})
