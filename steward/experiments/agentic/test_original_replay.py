"""Synthetic replays. The offline tests exercise the broker without executing cell code."""

from contextlib import chdir, nullcontext, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import research_cells
import research_replay

SOURCE = Path(os.getenv("STEWARD_SOURCE") or Path(__file__).resolve().parents[2]).resolve()
with patch.object(sys, "path", [str(SOURCE / "src"), *sys.path]):
    from steward.ego import plugin_worker, python_worker

IMAGE = ("sha256:" + "e" * 64, "/usr/bin/python3")
PROGRAM = """# 双帧观测
import json
import numpy as np
with np.load(DATA/'f0.npz') as a, np.load(DATA/'f1.npz') as b:
    body = json.loads(str(a['robot_json']))
    assert body['tcp']['p'][0] == 0.5 and 'hidden' not in body
    result = {'depth': [int(a['depth_mm'][0,0]), int(b['depth_mm'][0,0])]}
"""


class OriginalReplay(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.tag = "b-libero-85"
        self.bundle = self.root / "evidence" / self.tag
        self.program = PROGRAM.replace("\n", "\r\n").encode()
        self.cells = []
        for n in (1, 2):
            folder = self.bundle / "frames" / str(n)
            folder.mkdir(parents=True)
            (folder / "program.py").write_bytes(self.program)
            for i in (0, 1):
                np.savez_compressed(
                    folder / f"f{i}.npz",
                    depth_mm=np.array([[n * 100 + i]]),
                    robot_json=np.array('{"tcp":{"p":[0.5,0.1,0.2]}}'),
                )
            self.cells.append(
                dict(
                    n=n,
                    packet_files=["f0.npz", "f1.npz"],
                    packets={"f0.npz": {"robot_json": "filtered"}, "f1.npz": {"robot_json": "present"}},
                    program_sha256=hashlib.sha256(self.program).hexdigest(),
                    worker_image=IMAGE[0],
                )
            )
        self.folder = self.bundle / "frames/1"
        self.reference = self.folder / "result.json"
        self.result = {"depth": [100, 101]}
        self.reference.write_bytes(json.dumps(self.result).encode())
        self.failure = None
        self.sent = []
        self.enterContext(patch.object(plugin_worker, "resolve_image", return_value=IMAGE))
        self.enterContext(patch.object(plugin_worker, "PluginProcess", plugin_worker.PluginProcess))
        self.enterContext(patch.object(python_worker, "run_code", python_worker.run_code))
        self.enterContext(patch.object(python_worker, "_execute", self.execute))
        self.broker = research_cells.CellBroker(self.root / "cells.sock")
        self.enterContext(patch.object(research_cells, "_connect", return_value=nullcontext()))
        self.enterContext(patch.object(research_cells, "_rpc", self.rpc))

    def rpc(self, sock, message, cap, timeout, packets=None):
        self.assertIsNone(packets)
        self.assertEqual(message["op"], "cell")
        self.sent.append(message["source"].encode())
        return self.broker._cell(message["source"], message["frames"])

    def execute(self, inputs, image_id):
        self.assertEqual(image_id, IMAGE[0])
        self.assertEqual({p.name for p in inputs.iterdir()}, {"data", "program.py"})
        self.packets = {}
        self.packet_keys = {}
        for f in (inputs / "data").iterdir():
            with np.load(f, allow_pickle=False) as packet:
                self.packets[f.name] = int(packet["depth_mm"][0, 0])
                self.packet_keys[f.name] = set(packet.files)
        if self.failure:
            return 1, "", self.failure
        return 0, json.dumps(dict(result=self.result)), ""

    def replay(self, *frames, probe="", omit=""):
        (self.bundle / "index.json").write_bytes(json.dumps(dict(cells=self.cells)).encode())
        q = dict(tag=self.tag, frames=list(frames), probe=probe, omit=omit)
        with patch.object(research_replay, "diagnose") as cpu:
            research_replay.replay(self.root, SOURCE, q)
        self.assertTrue(cpu.call_args.kwargs["replay"])
        script = self.root / "diagnostic.py"
        script.write_bytes(cpu.call_args.args[2]["program"].encode())
        stream = io.StringIO()
        with chdir(self.root), redirect_stdout(stream):
            runpy.run_path(str(script))
        self.assertLessEqual(len(stream.getvalue().encode()), 32768)
        return json.loads(stream.getvalue())

    def test_field_ablation_keeps_original_inputs_and_result_separate(self):
        reduced = self.folder / "f0.npz"
        np.savez_compressed(reduced, depth_mm=np.array([[100]]), xyz_odom=np.zeros((1,1,3)))
        raw = reduced.read_bytes()
        reply = self.replay(1, omit="xyz_odom")
        self.assertEqual(self.sent, [self.program, self.program])
        self.assertEqual(reply["comparison"]["status"], "match")
        self.assertEqual(reply["ablation"]["packets"], ["f0.npz"])
        self.assertEqual(reply["ablation"]["comparison"]["status"], "match")
        self.assertNotIn("xyz_odom", self.packet_keys["f0.npz"])
        self.assertIn("robot_json", self.packet_keys["f1.npz"])
        self.assertEqual(reduced.read_bytes(), raw)
        self.assertEqual(self.replay(1, omit="native_objects_json")["ablation"]["status"], "absent")
        self.assertEqual(len(self.sent), 3)
        for frames, field in (((1,2), "xyz_odom"), ((1,), "depth_mm")):
            with self.assertRaises(ValueError):
                self.replay(*frames, omit=field)

    def test_source_bytes_and_packet_names_are_preserved(self):
        self.cells[0]["inputs"] = [1, 2]
        reply = self.replay(1)
        self.assertEqual(self.sent, [self.program])
        self.assertEqual(self.packets, {"f0.npz": 100, "f1.npz": 101})
        self.assertTrue(reply["cell_ok"] and reply["worker_image_match"])
        self.assertEqual(reply["mode"], "original")
        self.assertEqual(reply["program_sha256"], hashlib.sha256(self.program).hexdigest())
        self.assertEqual(reply["input_fields"], ["depth_mm", "robot_json"])
        self.assertEqual(reply["input_coverage"]["robot_json"]["f0.npz"], "filtered")
        self.assertEqual(reply["input_coverage"]["fields"]["f1.npz"], reply["input_fields"])
        self.assertEqual(reply["comparison"], {"status": "match", "numbers": 2, "max_abs_error": 0})

    def test_missing_packet_is_not_substituted(self):
        self.cells[0]["inputs"] = [1, 2]
        (self.folder / "f1.npz").unlink()
        reply = self.replay(1)
        self.assertFalse(reply["cell_ok"])
        self.assertEqual(reply["input_coverage"]["missing"], ["f1.npz"])
        self.assertFalse(self.sent)

    def test_digest_mismatch_prevents_execution(self):
        (self.folder / "program.py").write_bytes(b"result = 7")
        reply = self.replay(1)
        self.assertIn("digest mismatch", reply["error"][0])
        self.assertFalse(self.sent)

    def test_legacy_packet_and_cell_exception(self):
        self.cells[0] = dict(inputs=[1])
        np.savez_compressed(self.folder / "f0.npz", depth_mm=np.array([[9]]))
        self.failure = "KeyError: 'robot_json'"
        reply = self.replay(1)
        self.assertFalse(reply["cell_ok"])
        self.assertIn(self.failure, reply["error"][-1])
        self.assertEqual(self.packets, {"f0.npz": 9})
        self.assertNotIn("robot_json", reply["input_fields"])
        self.assertEqual(reply["input_coverage"]["layout"], "legacy")
        self.assertEqual(reply["comparison"]["status"], "cell_failed")

    def test_counterfactual_and_probe_are_never_reported_as_matches(self):
        swap = self.replay(1, 2)
        self.assertEqual(swap["mode"], "counterfactual")
        self.assertEqual(self.packets, {"f0.npz": 200, "f1.npz": 201})
        self.assertEqual(swap["comparison"]["status"], "not_applicable")
        probe = self.replay(1, probe="result = {}")
        self.assertEqual(probe["mode"], "probe")
        self.assertIsNone(probe["program_cell"])
        self.assertEqual(probe["comparison"]["status"], "not_applicable")
        self.assertEqual(self.sent, [self.program, b"result = {}"])

    def test_drift_and_unavailable_reference_are_separate_from_cell_success(self):
        self.cells[0]["worker_image"] = "sha256:" + "f" * 64
        self.result["depth"][1] += 0.25
        reply = self.replay(1)
        self.assertTrue(reply["cell_ok"])
        self.assertFalse(reply["worker_image_match"])
        self.assertEqual(reply["comparison"]["status"], "mismatch")
        self.assertEqual(reply["comparison"]["max_abs_error"], 0.25)
        self.assertEqual(reply["comparison"]["difference_at"], "$.depth[1]")
        self.reference.unlink()
        self.assertEqual(self.replay(1)["comparison"]["status"], "missing_result")

    def test_null_reference_and_oversized_preview(self):
        self.result = None
        self.reference.write_bytes(b"null")
        self.assertEqual(self.replay(1)["comparison"]["status"], "match")
        self.result = "a" * 40000
        reply = self.replay(1)
        self.assertIn("result_omitted", reply)
        self.assertEqual(reply["comparison"]["status"], "mismatch")

    def test_filtered_fields_cannot_hide_numeric_drift(self):
        # Public replays may retain position while dropping metadata from a track.
        self.reference.write_bytes(json.dumps({"tracks": [
            {"position": [0.5, 0.25, 1.0], "categories": {}, "prompts": ["discarded"]}
        ]}).encode())
        self.result = {"tracks": [{"position": [0.5, 0.25, 1.0]}]}
        result = self.replay(1)["comparison"]
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["missing_keys"], 2)
        self.assertEqual(result["extra_keys"], 0)
        self.assertEqual(result["numbers"], 3)
        self.assertEqual(result["max_abs_error"], 0)
        self.assertNotIn("discarded", json.dumps(result))
        self.result["tracks"][0].update(position=[0.55, 0.25, 1.0], added=True)
        result = self.replay(1)["comparison"]
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["missing_keys"], 2)
        self.assertEqual(result["extra_keys"], 1)
        self.assertAlmostEqual(result["max_abs_error"], 0.05)

    def test_different_length_sequences_do_not_invent_correspondences(self):
        self.result = {"depth": [500], "added": 10}
        result = self.replay(1)["comparison"]
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["numbers"], 0)
        self.assertIsNone(result["max_abs_error"])
        self.assertEqual(result["extra_keys"], 1)

    def test_bool_is_not_a_number_and_numeric_overflow_is_reported(self):
        self.result = True
        self.reference.write_bytes(b"1")
        self.assertEqual(self.replay(1)["comparison"]["status"], "mismatch")
        self.result = 1e308
        self.reference.write_bytes(b"-1e308")
        comparison = self.replay(1)["comparison"]
        self.assertEqual(comparison["status"], "mismatch")
        self.assertTrue(comparison["overflow"])
        self.assertIsNone(comparison["max_abs_error"])


@unittest.skipUnless(sys.platform == "linux" and os.getenv("RSI_LIVE_CPU") == "1", "Linux CPU Docker only")
class LiveOriginalReplay(unittest.TestCase):
    def test_manifest_to_worker(self):
        import test_research_evidence as fixtures

        fixture = fixtures.ResearchEvidence()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.program.write_bytes((PROGRAM + "\nview = np.load(DATA/'f0.npz')['rgb']\n").encode())
        fixture.log(
            "actor",
            {"type": "tool_call", "callId": "a", "tool": "ego_run_python"},
            {"type": "tool_result", "callId": "a", "status": "completed",
             "result": json.dumps({"frame_id": fixture.handle, "trialClock": {"physicsSteps": 13}})},
        )
        prior = fixture.packet.with_name("f1.npz")
        calibration = dict(rgb=fixture.rgb, K=np.eye(3), T_odom_camera=np.eye(4))
        np.savez_compressed(
            fixture.packet,
            **calibration,
            depth_mm=np.full((8, 9), 232, dtype="uint16"),
            robot_json=np.array('{"tcp":{"p":[0.5,0.1,0.2]},"hidden":42}'),
        )
        np.savez_compressed(prior, **calibration, depth_mm=np.full((8, 9), 101, dtype="uint16"))
        fixtures.save(
            fixture.cell / "manifest.json",
            dict(
                image=plugin_worker.resolve_image()[0],
                program_sha256=fixtures.digest(fixture.program),
                files={f.name: fixtures.digest(f) for f in (fixture.packet, prior)},
            ),
        )
        fixtures.save(fixture.cell / "observation.json", dict(inputs=[fixture.handle, "obs_" + "1" * 32]))
        fixtures.save(fixture.cell / "result.json", dict(depth=[232, 101]))
        data = research_replay.replay(fixture.root, SOURCE, dict(tag=fixture.tag, frames=[1]))
        self.assertTrue(data["ok"], data["stderr"])
        reply = json.loads(data["stdout"])
        self.assertTrue(reply["cell_ok"], reply["error"])
        self.assertTrue(data["png"])
        self.assertTrue(reply["view_pixels_match"])
        self.assertEqual(reply["packet_tool"]["trialClock"], {"physicsSteps": 13})
        self.assertTrue(reply["worker_image_match"])
        self.assertEqual(reply["input_coverage"]["robot_json"], {"f0.npz": "filtered", "f1.npz": "missing"})
        self.assertEqual(reply["comparison"]["status"], "match")
        self.assertEqual(reply["result"], {"depth": [232, 101]})
