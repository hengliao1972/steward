"""Offline tests using synthetic public cells only."""

import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import evidence96 as gate
import research_evidence as ev


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ResearchEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "workspace"
        train = json.loads((gate.ROOT / "train_v2.json").read_bytes())
        case = train["cases"][0]
        self.case = dict(
            case,
            group=case["benchmark"],
            success=False,
            official_success=False,
            infra_error=False,
            reason="agent_done",
            split="train",
            splitVersion="v2",
            trainSha256=gate.PANEL_SHA,
            manifestSha256=train["manifestSha256"],
            selection="panel",
            caseSha256=gate.digest(case),
            steps=71,
            limit=600,
            server_private="never-export-this",
        )
        self.tag = f"b-{case['benchmark']}-{case['index']}-try2"
        self.run = self.root / "runs" / self.tag
        self.run.mkdir(parents=True)
        save(self.run / "result.json", self.case)
        self.handle = "obs_" + ("f" * 32)
        self.cell = self.run / "perception-python" / self.handle
        inputs = self.cell / "inputs"
        data = inputs / "data"
        data.mkdir(parents=True)
        self.program = inputs / "program.py"
        self.packet = data / "f0.npz"
        self.program.write_bytes(b'result = {"center": [0.2, 0.3]}\n')
        features = {"1": {"bowl": 0.89}}
        self.rgb = np.arange(8 * 9 * 3, dtype="uint8").reshape((8, 9, 3))
        np.savez_compressed(
            self.packet,
            rgb=self.rgb,
            depth_mm=np.full((8, 9), 232, dtype="uint16"),
            K=np.eye(3),
            T_odom_camera=np.eye(4),
            stamp=0.75,
            camera=np.array("wrist"),
            sam_mask=np.ones((8, 9), dtype="uint8"),
            labels_json=np.array(json.dumps(features)),
            header=np.array("never-export-this"),
            instance_mask=np.ones((8, 9)),
            robot_json=np.array("never-export-this"),
            unrelated=np.array([{}], dtype=object),
        )
        self.pin()
        save(self.cell / "observation.json", dict(inputs=[self.handle]))
        save(self.cell / "result.json", dict(center=[0.2, 0.3]))
        Image.fromarray(self.rgb).save(self.cell / "view.png")
        self.row = dict(wall=4.2, ok=True, sam=True, frame=self.handle, extra="never-export-this")
        self.log("cells", self.row)
        self.log(
            "actions",
            dict(
                execution=dict(
                    stage="before_command",
                    waypoint=2,
                    command=dict(gripper="open", ignored=7),
                    internal="never-export-this",
                ),
                measured=dict(tcp=dict(p=[1.0, 2.0, 3.0]), unknown="never-export-this"),
                wall=5.3,
            ),
        )

    def pin(self):
        save(
            self.cell / "manifest.json",
            dict(program_sha256=digest(self.program), files={"f0.npz": digest(self.packet)}),
        )

    def log(self, name, *records):
        with (self.run / f"{name}.jsonl").open("w", encoding="utf8") as f:
            for row in records:
                f.write(json.dumps(row) + "\n")

    def collect(self, frames=None):
        return ev.collect_public(self.root, self.tag, frames)

    def unpack(self, files):
        return ev.materialize(self.work, self.tag, files)

    def test_exception_without_traceback(self):
        self.log("cells", dict(self.row, ok=False))
        save(self.cell / "observation.json", dict(reused_program_id="private"))
        file = self.cell / "error.txt"
        file.write_text("code exited 1: /home/private\nKeyError: 'missing_field'")

        def observation():
            return json.loads(base64.b64decode(self.collect()["index.json"]))["cells"][0]

        self.assertEqual(observation()["exception"], "KeyError: 'missing_field'")
        self.assertTrue(observation()["reuse"])
        file.write_text("KeyError: /home/private/secret")
        self.assertNotIn("exception", observation())

    def test_select_public_inputs_only_and_preserve_calibration(self):
        bundle = self.collect()
        dest = self.unpack(bundle)
        self.assertEqual(dest, self.work / "evidence" / self.tag)
        self.assertLess(len(json.dumps(bundle)), ev.MAX_WIRE)
        for name, encoded in bundle.items():
            data = base64.b64decode(encoded)
            self.assertEqual((dest / name).read_bytes(), data)
            self.assertNotIn(b"never-export-this", data)
        idx = json.loads((dest / "index.json").read_bytes())
        self.assertEqual(idx["cells"][0]["inputs"], [1])
        self.assertEqual(idx["cells"][0]["notes"], [])
        frame = dest / "frames/1"
        self.assertEqual((frame / "program.py").read_bytes(), self.program.read_bytes())
        self.assertEqual(json.loads((frame / "result.json").read_bytes())["center"], [0.2, 0.3])
        with np.load(frame / "f0.npz", allow_pickle=False) as arrays:
            self.assertEqual(
                set(arrays),
                {"rgb", "K", "T_odom_camera", "depth_mm", "camera", "stamp", "sam_mask", "labels_json"},
            )
            self.assertTrue(np.array_equal(arrays["rgb"], self.rgb))
            self.assertEqual(arrays["depth_mm"].dtype, np.uint16)
            self.assertEqual(float(arrays["stamp"]), 0.75)
            self.assertEqual(str(arrays["camera"]), "wrist")
            self.assertEqual(json.loads(str(arrays["labels_json"])), {"1": {"bowl": 0.89}})
        with Image.open(frame / "view.png") as image:
            self.assertTrue(np.array_equal(np.asarray(image), self.rgb))
        (cmd,) = json.loads((dest / "actions.json").read_bytes())
        self.assertEqual(cmd["command"], {"gripper": "open"})
        self.assertEqual(cmd["measured"], {"tcp": {"p": [1.0, 2.0, 3.0]}})

    def test_bad_tags_do_not_open_any_files(self):
        with patch.object(ev, "_read", side_effect=AssertionError):
            for tag in [
                "h-" + self.tag,
                "holdout",
                "validation-4",
                "../" + self.tag,
                "b-libero-00",
                "r1x",
                1,
            ]:
                with self.assertRaisesRegex(ValueError, ev.DENIED):
                    ev.collect_public(self.root, tag)

    def test_tool_clocks_only_use_the_rendered_envelope(self):
        def call(key, tool="ego_run_python"):
            return dict(type="tool_call", callId=key, tool=tool, input="never-export-this", wall=1)

        def result(key, value):
            return dict(type="tool_result", callId=key, status="completed", result=json.dumps(value), wall=2)

        clock = dict(physicsSteps=0, horizonSteps=600, remainingSeconds=1698, clockTicks=26)
        fake = dict(physicsSteps=71)
        self.log("actor",
                 call("first", "ego_state"), call("second"),
                 result("second", dict(frame_id=self.handle, result=dict(trialClock=fake))),
                 result("first", dict(trialClock=dict(clock, private="never-export-this"))),
                 call("invalid"), result("invalid", dict(trialClock=dict(physicsSteps=True))),
                 call("failed"), dict(type="tool_result", callId="failed", status="error",
                                      result="never-export-this"),
                 call("pending"))
        dest = self.unpack(self.collect([]))
        raw = (dest / "tool_clocks.json").read_bytes()
        self.assertNotIn(b"never-export-this", raw)
        rows = json.loads(raw)
        self.assertEqual([x["clock_status"] for x in rows],
                         ["recorded", "absent", "invalid", "non_json", "no_reply"])
        self.assertEqual([x["trialClock"] for x in rows], [clock, None, None, None, None])
        self.assertEqual(rows[1]["cell"], 1)
        self.assertEqual(rows[3]["status"], "error")
        self.assertEqual(json.loads((dest / "index.json").read_bytes())["cells"][0]["tool_seq"], 2)
        info = ev.archive_clocks(self.run, [self.row])
        self.assertEqual((info["recorded"], info["calls"]), (1, 5))
        save(self.run / "result.json", dict(self.case, tool_clocks=info))
        (self.run / "actor.jsonl").unlink()
        portable = self.collect([])
        self.assertEqual(base64.b64decode(portable["tool_clocks.json"]), raw)
        self.assertEqual(json.loads(base64.b64decode(portable["index.json"]))["cells"][0]["tool_seq"], 2)
        # Even a correctly hashed local table must pass the public field filter.
        rows[0]["private"] = "never-export-this"
        path = self.run / "tool_clocks.json"
        save(path, rows)
        save(self.run / "result.json", dict(self.case, tool_clocks=dict(info, sha256=digest(path))))
        self.assertEqual(json.loads(base64.b64decode(self.collect([])["tool_clocks.json"])), [])

    def test_truncated_clock_requires_same_session_call_and_prefix(self):
        import zstandard

        clock = {"remainingSeconds": 1640, "physicsSteps": 48, "horizonSteps": 600}
        sid = "session_A"
        text = json.dumps(dict(objects="a" * 9000, trialClock=clock))
        self.log("actor", dict(type="session", sessionId=sid),
                 dict(type="tool_call", callId="key", tool="ego_state"),
                 dict(type="tool_result", callId="key", status="completed", truncated=True, result=text[:8192]))
        folder = self.run / "dsh-home" / "sessions" / "workspace" / sid
        folder.mkdir(parents=True)
        (folder.parent.parent / "index.json").write_text("{}")
        path = folder / "session.v4.jsonl.zstd"

        def session(id=sid, call="key", body=text, op="append"):
            msg = dict(role="tool", toolCallId=call, content=[dict(type="text", text=body)])
            events = [dict(type="session", version=4, id=id),
                      dict(type="tool/result", surfaceOp=op, data=dict(message=msg))]
            path.write_bytes(b"".join(zstandard.ZstdCompressor().compress(ev._dump(row) + b"\n")
                                      for row in events))

        def read():
            return json.loads(base64.b64decode(self.collect([])["tool_clocks.json"]))[0]

        self.assertEqual(read()["clock_status"], "truncated")
        for kw in (dict(id="other"), dict(call="other"), dict(op="replace"), dict(body=" " + text)):
            session(**kw)
            self.assertIsNone(read()["trialClock"])
        session()
        self.assertEqual(read()["trialClock"], clock)
        self.assertEqual(read()["source"], "session")

    def test_verified_previous_packets_keep_positions_and_public_readings(self):
        old = self.packet.with_name("f2.npz")
        robot = dict(joints=dict(lift=0.13, private=1), tcp=dict(p=[1, 2, 3]), secret="never-export-this")
        with np.load(self.packet, allow_pickle=False) as data:
            parts = {k: data[k] for k in ("rgb", "depth_mm", "K", "T_odom_camera")}
        np.savez_compressed(old, **parts, robot_json=np.array(json.dumps(robot)))
        manifest = json.loads((self.cell / "manifest.json").read_bytes())
        manifest["files"].update({"f2.npz": digest(old), "../f3.npz": digest(old)})
        save(self.cell / "manifest.json", manifest)
        dest = self.unpack(self.collect())
        cell = json.loads((dest / "index.json").read_bytes())["cells"][0]
        self.assertEqual(cell["packet_files"], ["f0.npz", "f1.npz", "f2.npz"])
        self.assertEqual(cell["packets"]["f0.npz"]["robot_json"], "invalid")
        self.assertEqual(cell["packets"]["f2.npz"]["robot_json"], "filtered")
        self.assertIn("f1.npz missing", " ".join(cell["notes"]))
        with np.load(dest / "frames/1/f2.npz", allow_pickle=False) as data:
            self.assertEqual(json.loads(str(data["robot_json"])), {"joints": {"lift": 0.13}, "tcp": {"p": [1,2,3]}})
        old.write_bytes(b"wrong")
        self.assertNotIn("frames/1/f2.npz", self.collect())

    def test_replay_preserves_label_text_and_limits_estimator_fields(self):
        with np.load(self.packet, allow_pickle=False) as data:
            parts = {k: data[k] for k in ("rgb", "depth_mm", "K", "T_odom_camera", "sam_mask", "labels_json")}
        objects = [{"id": "e:1", "category": "box", "prompts": ["never-export-this"]}]
        np.savez_compressed(self.packet, **parts, native_objects_json=json.dumps(objects))
        self.pin()
        path = self.unpack(self.collect()) / "frames/1/f0.npz"
        with np.load(path, allow_pickle=False) as data:
            self.assertNotIn("native_objects_json", data)
        self.program.write_bytes(b"result = str(f['native_objects_json'])")
        self.pin()
        self.unpack(self.collect())
        with np.load(path, allow_pickle=False) as data:
            self.assertEqual(str(data["labels_json"]), str(parts["labels_json"]))
            self.assertEqual(json.loads(str(data["native_objects_json"])), [{"id": "e:1", "category": "box"}])

    def test_only_finished_matching_public_cases(self):
        with patch.object(ev, "_records", side_effect=AssertionError):
            for kv in [
                dict(split="validation"),
                dict(error="unexpected"),
                dict(reason="startup_error"),
                dict(official_success=True),
                dict(infra_error=True),
                dict(trainSha256="bad"),
                dict(caseSha256="bad"),
            ]:
                save(self.run / "result.json", dict(self.case, **kv))
                with self.assertRaisesRegex(ValueError, ev.DENIED):
                    self.collect()
            save(self.run / "result.json", self.case)
            other = "r02-robotwin-999-repeat"
            self.run.rename(self.run.parent / other)
            with self.assertRaisesRegex(ValueError, ev.DENIED):
                ev.collect_public(self.root, other)

    def test_legacy_missing_frames_and_unverified_inputs(self):
        self.packet.write_bytes(b"not trusted")
        self.program.unlink()
        bundle = self.collect()
        self.assertNotIn("frames/1/f0.npz", bundle)
        self.assertNotIn("frames/1/program.py", bundle)
        info = json.loads(base64.b64decode(bundle["index.json"]))
        self.assertIn("mismatched digest", " ".join(info["cells"][0]["notes"]))
        (self.run / "cells.jsonl").unlink()
        info = json.loads(base64.b64decode(self.collect()["index.json"]))
        self.assertTrue(info["notes"])
        self.assertEqual(info["cells"], [])

    def test_sensitive_payloads_and_malformed_arrays_are_omitted(self):
        self.program.write_text('API_KEY = "x"', encoding="utf-8")
        (self.cell / "result.json").write_bytes(b'{"authoriz\\u0061tion":"private"}')
        np.savez(self.packet, rgb=np.array([None], dtype=object))
        self.pin()
        self.assertEqual(set(self.collect()), {"frames/1/view.png", "index.json", "actions.json", "tool_clocks.json"})

    def test_ordinals_and_bounded_selection(self):
        self.log("cells", *([self.row] * 12))
        self.assertEqual(set(self.collect([])), {"actions.json", "index.json", "tool_clocks.json"})
        self.assertEqual(json.loads(base64.b64decode(self.collect()["index.json"]))["selected"], [1, 6, 12])
        self.assertIn("frames/7/program.py", self.collect([7]))
        for bad in ([0], [True], [13], [1, 1], list(range(1, 8)), "1"):
            with self.assertRaises(ValueError):
                self.collect(bad)
        with patch.object(ev, "BUDGET", 120):
            self.assertNotIn("frames/1/f0.npz", self.collect([1]))

    def test_no_traversal_or_tampered_inputs_on_import(self):
        payload = self.collect()
        for key in ("..", "frames/1/../bad", "/evil", "frames/1/program.py:ads", "frames\\1\\result.json"):
            with self.assertRaises(ValueError):
                self.unpack({**payload, key: "WA=="})
        with self.assertRaises(ValueError):
            self.unpack({**payload, "frames/1/program.py": "WA=="})
        with self.assertRaises(ValueError):
            ev.materialize(self.work, "h-" + self.tag, payload)
        self.assertFalse(self.work.exists())

    def test_linked_source_and_destination_are_blocked(self):
        bundle = self.collect()
        f = self.cell / "view.png"
        dest = self.work / "evidence" / self.tag
        dest.mkdir(parents=True)
        # The desktop sandbox disallows linking real files. Simulate the exact OS metadata.
        real_stat = Path.lstat

        def linked(p):
            if p == f:
                return SimpleNamespace(st_mode=ev.stat.S_IFREG, st_nlink=2)
            if p == dest:
                return SimpleNamespace(st_mode=ev.stat.S_IFLNK, st_nlink=1)
            return real_stat(p)

        with patch.object(Path, "lstat", linked):
            with self.assertRaises(ValueError):
                self.collect()
            with self.assertRaises(ValueError):
                self.unpack(bundle)
        self.assertFalse((dest / "actions.json").exists())


if __name__ == "__main__":
    unittest.main()
