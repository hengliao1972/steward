"""Offline protocol tests. Fake Docker only; native AF_UNIX when available."""

from contextlib import ExitStack
import io
import json
from pathlib import Path
import queue
import socket
import struct
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from PIL import Image

import research_cells as rc

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "src"), *sys.path]):
    from steward.ego import python_worker, plugin_worker


IMAGE = ("sha256:" + "a" * 64, "/usr/bin/python3")
PIXELS = bytes(range(30))
META = {"image_shape": [2, 3], "phase": "on_estimate"}


class Endpoint:
    """Use an in-memory byte stream on Python builds with no AF_UNIX."""

    def __init__(self):
        self.data = queue.Queue()
        self.left = b""
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def settimeout(self, timeout):
        self.timeout = min(3, timeout)

    def sendall(self, body):
        self.peer.data.put(body)

    def recv(self, n):
        if not self.left:
            self.left = self.data.get(timeout=self.timeout)
        chunk, self.left = self.left[:n], self.left[n:]
        return chunk

    def close(self):
        if not self.closed:
            self.closed = True
            self.peer.data.put(b"")

    def fileno(self):
        return -1 if self.closed else 1


class Plugin:
    hooks = ["on_estimate", "on_plan", "on_motion"]

    def __init__(self, source, image):
        self.source, self.image = source, image
        self.history = []
        self.closed = threading.Event()

    def call(self, meta, pixels, timeout):
        self.history.append((meta, pixels, timeout))
        return {"note": str(len(self.history))}

    def close(self):
        self.closed.set()


class CellProtocol(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.path = self.tmp / "private" / "cells.sock"
        self.frames = self.tmp / "frames"
        self.frames.mkdir()
        self.case = self.tmp / "cell"
        # Deliberately not NPZ. Only the sandbox should ever decode it.
        (self.frames / "f0.npz").write_bytes(b"opaque\xff")
        (self.frames / "f1.npz").write_bytes(b"prior")
        (self.frames / "unrelated").write_bytes(b"ignored")
        self.plugins = []
        self.executions = []
        self.lookup = stack.enter_context(patch.object(plugin_worker, "resolve_image", return_value=IMAGE))
        stack.enter_context(patch.object(plugin_worker, "PluginProcess", self._spawn))
        stack.enter_context(patch.object(python_worker, "_execute", self._execute))
        stack.enter_context(patch.object(python_worker, "run_code", python_worker.run_code))
        self.broker = rc.CellBroker(self.path)
        self.threads = []
        if hasattr(socket, "AF_UNIX"):
            self.broker.start()
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o666)
            stack.callback(self.broker.close)
        else:
            stack.enter_context(patch.object(rc, "_connect", self._connect))
            stack.callback(self._join)
        self.end_trial = rc.install_client(self.path)

    def _join(self):
        for thread in self.threads:
            thread.join(4)
            self.assertFalse(thread.is_alive())

    def _connect(self, path):
        self.assertEqual(Path(path), self.path)
        server, client = Endpoint(), Endpoint()
        server.peer, client.peer = client, server
        t = threading.Thread(target=self.broker._serve_one, args=(server,), daemon=True)
        self.threads.append(t)
        t.start()
        return client

    def _spawn(self, source, image):
        plug = Plugin(source, image)
        self.plugins.append(plug)
        return plug

    def _execute(self, inputs, image_id):
        self.executions.append((inputs, image_id))
        self.assertNotEqual(inputs, self.case / "inputs")
        self.assertEqual((inputs / "data/f0.npz").read_bytes(), b"opaque\xff")
        if (inputs / "program.py").read_text() == "raise":
            return 1, "", "bad script"
        png = io.BytesIO()
        Image.new("RGB", (4, 4), "red").save(png, "PNG")
        return 0, json.dumps({"result": {"answer": 3}, "png": rc._b64(png.getvalue())}), "diagnostic"

    def test_snapshot_and_pinned_replay(self):
        src = "# 观察\nresult = {'answer':3}\n"
        self.assertEqual(python_worker.run_code(src, self.frames, self.case), {"answer": 3})
        manifest = json.loads((self.case / "manifest.json").read_bytes())
        self.assertEqual(manifest["image"], IMAGE[0])
        self.assertEqual(set(manifest["files"]), {"f0.npz", "f1.npz"})
        self.assertEqual((self.case / "inputs/program.py").read_text(encoding="utf8"), src)
        self.assertEqual((self.case / "inputs/data/f1.npz").read_bytes(), b"prior")
        self.assertEqual((self.case / "stderr.log").read_bytes(), b"diagnostic")
        self.assertTrue((self.case / "view.png").read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(python_worker.replay_code(self.case), {"answer": 3})
        self.assertEqual(len(self.executions), 2)
        self.assertTrue(all(i == IMAGE[0] and not p.exists() for p, i in self.executions))
        self.lookup.assert_called_once_with()

    def test_multi_view_snapshot_and_path_validation(self):
        (self.frames / "cam_wrist-1.npz").write_bytes(b"wrist")
        python_worker.run_code("result = {}", self.frames, self.case)
        self.assertEqual((self.case / "inputs/data/cam_wrist-1.npz").read_bytes(), b"wrist")
        for extras in (["cam_../side.npz"], ["cam_.npz"], [f"cam_{n}.npz" for n in range(17)]):
            with self.assertRaises(ValueError):
                rc._names(["f0.npz", *extras])

    def test_large_primary_is_sent_once_and_both_worker_names_preserve_its_bytes(self):
        head = b"\x80" * (8 * rc.MIB + 1)
        for name in ("f0.npz", "cam_head_camera.npz"):
            (self.frames / name).write_bytes(head)
        (self.frames / "cam_wide_camera.npz").write_bytes(b"wide")
        with (patch.object(rc, "_read_packets", wraps=rc._read_packets) as receive,
              patch.object(python_worker, "_execute", return_value=(0, '{"result":3}', ""))):
            self.assertEqual(python_worker.run_code("result = 3", self.frames, self.case), 3)
        sizes = receive.call_args.args[1]
        self.assertEqual(sizes, {
            "f0.npz": len(head), "cam_head_camera.npz": "=f0", "cam_wide_camera.npz": 4, "f1.npz": 5,
        })
        manifest = json.loads((self.case / "manifest.json").read_bytes())
        self.assertEqual(set(manifest["files"]), set(sizes))
        for name in manifest["files"]:
            self.assertEqual(manifest["files"][name], python_worker.digest(self.frames / name))
            self.assertEqual(manifest["files"][name], python_worker.digest(self.case / "inputs/data" / name))

    def test_primary_alias_survives_filesystems_without_hardlinks(self):
        con = Endpoint()
        con.left = b"frame"
        with patch.object(rc.os, "link", side_effect=OSError):
            rc._read_packets(con, {"f0.npz": 5, "cam_head.npz": "=f0"}, self.tmp)
        self.assertEqual((self.tmp / "cam_head.npz").read_bytes(), b"frame")
        self.assertFalse((self.tmp / "cam_head.npz").samefile(self.tmp / "f0.npz"))

    def test_stream_rejects_invalid_sizes_and_counts_aliases_in_the_logical_budget(self):
        full = {f"f{i}.npz": rc.FRAME_LIMIT for i in range(5)}
        rc._stream_layout(full)
        for sizes in ({"f0.npz": 0}, {"f0.npz": True}, {"f0.npz": rc.FRAME_LIMIT + 1},
                      {"f0.npz": 1, "f1.npz": "=f0"}, {"f0.npz": 1, "cam_a.npz": "=f1"},
                      {"f0.npz": 1, "cam_a.npz": "=f0", "cam_b.npz": "=f0"},
                      {**full, "cam_head.npz": "=f0"}):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                rc._read_packets(None, sizes, self.tmp)
        self.assertFalse((self.tmp / "f0.npz").exists())

    def test_small_frames_use_the_original_base64_message(self):
        with patch.object(rc, "_rpc", wraps=rc._rpc) as send:
            python_worker.run_code("result = {}", self.frames, self.case)
        self.assertEqual(send.call_args.args[1]["frames"],
                         {"f0.npz": rc._b64(b"opaque\xff"), "f1.npz": rc._b64(b"prior")})
        self.assertIsNone(send.call_args.kwargs.get("packets"))

    def test_failure_preserves_inputs_and_diagnostics(self):
        with self.assertRaisesRegex(ValueError, "bad script"):
            python_worker.run_code("raise", self.frames, self.case)
        self.assertEqual((self.case / "inputs/program.py").read_bytes(), b"raise")
        self.assertTrue((self.case / "manifest.json").exists())
        self.assertIn("bad script", (self.case / "error.txt").read_text())

    def test_no_host_paths_commands_or_image_choice(self):
        good = dict(op="cell", source="ok", frames={"f0.npz": "YQ=="})
        invalid = [dict(good, **{k: "anything"}) for k in ("path", "case_dir", "image_id", "command")]
        invalid += [
            dict(good, frames={"f0.npz": "YQ==", key: "YQ=="})
            for key in ("../x", "/etc/passwd", "f5.npz", "f0_masks.npz")
        ]
        invalid += [
            dict(good, frames={"f0.npz": "!!!"}),
            {"op": "plugin", "source": "x", "image": IMAGE},
            {"op": "exec", "shell": "x"},
            {"op": "image", "file": "x"},
        ]
        for request in invalid:
            with self.subTest(request=request), rc._connect(self.path) as con:
                with self.assertRaises(ValueError):
                    rc._rpc(con, request, rc.CELL_LIMIT, 3)
        with self.assertRaises(ValueError):
            python_worker.run_code("ok", self.frames, self.case, image_id="sha256:" + "f" * 64)
        self.assertFalse(self.executions or self.plugins)

    def test_plugins_persist_independently_and_reuse_pixels(self):
        image = plugin_worker.resolve_image()
        a = plugin_worker.PluginProcess("A", image)
        b = plugin_worker.PluginProcess("B", image)
        try:
            self.assertEqual(a.hooks, Plugin.hooks)
            self.assertEqual(a.call(META, PIXELS), {"note": "1"})
            with patch.object(rc, "_b64", side_effect=AssertionError("redundant encode")):
                self.assertEqual(a.call(dict(META, phase="on_motion"), PIXELS), {"note": "2"})
            self.assertEqual(b.call(META, PIXELS), {"note": "1"})
            self.assertEqual(self.plugins[0].history[-1][1:], (PIXELS, 0.25))
            self.assertEqual(self.plugins[1].image, IMAGE)
            with self.assertRaisesRegex(ValueError, "limit"):
                plugin_worker.PluginProcess("C", image)
        finally:
            a.close()
            b.close()
            b.close()
        self.assertTrue(all(w.closed.wait(1) for w in self.plugins))
        self.lookup.assert_called_once_with()

    def _delayed_cleanup(self, terminal):
        plug = plugin_worker.PluginProcess("A", IMAGE)
        worker = self.plugins[-1]
        entered, release, returned = threading.Event(), threading.Event(), threading.Event()

        def slow_close():
            entered.set()
            release.wait(5)
            worker.closed.set()

        worker.close = slow_close
        if terminal and self.end_trial:
            self.end_trial()

        def close_client():
            plug.close()
            returned.set()

        drain = None
        client = threading.Thread(target=close_client, daemon=True)
        client.start()
        try:
            self.assertTrue(entered.wait(2))
            self.assertEqual(returned.wait(1 if terminal else .1), terminal)
            self.assertFalse(worker.closed.is_set())
            if terminal and self.broker._listener is not None:
                drain = threading.Thread(target=self.broker.close, daemon=True)
                drain.start()
                self.assertTrue(self.broker._stop.wait(1))
                drain.join(.4)
                self.assertTrue(drain.is_alive(), "broker returned while plugin was still closing")
        finally:
            release.set()
            client.join(3)
            if drain is not None:
                drain.join(3)
                self.assertFalse(drain.is_alive())
                self.assertFalse(self.broker._connections)
        self.assertTrue(worker.closed.wait(2))
        self.assertTrue(returned.is_set())
        plug.close()

    def test_terminal_client_exits_during_broker_cleanup(self):
        self._delayed_cleanup(True)

    def test_active_replacement_still_waits_for_broker_cleanup(self):
        self._delayed_cleanup(False)

    def test_plugin_errors_close_workers(self):
        for meta, pixels, t in [
            (META, b"short", 0.25),
            (dict(META, source="x"), PIXELS, 0.25),
            (META, PIXELS, 1),
            (dict(META, image_shape=[2, -3]), PIXELS, 0.25),
        ]:
            plug = plugin_worker.PluginProcess("A", IMAGE)
            with self.assertRaises(ValueError):
                plug.call(meta, pixels, t)
            self.assertTrue(self.plugins[-1].closed.wait(1))
            self.assertFalse(self.plugins[-1].history)
        plug = plugin_worker.PluginProcess("B", IMAGE)
        plug._stream.close()  # abrupt candidate exit
        self.assertTrue(self.plugins[-1].closed.wait(1))

    def test_reject_oversized_message_without_reading_body(self):
        with rc._connect(self.path) as con:
            con.sendall(struct.pack("!I", rc.CELL_LIMIT + 1))
            self.assertIn("oversized", rc._receive(con, 4096, 3)["error"])

    @unittest.skipUnless(hasattr(socket, "AF_UNIX"), "requires native AF_UNIX")
    def test_broker_shutdown(self):
        plug = plugin_worker.PluginProcess("job", IMAGE)
        self.broker.close()
        self.assertFalse(self.path.exists())
        self.assertTrue(self.plugins[-1].closed.is_set())
        self.assertFalse(self.broker._connections)
        plug.close()


if __name__ == "__main__":
    unittest.main()
