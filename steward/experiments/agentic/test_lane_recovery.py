"""Real loopback probes and isolated Linux worker crashes, without an NPU or model."""

from contextlib import chdir
import errno
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import lane
from rsi_worker import first_port, initialize, port_pair


class Recovery(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, RSI_WORKER_ROLE="kitchen", RSI_PORT_BASE="31000"))
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(chdir(self.root))
        self.enterContext(patch.object(lane, "ROOT", self.root))
        initialize()

    def test_second_socket_busy_stays_in_block_and_wraps(self):
        with socket.socket() as other:
            # Windows can reserve a band immediately below an ephemeral port.
            for low in range(29000, 38000, 100):
                port = low + 98
                try:
                    port_pair(low)
                    port_pair(port)
                    other.bind(("127.0.0.1", port + 1))
                except OSError:
                    continue
                break
            else:
                self.fail("No free loopback sockets for the port collision fixture")
            os.environ["RSI_PORT_BASE"] = str(low)
            selected = port_pair(port, 0)
            self.assertEqual(selected, low)
            with self.assertRaises(OSError):
                port_pair(port)

    def test_port_exhaustion_and_unrelated_error(self):
        for number, calls in [(errno.EADDRINUSE, 50), (errno.EACCES, 1)]:
            with patch("rsi_worker.socket.socket") as sock:
                bind = sock.return_value.__enter__.return_value.bind
                bind.side_effect = OSError(number, "busy")
                with self.assertRaises(OSError) as ex:
                    port_pair(first_port(1), 1)
                self.assertEqual(number, ex.exception.errno)
                self.assertEqual(bind.call_count, calls)
        with self.assertRaises(ValueError):
            port_pair(first_port(2), 1)

    def test_recovery_respects_ownership_and_published_result(self):
        f = Path("active/10-000-b-libero-1.json")
        lane.save(f, dict(g="libero", i=1, revision="base", tag="b-libero-1", card=0, owner="a"))
        d = Path("runs/b-libero-1")
        d.mkdir()
        lane.save(d / "result.json", {"success": True})
        lane.recover_claims(0, "b", -9)
        self.assertTrue(f.exists())
        lane.recover_claims(0, "a", -9)
        self.assertEqual(lane.read(d / "result.json"), {"success": True})
        self.assertFalse(f.exists())
        self.assertTrue((Path("done") / f.name).exists())

    def test_unusable_block_keeps_queue_unclaimed(self):
        q = Path("queue/10-000-b-libero-1.json")
        job = dict(g="libero", i=1, revision="base", tag="b-libero-1")
        lane.save(q, job)
        with patch.object(lane, "port_pair", side_effect=OSError(errno.EADDRINUSE, "busy")):
            with self.assertRaises(OSError):
                lane.worker(0, self.root, "a", -1, os.getppid())
        self.assertEqual(lane.read(q), job)
        self.assertFalse(list(Path("active").iterdir()))

    def test_orphaned_worker_does_not_claim_more_work(self):
        Path("queue/10-000-b-libero-0.json").touch()
        with patch.object(lane, "port_pair", side_effect=AssertionError("orphan still polling")):
            lane.worker(0, self.root, "a", -1, -1)
        self.assertFalse(list(Path("active").iterdir()))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux worker lock")
    def test_card_lock_keeps_existing_worker_and_sam(self):
        import fcntl

        Path("lane-0.pid").write_text("100")
        with (open("lane-0.lock", "a") as lock,
              patch.dict(os.environ, SAM_CARDS="0"),
              patch.object(lane, "worker_base", return_value=self.root),
              patch.object(lane, "ready") as ready,
              patch.object(lane.subprocess, "run") as launch):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                lane.run(0)
            ready.assert_not_called()
            launch.assert_not_called()
            self.assertEqual(Path("lane-0.pid").read_text(), "100")

    def exercise_guardian(self, script, *, retries=3):
        # Use a separate test process for Linux's child subreaper setting.
        (self.root / "guidance.txt").touch()
        for i in range(3):
            lane.save(Path(f"queue/10-00{i}-b-libero-{i}.json"),
                      dict(g="libero", i=i, tag=f"b-libero-{i}", revision="base"))
        (self.root / "boot.sh").write_text('exec "$PYTHON_TEST" mock_trial.py "$@"\n')
        (self.root / "mock_trial.py").write_text(
            "from pathlib import Path\nimport time, signal, sys, os\ntag = sys.argv[-1]\n"
            "d = Path('runs') / tag\nd.mkdir()\n"
            "with Path('executed').open('a') as f:\n    print(tag, file=f)\n" + script)
        cmd = ("from pathlib import Path; import lane; lane.ROOT=Path.cwd(); "
               "lane.supervise(0, Path.cwd())")
        env = dict(os.environ, PYTHON_TEST=sys.executable, PYTHONPATH=str(Path(lane.__file__).parent),
                   RSI_LANE_RESTARTS=str(retries))
        result = subprocess.run([sys.executable, "-B", "-c", cmd], env=env,
                                capture_output=True, text=True, timeout=25)
        self.assertFalse(Path("lane-0.worker.pid").exists())
        self.assertFalse(list(Path("active").glob("*.json")))
        return result

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux worker supervisor")
    def test_drain_reconciles_interrupted_trial_without_claiming_again(self):
        result = self.exercise_guardian('Path("DRAIN").touch()\nos.kill(os.getpid(), signal.SIGKILL)')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path("executed").read_text().splitlines(), ["b-libero-0"])
        self.assertEqual(len(list(Path("queue").glob("*.json"))), 2)
        self.assertNotIn("restarting worker", result.stdout)
        self.assertTrue(lane.read("runs/b-libero-0/result.json")["infra_error"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux worker supervisor")
    def test_consecutive_errors_pause_without_consuming_remaining_queue(self):
        result = self.exercise_guardian("raise SystemExit(9)", retries=1)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("restart budget exhausted", result.stderr)
        self.assertEqual(result.stdout.count("restarting worker"), 1)
        self.assertEqual(Path("executed").read_text().splitlines(), ["b-libero-0", "b-libero-1"])
        self.assertEqual(len(list(Path("queue").glob("*.json"))), 1)
        self.assertEqual(len(list(Path("done").glob("*.json"))), 2)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux worker supervisor")
    def test_worker_and_trial_sigkill(self):
        result = self.exercise_guardian("""
if tag.endswith("-0"):
    os.kill(os.getppid(), signal.SIGKILL)
    time.sleep(0.1)
if tag.endswith("-1"):
    os.kill(os.getpid(), signal.SIGKILL)
(d / "result.json").write_text('{"success":true,"infra_error":false}')
if tag.endswith("-2"):
    Path("DRAIN").touch()
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path("executed").read_text().splitlines(), [f"b-libero-{i}" for i in range(3)])
        self.assertEqual(list(Path("active").glob("*.json")), [])
        self.assertEqual(len(list(Path("done").glob("*.json"))), 3)
        self.assertTrue(lane.read("runs/b-libero-0/result.json")["success"])
        self.assertEqual(lane.read("runs/b-libero-1/result.json")["reason"], "worker_error")
        self.assertTrue(lane.read("runs/b-libero-2/result.json")["success"])


if __name__ == "__main__":
    unittest.main()
