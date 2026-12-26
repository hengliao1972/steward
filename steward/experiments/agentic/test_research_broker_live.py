"""Opt-in Linux CPU Docker integration test using only synthetic RGB-D samples.

From experiments/agentic:
    RSI_LIVE_CPU=1 python -B -m unittest -v test_research_broker_live

No robot, NPU/GPU, model endpoint, benchmark, image pull or SSH is required.
Only the host sees Docker. An unprivileged outer container drives the broker.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import uuid

_CELL = """
import numpy as np
with np.load(DATA / 'f0.npz', allow_pickle=False) as a, np.load(DATA / 'f1.npz', allow_pickle=False) as b:
    view = a['rgb']
    result = dict(mm=int(np.median(a['depth_mm'])), delta=int(a['depth_mm'][0,0])-int(b['depth_mm'][0,0]))
print('cpu-cell-ok')
"""

_PLUGIN = """
def on_estimate(ctx):
    state = ctx['state']
    state['n'] = state.get('n', 0) + 1
    state['mm'] = int(np.median(ctx['depth_mm']))
    return {'note': str(state['n']) + ':' + str(state['mm'])}

def on_plan(ctx):
    return {} if ctx['state']['mm'] == 320 else {'reject':'depth changed'}

def on_motion(ctx):
    near = ctx['state']['mm'] < 300 and int(ctx['rgb'][0,0,0]) == 42
    return {'action':'pause' if near else 'continue'}
"""


def _exercise():
    """Runs in the disposable candidate container, not the host test process."""
    import numpy as np
    from PIL import Image
    from research_cells import install_client

    assert os.geteuid() == 65534 and not Path("/var/run/docker.sock").exists()
    install_client("/cells.sock")
    from steward.ego.plugin_worker import resolve_image, PluginProcess
    from steward.ego.python_worker import run_code, replay_code, digest

    image = resolve_image()
    frames, case = Path("/tmp/frames"), Path("/tmp/success")
    frames.mkdir()
    rgb = np.full((48, 64, 3), 42, dtype=np.uint8)
    z = np.full(rgb.shape[:2], 320, dtype="<u2")
    np.savez_compressed(frames / "f0.npz", rgb=rgb, depth_mm=z)
    np.savez_compressed(frames / "f1.npz", rgb=rgb, depth_mm=z - 20)
    expected = {"mm": 320, "delta": 20}
    assert run_code(_CELL, frames, case) == expected
    manifest = json.loads((case / "manifest.json").read_bytes())
    assert manifest["image"] == image[0]
    assert manifest["program_sha256"] == digest(case / "inputs/program.py")
    assert manifest["files"] == {p.name: digest(p) for p in frames.iterdir()}
    assert (case / "stderr.log").read_text().strip() == "cpu-cell-ok"
    with Image.open(case / "view.png") as view:
        assert np.array_equal(np.asarray(view), rgb)
    assert replay_code(case) == expected
    failed = Path("/tmp/failure")
    try:
        run_code("raise ValueError('controlled-cell-error')", frames, failed)
    except ValueError as exc:
        assert "controlled-cell-error" in str(exc)
        assert "controlled-cell-error" in (failed / "error.txt").read_text()
    else:
        raise AssertionError("a failed cell was reported as successful")

    def call(plugin, phase):
        pixels = rgb.tobytes() + z.tobytes()
        return plugin.call(dict(image_shape=list(z.shape), phase=phase), pixels)

    active = PluginProcess(_PLUGIN, image)
    try:
        assert set(active.hooks) == {"on_estimate", "on_plan", "on_motion"}
        assert call(active, "on_estimate") == {"note": "1:320"}
        assert call(active, "on_plan") == {}
        assert call(active, "on_motion") == {"action": "continue"}
        z.fill(220)
        assert call(active, "on_estimate") == {"note": "2:220"}
        assert call(active, "on_motion") == {"action": "pause"}
        preview = PluginProcess(_PLUGIN, image)
        try:
            assert call(preview, "on_estimate") == {"note": "1:220"}
            assert call(active, "on_estimate") == {"note": "3:220"}
        finally:
            preview.close()
    finally:
        active.close()
    print(json.dumps(dict(image=image[0], result=expected, motion=["continue", "pause"])))


@unittest.skipUnless(
    sys.platform == "linux" and os.environ.get("RSI_LIVE_CPU") == "1",
    "requires RSI_LIVE_CPU=1 on Linux with the local CPU worker image",
)
class LiveBroker(unittest.TestCase):
    def test_docker_cell_and_stateful_plugin(self):
        here = Path(__file__).resolve().parent
        source = Path(os.environ.get("STEWARD_SOURCE") or here.parents[1])
        sys.path.insert(0, str(source / "src"))
        self.addCleanup(sys.path.pop, 0)
        from research_cells import CellBroker
        from steward.ego import plugin_worker, python_worker

        image = plugin_worker.resolve_image()
        name = "steward-cpu-broker-test-" + uuid.uuid4().hex
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="cpu-broker-") as tmp:
            root = Path(tmp)
            # Project only the client bindings. No Docker socket, source tree or run directory.
            client = root / "client"
            ego = client / "steward" / "ego"
            ego.mkdir(parents=True)
            for origin, dest in (
                (Path(__file__), client),
                (here / "research_cells.py", client),
                (Path(plugin_worker.__file__), ego),
                (Path(python_worker.__file__), ego),
            ):
                (dest / origin.name).write_bytes(origin.read_bytes())
            for path in (client, *client.rglob("*")):
                path.chmod(0o755 if path.is_dir() else 0o444)
            sock = root / "cells.sock"
            args = python_worker.sandbox_args(name) + [
                "--mount",
                f"type=bind,src={client},dst=/client,readonly",
                "--mount",
                f"type=bind,src={sock},dst=/cells.sock,readonly",
                "--entrypoint",
                image[1],
                image[0],
                "-I",
                "-B",
                "-u",
                "-c",
                "import sys; sys.path.insert(0,'/client'); "
                "from test_research_broker_live import _exercise; _exercise()",
            ]
            broker = CellBroker(sock).start()
            try:
                p = subprocess.run(
                    args, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=240
                )
                self.assertEqual(p.returncode, 0, p.stderr[-3000:])
                self.assertEqual(
                    json.loads(p.stdout),
                    dict(image=image[0], result={"mm": 320, "delta": 20}, motion=["continue", "pause"]),
                )
            finally:
                try:
                    subprocess.run(
                        ["docker", "rm", "-f", name],
                        timeout=15,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                finally:
                    broker.close()
            self.assertFalse(sock.exists())
            self.assertFalse(broker._connections)
            self.assertFalse(broker._server.is_alive())


if __name__ == "__main__":
    unittest.main()
