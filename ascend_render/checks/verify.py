import numpy as np
import torch

from checks import KEYS
from renderer.strip import Renderer, Scene, dev


def start():
    torch.npu.set_device("npu:0")
    print(torch.npu.get_device_name(0))
    return torch.npu.Stream()


def stress():
    torch.npu.set_device("npu:0")
    with torch.npu.stream(start()):
        r = Renderer(64)
        cam = dev(np.float32([[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 32]]))
        poses = dev(np.float32([[[0, 0, 0, 0, 0, 0, 1]]]))
        for nt in [1025, 4097, 13001]:
            # Same coverage. Last face is nearest; 0.1 mm difference at one metre.
            z = np.full(nt, 100.0, dtype="f")
            z[-1] = 99.99
            pts = np.float32([[-7, -7, 1], [7, -7, 1], [0, 7, 1]])
            v = np.tile(pts, (nt, 1))
            v[:, 2] = np.repeat(z, 3)
            c = np.tile(np.float32([0.2, 0, 0, -1]), (len(v), 1))
            c[-3:, 0] = 0.9
            n = np.tile(np.float32([0, 0, 1]), (len(v), 1))
            f = np.arange(len(v), dtype="i").reshape(-1, 3)
            scene = Scene([(0, v, n, c, f)], leaf=128)
            out = r.draw(scene, poses, cam)
            val = out[0, 32, 32].cpu().numpy()
            print(nt, val, r.stats[:, :3].cpu().numpy())
            assert abs(val[0] - 0.9) < 0.001 and abs(val[3] - 99.99) < 0.001
        print("PASSED")


@torch.no_grad()
def tests():
    stress()
    with torch.npu.stream(start()):
        r = Renderer(64)
        cam = dev(np.float32([[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 32]]))
        pose1 = dev(np.float32([[[0, 0, 0, 0, 0, 0, 1]]]))

        def draw(points):
            f = np.int32([[0, 1, 2]])
            scene = Scene(
                [
                    (
                        0,
                        np.float32(points),
                        np.tile([0, 0, -1], (3, 1)),
                        np.float32([[0, 0, 1, -1], [1, 0, 1, -1], [0, 1, 1, -1]]),
                        f,
                    )
                ]
            )
            return r.draw(scene, pose1, cam)[0].cpu().numpy()

        z = draw([[-1, -1, 0.5], [1, -1, 3], [0, 1, 3]])
        visible = z[:, :, 3] < 1000
        print("clipped pixels", visible.sum(), z[visible, 3].min())
        assert visible.sum() > 50 and z[visible, 3].min() >= 1.199
        z = draw([[-10, -10, 20], [20, -20, 40], [0, 30, 60]])
        # Projected coordinates (16,48),(48,48),(32,16), known attributes.
        y, x = np.where(z[:, :, 3] < 1000)
        w2 = (48 - y - 0.5) / 32
        w1 = (x + 0.5 - 16 - 16 * w2) / 32
        w0 = 1 - w1 - w2
        inv = w0 / 20 + w1 / 40 + w2 / 60
        uv = np.stack([w1 / 40 / inv, w2 / 60 / inv], 1)
        uv_error = np.max(abs(z[y, x, :2] - uv))
        depth_error = np.max(abs(z[y, x, 3] - 1 / inv))
        print("perspective check", len(y), uv_error, depth_error)
        assert len(y) > 450 and uv_error < 0.0001 and depth_error < 0.001
    print("Projection and clipping passed")


def shadow_edge():
    """A magnified shadow edge must not jump at texel boundaries."""
    from renderer.materials import Materials, unit, vec

    s = 128
    shader = Materials([], [(0.6, 0.0, 0.0)], vec([[0.7, 0.7, 0.7]]))
    shader.sky = vec([0.0, 0.0, 1.0])
    cam = vec([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 100])
    fg = torch.zeros((1, 4, s, s), device="npu")
    fg[:, 2] = -1
    fg[:, 3] = 100
    room = torch.zeros_like(fg)
    room[:, 3] = 200
    t = torch.linspace(-0.02, 0.02, s, device="npu")
    ray = torch.stack([t.expand(s, s), -t[:, None].expand(s, s), torch.ones_like(t).expand(s, s)])[None]
    rays = torch.zeros_like(ray), ray, unit(-ray)
    shadow = torch.full((256, 256), 150.0, device="npu")
    shadow[:, :128] = 50.0
    for z, axis in ((shadow, 1), (shadow.T.contiguous(), 0)):
        rgb, _ = shader.shade(fg, room, rays, cam, z)
        line = rgb[0, 0].cpu().numpy().mean(axis=1 - axis)
        assert np.isfinite(line).all() and np.ptp(line) > 0.15
        step = np.abs(np.diff(line)).max() / np.ptp(line)
        print("Maximum normalized shadow step", axis, step)
        assert step < 0.055


def compare(task):
    """Check full trajectories against archived depth. Isolate shadow contribution at key poses."""
    import json

    from PIL import Image

    from tasks import ROOT, actions, create
    from views import Cameras

    out = ROOT / "results"
    checks = {}
    frames = KEYS[task]
    w, _ = create(task)
    path = out / (task + ".bin")
    out = out / "checks"
    out.mkdir(exist_ok=True)
    with path.open("rb") as f:
        cams = Cameras(w, shadows=True)
        v = cams.views[0]
        try:
            for i, action in enumerate(actions(w, task)):
                w.step_pandaomron(action)
                rgb, z = cams.capture(w.data, i % 10 == 0)[0]
                old = np.frombuffer(f.read(rgb.numel()), dtype=np.uint8).reshape(rgb.shape)
                depth = np.frombuffer(f.read(z.numel() * 4), dtype=np.float32).reshape(z.shape)
                np.testing.assert_array_equal(z.cpu().numpy(), depth, err_msg=f"{task} frame {i}")
                if i not in frames:
                    continue
                now = rgb.cpu().numpy()
                # Move only the shadow proxies outside the light frustum. The next submit refreshes inputs.
                with torch.npu.stream(v.stream):
                    v.device_inputs[-1][..., 2] += 10000
                    v.graph.replay()
                    v.stream.synchronize()
                unshadowed = rgb.cpu().numpy()
                change = (unshadowed.astype(int) - now).mean(-1)
                checks[i] = int((change > 4).sum())
                for mode, pixels in (("before", old), ("after", now), ("static", unshadowed)):
                    Image.fromarray(np.hstack(pixels)).save(out / f"{task}{i}-{mode}.png")
            assert not f.read(1) and max(checks.values()) > 0
            result = dict(task=task, depth_identical_frames=i + 1, shadow_pixels_over_4=checks)
            (out / f"{task}-checks.json").write_text(json.dumps(result, indent=2))
            print(result)
        finally:
            cams.close()


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--compare", action="store_true", help="Requires results/{grasp,doors}.bin on 212")
    args = cli.parse_args()
    tests()
    shadow_edge()
    if args.compare:
        for task in ("grasp", "doors"):
            compare(task)
