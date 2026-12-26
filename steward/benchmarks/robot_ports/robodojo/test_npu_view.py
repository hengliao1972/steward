"""Optional Ascend image regression against identical CPU scene transforms."""
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest


def test_mirror_camera_preserves_handedness_and_reflects_optical_rays():
    pytest.importorskip("torch")
    pytest.importorskip("pxr")
    from npu_view import mirror_camera

    table = np.eye(4)
    table[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    table[1, 3] = .8
    camera = np.eye(4)
    camera[:3, 3] = [1, .2, 2]
    result = mirror_camera(camera, table, .05)
    assert np.linalg.det(result[:3, :3]) == pytest.approx(1.)
    np.testing.assert_allclose(result[:3, 3], [1., 1.3, 2.])
    # A mirrored pixel at W-x-.5 with principal point W-cx reverses the optical x ray.
    np.testing.assert_allclose(result[:3, :3] @ [-.1, .4, 1.], [.1, -.4, 1.])


def measure(view, engine, specs):
    """Time three sequential readbacks, including both light passes after each 1 mm change."""
    samples = []
    for i in range(24):
        engine.frames["block_0"][2, 3] += .001
        times = []
        for key, spec in specs.items():
            start = time.perf_counter()
            view.render(engine.frames, engine.camera(key), spec)
            times.append(1000 * (time.perf_counter() - start))
        if i >= 4:
            samples.append(times)
    total = np.sum(samples, axis=1)
    return dict(camera_p50_ms=dict(zip(specs, np.median(samples, axis=0).tolist(), strict=True)),
                total_p50_ms=float(np.median(total)), total_p95_ms=float(np.percentile(total, 95)))


@pytest.mark.skipif(os.getenv("STEWARD_TEST_NPU_VIEW") != "1", reason="requires T2 and the CPU pilot SDK")
def test_npu_studio_capture(tmp_path):
    import torch
    import torch_npu  # noqa: F401
    from port import Port, Rig, layout_file
    from physx_stack import PhysxStack
    from npu_view import NpuView

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    profile = Rig("robodojo-arx-x5").profile
    path = layout_file(assets, "stack_blocks", 0, 0)
    saved = json.loads(path.read_bytes())
    with pytest.raises(ValueError, match="logical npu:0"):
        NpuView({}, assets, saved, torch.device("cpu"))

    # Use the same stand, wrist housings and poses in both renderers. The CPU view
    # adds its own table and room, which the NPU view reads directly from USD.
    engine = PhysxStack(profile, assets, "stack_blocks", path)
    try:
        port = Port(engine, profile, tmp_path, "stack_blocks", 0, 0)
        meshes = {key: value for key, value in engine.view.meshes.items()
                  if key != "table" and not key.startswith("room_")}
        view = NpuView(meshes, assets, saved, torch.device("npu:0"))
        try:
            metrics = []

            def compare(name):
                spec = port.specs[name]
                rgb, depth = view.render(engine.frames, engine.camera(name), spec)
                ref, mm = engine.capture(name, spec)
                assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
                assert depth.shape == (480, 640) and depth.dtype == np.uint16
                assert rgb.std() > 1 and depth[240, 320] > 50
                delta = np.abs(depth.astype(float) - mm)
                mae = np.abs(rgb.astype(float) - ref).mean()
                # The Ascend shader resolves the coplanar floor and uses its
                # normal and roughness maps. Depth should still match the CPU.
                assert mae < 10.
                assert (delta > 1).mean() < .001
                metrics.append(dict(camera=name, rgb_mae=float(mae), depth_mae_mm=float(delta.mean()),
                                    depth_over_1mm=float((delta > 1).mean())))
                return depth

            initial = {key: compare(key) for key in port.camera_ids}
            assert view.evidence()["frames"] == 3
            assert view.evidence()["reflection_passes"] == 3
            assert view.evidence()["shadow_passes"] == 2
            # In-place transforms must also invalidate the shared light passes.
            engine.frames["block_0"][2, 3] += .08
            engine.view.last_frames = None
            moved = compare("cam_head")
            assert np.count_nonzero(moved != initial["cam_head"]) > 100
            assert view.evidence()["shadow_passes"] == 4
            times = measure(view, engine, port.specs)
            evidence = view.evidence()
            assert evidence["frames"] == 76 and evidence["shadow_passes"] == 52
            assert evidence["reflection_passes"] == 76
            print(json.dumps(dict(metrics=metrics, timing=times, evidence=evidence)))
        finally:
            view.close()
        view.close()
        with pytest.raises(RuntimeError, match="closed"):
            view.render(engine.frames, engine.camera("cam_head"), port.specs["cam_head"])
    finally:
        engine.close()
