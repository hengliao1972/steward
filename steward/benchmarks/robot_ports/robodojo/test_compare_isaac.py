"""Synthetic, temporary captures exercise comparison logic without accelerator claims."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import compare_isaac as audit
from check_dynamics import FIELDS


class Fixture:
    steps = 0
    success = done = False

    def __init__(self, native):
        self.native = native
        self.engine = SimpleNamespace(frames={name: np.eye(4) for name in audit.BLOCKS})
        self.specs = {name: dict(K=np.eye(3)) for name in audit.CAMERAS}
        self.views = {name: dict(intrinsic_matrix=np.eye(3)) for name in audit.CAMERAS}

    def state(self):
        return {name: float(self.steps) for name in audit.JOINTS}

    def blocks(self):
        return list(self.engine.frames.values())

    def camera(self, name):
        return np.eye(4)

    def capture(self, name, spec):
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[0, 0] = self.steps + 1
        return rgb, np.ones((480, 640), np.uint16)

    def step(self, command):
        np.testing.assert_array_equal(np.concatenate([command[k] for k in FIELDS]), ACTIONS[self.steps])
        self.steps += 1
        self.engine.frames["block_0"][0, 3] += .001

    def contacts(self):
        return [("block_0", "table")]

    def evidence(self):
        if self.native:
            return dict(physics_device="cuda:0", gpu_dynamics=True, gpu="synthetic", renderer="isaac-rtx",
                        render_products=3, physics_steps=10*self.steps)
        return dict(physics_device="npu:0", render_device="npu:0", physics_steps=10*self.steps,
                    solver="ascendc-x5-impulses", kernel_sha256="0"*64, render_frames=6,
                    view=dict(device="npu:0", raster="ascendc-t2", frames=6))


ACTIONS = np.arange(42, dtype=float).reshape(3, 14)/42


def test_native_probe_explicitly_enables_gpu_physics_only_during_startup(monkeypatch, tmp_path):
    import isaac

    def configure(*args):
        return SimpleNamespace(sim=SimpleNamespace(device="cpu", use_fabric=False))

    def start(source, task, seed, path, out):
        return isaac.configuration(source, task, seed)

    monkeypatch.setattr(isaac, "configuration", configure)
    monkeypatch.setattr(isaac, "Isaac", start)
    cfg = audit.gpu_driver(tmp_path, 0, tmp_path, tmp_path)
    assert cfg.sim.device == "cuda:0" and cfg.sim.use_fabric
    assert isaac.configuration is configure


def test_manifest_is_flushed_before_kit_shutdown_and_withdrawn_on_close_error(monkeypatch, tmp_path):
    path = tmp_path / "Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_0.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    args = SimpleNamespace(assets=tmp_path, source=tmp_path, seed=0, layout=0, steps=1, every=1,
                           actions=tmp_path/"actions.npz", out=tmp_path/"episode", backend="isaac")
    np.savez(args.actions, actions=ACTIONS)
    driver = Fixture(True)
    manifest = args.out/"manifest.json"

    def close():
        assert json.loads(manifest.read_bytes())["scene"]["steps"] == 1
        raise RuntimeError("close failed")

    driver.close = close
    monkeypatch.setattr(audit, "gpu_driver", lambda *args: driver)
    monkeypatch.setattr(audit, "GpuProbe", lambda backend: backend)
    with pytest.raises(RuntimeError, match="close failed"):
        audit.capture(args)
    assert not manifest.exists()


@pytest.fixture
def captures(tmp_path):
    scene = dict(task=audit.TASK, steps=len(ACTIONS), seed=0, layout=0, layout_sha256="0"*64,
                 pairs=audit.PAIRS, every=4, cameras=audit.CAMERAS)
    paths = tmp_path/"gpu", tmp_path/"npu"
    for path, native in zip(paths, (True, False), strict=True):
        path.mkdir()
        driver = Fixture(native)
        result = audit.record(driver, driver.specs, ACTIONS, 4, path, driver if native else None)
        (path/"manifest.json").write_text(json.dumps(dict(scene=scene, **result)))
    return paths


def edit(path, key, index, value, name="trace.npz"):
    manifest = json.loads((path/"manifest.json").read_bytes())
    arrays = audit.read_arrays(path, manifest, name)
    arrays[key][index] = value
    np.savez(path/name, **arrays)
    manifest["files"][name] = audit.sha(path/name)
    (path/"manifest.json").write_text(json.dumps(manifest))


def test_reset_and_final_cameras_and_all_physics_steps(captures):
    gpu, npu = captures
    with np.load(npu/"trace.npz") as data:
        np.testing.assert_allclose(data["blocks"][:, 0, 0, 3], [0., .001, .002, .003])
    result = audit.compare(gpu, npu)
    assert result["sampled_exact_equal"] and result["valid"]
    assert [frame["step"] for frame in result["frames"]] == [0, 3]
    assert list(result["frames"][0]["cameras"]) == list(audit.CAMERAS)


def test_initial_and_intermediate_physics_and_each_camera_can_fail(captures):
    gpu, npu = captures
    edit(npu, "joints", (0, 3), .01)
    edit(npu, "joints", (2, 15), 2.003)
    edit(npu, "blocks", (1, 2, 2, 3), -.005)
    edit(npu, "contacts", (1, 0), True)
    edit(npu, "cam_head_rgb", (1, 2, 1), 255, "frame_0000.npz")
    edit(npu, "cam_left_wrist_mm", (3, 4), 0, "frame_0003.npz")
    edit(npu, "cam_left_wrist_mm", (2, 2), 46, "frame_0003.npz")
    edit(npu, "cam_right_wrist_pose", (2, 3), .04, "frame_0003.npz")
    edit(npu, "cam_right_wrist_K", (0, 0), 3., "frame_0003.npz")
    report = audit.compare(gpu, npu)
    assert report["valid"] and not report["sampled_exact_equal"]
    assert report["physics"]["arm_rad"] == .01
    assert report["physics"]["reset"]["arm_rad"] == .01
    assert report["physics"]["finger_mm"] == pytest.approx(3)
    assert report["physics"]["blocks"]["position_mm"] == 5
    assert report["physics"]["contact_mismatch_steps"] == [2]
    assert report["frames"][0]["cameras"]["cam_head"]["rgb_max"] == 255
    cameras = report["frames"][1]["cameras"]
    assert cameras["cam_left_wrist"]["depth_mask_mismatch"] == 1
    assert cameras["cam_left_wrist"]["depth_max_mm"] == 45
    assert cameras["cam_right_wrist"]["position_mm"] == 40
    assert cameras["cam_right_wrist"]["intrinsics_px"] == 2


def test_wrong_actions_and_invalid_inputs_are_rejected(captures):
    gpu, npu = captures
    edit(npu, "actions", (1, 6), .7)
    with pytest.raises(ValueError, match="actions"):
        audit.compare(gpu, npu)
    for bad in (ACTIONS[:0], ACTIONS[:, :-1], np.full_like(ACTIONS, np.nan), ACTIONS+1):
        with pytest.raises(ValueError):
            audit.validate_actions(bad)


def test_rejects_relabelled_data_missing_frames_and_tampering(captures, tmp_path, monkeypatch):
    gpu, npu = captures
    with pytest.raises(ValueError, match="Invalid isaac capture"):
        audit.compare(npu, npu)
    with (gpu/"frame_0000.npz").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="incomplete"):
        audit.compare(gpu, npu)
    (gpu/"frame_0000.npz").unlink()
    report = tmp_path/"report.json"
    monkeypatch.setattr(sys, "argv", ["compare_isaac.py", "compare", "--gpu", str(gpu), "--npu", str(npu),
                                      "--out", str(report)])
    assert audit.main() == 2
    assert json.loads(report.read_bytes())["valid"] is False


def test_no_nonfinite_or_missing_depth_can_pass(captures):
    gpu, npu = captures
    edit(gpu, "cam_head_mm", Ellipsis, 0, "frame_0000.npz")
    with pytest.raises(ValueError, match="common valid depth"):
        audit.compare(gpu, npu)
    edit(gpu, "blocks", (1, 0, 0, 1), np.nan)
    with pytest.raises(ValueError, match="finite"):
        audit.compare(gpu, npu)


@pytest.mark.parametrize("native,update", [
    (True, {"physics_device": "cpu"}), (True, {"gpu_dynamics": False}), (True, {"render_products": 1}),
    (False, {"render_device": "cpu"}), (False, {"physics_steps": 29}), (False, {"render_frames": 5}),
    (False, {"kernel_sha256": ""}), (False, {"solver": "host"}),
])
def test_runtime_evidence_is_required(native, update):
    fixture = Fixture(native)
    fixture.steps = 3
    with pytest.raises(ValueError):
        audit.validate_evidence("isaac" if native else "isaac-npu", fixture.evidence() | update, 3, 2)


def test_gpu_camera_reads_the_rendered_prim_from_fabric_after_motion(monkeypatch):
    capture = SimpleNamespace(camera_names=[["cam_right_wrist", "cam_left_wrist"]],
                              camera_prim_paths=[["/right", "/left"]])
    probe = object.__new__(audit.GpuProbe)
    probe.env = SimpleNamespace(capture_manager=capture)
    current = np.array([[0., 1., 0., 0.], [-1., 0., 0., 0.],
                        [0., 0., 1., 0.], [1., 2., 3., 1.]])
    refreshed = []

    def read(path):
        assert path == "/left" and refreshed.pop()
        return current

    hierarchy = SimpleNamespace(update_world_xforms=lambda: refreshed.append(True), get_world_xform=read)
    interface = SimpleNamespace(get_fabric_hierarchy=lambda fid, sid: {(41, 42): hierarchy}[fid, sid])
    stage = SimpleNamespace(GetFabricId=lambda: 41, GetStageIdAsStageId=lambda: 42,
                            GetPrimAtPath=lambda path: SimpleNamespace(IsValid=lambda: path == "/left"))
    monkeypatch.setitem(sys.modules, "usdrt", SimpleNamespace(Sdf=SimpleNamespace(Path=str),
                        hierarchy=SimpleNamespace(IFabricHierarchy=lambda: interface)))
    monkeypatch.setitem(sys.modules, "isaacsim.core.utils.stage",
                        SimpleNamespace(get_current_stage=lambda *, fabric: stage if fabric else None))
    expected = np.array([[0., 1., 0., 1.], [1., 0., 0., 2.],
                         [0., 0., -1., 3.], [0., 0., 0., 1.]])
    np.testing.assert_array_equal(probe.camera("cam_left_wrist"), expected)
    current[3, 0] = .25
    assert probe.camera("cam_left_wrist")[0, 3] == .25
    with pytest.raises(ValueError, match="Missing Fabric camera"):
        probe.camera("cam_right_wrist")
    current[3, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        probe.camera("cam_left_wrist")
