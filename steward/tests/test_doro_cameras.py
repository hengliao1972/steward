"""RSI camera capture cadence and terminal motion observations."""
import base64
import io
import json
from functools import partial

from PIL import Image
import numpy as np
import pytest

from steward.assets.generators import steward_bot
from steward.ego.rsi_runtime import RSIEgoRuntime
from steward.ego.motion_errors import SkillFailed
from steward.ego.runtime import EgoRuntime, RobotLink
from steward.ego.segmenter import Segmenter, SegmenterError
from steward.ego.skills import Job
from steward.trajectory.observations import capture_frame
from steward.world.sim import PerceptionConfig, WorldSim


@pytest.fixture
def cameras(kitchen_scene, tmp_path):
    sim = WorldSim(kitchen_scene, seed=3, perception=PerceptionConfig(mode="rgbd", masks=True))
    robot = "w:robot-1"
    for camera in sim.robot_cameras(robot):
        camera["intrinsics"].update(width=160, height=120)
    calls = []

    class LocalRobot(RobotLink):
        def sensors(self):
            return sim.sensors(robot)

        def wait_until(self, t, hold):
            return sim.wait_until(t, hold)

        def rgbd_snapshot(self, camera):
            calls.append(camera)
            return sim.rgbd_snapshot(robot, camera)

    runtime = RSIEgoRuntime(LocalRobot("http://unused"), steward_bot().to_dict(), out_dir=tmp_path)
    try:
        yield sim, runtime, calls
    finally:
        sim.stop()


def test_views_are_shared_between_decisions_and_replaced_at_motion_end(cameras):
    sim, runtime, calls = cameras
    runtime._poll_once()
    initial = runtime.observe()
    sample = runtime.observe_camera("head_camera")
    assert sample["t"] == initial["t"]
    assert sample["snapshotId"] == runtime.summary()["cameraSnapshot"]["id"]
    assert sample["frame"] == initial["views"]["head_camera"]["frame"] == "ego-map"
    assert [dict(o, camera="head_camera") for o in sample["objects"]] == [
        o for o in initial["objects"] if o["camera"] == "head_camera"]
    assert not {"visible", "surfaceLandmarks", "rgbdInBase"} & sample.keys()
    with Image.open(io.BytesIO(base64.b64decode(sample["jpeg"]))) as frame:
        assert frame.format == "JPEG" and frame.size == (160, 120)
    with pytest.raises(ValueError, match="unavailable"):
        runtime.observe_camera("missing")
    for _ in range(4):
        sim.step(10)
        runtime._poll_once()
    assert runtime.observe() == initial
    assert runtime.estimator.stamp > initial["t"]
    runtime.predict("navigate", {"x": -0.5, "y": 0})
    batch = ["head_camera", "wide_camera"]
    assert calls == batch
    for outcome in ("succeeded", "failed", "stopped"):
        if outcome == "stopped":
            runtime.executor._stop.set()
        job = Job(id="test", skill="navigate", receipt="")
        runtime.executor._publish_motion_result(job, outcome)
        assert job.state == outcome
        assert runtime.observe()["t"] == pytest.approx(sim.time)
        assert runtime.observe()["t"] > initial["t"]
        assert runtime.summary()["cameraSnapshot"]["id"] > sample["snapshotId"]
        sim.step(5)
    assert calls == batch * 4
    sim.reset()
    runtime._poll_once()
    assert calls == batch * 5
    assert runtime.observe()["t"] == pytest.approx(sim.time)


def test_failed_capture_invalidates_prior_view_and_explicit_observe_retries(cameras, monkeypatch):
    sim, runtime, calls = cameras
    runtime._poll_once()
    sim.step(10)

    def unavailable():
        raise OSError("camera link down")

    job = Job(id="test", skill="pick", receipt="")
    with monkeypatch.context() as patch:
        patch.setattr(runtime.link, "sensors", unavailable)
        runtime.executor._publish_motion_result(job, "succeeded")
        assert job.state == "succeeded"
        assert "camera link down" in job.message
    runtime._poll_once()
    with pytest.raises(RuntimeError, match="camera link down"):
        runtime.predict("pick", {"target": "e:1"})
    assert calls == ["head_camera", "wide_camera"]
    assert runtime.summary()["cameraSnapshot"]["id"] is None
    assert runtime.observe()["t"] == pytest.approx(sim.time)
    assert calls == ["head_camera", "wide_camera"] * 2


def test_unmasked_snapshot_segments_once_and_records_the_named_exposure(cameras, tmp_path, monkeypatch):
    monkeypatch.delenv("STEWARD_SEGMENTER_URL", raising=False)
    sim, runtime, calls = cameras
    sim.perception.masks = False
    runtime.config.perception_rows_per_degree = 0.8
    runtime.segmenter = Segmenter.from_files(cache_dir=tmp_path / "cache")
    runtime.capture_observation = partial(capture_frame, tmp_path)
    requests = []

    def segment(png, prompts, threshold):
        requests.append(prompts)
        if "bowl" not in prompts:
            return []
        with Image.open(io.BytesIO(png)) as image:
            mask = np.zeros((image.height, image.width), dtype=bool)
        mask[5:15, 5:15] = True
        return [("bowl", .98, mask)]

    monkeypatch.setattr(runtime.segmenter.client, "segment", segment)
    runtime._poll_once()
    count = len(requests)
    assert count and runtime.summary()["segmentation"]["frames"] == 2
    runtime._poll_once()
    sample = runtime.observe_camera("head_camera")
    assert runtime.observe_camera("head_camera")["snapshotId"] == sample["snapshotId"]
    assert len(requests) == count and calls == ["head_camera", "wide_camera"]
    bowl = next(o for o in sample["objects"] if o.get("semantic", {}).get("category") == "bowl")
    assert bowl["semantic"]["score"] == pytest.approx(.98)
    assert bowl["maskId"] and len(bowl["centerM"]) == len(bowl["sizeM"]) == 3
    saved = tmp_path / sample["trajectoryCapture"]
    assert (saved / "image.jpg").read_bytes() == base64.b64decode(sample["jpeg"])
    seg = json.loads((saved / "meta.json").read_text())["segmentation"]
    assert seg["backend"] == "sam3" and seg["cache_hit"] is False
    with np.load(saved / "masks.npz") as data:
        assert data["sam_mask"].shape == data["ego_mask"].shape
        assert data["sam_mask"].shape[0] < 120
        assert "bowl" in data["sam_labels"].item()
        assert data["sam_mask"][10, 10] != 0
    sim.perception.masks = True
    runtime._poll_once()
    native = runtime.observe_camera("head_camera")
    assert native["snapshotId"] > sample["snapshotId"] and len(requests) == count
    with np.load(tmp_path / native["trajectoryCapture"] / "masks.npz") as data:
        assert "ego_mask" in data and "sam_mask" not in data


def test_failed_segmentation_invalidates_the_snapshot_without_depth_fallback(cameras, monkeypatch):
    monkeypatch.delenv("STEWARD_SEGMENTER_URL", raising=False)
    sim, runtime, calls = cameras
    runtime._poll_once()
    sim.perception.masks = False
    runtime.segmenter = Segmenter.from_files()

    def unavailable(png, prompts, threshold):
        raise SegmenterError("sam3 unavailable")

    monkeypatch.setattr(runtime.segmenter.client, "segment", unavailable)
    with pytest.raises(RuntimeError, match="sam3 unavailable"):
        runtime._poll_once()
    assert runtime.summary()["cameraSnapshot"]["id"] is None
    runtime._poll_once()
    assert len(calls) == 4
    sim.perception.masks = True
    runtime._poll_once()
    assert runtime.summary()["cameraSnapshot"]["id"] is not None


def test_external_masks_are_requested_only_for_the_snapshot_cameras(cameras, monkeypatch):
    from steward.world.realseg import RealSegmenter

    _, runtime, calls = cameras
    masks = []

    def segment(self, rgb, points, boxes):
        masks.append(self._camera_id)
        return np.zeros(rgb.shape[:2], dtype=np.uint8), []

    monkeypatch.setenv("STEWARD_SEGMENTER_URL", "http://unused")
    monkeypatch.setattr(RealSegmenter, "_segment", segment)
    monkeypatch.setattr(RealSegmenter, "start", lambda self: pytest.fail("continuous worker started"))
    runtime._poll_once()
    runtime._poll_once()
    runtime.observe()
    assert masks == calls == ["head_camera", "wide_camera"]


def test_surface_landmarks_locate_both_ends_and_keep_dark_print_as_a_rim_candidate():
    from steward.ego.surface_landmarks import surface_landmarks

    rgb = np.full((60, 80, 3), 180, np.uint8)
    depth = np.full((60, 80), .8)
    mask = np.zeros((60, 80), np.uint16)
    mask[25:35, 10:66] = 7
    rgb[28:32, 21:25] = 10
    rgb[25:35, 60:66] = [230, 100, 40]
    sample = surface_landmarks({"depth": depth, "mask": mask, "rgb": rgb, "fovy": 60},
                               {"p": [0, 0, 0], "q": [1, 0, 0, 0]})
    region, = sample["regions"]
    ends = sorted(region["ends"], key=lambda end: end["uv"][0])
    assert ends[0]["rgb"] == [180, 180, 180]
    assert ends[1]["rgb"] == [230, 100, 40]
    rim, = region["darkMarks"]
    assert rim["uv"] == pytest.approx([22.5 / 79, 29.5 / 59], abs=.001)
    assert rim["rimMapM"][0] == pytest.approx(.8)
    assert not region["clipped"]


def test_observe_multiple_cameras_shares_one_refresh_and_preserves_separate_exposures(cameras, tmp_path):
    sim, runtime, calls = cameras
    runtime._poll_once()
    before = runtime.observe_camera("head_camera")
    runtime.capture_observation = partial(capture_frame, tmp_path)
    sim.step(10)
    names = ["wide_camera", "head_camera"]
    views = runtime.observe_cameras(names, refresh=True)["views"]
    assert calls == ["head_camera", "wide_camera"] * 2
    assert [v["camera"] for v in views] == names
    assert len({v["trajectoryCapture"] for v in views}) == 2
    assert {v["snapshotId"] for v in views} == {before["snapshotId"] + 1}
    assert views[0]["t"] == views[1]["t"] > before["t"]
    for view in views:
        assert (tmp_path / view["trajectoryCapture"] / "image.jpg").read_bytes() == base64.b64decode(view["jpeg"])
    assert runtime.observe_camera(names[0])["snapshotId"] == views[0]["snapshotId"]
    for bad in [[], [names[0]] * 2, [names[0], "missing"], names[0]]:
        with pytest.raises(ValueError):
            runtime.observe_cameras(bad, refresh=True)
    assert len(calls) == 4


def test_live_cameras_read_only_the_requested_views_in_order(cameras, monkeypatch):
    _, runtime, calls = cameras
    monkeypatch.setattr(runtime.link, "rgbd", runtime.link.rgbd_snapshot)
    names = ["wide_camera", "head_camera"]
    for bad in [[], ["unknown"], [names[0]] * 2]:
        with pytest.raises(ValueError):
            EgoRuntime.observe_cameras(runtime, bad)
    with pytest.raises(ValueError, match="refresh"):
        EgoRuntime.observe_cameras(runtime, names, refresh=True)
    views = EgoRuntime.observe_cameras(runtime, names)["views"]
    assert [v["camera"] for v in views] == calls == names
    assert all(v["jpeg"] and "objects" in v for v in views)


def test_explicit_refresh_captures_a_later_world_instant_without_moving(cameras):
    sim, runtime, calls = cameras
    runtime._poll_once()
    before = runtime.observe_camera("head_camera")
    same_time = runtime.refresh_camera("head_camera")
    assert same_time["elapsedSinceSnapshotS"] == 0
    sim.step(20)
    assert runtime.observe_camera("wide_camera")["snapshotId"] == same_time["snapshotId"]
    after = runtime.refresh_camera("head_camera")
    assert after["elapsedSinceSnapshotS"] == pytest.approx(sim.time - before["t"])
    assert after["elapsedSinceSnapshotS"] > 0
    assert after["snapshotId"] == runtime.summary()["cameraSnapshot"]["id"] > before["snapshotId"]
    assert runtime.observe_camera("wide_camera")["t"] == after["t"]
    assert calls == ["head_camera", "wide_camera"] * 3


def test_head_view_keeps_the_exposure_heading_across_later_odometry(cameras, monkeypatch):
    sim, runtime, _ = cameras
    monkeypatch.setattr("steward.ego.rsi_runtime.assembly_enabled", lambda: True)
    runtime._poll_once()
    yaw = runtime.estimator.odometry["yaw"]
    frame = runtime.observe_camera("head_camera")
    assert frame["baseYaw"] == yaw
    assert "baseYaw" not in runtime.observe_camera("wide_camera")
    sim.step(10)
    runtime._poll_once()
    monkeypatch.setitem(runtime.estimator.odometry, "yaw", yaw + .02)
    assert runtime.observe_camera("head_camera")["baseYaw"] == yaw
    refreshed = runtime.refresh_camera("head_camera")
    assert refreshed["snapshotId"] > frame["snapshotId"]
    assert refreshed["baseYaw"] == runtime.estimator.odometry["yaw"]
    monkeypatch.setattr("steward.ego.rsi_runtime.assembly_enabled", lambda: False)
    assert "baseYaw" not in runtime.observe_camera("head_camera")


def test_closeup_includes_a_synchronized_pinch_without_entering_room_tracking(cameras, monkeypatch):
    sim, runtime, calls = cameras
    monkeypatch.setitem(runtime.estimator.cameras["wide_camera"][1], "onDemand", True)
    monkeypatch.setattr(runtime, "_cameras", lambda body: ["head_camera"])
    fused = []
    fuse = runtime._fuse_camera_frames

    def track(body, pairs):
        fused.extend(f["camera"] for f, _ in pairs)
        return fuse(body, pairs)

    monkeypatch.setattr(runtime, "_fuse_camera_frames", track)
    runtime._poll_once()
    first = runtime.observe_camera("head_camera")
    sim.step(10)
    close = runtime.observe_camera("wide_camera")
    assert close["elapsedSinceSnapshotS"] > 0
    assert close["snapshotId"] > first["snapshotId"]
    assert close["pinch"]["mapM"] == pytest.approx(runtime.estimator.gripper_position(), abs=1e-5)
    assert close["pinch"]["baseYaw"] == runtime.estimator.odometry["yaw"]
    assert close["pinch"]["jawOpeningM"] == runtime.arm.geometry.jaw_opening
    assert runtime.observe_camera("wide_camera")["snapshotId"] == close["snapshotId"]
    assert runtime.observe_camera("head_camera")["snapshotId"] == close["snapshotId"]
    assert calls == ["head_camera", "head_camera", "wide_camera"]
    assert fused == ["head_camera", "head_camera"]


def test_entry_measurement_needs_one_visible_shaft_in_the_gap_and_keeps_the_observation(cameras, monkeypatch):
    _, runtime, calls = cameras
    monkeypatch.setitem(runtime.estimator.cameras, "entry_camera", ("wrist", {"mount": {}}))
    candidate = {"restingAxis": {"towardWide": [0, 1, 0]}, "clipped": False, "centreM": [.02, .01, .002]}
    regions = [candidate, dict(candidate, centreM=[.08, 0, 0]), dict(candidate, clipped=True)]
    monkeypatch.setattr(runtime, "surface_landmarks", lambda frame, pose: {"regions": regions})
    monkeypatch.setattr(runtime, "_frame_at", lambda camera, body: {"mask": np.ones((1, 1))})
    assert runtime.shaft_at_pinch()["centreFromPinchM"] == candidate["centreM"]
    regions.append(candidate)
    with pytest.raises(SkillFailed, match="unique resting shaft"):
        runtime.shaft_at_pinch()
    monkeypatch.setattr(runtime, "_frame_at", lambda camera, body: {"mask": None})
    with pytest.raises(SkillFailed, match="masked entry camera"):
        runtime.shaft_at_pinch()
    assert not calls and runtime._snapshot_id == 0


def test_metric_vectors_keep_negative_coordinates_without_rounded_negative_zero():
    from steward.ego.surface_landmarks import _coordinates

    values = np.array([[-.00001, -.0002, 1.], [.0036, -0., 1.]])
    vectors = _coordinates(values)
    assert vectors == [[0., -.0002, 1.], [.0036, 0., 1.]]
    assert not np.signbit([vectors[0][0], vectors[1][1]]).any()
    assert np.signbit(values[1, 1])


def test_assembly_rims_require_a_complete_face_and_distinguish_a_protrusion():
    from steward.ego.surface_landmarks import surface_landmarks

    y, x = np.mgrid[:240, :320]
    rgb = np.full((240, 320, 3), 180, np.uint8)
    depth = np.full((240, 320), .4)
    mask = np.zeros((240, 320), np.uint16)
    mask[103:137, 119:202] = 7
    holes = (y - 120) ** 2 + (abs(x - 160) - 26) ** 2 <= 10
    rgb[holes] = 20
    depth[holes] += .012
    frame = {"depth": depth, "mask": mask, "rgb": rgb, "fovy": 60, "header": {}}
    pose = {"p": [0, 0, 1.2], "q": [np.sqrt(.5), 0, np.sqrt(.5), 0]}

    def face():
        region, = surface_landmarks(frame, pose, assembly=True)["regions"]
        return region

    region = face()
    assert region["rimPair"]["spacingM"] == pytest.approx(.1, abs=.001)
    assert region["rimPair"]["identity"] == "unverified"
    assert all(r["normal"][2] > .99 for r in region["upRims"])
    assert "upRims" not in surface_landmarks(frame, pose, assembly=False)["regions"][0]
    depth[holes & (x > 160)] = .38
    assert "rimPair" not in face()
    mask[103:137, :119] = 7
    assert face()["clipped"] and "upRims" not in face()


@pytest.mark.parametrize(("recess", "evidence"), [(.012, "resolved_recess"), (.0001, "local_plane_candidate")])
def test_narrow_mount_below_a_fin_preserves_pair_and_rejects_a_raised_head(recess, evidence):
    from steward.ego.surface_landmarks import surface_landmarks

    y, x = np.mgrid[:240, :320]
    rgb = np.full((240, 320, 3), 180, np.uint8)
    depth = np.full((240, 320), .416)
    mask = np.zeros((240, 320), np.uint16)
    mask[112:128, 125:196] = 7
    holes = (y - 120) ** 2 + (abs(x - 160) - 6) ** 2 <= 9
    rgb[holes] = 25
    depth[holes] += recess
    depth[(mask == 7) & (x < 135)] -= .035
    frame = {"depth": depth, "mask": mask, "rgb": rgb, "fovy": 60, "header": {}}
    pose = {"p": [0, 0, 1.2], "q": [np.sqrt(.5), 0, np.sqrt(.5), 0]}

    def face():
        region, = surface_landmarks(frame, pose, assembly=True)["regions"]
        return region

    region = face()
    assert region["rimPair"]["spacingM"] == pytest.approx(.024, abs=.001)
    assert region["rimPair"]["identity"] == "unverified"
    assert [rim["depth"] for rim in region["upRims"]] == [evidence, evidence]
    assert all(rim["mapM"][2] == pytest.approx(.784, abs=.001) for rim in region["upRims"])
    depth[holes & (x > 160)] = .388
    remaining = face()
    assert "rimPair" not in remaining
    rim, = remaining["upRims"]
    assert rim["mapM"][1] == pytest.approx(.012, abs=.001)
    depth[holes & (x < 160)] = .389
    assert "upRims" not in face()


@pytest.mark.parametrize("direction", [-1, 1])
def test_resting_shaft_profile_needs_the_wider_visible_band_to_be_higher(direction):
    from steward.ego.surface_landmarks import _stepped_profile

    along, across = np.meshgrid(np.linspace(-.012, .012, 48), np.linspace(-1, 1, 18))
    x, y = along.ravel(), across.ravel()
    head = x * direction > .005
    points = np.c_[x, y * np.where(head, .008, .004), .76 + head * .005]
    uv, rgb = np.zeros((len(points), 2)), np.zeros_like(points)
    measured = {"horizontalAxis": [1, 0], "centreM": [0, 0, .76], "spanM": [.024, .016, .015]}
    item = dict(measured)
    _stepped_profile(item, points, uv, rgb)
    assert item["restingAxis"]["thinEnd"] == (0 if direction == 1 else 1)
    assert item["restingAxis"]["towardWide"][0] * direction > .95
    for ambiguous in (np.c_[x, y * .008, points[:, 2]], np.c_[x, points[:, 1], .76 - head * .005]):
        item = dict(measured)
        _stepped_profile(item, ambiguous, uv, rgb)
        assert "restingAxis" not in item
