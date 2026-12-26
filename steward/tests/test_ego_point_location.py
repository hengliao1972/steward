"""Exercise the actual Ego HTTP API and its RGB-only loopback service client."""

import base64
import hashlib
import io
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from steward.ego import server
from steward.ego.point_location import LOCATE, PointLocator, _runs
from steward.ego.server import ego_api
from steward.net import HttpError, JsonServer, call


def encoded(mask):
    out = io.BytesIO()
    Image.fromarray(mask).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def robot():
    def apply(request, run):
        assert request["path"] == "/ego/summary"
        return run()

    pose = dict(p=[1., 2., 3.], q=[1., 0., 0., 0.])
    camera = ("head", dict(mount=dict(p=[0., 0., 0.], q=pose["q"])))
    estimator = SimpleNamespace(cameras={"front": camera, "wrist": camera}, primary_camera="front",
                                link_pose=lambda link, joints, odom: pose)
    return SimpleNamespace(estimator=estimator, _episode=7, _generation=0, _lock=threading.Lock(),
                           config=SimpleNamespace(cameras=None), control=lambda: dict(owner="pilot"),
                           object_belief=lambda: {}, summary=lambda: dict(stamp=2.5), apply=apply,
                           link=SimpleNamespace(), alert=lambda *args: None)


@pytest.fixture
def service(monkeypatch):
    rt = robot()
    rgb = np.arange(75, dtype=np.uint8).reshape(5, 5, 3)
    mask = np.zeros((5, 5), np.uint8)
    mask[1:4, 1:4] = 1
    state = SimpleNamespace(reads=[], requests=[], depth=np.full((5, 5), 1200, np.uint16), status=200,
                            epoch=7, restart=False, wrong_camera=False)
    state.reply = dict(ok=True, target="electric kettle", review="confirmed", point_xy=[2, 2],
                       trace_id="d" * 32, rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                       mask=encoded(mask), width=5, height=5, rounds=2, sam_calls=2, vlm_calls=9,
                       box_xyxy=[0, 0, 5, 5], accepted_round=2, quality=0.94, reason=None)

    def capture(camera):
        state.reads.append(camera)
        out = io.BytesIO()
        header = dict(stamp=2.5, episode=state.epoch, joints={}, odometry={}, private="never expose")
        np.savez(out, rgb=rgb, depth=state.depth, fovy=90., header=json.dumps(header),
                 camera="unexpected" if state.wrong_camera else camera, mask=np.full((5, 5), 12345))
        return out.getvalue()

    def infer(query, body):
        state.requests.append(body)
        if state.restart:
            with rt._lock:
                rt._generation += 1
        if state.status != 200:
            raise HttpError(state.status, "private service diagnostic")
        return state.reply

    rt.link.rgbd = capture
    backend = JsonServer({("POST", "/locate"): infer}).start()
    monkeypatch.setenv("STEWARD_POINT_SAM_PORT", str(backend.port))
    api = ego_api(rt).start()
    state.url = api.url
    state.locate = lambda **kwargs: call("POST", api.url + LOCATE[1], dict(target="electric kettle") | kwargs)
    try:
        yield state
    finally:
        api.stop()
        backend.stop()


def test_optional_capability_and_port_validation(monkeypatch):
    monkeypatch.delenv("STEWARD_POINT_SAM_PORT", raising=False)
    api = ego_api(robot()).start()
    try:
        assert "pointSegmentation" not in call("GET", api.url + "/ego/control")
        with pytest.raises(HttpError) as exc:
            call("POST", api.url + LOCATE[1], {"target": "bowl"})
        assert exc.value.status == 404
    finally:
        api.stop()
    for value in ("", "-1", "0", "remote:8080", "65536"):
        monkeypatch.setenv("STEWARD_POINT_SAM_PORT", value)
        with pytest.raises(ValueError, match="STEWARD_POINT_SAM_PORT"):
            ego_api(robot())


def test_same_frame_mask_depth_and_camera_to_odometry(service):
    # The enabled server handles the read locally, without changing other profiles.
    assert LOCATE not in server.UNRECORDED
    control = call("GET", service.url + "/ego/control")
    assert control["pointSegmentation"] and control["owner"] == "pilot"
    assert control["rgbdCameras"] == ["front", "wrist"]
    assert call("GET", service.url + "/ego/summary")["rgbdCameras"] == control["rgbdCameras"]
    result = service.locate()
    assert service.reads == ["front"] and len(service.requests) == 1
    request = service.requests[0]
    assert set(request) == {"target", "image"} and request["target"] == result["target"]
    with Image.open(io.BytesIO(base64.b64decode(request["image"]))) as sent:
        np.testing.assert_array_equal(np.asarray(sent).ravel(), np.arange(75))
    assert result["found"] and result["status"] == "confirmed" and result["stamp"] == 2.5
    assert result["bbox_xyxy"] == [1, 1, 4, 4] and result["pixel_count"] == 9
    assert result["mask"] == dict(size_hw=[5, 5], counts=[6, 3, 2, 3, 2, 3, 6])
    assert result["position_camera_m"] == [0., 0., 1.2]
    assert result["position_odom_m"] == [2.2, 2., 3.]
    assert "private" not in json.dumps(result)


def test_uncertainty_invalid_depth_and_abstention(service):
    service.depth[:] = 0
    service.depth[2, 2] = 65535
    for review in ("mixed", "relative"):
        service.reply["review"] = review
        r = service.locate(camera="wrist")
        assert r["camera"] == "wrist" and r["status"] == review and r["found"]
        assert r["position_camera_m"] is None and r["position_odom_m"] is None
    service.reply.update(review="abstain", point_xy=None, box_xyxy=None, reason="no verified target",
                         accepted_round=None, quality=None, mask=encoded(np.zeros((5, 5), np.uint8)))
    r = service.locate()
    assert not r["found"] and r["mask"]["counts"] == [25] and r["pixel_count"] == 0
    assert all(r[k] is None for k in ("point_xy", "bbox_xyxy", "position_camera_m", "position_odom_m"))


def test_rejects_unavailable_views_and_extra_inputs_before_capture(service):
    for arg in (dict(target=""), dict(target="shoe\n"), dict(camera="hidden"), dict(image="upload"),
                dict(url="remote"), dict(target="x" * 96)):
        with pytest.raises(HttpError):
            service.locate(**arg)
    assert not service.reads
    service.wrong_camera = True
    with pytest.raises(HttpError, match="requested view"):
        service.locate()
    service.wrong_camera = False
    service.epoch = 8
    with pytest.raises(HttpError, match="episode"):
        service.locate()
    assert not service.requests
    service.epoch = 7
    service.restart = True
    with pytest.raises(HttpError, match="episode"):
        service.locate()


def test_rejects_stale_or_inconsistent_masks_and_sanitizes_service_errors(service):
    for key, bad in (("target", "bowl"), ("rgb_sha256", "0" * 64), ("width", 6), ("mask", "broken"),
                     ("mask", encoded(np.full((5, 5), 255, np.uint8))), ("point_xy", [0, 0]),
                     ("accepted_round", 3), ("review", "abstain"), ("review", "unsure"), ("sam_calls", 4)):
        original, service.reply[key] = service.reply[key], bad
        with pytest.raises(HttpError) as exc:
            service.locate()
        assert exc.value.status == 502
        service.reply[key] = original
    for code, expected in ((429, 429), (500, 502), (504, 504)):
        service.status = code
        with pytest.raises(HttpError) as exc:
            service.locate()
        assert exc.value.status == expected and "private" not in str(exc.value)


def test_overlapping_queries_do_not_trigger_second_camera_capture():
    locator = PointLocator(1234, ["front"], "front", lambda c: pytest.fail("unexpected capture"))
    with locator.busy, pytest.raises(HttpError) as exc:
        locator.locate(dict(target="bowl"))
    assert exc.value.status == 429


def test_restricted_camera_list_applies_to_state_defaults_and_explicit_requests(monkeypatch):
    rt = robot()
    rt.config.cameras = ["wrist"]
    monkeypatch.setenv("STEWARD_POINT_SAM_PORT", "36998")
    api = ego_api(rt).start()
    try:
        assert call("GET", api.url + "/ego/summary")["rgbdCameras"] == ["wrist"]
        with pytest.raises(HttpError, match="Available RGB-D cameras: wrist"):
            call("POST", api.url + LOCATE[1], {"target": "shoe", "camera": "front"})
        def capture(camera):
            raise ValueError(f"captured {camera}")

        rt.link.rgbd = capture
        with pytest.raises(HttpError, match="captured wrist"):
            call("POST", api.url + LOCATE[1], {"target": "shoe"})
    finally:
        api.stop()


def test_scene_segmentation_preserves_camera_id_for_localization(monkeypatch):
    from steward.world.realseg import RealSegmenter

    stream = io.BytesIO()
    np.savez(stream, rgb=np.zeros((4, 5, 3), np.uint8), depth=np.ones((4, 5), np.uint16),
             fovy=70., header=json.dumps(dict(stamp=1.)), camera="front")
    sim = SimpleNamespace(lock=threading.Lock(), camera_pose=lambda *args: ({}, {}))
    worker = RealSegmenter(sim, "robot", "http://127.0.0.1")

    def one_frame(robot):
        worker._stop.set()
        return stream.getvalue()

    sim._rgbd_render = one_frame
    monkeypatch.setattr(worker, "_points", lambda depth: [])
    monkeypatch.setattr(worker, "_boxes", lambda depth: [])
    monkeypatch.setattr(worker, "_segment", lambda *args: ([], []))
    monkeypatch.setattr(worker, "_merge_furniture", lambda *args: ([], []))
    monkeypatch.setattr(worker, "_fuse_geometry", lambda *args: ([], []))
    monkeypatch.setattr(worker, "_carve_standing", lambda *args: [])
    monkeypatch.setattr(worker, "_filter", lambda *args: np.ones((4, 5), np.uint8))
    worker._loop()
    assert worker._failures == 0
    with np.load(io.BytesIO(worker.get()), allow_pickle=False) as result:
        assert str(result["camera"]) == "front" and result["mask"].all()


def test_dense_masks_have_bounded_wire_size_and_keep_the_first_pixel():
    assert _runs(np.array([[1, 1, 0, 1]], np.uint8))["counts"] == [0, 2, 1, 1]
    values = np.arange(2048, dtype=np.uint16) % 2
    assert len(_runs(values.reshape(32, 64))["counts"]) == 2048
    assert _runs(1 - values.reshape(32, 64))["counts"] == dict(
        rawSamplesOmitted=True, elementCount=2049, shape=[2049])
