"""Camera size selection and deferred rendering shared by the benchmark robot ports."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from steward import benchmark
from steward.assets.generated import GENERATED_DIR
from steward.assets.generators import steward_bot
from steward.ego.estimator import EgoEstimator

PORTS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports"
if str(PORTS_DIR) not in sys.path:
    sys.path.insert(0, str(PORTS_DIR))

import renderer_factory as rf  # noqa: E402


@pytest.mark.parametrize("value, size", [(None, (640, 480)), ("", (640, 480)), ("128", (128, 128)),
                                         (" 320X240 ", (320, 240)), ("0", None)])
def test_camera_size_forms(monkeypatch, value, size):
    monkeypatch.delenv("X_IMG", raising=False)
    if value is not None:
        monkeypatch.setenv("X_IMG", value)
    assert rf.camera_size("X_IMG") == size


@pytest.mark.parametrize("value", ["x", "640x", "640x480x3", "640x0", "-1", "abc"])
def test_malformed_camera_size_stops_the_port(monkeypatch, value):
    monkeypatch.setenv("X_IMG", value)
    with pytest.raises(SystemExit, match="X_IMG"):
        rf.camera_size("X_IMG")


@pytest.mark.parametrize("body", ["libero-mounted-panda", "robocasa-panda-omron", "maniskill2-panda", "maniskill3-fetch",
                                  "calvin-panda", "robotwin-aloha-agilex"])
def test_raised_profiles_state_the_served_size(body):
    profile = json.loads((GENERATED_DIR / f"{body}.yaml").read_bytes())
    assert {(c["width"], c["height"]) for c in profile["cameras"]} == {(640, 480)}


def test_libero_plus_sensor_noise_tasks_keep_a_size_their_corruption_accepts(monkeypatch):
    import libero_plus_port as plus

    noisy = "task_view_0_0_100_0_0_initstate_0_noise_31.bddl"
    plain = "task_view_0_0_100_0_0_initstate_0.bddl"
    monkeypatch.delenv("LB_IMG", raising=False)
    assert plus._camera_size(noisy) == (128, 128)
    assert plus._camera_size(plain) == plus._camera_size("task.bddl") == (plus.lb.IMG_W, plus.lb.IMG_H)
    monkeypatch.setenv("LB_IMG", "256")
    assert plus._camera_size(noisy) == (256, 256)
    for size in ("640x480", "480"):
        monkeypatch.setenv("LB_IMG", size)
        with pytest.raises(SystemExit, match="Sensor Noise"):
            plus._camera_size(noisy)
    # Opt-in high-res flag allows square <=512px but still rejects rectangular sizes.
    monkeypatch.setenv("LB_ALLOW_HI_RES_NOISE", "1")
    monkeypatch.setenv("LB_IMG", "320")
    assert plus._camera_size(noisy) == (320, 320)
    monkeypatch.setenv("LB_IMG", "640x480")
    with pytest.raises(SystemExit, match="square"):
        plus._camera_size(noisy)


def test_robotwin_camera_type_replaces_head_and_wrist_cameras(monkeypatch, tmp_path):
    import robotwin_port as rt

    config = {"D435": {"w": 320, "h": 240, "fovy": 37}, "Large_D435": {"w": 640, "h": 480, "fovy": 37}}
    (tmp_path / "_camera_config.yml").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=json.load))
    monkeypatch.setitem(sys.modules, "envs", SimpleNamespace(CONFIGS_PATH=str(tmp_path)))

    def args():
        return {"camera": {"head_camera_type": "D435", "wrist_camera_type": "D435"},
                "head_camera_h": 240, "head_camera_w": 320}

    raised = args()
    monkeypatch.setattr(rt, "CAMERA_TYPE", "Large_D435")
    assert rt._select_camera_type(raised) is False
    assert set(raised["camera"].values()) == {"Large_D435"}
    assert (raised["head_camera_w"], raised["head_camera_h"]) == (640, 480)
    for kind in ("config", "D435"):
        kept = args()
        monkeypatch.setattr(rt, "CAMERA_TYPE", kind)
        assert rt._select_camera_type(kept) is True and kept == args()
    monkeypatch.setattr(rt, "CAMERA_TYPE", "unknown")
    with pytest.raises(SystemExit, match="RT_CAMERA_TYPE"):
        rt._select_camera_type(args())


def test_v21_test_episodes_keep_the_protocol_size_unless_the_caller_chooses(monkeypatch):
    for key in ("LB_IMG", "RC_CAMERA_SIZE", "MS_IMG", "MS3_IMG", "MS3_FETCH_IMG", "CV_IMG", "RT_CAMERA_TYPE"):
        monkeypatch.delenv(key, raising=False)
    fixed, free = {}, {}
    benchmark._select_camera_size(fixed, {"liberoIndex": 0})
    benchmark._select_camera_size(free, {})
    assert fixed == {"LB_IMG": "128"} and free == {}
    monkeypatch.setenv("LB_IMG", "640x480")
    benchmark._select_camera_size(fixed, {"liberoIndex": 0})
    assert fixed["LB_IMG"] == "640x480"


def test_estimator_takes_reported_intrinsics_and_leaves_the_robot_model_alone():
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    camera = est.primary_camera
    model = dict(est.camera_intrinsics(camera))
    est.adopt_intrinsics([{"id": camera, "intrinsics": {"width": 640, "height": 480}}, {"id": "elsewhere"}])
    assert est.camera_intrinsics(camera) == {**model, "width": 640, "height": 480}
    assert EgoEstimator(robot_model=est.robot_model).camera_intrinsics(camera) == model
    est.adopt_intrinsics([{"id": camera}])
    assert est.camera_intrinsics(camera)["width"] == 640, "a frame that reports no size keeps the last one"


def test_deferred_cameras_render_the_state_of_the_sample_once(monkeypatch):
    observables = types.ModuleType("robosuite.utils.observables")
    observables.sensor = lambda modality: lambda fn: fn
    for name in ("robosuite", "robosuite.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "robosuite.utils.observables", observables)

    live = SimpleNamespace(_data=SimpleNamespace(t=0))
    context = SimpleNamespace(data=live)
    sim = SimpleNamespace(data=live, _render_context_offscreen=context)
    renders = []

    def rgb(cache):
        renders.append(context.data._data.t)
        cache["cam_depth"] = np.full((1, 1, 1), context.data._data.t)
        return np.full((1, 1, 3), context.data._data.t)

    env = SimpleNamespace(sim=sim, _observables={k: SimpleNamespace(_sensor=rgb) for k in ("cam_image", "cam_depth")})
    cameras = rf.DeferredCameras(env, ["cam"], {"cam_image": np.zeros((1, 1, 3)), "cam_depth": np.zeros((1, 1, 1))})
    assert cameras.read("cam")[0].max() == 0 and not renders, "the step before the switch is already rendered"

    for t in (1, 2):
        live._data.t = t
        for observable in env._observables.values():
            observable._sensor({})
    assert not renders
    live._data.t = 3  # the rest of the control step, after the sample
    image, depth = cameras.read("cam")
    cameras.read("cam")
    assert renders == [2] and image.max() == depth.max() == 2 and context.data is live
