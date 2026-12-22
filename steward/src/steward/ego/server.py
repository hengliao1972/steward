"""Ego API: the robot-local HTTP interface the Ego Harness tools call.

Every response is derived from the Ego-State and the robot's own receipts and jobs. A client may
take exclusive control (``/ego/control``); skill and explore requests then carry ``owner``.
``/ego/view`` sets the camera, rate and size of the rendered Ego-State view and
``/ego/view/frame`` returns its newest frame (``204`` when none is newer than ``after``).
Requests that can change the robot's state are applied at a world instant and recorded with its
time (``/ego/inputs``); :func:`replay` applies such a recording again, exactly, at any speed.
Face matching records and releases its observation snapshot before pure correlation; its input
record therefore does not signal calculation completion. Peer disconnect cancels correlation
between pieces/rotations; snapshot acquisition still completes at its scheduled world instant.
"""

from __future__ import annotations

from steward.assembly_profile import enabled as _assembly_enabled


import os
from concurrent.futures import CancelledError

from steward.ego.identity import EgoIdentity
if os.environ.get("STEWARD_EGO_ENGINE", "stock").strip().lower() == "universal_lite":
    from steward.ego.universal_lite import UniversalLiteRuntime as EgoRuntime
elif os.environ.get("STEWARD_EGO_ENGINE", "stock").strip().lower() in {"universal", "direct_macro"}:
    from steward.ego.universal_runtime import UniversalEgoRuntime as EgoRuntime
else:
    from steward.ego.runtime import EgoRuntime
from steward.ego.skill_catalog import PUBLIC_SKILLS
if _assembly_enabled():
    from steward.ego.public import public_json
from steward.net import NO_CONTENT, CancellableHandler, HttpError, JsonServer
from steward.viewloop import ViewSettings, frame_response


# Requests that neither change the robot's state nor draw on the world's randomness; all others are
# applied at a world instant and recorded (:meth:`EgoRuntime.apply`).
UNRECORDED = frozenset({
    ("GET", "/ego/state"), ("GET", "/ego/control"), ("GET", "/ego/alerts"), ("GET", "/ego/dropped"), ("GET", "/ego/view"),
    ("POST", "/ego/view"),
    ("GET", "/ego/segmentation"),
    ("GET", "/ego/localization"),
    ("GET", "/ego/localization/preview"),
    ("GET", "/ego/view/frame"), ("GET", "/ego/plan"), ("GET", "/ego/receipt"), ("GET", "/skill/status"),
    ("POST", "/skill/wait"), ("POST", "/clock/sleep"), ("GET", "/ego/inputs"),
})


def ego_api(runtime: EgoRuntime, port: int = 0, bind_wait_s: float = 0.0, *,
            robot_identity: dict | None = None, body_controls: bool = False) -> JsonServer:
    """Serve an Ego Runtime and advertise its capabilities when its robot identity is known."""
    def guarded(route, fn):
        def wrapped(q, b):
            try:
                return fn(q, b or {})
            except HttpError:
                raise
            except CancelledError:
                raise
            except KeyError as exc:
                raise HttpError(404, str(exc).strip("'")) from None
            except (PermissionError, RuntimeError, ValueError) as exc:
                raise HttpError(409, str(exc)) from None
            except Exception as exc:  # noqa: BLE001 - reported to the operator, then to the caller as 500
                runtime.alert(f"Ego API {route[0]} {route[1]} 出现异常：{type(exc).__name__}: {exc}", "api")
                raise HttpError(500, f"{type(exc).__name__}: {exc}") from None
        return wrapped

    # Only Lite has episode-local program audits. Never replay agent code as world inputs.
    program_routes = runtime.plus_routes() if getattr(runtime, "engine_name", None) == "universal_lite" else {}

    def recorded(route, fn):
        if route in UNRECORDED or route in program_routes:
            return fn
        method, path = route
        return lambda q, b: runtime.apply({"method": method, "path": path, "query": q, "body": b}, lambda: fn(q, b))

    if body_controls:
        from steward.ego.work_block import BodyControls

        if not robot_identity:
            raise ValueError("Body controls require an identified robot port")
        runtime.body_controls = BodyControls(runtime, robot_identity, _body_joints(runtime))
        runtime.executor.run_work_block = runtime.body_controls.execute
    routes = _routes(runtime)
    universal_or_macro = getattr(runtime, "_is_universal", False) or getattr(runtime, "_is_direct_macro", False)
    if universal_or_macro or getattr(runtime, "supports_observation_requests", False):
        routes[("POST", "/ego/observe")] = lambda q, b: runtime.observe(b)
        routes[("POST", "/ego/capture-cameras")] = lambda q, b: runtime.capture_cameras()
        routes[("GET", "/ego/camera-calibration")] = lambda q, b: runtime.camera_calibration()
        routes[("GET", "/ego/gripper-pose")] = lambda q, b: runtime.gripper_pose()
        routes[("GET", "/sensors/cameras")] = lambda q, b: runtime.capture_cameras()
    if getattr(runtime, "_is_universal", False) and hasattr(runtime, "read_status"):
        def query_objects(q, b):
            anchors = [item.strip() for item in q.get("anchors", "").split(",") if item.strip()]
            return {"objects": runtime.query(
                q.get("category"), q.get("near"), float(q["radius"]) if "radius" in q else None,
                q.get("operator"), anchors,
            )}

        routes["GET", "/ego/query"] = query_objects

        def with_snapshot(path, handler):
            def read(q, b):
                job_id = q["job"] if path == "/skill/status" else ""
                return runtime.read_status(path, job_id, lambda: handler(q, b))
            return read

        for path in ("/ego/summary", "/ego/state", "/skill/status"):
            routes["GET", path] = with_snapshot(path, routes["GET", path])
    if universal_or_macro:
        routes[("POST", "/ego/pixel-to-3d")] = lambda q, b: runtime.pixel_to_3d(b)
        routes[("POST", "/ego/depth-patch")] = lambda q, b: runtime.depth_patch(b)
        routes[("POST", "/ego/color-blobs")] = lambda q, b: runtime.color_blobs(b)
        routes[("POST", "/ego/move-tcp-delta")] = lambda q, b: runtime.move_tcp_delta(b)
        routes[("POST", "/ego/gripper")] = lambda q, b: runtime.actuate_gripper(b)
        routes[("POST", "/ego/base-delta")] = lambda q, b: runtime.base_delta(b)
    routes.update(program_routes)
    for route in getattr(runtime, "unsupported_ego_routes", ()):
        routes.pop(route, None)
    handlers = {k: guarded(k, recorded(k, v)) for k, v in routes.items()}
    match_route = ("POST", "/ego/match-face")

    def match(q, b, cancelled):
        def run(q, b):
            snapshot = runtime.apply({"method": "POST", "path": "/ego/match-face", "query": q, "body": b},
                                     lambda: runtime.prepare_face_match(b.get("entities"), b["reference"], int(b.get("px", 24))))
            return runtime.compute_face_match(snapshot, cancelled)
        return guarded(match_route, run)(q, b)

    if match_route in routes:
        handlers[match_route] = CancellableHandler(match)
    allowed = getattr(runtime, "allowed_ego_routes", None)
    if allowed is not None:
        handlers = {key: fn for key, fn in handlers.items() if key in allowed}
    if robot_identity is not None:
        model = runtime.estimator.robot_model
        sensors = {sensor["id"] for link in model["body"]["links"] for sensor in link.get("sensors", [])}
        advertised_skills = getattr(runtime, "advertised_skills", PUBLIC_SKILLS)
        identity = EgoIdentity.create(robot_identity["robotId"], robot_identity["embodiment"],
                                      skills=tuple(s for s in advertised_skills
                                                   if not (runtime.fixed_base and s in ("navigate", "look_around"))),
                                      arms=runtime.selectable_arms, fixed_base=runtime.fixed_base,
                                      fixed_heading=getattr(runtime, "fixed_heading", False),
                                      head_recording="head_camera" in sensors and ("POST", "/ego/rgb/record/start") in handlers,
                                      prediction=("POST", "/ego/predict") in handlers)
        from steward.embodiments import EMBODIMENTS

        guide = EMBODIMENTS.get(identity.embodiment, {}).get("description")
        body = {**identity.to_dict(), "guide": guide, "sensors": sorted(sensors), "joints": _body_joints(runtime)}
        if body_controls:
            body["controls"] = runtime.body_controls.fields
            body["maxBlockActions"] = runtime.config.block_max_actions
            if hasattr(runtime, "refresh_camera"):
                body["refreshCamera"] = True
            if hasattr(runtime, "surface_landmarks"):
                body["surfaceLandmarks"] = True
                if _assembly_enabled() and identity.embodiment == "steward-bot":
                    body["assemblyMeasurements"] = True
            if hasattr(runtime, "print_grid"):
                body["printGrid"] = True
            body["feedbackSignals"] = {"tcpFrame": "base (+X forward, +Y left, +Z up)",
                                       "surfaceContact": "unavailable", "holding": "per-gripper",
                                       "cameraFrames": sorted(camera for camera, (_, sensor) in runtime.estimator.cameras.items()
                                                              if sensor["kind"] in ("rgb", "rgbd") and
                                                              (runtime.config.cameras is None or camera in runtime.config.cameras))}
        handlers[("GET", "/ego/body")] = lambda q, b: body
        identity.add_routes(handlers)
    if _assembly_enabled():
        import json
        import sys
        print('STEWARD_EGO_INTERFACE ' + json.dumps({
            'profile': 'toy', 'module': __file__,
            'runtimeModule': sys.modules[EgoRuntime.__module__].__file__,
            'skills': PUBLIC_SKILLS,
            'routes': sorted(f'{method} {path}' for method, path in handlers),
        }), file=sys.stderr)
        srv = JsonServer(handlers, port=port, name="ego-api",
                         bind_wait_s=bind_wait_s, json_view=public_json)
    else:
        srv = JsonServer(handlers, port=port, name="ego-api",
                         bind_wait_s=bind_wait_s)
    if hasattr(srv, "url"):
        setattr(runtime, "_ego_api_url", srv.url)
    return srv


def replay(runtime: EgoRuntime, inputs: list[dict]) -> None:
    """Apply recorded Ego API requests (:attr:`EgoRuntime.inputs`) again, each at its recorded world
    time. With the same scenario, seed and phase, the runtime started at the same world time and the
    first request armed before the world runs on (``runtime.link.arm("input", inputs[0]["t"], rank=1)``),
    the run repeats exactly, at any speed."""
    routes = _routes(runtime)
    for i, request in enumerate(inputs):
        fn = routes[(request["method"], request["path"])]
        then = inputs[i + 1]["t"] if i + 1 < len(inputs) else None
        try:
            runtime.apply({k: request[k] for k in ("method", "path", "query", "body")},
                          lambda: fn(request["query"], request["body"] or {}), at=request["t"], then=then)
        except Exception:  # noqa: BLE001 - the request failed when it was recorded too; its effects are what count
            pass


def _body_joints(runtime):
    return [{"id": joint["id"], "type": joint["type"]["value"], "limits": joint["limits"]["value"]}
            for joint in runtime.estimator.robot_model["body"]["joints"] if "limits" in joint]


def _routes(runtime: EgoRuntime) -> dict:
    controls = getattr(runtime, "body_controls", None)
    block_routes = {
        ("POST", "/body/preview"): lambda q, b: controls.preview(b["actions"]),
        ("POST", "/body/execute"): lambda q, b: controls.start(b["actions"], b["requestId"], b.get("owner")),
        ("POST", "/body/cancel"): lambda q, b: controls.cancel(b["requestId"], b.get("owner")),
        ("GET", "/body/feedback"): lambda q, b: controls.feedback(),
        ("POST", "/body/camera"): lambda q, b: runtime.observe_camera(b["camera"]),
    } if controls is not None else {}
    if controls is not None and hasattr(runtime, "refresh_camera"):
        block_routes[("POST", "/body/camera/refresh")] = lambda q, b: runtime.refresh_camera(b["camera"])
    if controls is not None and hasattr(runtime, "print_grid"):
        block_routes[("POST", "/body/print-grid")] = lambda q, b: runtime.print_grid(b["side"], b["widthM"])

    def report(b):
        message = str(b.get("message", "")).strip()
        if not message:
            raise ValueError("an alert needs a message")
        return runtime.alert(message, str(b.get("source", "agent")), str(b.get("level", "blocked")),
                             goal=str(b.get("goal") or ""), step=str(b.get("step") or ""),
                             diagnosis=str(b.get("diagnosis") or ""))

    def view_frame(q):
        frame = runtime.view.latest(int(q["after"]) if q.get("after") else None)
        if frame is not None:
            return frame_response(frame, runtime.view.status())
        status = runtime.view.status()
        if status["settings"] is None:
            raise HttpError(409, "the ego view is not configured; POST /ego/view first")
        if status["error"] and status["frame"] is None:
            raise HttpError(503, f"the ego view cannot render: {status['error']}")
        return NO_CONTENT

    def control(b):
        if b.get("action") == "acquire":
            return runtime.acquire_control(b.get("owner", ""))
        if b.get("action") == "release":
            return runtime.release_control(b.get("owner", ""))
        raise ValueError("action must be acquire or release")

    if _assembly_enabled():
        return {
            **block_routes,
            ("GET", "/ego/localization"): lambda q, b: runtime.localization_status(),
            ("GET", "/ego/localization/preview"): lambda q, b: runtime.localization_preview(q.get("episode"), q.get("version")),
            ("GET", "/ego/segmentation"): lambda q, b: {
                "active": runtime.perception_mode == "rgbd-segmenter",
                "error": runtime.segmentation["lastError"],
                "frame": (runtime.segmentation_preview.latest(q.get("camera", "head_camera"), q.get("after"))
                          if runtime.perception_mode == "rgbd-segmenter" else None)},
            ("GET", "/ego/summary"): lambda q, b: runtime.summary(),
            ("GET", "/ego/state"): lambda q, b: runtime.ego_state().to_dict(),
            ("GET", "/ego/query"): lambda q, b: {"objects": runtime.query(
                q.get("category"), q.get("near"), float(q["radius"]) if "radius" in q else None)},
            ("POST", "/ego/observe"): lambda q, b: runtime.observe(),
            ("POST", "/ego/cameras/capture"): lambda q, b: runtime.capture_cameras(),
            ("GET", "/ego/cameras/calibration"): lambda q, b: runtime.camera_calibration(),
            ("GET", "/ego/gripper/pose"): lambda q, b: runtime.gripper_pose(),
            ("POST", "/ego/rgb/record/start"): lambda q, b: runtime.link.rgb_recording_start(b),
            ("GET", "/ego/rgb/record/status"): lambda q, b: runtime.link.rgb_recording_status(q["recording_id"]),
            ("POST", "/ego/rgb/record/stop"): lambda q, b: runtime.link.rgb_recording_stop(b["recording_id"], b.get("cancel", False)),
            ("POST", "/ego/rgb/record/export"): lambda q, b: runtime.recording_evidence(b["recording_id"]),
            ("POST", "/ego/rgb/prepare-novelanything"): lambda q, b: runtime.prepare_novelanything(b["recording_id"], b.get("num_source_views")),
            ("POST", "/ego/explore"): lambda q, b: runtime.explore(b.get("owner"), b.get("timeoutS", 120.)),
            ("GET", "/ego/control"): lambda q, b: {**runtime.control(), "assemblyProfile": "toy"},
            ("GET", "/ego/alerts"): lambda q, b: runtime.alerts_view(),
            ("GET", "/ego/dropped"): lambda q, b: {"dropped": runtime.dropped()},
            ("POST", "/ego/alert"): lambda q, b: report(b),
            ("POST", "/ego/alerts/ack"): lambda q, b: runtime.acknowledge(b.get("id")),
            ("GET", "/ego/view"): lambda q, b: runtime.view.status(),
            ("POST", "/ego/view"): lambda q, b: runtime.view.configure(ViewSettings.parse(b)),
            ("GET", "/ego/view/frame"): lambda q, b: view_frame(q),
            ("GET", "/ego/plan"): lambda q, b: runtime.plan_view(int(q.get("since", 0))),
            ("POST", "/ego/plan"): lambda q, b: runtime.set_plan(b),
            ("POST", "/ego/control"): lambda q, b: control(b),
            ("POST", "/ego/predict"): lambda q, b: runtime.predict(b["skill"], b.get("params", {})),
            ("POST", "/ego/annotate"): lambda q, b: runtime.annotate(b),
            ("POST", "/ego/stage-protect"): lambda q, b: runtime.stage_protect(b),
            ("POST", "/ego/forget"): lambda q, b: runtime.forget(b),
            ("POST", "/ego/candidates"): lambda q, b: runtime.candidates(b),
            ("POST", "/ego/reflect"): lambda q, b: runtime.reflect(b),
            ("POST", "/ego/inspect"): lambda q, b: runtime.inspect(b["entity"], int(b.get("px", 24))),
            ("POST", "/ego/match-face"): lambda q, b: runtime.match_face(b.get("entities"), b["reference"], int(b.get("px", 24))),
            ("GET", "/ego/receipt"): lambda q, b: runtime.receipt(q["id"]),
            ("POST", "/skill/run"): lambda q, b: runtime.run(b["receipt"], b.get("owner")),
            ("GET", "/skill/status"): lambda q, b: runtime.job(q["job"]),
            ("POST", "/skill/wait"): lambda q, b: runtime.wait(b["job"], float(b.get("timeoutS", 120))),
            ("POST", "/skill/stop"): lambda q, b: runtime.stop_motion(),
            ("POST", "/clock/sleep"): lambda q, b: {"t": runtime.link.sleep(float(b["seconds"]))},
            ("GET", "/ego/inputs"): lambda q, b: {"inputs": runtime.inputs},
        }
    else:
        return {
            **block_routes,
            ("GET", "/ego/localization"): lambda q, b: runtime.localization_status(),
            ("GET", "/ego/localization/preview"): lambda q, b: runtime.localization_preview(q.get("episode"), q.get("version")),
            ("GET", "/ego/segmentation"): lambda q, b: {
                "active": runtime.perception_mode == "rgbd-segmenter",
                "error": runtime.segmentation["lastError"],
                "frame": (runtime.segmentation_preview.latest(q.get("camera", "head_camera"), q.get("after"))
                          if runtime.perception_mode == "rgbd-segmenter" else None)},
            ("GET", "/ego/summary"): lambda q, b: runtime.summary(),
            ("GET", "/ego/state"): lambda q, b: runtime.ego_state().to_dict(),
            ("GET", "/ego/query"): lambda q, b: {"objects": runtime.query(
                q.get("category"), q.get("near"), float(q["radius"]) if "radius" in q else None)},
            ("POST", "/ego/observe"): lambda q, b: runtime.observe(),
            ("POST", "/ego/cameras/capture"): lambda q, b: runtime.capture_cameras(),
            ("GET", "/ego/cameras/calibration"): lambda q, b: runtime.camera_calibration(),
            ("GET", "/ego/gripper/pose"): lambda q, b: runtime.gripper_pose(),
            ("POST", "/ego/rgb/record/start"): lambda q, b: runtime.link.rgb_recording_start(b),
            ("GET", "/ego/rgb/record/status"): lambda q, b: runtime.link.rgb_recording_status(q["recording_id"]),
            ("POST", "/ego/rgb/record/stop"): lambda q, b: runtime.link.rgb_recording_stop(b["recording_id"], b.get("cancel", False)),
            ("POST", "/ego/rgb/record/export"): lambda q, b: runtime.recording_evidence(b["recording_id"]),
            ("POST", "/ego/rgb/prepare-novelanything"): lambda q, b: runtime.prepare_novelanything(b["recording_id"], b.get("num_source_views")),
            ("POST", "/ego/explore"): lambda q, b: runtime.explore(b.get("owner")),
            ("GET", "/ego/control"): lambda q, b: runtime.control(),
            ("GET", "/ego/alerts"): lambda q, b: runtime.alerts_view(),
            ("GET", "/ego/dropped"): lambda q, b: {"dropped": runtime.dropped()},
            ("POST", "/ego/alert"): lambda q, b: report(b),
            ("POST", "/ego/alerts/ack"): lambda q, b: runtime.acknowledge(b.get("id")),
            ("GET", "/ego/view"): lambda q, b: runtime.view.status(),
            ("POST", "/ego/view"): lambda q, b: runtime.view.configure(ViewSettings.parse(b)),
            ("GET", "/ego/view/frame"): lambda q, b: view_frame(q),
            ("GET", "/ego/plan"): lambda q, b: runtime.plan_view(int(q.get("since", 0))),
            ("POST", "/ego/plan"): lambda q, b: runtime.set_plan(b),
            ("POST", "/ego/control"): lambda q, b: control(b),
            ("POST", "/ego/predict"): lambda q, b: runtime.predict(b["skill"], b.get("params", {})),
            ("POST", "/ego/annotate"): lambda q, b: runtime.annotate(b),
            ("POST", "/ego/stage-protect"): lambda q, b: runtime.stage_protect(b),
            ("POST", "/ego/forget"): lambda q, b: runtime.forget(b),
            ("POST", "/ego/candidates"): lambda q, b: runtime.candidates(b),
            ("POST", "/ego/reflect"): lambda q, b: runtime.reflect(b),
            ("POST", "/ego/inspect"): lambda q, b: runtime.inspect(b["entity"], int(b.get("px", 24))),
            ("POST", "/ego/screw-holes"): lambda q, b: runtime.screw_holes(b["entity"]),
            ("POST", "/ego/match-face"): lambda q, b: runtime.match_face(b.get("entities"), b["reference"], int(b.get("px", 24))),
            ("GET", "/ego/receipt"): lambda q, b: runtime.receipt(q["id"]),
            ("POST", "/skill/run"): lambda q, b: runtime.run(b["receipt"], b.get("owner")),
            ("GET", "/skill/status"): lambda q, b: runtime.job(q["job"]),
            ("POST", "/skill/wait"): lambda q, b: runtime.wait(b["job"], float(b.get("timeoutS", 120))),
            ("POST", "/skill/stop"): lambda q, b: runtime.stop_motion(),
            ("POST", "/clock/sleep"): lambda q, b: {"t": runtime.link.sleep(float(b["seconds"]))},
            ("GET", "/ego/inputs"): lambda q, b: {"inputs": runtime.inputs},
        }
