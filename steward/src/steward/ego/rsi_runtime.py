"""RSI's synchronized RGB-D snapshots at episode start and completed robot motions."""

from __future__ import annotations

import math
import threading

from PIL import Image

from steward.assembly_profile import enabled as assembly_enabled
from steward.ego.rsi_objects import add_view
from steward.ego.motion_errors import SkillFailed
from steward.ego.perception import decimated, decode_rgbd
from steward.ego.print_grid import read_grid
from steward.ego.runtime import EgoRuntime
from steward.ego.surface_landmarks import surface_landmarks
from steward.math3d import pose_compose, pose_inverse


class RSIEgoRuntime(EgoRuntime):
    """Keep live proprioception between camera snapshots shared by Observe and Plan."""

    surface_landmarks = staticmethod(surface_landmarks)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.perception_mode = "rgbd"
        self._camera_lock = threading.Lock()
        self._snapshot = None
        self._sensor_masks = None
        self._snapshot_id = 0
        self._capture_error = None
        self._observed = None
        self._print_reference = None
        self.measure_in_base = False
        self.executor.capture_after_motion = self._after_motion

    def _poll_once(self, decision=None):
        # The periodic worker already holds the perception clock at this stamp.
        with self._camera_lock:
            body = self.link.sensors()
            with self._lock:
                if self._stale_frame(body):
                    return
                if self._new_episode(body):
                    self._restart()
                    self._snapshot = self._capture_error = None
                    self._print_reference = None
            if (body.get("masks") != self._sensor_masks
                    or (self._snapshot is None and self._capture_error is None)):
                self._capture(body)
                return
            with self._lock:
                self._advance_localization(body, [])
                self.estimator.update_body(self._feedback_header(body))
                self._publish_view_scene()
                self._keep_motion_belief()

    def _frame_at(self, camera, body):
        full = decode_rgbd(self.link.rgbd_snapshot(camera))
        if full["camera"] != camera:
            raise RuntimeError(f"received the wrong frame for {camera}")
        if (full["header"].get("episode") != body.get("episode")
                or abs(full["header"]["stamp"] - body["stamp"]) > 1e-6):
            raise RuntimeError("world advanced during camera capture")
        return full

    @property
    def shaft_alignment(self):
        """Only the calibrated, base-aligned wrist camera can refine an empty-hand yaw."""
        camera = self.estimator.cameras.get("entry_camera")
        return bool(assembly_enabled() and camera and camera[1].get("purpose") == "tip_entry_servo"
                    and (self.config.cameras is None or "entry_camera" in self.config.cameras))

    def shaft_at_pinch(self):
        """Measure a single short stepped shaft in the open jaws at the skill's clock hold."""
        with self._camera_lock:
            body = self.link.sensors()
            with self._lock:
                if not self._same_episode(self._skill_generation(), body):
                    raise SkillFailed("The scene changed. Inspect the hand and work surface again.")
            full = self._frame_at("entry_camera", body)
            if full["mask"] is None:
                if self.segmenter is None:
                    raise SkillFailed("Shaft alignment needs a masked entry camera view or a configured segmenter.")
                if not self._segment([(full, full)]):
                    raise SkillFailed(f"Entry camera segmentation failed: {self.segmentation['lastError']}")
            # The mount is upstream of both wrist joints and its origin is relative to the pinch.
            mount = self.estimator.cameras["entry_camera"][1]["mount"]
            regions = self.surface_landmarks(full, mount)["regions"]
            candidates = [r for r in regions if "restingAxis" in r and not r["clipped"]
                          and math.hypot(*r["centreM"]) < self.arm.geometry.jaw_opening / 2]
            if len(candidates) != 1:
                raise SkillFailed("No unique resting shaft between the jaws. Inspect the entry camera before closing.")
            shaft = candidates[0]
            return {"stamp": body["stamp"], "centreFromPinchM": shaft["centreM"],
                    "towardWideInBase": shaft["restingAxis"]["towardWide"]}

    def _capture(self, body=None, *, generation=None, requested=()):
        self._snapshot = self._observed = self._latest_frame = None
        try:
            if body is None:
                body = self.link.sensors()
            if generation is not None and not self._same_episode(generation, body):
                return
            self._sensor_masks = body.get("masks")
            cameras = self._cameras(body)
            for name in requested:
                if name not in cameras:
                    if name not in {c["id"] for c in body.get("cameras", [])}:
                        raise ValueError(f"Camera {name!r} is unavailable on this robot")
                    cameras.append(name)
            regular, closeups = [], []
            for camera in cameras:
                full = self._frame_at(camera, body)
                rows = self._perception_rows(full)
                frame = decimated(full, rows, self.config.depth_join)
                if self.capture_observation:
                    frame["_stride"] = -(-full["depth"].shape[0] // rows)
                # Keep close-up crops out of the room-scale tracker.
                batch = closeups if self.estimator.cameras[camera][1].get("onDemand") else regular
                batch.append((frame, full))
            if not regular and not closeups:
                raise RuntimeError("RSI has no camera available")
            unmasked = [(frame, full) for frame, full in regular + closeups if frame["mask"] is None]
            mode = "rgbd-segmenter" if unmasked else "rgbd"
            if mode != self.perception_mode:
                with self._lock:
                    self.estimator.forget_objects()
                    self.perception_mode = mode
                    self.segmentation_preview.clear()
                    self._keyframe.clear()
            if unmasked and not self._segment(unmasked):
                raise RuntimeError(f"RSI camera segmentation failed: {self.segmentation['lastError']}")
            pairs = self._fuse_camera_frames(body, regular)
            if pairs is None:
                raise RuntimeError("Camera snapshot is older than the current Ego state")
            pairs += closeups
            self._latest_frame = pairs[0][1]
            poses = {f["camera"]: self.estimator.camera_pose(camera=f["camera"]) for f, _ in pairs}
            if self.measure_in_base:
                # Wrist mounts change on every motion. Use the encoders from this exposure.
                to_base = pose_inverse(self.estimator.base_pose())
                for frame, _ in pairs:
                    frame["_mount_in_base"] = pose_compose(to_base, poses[frame["camera"]])
            if closeups and not self.selectable_arms:
                self._pinch = {"mapM": self.estimator.gripper_position().round(5).tolist(),
                               "jawOpeningM": self.arm.geometry.jaw_opening,
                               "baseYaw": self.estimator.odometry["yaw"]}
            self._snapshot_base_yaw = self.estimator.odometry["yaw"]
            self._snapshot_id += 1
            self._snapshot = (body["stamp"], pairs, poses, self._snapshot_id)
            self._capture_error = None
        except Exception as exc:
            self._capture_error = str(exc)
            raise

    def _after_motion(self, job):
        if job.postcondition and job.postcondition.get("taskCompleted"):
            # Expose the final control timestamp to waiters without another camera capture.
            job.finished = job.postcondition.get("bodyFeedback", {}).get("stamp")
            return
        # The skill owns the clock until this callback returns and waiters see its result.
        hold = f"skill/{job.id}"
        # A stop can wake the skill by releasing its clock hold.
        if self.executor._stop.is_set():
            try:
                self.link.wait_until(None, hold)
            except Exception as exc:
                with self._camera_lock:
                    if self._skill_generation() == self._generation:
                        self._snapshot = self._observed = self._latest_frame = None
                        self._capture_error = str(exc)
                raise
        with self._holding(hold), self._camera_lock:
            if self._skill_generation() != self._generation:
                return
            self._capture(generation=self._generation)
            if self._snapshot is None:
                return
            if job.posterior and "entity" in job.posterior:
                job.posterior = super()._posterior_look(job.posterior["entity"], {})
            if job.skill == "place" and job.postcondition and job.postcondition.get("entity"):
                message = job.message
                self.executor._report_placement(job, job.postcondition["entity"])
                if not message.startswith("release executed"):
                    job.message = message

    def _posterior_look(self, object_id, plan):
        return {"observed": False, "entity": object_id}

    def _fresh_look(self, target_id):
        track = self.estimator.tracks.get(target_id)
        if track is None or self._snapshot is None:
            return False
        _, frames, poses, _ = self._snapshot
        return self._fresh_look_latest(target_id, track, poses[frames[0][0]["camera"]])

    def _observe_decision(self, reason, skill=None):
        """RSI samples at Execute completion across runtime profiles."""

    def _camera_objects(self, frame, full, pose=None):
        """The snapshot owns its measurements until the next motion, refresh or episode."""
        if "_objects" not in frame:
            frame["_objects"] = super()._camera_objects(frame, full, pose)
        return frame["_objects"]

    def observe(self):
        """Read the most recent synchronized frames, retrying a missing snapshot on request."""
        with self._camera_lock:
            if self._snapshot is None:
                with self._holding("input"):
                    self._capture()
            if self._observed is not None:
                return self._observed
            stamp, pairs, poses, _ = self._snapshot
            result = {"t": stamp, "objects": [], "views": {}}
            for frame, full in pairs:
                camera = frame["camera"]
                add_view(result, camera, self._camera_objects(frame, full, poses[camera]), stamp)
                if self.out_dir is not None:
                    self.out_dir.mkdir(parents=True, exist_ok=True)
                    path = self.out_dir / f"observe-{stamp:.2f}-{camera}.png"
                    Image.fromarray(full["rgb"]).resize((320, 240)).save(path)
                    result.setdefault("imagePaths", {})[camera] = str(path)
            self._observed = result
            return result

    def summary(self):
        snapshot = self._snapshot
        result = super().summary()
        current = snapshot if snapshot is self._snapshot else None
        result["cameraSnapshot"] = {"t": current[0] if current else None, "id": current[3] if current else None,
                                    "error": self._capture_error}
        return result

    def print_grid(self, side, width):
        """Compare visible tile faces to a reference retained within this episode."""
        with self._camera_lock:
            if self._snapshot is None:
                raise ValueError("No camera snapshot. Read sensors before matching the print.")
            stamp, pairs, poses, _ = self._snapshot
            frames = [(full if full["mask"] is not None else frame, poses[frame["camera"]])
                      for frame, full in pairs]
            result, self._print_reference = read_grid(frames, self._print_reference, side, width)
            return result | {"stamp": stamp}

    def refresh_camera(self, camera):
        """Capture all configured views at the current input clock and return the selected view."""
        return self.observe_camera(camera, refresh=True)

    def observe_camera(self, camera, *, refresh=False):
        """Read one view of the shared snapshot."""
        return self.observe_cameras([camera], refresh=refresh)["views"][0]

    def observe_cameras(self, cameras, *, refresh=False):
        """Resolve all views under one snapshot lock and refresh at most once, including close-ups."""
        self._validate_cameras(cameras, refresh)
        with self._camera_lock:
            previous = self._snapshot
            configured = self.config.cameras
            demand = False
            for camera in cameras:
                sensor = self.estimator.cameras.get(camera)
                if not sensor or (configured is not None and camera not in configured):
                    raise ValueError(f"Camera {camera!r} is unavailable in this snapshot")
                if sensor[1].get("onDemand") and (previous is None or camera not in previous[2]):
                    demand = True
            if refresh or previous is None or demand:
                with self._holding("input"):
                    self._capture(requested=cameras)
            stamp, pairs, poses, snapshot_id = self._snapshot
            by_camera = {frame["camera"]: (frame, full) for frame, full in pairs}
            views = []
            for camera in cameras:
                if camera not in by_camera:
                    raise ValueError(f"Camera {camera!r} is unavailable in this snapshot")
                frame, full = by_camera[camera]
                sample = self._camera_observation(frame, full, poses[camera]) | {"snapshotId": snapshot_id}
                if assembly_enabled() and camera == "head_camera":
                    sample["baseYaw"] = self._snapshot_base_yaw
                if self.estimator.cameras[camera][1].get("onDemand") and not self.selectable_arms:
                    sample["pinch"] = self._pinch
                if refresh or demand:
                    same_episode = previous and previous[1][0][1]["header"].get("episode") == full["header"].get("episode")
                    sample["elapsedSinceSnapshotS"] = stamp - previous[0] if same_episode else None
                if self.capture_observation:
                    sample["trajectoryCapture"] = self.capture_observation(sample, frame, full)
                views.append(sample)
            return {"views": views}

    def predict(self, skill, params):
        with self._camera_lock:
            if self._snapshot is None:
                detail = self._capture_error or "waiting for first frame"
                raise RuntimeError(f"Camera snapshot unavailable ({detail}). Use Observe with source sensors.")
            return super().predict(skill, params)
