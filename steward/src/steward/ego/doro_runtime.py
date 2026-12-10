"""Doro's Phase 1 RGB-D snapshots at episode start and completed robot motions."""

from __future__ import annotations

import threading

from PIL import Image

from steward.ego.perception import decimated, decode_rgbd
from steward.ego.print_grid import read_grid
from steward.ego.runtime import EgoRuntime


class DoroEgoRuntime(EgoRuntime):
    """Keep live proprioception between camera snapshots shared by Observe and Plan."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.perception_mode = "rgbd"
        self._camera_lock = threading.Lock()
        self._snapshot = None
        self._capture_error = None
        self._observed = None
        self._print_reference = None
        self.executor.capture_after_motion = self._after_motion

    def _poll_once(self, decision=None):
        # The periodic worker already holds the perception clock at this stamp.
        with self._camera_lock:
            body = self.link.sensors()
            with self._lock:
                if self._new_episode(body):
                    self._restart()
                    self._snapshot = self._capture_error = None
                    self._print_reference = None
            if self._snapshot is None and self._capture_error is None:
                self._capture(body)
                return
            with self._lock:
                self._advance_localization(body, [])
                self.estimator.update_body(self._feedback_header(body))
                self._publish_view_scene()
                self._keep_motion_belief()

    def _capture(self, body=None, *, generation=None):
        self._snapshot = self._observed = self._latest_frame = None
        try:
            if body is None:
                body = self.link.sensors()
            if generation is not None and not self._same_episode(generation, body):
                return
            pairs = []
            for camera in self._cameras(body):
                full = decode_rgbd(self.link.rgbd_snapshot(camera))
                if full["camera"] != camera:
                    raise RuntimeError(f"received the wrong frame for {camera}")
                if (full["header"].get("episode") != body.get("episode")
                        or abs(full["header"]["stamp"] - body["stamp"]) > 1e-6):
                    raise RuntimeError("world advanced during camera capture")
                frame = decimated(full, self._perception_rows(full), self.config.depth_join)
                if frame["mask"] is None:
                    raise RuntimeError(f"Doro requires Phase 1 instance masks for {camera}")
                pairs.append((frame, full))
            if not pairs:
                raise RuntimeError("Doro has no camera available")
            pairs = self._fuse_camera_frames(body, pairs)
            self._latest_frame = pairs[0][1]
            poses = {f["camera"]: self.estimator.camera_pose(camera=f["camera"]) for f, _ in pairs}
            self._snapshot = (body["stamp"], pairs, poses)
            self._capture_error = None
        except Exception as exc:
            self._capture_error = str(exc)
            raise

    def _after_motion(self, job):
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
        _, frames, poses = self._snapshot
        return self._fresh_look_latest(target_id, track, poses[frames[0][0]["camera"]])

    def _observe_decision(self, reason, skill=None):
        """Doro samples at Execute completion across runtime profiles."""

    def observe(self):
        """Read the most recent synchronized frames, retrying a missing snapshot on request."""
        with self._camera_lock:
            if self._snapshot is None:
                with self._holding("input"):
                    self._capture()
            if self._observed is not None:
                return self._observed
            stamp, pairs, poses = self._snapshot
            result = {"t": stamp, "visible": []}
            for frame, full in pairs:
                camera = frame["camera"]
                result["visible"].extend(self._visible_segments(frame, camera, poses[camera]))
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
        result["cameraSnapshot"] = {"t": snapshot[0] if snapshot and snapshot is self._snapshot else None,
                                    "error": self._capture_error}
        return result

    def print_grid(self, side, width):
        """Compare visible tile faces to a reference retained within this episode."""
        with self._camera_lock:
            if self._snapshot is None:
                raise ValueError("No camera snapshot. Read sensors before matching the print.")
            stamp, pairs, poses = self._snapshot
            frames = [(full, poses[full["camera"]]) for _, full in pairs]
            result, self._print_reference = read_grid(frames, self._print_reference, side, width)
            return result | {"stamp": stamp}

    def observe_camera(self, camera):
        """Return an RGB thumbnail from the same snapshot as its detections."""
        with self._camera_lock:
            if self._snapshot is None:
                with self._holding("input"):
                    self._capture()
            _, pairs, poses = self._snapshot
            for frame, full in pairs:
                if frame["camera"] == camera:
                    return self._camera_observation(frame, full, poses[camera])
            raise ValueError(f"Camera {camera!r} is unavailable in this snapshot")

    def predict(self, skill, params):
        with self._camera_lock:
            if self._snapshot is None:
                detail = self._capture_error or "waiting for first frame"
                raise RuntimeError(f"Camera snapshot unavailable ({detail}). Use Observe with source sensors.")
            return super().predict(skill, params)
