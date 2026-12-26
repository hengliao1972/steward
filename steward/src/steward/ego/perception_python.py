"""Robot-local Python perception cells. Only the selected calibrated sensor samples enter a cell."""
from __future__ import annotations

import base64
from collections import OrderedDict
import io
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
import tempfile
import threading
import uuid

import numpy as np
from PIL import Image

from steward.ego.python_worker import run_code
from steward.math3d import matrix_from_quat, pose_compose


def public_frame(runtime, camera, sam):
    estimator = runtime.estimator
    camera = estimator.primary_camera if camera is None else camera
    if not isinstance(camera, str) or camera not in estimator.cameras:
        raise ValueError(f"available RGB-D cameras: {', '.join(estimator.cameras)}")
    # Open the one packet once. Never copy its simulator instance mask or arbitrary header fields.
    with np.load(io.BytesIO(runtime.link.rgbd(camera)), allow_pickle=False) as packet:
        if str(packet["camera"]) != camera:
            raise ValueError("camera packet does not match the requested camera")
        rgb, depth = packet["rgb"], packet["depth"]
        header = json.loads(str(packet["header"]))
        fovy = float(packet["fovy"])
    h, w = depth.shape
    if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8 or depth.dtype != np.uint16:
        raise ValueError("invalid calibrated RGB-D packet")
    f = h / (2 * math.tan(math.radians(fovy) / 2))
    link, sensor = estimator.cameras[camera]
    mount = pose_compose(estimator.link_pose(link, header["joints"], header["odometry"]), sensor["mount"])
    # Native camera axes are forward/left/up. Export OpenCV right/down/forward to odometry.
    optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    transform = np.eye(4)
    transform[:3, :3] = matrix_from_quat(mount["q"]) @ optical
    transform[:3, 3] = mount["p"]
    sample = dict(rgb=rgb, depth_mm=depth, camera=np.array(camera), stamp=np.float64(header["stamp"]),
                  K=np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1]]),
                  T_odom_camera=transform)
    if sam:
        if runtime.segmenter is None:
            raise ValueError("SAM is not configured on this Ego Runtime")
        predicted = runtime.segmenter.segment(rgb)
        sample.update(sam_mask=predicted.mask, labels_json=np.array(json.dumps(predicted.labels)))
    return header["episode"], sample


class PythonPerception:
    """Immutable per-call evidence and bounded frame handles, scoped to a single robot episode."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.temporary = None
        self.root = None
        self.frames = OrderedDict()
        self.programs = OrderedDict()
        self._recent = (None, ())
        self.episode = None
        self.lock = threading.Lock()

    def recent_programs(self, episode):
        """A nonblocking snapshot for ego_state while a worker may be running."""
        captured_episode, entries = self._recent
        return [entry.copy() for entry in entries] if episode == captured_episode else []

    def run(self, body):
        source, reuse = body.get("source"), body.get("reuse")
        previous, sam = body.get("previous", []), body.get("sam", False)
        if ("source" in body) == ("reuse" in body):
            raise ValueError("provide exactly one of source or reuse")
        if "source" in body and (not isinstance(source, str) or not 0 < len(source.encode()) <= 65536):
            raise ValueError("source must contain 1 to 65536 UTF-8 bytes")
        if "reuse" in body and (not isinstance(reuse, str) or not reuse):
            raise ValueError("reuse must be a program_id returned by this tool")
        if not isinstance(previous, list) or len(previous) > 4 or any(not isinstance(i, str) for i in previous):
            raise ValueError("previous must list at most four frame IDs returned by this tool")
        if not isinstance(sam, bool):
            raise ValueError("sam must be a boolean")
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("another perception cell is running on this robot")
        try:
            return self._run(source, reuse, body.get("camera"), previous, sam)
        finally:
            self.lock.release()

    def _run(self, source, reuse, camera, previous, sam):
        policy = getattr(self.runtime, "belief_mode", None)
        version = self.runtime.review_version() if policy else None
        episode, sample = public_frame(self.runtime, camera, sam)
        if policy:
            sample.update(self.runtime.program_snapshot(episode))
        primary_cam = str(sample["camera"])
        extra_samples = {}
        cam_manifest = {}
        missing_cams = []
        all_cams = list(getattr(self.runtime.estimator, "cameras", {}) or [])
        intrinsics = getattr(getattr(self.runtime, "link", None), "intrinsics", None) or {}
        if re.fullmatch(r"[A-Za-z0-9_-]+", primary_cam):
            cam_manifest[primary_cam] = f"cam_{primary_cam}.npz"
        other_list = [
            c for c in all_cams
            if isinstance(c, str) and c != primary_cam and re.fullmatch(r"[A-Za-z0-9_-]+", c)
        ]
        # Grab extra camera RGB-D packets first; batch-segment concurrently when SAM is enabled.
        raw_extras = []
        for other_cam in other_list:
            try:
                other_ep, other_sample = public_frame(self.runtime, other_cam, False)
            except Exception:
                missing_cams.append(other_cam)
                continue
            if other_ep != episode:
                missing_cams.append(other_cam)
                continue
            if other_cam in intrinsics:
                other_sample["K"] = intrinsics[other_cam]
            raw_extras.append((other_cam, other_sample))
        if sam and raw_extras:
            seg = getattr(self.runtime, "segmenter", None)
            if seg is not None and hasattr(seg, "segment_frames"):
                try:
                    preds = seg.segment_frames([(s["rgb"], None) for _, s in raw_extras])
                    for (_, s), pred in zip(raw_extras, preds):
                        s.update(sam_mask=pred.mask, labels_json=np.array(json.dumps(pred.labels)))
                except Exception:
                    for _, s in raw_extras:
                        try:
                            pred = seg.segment(s["rgb"])
                            s.update(sam_mask=pred.mask, labels_json=np.array(json.dumps(pred.labels)))
                        except Exception:
                            pass
            elif seg is not None:
                for _, s in raw_extras:
                    try:
                        pred = seg.segment(s["rgb"])
                        s.update(sam_mask=pred.mask, labels_json=np.array(json.dumps(pred.labels)))
                    except Exception:
                        pass
        for other_cam, other_sample in raw_extras:
            extra_samples[other_cam] = other_sample
            cam_manifest[other_cam] = f"cam_{other_cam}.npz"
        sample["cameras_json"] = np.array(json.dumps({
            "primary": primary_cam,
            "cameras": cam_manifest,
            "missing": missing_cams,
        }))
        if episode != self.episode:
            self.frames.clear()
            self.programs.clear()
            self._recent = (episode, ())
            self.episode = episode
        if reuse is not None:
            if reuse not in self.programs:
                raise ValueError("unknown, expired or different-episode program handle")
            source = self.programs[reuse][0]
        if any(handle not in self.frames for handle in previous):
            raise ValueError("unknown, expired or different-episode frame handle")
        if self.root is None:
            if self.runtime.out_dir is None:
                self.temporary = tempfile.TemporaryDirectory(prefix="steward-perception-")
                self.root = Path(self.temporary.name)
            else:
                self.root = Path(self.runtime.out_dir) / "perception-python"
                self.root.mkdir(parents=True, exist_ok=True)
        handle = "obs_" + uuid.uuid4().hex
        cell = self.root / handle
        inputs = [handle, *previous]
        with tempfile.TemporaryDirectory(dir=self.root) as temp:
            staged = Path(temp)
            np.savez_compressed(staged / "f0.npz", **sample)
            if primary_cam in cam_manifest:
                shutil.copyfile(staged / "f0.npz", staged / cam_manifest[primary_cam])
            for other_cam, other_sample in extra_samples.items():
                np.savez_compressed(staged / cam_manifest[other_cam], **other_sample)
            for index, old in enumerate(previous, 1):
                destination = staged / f"f{index}.npz"
                try:
                    os.link(self.frames[old], destination)
                except OSError:
                    # Some runtime filesystems disallow hardlinks or restore saved frames on another volume.
                    shutil.copyfile(self.frames[old], destination)
            info = dict(frame_id=handle, inputs=inputs, stamp=float(sample["stamp"]),
                        camera=str(sample["camera"]), sam=sam)
            if reuse is not None:
                info["reused_program_id"] = reuse
            try:
                result = run_code(source, staged, cell)
            except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                reply = dict(ok=False, error=str(exc)[:2400], **info)
                if cell.is_dir() and not (cell / "error.txt").exists():
                    (cell / "error.txt").write_text(reply["error"], encoding="utf-8")
            else:
                reply = dict(ok=True, result=result, **info)
        if reply["ok"] and policy:
            try:
                reply.update(self.runtime.finish_program_cell(result, episode, handle, sample, version))
            except (TypeError, ValueError, KeyError) as err:
                reply.update(ok=False, error=f"perception transaction rejected: {err}")
                (cell / "commit-error.txt").write_text(reply["error"], encoding="utf-8")
            if "writes" in reply:
                saved = json.dumps(reply["writes"], ensure_ascii=False, allow_nan=False)
                (cell / "writes.json").write_text(saved, encoding="utf-8")
            if "action_review" in reply:
                (cell / "action-review.json").write_text(json.dumps(reply["action_review"]), encoding="utf-8")
        if reply["ok"]:
            program_id = reuse or ("prog_" + uuid.uuid4().hex)
            entry = {"program_id": program_id, "frame_id": handle, "camera": info["camera"], "stamp": info["stamp"]}
            self.programs[program_id] = (source, entry)
            self.programs.move_to_end(program_id)
            if len(self.programs) > 48:
                self.programs.popitem(last=False)
            info["program_id"] = reply["program_id"] = program_id
            self._recent = (episode, tuple(entry for _, entry in list(reversed(self.programs.values()))[:8]))
        reply["recent_programs"] = self.recent_programs(episode)
        if cell.is_dir():
            (cell / "observation.json").write_text(json.dumps(info), encoding="utf-8")
        saved = cell / "inputs" / "data" / "f0.npz"
        if saved.is_file():
            self.frames[handle] = saved
            if len(self.frames) > 48:
                self.frames.popitem(last=False)
        log = cell / "stderr.log"
        if reply["ok"] and log.exists() and (console := log.read_text(encoding="utf-8")[-2000:].strip()):
            reply["console"] = console
        if reply["ok"] and (cell / "view.png").is_file():
            buf = io.BytesIO()
            with Image.open(cell / "view.png") as img:
                img.convert("RGB").save(buf, format="JPEG", quality=88)
            reply["jpeg"] = base64.b64encode(buf.getvalue()).decode("ascii")
        return reply
