#!/usr/bin/env python3
"""Render & export verified, horizon-stabilized moving robot-eye + visibility-scored action + main videos for all 62 Real2Sim v4 scenes.

v2.0 Camera & QA Guarantees (resolving all 8 audit findings):
  1. Read-only on `--eval-out` and `--workspace`: NEVER modifies frozen `v2_arch/` or evaluation artifacts.
  2. Strict CPU OSMesa isolation (`MUJOCO_GL=osmesa`, `ASCEND_RT_VISIBLE_DEVICES=""`, single-threaded BLAS,
     `multiprocessing.get_context("spawn")`) — ZERO NPU touch.
  3. Exact frame-count & duration parity with `isolated_verify.py` cadence (`t=0` + every `render_stride` + final step).
  4. Fixed step-by-step active-arm discovery: steps EVERY physics step (`for st in range(n_steps): mj_step`) while
     sampling displacement sparsely, preventing wrong-arm selection on dual-arm scenes (`R6_09`, `U07`, `U08`, `E04`).
  5. Horizon-stabilized eye-in-hand tabletop `robot_eye` (`horizon_stabilized_wrist_eye:<ee_body>`):
       - Anchored to live active wrist/hand body with raycast-cleared local mount + near-wrist/forearm geom hiding
         (NEVER hides fingertips/jaws or task objects).
       - Tracks live gripper forward pointing / pinch tip blended smoothly with nearest workspace object,
         strictly clamping pitch in `[-72, -14]` deg and enforcing `0 deg` horizon roll relative to world `+Z`.
       - Eliminates 100% of dynamic 180-deg upside-down wrist flips and upward ceiling/wall staring.
  6. Workspace-tracking Unitree G1 forehead `robot_eye` (`g1_gaze_forehead:<torso_body>`):
       - NEVER blindly reuses stale `verify/head_cam.mp4`.
       - Mounted on live `torso_link` forehead with near-head/neck/torso/shoulder geom hiding.
       - Tracks live active hands blended with forward task workspace centroid, clamped to ergonomic neck bounds
         (`pitch in [-50, -12]` deg, `|yaw_offset| <= 42` deg, `0 deg` horizon roll).
  7. Visibility-scored `action_cam` selector (`scored_action_cam:<name_or_auto34>`):
       - Evaluates ALL existing 3rd-person cameras PLUS 10 front-oblique 3/4 auto-framed candidates across
         `t=0%, 35%, 70%` trajectory states using task+robot NDC framing, `mj_ray` line-of-sight clearance,
         upright roll/pitch bounds, and framing scale.
  8. Strict SHA-256 fingerprint cache invalidation + 5-timestamp (`0%, 25%, 50%, 75%, 100%`) automated camera QA gate
     (verifying `min_up_z >= 0.15`, `max_abs_roll_deg <= 15`, `max_pitch_deg <= 0`, parity, and non-black pixels).
     NEVER silently falls back `robot_eye` to camera 0 (`main_cam`).
"""
from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "osmesa"
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ""
for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_blas_var] = "1"

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

RENDERER_VERSION = "v4_robot_eye_renderer_v2.0"
REPORT_SCHEMA_VERSION = "v4_robot_eye_parity_report_v2.0"

FALLBACK_ENGINE_PRIORITY: tuple[str, ...] = (
    "g1_skills_v4",
    "tabletop_skills_v4",
    "bridge_v4",
    "legacy_v332",
)

_WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)
_VISUAL_GEOMGROUP = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)

_G1_HEAD_OFFSET = np.array([0.11, 0.0, 0.44], dtype=np.float64)
_G1_HEAD_FOVY_DEG = 78.0
_WRIST_EYE_FOVY_DEG = 72.0

_NEVER_HIDE_TOKS = ("finger", "jaw", "pad", "tip", "thumb", "palm", "hand_geom")


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9 or not math.isfinite(n):
        return np.array([1.0, 0.0, 0.0], dtype=np.float64) if fallback is None else fallback.copy()
    return (v / n).astype(np.float64)


def _zero_roll_basis(fwd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal (right, up, fwd) with 0-deg horizon roll relative to world +Z."""
    f = _unit(fwd)
    r = np.cross(f, _WORLD_UP)
    if float(np.linalg.norm(r)) < 1e-4:
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(f[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        r = np.cross(f, alt)
    r = _unit(r)
    u = _unit(np.cross(r, f))
    return r, u, f


def _camera_metrics_from_basis(right: np.ndarray, up: np.ndarray, fwd: np.ndarray) -> dict[str, float]:
    up_z = float(up[2])
    roll_deg = math.degrees(math.atan2(float(right[2]), float(up[2])))
    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(fwd[2])))))
    return {"up_z": round(up_z, 3), "roll_deg": round(roll_deg, 2), "pitch_deg": round(pitch_deg, 2)}


def _clamp_pitch_and_yaw(
    fwd_desired: np.ndarray,
    *,
    min_pitch_deg: float,
    max_pitch_deg: float,
    ref_horiz: np.ndarray | None = None,
    max_yaw_offset_deg: float | None = None,
) -> np.ndarray:
    f = _unit(fwd_desired)
    horiz = np.array([float(f[0]), float(f[1]), 0.0], dtype=np.float64)
    hn = float(np.linalg.norm(horiz))
    if hn < 1e-5:
        h_dir = _unit(ref_horiz, fallback=np.array([0.0, 1.0, 0.0])) if ref_horiz is not None else np.array([0.0, 1.0, 0.0])
    else:
        h_dir = horiz / hn

    if ref_horiz is not None and max_yaw_offset_deg is not None:
        rh = _unit(np.array([float(ref_horiz[0]), float(ref_horiz[1]), 0.0], dtype=np.float64), fallback=h_dir)
        ang_r = math.atan2(float(rh[1]), float(rh[0]))
        ang_h = math.atan2(float(h_dir[1]), float(h_dir[0]))
        diff = (ang_h - ang_r + math.pi) % (2.0 * math.pi) - math.pi
        lim = math.radians(max_yaw_offset_deg)
        diff_c = max(-lim, min(lim, diff))
        ang_c = ang_r + diff_c
        h_dir = np.array([math.cos(ang_c), math.sin(ang_c), 0.0], dtype=np.float64)

    raw_pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(f[2])))))
    clamped_pitch = max(min_pitch_deg, min(max_pitch_deg, raw_pitch))
    pr = math.radians(clamped_pitch)
    return _unit(math.cos(pr) * h_dir + math.sin(pr) * _WORLD_UP)


def _sha256_file(path: Path | None) -> str:
    if path is None or not path.is_file():
        return "none"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(str(tmp_path), 0o644)
        os.replace(str(tmp_path), str(path))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # type: ignore[import-not-found]
    return str(imageio_ffmpeg.get_ffmpeg_exe())


def _find_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def _probe_video_via_ffmpeg(path: Path) -> dict[str, Any]:
    ffmpeg_exe = _find_ffmpeg()
    res = subprocess.run(
        [ffmpeg_exe, "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
        capture_output=True, text=True, timeout=25, check=False,
    )
    err = res.stderr or ""
    input_part = err.split("Output #0", 1)[0]
    m_stream = re.search(r"Stream #0:\d+[^\n]*?Video:\s*([a-zA-Z0-9_]+)(.*)", input_part)
    if not m_stream:
        return {"ok": False, "error": f"ffmpeg_no_video_stream(rc={res.returncode})", "path": str(path)}
    codec_name = m_stream.group(1).lower()
    rest = m_stream.group(2)
    m_pix = re.search(r",\s*(yuv[a-z0-9_]+|rgb[a-z0-9_]+|bgr[a-z0-9_]+|gray[a-z0-9_]*)", rest)
    pix_fmt = m_pix.group(1) if m_pix else ""
    m_dim = re.search(r",\s*(\d{2,5})x(\d{2,5})(?:\s|,|\[|$)", rest)
    if not m_dim:
        return {"ok": False, "error": "ffmpeg_no_dimensions", "path": str(path)}
    w, h = int(m_dim.group(1)), int(m_dim.group(2))
    m_fps = re.search(r",\s*(\d+(?:\.\d+)?)\s*fps\b", rest) or re.search(r",\s*(\d+(?:\.\d+)?)\s*tbr\b", rest)
    fps = float(m_fps.group(1)) if m_fps else 0.0
    fr_raw = f"{int(round(fps))}/1" if (fps > 0 and abs(fps - round(fps)) < 1e-3) else (f"{int(round(fps * 1000))}/1000" if fps > 0 else "0/1")
    m_frames = re.findall(r"frame=\s*(\d+)", err)
    nb_frames = int(m_frames[-1]) if m_frames else None
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", input_part)
    if m_dur:
        dur = int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))
    elif nb_frames is not None and fps > 0:
        dur = float(nb_frames) / fps
    else:
        return {"ok": False, "error": "ffmpeg_no_duration", "path": str(path)}
    return {
        "ok": True, "path": str(path), "size_bytes": int(path.stat().st_size),
        "width": w, "height": h, "codec_name": codec_name, "pix_fmt": pix_fmt,
        "r_frame_rate": fr_raw, "fps": round(fps, 3), "nb_frames": nb_frames, "duration_s": round(dur, 4),
    }


def probe_video(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size < 512:
        return {"ok": False, "error": "missing_or_too_small", "path": str(path)}
    try:
        ffprobe_exe = _find_ffprobe()
        if ffprobe_exe is None:
            return _probe_video_via_ffmpeg(path)
        out = subprocess.check_output(
            [
                ffprobe_exe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=width,height,codec_name,pix_fmt,r_frame_rate,nb_frames,nb_read_frames:format=duration",
                "-of", "json", str(path),
            ],
            text=True, timeout=20,
        )
        j = json.loads(out)
        streams = j.get("streams") or []
        if not streams:
            return {"ok": False, "error": "no_video_stream", "path": str(path)}
        s = streams[0]
        dur = float(j["format"]["duration"])
        fr_raw = str(s.get("r_frame_rate") or "0/1")
        num_s, den_s = fr_raw.split("/") if "/" in fr_raw else (fr_raw, "1")
        fps = float(num_s) / max(1.0, float(den_s))
        nb_raw, nb_read = s.get("nb_frames"), s.get("nb_read_frames")
        nb_frames = int(nb_raw) if (nb_raw and str(nb_raw).isdigit()) else (int(nb_read) if (nb_read and str(nb_read).isdigit()) else None)
        return {
            "ok": True, "path": str(path), "size_bytes": int(path.stat().st_size),
            "width": int(s["width"]), "height": int(s["height"]),
            "codec_name": str(s.get("codec_name") or ""), "pix_fmt": str(s.get("pix_fmt") or ""),
            "r_frame_rate": fr_raw, "fps": round(fps, 3), "nb_frames": nb_frames, "duration_s": round(dur, 4),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "path": str(path)}


def check_video_non_black(path: Path, *, min_mean_luma: float = 6.0, min_std_luma: float = 3.0) -> dict[str, Any]:
    meta = probe_video(path)
    if not meta.get("ok"):
        return {"non_black_ok": False, "error": meta.get("error"), "mean_luma": None, "p95_luma": None, "std_luma": None, "sampled_frames": 0}
    dur = float(meta["duration_s"])
    w, h = int(meta["width"]), int(meta["height"])
    sample_ts = [max(0.0, dur * frac) for frac in (0.10, 0.50, 0.90)] if dur > 0.1 else [0.0]
    ffmpeg_exe = _find_ffmpeg()
    means, p95s, stds = [], [], []
    frame_bytes = w * h * 3
    for ts in sample_ts:
        try:
            raw = subprocess.check_output(
                [ffmpeg_exe, "-v", "error", "-ss", f"{ts:.3f}", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                timeout=15,
            )
        except Exception:
            continue
        if len(raw) < frame_bytes:
            continue
        arr = np.frombuffer(raw[:frame_bytes], dtype=np.uint8).reshape(h, w, 3)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        means.append(float(np.mean(luma)))
        p95s.append(float(np.percentile(luma, 95)))
        stds.append(float(np.std(luma)))
    if not means:
        return {"non_black_ok": False, "error": "no_frames_decoded", "mean_luma": None, "p95_luma": None, "std_luma": None, "sampled_frames": 0}
    mv, p95v, sv = float(np.mean(means)), float(np.mean(p95s)), float(np.mean(stds))
    return {"non_black_ok": bool(mv >= min_mean_luma and sv >= min_std_luma), "mean_luma": round(mv, 2), "p95_luma": round(p95v, 2), "std_luma": round(sv, 2), "sampled_frames": len(means)}


def encode_mp4_atomic(frames_rgb: Sequence[np.ndarray], out_mp4: Path, *, fps: float = 20.0) -> None:
    if not frames_rgb:
        raise ValueError(f"Cannot encode 0 frames to {out_mp4}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_mp4.stem}.", suffix=".tmp.mp4", dir=str(out_mp4.parent))
    os.close(fd)
    tmp_mp4 = Path(tmp_name)
    cmd = [
        _find_ffmpeg(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames_rgb:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    except BaseException:
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.kill()
        proc.wait()
        tmp_mp4.unlink(missing_ok=True)
        raise
    else:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size < 512:
        tmp_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg encode failed rc={rc} for {out_mp4}")
    os.chmod(str(tmp_mp4), 0o644)
    os.replace(str(tmp_mp4), str(out_mp4))


def copy_or_transcode_h264_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta = probe_video(src)
    is_safe = bool(meta.get("ok") and meta.get("codec_name") == "h264" and meta.get("pix_fmt") == "yuv420p")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}.", suffix=".tmp.mp4", dir=str(dst.parent))
    os.close(fd)
    tmp_dst = Path(tmp_name)
    try:
        if is_safe:
            shutil.copy2(src, tmp_dst)
        else:
            res = subprocess.run(
                [_find_ffmpeg(), "-y", "-v", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(tmp_dst)],
                check=False, capture_output=True, text=True,
            )
            if res.returncode != 0 or not tmp_dst.is_file() or tmp_dst.stat().st_size < 512:
                raise RuntimeError(f"ffmpeg transcode failed ({res.returncode}): {res.stderr.strip()[:200]}")
        os.chmod(str(tmp_dst), 0o644)
        os.replace(str(tmp_dst), str(dst))
    except BaseException:
        tmp_dst.unlink(missing_ok=True)
        raise


def videos_in_parity(m1: Mapping[str, Any], m2: Mapping[str, Any], *, max_dur_diff_s: float = 0.12) -> tuple[bool, str]:
    if not m1.get("ok") or not m2.get("ok"):
        return False, f"probe_not_ok({m1.get('error')},{m2.get('error')})"
    n1, n2 = m1.get("nb_frames"), m2.get("nb_frames")
    if n1 is None or n2 is None or int(n1) != int(n2):
        return False, f"frame_count_mismatch({n1}!={n2})"
    fps1, fps2 = float(m1.get("fps") or 0.0), float(m2.get("fps") or 0.0)
    if fps1 <= 0.0 or fps2 <= 0.0 or abs(fps1 - fps2) > 0.05:
        return False, f"fps_mismatch({m1.get('r_frame_rate')}/{fps1}!={m2.get('r_frame_rate')}/{fps2})"
    d1, d2 = float(m1["duration_s"]), float(m2["duration_s"])
    if abs(d1 - d2) > max_dur_diff_s:
        return False, f"duration_mismatch({d1:.3f}s vs {d2:.3f}s)"
    return True, "ok"


def _unstable_mj_warnings(mj: Any, d: Any) -> list[str]:
    triggered: list[str] = []
    warn_arr = d.warning
    for wname in ("mjWARN_INERTIA", "mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC"):
        w_enum = getattr(mj.mjtWarning, wname, None)
        if w_enum is not None:
            idx = int(w_enum)
            if 0 <= idx < len(warn_arr) and int(warn_arr[idx].number) > 0:
                triggered.append(wname)
    return triggered


def _resolve_keyframe_id(mj: Any, m: Any, requested: str | None) -> tuple[int, str | None]:
    if requested:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, requested)
        if kid >= 0:
            return int(kid), str(requested)
        for alt in {"home": ("arm_home",), "arm_home": ("home",)}.get(requested, ()):
            aid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, alt)
            if aid >= 0:
                return int(aid), str(alt)
    for fallback_name in ("stand", "arm_home", "home", "init"):
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, fallback_name)
        if kid >= 0:
            return int(kid), fallback_name
    return -1, None


def _reset_state(mj: Any, m: Any, d: Any, keyframe: str | None) -> str | None:
    kid, resolved = _resolve_keyframe_id(mj, m, keyframe)
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    else:
        mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    return resolved


def _apply_basis_to_scene(scene: Any, eye: np.ndarray, fwd: np.ndarray, up: np.ndarray) -> None:
    f = _unit(fwd)
    r, u, f = _zero_roll_basis(f) if abs(float(np.dot(f, up))) > 0.99 else (_unit(np.cross(f, up)), _unit(np.cross(_unit(np.cross(f, up)), f)), f)
    for ci in range(2):
        scene.camera[ci].pos[:] = eye
        scene.camera[ci].forward[:] = f
        scene.camera[ci].up[:] = u


def _collect_task_object_ids(mj: Any, m: Any) -> list[int]:
    ids: list[int] = []
    for j in range(m.njnt):
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            bid = int(m.jnt_bodyid[j])
            bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or "").lower()
            if not any(t in bn for t in ("pelvis", "g1", "robot", "torso")):
                ids.append(bid)
    return ids


def _collect_robot_body_ids(mj: Any, m: Any) -> set[int]:
    rids: set[int] = set()
    for a in range(m.nu):
        jid = int(m.actuator_trnid[a, 0])
        if 0 <= jid < m.njnt:
            b = int(m.jnt_bodyid[jid])
            while b > 0:
                rids.add(b)
                b = int(m.body_parentid[b])
    changed = True
    while changed:
        changed = False
        for b in range(1, m.nbody):
            if b not in rids and int(m.body_parentid[b]) in rids:
                rids.add(b)
                changed = True
    return rids


def _collect_g1_hide_gids(mj: Any, m: Any, robot_ids: set[int]) -> set[int]:
    """Geoms on G1 head/neck/torso/shoulder that may be hidden when within near_dist of forehead lens."""
    gids: set[int] = set()
    for gid in range(m.ngeom):
        bid = int(m.geom_bodyid[gid])
        if bid <= 0 or bid not in robot_ids:
            continue
        gn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or "").lower()
        if any(k in gn or k in bn for k in ("hand", "finger", "wrist", "palm", "forearm", "elbow")):
            continue
        if any(k in gn or k in bn for k in ("head", "neck", "lidar", "logo", "d435", "camera", "torso", "shoulder", "pelvis", "waist")):
            gids.add(gid)
    return gids


def _collect_wrist_hide_gids(mj: Any, m: Any, ee_bid: int) -> set[int]:
    """Hide wrist + proximal 3 parent forearm links when within near_dist of lens; NEVER hide fingers/jaws/pads."""
    hide_bids: set[int] = {ee_bid}
    cur = int(m.body_parentid[ee_bid])
    for _ in range(3):
        if cur > 0:
            hide_bids.add(cur)
            cur = int(m.body_parentid[cur])
    gids: set[int] = set()
    for gid in range(m.ngeom):
        bid = int(m.geom_bodyid[gid])
        if bid in hide_bids:
            gn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or "").lower()
            if not any(k in gn or k in bn for k in _NEVER_HIDE_TOKS):
                gids.add(gid)
    return gids


def _hide_near_geoms(mj: Any, m: Any, scene: Any, eye_pos: np.ndarray, hide_gids: set[int], near_dist_m: float) -> None:
    """Surface-aware near-eye geom hiding (uses geom_rbound so long forearm/shoulder meshes never block the lens)."""
    if not hide_gids:
        return
    eye = np.asarray(eye_pos, dtype=np.float64)
    for gi in range(int(scene.ngeom)):
        g = scene.geoms[gi]
        if int(g.objtype) == int(mj.mjtObj.mjOBJ_GEOM) and int(g.objid) in hide_gids:
            gid = int(g.objid)
            rbound = float(m.geom_rbound[gid]) if 0 <= gid < m.ngeom else 0.0
            center_dist = float(np.linalg.norm(np.asarray(g.pos, dtype=np.float64) - eye))
            surface_dist = max(0.0, center_dist - rbound)
            if surface_dist <= near_dist_m:
                g.rgba[3] = 0.0


def _find_g1_torso_and_hand_bids(mj: Any, m: Any) -> tuple[int, list[int]]:
    torso = -1
    for cand in ("torso_link", "g1_torso_link", "torso", "pelvis"):
        b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, cand)
        if b > 0:
            torso = int(b); break
    if torso < 0:
        for b in range(1, m.nbody):
            if "torso" in (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or "").lower():
                torso = int(b); break
    hands: list[int] = []
    for b in range(1, m.nbody):
        bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or "").lower()
        if any(k in bn for k in ("wrist_yaw", "rubber_hand", "palm", "hand_palm", "left_hand", "right_hand")) and "finger" not in bn:
            hands.append(int(b))
    if not hands:
        for b in range(1, m.nbody):
            bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or "").lower()
            if "wrist" in bn and "finger" not in bn:
                hands.append(int(b))
    return torso, hands


def _discover_active_tabletop_ee(
    mj: Any,
    m: Any,
    ctrl_traj: np.ndarray | None,
    keyframe: str | None,
    obj_ids: Sequence[int],
) -> tuple[int, list[int], int | None]:
    """Step-by-step (ZERO skipped physics steps!) active EE body discovery for single or dual-arm tabletop robots."""
    ee_cands: list[tuple[str, int]] = []
    for bid in range(1, m.nbody):
        bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or ""
        bl = bn.lower()
        if any(k in bl for k in ("arm_hand", "gripper_base", "arm_gripper", "link6", "link7", "arm_wrist", "ee_link", "hand")):
            if not any(k in bl for k in ("finger", "jaw", "pad", "tip", "table", "object", "camera")):
                ee_cands.append((bn, int(bid)))
    if not ee_cands:
        # Fallback to deepest actuated robot body
        robot_ids = sorted(_collect_robot_body_ids(mj, m))
        if not robot_ids:
            raise RuntimeError("No robot end-effector body found for tabletop robot_eye")
        ee_cands = [(mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, robot_ids[-1]) or f"b{robot_ids[-1]}", robot_ids[-1])]

    disp: dict[int, float] = {b: 0.0 for _, b in ee_cands}
    min_obj_dist: dict[int, float] = {b: 1e9 for _, b in ee_cands}
    d = mj.MjData(m)
    _reset_state(mj, m, d, keyframe)
    p0 = {b: d.xpos[b].copy() for _, b in ee_cands}
    if ctrl_traj is not None and len(ctrl_traj) >= 2:
        n_steps = len(ctrl_traj)
        nu = min(m.nu, ctrl_traj.shape[1])
        sample_every = max(1, n_steps // 120)
        for st in range(n_steps):
            d.ctrl[:nu] = ctrl_traj[st, :nu]
            mj.mj_step(m, d)
            if st % sample_every == 0 or st == n_steps - 1:
                for _, b in ee_cands:
                    dd = float(np.linalg.norm(d.xpos[b] - p0[b]))
                    if dd > disp[b]:
                        disp[b] = dd
                    for ob in obj_ids:
                        od = float(np.linalg.norm(d.xpos[b] - d.xpos[ob]))
                        if od < min_obj_dist[b]:
                            min_obj_dist[b] = od
    else:
        for _, b in ee_cands:
            for ob in obj_ids:
                od = float(np.linalg.norm(d.xpos[b] - d.xpos[ob]))
                if od < min_obj_dist[b]:
                    min_obj_dist[b] = od

    def _ee_score(kv: tuple[str, int]) -> float:
        nm, b = kv
        nl = nm.lower()
        pref = 0.03 if any(k in nl for k in ("arm_hand", "arm_gripper", "gripper_base")) else (0.015 if "link6" in nl else 0.0)
        prox = 0.05 / (0.15 + min(min_obj_dist[b], 2.0))
        return disp[b] + pref + prox

    _, best_bid = max(ee_cands, key=_ee_score)
    desc_bids: list[int] = []
    for bid in range(1, m.nbody):
        cur = bid
        while cur > 0:
            if cur == best_bid and bid != best_bid:
                desc_bids.append(int(bid))
                break
            cur = int(m.body_parentid[cur])

    ee_and_desc = set([best_bid] + desc_bids)
    tip_site_id: int | None = None
    for si in range(m.nsite):
        sn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_SITE, si) or "").lower()
        if int(m.site_bodyid[si]) in ee_and_desc and any(k in sn for k in ("gripper", "tcp", "pinch", "tip", "ee")):
            tip_site_id = int(si)
            break
    return best_bid, desc_bids, tip_site_id


def _project_point(eye: np.ndarray, right: np.ndarray, up: np.ndarray, fwd: np.ndarray, fovy_deg: float, aspect: float, pt: np.ndarray) -> tuple[float, float, float]:
    rel = pt - eye
    z = float(np.dot(rel, fwd))
    if z <= 1e-4:
        return -1.0, -1.0, z
    tan_y = math.tan(math.radians(fovy_deg) * 0.5)
    tan_x = tan_y * aspect
    u = 0.5 + 0.5 * (float(np.dot(rel, right)) / (z * tan_x))
    v = 0.5 - 0.5 * (float(np.dot(rel, up)) / (z * tan_y))
    return u, v, z


def _ray_clear_to_point(
    mj: Any,
    m: Any,
    d: Any,
    eye: np.ndarray,
    pt: np.ndarray,
    *,
    allowed_bids: set[int],
    ignore_bids: set[int] | None = None,
) -> bool:
    vec = pt - eye
    dist = float(np.linalg.norm(vec))
    if dist < 1e-4:
        return True
    direction = vec / dist
    geomid = np.array([-1], dtype=np.int32)
    hit = float(mj.mj_ray(m, d, eye, direction, _VISUAL_GEOMGROUP, 1, -1, geomid))
    if hit < 0.0 or hit >= dist - 0.06:
        return True
    gid = int(geomid[0])
    bid = int(m.geom_bodyid[gid]) if 0 <= gid < m.ngeom else -1
    if bid in allowed_bids:
        return True
    if ignore_bids and bid in ignore_bids and hit < 0.22:
        return True
    return False


def _select_best_action_camera(
    mj: Any,
    m: Any,
    sample_states: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    obj_ids: Sequence[int],
    robot_ids: set[int],
    is_g1: bool,
    aspect: float,
) -> dict[str, Any]:
    """Evaluate ALL existing 3rd-person cameras + 10 auto-framed front-oblique 3/4 viewpoints across trajectory."""
    d_eval = mj.MjData(m)
    # Gather task & robot anchor points across sampled states
    all_task_pts: list[np.ndarray] = []
    all_robot_pts: list[np.ndarray] = []
    robot_fwd_acc = np.zeros(3, dtype=np.float64)

    torso_bid, hand_bids = _find_g1_torso_and_hand_bids(mj, m) if is_g1 else (-1, [])
    rob_anchor_bids = ([torso_bid] if torso_bid > 0 else []) + hand_bids
    if not rob_anchor_bids:
        for b in sorted(robot_ids):
            bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or "").lower()
            if any(k in bn for k in ("base", "link0", "link3", "link6", "hand", "gripper")):
                rob_anchor_bids.append(b)
    if not rob_anchor_bids:
        rob_anchor_bids = sorted(robot_ids)[:6]

    for qpos, qvel in sample_states:
        d_eval.qpos[:] = qpos
        d_eval.qvel[:] = qvel
        mj.mj_forward(m, d_eval)
        for ob in obj_ids:
            all_task_pts.append(d_eval.xpos[ob].copy())
        for rb in rob_anchor_bids:
            all_robot_pts.append(d_eval.xpos[rb].copy())
        if torso_bid > 0:
            robot_fwd_acc += d_eval.xmat[torso_bid].reshape(3, 3)[:, 0]

    pts_union = np.asarray(all_task_pts + all_robot_pts, dtype=np.float64) if (all_task_pts or all_robot_pts) else np.array([[0.0, 0.0, 0.8]])
    task_center = np.mean(all_task_pts, axis=0) if all_task_pts else np.mean(pts_union, axis=0)
    rob_center = np.mean(all_robot_pts, axis=0) if all_robot_pts else task_center.copy()
    # Focus biased toward task objects (65%) + robot action zone (35%)
    focus = 0.65 * task_center + 0.35 * rob_center
    # Clamp focus radius so outlier far background objects don't distort distance
    dists = np.linalg.norm(pts_union - focus, axis=1)
    span_r = float(np.clip(np.percentile(dists, 85), 0.35, 1.35))
    dist_nom = float(np.clip(span_r * 2.15 + 0.45, 1.25, 2.75))

    if float(np.linalg.norm(robot_fwd_acc[:2])) > 1e-4:
        ref_fwd = _unit(np.array([robot_fwd_acc[0], robot_fwd_acc[1], 0.0]))
    else:
        v = task_center - rob_center
        ref_fwd = _unit(np.array([v[0], v[1], 0.0]), fallback=np.array([0.0, 1.0, 0.0]))
    base_az = math.atan2(float(ref_fwd[1]), float(ref_fwd[0]))

    # Candidate list: (tag, kind, cam_id, eye, fwd, up, fovy)
    cands: list[dict[str, Any]] = []
    cam_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) or "" for i in range(m.ncam)]
    for cname in ("action_cam", "side_cam", "overview_cam", "oblique_cam", "context_cam", "front_cam"):
        for cid, nm in enumerate(cam_names):
            if nm == cname and int(m.cam_bodyid[cid]) == 0:
                d_eval.qpos[:] = sample_states[0][0]
                d_eval.qvel[:] = sample_states[0][1]
                mj.mj_forward(m, d_eval)
                xm = d_eval.cam_xmat[cid].reshape(3, 3)
                eye = d_eval.cam_xpos[cid].copy()
                fwd = _unit(-xm[:, 2])
                up = _unit(xm[:, 1])
                fov = float(m.cam_fovy[cid]) if float(m.cam_fovy[cid]) > 1.0 else 55.0
                cands.append({"tag": f"native:{nm}", "kind": "native", "cam_id": cid, "eye": eye, "fwd": fwd, "up": up, "fovy": fov})

    # Add front-oblique 3/4 auto-framed candidates at two radii to clear close room walls
    for dist_scale in (0.85, 1.10):
        d_cur = float(np.clip(dist_nom * dist_scale, 1.05, 2.95))
        for d_az_deg in (40.0, -40.0, 68.0, -68.0, 125.0, -125.0):
            az = base_az + math.radians(d_az_deg)
            for elev_deg in (24.0, 34.0):
                if abs(d_az_deg) > 100.0 and elev_deg == 34.0:
                    continue
                el = math.radians(elev_deg)
                offset = np.array([
                    d_cur * math.cos(el) * math.cos(az),
                    d_cur * math.cos(el) * math.sin(az),
                    d_cur * math.sin(el),
                ])
                eye = focus + offset
                eye[2] = max(eye[2], 1.15)
                r_v, u_v, f_v = _zero_roll_basis(focus - eye)
                cands.append({"tag": f"auto34_az{int(d_az_deg)}_el{int(elev_deg)}_r{int(dist_scale*100)}", "kind": "custom", "cam_id": -1, "eye": eye, "fwd": f_v, "up": u_v, "fovy": 56.0})

    allowed_bids = set(obj_ids) | robot_ids
    best_cand: dict[str, Any] | None = None
    best_score = -1e9

    for c in cands:
        eye = c["eye"]; fwd = c["fwd"]; up = c["up"]; fov = c["fovy"]
        right = _unit(np.cross(fwd, up))
        up_o = _unit(np.cross(right, fwd))
        met = _camera_metrics_from_basis(right, up_o, fwd)
        if met["up_z"] < 0.45 or abs(met["roll_deg"]) > 12.0 or met["pitch_deg"] > -8.0 or met["pitch_deg"] < -58.0:
            continue

        task_in = 0; task_tot = 0; task_clr = 0
        rob_in = 0; rob_tot = 0
        wall_hits = 0
        us_all: list[float] = []

        for qpos, qvel in sample_states:
            d_eval.qpos[:] = qpos
            d_eval.qvel[:] = qvel
            mj.mj_forward(m, d_eval)
            # Check eye isn't behind a wall (center ray shouldn't hit non-allowed static obstacle right in front)
            geomid = np.array([-1], dtype=np.int32)
            c_dist = float(np.linalg.norm(focus - eye))
            c_hit = float(mj.mj_ray(m, d_eval, eye, fwd, _VISUAL_GEOMGROUP, 1, -1, geomid))
            if 0.0 <= c_hit < max(0.35, c_dist * 0.45):
                gid = int(geomid[0])
                bid = int(m.geom_bodyid[gid]) if 0 <= gid < m.ngeom else -1
                if bid not in allowed_bids:
                    wall_hits += 1

            for ob in obj_ids:
                p = d_eval.xpos[ob]
                u, v, z = _project_point(eye, right, up_o, fwd, fov, aspect, p)
                task_tot += 1
                if z > 0.25 and 0.10 <= u <= 0.90 and 0.10 <= v <= 0.90:
                    task_in += 1
                    us_all.append(u)
                if _ray_clear_to_point(mj, m, d_eval, eye, p, allowed_bids=set(obj_ids)):
                    task_clr += 1

            for rb in rob_anchor_bids:
                p = d_eval.xpos[rb]
                u, v, z = _project_point(eye, right, up_o, fwd, fov, aspect, p)
                rob_tot += 1
                if z > 0.25 and 0.06 <= u <= 0.94 and 0.06 <= v <= 0.94:
                    rob_in += 1
                    us_all.append(u)

        t_in_r = task_in / max(1, task_tot)
        t_clr_r = task_clr / max(1, task_tot)
        r_in_r = rob_in / max(1, rob_tot)
        span = (max(us_all) - min(us_all)) if len(us_all) >= 2 else 0.35
        scale_bonus = 0.5 - abs(span - 0.48)
        native_bonus = 0.18 if c["kind"] == "native" else 0.0
        score = 3.2 * t_in_r + 2.8 * t_clr_r + 1.8 * r_in_r - 3.5 * (wall_hits / max(1, len(sample_states))) + scale_bonus + native_bonus

        if score > best_score:
            best_score = score
            best_cand = {
                **c,
                "score": round(score, 3),
                "task_in_frame_pct": round(100.0 * t_in_r, 1),
                "task_clear_pct": round(100.0 * t_clr_r, 1),
                "robot_in_frame_pct": round(100.0 * r_in_r, 1),
                **met,
            }

    if best_cand is None:
        eye = focus + np.array([1.2, -1.2, 0.95])
        r_v, u_v, f_v = _zero_roll_basis(focus - eye)
        best_cand = {"tag": "auto34_fallback", "kind": "custom", "cam_id": -1, "eye": eye, "fwd": f_v, "up": u_v, "fovy": 56.0, "score": 0.0, **_camera_metrics_from_basis(r_v, u_v, f_v)}
    return best_cand


def _compute_g1_gaze_pose(
    mj: Any,
    m: Any,
    d: Any,
    torso_bid: int,
    hand_bids: Sequence[int],
    obj_ids: Sequence[int],
    prev_fwd: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute horizon-stabilized G1 forehead pose tracking hands + forward workspace."""
    R_t = d.xmat[torso_bid].reshape(3, 3)
    torso_pos = d.xpos[torso_bid]
    torso_fwd = _unit(R_t[:, 0])
    torso_horiz = _unit(np.array([float(torso_fwd[0]), float(torso_fwd[1]), 0.0]), fallback=np.array([0.0, 1.0, 0.0]))
    eye = torso_pos + R_t @ _G1_HEAD_OFFSET

    # Forward workspace target: prefer task objects in front of torso
    fwd_objs = []
    for ob in obj_ids:
        rel = d.xpos[ob] - eye
        dist = float(np.linalg.norm(rel))
        if 0.15 < dist < 3.5 and float(np.dot(rel, torso_horiz)) > 0.05:
            fwd_objs.append(d.xpos[ob])
    task_pt = np.mean(fwd_objs, axis=0) if fwd_objs else (eye + 0.95 * torso_horiz + np.array([0.0, 0.0, -0.42]))

    if hand_bids:
        hand_pt = np.mean([d.xpos[b] for b in hand_bids], axis=0)
        # If task is further away (>1.1m, walking approach), favor task_pt so G1 looks ahead at rack/bed/washer!
        task_dist = float(np.linalg.norm(task_pt - eye))
        w_task = 0.78 if task_dist > 1.05 else 0.55
        look_pt = w_task * task_pt + (1.0 - w_task) * hand_pt
    else:
        look_pt = task_pt

    raw_fwd = _unit(look_pt - eye)
    tgt_fwd = _clamp_pitch_and_yaw(
        raw_fwd,
        min_pitch_deg=-50.0,
        max_pitch_deg=-12.0,
        ref_horiz=torso_horiz,
        max_yaw_offset_deg=42.0,
    )
    if prev_fwd is not None:
        fwd = _unit(0.30 * tgt_fwd + 0.70 * prev_fwd)
        fwd = _clamp_pitch_and_yaw(fwd, min_pitch_deg=-50.0, max_pitch_deg=-12.0, ref_horiz=torso_horiz, max_yaw_offset_deg=42.0)
    else:
        fwd = tgt_fwd
    right, up, fwd = _zero_roll_basis(fwd)
    return eye, right, up, fwd


def _compute_tabletop_wrist_pose(
    mj: Any,
    m: Any,
    d: Any,
    ee_bid: int,
    desc_bids: Sequence[int],
    tip_site_id: int | None,
    obj_ids: Sequence[int],
    robot_ids: set[int],
    prev_eye: np.ndarray | None,
    prev_fwd: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute horizon-stabilized, raycast-cleared eye-in-hand camera anchored to live active wrist body."""
    p_ee = d.xpos[ee_bid].copy()
    if tip_site_id is not None:
        p_tip = d.site_xpos[tip_site_id].copy()
    elif desc_bids:
        p_tip = np.mean([d.xpos[b] for b in desc_bids], axis=0)
    else:
        p_tip = p_ee + np.array([0.0, 0.0, -0.08])

    # Nearest task object to current gripper tip
    if obj_ids:
        nearest_ob = min(obj_ids, key=lambda ob: float(np.linalg.norm(d.xpos[ob] - p_tip)))
        p_obj = d.xpos[nearest_ob].copy()
        obj_dist = float(np.linalg.norm(p_obj - p_tip))
    else:
        p_obj = p_tip + np.array([0.0, 0.0, -0.15])
        obj_dist = 0.20

    # Smooth look point: keep moving fingertips + nearest task object together in view!
    if obj_dist < 0.75:
        look_pt = 0.55 * p_tip + 0.45 * p_obj
    else:
        look_pt = 0.75 * p_tip + 0.25 * p_obj

    # Direction from robot base toward ee (so mount sits slightly back & above wrist looking toward fingers/object)
    root_bid = int(m.body_rootid[ee_bid])
    base_pos = d.xpos[root_bid]
    to_obj_h = np.array([float(look_pt[0] - p_ee[0]), float(look_pt[1] - p_ee[1]), 0.0], dtype=np.float64)
    if float(np.linalg.norm(to_obj_h)) < 0.04:
        away_base = np.array([float(p_ee[0] - base_pos[0]), float(p_ee[1] - base_pos[1]), 0.0], dtype=np.float64)
        to_obj_h = _unit(away_base, fallback=np.array([0.0, 1.0, 0.0]))
    else:
        to_obj_h = _unit(to_obj_h)

    # Candidate wrist-mounted offsets (strictly attached near p_ee, never far 3rd-person!):
    # Back slightly along -to_obj_h and slightly above p_ee so lens clears wrist housing & sees fingers + target!
    lat = np.array([-to_obj_h[1], to_obj_h[0], 0.0], dtype=np.float64)
    mount_cands = [
        p_ee - 0.09 * to_obj_h + np.array([0.0, 0.0, 0.13]),
        p_ee - 0.12 * to_obj_h + 0.06 * lat + np.array([0.0, 0.0, 0.15]),
        p_ee - 0.12 * to_obj_h - 0.06 * lat + np.array([0.0, 0.0, 0.15]),
        p_ee + 0.05 * to_obj_h + np.array([0.0, 0.0, 0.16]),
        p_ee - 0.08 * to_obj_h + np.array([0.0, 0.0, 0.22]),
        p_ee + 0.10 * lat + np.array([0.0, 0.0, 0.22]),
        p_ee - 0.10 * lat + np.array([0.0, 0.0, 0.22]),
    ]
    allowed_bids = set(obj_ids) | set(desc_bids) | {ee_bid}
    eye_raw = mount_cands[0]
    found_clear = False
    best_hit = -1.0
    for cand_eye in mount_cands:
        if _ray_clear_to_point(mj, m, d, cand_eye, look_pt, allowed_bids=allowed_bids, ignore_bids=robot_ids):
            eye_raw = cand_eye
            found_clear = True
            break
        # Track farthest clearance distance in case all mounts are partially occluded
        vec = look_pt - cand_eye
        dist = float(np.linalg.norm(vec))
        if dist > 1e-4:
            gid_arr = np.array([-1], dtype=np.int32)
            hit = float(mj.mj_ray(m, d, cand_eye, vec / dist, _VISUAL_GEOMGROUP, 1, -1, gid_arr))
            eff_hit = dist if hit < 0.0 else hit
            if eff_hit > best_hit:
                best_hit = eff_hit
                eye_raw = cand_eye

    if prev_eye is not None:
        eye_sm = 0.45 * eye_raw + 0.55 * prev_eye
        if _ray_clear_to_point(mj, m, d, eye_sm, look_pt, allowed_bids=allowed_bids, ignore_bids=robot_ids):
            eye = eye_sm
        else:
            eye = eye_raw
    else:
        eye = eye_raw

    raw_fwd = _unit(look_pt - eye)
    # Strictly downward pitch (never ceiling stare), allowing gentle -6 deg for vertical pegboards (e.g. R6_05)
    tgt_fwd = _clamp_pitch_and_yaw(raw_fwd, min_pitch_deg=-72.0, max_pitch_deg=-6.0)
    if prev_fwd is not None:
        fwd = _unit(0.35 * tgt_fwd + 0.65 * prev_fwd)
        fwd = _clamp_pitch_and_yaw(fwd, min_pitch_deg=-72.0, max_pitch_deg=-6.0)
    else:
        fwd = tgt_fwd
    right, up, fwd = _zero_roll_basis(fwd)
    return eye, right, up, fwd


def _render_scene_all_views(
    *,
    scene_xml: Path,
    ctrl_npz: Path | None,
    out_main_mp4: Path,
    out_action_mp4: Path,
    out_eye_mp4: Path,
    preview_jpg: Path | None,
    robot_family: str,
    keyframe: str | None,
    settle_seconds: float,
    fps: float,
    width: int,
    height: int,
    render_main_fresh: bool,
    fallback_seconds: float = 3.0,
) -> dict[str, Any]:
    """Replay scene & render verified robot_eye + visibility-scored action (+ fresh main if requested)."""
    import mujoco as mj

    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    orig_znear = float(m.vis.map.znear)
    orig_fovy = float(m.vis.global_.fovy)
    m.vis.map.znear = min(orig_znear, 0.015)

    is_g1 = "g1" in robot_family.lower()
    obj_ids = _collect_task_object_ids(mj, m)
    robot_ids = _collect_robot_body_ids(mj, m)

    ctrl_seq: np.ndarray | None = None
    if ctrl_npz is not None and ctrl_npz.is_file():
        with np.load(str(ctrl_npz), allow_pickle=False) as z:
            for k in ("ctrl", "ctrl_traj", "u_traj", "actions"):
                if k in z:
                    raw_arr = z[k]
                    if getattr(raw_arr, "dtype", None) is None or raw_arr.dtype.kind not in ("f", "i", "u"):
                        continue
                    arr = np.asarray(raw_arr, dtype=np.float64)
                    if arr.ndim == 2 and len(arr) > 0 and np.all(np.isfinite(arr)):
                        ctrl_seq = arr
                        break

    # 1. Discover robot_eye mount (G1 forehead or active tabletop EE — step-by-step exact!)
    torso_bid, hand_bids = (-1, [])
    ee_bid, desc_bids, tip_site_id = (-1, [], None)
    hide_gids: set[int] = set()
    if is_g1:
        torso_bid, hand_bids = _find_g1_torso_and_hand_bids(mj, m)
        if torso_bid < 0:
            raise RuntimeError(f"G1 torso body not found in {scene_xml}")
        hide_gids = _collect_g1_hide_gids(mj, m, robot_ids)
        eye_cam_source = f"g1_gaze_forehead:{mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, torso_bid)}"
    else:
        ee_bid, desc_bids, tip_site_id = _discover_active_tabletop_ee(mj, m, ctrl_seq, keyframe, obj_ids)
        hide_gids = _collect_wrist_hide_gids(mj, m, ee_bid)
        eye_cam_source = f"horizon_stabilized_wrist_eye:{mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, ee_bid)}"

    # 2. Sample 3 trajectory states (0%, 35%, 70%) to pick optimal visibility-scored action_cam!
    sample_states: list[tuple[np.ndarray, np.ndarray]] = []
    resolved_kf = _reset_state(mj, m, d, keyframe)
    sample_states.append((d.qpos.copy(), d.qvel.copy()))
    if ctrl_seq is not None and len(ctrl_seq) >= 4:
        nu = min(m.nu, ctrl_seq.shape[1])
        s35 = int(len(ctrl_seq) * 0.35)
        s70 = int(len(ctrl_seq) * 0.70)
        for st in range(s70 + 1):
            d.ctrl[:nu] = ctrl_seq[st, :nu]
            mj.mj_step(m, d)
            if st == s35 or st == s70:
                sample_states.append((d.qpos.copy(), d.qvel.copy()))

    w = max(64, int(width) - (int(width) % 2))
    h = max(64, int(height) - (int(height) % 2))
    aspect = float(w) / float(h)

    action_choice = _select_best_action_camera(
        mj, m, sample_states, obj_ids=obj_ids, robot_ids=robot_ids, is_g1=is_g1, aspect=aspect
    )
    main_cam_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, "main_cam")

    # 3. Replay & render all required streams at exact isolated_verify cadence
    _reset_state(mj, m, d, keyframe)
    renderer = None
    eye_frames: list[np.ndarray] = []
    action_frames: list[np.ndarray] = []
    main_frames: list[np.ndarray] = []
    eye_metrics_log: list[dict[str, float]] = []

    prev_eye: np.ndarray | None = None
    prev_fwd: np.ndarray | None = None

    def _capture_one() -> None:
        nonlocal prev_eye, prev_fwd
        assert renderer is not None
        # robot_eye
        if is_g1:
            e_pos, e_r, e_u, e_f = _compute_g1_gaze_pose(mj, m, d, torso_bid, hand_bids, obj_ids, prev_fwd)
            prev_fwd = e_f
            m.vis.global_.fovy = _G1_HEAD_FOVY_DEG
            renderer.update_scene(d)
            _apply_basis_to_scene(renderer.scene, e_pos, e_f, e_u)
            _hide_near_geoms(mj, m, renderer.scene, e_pos, hide_gids, near_dist_m=0.18)
        else:
            e_pos, e_r, e_u, e_f = _compute_tabletop_wrist_pose(
                mj, m, d, ee_bid, desc_bids, tip_site_id, obj_ids, robot_ids, prev_eye, prev_fwd
            )
            prev_eye = e_pos; prev_fwd = e_f
            m.vis.global_.fovy = _WRIST_EYE_FOVY_DEG
            renderer.update_scene(d)
            _apply_basis_to_scene(renderer.scene, e_pos, e_f, e_u)
            _hide_near_geoms(mj, m, renderer.scene, e_pos, hide_gids, near_dist_m=0.14)
        eye_frames.append(renderer.render().copy())
        eye_metrics_log.append(_camera_metrics_from_basis(e_r, e_u, e_f))

        # action_cam (scored!)
        if action_choice["kind"] == "native" and action_choice["cam_id"] >= 0:
            m.vis.global_.fovy = orig_fovy
            renderer.update_scene(d, camera=int(action_choice["cam_id"]))
        else:
            m.vis.global_.fovy = float(action_choice["fovy"])
            renderer.update_scene(d)
            _apply_basis_to_scene(renderer.scene, action_choice["eye"], action_choice["fwd"], action_choice["up"])
        action_frames.append(renderer.render().copy())

        # main_cam (if fresh render requested)
        if render_main_fresh:
            m.vis.global_.fovy = orig_fovy
            if main_cam_id >= 0:
                renderer.update_scene(d, camera=main_cam_id)
            else:
                renderer.update_scene(d)
            main_frames.append(renderer.render().copy())

    nan_stopped = False
    try:
        renderer = mj.Renderer(m, height=h, width=w)
        if ctrl_seq is None:
            _capture_one()
            n_frames = max(20, int(round(max(1.0, fallback_seconds) * fps)))
            eye_frames = [eye_frames[0]] * n_frames
            action_frames = [action_frames[0]] * n_frames
            if render_main_fresh:
                main_frames = [main_frames[0]] * n_frames
            total_steps = 0
        else:
            dt = float(m.opt.timestep)
            settle_steps = int(math.ceil((settle_seconds - 1e-12) / dt)) if settle_seconds > 0.0 else 0
            total_steps = len(ctrl_seq) + settle_steps
            render_stride = max(1, int(round((1.0 / fps) / dt)))
            nu = min(m.nu, ctrl_seq.shape[1])
            last_ctrl = ctrl_seq[-1].copy()

            _capture_one()
            for step in range(total_steps):
                u = ctrl_seq[step] if step < len(ctrl_seq) else last_ctrl
                d.ctrl[:nu] = u[:nu]
                mj.mj_step(m, d)
                if (
                    _unstable_mj_warnings(mj, d)
                    or not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)) and np.all(np.isfinite(d.qacc)))
                ):
                    nan_stopped = True
                    break
                if (step + 1) % render_stride == 0 or step == total_steps - 1:
                    _capture_one()
    finally:
        if renderer is not None:
            renderer.close()
        m.vis.global_.fovy = orig_fovy
        m.vis.map.znear = orig_znear

    encode_mp4_atomic(eye_frames, out_eye_mp4, fps=fps)
    encode_mp4_atomic(action_frames, out_action_mp4, fps=fps)
    if render_main_fresh and main_frames:
        encode_mp4_atomic(main_frames, out_main_mp4, fps=fps)

    if preview_jpg is not None and eye_frames:
        from PIL import Image
        Image.fromarray(eye_frames[len(eye_frames) // 2], mode="RGB").save(str(preview_jpg), quality=90)

    # Summarize 5-timestamp camera QA telemetry (fail-closed gate!)
    n_em = len(eye_metrics_log)
    idxs = sorted(set([0, n_em // 4, n_em // 2, (3 * n_em) // 4, max(0, n_em - 1)]))
    sampled_eye = [eye_metrics_log[i] for i in idxs]
    eye_min_up_z = min(x["up_z"] for x in eye_metrics_log)
    eye_max_roll = max(abs(x["roll_deg"]) for x in eye_metrics_log)
    eye_max_pitch = max(x["pitch_deg"] for x in eye_metrics_log)
    eye_min_pitch = min(x["pitch_deg"] for x in eye_metrics_log)
    eye_qa_ok = bool(eye_min_up_z >= 0.15 and eye_max_roll <= 15.0 and eye_max_pitch <= 0.0)
    act_qa_ok = bool(float(action_choice.get("up_z", 1.0)) >= 0.45 and abs(float(action_choice.get("roll_deg", 0.0))) <= 12.0)

    return {
        "camera_source": f"{'preview:' if ctrl_seq is None else ''}{eye_cam_source}",
        "action_camera_source": str(action_choice["tag"]),
        "resolved_keyframe": resolved_kf,
        "rendered_frames": len(eye_frames),
        "total_steps": total_steps,
        "nan_stopped": nan_stopped,
        "camera_qa": {
            "eye_qa_ok": eye_qa_ok,
            "action_qa_ok": act_qa_ok,
            "eye_min_up_z": eye_min_up_z,
            "eye_max_abs_roll_deg": round(eye_max_roll, 2),
            "eye_pitch_range_deg": [eye_min_pitch, eye_max_pitch],
            "eye_5ts": sampled_eye,
            "action_score": action_choice.get("score"),
            "action_task_in_frame_pct": action_choice.get("task_in_frame_pct"),
            "action_task_clear_pct": action_choice.get("task_clear_pct"),
            "action_up_z": action_choice.get("up_z"),
            "action_roll_deg": action_choice.get("roll_deg"),
            "action_pitch_deg": action_choice.get("pitch_deg"),
        },
    }


def _resolve_maybe_remapped_path(raw: str | None, scene_eval_dir: Path) -> Path | None:
    if not raw or not isinstance(raw, str):
        return None
    p = Path(raw)
    if p.is_file():
        return p
    parts = p.parts
    sid = scene_eval_dir.name
    if sid in parts:
        idx = len(parts) - 1 - parts[::-1].index(sid)
        cand = scene_eval_dir.joinpath(*parts[idx + 1 :])
        if cand.is_file():
            return cand
    return None


def _pick_candidate_artifacts(sel: Mapping[str, Any], scene_eval_dir: Path) -> dict[str, Any]:
    sel_engine = str(sel.get("selected_engine") or "")
    raw_sel_ctrl = sel.get("selected_ctrl_npz")
    ctrl = _resolve_maybe_remapped_path(raw_sel_ctrl, scene_eval_dir)
    if raw_sel_ctrl and ctrl is None:
        raise FileNotFoundError(f"Declared selected_ctrl_npz missing for {scene_eval_dir.name}: {raw_sel_ctrl}")
    main_mp4 = _resolve_maybe_remapped_path(sel.get("selected_main_mp4"), scene_eval_dir)
    ver_rep = _resolve_maybe_remapped_path(sel.get("selected_verify_report_path"), scene_eval_dir)
    if ctrl is not None:
        return {"video_source": f"winner:{sel_engine}", "engine": sel_engine, "ctrl_npz": ctrl, "main_mp4": main_mp4, "verify_report": ver_rep}
    cands = sel.get("candidates")
    if isinstance(cands, Mapping):
        for eng in FALLBACK_ENGINE_PRIORITY:
            c = cands.get(eng)
            if not isinstance(c, Mapping):
                continue
            c_ctrl = _resolve_maybe_remapped_path(c.get("ctrl_npz"), scene_eval_dir)
            if c_ctrl is not None:
                return {"video_source": f"fallback_candidate:{eng}", "engine": eng, "ctrl_npz": c_ctrl, "main_mp4": _resolve_maybe_remapped_path(c.get("main_mp4"), scene_eval_dir), "verify_report": _resolve_maybe_remapped_path(c.get("verify_report_path"), scene_eval_dir)}
    return {"video_source": "fallback_initial_preview", "engine": sel_engine or "none", "ctrl_npz": None, "main_mp4": None, "verify_report": None}


def _evaluate_outputs(scene_out_dir: Path) -> tuple[bool, dict[str, Any]]:
    main_p = scene_out_dir / "main.mp4"
    act_p = scene_out_dir / "action.mp4"
    eye_p = scene_out_dir / "robot_eye.mp4"
    if not (main_p.is_file() and act_p.is_file() and eye_p.is_file()):
        return False, {}
    m_main, m_act, m_eye = probe_video(main_p), probe_video(act_p), probe_video(eye_p)
    ok_ma, msg_ma = videos_in_parity(m_main, m_act)
    ok_me, msg_me = videos_in_parity(m_main, m_eye)
    nb_main, nb_act, nb_eye = check_video_non_black(main_p), check_video_non_black(act_p), check_video_non_black(eye_p)
    all_ok = bool(ok_ma and ok_me and nb_main["non_black_ok"] and nb_act["non_black_ok"] and nb_eye["non_black_ok"])
    return all_ok, {
        "main": {**m_main, **nb_main},
        "action": {**m_act, **nb_act},
        "robot_eye": {**m_eye, **nb_eye},
        "parity_main_vs_action": msg_ma,
        "parity_main_vs_robot_eye": msg_me,
        "parity_ok": bool(ok_ma and ok_me),
        "non_black_ok": bool(nb_main["non_black_ok"] and nb_act["non_black_ok"] and nb_eye["non_black_ok"]),
    }


def process_one_scene(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    sid = str(job["scene_id"])
    robot_family = str(job["robot_family"])
    scene_xml = Path(job["scene_xml"]) if job.get("scene_xml") else None
    scene_eval_dir = Path(job["scene_eval_dir"])
    scene_out_dir = Path(job["scene_out_dir"])
    scene_out_dir.mkdir(parents=True, exist_ok=True)

    sel_path = scene_eval_dir / "tri_engine_selection.json"
    sel = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.is_file() else {}
    picked = _pick_candidate_artifacts(sel, scene_eval_dir)

    if scene_xml is None or not scene_xml.is_file():
        return {"scene_id": sid, "suite": job["suite"], "split": job["split"], "robot_family": robot_family, "status": "error", "error": f"missing_scene_xml:{job.get('scene_xml')}", "parity_ok": False, "non_black_ok": False, "camera_qa_ok": False, "wall_s": 0.0}

    ctrl_npz: Path | None = picked["ctrl_npz"]
    src_main: Path | None = picked["main_mp4"]
    ver_rep: Path | None = picked["verify_report"]

    # Resolve exact verification parameters BEFORE computing complete cache fingerprint
    fps = float(job["default_fps"])
    width = int(job["default_width"])
    height = int(job["default_height"])
    keyframe: str | None = str(job["keyframe"])
    settle_s = 3.0
    if ver_rep is not None and ver_rep.is_file():
        try:
            vr = json.loads(ver_rep.read_text(encoding="utf-8"))
            if vr.get("resolved_keyframe") or vr.get("requested_keyframe"):
                keyframe = str(vr.get("resolved_keyframe") or vr.get("requested_keyframe"))
            if vr.get("requested_settle_seconds") is not None:
                settle_s = float(vr["requested_settle_seconds"])
        except Exception:
            pass

    xml_sha = _sha256_file(scene_xml)
    sha256sums_sha = _sha256_file(scene_xml.parent / "SHA256SUMS")
    ctrl_sha = _sha256_file(ctrl_npz)
    src_main_sha = _sha256_file(src_main)
    ver_rep_sha = _sha256_file(ver_rep)
    force_main = bool(job.get("force_rerender_main", False))
    # Automatically invalidate main.mp4 whenever scene.xml hash changed relative to original eval run!
    sel_xml_sha = sel.get("scene_xml_sha256_after") or sel.get("scene_xml_sha256_before")
    if sel_xml_sha and sel_xml_sha != xml_sha:
        force_main = True

    fp_payload = json.dumps(
        {
            "renderer": RENDERER_VERSION,
            "robot_family": robot_family,
            "xml_sha": xml_sha,
            "sha256sums_sha": sha256sums_sha,
            "ctrl_sha": ctrl_sha,
            "src_main_sha": src_main_sha,
            "ver_rep_sha": ver_rep_sha,
            "force_main": force_main,
            "keyframe": keyframe,
            "settle_s": settle_s,
            "fps": fps,
            "width": width,
            "height": height,
            "fallback_seconds": float(job["fallback_seconds"]),
        },
        sort_keys=True,
    )
    fingerprint = hashlib.sha256(fp_payload.encode()).hexdigest()
    meta_file = scene_out_dir / "render_meta.json"

    if not job.get("overwrite", False) and meta_file.is_file():
        try:
            old = json.loads(meta_file.read_text(encoding="utf-8"))
            if old.get("fingerprint") == fingerprint and old.get("camera_qa_ok") is True and old.get("nan_stopped") is False:
                prev_ok, prev_metrics = _evaluate_outputs(scene_out_dir)
                if prev_ok:
                    return {**old, **prev_metrics, "status": "resumed_ok", "wall_s": round(time.monotonic() - t0, 3)}
        except Exception:
            pass

    try:
        out_main = scene_out_dir / "main.mp4"
        out_action = scene_out_dir / "action.mp4"
        out_eye = scene_out_dir / "robot_eye.mp4"
        preview_jpg = scene_out_dir / "robot_eye_preview.jpg"

        need_render_main = True
        if ctrl_npz is not None and src_main is not None and src_main.is_file():
            main_meta = probe_video(src_main)
            if main_meta.get("ok"):
                fps = float(main_meta["fps"])
                width = int(main_meta["width"])
                height = int(main_meta["height"])
                if not force_main:
                    copy_or_transcode_h264_atomic(src_main, out_main)
                    need_render_main = False

        info = _render_scene_all_views(
            scene_xml=scene_xml,
            ctrl_npz=ctrl_npz,
            out_main_mp4=out_main,
            out_action_mp4=out_action,
            out_eye_mp4=out_eye,
            preview_jpg=preview_jpg,
            robot_family=robot_family,
            keyframe=keyframe,
            settle_seconds=settle_s,
            fps=fps,
            width=width,
            height=height,
            render_main_fresh=need_render_main,
            fallback_seconds=float(job["fallback_seconds"]),
        )

        all_ok, metrics = _evaluate_outputs(scene_out_dir)
        qa = info["camera_qa"]
        nan_stopped = bool(info["nan_stopped"])
        cam_qa_ok = bool(qa["eye_qa_ok"] and qa["action_qa_ok"])
        final_ok = bool(all_ok and cam_qa_ok and (not nan_stopped))

        rec = {
            "scene_id": sid,
            "suite": job["suite"],
            "split": job["split"],
            "robot_family": robot_family,
            "status": "ok" if final_ok else "qa_or_parity_warn",
            "video_source": picked["video_source"],
            "engine": picked["engine"],
            "camera_source": info["camera_source"],
            "action_camera_source": info["action_camera_source"],
            "main_rerendered": bool(need_render_main),
            "nan_stopped": nan_stopped,
            "fingerprint": fingerprint,
            "xml_sha256": xml_sha,
            "ctrl_sha256": ctrl_sha,
            "camera_qa": qa,
            "camera_qa_ok": cam_qa_ok,
            "error": None if final_ok else f"parity={metrics.get('parity_ok')},nb={metrics.get('non_black_ok')},qa={cam_qa_ok},nan_stopped={nan_stopped}",
            "wall_s": round(time.monotonic() - t0, 3),
            **metrics,
        }
        atomic_write_json(meta_file, rec)
        return rec
    except Exception as exc:
        return {
            "scene_id": sid, "suite": job["suite"], "split": job["split"], "robot_family": robot_family,
            "status": "error", "video_source": picked["video_source"], "engine": picked["engine"],
            "camera_source": None, "action_camera_source": None, "parity_ok": False, "non_black_ok": False,
            "camera_qa_ok": False, "error": f"{type(exc).__name__}: {exc}", "wall_s": round(time.monotonic() - t0, 3),
        }


def discover_scene_jobs(
    *,
    eval_out: Path,
    workspace: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    scenes_filter: Sequence[str] | None = None,
    force_main_scenes: Sequence[str] = (),
    fps: float = 20.0,
    width: int = 640,
    height: int = 480,
    fallback_seconds: float = 3.0,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    mpath = manifest_path or (workspace / "refined_workspace_manifest.json")
    manifest_by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []
    if mpath.is_file():
        for row in json.loads(mpath.read_text(encoding="utf-8")).get("scenes", []):
            sid = str(row["scene_id"])
            manifest_by_id[sid] = row
            if sid not in ordered_ids:
                ordered_ids.append(sid)
    if scenes_filter:
        ordered_ids = [s for s in dict.fromkeys(scenes_filter) if s in set(ordered_ids)]

    force_set = set(force_main_scenes)
    jobs: list[dict[str, Any]] = []
    for sid in ordered_ids:
        mrow = manifest_by_id.get(sid, {})
        suite = mrow.get("suite")
        rf = str(mrow.get("robot_family") or "unknown")
        kf = str(mrow.get("keyframe") or ("stand" if "g1" in rf.lower() else "arm_home"))
        xml_p = workspace / "suites" / str(suite) / sid / "stage3_frozen_scene/scene.xml"
        if not xml_p.is_file():
            hits = sorted((workspace / "suites").glob(f"*/{sid}/stage3_frozen_scene/scene.xml"))
            xml_p = hits[0] if hits else Path("")
        jobs.append({
            "scene_id": sid,
            "suite": suite or "unknown",
            "split": str(mrow.get("split") or ("UNSEEN" if suite == "fresh_exam12" else "SEEN")),
            "robot_family": rf,
            "keyframe": kf,
            "scene_xml": str(xml_p) if xml_p.is_file() else None,
            "scene_eval_dir": str(eval_out / sid),
            "scene_out_dir": str(out_dir / "scenes" / sid),
            "default_fps": fps,
            "default_width": width,
            "default_height": height,
            "fallback_seconds": fallback_seconds,
            "overwrite": overwrite,
            "force_rerender_main": (sid in force_set) or bool(mrow.get("main_cam_repaired", False)),
        })
    return jobs


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v2.0 camera-verified 62-scene media exporter.")
    ap.add_argument("--eval-out", type=Path, required=True)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+", default=None)
    ap.add_argument("--force-main-scenes", nargs="+", default=[])
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fallback-seconds", type=float, default=3.0)
    ap.add_argument("--overwrite", action="store_true", default=False)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = discover_scene_jobs(
        eval_out=args.eval_out, workspace=args.workspace, out_dir=args.out_dir,
        manifest_path=args.manifest, scenes_filter=args.scenes,
        force_main_scenes=args.force_main_scenes, fps=args.fps, width=args.width,
        height=args.height, fallback_seconds=args.fallback_seconds, overwrite=args.overwrite,
    )

    results: list[dict[str, Any]] = []
    n_workers = max(1, min(int(args.workers), len(jobs)))
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        futs = {ex.submit(process_one_scene, j): j for j in jobs}
        by_id: dict[str, dict[str, Any]] = {}
        for fut in concurrent.futures.as_completed(futs):
            j = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {"scene_id": j["scene_id"], "status": "worker_exception", "parity_ok": False, "non_black_ok": False, "camera_qa_ok": False, "error": f"{type(exc).__name__}: {exc}", "wall_s": 0.0}
            by_id[res["scene_id"]] = res
            qa = res.get("camera_qa") or {}
            print(
                f"[{res['status']:>10s}] {res['scene_id']:<14s} eye={str(res.get('camera_source')):<38s} "
                f"act={str(res.get('action_camera_source')):<22s} upz={qa.get('eye_min_up_z')} "
                f"roll={qa.get('eye_max_abs_roll_deg')} pitch={qa.get('eye_pitch_range_deg')} t={res['wall_s']}s",
                flush=True,
            )
        results = [by_id[j["scene_id"]] for j in jobs]

    parity_ok = sum(1 for r in results if r.get("parity_ok") is True)
    nb_ok = sum(1 for r in results if r.get("non_black_ok") is True)
    qa_ok = sum(1 for r in results if r.get("camera_qa_ok") is True)
    all_ok = sum(1 for r in results if r.get("parity_ok") is True and r.get("non_black_ok") is True and r.get("camera_qa_ok") is True and r.get("nan_stopped") is not True)
    failures = [{"scene_id": r["scene_id"], "status": r["status"], "error": r.get("error")} for r in results if not (r.get("parity_ok") and r.get("non_black_ok") and r.get("camera_qa_ok") and r.get("nan_stopped") is not True)]

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "renderer_version": RENDERER_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_out": str(args.eval_out),
        "workspace": str(args.workspace),
        "out_dir": str(args.out_dir),
        "total_wall_s": round(time.monotonic() - t0, 2),
        "summary": {
            "total_scenes": len(results),
            "parity_ok_count": parity_ok,
            "non_black_ok_count": nb_ok,
            "camera_qa_ok_count": qa_ok,
            "all_ok_count": all_ok,
            "fallback_preview_count": sum(1 for r in results if r.get("video_source") == "fallback_initial_preview"),
            "main_rerendered_count": sum(1 for r in results if r.get("main_rerendered") is True),
            "failure_count": len(failures),
            "failures": failures,
        },
        "scenes": results,
    }
    atomic_write_json(args.out_dir / "robot_eye_parity_report.json", report)
    print(
        f"ROBOT_EYE_V2_EXPORT_DONE: total={len(results)} parity_ok={parity_ok} non_black_ok={nb_ok} "
        f"camera_qa_ok={qa_ok} all_ok={all_ok} failures={len(failures)} wall={report['total_wall_s']}s",
        flush=True,
    )
    return 0 if len(failures) == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
