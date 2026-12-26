"""Generic, zero-hardcoding pre-freeze physics settling & visual-mesh collision hygiene.

Runs STRICTLY BEFORE scene freezing (never during control) to eliminate transient drop-impact
penetration spikes (e.g. a free object initialized 5cm above a support surface) without ever
altering gravity, collider dimensions, masses, or welding objects:
  (a) Visual-mesh collision hygiene: ONLY when a body already owns >= 1 sibling non-visual
      collision geom, sets `contype="0" conaffinity="0"` on any `*_vis` / `*_vis_g` / `*_visual`
      mesh geom under that same body that mistakenly left collision enabled.
  (b) Pre-freeze 2.0s pure-physics gravity settling under native `[0, 0, -9.81]` gravity
      (retaining robot keyframe position servos): bakes ONLY the settled `pos`/`quat` of
      non-robot free bodies back into the candidate XML and syncs all `<keyframe>` `qpos`
      strictly via compiled `MjModel.jnt_qposadr`.
  (c) Invokes `visual_refiner.py --enable-rolling-friction`, freezes a clean self-contained
      `frozen_settled/` bundle (`scene.xml`, `assets/`, `SHA256SUMS`) without touching the
      original `frozen/`, and runs a strict independent 2.0s reload gravity settle check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent

_VIS_NAME_RE = re.compile(r"(_vis_g|_vis|_visual)$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_collision_enabled(geom: ET.Element) -> bool:
    ct = geom.get("contype")
    ca = geom.get("conaffinity")
    if ct == "0" and ca == "0":
        return False
    return True


def _is_visual_only_name(name: str | None) -> bool:
    return bool(name and _VIS_NAME_RE.search(name))


def clean_redundant_visual_collisions(src_xml: Path, dst_xml: Path) -> list[dict[str, str]]:
    """Disable collision on *_vis / *_vis_g mesh geoms ONLY when compiled MuJoCo shows >=1 sibling collision geom."""
    m = mj.MjModel.from_xml_path(str(src_xml))
    tree = ET.parse(src_xml)
    root = tree.getroot()
    cleaned: list[dict[str, str]] = []

    # Build compiled effective collision status per body name -> list of (geom_name, is_mesh, col_enabled)
    body_geoms_compiled: dict[str, list[tuple[str, bool, bool]]] = {}
    for gid in range(m.ngeom):
        bid = int(m.geom_bodyid[gid])
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or ""
        gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or ""
        if not bname or not gname:
            continue
        is_mesh = int(m.geom_type[gid]) == int(mj.mjtGeom.mjGEOM_MESH)
        col_enabled = bool(int(m.geom_contype[gid]) != 0 or int(m.geom_conaffinity[gid]) != 0)
        body_geoms_compiled.setdefault(bname, []).append((gname, is_mesh, col_enabled))

    to_disable: set[tuple[str, str]] = set()
    for bname, glist in body_geoms_compiled.items():
        if len(glist) < 2:
            continue
        has_sibling_collider = any(
            (not _is_visual_only_name(gn)) and col_on for gn, _, col_on in glist
        )
        if not has_sibling_collider:
            continue
        for gn, is_mesh, col_on in glist:
            if _is_visual_only_name(gn) and is_mesh and col_on:
                to_disable.add((bname, gn))

    if to_disable:
        for body in root.findall(".//body"):
            bname = body.get("name") or ""
            for g in body.findall("geom"):
                gname = g.get("name") or ""
                if (bname, gname) in to_disable:
                    g.set("contype", "0")
                    g.set("conaffinity", "0")
                    cleaned.append({"body": bname, "geom": gname})

    tree.write(dst_xml, encoding="utf-8")
    return cleaned


def bake_nonrobot_settled_poses(
    src_xml: Path,
    dst_xml: Path,
    *,
    keyframe: str | None,
    settle_seconds: float = 2.0,
) -> dict[str, Any]:
    """Run pure-physics gravity settling and bake ONLY non-robot free-body settled pos/quat into XML + keyframes."""
    m = mj.MjModel.from_xml_path(str(src_xml))
    d = mj.MjData(m)
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe) if keyframe else -1
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)

    if not np.allclose(m.opt.gravity, [0.0, 0.0, -9.81], atol=1e-3):
        raise RuntimeError(f"Non-standard gravity detected: {m.opt.gravity.tolist()}")

    # Automatically identify robot root bodies from actuators (+ pelvis if present)
    def top_body(bid: int) -> int:
        cur = bid
        while m.body_parentid[cur] != 0:
            cur = int(m.body_parentid[cur])
        return cur

    robot_roots: set[int] = set()
    for a in range(m.nu):
        if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT:
            jid = int(m.actuator_trnid[a, 0])
            robot_roots.add(top_body(int(m.jnt_bodyid[jid])))
    pelvis_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id >= 0:
        robot_roots.add(top_body(pelvis_id))

    nonrobot_free: list[tuple[int, int, int, str, np.ndarray]] = []
    seen_names: set[str] = set()
    for jid in range(m.njnt):
        if m.jnt_type[jid] != mj.mjtJoint.mjJNT_FREE:
            continue
        bid = int(m.jnt_bodyid[jid])
        if top_body(bid) in robot_roots:
            continue
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or ""
        if not bname or bname in seen_names:
            raise RuntimeError(f"Unnamed or duplicate non-robot free body cannot be safely baked: {bname!r}")
        seen_names.add(bname)
        qadr = int(m.jnt_qposadr[jid])
        nonrobot_free.append((jid, bid, qadr, bname, d.qpos[qadr:qadr + 7].copy()))

    steps = int(round(settle_seconds / float(m.opt.timestep)))
    for _ in range(steps):
        mj.mj_step(m, d)
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            raise RuntimeError("NaN/Inf during prefreeze settling")
    mj.mj_forward(m, d)

    settled_by_name: dict[str, tuple[int, list[float], float]] = {}
    shifts: list[dict[str, Any]] = []
    for jid, bid, qadr, bname, q0 in nonrobot_free:
        q1 = d.qpos[qadr:qadr + 7].copy()
        # Normalize quaternion
        qnorm = float(np.linalg.norm(q1[3:7]))
        if qnorm > 1e-8:
            q1[3:7] /= qnorm
        shift_mm = float(np.linalg.norm(q1[:3] - q0[:3]) * 1000.0)
        dz_mm = float((q1[2] - q0[2]) * 1000.0)
        settled_by_name[bname] = (qadr, q1.tolist(), shift_mm)
        shifts.append({
            "body": bname,
            "shift_mm": round(shift_mm, 3),
            "dz_mm": round(dz_mm, 3),
        })

    # Write settled pos/quat into XML <body> attributes and sync all <keyframe><key> qpos
    tree = ET.parse(src_xml)
    root = tree.getroot()
    for body in root.findall(".//body"):
        bname = body.get("name") or ""
        if bname in settled_by_name:
            _, q1_list, _ = settled_by_name[bname]
            body.set("pos", " ".join(f"{v:.6f}" for v in q1_list[:3]))
            body.set("quat", " ".join(f"{v:.6f}" for v in q1_list[3:7]))
            for rot_attr in ("euler", "axisangle", "xyaxes", "zaxis"):
                body.attrib.pop(rot_attr, None)

    # Preserve exact original numeric tokens for untouched robot joints; overwrite only baked free bodies
    for key_el in root.findall("./keyframe/key"):
        qstr = key_el.get("qpos")
        if not qstr:
            continue
        qtokens = qstr.split()
        if len(qtokens) != m.nq:
            continue
        for bname, (qadr, q1_list, _) in settled_by_name.items():
            qtokens[qadr:qadr + 7] = [f"{v:.6f}" for v in q1_list]
        key_el.set("qpos", " ".join(qtokens))

    tree.write(dst_xml, encoding="utf-8")
    return {
        "settle_seconds": settle_seconds,
        "baked_body_count": len(shifts),
        "baked_bodies": shifts,
    }


def strict_reload_settle_check(scene_xml: Path, keyframe: str | None, seconds: float = 2.0) -> dict[str, Any]:
    """Strict independent 2.0s reload check: penetration <= 5mm, pelvis drop < 15mm, zero tip-over, final speed < 0.05."""
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    if keyframe:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
        if kid < 0:
            return {"ok": False, "reason": f"missing_keyframe:{keyframe}"}
        mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)

    gravity_vec = [round(float(x), 4) for x in m.opt.gravity]
    gravity_standard = bool(np.allclose(m.opt.gravity, [0.0, 0.0, -9.81], atol=1e-3))
    gravcomp_nonzero = int(np.count_nonzero(m.body_gravcomp))
    disableflags = int(m.opt.disableflags)

    pelvis_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "pelvis")
    has_pelvis = pelvis_id >= 0
    p_pelvis0 = d.xpos[pelvis_id].copy() if has_pelvis else None

    free_init: list[tuple[int, int, str, np.ndarray, np.ndarray]] = []
    for jid in range(m.njnt):
        if m.jnt_type[jid] != mj.mjtJoint.mjJNT_FREE:
            continue
        bid = int(m.jnt_bodyid[jid])
        if bid == pelvis_id:
            continue
        name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        vadr = int(m.jnt_dofadr[jid])
        free_init.append((bid, vadr, name, d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()))

    steps = max(2, int(math.ceil(seconds / float(m.opt.timestep))))
    max_pen = 0.0
    worst_contact: dict[str, Any] | None = None
    max_pelvis_drop = 0.0
    peak_disp: dict[str, float] = {n: 0.0 for _, _, n, _, _ in free_init}
    peak_tilt: dict[str, float] = {n: 0.0 for _, _, n, _, _ in free_init}

    def _sample_contacts(step_idx: int) -> None:
        nonlocal max_pen, worst_contact
        for ci in range(d.ncon):
            dist = float(d.contact[ci].dist)
            if dist < -max_pen:
                max_pen = -dist
                g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
                worst_contact = {
                    "step": step_idx,
                    "geom1": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g1) or str(g1),
                    "geom2": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g2) or str(g2),
                    "pen_mm": round(max_pen * 1000.0, 3),
                }

    _sample_contacts(0)
    prev_t = float(d.time)
    for step in range(1, steps + 1):
        mj.mj_step(m, d)
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            return {"ok": False, "reason": "nan"}
        if float(d.time) <= prev_t:
            return {"ok": False, "reason": "non_monotonic_time_or_reset"}
        prev_t = float(d.time)
        if has_pelvis and p_pelvis0 is not None:
            drop = float(p_pelvis0[2] - d.xpos[pelvis_id][2])
            if drop > max_pelvis_drop:
                max_pelvis_drop = drop
        _sample_contacts(step)
        for bid, _, name, p0, R0 in free_init:
            disp_mm = float(np.linalg.norm(d.xpos[bid] - p0) * 1000.0)
            if disp_mm > peak_disp[name]:
                peak_disp[name] = disp_mm
            cos_ang = float(np.clip(np.dot(R0[:, 2], d.xmat[bid].reshape(3, 3)[:, 2]), -1.0, 1.0))
            tdeg = float(math.degrees(math.acos(cos_ang)))
            if tdeg > peak_tilt[name]:
                peak_tilt[name] = tdeg

    # Final forward refresh + final-state contact & drop check
    mj.mj_forward(m, d)
    _sample_contacts(steps)
    if has_pelvis and p_pelvis0 is not None:
        max_pelvis_drop = max(max_pelvis_drop, float(p_pelvis0[2] - d.xpos[pelvis_id][2]))
    warnings_total = int(d.warning.number.sum())
    max_pen_mm = round(max_pen * 1000.0, 3)

    pelvis_sink_mm: float | None = None
    pelvis_max_drop_mm: float | None = None
    pelvis_xy_drift_mm: float | None = None
    pelvis_ok = True
    if has_pelvis and p_pelvis0 is not None:
        p1 = d.xpos[pelvis_id].copy()
        pelvis_sink_mm = round(float(p_pelvis0[2] - p1[2]) * 1000.0, 3)
        pelvis_max_drop_mm = round(max_pelvis_drop * 1000.0, 3)
        pelvis_xy_drift_mm = round(float(np.linalg.norm(p1[:2] - p_pelvis0[:2])) * 1000.0, 3)
        pelvis_ok = bool(abs(pelvis_sink_mm) < 15.0 and pelvis_max_drop_mm < 15.0 and pelvis_xy_drift_mm < 50.0)

    free_stats: list[dict[str, Any]] = []
    max_disp_mm = 0.0
    max_tilt_deg = 0.0
    max_final_speed = 0.0
    for bid, vadr, name, p0, R0 in free_init:
        p1 = d.xpos[bid]
        R1 = d.xmat[bid].reshape(3, 3)
        disp_mm = float(np.linalg.norm(p1 - p0) * 1000.0)
        cos_ang = float(np.clip(np.dot(R0[:, 2], R1[:, 2]), -1.0, 1.0))
        tdeg = float(math.degrees(math.acos(cos_ang)))
        spd = float(np.linalg.norm(d.qvel[vadr:vadr + 3]))
        pdisp = max(disp_mm, peak_disp[name])
        ptilt = max(tdeg, peak_tilt[name])
        max_disp_mm = max(max_disp_mm, pdisp)
        max_tilt_deg = max(max_tilt_deg, ptilt)
        max_final_speed = max(max_final_speed, spd)
        free_stats.append({
            "name": name,
            "disp_mm": round(disp_mm, 3),
            "peak_disp_mm": round(pdisp, 3),
            "tilt_deg": round(tdeg, 3),
            "peak_tilt_deg": round(ptilt, 3),
            "final_speed_mps": round(spd, 4),
        })

    ok = bool(
        gravity_standard
        and gravcomp_nonzero == 0
        and disableflags == 0
        and warnings_total == 0
        and float(d.time) >= seconds - 1e-4
        and max_pen_mm <= 5.0
        and pelvis_ok
        and max_disp_mm < 25.0
        and max_tilt_deg <= 10.0
        and max_final_speed < 0.05
    )
    return {
        "ok": ok,
        "gravity": gravity_vec,
        "gravity_standard": gravity_standard,
        "gravcomp_nonzero": gravcomp_nonzero,
        "disableflags": disableflags,
        "warnings": warnings_total,
        "sim_time_s": round(float(d.time), 4),
        "max_penetration_mm": max_pen_mm,
        "worst_contact": worst_contact,
        "pelvis_sink_mm": pelvis_sink_mm,
        "pelvis_max_drop_mm": pelvis_max_drop_mm,
        "pelvis_xy_drift_mm": pelvis_xy_drift_mm,
        "max_free_body_disp_mm": round(max_disp_mm, 3),
        "max_free_body_tilt_deg": round(max_tilt_deg, 3),
        "max_free_body_final_speed_mps": round(max_final_speed, 4),
        "free_bodies": free_stats,
    }


def freeze_settled_bundle(src_xml: Path, assets_src: Path, frozen_dir: Path) -> dict[str, Any]:
    if frozen_dir.exists():
        shutil.rmtree(frozen_dir)
    frozen_dir.mkdir(parents=True, exist_ok=True)
    dst_xml = frozen_dir / "scene.xml"
    shutil.copy2(src_xml, dst_xml)
    shutil.copytree(assets_src, frozen_dir / "assets", symlinks=False)

    lines: list[str] = []
    for p in sorted(frozen_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            rel = p.relative_to(frozen_dir).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    sums = frozen_dir / "SHA256SUMS"
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "frozen_dir": str(frozen_dir),
        "scene_xml": str(dst_xml),
        "scene_sha256": sha256_file(dst_xml),
        "sha256sums": str(sums),
        "manifest_sha256": sha256_file(sums),
        "file_count": len(lines),
    }


def run_prefreeze_settle(
    run_dir: Path,
    *,
    settle_seconds: float = 2.0,
    enable_rolling_friction: bool = False,
) -> dict[str, Any]:
    rep_path = run_dir / "build_report.json"
    if not rep_path.is_file():
        raise FileNotFoundError(f"Missing build_report.json in {run_dir}")
    build_rep = json.loads(rep_path.read_text(encoding="utf-8"))

    src_xml = Path(build_rep["frozen"]["scene_xml"])
    real_video = Path(build_rep["input_video"])
    kf = build_rep.get("keyframe") or "stand"

    work_dir = run_dir / "prefreeze_settle_work"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_xml.parent / "assets", work_dir / "assets", symlinks=False)

    # (a) Sibling-aware visual-mesh collision cleanup
    step_a_xml = work_dir / "step_a_clean.xml"
    cleaned_vis = clean_redundant_visual_collisions(src_xml, step_a_xml)

    # (b) Pre-freeze 2.0s gravity settling & non-robot pose baking
    step_b_xml = work_dir / "step_b_settled.xml"
    bake_info = bake_nonrobot_settled_poses(
        step_a_xml,
        step_b_xml,
        keyframe=kf,
        settle_seconds=settle_seconds,
    )

    # (c) Visual refiner (with --enable-rolling-friction)
    refine_dir = work_dir / "refine_work"
    env = dict(os.environ)
    env["MUJOCO_GL"] = "osmesa"
    env["PYOPENGL_PLATFORM"] = "osmesa"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    cmd = [
        sys.executable,
        str(HERE / "visual_refiner.py"),
        str(step_b_xml),
        str(real_video),
        str(refine_dir),
        "--keyframe",
        kf,
    ]
    if enable_rolling_friction:
        cmd.append("--enable-rolling-friction")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"visual_refiner failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")
    refine_rep = json.loads((refine_dir / "refine_report.json").read_text(encoding="utf-8"))
    chosen_xml = Path(refine_rep["candidate_xml"]) if refine_rep.get("accepted") else step_b_xml

    # Freeze into frozen_settled/ (never touching original frozen/)
    frozen_info = freeze_settled_bundle(chosen_xml, work_dir / "assets", run_dir / "frozen_settled")

    # Strict independent 2.0s reload gravity settle check on frozen_settled/scene.xml
    verify_rep = strict_reload_settle_check(Path(frozen_info["scene_xml"]), kf, seconds=2.0)

    out_rep: dict[str, Any] = {
        "run_dir": str(run_dir),
        "input_video": str(real_video),
        "keyframe": kf,
        "enable_rolling_friction": enable_rolling_friction,
        "cleaned_visual_collisions": cleaned_vis,
        "prefreeze_bake": bake_info,
        "visual_refiner": {
            "accepted": refine_rep.get("accepted"),
            "before": refine_rep.get("before"),
            "after": refine_rep.get("after"),
            "selected_label": refine_rep.get("selected_label"),
        },
        "selected_xml_source": "visual_refiner_candidate" if refine_rep.get("accepted") else "prefreeze_settled_base",
        "frozen_settled": frozen_info,
        "reload_settle_2s": verify_rep,
        "overall_passed": bool(verify_rep.get("ok", False)),
    }
    (run_dir / "prefreeze_settle_report.json").write_text(
        json.dumps(out_rep, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path, help="from_scratch_builder run directory")
    ap.add_argument("--settle-seconds", type=float, default=2.0)
    ap.add_argument("--enable-rolling-friction", action="store_true", default=False)
    ap.add_argument("--no-rolling-friction", action="store_true", help="Deprecated no-op (rolling friction is off by default)")
    args = ap.parse_args()

    rep = run_prefreeze_settle(
        args.run_dir,
        settle_seconds=args.settle_seconds,
        enable_rolling_friction=bool(args.enable_rolling_friction and not args.no_rolling_friction),
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep.get("overall_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
