#!/usr/bin/env python3
"""Unified CLI for Steward Real2Sim v6 (Stages 0-6: Inspect, Upgrade, Teach, Verify, Run E2E, Preflight)."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path


def _prepare_headless_gl() -> None:
    """Configure headless OSMesa rendering before the first MuJoCo import on Linux."""
    if sys.platform == "linux" and not os.environ.get("MUJOCO_GL"):
        for candidate in (
            "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
            "/usr/lib/aarch64-linux-gnu/libstdc++.so.6",
        ):
            if os.path.isfile(candidate):
                try:
                    ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break
        os.environ["MUJOCO_GL"] = "osmesa"


_prepare_headless_gl()

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402

from real2sim.control.embodiment_ik import detect_embodiment, load_embodiment_controller
from real2sim.pipeline.run_e2e import (
    resolve_support_dir,
    run_e2e_from_scene,
    run_e2e_from_video,
    run_stage3_upgrades,
    run_stage6_verify,
)
from real2sim.scene.embodiment_and_feasibility import inspect_scene_feasibility


def cmd_inspect(scene_xml: Path, keyframe: str | None) -> int:
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    spec = detect_embodiment(m)
    ctrl = load_embodiment_controller(m, d, keyframe=keyframe)
    feas = inspect_scene_feasibility(scene_xml, keyframe=keyframe, settle_s=0.5)
    chains_summary = {}
    for cname, ch in ctrl.spec.chains.items():
        chains_summary[cname] = {
            "dof": len(ch.joint_ids),
            "tcp_site_id": ch.tcp_site_id,
            "ee_body": mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, ch.ee_body_id),
            "gripper_acts": len(ch.gripper_act_ids),
            "gripper_open": np.round(ch.gripper_open_ctrl, 3).tolist(),
            "gripper_close": np.round(ch.gripper_close_ctrl, 3).tolist(),
        }
    out = {
        "scene_xml": str(scene_xml),
        "embodiment": spec.family.value,
        "controller_class": type(ctrl).__name__,
        "default_keyframe": spec.default_keyframe,
        "conveyor_actuators": len(spec.conveyor_act_ids),
        "chains": chains_summary,
        "feasible_for_teacher": feas.feasible_for_teacher,
        "block_reasons": feas.block_reasons,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="real2sim", description="Steward Unified Real2Sim v6 CLI (Stages 0-6)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect robot embodiment, IK chains, conveyor actuators, and feasibility")
    p_ins.add_argument("scene_xml", type=Path)
    p_ins.add_argument("--keyframe", default=None)

    p_upg = sub.add_parser("upgrade", help="Run Stage-3 deterministic scene upgrades (Dex1 swap, auto conveyor rollers, brightener)")
    p_upg.add_argument("src_scene_dir", type=Path)
    p_upg.add_argument("dst_scene_dir", type=Path)
    p_upg.add_argument("--swap-dex1", action="store_true")
    p_upg.add_argument("--dex1-origin", type=Path, default=None, help="Official Unitree G1 Dex1 URDF/STL directory (defaults to REAL2SIM_DEX1_ORIGIN)")
    p_upg.add_argument("--no-conveyor", action="store_true")
    p_upg.add_argument("--no-brighten", action="store_true")
    p_upg.add_argument("--keyframe", default=None)

    p_ver = sub.add_parser("verify", help="Run unmodified frozen isolated_verify.py (+ optional 3-view robot_eye)")
    p_ver.add_argument("scene_xml", type=Path)
    p_ver.add_argument("ctrl_npz", type=Path)
    p_ver.add_argument("out_dir", type=Path)
    p_ver.add_argument("--vision-json", type=Path, default=None)
    p_ver.add_argument("--keyframe", default=None)
    p_ver.add_argument("--settle-seconds", type=float, default=3.0)
    p_ver.add_argument("--no-render", action="store_true")
    p_ver.add_argument("--robot-eye", action="store_true")

    p_run = sub.add_parser("run", help="Run end-to-end Real2Sim v6 pipeline from raw video or existing scene dir")
    grp = p_run.add_mutually_exclusive_group(required=True)
    grp.add_argument("--from-video", type=Path, help="Raw input video (.mp4) -> Stages 0-6")
    grp.add_argument("--from-scene", type=Path, help="Existing Stage-1 scene directory -> Stages 3-6")
    p_run.add_argument("out_dir", type=Path)
    p_run.add_argument("--scene-id", default="scene_e2e")
    p_run.add_argument("--keyframe", default=None)
    p_run.add_argument("--swap-dex1", action="store_true")
    p_run.add_argument("--dex1-origin", type=Path, default=None, help="Official Unitree G1 Dex1 URDF/STL directory (defaults to REAL2SIM_DEX1_ORIGIN)")
    p_run.add_argument("--no-conveyor", action="store_true")
    p_run.add_argument("--no-brighten", action="store_true")
    p_run.add_argument("--run-stage2-refine", action="store_true")
    p_run.add_argument("--run-teacher", action="store_true")
    p_run.add_argument("--render-3view", action="store_true")
    p_run.add_argument("--max-duration", type=float, default=28.0)

    p_pre = sub.add_parser("preflight", help="Check NPU perception services (SAM3 + Foundation 7450)")
    p_pre.add_argument("mode", nargs="?", default="existing", choices=("existing", "assets", "foundation", "sam3"))

    p_lite = sub.add_parser("serve-lite", help="Serve a Real2Sim MuJoCo scene over the Steward Universal Lite HTTP RobotPort")
    p_lite.add_argument("--scene-xml", type=Path, required=True)
    p_lite.add_argument("--out", type=Path, required=True)
    p_lite.add_argument("--host", default="127.0.0.1")
    p_lite.add_argument("--port", type=int, default=0)
    p_lite.add_argument("--group", default="auto", choices=("auto", "robocasa", "libero", "robotwin"))
    p_lite.add_argument("--vision-json", type=Path, default=None)
    p_lite.add_argument("--instruction", default="")
    p_lite.add_argument("--horizon-steps", type=int, default=8000)
    p_lite.add_argument("--write-profile-dir", type=Path, default=None)
    p_lite.add_argument("--slug", default=None)

    args = ap.parse_args()
    if args.cmd == "inspect":
        return cmd_inspect(args.scene_xml, args.keyframe)
    if args.cmd == "upgrade":
        res = run_stage3_upgrades(
            args.src_scene_dir,
            args.dst_scene_dir,
            swap_dex1=args.swap_dex1,
            dex1_origin=args.dex1_origin,
            auto_conveyor=not args.no_conveyor,
            brighten=not args.no_brighten,
            keyframe=args.keyframe,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        bright_ok = (not res.get("brightened")) or bool(
            (res.get("bright_report") or {}).get("physics_check", {}).get("bit_exact")
        )
        return 0 if (Path(res["scene_xml"]).is_file() and bright_ok) else 2
    if args.cmd == "verify":
        res = run_stage6_verify(
            args.scene_xml,
            args.ctrl_npz,
            args.out_dir,
            vision_json=args.vision_json,
            keyframe=args.keyframe,
            settle_seconds=args.settle_seconds,
            render=not args.no_render,
            render_robot_eye=args.robot_eye,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        eye_ok = (not (args.robot_eye and not args.no_render)) or bool((res.get("robot_eye") or {}).get("ok"))
        return 0 if (res.get("strict_rsi_gate_pass") and eye_ok) else 2
    if args.cmd == "run":
        if args.from_video is not None:
            res = run_e2e_from_video(
                args.from_video,
                args.out_dir,
                keyframe=args.keyframe,
                max_duration_s=args.max_duration,
                run_stage2_refine=args.run_stage2_refine,
                run_teacher=args.run_teacher,
                swap_dex1=args.swap_dex1,
                dex1_origin=args.dex1_origin,
                auto_conveyor=not args.no_conveyor,
                brighten=not args.no_brighten,
                render_3view=args.render_3view,
            )
        else:
            res = run_e2e_from_scene(
                args.scene_id,
                args.from_scene,
                args.out_dir,
                keyframe=args.keyframe,
                swap_dex1=args.swap_dex1,
                dex1_origin=args.dex1_origin,
                auto_conveyor=not args.no_conveyor,
                brighten=not args.no_brighten,
                run_teacher=args.run_teacher,
                max_duration_s=args.max_duration,
                render_3view=args.render_3view,
            )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("overall_ok") else 2
    if args.cmd == "preflight":
        pre = resolve_support_dir("services") / "preflight.py"
        return subprocess.run([sys.executable, "-B", str(pre), args.mode], check=False).returncode
    if args.cmd == "serve-lite":
        from real2sim.control.universal_lite_bridge import main as bridge_main
        argv = [
            "--scene-xml", str(args.scene_xml),
            "--out", str(args.out),
            "--host", str(args.host),
            "--port", str(args.port),
            "--group", str(args.group),
            "--horizon-steps", str(args.horizon_steps),
        ]
        if args.vision_json is not None:
            argv.extend(["--vision-json", str(args.vision_json)])
        if args.instruction:
            argv.extend(["--instruction", str(args.instruction)])
        if args.write_profile_dir is not None:
            argv.extend(["--write-profile-dir", str(args.write_profile_dir)])
        if args.slug:
            argv.extend(["--slug", str(args.slug)])
        return int(bridge_main(argv) or 0)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
