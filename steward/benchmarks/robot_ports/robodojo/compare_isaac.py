"""Record a dual-X5 stack_blocks trajectory on each host and compare raw observations.

Use separate processes and fresh output directories. Both consume the same
check_dynamics.py NPZ actions. Images use optical camera-to-world poses and
axial depth in mm (zero is invalid). At each action's last substep the 18
contact pairs cover blocks against one another, the table and four fingertips.
Strict equality covers the sampled steps only. A manifest records runtime
checks. Its hashes detect file changes but do not authenticate the recorder.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
from unittest.mock import patch
from zipfile import BadZipFile

import numpy as np


TASK = "stack_blocks"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
JOINTS = [f"{side}_joint{i}" for side in "LR" for i in range(1, 9)]
BLOCKS = [f"block_{i}" for i in range(3)]
SUPPORTS = ["table", "L_link7", "L_link8", "R_link7", "R_link8"]
PAIRS = [tuple(sorted((a, b))) for i, a in enumerate(BLOCKS) for b in BLOCKS[i+1:] + SUPPORTS]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_actions(rows):
    if (rows.ndim != 2 or rows.shape[1] != 14 or not 1 <= len(rows) <= 550
            or rows.dtype.kind not in "fiu" or not np.isfinite(rows).all()
            or np.any((rows[:, [6, 13]] < 0) | (rows[:, [6, 13]] > 1))):
        raise ValueError("Expected 1–550 finite dual X5 actions with normalized grippers")
    return rows.astype(float)


def sampled(steps, every):
    if type(every) is not int or every < 1:
        raise ValueError("Image interval must be positive")
    return [*range(0, steps, every), steps]


def gpu_driver(source, seed, path, out):
    import isaac

    configure = isaac.configuration

    def gpu_config(*args):
        # RoboDojo defaults to CPU physics even on an RTX workstation.
        cfg = configure(*args)
        cfg.sim.device = "cuda:0"
        cfg.sim.use_fabric = True
        return cfg

    with patch.object(isaac, "configuration", gpu_config):
        return isaac.Isaac(source, TASK, seed, path, out)


class GpuProbe:
    """Read the active Isaac Lab scene after reset, before each subsequent action."""

    def __init__(self, backend):
        from env.scene_manager.contact_monitor import create_contact_view

        self.env = env = backend.env
        self.start = env.sim.unwrapped._sim_step_counter
        self.evidence()
        scene = env.scene_manager
        layout = scene.layout_manager
        self.objects = [layout.get_scene_object(env_idx=0, inst_name=layout.get_instance_name(env_idx=0, label=k))
                        for k in BLOCKS]
        paths = {k: obj.usd_prim_path for k, obj in zip(BLOCKS, self.objects, strict=True)}
        paths["table"] = scene._tables[0]._prim_path
        for robot in env.robot_manager.robot_list:
            if robot.type == "target":
                side = {"left_arm": "L", "right_arm": "R"}[robot.arm_name]
                name = robot.SceneCfg.prim_path.rsplit("/", 1)[-1]
                for i in (7, 8):
                    paths[f"{side}_link{i}"] = f"{scene.env_roots[0]}/{name}/link{i}"
        if not all(env.stage.GetPrimAtPath(path).IsValid() for path in paths.values()):
            raise ValueError("Missing contact prim in the live Isaac scene")
        # Always use a dynamic block as the sensor, even for a static table.
        self.views = {}
        for pair in PAIRS:
            a, b = pair if pair[0] in BLOCKS else pair[::-1]
            self.views[pair] = create_contact_view(paths[a], paths[b], f"probe_{a}_{b}")

    def evidence(self):
        import torch
        from env.camera_manager.capture.render_sync import zero_delay_active

        env = self.env
        ctx = env.physics_context
        cameras = env.capture_manager
        if (not ctx.is_gpu_dynamics_enabled() or str(ctx.device) != "cuda:0"
                or not env.sim.scene.env_origins.is_cuda or abs(env.sim.physics_dt - .004) > 1e-9
                or not zero_delay_active() or len(cameras.tiled_render_products) != 3
                or any(product is None for product in cameras.tiled_render_products)
                or any(not cameras._output_buffers[i][name].device.is_cuda
                       for i in range(3) for name in ("rgb", "distance_to_image_plane"))):
            raise RuntimeError("Expected GPU PhysX and three synchronized native CUDA RGB-D render products")
        return dict(physics_device=str(ctx.device), gpu_dynamics=True, gpu=torch.cuda.get_device_name(0),
                    renderer="isaac-rtx", render_products=3, physics_steps=env.sim.unwrapped._sim_step_counter-self.start)

    def camera(self, name):
        # GPU PhysX does not update USD. Read the actual tiled Camera from Fabric after render.
        import usdrt
        from isaacsim.core.utils.stage import get_current_stage

        cameras = self.env.capture_manager
        path = cameras.camera_prim_paths[0][cameras.camera_names[0].index(name)]
        stage = get_current_stage(fabric=True)
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise ValueError(f"Missing Fabric camera {path}")
        hierarchy = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(
            stage.GetFabricId(), stage.GetStageIdAsStageId()
        )
        hierarchy.update_world_xforms()
        # Gf matrices use row vectors. The optical camera points along +Z with +Y down.
        world = hierarchy.get_world_xform(usdrt.Sdf.Path(path))
        pose = np.asarray(world, dtype=float).T @ np.diag([1, -1, -1, 1])
        check_poses(pose, ())
        return pose

    def blocks(self):
        from env.scene_manager.contact_monitor import quat_wxyz_to_matrix, to_numpy

        frames = []
        for obj in self.objects:
            xyz, quat = map(to_numpy, obj.get_local_pose())
            if not np.isclose(np.linalg.norm(quat), 1., atol=1e-4):
                raise ValueError("Invalid Isaac block quaternion")
            pose = np.eye(4)
            pose[:3, 3] = xyz
            pose[:3, :3] = quat_wxyz_to_matrix(quat)
            frames.append(pose)
        return frames

    def contacts(self):
        from env.scene_manager.contact_monitor import to_numpy

        active = set()
        for pair, view in self.views.items():
            # dt=1 returns impulses. Use the final-substep threshold in x5_dynamics.asc.
            impulse = to_numpy(view.get_contact_force_matrix(dt=1.))
            if impulse.size == 0 or impulse.shape[-1:] != (3,) or not np.isfinite(impulse).all():
                raise ValueError(f"Missing contact impulses for {pair}")
            if np.any(np.linalg.norm(impulse, axis=-1) > 1.e-7):
                active.add(pair)
        return active


def validate_evidence(kind, evidence, steps, frames):
    if type(evidence["physics_steps"]) is not int or evidence["physics_steps"] != steps * 10:
        raise ValueError("Expected ten 4 ms physics substeps per 25 Hz action")
    if kind == "isaac":
        if (evidence["physics_device"] != "cuda:0" or evidence["gpu_dynamics"] is not True
                or evidence["renderer"] != "isaac-rtx" or evidence["render_products"] != 3
                or not isinstance(evidence["gpu"], str) or not evidence["gpu"].strip()):
            raise ValueError("Missing native GPU evidence")
    else:
        view = evidence["view"]
        if (evidence["physics_device"] != "npu:0" or evidence["render_device"] != "npu:0"
                or evidence["solver"] != "ascendc-x5-impulses"
                or not re.fullmatch("[0-9a-f]{64}", evidence["kernel_sha256"])
                or view["device"] != "npu:0" or view["raster"] != "ascendc-t2"
                or type(evidence["render_frames"]) is not int or view["frames"] != evidence["render_frames"]
                or evidence["render_frames"] != 3 * frames):
            raise ValueError("Expected both NPU physics and NPU rendering for the entire capture")


def record(backend, specs, actions, every, out, gpu):
    from check_dynamics import action_dict

    images = sampled(len(actions), every)
    files, joints, blocks, contacts = {}, [], [], []
    for step in range(len(actions)+1):
        if step:
            if backend.done:
                raise RuntimeError(f"Episode ended before action {step}")
            backend.step(action_dict(actions[step-1].copy()))
            pairs = gpu.contacts() if gpu else {tuple(sorted(p)) for p in backend.contacts()}
            contacts.append([pair in pairs for pair in PAIRS])
        if backend.steps != step:
            raise RuntimeError("Backend skipped or repeated an action")
        q = backend.state()
        joints.append([q[name] for name in JOINTS])
        poses = gpu.blocks() if gpu else [backend.engine.frames[k] for k in BLOCKS]
        blocks.append(np.array(poses, dtype=float, copy=True))
        if step in images:
            data = {}
            for name in CAMERAS:
                spec = specs[name]
                rgb, depth = backend.capture(name, spec)
                k = backend.views[name]["intrinsic_matrix"] if gpu else spec["K"]
                data[name+"_K"] = np.asarray(k, dtype=float)
                data[name+"_pose"] = np.asarray((gpu or backend).camera(name), dtype=float)
                data[name+"_rgb"] = rgb.copy()
                data[name+"_mm"] = depth.copy()
            path = out/f"frame_{step:04d}.npz"
            np.savez_compressed(path, **data)
            files[path.name] = sha(path)
    trace = out/"trace.npz"
    np.savez(trace, actions=actions, joints=np.asarray(joints, dtype=float), blocks=blocks, contacts=contacts)
    files[trace.name] = sha(trace)
    evidence = gpu.evidence() if gpu else backend.evidence()
    kind = "isaac" if gpu else "isaac-npu"
    validate_evidence(kind, evidence, len(actions), len(images))
    return dict(backend=kind, evidence=evidence, files=files, done=bool(backend.done), success=bool(backend.success))


def capture(args):
    from port import Rig, camera_specs, layout_file

    assets = args.assets.resolve(strict=True)
    path = layout_file(assets, TASK, args.seed, args.layout)
    profile = Rig("robodojo-arx-x5").profile
    with np.load(args.actions, allow_pickle=False) as data:
        actions = validate_actions(data["actions"])
    if args.steps is not None:
        if not 1 <= args.steps <= len(actions):
            raise ValueError("Requested prefix is outside the action file")
        actions = actions[:args.steps]
    sampled(len(actions), args.every)
    scene = dict(task=TASK, seed=args.seed, layout=args.layout, layout_sha256=sha(path),
                 steps=len(actions), every=args.every, cameras=list(CAMERAS), pairs=[list(p) for p in PAIRS])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    native = args.backend == "isaac"
    if native:
        backend = gpu_driver(args.source, args.seed, path, out)
    else:
        from isaac_npu import IsaacNpu
        backend = IsaacNpu(profile, assets, TASK, path, device=args.device)
    manifest = out/"manifest.json"
    try:
        result = record(backend, camera_specs(profile), actions, args.every, out, GpuProbe(backend) if native else None)
        # Isaac Sim 5.1 defaults to fastShutdown. close() can terminate this process.
        manifest.write_text(json.dumps(dict(scene=scene, **result), indent=2, allow_nan=False)+"\n")
    finally:
        try:
            backend.close()
        except BaseException:
            manifest.unlink(missing_ok=True)
            raise


def read_arrays(directory, manifest, name):
    path = directory/name
    if sha(path) != manifest["files"][name]:
        raise ValueError(f"Changed or incomplete capture {path}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def check_array(a, dtype, shape):
    if a.dtype != dtype or a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {shape} values of type {dtype}")


def check_poses(a, prefix):
    check_array(a, float, (*prefix, 4, 4))
    r = a[..., :3, :3]
    if (not np.allclose(a[..., 3, :], [0, 0, 0, 1]) or not np.allclose(np.linalg.det(r), 1., atol=1e-4)
            or not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-4)):
        raise ValueError("Invalid rigid transform")


def pose_errors(a, b):
    delta = a-b
    xyz = np.linalg.norm(delta[..., :3, 3], axis=-1)
    chord = np.linalg.norm(delta[..., :3, :3], axis=(-1, -2)) / np.sqrt(8.)
    return dict(position_mm=float(1000*xyz.max()), angle_deg=float(np.degrees(2*np.arcsin(np.minimum(1., chord))).max()))


def frame_errors(ref, test, name):
    def camera(data):
        k, pose, rgb, depth = (data[name+key] for key in ("_K", "_pose", "_rgb", "_mm"))
        check_array(k, float, (3, 3))
        check_poses(pose, ())
        check_array(rgb, np.uint8, (480, 640, 3))
        check_array(depth, np.uint16, (480, 640))
        if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.array_equal(k[2], [0, 0, 1]) or rgb.min() == rgb.max():
            raise ValueError(f"Invalid intrinsics or blank RGB image for {name}")
        return k, pose, rgb, depth

    k, pose, rgb, depth = camera(ref)
    k2, pose2, rgb2, depth2 = camera(test)
    overlap = (depth > 0) & (depth2 > 0)
    if not overlap.any():
        raise ValueError(f"No common valid depth for {name}")
    color = np.abs(rgb.astype(np.int16) - rgb2)
    distance = np.abs(depth[overlap].astype(int) - depth2[overlap])
    return dict(**pose_errors(pose, pose2), intrinsics_px=float(np.abs(k-k2).max()),
                rgb_mae=float(color.mean()), rgb_max=int(color.max()),
                depth_mae_mm=float(distance.mean()), depth_max_mm=int(distance.max()),
                depth_mask_mismatch=int(np.count_nonzero((depth > 0) != (depth2 > 0))))


def compare(gpu, npu):
    manifests, traces = [], []
    for path, kind in ((gpu, "isaac"), (npu, "isaac-npu")):
        m = json.loads((path/"manifest.json").read_bytes())
        scene = m["scene"]
        if (m["backend"] != kind or scene["task"] != TASK or scene["cameras"] != list(CAMERAS)
                or scene["pairs"] != [list(p) for p in PAIRS] or not re.fullmatch("[0-9a-f]{64}", scene["layout_sha256"])
                or any(type(scene[k]) is not int or scene[k] < 0 for k in ("seed", "layout", "steps"))
                or any(type(m[k]) is not bool for k in ("success", "done"))):
            raise ValueError(f"Invalid {kind} capture")
        trace = read_arrays(path, m, "trace.npz")
        n = len(validate_actions(trace["actions"]))
        if n != scene["steps"]:
            raise ValueError("Truncated action sequence")
        images = sampled(n, scene["every"])
        validate_evidence(kind, m["evidence"], n, len(images))
        check_array(trace["joints"], float, (n+1, 16))
        check_poses(trace["blocks"], (n+1, 3))
        check_array(trace["contacts"], bool, (n, len(PAIRS)))
        if kind == "isaac" and not trace["contacts"].any():
            raise ValueError("No active GPU contacts recorded for the stacking scene")
        traces.append(trace)
        manifests.append(m)
    ref, test = traces
    a, b = manifests
    if a["scene"] != b["scene"] or not np.array_equal(ref["actions"], test["actions"]):
        raise ValueError("Different layouts, sampling schedules or actions")
    q = np.abs(ref["joints"] - test["joints"]).reshape(n+1, 2, 8)
    mismatch = np.any(ref["contacts"] != test["contacts"], axis=1)
    metrics = dict(arm_rad=float(q[:, :, :6].max()), finger_mm=float(1000*q[:, :, 6:].max()),
                   blocks=pose_errors(ref["blocks"], test["blocks"]),
                   reset=dict(arm_rad=float(q[0, :, :6].max()), finger_mm=float(1000*q[0, :, 6:].max()),
                              blocks=pose_errors(ref["blocks"][0], test["blocks"][0])),
                   contact_mismatch_steps=(np.flatnonzero(mismatch)+1).tolist(),
                   terminal_equal=all(a[k] == b[k] for k in ("done", "success")))
    equal = metrics["terminal_equal"] and all(np.array_equal(ref[k], test[k]) for k in ("joints", "blocks", "contacts"))
    frames = []
    for step in images:
        name = f"frame_{step:04d}.npz"
        x, y = read_arrays(gpu, a, name), read_arrays(npu, b, name)
        frames.append(dict(step=step, cameras={c: frame_errors(x, y, c) for c in CAMERAS}))
        equal = equal and x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x)
    return dict(valid=True, sampled_exact_equal=equal, scene=scene, physics=metrics, frames=frames,
                evidence={m["backend"]: m["evidence"] for m in manifests})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("capture")
    run.add_argument("--backend", choices=["isaac", "isaac-npu"], required=True)
    run.add_argument("--assets", type=Path, required=True)
    run.add_argument("--source", type=Path)
    run.add_argument("--actions", type=Path, required=True)
    run.add_argument("--steps", type=int, help="Use this many actions from the start")
    run.add_argument("--every", type=int, default=1, help="Image stride, always including reset and final")
    run.add_argument("--device", type=int, choices=[0], default=0, help="Logical device after visibility selection")
    for flag in ("seed", "layout"):
        run.add_argument("--"+flag, type=int, default=0)
    test = sub.add_parser("compare")
    for flag in ("gpu", "npu"):
        test.add_argument("--"+flag, type=Path, required=True)
    for command in (run, test):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "capture":
        if args.backend == "isaac" and not args.source:
            parser.error("Native capture requires --source and uses logical CUDA device 0")
        capture(args)
        return 0
    try:
        report = compare(args.gpu, args.npu)
    except (KeyError, ValueError, TypeError, OSError, BadZipFile, EOFError) as error:
        report = dict(valid=False, sampled_exact_equal=False, error=str(error))
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return 2 if not report["valid"] else int(not report["sampled_exact_equal"])


if __name__ == "__main__":
    raise SystemExit(main())
