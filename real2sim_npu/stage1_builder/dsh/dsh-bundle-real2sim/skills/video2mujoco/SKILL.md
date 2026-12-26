---
name: video2mujoco
description: Real2Scene 2.0 NPU-Native Protocol on Ascend NPU (4x Ascend 910B3: Hunyuan3D-2.1, Depth-Anything-V2-Metric, SigLIP-SO400M, SAM3) with Pure-3D Zero-Raw-Background, 3-Pass Completeness Inventory, Hollow-Container Drop-Ball Gate, Plausible Physics, and 0-Obstacle-Collision Manipulation.
---

# Real2Scene 2.0 Protocol (Original @deepseek-ai/dsh + 4x Ascend 910B3)

Follow these STRICT rules (no cheating, no 2D-atlas shortcuts, no sealed hollow containers):

## Hard Rule 1 · PURE 3D FOREGROUND & ROOM (NO RAW-PHOTO BACKGROUND CHEATING, NO 2D PROP FLATTENING)
- EVERY visible tabletop object/product (coffee machine, power strip, tray, lid, glass, cups, bottles, plates, spoons, blocks, tools) MUST be an independent 3D body with true 3D collision geometry!
- NEVER bake foreground props into a 2D desk/wall texture!
- NEVER paste raw video room photos containing people, tripods, or background clutter as a backdrop billboard — build a clean pure-3D room/wall/window/tabletop with PBR materials so the scene is 100% valid from EVERY angle (including wrist cameras)!

## Hard Rule 2 · 4-NPU FOUNDATION PIPELINE
1. `real2sim_extract_frames`: extract 6 keyframes (skip any black title card!).
2. `real2sim_depth_pointcloud` (NPU 1 · Depth-Anything-V2-Metric): get metric depth, tabletop plane normal/height, camera pitch, and metric 3D sizes/positions for object boxes.
3. `real2sim_discover_all_objects` (NPU 3 · SAM3): run a **3-Pass Completeness Inventory**:
   - Pass 1 (Global): main objects, containers, tabletop, robot.
   - Pass 2 (Accessories): transparent boxes/lids/glasses, cables, small tools, sponges, coasters, handles, switches.
   - Pass 3 (Verification): visually cross-check frame 0 — if ANY visible product is missing, add it!
4. `real2sim_detect_embodiment` + `real2sim_classify_object` (NPU 2 · SigLIP-SO400M): accurately identify the robot (`franka_panda`, `agilex_piper_dual`, or `so_arm101`) and active arm.
5. **High-Detail 3D Assets**:
   - Irregular/hero real products (coffee machine, mustard bottle, faucet, spoon, knife, complex tools): call `real2sim_hunyuan3d_generate` (NPU 0 · Tencent Hunyuan3D-2.1) for a high-detail 360-degree watertight 3D mesh, then decompose collision with `coacd` (NEVER single convex hull on concave parts!).
   - Hollow containers (cups, mugs, bowls, plates, trays, boxes, sinks, tape rings): MUST use **multi-part convex wall segments + flat bottom disk** (`contype="1" conaffinity="1"`) with the visual mesh set to `contype="0" conaffinity="0"` so objects/blocks can genuinely fall INSIDE!

## Hard Rule 3 · MANDATORY PHYSICS QA v2 GATES
Before finishing, you MUST run `real2sim_audit_physics_v2` on `model.xml` AND pass ALL 3 gates:
1. **Hollow Container Drop-Ball Gate**: every cup/bowl/tray/box/sink/ring MUST pass the probe-ball drop test (`hollow_pass: true`). If ANY container is sealed by a convex hull, fix its collision geoms immediately!
2. **Plausible Video-Grounded Physics**: every dynamic body must have realistic mass/inertia and friction `mu_slide <= 1.40` (NO magnet friction, NO weld/adhesion, NO qpos teleport!). Use `real2sim_physical_prior` + video observation to justify mass/friction/damping in `SUMMARY.md`.
3. **Zero-Obstacle-Collision Pure-Contact Rollout**: execute pure-contact pick-and-place (`condim=4`, elliptic cone, `noslip_iterations=5`) directly on the final textured `model.xml` (`mujoco.MjModel.from_xml_path("model.xml")`), checking every step that the robot arm has **0 collisions** with non-target tabletop obstacles (coffee machine, walls, other cups/plates), and record `rollout_pass.mp4`!

## Mandatory Deliverables in Run Dir
1. `model.xml` (pure 3D textured MuJoCo scene with `<keyframe name="home">`)
2. `compare_final.png` (`[Real Frame 0 | Final Pure-3D MuJoCo Render]`)
3. `rollout_pass.mp4` (recorded directly from `model.xml`, 0 obstacle collisions, pure-contact PASS)
4. `SUMMARY.md` (object inventory, Hunyuan3D/Depth/SigLIP usage, `audit_physics_v2` hollow-container + parameter results, rollout metrics)

## FAST COMPILER SHORTCUT (USE THIS TO CONVERGE IN 10-15 MIN!)
- ALWAYS call `real2sim_compile_scene_v2(scene_ir, out_dir)` instead of hand-writing raw MJCF XML!
- It automatically builds TRUE multi-part convex wall+bottom hollow containers (`hollow_cup`, `rimmed_plate`, `hollow_ring`, `hollow_tray`), runs CoACD on Hunyuan3D meshes (`kind="mesh"`), attaches clean Franka Panda (disabled `hand_c` + clean box pads) / AgileX Piper Dual / SO-ARM101, and binds PBR textures in <2s!
- After compiling, immediately run `real2sim_audit_physics_v2(model_xml_path)` — verify `hollow_pass: true` AND `STATIC_PROP_OVERLAP == 0` (if any two blocks/props on a plate overlap >2.5 mm, separate their XY coordinates in `scene_ir` and re-compile in 2s!).
