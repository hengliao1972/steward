import { defineTool } from "@deepseek-ai/dsh-tools";
export const name = "steward-tool-real2sim";
export const inject = ["tools"];
const JSON_OUTPUT = { type: "json" };
function text(value) {
    return [{ type: "text", text: JSON.stringify(value, null, 2) }];
}
async function postJson(endpoint, path, body, timeoutMs, signal) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    if (signal)
        signal.addEventListener("abort", () => ctrl.abort(), { once: true });
    try {
        const res = await fetch(`${endpoint.replace(/\/$/, "")}${path}`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify(body),
            signal: ctrl.signal,
        });
        const txt = await res.text();
        if (!res.ok)
            throw new Error(`AR2S service ${path} failed (${res.status}): ${txt.slice(0, 400)}`);
        return JSON.parse(txt);
    }
    finally {
        clearTimeout(timer);
    }
}
async function getJson(endpoint, path, timeoutMs, signal) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    if (signal)
        signal.addEventListener("abort", () => ctrl.abort(), { once: true });
    try {
        const res = await fetch(`${endpoint.replace(/\/$/, "")}${path}`, { signal: ctrl.signal });
        const txt = await res.text();
        if (!res.ok)
            throw new Error(`AR2S service ${path} failed (${res.status}): ${txt.slice(0, 400)}`);
        return JSON.parse(txt);
    }
    finally {
        clearTimeout(timer);
    }
}
export function real2simTools(config = {}) {
    const endpoint = config.endpoint ?? "http://127.0.0.1:7430";
    const timeoutMs = config.timeoutMs ?? 240000;
    return [
        defineTool({
            name: "real2sim_health",
            description: "Check NPU AR2S reconstruction service and upstream SAM3/SAM3D availability.",
            parameters: {},
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (_args, exec) => getJson(endpoint, "/health", 15000, exec.signal),
        }),
        defineTool({
            name: "real2sim_extract_frames",
            description: "Extract evenly spaced PNG keyframes from a local video file.",
            parameters: {
                video_path: { type: "string", required: true, description: "Absolute path to input video." },
                num_frames: { type: "number", description: "Number of keyframes (1-24, default 5)." },
                run_id: { type: "string", description: "Optional output folder id." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/extract_frames", args, 60000, exec.signal),
        }),
        defineTool({
            name: "real2sim_reconstruct_object",
            description: "Reconstruct a 3D mesh + MoGe 6-DoF camera layout (translation, rotation, scale) using Ascend NPU SAM3+SAM3D and CoACD convex decomposition.",
            parameters: {
                image_path: { type: "string", required: true, description: "Path to keyframe PNG." },
                prompt: { type: "string", required: true, description: "Text prompt for target object." },
                category: { type: "string", description: "Object category." },
                name: { type: "string", description: "Asset name slug." },
                target_height_m: { type: "number", description: "Optional height override (omit when using geometry_prior)." },
                mass_kg: { type: "number", description: "Initial mass estimate in kg." },
                friction: { type: "number", description: "Initial friction coefficient." },
                graspable: { type: "boolean", description: "Whether robots can grasp this object." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/reconstruct_object", args, timeoutMs, exec.signal),
        }),
        defineTool({
            name: "real2sim_track_video",
            description: "Track an object across video frames via Ascend NPU SAM3 video session propagation to obtain pixel trajectory and motion timestamps.",
            parameters: {
                video_path: { type: "string", required: true, description: "Path to input MP4 video." },
                prompt: { type: "string", required: true, description: "Object text prompt." },
                max_frames: { type: "number", description: "Max frames to track (default 20)." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/track_video", args, 180000, exec.signal),
        }),
        defineTool({
            name: "real2sim_geometry_prior",
            description: "AR2S geometry prior: fit support plane from SAM3D MoGe 3D layouts, preserve true relative metric scales, snap vertical axes (mesh_axis_align), and anchor to support_z (z_anchor).",
            parameters: {
                objects: { type: "json", required: true, description: "Array of {name, raw_mesh_path, sam3d_layout, upright_hint}." },
                support_z: { type: "number", description: "Support surface height in metres (default 0.70)." },
                global_scale: { type: "number", description: "Optional unified global metric scale factor." },
                reference_name: { type: "string", description: "Optional reference object name for metric scale calibration." },
                reference_max_extent_m: { type: "number", description: "Known max extent in metres for reference_name." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/geometry_prior", args, 120000, exec.signal),
        }),
        defineTool({
            name: "real2sim_physical_prior",
            description: "AR2S physical prior: infer mass, COM, diagonal inertia, and friction from 7-category material density table and real mesh volume.",
            parameters: {
                mesh_path: { type: "string", required: true, description: "Path to scaled object mesh (.obj/.glb)." },
                category_or_prompt: { type: "string", required: true, description: "Object category or description." },
                material: { type: "string", enum: ["ceramic", "glass", "plastic", "metal", "wood", "paper", "soft"], description: "Optional explicit material override." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/physical_prior", args, 60000, exec.signal),
        }),
        defineTool({
            name: "real2sim_sysid_from_video",
            description: "AR2S video-guided MuJoCo physics SysID: optimize friction, contactTime (solref), and mass_scale so simulated rollout matches observed 3D trajectory from video.",
            parameters: {
                scene_state: { type: "json", required: true, description: "Full World SceneState JSON." },
                entity_id: { type: "string", required: true, description: "Target entity id (e.g. w:ep052_spoon)." },
                observed_trajectory: { type: "json", required: true, description: "List of {t_s, pos: [x,y,z]} points from video tracking." },
                max_iter: { type: "number", description: "Optimizer iterations (default 24)." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/sysid_from_video", args, 180000, exec.signal),
        }),
        defineTool({
            name: "real2sim_prepare_mesh",
            description: "Normalize an existing local .obj/.glb/.stl mesh, run CoACD convex decomposition, and return a Steward asset_create entity template.",
            parameters: {
                mesh_path: { type: "string", required: true, description: "Path to local 3D mesh file." },
                name: { type: "string", required: true, description: "Asset name slug." },
                category: { type: "string", required: true, description: "Object category." },
                target_height_m: { type: "number", description: "Optional metric height." },
                mass_kg: { type: "number", description: "Mass in kg." },
                friction: { type: "number", description: "Friction coefficient." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/prepare_mesh", args, 120000, exec.signal),
        }),
        defineTool({
            name: "real2sim_audit_scene",
            description: "Run deterministic MuJoCo physics readiness audit (penetration <= 5mm, gravity settle stability, no tipping or falling).",
            parameters: {
                scene_state: { type: "json", required: true, description: "Full World SceneState JSON." },
                settle_steps: { type: "number", description: "Simulation settle steps (default 500)." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/audit_scene", args, 120000, exec.signal),
        }),
        defineTool({
            name: "real2sim_execute_task",
            description: "Execute a 100% genuine contact-friction Franka Panda pick-and-place task (MjSpec + CoACD + condim=4 + noslip, zero kinematic teleport) on any reconstructed scene and optionally render an MP4 video.",
            parameters: {
                objects: { type: "json", required: true, description: "List of reconstructed objects with visual_obj, collision_objs, pos, quat, mass, friction, rgba." },
                pickup_name: { type: "string", required: true, description: "Name of target object to grasp." },
                place_target_xyz: { type: "json", required: true, description: "3D target placement coordinates [x, y, z]." },
                support_z: { type: "number", description: "Support surface height in metres (default 0.70)." },
                environment_boxes: { type: "json", description: "Optional list of static environment boxes." },
                grasp_yaw_deg: { type: "number", description: "Top-down gripper yaw in degrees." },
                render_mp4_path: { type: "string", description: "Optional output MP4 path." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/execute_task", args, 240000, exec.signal),
        }),
        defineTool({
            name: "real2sim_detect_embodiment",
            description: "Automatically detect robot embodiment (franka_panda, agilex_piper_dual, agilex_piper_single), arm count, and active arm from frame 0.",
            parameters: {
                frame_path: { type: "string", required: true, description: "Absolute path to frame 0 PNG." },
                video_hint: { type: "string", description: "Optional video filename or metadata hint." },
                task_prompt: { type: "string", description: "Optional task instruction." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/detect_robot_embodiment", args, 30000, exec.signal),
        }),
        defineTool({
            name: "real2sim_synthesize_pbr_environment",
            description: "Automatically extract real Frame-0 upper room backdrop texture, tabletop PBR texture (grid/wood/tile/matte), skybox, and lighting.",
            parameters: {
                frame_path: { type: "string", required: true, description: "Absolute path to frame 0 PNG." },
                out_tex_dir: { type: "string", required: true, description: "Output directory for generated PBR textures." },
                scene_hint: { type: "string", description: "Optional scene description." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/synthesize_pbr_environment", args, 30000, exec.signal),
        }),
        defineTool({
            name: "real2sim_discover_all_objects",
            description: "Open-vocabulary multi-instance SAM3 scan across ALL visible tabletop objects + photometric median RGB color sampling + estimated tabletop XY coordinates. Use this first so no plates, boxes, cups, blocks, or bottles are missed!",
            parameters: {
                image_path: { type: "string", required: true, description: "Absolute path to frame 0 PNG." },
                prompts: { type: "json", description: "Optional list of open-vocabulary object prompts to scan." },
                threshold: { type: "number", description: "Detection threshold (default 0.25)." },
                crop_box_norm: { type: "json", description: "Optional normalized ROI crop [x0, y0, x1, y1] for UI-wrapped videos." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/discover_all_objects", args, 120000, exec.signal),
        }),
        defineTool({
            name: "real2sim_generate_parametric_asset",
            description: "Generate a clean watertight visual+collision .obj and procedural 512x512 PBR texture for ANY generic object (rimmed_plate, hollow_cup, hollow_ring, box, cylinder, hex_prism, ellipsoid, bottle) with sampled sRGB color and material (plastic, ceramic, wood, brushed_metal, citrus, tile).",
            parameters: {
                name: { type: "string", required: true, description: "Asset name slug." },
                kind: { type: "string", required: true, description: "Shape primitive: rimmed_plate|hollow_cup|hollow_ring|box|cylinder|hex_prism|ellipsoid|bottle." },
                dimensions_m: { type: "json", required: true, description: "[dx, dy, dz] dimensions in metres." },
                srgb: { type: "json", description: "Sampled [R, G, B] 0-255 tuple." },
                material_type: { type: "string", description: "Material type: plastic|ceramic|wood|brushed_metal|citrus|tile." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/generate_parametric_asset", args, 60000, exec.signal),
        }),
        defineTool({
            name: "real2sim_sanitize_mesh",
            description: "Audit a SAM3D reconstructed mesh for single-view depth collapse (aspect > 3.5) and either scale it cleanly to metric size or complete it into a watertight collider.",
            parameters: {
                visual_obj: { type: "string", required: true, description: "Path to raw visual OBJ." },
                collision_objs: { type: "json", description: "List of CoACD collision OBJ paths." },
                category: { type: "string", description: "Object category." },
                target_max_m: { type: "number", description: "Target max dimension in metres." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/sanitize_mesh", args, 60000, exec.signal),
        }),
        defineTool({
            name: "real2sim_render_side_by_side",
            description: "Render [Real Reference Frame | Current MuJoCo Scene] side-by-side PNG so you can visually inspect missing objects, colors, lighting, and camera alignment and iterate!",
            parameters: {
                model_xml_path: { type: "string", required: true, description: "Path to MuJoCo model.xml." },
                ref_frame_path: { type: "string", required: true, description: "Path to real reference frame PNG." },
                out_png_path: { type: "string", required: true, description: "Output side-by-side PNG path." },
                camera_name: { type: "string", description: "Camera name in model.xml (default main_cam)." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/render_side_by_side", args, 60000, exec.signal),
        }),
        defineTool({
            name: "real2sim_bake_photoreal_atlas",
            description: "Codex/WorldMirror-style 3-layer photorealistic atlas baker: inpaints foreground objects out of desk_atlas.png and room_atlas.png (zero ghosting when objects move), optionally bakes camera-projective UVs (s=u/W, t=v/H) onto 3D OBJ meshes, and returns low-energy contact-shadow lighting XML.",
            parameters: {
                frame_path: { type: "string", required: true, description: "Path to real reference frame PNG." },
                out_dir: { type: "string", required: true, description: "Output directory for atlases and UV-baked OBJs." },
                foreground_boxes_xyxy: { type: "json", description: "List of [x0,y0,x1,y1] foreground boxes to inpaint out of desk/room atlases." },
                desk_y_frac: { type: "number", description: "Vertical fraction where tabletop begins (default 0.45)." },
                camera_K: { type: "json", description: "Optional 3x3 pinhole intrinsics matrix for projective UV baking." },
                camera_R: { type: "json", description: "Optional 3x3 world-to-OpenCV rotation matrix." },
                camera_t: { type: "json", description: "Optional 3-element translation vector." },
                mesh_obj_paths: { type: "json", description: "Optional list of 3D OBJ paths to bake camera-projective UVs onto." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/bake_photoreal_atlas", args, 60000, exec.signal),
        }),
        defineTool({
            name: "real2sim_depth_pointcloud",
            description: "Run Ascend NPU Depth-Anything-V2-Metric-Indoor-Large to estimate metric depth (metres), dominant tabletop plane normal/height/camera pitch, and metric 3D (x,y,z) + size for object boxes.",
            parameters: {
                image_path: { type: "string", required: true, description: "Path to reference frame PNG." },
                fovy_deg: { type: "number", description: "Vertical camera FOV in degrees (default 52)." },
                boxes_xyxy: { type: "json", description: "Optional list of [x0,y0,x1,y1] object boxes to measure in metric 3D." },
                out_dir: { type: "string", description: "Optional output directory to save metric_depth_mm.png and depth_vis.png." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/depth_pointcloud", args, 90000, exec.signal),
        }),
        defineTool({
            name: "real2sim_classify_object",
            description: "Run Ascend NPU SigLIP-SO400M zero-shot visual classification on a full frame or object crop to identify object category, material, or robot embodiment.",
            parameters: {
                image_path: { type: "string", required: true, description: "Path to frame PNG." },
                labels: { type: "json", required: true, description: "List of candidate text labels." },
                crop_xyxy: { type: "json", description: "Optional [x0,y0,x1,y1] crop box." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/classify_object", args, 45000, exec.signal),
        }),
        defineTool({
            name: "real2sim_hunyuan3d_generate",
            description: "Run Ascend NPU Tencent Hunyuan3D-2.1 DiT shape generator to build a high-detail 360-degree watertight 3D mesh from an object image crop (far cleaner than single-view SAM3D for complex objects like coffee machines, faucets, tools).",
            parameters: {
                image_path: { type: "string", required: true, description: "Path to frame or object crop PNG." },
                name: { type: "string", required: true, description: "Object name." },
                out_dir: { type: "string", required: true, description: "Output directory for generated OBJ." },
                crop_xyxy: { type: "json", description: "Optional [x0,y0,x1,y1] object crop box." },
                num_inference_steps: { type: "number", description: "Diffusion steps (default 30)." },
                octree_resolution: { type: "number", description: "Marching-cubes resolution (default 256)." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/hunyuan3d_generate", args, 240000, exec.signal),
        }),
        defineTool({
            name: "real2sim_audit_physics_v2",
            description: "MANDATORY Physics QA v2 Hard Gate: drops a 1.6 cm probe ball into EVERY hollow container (cup/mug/bowl/tray/box/sink/ring/glass) in model.xml to prove it is NOT sealed by a MuJoCo convex hull, and verifies plausible mass/friction (mu <= 1.40, no magnet cheating).",
            parameters: {
                model_xml_path: { type: "string", required: true, description: "Path to final MuJoCo model.xml." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/audit_physics_v2", args, 90000, exec.signal),
        }),
        defineTool({
            name: "real2sim_compile_scene_v2",
            description: "FAST Real2Scene 2.0 Deterministic Scene IR Compiler: pass a JSON scene_ir (table_z, table_texture_png, wall_rgba, camera, robot={embodiment: franka_panda|agilex_piper_dual|so_arm101, ...}, objects=[{name, kind: box|cylinder|sphere|hollow_cup|rimmed_plate|hollow_ring|hollow_tray|mesh, pos, yaw_deg, dimensions_m, rgba, dynamic, mass_kg, friction, mesh_path}]) -> compiles a 100% pure-3D, UV-textured, multi-part-convex-hollow-container, CoACD-decomposed, clean-finger-pad model.xml in <2s! ALWAYS prefer this over hand-writing raw MJCF XML!",
            parameters: {
                scene_ir: { type: "json", required: true, description: "Scene IR JSON object." },
                out_dir: { type: "string", required: true, description: "Output directory where model.xml will be written." },
            },
            output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
            execute: (args, exec) => postJson(endpoint, "/compile_scene_v2", args, 120000, exec.signal),
        }),
    ];
}
export function apply(ctx, config = {}) {
    for (const tool of real2simTools(config))
        ctx.effect(() => ctx.tools.register(tool));
}
