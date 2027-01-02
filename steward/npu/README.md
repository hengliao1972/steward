# Optional Ascend NPU backends

English | [中文](README.zh.md)

This package provides optional Ascend rendering and perception backends. With an assigned NPU, benchmark launchers select T5 on eight MuJoCo ports and T4 on RoboTwin and World. Importing `steward_npu` alone does not enable rendering. See the validation directory for the earlier toy assembly measurements. Model weights are distributed separately.

## Components

- `perception/sam3_api_srv.py`: configurable SAM 3 text-prompt image API, CUDA or NPU.
- `perception/graph_accel.py` and `decoder_meta.py`: optional NPU graph replay and
  host metadata caching. Optimizations are explicitly enabled with flags.

Physics and scene metadata remain on CPU. Pixel intersections, shadows, lighting
and texture sampling run on NPU; CPU OpenGL images are not inputs to that rendering.
SAM inference runs on the selected accelerator.

## Dependencies and installation

The tested accelerator environment is Ascend 910B3 (64 GiB), CANN 8.5.2,
Python 3.11, PyTorch 2.10.0, torch_npu 2.10.0 and MuJoCo 3.17.0. Use a matching CANN/driver/PyTorch/
torch_npu installation supplied for your machine; this package does not install or
upgrade those system components. SAM 3 and a locally provisioned `sam3.pt` checkpoint
are additional requirements for the perception service. No checkpoint is bundled.
Use the pinned official SAM commit and four-file compatibility patch described in
`dependencies/README.md`; an arbitrary unmodified SAM
installation is not equivalent to the tested environment.
The measured SAM installation identifies itself as version 0.1.0; see validation
notes for the exact scope of this environment-based test.

In each Python environment that will import this extension:

```sh
python -m pip install --no-deps -e /path/to/this/directory
```

Use `--no-deps` only after provisioning the dependencies from `pyproject.toml`.
Steward itself must also be installed in the simulation Python environment.
The worker environment needs NumPy, PyTorch and torch_npu; the simulation environment
needs MuJoCo and the original Steward dependencies. The two may be separate.
Load your CANN environment and required shared-library paths in your shell before
starting. No server address, username, checkpoint directory or conda path is embedded
in the Python implementation.

## Start perception

```sh
export ASCEND_RT_VISIBLE_DEVICES=0
python -m steward_npu.perception.sam3_api_srv \
  --device-type npu --devices 0 --ckpt /path/to/sam3.pt \
  --host 127.0.0.1 --port 18230 --memory-fraction 0.45 \
  --npu-text-cache 16 --npu-empty-box-fastpath --npu-empty-geometry \
  --npu-shared-geometry --npu-batched-postprocess --npu-graphs
```

`--devices` contains logical indices after visibility filtering (`--gpus` remains
an alias). One model replica is created per index. Text cache capacity is 0–32 and
graph capacity is 1–4 (`--npu-graph-cache`); unsupported graph shapes use eager NPU
inference. The current graph path covers 10, 11, 15 and 21 prompts. Without the
optimization flags the service uses its ordinary eager path. CUDA mode accepts
`--device-type cuda` with no NPU flags.

The API provides `GET /api/health` and `POST /api/segment`. POST is multipart with
`file` containing an image and `options` containing JSON, for example:
`{"prompts":[{"text":"screw"}],"threshold":0.4,"overlay":false}`.
Results contain scores, pixel XYXY boxes, normalized XYWH boxes and base64 PNG masks.
Point/box prompts and video sessions are unsupported. Bind to a trusted interface;
this development service has no authentication. `--log` writes optional request
metrics. `--profile-stages` synchronizes stages and changes measured latency.
`--save-dir`/`--save-n` optionally retain a bounded number of diagnostic requests.

## Measured scope and limitations

The renderer supports perspective cameras, opaque boxes/circular cylinders,
directional lights and RGB cubemap textures. Meshes, transparency, general OpenGL
materials, mipmaps and exact multisample RGB are not implemented. Unsupported
geometry fails rather than silently switching to CPU rendering. The A800 depth
sample mode was measured for 0/4 samples, not arbitrary GPU hardware. Supported
scenes are still approximate: edge depth errors can exceed one metre, despite high
object-ID agreement. Do not describe NPU images as pixel-identical to GPU/CPU images.

Earlier matched single-stream measurements (seconds per frame, scene update plus
RGB/depth/ID output copied to host, after warm-up):

| Camera | A800 SXM4 80GB | Kunpeng 920 CPU | Ascend 910B3 |
| --- | ---: | ---: | ---: |
| Head 2560×1920 | 0.2561 | 1.3095 | 0.6702 |
| Wide 480×360 | 0.00535 | 0.1410 | 0.1859 |
| Hand 848×480 | 0.01158 | 0.1600 | 0.2122 |

CPU rendering used OSMesa/llvmpipe with 8 threads on a four-socket Kunpeng 920
(192 cores); the A800 host used two Xeon Platinum 8358P CPUs (64 cores total).
NPU accelerated the large head image versus CPU,
but was slower for small images and slower than A800 in all three cases.

A separate one/two-stream NPU test measured per-client latency of 0.723/0.949 s
(head), 0.198/0.239 s (wide) and 0.237/0.265 s (hand). Aggregate throughput scaled
1.52×/1.58×/1.75×. Corresponding CPU latencies were 1.328/1.301, 0.171/0.155 and
0.191/0.168 s. No matched two-stream GPU result is available. Full CSVs are in
`validation/`; these pure-render tests do not predict end-to-end episode duration.

First batch with the unchanged assembly policy: 8 episodes, four cards, two episodes per card, up to
180 minutes per episode: **1 success under the 20 mm criterion; 0 under 6 mm**.
The successful episode first reached four screws after about 81.7 minutes and ended
after 131.1 minutes; maximum lateral error was 16.55 mm. A 32-episode study is in
progress.

## T4 selection and evaluation

Supported benchmark and RSI launchers prefer T5 on the eight MuJoCo benchmarks with an assigned Ascend card. MuJoCo uses Gouraud shading and GL8 coverage by default. When viewport rounding brings a pixel into a triangle, Gouraud shading normalizes the interpolation weights to keep texture samples on the edge. Rebuild the operators, including `SapienBatchPbrShade`, before use. Set `STEWARD_MUJOCO_COVERAGE=legacy` for the previous projection. See [version history, recovery and measurements](validation/T4-GL8.md).

## T2 texture renderer (`npu_tex`)

`renderer_tex/` is a second, independent rendering backend. It draws live MuJoCo scenes with the AscendSim Ascriptor T2 renderer (Ascend C operators): unlit textured clay, i.e. the material colour or texture texel multiplied by a fixed directional clay factor, with no lights, shadows or specular. Depth (metres, MuJoCo convention) and segmentation (`objid`, `objtype` per pixel) follow `mujoco.Renderer`. It is not limited to the toy profile and draws boxes, cylinders, spheres, capsules, planes and meshes, including mesh UV textures and cube textures (2D texgen textures are exported but have not been compared with native images yet). Back faces are culled as in MuJoCo; `STEWARD_NPU_TEX_CULL=0` draws both sides. `mjGEOM_SDF` geoms, height fields, skyboxes and site textures are not drawn.

`steward/npu/ascendsim/` contains the T2 renderer and scene-export code that `npu_tex` uses, originally from AscendSim (Apache-2.0, see `ascendsim/LICENSE`): `common/npu_ascriptor_t2/` (Python package `proxy2real_render` under `src_tree/src`, the Ascend C operator project and `compile.sh`) for the NPU worker, and `libero/torch_gpu/fast_tex/{mj_dump,mjx_dump,mujoco_export}.py` for the scene export in the simulation process. `STEWARD_ASCENDSIM_DIR` points the backend at another copy.

Build the Ascend C operators once:

```sh
cd steward/npu/ascendsim/common/npu_ascriptor_t2
ASCEND_TOOLKIT_HOME=/path/to/cann ASCENDSIM_NPU_PYTHON=/path/to/python ./compile.sh
```

The default build targets 910B. For A3, set `ASCENDSIM_COMPUTE_UNIT=ascend910_93` and `ASCENDSIM_BUILD_DIR="$PWD/build-a3"` when running `./compile.sh`. Use a fresh output directory and set `STEWARD_NPU_TEX_VENDOR` to `$PWD/build-a3/custom_op/vendors/customize` before starting the worker.

`ASCEND_TOOLKIT_HOME` defaults to `/usr/local/Ascend/cann-8.5.2`. `ASCENDSIM_NPU_PYTHON` is the interpreter with torch_npu; instead of it, `ASCENDSIM_CONDA` can name a conda root whose `ta_sam3` environment is used. The package is written to `common/npu_ascriptor_t2/build/custom_op/vendors/customize`, which is the default of `STEWARD_NPU_TEX_VENDOR`; set that variable only for a package built elsewhere.

```sh
source /path/to/cann/set_env.sh
source "$STEWARD_NPU_TEX_VENDOR/bin/set_env.bash"
export NPU_DEVICE=0 STEWARD_RENDER_BACKEND=npu_tex
python -m steward_npu.renderer_tex <steward.cli arguments>
```

On the first frame of a model the simulation process exports the compiled `MjModel` (geometry, per-triangle materials, textures) into `STEWARD_NPU_TEX_CACHE` (default: a per-user directory under the system temporary directory), keyed by a hash of the model arrays, the visible geom/site groups, the MuJoCo version and the exporter source. Edits to per-geom colour, group, size or placement trigger a new export. Each frame sends only the world poses of the exported bodies and the camera (taken from the `mjv_updateScene` frustum, so free cameras and per-sensor near planes work). One resident worker process per simulation process owns the card and keeps every uploaded scene; RGB, depth and segmentation of a frame are computed in one pass and returned through shared memory. `STEWARD_NPU_TEX_PYTHON` (or `STEWARD_NPU_PYTHON`) selects the worker interpreter, which needs NumPy, PyTorch, torch_npu and this package. Tests: `tests/test_renderer_tex.py` (CPU only); hardware comparison: `tests/compare_renderer_tex.py`.

MuJoCo T4 uses Gouraud shading by default. It resolves 2D textures and cube faces through the exported image table and selects one cube face per triangle at its centroid. It supports uniform and textured skyboxes and fixed lights on bodies welded to the world. The worker samples nonuniform skyboxes on the host for uncovered pixels only. Bilinear filtering clamps to each cube face, so seams and antialiasing can differ from OpenGL. T4 reconstructs the background depth with the MuJoCo 3.3 perspective projection coefficients. Use the segmentation type of -1 to identify a miss. The returned value can differ from the nominal far plane. Each shadow-casting lamp uses a depth map of at most 4096 × 4096 pixels and an extra lighting pass per color layer. Views with identical body poses reuse the maps. Motion invalidates them. The hard depth test and additive 8-bit passes can differ from native shadow edges and highlights. Opaque mesh depth ties favor later geometry.

On the MuJoCo GL8 path, T5 compares FP32 body poses and camera transforms separately before reusing them on the device. Each sample keeps its own projection and depth test. Three color samples that include the center ray can share a raster batch when no light casts shadows. The worker shades the background only where foreground pixels transmit light and shades reflections only on visible mirror pixels. Samples that share a center background use the union of their translucent regions.

T4 Gouraud uses the model's `vis.quality.numslices` for visible cylinder geometry and matching material triangles. For active site groups, T4 Gouraud rasterizes sites with negative alpha in a separate geometry-only Ascend batch. These sites can win the depth and segmentation tests even though they contribute no RGB in MuJoCo 3.3.1. The main pass still determines sky, shadow and reflection visibility. Zero-alpha sites stay hidden. The worker reports `depth_site_pass` in `last_timing["worker"]`. Match the simulation and worker versions when reusing a resident process.

The deferred PBR shader allocates one aligned four-channel texture atlas and writes each mip level directly into it. Texture conversion still needs temporary storage for the current image. Both the process memory limit and the HBM budget apply.

The offline project check (`ascendsim/common/npu_ascriptor_t2/src_tree/src/proxy2real_render/ascrip_kernels/README.md`) regenerates the GL8 projection from the pinned Ascriptor header. The CANN build (`ascendsim/common/npu_ascriptor_t2/src_tree/src/proxy2real_render/custom_op/README.md`) verifies all 22 operators including the native PBR shader and records the device object hashes in `build_record.json`.

T4 Gouraud defaults to `STEWARD_MUJOCO_COVERAGE=gl8` with viewport clipping and 1/256-pixel vertex rounding. Rebuild the Ascend C vendor before use. Set `STEWARD_MUJOCO_COVERAGE=legacy` for the old projection. See [renderer selection and paired results](validation/T4-GL8.md). GL8 also uses the model's axial cylinder subdivisions for negative-alpha sites. It has a separate scene cache key. Both main and site passes require a device acknowledgement. An older worker or vendor fails the request. The worker reports `coverage` and a cumulative `projection_retries` count for the resident scene. GL8 limits viewport sides to 16384. Exact pixel-center ties can still differ from OpenGL because the shared triangle coverage test includes both sides of a shared edge.

For MuJoCo T4, standalone worker startup overlaps CPU export. The [RSI comparison](../rsi/README.md) also reuses the worker across sequential tasks. T4 keeps one device scene, releases it before loading a different export and uses `STEWARD_NPU_TEX_CACHE` for disk reuse. It skips offline preview colors, texture statistics and the redundant T2 color atlas. In `TexNpuRenderer.last_timing`, `load_wait_s` measures the wait after export. On scene loads, `worker_load` reports `worker_pid`, `resident_hit` and the original `worker_import_s`. Import time can overlap export or an earlier episode.

The worker limits its card memory to `STEWARD_NPU_TEX_MEMORY_FRACTION` of the card (default 0.4). The batch allocation check uses that quota for MuJoCo scenes, including large RoboCasa kitchens. Other T2 callers default to 7680 MiB. A positive integer `STEWARD_NPU_HBM_BUDGET_MB` sets the budget in MiB, capped by the worker quota for MuJoCo. The renderer reuses buffers for compatible camera batches on its creating NPU stream. Call `close()` to release them when disposing of a renderer. Geoms are drawn by the caller's `MjvOption.geomgroup`, as in `mujoco.Renderer`: collision geoms in group 0 are drawn unless the caller hides that group, as robosuite does. Worker messages carry only plain Python values (pixels go through shared memory), so the simulation and worker interpreters may use different NumPy versions, e.g. NumPy 2 for RoboCasa and NumPy 1.26 for the worker. `install()` (used by `python -m steward_npu.renderer_tex`) starts the worker when `NPU_DEVICE` is set and waits until its torch_npu/CANN import is done, so the import does not delay the first frame (a mission thread waits at most 10 s for a frame); `STEWARD_NPU_TEX_EAGER=0` defers the start to the first render. A forked child process starts its own worker.

## T6 operator selection

With `--renderer t6`, set `STEWARD_NPU_TEX_VENDOR` to the standard package for MuJoCo and ManiSkill2. Set `STEWARD_SAPIEN3_VENDOR` for RoboTwin and ManiSkill3 and `STEWARD_SAPIEN2_VENDOR` for SimplerEnv. Each variable points to `custom_op/vendors/customize` under its build directory. For a single simulator family you can set `STEWARD_NPU_TEX_VENDOR` directly to the required package. Keep each `build_record.json` with its build. Use separate output directories.

```sh
python -m proxy2real_render.custom_op.build --sapien3-materials --sapien3-raster --output build-s3
python -m proxy2real_render.custom_op.build --sapien2-normals --output build-s2
```

## SimplerEnv RGB-D observations

For the SimplerEnv SAPIEN 2 port, select `STEWARD_BENCH_RENDERER=tex_lit` and opt in with
`SX_NPU_FUSED=1` for the experimental AscendC RGB-D shader. Set `SX_NPU_AUDIT=1` to log
each fused batch. This adapter requires the compiled operators and fails if fusion is unavailable.
The port still uses native rendering for initialization and the initial albedo capture.

Use `SX_FAST_RGBD=1` with the standard RGB-D wrapper and background photo overlay. The adapter
returns final RGB-D images for all cameras, with actor IDs in both segmentation channels.
Recreate the port when the scene, cameras, or photo changes. Report pre-overlay and composite
RGB quality separately. Depth always comes from geometry.

With both switches enabled, set `SX_PIPELINE=1` on Linux to submit all resolutions before waiting for their RGB-D frames. The simulator snapshots each worker’s memory-mapped buffer before reuse. Google Robot and WidowX keep their original controllers.

## RoboTwin rendering on Ascend

Run the benchmark from `steward/npu` in the Linux SAPIEN 3 environment with RoboTwin 2.0 and its assets. Build the T2 package above with the PBR operator. Set `ASCEND_TOOLKIT_HOME` to the matching CANN installation and `RT_ROBOTWIN_ROOT` to the RoboTwin checkout. The worker requires a Python environment with torch_npu.

```sh
export STEWARD_NPU_PYTHON=/path/to/npu/python
export STEWARD_NPU_TEX_VENDOR="$PWD/ascendsim/common/npu_ascriptor_t2/build/custom_op/vendors/customize"
export NPU_DEVICE=0
export STEWARD_NPU_PBR_BACKEND=ascendc
python benchmarks/robotwin_bench.py --robotwin-root "$RT_ROBOTWIN_ROOT" --renderer tex_lit --tasks place_empty_cup --seed 100000 --camera-type D435 --no-shadows --warmup 5 --steps 30 --physics-steps 50 --action-steps 0 --save-snapshot run/frames --out run/result.json
```

`tex_lit` batches the camera geometry pass and applies deferred PBR shading. Set `STEWARD_NPU_PBR_BACKEND=torch` for the PyTorch reference path. With the variable unset the shader can fall back to PyTorch. For operator benchmarks use `ascendc` to fail if the operator is unavailable. Check the capture counts in `runtime` and the reported `shadows_active` value. The benchmark enables shadows for `tex_lit` unless given `--no-shadows`. Outside the benchmark the renderer defaults to shadows off and accepts `SAPIEN3_NPU_SHADOWS=1`.

The renderer uses shared memory, caches scene exports under `SAPIEN3_NPU_CACHE_DIR` or the render work directory and reuses a worker within the host process. Set `SAPIEN3_NPU_RESIDENT_WORKER=0` to stop the worker on close. `SAPIEN3_NPU_REQUEST_TIMEOUT_S` defaults to 180 seconds.

Set `SAPIEN3_NPU_MATERIALS=1` to enable double-sided geometry, linear-light transparency and ambient color on ray misses. The exporter welds identical positions within each part and keeps per-corner normals and UVs. Local glTF primitives receive reverse faces only when all primitives of the matching triangle count declare `doubleSided`. With normal frames enabled, both windings retain the source normals until the textured normal is oriented towards the camera.

For fine SAPIEN 3 meshes, build a dedicated vendor with `python -m proxy2real_render.custom_op.build --sapien3-materials --output <build>` in the configured build environment and set `STEWARD_NPU_TEX_VENDOR=<build>/custom_op/vendors/customize`. Keep the adjacent build record. The derived shader lowers the cutoff for the squared triangle cross product to preserve sub-millimetre UV interpolation. The option is mutually exclusive with `--sapien2-normals`. The PyTorch reference uses the finer threshold when the material switch is on.

The fused shader batches the front views with transmitted samples from cameras that see untextured translucent surfaces. If two of the first six captures see transparency, subsequent captures rasterize a compact translucent mesh alongside the opaque scene. This saves a second full geometry pass. For thin panes with matching double-sided, axis-aligned caps, the later cap approximates two layers of equal radiance when visible. This approximation can miss occlusion at the rim. RoboTwin weights sensor depth by front opacity. ManiSkill3 uses `opacity_depth=False` for front surface depth. Texture alpha, arbitrary overlapping layers and transparent shadows remain unsupported.

Set `SAPIEN_NPU_NORMAL_FRAMES=1` to opt into per-triangle normal map correction. The SAPIEN 3 fused renderer uses a separate cache namespace and checks local GLB positions, normals and UVs against the imported corners before using the authored tangent and its handedness. The SAPIEN 2 exporter uses mesh tangents and bitangents when available. Unverified orientations retain the UV-derived basis. The fused path selects linear map variants at export time. This corrects axis signs without interpolating full vertex tangents. Both material options default to off.

For the SAPIEN 3 raster path, append `--sapien3-raster` to `--sapien3-materials` in a separate build, point `STEWARD_NPU_TEX_VENDOR` at it and enable `SAPIEN3_NPU_RASTER=1` together with both material and normal switches. This opt-in path truncates RGB8, omits unused mip levels and interpolates generated tangent frames for double-sided, normal-mapped glTF primitives without authored tangents. A tagged normal texture slot addresses six float4 records per eligible face at the end of the vertex buffer. The worker checks the build record. A separate cache namespace protects older exports. A dominant rigid mesh can be excluded only when its bounding box misses every camera. Visible triangle IDs keep their original numbering.

On a live SAPIEN 3 raster cache miss the renderer starts the worker during mesh extraction. It verifies CRCs and privately maps geometry and material arrays during device setup. Small coplanar decals and contacts can use the original local draw, raw actor quaternion and FP32 window depth. Level cameras with recoverable pitch and wrist cameras with matching ROS quaternions use homogeneous clipping and FP32 affine transforms. Each original triangle keeps its own viewport rounding when adjacent faces cross the frustum. The host prepares bounded tie candidates. Device visibility and ownership constrain every replacement, and only shading IDs change. Small clipped rims can compare reordered copies per pixel. Missing transforms and oversized overlaps retain approximate coverage. An episode caches up to 16 contact projections and each rim caches up to 16 windows keyed by pose and camera. Consecutive transparent cameras use tensor slices.

The private Ascend C build records digests for the transform, projection, span packing and raster headers. Projection processes three strided vertex planes and reduces XY bounds in vector registers. Workers distribute tile rows across views and pack up to 48 columns in rings of four packets. A row drains outstanding tail writes before the buffers are reused. Raster reads up to 16 adjacent packets per transfer. Where a rounded oblique depth and a relative estimate disagree under glass, both materials can share one shading batch. Each camera can add one sparse sample beyond its transmitted layer. Three cameras therefore shade at most nine images and return three RGB-D pairs.

For flat non-glTF quads with constant normals and full UV coverage, file-backed alpha masks up to 2048 pixels per side and 16384 scanline runs use half-coverage tessellation. Coincident opaque triangles in small meshes prefer a single textured face when winding and corner normals agree. Thin panes composite over coincident opaque hits within four float32 depth steps. These approximations do not reproduce arbitrary transparent stacks, subpixel alpha filtering or Vulkan depth ties between different objects.

For SAPIEN 2 fused rendering, build the isolated operator package with `python -m proxy2real_render.custom_op.build --sapien2-normals --output <build>` from the configured build environment. Set `STEWARD_NPU_TEX_VENDOR=<build>/custom_op/vendors/customize` and `SX_NPU_S2_NORMALS=1` to preserve the orientation of visible normal-mapped surfaces and match the native nearest or linear filter. Keep the adjacent build record. Only the normal slot receives tagged indices. Other texture slots keep their previous sampling settings. This option defaults to off and requires the derived kernel.

For T6 validation use [sapien_quality.py](benchmarks/sapien_quality.py) with identical poses, camera matrices and native target masks. Cover at least five seeds per task in clean and randomized configurations or their equivalents. Include official cameras, multiple close-ups, grasp, lift, flip and pour states where applicable, and separate normal, transparency, metallic and roughness cases. Score raw and composited views separately. Each full image and target must reach RGB SSIM 0.95. Report mean, minimum and failures. Fewer than 50 complete 7×7 target windows leave that view unscored. Report RGB MAE, depth, mask overlap, first and steady captures, and audited fused calls. Exclude fallbacks from speed comparisons.

Run `python benchmarks/t6_quality.py manifest.json episodes.jsonl` in this directory to audit all twelve robot suites. Map each suite in `SUITES` to its task list in the manifest. Record one paired episode per line following [the example](tests/test_t6_quality.py), with state and pose IDs from the captured transforms and separate appearance and trajectory IDs. Use at least 20 sampled states, all official cameras and two close-up angles. Verify object motion or contact separately from robot motion and task success. For RoboCasa replay, use `robocasa_rgbd` in [t6_quality.py](benchmarks/t6_quality.py) with the current GL context to read color and depth in one pass. A separate segmentation pass changes sky and transparent-surface depth. For SimplerEnv include both raw images and the composed RGB view. The command reports missing coverage separately from low SSIM and exits nonzero for either. ManiSkill2 uses a separate device shading path. For RGB-D-only outputs use native instance masks and report depth overlap without inventing predicted instance labels.

`total_obs` times the render update and RGB-D capture after each physics step. It excludes scene setup, warmup, physics and actions. For parallel workers use `--concurrency 4 --cards 0,1,2,3`. Wall throughput covers the observation loop including physics. The lockstep estimate uses per-index maxima without a barrier on each frame. Use `benchmarks/compare_reports.py` with `--reports`, `--ref-snapshot` and `--test-snapshots` to compare matching task and seed directories such as `run/frames/place_empty_cup/tex_lit`. The separate `benchmarks/kunpeng_phys_bench.py --urdf /path/to/X5A.urdf` measures a synthetic dual-arm workload.

## Offline rendering of OpenUSD scenes

From `steward/npu`, use a Python environment with NumPy, Pillow and OpenUSD (`usd-core`) for export. The example uses the bundled AgileX robot in metres, adds one distant light and derives three 320×240 pinhole views from the mounted cameras. Use the T2 vendor directory and NPU interpreter configured above for rendering. Only the exported pack needs to move between machines.

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python benchmarks/agilex_usd_fixture.py --out-dir run/usd
python -m steward_npu.sim_bridge.usd_export --usd run/usd/agilex.usda --cameras-json run/usd/cameras.json --camera-name head --task agilex --episode pose0 --out-pack-dir run/pack
STEWARD_NPU_PBR_BACKEND=ascendc "$STEWARD_NPU_PYTHON" benchmarks/isaac_npu_eval.py --pack-dir run/pack --npu-device 0 --warmup 5 --steps 30 --out-dir run/npu
python benchmarks/compare_reports.py --reports run/npu/isaac_npu_eval.json
```

For an RTX reference, run `python benchmarks/isaac_bench.py --robodojo-root /path/to/RoboDojo --task-name stack_bowls --resolution 320x240 --save-snapshot run/rtx --out run/rtx.json` in an Isaac Sim 5.1 and Isaac Lab environment with RoboDojo assets. Use a fresh snapshot directory. Export `run/rtx/scene_flat.usdc` with its own `run/rtx/cameras.json` and task name into a separate pack while the referenced assets are accessible. Supply that pack and `--gt-dir run/rtx` to the NPU evaluator. Camera translations and depth use metres.

Each timed sample covers all cameras at one fixed pose, including device synchronization and RGB-D readback. Scene setup, physics and policy inference are excluded. Without reference frames the report contains timings only. With a reference, check `parity_valid` before using RGB PSNR, depth error or silhouette IoU. Missing views, missing channels or no common depth hits invalidate the comparison. Material and lighting conversion approximates RTX shading.

## Validation

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

Hardware validation results and their scope are recorded in `validation/README.md`.
