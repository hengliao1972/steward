# RoboDojo in Steward

English | [中文](README.zh.md)

Use this optional robot port from a Steward checkout. It registers `bench:robodojo` in a separate benchmark directory. It has no split assignments and does not modify the PR96 protocol.

| Backend | Tasks | What a run measures |
|---|---|---|
| `cpu` (default) | All 42 simulation tasks and 12 `_random` variants | MuJoCo physics and CPU ray casting with X5 meshes and saved layouts. The controller, contact hulls, lighting and surfaces approximate the scene. Distinct colors replace textures. |
| `cpu-usd` | All 54 CPU configurations | MuJoCo dynamics with OpenUSD meshes, texture sampling and CPU RGB-D rendering. |
| `physx`, `isaac-cpu` | `stack_blocks` | Standalone PhysX CPU dynamics and the X5 studio lighting pass, directly or via a patched SimulationApp. |
| `isaac-npu` | `stack_blocks`, `fold_clothes` (one long-sleeved top, no clutter) | AscendC X5 dynamics and three T2 RGB-D views on a single Ascend card. See the setup and measurements in [English](ISAAC-NPU.md) or [Chinese](ISAAC-NPU.zh.md). |
| `isaac` (experimental) | Tasks installed in the upstream RoboDojo checkout with dual X5 evaluation layouts | The native task's action and reward methods. Requires a separate working Isaac Sim environment and RTX hardware. Native execution still needs hardware validation. |

## CPU quick start

Run these commands in `steward/` with Steward's Python dependencies installed. The port uses the MuJoCo 4.0.1 ray API. Select a new local directory for the manifest. Only the assets need to be shared.

```sh
python -m pip install mujoco==4.0.1 numpy scipy Pillow
python benchmarks/robot_ports/robodojo/install.py --root ./dojo-local --assets /path/to/Assets
python -m steward.cli --root ./dojo-runs up --scenario bench:robodojo --bench-root ./dojo-local --bench-mode smoke
python -m steward.cli --root ./dojo-runs up --scenario bench:robodojo --bench-root ./dojo-local --bench-mode serve --bench-set task=push_T_random --bench-set seed=0 --bench-set layout=0
```

Use the [pinned public assets](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets). CPU needs `Robots/x5/meshes/*.STL` and the selected `Eval_Layout/RoboDojo/arx_x5/<seed>/<task>_<layout>.json` under `Assets`. Except for `stack_blocks` and `stack_blocks_by_language`, also mount the matching `Object/RoboDojo/<kind>/<category>/<index>/metadata.json` files, including clutter. The manifest records absolute paths and the interpreter used to register it. Supply `--python` to select another interpreter. Register in a fresh directory after moving the checkout or changing the interpreter.

`smoke` checks the three RGB-D streams, idle step count, instruction and measured left shoulder motion. `serve` prints the robot URL. `ego` and `agent` use Universal Lite by default for this body. They retain its existing Python sandbox, segmentation and three callback requirements. Configure the perception worker image and segmentation service for live use. RoboDojo requires a configured segmenter for SAM calls on Windows too. Agent mode also requires a configured robot harness.

See the V0 CPU report and reproduction steps ([English](REPORT.md) | [中文](REPORT.zh.md)) and [ten episode records](results.csv).

## Textured CPU views

Run from `steward/` on Linux with Python 3.11, development headers, venv and g++ supporting C++17. Mount the pinned `Assets` directory above or fetch just that tree using the Hugging Face CLI. Keep its directory structure. The preview runs without Isaac Sim, PyTorch or an RTX driver. Replace the example asset root with your path.

```sh
hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --include 'Assets/*' --local-dir ./dojo-data
```

```sh
port="$PWD/benchmarks/robot_ports/robodojo"
build=$(mktemp -d)
python3.11 -m venv "$build/venv"
. "$build/venv/bin/activate"
python -m pip install -r "$port/requirements-cpu-usd.txt"
bash "$port/build_raster.sh" "$build"
export PYTHONPATH="$build:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=2
export ROBODOJO_ASSETS="$PWD/dojo-data/Assets"
python -m pytest -q "$port/test_raster.py"
python "$port/preview_usd.py" classify_objects_by_language --assets "$ROBODOJO_ASSETS" --out "$build/preview" --wrists
python "$port/preview_usd.py" all --assets "$ROBODOJO_ASSETS" --out "$build/gallery" --wrists --jobs 4
```

Open `index.html` in each output directory for full-size views and depth maps. See `timings.csv` for loading and render latency. Use a new or empty output directory each time. Capture defaults to the head camera. Add `--wrists` for both wrists. Omit `--jobs 4` to reduce memory use by running serially. The examples below use seed 0 and layout 0 on a 910B host. [Timings for 54 configurations](cpu-render-times.csv) measure one set of three initial views per configuration. They do not measure task success.

| [`classify_objects_by_language`](examples/classify_objects_by_language.png) | [`pick_from_conveyor_by_image`](examples/pick_from_conveyor_by_image.png) | [`stack_bowls_random`](examples/stack_bowls_random.png) |
|---|---|---|
| ![classify_objects_by_language](examples/classify_objects_by_language.png) | ![pick_from_conveyor_by_image](examples/pick_from_conveyor_by_image.png) | ![stack_bowls_random](examples/stack_bowls_random.png) |

To launch through Steward, register the compiled directory with `--extensions` in a fresh manifest. The port runs in an isolated environment. Keep both the registered virtual environment and build directory.

```sh
python "$port/install.py" --root "$build/bench" --assets "$ROBODOJO_ASSETS" --extensions "$build"
python -m steward.cli --root "$build/runs" up --scenario bench:robodojo --bench-root "$build/bench" --bench-mode smoke --bench-set backend=cpu-usd
```

The preview records each camera's first uncached RGB and millimeter depth, then sends one action. Head capture includes the shared shadow pass. Image encoding and scene loading are separate. X5 wrist mounts now use the upstream intrinsic XYZ convention. V0 used the earlier orientation.

The `cpu-usd` rasterizer samples USD base colors, material subsets and a dome map with one shadow map. Procedural MDL, glass and secondary lighting are approximations. The renderer uses body transforms for rigid objects and joint offsets for buttons and lids. The garment follows its root without cloth deformation and simulated liquid beads have no rendered surface. Image cues can differ from the color-coded CPU tasks. These observations and rewards are for development.

### PhysX stacking pilot

Both PhysX backends read the X5 surface materials, camera housings and stand. Keep the full `material_0122` directory with its MDL, base color, normal and ORM textures. Layouts with the Fineline ground also require the complete `material_0564` directory. Filtered HDR reflections, contact shadows and edge smoothing approximate the studio lighting. Depth uses the visible geometry before RGB filtering. The 54-configuration gallery uses `cpu-usd`.

Use CMake and the standalone PhysX SDK for `--bench-set backend=physx`. For `--bench-set backend=isaac-cpu`, apply the included [Isaac Sim 5.1 source](https://github.com/isaac-sim/IsaacSim/tree/v5.1.0) patch in an isolated checkout. The patched application runs the CPU scene via a custom SimulationApp lifecycle. Native Kit, RTX and Isaac Lab remain outside this path. Follow the upstream license for each component.

```sh
bash "$port/build_physx.sh" "$build"
export STEWARD_ISAAC51_SOURCE="$build/isaac51"
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch v5.1.0 https://github.com/isaac-sim/IsaacSim.git "$STEWARD_ISAAC51_SOURCE"
git -C "$STEWARD_ISAAC51_SOURCE" apply "$port/isaac51_cpu.patch"
python -m pytest -q "$port/test_physx.py" --basetemp="$(mktemp -d "$build/stack-XXXXXX")"
```

For CLI use with `isaac-cpu`, register a new manifest with both `--extensions "$build" --isaac-source "$STEWARD_ISAAC51_SOURCE"` and select `--bench-set backend=isaac-cpu`. Run the pilot test in a separate process. It uses known initial positions to pick and stack three blocks with joint commands. The SDK cooks a single convex hull for X5 link 3 and uses simplified contact materials. Passing the test confirms a scripted trajectory only. No CPU route establishes native image equivalence or benchmark success.

## Action and result semantics

The fixed frame has +X right, +Y forward, +Z up. Each waypoint issues one 25 Hz action with six joint targets in radians per arm and a normalized opening per gripper. Targets remain latched when omitted. Omit `ticks` for synchronous dual-arm commands. Bridge and Lite let the port advance the simulation. Use `tcp_left`, `tcp_right`, `gripper_left`, `gripper_right`, or a joint map. The HTTP command below closes the right gripper while moving the left shoulder.

```json
{"joints":{"L_joint1":0.15},"gripper":{"R":"close"}}
```

Read measured encoders and `openingM` for feedback. A requested closure does not establish a grasp. RGB-D uses optical-axis depth in millimetres, zero for a miss, and OpenCV camera axes. Observation and idle clock calls consume no actions. An uncertain simulator step invalidates the episode and blocks further commands.

Each run has a fresh directory under `batches/benchmarks`. `smoke.json` reports interface checks. For CPU and `isaac-npu`, only `eval.json.development_success` describes task completion. The official success field stays false. Exclude these runs from benchmark rates. Native runs use a terminal simulator reward and request metric depth in addition to the default RGB. The adapter excludes video grading and leaderboard submission.

## CPU coverage

Run `python benchmarks/robot_ports/robodojo/dojo_tasks.py` to list the 54 case-sensitive names and action limits. Select an existing layout with `--bench-set task=...`, `--bench-set seed=...` and `--bench-set layout=...`. A random variant replays its saved layout, including distractors. These configurations exclude real-robot tasks.

The two original stacking scenes retain the V0 geometry and checks. The other 52 configurations use saved poses, metadata bounds, compound collision shapes and task-specific development checks. Simplified shapes and colors replace USD meshes and textures. Colored cues can make identification easier. Digits, switches, pegs, slots, trays, hinges and moving belts are interactive. A screw turn checks rotation while seated without simulating threads. Beads approximate liquid, hinged panels approximate cloth and scripted object motion substitutes for the support arm in imitation, mahjong and tic-tac-toe. The photo uses a miniature target. These differences affect difficulty and which actions count as completion.

The asset tests exercise one layout per configuration, advance 25 actions, check encoder movement and read three RGB-D frames. They verify startup and motion only. They do not measure a policy's success rate or establish that every task is solvable. The linked V0 report covers only the original two stacking tasks.

## Isaac and verification

Install [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/d419d611ff7c5541be986c43e63420fa70e792c8), its submodules, Isaac dependencies and complete `Assets` following the upstream instructions. Make the same assets accessible under the checkout's `Assets`. Register with `--root ./dojo-isaac --source /path/to/RoboDojo --python /path/to/isaac/python`. Select `--bench-root ./dojo-isaac --bench-set backend=isaac` on a compatible host. Steward drives one environment directly and supplies actions locally. The adapter fails if the requested layout is missing or unstable.

For offline checks set `ROBODOJO_ASSETS` to the Assets path and `ROBODOJO_SOURCE` to the checkout. Install PyYAML and OmegaConf for config checks. Run `python -m pytest benchmarks/robot_ports/robodojo`. Regenerate the committed body with `python benchmarks/robot_ports/robodojo/generate.py /path/to/RoboDojo /path/to/Assets` after reviewing upstream model changes.
