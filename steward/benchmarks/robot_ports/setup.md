# Setup

Each port runs in its benchmark's own Python environment; Steward runs in its own. The versions below are the ones `MEASURED.md` was measured with (Python 3.11).

| Port | Packages | Environment variables the port reads |
|---|---|---|
| `calvin_port.py` | calvin_env (`task_D_D`), pybullet (API 202010061), hydra 1.3.2, numpy 1.26.4 | `CALVIN_ENV_ROOT` (the calvin_env checkout), `--base` / `CALVIN_BASE` (directory with `task_D_D` `merged_config.yaml`), `--jobs` (JSON of validation start states per job), `CV_IMG` [640x480], `CV_CAMERAS` [static] |
| `libero_port.py` | LIBERO, robosuite 1.4.1, mujoco 2.3.7, numpy 1.26.4 | `LB_IMG` [640x480], `MUJOCO_GL` (`egl` on GPU hosts, `osmesa` on CPU hosts) |
| `libero_plus_port.py` | LIBERO-Plus, robosuite 1.4.1, mujoco 2.3.7, numpy 1.26.4 (ImageMagick for Sensor Noise tasks) | `LIBERO_CONFIG_PATH`, `LB_IMG` [640x480; Sensor Noise tasks: 128], `LB_FRAME_DT` [0.5], `MUJOCO_GL` |
| `libero_pro_port.py` | LIBERO-PRO (the shared catalog uses stock LIBERO with `adapter.libero.pro` for task order and `liberopro.liberopro.envs` for objects), robosuite 1.4.1, mujoco 2.3.7, numpy 1.26.4 | `LIBERO_CONFIG_PATH`, `LB_IMG` [640x480], `LB_FRAME_DT` [0.5], `MUJOCO_GL` |
| `vlabench_port.py` | VLABench, dm_control 1.0.22, mujoco 3.2.2 | `VLABENCH_ROOT`, `VB_IMG` [480], `VB_CAMERAS` [forward,left], `MUJOCO_GL` |
| `maniskill2_port.py` | ManiSkill2 0.5, SAPIEN 2.2.2, numpy 1.26.4 | `MS_IMG` [640x480; mobile Panda: its own 400x160] |
| `maniskill3_port.py` | mani_skill 3.0.1, SAPIEN 3.0.3, gymnasium 0.29.1, numpy 1.26.4 | `MS3_IMG` [640x480], `MS3_CAMERAS` [base_camera], `MS3_SIM_BACKEND` [cpu], `MS3_RENDER_BACKEND` [auto], `MS3_LANG` [task default] |
| `metaworld_port.py` | metaworld 3.0.0, mujoco 3.3.2, numpy 2.2.6 | `MW_IMG` [480], `MW_CAMERAS` [corner,gripperPOV], `MUJOCO_GL` |
| `robotwin_port.py` | RoboTwin 2.0 (`aloha-agilex`), SAPIEN 3.0.3, mplib 0.2.1, numpy 1.26.4 (CuRobo optional; expert planner stubbed when absent) | `RT_ROBOTWIN_ROOT` (required), `RT_BODY_YAML` / `STEWARD_PROFILE_PATH`, `RT_TASK_CONFIG` [demo_clean], `RT_INSTRUCTION_TYPE` [unseen], `RT_SEEDS` [check], `RT_SEED_GROUP` [0], `RT_SEED_RECHECK` [auto], `RT_CAMERAS` [head_camera,left_camera,right_camera], `RT_CAMERA_TYPE` [Large_D435], `RT_CPU_SHADER` [unset], `RT_CPU_SHADOWS` [1] |
| `aloha_port.py` | gym-aloha 0.1.1, dm_control 1.0.14, mujoco 2.3.7, numpy 1.26.4 | `ALOHA_CAMERAS` [top], `ALOHA_W` [640], `ALOHA_H` [480], `ALOHA_FRAME_DT` [0.5], `ALOHA_LANG` [task default], `MUJOCO_GL` |
| `molmospaces_port.py` | molmo-spaces 0.2.9, mujoco 3.5.0, molmospaces_resources 0.0.2, offline `nltk_data` | `MLSPACES_ASSETS_DIR` (local assets dir, required unless `--allow-download`), `NLTK_DATA` (offline corpora), `MS_CAMERAS` [all official episode cameras], `MS_POLICY_DT_MS` [66.0], `MS_FRAME_DT` [0.5], `MUJOCO_GL` |

Camera size: the LIBERO, LIBERO-Plus, LIBERO-PRO, RoboCasa, ManiSkill, CALVIN and RoboTwin ports serve 640x480 images by default, the size of Steward's Cobot cameras. `LB_IMG`, `RC_CAMERA_SIZE`, `MS_IMG`, `MS3_IMG` and `CV_IMG` take `N` (N×N), `WxH` or `0` (the benchmark's own size: 128x128, or 200x200 for CALVIN); RoboTwin takes a camera type in `RT_CAMERA_TYPE` (`config` for its own 320x240). Camera poses and vertical fields of view never change, so a 4:3 image sees wider than a square one. `eval.json` records `camera_size` and `official_camera_size`; compare with published numbers only when both `official_comparable` and `official_camera_size` are true. The [v2.2 split](../../src/steward/benchmark-splits.v2.2.json) sets camera sizes per episode, taking precedence over caller overrides. Its 322 regular LIBERO tests use 640x480. The 28 LIBERO-Plus Sensor Noise tests keep 128x128 because their corruption functions accept only squares up to 256 pixels wide. To replay v2.1, select `--split-version v2.1` and unset `LB_IMG` for all 350 tests to use 128x128.

Every port with a generated Steward body reads `STEWARD_BODY` and `STEWARD_PROFILE_PATH` (the body's profile in `steward/embodiments/generated/`). The LIBERO, LIBERO-Plus (except Camera Viewpoints perturbation tasks), and LIBERO-PRO ports refuse an episode whose `agentview` camera is more than 1 mm from the profile's pose. The LIBERO v2.1 test selects table, floor, living room or study mounts.

The nine fixed-root single-arm ports (CALVIN, LIBERO, LIBERO-Plus, LIBERO-PRO, VLABench, ManiSkill2, ManiSkill3, MetaWorld, and MolmoSpaces) run behind `planar_bridge.py`, which needs only `numpy` and runs in the port's environment. `robotwin_port.py` and `aloha_port.py` run directly as dual-arm joint/gripper ports without `planar_bridge.py` (`molmospaces_port.py` can also run directly as a joint/TCP port). Twelve of the thirteen benchmarks have generated Steward body profiles in `steward/embodiments/generated/`; only `aloha_port.py` remains port-only because Steward's generated-body loader currently supports single-arm `grid` and dual-arm AgileX `piper` bodies.

## Renderers (`STEWARD_BENCH_RENDERER`)

All 13 adapters (RoboCasa, SimplerEnv, and the 11 ports here) accept the same `STEWARD_BENCH_RENDERER` selector:

- `native` (default): the benchmark's own renderer (`egl`/`osmesa` for MuJoCo, Vulkan/Mesa lavapipe for SAPIEN, TinyRenderer/EGL for PyBullet). Comparable with official benchmark numbers.
- `npu_tex` (T2, NPU rendering acceleration operators): unlit textured clay + metric depth via `steward_npu.renderer_tex` (Ascend C `npu_ascriptor_t2`, vendored in `steward/npu/ascendsim/common/npu_ascriptor_t2`).
- `tex_lit` (T3, NPU rendering acceleration operators): lit Blinn-Phong + shadows + metric depth on NPU (or CUDA/CPU) via PyTorch rasterizers (`_sapien2_lit.py`, `sapien3_renderer.py`, `calvin_renderer.py` for non-MuJoCo ports; vendored `steward/npu/ascendsim/common/tex_lit` for MuJoCo ports via `render_sidecar.py`). No external `ASCENDSIM_COMMON_LIB` checkout is required, though setting `ASCENDSIM_COMMON_LIB` still overrides the vendored path if desired.
- `torch_render`: backward-compatible alias (`tex_lit` on SAPIEN/CALVIN, `torch_render.mujoco.Renderer` with `TexNpuRenderer` fallback on MuJoCo).
- `module.path:factory_fn`: custom renderer plugin hook (for external lit or neural renderers without modifying any port).

MuJoCo ports isolate the NPU renderer in `render_sidecar.py` using `LB_SIDE_PY` (the Python interpreter with `torch` + `torch_npu` + `mujoco`) and `NPU_DEVICE` naming the target card. Both `npu_tex` and `tex_lit` images differ from native renderers and are reported separately.

## 8-Card Ascend NPU Host Layout

Because the 13 benchmarks require conflicting simulator versions (MuJoCo 2.3.7 vs 3.2/3.3/3.5, SAPIEN 2.2.2 vs 3.0.3, PyBullet), install them in isolated Python 3.11 virtual environments alongside one shared `steward-npu` sidecar environment:

| Environment group | Benchmarks covered | Key pinned packages |
|---|---|---|
| `steward-npu` (shared NPU sidecar & SAM 3) | All 13 (`LB_SIDE_PY` / `STEWARD_NPU_PYTHON`) | CANN, `torch`, `torch_npu`, `mujoco>=3.3`, `numpy`, `pillow` |
| `robocasa` | RoboCasa | `robocasa`, `robosuite`, `mujoco>=3.1` |
| `libero` | LIBERO, LIBERO-Plus, LIBERO-PRO | `robosuite 1.4.1`, `mujoco 2.3.7` (+ ImageMagick for LIBERO-Plus) |
| `vlabench` / `aloha` | VLABench (`mujoco 3.2.2`), ALOHA (`mujoco 2.3.7`) | `dm_control` |
| `metaworld` / `molmospaces` | MetaWorld (`mujoco 3.3.2`), MolmoSpaces (`mujoco 3.5.0`) | `metaworld 3.0.0`, `molmo-spaces 0.2.9` |
| `sapien2` | SimplerEnv, ManiSkill2 | `sapien 2.2.2`, `mani_skill2 0.5` |
| `sapien3` | ManiSkill3, RoboTwin 2.0 | `sapien 3.0.3`, `mani_skill 3.0.1`, `mplib 0.2.1` |
| `calvin` | CALVIN | `calvin_env`, `pybullet`, `hydra 1.3.2` |

One-time NPU setup on an 8-card Ascend host:

1. Source CANN (`source /usr/local/Ascend/ascend-toolkit/set_env.sh` or host CANN path).
2. For `npu_tex` (T2), build the vendored Ascend C custom op once per host following `steward/npu/README.md` (`steward/npu/ascendsim/common/npu_ascriptor_t2`) and source its `vendors/customize/bin/set_env.bash` (`STEWARD_NPU_TEX_VENDOR`). (`tex_lit` / T3 is pure PyTorch + `torch_npu` and needs no custom-op build.)
3. Provision a local `sam3.pt` checkpoint for `steward_npu.perception.sam3_api_srv` (`steward/npu/README.md`).
4. Recommended 8-card split: assign 1-2 cards (e.g. `SAM3_CARDS=0,1`) to SAM 3 perception replicas and the remaining 6 cards (`RENDER_CARDS=2,3,4,5,6,7`) to parallel benchmark ports (`NPU_DEVICE=<card>`, `STEWARD_NPU_TEX_MEMORY_FRACTION=0.25`, `OMP_NUM_THREADS=4`).
5. See `launch_npu_8card.sh` for a ready-to-adapt 8-card SAM 3 + multi-port launcher.

## Regenerating the bodies

```sh
python steward/tools/embodiment_from_model.py calvin-panda --out /tmp/gen        # likewise libero-mounted-panda, vlabench-franka, maniskill2-panda, maniskill3-panda, metaworld-sawyer, robotwin-aloha-agilex, molmospaces-franka
python steward/benchmarks/robot_ports/tools/camera_size.py /tmp/gen/calvin-panda.yaml calvin-panda.yaml 640x480 "Steward's Cobot camera size 640x480; the benchmark's own size is 200x200 (merged_config static camera)"
python steward/benchmarks/robot_ports/tools/calvin_reach_probe.py $CALVIN_BASE jobs.json lift_red_block_table__r00 cv_reach.json   # in the CALVIN environment
python steward/benchmarks/robot_ports/tools/mask_envelope.py calvin-panda.yaml cv_reach.json calvin-panda.yaml
python steward/benchmarks/robot_ports/tools/metaworld_planar_profile.py /tmp/gen/metaworld-sawyer.yaml metaworld-sawyer.yaml
```
