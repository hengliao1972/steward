# Steward Ego Specs (Embodiments & Simulators)

Two orthogonal JSON databases decoupled for cross-embodiment and cross-simulator portability:

- `embodiments/*.json` — robot hardware properties (workspace bounds, arm DoF, orientation controllability, gripper box envelope, `max_width_m`, `flange_to_pinch_m`, `R_hand_to_tool`, finger encoder semantics, self-point-cloud exclusion, camera mounts).
- `simulators/*.json` — benchmark/simulator protocol & quirks (port script, control frequency/`dt`, action interface, IK mode, camera upright flips, semantic spatial frame, hidden-goal tasks, known pitfalls).

## Cross-Gripper Contact-GraspNet (CGN) Mapping

`graspnet_planner.py` maps Panda-trained CGN proposals (pinch center, `+Z` approach, `+X` opening) onto any parallel-jaw embodiment without retraining:

1. **Frame conversion**: `pinch_to_flange_pose` / `flange_to_pinch_pose` apply `R_hand_to_tool` and `flange_to_pinch_m` (e.g. Sawyer axis swap, RoboTwin `fl_link6 -> pinch` `+84.6mm`).
2. **Width filtering**: `adapt_cgn_candidates_for_embodiment` rejects CGN proposals exceeding `spec.max_width_m - width_margin_m` (protects narrow jaws like WidowX `5.2cm`, Sawyer `7.2cm`, ALOHA ViperX `7.2cm`). Wide grippers (e.g. Google Robot `14.37cm`) rely on `propose_geometric_grasps` using `spec.max_width_m` for objects wider than CGN's `8.0cm` training range.
3. **Dynamic OBB collision boxes**: `check_gripper_collision` uses `_gripper_boxes_local(width_m, spec)` driven by each embodiment's measured `static_boxes`, `finger_thick_m`, `finger_y_half_m`, and `finger_z_*` bounds.
4. **Fixed-orientation arms (`orientation_controllable=False`)**: filters out tilted CGN proposals exceeding `max_locked_rot_deg` from `R_locked`, snaps accepted rotations to `R_locked`, and enables controlled `fingers_only` soft-collision fallback only when strict collision yields zero plans.

## Embodiments (`embodiments/`)

| ID | DoF | Ori Ctrl | Mobile | Bimanual | Max Width | Flange→Pinch | Finger Mode | Width Check | Primary / Wrist Cam |
|---|---:|:---:|:---:|:---:|---:|---:|---|:---:|---|
| `franka_panda` | 7 | yes | no | no | `0.080m` | `0.000m` | `opening_sum` | reliable | `agentview` / `robot0_eye_in_hand` |
| `metaworld_sawyer` | 3 | **no** | no | no | `0.072m` | `0.000m` | **`closing_sum`** | **unreliable** | `corner` / `gripperPOV` |
| `robocasa_panda_omron` | 7 | yes | yes | no | `0.080m` | `0.000m` | `opening_sum` | reliable | `robot0_agentview_left` / `robot0_eye_in_hand` |
| `robotwin_aloha_agilex` | 6 | yes | no | yes | `0.090m` | **`0.0846m`** | `opening_sum` | reliable | `head_camera` / `left_camera` |
| `aloha_viperx` | 6 | yes | no | yes | `0.072m` | `0.000m` | `opening_sum` | reliable | `top` / `left_wrist` |
| `simplerenv_widowx` | 6 | yes | no | no | **`0.052m`** | `0.000m` | `opening_sum` | reliable | `3rd_view_camera` / *(none)* |
| `simplerenv_google_robot` | 7 | yes | no | no | **`0.1437m`** | `0.000m` | `angular_custom` | **unreliable** | `overhead_camera` / *(none)* |
| `franka_robotiq_2f85` | 7 | yes | no | no | `0.087m` | `0.000m` | **`normalized_0_1`** | reliable | `droid_shoulder_light_randomization` / *(none)* |

## Simulators (`simulators/`)

| ID | Default Embodiment | Port Script | `dt` (Hz) | Max Steps | Resolution | Semantic Frame (`front`, `right`) | Key Quirks |
|---|---|---|---:|---:|---|---|---|
| `libero` | `franka_panda` | `libero_port.py` | `0.05s` (20) | 600 | `128×128` | `+X`, `+Y` | dynamic `camera_to_base` (unset `STEWARD_PROFILE_PATH`); `tex_lit` sidecar; conda python |
| `libero_pro` | `franka_panda` | `libero_pro_port.py` | `0.05s` (20) | 600 | `128×128` | `+X`, `+Y` | prefer `env.language_instruction` over `task.language`; separate `LIBERO-PRO` paths |
| `libero_plus` | `franka_panda` | `libero_plus_port.py` | `0.05s` (20) | 600 | `128×128` | `+X`, `+Y` | `fog` mapsize patch >256px; `MAGICK_HOME` for `motion_blur`; noise on `agentview` only |
| `metaworld` | `metaworld_sawyer` | `metaworld_port.py` | `0.0125s` (80) | 500 | `480×480` | `-Y`, `+X` | `corner` 180° flip missing in `camera_to_base`; 8 hidden-goal tasks; `closing_sum`; `MW_LANG` for 46/50 tasks; `/ik` `site=None`; `.venv_mw` |
| `robocasa` | `robocasa_panda_omron` | `../robocasa/robocasa_port.py` | `0.05s` (20) | 600 | `256×256` | `+X`, `-Y` | mobile base mutex (`HYBRID_MOBILE_BASE`); accepts 4×4 `tcp` + `/ik` + `camera_to_base`; gripper auto-settles ≤20 steps; dual shoulder cams |
| `robotwin` | `robotwin_aloha_agilex` | `robotwin_port.py` | `0.004s` (250) | 800 | `320×240` | `+X`, `-Y` | 14-DoF direct `qpos`; `fl_link6→pinch` `84.6mm`; SAM3 cap 32 for 3 cams; SAPIEN Vulkan |
| `aloha` | `aloha_viperx` | `aloha_port.py` | `0.02s` (50) | 400 | `640×480` | `+X`, `+Y` | 14-DoF direct joints; port-only; `72mm` jaw width filter |
| `simplerenv_widowx` | `simplerenv_widowx` | *(TBD)* | `0.2s` (5) | 120 | `640×480` | `+X`, `+Y` | narrow `52mm` jaw (filter CGN); closed gap `8mm`, stroke `44mm` |
| `simplerenv_google_robot` | `simplerenv_google_robot` | *(TBD)* | `0.333s` (3) | 120 | `640×512` | `+X`, `+Y` | wide `144mm` jaw (geometric proposer for >80mm); angular fingers |
| `vlabench` | `franka_panda` | `vlabench_port.py` | `0.05s` (20) | 400 | `480×480` | `+X`, `+Y` | evaluator IK; dual external views; thin objects need high-res |
| `molmospaces` | `franka_robotiq_2f85` | `molmospaces_port.py` | `0.05s` (20) | 400 | `624×352` | `+X`, `+Y` | Robotiq 2F-85 `ctrl 0..255` (`normalized_0_1`); `87mm` width; 5 cameras |
| `calvin` | `franka_panda` | `calvin_port.py` | `0.0333s` (30) | 360 | `200×200` | `+X`, `+Y` | single static cam (10° FOV); missing `camera_to_base`; reach ceiling ~`0.70m` |
| `maniskill3` | `franka_panda` | `maniskill3_port.py` | `0.05s` (20) | 200 | `128×128` | `+X`, `+Y` | SAPIEN3 renderer; `pd_ee_delta_pose` |

## Usage

```python
from steward.ego.specs import resolve_from_identity
from steward.ego.graspnet_planner import plan_6dof_grasps, pinch_to_flange_pose
from steward.ego.graspnet_runtime import GraspNetRuntime

bundle = resolve_from_identity(port.identity(), benchmark_hint="robotwin")
spec = bundle.embodiment.to_planner_spec(control_dt_s=bundle.simulator.control_dt_s)
plans, stats = plan_6dof_grasps(cands, bg_pts, embodiment=spec)
T_flange = pinch_to_flange_pose(plans[0].T_grasp, spec)
```
