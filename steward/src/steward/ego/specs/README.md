# Steward Ego Specs (Embodiments & Simulators)

Two orthogonal JSON databases decoupled for cross-embodiment and cross-simulator portability:

- `embodiments/*.json` — robot hardware properties (workspace bounds, arm DoF, orientation controllability, gripper box envelope, finger encoder semantics, self-point-cloud exclusion, camera mounts).
- `simulators/*.json` — benchmark/simulator protocol & quirks (port script, control frequency/`dt`, action interface, IK mode, camera upright flips, semantic spatial frame, hidden-goal tasks, known pitfalls).

## Embodiments (`embodiments/`)

| ID | DoF | Ori Ctrl | Mobile | Bimanual | Finger Mode | Width Check | Primary / Wrist Cam |
|---|---:|:---:|:---:|:---:|---|:---:|---|
| `franka_panda` | 7 | yes | no | no | `opening_sum` | reliable | `agentview` / `robot0_eye_in_hand` |
| `metaworld_sawyer` | 3 | **no** | no | no | **`closing_sum`** | **unreliable (use EIH+VLM)** | `corner` / `gripperPOV` |
| `robocasa_panda_omron` | 7 | yes | yes | no | `opening_sum` | reliable | `robot0_agentview_left` / `robot0_eye_in_hand` |
| `robotwin_aloha_agilex` | 6 | yes | no | yes | `opening_sum` | reliable | `head_camera` / `left_camera` |

## Simulators (`simulators/`)

| ID | Default Embodiment | Port Script | `dt` (Hz) | Max Steps | Semantic Frame (`front`, `right`) | Key Quirks |
|---|---|---|---:|---:|---|---|
| `libero` | `franka_panda` | `libero_port.py` | `0.05s` (20) | 600 | `+X`, `+Y` | dynamic `camera_to_base` (unset `STEWARD_PROFILE_PATH`); `tex_lit` sidecar; conda python |
| `libero_pro` | `franka_panda` | `libero_pro_port.py` | `0.05s` (20) | 600 | `+X`, `+Y` | prefer `env.language_instruction` over `task.language`; separate `LIBERO-PRO` paths |
| `libero_plus` | `franka_panda` | `libero_plus_port.py` | `0.05s` (20) | 600 | `+X`, `+Y` | `fog` mapsize patch >256px; `MAGICK_HOME` for `motion_blur`; noise on `agentview` only |
| `metaworld` | `metaworld_sawyer` | `metaworld_port.py` | `0.0125s` (80) | 500 | `-Y`, `+X` | `corner` 180° flip missing in `camera_to_base`; 8 hidden-goal tasks; `closing_sum`; `MW_LANG` needed for 46/50 tasks; `/ik` `site=None`; `.venv_mw` |
| `robocasa` | `robocasa_panda_omron` | *(TBD)* | `0.05s` (20) | 600 | `+X`, `-Y` | mobile base nav; egocentric left/right opposite LIBERO; dual shoulder cams |
| `robotwin` | `robotwin_aloha_agilex` | `robotwin_port.py` | `0.01s` (100) | 400 | `+X`, `-Y` | 14-DoF direct `qpos` (no TCP cmd); SAPIEN Vulkan; idle `/clock/wait` frozen |
| `calvin` | `franka_panda` | `calvin_port.py` | `0.0333s` (30) | 360 | `+X`, `+Y` | single static camera (10° FOV); PyBullet custom renderer |
| `maniskill3` | `franka_panda` | `maniskill3_port.py` | `0.05s` (20) | 200 | `+X`, `+Y` | SAPIEN3 renderer; `pd_ee_delta_pose` |

## Usage

```python
from steward.ego.specs import resolve_from_identity, get_embodiment, get_simulator
from steward.ego.graspnet_runtime import GraspNetRuntime

bundle = resolve_from_identity(port.identity(), benchmark_hint="metaworld")
planner_spec = bundle.embodiment.to_planner_spec(control_dt_s=bundle.simulator.control_dt_s)
rt = GraspNetRuntime.from_port_identity(port, sam_client, graspnet_client, benchmark="metaworld")
```

To add a new robot or simulator, drop a JSON file into `embodiments/` or `simulators/` following the schema above and call `reload_specs()` if running inside an existing process.
