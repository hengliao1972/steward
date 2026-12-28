# Joint grasp and hanging planning for RoboDojo X5

English | [中文](README.zh.md)

This simulation experiment connects Steward Ego to the XR-Harness RoboDojo adapter. System 1 proposes rim grasps, checks the lift and insertion path, estimates camera coverage and assigns distinct free hooks to the remaining mugs. DeepSeek Flash with low reasoning effort chooses the sequence, arm, grasp and hook. The experiment uses observed RGB-D and joint feedback. Only RoboDojo scores the terminal state.

## Offline checks

Use Python 3.12 and XR-Harness revision `6865484c`. Run these commands in this directory. Neither credentials nor a running simulator are needed for the checks.

```sh
export XR_HARNESS_ROOT=/absolute/path/to/xr-harness
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHON="$PWD/.venv/bin/python"
./x5.sh test
X5_ARCHIVES=/absolute/path/to/steward-ds ./x5.sh test
```

The second command with `X5_ARCHIVES` enables replay tests using archived `ds08-random` and `spatial-01` through `spatial-08` directories. These external fixtures contain camera captures, calibration, planning receipts and action logs. Without them, unittest reports the replay cases as skipped.

## Simulation

Build Steward DSH with its workspace dependencies, initialize the robot-1 Ego profile, and set `DEEPSEEK_API_KEY` in the shell. The runner uses XR-Harness `var/site.json`, a dedicated `spark-robodojo` simulator on loopback port 50059, and the `hang_mugs_random` task with an 800-step limit. It does not start the simulator. Use an idle initial or terminal episode. The command resets that episode, starts recording and sends simulated motion commands.

```sh
./x5.sh run --episode "$CURRENT_EPISODE_ID" --step 0 --group 1 --seed 13 --output runs/example
```

Use the current episode ID, step and evaluation group. The seed selects the new layout within the configured group. Every run needs a new output directory. It stores a controller snapshot, checksums, decision log and sensor captures. The XR recording files remain on the simulator host. Read the final result in `layout-13/evaluation.json` for this example. Keep runs private.

## Instruction flow

The launcher enables `STEWARD_SYSTEM1_TOOLS=1` for the child process. Select an `ego_state.pickOptions` entry, use its `pickTarget` and `arm` with `s1_pick`, and execute a ready receipt once with `skill_run`. Read the new state. For `s1_hang`, use `selected.mug`, `selected.arm` and `selected.hook`. The controller rechecks the entry against the measured joints and updates the approach using fresh depth. A release records a gripper action. The simulator determines whether the cup stays suspended.

The search has time and candidate limits. Predicted camera coverage can disagree with the views accepted by the tracker. A small lateral error gives no guarantee of angular alignment. The collision checks use sampled geometry and are suitable only for simulation.

## Separate motion instructions

Add `--staged` to the run command to use six X5 instructions. Rebuild Steward DSH after changing the instruction catalog. The default command keeps the combined `s1_hang` workflow. Both modes use the same camera data, XR motion dispatcher and RoboDojo terminal score.

Select a published `s1_pick` option. For each subsequent instruction, refresh `ego_state`, copy `stageArgs` for `nextOp`, predict and execute one ready receipt. The arguments bind the target, arm, hook, grasp and stage epoch. Even a stationary observation invalidates earlier receipts. Stop when `nextOp` is null.

| Instruction | Effect |
| --- | --- |
| `s1_observe` | Measure the held aperture without moving. |
| `s1_align` | Approach the shaft tip. Use `coaxial` with a wrist turn limit of 0–8° or `center_on_axis` with zero turn. The outer standoff is 25–35 mm. |
| `s1_move` | Keep `preserveGrasp=true`. Move inward to a depth of 18–25 mm or move outward by 12–24 mm once and repeat alignment. |
| `s1_release` | Add `allowRelease=true` only for phase `through` with `releasePermitted=true`. |
| `s1_retreat` | Withdraw the open hand and return home. |

An inward move normally sends one continuous insertion target. Its optional `constraints` accept `maintain="coaxial"`, `maxLateralErrorMM` (0.5–5, default 3), `allowBackoff`, `allowRotation` and `maxRetries` (0–2). The controller checks lateral offset at the stroke boundaries using the tracked center and measured tool pose. It does not measure offset continuously. A confirmed shortfall can trigger reobservation, axial withdrawal and replanning only with explicit backoff permission, remaining retries, a shallow position, fresh tracking, stable grip, clearance and sufficient steps. A recovery turn also requires rotation permission, a nonzero alignment limit and confirmed plane evidence. Omission disables both recovery motions. Omit constraints for outward moves. A completed stroke records motion only. Release requires a separate receipt.

With `X5_ARCHIVES` set, the staged replay tests use `isa-02-fix/layout-05`, `isa-02/layout-21` and `isa-02-repeat/layout-09` when present. They fix recorded grasp choices, compare each command before using its saved feedback and preserve failed action receipts independently of the final score.
