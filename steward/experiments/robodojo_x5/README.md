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

## Offline execution monitor

Run `./x5.sh monitor "$X5_ARCHIVES" monitor.json` with the XR planner dependencies and a new output path. The tool scans the group 1 development archives listed in `monitor_replay.py`. It reads saved feedback for staged `align` and `move` and for combined `hang` up to the first gripper command. It reconstructs an optional observer route at recorded carry poses. Its cost includes a return reserve. Keep the output private.

Each instruction starts a fresh monitor. The monitor reports `continue`, `local_recovery`, `needs_assistance` or `safety_stop`. A remaining wrist inspection can resolve a weak view. Repeated loss, conflicting geometry, inadequate progress or insufficient steps can produce a proposed request with the current evidence. Safety limits take priority. The tool never calls System 2, dispatches a motion or changes the score.

The first request or stop sets the alert time. Compare `label` with `baselineLabel` (immediate escalation on a weak tip view) and `delayedLabel` (allow one more observation during a wrist inspection). Lead counts control steps until the recorded receipt, including any cleanup. A successful receipt with an alert counts as a false alarm. Receipt outcomes and RoboDojo scores are attached after monitoring. Repeated layouts and retrospective thresholds limit these comparisons to diagnostics.

## Asking System 2 for a view

Use `--assisted` in place of `--staged` to enable `s1_assist` for X5. Rebuild the Steward DSH tools first. A qualified short approach without a confirmed recent orientation, loss of the opening at a safe entry pose or a verified return from obstruction can pause a grasp. The monitor uses these decision points in the staged controller. Some replay diagnostics, including the alternative observer cost at carry time, remain offline.

A paused job has `state="stopped"` and a request in its postcondition. Read a fresh `ego_state`. A stopped body, a terminal episode or a null `nextOp` ends the run. When `assistance` is present, return the request to the model for a separate decision. The model can call `body_stop`. For `awaiting_backoff`, the only motion available is an explicitly authorized 20 mm outward move. For `needs_assistance`, predict `s1_assist(stageArgs)` and execute a ready receipt once. Its arguments include the current request ID, epoch, grasp, held arm and opposite observer arm. Only the observer wrist can move. Neither gripper can be commanded.

The controller checks the path and reserve before offering an inspection. A request for orientation requires fresh depth corroborated across views or poses with the observing wrist participating. A successful response returns the phase to `observed`. Refresh state and authorize alignment and movement separately. An unverified recovery ends execution. Each grasp permits at most one explicit survey.

Use `--delegate-entry` to also require model permission when the entry planner calls for its usual optional wrist survey. This option implies assisted execution. An `authorize_survey` request tests the transfer of motion authority. It can occur before any obstruction. Its result reports the observer frame and the current evidence independently. A fresh center alone does not authorize rotation or release. Prepositioning and ordinary local corrections retain their existing rules.

In assisted mode, a completed approach can leave the opening outside the proposed 3 mm lateral limit. With a fresh direct observation of the same grasp, at most 2.5 mm uncertainty, 3–12 mm of exterior standoff and at most 6 mm of lateral error, System 1 can request `backoff_realign`. Only a separately authorized 20 mm axial withdrawal is available at this pause. The wrist can remain parked. The controller remeasures after retreat and requires new alignment and move receipts. The request does not increase the insertion tolerance. A second explicit withdrawal on the same grasp is blocked.

The experimental `--steady-lift` switch changes the rim contact before planning. The target is 2 mm inside the estimated rim and below it by the smaller of 36 mm and 48% of the measured height. The standard grasp uses a 4 mm inset and the smaller of 28 mm and 40%. Reach checks, clearance tests and the aperture estimate share the selected frame. Lift records include planned `rimDepthMM` and measured `gapDropMM` from the probe to the hold. Neither measurement certifies suspension.

With `--steady-lift`, an already parked wrist can help reacquire a displaced handle during exterior centering. When the original crop gives no direct candidates and the last measured center is over 18 mm from the initial estimate, search around the recent track for two opposing edges. Reinitialization requires current slices from both wrists at least 18 mm outside the tip. Their centers must agree within 6 mm and their opening widths within 4 mm. The second histogram offset does not count as another camera. Discard old surface patches and require new orientation evidence. This fallback cannot initialize a new track at the tip.

If that new center later disagrees by more than 6 mm and at most 14 mm with a closed contour in the observing wrist, the controller can check the contour once at exterior standoff. It uses the contour only to locate another depth crop. Both fresh wrist slices must also lie within 6 mm of that contour center. The grasp must have a two-view reference from the initial lift. `exteriorSeed` records whether the most recent track or a contour located the crop.

The experimental `--track-grasp` option measures the mug relative to the holding tool at each spatial observation. It fits a circle to the visible rim and locates both rails and the bend of the handle in calibrated RGB-D. The front camera can supply the handle for the initial lift reference. If the holding wrist sees only part of the handle, a simultaneous observation from the opposite wrist can complete it. A combined measurement has one vote. See `graspPose.views` for contributing cameras, `shiftMM` and `rotationDeg` for changes since the recorded reference, and `used` for acceptance by the tracker.

Without a valid lift reference the original tracker remains in control unless two consecutive dual-wrist surveys establish a new reference outside the pin. Both observations must place the aperture at least 18 mm outside the tip. The observer must translate at least 6 mm within 14 steps, the holding tool may translate at most 1 mm, and the aperture centers and widths must agree within 4 mm. This establishes a local reference tagged `survey` at the first of those two frames. It cannot recover earlier slip. During staging, a change of at least 8 mm or 8° can activate compensation. A dual-wrist measurement during a survey can also activate it when there is no current track. Recent, continuous pose changes transform the previous center, orientation and uncertainty before the new aperture observation is fused. Once active, both approach checkpoints require a current accepted measurement. Timing, insertion clearance, rotation checks, release authorization and RoboDojo grading are unchanged. The estimates depend on visible rim and handle geometry. They cannot establish successful suspension.

### Confirming tilt and recovering from a stalled approach

With `--track-grasp`, the observer wrist can fit the visible handle face from its own color-filtered depth points after shaft removal. The plane must span both ends of the handle and agree with the tracked pose within 6°. Two consecutive fits must agree within 4° across a relative baseline of at least 6 mm within 14 steps. The second frame needs an accepted, current measurement for the same grasp. `planeEvidence.basis` records `observer-baseline` for this confirmation. The two frames do not count as two simultaneous views. The original turn limit and clearance checks still apply.

When both `--assisted` and `--track-grasp` are set, either approach segment with verified XR feedback, a completed dispatch and less than 35% progress along the commanded displacement can produce `backoff_realign` with reason `approach_stalled`. The controller rechecks the grip and measures the aperture again. Both observations must place it at least 12 mm outside the tip and within the proposed lateral tolerance. The only motion available under this request is a separately authorized 20 mm axial withdrawal with the gripper held. The next alignment may take an 8 mm exterior step for another view. A fresh alignment instruction and a measured improvement in angle after a turn are required before approaching again. A second stall stops the attempt. These checks do not infer contact or successful insertion from motion failure.

If the observer is already parked and the grasp still has its independent survey allowance, an authorized withdrawal may expose a second decision for System 2. For a current tracked opening outside the pin, the controller checks lines of sight to the two rails, center and tip. If a rail is occluded, it searches higher viewpoints and checks both directions of the observer path. Only a new `s1_assist` receipt for `measure_orientation` can dispatch that change. The holding arm stays stationary. This consumes the original survey allowance. A successful survey must provide a current center and confirmed orientation. The observer's previous return route is preserved for the retreat stage.

### Avoiding unselected rack surfaces

The optional `--rack-clearance` flag keeps the original list of selectable hooks. It also retains supported depth points from the initial front view of the rack, including visible fragments too short to fit a hook. For points above 75 mm outside the fitted shafts and post, the controller requires at least three samples within 7 mm counting the point itself. It keeps one point per 3 mm voxel and applies a 4 mm radius. The same map is used for grasp and hook selection, wrist and camera clearance, observer planning and recovery. The planner checks each joint sample with the X5 camera housing bounds in the calibrated TCP frame. The initial map is recorded in `rack.json`. It cannot describe unseen surfaces or later changes such as a newly suspended mug.

### Confirming the opening after transport

With `--confirm-opening`, the controller can recover a lost track if the measured opening at entry dropped below 65% of the post-lift width. During the observer's outbound and return motions the holding wrist must see the opening twice, at least 25 mm outside the tip. Each measurement must agree with the post-lift width within 4 mm and with a separate depth fit from the same image within 3 mm. Both frames must agree on center and width within 3 mm. The holding tool must stay within 1 mm and its jaw gap within 0.5 mm between those frames. A competing observation from another camera with an estimated deviation below 4 mm prevents this fallback.

The controller starts a new track with the current direct measurement from one wrist. It records the four steps and widths in `openingRecheck`. This check does not establish orientation or authorize insertion or release. Both experimental flags are off by default.

### Registering sparse handle edges across frames

`--fuse-grasp` enables `--track-grasp` and adds an experimental two-frame fallback. A complete current measurement takes precedence. Each candidate needs a fitted rim, contributions from both wrist cameras and at least 12 points on each edge of the opening. The controller aligns the rims and handle directions in the holding tool's frame and keeps the newest point in each 0.65 mm voxel. It fits the opening again and still requires at least 24 points on each edge. The two frames produce at most one measurement.

Both observations must be from the same grasp, at most 14 steps apart, at least 20 mm outside the tip, with a relative wrist displacement of 6–65 mm. During an observer survey the holding tool may move at most 1 mm. During exterior centering or after a pivot, an active track allows up to 32 mm of motion with additional checks on rotation, slip and width. The fallback is disabled at the tip, during insertion and at release.

With `--assisted`, a `tracking_lost` request without a reference may quote `view.maxFrames=4` and reserve up to 36 extra steps. DS authorizes the observation with one `s1_assist` call. The observer can continue past two frames only if a candidate needs independent confirmation. A complete first view followed by a sparse view allows just one more capture to complete a separate pair. Every additional 12 mm upward move and return path is checked again. Confirmation needs a new complete measurement or a second pair with no shared frames. A failed survey gives no permission to advance or release.

In the spatial log, `graspPose.currentEdges` gives the two edge counts before registration. `fusion` records the source steps, motion and retained voxel counts. `edgeCounts` gives the fitted counts and `used` says whether the tracker accepted the result. Check the terminal RoboDojo score separately.
