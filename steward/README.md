# Steward

English | [中文](README.zh.md)

For `steward-bot`, `place` with `flip: true` turns the held object over before release on either a support or the floor. The default roll cap permits a half turn and is intersected with the robot model's declared joint limits; explicit narrower caps remain effective. Floor rotation checks the extension, wrist rotation and lowering path from measured joints. An unreachable path is rejected before execution; a successful floor placement does not silently discard `flip`.

The RSI programmatic profile can use the `rgbd_video_gen` and `NovelAnything` skills for remote novel-view synthesis. `scripts/setup-dsh-profiles.sh` (Linux/macOS) and `scripts/setup-dsh-profiles.ps1` (Windows) install both into the robot profile; on Windows, `scripts/setup-rgbd-video-gen.ps1` and `scripts/setup-novelanything.ps1` add them to an existing one. See the [rgbd_video_gen guide](dsh/packages/dsh-bundle-rgbd-video-gen/README.md) and [NovelAnything guide](dsh/packages/dsh-bundle-novelanything/README.md).

Model evidence uses the existing `head_camera`. Continuous recording samples in simulation time with measured robot odometry and encoders; target gripper views use robot-owned forward kinematics. Snapshots retain the head/wide cameras and their individual calibration, layout, field of view and perception responsibilities. These capabilities do not install SLARM or extra cameras.

See the [perception model skills guide](docs/novel-view-generation/README.md) for copyable robot prompts, camera conventions and package responsibilities.

Steward is an embodied robotics system built on DeepSeek Harness. See [steward.md](../steward.md) for the design, its “13. Implementation Progress” section for progress and launch commands, and [13.7](../steward.md#137-phase-1-感知方法与泛化) for Phase 1 RGB-D geometry, classification and generalization.

Cobot object loads are tracked per physical gripper. An explicit `arm` selects the working hand without releasing the other hand; `self.holdingByGripper` reports both attachments, while `self.holding` reports the working hand. Opening one gripper releases only its load and carried contents. Drawer-handle following remains limited to one working hand; release a held handle before switching arms.

A held-driver `drive_screw` plans from the grasp-relative bit endpoint using the same tool rotation as Piper IK. It searches wrist yaw and bit-down roll within `EsimConfig.drive_yaw_offsets`, `drive_roll_candidates` and `drive_max_tilt`, checks the approach, press and reverse withdrawal from physical encoders, and executes the checked waypoints while retaining the driver. A feasible receipt checks kinematic continuity; task success still requires an independent observation of the screw.

## Quick start

Use the [robot test scenarios](docs/robot-test-scenarios/README.md) to compare perception, manipulation, and navigation in simulation.

See [Steward defaults and optional settings](docs/opt-in-flags.md) for perception and manipulation behavior, screw-board scoring, and the simulation settings that affect comparisons.

World reports scores for the seven tasks below through `GET /wca/goal`. Published goals take precedence. Steward supplies missing checks for recognized household tasks in memory. It also supplies an instruction and goal for a legacy Merom record missing both. The final state must persist for 0.25 simulated seconds. Editing the world invalidates the episode.

| Scenario | Success conditions |
| --- | --- |
| `phase0-kitchen` | Release the upright cup directly onto the table. |
| `phase0-shuttle` | Move the bowl from the cabinet to the empty sideboard first. Alternate items into the next empty station. After six transfers the cup must be back on the table and the bowl on the cabinet. |
| `phase0-chores` | Arrange the five items by footprint in a row along the table, smallest at either end. Nest the bowls on the sideboard and stand the glass and mug there. Exchange all drawer contents and close both drawers. |
| `cobot-table` | Use one gripper at a time, place the bowl on the plate and park each arm used. |
| `cobot-kitchen` | Nest the bowls largest to smallest on the table and leave both drinking vessels there. |
| `cobot-errand` | Carry the bowl to the counter, raise the lift there and release the upright bowl on the counter. |
| `merom-house` | Drive straight for about 1.2 m along the left side of the prep table and stop in front of the long brown sofa. |

Size order uses the horizontal area of each physical bounding box. Areas within 1% count as ties. The arm and lift checks in `cobot-table` and `cobot-errand` require `cobot-magic`. Selecting another body leaves these two tasks unscored.

The shared robot Harness session belongs to the scenario’s first robot; thinking previews and full-text reads use that robot’s actual ID. Other robots do not inherit its session.

The optional [segmentation-assisted CPU localization experiment](docs/localization/README.md) uses RGB-D, semantic masks and an EKF. Add `--localization-experiment` to `steward up` or a compatible pytest motion case to enable cumulative odometry drift and fused-pose feedback together. Use `--odom-drift` or `--apply-localization` to enable one independently. Both default to off.

The isolated localization comparison runs with `python -m pytest tests/test_localization_loop.py -q -s` from this directory. Three fixed seeds drive the base around the furnished kitchen aisle and back, comparing zero drift with `PerceptionConfig(odom_scale_error=0.01, odom_yaw_drift_per_m=0.005)` (+1% translation scale and 0.005 rad heading drift per metre). Both retain the default instantaneous noise. Drift integrates physical motion at each simulation step, is shared by body sensor reads and RGB-D headers, and resets with the episode; both drift settings default to zero. Reported sensor sigma covers instantaneous noise only, not accumulated calibration bias. Each pytest temporary directory contains `report.json` and `trajectory.csv` with errors, actual travel distance and loop closure. The same waypoints can produce different travel distances because the scripted actuator route reads odometry; this is not autonomous navigation, visual registration or SLAM, and ground truth never corrects Ego pose.

Face matching captures copied robot observations at one recorded world instant, then releases input scheduling and the world-clock hold before correlation. State queries can run during correlation. Closing the HTTP connection cancels calculation between pieces and quarter turns; acquiring the observation snapshot still completes. Results retain the snapshot timestamp and reference pose, so observe again if objects moved. `/ego/inputs` records snapshot acquisition, including requests later cancelled, and is not a completion log.

To diagnose puzzle face matching on a running Ego API, spread the pieces and let the robot observe them and the lid, then stop other agent/tool requests and run `python3 steward/scripts/diagnose_match.py --api http://127.0.0.1:7420 --output /tmp/match-diagnosis.json` from the repository root. The standard-library script discovers `puzzle_piece` IDs and a unique `lid`, measures three state-query baselines, then tests a 15-second match deadline and a separate disconnect after 2 seconds. `--px 32` increases matching resolution; `--reference ID` and `--entities ID ...` override discovery. It does not move the robot. JSON includes responses, concurrent and post-disconnect state latency, and applied input counts; failed recovery, unconfirmed settlement after disconnect, or invalid returned matches exit with status 2 and stop further matching. A false observation does not establish a fix, and HTTP evidence cannot establish continuous CPU computation. The API must be a direct HTTP origin, without a path prefix; each recovery probe waits up to `--recovery-timeout` seconds (default 120), so total runtime can exceed that limit.

```sh
uv sync
.venv/bin/steward demo          # 构建厨房并运行「把杯子放到桌上」，按 World State 判定成败
.venv/bin/steward up --scenario phase0-shuttle --no-dispatch-task   # 常驻运行世界与机器人，搬运交给下面的 shuttle
open http://127.0.0.1:7400/console   # 浏览器控制台：斜视主视图、相机、地图、指标、控制
.venv/bin/steward shuttle --api http://127.0.0.1:7420 --steps 6
./scripts/check.sh              # Python 测试、DSH 插件编译与测试、组合配置快照比对
.venv/bin/steward build-kitchen # 机器人模型改动后（如头部加装的广角相机）重建默认场景
```

Use **包围盒** beside **World State** to select an object and display its oriented bounding box as a dashed outline. Use **碰撞体** to overlay the selected object's active MuJoCo collision geometry in cyan.

The `steward shuttle` command exits after six transfers by default. With `--steps 0`, press Ctrl+C to stop it. The `shuttle` mission checks which surfaces are occupied before each move. When the estimated drawer overlaps an object on the cabinet or sideboard, the mission counts the object on the furniture if its center lies above the top and within the top’s footprint.

The `chores` mission uses a short push when the drawer protrudes by more than 2 cm but less than 5 cm. After a push it checks the 2 cm limit on slide travel, subtracting the 3.5 cm handle overhang included in Phase 0 detections. When the tracked item changes both category and color, the mission looks again at its planned position and checks its size, category and color before picking it up.

Focus either preview with a click or Tab: WASD moves the shared view horizontally, Shift accelerates, dragging turns in place, and scrolling zooms. Release the keys, leave the preview or press Escape to stop. Presets recenter the view. These controls do not move the robot or its sensor cameras.

In console chat, select **Sys-2** under **模型** to send the current conversation, tool results and images to `https://linxlab-research.com/3dvlm/generate` without an API key. Set `STEWARD_SYS2_BASE_URL` to use another service root. The browser remembers separate choices for World, robot-1 and RSI. HTTP clients can send `"model": "sys-2"` to `POST /console/chat`. Sys-2 runs with thinking off. Its experimental tool support converts a single JSON decision into a tool call for the selected profile to validate. If the reply is incomplete or names an unavailable tool, the adapter rejects it before execution. Try a shorter English instruction or switch models. For HTTP errors, the console shows the status code and a short service message when available. If the context limit is exceeded, start a new conversation or switch models.

The robot-1 console's current-thinking panel labels each block with its model step, separates the text from subsequent tool calls, and highlights the latest step. The highlight identifies the latest recorded step, not whether the model is still generating. Blocks up to 2,000 characters appear unchanged; longer blocks show the last 2,000 characters with a truncation label and expand/collapse controls. Full text loads on demand from `GET /console/thinking?robot=<id>&entry=<id>`; expansion survives polling for the same entry and clears when that entry leaves the visible window. A failed load retains the preview and offers retry; episode resets exclude old sessions from full-text reads too.

The chat turn budget includes sending the prompt to the Harness process. When the operator cancels a robot turn, Steward requests a motion stop before handing back robot control.

The robot has two head RGB-D cameras: `head_camera` looks ahead; the short-focal-length `wide_camera` sees the nearby worktop and gripper. Both contribute to perception; see [steward.md 13.8](../steward.md#138-机器人本体的双相机).

In `phase1-sam`, the console's SAM segmentation panel shows each camera's latest completed keyframe with coloured instance masks, category scores and source simulation time. It uses the merged and cropped SAM results before depth filling and peeling; instance numbers belong to that frame, not persistent tracks. Preview reads do not invoke SAM. Failures retain the last completed image with an error; phase changes and episode resets clear it. `GET /ego/segmentation?camera=head_camera` serves the preview, relayed by `/console/segmentation?robot=w:robot-1&camera=head_camera`; `after=<frame-id>` omits unchanged image pixels.

`ego_predict` accepts `arm: "L"` or `arm: "R"` for `cobot-magic`. Prediction uses that arm’s geometry, and executing the receipt selects the same physical arm and gripper. Omitting `arm` retains the working arm, initially L. Predictions do not switch a running skill. Each gripper retains its own object load; release a drawer handle before switching arms. Single-arm bodies reject an explicit arm selection.

In Phase 0, Cobot Magic and AgileX USD use measured dimensions to distinguish a lid from small pieces, grasp the outer rim and reserve space for pouring. When the fingers straddle the rim, they can take a piece inside only when the pinch point is over it and the fingers reach its top. If the lid is closer than the arm's minimum reach, the base backs up before the arm extends. For a precise rim grasp, the arm uses the tracked box position and verifies its reach and wrist pitch before closing. When pouring, the arm raises the far edge as well as the side edge to keep the box clear of the table. The planner keeps position uncertainty in collision checks. It can change where it turns or approach a drawer directly when already aligned and the entire path is clear.

The Cobot head camera origins sit 0.33 m ahead of the base centre, beyond the lift carriage’s forward collision extent. Their base-fixed calibration keeps tabletop detections available while the carriage crosses camera height. Rebuild saved Cobot scenes to use the updated mount; previously captured camera evidence keeps its recorded calibration.

In `phase1-sam`, either Cobot gripper's opening, holding or handle-holding state can request a near-camera keyframe. Between segmented frames, robot state updates retain both grippers' feedback and move a held load with its holding arm.

The `cobot-magic` arms start with joint1–joint6 at zero radians and their fingers open. The `cobot-magic` grippers use simplified palm, guide, slider and finger geometry. Their fingers extend along the tool axis and open symmetrically to a 100 mm inner aperture; the grasp point lies between the pads, 5 mm behind the tips. These visual primitives are not manufacturer CAD or contact-based gripping.

The `cobot-magic` arm/lift geometry follows manufacturer `robot.usd`; the [embodiment profile](embodiments/cobot-magic.yaml) records coordinate mappings, unit assumptions and retained simulation approximations. Runtime assets come from `src/steward/assets/cobot.py`, not the descriptive YAML. See the [migration guide](../docs/upgrade-guide/v0.2.2-alpha.2/cobot-lift-coordinates/guide.md) for saved scenes and raw lift commands.

AgileX preserves its arm posture until docking succeeds. Placement checks the required wrist orientation and IK continuity from measured joints; these checks do not replace full collision or dynamics planning. After successful work, both empty arms return their six joints to zero before the job completes, leaving lift and fingers unchanged. A held object or handle prevents homing; failures and cancellation do not initiate it. Homing failures are reported separately from the completed action.

Passing `--misnames-config ''` disables name mappings. A switch to `phase0-misnamed` without a mapping is rejected, and the running world and later episodes retain the previous phase.

## World cameras and appearance

New Worlds use textured meshes for the console, robot cameras, previews and recordings. RGB, depth and instance IDs use the same geometry. Assign a physical Ascend card with `NPU_DEVICE` to use [T4](npu/validation/T4-GL8.md) by default. Without a card assignment World uses MuJoCo. Use `--appearance flat` for primitive colours. Switching appearance in the console only affects the observer. Fitted scans are cached by source path, file contents and fitting parameters.

For the shared gallery, run `export STEWARD_BENCH_ROOT=/mnt/sfs_steward/steward-benchmarks` or set it to your trusted installation. Steward reads scans from `sources/steward/assets/visual/` and scenarios from `sources/steward/data/` under that root. Generated meshes go to `$XDG_CACHE_HOME/steward/meshes/` or `~/.cache/steward/meshes/` outside the installation. From the inner `steward/` directory, run `PYTHONPATH=src:npu/src python scripts/render_world_gallery.py --root "$STEWARD_BENCH_ROOT/sources/steward/data" --out previews` to export one JPEG and JSON record per scene. The gallery supports `t4`, `npu_tex` and `mujoco`. Select experimental backends such as `STEWARD_RENDER_BACKEND=npu_hybrid` only for manual World runs.

Without a mount, run `PYTHONPATH=src:npu/src python scripts/render_world_gallery.py --out previews` from the same directory. The gallery covers 41 scenes, including 34 built-in Worlds, three standalone tasks (`open-cookware-stow`, `open-fruit-sort`, `open-table-declutter`) and four fixed kitchens. Remove the `-open` suffix from paired scenario names in older scripts. Specify scene names to download a subset. Omit `--resume` after an asset update to regenerate existing images.

## RSI controller

The setup scripts load the RSI controller from `@steward/dsh-bundle-doro` for both profiles. The profiles share the Ego Runtime client, safety policy and decision recorder. Use `--rsi-mode native` for the `rsi` profile with one native decision per model request. Use `--rsi-mode ptc` for the `ego` profile to compose robot tools through `run_code`. The controller presets `rsi` and `robot-1` select native and programmatic mode respectively. With neither option, `steward up` retains the programmatic default. Switching modes starts a new episode. The profiles keep separate sessions and workspaces.

From the inner `steward/` directory run `./scripts/setup-dsh-profiles.sh` (Windows: `./scripts/setup-dsh-profiles.ps1`). Configure the key for the selected model in the server environment or `steward/.env`: `OPENAI_API_KEY` for OpenAI, `DEEPSEEK_API_KEY` for DeepSeek, or `GEMINI_API_KEY` for Google Gemini. Gemini also accepts `GOOGLE_API_KEY`, which takes precedence when both Google keys are set. RSI defaults to `gpt-6.2-sol`; set `RSI_MODEL` to change it. The four featured OpenAI models use Responses and the other OpenAI presets use Chat Completions. Set `RSI_OPENAI_BASE_URL` for an OpenAI gateway. Gemini uses native streaming GenerateContent with function calls. Set `RSI_GEMINI_BASE_URL` for a Gemini gateway, including the API version (default `https://generativelanguage.googleapis.com/v1beta`). Server environment variables take precedence over the file. Console chats use Node in `var/runtime/bin` when present, otherwise the service’s `PATH`. Launcher failures appear in the chat.

```sh
.venv/bin/steward up --rsi-mode native --scenario test-size-select --no-dispatch-task
```

Open the printed console address, select the robot chat and send the task. With automatic dispatch enabled, the controller receives the scenario task on load. Select **智能体** and click **加载** to change controllers. A switch ends the current robot turn and starts a fresh simulation episode. RSI defaults to `phase1-sam`. It segments unmasked RGB-D snapshots with the SAM3 service in `config/segmentation.toml` and reuses each snapshot until motion or a camera refresh. A segmentation failure invalidates the snapshot and reports the error. Use `--phase phase1` to select the built-in simulator’s anonymous masks. Its profile, sessions and workspace live in `var/dsh/rsi/`. Use `--rsi-harness` for another DSH home or `--rsi-policy <file>` to evaluate a saved plain-text policy.

The RSI console lists each model call in session order, with its turn, step, full response text, tool names and original argument strings. Calls appear as they finish, including interrupted and incomplete attempts. Refreshing restores the record. After a console restart, the most recent session is available until a new conversation begins.

A task runs in one simulator instance. RSI reads the identified body’s sensors, joint limits, working arms and supported motions at startup. Each model call selects one of `Plan`, `Explore`, `Reflect`, `Observe`, `Execute` and `Exit`. Plan previews an ordered `actions` array. The `navigate` action requires `x` and `y`. If you omit `yaw`, the final heading defaults to the current heading. Execute submits the array to the same instance and returns its completed action count and the one-based index reached. The result includes encoder and hand feedback when available. A failed or stopped action can have partial effects. Read the encoders and hand state with Observe before continuing. Multiple calls in one reply are rejected together. Saved policies should refer to these six decisions.

Plan accepts an optional `verify` check for alignment, decreasing distance, holding, placement or surface contact. Execute inherits the check from the latest feasible Plan when its ordered actions match. The result includes the plan step, remaining calls and evidence (`met`, `not_met` or `unknown`). The mobile arm reports its measured pinch point in base coordinates. A block records hand samples after gripper commands. Missing contact feedback, occluded tracks and inconclusive position estimates produce `unknown`. Repeated unsuccessful checks with unchanged evidence prompt the agent to change its measurement. For a placement check, omit `toleranceM` to accept any observed position on the named support, or set it to require proximity to the support center. Split delivery and pickup at another station into separate blocks. After release, use `Observe({"source":"state","verify":{"kind":"placed","target":"e:4","support":"e:9"}})` to recheck placement from Ego tracks and gripper feedback. Replace the example track IDs with the observed object and support.

During Reflect, the model can name a skill for the current task with `distill: {"name":"release-on-tray","when":"The held cup is over a visible tray.","steps":[6]}`. Each step refers to a successful Execute block with a measured outcome. The model selects one example per stage in the order of reuse. A later placement check can confirm the recorded release. Reflect can confirm a printed tile against the grid. Reflect returns `taskSkill.stages`, or `skillIssue` if it cannot save the selection. For one stage, pass its name to `Plan.skill`. For multiple stages, select a one-based `stage` and check the result between stages. Supply fresh numeric and vector `values` in the listed parameter order. Automatic transfers use the current grid. Each feasible plan runs once through Execute. Skills expire when the next task starts.

RSI v8 compares confirmed results within a turn. A placement check establishes the object and its support. Subsequent state observations can show it on a different support. Registered positions supply independent alignment checks. In `progress`, `gained` records first confirmations, `missing` means the measurement is inconclusive, `lost` records a measured regression, and `restored` records a repair. Losing the same result again after repair without a new confirmation in that group raises `cycles`. An identical block with an unknown outcome can also trigger review across intervening motions.

When RSI binds to RoboTwin (`robotwin-aloha-agilex`), it defaults to v11 and loads the dual-arm policy and experience from the third train-only RSI iteration. Set `RSI_VERSION=v9` to reproduce the previous execution and feedback behavior. Use `--rsi-policy` or `--rsi-experience` to override either file. Plan and Execute use the same calibrated arm model. RoboTwin’s `head_camera` and the LIBERO v10 `agentview` measure objects in the robot base frame. They include `surfaceZ` when a support plane is visible. A region found by geometry alone has `maskId: null` and category `unknown`. Flat markings use `kind: "marking"`.

The LIBERO RSI v10 experiment uses v9 observation and execution feedback. The single-arm Panda accepts only base-frame `move_tcp` and `gripper` actions. Plan checks explicit actions and Execute uses the returned planStep. After failed motion, Reflect compares expected and measured results, Observe supplies fresh evidence and Explore proposes a testable change. The last of 100 model calls is reserved for Exit. With LIBERO v2 and the RSI profile installed, run `python rsi/experiments/libero_v10/batch.py var/libero-run train` from `steward/`. Replace `train` with `validation` for validation.

RSI defaults to v11 on the RoboCasa PandaOmron (`robocasa-panda-omron`). It uses the v10 Plan and Execute workflow with a 100-call default budget including Exit. The benchmark uses the two side cameras and the wrist camera with a 12-category SAM3 vocabulary. A single `contact` action can press a button, lower a lever, push a drawer or swing a door shut. All three cameras report object positions in the robot base frame at exposure time. RSI can combine `gripper` and `move_tcp` to approach a measured surface. Use a fresh observation to check nonterminal results. Set `RSI_VERSION=v11` to select this profile explicitly. The default is DeepSeek Flash with low reasoning effort when no model is selected.

In RoboTwin and RoboCasa agent benchmarks, RSI v11 checks the verdict for the active episode during motion. RoboTwin publishes the verdict after each joint or gripper command. Success ends the block immediately, even if the arm has yet to reach its requested pose. RoboCasa [waits for the scene to settle](benchmarks/robocasa/README.md) after the first success. Both skip any remaining actions. When the agent releases control, the runtime stops its executor without sending another motion command. `Execute` then returns `state=succeeded` with `postcondition.taskCompleted=true`. The action index and count of fully executed actions preserve the actual progress. The next request offers only `Exit(reason="completed")`, even on the last budgeted call. The agent writes its own first-person summary of what it achieved. A finished motion, a step limit or an HTTP 409 alone cannot trigger this path.

Other bodies default to v8. For v9 printed-tile transfers, set `RSI_VERSION=v9` on the World process and pass `--rsi-experience config/experience/图案拼片配准与转移/v9.txt`. The same print measurements and transfer requests serve both motion interfaces. Plan offers transfer when fine navigation, checked grippers and either sliding joints or selectable arms with base-frame pose control are available. Pose control searches separate pickup and release positions and compensates for base turns at the wrist. The motion settings control the candidate distances, approach angle and number of full previews per grasp point. Ego checks the combined route and inverse kinematics before pickup. Reflect checks the result in a new exposure. After moving a misgrasped tile, Reflect can offer another test lift. Pouring still requires a measured rise of the rim. Memory records the available controls and decision parameters.

When recovery requires Explore, take a new observation before describing a changed approach, or use an Explore measurement or approach comparison. A description alone leaves motion blocked. If repeated losses share an approach, Plan and Execute reject a matching retry until another result in that group is newly confirmed. Choose another approach or advance an independent goal. For comparable pickup commands, `retryPositionM` in the RSI profile sets the distance tolerance in command coordinates (default 0.02 m). Changing only the destination does not change the pickup. A warning identifies suspected steps. Occlusion and changing track identities can make the cause uncertain.

Run `./scripts/launch-rsi-toy.sh 7407 17` from the inner `steward/` directory to start a separate, idle toy assembly console. The arguments are the console port and random seed. Each launch creates a fresh world and RSI history in `var/rsi-toy-v7-*`. It selects `steward-bot`, the v7 policy and experience, `STEWARD_ASSEMBLY_PROFILE=toy`, `STEWARD_FASTEN_MODE=driver` and `STEWARD_NOSLIP=5`. Set `RSI_MODEL` to override the launcher’s `deepseek-flash` default. Send the task from robot chat.

For manual startup, load `--rsi-policy config/experience/玩具逐件装配与紧固/policy.txt` and `--rsi-experience config/experience/玩具逐件装配与紧固/experience.txt` with the same body and environment settings. With snapshot cameras, a named Observe returns the assembly features of each entry in `objects` in Ego map metres. Use the latest `observationStep` and `regionIndex` in `Plan.fit`. Motion or another camera observation invalidates the reference. On a complete region, `upRims` lists upward rim candidates and `rimPair` identifies two similar, level rims. Check the part’s identity and support before deciding to turn it again.

The v7 toy experience starts with `Observe(source=sensors, camera=wide_camera)` to locate both tables. On a body with the wide, head and hand cameras, choose an operation with `Plan.work`, for example `Plan(expected="Inspect the car table", work={kit:"car", operation:"visit"})`. A work operation previews one motion block. Review its actions and run it with `Execute(planStep=…)`. The new head exposure appears in `work`. If the result includes `readyPlan`, check the next block and use its step for a separate Execute. `work.consider` suggests a new operation after a sequence ends. With `rsi-tools.config.work.offerFastening` enabled, a seated part or a parked driver can produce `readyPlan.screwPickup` for an open hole on that part. Check the measured hole, previous head and loose screw before approving the pickup. Each motion still requires Execute. Refresh the view when evidence is missing. The RSI bundle sets aisle clearance, raised-part detection height and roll approach angle under `rsi-tools.config.work`.

Choose `driver` with the destination kit to move the shared tool. Use `turn` with `rollDeg` to expose a face and `wheel` for a single wheel. For `kit:"plane"`, use `wing` on the top face, `brace` to stack the two movable reference boards for support during inversion, then `gear` from the side with the belly facing up. Run `fasten` once per hole before starting the next part. A standing head permits a driver pickup without inserting a new screw. An unchanged protruding head with a new tip measurement can prompt one additional press preview. Compare `pressReview` on withdrawal and after parking the driver. Check retention after turning each toy upright. Camera evidence alone cannot certify a connection.

For toy assembly, `baseYaw` records the base heading in radians at camera exposure. A wheel pickup near a completed fine dock can use that heading and matching stationary features to correct the wheel target. A deep screw near the outer edge of the car table can prompt a side approach. On the final car quarter turn, `wheelsDownRollDeg` gives the direction calculated from the raised wheels and the selected grasp axis. Check `visibleWheelEdgesAtTable` from another angle if needed. Only visible edges count. During screw insertion, a synchronized pinch and a completed fine dock can refine the target. When the head is obscured, an `inspect` preview moves to another viewpoint. If the head disappears after tool pickup, `missingHead` permits parking the driver on a clear patch. Check the hole again before taking another screw.

A screw can fall outside the landing gear while the robot fetches the driver. If one rim remains open and a displaced upright screw and the other low cap are visible, inspect the source region and `openRimM` in `work.recovery` on a new `fasten` preview. Check both ends after pickup. If the tip points up, `orient` previews a half turn while the arm is raised. Approve it separately. The next exposure must show the narrow end below the pinch and the same open rim before insertion. A separate manual wrist command invalidates the original grasp measurement. Recheck the part if a preview stops.

Each `Plan.fit` stage previews ordinary actions. After lifting, `mate` registers two observed rim pairs by centre and angle, and `stack` places a thin plate on another plate. With an empty hand, choose `lift` for a flat part, `roll` for a body or `stand` for a shaft. For a horizontal shaft, set `tipEnd` to the working end’s zero-based index. Execute the feasible plan once, then inspect the load and receiver again. For a short horizontal shaft with distinct ends, `stand` can request `turn_wrist.alignShaft`. The preview uses nominal yaw. With open, level jaws, Execute measures a single shaft in `entry_camera` before closing and reports the target yaw in `shaftAlignments`. An ambiguous view stops the block. After `stand`, inspect `heldShaft` in the synchronized head and hand view. If the tip is unclear, refresh or park and regrasp before seating or pressing. Use `seat` on a rim (`rimIndex`) or round top, `park` at a visible support point (`pointM`), or `press` on an upright screw head to engage and withdraw the tool. `pressReview` measures visible head drop when the head and support can be matched. Fastening requires independent confirmation. The slide controls accept a positive encoder `toleranceM` and a post-arrival `holdS`. The RSI bundle configures clearance, tolerance, release gap and dwell under `rsi-tools.config.fit`.

Use `Explore.approachPair` to compare two base poses. `Explore.sideRoll` compares grasps using visible ends or a horizontal footprint. `Explore.rollSetup` gives pickup angles or measures a held shaft’s tilt. `Plan.alignLandmark` previews translation of a held point. `Explore.screwEntry` measures the tip offset, height and shaft tilt relative to a visible rim.

After an observed release, `Execute.releaseReview` requests a new exposure. If `elapsedSinceSnapshotS` is zero, take another with `refresh: true`. Use `Observe` with `source: state`, the latest `releaseStep` and a matching `placed` check before the next grasp. A clearing move preserves that reference. A known target and a later view of both object and support are required to confirm the release.

For a same-scale square print on a Steward-bot tabletop, use `Explore.printGrid` with the number of tiles per side and the assembled width in metres. RSI registers the observed lid, compares tile RGB-D samples across four rotations, and reports visible faces, ambiguous matches and position errors. On a measured tabletop, `Plan.transfer.operation` accepts `uncover`, `decant` or `next`. Each proposal previews an ordered block of basic controls. `Execute.planStep` runs that block once. A failed grasp stops before transport. `Reflect` measures the board again after release. Failed execution calls for Reflect, repeated infeasible plans call for Explore, and inconclusive placements call for a change of view. Print matching requires the default per-motion Phase 1 camera snapshots. A test lift measures whether the rim rose before pouring. A stationary rim directs the robot to put the mistaken grasp aside. After a verified transfer, Reflect with `prepareNext: true` can preview the next tile and return its primitive actions in `readyPlan`. Execute that preview with `planStep=readyPlan.step`. When the entire grid matches, Reflect recommends Exit. Load the reusable lessons with `--rsi-experience config/experience/图案拼片配准与转移/experience.txt`. The DeepSeek profile retries malformed tool JSON within the model-call budget before dispatching an action.

Loading an RSI scene starts fresh Ego Runtimes on the new simulation clock, including when the robot body stays the same. RSI takes one RGB-D snapshot from each regular camera at episode start and when an executed motion ends, including a failed or stopped motion. Execute waits for the final snapshot, except when RoboCasa v11 has reached terminal success and skips that capture. Requesting a missing on-demand view captures it with the regular cameras. Only regular views update room tracks. Observe and Plan reuse the latest view while odometry, joints and gripper feedback stay live. If capture fails, Observe with source `sensors` retries it. Pass `--rsi-continuous-cameras` to `steward up` for continuous camera sampling.

RSI v11 accepts multiple camera names in one Observe decision. For example, `Observe({"source":"sensors","cameras":["head_camera","left_camera","right_camera"],"includeState":true})` costs one model call on RoboTwin. Choose distinct names from the current body and use either `camera` or `cameras`. The array returns ordered `views` with independent timestamps and object IDs. Images follow this order on vision models. RoboCasa shares one snapshot and refreshes at most once per request. RoboTwin reads the requested frames before segmenting them together. The optional `state` includes live `bodyFeedback` with its own timestamp. Use `source="state"` for verification. Replay and training exports link each JPEG, depth map and mask to its view and retain the images actually sent on each request.

Choose an advertised camera with `Observe({"source":"sensors","camera":"head_camera"})` to inspect one exposure. Each entry in `objects` links `category`, fused `confidence`, optional segmenter scores in `semantic`, `centerM`, `sizeM`, `yawDeg`, `topM` and surface features. Check `frame` for the coordinate system. Each `id` is local to that camera exposure. A non-null `maskId` selects the instance in `ego_mask`. Without a camera name, use each object’s `camera` to find its timestamp and frame in `views`. Image-capable models receive the image through a session attachment. Track timestamps and the `maxObservationAgeS` profile setting bound the visual evidence used by checks.

Native RSI tasks default to 100 model calls per task, including `STEWARD_ASSEMBLY_PROFILE=toy`. Set the console default with `--rsi-max-model-calls N` or `RSI_MAX_MODEL_CALLS`. To override one task, enter a positive integer in the console before sending it, or include `maxModelCalls` in `POST /console/chat`. Memory shows calls used and remaining against the limit fixed at submission. Each request counts, including failed attempts. The toy profile allows up to eight DeepSeek retries per request within the task limit. RSI reserves the last call for `Exit`, including when a retry uses that call. With a limit of one, RSI goes straight to `Exit`. Unless RSI v11 has already received a successful verdict from RoboTwin or RoboCasa, the last budgeted request offers only `Exit` and requires `reason=model_call_limit` and a Chinese `summary` of the budget limit, actions taken, verified results and outstanding work. RSI blocks other tools. If the model fails to return a valid summary, Memory records the limit and the last available tool feedback status. Request errors remain visible. Use `--rsi-experience FILE` to supply read-only verifier lessons. The task trajectory (Memory) is stored under the RSI home’s `rsi-memory/` directory. Plan, Explore and Reflect share the verifier experience. Reflect recalls the latest Execute result or an Execute step named by `memoryStep` and records the lesson in Memory. Batch reports record the memory path, call count and exit reason in `rsiOutcome`. An earlier `Exit` can report `completed` or `gave_up`. The World scores the task independently.

In RSI mode, use the **Experience** selector to preview the lessons for subsequent tasks on this console. Follow latest iteration selects the most recently saved experience among the highest published revision and the named candidates. The picker shows the current source. A file configured at startup is selected initially and the operator can switch to following iterations. Choose a specific revision or candidate to pin that source. Place candidate text files in the RSI home’s `rsi-experience/candidates/` directory. Each task uses the experience text captured at admission. **Memory** shows the current instruction, its selected experience and the decisions, observations, action results and reflections as they are recorded. Expand a row to inspect its contents. A new task, conversation or simulation episode clears the Memory panel. Earlier trajectories remain archived in `rsi-memory/`.

HTTP clients select RSI with `POST /wca/episode` and `{"action":"load","scenario":"test-size-select","controller":"rsi"}`. Read `controller` and `phase.level` from `GET /console/state`. Send `{"agent":"robot","controller":"rsi","message":"…"}` to `POST /console/chat`, and send the same agent and controller to `POST /console/chat/stop` to cancel. A stale controller returns HTTP 409.

In the robot chat, select a model under **模型** and its supported **思考强度** below the message box. Under **DeepSeek**, select **DeepSeek-V4.1-Flash** (`deepseek-flash`) for camera images or **DeepSeek-V4-Pro** (`deepseek-v4-pro`) for text observations. Both use the DeepSeek Messages API and support off, low, high (default), and max reasoning effort. Set `DEEPSEEK_BASE_URL` to use a Messages-compatible gateway (default `https://api.deepseek.com/anthropic`). The **Google Gemini** group lists models with function calling, including Gemini 4 and Robotics ER 2 Preview. Access depends on the Google project. Each message uses the displayed settings in the current conversation. The browser remembers the model and its last selected effort. HTTP clients can send `model` and `reasoningEffort` with the message. Read the available choices from `agents.robot.modelOptions` in `GET /console/chat`. See the [OpenAI model catalog](https://developers.openai.com/api/docs/models) and [Google Gemini model catalog](https://ai.google.dev/gemini-api/docs/models).

### Policy iteration

Use `round --scenario NAME` for matched policy revisions and `review FILE.json` for experience from saved verdicts. Without a scenario, `round` runs the configured batch. Pass a score directory to `review` for funnel analysis.

From the inner `steward/` directory, run a paired policy comparison in the Steward Python environment.

```sh
PYTHONPATH=rsi/src .venv/bin/python -m steward_rsi round --scenario test-size-select --seeds 17 23
```

The baseline runs in fresh Phase 1 episodes. The verifier reads the task, the decisions and feedback in its Memory file, and the World checks. It writes a candidate policy (`v1.txt`) and transferable lessons (`v1.experience.txt`). Each candidate episode reads the same pair and starts a fresh Memory file. Pass `--policy FILE` and `--experience FILE` to reuse either version on another scenario. Both model roles use the selected model and its provider’s key. With Gemini, the text verifier uses the Google Chat Completions endpoint under `<RSI_GEMINI_BASE_URL>/openai`. The round requires a scored scenario and a positive `--timeout-s` per episode.

For a cross-body round, add `--bodies steward-bot cobot-magic --max-model-calls 200` to `round --scenario test-size-select`. Both passes use the v9 harness. The verifier receives the baseline results for every body and seed and revises one shared policy and Experience to raise the lowest per-body World pass rate. The `crossBody` result reports that rate before and after revision and lists lost passes by seed. Only a candidate with every trial passing within budget enters the console. A partial result stays in the round directory. Check requested intermediate actions separately when the World scores only the final arrangement.

The printed `comparison.json` records the model, policy hashes, per-seed verdicts and paired differences. Each episode directory holds its own World score in `episode.json`, console tool results, Harness session and process log. Interrupted or failed rounds retain partial results in `var/rsi-rounds/` or the directory chosen with `--output`. If Memory retains only a truncated tool result, the Verifier lists missing action or observation steps in `omittedFeedbackSteps` and credits no measurements from those previews.

For each completed console turn in a scored scenario, the World saves a verdict under `rsi-verdicts/` with the same filename stem as the turn’s Memory. The verdict records the submitted instruction (`task`), the scenario instruction (`scenarioTask`), and the scene checks at admission and turn end. The Verifier reads this file during review. The robot receives its own sensor and tool feedback during execution. Batch scoring also waits for the scenario's settling interval. The console lists outcomes, milestones and constraints separately. To derive a candidate Experience from archived verdicts, run `PYTHONPATH=rsi/src .venv/bin/python -m steward_rsi review FILE [FILE ...]`. Add `--experience FILE` to revise earlier lessons. A completed review or `round` saves the revised experience as a named candidate in the selected RSI home (`--harness`, default `var/dsh/rsi`). The next iteration starts from the latest experience unless you supply `--experience FILE`. To create a numbered publication, use `review FILE --publish-home var/dsh/rsi`. An explicit `--rsi-experience FILE` or `RSI_EXPERIENCE_FILE` selects a fixed source for an evaluation.

Review resolves `Execute.planStep` against the last feasible Plan or a `readyPlan` from Reflect or a successful Execute. It counts the reported completed prefix, lists unresolved blocks and retains hand samples. For continuations offered by Execute, `progress.executionContinuations` counts proposals and later acknowledgments that completed at least one matching action. This includes partial motion before a failure. For a toy verdict with adjacent `world_initial.json`, `world_state.json` and `world/scenarios/toy-assembly.json`, the verifier also receives the initial and final support and per-hole measurements. It reports 6 mm alignment and authorized screw connections separately from the scenario score. For a relative-pose goal, `assemblySnapshots.poseGoal` reports the entity count and the sizes of the groups linked by the declared constraints. If the largest group is smaller than the entity count, the scenario cannot report completion even when all pose checks pass. Each kit also records the tilt of the main body, its direct contact with the table and which connected parts touch the table. A loose part resting on the table does not count as a support for the assembled toy. With a positive model call count, `progress.assemblyEfficiency` reports the change in connected holes by kit and the net change per 100 calls, including retries. It also reports these values for connected holes within 6 mm.

Use `PYTHONPATH=rsi/src .venv/bin/python -m steward_rsi compare --baseline-steward OLD_STEWARD --experience FILE --model MODEL` to compare two installed Harness versions with the original and revised Experience under the same policy, model, seeds and call limit. Each installation needs its own RSI bundle. The default scenarios cover bowl selection, mug transfer and reporting an observed bowl position. The reporting task checks the submitted coordinates against the World position with a 0.10 m tolerance. `comparison.json` records the goal checks and measured manipulation stages for each episode.

## External benchmark scenarios

Ordinary agent-controlled scenes default to Universal with native skills and online Python. Set `STEWARD_EGO_ENGINE=stock` to select Stock explicitly. Before predicting or moving, complete `ego_run_python` with `sam=true` and install `on_estimate`, `on_plan` and `on_motion` together. Check `GET /ego/body` for `move_arms`. The [migration guide](../docs/upgrade-guide/v0.2.2-alpha.2/universal-ego/guide.md) covers the worker image, supported engine names and control ownership.

Universal Ego gives live perception 10.5 seconds. A `perceptionStatus` of `busy` or `budgetExceeded` on `/ego/observe` or `/ego/candidates` means results may be cached or empty. During a motion, `/ego/summary`, `/ego/state` and `/skill/status` can return the last response with `snapshotBusy: true` or HTTP 503 if none is available. Retry before acting on stale data.

Use `operator` and `anchors` to rank candidates by `between`, `beside`, `on` or `in`. Pass two entity IDs for `between` and one for the other relations. Send an array to `POST /ego/candidates` or comma-separated IDs to `GET /ego/query`. Check `spatialContext` for nearby objects and relative heights. If `requiresReobserve` is true, observe again before choosing a target.

For deep containers, `place` can estimate the interior height. Use `into: false` for surface placement. A completed release can return `succeeded` with `verified: false` when the object is out of view. If retraction stalls, the skill reports `failed` unless a fresh observation confirms the placement. Check the gripper and the object’s position before retrying.

In `/console`, the default **Benchmark** view lets you choose a benchmark, split and scene ID. Use this view for unpartitioned local scenes or when a custom split differs from the published tasks.

To browse across benchmarks, select **按场景和任务** (by scene and task). The table covers 4,054 scene instances across six environments and 13 primary tasks. Switch to template counts to group variants such as lighting and camera changes under the same task, giving 674 distinct templates overall. Select a count at the intersection of an environment and a task, then choose a template and a scene instance.

Both views use the original zero-based ID within each benchmark split and the same controls. The description follows the selected task. Only the matching loaded World shows goal progress. **Steward** loads built-in scenes in the current World. External adapters run independently. Use the smoke test to check the scene without a model, or confirm a single robot-1 run.

On Linux, install the [CALVIN dependencies](benchmarks/robot_ports/setup.md) in the adapter’s Python environment. For downloaded scenes, use the Python environment that runs Steward. Choose **calvin**, a split and a scene ID, then select **启动预览** to see the initial worktable and gripper views. Preview leaves the simulator at step zero, uses no model and records no rollout score. Select **停止预览** before previewing another scene, running a smoke test or starting a task.

On Linux, select **maniskill3** (or **maniskill2** in a v1 catalog), a split and a scene ID, then choose **启动预览**. The published Panda scenes use the selected environment and seed. ManiSkill 2 shows the base and hand cameras. ManiSkill 3 shows the base camera. The first preview of a downloaded scene renders and caches the initial views at step zero. No model or rollout is involved. Stop the preview before selecting another scene or testing the adapter. For downloaded resources, set `STEWARD_MANISKILL2_PYTHON` and `STEWARD_MANISKILL3_PYTHON` to absolute interpreter paths in separate [SAPIEN environments](benchmarks/robot_ports/setup.md) with Vulkan support. Each defaults to the Python running Steward. Local installations use the interpreters in their scene manifests.

In ManiSkill 2 and 3, open **RUA 模式** or **Agent 模式** directly or from a preview. Once the simulator is ready, RUA mode lets you choose a target increment and click to raise, extend, swing or rotate the arm, or open or close the gripper. Each jog commands one control tick. The gripper can consume several steps while settling. Read the measured pose and remaining steps on screen.

**Agent 模式** opens a chat with robot-1 and requires an Ego profile. Type a message or draft one with **填入场景任务** or **观察场景**. Only **发送** or Enter calls the model. Shift + Enter inserts a newline. Send follow-ups in the same conversation, select **停止** to interrupt a turn, or select **新会话** while idle to clear the conversation. When the camera omits instance masks, Ego groups pixels into objects locally using depth. Switching back to **RUA 模式** ends the conversation and returns manual control at the current pose once the agent stops. Both modes share one episode and step budget. Interactive runs are separate from benchmark evaluation. Choose **结束场景** to release the simulator.

On Windows, see [Native benchmark setup](#windows). The MetaWorld preview offers four views and shows the scene and wrist images with anonymous MuJoCo masks. Other native simulators offer their own camera list. With the robot-1 Ego profile configured, choose **运行任务** to start a new episode or continue the selected preview. The console displays the robot’s read-only conversation, plan, events and adapter metrics. Select Steward to return to the built-in World controls.

Steward uses `--bench-root`, then `STEWARD_BENCH_ROOT`, then the mounted catalog at `/mnt/sfs_steward/steward-benchmarks`. Only select trusted installations because adapters run with your permissions. For published Worlds, `steward up` and benchmark runs use the scene, instruction and goal from the same SFS record. An existing built-in copy cannot override it. Give a custom scenario its own name. Python callers can select the same public source with `AuthoringService(root, use_published=True)` or `StewardHost(root, use_published=True)`.

Without a mount, Steward reads the selected World from `https://linxlab-research.com/steward_data/steward-benchmarks/`. Each launch refreshes the two JSON files and checks the referenced meshes and textures against HTTP metadata and local SHA-256 hashes. Unchanged assets are reused. A change to either JSON file during preparation stops the launch. Retry to load the newer pair. If the initial connection fails, Steward warns before using a complete verified local snapshot. The cache lives under `$XDG_CACHE_HOME/steward/benchmarks` (default `~/.cache/steward/benchmarks`).

Steward verifies downloaded adapter code and external benchmark packages against release SHA-256 values. Listing scenarios loads catalog metadata only. External simulators can require several gigabytes of shared resources, Bash and native dependencies on Linux. Resume interrupted downloads by rerunning the command. Open Worlds can be selected by name outside the split manifests.

```sh
steward benchmark list
steward up --scenario bench:puzzle-cat --split train
steward up --scenario bench:open-fruit-sort
steward benchmark list --split validation --benchmark robotwin
steward benchmark list --split train --benchmark libero --split-version v1
steward up --scenario bench:robotwin --split validation --index 0
steward up --scenario bench:steward --split test --all
steward up --scenario bench:libero --bench-set task-id=2 --bench-set init=0
steward up --scenario bench:libero --bench-mode ego --api-port 0 --segmentation-config ''
```

Trajectory saving is off by default. On Linux, all partitioned benchmarks, including built-in Steward tasks, support recording with FFmpeg. Offline video verification uses ffprobe. Select **保存成功轨迹** and run a task in the console, or add `--save-trajectory` to `--bench-mode agent` with an explicit `--split`. Use `--index` for one task or `--all` for the split's agent-enabled tasks. Use `--split-version v1` for ManiSkill2. Unpartitioned scenes, previews and smoke tests do not record.

ALOHA exposes only a robot port. Enable saving and select **启动端口录制** or use `--bench-mode serve`. Connect an external controller to the displayed loopback address. Recording ends on success or at the step limit. The port has no model tool events, so `tool_calls.jsonl` is empty.

```sh
steward up --scenario bench:metaworld --split train --index 0 --bench-mode agent --save-trajectory
steward up --scenario bench:aloha --split test --index 0 --bench-mode serve --save-trajectory
```

To save failed attempts too, also select **同时保存失败轨迹** or add `--save-failed-trajectory` alongside `--save-trajectory`. This option is off by default. Only verified episodes with at least one control step and an official verdict are saved. Stopped runs and runtime errors are excluded. A saved failure keeps the `incomplete` verdict and nonzero exit code. Its index entry and metadata have `success=false`, and its metadata has `success_step=null`. Check `result.json` for the separate task verdict and `trajectory` status. An export error also returns a nonzero exit code.

The default destination is `trajectory_dataset/<benchmark>_<split>/<task>/YYYYMMDD-HHMM_<id>/` in the checkout. Set `--trajectory-root PATH` to change it. The timestamp is the save minute in UTC+08:00. Each episode contains one MP4 per camera, `trajectory.npz`, `metadata.json`, `annotations.json` and `tool_calls.jsonl`. The metadata field `annotation_method` distinguishes reviewed RSI motion sequences from segments inferred from observed commands. Use `python -m steward.trajectory.dataset select --after 0` to read the index and `python -m steward.trajectory.dataset verify` to check the dataset.

RSI writes only `messages` and initial `tools` to each DeepSeek episode’s `conversation.json`. Assistant messages preserve the order of visible `text` and `tool_use` blocks. The `input` object contains the original argument JSON, including whitespace, escapes and number spelling. Match the user’s `tool_result` to the call by `tool_use_id`. Exports omit hidden reasoning, private runtime context, credentials and trailing Harness notices. Older function-call recordings still use the split’s `tools.json`.

Each image used for a visible reply appears once in its tool result with `type=image` and an episode-relative `path`. Later requests can reuse or drop images. To reconstruct a request, read `inputs` in `observations/requests.jsonl` and apply any `available_tools` and `tool_overrides` to the initial definitions. Join images, depth and masks by `observation_id`. New episodes omit file checksums, attachment IDs and segmentation cache keys.

With `--save-trajectory`, RSI saves camera tool results under `observations/` in each episode. `index.jsonl` links tool call IDs to the exact JPEG, synchronized depth in millimetres and instance masks. The LIBERO v10 runner sends raw camera frames through the same SAM3 pipeline. SAM masks precede depth-based processing, while Ego masks include it. Concurrent SAM cache writes use separate temporary files. The episode includes a copy of the resulting masks. Empty masks are valid. When an observation is recovered from files and tool feedback without its cache flags, `cache_status=unrecorded` marks the unknown result. Failed tools stay in `tool_calls.jsonl`. `requests.jsonl` records each attempt, including retries. For DeepSeek the image list comes from serialized requests. It does not establish server-side decoding. Run `python -m steward.trajectory.dataset select --multimodal-sft` for one sample per eligible assistant decision in successful training episodes with these records. The top-level `observations` array pairs each input with its original JPEG, depth and mask paths relative to the dataset root. Only send `messages` and `tools` to the training template. Only the last message, at `target_message`, is the target. RoboTwin v2 training demonstrations retain `official_comparable=false` when scored outside the official evaluation procedure.

Trajectory export retains the original instruction and ignores surrounding whitespace when matching it to chat. If an Execute timestamp is missing, live capture uses the observed command trace for annotation. DeepSeek logs retain rejected calls and a final unanswered tool call without using either as a training target.

Dated RSI collections use `MM_DD_rsiV<version>_<benchmark>_<train|val>/<task>/<id>/`. The configured collection date stays fixed across midnight. Episodes retain `saved_at`. Live recording reuses image references and stores a separate file only for re-encoded requests. It updates the manifest without scanning older episodes, decoding videos or computing file digests. Offline `verify` still checks existing digests in earlier records. LIBERO uses anonymous `masks_from_depth` clusters with `sam_used=false`. If MuJoCo reports instability and resets its clock, `sim_time_s` preserves the raw clock and `time_s` follows control steps. Metadata records `simulator_instability` and `training_eligible=false`. SFT export skips these episodes.

To add conversations during archive import or reimport, pass `--rsi-runs` with the original split directory containing `<run>/rsi`.

Run `python -m steward.trajectory.dataset select --sft` for text-only JSONL. The DeepSeek exporter emits one row per eligible reply in a successful training episode. Errors, multiple calls and calls outside the active menu stay in later context. Supervise only the final reply of each row. For a single episode, pass the path to `conversation.json` to `steward.trajectory.deepseek.samples` with `multimodal=False` for text or the default for recorded image inputs. Earlier function-call exports retain one row per episode.

Run `python -m steward.trajectory.dataset browse` once per dataset root, then open `trajectory_dataset/index.html` in a browser. For a custom root, use `python -m steward.trajectory.dataset --root PATH browse` and open `PATH/index.html`. Keep the hidden `.browser/` directory beside the recordings. It contains a local copy of conversations and evaluation results. After a live save, refresh the page to see the new episode. The viewer links each camera exposure to its mask and model requests. The conversation tab shows native visible replies, the available tools and the training decision for each step. Missing logs leave image use unknown. An error updating the viewer leaves the recorded trajectory intact. Run `browse` to rebuild from the manifest or `index` to rescan imported episode directories and update an installed viewer.

Read each line of `manifest.jsonl` as JSON. Resolve `path` relative to the dataset root and keep the last `ordinal` for incremental reads with `select --after`. Load `trajectory.npz` with `allow_pickle=False`. T actions have T + 1 state and depth samples on the `time_s` axis. A segment `[a, b)` in `annotations.json` covers `action[a:b]` and frames a through b. Each `tool_events.row` is a zero-based line number in `tool_calls.jsonl`.

Live recordings list `action_dim`, `state_columns` and `initial_state_source` in `metadata.json`. Equal-resolution cameras share the second axis of `depth_mm` in `cameras` order. For mixed resolutions, `depth_keys` maps each camera to its depth array in millimetres. RoboTwin records each accepted action. Built-in Steward tasks sample actuator controls when the simulation advances. Both use variable intervals. `evaluator_steps` records the evaluator's own count.

RoboTwin, SimplerEnv and built-in tasks record all camera views at 20 FPS during motion and retain the final pose. `video_frames` and `video_fps` in the metadata describe the MP4 files. Match their `video_time_s` timestamps in `trajectory.npz` to `time_s` for control and tool events. Without these fields, each control sample has one video frame at `control_freq`, including older recordings with an average frame rate.

New ports with control intervals longer than 100 ms must implement `subscribe_video_steps(callback)`. On each physics step, call `callback(simulation_time_s, render)` using the control clock. The recorder calls `render()` only when a frame is due. Return a mapping of camera IDs to current RGB arrays without issuing an agent observation or advancing physics. Live export rejects gaps longer than 100 ms without a video clock.

`--split train|validation|test` defaults to the [v2.2 manifest](src/steward/benchmark-splits.v2.2.json) in the published catalog. If a mount has an exact copy of the published v2 or v2.1 manifest, Steward reads the bundled v2.2 file without writing to the mount. Custom v2 and v1-only installations keep their original split. To replay a run, set the original `--split-version` in both `benchmark list` and `up`. Check `manifestSha256` before reusing a zero-based `index`.

V2.2 keeps the v2.1 tasks and indices and specifies the RGB-D camera output for each episode. These dimensions take precedence over camera size environment variables. Sizes below are width × height in pixels, measured before video encoding or model preprocessing.

| Collection | Train | Validation | Test | RGB-D resolution |
|---|---:|---:|---:|---|
| RoboCasa | 213 | 53 | 50 | 640×480 |
| LIBERO | 104 | 26 | 350 | 640×480, except 28 noise tests at 128×128 |
| RoboTwin | 32 | 8 | 10 | 640×480 |
| MetaWorld | 36 | 9 | 5 | 480×480 |
| Internal TestBench (`steward`) | 22 | 6 | 6 | Head 2560×1920, wide 480×360, each wrist 640×400 |
| SimplerEnv | 0 | 0 | 540 | Overhead 640×512, auxiliary 128×128 |
| **Six-collection subtotal** | **407** | **102** | **961** | — |
| VLABench | 0 | 0 | 2,460 | 480×480 |
| MolmoSpaces | 0 | 0 | 69 | Native size reported by the renderer |
| CALVIN | 0 | 0 | 27 | 640×480 |
| ManiSkill3 | 0 | 0 | 8 | 640×480 |
| ALOHA (port only) | 0 | 0 | 20 | 640×480 |
| **Full catalog** | **407** | **102** | **3,545** | — |

The full catalog has 4,054 entries before seed sweeps. The first six collections account for 1,470 entries, including 1,063 validation and test entries. RoboCasa Target and MetaWorld ML45 test tasks stay in test. An all-collection agent run excludes ALOHA, leaving 3,525 test entries.

The 350 LIBERO tests measure robustness to changes in familiar tasks. Base tasks can overlap with training. Indices 0–149 cover all 150 LIBERO-PRO variants. Indices 150–349 cover 200 fixed LIBERO-Plus variants, 50 each from Spatial, Object, Goal and Long. Select `libero-pro` or `libero-plus` in the console or CLI to use zero-based indices within that subset. For example, LIBERO index 150 is Plus index 0. The two subsets count once in the total.

The shared 910B catalog provides `bin/steward-libero` for listing and testing scenes. The adapters use `envs/libero/bin/python` when their own entry is missing. PRO reads its object models and initial states from LIBERO-PRO. The CLI and console select the camera mount for each arena, including the living room and study. To check both cameras and an arm command without calling a model, use `--bench-mode smoke`.

```sh
steward benchmark list --split-version v2.2 --split test --benchmark libero
steward up --scenario bench:libero --split-version v2.2 --split test --index 150 --bench-mode agent
```

V2.2 uses 640×480 for 322 tests, including all 150 PRO tests and 172 Plus tests. The 28 Plus `Sensor Noise` tests require square images and retain 128×128 on both cameras. Their LIBERO indices are 193–199, 243–249, 293–299 and 343–349. Report the version with each result. To reproduce the [v2.1](src/steward/benchmark-splits.v2.1.json) settings at 128×128 for all 350 tests, leave `LB_IMG` unset and use the following commands.

```sh
steward benchmark list --split-version v2.1 --split test --benchmark libero
steward up --scenario bench:libero --split-version v2.1 --split test --index 150 --bench-mode agent
```

For either version, run one LIBERO test episode per entry at `init=0`. Use native MuJoCo EGL rendering at 20 Hz, at most 600 steps and a 720-second episode limit. Give the agent RGB, depth, robot state and the instruction. Keep the specified perturbations and withhold simulator ground truth. Use the simulator's goal check, count timeouts and incomplete episodes as failures, and rerun infrastructure failures. Report PRO and Plus separately, breaking each result down by base suite and perturbation. The manifest records the episode settings. Selecting the split alone does not configure the wall-clock limit.

Use `steward` for the built-in collection. Pass the listed `index` or use `--all` to run the selection sequentially. The default is the first entry. Split runs reject changes to fixed selectors. Unfiltered runs allow manual selection. The split applies to the benchmark CLI and console. It does not filter previous training data or independent RSI runs.

Each line from `list` shows one scenario, its selectors and missing paths. Run the default `smoke` check to test the simulator and robot interface without a model. `smoke_passed` only confirms that check. Use `serve` to expose the robot on loopback or `ego` to connect its Steward body and print the Ego API URL. Stop either with Ctrl+C. ALOHA supports only `smoke` and `serve`. With a matching body, configured Ego profile and model access, `agent` submits one instruction and reads the evaluator's boolean `success` from `eval.json`. Only a successful evaluation yields `passed`. The default 900-second `--bench-timeout` covers smoke or robot startup. Each launch prints its own directory under `<root>/batches/benchmarks` with `run.log` and `result.json`.

To register another benchmark, install the adapter, Python environment and assets separately. Add a file in `scenarios/*.toml` with `version = 1` and a unique `[scene.NAME]` following the [13 examples](config/examples/benchmark-scenes.toml). Set `body`, `python`, `port` and `smoke`. Declare prerequisite paths in `requires` and selector defaults as strings in `params`. Command arrays and `env` can reference selectors and `{root}`, `{python}`, `{body}`. Commands run from the installation directory. Smoke receives `PORT`, `OUT`, `PYTHON` and `STEWARD_BODY`, exits zero and writes `{"pass":true}` to `$OUT/smoke.json` on success. The port command receives appended `--port` and `--out` arguments, prints `robot port up on 127.0.0.1:PORT` when ready and serves the matching `embodiment` at `/identity`. For agent runs, publish `lang` or `instruction` and the current verdict in `eval.json`.

## Merom house

`merom-house` loads the bundled, optimized full-house layout from `phyagentos_assets_new`. Its environment uses metres and Z-up, with 132 fixed entities and 1,163 separate collision pieces: 105 objects, 15 walls and 12 floor sections. Object categories describe the furniture and contents; all imported bodies remain fixed. A Cobot Magic robot starts in the living room at `(1.7, 7.2, 0)` m, facing +Y toward the sofa. The ten doorways have 0.99–1.61 m of clear width, including baseboards. Wall sections and the lintel above each doorway are perceived separately so the navigation map preserves the opening. Original USD files and a USD decoder are not required.

Keep the base center within x = 1.50–1.90 m and y = 8.25–8.55 m for 0.25 s, with speed at most 0.02 m/s and angular speed at most 0.05 rad/s.

From this directory after installation:

```sh
.venv/bin/steward --root var/merom-wide-doors up --scenario merom-house --phase phase0 --freeze-idle --wca-port 7460 --robot-port 0 --api-port 0 --no-dispatch-task --segmentation-config '' --world-harness '' --robot-harness ''
```

Open the printed console URL. The published house uses the current SFS files on first and subsequent loads. The [local asset manifest](src/steward/assets/merom_house/manifest.json) records source hashes, coordinate conventions and geometry counts for the local builder. The house retains the optimized worktable, open space beneath it, separate collision proxies and golden toast colours.

Choose Cobot Magic or Steward in the console body selector, select `merom-house`, and click **Load** to start that body at the living-room position. The CLI equivalent is `--body cobot-magic` or `--body steward-bot`. Switching bodies starts a new episode. Existing data roots retain their saved scene, including older robot-free or unlabelled copies; the command above uses a separate root to install the current bundle.

`up` starts the Ego Runtime and connects its perception reports and view to the console. Each episode's first successful perception update is reported immediately, including with `--freeze-idle`; later reports follow the configured cadence, and idle waits do not trigger the 60-second motion timeout. Enable **World: object labels** and **Ego: object labels** below the previews to show category names. An unknown task role leaves the perceived category visible. Phase 0 provides ideal detections; recall counts matched objects against all 105 house objects, including rooms outside the cameras' view. These metrics do not measure a learned vision model's accuracy.

Local mesh geometry uses `kind: "mesh"` and a file `ref` in either the visual or collision list, with an optional mesh `scale` and, for UV-mapped meshes, a PNG or JPEG `textureFile`. Collision meshes require `link.inertial.value` with positive `mass`, three positive `diagonal` moments and a `pose`; visual meshes remain non-colliding and massless.

## Import an MJCF object

`import-mjcf` converts one rigid object in the LIBERO or RoboCasa MJCF layout into a library asset, keeping its textured visual meshes and its source collision decomposition (boxes or convex meshes). From `steward/`:

```sh
.venv/bin/steward import-mjcf assets/open-objects/robocasa/lightwheel/kettle/Kettle003/model.xml --name robocasa-kettle \
  --category kettle --mass 0.8 --affordance graspable --affordance container \
  --attribution 'RoboCasa lightwheel objects' --license CC-BY-4.0
.venv/bin/steward compose-scene my-kitchen.json
.venv/bin/steward world --scenario my-kitchen
```

Import writes `template.json`, copied meshes and textures and `report.json` under `var/steward/imports/<name>/`, then publishes the asset to the library with its previews. Existing names are refused, and mesh references are absolute, so keep the directory in place. The source is rejected, with nothing written, when it has joints, rotated bodies, non-quaternion orientations, or geoms other than visual meshes and box or mesh collisions. The template origin lies under the centre of the visual bounds at the height of the lowest collision point. The mass is the given one, inertia is a uniform box over the visual bounds, and source contact parameters are replaced by `--friction`. Record the source license and attribution with `--license` and `--attribution`; LIBERO and RoboCasa assets are CC BY 4.0.

`compose-scene` places library assets as the World Harness does: each entity gives `asset` and either `at` or `on` with an `offset`, and the scene must pass settling. An optional `scenario` object with `robots` and `task` saves a scenario of the same name:

```json
{"name": "my-kitchen",
 "entities": [{"id": "w:room", "asset": "kitchen-room", "at": {"x": 0, "y": 0}},
              {"id": "w:counter-1", "asset": "counter", "at": {"x": 0, "y": 2.18}},
              {"id": "w:kettle", "asset": "robocasa-kettle", "on": "w:counter-1", "offset": [-0.5, 0]},
              {"id": "w:robot-1", "asset": "steward-bot", "at": {"x": -1.8, "y": -1.2}}],
 "scenario": {"robots": ["w:robot-1"], "task": "把水壶放到桌上。"}}
```

Run `build-kitchen` first for the kitchen assets. [assets/open-objects](assets/open-objects/README.md) holds ten LIBERO and RoboCasa objects and a script that imports them all. The `phase1-sam` vocabulary names kettles, pots, trays and baskets.

## Import a USD robot

The bundled [AgileX assets](assets/agilex/README.md) run without conversion; the following steps regenerate and inspect source models. The optional `usd` extra uses MuJoCo 4.0's native OpenUSD decoder. Install it in a separate Python 3.12 environment to keep the regular simulation environment unchanged. From the repository root:

```sh
uv venv --python 3.12 steward/var/usd-env
uv pip install --python steward/var/usd-env/bin/python -e './steward[usd]'
steward/var/usd-env/bin/steward import-usd steward/assets/agilex/robot.usd --name agilex-usd \
  --meters-per-unit 1 --orient-joints --fixed-base \
  --bound-mass 0.001 --bound-inertia 0.000001 --inertia-from-bounds --drive-frequency 5
steward/.venv/bin/steward world --scenario agilex-usd --phase phase0 \
  --wca-port 7450 --robot-port 7460 --ego-api '' --world-harness '' --robot-harness ''
```

Open `http://127.0.0.1:7450/console`. Import creates a floor inspection scene and writes `template.json`, binary meshes and `report.json` under `var/steward/imports/<name>/`. Existing names are refused. Keep this directory at its original location: mesh references are absolute. Viewing the result also works with MuJoCo 3.17 and does not read the source USD. Source files are never edited.

The example options address the supplied AgileX asset: its centimeter metadata describes meter-valued geometry, one base joint is reversed, and inertias are missing. Bounds, uniform-box inertia estimates and 5 Hz critically damped drives are explicit simulation approximations, recorded in the report. Omit these options for a correctly authored asset; inspect the report before relying on dynamics. Drives hold the imported rest pose at startup, rather than applying USD drive targets.

The importer accepts one rigid robot tree with fixed, revolute and prismatic joints, meshes and basic solids, force position drives and scalar PhysX mimic constraints. Joint limits, pivots and explicit inertias survive conversion. Mesh collisions use MuJoCo convex hulls. Shader networks, textures and cameras are not transferred; missing MDL shaders are reported, while missing geometry dependencies abort import. Closed loops and unsupported dynamics are rejected. A generic import has no assigned task controller; named joints can be driven through the robot port's `/command` endpoint. The supplied dual-Piper model has a separate registered adapter, `agilex-usd`, described below.


Run the bundled `agilex-usd` body in a task scene:

```sh
steward/.venv/bin/steward up --scenario cobot-table --body agilex-usd --phase phase0 \
  --speed 1 --no-dispatch-task
```

Open `http://127.0.0.1:7400/console` and select **AgileX USD 双 Piper** in the body selector. It can also replace the robot in kitchen scenarios. `up` starts its Ego Runtime; navigation, pick and place use the same prediction receipts and skill API as the other bodies. The raw import inspection scene remains separate and unregistered.

[The USD profile](config/agilex-usd.toml) owns the imported robot's servo gains and raw `lift_home`, planar `[base]` drives, `[cameras.head]`/`[cameras.wide]` intrinsics and mounts, `[arm]` deployment/IK settings, `[motion]` execution settings, `[trajectory]` approach/recovery waypoints and retry limits, and `[planning]` receipt settings. Set `STEWARD_AGILEX_USD_CONFIG` to a local TOML file to override individual fields; omitted fields retain the shipped USD defaults. A template path is relative to the file declaring it. Existing flat profiles remain supported; when `arm_effort` is supplied without `finger_effort`, it also sets finger effort. Unknown fields, invalid types, non-finite numbers, invalid ranges and base speeds above actuator limits are rejected before startup; missing or incompatible templates also fail explicitly.

`lift_home` and raw `/command` joint targets use USD coordinates (approximately `[-0.6, 0]` m); the shared Ego arm's virtual `lift` is TCP height above the floor. The default raw home remains `-0.45` m. Both arms start and return home at zero joint angles; `arm.deploy_joints` is the intermediate working posture and IK seed, not the startup pose. Joint limits, TCP offsets and mount transforms come from the imported model. Workspace-dependent working and exit heights are computed from that model's IK rather than copied from the simplified robot.

Piper TCP feedback comes from measured encoders, including lateral displacement and servo lag; it never substitutes the commanded position. A placement on a support surface opens the gripper only after measured lift and reach settle within `motion.release_joint_tol` (8 mm for the Piper profiles) during `motion.release_settle_s`. Missing feedback or expiry fails the job with the load still held. A successful release alone does not verify the object’s final support; task tests also check the resulting world state.

After ordinary surface placement, the arm withdraws along its motion policy and the base backs away before lowering to stow height. This preserves table clearance during retreat. Both Piper bodies use `PiperMotionPolicy`: handle approach backs away when its lowering reach would put the fingers over the cabinet, leaving `trajectory.handle_lower_clearance` before descending. After releasing a handle, the arm rises to its model-derived working height before retracting, then the base retreats and the arm lowers to stow. This avoids the short-reach IK gap at the simplified Cobot’s stow height. The slide robot uses `PlanarMotionPolicy`, without the articulated-arm descent backoff or working-height detour.

For AgileX drawer contents under a cabinet top, `planning.drawer_entry_pitch`, `drawer_grasp_raise`, `drawer_grasp_backoff`, and `drawer_entry_backoff` set a tilted front-side grasp and descent gap. Planning uses the body’s working height and approaches through the open front. The close height must fit both the IK workspace and the object’s top grasp band. The arm settles its tilt, descends through the exposed drawer’s middle, then approaches the grasp diagonally. Entry clearance is measured from the cabinet front. It withdraws from beneath the top before raising the load; exposed drawer contents retain the ordinary approach.

Phase 0 grasps a pourable container at its rim; its hollow centre cannot compete with the pieces inside as a grasp candidate. Pour planning uses the held container’s orientation relative to the tool and checks its tilt from world upright against `planning.pour_roll_min`; wrist roll alone is insufficient. The Piper defaults request a 2.3-radian wrist roll: with an upright container grasped at tool pitch 1.05 radians, that gives about 1.83 radians of container tilt; a 1.9-radian wrist roll gives only about 1.57. Each candidate must still pass the continuous-path check. The receipt reports `containerTilt`, while physical task tests still require the contents to leave the box and land on the table.

The adapter preserves USD meshes, inertias and finger coupling, adds grasp points and maps the mobile base to planar position control with fixed wheel joints. The two simulated RGB-D views mount on `top_camera_link` and move with the lift; their calibration is not imported from USD. Editing this profile does not change `cobot-magic` or its legacy controller. Both bodies use the shared Ego Runtime; Phase 0 uses ideal attachment, not contact-based gripping. The profile supports simulation tasks, not real-hardware control or validated wheel dynamics. Its gains and task tolerances are simulation settings, not a guarantee of grasp/place success.

Runtime assembly lives in [`ego/agilex.py`](src/steward/ego/agilex.py); `prepare_body` resolves its model, controller and policy from one profile snapshot. Both Piper bodies share [`piper_arm.py`](src/steward/ego/piper_arm.py), [`piper_ik.py`](src/steward/ego/piper_ik.py), ESim and SkillExecutor. The injectable [`MotionPolicy`](src/steward/ego/motion_policy.py) owns arm preparation after docking, approach, handle approach, pre-carry withdrawal, post-placement and post-handle retreat, withdrawal and failure recovery; the executor owns task sequencing, timing, cancellation and job results. Handle-lowering failures are recorded on the active job before recovery. IK self-collision link groups are injectable through [`SelfCollisionPolicy`](src/steward/ego/collision_policy.py); the USD assembly selects obstacles from its own model. Existing `cobot_arm` and `ik.CobotIK` imports remain available. The robot port exposes its embodiment through `GET /identity`; the CLI checks it before starting Ego. Legacy `CobotEgoRuntime`, `CobotSkills` and scripted Cobot missions accept only `cobot-magic`; use `steward up --body agilex-usd` for the imported model.

For the local asset integration test, run `STEWARD_TEST_AGILEX_USD=1 steward/.venv/bin/python -m pytest -q steward/tests/test_agilex.py`. It navigates, picks a bowl and places it elsewhere on the table through the Ego API, then checks the world position. The kinematics fixture contains source joint data with small box stand-ins; the integration test uses the bundled meshes and is opt-in because the full physical task is slow.

The same asset opt-in enables [`test_agilex_physics.py`](tests/test_agilex_physics.py) for native shoulder height, raw lift travel, camera extrinsics, finger coupling, mesh-mask coverage across poses and table support after retreat from a recorded release posture, cabinet clearance and drawer travel from a recorded docking posture, and correct-object drawer grasps with small perception offsets. [`test_cobot_ego.py`](tests/test_cobot_ego.py) runs shared task assertions through each body’s formal runtime assembly; without the opt-in its real-USD parameters are skipped. [`test_body_retreat.py`](tests/test_body_retreat.py) checks surface support, drawer opening and closure, final stow and viewing position, and release guards for all three bodies. Lightweight IK comparisons use matched physical shoulder heights, while native-home checks retain the USD profile’s own initial lift.

## PandaOmron in RoboCasa365

The four scenes share one versioned archive. Listing them reads only the packaged catalog. On first load Steward looks under `sources/steward/assets/robocasa365/` in the benchmark root (`--bench-root`, then `STEWARD_BENCH_ROOT`, then `/mnt/sfs_steward/steward-benchmarks`). An explicit root must contain the matching release. Without a matching default installation Steward downloads and verifies the archive in the benchmark cache. Keep the four scene directories, `resources/`, attribution and license files together. Ego reads the Open Cabinet robot for every kitchen.

To refresh only this bundle, run `python /path/to/steward/scripts/build_benchmark_downloads.py --kitchens-only /tmp/kitchen-release` from the benchmark root using Python 3.11 or later. Use a fresh output directory. Verify the resulting archive, place the readable `<sha256>.zip` under `downloads/`, and check its download before replacing `src/steward/benchmark_downloads.json` with the generated index. Keep older archives available for pinned clients.

The [native PandaOmron Ego Runtime](src/steward/ego/pandaomron.py) owns background observation, navigation receipts, and S0 jobs. It uses Universal Ego for perception.

From the `steward/` directory, start an installed RoboCasa365 scene on a headless Linux server.

```sh
MUJOCO_GL=egl .venv/bin/steward up --scenario robocasa365-open-cabinet --phase phase0
```

The console lists Open Cabinet, Store Leftovers in Bowl, Load Dishwasher, and Prepare Coffee. Each scene loads the native MuJoCo PandaOmron model and its three cameras. An in-process policy calls `sim.step_pandaomron(action)` on the active `WorldSim`. The 12 values are ordered as end-effector XYZ delta, rotation-vector delta, gripper, base forward/lateral/yaw, torso increment, and control mode. Each action advances 50 ms in a resumed, freeze-idle scene and returns the resulting 14-value policy observation. The Console shows Ego State through the standard Ego API. The standard Ego API also exposes coordinate navigation. Predict `navigate` with `x`, `y`, and optional `yaw` in radians, then run the receipt. The native Robot Port tracks the waypoint targets through S0, holding the arm and gripper setpoints. See the [asset notices](assets/robocasa365/NOTICE.md).

Choose **Flat** or **Textured** in the Console’s World State toolbar to change the live preview. The episode and robot cameras keep running with their existing settings.

## Run with DeepSeek Harness

```sh
echo 'DEEPSEEK_API_KEY=sk-...' > .env     # 已被 Git 忽略，运行脚本自动加载
.venv/bin/steward up                      # WCA :7400，机器人端口 :7410，Ego API :7420；场景任务自动交给 Ego Harness
.venv/bin/steward up --phase phase1-sam   # 机器人用 SAM 3.1 自行分割 RGB-D（设置在 config/segmentation.toml）
./scripts/setup-dsh-profiles.sh           # 构建插件，创建 ego、world、world-task profile
./scripts/run-ego.sh "把杯子放到桌上"       # 机器人智能体
./scripts/run-world.sh "按描述构建一间厨房……"  # World Harness 一次性任务
./scripts/run-world.sh --port 3091        # World Harness 浏览器界面
./scripts/install-desktop-app.sh          # 在桌面安装 Steward.app：选场景后启动世界、Ego Harness 并打开控制台
.venv/bin/steward services                # 检查远程感知服务（SAM 3.1、NovelAnything、NVS、SLARM）是否可达
```

To record decisions in either RSI mode, set `STEWARD_DECISION_TRACE_DIR` to an absolute private directory before launch. Leave it unset to disable recording. Each session writes a new directory. In `run.jsonl`, the optional labels `STEWARD_CODE_VERSION`, `STEWARD_POLICY_VERSION`, `STEWARD_EXPERIENCE_VERSION` and `STEWARD_PERCEPTION_MODE` default to null.

Join `requests.jsonl` and `responses.jsonl` by turn, step and attempt. Read system messages in order alongside any separate system prompt. Image blocks reference `images/<sha256>` in input order. In `tools.jsonl`, match calls and results by call ID and link nested calls by parent ID. Exclude incomplete requests, unmatched attempts and turns missing an entry in `turns.jsonl`.

The recorder captures DSH input before provider serialization and proxy additions such as World-ICL. It skips private reasoning blocks and authentication metadata. Review free text, tool arguments and images for sensitive data before reuse.

The console sends tasks to the first robot in scenario order with an identified Ego API. Its label, first-message instructions, and control requests all use that binding. If the robot, runtime instance, or reported capabilities change, the next task starts a fresh conversation. For external APIs, see [Ego API identity](../docs/upgrade-guide/v0.2.2-alpha.2/steward-ego-identity/guide.md).

## Compare Git revisions

From the repository root, set `[a].commit` and `[b].commit` in a [TOML comparison config](config/examples/batch-ab.toml). Both commits must provide `steward batch`. The runner exports each commit to its own temporary directory and validates that both versions select the same scenes, seed, and time limit.

```sh
steward batch-ab --config steward/config/examples/batch-ab.toml --dry-run
```

Remove `--dry-run` to run the two batches sequentially with the installed Ego Harness. Both commits must match its `steward/dsh` tree. The default selects training and validation. Set `splits = ["validation"]` to run validation alone. `report.json` pairs each scene's results under the data root's `ab/` directory.

## CI test suites

Require the `steward checks passed` commit status in branch protection for `master`. The [Steward CI server](ci/README.md) receives GitHub webhooks for pull requests and the merge queue. It publishes success only when the core and toy suites and the live SAM check pass without skips or expected failures.

The [core test manifest](tests/core_tests.json) covers HTTP and runtime interfaces, scenario loading, simulation, task dispatch, perception phases and robot assets, including the bundled AgileX meshes. The ARM64 server uses Mesa software EGL for offscreen rendering and runs native USD import tests under x86-64 emulation in an offline container. The toy suite runs the profile-specific tests in the [assembly test manifest](tests/assembly_profile_tests.json).

The live SAM check sends a synthetic image to the [configured SAM service](config/perception-services.toml) and requires the Steward client to decode a nonempty mask at the original image size. The client requests prompt labels and confidence scores alongside the masks. An outage or incompatible response blocks merging. The core suite also checks that the Python NovelAnything client probes `/api/health` and requires a ready response.

On each PR, the server also runs [36 v2.2 cases across six benchmarks](ci/README.md) with DeepSeek and SAM. Keep the separate `Steward extensions` status optional. Its results do not affect the required check.

The [manual x86-64 workflow](../.github/workflows/ci-steward.yml) runs `Steward extensions` in four parallel jobs covering Cobot Magic tasks, AgileX USD tasks, chores and puzzles, and remaining Python extensions. The last group also runs RSI and the Steward Harness and Skill tests. Leave these jobs optional in branch protection. Live SAM localization experiments and live Skill tests remain opt-in.

## Windows

Steward runs on Windows with the same commands: `uv sync` installs the `steward` executable under `.venv\Scripts`, and every `.sh` script has a PowerShell counterpart with the same name and arguments. If PowerShell refuses unsigned scripts, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

```powershell
uv sync
.venv\Scripts\steward up --phase phase1-sam
.\scripts\setup-dsh-profiles.ps1          # 构建插件，创建 ego、world、world-task profile
.\scripts\run-ego.ps1 "把杯子放到桌上"      # 机器人智能体
.\scripts\run-world.ps1 --port 3091       # World Harness 浏览器界面
.\scripts\check.ps1                       # Python 测试、DSH 插件编译与测试、组合配置快照比对
.\scripts\install-desktop-app.ps1         # 在桌面创建 Steward 快捷方式：选场景后启动世界、Ego Harness 并打开控制台
```

The desktop launcher writes its logs to `%LOCALAPPDATA%\Steward\Logs`; on macOS they go to `~/Library/Logs/Steward`.

The robot `ego` profile observes and acts through the Ego API; general shell, file and web tools are disabled. The `world` and `world-task` profiles use the World Control API for assets, scenes and episodes. Robot and World Harnesses use separate `DSH_HOME` directories.

### Native benchmark setup

Use 64-bit Python 3.11 on Windows with the published catalog. Leave `STEWARD_BENCH_ROOT` unset and omit `--bench-root`. Choose a benchmark in `/console` to see its installation command. Run it in the Steward terminal and refresh the catalog. The command installs the selected Python dependencies into a private environment under `~/.cache/steward/windows` or `$XDG_CACHE_HOME/steward/windows`. LIBERO and LIBERO-PRO share an environment. The adapter can also use the active interpreter when the required modules are already present.

```powershell
steward benchmark install --benchmark libero
steward up --scenario bench:libero --split train --index 0 --bench-mode smoke
```

**启动预览** starts the selected simulator. **场景自检** runs an independent episode to check the robot identity, RGB-D frames, arm motion and evaluation record. Neither calls a model. The first launch downloads and verifies the benchmark’s shared assets. Stopping during setup retains completed downloads. A confirmed agent run reads the task and final success flag from the adapter. It uses anonymous simulator masks where available and local depth clusters for other RGB-D frames. Previews and self-checks do not count as successful tasks.

| Benchmark ID | Windows requirements and limits |
|---|---|
| `metaworld`, `libero`, `libero-pro`, `vlabench` | Native OpenGL. VLABench setup also installs a checksum-verified copy of the motion planner from GitHub. |
| `libero-plus` | Install ImageMagick x64 with DLLs and set `MAGICK_HOME` to its installation directory before setup and launch. |
| `aloha` | Preview, smoke and robot port only. |
| `calvin` | Building PyBullet from source requires the MSVC C++ build tools and Windows SDK. |
| `maniskill3` | Vulkan driver and CPU simulation. The controller uses its Torch inverse kinematics solver if SAPIEN omits Pinocchio. |
| `robocasa` | The adapter uses the MuJoCo and NumPy versions required by the kitchen assets. Its clock counts idle time. |
| `molmospaces` | Experimental. Check the installed assets with a self-check before running an agent. |
| `maniskill2`, `simplerenv`, `robotwin` | Browse on Windows. Launch on Linux with the required SAPIEN 2 or MPLib build. |

## Layout

| Path | Contents |
|---|---|
| `src/steward/scene` | Shared SceneState, validation and MJCF conversion |
| `src/steward/assets`, `authoring` | Asset generation, validation, previews and catalog; scenes and scenarios |
| `src/steward/world` | WSim and Steward host, WCA and robot ports |
| `src/steward/ego` | Ego Runtime: estimation, ESim, skills and Ego API |
| `src/steward/observer` | Ego-State evaluation against World State |
| `dsh/` | DeepSeek Harness plugins and bundles pinned to `@deepseek-ai/dsh@0.2.1-rc.3` |
| `scripts/` | Profile setup, checks and multi-seed regressions |
| `config/perception-services.toml` | Remote perception service endpoints, health checks and APIs; steward.md 13.7.6 |
| `config/segmentation.toml` | Robot segmentation vocabulary, thresholds, cropping and geometry fusion for `phase1-sam`; steward.md 13.7.7 |
| `compat/snapshots` | Composed configuration snapshots |

Runtime data is written to `var/` and excluded from version control.
