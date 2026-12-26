# Agentic experiment tools

Run these commands from the `steward/` directory inside a checkout. Use an
isolated copy with Steward's Python dependencies and the DSH workspace
dependencies installed. Build DSH first if necessary.

```bash
pnpm --dir dsh build
python -B experiments/agentic/install_dsh.py
python -B experiments/agentic/test_dsh.py
```

The installer updates only `dsh/packages/dsh-tool-ego/lib/index.js`. Running
it twice produces the same file. Reapply after a clean DSH build. Both Python
commands also accept a path to another compiled `dsh/` directory. The test
uses the built tools and the runtime client with a loopback HTTP server.

After creating the local profile with `bash prepare_profile.sh` in `experiments/agentic`, run `bash boot.sh check_request.py` there. The check launches fresh DSH sessions against loopback, captures the first model request for Bridge and both Lite settings, and checks the ordered tool definitions. It uses an offline credential and needs no simulator or NPU.

## Choosing the engine

Use the same `STEWARD_EGO_ENGINE` setting for new Ego and DSH processes. Changes
take effect on restart. Leaving the variable unset preserves stock selection.

| Value | Motion contract |
| --- | --- |
| `bridge` | Start the experiment's Bridge server. Submit measured waypoints to `move_arms`, either inline or via a current Python `program_id`. |
| `universal_lite` | Explicit waypoints and bounded TCP, gripper and mobile base actions. Set `STEWARD_LITE_LEGACY_SKILLS=1` for both processes to restore native tools and receipts. Native manipulation cannot drive the base. |

Bridge uses its own experiment runner. For Lite, start Steward Ego
against an existing standard Robot Port. The example assumes a LIBERO Panda,
local service configuration and a working Steward perception sandbox image.
Use the body and port reported by the actual simulator. Leave
`--body-controls` and `--action-cameras` off.

```bash
export STEWARD_SOURCE="$PWD"
export PYTHONPATH="$PWD/src:$PWD/rsi/src:$PWD"
export STEWARD_ASSEMBLY_PROFILE=off STEWARD_RUNTIME_PLUGINS=1
unset STEWARD_PYTHON_BELIEF_MODE STEWARD_RGBD_ESTIMATOR
export STEWARD_EGO_ENGINE=universal_lite
export STEWARD_PERCEPTION_SERVICES=/path/to/services.toml
python -B -m steward.cli ego --robot-url http://127.0.0.1:7410 \
  --body libero-mounted-panda --api-port 7420 --out-dir "$(mktemp -d)" \
  --segmentation-config config/segmentation.toml
```

Use the built DSH Ego profile pointed at that Ego service. Example prompts
are in [hooks/prompt.txt](hooks/prompt.txt) and
[lite/prompt.txt](lite/prompt.txt). Complete an `ego_run_python(sam=true)`
observation and install `on_estimate`, `on_plan` and `on_motion` together
before commanding motion. A job status describes controller progress. Verify
the resulting scene with a new observation. Reusing Python source revokes
its previous waypoints and related receipts even when the new call fails.
Explicit waypoints carry no automatic collision avoidance.

## Offline Python checks

The tests use fake Robot Ports and the checked-in embodiment profiles.
No simulator, model account, SAM service or sandbox container is needed.

```bash
export PYTHONPATH="$PWD/src:$PWD/rsi/src:$PWD"
export STEWARD_SOURCE="$PWD" STEWARD_EGO_ENGINE=universal_lite
export STEWARD_ASSEMBLY_PROFILE=off STEWARD_RUNTIME_PLUGINS=1
cd experiments/agentic
python -B -m unittest universal.test_universal_objects lite.test_lite_motion lite.test_lite_integration
```

## Optional visual localization

Set `STEWARD_POINT_SAM_PORT` on the robot worker after starting the
[local point segmentation service](../../npu/POINT_SAM.md). When the robot
advertises `pointSegmentation`, DSH adds `ego_locate(target, camera?)`.
The service checks a target against RGB and a segmented region. The robot
uses the same camera packet for depth. Treat mixed or relative matches as
hypotheses and verify them with RGB-D. An abstention supplies no point.
Localization does not move the robot, edit tracks or replace the SAM and
callback checks required for scoring.
