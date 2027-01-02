# Universal RSI

English | [中文](README.zh.md)

Universal RSI provides a single command for experience rehearsal, benchmark evaluation and verified policy evolution. The existing `steward-rsi` command remains available. The `evolve` command uses the three-role runtime in [agentic](../experiments/agentic/README.md).

## Roles and authentication for `evolve`

When you run `python -m steward_rsi evolve`, the controller schedules tasks, records evidence and applies promotion rules. Three roles execute tasks, propose changes and review candidates.

| Role | Responsibility | Model and authentication |
| --- | --- | --- |
| **Explorer** | Operates the robot, writes Python during each episode and records observations and actions. | Set `DEEPSEEK_API_KEY` in each worker's local environment for the Ego Harness. |
| **Evolver** | Studies public episodes, proposes changes and revises candidates after review. | Uses the controller's Codex login by default. `RSI_EVOLVER_MODEL` overrides `RSI_CODEX_MODEL`. Only Evolver can use a separate key file through `RSI_EVOLVER_AUTH=api_key` and `RSI_EVOLVER_KEY_FILE`. |
| **Verifier** | Reviews the candidate and test plan before the pilot, assesses pilot outcomes and reviews public results if the candidate reaches full evaluation. | Each review starts a fresh Codex session on the controller. `RSI_CODEX_MODEL` selects the model and defaults to the CLI's model. |

Evolver and Verifier can use the same model while keeping their sessions independent. `evolve` ignores the `[advisor]` settings in `rsi.toml`. Verifier reviews only public evidence. The controller runs the 12 final cases separately and applies the [promotion rules](../experiments/agentic/RSI.md).

## Start a Universal RSI campaign

Use Python 3.11 or later at the repository root. The offline check verifies the public panel, policy and protocol. It creates no campaign and needs no SSH, robot, model or accelerator.

```bash
python -m pip install -e "steward/rsi[evolution]"
python -m steward_rsi evolve --profile research --rounds 3 --controls 3 --memory v0 --state-dir ./runs/first --dry-run
python -m steward_rsi evolve --profile research --controls 3 --memory v0 --worker-env
```

Copy the printed switches into each worker's trusted local configuration before staging. Follow the [worker setup](../experiments/agentic/RSI.md) and [research setup](../experiments/agentic/RESEARCH.md) for private paths, models, images, SSH and device allocation. Run the first `evolve` command without `--dry-run` on the controller. Preserve the same options to resume. Select an approved policy for a fresh campaign with `--baseline /absolute/path/to/approved.json` and set `RSI_BASELINE` to a local copy on each worker.

| Command | Purpose |
| --- | --- |
| `evolve` | Run Explorer, Evolver and Verifier with a fixed policy and 1 to 99 rounds. Profiles are `research` (default, slim Lite with code editing), `lite` (bidirectional Lite) and `bridge`. |
| `round` and `rehearse` | Run the existing configured benchmark or assembly loop, inspect episode scores and rehearse World-ICL experience. |
| `replay TAG CELL [--packet CELL]` | Send a recorded public Explorer program and a recorded sensor packet to the research worker's isolated diagnostic runtime. This checks code against recorded inputs without advancing a simulator. |
| `report ./runs/first` | Read aggregate public results locally. Rounds without a full public evaluation have no success rate. |

The default `--backend broker` uses the controller's existing research tools. `--backend native` requires research mode, a configured Evolver model and a pinned development image. `--memory off` is the default. `--memory v0` adds the same bundled World-ICL retrieval used by the benchmark runner to every paired Explorer prompt. The controller pins the retrieval code and library digest. The worker records the selected cards and verifies the prompt again after execution. Rehearsal updates cannot change an active campaign.

With `--controls 3` (default), each public task gets three independently scored baseline runs. The first valid run in slot order agreeing with the majority supplies the actual evidence. `--controls 1` retains the original single control. Keep the 48 public tasks separate from the final 12 verifier cases. Only changed outcomes receive a candidate retest. `first_net` measures the difference in first-pass successes, while `stable_net` counts confirmed gains minus confirmed losses after exposure checks. A verified repair can be promoted without improving the success rate. The [promotion rules](../experiments/agentic/RSI.md) govern both paths.

## Run assembly episodes with `round`

This tutorial covers the assembly example for `python -m steward_rsi round`. Skip it when running the three-role `evolve` command. Assembly scoring tracks parts, holes and screws. You can test a change from an intermediate state before a full episode regression.

### Choose an assembly task

1. **Reproduce the airplane.** The default task. From scratch on GPU, all four screws are seated in about 6 to 7 of 100 episodes, so run a batch: 8, 32 or 64 episodes on an 8-card machine give you successful episodes to look at.
2. **Keep iterating.** Each round finds the weakest stage and improves it; see [One improvement iteration](#one-improvement-iteration). The next stage to work on is aligning the landing-gear holes.
3. **Try the car, or another task.** The car kit sits on the second table of the same scene: set `[task].name = "car"` and run the same loop.
4. **Make it general.** Put several tasks into the loop and keep only the changes that help all of them. Skills that carry over to many tasks are general skills. Hold out some unseen tasks that take no part in the iteration and use them only for checking.

### Model settings for the assembly example

In this example, the controller drives the robot and the advisor suggests improvements after the batch. Use `round --no-review` to skip this review. The default controller uses the DeepSeek settings in [Step 2](#step-2-controller-key-and-model). The advisor reads credentials from `rsi.toml` or the environment variable named by `api_key_env` in [Step 3](#step-3-advisor-key). To share a DeepSeek key, also set `DEEPSEEK_API_KEY` in the shell running `round` because the advisor does not read `steward/.env`.

### Prerequisites

- A multi-card Linux machine (the example configuration assumes 8 cards; change `[machine].devices` to match yours): NVIDIA GPUs with EGL rendering, or Ascend NPUs with the optional [`steward-npu`](../npu/README.md) package installed in the simulation environment.
- Steward's own requirements (see [Running the toy-assembly evaluation yourself](../docs/assembly-profile.md) ([中文](../docs/assembly-profile.zh.md))): Python 3.11+, `uv`, Node.js and pnpm, a MuJoCo setup that can render.
- A reachable segmentation/perception service (SAM 3) that you host yourself, configured in `steward/config/perception-services.toml` and `steward/config/segmentation.toml`. The repository ships no hosted inference. With several cards you may give each card its own service via `[machine].segmentation_configs`.
- A DeepSeek API key for the controller and a key for the advisor you choose.
- Budget: an episode is limited to 75 minutes of wall-clock time by default (`[machine].wall_minutes`); asset building and start-up come on top.

Every command below starts in the repository root, and every path is relative to it. A block that changes directory says so and returns to the root at its end.

### Step 1: install Steward

```sh
cd steward
uv sync
./scripts/setup-dsh-profiles.sh     # builds the Harness plugins and creates the robot and world profiles
uv run steward services             # checks that your perception services are reachable
cd ..                               # back to the repository root
```

`setup-dsh-profiles.sh` creates the robot Harness home `steward/var/dsh/robot-1` with the profile `ego` (or under `$STEWARD_DSH_VAR/robot-1` if you set that variable).

### Step 2: controller key and model

1. Key. Create `steward/.env` (git-ignored) with:

   ```sh
   DEEPSEEK_API_KEY=sk-...
   ```

   `steward up` reads this file when it starts the robot's Harness for a task. The Harness's DeepSeek provider speaks the Anthropic Messages protocol and sends requests to `https://api.deepseek.com/anthropic` by default. To use another endpoint that speaks the same Messages protocol, add `DEEPSEEK_BASE_URL=...` to the same file.

2. Model. The shipped Harness profiles use provider `deepseek-official` with model `deepseek-flash`. To choose another model, add this entry to `steward/var/dsh/robot-1/profiles/ego/cordis.patch.yml` (create the file if it does not exist):

   ```yaml
   - id: agent-default-model
     config:
       provider: deepseek-official
       model: deepseek-flash
       # reasoningEffort: high   # optional; omitted means the provider default
   ```

   The per-step reasoning effort of the robot's reflection plugin is set in `steward/dsh/packages/dsh-bundle-doro/cordis.patch.yml` (`steward-ego-reflection` → `effort`, all `low` as shipped).

`python -m steward_rsi check` reports whether the controller key is present in `steward/.env` and whether the `ego` profile exists and overrides the model; it never prints the key.

### Step 3: advisor key

```sh
cp steward/rsi/rsi.example.toml steward/rsi/rsi.toml    # rsi.toml is git-ignored
```

In `rsi.toml`, set `[advisor].provider` to `"claude"`, `"openai"` or `"deepseek"`, then fill the matching section. For each provider either write the key into `api_key`, or leave `api_key = ""` and export the variable named in `api_key_env` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY` by default). A key written in the file wins over the environment. Keys are never written to logs, prompts or error messages.

| Provider | Request | Fields sent |
| --- | --- | --- |
| `claude` | `POST {base_url}/v1/messages` (Anthropic Messages API) | `model`, `max_tokens`, `system`, `messages` with base64 `image` blocks, `output_config.effort`, optional `thinking: {type: "adaptive"}` |
| `openai` | `POST {base_url}/chat/completions` | `model`, `messages` with `image_url` data URLs, `max_completion_tokens`, `reasoning_effort` |
| `deepseek` | `POST {base_url}/chat/completions` (OpenAI-compatible) | `model`, `messages` with `image_url` data URLs, `max_tokens`, `reasoning_effort` |

The model names in `rsi.example.toml` are placeholders: `claude-opus-5-5`, `REPLACE_WITH_OPENAI_MODEL` and `deepseek-flash`. Replace them with models your account can use. `base_url` can point to any gateway that speaks the request format in the table. Reasoning tokens count against `max_tokens`. A refusal, an empty reply or a reply cut off by the token limit stops `review` with an error that names the cause, and no `advice.md` is written; for a cut-off reply, raise `max_tokens` or lower `effort`.

Relative paths inside `rsi.toml` (`output_dir`, `start_state_dir`, ...) are resolved against `steward/rsi/`, the directory that holds the file. Also set `[machine]` (backend, devices, episodes per device, wall-clock limit, the simulation Python) and `[task]` (`name = "airplane"` or `"car"`, seeds; the number of seeds is the number of episodes in the batch).

### Step 4: install this package

In any Python 3.11+ environment (the simulation environment is fine):

```sh
python -m pip install --no-deps -e steward/rsi
# or, without installing:  export PYTHONPATH=$PWD/steward/rsi/src
```

### Five-minute start: check, then a round

`STEWARD_RSI_CONFIG` names the configuration file for every command (`--config` does the same per command):

```sh
export STEWARD_RSI_CONFIG=$PWD/steward/rsi/rsi.toml
python -m steward_rsi check --offline   # configuration, Steward, controller key and profile, advisor key
python -m steward_rsi check             # also sends one short request to the advisor
python -m steward_rsi round --dry-run   # prints every command and environment variable; starts nothing
python -m steward_rsi round --name baseline
```

`round` runs `run`, then `score`, then `review`. The results are in `steward/rsi/runs/baseline/`. Each round needs a new `--name`; `run` and `round` refuse a round directory that already holds episode data.

```
steward/rsi/runs/baseline/
  plan.json, pids.jsonl                 what was started (every process group the runner owns)
  ep000-seed0/
    episode.json                        seed, device, ports, end reason, robot error/end messages, wall time
    world_initial.json, world_state.json, truth_samples.jsonl   World State snapshots
    frames/*.jpg                        rendered views for the advisor
    receipts/                           skill receipts and assembly-session events (STEWARD_RECEIPT_LOG_DIR)
    logs/build.log, up.log, runner.log
    root/, dsh/robot-1/                 this episode's own data root and Harness home
  score/funnel.md, score/score.json     funnel and per-episode results
  score/review_prompt.md, score/advice.md   exactly what the advisor saw, and its answer
```

What `run` does per episode: builds the toy-assembly assets in a private data root; copies the robot Harness home so sessions and saved capabilities do not leak between episodes; starts `python -m steward.cli up` (GPU) or `python -m steward_npu up` (NPU) with `--no-dispatch-task`, its own ports and its card (`CUDA_VISIBLE_DEVICES`/`MUJOCO_EGL_DEVICE_ID`, or `NPU_DEVICE`); sends the task file to the robot through the console chat; samples the World State every 30 s; and ends the episode when the robot's turn ends (the chat accepted the task and then reports the robot not busy), the world exits, or the wall-clock limit is reached. The robot's error and system messages from the chat during the turn go into `episode.json` as `endMessages`. It then saves the final state and stops the process group it started. It never signals processes it did not start. Ctrl-C or SIGTERM ends every running episode, including one that is still building assets. In `--dry-run` output and `plan.json`, values of `[machine].env` variables whose names contain `KEY`, `TOKEN`, `SECRET` or `PASSWORD` appear as `<redacted>`; the episodes receive the real values.

### One improvement iteration

1. **Baseline.** Run a round from scratch (no `start_state_dir`). Read `score/funnel.md` and `score/advice.md`.
2. **Pick one change.** The advice answers four fixed questions: the worst stage with counts, the most likely cause, exactly one change and where to make it (task text, operator note, skill parameter or `STEWARD_*` setting), and how to verify it from an intermediate state. Make that one change only.
3. **Export the state just before the worst stage.** `score.json` lists, per episode, when each hole was first seated (`holeFirstSeatedWallS`). Pick an episode and a time shortly before the stage that fails and export it:

   ```sh
   python -m steward_rsi save-start steward/rsi/runs/baseline/ep003-seed3 --at 1500 --out steward/rsi/states/before-gear
   ```

   This writes `<seed>.json` for each seed in `[task].seeds` (`--seeds 0,1,2` to choose) in the format read by `STEWARD_START_STATE_DIR`. `--with-robot` also stores the robot base pose and joint values. Objects held by the robot at that moment are not re-grasped; the command warns you.
4. **Verify from that state.** Set `[task].start_state_dir = "states/before-gear"` (relative to `steward/rsi/`), run a small round (for example 4–8 episodes, shorter `wall_minutes`), and compare only the counts of the worst stage with the same start state before the change.
5. **Regression.** Clear `start_state_dir` and run a whole-episode round. Keep the change only if completion did not drop and no new interference with the other kit appeared. Report intermediate-state rounds separately from from-scratch rounds; never pool them.

### Scoring

The scorer derives everything from the scenario definition, so the same code scores the car and the airplane:

- The goal `toy_assembly_goal()` in `steward/src/steward/authoring/service.py` is read with `ast` (a bundled copy is used if the source is absent). Its constraints form groups; each group is a kit, and the constraint anchor is the kit body (`w:car-body`, `w:plane-fuselage`).
- Screw holes come from the `screw-hole` affordances in the World State. Each body hole is assigned the part asset whose goal offset is nearest to the hole's position in the body frame (for the car: `wheel_0`…`wheel_3` → `car-wheel`; wheels are interchangeable).
- The scene definition `toy_assembly_spec()` in the same file (also read with `ast`, with a bundled copy) places each entity `on` a support. The kit table is the support the body is placed on; authorized screws are the screws placed on that table. Kits from a start state exported mid-assembly are therefore the same as from scratch.

Per body hole: **placed** (a hole of the right part within the goal position tolerance, 4 cm, its axis pointing the same way as the body-hole axis within 20°, as the simulator requires before it fastens two holes), **aligned** (also lateral offset ≤ `threshold_mm`), **seated** (also a screw fastens the two holes). An episode is **complete** when every hole is seated (and so also placed and aligned) with an authorized screw and lateral error ≤ `threshold_mm` (20 mm by default), the assembly rests on its own table, the robot holds none of it, no screw of the other kit fastens it, and no part or screw of the other kit is seen moved (> 2 cm or 10°) or held by the robot in the final snapshot or in any World State sample. The strict result at `strict_mm` (6 mm) is always reported too. Episodes without snapshots count as infrastructure failures and are excluded from denominators.

### Running episodes by hand

You can also skip `run`: start each episode as described in [Running the toy-assembly evaluation yourself](../docs/assembly-profile.md) ([中文](../docs/assembly-profile.zh.md)) and collect the files `score` needs. In the first shell, from the repository root:

```sh
EP=$PWD/steward/rsi/runs/manual/ep000-seed0
mkdir -p "$EP/receipts"
export STEWARD_ASSEMBLY_PROFILE=toy STEWARD_FASTEN_MODE=seat STEWARD_NOSLIP=5
export STEWARD_RECEIPT_LOG_DIR=$EP/receipts
(cd steward && uv run steward --root ./var/ep0 build-toy-assembly \
  && uv run steward --root ./var/ep0 up --scenario toy-assembly --phase phase1-sam --seed 0 --no-dispatch-task)
```

In a second shell, from the repository root, once the console is up (default World port 7400):

```sh
EP=$PWD/steward/rsi/runs/manual/ep000-seed0
curl -s localhost:7400/wca/scene > "$EP/world_initial.json"
python3 -c 'import json,sys; print(json.dumps({"agent":"robot","message":open(sys.argv[1]).read()}))' \
  steward/rsi/src/steward_rsi/tasks/airplane.md | curl -s -H 'Content-Type: application/json' -d @- localhost:7400/console/chat
# when the robot's turn has ended or your time limit is reached:
curl -s localhost:7400/wca/scene > "$EP/world_state.json"
```

Then, still from the repository root and with `STEWARD_RSI_CONFIG` set as above, `python -m steward_rsi score steward/rsi/runs/manual` and `python -m steward_rsi review steward/rsi/runs/manual/score`. Optional extras: `truth_samples.jsonl` (one `{"elapsed_s": ..., "state": <scene>}` per line) enables milestones and interference checks over time; `frames/final-kit.jpg` gives the advisor an image (`/wca/render?camera=overview&format=jpeg`).

### Task texts

The task texts ship inside the package, in `steward/rsi/src/steward_rsi/tasks/`. `airplane.md` is the repository's [operator notes](../docs/toy-assembly-operator-notes.md) with a one-paragraph task statement for the airplane kit. `car.md` applies the same rules to the car kit (wheel hub to side body hole, the four car screws, no screwdriver action, `finalPose: "as_is"`). The file is sent unchanged as the operator message; the console adds the robot's standard brief.

### Notes

- The runner stops each episode's `steward up` process group with SIGTERM and, after 60 s, SIGKILL. Steward starts the robot's Harness in its own process group and normally stops it on SIGTERM; if `steward up` has to be killed, a Harness process may outlive it. Check `pids.jsonl` and `logs/` after interrupted rounds.
- The goal's car offsets place the wheels around the body in the plane; the scorer uses them only to assign holes to part assets, not as a success criterion.
- Each episode builds its own assets; this costs start-up time but keeps episodes independent.
- The scorer reads World State snapshots, which robots never see; it is an evaluator, not a robot input.
- Interference with the other kit is judged from the final snapshot and the samples taken every `[run].sample_every_s`; a part picked up and put back between two samples does not appear in them.
- Each episode's `dsh/robot-1/` is a copy of the robot Harness home, including its credential files. Relative symbolic links that point outside the Harness home are stored as absolute links in the copy.

## Benchmarks, paired acceptance checks and SFT export

Without modifying `steward/dsh/` or changing the default `toy-assembly` behavior, `steward_rsi` also supports:

- **Model-agnostic OpenAI-compatible controller (`[controller]`, `proxy`)**: set `[controller].provider = "openai_compat"` with `base_url` and `model` (local 4B/180B `sglang`/`vllm` on NPU/GPU or any OpenAI-compatible API). The Harness already speaks OpenAI Chat Completions through its `llm-pi-ai` provider (`api: openai-completions`), so no protocol translation is involved. For each episode `steward_rsi` starts a recording proxy (`openai_bridge.py`) in front of `base_url` and points the Harness at it: in `toy-assembly` rounds it writes a home-level `cordis.patch.yml` into the episode's Harness copy (requires `[run].isolate_harness = true`); benchmark jobs receive the same rows in the file named by `STEWARD_RSI_MODEL_PATCH`, plus `STEWARD_RSI_BRIDGE_URL`. The upstream key stays in the proxy; the Harness gets a placeholder. With `record_traces = true` the proxy writes `trace.jsonl` with one incremental row per call (only the messages added since the previous call, including thinking text and tool calls). Run it standalone via `python -m steward_rsi proxy --upstream http://127.0.0.1:8396/v1 --model local-4b --print-patch`.
- **Generic multi-benchmark rounds (`[task].backend = "benchmark"`)**: schedule any `[[benchmark.jobs]]` list across GPU/NPU cards (`STEWARD_BENCH_RENDERER=auto|native|cpu|t2|t3|t4`), score official `eval.json` outputs into unified `score.json` / `funnel.md`, and feed directly into `review`.
- **Paired acceptance checks (`gate`)** inspect protected code and same-seed A/B results without invoking the `evolve` Verifier.
  ```sh
  python -m steward_rsi gate --diff-base origin/main --diff-head HEAD \
    --baseline steward/rsi/runs/base --candidate steward/rsi/runs/cand
  ```
  Checks candidate diffs for edits, deletions, and renames under protected paths (`steward/dsh/`, `steward/benchmarks/`, world/scene/authoring code; `[gate].protected_paths` can add more but not remove these), ground-truth reads (`w:`, `world_state.json`), and task/seed branching. It then pairs every valid baseline episode with the candidate episode of the same `(benchmark, task, seed, renderer)`; a missing or invalid candidate episode counts as a failure. It enforces holdout-seed isolation, minimum net gain, and maximum single-group drop. Scoring takes the port's own `success` (`success_ever` only when `success` is absent) and treats a record without `official_comparable` as comparable only for the native renderer.
- **Teacher trajectory SFT export (`export-sft`)**:
  ```sh
  python -m steward_rsi export-sft steward/rsi/runs/r1 --out steward/rsi/runs/sft_r1.jsonl
  ```
  Exports verified passing episodes (preserving multi-turn `reasoning_content` and `tool_calls`, excluding holdout seeds, deduplicated by digest) to OpenAI SFT JSONL.
- **World-ICL memory**. RSI loads the bundled V0 cards by default. Set `enabled = false` under `[world_icl]` to disable retrieval, controller guidance and the advisory Ego ledger together. The default `inject_only` mode does not start rehearsal. Use `mode = "full"` for automatic rehearsal after review. The older `learn = true` setting still selects this mode when `mode` is omitted. Dry runs, `round --no-review` and `round --no-rehearse` skip automatic rehearsal.
- **8-card Ascend NPU templates**: see [`SERVING_NPU.md`](SERVING_NPU.md) and `profiles/npu_8card_{4b,180b_quant,api}.toml`. `check` also probes `npu-smi info` on NPU hosts and flags any configured card reporting `Alarm`.

## Universal evaluation on v2.1

[Universal (#130)](https://github.com/hengliao1972/steward/pull/130) scored **634/1,728 (36.69%)** across validation and test using the SimplerEnv verdict at shutdown (`SuccessWithSimplerSnapshot`). The [episode CSV](universal-v21.csv) includes every planned case once. The [v2.1 manifest](../src/steward/benchmark-splits.v2.1.json) supplies the tasks. This full evaluation used native rendering, SAM3, World-ICL retrieval and DeepSeek Flash with `medium` reasoning for control and `low` for vision. The time limit was 1,800 seconds per episode, or 720 seconds for LIBERO test.

| Benchmark | Split | Selection | [#104](https://github.com/hengliao1972/steward/pull/104) | Universal |
|---|---|---|---:|---:|
| MetaWorld | Validation | 9 tasks × variants 10–14 | 16/45 (35.56%) | 29/45 (64.44%) |
| MetaWorld | Test | 5 tasks × variants 0–9 | 10/50 (20.00%) | 10/50 (20.00%) |
| RoboTwin | Validation | 8 tasks × keys 10–14 | 22/40 (55.00%) | 29/40 (72.50%) |
| RoboTwin | Test | 10 tasks × keys 0–4 | 11/50 (22.00%) | 28/50 (56.00%) |
| LIBERO | Validation | 26 tasks × `init` 0–2, 640×480 | 21/78 (26.92%) | 55/78 (70.51%) |
| LIBERO | Test | 150 PRO + 200 Plus, `init=0`, 128×128 | 106/350 (30.29%) | 130/350 (37.14%) |
| RoboCasa | Validation | 53 `pretrain` tasks × seeds 100–104 | — | 31/265 (11.70%) |
| RoboCasa | Test | 50 `target` tasks × seeds 200–204 | 13/250 (5.20%) | 22/250 (8.80%) |
| Built-in Steward | Validation | 6 scenes × seeds 100–104 | — | 1/30 (3.33%) |
| Built-in Steward | Test | 6 scenes × seeds 200–204 | — | 3/30 (10.00%) |
| SimplerEnv | Test | Last observation, one run per `key` and `idx` pair | — | **296/540 (54.81%)** |
| SimplerEnv | Test | Step 80 in the same runs | — | 26/540 (4.81%) |

**Scope.** The seven rows with published scores total 199/863 (23.06%) for #104 and 303/863 (35.11%) for Universal. A dash marks an unpublished score. All five original collections together give Universal 338/1,188 (28.45%). RoboCasa’s `pretrain` label identifies the task source. All selections exclude the training split. RoboTwin keys index clean-50 demonstration seeds with unseen instructions. These results cannot be compared with official RoboTwin scores. Differences in initial states and model outputs limit direct comparisons with #104.

**SimplerEnv.** The two rows describe the same 540 episodes at 3 Hz. The last observation gives 145/458 (31.66%) on validation and 489/1,270 (38.50%) on test across all benchmarks. The CSV’s `Success` counts only observed step-80 successes for SimplerEnv. Of the 228 runs that reached step 80, 26/228 (11.40%) succeeded there. The other 312 ended early, leaving their step-80 outcomes unknown. This second measure gives 219/1,270 (17.24%) on test and 364/1,728 (21.06%) overall.

For its six SimplerEnv cases, the [36-case CI check](../ci/README.md) stops on the first official success from step 1 through 80. Neither historical column captures every intermediate step, so the CSV cannot reconstruct the CI result.

**Counting.** `Index` and `Rep` start at zero. `Attempt` starts at one. Only five cases required retries after eight infrastructure failures. Of the 568 rows with `State=agent_done`, 270 had a successful SimplerEnv snapshot. The remaining 298 agent exits, 295 horizon limits and 501 timeouts count as failures, including one Steward timeout with a satisfied goal. In 1,712/1,728 episodes (99.07%), logs confirm a successful online Python call with SAM, plugin installation and all three live callbacks.

## Steward performance baseline V0

The [15 workflow cards](src/steward_rsi/data/world_icl_v2_unified.json) contain reusable action sequences, checks and recovery advice. For example, when placing an object in a drawer, check the opening, confirm the grasp and verify the release. Universal Ego records attempts in `shadow` mode and can warn about repeated failures without blocking an action. The benchmark adapter scores the episode.

### Results on dataset v2.1

The [v2.1 manifest](../src/steward/benchmark-splits.v2.1.json) changes only the LIBERO test set. It selects 150 LIBERO-PRO and 200 LIBERO-Plus tasks, each with `init=0`. All other tasks and splits match v2.

V0 covers the five collections below, with 1,789 planned episodes across 930 tasks. Training accounts for 407 tasks and 601 episodes, validation for 102 tasks and 458 episodes, and testing for 421 tasks and 730 episodes. Use the episode counts in the table for each task. Reuse these tasks and counts for subsequent performance comparisons. Pending rows have no reported score and are excluded from scoring.

| Benchmark | Split v2.1 | Tasks | Episodes per task | Planned episodes | Successes / episodes (success rate) |
|---|---|---:|---:|---:|---:|
| MetaWorld | Train | 36 | 2 | 72 | Pending |
| MetaWorld | Validation | 9 | 5 | 45 | 16/45 (35.6%) |
| MetaWorld | Test | 5 | 10 | 50 | 10/50 (20.0%) |
| RoboTwin | Train | 32 | 2 | 64 | Pending |
| RoboTwin | Validation | 8 | 5 | 40 | 22/40 (55.0%) |
| RoboTwin | Test | 10 | 5 | 50 | 11/50 (22.0%) |
| LIBERO | Train | 104 | 2 | 208 | Pending |
| LIBERO | Validation | 26 | 3 | 78 | 21/78 (26.92%) |
| LIBERO | Test | 350 | 1 | 350 | 106/350 (30.29%) |
| RoboCasa | Train | 213 | 1 | 213 | Pending |
| RoboCasa | Validation | 53 | 5 | 265 | Pending |
| RoboCasa | Test | 50 | 5 | 250 | 13/250 (5.20%) |
| Built-in Steward | Train | 22 | 2 | 44 | Pending |
| Built-in Steward | Validation | 6 | 5 | 30 | Pending |
| Built-in Steward | Test | 6 | 5 | 30 | Pending |
| **Total** | — | **930** | — | **1,789** | — |

### Reproduce the 18 validation cases from #96

Revision `f574966895ca24dd1ff0c43309281e5f427a4639` passed **11/18 (61.1%)** on the [18 validation cases from #96](https://github.com/hengliao1972/steward/pull/96), one trial per task. RoboTwin and LIBERO each passed 4/6 and RoboCasa passed 3/6. See the [per-episode results](baseline-v0.csv). These 18 episodes are reported separately and excluded from the table above.

From the repository root on Linux, use Python 3.11+, Steward, a built DSH with an Ego profile, a working SAM service and the installed v2 benchmarks. Set `STEWARD_BENCH_ROOT` to the benchmark root, `DEEPSEEK_API_KEY` in the environment and `DSH_HOME` if the template is outside `steward/var/dsh/robot-1`. Use a fresh output directory per run. Live commands incur model and simulator costs.

```sh
export PYTHONPATH="$PWD/steward/src:$PWD/steward/rsi/src${PYTHONPATH:+:$PYTHONPATH}"
python -m steward_rsi.baseline --bench-root "$STEWARD_BENCH_ROOT" --renderer native --out runs/v0 --dry-run
python -m steward_rsi.baseline --bench-root "$STEWARD_BENCH_ROOT" --renderer native --out runs/v0
```

The validation command checks the split and card library hashes, retrieves guidance from each port's instruction and writes `summary.json` after 18 scored episodes. It uses the native renderer, Universal Ego and DeepSeek Flash with medium controller effort, low vision effort, a 1,048,576-token controller context and a 32,768-token output cap. Startup waits allow 240 seconds each and the agent gets 1,800 seconds. Infrastructure errors stop the run. For a control run, prefix the validation command with `STEWARD_WORLD_ICL=0` and choose another output directory.

For T4, T5 and T6, check `eval.json` for `renderer_pipeline` and `renderer_verified`. MuJoCo groups worker replies by camera, resolution, shader, coverage and sampling in `renderer_runtime.camera_profiles`. The counts must cover every render. Cache hits count separately. RoboTwin requires Ascend C captures with shadows disabled. The fixed baseline rejects CPU recovery or missing evidence even when `auto` selected the NPU. An ordinary automatic run can continue with `renderer_verified=false`.

For a renderer comparison, append `--renderer native`, `--renderer t2`, `--renderer t3`, `--renderer t4`, `--renderer t5` or `--renderer t6` and use a fresh output directory per run. These options load the adapters from the checkout with the catalog's interpreters and assets. With an assigned Ascend card, `auto` prefers T5 for the eight supported MuJoCo benchmarks and keeps T4 for RoboTwin. For explicit T5 validation, select `--benchmark libero` or `--benchmark robocasa`. CPU recovery emits a warning. Use `--renderer cpu` to force software rendering. Set `renderer = "t3"` under `[task]` or a benchmark job to pin RSI. See [version history and measurements](../npu/validation/T4-GL8.md). Add `--benchmark robotwin`, `--benchmark libero` or `--benchmark robocasa` for six validation episodes. Training accepts `--renderer` and rejects `--benchmark`. A dry run prints the adapter mode and starts no worker. For T2–T6 execution set `NPU_DEVICE` to one physical card and configure the NPU worker, CANN and operator vendor as described in the [NPU guide](../npu/README.md).

T2 uses unlit textured clay. On RoboTwin the comparison disables shadows and selects raster for Native, the pinned pre-fusion PyTorch shader and transport for T3, or fused Ascend C PBR for T4. For shallow checkouts, export `git cat-file blob 7fda47e98f670c5a66c9ac16325af780fb6c9462 > t3.py` from a full clone, then point `STEWARD_T3_SOURCE` at the file. The adapter verifies its digest. The existing `tex_lit` setting outside this comparison still allows automatic shader selection. On LIBERO and RoboCasa T3 uses the MuJoCo PyTorch sidecar on NPU (`LB_SIDE_PY`), and experimental T4 applies fused shading to T2 visibility. These live comparisons do not load USD.

On Linux, `--renderer t4` starts a worker before the first MuJoCo episode. Sequential LIBERO and RoboCasa episodes share it while the card, interpreter, library paths and NPU settings match. Each episode has a private channel and its own output buffers. The controller closes the worker on exit. Separate invocations share only the disk cache. RoboTwin keeps its own renderer.

MuJoCo T4 defaults to per-vertex Blinn–Phong lighting with Gouraud interpolation. The exporter applies MuJoCo mesh normals and subdivides box faces and planes before T2 rasterization. Fixed world lights and the camera headlight contribute ambient, diffuse and specular terms. Spotlights retain direction, cutoff, exponent and distance attenuation. The shader clamps vertex colors before interpolation and texture modulation. Set `STEWARD_MUJOCO_SHADING=ggx` to reproduce the earlier single-pass T4 experiment.

Visible transparency and the first reflective plane or box each cost one extra color pass. The worker records `shading`, `feature_flags` and `color_passes`. Depth and geometry IDs always use the front pass. Benchmark ports return only RGB and depth. The Gouraud path approximates one transparent layer and one planar reflection, selects cube faces at triangle centroids and omits multisampling. See the [NPU guide](../npu/README.md) for shadow passes and their cost.

For MuJoCo 2.x, send XML to a MuJoCo 3.x interpreter via `LB_SIDE_PY`. Direct scene pack export requires MuJoCo 3.x. Set `STEWARD_NPU_TEX_PYTHON` to the Ascend worker interpreter. Rebuild `SapienBatchPbrShade` with the matching sources (flags 32 for extended lights, 64 for texture modulation and 128 for Gouraud). T4 raises an error if the worker cannot confirm fused execution in the requested mode.

For a render-only check run `steward/npu/benchmarks/robotwin_bench.py` once per mode with the same task, seed and camera, `--warmup 5 --steps 30 --action-steps 0 --save-snapshot reports/MODE --out reports/MODE/result.json` and the appropriate `--robotwin-root`, `--renderer` and single `--tasks` value. Replace `MODE` with each lowercase name. Run `python steward/npu/benchmarks/compare_renderers.py reports` to check paired states and pool RGB and depth errors over the first and last views. Observation times include the render update and camera readback. Task success requires a separate validation run.

For a single-arm placement on a support, Universal Ego checks the released object in the camera observation taken after the motion, even if simulation time has not advanced. A confirmed placement has `verified=true`. If `requires_reobserve=true`, check the scene again before relying on the placement. The `position_source` field distinguishes an observed `placed_pos` from an estimate.

### Continue training on the train split

[The example](v0-train.toml) runs two LIBERO living-room tasks with two initial states each. Training and validation use the benchmark task map to choose the camera mount for each room. Adjust the device and backend for the host. Run, score and rehearse in order. Rehearsal compares candidate guidance against the original episodes and passing controls. It can publish accepted revisions under `steward/rsi/runs/v0-train/wicl/`. The bundled cards and model weights stay fixed. These commands continue from V0. The complete training history that produced the 15 cards is unavailable.

```sh
cfg=steward/rsi/v0-train.toml
run=steward/rsi/runs/v0-train/train
python -m steward_rsi --config "$cfg" run --name train
python -m steward_rsi --config "$cfg" score "$run"
python -m steward_rsi --config "$cfg" rehearse "$run"
```

## Run one benchmark episode

Use `python -m steward_rsi bench-driver` from the repository root with RSI installed. Preview the port and Ego commands without starting the simulator or calling a model.

```sh
python -m steward_rsi bench-driver --bench robotwin --task place_empty_cup --seed 0 --port 20971 --out steward/rsi/runs/cup-0 --dry-run
```

For execution, remove `--dry-run` on Linux with Python 3.11+, the benchmark dependencies, Steward, a built DSH and a configured robot Harness template. Use `--port-python` and `--steward-python` for separate environments. Choose a fresh output directory for each attempt. The driver starts the robot port, connects Ego on the next port and runs DSH in a private copy of the Harness. RoboTwin maps `--seed` to the accepted episode index `--key`. For built-in scenarios such as `--bench steward_bot --task screw-board`, the driver runs `steward.cli up --batch-report` using three consecutive ports.

The driver writes `eval.json` and `logs/`. External ports also produce `driver.json` with exit reasons and return codes. Built-in scenarios keep `steward_report.json`. Exit code 0 indicates a scored episode, including a task failure or timeout with a verdict. Infrastructure errors exit 1 and cancellation exits 130. In port mode each startup wait defaults to 240 seconds and the agent gets 1,800 seconds after startup. The batch runner's `wall_minutes` includes startup and cleanup. See the [API profile](profiles/npu_8card_api.toml) for a batch example.

The scorer excludes cancelled episodes, infrastructure errors and missing verdicts from `successRate`. It reports their count in `infraFailures` and includes all attempts in the denominator of `successRateAll`. The paired gate still counts an invalid candidate as a failure for each valid baseline episode.

## Tests

```sh
PYTHONPATH=steward/rsi/src python -m unittest discover -s steward/rsi/tests -v
```

The tests cover configuration, the run plan (`--dry-run`), Harness copying, episode control against a simulated console chat, scoring on a recorded successful airplane episode (from scratch and from its own final state), prompt assembly and the three provider requests and replies. They need no accelerator, network or Steward installation (two tests compare the bundled goal and scene definition with the repository source and are skipped if that source is absent).
