# Steward CI server

English | [中文](README.zh.md)

The server receives signed GitHub webhooks, runs the [required suites](../README.md) and publishes the `steward checks passed` commit status. The automatic path needs no Actions workflow, runner or repository secret.

## Connect the repository

1. Before merging the switch, a repository administrator adds an active [webhook](https://github.com/hengliao1972/steward/settings/hooks) for `https://linxlab-research.com/steward_data/ci/webhook`. Select `application/json`, enable SSL verification and subscribe to **Pull requests**. Use the value of `/etc/steward-ci/webhook-secret` from a private server terminal. The signed ping must return HTTP 200 with `pong`.
2. Give a fine-grained GitHub token access to this repository only with **Commit statuses** set to **Read and write**. On the server, run `sudo python3 /opt/steward-ci/configure_status.py` in an interactive terminal and paste the token at the hidden prompt. The command replaces the root-only credential and restarts the publisher. Never put either credential in a command argument, log or PR.
3. Check [health](https://linxlab-research.com/steward_data/ci/health) for worker `ok` and reporter `ready`. This checks process availability. Verify write access separately by updating a PR and confirming the status on its latest SHA. Keep `steward checks passed` required on `master` and allow the publishing account as its source. Avoid simultaneously requiring a check pinned to GitHub Actions.

If you enable a merge queue, first configure a [GitHub App webhook](https://docs.github.com/en/webhooks/webhook-events-and-payloads#merge_group) with read access to merge queues to deliver `merge_group` events to the same URL. Repository webhooks alone cover PRs.

## Optional live validation

For each signed PR delivery, [Steward extensions](optional.py) runs [36 v2.2 cases](validation36.json) independently. Keep only `steward checks passed` required in branch protection.

The first five groups use six validation cases each. SimplerEnv has only a test split. Treat these six cases as public regression examples and disclose their use in later evaluations. All 36 cases retain their zero-based v2.1 indices and task parameters. Before dispatch, the [validator](cases.py) checks the trusted list, the [v2.2 split](../src/steward/benchmark-splits.v2.2.json) version and digest, task parameters and [v2.1 scene labels](../src/steward/world/scene_taxonomy.json). Archived jobs and scores retain their original version.

| Benchmark | Split indices | Primary camera (width × height in pixels) | Coverage |
| --- | --- | --- | --- |
| RoboTwin | 0, 1, 2, 3, 6, 7 | 640×480 | Press a bell, hand over a microphone, lift two bottles, arrange a meal, match a mouse to its pad and shake a bottle. These cover all five task types. |
| LIBERO | 1, 10, 11, 21, 22, 24 | 640×480 | Move two moka pots, store butter and close a drawer, lift a pan onto a cabinet, turn on a stove, select milk and locate a bowl between objects. Six task types span all five suites. |
| RoboCasa | 6, 9, 11, 16, 41, 48 | 640×480 | Select a measuring cup, close a fridge drawer, serve a mug, wash produce, use a spatula and slide an oven rack. Six areas use distinct kitchen layouts with seeds 0, 1, 6, 10, 2, 4 in order. |
| MetaWorld | 0, 3, 5, 6, 7, 8 | 480×480 | Use variant 10 and the scene instructions for button pressing, drawer closing, pick and place over a wall, reaching, soccer and sweeping. |
| Internal TestBench (`steward`) | 0–5 | 2560×1920 | Run all six built-in validation scenes with seed 100 through `steward up`. Read the task report and goal count. |
| SimplerEnv test | 0, 1, 2, 3, 96, 459 | 640×512 | Use index 0 for each of three can orientations and indices 0, 160 and 80 for `move_near`. |

On the server, run `sudo python3 /opt/steward-ci/configure_status.py --deepseek` in a private terminal and enter a dedicated DeepSeek API key. This restarts the optional service. A missing key produces an extension error. Update or reopen the PR after setup. PRs from forks can incur API charges. The [relay](relay.py) forwards the project’s DeepSeek Flash output and thinking budgets unchanged. It allows one active model request per episode and uses the provider’s 300-second stream idle timeout. CI imposes no extra token budget, request interval, total stream duration or per-episode request count. SAM uses the project’s timeout, concurrency and batch size.

**Hosted validation.** The trusted deployment uses NPU rendering for all six benchmarks by default. RoboTwin and Internal TestBench use T4. LIBERO, RoboCasa and MetaWorld use T5. Google Robot in SimplerEnv uses T3 (`tex_lit`), which differs from the official native renderer. Treat these scores as CI regression results.

**Standalone validation.** The repository’s [serial runner](episode.sh) starts a fresh container per case with native CPU rendering. Only the host holds the credential. The container uses a placeholder key and forwards segmentation requests to a local SAM service. The [CI adapter](driver.py) passes v2.2 parameters to the [episode driver](../rsi/src/steward_rsi/bench_driver.py). RoboTwin, LIBERO and RoboCasa results must report `camera_size` as `[640, 480]`. Each external simulator and Ego gets up to 240 seconds to start, followed by 1,800 seconds for the agent. Built-in scenes include startup in the 1,800 seconds. A 45-minute container watchdog reports an infrastructure failure if the driver stalls.

The [Python execution broker](../experiments/agentic/research_cells.py) accepts RGB-D packets up to 32 MiB per frame and 160 MiB per observation set. For large transfers, it sends identical `f0.npz` and primary camera data once. Both names count toward the size limit. Small frames retain the original JSON format.

Check `GET /steward_data/ci/jobs/<id>/extensions` for the current case, service response counts, simulator steps and official limit. A pass requires an official success and responses from both services. The driver also ends the episode when the simulator finishes or reaches its step limit (`horizon_done`), the agent finishes without success (`agent_done`) or the agent runs out of time (`timeout`). These count as unsuccessful attempts. Missing responses, startup failures and crashes are reported separately. Detailed logs stay under `/var/cache/steward-ci/extensions`. A new delivery ID reruns the cases. Redelivery of the same ID reuses its results.

For each Google Robot case in SimplerEnv, CI sets `SX_STOP_ON_SUCCESS=1` and runs once. The first official success on any step from 1 through 80 ends the episode. `success_within_80` records a pass under this rule, including the service checks above. A timeout, a crash or a zero-step run cannot pass.

`port_snapshot` records the environment’s verdict at shutdown. The final record must show matching action and simulation counts. `end_at_80` records whether both reached 80. `success_at_80` requires a CI pass on step 80. An early success can pass CI while the step-80 outcome stays unknown. The [historical Universal evaluation](../rsi/README.md) reports the last observation and step 80 separately.

## Execution and recovery

The [HTTP service](api.py) verifies the SHA-256 signature over the raw body, the repository name and numeric ID. It accepts master PRs on opening, synchronization, reopening or readiness for review, and merge groups on `checks_requested`. A PR runs its head SHA and a merge group runs its synthetic SHA. Each delivery ID enters the SQLite queue once. Redeliver failed HTTP requests in GitHub. For a new test run, reopen or update the PR.

The [worker](worker.py) downloads the archive from the fixed public repository. It runs one job at a time, with room for 12 waiting jobs. The container has 8 CPUs, 16 GiB memory, a read-only root, temporary storage, loopback networking, no credentials and no accelerator devices. Tests have up to 120 minutes within a 140-minute job budget. A worker restart marks interrupted runs as errors.

The [test script](run.sh) uses Mesa on ARM64, runs the complete USD test file under userspace x86-64 emulation and runs the remaining core cases, toy suite and CPU texture tests natively. The worker sends a fixed image once per job to the same local SAM replica as the extensions. Inside the container the PR client must construct the same request, decode that fresh response and pass the mask assertions. The job fails on a service outage or dependency file mismatch.

The [publisher](report.py) sends pending and final states to the GitHub Statuses API. Only the newest job for each SHA can update its reporting record. It retries failed writes with backoff for up to one day from delivery for required checks and three days from the latest progress update for extensions. Inspect the journal for `steward-ci-api`, `steward-ci-worker` and `steward-ci-report`. The worker logs each job ID. The status link shows a summary. Test output stays in `/var/cache/steward-ci/<id>.log`. New jobs prune records and logs older than seven days. Waiting and running matrices retain their queue records.

## Server maintenance

Keep the trusted code under `/opt/steward-ci`. The API uses a virtual environment with [pinned dependencies](api.lock). The four systemd units use the shared `steward-ci` group for `/var/lib/steward-ci`. Only the two workers access Docker and its private cache. The [Nginx include](steward-ci.location.conf) routes the CI prefix to loopback and uses the existing dataset connection limits. The dataset route stays read-only.

After reviewing dependency changes, run `bash build.sh /path/to/reviewed/steward` from the trusted CI directory while the worker is idle. Use a Linux ARM64 host with Docker, Python 3.11 slim image, curl, tar and xz. The build verifies Node 24 and the locked wheels, prepares the USD loader links and generates the SAM input. Never rebuild from an unreviewed PR. From the reviewed checkout’s `steward/ci` directory, run `/opt/steward-ci/venv/bin/python -B -m unittest -v test_api test_report test_sam test_optional test_prepare test_relay` to test admission and reporting with temporary databases and no GitHub writes.

Before starting `steward-ci-extensions.service`, run `bash build-extensions.sh /path/to/reviewed/steward` after the required image build. It uses the trusted ARM64 libraries and pinned data archives under `/mnt/sfs_steward/steward-benchmarks`. Keep the extension worker idle while rebuilding. SimplerEnv uses a private NumPy 1.26.4 with SAPIEN 2. After changing libraries, run a separate 80-step compatibility check and inspect the terminal record. Rendering the first frame does not exercise inverse kinematics. Each job compiles the submitted Harness against offline dependencies. Changes to locked dependencies require a reviewed rebuild.
