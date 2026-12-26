# Steward CI server

English | [中文](README.zh.md)

The server receives signed GitHub webhooks, runs the [required suites](../README.md) and publishes the `steward checks passed` commit status. The automatic path needs no Actions workflow, runner or repository secret.

## Connect the repository

1. Before merging the switch, a repository administrator adds an active [webhook](https://github.com/hengliao1972/steward/settings/hooks) for `https://linxlab-research.com/steward_data/ci/webhook`. Select `application/json`, enable SSL verification and subscribe to **Pull requests**. Use the value of `/etc/steward-ci/webhook-secret` from a private server terminal. The signed ping must return HTTP 200 with `pong`.
2. Give a fine-grained GitHub token access to this repository only with **Commit statuses** set to **Read and write**. On the server, run `sudo python3 /opt/steward-ci/configure_status.py` in an interactive terminal and paste the token at the hidden prompt. The command replaces the root-only credential and restarts the publisher. Never put either credential in a command argument, log or PR.
3. Check [health](https://linxlab-research.com/steward_data/ci/health) for worker `ok` and reporter `ready`. This checks process availability. Verify write access separately by updating a PR and confirming the status on its latest SHA. Keep `steward checks passed` required on `master` and allow the publishing account as its source. Avoid simultaneously requiring a check pinned to GitHub Actions.

If you enable a merge queue, first configure a [GitHub App webhook](https://docs.github.com/en/webhooks/webhook-events-and-payloads#merge_group) with read access to merge queues to deliver `merge_group` events to the same URL. Repository webhooks alone cover PRs.

## Optional live validation

For each signed PR delivery, [Steward extensions](optional.py) runs [18 validation cases](cases.py) independently of the required check. Keep `Steward extensions` optional in branch protection.

Using [Steward’s scene labels](../src/steward/world/scene_taxonomy.json), these cases cover all 11 task types present across the three v2 validation groups. The worker checks the split digest, task identifiers and coverage before each episode. Indices start at zero.

| Benchmark | Validation indices | Coverage |
| --- | --- | --- |
| RoboTwin | 0, 1, 2, 3, 6, 7 | Press a bell, hand over a microphone, lift two bottles, arrange a meal, match a mouse to its pad and shake a bottle. These cover all five task types. |
| LIBERO | 1, 10, 11, 21, 22, 24 | Move two moka pots, store butter and close a drawer, lift a pan onto a cabinet, turn on a stove, select milk and locate a bowl between objects. Six task types span all five suites. |
| RoboCasa | 6, 9, 11, 16, 41, 48 | Select a measuring cup, close a fridge drawer, serve a mug, wash produce, use a spatula and slide an oven rack. Six areas use distinct kitchen layouts with seeds 0, 1, 6, 10, 2, 4 in order. |

On the server, run `sudo python3 /opt/steward-ci/configure_status.py --deepseek` in a private terminal and enter a dedicated DeepSeek API key. This restarts the optional service. A missing key produces an extension error. Update or reopen the PR after setup. PRs from forks can incur API charges. The [relay](relay.py) forwards the project’s DeepSeek Flash output and thinking budgets unchanged. It allows one active model request per episode and uses the provider’s 300-second stream idle timeout. CI imposes no extra token budget, request interval, total stream duration or per-episode request count. SAM uses the project’s timeout, concurrency and batch size.

The [episode script](episode.sh) runs each case in a fresh container with native Ego tools and CPU rendering. Only the host holds the credential. The container receives a placeholder key and no accelerator devices. Segmentation requests go to one existing SAM replica on loopback port 18100. Cases run sequentially. The [CI adapter](driver.py) passes the v2 catalog's exact selectors to the [external benchmark driver](../rsi/src/steward_rsi/bench_driver.py), including the RoboCasa `pretrain` split. The driver waits up to 240 seconds each for the simulator and Ego to start. The agent then has 1800 seconds. A 45-minute container watchdog covers setup and teardown and reports an infrastructure failure if the driver stalls.

Check `GET /steward_data/ci/jobs/<id>/extensions` for the current case, service response counts, simulator steps and official limit. A pass requires an official success and responses from both services. The driver also ends the episode when the simulator finishes or reaches its step limit (`horizon_done`), the agent finishes without success (`agent_done`) or the agent runs out of time (`timeout`). These count as unsuccessful attempts. Missing responses, startup failures and crashes are reported separately. Detailed logs stay under `/var/cache/steward-ci/extensions`. A new delivery ID reruns the cases. Redelivery of the same ID reuses its results.

## Execution and recovery

The [HTTP service](api.py) verifies the SHA-256 signature over the raw body, the repository name and numeric ID. It accepts master PRs on opening, synchronization, reopening or readiness for review, and merge groups on `checks_requested`. A PR runs its head SHA and a merge group runs its synthetic SHA. Each delivery ID enters the SQLite queue once. Redeliver failed HTTP requests in GitHub. For a new test run, reopen or update the PR.

The [worker](worker.py) downloads the archive from the fixed public repository. It runs one job at a time, with room for 12 waiting jobs. The container has 8 CPUs, 16 GiB memory, a read-only root, temporary storage, loopback networking, no credentials and no accelerator devices. Tests have up to 120 minutes within a 140-minute job budget. A worker restart marks interrupted runs as errors.

The [test script](run.sh) uses Mesa on ARM64, runs the complete USD test file under userspace x86-64 emulation and runs the remaining core cases, toy suite and CPU texture tests natively. The worker sends a fixed image once per job to the same local SAM replica as the extensions. Inside the container the PR client must construct the same request, decode that fresh response and pass the mask assertions. The job fails on a service outage or dependency file mismatch.

The [publisher](report.py) sends pending and final states to the GitHub Statuses API. Only the newest job for each SHA can update its reporting record. It retries failed writes with backoff for up to one day from delivery for required checks and three days from the latest progress update for extensions. Inspect the journal for `steward-ci-api`, `steward-ci-worker` and `steward-ci-report`. The worker logs each job ID. The status link shows a summary. Test output stays in `/var/cache/steward-ci/<id>.log`. New jobs prune records and logs older than seven days. Waiting and running matrices retain their queue records.

## Server maintenance

Keep the trusted code under `/opt/steward-ci`. The API uses a virtual environment with [pinned dependencies](api.lock). The four systemd units use the shared `steward-ci` group for `/var/lib/steward-ci`. Only the two workers access Docker and its private cache. The [Nginx include](steward-ci.location.conf) routes the CI prefix to loopback and uses the existing dataset connection limits. The dataset route stays read-only.

After reviewing dependency changes, run `bash build.sh /path/to/reviewed/steward` from the trusted CI directory while the worker is idle. Use a Linux ARM64 host with Docker, Python 3.11 slim image, curl, tar and xz. The build verifies Node 24 and the locked wheels, prepares the USD loader links and generates the SAM input. Never rebuild from an unreviewed PR. Run `venv/bin/python -B -m unittest -v test_api test_report test_sam test_optional test_relay` to test admission and reporting with temporary databases and no GitHub writes.

Before starting `steward-ci-extensions.service`, run `bash build-extensions.sh /path/to/reviewed/steward` after the required image build. It uses the trusted ARM64 libraries and pinned data archives under `/mnt/sfs_steward/steward-benchmarks`. Keep the extension worker idle while rebuilding. Each job compiles the submitted Harness against offline dependencies. Changes to locked dependencies require a reviewed rebuild.
