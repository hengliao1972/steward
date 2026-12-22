"""Run a Bridge or Universal Lite episode with independent port scoring."""

from port96 import ROOT, SRC, read, save, start, stop, ready
from steward_rsi.bench_driver import _classify_port_end, INFRA_END_REASONS
import os, sys, threading, subprocess, json, time, shutil, socket, hashlib, traceback, re, collections
from http.server import ThreadingHTTPServer
from pathlib import Path
import argparse

sys.path.insert(0, str(ROOT / "hooks"))
from bridge import Bridge, Handler
from steward.ego import lite_port_motion

T = 1800
PROMPTS = {"bridge": "hooks", "universal_lite": "lite"}


def engine_name():
    engine = os.environ.get("STEWARD_EGO_ENGINE", "bridge").strip().lower()
    if engine not in PROMPTS:
        raise ValueError(f"Choose one of {', '.join(PROMPTS)}")
    if os.getenv("RSI_REV") or os.getenv("RSI_CASE"):
        raise ValueError("This launcher only supports standalone validation")
    return engine


def policy():
    motion = Path(lite_port_motion.__file__)
    kernel = {"src/steward/ego/lite_port_motion.py": hashlib.sha256(motion.read_bytes()).hexdigest()}
    info = dict(revision="standalone", engine=engine_name(), sources=kernel)
    if info["engine"] == "universal_lite":
        info["legacySkills"] = os.getenv("STEWARD_LITE_LEGACY_SKILLS") == "1"
    return info


def rows(f):
    if not f.exists():
        return []
    out = []
    for l in f.read_text(errors="replace").splitlines():
        try:
            out.append(json.loads(l))
        except ValueError:
            pass
    return out


def credential():
    token = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not token:
        raise RuntimeError("Set DEEPSEEK_API_KEY in the local worker environment")
    return token


def profile(d, gate):
    template = ROOT / "profile"
    cfg = d / "dsh-home/profiles/ego"
    cfg.mkdir(parents=True)
    (d / "workspace").mkdir()
    bundles = [
        "@deepseek-ai/dsh-base",
        "@deepseek-ai/dsh-headless",
        "@steward/dsh-bundle-ego",
        "@steward/dsh-bundle-rgbd-video-gen",
        "@steward/dsh-bundle-novelanything",
    ]
    deps = {}
    for module in bundles[2:]:
        path = SRC / "dsh/packages" / module.split("/")[1]
        dest = cfg / "node_modules" / module
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.symlink_to(path, target_is_directory=True)
        deps[module] = "link:" + str(path)
    save(
        cfg / "package.json",
        dict(
            name="dsh-profile-ego", private=True, dependencies=deps, dsh=dict(profile=dict(bundles=bundles))
        ),
    )
    for fn in ("cordis.yml", "cordis.patch.yml"):
        shutil.copyfile(template / fn, cfg / fn)
    (d / "dsh-home/cordis.patch.yml").write_text(
        "- id: agent-default-model\n  config: {provider: deepseek-official, model: deepseek-flash, reasoningEffort: low}\n- id: session-title-llm\n  disabled: true\n"
    )
    tools = (
        (template / "tools.yml")
        .read_text()
        .replace(
            "endpoint: 'http://127.0.0.1:20723'",
            f"endpoint: 'http://127.0.0.1:{gate}'\n    timeoutMs: 220000",
        )
    )
    if f"http://127.0.0.1:{gate}'" not in tools:
        raise ValueError("Expected a local endpoint in profile/tools.yml")
    (d / "tools.yml").write_text(tools)


def launch_agent(d, gate, instruction, version):
    profile(d, gate)
    engine = engine_name()
    filename = "legacy.txt" if engine == "universal_lite" and version["legacySkills"] else "prompt.txt"
    prompt = (
        "操作员任务："
        + instruction
        + "\n请在模拟器中实际完成该任务。正式计时 1800 秒，步数上限以 ego_state 和 trialClock 为准。"
        "你只能使用公开的 Ego 工具。根据自己的传感器观测决定每个动作，不允许查询仿真器内部状态、源码文件或评分信息。"
        "每次运行图像算法都需要用 result 返回对决策有用的数值、坐标和诊断。请使用当前传感器标定。"
        "不可把规划可行或技能执行完毕当成任务成功。直到有充分证据为止，继续观测、验证和改进。"
        "不要直接放弃，不要无限重试无效动作。最终答复第一行单独写 TASK_COMPLETE 或 TASK_UNCONFIRMED，再概述可见证据。\n"
        + (ROOT / PROMPTS[engine] / filename).read_text(encoding="utf8")
        + "\n"
    )
    (d / "task.txt").write_text(prompt, encoding="utf8")
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "HOME",
            "LANG",
            "LC_ALL",
            "PATH",
            "NODE_PATH",
            "TMPDIR",
            "SSL_CERT_FILE",
            "NODE_EXTRA_CA_CERTS",
            "STEWARD_LITE_LEGACY_SKILLS",
            "DEEPSEEK_BASE_URL",
            "STEWARD_ASSEMBLY_PROFILE",
            "STEWARD_RUNTIME_PLUGINS",
            "STEWARD_PYTHON_BELIEF_MODE",
            "STEWARD_RGBD_ESTIMATOR",
            "STEWARD_SOURCE",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
        )
    }
    env["STEWARD_EGO_ENGINE"] = engine_name()
    env.update(DSH_HOME=str(d / "dsh-home"), DEEPSEEK_API_KEY=credential())
    now = time.time()
    save(
        d / "start.json",
        dict(
            start=now,
            deadline=now + T,
            model="deepseek-flash",
            effort="low",
            fresh_session=True,
            prompt=hashlib.sha256(prompt.encode()).hexdigest(),
            **version,
        ),
    )
    with (d / "actor.stderr").open("wb") as err:
        p = subprocess.Popen(
            [
                str(SRC / "dsh/node_modules/.bin/dsh"),
                "--profile",
                "ego",
                "--patch",
                str(d / "tools.yml"),
                "--json",
                prompt,
            ],
            cwd=d / "workspace",
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=err,
            env=env,
            start_new_session=True,
        )
    (d / "actor.pid").write_text(str(p.pid))

    def reader():
        with (d / "actor.jsonl").open("w", encoding="utf8", buffering=1) as stream:
            for buf in p.stdout:
                try:
                    r = json.loads(buf)
                except ValueError:
                    continue
                if r.get("type") not in ("session", "tool_call", "tool_result", "final", "error"):
                    continue
                r["wall"] = time.time()
                stream.write(json.dumps(r, ensure_ascii=False) + "\n")

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    return p, t, now


def progress(ev):
    return {
        "steps": ev.get("steps", ev.get("take_action_cnt", 0)),
        "limit": ev.get("horizon_steps", ev.get("step_lim")),
    }


def precheck(d, port, device, group):
    from smoke import verify

    probe = d / "probe"
    probe.mkdir()
    shutil.copyfile(d / "services.toml", probe / "services.toml")
    test = Bridge(probe, port, group)
    try:
        verify(test)
    finally:
        test.hooks.close()
    if not npu_records(d, device, group):
        raise ValueError("No NPU precheck evidence")


def npu_records(d, device, group):
    path = d / "npu_frames.jsonl"
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    if any(
        r.get("card") != device
        or r.get("backend") != "npu_tex"
        or r.get("group") != group
        or r.get("device") != "npu:0"
        or not r.get("batch")
        for r in records
    ):
        raise ValueError("Wrong renderer, group or card in NPU audit")
    return records


def evidence(d, events, status, score, valid):
    calls = [e for e in events if e["type"] == "tool_call"]
    finals = [e for e in events if e["type"] == "final"]
    final = "".join(str(e.get("text") or "") for e in finals).strip()
    mark = final.splitlines()[0].strip() if final else ""
    claim = {"TASK_COMPLETE": True, "TASK_UNCONFIRMED": False}.get(mark)
    early = valid and status == "agent_done" and score is False
    errors = [e for e in events if e["type"] == "error"]
    invalid_json = any("tool input is invalid json" in json.dumps(e).lower() for e in errors)
    if status == "dsh_crash" and (d / "actor.stderr").is_file():
        with (d / "actor.stderr").open("rb") as stream:
            invalid_json = invalid_json or any(
                b"tool input is invalid json" in line.lower() for line in stream
            )
    actions = rows(d / "actions.jsonl")
    jobs = rows(d / "jobs.jsonl")
    plans = [r["receipt"] for r in rows(d / "plans.jsonl") if "receipt" in r]
    by_id = {r["id"]: r for r in plans}
    started = {r["execution"]["job"] for r in actions if r["execution"].get("stage") == "before_command"}
    program_jobs = sum(
        j["job"]["id"] in started and "program_id" in by_id.get(j["job"]["receipt"], {}).get("params", {})
        for j in jobs
    )
    faults = collections.Counter(r.get("event") for r in rows(d / "hooks.jsonl"))
    extra = dict(
        agent_done_without_success=early,
        completion_claimed=claim,
        false_completion=early and claim is True,
        final_present=bool(final),
        tool_counts=collections.Counter(e["tool"] for e in calls if e.get("tool")),
        actor_errors=len(errors),
        invalid_tool_json=invalid_json,
        tool_errors=sum(
            e.get("status") in ("error", "failed") for e in events if e["type"] == "tool_result"
        ),
        hook_faults=faults["runtime_fault"],
        hook_validation_errors=faults["validation_failed"],
        predictions=len(plans),
        rejections=sum(not r["feasible"] for r in plans),
        program_predictions=sum("program_id" in r["params"] for r in plans),
        program_jobs=program_jobs,
        executed_jobs=len(started),
        commands=sum(r["execution"].get("stage") == "before_command" for r in actions),
        jobs=len(jobs),
        job_states=collections.Counter(j["job"]["state"] for j in jobs),
    )
    save(d / "outcome-evidence.json", dict(extra, final_text=final[:4000]))
    return extra


def episode(g, i, device, p, tag):
    engine = engine_name()
    bridge = engine == "bridge"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError("Invalid run tag")
    d = ROOT / "runs" / tag
    d.mkdir(parents=True, exist_ok=False)
    sam = ROOT / "sam" / str(device)
    save(
        d / "run.json",
        dict(group=g, index=i, engine=engine, npu=device, port=p, startup=time.time(), pid=os.getpid()),
    )
    status = "startup_error"
    sim = actor = app = b = reader = None
    now = None
    err = None
    hookstats = {}
    model_rc = None
    version = {}
    selector = {}
    pre = 0
    path = d / "port/eval.json"
    try:
        version = policy()
        save(d / "policy.json", version)
        shutil.copyfile(sam / "services.toml", d / "services.toml")
        for n in (p, p + 1):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", n))
        credential()
        sim = start(d, g, i, device, p)
        selector = read(d / "selector.json")
        ident = ready(d, sim, p)
        save(d / "identity.json", ident)
        if selector["body"] != ident.get("embodiment"):
            raise ValueError("Identity differs from selected body")
        ev = read(path)
        instruction = ev.get("lang") or ev.get("instruction")
        if not instruction and selector.get("split") == "validation":
            instruction = selector.get("task")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Missing public task instruction")
        print("ready", g, i, instruction, progress(ev), flush=True)
        if bridge:
            precheck(d, p, device, g)
            b = Bridge(d, p, g)
            app = ThreadingHTTPServer(("127.0.0.1", p + 1), Handler)
            app.agent = b
            threading.Thread(target=app.serve_forever, daemon=True).start()
        else:
            from steward.cli import _start_ego
            from steward.ego.segmenter import Segmenter

            segmenter = Segmenter.from_files(SRC / "config/segmentation.toml", d / "services.toml")
            b, app = _start_ego(
                f"http://127.0.0.1:{p}", p + 1, d, segmenter=segmenter, body=ident["embodiment"]
            )
            if b.control().get("engine") != engine:
                raise RuntimeError("Engine mismatch between Ego and DSH")

            def trial_clock():
                progress_now = read(d / "steps.json")
                return dict(
                    remainingSeconds=max(0, int(now + T - time.time())) if now else T,
                    physicsSteps=progress_now["steps"],
                    horizonSteps=progress_now["limit"],
                )

            save(
                d / "initial.json",
                dict(objects=len(b.objects), error=b.last_error, seg=b.segmentation, engine=b.engine_name),
            )
        ev2 = read(path)
        if progress(ev2) != progress(ev) or ev2.get("success") is not False:
            raise ValueError("Precheck changed robot progress or lacked an unscored start")
        save(d / "steps.json", progress(ev2))
        if not bridge:
            b.trial_clock = trial_clock
        pre = len(npu_records(d, device, g))
        save(
            d / "service-start.json",
            dict(wall=time.time(), prior=len(rows(sam / "requests.jsonl")), npu_precheck=pre),
        )
        actor, reader, now = launch_agent(d, p + 1, instruction, version)
        print("deepseek launched", actor.pid, now, flush=True)
        last = None
        while True:
            try:
                ev = read(path)
            except (FileNotFoundError, ValueError):
                ev = {}
            if ev:
                upd = progress(ev)
                if upd != last:
                    save(d / "steps.json", upd)
                    with (d / "score-progress.jsonl").open("a") as s:
                        s.write(json.dumps(dict(wall=time.time(), **upd, success=ev.get("success"))) + "\n")
                    last = upd
            model_rc = actor.poll()
            status = _classify_port_end(
                stopped=(d / "stop").exists(),
                timed_out=time.time() >= now + T,
                ev=ev,
                dsh_rc=model_rc if not (b if bridge else b.binding).busy() else None,
                port_rc=sim.poll(),
                ego_rc=None,
            )
            if status is not None:
                break
            time.sleep(0.12)
    except Exception as ex:
        err = type(ex).__name__ + ": " + str(ex)[:320]
        traceback.print_exc()
        status = "runtime_error" if now else "startup_error"
    finally:
        end = time.time()
        save(d / "terminal.json", dict(reason=status, wall=end, error=err))
        if b is not None:
            (b.stop if bridge else b._stop_event).set()
        stop(actor)
        if reader:
            reader.join(3)
        try:
            if app:
                if bridge:
                    app.shutdown()
                    app.server_close()
                else:
                    app.stop()
            if b is not None:
                if bridge and b.busy():
                    b.worker.join(30)
                if not bridge and b._worker_thread:
                    b._worker_thread.join(12)
                hookstats = b.hooks.status().get("stats", {})
                if bridge:
                    b.hooks.close()
                else:
                    b.stop()
                    save(
                        d / "last.json",
                        dict(
                            objects=len(b.objects), seg=b.segmentation, corrections=b.corrections.snapshot()
                        ),
                    )
        finally:
            stop(sim)
    last_ev = {}
    nf = 0
    if now is not None:
        try:
            last_ev = read(path)
            nf = len(npu_records(d, device, g)) - pre
            if nf <= 0:
                raise ValueError("No post-precheck NPU evidence")
            if policy() != version:
                raise ValueError("Policy or source changed during run")
            if type(last_ev.get("success")) is not bool or last_ev.get("infra_error"):
                raise ValueError("Invalid final port score")
        except (OSError, ValueError, TypeError) as exc:
            err = err or str(exc)[:320]
    events = rows(d / "actor.jsonl")
    calls = [e for e in events if e["type"] == "tool_call"]
    cells = rows(d / "cells.jsonl")
    sams = sum(bool(c.get("sam") and c.get("ok")) for c in cells)
    valid = bool(now is not None and not err and status not in INFRA_END_REASONS and calls and nf > 0)
    if valid and last_ev.get("success") is True:
        status = "success"
    compliant = sams > 0 and all(hookstats.get(h, 0) > 0 for h in ("on_estimate", "on_plan", "on_motion"))
    if bridge:
        details = evidence(d, events, status, last_ev.get("success"), valid)
    else:
        details = dict(
            invalid_tool_json=False,
            false_completion=False,
            agent_done_without_success=valid and status == "agent_done" and not last_ev.get("success"),
            jobs=sum(r.get("event") in ("job", "atomic") for r in rows(d / "native_hooks.jsonl")),
        )
    if not valid:
        category = "invalid_tool_json" if details["invalid_tool_json"] and status == "dsh_crash" else status
        if status in ("agent_done", "success", "horizon_done", "timeout"):
            category = "incomplete_evidence"
    elif last_ev["success"] and not compliant:
        category = "missing_protocol"
    elif details["false_completion"]:
        category = "false_completion"
    elif details["agent_done_without_success"]:
        category = "agent_done_without_success"
    else:
        category = status
    report = dict(
        group=g,
        index=i,
        engine=engine,
        task=selector.get("task"),
        device=device,
        host=socket.gethostname(),
        reason=status,
        error=err,
        category=category,
        official_success=last_ev.get("success"),
        success=(last_ev.get("success") is True and valid and compliant),
        protocol_ok=compliant,
        infra_error=not valid,
        seconds=round(end - now, 1) if now else 0,
        **progress(last_ev),
        model_rc=model_rc,
        tools=len(calls),
        cells=len(cells),
        sam_cells=sams,
        cells_ok=sum(bool(c.get("ok")) for c in cells),
        actual_seed=last_ev.get("seed"),
        npu_frames=nf,
        hooks=hookstats,
        policy_revision=version.get("revision"),
        **details,
    )
    for name in (
        "scenario",
        "benchmark",
        "params",
        "body",
        "fixed",
        "split",
        "splitVersion",
        "manifestSha256",
        "caseSha256",
        "selection",
        "renderer",
        "revision",
    ):
        if name in selector:
            report[name] = selector[name]
    save(d / "result.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("robotwin", "libero", "robocasa"))
    parser.add_argument("index", type=int)
    parser.add_argument("card", type=int)
    parser.add_argument("port", type=int, help="Loopback port. The controller also uses port + 1.")
    parser.add_argument("tag", help="Fresh directory under runs/")
    args = parser.parse_args()
    if args.index < 0 or args.card < 0 or not 1024 <= args.port <= 65534:
        parser.error("Expected nonnegative index and device, and ports in 1024..65535")
    result = episode(args.group, args.index, args.card, args.port, args.tag)
    return int(result["infra_error"])


if __name__ == "__main__":
    raise SystemExit(main())
