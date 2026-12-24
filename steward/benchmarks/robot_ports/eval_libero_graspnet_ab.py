"""Controlled A/B evaluator: vanilla Steward vs Steward + Contact-GraspNet 6-DoF pipeline on LIBERO.

DeepSeek is strictly restricted to Steward high-level skills (``observe``, ``pick``, ``place``,
``open``, ``close``, ``turn_on``, ``turn_off``). It NEVER emits coordinates, waypoints, or raw actions.

Usage:
  python eval_libero_graspnet_ab.py \
      --mode graspnet --graspnet-url http://127.0.0.1:18250 \
      --suite libero_spatial --tasks 0,1,2,3,4 \
      --npu-cards 3,5,6,7 --out /tmp/steward_ab_graspnet
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STEWARD_ROOT = HERE.parents[1]
SRC_DIR = STEWARD_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_PROFILE = STEWARD_ROOT / "embodiments" / "generated" / "libero-mounted-panda.yaml"
DEFAULT_GY_ENV = Path("/mnt/sfs_turbo/guzhai/code/gy_rua/.env")
DEFAULT_CONDA_LIB = "/mnt/sfs_turbo/guzhai/code/gy_rua/.conda_env/lib"
DEFAULT_LIBERO_ROOT = "/mnt/sfs_turbo/guzhai/code/gy_rua/third_party/LIBERO"
DEFAULT_LIBERO_CONFIG = "/mnt/sfs_turbo/guzhai/code/gy_rua/config/libero"
DEFAULT_SIDE_PY = "/public/apps/miniforge3/envs/cosmos/bin/python"
DEFAULT_CANN_ROOT = "/usr/local/Ascend/cann-9.1.0"
DEFAULT_SAM3_URL = "http://115.120.57.9/sam3"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _side_ld_library_path() -> str:
    """Resolve CANN 9.1.0 + cosmos/lib LD_LIBRARY_PATH excluding .conda_env/lib."""
    cached = os.environ.get("LB_SIDE_LD_LIBRARY_PATH", "").strip()
    if cached:
        return cached
    candidates = [
        "/public/apps/miniforge3/envs/cosmos/lib",
        f"{DEFAULT_CANN_ROOT}/lib64",
        f"{DEFAULT_CANN_ROOT}/lib64/plugin/opskernel",
        f"{DEFAULT_CANN_ROOT}/lib64/plugin/nnengine",
        f"{DEFAULT_CANN_ROOT}/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64",
        "/usr/local/Ascend/ascend-toolkit/latest/lib64",
        "/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib",
        "/usr/local/Ascend/driver/lib64",
        "/usr/local/Ascend/driver/lib64/common",
        "/usr/local/Ascend/driver/lib64/driver",
    ]
    kept = [p for p in candidates if Path(p).exists()]
    return ":".join(kept)


def _call_deepseek_skill(
    instruction: str,
    summary_compact: dict,
    history: list[dict],
    max_calls_left: int,
) -> dict:
    """Ask DeepSeek to choose ONE high-level Steward skill (no coordinates/actions allowed)."""
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    protocol = os.environ.get("DEEPSEEK_API_PROTOCOL", "anthropic").strip().lower()
    if protocol == "openai":
        base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
        model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    else:
        base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/anthropic").rstrip("/")
        model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")

    sys_prompt = (
        "You control a tabletop Panda robot using ONLY Steward's high-level Ego skills.\n"
        "You must NOT output coordinates, waypoints, or low-level actions.\n"
        "Reply with STRICT JSON only: {\"skill\": \"...\", \"params\": {...}}\n"
        "Allowed skills:\n"
        "- observe: {\"prompts\": [\"object phrase\", ...]} (use when needed target/destination is missing)\n"
        "- pick: {\"target\": \"e:ID\"}\n"
        "- place: {\"on\": \"e:ID\"} or {\"into\": \"e:ID\"}\n"
        "- open: {\"target\": \"e:ID\"}\n"
        "- close: {\"target\": \"e:ID\"}\n"
        "- turn_on: {\"target\": \"e:ID\"}\n"
        "- turn_off: {\"target\": \"e:ID\"}\n"
        "- done: {\"reason\": \"...\"}\n"
        "Objects are already observed at episode start and after every pick/place. "
        "Do NOT call observe again unless a required object is genuinely missing from state.objects; "
        "act directly with pick/place/open/close.\n"
        "Pick the most direct skill toward completing the task. If holding the right object, place it directly."
    )
    user_payload = {
        "task": instruction,
        "calls_left": max_calls_left,
        "state": summary_compact,
        "recent_history": history[-6:],
    }
    user_text = json.dumps(user_payload, ensure_ascii=False)

    if protocol == "openai":
        url = f"{base_url}/chat/completions"
        req_body = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_text},
            ],
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    else:
        url = f"{base_url}/v1/messages"
        req_body = {
            "model": model,
            "max_tokens": 512,
            "system": sys_prompt,
            "messages": [{"role": "user", "content": user_text}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        }

    req = urllib.request.Request(url, data=json.dumps(req_body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    if protocol == "openai":
        text = raw["choices"][0]["message"]["content"]
    else:
        parts = [blk.get("text", "") for blk in (raw.get("content") or []) if blk.get("type") == "text"]
        text = "\n".join(parts)

    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {"skill": "observe", "params": {}}
    try:
        parsed = json.loads(m.group(0))
        if not isinstance(parsed, dict) or "skill" not in parsed:
            return {"skill": "observe", "params": {}}
        return {"skill": str(parsed["skill"]).strip(), "params": dict(parsed.get("params") or {})}
    except json.JSONDecodeError:
        return {"skill": "observe", "params": {}}


def _compact_summary(s: dict) -> dict:
    objs = []
    for o in (s.get("objects") or []):
        entry = {
            "id": o.get("id"),
            "category": o.get("category"),
            "label": o.get("label") or o.get("name"),
            "color": o.get("color"),
            "position": o.get("position"),
            "sizeM": o.get("sizeM"),
            "role": o.get("role"),
            "on": o.get("on"),
            "affordances": o.get("affordances"),
        }
        if o.get("prompts"):
            entry["prompts"] = o.get("prompts")
        if o.get("spatialContext"):
            entry["spatialContext"] = o.get("spatialContext")
        objs.append(entry)
    last_job = s.get("job")
    job_info = None
    if isinstance(last_job, dict):
        job_info = {
            "skill": last_job.get("skill"),
            "state": last_job.get("state"),
            "message": str(last_job.get("message") or "")[:220],
        }
    return {
        "holding": s.get("holding"),
        "gripper": s.get("gripper"),
        "objects": objs,
        "last_job": job_info,
    }


def _make_segmenter(sam3_url: str):
    from steward.ego.segmenter import Sam3Client, Segmenter, load_config
    from steward.perception_services import Endpoint, Service

    cfg = load_config()
    svc = Service(
        name="sam3",
        title="SAM 3.1",
        kind="segmentation",
        urls=(sam3_url.rstrip("/"),),
        health="/api/health",
        timeout_s=60.0,
        endpoints={
            "segment": Endpoint("POST", "/api/segment"),
            "create_session": Endpoint("POST", "/api/sessions"),
            "session_request": Endpoint("POST", "/api/sessions/{sid}/request"),
            "propagate": Endpoint("POST", "/api/sessions/{sid}/propagate"),
            "delete_session": Endpoint("DELETE", "/api/sessions/{sid}"),
        },
        docs="",
        openapi="",
        capabilities="",
    )
    client = Sam3Client(svc)
    return Segmenter(cfg, client)


def _read_eval_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def run_one_episode(
    *,
    mode: str,
    suite: str,
    task_id: int,
    init: int,
    npu_card: int,
    graspnet_url: str,
    sam3_url: str,
    img_size: int,
    max_steps: int,
    max_calls: int,
    out_root: Path,
    side_ld: str,
) -> dict:
    t0 = time.monotonic()
    ep_dir = out_root / mode / f"{suite}_t{task_id}_i{init}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()

    env = os.environ.copy()
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": f"{HERE}:{SRC_DIR}:{DEFAULT_LIBERO_ROOT}" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""),
        "LIBERO_CONFIG_PATH": env.get("LIBERO_CONFIG_PATH") or DEFAULT_LIBERO_CONFIG,
        "STEWARD_BODY": "libero-mounted-panda",
        "STEWARD_PROFILE_PATH": str(DEFAULT_PROFILE),
        "STEWARD_BENCH_RENDERER": "tex_lit",
        "LB_IMG": str(img_size),
        "LB_FRAME_DT": "0",
        "LB_SIDE_PY": DEFAULT_SIDE_PY,
        "LB_SIDE_LD_LIBRARY_PATH": side_ld,
        "LD_LIBRARY_PATH": DEFAULT_CONDA_LIB,
        "ASCEND_RT_VISIBLE_DEVICES": str(npu_card),
        "ASCEND_OPP_PATH": f"{DEFAULT_CANN_ROOT}/opp",
        "ASCEND_AICPU_PATH": DEFAULT_CANN_ROOT,
        "TOOLCHAIN_HOME": f"{DEFAULT_CANN_ROOT}/toolkit",
        "ASCEND_HOME_PATH": DEFAULT_CANN_ROOT,
        "ASCEND_TOOLKIT_HOME": DEFAULT_CANN_ROOT,
        "MUJOCO_GL": "osmesa",
        "PYOPENGL_PLATFORM": "osmesa",
        "STEWARD_GRASPNET_URL": graspnet_url if mode == "graspnet" else "",
    })

    port_log_path = ep_dir / "port.log"
    port_log = open(port_log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable, "-u", str(HERE / "planar_bridge.py"), "libero_port",
            "--suite", suite, "--task-id", str(task_id), "--init", str(init),
            "--max-steps", str(max_steps), "--port", str(port), "--out", str(ep_dir),
        ],
        cwd=str(HERE),
        env=env,
        stdout=port_log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )

    rec: dict[str, Any] = {
        "mode": mode,
        "suite": suite,
        "task_id": task_id,
        "init": init,
        "npu_card": npu_card,
        "img_size": img_size,
        "success": False,
        "success_step": None,
        "steps": 0,
        "pick_calls": 0,
        "pick_succeeded": 0,
        "place_calls": 0,
        "place_succeeded": 0,
        "grasp_modes": [],
        "skill_trace": [],
        "failure_reason": "",
    }
    try:
        # Wait for port ready.
        ready = False
        for _ in range(180):
            if proc.poll() is not None:
                tail = port_log_path.read_text(encoding="utf-8", errors="ignore")[-500:]
                rec["failure_reason"] = f"port_exit_{proc.returncode}: {tail}"
                return rec
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/identity", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            rec["failure_reason"] = "port_start_timeout"
            return rec

        ev0 = _read_eval_json(ep_dir / "eval.json")
        instruction = str(ev0.get("lang") or "")
        rec["lang"] = instruction

        # Set process-level env for UniversalEgoRuntime in this worker thread via explicit attr below.
        from steward.ego.universal_runtime import DirectRobotLink, UniversalEgoRuntime

        class _PatientRobotLink(DirectRobotLink):
            """Allow first-frame NPU tex_lit shader warmup (>10s) without HTTP timeout."""
            def rgbd(self, camera: str | None = None, *, timeout: float = 60.0) -> bytes:
                return super().rgbd(camera=camera, timeout=max(float(timeout), 60.0))

            def sensors(self, *, timeout: float = 60.0) -> dict:
                return super().sensors(timeout=max(float(timeout), 60.0))

        seg = _make_segmenter(sam3_url)
        link = _PatientRobotLink(f"http://127.0.0.1:{port}")
        rt = UniversalEgoRuntime(link, body="libero-mounted-panda", segmenter=seg, out_dir=ep_dir / "ego")
        rt._graspnet_url = graspnet_url.strip() if mode == "graspnet" else ""

        # Initial observation (without the 10.5s live deadline so tex_lit + SAM 3.1 finish cleanly).
        def _observe_full(obs_params: dict | None = None) -> dict:
            p = obs_params if isinstance(obs_params, dict) else {}
            extra: list[str] = []
            raw_p = p.get("prompts")
            if isinstance(raw_p, list):
                extra.extend(str(x).strip() for x in raw_p if isinstance(x, str) and x.strip())
            elif isinstance(raw_p, str) and raw_p.strip():
                extra.append(raw_p.strip())
            for key in ("query", "category", "name"):
                val = p.get(key)
                if isinstance(val, str) and val.strip():
                    extra.append(val.strip())
            return rt._refresh_perception(
                extra_prompts=extra or None, force=True, save_images=True, run_crops=True, run_vlm=False,
            )

        init_obs = _observe_full({})
        print(
            f"  [{mode}] {suite} t{task_id} init_obs objects={len(init_obs.get('objects') or [])} "
            f"lang={instruction!r}",
            flush=True,
        )
        history: list[dict] = []

        for step_idx in range(max_calls):
            ev = _read_eval_json(ep_dir / "eval.json")
            if ev.get("success"):
                rec["success"] = True
                rec["success_step"] = ev.get("success_step")
                break
            if int(ev.get("steps", 0)) >= max_steps:
                rec["failure_reason"] = f"horizon_reached_{max_steps}"
                break

            comp = _compact_summary(rt.summary())
            try:
                action = _call_deepseek_skill(instruction, comp, history, max_calls - step_idx)
            except Exception as exc:
                history.append({"skill": "llm_error", "error": str(exc)[:160]})
                continue

            skill = action["skill"]
            params = action["params"]
            if skill == "done":
                rec["failure_reason"] = f"agent_done: {params.get('reason', '')}"
                break
            if skill == "observe":
                obs_res = _observe_full(params)
                n_obj = len(obs_res.get("objects") or [])
                print(f"  [{mode}] {suite} t{task_id} #{step_idx} observe({params}) -> {n_obj} objs", flush=True)
                entry_obs: dict[str, Any] = {"skill": "observe", "params": params, "objects_found": n_obj}
                if history and history[-1].get("skill") == "observe" and n_obj > 0:
                    entry_obs["note"] = "objects already listed above; select pick/place/open now"
                history.append(entry_obs)
                rec["skill_trace"].append({"skill": "observe", "params": params, "objects_found": n_obj})
                continue

            try:
                pred = rt.predict(skill, params)
            except Exception as exc:
                history.append({"skill": skill, "params": params, "error": str(exc)[:160]})
                rec["skill_trace"].append({"skill": skill, "params": params, "error": str(exc)[:160]})
                continue

            if not pred.get("feasible"):
                msg = "; ".join(pred.get("issues") or ["infeasible"])
                history.append({"skill": skill, "params": params, "feasible": False, "issues": msg[:200]})
                rec["skill_trace"].append({"skill": skill, "params": params, "feasible": False, "issues": msg[:200]})
                continue

            try:
                job_start = rt.run(pred["id"])
                job_id = job_start.get("id") or job_start.get("jobId")
                st = rt.wait(job_id, timeout=180.0)
            except Exception as exc:
                err_s = str(exc)[:200]
                history.append({"skill": skill, "params": params, "state": "error", "message": err_s})
                rec["skill_trace"].append({"skill": skill, "params": params, "state": "error", "message": err_s})
                if "episode over" in err_s.lower() or "409" in err_s:
                    break
                continue

            pc = st.get("postcondition") or {}
            if skill == "pick":
                rec["pick_calls"] += 1
                if st.get("state") == "succeeded":
                    rec["pick_succeeded"] += 1
                gm = pc.get("grasp_mode") or "native_planar"
                rec["grasp_modes"].append(gm)
            elif skill == "place":
                rec["place_calls"] += 1
                if st.get("state") == "succeeded":
                    rec["place_succeeded"] += 1

            trace_entry = {
                "skill": skill,
                "params": params,
                "state": st.get("state"),
                "message": str(st.get("message") or "")[:240],
                "grasp_mode": pc.get("grasp_mode"),
                "grasp_stats": pc.get("grasp_stats"),
                "log": list(st.get("log") or [])[-12:],
            }
            history.append({k: v for k, v in trace_entry.items() if k not in ("grasp_stats", "log")})
            rec["skill_trace"].append(trace_entry)
            print(
                f"  [{mode}] {suite} t{task_id} #{step_idx} {skill}({params}) -> "
                f"{st.get('state')} mode={pc.get('grasp_mode')} msg={str(st.get('message') or '')[:100]}",
                flush=True,
            )

        ev_final = _read_eval_json(ep_dir / "eval.json")
        rec["success"] = bool(ev_final.get("success", False))
        rec["success_step"] = ev_final.get("success_step")
        rec["steps"] = int(ev_final.get("steps", 0))
        if not rec["success"] and not rec["failure_reason"]:
            last_msg = str(rec["skill_trace"][-1].get("message") or rec["skill_trace"][-1].get("skill") or "") if rec["skill_trace"] else "no_skills_executed"
            rec["failure_reason"] = f"unfinished_calls={max_calls}: {last_msg[:180]}"
        return rec
    finally:
        rec["wall_s"] = round(time.monotonic() - t0, 1)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        port_log.close()
        (ep_dir / "result.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["vanilla", "graspnet"], required=True)
    ap.add_argument("--graspnet-url", default="http://127.0.0.1:18250")
    ap.add_argument("--sam3-url", default=DEFAULT_SAM3_URL)
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--tasks", default="0,1,2,3,4")
    ap.add_argument("--init", type=int, default=0)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--max-calls", type=int, default=14)
    ap.add_argument("--npu-cards", default="3,5,6,7")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    _load_env_file(DEFAULT_GY_ENV)
    side_ld = _side_ld_library_path()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    task_ids = [int(x) for x in args.tasks.split(",") if x.strip() != ""]
    cards = [int(x) for x in args.npu_cards.split(",") if x.strip() != ""]

    results: list[dict] = []
    if args.workers <= 1:
        for i, tid in enumerate(task_ids):
            r = run_one_episode(
                mode=args.mode, suite=args.suite, task_id=tid, init=args.init,
                npu_card=cards[i % len(cards)], graspnet_url=args.graspnet_url,
                sam3_url=args.sam3_url, img_size=args.img_size,
                max_steps=args.max_steps, max_calls=args.max_calls,
                out_root=out_root, side_ld=side_ld,
            )
            results.append(r)
            print(
                f"[{args.mode}] {args.suite} t{tid}: success={r['success']} steps={r['steps']} "
                f"picks={r['pick_succeeded']}/{r['pick_calls']} wall={r['wall_s']}s "
                f"reason={r['failure_reason'][:100]}",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {}
            for i, tid in enumerate(task_ids):
                fut = pool.submit(
                    run_one_episode,
                    mode=args.mode, suite=args.suite, task_id=tid, init=args.init,
                    npu_card=cards[i % len(cards)], graspnet_url=args.graspnet_url,
                    sam3_url=args.sam3_url, img_size=args.img_size,
                    max_steps=args.max_steps, max_calls=args.max_calls,
                    out_root=out_root, side_ld=side_ld,
                )
                futs[fut] = tid
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                print(
                    f"[{args.mode}] {args.suite} t{r['task_id']}: success={r['success']} steps={r['steps']} "
                    f"picks={r['pick_succeeded']}/{r['pick_calls']} wall={r['wall_s']}s "
                    f"reason={r['failure_reason'][:100]}",
                    flush=True,
                )

    results.sort(key=lambda r: r["task_id"])
    n_ok = sum(1 for r in results if r["success"])
    p_ok = sum(r["pick_succeeded"] for r in results)
    p_all = sum(r["pick_calls"] for r in results)
    summary = {
        "mode": args.mode,
        "suite": args.suite,
        "total": len(results),
        "success": n_ok,
        "success_rate": round(n_ok / max(1, len(results)), 4),
        "pick_succeeded": p_ok,
        "pick_calls": p_all,
        "results": results,
    }
    out_file = out_root / f"summary_{args.mode}_{args.suite}.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE {args.mode} {args.suite}: {n_ok}/{len(results)} (picks {p_ok}/{p_all}) -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
