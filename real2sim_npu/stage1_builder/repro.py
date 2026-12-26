"""Stage-1 video-to-MuJoCo reproduction runner. Use run_stage1_npu.sh to select the runtime."""
import argparse
import json
import os
from pathlib import Path
import shutil
from string import Template
import subprocess
import sys
import tempfile
from urllib.parse import urlparse

from bridge import load_backend, serve
from robots.prepare import prepare, sha

HERE = Path(__file__).resolve().parent
SKILL = HERE / "dsh/dsh-bundle-real2sim/skills/video2mujoco/SKILL.md"


def install_plugin(home):
    default_dsh = HERE.parents[1] / "steward/dsh/node_modules"
    if not default_dsh.is_dir():
        default_dsh = HERE.parents[1] / "dsh/node_modules"
    modules = Path(os.environ.get("R2S_DSH_MODULES", default_dsh)).resolve()
    cli = modules / ".bin/dsh"
    if not cli.is_file() or not shutil.which("node"):
        raise RuntimeError("Set R2S_RUNTIME or install steward/dsh dependencies and Node")
    plugin = home / ".dsh/profiles/headless/node_modules/@steward/dsh-tool-real2sim"
    shutil.copytree(HERE / "dsh/dsh-tool-real2sim", plugin)
    (plugin / "node_modules").symlink_to(modules, target_is_directory=True)
    subprocess.run(["node", "--input-type=module", "-e", """
        import {real2simTools} from './lib/index.js';
        const tools = real2simTools();
        if (tools.length !== 22) throw Error('Unexpected tool count');
        console.log('DSH exports', tools.length, 'Real2Sim tools');
    """], cwd=plugin, check=True)
    return cli


def check(api, out):
    import httpx
    if not os.environ.get("R2S_VIDEO_DIR"):
        raise RuntimeError("Set R2S_VIDEO_DIR to the six original videos")
    video_dir = Path(os.environ["R2S_VIDEO_DIR"])
    with serve(api) as endpoint, httpx.Client(trust_env=False, timeout=60) as client:
        def post(name, **payload):
            response = client.post(endpoint + "/" + name, json=payload)
            if response.status_code != 200:
                raise RuntimeError(f"{name} failed with HTTP {response.status_code}: {response.text[:300]}")
            return response.json()

        for line in (HERE / "videos.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            path = video_dir / name
            if sha(path) != digest:
                raise ValueError(f"Unexpected video bytes for {name}")
            frames = post("extract_frames", video_path=str(path.resolve()), num_frames=2)
            if len(frames["frames"]) != 2 or any(not Path(f["path"]).is_file() for f in frames["frames"]):
                raise ValueError(f"Frame extraction failed for {name}")
            print("SHA256 and extraction OK", name, frames["total_frames"], "frames")
        # Synthetic fixture independent of all six scenes. Do not imply video reconstruction.
        ir = {"robot": {"embodiment": "agilex_piper_dual"}, "table_size": [1.4, 0.9, 0.04],
              "objects": [{"name": "sample", "pos": [0, 0, 0.725], "dynamic": True}]}
        model = post("compile_scene_v2", scene_ir=ir, out_dir=str(out / "probe"))
        qa = post("audit_physics_v2", model_xml_path=model["model_xml_path"])
        if not qa.get("physics_qa_v2_pass"):
            raise RuntimeError(f"Synthetic QA failed: {qa.get('issues')}")
        print("Synthetic dual Piper compile + QA OK", model["njnt"], "joints")
        try:
            fixture = {"robot": {"embodiment": "franka_panda"}}
            if os.environ["R2S_FIX_COMPILER"] == "1":
                fixture["table_size"] = [1.4, 0.9]
                fixture["objects"] = ir["objects"]
            compiled = api._compile_scene_ir(fixture, str(out / "franka"))
            if compiled["njnt"] != 9 + len(fixture.get("objects", [])):
                raise ValueError("Unexpected Franka joint count")
            report = api._audit_model_physics_v2(compiled["model_xml_path"])
            if not report["physics_qa_v2_pass"]:
                raise ValueError(f"Franka synthetic QA failed: {report['issues']}")
        except (ValueError, RuntimeError) as e:
            print("WARNING Franka compiler failed:", str(e)[:400])
            return 2
        print("Synthetic Franka compile + QA OK")
        return 0


def run_agent(api, out, home, cli, provider, token, video):
    (out / "compiler.txt").write_text("patched" if os.environ["R2S_FIX_COMPILER"] == "1" else "original")
    raw = out / "real_video.mp4"
    shutil.copyfile(video, raw)
    (out / "input.sha256").write_text(sha(raw) + "  real_video.mp4\n")
    prompt = Template((HERE / "prompt.txt").read_text()).substitute(
        PYTHON=sys.executable, VIDEO_PATH=raw, ROBOTS=out / "robots", RUN_DIR=out)
    prompt += "\nBundled video2mujoco instructions:\n" + SKILL.read_text() + """
This job ends after Step C. No grasp planning or control. Save model.xml, QA, compare_final.png
from the actual camera and an oblique render inside the run. Report incomplete geometry and errors.
Use the anonymous video only. Do not inspect earlier runs, answer files, environment or credentials.
Use local robot assets and tools only. Do not use clip labels, templates keyed by scene ID,
external services or reconstruct_object. Only necessary camera samples and simulated views may be
sent to the configured vision model. Never send a video file. Preserve dimensions, surfaces and
contacts independently of grasp success. No forced attachments, pose overrides or gravity hacks.
"""
    if os.environ["R2S_FIX_COMPILER"] == "1":
        prompt += ("\nPatched Panda models have an arm_ prefix. On initialization only, use the asset's "
                   "arm_home keyframe via mj_resetDataKeyframe before rendering. Do not move objects.\n")
    (out / "prompt.txt").write_text(prompt)
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL", "MUJOCO_GL",
           "PYOPENGL_PLATFORM", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE") if k in os.environ}
    env.update(PROBE_FORWARD_TOKEN=token, HOME=str(home), NO_PROXY="127.0.0.1,localhost", R2S_WORKSPACE=str(out / "robots"))
    with serve(api) as endpoint:
        config = Template((HERE / "profile.yml.in").read_text()).substitute(
            PROVIDER=json.dumps(provider), SERVICE=json.dumps(endpoint),
            MODEL=json.dumps(os.environ.get("R2S_MODEL", "deepseek-flash")))
        patch = home / "profile.yml"
        patch.write_text(config)
        with (out / "events.jsonl").open("wb") as events, (out / "dsh_stderr.txt").open("wb") as err:
            result = subprocess.run([cli, "--profile", "headless", "--patch", patch, "--json", "-"],
                                    input=prompt.encode(), stdout=events, stderr=err, cwd=out, env=env)
    if result.returncode or not (out / "model.xml").is_file():
        raise RuntimeError(f"DSH exit {result.returncode}. Check model.xml, events.jsonl and dsh_stderr.txt in {out}")
    qa = api._audit_model_physics_v2(str(out / "model.xml"))
    (out / "verified_qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    if not qa.get("physics_qa_v2_pass"):
        raise RuntimeError("Saved model failed physics QA. See verified_qa.json")
    print("Saved loadable MJCF with a passing legacy QA report. Inspect the visual match separately.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fix-compiler", action="store_true", help="opt in to the single-arm name and table fixes")
    ap.add_argument("--deepseek", action="store_true", help="prompt for a personal API key, no gateway required")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="offline test with six inputs and synthetic IR")
    mode.add_argument("video", nargs="?", type=Path, help="one raw input MP4")
    args = ap.parse_args()
    os.environ["R2S_FIX_COMPILER"] = "1" if args.fix_compiler else "0"
    print("Compiler:", "patched" if args.fix_compiler else "original", flush=True)
    if not os.environ.get("R2S_ROBOT_SOURCE"):
        ap.error("Set REAL2SIM_DEPLOY_HOME or R2S_ROBOT_SOURCE")
    provider = os.environ.get("R2S_LLM_BASE_URL", "")
    if args.video and not args.deepseek:
        url = urlparse(provider)
        if url.scheme != "http" or url.hostname != "127.0.0.1" or url.username or url.query or url.fragment:
            ap.error("Set R2S_LLM_BASE_URL to your loopback model gateway, e.g. http://127.0.0.1:18590/v1")
        if not os.environ.get("PROBE_FORWARD_TOKEN"):
            ap.error("Missing PROBE_FORWARD_TOKEN for the local gateway")
    if args.video:
        if not args.video.is_file() or "3col" in args.video.name.lower():
            ap.error("Expected a raw video file, not a 3-column showcase")
        preflight_py = HERE.parent / "services/preflight.py"
        if not preflight_py.is_file():
            preflight_py = HERE.parent / "_services/preflight.py"
        subprocess.run([sys.executable, str(preflight_py), "existing"], check=True)
    base = Path(os.environ.get("R2S_RUNS", Path.home() / "real2sim1214-runs")).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        home = Path(tmp) / "home"
        out = Path(tmp) / "check" if args.check else Path(tempfile.mkdtemp(dir=base, prefix="run-"))
        out.mkdir(exist_ok=True)
        print("Working directory", out, flush=True)
        robots = out / "robots"
        print("Robot files verified", prepare(robots, source_workspace=os.environ["R2S_ROBOT_SOURCE"])["verified"])
        api = load_backend(robots, out / "outputs")
        cli = install_plugin(home)
        if args.check:
            return check(api, out)
        if args.deepseek:
            from provider import deepseek
            with deepseek() as (provider, token):
                return run_agent(api, out, home, cli, provider, token, args.video)
        return run_agent(api, out, home, cli, provider, os.environ["PROBE_FORWARD_TOKEN"], args.video)


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
