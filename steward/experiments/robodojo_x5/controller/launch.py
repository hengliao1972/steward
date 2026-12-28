import json
import os
import subprocess
import time
from pathlib import Path

from .device import check, dump

service = Path(os.environ.get("STEWARD_ROOT", Path(__file__).resolve().parents[3]))


def runner(out, api):
    home = out / "sandbox"
    cfg = home / "profiles/ego"
    cfg.mkdir(parents=True)
    (home / "workspace").mkdir()
    src = service / "var/dsh/robot-1/profiles/ego"
    meta = json.loads((src / "package.json").read_text())
    meta["dependencies"] = {
        k: v for k, v in meta["dependencies"].items() if k == "@steward/dsh-bundle-ego"
    }
    meta["dsh"]["profile"]["bundles"] = [
        "@deepseek-ai/dsh-base",
        "@deepseek-ai/dsh-headless",
        "@steward/dsh-bundle-ego",
    ]
    (cfg / "package.json").write_text(json.dumps(meta, indent=2))
    (cfg / "cordis.yml").write_text("[]\n")
    (cfg / "node_modules").symlink_to(src / "node_modules", target_is_directory=True)
    (cfg / "cordis.patch.yml").write_text(
        f"""- id: steward-ego-runtime
      config:
        endpoint: '{api}'
        timeoutMs: 180000
    - id: agent-default-model
      config:
        provider: deepseek-official
        model: deepseek-flash
    - id: llm-deepseek
      config:
        reasoningEffort: low
    """.replace("\n    ", "\n")
    )
    env = dict(
        os.environ,
        STEWARD_SYSTEM1_TOOLS="1",
        DSH_HOME=str(home),
        STEWARD_ASSEMBLY_PROFILE="off",
        STEWARD_DECISION_TRACE_DIR=str(out / "trace"),
        STEWARD_PERCEPTION_MODE="phase0",
    )
    return home, env


def decision(out, home, env):
    with (out / "result.txt").open("w") as stdout, (out / "dsh.err").open("w") as stderr:
        start = time.time()
        p = subprocess.Popen(
            [service / "dsh/node_modules/.bin/dsh", "--profile", "ego", "-"],
            cwd=home / "workspace",
            env=env,
            stdin=subprocess.PIPE,
            stdout=stdout,
            stderr=stderr,
            text=True,
        )
        try:
            p.communicate(input=(out / "task.txt").read_text(), timeout=600)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        dump(out / "exit.json", dict(exit_code=p.returncode, started=start, ended=time.time()))


def archive(b):
    result = b.env(score=True)
    check(result["episode_id"] == b.episode, "episode changed")
    dump(b.out / "evaluation.json", result)
    print(result.get("score"))
