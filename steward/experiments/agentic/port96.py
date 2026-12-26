"""Run independent PR #96 validation or RSI train episodes on the same NPU ports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent
SRC = Path(os.environ.get("STEWARD_SOURCE", ROOT.parents[1])).expanduser().resolve()
BENCH = Path(os.environ.get("STEWARD_BENCH_ROOT", ROOT / "benchmarks")).expanduser().resolve()
VENVS = Path(os.environ.get("STEWARD_VENVS", ROOT / "venvs")).expanduser().resolve()
sys.path[:0] = [str(ROOT), str(SRC / "src")]
import validation_cases as cases
from catalog96 import load_taxonomy
from steward import benchmark
from steward.render_policy import VERSIONS, configure

MANIFEST = cases.REVISION
TRAIN_DIGEST='1a26e0fe5529a77fa9fa9a734d5cbe766c160ed4a5713f01e7b5014086f6bd08'
INSTANCE={'libero':'init','robotwin':'key','robocasa':'seed'}


def save(f,v):
    tmp=f.with_suffix('.'+uuid.uuid4().hex)
    tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
    tmp.replace(f)


def read(f):
    return json.loads(Path(f).read_bytes())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _match(case, catalog, allow_instance=False):
    if not isinstance(case,dict) or set(case)!={'benchmark','index','body','fixed','params'}:
        raise ValueError('Expected an approved case with exactly benchmark,index,body,fixed,params')
    g,i=case['benchmark'],case['index']
    if not isinstance(g,str) or g not in INSTANCE or type(i) is not int or (g,i) not in catalog:
        raise ValueError('Case outside the current v2 train catalog')
    row=catalog[g,i]
    if case['body']!=row['body'] or case['fixed']!=row['fixed']:
        raise ValueError(f'Body or fixed fields changed for {g}/{i}')
    params=case['params']
    if not isinstance(params,dict) or params.keys()!=row['params'].keys():
        raise ValueError(f'Parameter names changed for {g}/{i}')
    changes={k for k,v in params.items() if v!=row['params'][k]}
    if changes:
        key=INSTANCE[g]
        if not allow_instance or changes!={key} or key in row['fixed']:
            raise ValueError(f'Unapproved parameter override for {g}/{i}')
        value=params[key]
        if not isinstance(value,str) or not re.fullmatch(r'0|[1-9][0-9]*',value):
            raise ValueError(f'Invalid {key} for {g}/{i}')
        if benchmark._parameters(row,[f'{key}={value}'])!=params:
            raise ValueError('Instance selection changed in resolver')
    return dict(row,params=params.copy(),caseSha256=fingerprint(case))


def catalog_train():
    panel=read(ROOT/'train_v2.json')
    if (panel.get('splitVersion')!='v2' or panel.get('split')!='train' or panel.get('role')!='train'
            or panel.get('manifestSha256')!=MANIFEST or len(panel['cases'])!=48
            or fingerprint(panel)!=TRAIN_DIGEST):
        raise ValueError('Unexpected approved 48-case train panel')
    root,scenes,_=benchmark._catalog(argparse.Namespace(bench_root=BENCH,split='train',split_version='v2'))
    catalog={}
    for g in INSTANCE:
        spec=scenes[g]
        for row in benchmark._select(root,scenes,'train',g,'v2'):
            key=(g,row['index'])
            if (row['split']!='train' or row['splitVersion']!='v2' or row['manifestSha256']!=MANIFEST
                    or row['benchmark']!=g or row['scenario']!='bench:'+g or row['holdout'] or key in catalog):
                raise ValueError(f'Untrusted v2 selector {key}')
            params=row['params']
            body=spec.get('suite_bodies',{}).get(params.get('suite'),spec['body'])
            task=params['suite']+'/'+params['task-id'] if g=='libero' else params['task']
            catalog[key]=dict(row,body=body,task=task,group=g,mode='agent',
                              trainSha256=TRAIN_DIGEST)
    approved={(c['benchmark'],c['index']):_match(c,catalog) for c in panel['cases']}
    if len(approved)!=48:
        raise ValueError('Repeated v2 train selector')
    return scenes,catalog,approved



def _validation(g, i):
    if type(i) is not int or i not in cases.CASES.get(g, {}):
        raise ValueError(f"Not a pinned validation task: {g}/{i}")
    cases.validate((BENCH / "config/benchmark-splits.v2.json").read_bytes())
    cases.validate_coverage(load_taxonomy(SRC))
    root, scenes, _ = benchmark._catalog(
        argparse.Namespace(bench_root=BENCH, split="validation", split_version="v2")
    )
    row = benchmark._select(root, scenes, "validation", g, "v2")[i]
    params = benchmark._parameters(row, [f"seed={cases.KITCHENS[i]}"] if g == "robocasa" else [])
    spec = scenes[g]
    body = spec.get("suite_bodies", {}).get(params.get("suite"), spec["body"])
    row.update(params=params, mode="agent", group=g,
               body=body, task=cases.CASES[g][i])
    cases.check_selection(g, i, row)
    return spec, row


def _train(g, i):
    scenes,catalog,approved=catalog_train()
    if type(i) is not int or g not in INSTANCE:
        raise ValueError('Unknown benchmark or train index')
    if 'RSI_CASE' in os.environ:
        # The controller seals a single extra train case and owns holdout exclusion.
        row=_match(read(os.environ['RSI_CASE']),catalog,allow_instance=True)
        if (row['benchmark'],row['index'])!=(g,i):
            raise ValueError('RSI_CASE does not match the requested train task')
        row['selection']='controller'
    else:
        if (g,i) not in approved:
            raise ValueError(f'{g}/{i} is outside the 48-case train panel')
        row=approved[g,i]
        row['selection']='panel'
    return scenes[g], row


def active_split():
    training = "RSI_REV" in os.environ or "RSI_CASE" in os.environ
    split = os.environ.get("STEWARD_AGENT_SPLIT", "train" if training else "validation")
    if split not in ("train", "validation") or (training and split != "train"):
        raise ValueError("Expected train or validation. An RSI run requires train.")
    return split


def select(g, i, card=None, renderer=None):
    spec, row = _train(g, i) if active_split() == "train" else _validation(g, i)
    fmt = dict(row["params"], root=str(BENCH), python=str(VENVS / g / "bin/python"),
               body=row["body"])
    argv = [a.format_map(fmt) for a in spec["port"]]
    env = {k: v.format_map(fmt) for k, v in spec.get("env", {}).items()}
    if g == "libero" and (VENVS / "LIBERO-master").is_dir():
        env["PYTHONPATH"] = str(VENVS / "LIBERO-master")
        env["LIBERO_CONFIG_PATH"] = str(VENVS / "config-libero")
    requested = renderer or os.getenv("STEWARD_BENCH_RENDERER", "auto")
    row["renderer_requested"] = requested
    env["STEWARD_BODY"] = row["body"]
    if card is not None:
        env["NPU_DEVICE"] = str(card)
        row["renderer"] = configure(g, requested, env, SRC.parent)
        # The asset catalog may still contain adapters from before the T4 changes.
        for pos, arg in enumerate(argv):
            if arg.startswith("adapters/benchmarks/") and arg.endswith(".py"):
                script = SRC / arg.removeprefix("adapters/")
                if not script.is_file():
                    raise FileNotFoundError(script)
                argv[pos] = str(script)
                break
        else:
            raise ValueError(f"Missing checkout adapter for {g}")
    return row, argv, env


def _revision():
    if os.environ.get("STEWARD_REVISION"):
        return os.environ["STEWARD_REVISION"]
    try:
        return subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unversioned"


def start(d, g, i, card, port, renderer=None):
    row, args, env = select(g, i, card, renderer)
    d = Path(d).resolve()
    excluded = {"PYTHONPATH", "STEWARD_EVAL_FD", "BRIDGE_EVAL_FD", "DSH_HOME", "STEWARD_AGENT_ENV"}
    env0 = {k: v for k, v in os.environ.items()
            if not k.startswith(("RSI_", "STEWARD_RSI_", "DEEPSEEK_", "OPENAI_"))
            and k not in excluded
            and not any(x in k.upper() for x in ("KEY", "PASSWORD", "TOKEN", "SECRET"))}
    env0.pop("STEWARD_RENDER_FALLBACK", None)
    env0.update(env)
    env0["STEWARD_RENDER_FAILURE_FILE"] = str(d / "renderer-failure.txt")
    env0.update(STEWARD_SOURCE=str(SRC), PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_CACHE_DIR=str(d / "numba"))
    (d / "port").mkdir()
    cmd = ["bash", str(ROOT / "render/port.sh"), g, str(card), str(d), *args,
           "--port", str(port), "--out", str(d / "port")]
    row.update(device=card, port=port, host=socket.gethostname(), args=cmd, revision=_revision())
    save(d / "selector.json", row)
    with (d / "port.log").open("wb") as stream:
        p = subprocess.Popen(cmd, cwd=BENCH, env=env0, stdin=subprocess.DEVNULL,
                             stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    (d / "port.pid").write_text(str(p.pid))
    return p


def npu_records(d, device, group):
    """Reject fallback, mixed, or mislabelled frames in NPU-only trials."""
    if (d / "renderer-failure.txt").exists():
        raise ValueError("CPU fallback invalidates a pure NPU run")
    mode = read(d / "selector.json")["renderer"]
    if mode not in ("npu_tex", "t4"):
        raise ValueError(f"No NPU audit for {mode}")
    path = d / "npu_frames.jsonl"
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    if any(
        r.get("card") != device
        or r.get("backend") != mode
        or (mode == "t4" and r.get("operator") != "SapienBatchPbrShade")
        or r.get("group") != group
        or r.get("device") != "npu:0"
        or not r.get("batch")
        for r in records
    ):
        raise ValueError("Wrong renderer, group or card in NPU audit")
    return records


def stop(p):
    if p is None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        p.wait(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(8)


def get(p, path):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{int(p)}{path}", timeout=65) as resp:
        return resp.read()


def ready(d, proc, p, timeout=240):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if proc.poll() is not None:
            raise RuntimeError("port exited " + str(proc.returncode))
        try:
            identity = json.loads(get(p, "/identity"))
            if (d / "port/eval.json").exists():
                return identity
        except (OSError, ValueError):
            pass
        time.sleep(.7)
    raise TimeoutError("port startup")


def main():
    if sys.argv[1:] == ["check"]:
        if active_split() == "train":
            _, _, panel = catalog_train()
        else:
            panel = {(g, i): select(g, i)[0] for g, group in cases.CASES.items() for i in group}
        for (g, i), row in panel.items():
            print(g, i, row["body"], row["params"])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=tuple(INSTANCE))
    parser.add_argument("index", type=int)
    parser.add_argument("card", type=int)
    parser.add_argument("port", type=int)
    parser.add_argument("tag")
    parser.add_argument("--renderer", choices=VERSIONS)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("Use an alphanumeric tag, optionally with hyphens and underscores")
    d = ROOT / "preflight" / args.tag
    d.mkdir(parents=True, exist_ok=False)
    proc = start(d, args.group, args.index, args.card, args.port, args.renderer)
    try:
        data = ready(d, proc, args.port)
        save(d / "identity.json", data)
        cams = data.get("cameras") or json.loads(get(args.port, "/sensors"))["cameras"]
        if not cams:
            raise RuntimeError("Missing RGB-D camera")
        cam = cams[0] if isinstance(cams[0], str) else cams[0]["id"]
        raw = get(args.port, "/sensors/rgbd?" + urllib.parse.urlencode(dict(camera=cam)))
        if not raw:
            raise RuntimeError("Empty RGB-D response")
        (d / "sensor.npz").write_bytes(raw)
        mode = read(d / "selector.json")["renderer"]
        if mode in ("npu_tex", "t4"):
            if not npu_records(d, args.card, args.group):
                raise RuntimeError("Missing NPU rendering evidence")
            print("NPU RGBD PASS", mode, cam, len(raw), "bytes")
        else:
            print("RGBD response received", mode, cam, len(raw), "bytes (no NPU audit)")
    finally:
        stop(proc)


if __name__ == "__main__":
    main()
