"""Per-device SAM 3 processes for the PR96 validation episodes. No shared service or external API."""
import argparse
import base64
import concurrent.futures
import fcntl
import io
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.request import Request, build_opener, ProxyHandler

ROOT = Path(os.environ["SAM_ROOT"])
if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*", os.environ["SAM_CARDS"]):
    raise ValueError("SAM_CARDS must be a comma-separated list of physical device IDs")
CARDS = [int(k) for k in os.environ["SAM_CARDS"].split(",")]
BASE_PORT = int(os.environ.get("SAM_PORT_BASE", "36800"))
if len(CARDS) != len(set(CARDS)) or not 1024 <= BASE_PORT <= 65535 - max(CARDS):
    raise ValueError("Duplicate devices or invalid SAM port range")
WIDTH = int(os.environ.get("SAM_WIDTH", "1"))
if WIDTH < 1:
    raise ValueError("SAM_WIDTH must be positive")
CKPT = Path(os.environ["SAM_CKPT"])
IMAGE = Path(os.environ["SAM_SRC"]) / "assets/images/truck.jpg"
MODULE = "steward_npu.perception.sam3_api_srv"


def owns(d):
    folder = ROOT / str(d)
    try:
        pid = int((folder / "pid").read_text())
        proc = Path(f"/proc/{pid}")
        cmd = (proc / "cmdline").read_bytes().decode().split("\0")
        if MODULE in cmd and str(folder / "requests.jsonl") in cmd and str(BASE_PORT + d) in cmd:
            if int((proc / "stat").read_text().split()[21]) == int((folder / "start_ticks").read_text()):
                return pid
    except (FileNotFoundError, ProcessLookupError, ValueError):
        pass
    return None


def device_pids():
    raw = subprocess.check_output(["npu-smi", "info"], text=True)
    if "Process id" not in raw:
        raise ValueError("Cannot validate device occupation")
    rows = re.findall(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|", raw, re.M)
    by_card = {}
    for npu, chip, pid in rows:
        by_card.setdefault(int(npu) * WIDTH + int(chip), []).append(int(pid))
    return by_card


def setup(d, occupied):
    folder = ROOT / str(d)
    folder.mkdir(exist_ok=True)
    if owns(d):
        return
    if occupied.get(d):
        raise RuntimeError(f"Device {d} already occupied by {occupied[d]}")
    if not (IMAGE.is_file() and CKPT.is_file()):
        raise FileNotFoundError("checkpoint or test image not present")
    port = BASE_PORT + d
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))
    (folder / "services.toml").write_text(f'''[services.sam3]
title = "SAM 3 local NPU {d}"
kind = "segmentation"
urls = ["http://127.0.0.1:{port}"]
docs = "http://127.0.0.1:{port}/"
health = "/api/health"
timeout_s = 120
[services.sam3.endpoints]
segment = "POST /api/segment"
''')
    cmd = [sys.executable, "-B", "-m", MODULE, "--device-type", "npu", "--devices", "0",
           "--ckpt", str(CKPT), "--memory-fraction", "0.45", "--host", "127.0.0.1",
           "--port", str(port), "--log", str(folder / "requests.jsonl")]
    with (folder / "server.log").open("ab") as out:
        p = subprocess.Popen(cmd, env=os.environ | {"ASCEND_RT_VISIBLE_DEVICES": str(d)},
                             cwd=folder, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                             start_new_session=True)
    (folder / "start_ticks").write_text(Path(f"/proc/{p.pid}/stat").read_text().split()[21] + "\n")
    (folder / "pid").write_text(str(p.pid) + "\n")
    print(f"started {d} at port {port}, pid {p.pid}", flush=True)


def probe(d):
    from PIL import Image
    folder = ROOT / str(d)
    base = f"http://127.0.0.1:{BASE_PORT+d}"
    opener = build_opener(ProxyHandler({}))
    cutoff = time.monotonic() + 360
    while True:
        if not owns(d):
            raise RuntimeError(f"Device {d}: service no longer running. Check {folder}/server.log")
        try:
            with opener.open(base + "/api/health", timeout=4) as r:
                info = json.load(r)
            break
        except OSError:
            if time.monotonic() >= cutoff:
                raise
            time.sleep(2)
    assert info["status"] == "ready" and info["device"].startswith("npu:") and info["ckpt"] == str(CKPT)
    pid = owns(d)
    assert pid and pid in device_pids().get(d, [])
    (folder / "health.json").write_text(json.dumps(info))
    boundary = "pr96-local-segment-" + str(d)
    options = json.dumps({"prompts":[{"text":"truck"}],"threshold":0.4})
    data = (f'--{boundary}\r\nContent-Disposition: form-data; name="options"\r\n\r\n{options}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="truck.jpg"\r\n'
            'Content-Type: image/jpeg\r\n\r\n').encode() + IMAGE.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = Request(base+"/api/segment", data, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    t0 = time.monotonic()
    with opener.open(req, timeout=240) as r:
        obj = json.load(r)
    dt = round(time.monotonic()-t0,3)
    res = obj["results"][0]
    assert res["prompt"]["text"] == "truck" and res["masks"] and res["out_probs"][0] >= 0.4
    raw = base64.b64decode(res["masks"][0])
    with Image.open(io.BytesIO(raw)) as mask, Image.open(IMAGE) as source:
        assert mask.size == source.size
        pixels = sum(mask.convert("L").histogram()[1:])
        assert 0 < pixels < source.width * source.height
    (folder / "truck.png").write_bytes(raw)
    out = dict(device=d, pid=pid, endpoint=base, worker=info["device"], checked_at=time.time(),
               count=len(res["masks"]), probability=res["out_probs"][0], pixels=pixels, seconds=dt)
    (folder / "probe.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start","probe","status","stop"])
    parser.add_argument("devices", nargs="*", type=int)
    args = parser.parse_args()
    devices = args.devices or CARDS
    if len(set(devices)) != len(devices) or set(devices) - set(CARDS):
        parser.error("Specify distinct device IDs from SAM_CARDS")
    if args.action == "probe":
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
            list(pool.map(probe, devices))
        return
    with (ROOT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        used = device_pids() if args.action == "start" else {}
        for d in devices:
            pid = owns(d)
            if args.action == "start":
                setup(d, used)
            elif args.action == "stop" and pid:
                # Only act on this experiment's own server with matching /proc start ticks and argv.
                os.kill(pid, signal.SIGTERM)
                print("sent SIGTERM", d, pid)
            else:
                print("device", d, "pid", pid, "port", BASE_PORT+d)


if __name__ == "__main__":
    main()
