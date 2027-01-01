"""Stage public observations and execute model-authored image processing on Linux."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import subprocess
import time
import uuid

from PIL import Image


IMAGE = os.environ.get("STEWARD_PERCEPTION_PYTHON_IMAGE", "steward-perception-python:1")
FRAME = re.compile(r"(?:f[0-9]+(?:_masks)?|cam_[A-Za-z0-9_-]+)\.npz")
STDOUT_LIMIT = 6 * 1024 * 1024
STDERR_LIMIT = 128 * 1024


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sandbox_args(name):
    """Shared containment policy for cells and persistent frame processors."""
    return [
        "docker", "run", "--rm", "--name", name, "--pull", "never", "--network", "none",
        "--read-only", "--user", "65534:65534", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--pids-limit", "48", "--cpus", "2",
        "--memory", "1536m", "--memory-swap", "1536m", "--log-driver", "none",
        "--ulimit", "nofile=128:128", "--ulimit", "core=0:0",
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=96m,mode=1777",
        "--env", "OPENBLAS_NUM_THREADS=1", "--env", "OMP_NUM_THREADS=1",
        "--env", "DATA=/case/data",
    ]


def _execute(case, image_id):
    name = "steward-perception-" + uuid.uuid4().hex
    args = sandbox_args(name) + [
        "--mount", f"type=bind,src={case.resolve()},dst=/case,readonly", image_id,
    ]
    # Never mount parent directories, the model endpoint, an NPU, or Docker's socket.
    process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
    deadline = time.monotonic() + 60
    out, err = bytearray(), bytearray()
    try:
        if os.name == "nt":
            # Windows selectors only serve sockets, not subprocess pipes; communicate() pumps
            # both pipes on helper threads and enforces the same deadline and output limits.
            try:
                raw_out, raw_err = process.communicate(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise TimeoutError("code cell exceeded 60 s") from None
            if len(raw_out) > STDOUT_LIMIT or len(raw_err) > STDERR_LIMIT:
                raise ValueError("code cell output exceeded limit")
            out.extend(raw_out)
            err.extend(raw_err)
            status = process.returncode
        else:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ, (out, STDOUT_LIMIT))
                selector.register(process.stderr, selectors.EVENT_READ, (err, STDERR_LIMIT))
                while selector.get_map():
                    remain = deadline - time.monotonic()
                    if remain <= 0:
                        raise TimeoutError("code cell exceeded 60 s")
                    for key, _ in selector.select(remain):
                        data = os.read(key.fileobj.fileno(), 65536)
                        if not data:
                            selector.unregister(key.fileobj)
                            continue
                        target, limit = key.data
                        if len(target) + len(data) > limit:
                            raise ValueError("code cell output exceeded limit")
                        target.extend(data)
            status = process.wait(timeout=max(0.1, deadline - time.monotonic()))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        subprocess.run(["docker", "rm", "-f", name], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        process.stdout.close()
        process.stderr.close()
    return status, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


def _save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def run_code(source, frames_dir, case_dir, names=None, image_id=None):
    """Create an immutable execution input plus verified outputs in separate directories."""
    if not isinstance(source, str) or not 0 < len(source.encode()) <= 65536:
        raise ValueError("program must be 1..65536 bytes")
    case_dir, frames_dir = Path(case_dir), Path(frames_dir)
    if names is None:
        names = sorted(p.name for p in frames_dir.iterdir() if FRAME.fullmatch(p.name))
    for name in names:
        if not FRAME.fullmatch(name) or (frames_dir / name).is_symlink() or not (frames_dir / name).is_file():
            raise ValueError("invalid public RGB-D input")
    case_dir.mkdir(parents=True, exist_ok=False)
    inputs = case_dir / "inputs"
    data = inputs / "data"
    data.mkdir(parents=True)
    inputs.chmod(0o755)
    data.chmod(0o755)
    files = {}
    for name in names:
        dst = data / name
        shutil.copyfile(frames_dir / name, dst)
        dst.chmod(0o444)
        files[name] = digest(dst)
    program = inputs / "program.py"
    program.write_text(source, encoding="utf-8")
    program.chmod(0o444)
    if image_id is None:
        try:
            image_id = subprocess.check_output(
                ["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE],
                text=True, stderr=subprocess.DEVNULL, timeout=15,
            ).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Python worker image {IMAGE!r} unavailable. Build docker/perception-python "
                               "on the Ego Runtime host and check Docker access.") from exc
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("invalid worker image digest")
    manifest = {"image": image_id, "program_sha256": digest(program), "files": files}
    _save_json(case_dir / "manifest.json", manifest)
    try:
        status, stdout, stderr = _execute(inputs, image_id)
        (case_dir / "stderr.log").write_text(stderr, encoding="utf-8")
        if status:
            raise ValueError(f"code exited {status}: {stderr[-1800:]}")
        payload = json.loads(stdout)
        result = payload["result"]
        if len(json.dumps(result, allow_nan=False).encode()) > 65536:
            raise ValueError("JSON result exceeds 64 KiB")
        if "png" in payload:
            raw = base64.b64decode(payload["png"], validate=True)
            with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
                if max(image.size) > 960:
                    raise ValueError("intermediate image exceeds 960px")
                image.convert("RGB").save(case_dir / "view.png")
        _save_json(case_dir / "result.json", result)
        return result
    except Exception as error:
        (case_dir / "error.txt").write_text(str(error), encoding="utf-8")
        raise


def replay_code(case_dir, frames_dir=None, output_dir=None):
    """Re-run a saved cell on its immutable inputs, or on an explicitly matched counterfactual."""
    case = Path(case_dir)
    manifest = json.loads((case / "manifest.json").read_text())
    program = case / "inputs/program.py"
    if digest(program) != manifest["program_sha256"]:
        raise ValueError("saved code digest mismatch")
    if frames_dir is None:
        frames_dir = case / "inputs/data"
        for name, expected in manifest["files"].items():
            if digest(frames_dir / name) != expected:
                raise ValueError(f"saved input digest mismatch: {name}")
    output_dir = output_dir or case.parent / ("replay-" + uuid.uuid4().hex)
    return run_code(program.read_text(encoding="utf-8"), frames_dir, output_dir,
                    names=sorted(manifest["files"]), image_id=manifest["image"])
