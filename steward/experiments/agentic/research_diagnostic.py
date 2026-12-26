"""Offline, untrusted research programs on a throwaway public source projection.

Only the Docker sandbox may import candidate Python. No robot, model endpoint,
worker sockets, scene files, judge, or private run directory are mounted.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import selectors
import struct
import subprocess
import tempfile
import time
import uuid

from research_evidence import collect_public, materialize
from research_workspace import Workspace, _check, _text, patch_sha256

# Imports needed by the real Universal Lite runtime, plus public robot FK profiles.
_SUPPORT = (
    "src/steward/__init__.py",
    "src/steward/net.py",
    "src/steward/scene/schema.py",
    "src/steward/viewloop.py",
    "src/steward/ego/world_icl_ledger.py",
    "src/steward/ego/segmentation_preview.py",
    "embodiments/generated/libero-mounted-panda.yaml",
    "embodiments/generated/libero-mounted-panda-floor.yaml",
    "embodiments/generated/robocasa-panda-omron.yaml",
    "embodiments/generated/robotwin-aloha-agilex.yaml",
)
_TIMEOUT = 35
_MARK = b"\n@diagnostic.png:"
_BOOT = r"""
import base64, io, os, pathlib, runpy, sys
from PIL import Image
os.environ.clear()
os.environ.update(HOME='/tmp', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  STEWARD_SOURCE='/work', STEWARD_EGO_ENGINE='universal_lite')
sys.path[:0] = ['/work/src', '/work/experiments/agentic', '/work']
try:
    runpy.run_path('/work/diagnostic.py', run_name='__main__')
finally:
    f = pathlib.Path('/tmp/diagnostic.png')
    if f.is_file() and not f.is_symlink():
        try:
            if f.stat().st_size > 8*1024*1024:
                raise ValueError
            with Image.open(f,formats=['PNG']) as im:
                if max(im.size)>4096 or im.width*im.height>8000000:
                    raise ValueError
                im.thumbnail((512,512))
                buf=io.BytesIO()
                im.convert('RGB').save(buf,format='PNG')
            sys.stdout.buffer.write(b'\n@diagnostic.png:'+base64.b64encode(buf.getvalue())+b'\n')
        except Exception:
            print('diagnostic.png rejected (invalid or oversized)', file=sys.stderr)
"""


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _project(source, work, changes):
    Workspace(source, work, parent=changes)
    for name in _SUPPORT:
        src, dst = source / name, work / name
        _check(src)
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            text = _text(src)
            if name.startswith("embodiments/generated/"):
                raw = json.loads(text)
                # Forward kinematics needs the robot definition. Keep build-host paths private.
                data = {
                    k: raw[k]
                    for k in (
                        "id",
                        "display",
                        "base",
                        "torso",
                        "arms",
                        "gripper",
                        "links",
                        "cameras",
                        "kinematics",
                    )
                    if k in raw
                }
                generated = {"sources": [{"path": name, "sha256": _sha(text.encode())}]}
                text = json.dumps(dict(data, generated=generated), allow_nan=False)
            dst.write_bytes(text.encode())
    # embodiments.py needs this public identifier. Keep kitchen importers,
    # benchmark downloaders and their catalogues outside the projection.
    if (work / "src/steward/embodiments.py").exists():
        f = work / "src/steward/authoring/imported_kitchens.py"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b'PANDAOMRON = "robocasa-panda-omron"\n')
        # Select the public profile readers, excluding simulator asset builders.
        name = "src/steward/assets/generated.py"
        tree = ast.parse(_text(source / name))
        definitions = [
            ast.unparse(n)
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in ("load_profile", "generated_profiles")
        ]
        if len(definitions) != 2:
            raise ValueError("Missing public embodiment readers")
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "import json, math\nfrom pathlib import Path\n"
            'GENERATED_DIR = Path(__file__).resolve().parents[3] / "embodiments" / "generated"\n'
        )
        path.write_bytes((header + "\n".join(definitions)).encode())


def _command(work, name, image):
    from steward.ego.python_worker import sandbox_args

    if "," in str(work):
        raise ValueError("Unsupported sandbox staging directory")
    # Disable Docker CLI proxy injection even on hosts with a configured proxy.
    env = [
        arg
        for key in ("http_proxy", "https_proxy", "ftp_proxy", "no_proxy", "all_proxy")
        for k in (key, key.upper())
        for arg in ("--env", k + "=")
    ]
    return (
        sandbox_args(name)
        + env
        + [
            "--mount",
            f"type=bind,src={work},dst=/work,readonly",
            "--workdir",
            "/work",
            "--entrypoint",
            image[1],
            image[0],
            "-I",
            "-B",
            "-u",
            "-c",
            _BOOT,
        ]
    )


def _run(work, image, *, cell_socket=None):
    """Read both pipes concurrently. Stop the container on deadline or output flood."""
    name = "steward-diagnostic-" + uuid.uuid4().hex
    args = _command(work, name, image)
    if cell_socket is not None:
        args[args.index("--workdir") : args.index("--workdir")] = [
            "--mount",
            f"type=bind,src={cell_socket},dst=/cells.sock,readonly",
        ]
    process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = bytearray(), bytearray()
    deadline = time.monotonic() + _TIMEOUT
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(process.stdout, selectors.EVENT_READ, (out, 2 * 1024 * 1024))
            sel.register(process.stderr, selectors.EVENT_READ, (err, 256 * 1024))
            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None, out, err, "timeout"
                for key, _ in sel.select(remaining):
                    buf, limit = key.data
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        sel.unregister(key.fd)
                    elif len(buf) + len(chunk) > limit:
                        return None, out, err, "output_limit"
                    else:
                        buf.extend(chunk)
        try:
            status = process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return None, out, err, "timeout"
        if status in (125, 126, 127):
            # Docker errors can contain a host mount, process args, or a daemon address.
            return status, b"", b"Diagnostic container unavailable", "container_error"
        return status, out, err, "finished"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
        process.stderr.close()
        subprocess.run(
            ["docker", "rm", "-f", name],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )


def _preview(data):
    # Keep preview processing inside Docker. The advisory output is never score evidence.
    head, sep, text = data.rpartition(_MARK)
    if sep and len(text) <= 1200000:
        try:
            raw = base64.b64decode(text.strip(), validate=True)
            if (
                raw.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
                and len(raw) >= 33
                and all(0 < n <= 512 for n in struct.unpack("!II", raw[16:24]))
            ):
                return head, base64.b64encode(raw).decode("ascii")
        except ValueError:
            pass
    return data, None


def _result(status, stdout, stderr, reason):
    out, png = _preview(bytes(stdout))
    result = dict(
        exit_code=status,
        reason=reason,
        ok=status == 0 and reason == "finished",
        timed_out=reason == "timeout",
        truncated=reason == "output_limit" or len(out) > 32768 or len(stderr) > 16384,
        stdout=out[:32768].decode("utf8", "replace"),
        stderr=stderr[-16384:].decode("utf8", "replace"),
        stdout_sha256=_sha(out),
        stderr_sha256=_sha(stderr),
    )
    if png:
        result["png"] = png
    result["sha256"] = _sha(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())
    return result


def diagnose(root: Path, source: Path, q: dict, *, replay=False) -> dict:
    """Run a single diagnostic script. q carries text replacements, never a path or command."""
    if (
        type(q) is not dict
        or set(q) - {"action", "tag", "frames", "program", "robot"}
        or q.get("action", "diagnose") != "diagnose"
    ):
        raise ValueError("Unexpected diagnostic request")
    program = q.get("program")
    if type(program) is not str or not 0 < len(program.encode()) <= 65536 or "\0" in program:
        raise ValueError("Provide a Python script of 1..65536 UTF-8 bytes")
    tag, frames, changes = q.get("tag"), q.get("frames"), q.get("robot", {})
    if type(changes) is not dict:
        raise ValueError("Expected a robot patch dictionary")
    if tag in (None, ""):
        if frames not in (None, []):
            raise ValueError("A public training tag is required to select cells")
        bundle = None
    else:
        bundle = collect_public(root, tag, frames)
    selected, evidence, index_sha = [], None, None
    # The private 0700 parent is never mounted. Its child is readable by container UID 65534.
    with tempfile.TemporaryDirectory(prefix="steward-diagnostic-") as temp:
        work = Path(temp).absolute() / "work"
        _project(Path(source), work, changes)
        if bundle:
            local = materialize(work, tag, bundle)
            raw = (local / "index.json").read_bytes()
            selected, index_sha = json.loads(raw)["selected"], _sha(raw)
            evidence = local.relative_to(work).as_posix()
        (work / "diagnostic.py").write_bytes(program.encode())
        if replay:
            (work / "research_cells.py").write_bytes(
                Path(__file__).with_name("research_cells.py").read_bytes()
            )
        for path in (work, *work.rglob("*")):
            path.chmod(0o755 if path.is_dir() else 0o444)
        from steward.ego.plugin_worker import resolve_image

        image = resolve_image()
        start = time.monotonic()
        if replay:
            from research_cells import CellBroker

            sock = Path(temp) / "cells"
            broker = CellBroker(sock).start()
            try:
                result = _result(*_run(work, image, cell_socket=sock))
            finally:
                broker.close()
        else:
            result = _result(*_run(work, image))
        result.update(
            image=image[0],
            elapsed_s=round(time.monotonic() - start, 3),
            program_sha256=_sha(program.encode()),
            robot_sha256=patch_sha256(changes),
            evidence=evidence,
            selected=selected,
            index_sha256=index_sha,
        )
        return result
