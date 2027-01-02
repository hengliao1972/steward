#!/usr/bin/env python3
"""Download and convert official NVIDIA Contact-GraspNet weights without TensorFlow.

Default source: public HuggingFace mirror ``zhb10086/contact_graspnet`` containing
``NVlabs/contact_graspnet``'s ``scene_test_2048_bs3_hor_sigma_001`` checkpoint.
Honors ``HF_ENDPOINT`` (e.g. ``https://hf-mirror.com``) and accepts ``--base-url``
for internal/custom mirrors.

Examples:
  python scripts/download_cgn_weights.py
  HF_ENDPOINT=https://hf-mirror.com python scripts/download_cgn_weights.py
  python scripts/download_cgn_weights.py --base-url https://internal.example.com/cgn
  python scripts/download_cgn_weights.py --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path
from typing import Dict

_STEWARD_DIR = Path(__file__).resolve().parents[1]
_DEFAULT_OUT_DIR = _STEWARD_DIR / "checkpoints" / "cgn_nvidia" / "scene_test_2048_bs3_hor_sigma_001"
_HF_REPO_SUBPATH = "zhb10086/contact_graspnet/resolve/main/scene_test_2048_bs3_hor_sigma_001"

TF_FILES_SHA256: Dict[str, str] = {
    "config.yaml": "116fcb5247a862a5b33c017e9c16970a0144a26da928f9d29b539d1a3379d1b3",
    "model.ckpt-144144.index": "95b17d2e9bd6fab0c7c94ccd44e94f4bad6be7efba67965f7ce03df83e4e7b0b",
    "model.ckpt-144144.data-00000-of-00001": "ffbd3968ed8526e5b27982eb8e6533bb697e72a5efd56c2f7c2f321f7dc5c9a6",
}
CONVERTED_PT_NAME = "model.pt"
CONVERTED_PT_SHA256 = "16c7cab73573a5a6b7cd6fe4feba3c3de625de2974d354abdaf43a705153a53b"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def default_base_url() -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").strip().rstrip("/")
    return f"{endpoint}/{_HF_REPO_SUBPATH}"


def verify_dir(out_dir: Path, *, check_pt: bool = True) -> Dict[str, bool]:
    """Verify SHA256 checksums for all expected checkpoint files in ``out_dir``."""
    results: Dict[str, bool] = {}
    expected = dict(TF_FILES_SHA256)
    if check_pt:
        expected[CONVERTED_PT_NAME] = CONVERTED_PT_SHA256
    for name, want in expected.items():
        p = out_dir / name
        if not p.is_file():
            print(f"[verify] MISSING  {p}", flush=True)
            results[name] = False
            continue
        got = sha256_file(p)
        ok = got == want
        tag = "OK      " if ok else "MISMATCH"
        print(f"[verify] {tag} {name} sha256={got}" + ("" if ok else f" (expected {want})"), flush=True)
        results[name] = ok
    return results


def _download_file(url: str, dst: Path, timeout_s: float = 120.0) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "steward-cgn-downloader/1.0"})
    print(f"[download] {url} -> {dst}", flush=True)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(tmp, "wb") as out:
        total = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    tmp.replace(dst)
    print(f"[download] saved {dst.name} ({total} bytes)", flush=True)


def download_and_convert(
    out_dir: Path,
    *,
    base_url: str | None = None,
    skip_convert: bool = False,
    force: bool = False,
) -> Path:
    base = (base_url or default_base_url()).rstrip("/")
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, want_sha in TF_FILES_SHA256.items():
        dst = out_dir / name
        if not force and dst.is_file() and sha256_file(dst) == want_sha:
            print(f"[download] cached OK {name}", flush=True)
            continue
        _download_file(f"{base}/{name}", dst)
        got_sha = sha256_file(dst)
        if got_sha != want_sha:
            raise RuntimeError(f"SHA256 mismatch for {dst}: got {got_sha}, expected {want_sha}")

    pt_path = out_dir / CONVERTED_PT_NAME
    if skip_convert:
        return pt_path

    if not force and pt_path.is_file() and sha256_file(pt_path) == CONVERTED_PT_SHA256:
        print(f"[convert] cached OK {CONVERTED_PT_NAME}", flush=True)
        return pt_path

    graspnet_dir = _STEWARD_DIR / "scripts" / "graspnet"
    if str(graspnet_dir) not in sys.path:
        sys.path.insert(0, str(graspnet_dir))
    from cgn_nvidia_torch import convert_tf_ckpt_to_pt

    convert_tf_ckpt_to_pt(out_dir, ckpt_name="model.ckpt-144144", out_path=pt_path)
    got_pt = sha256_file(pt_path)
    if got_pt != CONVERTED_PT_SHA256:
        raise RuntimeError(f"SHA256 mismatch for converted {pt_path}: got {got_pt}, expected {CONVERTED_PT_SHA256}")
    print(f"[convert] verified {pt_path} sha256={got_pt}", flush=True)
    return pt_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download and convert official NVIDIA Contact-GraspNet weights")
    ap.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR)
    ap.add_argument("--base-url", default=None, help="Override base URL (internal mirror or HuggingFace resolve URL)")
    ap.add_argument("--verify-only", action="store_true", help="Verify local checkpoint SHA256 checksums only")
    ap.add_argument("--skip-convert", action="store_true", help="Download TF checkpoint files without converting to model.pt")
    ap.add_argument("--force", action="store_true", help="Re-download and re-convert even if cached checksums match")
    args = ap.parse_args(argv)

    if args.verify_only:
        res = verify_dir(args.out_dir, check_pt=not args.skip_convert)
        return 0 if all(res.values()) else 1

    download_and_convert(
        args.out_dir,
        base_url=args.base_url,
        skip_convert=args.skip_convert,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
