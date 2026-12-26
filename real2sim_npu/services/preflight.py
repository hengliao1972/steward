"""Inspect loopback endpoints or local assets. Default: two GETs, no model imports."""
import argparse
import hashlib
import http.client
import json
import os
import sys

from service_paths import here, hy3d_source, models, sam_source, sam_checkpoint

manifest = json.loads((here / "deployment.json").read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def health(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=8)
    try:
        conn.request("GET", path)
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}")
        return json.loads(r.read(65536))
    finally:
        conn.close()


def existing():
    failures = []
    for name, port, url in (
        ("sam3", os.getenv("SAM3_PORT", "18461"), "/api/health"),
        ("foundation", os.getenv("FOUNDATION_PORT", "7450"), "/health"),
    ):
        try:
            data = health(port, url)
            if name == "sam3":
                if data.get("status") != "ready" or int(data.get("workers", 0)) < 1:
                    raise RuntimeError("no ready SAM 3 worker")
                print("SAM 3 ready, workers", data["workers"])
            else:
                if data.get("ok") is not True:
                    raise RuntimeError("foundation endpoint not ready")
                names = {"depth": "depth_anything_v2", "siglip": "siglip_so400m", "hunyuan3d": "hunyuan3d_2_1"}
                loaded = [k for k in names if data.get("loaded", {}).get(k) is True]
                absent = [k for k, cfg in names.items() if data.get("models_present", {}).get(cfg) is not True]
                unavailable = [k for k in absent if k not in loaded]
                if unavailable:
                    raise RuntimeError(f"neither loaded nor configured: {unavailable}")
                print("Foundation healthy, loaded", loaded, "lazy", [k for k in names if k not in loaded])
                if absent:
                    print("Warning: resident models have no visible configuration at the legacy paths:",
                          absent, "Keep the service running. Verify external assets separately.")
        except (ValueError, OSError, http.client.HTTPException, RuntimeError, AttributeError, TypeError) as exc:
            failures.append(f"{name} at 127.0.0.1:{port}: {exc}")
    if failures:
        raise SystemExit("\n".join(failures))


def inspect_service(mode, imports=False, hashes=False, with_vae=False):
    sam = mode in ("sam3", "assets")
    foundation = mode in ("foundation", "assets")
    errors = []
    count = 0

    def verify(p, expected=None):
        nonlocal count
        try:
            if not p.is_file():
                errors.append(f"Missing: {p}")
            elif expected and p.stat().st_size != expected["bytes"]:
                errors.append(f"Size mismatch: {p}")
            elif expected and hashes and sha256(p) != expected["sha256"]:
                errors.append(f"SHA-256 mismatch: {p}")
            else:
                count += 1
        except OSError as e:
            errors.append(str(e))

    for key, expected in manifest["models"].items():
        if key.startswith("sam3/"):
            if sam:
                verify(sam_checkpoint, expected)
        elif foundation and (with_vae or "hunyuan3d-vae" not in key):
            verify(models / key, expected)
    if sam:
        for k, expected in manifest["sam_wrapper"].items():
            verify(here / "steward_npu" / k, expected)
        pkg = sam_source / "sam3"
        for k in ("model_builder.py", "model/box_ops.py", "model/data_misc.py",
                  "model/sam3_image_processor.py", "assets/bpe_simple_vocab_16e6.txt.gz"):
            verify(pkg / k)
        if hashes and not errors:
            pin = json.loads((here / "dependencies/sam3-pin.json").read_text())
            actual = {item["file"]: sha256(sam_source / item["file"]) for item in pin["files"]
                      if (sam_source / item["file"]).is_file()}
            if actual == manifest["sam3"]["patch_hashes"]:
                print("SAM 3 four modified modules match deployment")
            elif all(actual.get(item["file"]) == item["after_sha256"] for item in pin["files"]):
                print("SAM 3 matches the Steward portability patch, different from historical sources")
            else:
                errors.append("Unexpected SAM 3 sources. See dependencies/sam3-pin.json")
    if foundation:
        source = hy3d_source / "hy3dshape" / "hy3dshape"
        for k, expected in manifest["hy3dshape"]["files"].items():
            verify(source / k, expected)
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"{mode}: {count} files present, manifest sizes checked" +
          (" and SHA-256 checked for pinned files" if hashes else ""))
    if sam:
        sys.path.insert(0, str(sam_source))
    if imports:
        if not os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").isdigit():
            raise SystemExit("Set ASCEND_RT_VISIBLE_DEVICES to a single physical index for imports")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if foundation:
            sys.path.insert(0, str(hy3d_source / "hy3dshape"))
            import cv2, torch, torch_npu, fastapi, uvicorn
            from transformers import AutoModelForDepthEstimation, AutoProcessor
            from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
        if sam:
            import torch_npu
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        print("Selected Python imports succeeded. No inference performed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("existing", "assets", "foundation", "sam3"), default="existing")
    parser.add_argument("--sha256", action="store_true", help="also hash large checkpoints")
    parser.add_argument("--imports", action="store_true", help="check dependencies in the selected Ascend environment")
    parser.add_argument("--with-vae", action="store_true", help="also verify optional standalone VAE files")
    args = parser.parse_args()
    if args.mode == "existing":
        if args.imports or args.sha256 or args.with_vae:
            parser.error("file checks require assets, foundation or sam3")
        existing()
    else:
        inspect_service(args.mode, imports=args.imports, hashes=args.sha256, with_vae=args.with_vae)
