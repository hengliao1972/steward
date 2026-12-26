"""Bind RSI tool images and request inputs to the sensor exposure that produced them."""

import base64
import io
import json
import uuid

import numpy as np
from PIL import Image

from steward import perception_services

from . import dataset

VERSION = "steward.observations/1"


def capture_frame(directory, sample, frame, full):
    """Stage synchronized data before the camera result leaves Ego. Never use a replay frame."""
    token = uuid.uuid4().hex
    folder = directory / token
    folder.mkdir()
    jpeg = base64.b64decode(sample["jpeg"], validate=True)
    with Image.open(io.BytesIO(jpeg)) as image:
        width, height = image.size
    (folder / "image.jpg").write_bytes(jpeg)
    depth = np.nan_to_num(full["depth"], nan=0.0, posinf=0.0)
    mm = np.clip(np.rint(depth * 1000), 0, 65535).astype(np.uint16)
    Image.fromarray(mm).save(folder / "depth.png")
    sam = frame.get("_sam")
    masks = {"ego": (frame["mask"], frame.get("labels", {}))}
    if sam is not None:
        masks["sam"] = (sam["mask"], sam["labels"])
    h, w = mm.shape
    mh, mw = frame["mask"].shape
    stride = frame["_stride"]
    # Pixel-edge coordinates. Decimation drops incomplete blocks at the right and bottom.
    transform = [[stride * width / w, 0, 0], [0, stride * height / h, 0], [0, 0, 1]]
    arrays = {"image_size": [width, height], "mask_size": [mw, mh], "mask_to_image": transform}
    for source, (pixels, labels) in masks.items():
        arrays[source + "_mask"] = pixels
        arrays[source + "_labels"] = np.array(json.dumps(labels, allow_nan=False))
    np.savez_compressed(folder / "masks.npz", **arrays)
    seg = (
        {"backend": "sensor", "cache_hit": None}
        if sam is None
        else {k: value for k, value in sam.items() if k not in ("mask", "labels", "config_key", "sha256")}
    )
    if sam is not None:
        service = perception_services.load().get(seg["backend"])
        if service is not None:
            seg["service_title"] = service.title
    if sam is None and frame.get("_mask_method"):
        seg.update(method=frame["_mask_method"], sam_used=False)
    pixels = masks["sam" if sam else "ego"][0]
    instances = int(np.count_nonzero(np.unique(pixels)))
    seg.update(status="success" if instances else "empty", instance_count=instances)
    meta = {
        "camera": sample["camera"],
        "observation_time_s": sample["t"],
        "image": {"width": width, "height": height},
        "depth": {"width": w, "height": h, "unit": "mm"},
        "segmentation": seg,
    }
    dataset.write(folder / "meta.json", dataset.emit(meta))
    return token
