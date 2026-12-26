"""RGB-only Qwen point/box prompts, feedback views, and SAM3 candidate selection."""

import io
import json
import re

import numpy as np
from PIL import Image


class NoPoint(ValueError):
    """The observation cannot support a unique target region."""


def as_png(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


def aligned(rgb):
    """Match the 28-pixel Qwen grid before requesting absolute pixel coordinates."""
    image = Image.fromarray(rgb)
    scale = 504 / max(image.size)
    size = tuple(max(28, round(n * scale / 28) * 28) for n in image.size)
    return np.asarray(image.resize(size, Image.Resampling.LANCZOS))


def exclude_view(rgb, mask):
    """Erase a rejected region only on the VLM search image."""
    excluded = rgb.copy()
    excluded[mask.astype(bool)] = [110, 110, 110]
    return aligned(excluded)


def detail(rgb, mask, mode):
    """Show the foreground alone or the same crop in its original context."""
    yy, xx = np.nonzero(mask)
    w, h = int(np.ptp(xx) + 1), int(np.ptp(yy) + 1)
    pad = max(2, round(max(w, h) * 0.16))
    base = rgb.copy()
    if mode == "cutout":
        base[~mask.astype(bool)] = [212, 212, 212]
    left, top = int(xx.min()), int(yy.min())
    tile = base[
        max(0, top - pad) : top + h + pad,
        max(0, left - pad) : left + w + pad,
    ]
    return aligned(tile)


def pair_view(a, b):
    """Use identical padding and scale limits in either order."""
    def tile(cutout):
        image = Image.fromarray(cutout)
        image.thumbnail((245, 245), Image.Resampling.LANCZOS)
        square = Image.new("RGB", (252, 252), (233, 233, 233))
        square.paste(image, ((252 - image.width) // 2, (252 - image.height) // 2))
        return np.asarray(square)

    return np.concatenate([tile(a), tile(b)], axis=1)


def unique_keys(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON field")
    return dict(pairs)


def coordinates(answer, canvas, original, *, plain=False):
    """Map one unambiguous point back via pixel centers. Never clamp an invalid answer."""
    text = answer.strip()
    if plain:
        result = re.fullmatch(
            r"(?:The center of the [^()\n]{1,150} is (?:at coordinates |located at |at ))?"
            r"\(\s*(\d{1,5})\s*,\s*(\d{1,5})\s*\)\.?",
            text,
            re.I,
        )
        if not result:
            raise NoPoint("no unique point")
        xy = [int(i) for i in result.groups()]
    else:
        block = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", text, re.S | re.I)
        try:
            value = json.loads(block[1] if block else text, object_pairs_hook=unique_keys)
        except (ValueError, RecursionError):
            raise NoPoint("invalid point JSON") from None
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if value == []:
            raise NoPoint("target not visible")
        if not isinstance(value, dict) or set(value) - {"point_2d", "label"}:
            raise NoPoint("expected one object")
        xy = value.get("point_2d")
    if (
        not isinstance(xy, list)
        or len(xy) != 2
        or any(type(v) is not int or not 0 <= v < bound for v, bound in zip(xy, canvas))
    ):
        raise NoPoint("non-integer or out-of-frame point")
    pixel = tuple((2*v + 1)*n // (2*s) for v, n, s in zip(xy, original, canvas))
    return xy, pixel


def extent(answer, canvas, original):
    """Box boundaries on the source image, excluding the right and bottom edges."""
    try:
        values = json.loads(answer)
    except (TypeError, ValueError, RecursionError):
        raise NoPoint("invalid target box") from None
    if (
        not isinstance(values, list)
        or len(values) != 4
        or any(type(v) is not int for v in values)
    ):
        raise NoPoint("no unique target box")
    x0, y0, x1, y1 = values
    a, b = canvas
    if not (0 <= x0 < x1 <= a and 0 <= y0 < y1 <= b):
        raise NoPoint("invalid target bounds")
    w, h = original
    return x0*w // a, y0*h // b, (x1*w + a - 1) // a, (y1*h + b - 1) // b


def _box_iou(mask, box):
    yy, xx = np.where(mask)
    if not len(xx):
        return 0.0
    x0, y0, x1, y1 = box
    l, r = int(xx.min()), int(xx.max()) + 1
    t, b = int(yy.min()), int(yy.max()) + 1
    width = max(0, min(x1, r) - max(x0, l))
    height = max(0, min(y1, b) - max(y0, t))
    intersection = width * height
    union = (x1 - x0)*(y1 - y0) + (r - l)*(b - t) - intersection
    return intersection / union


def choose(masks, scores, shape, pixel, box, excluded, negative):
    """Screen by point support, geometry and prior rejections before ranking by quality."""
    if (
        masks.ndim != 3 or masks.shape[1:] != shape
        or scores.shape != (len(masks),) or not 1 <= len(masks) <= 4
        or not np.isfinite(scores).all() or not ((masks == 0) | (masks == 1)).all()
    ):
        raise RuntimeError("invalid SAM output")
    x, y = pixel
    x0, y0, x1, y1 = box
    candidates = []
    selected = None
    for i, (mask, score) in enumerate(zip(masks, scores)):
        area = int(np.count_nonzero(mask))
        hit = bool(mask[y, x])
        inside = int(np.count_nonzero(mask[y0:y1, x0:x1])) / max(1, area)
        agreement = _box_iou(mask, box)
        ok = (
            hit and 8 <= area <= 0.85 * mask.size and float(score) >= 0.5
            and inside >= 0.7 and agreement >= 0.35
        )
        meta = dict(
            index=i, area=area, quality=float(score), contains_point=hit,
            inside_fraction=inside, box_iou=agreement,
        )
        if negative is not None:
            overlap = int(np.count_nonzero(np.logical_and(mask, excluded))) / max(1, area)
            meta["rejected_overlap"] = overlap
            ok = ok and not mask[negative[1], negative[0]] and overlap < 0.35
        meta["eligible"] = bool(ok)
        candidates.append(meta)
        if ok and (selected is None or score > scores[selected]):
            selected = i
    return candidates, selected
